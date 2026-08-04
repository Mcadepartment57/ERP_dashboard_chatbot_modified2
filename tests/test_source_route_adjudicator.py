import asyncio
import json
from types import SimpleNamespace

from agents.router import make_router_node
from agents.state import make_initial_state
from pipeline.route_clarification import DB_LABEL, PDF_LABEL
from pipeline.source_route_adjudicator import adjudicate_source_route


class _QueuedCompletions:
    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=outcome))],
            usage=SimpleNamespace(prompt_tokens=20, completion_tokens=12),
        )


def _client(*outcomes):
    completions = _QueuedCompletions(*outcomes)
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return client, completions


def _result(
    route,
    confidence=0.96,
    basis="current_request",
    reason="clear source",
    requested_interaction=None,
):
    payload = {
        "route": route,
        "confidence": confidence,
        "basis": basis,
        "reason": reason,
    }
    if requested_interaction:
        payload["requested_interaction"] = requested_interaction
    return json.dumps({
        **payload,
    })


def test_typoed_procedure_request_resolves_to_documentation():
    client, _ = _client(_result(PDF_LABEL, reason="asks how to create a form"))

    judgment = adjudicate_source_route(
        "hoe to create the sales invoices",
        client=client,
        model="test-model",
    )

    assert judgment.resolved is True
    assert judgment.route == PDF_LABEL
    assert judgment.status == "resolved"


def test_live_record_request_resolves_to_database():
    client, _ = _client(_result(DB_LABEL, reason="asks for current invoice rows"))

    judgment = adjudicate_source_route(
        "show the sales invoices raised this month",
        client=client,
        model="test-model",
    )

    assert judgment.resolved is True
    assert judgment.route == DB_LABEL


def test_named_report_without_source_intent_preserves_dual_source_ambiguity():
    client, completions = _client(_result(
        DB_LABEL,
        confidence=0.90,
        reason="report could refer to current records",
        requested_interaction="unspecified",
    ))

    judgment = adjudicate_source_route(
        "give me customer transaction report",
        client=client,
        model="test-model",
        documentation_candidates=[
            "CUSTOMER TRANSACTION REPORT",
            "CUSTOMER SALES REPORT",
        ],
        grounded_documentation_module="CUSTOMER TRANSACTION REPORT",
    )

    assert judgment.resolved is False
    assert judgment.status == "dual_source_ambiguity"
    assert judgment.requested_interaction == "unspecified"
    payload = json.loads(completions.calls[0]["messages"][1]["content"])
    assert payload["grounded_documentation_module"] == (
        "CUSTOMER TRANSACTION REPORT"
    )


def test_named_report_form_is_an_explicit_documentation_request():
    client, completions = _client(json.dumps({
        "route": PDF_LABEL,
        "requested_interaction": "documentation",
        "confidence": 0.96,
        "basis": "current_request",
        "reason": "the request asks for the ERP form itself",
        "documentation_plan": {
            "interaction_target": "documentation_content",
            "interaction_evidence": "",
            "intents": ["field_info"],
            "module": "DELIVERY NOTE SUMMARY",
            "response_contract": {
                "aspects": ["overview", "fields"],
                "detail_level": "brief",
                "visual_support": "none",
            },
        },
    }))

    judgment = adjudicate_source_route(
        "give me delivery note summary form",
        client=client,
        model="test-model",
        documentation_candidates=["DELIVERY NOTE SUMMARY"],
        grounded_documentation_module="DELIVERY NOTE SUMMARY",
    )

    assert judgment.resolved is True
    assert judgment.route == PDF_LABEL
    assert judgment.requested_interaction == "documentation"
    assert judgment.documentation_plan["module"] == "DELIVERY NOTE SUMMARY"

    system_prompt = completions.calls[0]["messages"][0]["content"]
    assert "interface artifact" in system_prompt
    assert '"give me <named summary> form" -> documentation' in system_prompt
    assert '"give me <named summary>" -> unspecified' in system_prompt
    assert "interaction-object precedence" in system_prompt
    assert "bare-report rule does not apply" in system_prompt


def test_documentation_target_removes_inconsistent_navigation_output():
    client, _ = _client(json.dumps({
        "route": PDF_LABEL,
        "requested_interaction": "documentation",
        "confidence": 0.98,
        "basis": "current_request",
        "reason": "asks for details about the form",
        "documentation_plan": {
            "interaction_target": "documentation_content",
            "interaction_evidence": "",
            "intents": ["field_info", "navigate"],
            "module": "INVOICE TRADING SUMMARY",
            "response_contract": {
                "aspects": ["overview", "fields", "navigation"],
                "detail_level": "brief",
                "visual_support": "none",
                "screen_action": "open",
                "screen_evidence": "invoice trading summary form",
            },
        },
    }))

    judgment = adjudicate_source_route(
        "give me detail about the invoice trading summary form",
        client=client,
        model="test-model",
        documentation_candidates=["INVOICE TRADING SUMMARY"],
        grounded_documentation_module="INVOICE TRADING SUMMARY",
    )

    assert judgment.resolved is True
    assert judgment.documentation_plan["intents"] == ["field_info"]
    contract = judgment.documentation_plan["response_contract"]
    assert contract["aspects"] == ["overview", "fields"]
    assert contract["screen_action"] == "none"
    assert contract["screen_evidence"] == ""


def test_grounded_report_with_explicit_live_data_intent_routes_to_database():
    client, _ = _client(_result(
        DB_LABEL,
        reason="asks for current rows in a date range",
        requested_interaction="live_data",
    ))

    judgment = adjudicate_source_route(
        "show customer transaction report records for this month",
        client=client,
        model="test-model",
        documentation_candidates=["CUSTOMER TRANSACTION REPORT"],
        grounded_documentation_module="CUSTOMER TRANSACTION REPORT",
    )

    assert judgment.resolved is True
    assert judgment.route == DB_LABEL
    assert judgment.requested_interaction == "live_data"


def test_grounded_report_with_documentation_intent_routes_to_pdf():
    client, _ = _client(json.dumps({
        "route": PDF_LABEL,
        "requested_interaction": "documentation",
        "confidence": 0.96,
        "basis": "current_request",
        "reason": "asks what the report form is used for",
        "documentation_plan": {
            "interaction_target": "documentation_content",
            "interaction_evidence": "",
            "intents": ["field_info"],
            "module": "CUSTOMER TRANSACTION REPORT",
            "response_contract": {
                "aspects": ["purpose"],
                "detail_level": "brief",
                "visual_support": "none",
            },
        },
    }))

    judgment = adjudicate_source_route(
        "what is the customer transaction report form used for",
        client=client,
        model="test-model",
        documentation_candidates=["CUSTOMER TRANSACTION REPORT"],
        grounded_documentation_module="CUSTOMER TRANSACTION REPORT",
    )

    assert judgment.resolved is True
    assert judgment.route == PDF_LABEL
    assert judgment.requested_interaction == "documentation"
    assert judgment.documentation_plan["module"] == (
        "CUSTOMER TRANSACTION REPORT"
    )


def test_grounded_module_requires_a_valid_requested_interaction():
    client, _ = _client(_result(DB_LABEL))

    judgment = adjudicate_source_route(
        "give me customer transaction report",
        client=client,
        model="test-model",
        documentation_candidates=["CUSTOMER TRANSACTION REPORT"],
        grounded_documentation_module="CUSTOMER TRANSACTION REPORT",
    )

    assert judgment.resolved is False
    assert judgment.status == "invalid_requested_interaction"


def test_pdf_route_returns_reusable_documentation_plan_in_same_call():
    client, completions = _client(json.dumps({
        "route": PDF_LABEL,
        "confidence": 0.96,
        "basis": "current_request",
        "reason": "asks for product documentation",
        "documentation_plan": {
            "interaction_target": "documentation_content",
            "interaction_evidence": "",
            "intents": ["field_info", "create"],
            "module": "PRODUCT OFFER",
            "response_contract": {
                "aspects": ["purpose", "procedure"],
                "detail_level": "brief",
                "visual_support": "none",
                "visual_need": "none",
                "visual_evidence": "",
            },
            "workflow": {
                "is_workflow": False,
                "route_id": "",
                "confidence": 0.95,
                "target_evidence": "",
                "source_evidence": "",
            },
        },
    }))

    judgment = adjudicate_source_route(
        "what is the use of product offer and give me the steps",
        client=client,
        model="test-model",
        documentation_candidates=["PRODUCT OFFER", "PRODUCT OFFER SUMMARY"],
    )

    assert judgment.route == PDF_LABEL
    assert judgment.documentation_plan["intents"] == ["field_info", "create"]
    assert judgment.documentation_plan["module"] == "PRODUCT OFFER"
    assert judgment.documentation_plan["_candidate_modules"] == [
        "PRODUCT OFFER",
        "PRODUCT OFFER SUMMARY",
    ]
    assert len(completions.calls) == 1


def test_reusable_plan_preserves_only_query_grounded_ui_elements():
    client, _ = _client(json.dumps({
        "route": PDF_LABEL,
        "confidence": 0.98,
        "basis": "current_request",
        "reason": "asks for field meanings",
        "documentation_plan": {
            "interaction_target": "documentation_content",
            "interaction_evidence": "",
            "intents": ["field_info"],
            "module": "QUOTATION CREATION",
            "response_contract": {
                "aspects": ["fields"],
                "detail_level": "brief",
                "visual_support": "none",
                "requested_entities": [
                    {
                        "name": "Job Type",
                        "entity_type": "field",
                        "evidence": "job type",
                    },
                    {
                        "name": "Site Location",
                        "entity_type": "field",
                        "evidence": "site location",
                    },
                    {
                        "name": "Invented Field",
                        "entity_type": "field",
                        "evidence": "invented field",
                    },
                ],
            },
            "workflow": {
                "is_workflow": False,
                "route_id": "",
                "confidence": 1.0,
                "target_evidence": "",
                "source_evidence": "",
            },
        },
    }))

    judgment = adjudicate_source_route(
        "what is the use of job type and site location fields",
        client=client,
        model="test-model",
        documentation_candidates=["QUOTATION CREATION"],
    )

    assert judgment.documentation_plan["response_contract"][
        "requested_entities"
    ] == [
        {
            "name": "Job Type",
            "entity_type": "field",
            "evidence": "job type",
        },
        {
            "name": "Site Location",
            "entity_type": "field",
            "evidence": "site location",
        },
    ]


def test_reusable_plan_rejects_a_module_outside_index_candidates():
    client, _ = _client(json.dumps({
        "route": PDF_LABEL,
        "confidence": 0.96,
        "basis": "current_request",
        "reason": "asks for documentation",
        "documentation_plan": {
            "interaction_target": "documentation_content",
            "interaction_evidence": "",
            "intents": ["create"],
            "module": "INVENTED MODULE",
            "response_contract": {"aspects": ["procedure"]},
        },
    }))

    judgment = adjudicate_source_route(
        "how do I create the product offer",
        client=client,
        model="test-model",
        documentation_candidates=["PRODUCT OFFER"],
    )

    assert judgment.route == PDF_LABEL
    assert judgment.documentation_plan is None


def test_reusable_plan_resolves_spelling_variant_to_indexed_candidate():
    client, _ = _client(json.dumps({
        "route": PDF_LABEL,
        "requested_interaction": "documentation",
        "confidence": 0.98,
        "basis": "current_request",
        "reason": "asks for form documentation",
        "documentation_plan": {
            "interaction_target": "documentation_content",
            "interaction_evidence": "what is the use",
            "intents": ["field_info"],
            "module": "QUOTATION ENQUIRY",
            "response_contract": {
                "aspects": ["purpose"],
                "detail_level": "brief",
                "visual_support": "none",
            },
        },
    }))

    judgment = adjudicate_source_route(
        "what is the use of quotation enquiry form",
        client=client,
        model="test-model",
        documentation_candidates=[
            "QUOTATION INQUIRY",
            "QUOTATION CREATION",
            "QUOTATION REVISION SUMMARY",
        ],
        grounded_documentation_module="QUOTATION INQUIRY",
    )

    assert judgment.route == PDF_LABEL
    assert judgment.documentation_plan["module"] == "QUOTATION INQUIRY"
    assert judgment.documentation_plan["interaction_evidence"] == ""


def test_grounded_module_overrides_llm_plan_candidate_for_documentation_plan():
    client, _ = _client(json.dumps({
        "route": PDF_LABEL,
        "requested_interaction": "documentation",
        "confidence": 0.99,
        "basis": "current_request",
        "reason": "asks for form documentation",
        "documentation_plan": {
            "interaction_target": "documentation_content",
            "interaction_evidence": "",
            "intents": ["field_info"],
            "module": "QUOTATION REVISION SUMMARY",
            "response_contract": {
                "aspects": ["overview", "fields"],
                "detail_level": "brief",
                "visual_support": "none",
                "requested_entities": [
                    {
                        "name": "Quotation Enquiry Button",
                        "entity_type": "button",
                        "evidence": "quotation enquiry button",
                    }
                ],
            },
        },
    }))

    judgment = adjudicate_source_route(
        "give me detail about the quotation form and quotation enquiry button",
        client=client,
        model="test-model",
        documentation_candidates=[
            "QUOTATION INQUIRY",
            "QUOTATION CREATION",
            "QUOTATION REVISION SUMMARY",
        ],
        grounded_documentation_module="QUOTATION CREATION",
    )

    assert judgment.route == PDF_LABEL
    assert judgment.documentation_plan["module"] == "QUOTATION CREATION"


def test_live_screen_target_corrects_view_list_plan_without_another_llm_call():
    client, completions = _client(json.dumps({
        "route": PDF_LABEL,
        "confidence": 0.96,
        "basis": "current_request",
        "reason": "asks to show an ERP form",
        "documentation_plan": {
            "interaction_target": "live_screen",
            "interaction_evidence": "show me tax form",
            "intents": ["view_list"],
            "module": "TAX",
            "response_contract": {
                "aspects": ["overview"],
                "detail_level": "brief",
                "visual_support": "none",
                "screen_action": "none",
                "screen_evidence": "",
            },
        },
    }))

    judgment = adjudicate_source_route(
        "show me tax form",
        client=client,
        model="test-model",
        documentation_candidates=["TAX"],
    )

    assert judgment.route == PDF_LABEL
    assert judgment.documentation_plan["intents"] == ["navigate"]
    assert judgment.documentation_plan["response_contract"]["screen_action"] == "open"
    assert judgment.documentation_plan["response_contract"]["screen_evidence"] == (
        "show me tax form"
    )
    assert "navigation" in judgment.documentation_plan["response_contract"]["aspects"]
    assert len(completions.calls) == 1


def test_compound_details_and_screen_request_preserves_navigation():
    client, completions = _client(json.dumps({
        "route": PDF_LABEL,
        "requested_interaction": "documentation",
        "confidence": 0.98,
        "basis": "current_request",
        "reason": "asks for report details and the live form",
        "documentation_plan": {
            "interaction_target": "live_screen",
            "interaction_evidence": "give that form",
            "intents": ["field_info", "navigate"],
            "module": "AGING A/R REPORT",
            "response_contract": {
                "aspects": ["overview", "navigation"],
                "detail_level": "brief",
                "visual_support": "none",
                "screen_action": "open",
                "screen_evidence": "give that form",
            },
        },
    }))

    judgment = adjudicate_source_route(
        "give me detail about the aging ar report and give that form",
        client=client,
        model="test-model",
        documentation_candidates=["AGING A/R REPORT"],
    )

    assert judgment.resolved is True
    plan = judgment.documentation_plan
    assert plan["interaction_target"] == "live_screen"
    assert plan["intents"] == ["field_info", "navigate"]
    assert plan["response_contract"]["screen_action"] == "open"

    system_prompt = completions.calls[0]["messages"][0]["content"]
    assert "Preserve every clause in a compound request" in system_prompt
    assert "Do not let the documentation clause erase" in system_prompt


def test_reusable_plan_requires_a_grounded_interaction_target():
    client, _ = _client(json.dumps({
        "route": PDF_LABEL,
        "confidence": 0.96,
        "basis": "current_request",
        "reason": "asks to show an ERP form",
        "documentation_plan": {
            "intents": ["view_list"],
            "module": "TAX",
            "response_contract": {"aspects": ["overview"]},
        },
    }))

    judgment = adjudicate_source_route(
        "show me tax form",
        client=client,
        model="test-model",
        documentation_candidates=["TAX"],
    )

    assert judgment.route == PDF_LABEL
    assert judgment.documentation_plan is None


def test_low_confidence_decision_remains_unresolved():
    client, _ = _client(_result(PDF_LABEL, confidence=0.61))

    judgment = adjudicate_source_route(
        "tell me about invoices",
        client=client,
        model="test-model",
        min_confidence=0.80,
    )

    assert judgment.resolved is False
    assert judgment.status == "low_confidence"


def test_model_can_preserve_genuine_ambiguity():
    client, _ = _client(
        _result(
            "ambiguous",
            confidence=0.94,
            basis="mixed_or_unclear",
            reason="request combines records and instructions",
        )
    )

    judgment = adjudicate_source_route(
        "help me with invoices",
        client=client,
        model="test-model",
    )

    assert judgment.resolved is False
    assert judgment.status == "ambiguous"


def test_malformed_output_fails_closed():
    client, _ = _client("documentation probably")

    judgment = adjudicate_source_route(
        "how do I create an invoice",
        client=client,
        model="test-model",
    )

    assert judgment.resolved is False
    assert judgment.status == "invalid_json"


def test_provider_failure_fails_closed():
    client, _ = _client(RuntimeError("provider unavailable"))

    judgment = adjudicate_source_route(
        "how do I create an invoice",
        client=client,
        model="test-model",
    )

    assert judgment.resolved is False
    assert judgment.status == "provider_error"


def test_old_openai_client_forwards_json_mode_through_extra_body():
    client, completions = _client(
        TypeError("Completions.create() got an unexpected keyword argument 'response_format'"),
        _result(PDF_LABEL),
    )

    judgment = adjudicate_source_route(
        "how do I create an invoice",
        client=client,
        model="test-model",
    )

    assert judgment.route == PDF_LABEL
    assert len(completions.calls) == 2
    assert "response_format" in completions.calls[0]
    assert "response_format" not in completions.calls[1]
    assert completions.calls[1]["extra_body"]["response_format"] == {
        "type": "json_object"
    }


def test_only_compact_routing_context_is_sent_to_model():
    client, completions = _client(
        _result(PDF_LABEL, basis="conversation_followup")
    )
    session_context = {
        "last_intent": "PDF_QUERY",
        "last_pdf_query": "explain the sales invoice form",
        "last_bot_message": "large answer that must not be sent",
        "recent_turns": [{"role": "assistant", "content": "untrusted answer"}],
    }

    adjudicate_source_route(
        "how do I create it",
        client=client,
        model="test-model",
        session_context=session_context,
    )

    payload = json.loads(completions.calls[0]["messages"][1]["content"])
    assert payload["conversation_context"] == {
        "prior_route": PDF_LABEL,
        "prior_request": "explain the sales invoice form",
    }
    assert "large answer" not in completions.calls[0]["messages"][1]["content"]


def test_compact_routing_context_includes_active_document_title():
    client, completions = _client(
        _result(PDF_LABEL, basis="conversation_followup")
    )
    session_context = {
        "last_intent": "PDF_QUERY",
        "last_pdf_query": "explain the quotation inquiry form",
        "last_pdf_section": "QUOTATION INQUIRY",
    }

    adjudicate_source_route(
        "what is the use of customer name field in that",
        client=client,
        model="test-model",
        session_context=session_context,
    )

    payload = json.loads(completions.calls[0]["messages"][1]["content"])
    assert payload["conversation_context"]["active_document_title"] == (
        "QUOTATION INQUIRY"
    )


def test_agent_router_honors_authoritative_source_override_without_llm_call():
    class _NoCallCompletions:
        def create(self, **kwargs):
            raise AssertionError("router LLM should not be called")

    deps = SimpleNamespace(
        groq_client=SimpleNamespace(
            chat=SimpleNamespace(completions=_NoCallCompletions())
        ),
        llm_model_main="test-model",
    )
    state = make_initial_state(
        user_query="hoe to create the sales invoices",
        preprocessed_query="hoe to create the sales invoices",
        session_id="route-test",
        source_route_override=PDF_LABEL,
        source_route_confidence=0.97,
        source_route_authority="llm_adjudicator",
    )

    result = asyncio.run(make_router_node(deps)(state))

    assert result["intent"] == PDF_LABEL
    assert "llm_adjudicator" in result["router_rationale"]


def test_documentation_route_takes_precedence_over_schema_fast_path():
    class _NoCallCompletions:
        def create(self, **kwargs):
            raise AssertionError("router LLM should not be called")

    deps = SimpleNamespace(
        groq_client=SimpleNamespace(
            chat=SimpleNamespace(completions=_NoCallCompletions())
        ),
        llm_model_main="test-model",
    )
    state = make_initial_state(
        user_query=(
            "what is the use of quotation no field in the "
            "quotation enquiry form"
        ),
        preprocessed_query=(
            "what is the use of quotation no field in the "
            "quotation enquiry form"
        ),
        session_id="documentation-field-route-test",
        source_route_override=PDF_LABEL,
        source_route_confidence=1.0,
        source_route_authority="llm_adjudicator",
    )

    result = asyncio.run(make_router_node(deps)(state))

    assert result["intent"] == PDF_LABEL
    assert result["matched_rule"] is None
    assert "llm_adjudicator" in result["router_rationale"]


def test_schema_fast_path_remains_active_for_database_route():
    class _NoCallCompletions:
        def create(self, **kwargs):
            raise AssertionError("router LLM should not be called")

    deps = SimpleNamespace(
        groq_client=SimpleNamespace(
            chat=SimpleNamespace(completions=_NoCallCompletions())
        ),
        llm_model_main="test-model",
    )
    state = make_initial_state(
        user_query="show me the database columns",
        preprocessed_query="show me the database columns",
        session_id="database-schema-route-test",
        source_route_override=DB_LABEL,
        source_route_confidence=1.0,
        source_route_authority="llm_adjudicator",
    )

    result = asyncio.run(make_router_node(deps)(state))

    assert result["intent"] == "schema_query"
    assert result["final_intent"] == "SCHEMA_QUERY"
    assert result["matched_rule"] == "quick_schema"
