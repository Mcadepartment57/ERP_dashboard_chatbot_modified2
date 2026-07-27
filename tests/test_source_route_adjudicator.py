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


def _result(route, confidence=0.96, basis="current_request", reason="clear source"):
    return json.dumps({
        "route": route,
        "confidence": confidence,
        "basis": basis,
        "reason": reason,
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


def test_pdf_route_returns_reusable_documentation_plan_in_same_call():
    client, completions = _client(json.dumps({
        "route": PDF_LABEL,
        "confidence": 0.96,
        "basis": "current_request",
        "reason": "asks for product documentation",
        "documentation_plan": {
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


def test_reusable_plan_rejects_a_module_outside_index_candidates():
    client, _ = _client(json.dumps({
        "route": PDF_LABEL,
        "confidence": 0.96,
        "basis": "current_request",
        "reason": "asks for documentation",
        "documentation_plan": {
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
