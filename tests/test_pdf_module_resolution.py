from types import SimpleNamespace

from pipeline.document_elements import requested_entities_from_catalog
from pipeline.pdf_rag import (
    PDF_NOT_FOUND_MESSAGE,
    PDFRAGService,
    _answer_contract_prompt_rules,
    _clean_pdf_answer,
    _deduplicate_image_docs,
    _deduplicate_ui_element_answer,
    _drop_module_title_requested_entities_for_overview,
    _image_matches_module,
    _ground_visual_support,
    _ground_answer_contract,
    _hybrid_retrieval_diagnostics,
    _context_doc_limit,
    _document_topic_rank,
    _document_order_key,
    _mixed_module_overview_requested,
    _module_level_overview_requested,
    _normalize_answer_contract,
    _normalize_grounded_answer_contract,
    _normalize_markdown_lists,
    _pdf_memory_context,
    _promote_broad_module_contract,
    _promote_scoped_module_overview_contract,
    _prioritize_resolved_evidence,
    _select_images_for_visual_support,
    _shown_image_identities,
    _scope_followup_query,
    _response_module_title,
    _screen_navigation_actions,
    _screen_navigation_requested,
    _workflow_ui_controls,
    _workflow_ui_controls_from_context,
    _topic_hint_for_answer_scope,
    _merge_workflow_route,
    _merge_scored_evidence,
    _module_overview_ui_element_context,
    _semantic_repetition_pairs,
)
from pipeline.workflow_metadata import serialize_workflow_routes, workflow_route_id
from memory.session_manager import ConversationSession


def _doc(title: str, section: str, topic: str = "summary"):
    return SimpleNamespace(
        page_content=f"[MODULE: {title} | SECTION: OVERVIEW | TOPIC: {topic}]",
        metadata={"section": section, "topic": topic, "type": "text"},
    )


def _ui_doc(name: str, description: str, topic: str = "header", page: int = 1):
    return SimpleNamespace(
        page_content=f"UI element: {name}\nDocumented purpose: {description}",
        metadata={
            "section": "manual invoice",
            "topic": topic,
            "type": "text",
            "knowledge_unit": "ui_element",
            "entity_name": name,
            "entity_description": description,
            "page": page,
            "chunk_index": 0,
            "total_chunks": 1,
        },
    )


def _image_doc(identity: str):
    return SimpleNamespace(
        page_content="A relevant ERP screen.",
        metadata={
            "type": "image_caption",
            "image_hash": identity,
            "image_path": f"{identity}.png",
        },
    )


def _service():
    return object.__new__(PDFRAGService)


def _service_with_docs(*docs):
    service = _service()
    service._vector_store = SimpleNamespace(
        docstore=SimpleNamespace(_dict={str(i): doc for i, doc in enumerate(docs)})
    )
    return service


def test_revision_title_beats_similarly_named_quotation_modules():
    scored_docs = [
        (_doc("QUOTATION INQUIRY SUMMARY", "quotation inquiry"), 0.3),
        (_doc("QUOTATION REVISION SUMMARY", "quotation"), 0.4),
        (_doc("QUOTATION STATUS SUMMARY", "quotation status summary"), 0.5),
    ]

    selected = _service()._select_best_module_title(
        "give me detail about the quotation revision", scored_docs,
    )

    assert selected == "QUOTATION REVISION SUMMARY"


def test_hybrid_diagnostics_detect_strong_module_and_document_agreement():
    first = _doc("PRODUCT OFFER", "product offer", "overview")
    first.metadata["parent_id"] = "offer-1"
    second = _doc("PRODUCT OFFER", "product offer", "guide")
    second.metadata["parent_id"] = "offer-2"
    dense_only = _doc("PRODUCT OFFER", "product offer", "header")
    dense_only.metadata["parent_id"] = "offer-3"
    sparse_only = _doc("PRODUCT OFFER", "product offer", "footer")
    sparse_only.metadata["parent_id"] = "offer-4"

    diagnostics = _hybrid_retrieval_diagnostics(
        [(first, 0.1), (second, 0.2), (dense_only, 0.3)],
        [first, second, sparse_only],
        depth=3,
        min_module_support=0.60,
        min_document_overlap=0.40,
    )

    assert diagnostics["strong_agreement"] is True
    assert diagnostics["module_title"] == "PRODUCT OFFER"
    assert diagnostics["document_overlap"] > 0.60


def test_hybrid_diagnostics_rejects_cross_module_agreement():
    product = _doc("PRODUCT OFFER", "product offer", "overview")
    summary = _doc("PRODUCT OFFER SUMMARY", "product offer", "summary")

    diagnostics = _hybrid_retrieval_diagnostics(
        [(product, 0.1)],
        [summary],
        depth=1,
        min_module_support=0.60,
        min_document_overlap=0.0,
    )

    assert diagnostics["strong_agreement"] is False


def test_reranker_candidates_are_module_filtered_and_bounded():
    service = _service()
    target_docs = [
        (_doc("PRODUCT OFFER", "product offer", "guide"), 0.1 + index * 0.01)
        for index in range(12)
    ]
    other_docs = [
        (_doc("SALES INVOICE", "invoice", "overview"), 0.4),
        (_doc("QUOTATION", "quotation", "overview"), 0.5),
    ]

    candidates, module = service._prepare_reranker_candidates(
        "explain product offer",
        target_docs + other_docs,
        explicit_module_title="PRODUCT OFFER",
    )

    assert module == "PRODUCT OFFER"
    assert len(candidates) == 10
    assert all(
        "PRODUCT OFFER" in doc.page_content
        for doc, _score in candidates
    )


def test_reranker_skip_requires_agreement_with_resolved_module():
    diagnostics = {
        "strong_agreement": True,
        "module_title": "PRODUCT OFFER",
        "document_overlap": 0.8,
    }

    assert PDFRAGService._should_skip_reranker(
        diagnostics,
        "PRODUCT OFFER",
    ) is True
    assert PDFRAGService._should_skip_reranker(
        diagnostics,
        "PRODUCT OFFER SUMMARY",
    ) is False


def test_summary_qualifier_selects_the_summary_parent():
    scored_docs = [
        (_doc("RECEIVABLE INVOICE SUMMARY", "invoice"), 0.2),
        (_doc("RECEIVABLE INVOICE", "invoice", "overview"), 0.3),
    ]

    selected = _service()._select_best_module_title(
        "give me detail about the receivable invoice summary", scored_docs,
    )

    assert selected == "RECEIVABLE INVOICE SUMMARY"


def test_explicit_summary_form_title_beats_its_parent_form():
    service = _service_with_docs(
        _doc("QUOTATION INQUIRY", "quotation inquiry", "overview"),
        _doc("QUOTATION INQUIRY SUMMARY", "quotation inquiry", "summary"),
    )

    assert service.resolve_explicit_module_title(
        "QUOTATION INQUIRY SUMMARY"
    ) == "QUOTATION INQUIRY SUMMARY"
    assert service.resolve_explicit_module_title(
        "explain the quotation inquiry summary"
    ) == "QUOTATION INQUIRY SUMMARY"


def test_inline_emphasized_fields_are_rendered_as_separate_markdown_items():
    answer = (
        "Fill in the invoice fields:\n"
        "- *Invoice No* - *Customer Name* (required) - *Salesman* - *Net Total*"
    )

    assert _normalize_markdown_lists(answer) == (
        "Fill in the invoice fields:\n"
        "- *Invoice No*\n"
        "- *Customer Name* (required)\n"
        "- *Salesman*\n"
        "- *Net Total*"
    )


def test_inline_asterisk_fields_are_rendered_as_separate_markdown_items():
    answer = (
        "The report includes these fields: * Report Title * Export to Excel option "
        "* Action Icons * Column Headers * Summary Totals"
    )

    assert _normalize_markdown_lists(answer) == (
        "The report includes these fields:\n"
        "- Report Title\n"
        "- Export to Excel option\n"
        "- Action Icons\n"
        "- Column Headers\n"
        "- Summary Totals"
    )


def test_markdown_list_normalizer_preserves_ordinary_emphasis():
    answer = "The *Sales Invoice* form records a customer invoice."

    assert _normalize_markdown_lists(answer) == answer


def test_answer_contract_defaults_to_brief_intent_scope():
    assert _normalize_answer_contract({}, ["field_info"]) == {
        "aspects": ["fields"],
        "detail_level": "brief",
        "visual_support": "none",
    }


def test_brief_answer_contract_blocks_unrequested_steps():
    rules = _answer_contract_prompt_rules({
        "aspects": ["purpose"],
        "detail_level": "brief",
    })

    assert "Requested answer aspects: purpose" in rules
    assert "Do not provide creation or usage steps" in rules
    assert "no more than 120 words" in rules


def test_visual_support_defaults_to_none_and_rejects_unknown_values():
    assert _normalize_answer_contract(
        {"aspects": ["procedure"], "visual_support": "always"},
        ["create"],
    )["visual_support"] == "none"


def test_visual_support_requires_grounded_semantic_evidence():
    ordinary_procedure = {
        "aspects": ["procedure"],
        "visual_support": "helpful",
        "visual_need": "spatial_interface_question",
        "visual_evidence": "",
    }
    spatial_question = {
        "aspects": ["fields"],
        "visual_support": "helpful",
        "visual_need": "spatial_interface_question",
        "visual_evidence": "where is the source control",
    }

    assert _ground_visual_support(
        ordinary_procedure,
        ordinary_procedure,
        "give me the steps to create an invoice",
    )["visual_support"] == "none"
    assert _ground_visual_support(
        spatial_question,
        spatial_question,
        "where is the source control on this form",
    )["visual_support"] == "helpful"


def test_required_visual_needs_explicit_request_evidence():
    contract = {
        "aspects": ["overview"],
        "visual_support": "required",
        "visual_need": "explicit_visual_request",
        "visual_evidence": "show me a screenshot",
    }

    assert _ground_visual_support(
        contract,
        contract,
        "show me a screenshot of the invoice form",
    )["visual_support"] == "required"


def test_live_screen_action_is_grounded_separately_from_image_support():
    raw_contract = {
        "aspects": ["overview"],
        "visual_support": "none",
        "screen_action": "open",
        "screen_evidence": "visualize me quotation inquiry summary form",
    }

    contract = _ground_answer_contract(
        raw_contract,
        ["field_info"],
        "can you visualize me quotation inquiry summary form",
    )

    assert contract["screen_action"] == "open"
    assert "navigation" in contract["aspects"]
    assert contract["visual_support"] == "none"
    assert "permission-aware Open action" in _answer_contract_prompt_rules(contract)


def test_live_screen_navigation_is_rendered_only_as_a_ui_action():
    contract = {
        "aspects": ["overview", "navigation"],
        "detail_level": "brief",
        "visual_support": "none",
        "screen_action": "open",
    }
    rules = _answer_contract_prompt_rules(contract)

    assert "Requested answer aspects: overview." in rules
    assert "navigation is not part of the prose answer" in rules
    assert "inferred controls" in rules


def test_live_screen_action_rejects_evidence_not_present_in_request():
    contract = _ground_answer_contract(
        {
            "aspects": ["overview"],
            "screen_action": "open",
            "screen_evidence": "show me the page",
        },
        ["field_info"],
        "explain the quotation form",
    )

    assert "screen_action" not in contract
    assert "navigation" not in contract["aspects"]


def test_stray_navigate_intent_cannot_emit_a_screen_action():
    contract = _ground_answer_contract(
        {
            "aspects": ["overview", "navigation"],
            "screen_action": "none",
            "screen_evidence": "",
            "visual_support": "none",
        },
        ["field_info", "navigate"],
        "give me detail about the invoice trading summary form",
    )

    assert contract["aspects"] == ["overview"]
    assert _screen_navigation_requested(contract) is False


def test_only_grounded_open_action_can_emit_screen_navigation():
    contract = _ground_answer_contract(
        {
            "aspects": ["overview", "navigation"],
            "screen_action": "open",
            "screen_evidence": "show me that page",
            "visual_support": "none",
        },
        ["field_info", "navigate"],
        "explain the invoice form and show me that page",
    )

    assert contract["screen_action"] == "open"
    assert _screen_navigation_requested(contract) is True


def test_final_contract_normalization_preserves_grounded_screen_action():
    contract = _normalize_grounded_answer_contract(
        {
            "aspects": ["overview", "navigation"],
            "detail_level": "brief",
            "visual_support": "none",
            "screen_action": "open",
        },
        ["field_info", "navigate"],
    )

    assert contract["screen_action"] == "open"
    assert "navigation" in contract["aspects"]
    assert _screen_navigation_requested(contract) is True


def test_field_info_defaults_to_field_evidence():
    contract = _normalize_answer_contract({}, ["field_info"])

    assert contract["aspects"] == ["fields"]


def test_grounded_contract_preserves_compound_requested_ui_elements():
    contract = _ground_answer_contract(
        {
            "aspects": ["fields"],
            "requested_entities": [
                {
                    "name": "Job Type",
                    "entity_type": "field",
                    "evidence": "job type",
                },
                {
                    "name": "Site Name",
                    "entity_type": "field",
                    "evidence": "site name",
                },
            ],
        },
        ["field_info"],
        "what is the use of job type and site name fields",
    )

    assert [item["name"] for item in contract["requested_entities"]] == [
        "Job Type",
        "Site Name",
    ]
    assert _normalize_grounded_answer_contract(
        contract,
        ["field_info"],
    )["requested_entities"] == contract["requested_entities"]


def test_requested_controls_force_field_scope_when_planner_returns_overview():
    query = "what is the use of distribution and trading invoice buttons"
    contract = _ground_answer_contract(
        {
            "aspects": ["overview"],
            "requested_entities": [
                {
                    "name": "Distribution",
                    "entity_type": "button",
                    "evidence": "distribution",
                },
                {
                    "name": "Trading Invoice",
                    "entity_type": "button",
                    "evidence": "trading invoice",
                },
            ],
        },
        ["field_info"],
        query,
    )

    assert contract["aspects"] == ["overview", "fields"]
    assert _normalize_grounded_answer_contract(
        contract,
        ["field_info"],
    )["aspects"] == ["overview", "fields"]


def test_mixed_form_overview_and_requested_controls_requires_intro_sentence():
    rules = _answer_contract_prompt_rules({
        "aspects": ["overview", "fields"],
        "detail_level": "brief",
        "requested_entities": [
            {
                "name": "Create Quotation",
                "entity_type": "button",
                "evidence": "create quotation",
            },
            {
                "name": "GST Enable",
                "entity_type": "toggle",
                "evidence": "gst enable",
            },
        ],
    })

    assert "mixed form-overview plus specific UI-element request" in rules
    assert "Start with one compact sentence" in rules
    assert "Do not replace the overview sentence with only a field/control inventory" in rules


def test_pure_requested_controls_do_not_force_form_overview_intro():
    rules = _answer_contract_prompt_rules({
        "aspects": ["fields"],
        "detail_level": "brief",
        "requested_entities": [
            {
                "name": "GST Enable",
                "entity_type": "toggle",
                "evidence": "gst enable",
            },
        ],
    })

    assert "mixed form-overview plus specific UI-element request" not in rules
    assert "Start with one compact sentence" not in rules


def test_requested_controls_rank_control_evidence_before_overview():
    contract = {
        "aspects": ["overview"],
        "requested_entities": [{"name": "Trading Invoice"}],
    }

    assert _document_topic_rank(
        "definition",
        False,
        ["field_info"],
        contract,
        "summary",
    ) == 0.0
    assert _document_topic_rank(
        "definition",
        False,
        ["field_info"],
        contract,
        "overview",
    ) > 0.0


def test_context_doc_limit_uses_resolved_ui_element_evidence_count():
    assert _context_doc_limit("definition", 0) == 3
    assert _context_doc_limit("definition", 9) == 10


def test_resolved_ui_element_evidence_precedes_general_context():
    overview = _doc("SALES RETURN", "sales return", "overview")
    distribution = _doc("SALES RETURN", "sales return", "summary")
    distribution.page_content = "Distribution purpose"
    discount = _doc("SALES RETURN", "sales return", "summary")
    discount.page_content = "Discount With G.Total purpose"
    trading_invoice = _doc("SALES RETURN", "sales return", "summary")
    trading_invoice.page_content = "Trading Invoice purpose"

    prioritized = _prioritize_resolved_evidence(
        [overview, trading_invoice, discount, distribution],
        [distribution, discount, trading_invoice],
    )

    assert prioritized == [
        distribution,
        discount,
        trading_invoice,
        overview,
    ]


def test_requested_ui_element_numbered_entries_are_rendered_as_bullets():
    answer = (
        "1. **Add Product** - Opens the Add New Product screen.\n\n"
        "1. **Add Group** - Opens the Add Group Detail screen.\n\n"
        "1. **Edit** - Opens the selected product for editing."
    )
    coverage = [
        {
            "name": "Add Product",
            "matched_name": "Add Product",
            "matched_names": ["Add Product"],
        },
        {
            "name": "Add Group",
            "matched_name": "Add Group",
            "matched_names": ["Add Group"],
        },
        {
            "name": "Edit",
            "matched_name": "Edit",
            "matched_names": ["Edit"],
        },
    ]

    assert _deduplicate_ui_element_answer(answer, coverage) == (
        "- **Add Product** - Opens the Add New Product screen.\n\n"
        "- **Add Group** - Opens the Add Group Detail screen.\n\n"
        "- **Edit** - Opens the selected product for editing."
    )


def test_field_detail_topic_rank_preserves_all_form_control_sections():
    contract = {"aspects": ["fields"]}

    for topic in ("header", "footer", "entry-table", "summary", "general"):
        assert _document_topic_rank(
            "definition",
            False,
            ["field_info"],
            contract,
            topic,
        ) == 0.0
    assert _document_topic_rank(
        "definition",
        False,
        ["field_info"],
        contract,
        "overview",
    ) > 0.0


def test_form_overview_still_prefers_overview_evidence():
    contract = {"aspects": ["overview"]}

    assert _document_topic_rank(
        "definition",
        False,
        ["field_info"],
        contract,
        "overview",
    ) == 0.0
    assert _document_topic_rank(
        "definition",
        False,
        ["field_info"],
        contract,
        "header",
    ) > 0.0


def test_broad_form_fields_with_overview_prefer_parent_evidence():
    contract = {"aspects": ["fields", "overview"]}

    assert _document_topic_rank(
        "definition",
        False,
        ["field_info"],
        contract,
        "overview",
    ) == 0.0
    assert _document_topic_rank(
        "definition",
        False,
        ["field_info"],
        contract,
        "header",
    ) > 0.0


def test_broad_form_details_drop_module_title_as_requested_field():
    contract = {
        "aspects": ["fields"],
        "requested_entities": [{
            "name": "Product Type",
            "entity_type": "field",
            "evidence": "product type",
        }],
    }

    updated = _drop_module_title_requested_entities_for_overview(
        contract,
        "give me details about the product type form",
        "PRODUCT TYPE",
    )

    assert updated["aspects"] == ["fields", "overview"]
    assert "requested_entities" not in updated
    assert _module_level_overview_requested(updated)


def test_explicit_field_request_keeps_module_named_field():
    contract = {
        "aspects": ["fields"],
        "requested_entities": [{
            "name": "Product Type",
            "entity_type": "field",
            "evidence": "product type field",
        }],
    }

    updated = _drop_module_title_requested_entities_for_overview(
        contract,
        "what is the use of product type field in the product type form",
        "PRODUCT TYPE",
    )

    assert updated == contract


def test_module_overview_uses_document_order_within_topic_rank():
    contract = {"aspects": ["overview"]}
    overview = _doc("WAREHOUSE LOCATION", "warehouse location", "overview")
    overview.metadata.update({"page": 74, "chunk_index": 0, "total_chunks": 1})
    parent_header = _doc("WAREHOUSE LOCATION", "warehouse location", "header")
    parent_header.metadata.update({"page": 75, "chunk_index": 0, "total_chunks": 4})
    child_popup = _doc("WAREHOUSE LOCATION", "warehouse location", "header")
    child_popup.metadata.update({"page": 75, "chunk_index": 1, "total_chunks": 4})

    docs = [child_popup, overview, parent_header]
    docs.sort(key=lambda doc: (
        _document_topic_rank(
            "definition",
            False,
            ["field_info"],
            contract,
            doc.metadata["topic"],
        ),
        _document_order_key(doc),
    ))

    assert _module_level_overview_requested(contract)
    assert docs == [overview, parent_header, child_popup]


def test_broad_field_contract_adds_parent_overview_without_named_elements():
    promoted = _promote_broad_module_contract(
        {"aspects": ["fields"], "detail_level": "brief"},
        ["field_info"],
    )

    assert promoted["aspects"] == ["fields", "overview"]


def test_mixed_form_details_and_controls_retains_parent_overview():
    promoted = _promote_scoped_module_overview_contract(
        {
            "aspects": ["fields"],
            "detail_level": "brief",
            "requested_entities": [
                {
                    "name": "Create Quotation",
                    "entity_type": "button",
                    "evidence": "create quotation",
                },
                {
                    "name": "GST Enable",
                    "entity_type": "button",
                    "evidence": "gst enable buttons",
                },
            ],
        },
        (
            "give me details about the quotation enquiry form and give me "
            "detail about create quotation and gst enable buttons"
        ),
        "QUOTATION INQUIRY",
    )

    assert promoted["aspects"] == ["fields", "overview"]
    assert len(promoted["requested_entities"]) == 2


def test_mixed_form_details_and_controls_is_not_module_level_overview():
    contract = {
        "aspects": ["fields", "overview"],
        "detail_level": "brief",
        "requested_entities": [
            {"name": "GST Enable", "entity_type": "button"},
        ],
    }

    assert not _module_level_overview_requested(contract)
    assert _mixed_module_overview_requested(contract)


def test_explicit_module_named_field_does_not_become_scoped_overview():
    contract = {
        "aspects": ["fields"],
        "detail_level": "brief",
        "requested_entities": [{
            "name": "Product Type",
            "entity_type": "field",
            "evidence": "product type field",
        }],
    }

    promoted = _promote_scoped_module_overview_contract(
        contract,
        "give me details about product type field in the product type form",
        "PRODUCT TYPE",
    )

    assert promoted == contract


def test_module_overview_contract_broadens_definition_topic_hint():
    contract = {"aspects": ["fields", "overview"]}

    assert _topic_hint_for_answer_scope("definition", contract) == "informational"
    assert _context_doc_limit(
        _topic_hint_for_answer_scope("definition", contract),
        0,
    ) == _context_doc_limit("informational", 0)


def test_mixed_module_overview_contract_broadens_definition_topic_hint():
    contract = {
        "aspects": ["fields", "overview"],
        "requested_entities": [
            {"name": "GST Enable", "entity_type": "button"},
        ],
    }

    assert _topic_hint_for_answer_scope("definition", contract) == "informational"


def test_module_overview_catalog_context_includes_representative_elements():
    context = _module_overview_ui_element_context([
        _ui_doc("Save", "Saves the manual invoice record.", page=2),
        _ui_doc("Save", "Saves the manual invoice record.", page=3),
        _ui_doc("Save & Print", "Saves and prints the manual invoice.", page=2),
        _ui_doc("Distribution", "Opens distribution details.", page=2),
        _ui_doc("Invoice No", "Captures the manual invoice number.", page=3),
        _ui_doc("Net Total", "Displays the final invoice amount.", topic="footer", page=5),
    ])

    assert "Save: Saves the manual invoice record." in context
    assert context.count("Save:") == 1
    assert "Distribution: Opens distribution details." in context
    assert "Invoice No: Captures the manual invoice number." in context
    assert "Net Total: Displays the final invoice amount." in context


def test_specific_field_contract_keeps_definition_topic_hint():
    contract = {
        "aspects": ["fields"],
        "requested_entities": [{
            "name": "Manual Receipt No",
            "entity_type": "field",
            "evidence": "manual receipt no",
        }],
    }

    assert _topic_hint_for_answer_scope("definition", contract) == "definition"


def test_specific_field_contract_does_not_expand_to_form_overview():
    contract = {
        "aspects": ["fields"],
        "requested_entities": [{
            "name": "Tax ID",
            "entity_type": "field",
            "evidence": "tax id",
        }],
    }

    assert _promote_broad_module_contract(
        contract,
        ["field_info"],
    ) == contract


def test_visual_policy_does_not_attach_images_when_not_needed():
    image = _image_doc("screen-a")

    assert _select_images_for_visual_support(
        [image],
        {"aspects": ["purpose"], "visual_support": "none"},
        [],
    ) == []


def test_screen_navigation_action_contains_no_deployment_route():
    assert _screen_navigation_actions("  SALES   INVOICE  ") == [{
        "type": "erp_screen",
        "screen_name": "SALES INVOICE",
        "open_in": "new_tab",
    }]
    assert _screen_navigation_actions("** **SALES** **INVOICE** **") == [{
        "type": "erp_screen",
        "screen_name": "SALES INVOICE",
        "open_in": "new_tab",
    }]
    assert _screen_navigation_actions("") == []


def test_screen_navigation_action_uses_authoritative_menu_catalog():
    assert _screen_navigation_actions("CUSTOMER MASTER") == [{
        "type": "erp_screen",
        "screen_name": "CUSTOMER MASTER",
        "open_in": "new_tab",
        "menu_name": "Customer",
        "screen_aliases": ["Customer"],
    }]
    assert _screen_navigation_actions("** **UNIT OF MEASURE") == [{
        "type": "erp_screen",
        "screen_name": "UNIT OF MEASURE",
        "open_in": "new_tab",
        "menu_name": "Units Of Measure",
        "screen_aliases": ["Units Of Measure"],
    }]
    assert _screen_navigation_actions("DELIVERY NOTE SUMMARY") == [{
        "type": "erp_screen",
        "screen_name": "DELIVERY NOTE SUMMARY",
        "open_in": "new_tab",
        "menu_name": "Delivery Note-Inquiry",
        "screen_aliases": ["Delivery Note-Inquiry"],
    }]


def test_navigate_intent_prefers_live_screen_action_over_document_images():
    contract = _ground_answer_contract(
        {
            "aspects": ["overview"],
            "visual_support": "required",
            "visual_need": "explicit_visual_request",
            "visual_evidence": "show me that page",
            "screen_action": "open",
            "screen_evidence": "show me that page",
        },
        ["field_info", "navigate"],
        "explain the quotation form and show me that page",
    )

    assert "navigation" in contract["aspects"]
    assert contract["visual_support"] == "none"
    assert "permission-aware Open action" in _answer_contract_prompt_rules(contract)


def test_screen_navigation_action_preserves_index_derived_aliases():
    assert _screen_navigation_actions(
        "QUOTATION CREATION",
        ["quotation", "quotation", "QUOTATION CREATION"],
    ) == [{
        "type": "erp_screen",
        "screen_name": "QUOTATION CREATION",
        "open_in": "new_tab",
        "screen_aliases": ["quotation"],
    }]


def test_helpful_visual_is_not_repeated_in_followup_history():
    image = _image_doc("screen-a")
    contract = {"aspects": ["procedure"], "visual_support": "helpful"}

    assert _select_images_for_visual_support([image], contract, []) == [image]
    history = [{"q": "first", "a": "answer", "image_hashes": ["screen-a"]}]
    assert _shown_image_identities(history) == {"screen-a"}
    assert _select_images_for_visual_support([image], contract, history) == []


def test_required_visual_can_repeat_an_explicitly_requested_image():
    image = _image_doc("screen-a")
    history = [{"q": "first", "a": "answer", "image_hashes": ["screen-a"]}]

    assert _select_images_for_visual_support(
        [image],
        {"aspects": ["overview"], "visual_support": "required"},
        history,
    ) == [image]


def test_required_visual_returns_only_the_best_ranked_image():
    best = _image_doc("screen-best")
    alternatives = [_image_doc("screen-b"), _image_doc("screen-c")]

    assert _select_images_for_visual_support(
        [best, *alternatives],
        {"aspects": ["overview"], "visual_support": "required"},
        [],
    ) == [best]


def test_pdf_exchange_persists_rendered_image_identities():
    session = ConversationSession("visual-history")

    session.add_pdf_exchange(
        "show the form",
        "Form summary",
        "FORM",
        "overview",
        images=[{"content_hash": "screen-a", "path": "/pdf-images/a.png"}],
    )

    assert session.pdf_chat_history == [{
        "q": "show the form",
        "a": "Form summary",
        "section": "FORM",
        "topic": "overview",
        "seen_image_hashes": ["screen-a"],
    }]

    session.add_pdf_exchange("what is it used for", "Purpose summary")

    assert session.pdf_chat_history[-1]["seen_image_hashes"] == ["screen-a"]


def test_pdf_memory_retains_older_turns_beyond_recent_history_window():
    session = ConversationSession("long-pdf-history")
    for index in range(1, 9):
        session.add_pdf_exchange(
            f"question {index}",
            f"answer {index}",
            "QUOTATION INQUIRY",
            f"topic {index}",
        )

    assert len(session.pdf_chat_history) == 3
    assert session.pdf_chat_history[0]["q"] == "question 6"
    assert session.pdf_conversation_memory["total_turns"] == 8
    assert len(session.pdf_conversation_memory["documents"]) == 1

    context = _pdf_memory_context(
        session.pdf_conversation_memory,
        "QUOTATION INQUIRY",
        len(session.pdf_chat_history),
    )
    assert "question 5" in context
    assert "question 8" not in context


def test_pdf_memory_tracks_document_order_and_topic_switches():
    session = ConversationSession("pdf-document-trail")
    session.add_pdf_exchange("explain form A", "A overview", "FORM A", "overview")
    session.add_pdf_exchange("explain form B", "B overview", "FORM B", "overview")
    session.add_pdf_exchange("show fields", "A fields", "FORM A", "fields")

    memory = session.pdf_conversation_memory
    documents = {item["title"]: item for item in memory["documents"]}
    assert set(documents) == {"FORM A", "FORM B"}
    assert documents["FORM A"]["topics"] == ["overview", "fields"]
    assert [item["title"] for item in memory["document_trail"]] == [
        "FORM A",
        "FORM B",
        "FORM A",
    ]


def test_pdf_context_reset_can_preserve_or_erase_long_term_memory():
    session = ConversationSession("pdf-reset")
    session.add_pdf_exchange("explain form", "Overview", "FORM", "overview")

    session.clear_pdf_context(clear_memory=False)
    assert session.pdf_chat_history == []
    assert session.pdf_conversation_memory["total_turns"] == 1

    session.clear_pdf_context(clear_memory=True)
    assert session.pdf_conversation_memory == {}


def test_pdf_memory_survives_structured_session_serialization():
    session = ConversationSession("pdf-persistence-source")
    session.add_pdf_exchange("explain form", "Overview", "FORM", "overview")
    session.sync_context()

    restored = ConversationSession("pdf-persistence-target")
    restored.context = type(session.context).from_dict(session.context.to_dict())
    restored.hydrate_from_context()

    assert restored.pdf_conversation_memory == session.pdf_conversation_memory


def test_broad_family_query_does_not_choose_a_sibling_module():
    scored_docs = [
        (_doc("QUOTATION INQUIRY SUMMARY", "quotation inquiry"), 0.2),
        (_doc("QUOTATION REVISION SUMMARY", "quotation"), 0.3),
        (_doc("QUOTATION STATUS SUMMARY", "quotation status summary"), 0.4),
    ]

    selected = _service()._select_best_module_title("tell me about quotation", scored_docs)

    assert selected is None


def test_confident_parent_lock_accepts_a_single_evidence_chunk():
    target = _doc("RECEIVABLE INVOICE", "invoice", "overview")
    other = _doc("RECEIVABLE INVOICE SUMMARY", "invoice")

    locked = _service()._lock_to_module_title([(target, 0.2), (other, 0.3)], "RECEIVABLE INVOICE")

    assert locked == [(target, 0.2)]


def test_explicit_current_title_makes_local_pronoun_self_contained():
    service = _service_with_docs(
        _doc("SALES COMMISSION", "credit note", "overview"),
        _doc("AGED A/R", "proforma invoice", "overview"),
        _doc("INVOICE TRADING SUMMARY", "invoice"),
    )

    assert service.resolve_explicit_module_title(
        "what is the invoice trading summary and give me its step by step guide"
    ) == "INVOICE TRADING SUMMARY"
    assert service.resolve_explicit_module_title(
        "what is aged a/r and why is it used"
    ) == "AGED A/R"


def test_unresolved_pronoun_does_not_invent_a_current_module():
    service = _service_with_docs(
        _doc("SALES COMMISSION", "credit note", "overview"),
        _doc("AGED A/R", "proforma invoice", "overview"),
    )

    assert service.resolve_explicit_module_title("what is it used for") is None


def test_source_route_evidence_exposes_grounded_indexed_module(monkeypatch):
    service = _service_with_docs(
        _doc("CUSTOMER TRANSACTION REPORT", "customer transaction report"),
        _doc("CUSTOMER SALES REPORT", "customer sales report"),
    )
    service._available = True
    monkeypatch.setattr(
        service,
        "_workflow_candidates_for_request",
        lambda *_args, **_kwargs: [],
    )

    evidence = service.source_route_planning_evidence(
        "give me customer transaction report"
    )

    assert evidence["grounded_module"] == "CUSTOMER TRANSACTION REPORT"
    assert "CUSTOMER TRANSACTION REPORT" in evidence["module_candidates"]
    assert evidence["workflow_candidates"] == []


def test_source_route_evidence_includes_active_module_for_deictic_followup():
    service = _service_with_docs(
        _doc("QUOTATION INQUIRY", "quotation inquiry", "overview"),
        _doc("SALES INVOICE", "invoice", "overview"),
    )
    service._available = True
    service._workflow_candidates_for_request = lambda *_args, **_kwargs: []

    evidence = service.source_route_planning_evidence(
        "what is the use of customer name field in that",
        active_module_title="QUOTATION INQUIRY",
    )

    assert evidence["module_candidates"][0] == "QUOTATION INQUIRY"
    assert evidence["grounded_module"] is None


def test_explicit_module_resolution_tolerates_catalog_spelling_variant():
    service = _service_with_docs(
        _doc("QUOTATION INQUIRY", "quotation inquiry", "overview"),
        _doc("QUOTATION CREATION", "quotation", "overview"),
        _doc("QUOTATION REVISION SUMMARY", "quotation revision", "summary"),
    )

    assert (
        service.resolve_explicit_module_title(
            "what is the use of quotation enquiry form"
        )
        == "QUOTATION INQUIRY"
    )


def test_explicit_module_resolution_uses_scoped_form_alias_not_field_labels():
    service = _service_with_docs(
        _doc("QUOTATION CREATION", "quotation", "header"),
        _doc("CUSTOMER TYPE", "customer type", "header"),
        _doc("SALES ORDER", "order", "header"),
    )
    query = (
        "what is the use of quotation no customer name address id order type "
        "and gst enable buttons in the quotation form"
    )

    assert service.resolve_explicit_module_title(query) == "QUOTATION CREATION"
    assert service._plausible_module_mentions(query) == []


def test_scoped_form_alias_beats_requested_sibling_navigation_label():
    service = _service_with_docs(
        _doc("QUOTATION INQUIRY", "quotation inquiry", "overview"),
        _doc("QUOTATION CREATION", "quotation", "overview"),
        _doc("QUOTATION REVISION SUMMARY", "quotation revision", "summary"),
    )
    query = (
        "give me detail about the quotation form and what is the use of "
        "discount with nettotal and add new field and quotation enquiry button"
    )
    requested_entities = [
        {
            "name": "Discount With NetTotal",
            "entity_type": "button",
            "evidence": "discount with nettotal",
        },
        {
            "name": "Add New Field",
            "entity_type": "button",
            "evidence": "add new field",
        },
        {
            "name": "Quotation Enquiry Button",
            "entity_type": "button",
            "evidence": "quotation enquiry button",
        },
    ]

    assert service._resolve_module_from_scope_phrase(query) == "QUOTATION CREATION"
    assert service.resolve_explicit_module_title(query) == "QUOTATION CREATION"
    assert service._resolve_explicit_ui_module(
        query,
        "QUOTATION INQUIRY",
        requested_entities,
    ) == "QUOTATION CREATION"


def test_source_route_evidence_grounds_scoped_form_over_sibling_button_label():
    service = _service_with_docs(
        _doc("QUOTATION INQUIRY", "quotation inquiry", "overview"),
        _doc("QUOTATION CREATION", "quotation", "overview"),
        _doc("QUOTATION REVISION SUMMARY", "quotation revision", "summary"),
    )
    service._available = True
    service._workflow_routes = []

    evidence = service.source_route_planning_evidence(
        "give me detail about the quotation form and what is the use of "
        "discount with nettotal and add new field and quotation enquiry button"
    )

    assert evidence["grounded_module"] == "QUOTATION CREATION"


def test_scoped_form_prefers_entry_title_over_unmentioned_summary_alias():
    service = _service_with_docs(
        _doc("QUOTATION INQUIRY", "quotation inquiry", "overview"),
        _doc("QUOTATION CREATION", "quotation inquiry", "overview"),
        _doc("QUOTATION REVISION SUMMARY", "quotation", "summary"),
    )
    query = (
        "give me detail about the quotation form and what is the use of "
        "discount with nettotal and add new field and quotation enquiry button"
    )

    assert service._module_section_aliases()["quotation"] == [
        "QUOTATION REVISION SUMMARY"
    ]
    assert service._resolve_module_from_scope_phrase(query) == "QUOTATION CREATION"
    assert service.resolve_explicit_module_title(query) == "QUOTATION CREATION"


def test_exact_scoped_module_title_beats_section_alias_from_sibling():
    service = _service_with_docs(
        _doc("QUOTATION INQUIRY", "quotation inquiry", "overview"),
        _doc("QUOTATION CREATION", "quotation inquiry", "overview"),
        _doc("QUOTATION REVISION SUMMARY", "quotation", "summary"),
    )
    query = "give me detail about the quotation enquiry form"

    assert service._resolve_module_from_scope_phrase(query) == "QUOTATION INQUIRY"
    assert service.resolve_explicit_module_title(query) == "QUOTATION INQUIRY"


def test_source_route_evidence_current_scoped_title_beats_active_document():
    service = _service_with_docs(
        _doc("QUOTATION INQUIRY", "quotation inquiry", "overview"),
        _doc("QUOTATION CREATION", "quotation inquiry", "overview"),
        _doc("QUOTATION REVISION SUMMARY", "quotation", "summary"),
    )
    service._available = True

    evidence = service.source_route_planning_evidence(
        "give me detail about the quotation enquiry form",
        active_module_title="QUOTATION CREATION",
    )

    assert evidence["grounded_module"] == "QUOTATION INQUIRY"
    assert evidence["module_candidates"][0] == "QUOTATION CREATION"


def test_scoped_summary_phrase_keeps_matching_summary_module():
    service = _service_with_docs(
        _doc("QUOTATION CREATION", "quotation inquiry", "overview"),
        _doc("QUOTATION REVISION SUMMARY", "quotation", "summary"),
    )

    assert (
        service.resolve_explicit_module_title(
            "give me detail about the quotation revision summary form"
        )
        == "QUOTATION REVISION SUMMARY"
    )


def test_workflow_target_alias_resolves_to_scoped_entry_module():
    service = _service_with_docs(
        _doc("QUOTATION CREATION", "quotation inquiry", "overview"),
        _doc("QUOTATION REVISION SUMMARY", "quotation", "summary"),
    )

    assert service._canonical_workflow_target_title("Quotation") == (
        "QUOTATION CREATION"
    )
    assert service._workflow_targets_module(
        {"target": "Quotation"},
        "QUOTATION CREATION",
    )


def test_explicit_module_resolution_keeps_coherent_catalog_title():
    service = _service_with_docs(
        _doc("CUSTOMER TYPE", "customer type", "header"),
        _doc("CUSTOMER MASTER", "customer", "header"),
    )

    assert (
        service.resolve_explicit_module_title(
            "explain the customer type form"
        )
        == "CUSTOMER TYPE"
    )


def test_single_catalog_alias_remains_available_when_unambiguous():
    service = _service_with_docs(
        _doc("QUOTATION CREATION", "quotation", "overview"),
        _doc("SALES ORDER", "order", "overview"),
    )

    assert service._plausible_module_mentions(
        "explain the quotation form"
    ) == ["QUOTATION CREATION"]


def test_validated_menu_alias_resolves_customer_master_form():
    service = _service_with_docs(
        _doc("TAX", "tax", "overview"),
        _doc("CUSTOMER MASTER", "customer master", "overview"),
    )

    assert service._plausible_module_mentions(
        "give me the detail about the customer form",
        include_navigation_aliases=True,
    ) == ["CUSTOMER MASTER"]
    assert service._plausible_module_mentions(
        "give me the detail about the customer form"
    ) == []


def test_customer_field_label_does_not_resolve_customer_master():
    service = _service_with_docs(
        _doc("CUSTOMER MASTER", "customer master", "overview"),
        _doc("QUOTATION INQUIRY", "quotation inquiry", "header"),
    )

    assert service._plausible_module_mentions(
        "what is the use of customer name field in that"
    ) == []


def test_customer_form_alias_resolves_after_requested_controls_are_masked():
    service = _service_with_docs(
        _doc("CUSTOMER MASTER", "customer master", "overview"),
        _doc("CUSTOMER TYPE", "customer type", "overview"),
    )
    query = (
        "what is the use of add customer and add group button "
        "in the customer form"
    )
    requested_entities = [
        {
            "name": "Add Customer button",
            "entity_type": "button",
            "evidence": "add customer",
        },
        {
            "name": "Add Group button",
            "entity_type": "button",
            "evidence": "add group",
        },
    ]

    assert service._resolve_explicit_ui_module(
        query,
        service.resolve_explicit_module_title(query),
        requested_entities,
    ) == "CUSTOMER MASTER"


def test_customer_control_without_form_scope_does_not_select_customer_master():
    service = _service_with_docs(
        _doc("CUSTOMER MASTER", "customer master", "overview"),
        _doc("QUOTATION INQUIRY", "quotation inquiry", "overview"),
    )
    query = "what is the use of add customer button"
    requested_entities = [{
        "name": "Add Customer button",
        "entity_type": "button",
        "evidence": "add customer",
    }]

    assert service._resolve_explicit_ui_module(
        query,
        service.resolve_explicit_module_title(query),
        requested_entities,
    ) is None


def test_scoped_form_phrase_resolves_module_even_inside_control_label():
    service = _service_with_docs(
        _doc("WAREHOUSE LOCATION", "warehouse location", "overview"),
        _doc("PRODUCT CATEGORY", "product master", "header"),
    )
    query = (
        "what is the use of this add button in the product category form"
    )
    requested_entities = [{
        "name": "Add Product Category button",
        "entity_type": "button",
        "evidence": "add product category",
    }]

    assert service._resolve_explicit_ui_module(
        query,
        service.resolve_explicit_module_title(query),
        requested_entities,
    ) == "PRODUCT CATEGORY"


def test_control_label_without_form_scope_does_not_switch_module():
    service = _service_with_docs(
        _doc("WAREHOUSE LOCATION", "warehouse location", "overview"),
        _doc("PRODUCT CATEGORY", "product master", "header"),
    )
    query = "what is the use of add product category button"
    requested_entities = [{
        "name": "Add Product Category button",
        "entity_type": "button",
        "evidence": "add product category",
    }]

    assert service._resolve_explicit_ui_module(
        query,
        service.resolve_explicit_module_title(query),
        requested_entities,
    ) is None


def test_customer_form_with_controls_reaches_document_retrieval():
    customer_master = _doc(
        "CUSTOMER MASTER",
        "customer master",
        "header",
    )
    customer_master.page_content = """
[Module: CUSTOMER MASTER] [Topic: header]
- **Add Customer:** Opens the form to add a new customer record.
- **Add Group:** Creates or manages customer groups.
"""
    service = _service_with_docs(customer_master)
    service._available = True
    service._workflow_routes = []
    service._reranker = None
    search_calls = []
    service._hybrid_search = lambda query, **_kwargs: (
        search_calls.append(query) or []
    )
    query = (
        "what is the use of add customer and add group button "
        "in the customer form"
    )
    plan = {
        "planned_query": query,
        "intents": ["field_info"],
        "module": "CUSTOMER MASTER",
        "response_contract": {
            "aspects": ["fields"],
            "requested_entities": [
                {
                    "name": "Add Customer button",
                    "entity_type": "button",
                    "evidence": "add customer",
                },
                {
                    "name": "Add Group button",
                    "entity_type": "button",
                    "evidence": "add group",
                },
            ],
        },
        "_candidate_modules": ["CUSTOMER MASTER"],
        "_candidate_workflow_ids": [],
    }

    result = service.query(query, request_plan=plan)

    assert search_calls == [query]
    assert result["type"] != "clarification"


def test_response_module_prefers_authoritative_resolution_over_first_chunk():
    assert _response_module_title(
        "SALES ORDER",
        "SALES ORDER",
        None,
        "QUOTATION CREATION",
        "quotation",
    ) == "SALES ORDER"


def test_precomputed_pdf_turn_reuses_active_module_without_llm():
    service = _service_with_docs(
        _doc("QUOTATION INQUIRY", "quotation inquiry", "overview"),
    )
    plan = {
        "planned_query": "what is the use of customer name field in that",
        "module": "QUOTATION INQUIRY",
    }

    result = service.resolve_precomputed_pdf_turn(
        "what is the use of customer name field in that",
        plan,
        active_document_title="QUOTATION INQUIRY",
    )

    assert result == {
        "relation": "pdf_followup",
        "standalone_query": (
            "what is the use of customer name field in that"
        ),
        "force_section": "QUOTATION INQUIRY",
    }


def test_precomputed_pdf_turn_preserves_explicit_document_shift():
    service = _service_with_docs(
        _doc("QUOTATION INQUIRY", "quotation inquiry", "overview"),
        _doc("SALES INVOICE", "invoice", "overview"),
    )
    plan = {
        "planned_query": "explain the sales invoice form",
        "module": "SALES INVOICE",
    }

    result = service.resolve_precomputed_pdf_turn(
        "explain the sales invoice form",
        plan,
        active_document_title="QUOTATION INQUIRY",
    )

    assert result["relation"] == "pdf_new"
    assert result["force_section"] == "SALES INVOICE"


def test_precomputed_pdf_turn_accepts_unique_validated_menu_alias_shift():
    service = _service_with_docs(
        _doc("TAX", "tax", "overview"),
        _doc("CUSTOMER MASTER", "customer master", "overview"),
    )
    query = "give me the detail about the customer form"
    plan = {
        "planned_query": query,
        "module": "CUSTOMER MASTER",
        "intents": ["field_info"],
        "response_contract": {"aspects": ["fields"]},
    }

    result = service.resolve_precomputed_pdf_turn(
        query,
        plan,
        active_document_title="TAX",
    )

    assert result["relation"] == "pdf_new"
    assert result["force_section"] == "CUSTOMER MASTER"


def test_precomputed_pdf_turn_accepts_form_alias_outside_requested_controls():
    service = _service_with_docs(
        _doc("SALES RETURN", "sales return", "overview"),
        _doc("CUSTOMER MASTER", "customer master", "overview"),
    )
    query = (
        "what is the use of add customer and add group button "
        "in the customer form"
    )
    plan = {
        "planned_query": query,
        "module": "CUSTOMER MASTER",
        "intents": ["field_info"],
        "response_contract": {
            "aspects": ["fields"],
            "requested_entities": [
                {
                    "name": "Add Customer button",
                    "entity_type": "button",
                    "evidence": "add customer",
                },
                {
                    "name": "Add Group button",
                    "entity_type": "button",
                    "evidence": "add group",
                },
            ],
        },
    }

    result = service.resolve_precomputed_pdf_turn(
        query,
        plan,
        active_document_title="SALES RETURN",
    )

    assert result == {
        "relation": "pdf_new",
        "standalone_query": query,
        "force_section": "CUSTOMER MASTER",
    }


def test_precomputed_pdf_turn_accepts_scoped_form_phrase_inside_control_label():
    service = _service_with_docs(
        _doc("WAREHOUSE LOCATION", "warehouse location", "overview"),
        _doc("PRODUCT CATEGORY", "product master", "header"),
    )
    query = (
        "what is the use of this add button in the product category form"
    )
    plan = {
        "planned_query": query,
        "module": "PRODUCT CATEGORY",
        "intents": ["field_info"],
        "response_contract": {
            "aspects": ["fields"],
            "requested_entities": [{
                "name": "Add Product Category button",
                "entity_type": "button",
                "evidence": "add product category",
            }],
        },
    }

    result = service.resolve_precomputed_pdf_turn(
        query,
        plan,
        active_document_title="WAREHOUSE LOCATION",
    )

    assert result == {
        "relation": "pdf_new",
        "standalone_query": query,
        "force_section": "PRODUCT CATEGORY",
    }


def test_precomputed_pdf_turn_does_not_use_menu_alias_inside_field_label():
    service = _service_with_docs(
        _doc("CUSTOMER MASTER", "customer master", "overview"),
        _doc("QUOTATION INQUIRY", "quotation inquiry", "header"),
    )
    query = "what is the use of customer name field in that"
    plan = {
        "planned_query": query,
        "module": "CUSTOMER MASTER",
        "intents": ["field_info"],
        "response_contract": {
            "aspects": ["fields"],
            "requested_entities": [{
                "name": "Customer Name",
                "entity_type": "field",
                "evidence": "customer name",
            }],
        },
    }

    result = service.resolve_precomputed_pdf_turn(
        query,
        plan,
        active_document_title="QUOTATION INQUIRY",
    )

    assert result["relation"] == "pdf_followup"
    assert result["force_section"] == "QUOTATION INQUIRY"


def test_precomputed_pdf_turn_rejects_ungrounded_field_name_module_switch():
    service = _service_with_docs(
        _doc("QUOTATION INQUIRY", "quotation inquiry", "header"),
        _doc("DELIVERY NOTE", "delivery note", "header"),
    )
    plan = {
        "planned_query": (
            "what is the use of delivery date validity job type sitename "
            "file no fields in that"
        ),
        "module": "DELIVERY NOTE",
    }

    result = service.resolve_precomputed_pdf_turn(
        plan["planned_query"],
        plan,
        active_document_title="QUOTATION INQUIRY",
    )

    assert result["relation"] == "pdf_followup"
    assert result["force_section"] == "QUOTATION INQUIRY"
    assert result["standalone_query"] == plan["planned_query"]


def test_precomputed_pdf_turn_keeps_control_labels_in_active_delivery_note():
    service = _service_with_docs(
        _doc("DELIVERY NOTE", "delivery note", "header"),
        _doc("SALES ORDER", "sales order", "header"),
        _doc("SALES INVOICE", "sales invoice", "header"),
    )
    query = (
        "what is the use of distribution sales order and sales invoice "
        "button in that"
    )
    plan = {
        "planned_query": query,
        "module": "SALES ORDER",
        "intents": ["field_info"],
        "response_contract": {
            "aspects": ["fields"],
            "requested_entities": [
                {
                    "name": "Distribution",
                    "entity_type": "button",
                    "evidence": "distribution",
                },
                {
                    "name": "Sales Order button",
                    "entity_type": "button",
                    "evidence": "sales order",
                },
                {
                    "name": "Sales Invoice button",
                    "entity_type": "button",
                    "evidence": "sales invoice button",
                },
            ],
        },
    }

    result = service.resolve_precomputed_pdf_turn(
        query,
        plan,
        active_document_title="DELIVERY NOTE",
    )

    assert result["relation"] == "pdf_followup"
    assert result["force_section"] == "DELIVERY NOTE"


def test_current_form_scope_replaces_stale_forced_scope_before_retrieval():
    customer_master = _doc(
        "CUSTOMER MASTER",
        "customer master",
        "header",
    )
    customer_master.page_content = """
[Module: CUSTOMER MASTER] [Topic: header]
- **Add Customer:** Opens the form to add a new customer record.
- **Add Group:** Creates or manages customer groups.
"""
    service = _service_with_docs(
        _doc("SALES RETURN", "sales return", "overview"),
        customer_master,
    )
    service._available = True
    service._workflow_routes = []
    service._reranker = None
    search_calls = []
    service._hybrid_search = lambda query, **_kwargs: (
        search_calls.append(query) or []
    )
    query = (
        "what is the use of add customer and add group button "
        "in the customer form"
    )
    plan = {
        "planned_query": query,
        "intents": ["field_info"],
        "module": "CUSTOMER MASTER",
        "response_contract": {
            "aspects": ["fields"],
            "requested_entities": [
                {
                    "name": "Add Customer button",
                    "entity_type": "button",
                    "evidence": "add customer",
                },
                {
                    "name": "Add Group button",
                    "entity_type": "button",
                    "evidence": "add group",
                },
            ],
        },
        "_candidate_modules": ["CUSTOMER MASTER"],
        "_candidate_workflow_ids": [],
    }

    result = service.query(
        query,
        force_section="SALES RETURN",
        request_plan=plan,
    )

    assert result["type"] == "pdf"
    assert search_calls == [
        (
            "what is the use of add customer and add group button "
            "in the customer form (active documentation: CUSTOMER MASTER)"
        )
    ]


def test_current_form_scope_beats_requested_control_module_labels():
    delivery_note = _doc(
        "DELIVERY NOTE",
        "delivery note",
        "header",
    )
    delivery_note.page_content = """
[Module: DELIVERY NOTE] [Topic: header]
- **Sales Order:** Copies or links sales order details into the delivery note.
- **Sales Invoice:** Opens the sales invoice workflow from the delivery note.
- **Vehicle No:** Captures vehicle details for dispatch tracking.
- **Order Type:** Selects the order/source type for the delivery note.
"""
    service = _service_with_docs(
        delivery_note,
        _doc("SALES ORDER", "sales order", "header"),
        _doc("SALES INVOICE", "sales invoice", "header"),
    )
    service._available = True
    service._workflow_routes = []
    service._reranker = None
    search_calls = []
    service._hybrid_search = lambda query, **_kwargs: (
        search_calls.append(query) or []
    )
    query = (
        "give me details about the delivery note form and what is the use of "
        "sales invoice and sales order and vehicle no and order type"
    )
    plan = {
        "planned_query": query,
        "intents": ["field_info"],
        "module": "DELIVERY NOTE",
        "response_contract": {
            "aspects": ["fields"],
            "requested_entities": [
                {
                    "name": "Sales Invoice",
                    "entity_type": "button",
                    "evidence": "sales invoice",
                },
                {
                    "name": "Sales Order",
                    "entity_type": "button",
                    "evidence": "sales order",
                },
                {
                    "name": "vehicle no",
                    "entity_type": "field",
                    "evidence": "vehicle no",
                },
                {
                    "name": "order type",
                    "entity_type": "field",
                    "evidence": "order type",
                },
            ],
        },
        "_candidate_modules": ["DELIVERY NOTE", "SALES ORDER", "SALES INVOICE"],
        "_candidate_workflow_ids": [],
    }

    result = service.query(
        query,
        force_section="DELIVERY NOTE",
        request_plan=plan,
    )

    assert result["type"] == "pdf"
    assert search_calls == [
        (
            "give me details about the delivery note form and what is the use of "
            "sales invoice and sales order and vehicle no and order type"
        )
    ]


def test_precomputed_pdf_turn_accepts_validated_workflow_target_switch():
    service = _service_with_docs(
        _doc("QUOTATION INQUIRY", "quotation inquiry", "overview"),
        _doc("SALES INVOICE", "sales invoice", "guide"),
    )
    route = {
        "route_id": "invoice-from-enquiry",
        "target": "SALES INVOICE",
        "source": "QUOTATION INQUIRY",
        "button": "Enquiry",
        "action": "copy",
    }
    service._workflow_routes = [route]
    query = "how to create sales invoice from quotation inquiry"
    plan = {
        "planned_query": query,
        "module": "SALES INVOICE",
        "_candidate_workflow_ids": ["invoice-from-enquiry"],
        "workflow": {
            "is_workflow": True,
            "route_id": "invoice-from-enquiry",
            "confidence": 0.98,
            "target_evidence": "sales invoice",
            "source_evidence": "quotation inquiry",
        },
    }

    result = service.resolve_precomputed_pdf_turn(
        query,
        plan,
        active_document_title="QUOTATION INQUIRY",
    )

    assert result["relation"] == "pdf_new"
    assert result["force_section"] == "SALES INVOICE"


def test_pdf_turn_resolver_reserves_answer_call_at_budget(monkeypatch):
    service = _service_with_docs(
        _doc("QUOTATION INQUIRY", "quotation inquiry", "overview"),
    )
    service._groq_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **_kwargs: (_ for _ in ()).throw(
                    AssertionError("continuity LLM should not be called")
                )
            )
        )
    )
    monkeypatch.setattr(
        "pipeline.pdf_rag.get_query_token_data",
        lambda: {"llm_calls": 1},
    )

    result = service.resolve_pdf_turn(
        "what is the use of quotation enquiry form",
        {
            "last_pdf_query": "explain quotation inquiry",
            "last_pdf_section": "QUOTATION INQUIRY",
        },
    )

    assert result["relation"] == "pdf_followup"
    assert "QUOTATION INQUIRY" in result["standalone_query"]


def test_answer_revision_does_not_exceed_pdf_llm_call_budget(monkeypatch):
    service = _service()
    service._groq_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **_kwargs: (_ for _ in ()).throw(
                    AssertionError("deduplication LLM should not be called")
                )
            )
        )
    )
    monkeypatch.setattr(
        "pipeline.pdf_rag.get_query_token_data",
        lambda: {"llm_calls": 2},
    )
    answer = (
        "The Customer Name field identifies the customer for the quotation."
    )

    assert service._deduplicate_answer_semantics(answer) == answer


def test_pdf_turn_resolver_keeps_related_control_question_in_prior_form(monkeypatch):
    captured = {}
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=(
            '{"relation":"pdf_followup","standalone_query":'
            '"In the Sales Return form, what is the Trading Invoice button used for?"}'
        )))]
    )

    def create(**kwargs):
        captured.update(kwargs)
        return response

    service = _service()
    service._groq_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    monkeypatch.setattr("utils.token_tracker.update_token_counts", lambda *_args, **_kwargs: None)

    result = service.resolve_pdf_turn(
        "what is the use of trading invoice button in that",
        {
            "last_pdf_query": "explain the Sales Return form and how to create it",
            "last_pdf_section": "SALES RETURN",
            "pdf_chat_history": [{
                "q": "explain the Sales Return form and how to create it",
                "a": "The Sales Return form records customer returns.",
            }],
            "pdf_conversation_memory": {
                "version": 1,
                "total_turns": 6,
                "active_document": "SALES RETURN",
                "active_topic": "overview",
                "document_trail": [
                    {"turn": 1, "title": "SALES INVOICE", "topic": "overview"},
                    {"turn": 4, "title": "SALES RETURN", "topic": "overview"},
                ],
                "documents": [{
                    "title": "SALES INVOICE",
                    "topics": ["overview"],
                    "first_seen_turn": 1,
                    "last_seen_turn": 2,
                    "last_question": "explain sales invoice",
                    "answer_summary": "Sales Invoice overview.",
                }],
            },
        },
    )

    assert result["relation"] == "pdf_followup"
    assert "Sales Return form" in result["standalone_query"]
    assert "Trading Invoice button" in result["standalone_query"]
    assert "previous_section" in captured["messages"][1]["content"]
    assert "older_documentation_memory" in captured["messages"][1]["content"]
    assert "SALES INVOICE" in captured["messages"][1]["content"]


def test_pdf_turn_resolver_can_identify_new_documentation_topic(monkeypatch):
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=(
            '{"relation":"pdf_new","standalone_query":"How do I create a Credit Note?"}'
        )))]
    )
    service = _service()
    service._groq_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=lambda **_kwargs: response)
        )
    )
    monkeypatch.setattr("utils.token_tracker.update_token_counts", lambda *_args, **_kwargs: None)

    result = service.resolve_pdf_turn(
        "how do I create a credit note",
        {"last_pdf_query": "how to create a sales return", "last_pdf_section": "SALES RETURN"},
    )

    assert result == {
        "relation": "pdf_new",
        "standalone_query": "How do I create a Credit Note?",
    }


def test_explicit_document_title_overrides_incorrect_followup_classification():
    invoice_trading = _doc("INVOICE TRADING SUMMARY", "invoice", "summary")
    receivable = _doc("RECEIVABLE INVOICE SUMMARY", "invoice", "summary")
    service = _service_with_docs(invoice_trading, receivable)
    service._workflow_routes = []
    service._module_title_inventory = None

    result = service.resolve_pdf_turn(
        "explain me about the receivable invoice summary",
        {
            "last_pdf_query": "explain me about the invoice trading summary form",
            "last_pdf_section": "INVOICE TRADING SUMMARY",
        },
    )

    assert result == {
        "relation": "pdf_new",
        "standalone_query": "explain me about the receivable invoice summary",
    }


def test_ambiguous_new_catalog_titles_do_not_inherit_active_document():
    service = _service_with_docs(
        _doc("RECEIVABLE INVOICE", "invoice", "overview"),
        _doc("QUOTATION INQUIRY SUMMARY", "quotation inquiry", "summary"),
        _doc("INVOICE SUMMARY - ALL", "invoice", "summary"),
    )
    service._workflow_routes = []
    service._module_title_inventory = None

    result = service.resolve_pdf_turn(
        "explain me about the inquiry summary all",
        {
            "last_pdf_query": "how to create receivable invoices",
            "last_pdf_section": "RECEIVABLE INVOICE",
        },
    )

    assert result["relation"] in {"pdf_new", "unknown"}
    assert result["relation"] != "pdf_followup"
    assert result["standalone_query"] == (
        "explain me about the inquiry summary all"
    )
    assert "force_section" not in result


def test_indexed_section_alias_can_identify_a_new_visible_form_name():
    service = _service_with_docs(
        _doc("ORDER REQUEST SUMMARY", "order request", "summary"),
        _doc("ORDER CREATION", "order", "overview"),
        _doc("ORDER REVISION SUMMARY", "order", "summary"),
    )
    service._workflow_routes = []
    service._module_title_inventory = None

    result = service.resolve_pdf_turn(
        "explain me about the order form",
        {
            "last_pdf_query": "explain the order request summary",
            "last_pdf_section": "ORDER REQUEST SUMMARY",
        },
    )

    assert result == {
        "relation": "pdf_new",
        "standalone_query": "explain me about the order form",
    }


def test_explicit_summary_document_replaces_stale_parent_scope():
    service = _service_with_docs(
        _doc("REQUEST", "request", "overview"),
        _doc("REQUEST SUMMARY", "request", "summary"),
    )
    service._workflow_routes = []
    service._module_title_inventory = None

    selected = service._effective_forced_module_title(
        "REQUEST summary tab and steps",
        "REQUEST",
        "REQUEST SUMMARY",
    )

    assert selected == "REQUEST SUMMARY"


def test_workflow_control_reference_does_not_replace_active_target_scope():
    service = _service_with_docs(
        _doc("TARGET DOCUMENT", "target document", "overview"),
        _doc("SOURCE DOCUMENT", "source document", "overview"),
    )
    service._module_title_inventory = None
    service._workflow_routes = [{
        "target": "Target Document",
        "source": "Source Document",
        "button": "Source Document",
    }]

    selected = service._effective_forced_module_title(
        "what is the Source Document button used for",
        "TARGET DOCUMENT",
        "SOURCE DOCUMENT",
    )

    assert selected == "TARGET DOCUMENT"


def test_scoped_active_document_is_not_replaced_by_control_name_overlap():
    service = _service_with_docs(
        _doc("SALES RETURN", "sales return", "overview"),
        _doc("SALES COMMISSION", "sales commission", "overview"),
    )
    service._module_title_inventory = None

    selected = service._effective_forced_module_title(
        (
            "what is commission considerable used for "
            "(active documentation: SALES RETURN)"
        ),
        "SALES RETURN",
        "SALES COMMISSION",
    )

    assert selected == "SALES RETURN"


def test_indexed_workflow_control_name_can_remain_in_active_form(monkeypatch):
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=(
            '{"relation":"pdf_followup","standalone_query":'
            '"What is the Trading Invoice button used for in Sales Return?"}'
        )))]
    )
    sales_return = _doc("SALES RETURN", "sales return", "overview")
    trading_invoice = _doc("TRADING INVOICE", "invoice", "overview")
    service = _service_with_docs(sales_return, trading_invoice)
    service._module_title_inventory = None
    service._workflow_routes = [{
        "target": "Sales Return",
        "source": "Trading Invoice",
        "button": "Trading Invoice",
    }]
    service._groq_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=lambda **_kwargs: response)
        )
    )
    monkeypatch.setattr("utils.token_tracker.update_token_counts", lambda *_args, **_kwargs: None)

    result = service.resolve_pdf_turn(
        "what is the use of trading invoice button in that",
        {
            "last_pdf_query": "explain the Sales Return form",
            "last_pdf_section": "SALES RETURN",
        },
    )

    assert result["relation"] == "pdf_followup"
    assert "Sales Return" in result["standalone_query"]


def test_pdf_followup_preserves_exact_active_document_title(monkeypatch):
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=(
            '{"relation":"pdf_followup","standalone_query":"creating a delivery note"}'
        )))]
    )
    service = _service()
    service._groq_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=lambda **_kwargs: response)
        )
    )
    monkeypatch.setattr("utils.token_tracker.update_token_counts", lambda *_args, **_kwargs: None)

    result = service.resolve_pdf_turn(
        "give me steps to create this",
        {
            "last_pdf_query": "delivery note summary",
            "last_pdf_section": "DELIVERY NOTE SUMMARY",
        },
    )

    assert result == {
        "relation": "pdf_followup",
        "standalone_query": (
            "creating a delivery note "
            "(active documentation: DELIVERY NOTE SUMMARY)"
        ),
    }


def test_scope_followup_query_does_not_duplicate_existing_exact_title():
    query = "steps for DELIVERY NOTE SUMMARY"

    assert _scope_followup_query(query, "DELIVERY NOTE SUMMARY") == query


def test_resolved_workflow_target_replaces_stale_active_document():
    relation, standalone = PDFRAGService._reconcile_pdf_turn_document(
        "create target record from source request",
        "pdf_followup",
        "OLD DOCUMENT - create target record from source request",
        "OLD DOCUMENT",
        "TARGET RECORD",
        [{"target": "TARGET RECORD", "source": "SOURCE REQUEST"}],
    )

    assert relation == "pdf_new"
    assert standalone == "create target record from source request"


def test_semantic_repetition_detector_is_content_agnostic():
    class FakeEmbeddings:
        def embed_documents(self, texts):
            assert len(texts) == 3
            return [
                [1.0, 0.0, 0.0],
                [0.99, 0.01, 0.0],
                [0.0, 1.0, 0.0],
            ]

    answer = (
        "This transaction form records returned customer goods and updates the related financial and stock records.\n\n"
        "The purpose of this transaction form is to record goods returned by customers and update inventory and accounts.\n\n"
        "The header contains customer, date, location, reference, remarks, and document number fields for traceability."
    )

    repeated = _semantic_repetition_pairs(answer, FakeEmbeddings(), threshold=0.9)

    assert len(repeated) == 1
    assert repeated[0][:2] == (0, 1)


def test_ui_element_answer_drops_prose_repeated_by_structured_list():
    answer = (
        "The Add Customer button opens a new customer record. "
        "The Add Group button manages customer groups.\n\n"
        "- **Add Customer:** Opens a new customer record.\n"
        "- **Add Group:** Creates or manages customer groups."
    )
    coverage = [
        {
            "name": "Add Customer button",
            "status": "supported",
            "matched_name": "Add Customer",
            "matched_names": ["Add Customer"],
        },
        {
            "name": "Add Group button",
            "status": "supported",
            "matched_name": "Add Group",
            "matched_names": ["Add Group"],
        },
    ]

    assert _deduplicate_ui_element_answer(answer, coverage) == (
        "- **Add Customer:** Opens a new customer record.\n"
        "- **Add Group:** Creates or manages customer groups."
    )


def test_ui_element_answer_keeps_non_repeated_introductory_context():
    answer = (
        "These controls manage customer setup.\n\n"
        "- **Add Customer:** Opens a new customer record.\n"
        "- **Add Group:** Creates or manages customer groups."
    )
    coverage = [
        {
            "name": "Add Customer",
            "status": "supported",
            "matched_name": "Add Customer",
        },
        {
            "name": "Add Group",
            "status": "supported",
            "matched_name": "Add Group",
        },
    ]

    assert _deduplicate_ui_element_answer(answer, coverage) == answer


def test_ui_element_answer_drops_alias_only_tail_block():
    answer = (
        "The Discount With Gross Total button applies or recalculates the "
        "overall discount against the gross total.\n\n"
        "Discount With Gross Total\n"
        "Discount With G.Total"
    )
    coverage = [{
        "name": "Discount With G.Total button",
        "status": "supported",
        "matched_name": "Discount With Gross Total / Discount With G.Total",
        "matched_names": [
            "Discount With Gross Total",
            "Discount With G.Total",
        ],
    }]

    assert _deduplicate_ui_element_answer(answer, coverage) == (
        "The Discount With Gross Total button applies or recalculates the "
        "overall discount against the gross total."
    )


def test_resolver_preserves_multiple_answer_intents(monkeypatch):
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=(
            '{"intents": ["field_info", "navigate"], '
            '"module": "INVOICE TRADING SUMMARY"}'
        )))]
    )
    completions = SimpleNamespace(create=lambda **_kwargs: response)
    service = _service()
    service._groq_client = SimpleNamespace(
        chat=SimpleNamespace(completions=completions)
    )
    monkeypatch.setattr("utils.token_tracker.update_token_counts", lambda *_args, **_kwargs: None)

    intents, module = service.resolve_intent_and_module(
        "what is invoice trading summary and give me its step by step guide",
        ["INVOICE TRADING SUMMARY", "INVOICE SUMMARY - ALL"],
    )

    assert intents == ["field_info", "navigate"]
    assert module == "INVOICE TRADING SUMMARY"


def test_resolver_returns_query_derived_response_contract(monkeypatch):
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=(
            '{"intents":["field_info"],'
            '"module":"CUSTOMER TRANSACTION REPORT",'
            '"response_contract":{"aspects":["overview","fields"],'
            '"detail_level":"brief","visual_support":"none"}}'
        )))]
    )
    service = _service()
    service._groq_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=lambda **_kwargs: response)
        )
    )
    monkeypatch.setattr("utils.token_tracker.update_token_counts", lambda *_args, **_kwargs: None)

    intents, module, contract = service.resolve_documentation_request(
        "give me details about the customer transaction report form",
        ["CUSTOMER TRANSACTION REPORT"],
    )

    assert intents == ["field_info"]
    assert module == "CUSTOMER TRANSACTION REPORT"
    assert contract == {
        "aspects": ["overview", "fields"],
        "detail_level": "brief",
        "visual_support": "none",
    }


def test_workflow_gate_skips_target_only_request():
    route = {
        "target": "Confirmed Booking",
        "target_section": "booking",
        "source": "Accepted Proposal",
        "button": "Import Proposal",
        "action": "Populate Confirmed Booking using Accepted Proposal",
    }
    route["route_id"] = workflow_route_id(route)
    service = _service()
    service._workflow_routes = [route]

    candidates = service._workflow_candidates_for_request(
        "explain the confirmed booking form",
        [],
        ["CONFIRMED BOOKING"],
    )

    assert candidates == []


def test_workflow_gate_keeps_explicit_source_and_target_roles():
    route = {
        "target": "Confirmed Booking",
        "target_section": "booking",
        "source": "Accepted Proposal",
        "button": "Import Proposal",
        "action": "Populate Confirmed Booking using Accepted Proposal",
    }
    route["route_id"] = workflow_route_id(route)
    service = _service()
    service._workflow_routes = [route]

    candidates = service._workflow_candidates_for_request(
        "create confirmed booking from accepted proposal",
        [],
        ["CONFIRMED BOOKING", "ACCEPTED PROPOSAL"],
    )

    assert [candidate["route_id"] for candidate in candidates] == [route["route_id"]]


def test_workflow_gate_preserves_semantically_retrieved_paraphrase():
    route = {
        "target": "Confirmed Booking",
        "target_section": "booking",
        "source": "Accepted Proposal",
        "button": "Import Proposal",
        "action": "Populate Confirmed Booking using Accepted Proposal",
    }
    route["route_id"] = workflow_route_id(route)
    workflow_doc = _doc("CONFIRMED BOOKING", "booking", "guide")
    workflow_doc.metadata["semantic_workflow"] = True
    workflow_doc.metadata["workflow_routes"] = serialize_workflow_routes([route])
    service = _service()
    service._workflow_routes = [route]

    candidates = service._workflow_candidates_for_request(
        "turn the approved offer into the final reservation",
        [(workflow_doc, 0.1)],
        ["CONFIRMED BOOKING"],
    )

    assert [candidate["route_id"] for candidate in candidates] == [route["route_id"]]


def test_combined_documentation_resolver_selects_workflow_in_one_call():
    route = {
        "target": "Confirmed Booking",
        "target_section": "booking",
        "source": "Accepted Proposal",
        "button": "Import Proposal",
        "action": "Populate Confirmed Booking using Accepted Proposal",
    }
    route["route_id"] = workflow_route_id(route)
    calls = []
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=(
            '{"intents":["create"],"module":"CONFIRMED BOOKING",'
            '"response_contract":{"aspects":["procedure"],'
            '"detail_level":"brief","visual_support":"none"},'
            '"workflow":{"is_workflow":true,"route_id":"' + route["route_id"] + '",'
            '"confidence":0.96,"target_evidence":"confirmed booking",'
            '"source_evidence":"accepted proposal"}}'
        )))]
    )

    def create(**kwargs):
        calls.append(kwargs)
        return response

    service = _service()
    service._groq_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )

    intents, module, contract, selected, status = (
        service._resolve_documentation_request_with_workflow(
            "create confirmed booking from accepted proposal",
            ["CONFIRMED BOOKING", "ACCEPTED PROPOSAL"],
            [route],
        )
    )

    assert len(calls) == 1
    assert intents == ["create"]
    assert module == "CONFIRMED BOOKING"
    assert contract["aspects"] == ["procedure"]
    assert selected["route_id"] == route["route_id"]
    assert status == "matched"


def test_precomputed_source_plan_reuses_module_intent_and_workflow_without_llm():
    route = {
        "target": "Confirmed Booking",
        "target_section": "booking",
        "source": "Accepted Proposal",
        "button": "Import Proposal",
        "action": "Populate Confirmed Booking using Accepted Proposal",
    }
    route["route_id"] = workflow_route_id(route)
    service = _service_with_docs(
        _doc("CONFIRMED BOOKING", "booking", "guide"),
        _doc("ACCEPTED PROPOSAL", "proposal", "overview"),
    )
    service._module_title_inventory = None
    service._workflow_routes = [route]
    plan = {
        "planned_query": "create confirmed booking from accepted proposal",
        "intents": ["create"],
        "module": "CONFIRMED BOOKING",
        "response_contract": {
            "aspects": ["procedure"],
            "detail_level": "brief",
            "visual_support": "none",
        },
        "workflow": {
            "is_workflow": True,
            "route_id": route["route_id"],
            "confidence": 0.96,
            "target_evidence": "confirmed booking",
            "source_evidence": "accepted proposal",
        },
        "_candidate_modules": [
            "CONFIRMED BOOKING",
            "ACCEPTED PROPOSAL",
        ],
        "_candidate_workflow_ids": [route["route_id"]],
    }

    intents, module, contract, selected, status = (
        service._resolve_precomputed_documentation_request(
            "create confirmed booking from accepted proposal",
            plan,
        )
    )

    assert intents == ["create"]
    assert module == "CONFIRMED BOOKING"
    assert contract["aspects"] == ["procedure"]
    assert selected["route_id"] == route["route_id"]
    assert status == "matched"


def test_precomputed_source_plan_is_rejected_after_query_rewrite():
    service = _service_with_docs(
        _doc("PRODUCT OFFER", "product offer", "overview"),
    )
    service._module_title_inventory = None
    service._workflow_routes = []
    plan = {
        "planned_query": "explain product offer",
        "intents": ["field_info"],
        "module": "PRODUCT OFFER",
        "response_contract": {"aspects": ["overview"]},
        "_candidate_modules": ["PRODUCT OFFER"],
        "_candidate_workflow_ids": [],
    }

    assert service._resolve_precomputed_documentation_request(
        "explain product offer summary",
        plan,
    ) is None


def test_module_candidates_include_catalog_title_missing_from_reranker():
    inquiry = _doc("QUOTATION INQUIRY", "quotation inquiry", "overview")
    creation = _doc("QUOTATION CREATION", "quotation", "guide")
    service = _service_with_docs(inquiry, creation)
    service._module_title_inventory = None

    candidates = service._module_resolver_candidates(
        "explain the quotation enquiry form and steps to create it",
        [(creation, 0.2)],
    )

    assert "QUOTATION INQUIRY" in candidates
    assert "QUOTATION CREATION" in candidates


def test_selected_catalog_module_hydrates_only_its_own_evidence():
    inquiry_overview = _doc("QUOTATION INQUIRY", "quotation inquiry", "overview")
    inquiry_guide = _doc("QUOTATION INQUIRY", "quotation inquiry", "guide")
    creation = _doc("QUOTATION CREATION", "quotation", "guide")
    service = _service_with_docs(inquiry_overview, inquiry_guide, creation)

    hydrated = service._hydrate_module_evidence("QUOTATION INQUIRY")

    assert [doc for doc, _score in hydrated] == [inquiry_overview, inquiry_guide]


def test_module_hydration_preserves_request_ranked_chunk_before_document_order():
    inquiry_overview = _doc(
        "QUOTATION INQUIRY",
        "quotation inquiry",
        "overview",
    )
    inquiry_header = _doc(
        "QUOTATION INQUIRY",
        "quotation inquiry",
        "header",
    )
    requested_actions = _doc(
        "QUOTATION INQUIRY",
        "quotation inquiry",
        "header",
    )
    requested_actions.page_content = (
        "The requested form actions and their documented purposes."
    )
    other_module = _doc("QUOTATION CREATION", "quotation", "header")
    service = _service_with_docs(
        inquiry_overview,
        inquiry_header,
        requested_actions,
        other_module,
    )

    hydrated = service._hydrate_module_evidence(
        "QUOTATION INQUIRY",
        [
            (requested_actions, 0.2),
            (other_module, 0.3),
        ],
    )
    hydrated_docs = [doc for doc, _score in hydrated]

    assert hydrated_docs == [
        requested_actions,
        inquiry_overview,
        inquiry_header,
    ]
    assert other_module not in hydrated_docs


def test_module_recovery_preserves_hybrid_evidence_dropped_by_reranker():
    reranked_other = _doc("SALES ORDER", "order", "header")
    hybrid_header = _doc("QUOTATION CREATION", "quotation", "header")
    hybrid_summary = _doc("QUOTATION CREATION", "quotation", "summary")
    service = _service_with_docs(
        hybrid_header,
        hybrid_summary,
        reranked_other,
    )

    evidence = _merge_scored_evidence(
        [(reranked_other, 0.1)],
        [
            (hybrid_header, 0.2),
            (hybrid_summary, 0.3),
            (reranked_other, 0.4),
        ],
    )
    hydrated = service._hydrate_module_evidence(
        "QUOTATION CREATION",
        evidence,
    )

    assert [doc for doc, _score in hydrated][:2] == [
        hybrid_header,
        hybrid_summary,
    ]


def test_compound_field_request_resolves_each_child_and_its_parent():
    parent = _doc("QUOTATION CREATION", "quotation", "header")
    parent.page_content = """
[Module: QUOTATION CREATION] [Topic: header]
- **Job Type:** Classifies the type of work associated with the quotation.
- **Site Name:** Identifies the customer or project site.
- **Site Location:** Records the physical location of the selected site.
"""
    parent.metadata.update({
        "module_title": "QUOTATION CREATION",
        "page": 12,
        "pages": [12],
        "parent_id": "quotation-header",
        "chunk_id": "quotation-header:0",
    })
    service = _service_with_docs(parent)

    children, parents, coverage = service._resolve_ui_element_evidence(
        "QUOTATION CREATION",
        [
            {"name": "Job Type"},
            {"name": "Site Name"},
            {"name": "Site Location"},
        ],
    )

    assert [doc.metadata["entity_name"] for doc in children] == [
        "Job Type",
        "Site Name",
        "Site Location",
    ]
    assert parents == [parent]
    assert [item["status"] for item in coverage] == [
        "supported",
        "supported",
        "supported",
    ]


def test_field_catalog_does_not_substitute_a_similar_different_field():
    parent = _doc("QUOTATION CREATION", "quotation", "header")
    parent.page_content = """
[Module: QUOTATION CREATION] [Topic: header]
- **Job Name:** Records the name assigned to the job.
"""
    parent.metadata.update({
        "module_title": "QUOTATION CREATION",
        "page": 12,
        "pages": [12],
        "parent_id": "quotation-header",
        "chunk_id": "quotation-header:0",
    })
    service = _service_with_docs(parent)

    children, _parents, coverage = service._resolve_ui_element_evidence(
        "QUOTATION CREATION",
        [{"name": "Job Type"}],
    )

    assert children == []
    assert coverage[0]["status"] == "missing"


def test_field_catalog_preserves_qualifiers_for_similar_controls():
    parent = _doc("QUOTATION CREATION", "quotation", "footer")
    parent.page_content = """
[Module: QUOTATION CREATION] [Topic: footer]
- **Round Off:** Shows the rounding adjustment.
- **GST%:** Shows the standard GST percentage.
- **Terms & Conditions Tab:** Opens editable terms and conditions.
"""
    parent.metadata.update({
        "module_title": "QUOTATION CREATION",
        "page": 14,
        "pages": [14],
        "parent_id": "quotation-footer",
        "chunk_id": "quotation-footer:0",
    })
    service = _service_with_docs(parent)

    children, _parents, coverage = service._resolve_ui_element_evidence(
        "QUOTATION CREATION",
        [
            {"name": "Make Round Off"},
            {"name": "Other GST %"},
            {"name": "Payment Terms"},
        ],
    )

    assert children == []
    assert [item["status"] for item in coverage] == [
        "missing",
        "missing",
        "missing",
    ]


def test_field_catalog_preserves_all_equally_named_control_variants():
    parent = _doc("SALES ORDER", "sales order", "header")
    parent.page_content = """
[Module: SALES ORDER] [Topic: header]
- **Quotation (copy icon):** Opens saved quotations and copies the selected record.
- **Quotation (navigation button):** Opens the Quotation Creation form.
- **Quotation No:** Stores the quotation reference number.
"""
    parent.metadata.update({
        "module_title": "SALES ORDER",
        "page": 29,
        "pages": [29],
        "parent_id": "sales-order-controls",
        "chunk_id": "sales-order-controls:0",
    })
    service = _service_with_docs(parent)

    children, parents, coverage = service._resolve_ui_element_evidence(
        "SALES ORDER",
        [{"name": "Quotation button"}],
    )

    assert [doc.metadata["entity_name"] for doc in children] == [
        "Quotation (copy icon)",
        "Quotation (navigation button)",
    ]
    assert parents == [parent]
    assert coverage[0]["matched_names"] == [
        "Quotation (copy icon)",
        "Quotation (navigation button)",
    ]


def test_delivery_note_control_catalog_resolves_current_screen_actions():
    parent = _doc("DELIVERY NOTE", "delivery note", "header")
    parent.page_content = """
[Module: DELIVERY NOTE] [Topic: field description]
- Distribution: Opens the delivery distribution details.
- Sales Order (copy control): Opens saved Sales Orders and copies the selected details into the Delivery Note form.
- Sales Invoice (navigation control): Opens the Sales Invoice form from the Delivery Note screen.
"""
    parent.metadata.update({
        "module_title": "DELIVERY NOTE",
        "page": 53,
        "pages": [53],
        "parent_id": "delivery-note-current-controls",
        "chunk_id": "delivery-note-current-controls:0",
    })
    service = _service_with_docs(parent)

    children, parents, coverage = service._resolve_ui_element_evidence(
        "DELIVERY NOTE",
        [
            {"name": "Distribution"},
            {"name": "Sales Order button"},
            {"name": "Sales Invoice button"},
        ],
    )

    assert [doc.metadata["entity_name"] for doc in children] == [
        "Distribution",
        "Sales Order (copy control)",
        "Sales Invoice (navigation control)",
    ]
    assert parents == [parent]
    assert [item["status"] for item in coverage] == [
        "supported",
        "supported",
        "supported",
    ]


def test_delivery_note_catalog_splits_current_screen_actions_without_commas():
    parent = _doc("DELIVERY NOTE", "delivery note", "header")
    parent.page_content = """
[Module: DELIVERY NOTE] [Topic: field description]
- Distribution: Opens the delivery distribution details.
- Sales Order (copy control): Opens saved Sales Orders and copies the selected details into the Delivery Note form.
- Sales Invoice (navigation control): Opens the Sales Invoice form from the Delivery Note screen.
"""
    parent.metadata.update({
        "module_title": "DELIVERY NOTE",
        "page": 53,
        "pages": [53],
        "parent_id": "delivery-note-current-controls",
        "chunk_id": "delivery-note-current-controls:0",
    })
    service = _service_with_docs(parent)
    catalog = service._module_ui_element_catalog("DELIVERY NOTE")

    entities = requested_entities_from_catalog(
        (
            "what is the use of distribution sales order and sales invoice "
            "button in that"
        ),
        [
            {
                "aliases": service._ui_element_doc_names(doc),
            }
            for doc in catalog
        ],
        allow_single_token=True,
    )
    children, _parents, coverage = service._resolve_ui_element_evidence(
        "DELIVERY NOTE",
        entities,
    )

    assert [entity["name"] for entity in entities] == [
        "Distribution",
        "Sales Order",
        "Sales Invoice",
    ]
    assert [doc.metadata["entity_name"] for doc in children] == [
        "Distribution",
        "Sales Order (copy control)",
        "Sales Invoice (navigation control)",
    ]
    assert [item["status"] for item in coverage] == [
        "supported",
        "supported",
        "supported",
    ]


def test_sales_return_control_evidence_survives_no_comma_typo_query():
    parent = _doc("SALES RETURN", "sales return", "summary")
    parent.page_content = """
[Module: SALES RETURN] [Topic: summary]
- Distribution: Opens the distribution details associated with the current Sales Return.
- Discount With G.Total / Discount With Gross Total: Applies an overall discount against the Sales Return gross total.
- Trading Invoice button / Trading Invoice: Opens saved trading invoices and copies the selected details into the Sales Return form.
"""
    parent.metadata.update({
        "module_title": "SALES RETURN",
        "page": 63,
        "pages": [63],
        "parent_id": "sales-return-controls",
        "chunk_id": "sales-return-controls:0",
    })
    overview = _doc("SALES RETURN", "sales return", "overview")
    overview.metadata.update({
        "module_title": "SALES RETURN",
        "page": 62,
        "pages": [62],
        "parent_id": "sales-return-overview",
        "chunk_id": "sales-return-overview:0",
    })
    service = _service_with_docs(overview, parent)
    catalog = service._module_ui_element_catalog("SALES RETURN")
    query = (
        "what is the use of distribution and discoumt with g.total "
        "and trading invoice buttons in that"
    )

    entities = requested_entities_from_catalog(
        query,
        [
            {
                "aliases": service._ui_element_doc_names(doc),
            }
            for doc in catalog
        ],
        allow_single_token=True,
    )
    children, parents, coverage = service._resolve_ui_element_evidence(
        "SALES RETURN",
        entities,
    )
    priority_docs = children + parents
    selected = _prioritize_resolved_evidence(
        [overview, parent, *children],
        priority_docs,
    )[:_context_doc_limit("definition", len(priority_docs))]

    assert [entity["name"] for entity in entities] == [
        "Distribution",
        "Discount With G.Total",
        "Trading Invoice",
    ]
    assert [item["status"] for item in coverage] == [
        "supported",
        "supported",
        "supported",
    ]
    assert [doc.metadata["entity_name"] for doc in selected[:3]] == [
        "Distribution",
        "Discount With G.Total / Discount With Gross Total",
        "Trading Invoice button / Trading Invoice",
    ]


def test_field_catalog_qualified_variants_supersede_legacy_unqualified_entry():
    parent = _doc("SALES ORDER", "sales order", "header")
    parent.page_content = """
[Module: SALES ORDER] [Topic: header]
- **Quotation button:** Opens saved quotations and copies the selected record.
- **Quotation (copy icon):** Opens saved quotations and copies the selected record.
- **Quotation (navigation button):** Opens the Quotation Creation form.
- **Quotation No:** Stores the quotation reference number.
"""
    parent.metadata.update({
        "module_title": "SALES ORDER",
        "page": 29,
        "pages": [29],
        "parent_id": "sales-order-controls",
        "chunk_id": "sales-order-controls:0",
    })
    service = _service_with_docs(parent)

    children, parents, coverage = service._resolve_ui_element_evidence(
        "SALES ORDER",
        [{"name": "Quotation button"}],
    )

    assert [doc.metadata["entity_name"] for doc in children] == [
        "Quotation (copy icon)",
        "Quotation (navigation button)",
    ]
    assert parents == [parent]
    assert coverage[0]["matched_names"] == [
        "Quotation (copy icon)",
        "Quotation (navigation button)",
    ]


def test_field_catalog_uses_visual_qualifier_to_select_one_control_variant():
    parent = _doc("SALES ORDER", "sales order", "header")
    parent.page_content = """
[Module: SALES ORDER] [Topic: header]
- **Quotation (copy icon):** Opens saved quotations and copies the selected record.
- **Quotation (navigation button):** Opens the Quotation Creation form.
"""
    parent.metadata.update({
        "module_title": "SALES ORDER",
        "page": 29,
        "pages": [29],
        "parent_id": "sales-order-controls",
        "chunk_id": "sales-order-controls:0",
    })
    service = _service_with_docs(parent)

    children, _parents, coverage = service._resolve_ui_element_evidence(
        "SALES ORDER",
        [{"name": "Quotation copy icon"}],
    )

    assert [doc.metadata["entity_name"] for doc in children] == [
        "Quotation (copy icon)",
    ]
    assert coverage[0]["matched_names"] == ["Quotation (copy icon)"]


def test_ui_element_module_candidates_search_all_indexed_module_catalogs():
    sales_invoice = _doc("SALES INVOICE", "sales invoice", "header")
    sales_invoice.page_content = """
[Module: SALES INVOICE] [Topic: header]
- **Enquiry No:** Stores the enquiry reference linked to the invoice.
"""
    quotation = _doc("QUOTATION CREATION", "quotation", "header")
    quotation.page_content = """
[Module: QUOTATION CREATION] [Topic: header]
- **Inquiry No:** Stores the inquiry reference linked to the quotation.
"""
    unrelated = _doc("SALES ORDER", "sales order", "header")
    unrelated.page_content = """
[Module: SALES ORDER] [Topic: header]
- **Order No:** Stores the sales order reference.
"""
    service = _service_with_docs(sales_invoice, quotation, unrelated)

    candidates = service._ui_element_module_candidates([
        {"name": "Inquiry No", "entity_type": "field"},
    ])

    assert candidates == ["QUOTATION CREATION", "SALES INVOICE"]


def test_ui_element_module_clarification_does_not_guess_first_module():
    sales_invoice = _doc("SALES INVOICE", "sales invoice", "header")
    sales_invoice.page_content = """
[Module: SALES INVOICE] [Topic: header]
- **Inquiry No:** Stores the enquiry reference linked to the invoice.
"""
    quotation = _doc("QUOTATION CREATION", "quotation", "header")
    quotation.page_content = """
[Module: QUOTATION CREATION] [Topic: header]
- **Inquiry No:** Stores the inquiry reference linked to the quotation.
"""
    service = _service_with_docs(sales_invoice, quotation)

    result = service._ui_element_module_clarification([
        {"name": "Inquiry No", "entity_type": "field"},
    ])

    assert result["type"] == "clarification"
    assert result["field"] == "pdf_module"
    assert "Which form or module" in result["response"]
    assert result["options"] == []
    assert result["allow_free_text"] is True
    assert result["input_locked"] is False
    assert result["selection_required"] is False
    assert result["choice_input_mode"] == "free_text"


def test_field_only_request_clarifies_module_before_document_retrieval():
    sales_invoice = _doc("SALES INVOICE", "sales invoice", "header")
    sales_invoice.page_content = """
[Module: SALES INVOICE] [Topic: header]
- **Inquiry No:** Stores the enquiry reference linked to the invoice.
"""
    quotation = _doc("QUOTATION CREATION", "quotation", "header")
    quotation.page_content = """
[Module: QUOTATION CREATION] [Topic: header]
- **Inquiry No:** Stores the inquiry reference linked to the quotation.
"""
    service = _service_with_docs(sales_invoice, quotation)
    service._available = True
    service._workflow_routes = []
    service._hybrid_search = lambda *_args, **_kwargs: (_ for _ in ()).throw(
        AssertionError("ambiguous field request should clarify before retrieval")
    )
    query = "why the inquiry no field is used"
    plan = {
        "planned_query": query,
        "intents": ["field_info"],
        "module": "QUOTATION CREATION",
        "response_contract": {
            "aspects": ["fields"],
            "requested_entities": [{
                "name": "Inquiry No",
                "entity_type": "field",
                "evidence": "inquiry no",
            }],
        },
        "_candidate_modules": [
            "QUOTATION CREATION",
            "SALES INVOICE",
        ],
        "_candidate_workflow_ids": [],
    }

    result = service.query(query, request_plan=plan)

    assert result["type"] == "clarification"
    assert result["field"] == "pdf_module"
    assert result["options"] == []
    assert result["allow_free_text"] is True


def test_module_title_inside_field_label_is_not_treated_as_form_scope():
    sales_invoice = _doc("SALES INVOICE", "sales invoice", "header")
    sales_invoice.page_content = """
[Module: SALES INVOICE] [Topic: header]
- **Sales Invoice No:** Stores the originating sales invoice reference.
"""
    sales_return = _doc("SALES RETURN", "sales return", "header")
    sales_return.page_content = """
[Module: SALES RETURN] [Topic: header]
- **Sales Invoice No:** Stores the invoice linked to this return.
"""
    service = _service_with_docs(sales_invoice, sales_return)
    service._available = True
    service._workflow_routes = []
    service._hybrid_search = lambda *_args, **_kwargs: (_ for _ in ()).throw(
        AssertionError("field-label module phrase must clarify before retrieval")
    )
    query = "why the sales invoice no field is used"
    plan = {
        "planned_query": query,
        "intents": ["field_info"],
        "module": "SALES INVOICE",
        "response_contract": {
            "aspects": ["fields"],
            "requested_entities": [{
                "name": "Sales Invoice No",
                "entity_type": "field",
                "evidence": "sales invoice no",
            }],
        },
        "_candidate_modules": ["SALES INVOICE", "SALES RETURN"],
        "_candidate_workflow_ids": [],
    }

    result = service.query(query, request_plan=plan)

    assert result["type"] == "clarification"
    assert result["options"] == []
    assert result["allow_free_text"] is True


def test_independent_module_mention_remains_authoritative_for_field_request():
    sales_invoice = _doc("SALES INVOICE", "sales invoice", "header")
    service = _service_with_docs(sales_invoice)

    assert service._module_mention_is_confined_to_ui_element(
        "what is sales invoice no used for in the sales invoice form",
        "SALES INVOICE",
        [{
            "name": "Sales Invoice No",
            "entity_type": "field",
            "evidence": "sales invoice no",
        }],
    ) is False


def test_independent_form_mention_overrides_module_words_inside_controls():
    service = _service_with_docs(
        _doc("SALES ORDER", "sales order", "header"),
        _doc("SALES INVOICE", "sales invoice", "header"),
        _doc("DELIVERY NOTE", "delivery note", "header"),
    )
    query = (
        "what is the use of direct sales order and sales order with "
        "delivery note button in the sales invoice form"
    )
    requested_entities = [
        {
            "name": "direct sales order button",
            "entity_type": "button",
            "evidence": "direct sales order",
        },
        {
            "name": "sales order with delivery note button",
            "entity_type": "button",
            "evidence": "sales order with delivery note button",
        },
    ]

    initial_module = service.resolve_explicit_module_title(query)

    assert initial_module == "SALES INVOICE"
    assert service._resolve_explicit_ui_module(
        query,
        initial_module,
        requested_entities,
    ) == "SALES INVOICE"


def test_validated_module_beats_weaker_generic_scope_alias():
    service = _service_with_docs(
        _doc("QUOTATION INQUIRY", "quotation", "header"),
        _doc("LEDGER ENQUIRY", "enquiry", "header"),
    )
    query = (
        "what is the use of create quotation and gst enable and "
        "quotation button in the quotation enquiry form"
    )
    requested_entities = [
        {
            "name": "create quotation",
            "entity_type": "button",
            "evidence": "create quotation",
        },
        {
            "name": "gst enable",
            "entity_type": "toggle",
            "evidence": "gst enable",
        },
        {
            "name": "quotation button",
            "entity_type": "button",
            "evidence": "quotation button",
        },
    ]

    explicit_module = service.resolve_explicit_module_title(query)

    assert explicit_module == "QUOTATION INQUIRY"
    assert service._resolve_module_from_scope_phrase(query) == "QUOTATION INQUIRY"
    assert service._resolve_explicit_ui_module(
        query,
        explicit_module,
        requested_entities,
    ) == "QUOTATION INQUIRY"


def test_explicit_form_with_control_names_reaches_document_retrieval():
    sales_order = _doc("SALES ORDER", "sales order", "header")
    sales_invoice = _doc("SALES INVOICE", "sales invoice", "header")
    sales_invoice.page_content = """
[Module: SALES INVOICE] [Topic: header]
- **Direct Sales Order:** Opens the direct-sales-order workflow.
- **Sales Order With Delivery Note:** Opens the workflow using both records.
"""
    service = _service_with_docs(sales_order, sales_invoice)
    service._available = True
    service._workflow_routes = []
    service._reranker = None
    search_calls = []
    service._hybrid_search = lambda query, **_kwargs: (
        search_calls.append(query) or []
    )
    query = (
        "what is the use of direct sales order and sales order with "
        "delivery note button in the sales invoice form"
    )
    plan = {
        "planned_query": query,
        "intents": ["field_info"],
        "module": "SALES ORDER",
        "response_contract": {
            "aspects": ["fields"],
            "requested_entities": [
                {
                    "name": "direct sales order button",
                    "entity_type": "button",
                    "evidence": "direct sales order",
                },
                {
                    "name": "sales order with delivery note button",
                    "entity_type": "button",
                    "evidence": "sales order with delivery note button",
                },
            ],
        },
        "_candidate_modules": ["SALES ORDER", "SALES INVOICE"],
        "_candidate_workflow_ids": [],
    }

    result = service.query(query, request_plan=plan)

    assert search_calls == [query]
    assert result["type"] != "clarification"


def test_field_only_module_words_still_require_form_clarification():
    service = _service_with_docs(
        _doc("SALES INVOICE", "sales invoice", "header"),
        _doc("SALES RETURN", "sales return", "header"),
    )
    query = "why is the sales invoice no field used"
    requested_entities = [{
        "name": "Sales Invoice No",
        "entity_type": "field",
        "evidence": "sales invoice no",
    }]

    assert service._resolve_explicit_ui_module(
        query,
        service.resolve_explicit_module_title(query),
        requested_entities,
    ) is None


def test_ambiguous_bare_module_fragment_clarifies_before_retrieval():
    service = _service_with_docs(
        _doc("QUOTATION INQUIRY", "quotation inquiry", "overview"),
        _doc("LEDGER ENQUIRY", "ledger enquiry", "overview"),
    )
    service._available = True
    service._workflow_routes = []
    service._hybrid_search = lambda *_args, **_kwargs: (_ for _ in ()).throw(
        AssertionError("ambiguous partial module should clarify before retrieval")
    )

    result = service.query("give me details about the enquiry")

    assert result["type"] == "clarification"
    assert result["field"] == "pdf_module"
    assert result["allow_free_text"] is False
    assert result["input_locked"] is True
    assert result["disable_input_until_choice"] is True
    assert result["selection_required"] is True
    assert result["choice_input_mode"] == "buttons_only"
    assert {option["value"] for option in result["options"][:-1]} == {
        "QUOTATION INQUIRY",
        "LEDGER ENQUIRY",
    }
    assert result["options"][-1]["value"] == "cancel"


def test_ambiguous_scoped_module_fragment_clarifies_before_retrieval():
    service = _service_with_docs(
        _doc("QUOTATION INQUIRY", "quotation inquiry", "overview"),
        _doc("LEDGER ENQUIRY", "ledger enquiry", "overview"),
    )
    service._available = True
    service._workflow_routes = []
    service._hybrid_search = lambda *_args, **_kwargs: (_ for _ in ()).throw(
        AssertionError("ambiguous scoped fragment should clarify before retrieval")
    )

    result = service.query("give me details about the enquiry form")

    assert result["type"] == "clarification"
    assert result["field"] == "pdf_module"
    assert result["allow_free_text"] is False
    assert result["input_locked"] is True
    assert result["options"][-1]["value"] == "cancel"
    assert {option["value"] for option in result["options"][:-1]} == {
        "QUOTATION INQUIRY",
        "LEDGER ENQUIRY",
    }


def test_ambiguous_invoice_fragment_clarifies_with_catalog_options():
    service = _service_with_docs(
        _doc("SALES INVOICE", "sales invoice", "overview"),
        _doc("PROFORMA INVOICE", "proforma invoice", "overview"),
        _doc("MANUAL INVOICE", "manual invoice", "overview"),
    )
    service._available = True
    service._workflow_routes = []
    service._hybrid_search = lambda *_args, **_kwargs: (_ for _ in ()).throw(
        AssertionError("ambiguous invoice request should clarify before retrieval")
    )

    result = service.query("give me invoice")

    assert result["type"] == "clarification"
    assert result["field"] == "pdf_module"
    assert result["allow_free_text"] is False
    assert result["input_locked"] is True
    assert result["options"][-1]["value"] == "cancel"
    assert {option["value"] for option in result["options"][:-1]} == {
        "SALES INVOICE",
        "PROFORMA INVOICE",
        "MANUAL INVOICE",
    }


def test_ambiguous_fragment_with_form_scope_clarifies():
    service = _service_with_docs(
        _doc("SALES INVOICE", "sales invoice", "overview"),
        _doc("PROFORMA INVOICE", "proforma invoice", "overview"),
    )

    result = service._ambiguous_module_reference_clarification(
        "what is the use of invoice form"
    )

    assert result["type"] == "clarification"
    assert result["field"] == "pdf_module"
    assert result["allow_free_text"] is False
    assert result["input_locked"] is True
    assert result["options"][-1]["value"] == "cancel"
    assert {option["value"] for option in result["options"][:-1]} == {
        "SALES INVOICE",
        "PROFORMA INVOICE",
    }


def test_full_module_title_does_not_trigger_fragment_clarification():
    service = _service_with_docs(
        _doc("SALES INVOICE", "sales invoice", "overview"),
        _doc("PROFORMA INVOICE", "proforma invoice", "overview"),
    )

    assert service._ambiguous_module_reference_clarification(
        "give me details about the sales invoice form"
    ) is None


def test_field_label_does_not_trigger_fragment_module_clarification():
    service = _service_with_docs(
        _doc("SALES INVOICE", "sales invoice", "header"),
        _doc("SALES RETURN", "sales return", "header"),
    )

    assert service._ambiguous_module_reference_clarification(
        "what is the use of sales invoice no field"
    ) is None


def test_form_reply_resolves_to_clean_live_catalog_title():
    decorated = _doc(
        "** **SALES** **INVOICE** **",
        "sales invoice",
        "overview",
    )
    decorated.metadata["module_title"] = (
        "** **SALES** **INVOICE** **"
    )
    service = _service_with_docs(decorated)

    assert service._all_module_titles() == ["SALES INVOICE"]
    assert service.resolve_explicit_module_title(
        "sales invoice form"
    ) == "SALES INVOICE"


def test_module_section_uses_parent_consensus_instead_of_first_chunk():
    wrong = _doc("TARGET SUMMARY", "unrelated family", "summary")
    wrong.metadata["parent_id"] = "wrong-parent"
    correct_first = _doc("TARGET SUMMARY", "target", "summary")
    correct_first.metadata["parent_id"] = "correct-parent-1"
    correct_duplicate = _doc("TARGET SUMMARY", "target", "summary")
    correct_duplicate.metadata["parent_id"] = "correct-parent-1"
    correct_second = _doc("TARGET SUMMARY", "target", "guide")
    correct_second.metadata["parent_id"] = "correct-parent-2"

    section = _service()._section_for_module_title(
        [
            (wrong, 0.1),
            (correct_first, 0.2),
            (correct_duplicate, 0.3),
            (correct_second, 0.4),
        ],
        "TARGET SUMMARY",
    )

    assert section == "target"


def test_module_section_rejects_unrelated_stale_section_metadata():
    first = _doc("TAX", "sales return", "overview")
    first.metadata["parent_id"] = "tax-parent-1"
    second = _doc("TAX", "sales return", "header")
    second.metadata["parent_id"] = "tax-parent-2"

    assert _service()._section_for_module_title(
        [(first, 0.1), (second, 0.2)],
        "TAX",
    ) is None


def test_workflow_lock_rejects_a_route_when_resolved_subject_is_its_source():
    service = _service_with_docs(
        _doc("SOURCE REQUEST", "source request", "overview"),
        _doc("TARGET RECORD", "target record", "guide"),
    )
    service._module_title_inventory = None
    route = {
        "target": "Target Record",
        "target_section": "target record",
        "source": "Source Request",
        "button": "Source Request",
    }

    assert service._workflow_agrees_with_resolved_subject(
        route,
        "SOURCE REQUEST",
    ) is False


def test_workflow_lock_accepts_a_route_when_resolved_subject_is_its_target():
    service = _service_with_docs(
        _doc("SOURCE REQUEST", "source request", "overview"),
        _doc("TARGET RECORD", "target record", "guide"),
    )
    service._module_title_inventory = None
    route = {
        "target": "Target Record",
        "target_section": "target record",
        "source": "Source Request",
        "button": "Source Request",
    }

    assert service._workflow_agrees_with_resolved_subject(
        route,
        "TARGET RECORD",
    ) is True


def test_validated_workflow_target_owns_module_resolution(monkeypatch):
    service = _service_with_docs(
        _doc("SALES INVOICE", "sales invoice", "guide"),
        _doc("QUOTATION CREATION", "quotation", "guide"),
    )
    service._module_title_inventory = None
    captured_candidates = []

    def fake_resolver(_query, candidates):
        captured_candidates.extend(candidates)
        return (
            ["create", "navigate"],
            "QUOTATION CREATION",
            {
                "aspects": ["procedure", "navigation"],
                "detail_level": "standard",
                "visual_support": "helpful",
            },
        )

    monkeypatch.setattr(service, "resolve_documentation_request", fake_resolver)

    intents, module, contract, agrees = service._resolve_workflow_documentation_request(
        "how to create invoice from enquiry",
        {
            "workflow_type": "document_to_document",
            "target": "Sales Invoice",
            "source": "Enquiry",
            "button": "Enquiry",
        },
        ["QUOTATION CREATION", "SALES INVOICE"],
    )

    assert captured_candidates == ["SALES INVOICE"]
    assert intents == ["create", "navigate"]
    assert module == "SALES INVOICE"
    assert contract["aspects"] == ["procedure", "navigation"]
    assert agrees is True


def test_persisted_module_title_resolves_from_full_catalog_not_retrieved_top_k():
    summary = _doc("DELIVERY NOTE SUMMARY", "delivery note", "summary")
    form = _doc("DELIVERY NOTE", "delivery note", "guide")
    service = _service_with_docs(form, summary)

    assert service._canonical_module_title("delivery note summary") == "DELIVERY NOTE SUMMARY"
    assert [
        doc for doc, _score in service._hydrate_module_evidence("DELIVERY NOTE SUMMARY")
    ] == [summary]


def test_workflow_scope_rejects_sibling_module_but_accepts_title_suffix():
    service = _service_with_docs(
        _doc("DELIVERY NOTE", "delivery note", "guide"),
        _doc("DELIVERY NOTE SUMMARY", "delivery note", "summary"),
    )

    assert service._workflow_targets_module(
        {"target": "Delivery Note form"},
        "DELIVERY NOTE",
    )
    assert not service._workflow_targets_module(
        {"target": "Delivery Note"},
        "DELIVERY NOTE SUMMARY",
    )


def test_workflow_prioritization_keeps_source_to_target_evidence_before_cap():
    service = _service()
    route = {
        "target": "Sales Order",
        "target_section": "sales order",
        "source": "Quotation",
        "button": "Quotation",
        "action": "create sales order from quotation",
        "aliases": [],
    }
    generic_docs = [
        _doc("SALES ORDER", "sales order", "header")
        for _ in range(10)
    ]
    workflow_doc = _doc("SALES ORDER", "sales order", "header")
    workflow_doc.page_content = (
        "Question: What Is The Use Of Quotation Button In Sales Order? "
        "Use the Quotation button in Sales Order to load the quotation details."
    )
    workflow_doc.metadata["workflow_routes"] = serialize_workflow_routes([route])
    workflow_doc.metadata["semantic_workflow"] = True

    prioritized = service._prioritize_workflow_docs(
        generic_docs + [workflow_doc],
        route,
        "how i can create sales order from the quotation",
        limit=8,
    )

    assert workflow_doc in prioritized
    assert len(prioritized) == 8


def test_workflow_prioritization_uses_structured_metadata_for_any_source_target_pair():
    service = _service()
    route = {
        "target": "Sales Invoice",
        "target_section": "sales invoice",
        "source": "Delivery Note",
        "button": "Delivery Note",
        "action": "create invoice from delivery note",
        "aliases": [],
    }
    generic_docs = [
        _doc("SALES INVOICE", "sales invoice", "header")
        for _ in range(10)
    ]
    workflow_doc = _doc("SALES INVOICE", "sales invoice", "header")
    workflow_doc.page_content = "Use the source document to populate the invoice."
    workflow_doc.metadata["workflow_routes"] = serialize_workflow_routes([route])
    workflow_doc.metadata["has_workflow"] = True

    prioritized = service._prioritize_workflow_docs(
        generic_docs + [workflow_doc],
        route,
        "how can i create sales invoice from delivery note",
        limit=8,
    )

    assert workflow_doc in prioritized
    assert len(prioritized) == 8


def test_route_catalog_and_query_matching_use_structured_metadata():
    route = {
        "target": "Purchase Invoice",
        "target_section": "purchase invoice",
        "source": "Goods Receipt",
        "button": "Goods Receipt",
        "action": "create Purchase Invoice from Goods Receipt",
    }
    workflow_doc = _doc("PURCHASE INVOICE", "purchase invoice", "guide")
    workflow_doc.metadata["workflow_routes"] = serialize_workflow_routes([route])
    service = _service_with_docs(workflow_doc)
    service._workflow_routes = []

    service._refresh_workflow_routes()
    workflow_doc.metadata["semantic_workflow"] = True
    matched = service._detect_indexed_workflow_route(
        "how can i create purchase invoice from goods receipt",
        [(workflow_doc, 0.1)],
    )

    assert matched is not None
    assert matched["target"] == "Purchase Invoice"
    assert service._find_workflow_chunks(matched) == [workflow_doc]


def test_retrieval_fallback_rejects_workflow_without_explicit_source():
    route = {
        "target": "Purchase Invoice",
        "target_section": "purchase invoice",
        "source": "Goods Receipt",
        "button": "Goods Receipt",
        "action": "create Purchase Invoice from Goods Receipt",
    }
    workflow_doc = _doc("PURCHASE INVOICE", "purchase invoice", "guide")
    workflow_doc.metadata["workflow_routes"] = serialize_workflow_routes([route])
    workflow_doc.metadata["semantic_workflow"] = True
    service = _service_with_docs(workflow_doc)
    service._workflow_routes = [route]

    matched = service._detect_indexed_workflow_route(
        "explain the steps for creating a purchase invoice",
        [(workflow_doc, 0.1)],
    )

    assert matched is None


def test_semantic_route_selector_uses_model_route_id_without_query_keywords():
    route = {
        "target": "Confirmed Booking",
        "target_section": "booking",
        "source": "Accepted Proposal",
        "button": "Import Proposal",
        "action": "Populate Confirmed Booking using Accepted Proposal",
    }
    route["route_id"] = workflow_route_id(route)
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=(
            '{"is_workflow": true, "route_id": "' + route["route_id"] + '", '
            '"confidence": 0.96, "target_evidence": "final reservation", '
            '"source_evidence": "approved offer"}'
        )))]
    )
    service = _service()
    service._workflow_routes = [route]
    service._groq_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=lambda **_kwargs: response)
        )
    )

    matched = service._detect_indexed_workflow_route(
        "turn the approved offer into the final reservation"
    )

    assert matched == route


def test_semantic_route_selector_recovers_from_structured_output_error():
    route = {
        "target": "Confirmed Booking",
        "target_section": "booking",
        "source": "Accepted Proposal",
        "button": "Import Proposal",
        "action": "Populate Confirmed Booking using Accepted Proposal",
    }
    route["route_id"] = workflow_route_id(route)
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise RuntimeError("json_validate_failed: failed to generate JSON")
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=(
                '{"is_workflow": true, "route_id": "' + route["route_id"] + '", '
                '"confidence": 0.96, "target_evidence": "final reservation", '
                '"source_evidence": "approved offer"}'
            )))]
        )

    service = _service()
    service._workflow_routes = [route]
    service._groq_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )

    matched = service._detect_indexed_workflow_route(
        "turn the approved offer into the final reservation"
    )

    assert matched == route
    assert len(calls) == 2
    assert "response_format" in calls[0]
    assert "response_format" not in calls[1]


def test_generic_create_request_rejects_unmentioned_source_workflow():
    route = {
        "target": "Target Document",
        "target_section": "target document",
        "source": "Source Document",
        "button": "Source Document",
        "action": "Populate Target Document from Source Document",
    }
    route["route_id"] = workflow_route_id(route)
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=(
            '{"is_workflow": true, "route_id": "' + route["route_id"] + '", '
            '"confidence": 0.96, "target_evidence": "target document", '
            '"source_evidence": ""}'
        )))]
    )
    service = _service()
    service._workflow_routes = [route]
    service._groq_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=lambda **_kwargs: response)
        )
    )

    matched = service._detect_indexed_workflow_route(
        "explain the steps for creating the target document"
    )

    assert matched is None


def test_pdf_fallback_wording_does_not_reference_administrator():
    answer = _clean_pdf_answer(
        "I don't have documentation on that specific topic. "
        "Please contact your system administrator for assistance."
    )

    assert answer == PDF_NOT_FOUND_MESSAGE
    assert "system administrator" not in answer.lower()


def test_copy_workflow_route_emits_frontend_control_metadata():
    route = {
        "route_id": "route-1",
        "workflow_type": "document_to_document",
        "target": "Quotation Creation",
        "source": "Quotation Inquiry",
        "button": "Quotation Inquiry",
        "action": "copy from inquiry",
        "steps": ["Click the Quotation Inquiry button", "The selected inquiry data is copied"],
        "evidence": ["The selected inquiry data is copied and bound into the form"],
    }

    assert _workflow_ui_controls(route) == [{
        "label": "Quotation Inquiry",
        "icon": "copy",
        "kind": "workflow_action",
        "route_id": "route-1",
        "placement_min_score": 0.58,
        "placement_contexts": [
            "Click the Quotation Inquiry button",
        ],
    }]


def test_copy_control_can_come_from_answer_context_without_selected_route():
    route = {
        "route_id": "route-2",
        "workflow_type": "document_to_document",
        "target": "Quotation Creation",
        "source": "Quotation Inquiry",
        "button": "Quotation Inquiry",
        "action": "copy from inquiry",
        "steps": [
            "Click the Quotation Inquiry button in the Quotation Creation form",
            "The selected inquiry data is copied and bound into the form",
        ],
        "evidence": ["The selected inquiry data is copied and bound into the form"],
    }
    doc = SimpleNamespace(
        page_content="Workflow: create quotation from quotation inquiry",
        metadata={
            "type": "text",
            "semantic_workflow": True,
            "workflow_routes": serialize_workflow_routes([route]),
        },
    )

    controls = _workflow_ui_controls_from_context(
        None,
        [doc],
        "Click the Quotation Inquiry button in the Quotation Creation form.",
    )

    assert controls == [{
        "label": "Quotation Inquiry",
        "icon": "copy",
        "kind": "workflow_action",
        "route_id": "route-2",
        "placement_min_score": 0.58,
        "placement_contexts": [
            "Click the Quotation Inquiry button in the Quotation Creation form.",
        ],
    }]


def test_summary_reference_field_does_not_emit_workflow_control():
    route = {
        "route_id": "route-summary-reference",
        "workflow_type": "document_to_document",
        "target": "Proforma Invoice",
        "source": "Quotation",
        "button": "Quotation",
        "action": "copy quotation details into proforma invoice",
        "steps": ["Click the Quotation button in the Proforma Invoice form"],
        "evidence": ["The selected quotation details populate the invoice"],
    }
    answer = (
        "The Proforma Invoice Summary displays invoice number, date, customer name, "
        "salesman, project name, quotation number, net total, and balance."
    )

    assert _workflow_ui_controls_from_context(route, [], answer) == []


def test_documented_button_action_still_emits_workflow_control():
    route = {
        "route_id": "route-action-anchor",
        "workflow_type": "document_to_document",
        "target": "Proforma Invoice",
        "source": "Quotation",
        "button": "Quotation",
        "action": "copy quotation details into proforma invoice",
        "steps": ["Click the Quotation button in the Proforma Invoice form"],
        "evidence": ["The selected quotation details populate the invoice"],
    }

    controls = _workflow_ui_controls_from_context(
        route,
        [],
        "Open the form. Click the Quotation button in the Proforma Invoice form.",
    )

    assert [control["label"] for control in controls] == ["Quotation"]


def test_generated_button_step_overrides_differently_worded_index_context():
    route = {
        "route_id": "route-answer-anchor",
        "workflow_type": "document_to_document",
        "target": "Target Document",
        "source": "Source Document",
        "button": "Source Document",
        "action": "populate target from source",
        "steps": ["Click Source Document to select an existing source record"],
        "evidence": ["The selected source record populates the target"],
    }
    answer = (
        "1. Open the Target Document form.\n"
        "2. Click the Source Document button in the Target Document form.\n"
        "3. Select the required record and continue."
    )

    controls = _workflow_ui_controls_from_context(route, [], answer)

    assert controls[0]["placement_contexts"] == [
        "Click the Source Document button in the Target Document form."
    ]


def test_duplicate_confirmation_control_does_not_emit_a_second_icon():
    selector_route = {
        "route_id": "route-source-selector",
        "workflow_type": "document_to_document",
        "target": "Target Document",
        "source": "Source Document",
        "button": "Source Document",
        "action": "populate target from source",
        "steps": ["Click Source Document to select an existing record"],
        "evidence": ["The Source Document control opens the source list"],
        "confidence": 0.92,
    }
    confirmation_route = {
        "route_id": "route-source-selector",
        "workflow_type": "document_to_document",
        "target": "Target Document",
        "source": "Source Document",
        "button": "Continue",
        "action": "populate target from source",
        "steps": ["Select the record", "Click Continue", "Review copied details"],
        "evidence": ["Click Continue to load the selected details"],
        "confidence": 0.96,
    }
    selector_doc = _doc("TARGET DOCUMENT", "target document", "guide")
    selector_doc.metadata["workflow_routes"] = serialize_workflow_routes([selector_route])
    confirmation_doc = _doc("TARGET DOCUMENT", "target document", "guide")
    confirmation_doc.metadata["workflow_routes"] = serialize_workflow_routes([confirmation_route])

    controls = _workflow_ui_controls_from_context(
        None,
        [confirmation_doc, selector_doc],
        (
            "Open Target Document. Click Source Document to select an existing record. "
            "Select the required record and click Continue."
        ),
    )

    assert [control["label"] for control in controls] == ["Source Document"]
    assert controls[0]["placement_contexts"] == [
        "Click Source Document to select an existing record"
    ]


def test_stale_confirmation_control_is_anchored_to_source_button_step():
    route = {
        "route_id": "route-stale-confirmation",
        "workflow_type": "document_to_document",
        "target": "Target Document",
        "source": "Source Document",
        "button": "Continue",
        "action": "populate target from source",
        "steps": ["Select the source record", "Click Continue"],
        "evidence": ["Continue loads the selected details"],
    }
    answer = (
        "To create the target from the source:\n\n"
        "1. Open Target Document.\n"
        "2. Click the Source Document button.\n"
        "3. Select the required source record.\n"
        "4. Click Continue."
    )

    controls = _workflow_ui_controls_from_context(route, [], answer)

    assert [control["label"] for control in controls] == ["Source Document"]
    assert controls[0]["placement_contexts"] == [
        "Click the Source Document button."
    ]
    assert "placement_labels" not in controls[0]


def test_history_replaces_stale_confirmation_label_with_source_control():
    route = {
        "route_id": "route-history-confirmation",
        "workflow_type": "document_to_document",
        "target": "Target Document",
        "source": "Source Document",
        "button": "Continue",
        "action": "populate target from source",
        "steps": ["Select the source record", "Click Continue"],
        "evidence": ["Continue loads the selected details"],
    }
    answer = (
        "1. Open Target Document.\n"
        "2. Click the Source Document button.\n"
        "3. Select the record.\n"
        "4. Click Continue."
    )
    service = _service()
    service._workflow_routes = [route]

    controls = service.enrich_ui_controls(
        [{
            "route_id": "route-history-confirmation",
            "label": "Continue",
            "icon": "copy",
            "placement_contexts": ["Click Continue"],
        }],
        answer,
    )

    assert [control["label"] for control in controls] == ["Source Document"]
    assert controls[0]["placement_contexts"] == [
        "Click the Source Document button."
    ]


def test_natural_button_action_wording_emits_workflow_control():
    route = {
        "route_id": "route-natural-action",
        "workflow_type": "document_to_document",
        "target": "Target Document",
        "source": "Source Document",
        "button": "Source Document",
        "action": "copy details from the source document",
        "steps": ["Click the Source Document button in the Target Document form"],
        "evidence": ["The selected source details populate the target document"],
    }
    answer = (
        "Alternatively, copy details from a source document by clicking the "
        "Source Document button, selecting the required record, and continuing."
    )

    controls = _workflow_ui_controls_from_context(route, [], answer)

    assert [control["label"] for control in controls] == ["Source Document"]


def test_control_placement_context_comes_from_route_contract():
    controls = _workflow_ui_controls({
        "workflow_type": "document_to_document",
        "target": "Target Document",
        "source": "Source Document",
        "button": "Source Document",
        "action": "populate the target from the selected source",
        "steps": ["Open the target", "Select Source Document to load its details"],
        "evidence": ["The source details are loaded into the target"],
    })

    assert controls[0]["placement_contexts"] == [
        "Select Source Document to load its details",
    ]


def test_control_placement_prefers_action_step_over_later_source_mentions():
    controls = _workflow_ui_controls({
        "workflow_type": "document_to_document",
        "target": "Proforma Invoice",
        "source": "Quotation",
        "button": "Quotation",
        "action": "copy quotation details into proforma invoice",
        "steps": [
            "Open the Proforma Invoice form.",
            "Click the Quotation button in the Proforma Invoice form.",
            "The system displays the available quotation list.",
            "Select the required quotation and continue.",
        ],
        "evidence": [
            "Quotation opens the quotation list and copies the selected details.",
        ],
    })

    assert controls[0]["placement_contexts"] == [
        "Click the Quotation button in the Proforma Invoice form.",
    ]


def test_history_control_is_enriched_from_current_route_metadata():
    route = {
        "route_id": "route-history",
        "workflow_type": "document_to_document",
        "target": "Target Document",
        "source": "Source Document",
        "button": "Source Document",
        "action": "populate target from source",
        "steps": ["Click Source Document to select an existing record"],
        "evidence": ["The selected source details populate the target"],
    }
    service = _service()
    service._workflow_routes = [route]

    controls = service.enrich_ui_controls(
        [{"route_id": "route-history", "label": "Source Document", "icon": "copy"}],
        "In Target Document, click Source Document to select an existing record.",
    )

    assert controls[0]["placement_contexts"] == [
        "Click Source Document to select an existing record",
    ]


def test_history_control_replaces_stale_placement_contexts():
    route = {
        "route_id": "route-history-refresh",
        "workflow_type": "document_to_document",
        "target": "Target Document",
        "source": "Source Document",
        "button": "Source Document",
        "action": "populate target from source",
        "steps": ["Click Source Document to select an existing record"],
        "evidence": ["The selected source details populate the target"],
    }
    service = _service()
    service._workflow_routes = [route]

    controls = service.enrich_ui_controls(
        [{
            "route_id": "route-history-refresh",
            "label": "Source Document",
            "icon": "copy",
            "placement_contexts": ["The system displays the source list"],
        }],
        "In Target Document, click Source Document to select an existing record.",
    )

    assert controls[0]["placement_contexts"] == [
        "Click Source Document to select an existing record",
    ]


def test_document_workflow_control_does_not_depend_on_copy_wording():
    route = {
        "route_id": "route-3",
        "workflow_type": "document_to_document",
        "target": "Delivery Note",
        "source": "Sales Order",
        "button": "Sales Order",
        "action": "create delivery note from sales order",
        "steps": ["Select the source record and continue"],
        "evidence": ["Select the source record and continue"],
    }

    assert _workflow_ui_controls(route)[0]["label"] == "Sales Order"


def test_validated_workflow_metadata_replaces_legacy_duplicate_contract():
    legacy = {
        "route_id": "route-purchase-receiving",
        "target": "Quotation Creation",
        "source": "Purchase Receiving",
        "button": "Copy Purchase Receiving",
    }
    validated = {
        "route_id": "route-purchase-receiving",
        "workflow_type": "document_to_document",
        "target": "Quotation Creation",
        "source": "Purchase Receiving",
        "button": "Purchase Receiving",
        "action": "import item details into quotation",
        "steps": ["Click the Purchase Receiving button"],
        "evidence": ["The received item details are imported into the quotation"],
        "confidence": 0.95,
    }

    merged = _merge_workflow_route(legacy, validated)

    assert merged["workflow_type"] == "document_to_document"
    assert merged["button"] == "Purchase Receiving"
    assert _workflow_ui_controls(merged)[0]["label"] == "Purchase Receiving"


def test_more_complete_validated_route_wins_duplicate_resolution():
    summary_route = {
        "workflow_type": "document_to_document",
        "target": "Quotation Creation",
        "source": "Purchase Receiving",
        "button": "Copy Purchase Receiving",
        "steps": ["Open the form", "Select the source", "Import details"],
        "evidence": ["Import details from purchase receiving"],
        "confidence": 0.95,
    }
    detailed_route = {
        "workflow_type": "document_to_document",
        "target": "Quotation Creation",
        "source": "Purchase Receiving",
        "button": "Purchase Receiving",
        "steps": [
            "Open the form", "Click Purchase Receiving", "Select the record",
            "Continue", "Verify copied details", "Save the quotation",
        ],
        "evidence": ["The received item details are imported into the quotation"],
        "confidence": 0.95,
    }

    merged = _merge_workflow_route(summary_route, detailed_route)

    assert merged["button"] == "Purchase Receiving"


def test_control_includes_canonical_source_as_dynamic_placement_label():
    controls = _workflow_ui_controls({
        "route_id": "route-source-label",
        "workflow_type": "document_to_document",
        "target": "Quotation Creation",
        "source": "Purchase Receiving",
        "button": "Copy Purchase Receiving",
    })

    assert controls[0]["label"] == "Copy Purchase Receiving"
    assert controls[0]["placement_labels"] == ["Purchase Receiving"]


def test_validated_workflow_controls_cover_documented_source_target_routes():
    routes = [
        ("Quotation Creation", "Purchase Receiving", "Purchase Receiving"),
        ("Sales Order", "Quotation", "Quotation"),
        ("Sales Invoice", "Quotation", "Quotation"),
        ("Sales Invoice", "Enquiry", "Enquiry"),
        ("Sales Return", "Trading Invoice", "Trading Invoice"),
    ]

    for target, source, button in routes:
        controls = _workflow_ui_controls({
            "workflow_type": "document_to_document",
            "target": target,
            "source": source,
            "button": button,
        })
        assert controls[0]["label"] == button


def test_image_module_validation_uses_visible_screen_text():
    correct = SimpleNamespace(metadata={"image_ocr": "Delivery Note Entry Sales Order"})
    wrong = SimpleNamespace(metadata={"image_ocr": "Customer Address Add Group"})

    assert _image_matches_module(correct, "Delivery Note") is True
    assert _image_matches_module(wrong, "Delivery Note") is False


def test_image_module_metadata_cannot_be_overridden_by_fuzzy_visible_text():
    wrong_parent = SimpleNamespace(metadata={
        "module_title": "INVOICE SUMMARY - ALL",
        "image_ocr": "Quotation Number Inquiry Summary Invoice Summary",
    })

    assert _image_matches_module(wrong_parent, "QUOTATION INQUIRY SUMMARY") is False


def test_image_docs_are_deduplicated_by_content_hash():
    first = SimpleNamespace(metadata={"image_hash": "same", "image_path": "one.png"})
    duplicate = SimpleNamespace(metadata={"image_hash": "same", "image_path": "two.png"})
    other = SimpleNamespace(metadata={"image_hash": "other", "image_path": "three.png"})

    assert _deduplicate_image_docs([first, duplicate, other]) == [first, other]


def test_legacy_history_controls_are_reconstructed_from_route_catalog():
    service = _service()
    service._workflow_routes = [{
        "route_id": "route-legacy",
        "workflow_type": "document_to_document",
        "target": "Sales Order",
        "source": "Quotation",
        "button": "Quotation",
        "steps": ["Click the Quotation button in the Sales Order form"],
    }]

    controls = service.ui_controls_for_answer(
        "Open the Sales Order form. Click the Quotation button."
    )

    assert controls == [{
        "label": "Quotation",
        "icon": "copy",
        "kind": "workflow_action",
        "route_id": "route-legacy",
        "placement_min_score": 0.58,
        "placement_contexts": [
            "Open the Sales Order form. Click the Quotation button.",
        ],
    }]


def test_legacy_history_control_can_match_canonical_source_label():
    service = _service()
    service._workflow_routes = [{
        "route_id": "route-history-source",
        "workflow_type": "document_to_document",
        "target": "Quotation Creation",
        "source": "Purchase Receiving",
        "button": "Copy Purchase Receiving",
        "steps": ["Click the Purchase Receiving button in Quotation Creation"],
    }]

    controls = service.ui_controls_for_answer(
        "Open Quotation Creation. Click the Purchase Receiving button."
    )

    assert controls[0]["placement_labels"] == ["Purchase Receiving"]


def test_requested_ui_element_coverage_uses_focused_alias_for_grouped_labels():
    doc = _ui_doc(
        "Quotation / Delivery Note / Mobile View / Quotation Button / "
        "Quotation Link / Quotation No / PONO / File No / Service Enquiry No",
        "Quotation button opens the quotation selection workflow.",
    )
    doc.metadata["section"] = "sales order"
    doc.metadata["module_title"] = "SALES ORDER"
    doc.metadata["entity_names"] = [
        "Quotation",
        "Delivery Note",
        "Mobile View",
        "Quotation Button",
        "Quotation Link",
        "Quotation No",
        "PONO",
        "File No",
        "Service Enquiry No",
    ]
    doc.metadata["chunk_id"] = "quotation-group"
    doc.metadata["parent_id"] = "quotation-group"
    service = _service_with_docs(doc)

    _selected, _parents, coverage = service._resolve_ui_element_evidence(
        "SALES ORDER",
        [{"name": "quotation"}],
    )

    assert coverage[0]["status"] == "supported"
    assert coverage[0]["matched_name"] == "Quotation"
    assert "Delivery Note" not in coverage[0]["matched_name"]
    assert "PONO" not in coverage[0]["matched_name"]


def test_active_followup_scope_is_not_replaced_by_module_name_inside_ui_label():
    service = _service_with_docs(
        _doc("DELIVERY NOTE", "delivery note", "overview"),
        _doc("SALES INVOICE", "sales invoice", "overview"),
    )

    forced = service._effective_forced_module_title(
        "what is the use of sales invoice button and manual d.note no",
        "DELIVERY NOTE",
        "SALES INVOICE",
        [
            {
                "name": "sales invoice button",
                "entity_type": "button",
                "evidence": "sales invoice button",
            },
            {
                "name": "manual d.note no",
                "entity_type": "field",
                "evidence": "manual d.note no",
            },
        ],
    )

    assert forced == "DELIVERY NOTE"


def test_active_followup_scope_can_switch_when_new_form_is_named_outside_ui_label():
    service = _service_with_docs(
        _doc("DELIVERY NOTE", "delivery note", "overview"),
        _doc("SALES INVOICE", "sales invoice", "overview"),
    )

    forced = service._effective_forced_module_title(
        "what is the use of distribution button in the sales invoice form",
        "DELIVERY NOTE",
        "SALES INVOICE",
        [
            {
                "name": "distribution button",
                "entity_type": "button",
                "evidence": "distribution button",
            },
        ],
    )

    assert forced == "SALES INVOICE"
