from types import SimpleNamespace

from agents.knowledge import make_knowledge_node


def test_knowledge_node_preserves_pdf_render_metadata():
    result = {
        "type": "pdf",
        "response": "Click the **Quotation Inquiry** button.",
        "images": [{"path": "../Images/chatbotimages/page_8_img_1.png"}],
        "ui_controls": [{
            "label": "Quotation Inquiry",
            "icon": "copy",
            "kind": "workflow_action",
            "route_id": "route-1",
        }],
        "section": "Quotation Creation",
        "topic": "quotation inquiry",
    }
    service = SimpleNamespace(
        is_available=True,
        query=lambda *_args, **_kwargs: result,
    )
    deps = SimpleNamespace(
        pdf_rag_service=service,
        groq_client=None,
        llm_model_main="test-model",
    )

    output = make_knowledge_node(deps)({
        "standalone_query": "how to generate quotation from inquiry",
        "last_intent": None,
        "pdf_chat_history": [],
    })

    assert output["pdf_images"] == result["images"]
    assert output["pdf_ui_controls"] == result["ui_controls"]
    assert output["pdf_section"] == result["section"]
    assert output["pdf_topic"] == result["topic"]


def test_knowledge_node_forwards_reusable_pdf_request_plan():
    captured = {}

    def query(*_args, **kwargs):
        captured.update(kwargs)
        return {"type": "pdf", "response": "Answer"}

    plan = {
        "planned_query": "explain product offer",
        "intents": ["field_info"],
        "module": "PRODUCT OFFER",
    }
    service = SimpleNamespace(is_available=True, query=query)
    deps = SimpleNamespace(
        pdf_rag_service=service,
        groq_client=None,
        llm_model_main="test-model",
    )

    make_knowledge_node(deps)({
        "standalone_query": "explain product offer",
        "last_intent": None,
        "pdf_chat_history": [],
        "pdf_request_plan": plan,
    })

    assert captured["request_plan"] is plan


def test_knowledge_node_preserves_pdf_module_clarification_field():
    result = {
        "type": "clarification",
        "response": "Which form or module are you referring to?",
        "field": "pdf_module",
        "options": [],
        "allow_free_text": True,
        "input_locked": False,
        "disable_input_until_choice": False,
        "selection_required": False,
        "choice_input_mode": "free_text",
    }
    service = SimpleNamespace(
        is_available=True,
        query=lambda *_args, **_kwargs: result,
    )
    deps = SimpleNamespace(
        pdf_rag_service=service,
        groq_client=None,
        llm_model_main="test-model",
    )

    output = make_knowledge_node(deps)({
        "standalone_query": "why is inquiry no used",
        "last_intent": None,
        "pdf_chat_history": [],
    })

    assert output["needs_clarification"] is True
    assert output["clarification_payload"]["field"] == "pdf_module"
    assert output["clarification_payload"]["options"] == []
    assert output["clarification_payload"]["allow_free_text"] is True
    assert output["clarification_payload"]["input_locked"] is False
    assert output["clarification_payload"]["selection_required"] is False
