import json
import os
import tempfile
from types import SimpleNamespace

from pipeline.workflow_metadata import (
    SemanticWorkflowExtractor,
    deserialize_workflow_routes,
    merge_workflow_routes,
    render_workflow_document,
    serialize_workflow_routes,
    workflow_route_id,
)


class _FakeCompletions:
    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        content = json.dumps(self.payload)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
        )


class _StructuredOutputFallbackCompletions:
    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if len(self.calls) == 1:
            raise RuntimeError("json_validate_failed: failed to validate JSON")
        return SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(content=json.dumps(self.payload))
            )]
        )


def _extractor(payload, cache_path=""):
    completions = _FakeCompletions(payload)
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    extractor = SemanticWorkflowExtractor(
        client=client,
        model="test-model",
        cache_path=cache_path,
        retry_base_seconds=0,
    )
    return extractor, completions


def test_semantic_extractor_accepts_unseen_document_names():
    text = (
        "Open the Dispatch Manifest screen. Choose an approved Load Plan and continue. "
        "The system copies its stops into the new manifest."
    )
    payload = {
        "workflows": [{
            "workflow_type": "document_to_document",
            "target": "Dispatch Manifest",
            "source": "Load Plan",
            "action": "Create Dispatch Manifest from Load Plan",
            "button": "Load Plan",
            "steps": ["Open Dispatch Manifest", "Choose a Load Plan", "Continue"],
            "evidence": ["Choose an approved Load Plan and continue"],
            "confidence": 0.96,
        }]
    }
    extractor, completions = _extractor(payload)

    routes = extractor.extract(text, "Dispatch Manifest", "dispatch")

    assert len(routes) == 1
    assert routes[0]["source"] == "Load Plan"
    assert routes[0]["extractor"] == "semantic_llm"
    assert len(completions.calls) == 1


def test_unsupported_model_evidence_is_rejected():
    payload = {
        "workflows": [{
            "workflow_type": "document_to_document",
            "target": "Invoice",
            "source": "Contract",
            "action": "Create Invoice from Contract",
            "button": "Contract",
            "steps": ["Choose Contract"],
            "evidence": ["This sentence does not exist in the documentation"],
            "confidence": 0.99,
        }]
    }
    extractor, _completions = _extractor(payload)

    assert extractor.extract("The invoice screen contains customer fields.", "Invoice", "invoice") == []


def test_low_confidence_workflow_is_rejected():
    text = "Choose a Contract to populate the Invoice."
    payload = {
        "workflows": [{
            "workflow_type": "document_to_document",
            "target": "Invoice",
            "source": "Contract",
            "action": "Populate Invoice from Contract",
            "button": "Contract",
            "steps": [],
            "evidence": [text],
            "confidence": 0.40,
        }]
    }
    extractor, _completions = _extractor(payload)

    assert extractor.extract(text, "Invoice", "invoice") == []


def test_cache_prevents_repeated_model_calls_for_unchanged_content():
    text = "Select a Request and continue to populate the Approval."
    payload = {
        "workflows": [{
            "workflow_type": "document_to_document",
            "target": "Approval",
            "source": "Request",
            "action": "Populate Approval from Request",
            "button": "Request",
            "steps": ["Select a Request", "Continue"],
            "evidence": [text],
            "confidence": 0.92,
        }]
    }
    with tempfile.TemporaryDirectory() as directory:
        cache_path = os.path.join(directory, "workflow-cache.json")
        extractor, completions = _extractor(payload, cache_path)
        first = extractor.extract(text, "Approval", "approval")
        second = extractor.extract(text, "Approval", "approval")

    assert first == second
    assert len(completions.calls) == 1
    assert extractor.stats.cache_hits == 1


def test_progress_callback_reports_request_completion_and_cache_hit():
    text = "Choose a Request and continue to populate the Approval."
    payload = {"workflows": []}
    events = []
    completions = _FakeCompletions(payload)
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))

    with tempfile.TemporaryDirectory() as directory:
        extractor = SemanticWorkflowExtractor(
            client=client,
            model="test-model",
            cache_path=os.path.join(directory, "workflow-cache.json"),
            retry_base_seconds=0,
            progress_callback=lambda event, details: events.append((event, details)),
        )
        extractor.extract(text, "Approval", "approval")
        extractor.extract(text, "Approval", "approval")

    event_names = [event for event, _details in events]
    assert "attempt_start" in event_names
    assert "request_sent" in event_names
    assert "request_complete" in event_names
    assert "result_cached" in event_names
    assert "cache_hit" in event_names
    completed = next(details for event, details in events if event == "request_complete")
    assert completed["elapsed_seconds"] >= 0


def test_progress_callback_reports_rate_budget_wait(monkeypatch):
    events = []
    sleeps = []
    extractor, _completions = _extractor({"workflows": []})
    extractor.tokens_per_minute = 8000
    extractor.progress_callback = lambda event, details: events.append((event, details))
    extractor._next_request_at = 103.0
    monkeypatch.setattr("pipeline.workflow_metadata.time.monotonic", lambda: 100.0)
    monkeypatch.setattr("pipeline.workflow_metadata.time.sleep", sleeps.append)

    extractor._wait_for_rate_budget("workflow documentation")

    wait_event = next(details for event, details in events if event == "rate_limit_wait")
    assert wait_event["wait_seconds"] == 3.0
    assert wait_event["estimated_tokens"] >= extractor.max_output_tokens
    assert sleeps == [3.0]


def test_workflow_metadata_round_trip_and_rendering():
    route = {
        "target": "Goods Receipt",
        "target_section": "goods receipt",
        "source": "Purchase Order",
        "action": "Create Goods Receipt using Purchase Order",
        "button": "Purchase Order",
        "steps": ["Select the order", "Continue"],
        "evidence": ["Select the purchase order and continue."],
        "confidence": 0.94,
    }
    route["route_id"] = workflow_route_id(route)

    restored = deserialize_workflow_routes(serialize_workflow_routes([route]))
    rendered = render_workflow_document(restored[0])

    assert restored == [route]
    assert "Ordered steps:" in rendered
    assert "Purchase Order" in rendered


def test_structured_output_failure_retries_without_response_format():
    text = "Choose a Request and continue to populate the Approval."
    payload = {
        "workflows": [{
            "workflow_type": "document_to_document",
            "target": "Approval",
            "source": "Request",
            "action": "Populate Approval from Request",
            "button": "Request",
            "steps": ["Choose a Request", "Continue"],
            "evidence": [text],
            "confidence": 0.93,
        }]
    }
    completions = _StructuredOutputFallbackCompletions(payload)
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    extractor = SemanticWorkflowExtractor(
        client=client,
        model="test-model",
        cache_path="",
        retry_base_seconds=0,
    )

    routes = extractor.extract(text, "Approval", "approval")

    assert len(routes) == 1
    assert len(completions.calls) == 2
    assert "response_format" in completions.calls[0]
    assert "response_format" not in completions.calls[1]


def test_duplicate_route_prefers_source_selector_over_later_confirmation():
    selector_route = {
        "workflow_type": "document_to_document",
        "target": "Target Document",
        "source": "Source Document",
        "action": "populate target from source",
        "button": "Source Document",
        "steps": ["Click Source Document to choose the existing record"],
        "evidence": ["The Source Document control opens the available records"],
        "confidence": 0.92,
    }
    confirmation_route = {
        "workflow_type": "document_to_document",
        "target": "Target Document",
        "source": "Source Document",
        "action": "populate target from source",
        "button": "Continue",
        "steps": [
            "Open the target form",
            "Select an available source record",
            "Click Continue",
            "Review the copied details",
            "Save the target record",
        ],
        "evidence": ["Click Continue to load the selected details"],
        "confidence": 0.96,
    }

    merged = merge_workflow_routes(confirmation_route, selector_route)

    assert merged["button"] == "Source Document"
    assert "Click Source Document to choose the existing record" in merged["steps"]
    assert "Click Continue" in merged["steps"]
