from types import SimpleNamespace

from utils.prompt_contracts import (
    create_reasoning_chat_completion,
    create_short_chat_completion,
    create_structured_chat_completion,
)


class _QueuedCompletions:
    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def _client(*outcomes):
    completions = _QueuedCompletions(*outcomes)
    return (
        SimpleNamespace(chat=SimpleNamespace(completions=completions)),
        completions,
    )


def _arguments(model="test-model", max_tokens=120):
    return {
        "model": model,
        "messages": [{"role": "user", "content": "Return JSON"}],
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
    }


def test_gpt_oss_structured_call_uses_low_reasoning_and_safe_budget():
    expected = object()
    client, completions = _client(expected)

    response = create_structured_chat_completion(
        client,
        _arguments("openai/gpt-oss-120b"),
        caller="TEST",
    )

    assert response is expected
    assert completions.calls[0]["max_tokens"] == 512
    assert completions.calls[0]["extra_body"] == {
        "reasoning_effort": "low",
        "include_reasoning": False,
    }
    assert completions.calls[0]["response_format"] == {"type": "json_object"}


def test_non_gpt_oss_model_keeps_existing_request_shape():
    expected = object()
    client, completions = _client(expected)

    create_structured_chat_completion(
        client,
        _arguments("llama-3.3-70b-versatile"),
        caller="TEST",
    )

    assert completions.calls[0]["max_tokens"] == 120
    assert "extra_body" not in completions.calls[0]


def test_short_gpt_oss_call_gets_low_reasoning_without_json_mode():
    expected = object()
    client, completions = _client(expected)

    response = create_short_chat_completion(
        client,
        {
            "model": "openai/gpt-oss-120b",
            "messages": [{"role": "user", "content": "DB or PDF"}],
            "max_tokens": 5,
        },
        caller="TEST",
    )

    assert response is expected
    assert completions.calls[0]["max_tokens"] == 256
    assert completions.calls[0]["extra_body"] == {
        "reasoning_effort": "low",
        "include_reasoning": False,
    }
    assert "response_format" not in completions.calls[0]


def test_complex_structured_call_can_retain_medium_reasoning():
    expected = object()
    client, completions = _client(expected)

    create_structured_chat_completion(
        client,
        _arguments("openai/gpt-oss-120b", max_tokens=900),
        caller="TEST",
        reasoning_effort="medium",
    )

    assert completions.calls[0]["max_tokens"] == 900
    assert completions.calls[0]["extra_body"]["reasoning_effort"] == "medium"


def test_complex_plain_call_can_retain_medium_reasoning_and_larger_budget():
    expected = object()
    client, completions = _client(expected)

    create_reasoning_chat_completion(
        client,
        {
            "model": "openai/gpt-oss-120b",
            "messages": [{"role": "user", "content": "Generate SQL"}],
            "max_tokens": 500,
        },
        caller="TEST",
        reasoning_effort="medium",
        minimum_output_tokens=1024,
    )

    assert completions.calls[0]["max_tokens"] == 1024
    assert completions.calls[0]["extra_body"] == {
        "reasoning_effort": "medium",
        "include_reasoning": False,
    }


def test_old_client_preserves_gpt_oss_json_mode_via_extra_body():
    expected = object()
    client, completions = _client(
        TypeError("Completions.create() got an unexpected keyword argument 'response_format'"),
        expected,
    )

    response = create_structured_chat_completion(
        client,
        _arguments("openai/gpt-oss-120b"),
        caller="TEST",
    )

    assert response is expected
    assert len(completions.calls) == 2
    assert "response_format" not in completions.calls[1]
    assert completions.calls[1]["extra_body"] == {
        "reasoning_effort": "low",
        "include_reasoning": False,
        "response_format": {"type": "json_object"},
    }


def test_provider_json_failure_retries_plain_with_reasoning_controls():
    expected = object()
    client, completions = _client(
        RuntimeError("json_validate_failed: failed to generate JSON"),
        expected,
    )

    response = create_structured_chat_completion(
        client,
        _arguments("openai/gpt-oss-20b"),
        caller="TEST",
    )

    assert response is expected
    assert len(completions.calls) == 2
    assert "response_format" not in completions.calls[1]
    assert completions.calls[1]["extra_body"] == {
        "reasoning_effort": "low",
        "include_reasoning": False,
    }
