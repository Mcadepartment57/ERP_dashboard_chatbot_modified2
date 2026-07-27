"""
Token tracker: counts LLM tokens per call and per query.

Per-query state uses contextvars.ContextVar with a shared mutable dict so that
thread-pool workers (used by LangGraph ainvoke for sync nodes) share the same
per-request counters — threading.local() only works when a single thread handles
the whole request, which is no longer true once LangGraph runs sync nodes via
asyncio.to_thread / run_in_executor.

Session totals remain protected by a threading.Lock (safe across threads).
"""

import threading
import contextvars
import re
from typing import Callable, Optional

from utils.logger import log

try:
    import config
except Exception:  # pragma: no cover - lean test/import environments
    config = None

try:
    import tiktoken
except ImportError:  # pragma: no cover - exercised in lean deployments
    tiktoken = None

# ── Per-query context (shared mutable dict via ContextVar) ──────────────────
# The ContextVar stores a *reference* to a dict. asyncio.to_thread copies the
# context into worker threads, so they get the same dict object — mutations are
# visible across threads. The _ctx_lock guards writes to that dict.
_query_ctx: contextvars.ContextVar[dict] = contextvars.ContextVar(
    "erp_query_ctx", default=None
)
_ctx_lock = threading.Lock()

# ── Session totals (protected by _lock) ────────────────────────────────────
_lock = threading.Lock()
_total_input_tokens = 0
_total_output_tokens = 0
_total_llm_calls = 0


def _default_metadata() -> dict:
    return {
        "request_id": None,
        "provider": getattr(config, "LLM_PROVIDER", "") if config else "",
        "model": getattr(config, "LLM_MODEL", "") if config else "",
        "company_id": None,
        "user_id": None,
    }


def reset_query_tokens(
    *,
    request_id: str | None = None,
    provider: str | None = None,
    model: str | None = None,
    company_id: str | None = None,
    user_id: str | None = None,
):
    """Call at the start of each /chat request to start a fresh per-query bucket."""
    metadata = _default_metadata()
    for key, value in {
        "request_id": request_id,
        "provider": provider,
        "model": model,
        "company_id": company_id,
        "user_id": user_id,
    }.items():
        if value not in (None, ""):
            metadata[key] = value
    ctx = {
        "input_tokens": 0,
        "output_tokens": 0,
        "llm_calls": 0,
        "details": [],
        "charge_callback": None,
        "metadata": metadata,
    }
    _query_ctx.set(ctx)


def _get_ctx() -> dict | None:
    return _query_ctx.get()


def set_query_metadata(**metadata) -> None:
    """Update the active query's audit metadata without resetting counters."""
    ctx = _get_ctx()
    if ctx is None:
        return
    with _ctx_lock:
        current = ctx.setdefault("metadata", _default_metadata())
        for key, value in metadata.items():
            if value not in (None, ""):
                current[key] = value


def set_query_charge_callback(callback: Optional[Callable[[int, int, str], None]]) -> None:
    """Attach a per-query quota sink invoked whenever tokens are tracked.

    The callback receives (new_tokens, query_total_tokens, caller). It is kept
    inside the shared ContextVar state so LLM calls running in worker threads
    still charge the same request bucket.
    """
    ctx = _get_ctx()
    if ctx is None:
        return
    with _ctx_lock:
        ctx["charge_callback"] = callback


def _charge_tracked_tokens(ctx: dict | None, new_tokens: int, caller: str) -> None:
    if ctx is None or new_tokens <= 0:
        return
    callback = None
    total = 0
    with _ctx_lock:
        callback = ctx.get("charge_callback")
        total = ctx.get("input_tokens", 0) + ctx.get("output_tokens", 0)
    if not callback:
        return
    try:
        callback(new_tokens, total, caller)
    except Exception as exc:
        log.warning("QUOTA: per-call token charge failed for %s: %s", caller, exc)


def update_token_counts(input_text, output_text, model="gpt-3.5-turbo", caller="unknown"):
    """Count tokens for an LLM call using tiktoken (when API usage is unavailable)."""
    global _total_input_tokens, _total_output_tokens, _total_llm_calls

    input_count = count_tokens(input_text or "", model=model)
    output_count = count_tokens(output_text or "", model=model)

    with _lock:
        _total_input_tokens += input_count
        _total_output_tokens += output_count
        _total_llm_calls += 1

    ctx = _get_ctx()
    if ctx is not None:
        with _ctx_lock:
            ctx["input_tokens"] += input_count
            ctx["output_tokens"] += output_count
            ctx["llm_calls"] += 1
            meta = dict(ctx.get("metadata") or {})
            ctx["details"].append((caller, input_count, output_count, meta))
        _charge_tracked_tokens(ctx, input_count + output_count, caller)

    log.info("LLM [%s] -> in:%d out:%d tokens", caller, input_count, output_count)


def track_token_usage(input_tokens: int, output_tokens: int, caller: str = "unknown"):
    """Track token usage with pre-counted values (e.g. from API response.usage)."""
    global _total_input_tokens, _total_output_tokens, _total_llm_calls
    input_tokens = max(0, int(input_tokens or 0))
    output_tokens = max(0, int(output_tokens or 0))

    with _lock:
        _total_input_tokens += input_tokens
        _total_output_tokens += output_tokens
        _total_llm_calls += 1

    ctx = _get_ctx()
    if ctx is not None:
        with _ctx_lock:
            ctx["input_tokens"] += input_tokens
            ctx["output_tokens"] += output_tokens
            ctx["llm_calls"] += 1
            meta = dict(ctx.get("metadata") or {})
            ctx["details"].append((caller, input_tokens, output_tokens, meta))
        _charge_tracked_tokens(ctx, input_tokens + output_tokens, caller)

    log.info("LLM [%s] -> in:%d out:%d tokens", caller, input_tokens, output_tokens)


def track_response_usage(response, input_text: str = "", output_text: str = "", caller: str = "unknown"):
    """Track an LLM response using provider usage, with tokenizer fallback."""
    usage = getattr(response, "usage", None)
    if usage:
        track_token_usage(
            getattr(usage, "prompt_tokens", 0) or 0,
            getattr(usage, "completion_tokens", 0) or 0,
            caller=caller,
        )
    else:
        update_token_counts(input_text, output_text, caller=caller)


def get_query_summary() -> str:
    """Return a formatted summary string for the current query's token usage."""
    ctx = _get_ctx()
    if ctx is None:
        return "  THIS QUERY: (no tracking context)"
    with _ctx_lock:
        calls = ctx["llm_calls"]
        inp = ctx["input_tokens"]
        out = ctx["output_tokens"]
        details = list(ctx["details"])

    lines = [f"  THIS QUERY: {calls} LLM calls"]
    if calls > 0:
        for item in details:
            caller, i, o = item[:3]
            meta = item[3] if len(item) > 3 else {}
            suffix = ""
            if meta.get("provider") or meta.get("model"):
                suffix = f" provider={meta.get('provider') or ''} model={meta.get('model') or ''}"
            lines.append(f"    {caller}: in={i}, out={o}{suffix}")
        lines.append(f"    Total: in={inp}, out={out}, combined={inp + out}")
    with _lock:
        lines.append(
            f"  SERVER LIFETIME: {_total_llm_calls} LLM calls, "
            f"in={_total_input_tokens}, out={_total_output_tokens}"
        )
    return "\n".join(lines)


def get_query_token_data() -> dict:
    """Return current query token data as a structured dict for DB logging."""
    ctx = _get_ctx()
    if ctx is None:
        return {"llm_calls": 0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "calls": []}
    with _ctx_lock:
        return {
            "llm_calls": ctx["llm_calls"],
            "input_tokens": ctx["input_tokens"],
            "output_tokens": ctx["output_tokens"],
            "total_tokens": ctx["input_tokens"] + ctx["output_tokens"],
            "request_id": (ctx.get("metadata") or {}).get("request_id"),
            "provider": (ctx.get("metadata") or {}).get("provider"),
            "model": (ctx.get("metadata") or {}).get("model"),
            "company_id": (ctx.get("metadata") or {}).get("company_id"),
            "user_id": (ctx.get("metadata") or {}).get("user_id"),
            "calls": [
                {
                    "caller": item[0],
                    "input": item[1],
                    "output": item[2],
                    "request_id": (item[3] if len(item) > 3 else {}).get("request_id"),
                    "provider": (item[3] if len(item) > 3 else {}).get("provider"),
                    "model": (item[3] if len(item) > 3 else {}).get("model"),
                }
                for item in ctx["details"]
            ],
        }


def count_tokens(text: str, model: str = "gpt-3.5-turbo") -> int:
    if not text:
        return 0
    if tiktoken is not None:
        try:
            encoding = tiktoken.encoding_for_model(model)
        except Exception:
            encoding = tiktoken.get_encoding("cl100k_base")
        return len(encoding.encode(text or ""))

    # Conservative fallback: split words and punctuation, then add a small
    # buffer for subword tokenization. This keeps quota/logging approximate
    # instead of making a missing tokenizer a startup failure.
    pieces = re.findall(r"\w+|[^\w\s]", str(text), flags=re.UNICODE)
    return int(len(pieces) * 1.25) + 1
