"""
Presenter node — deterministic, zero LLM calls for standard queries.

Wraps pipeline/response_formatter.format_response and rebuilds QueryContext
from the final SQL + query. Handles both DB (SQL result) and PDF (RAG answer)
paths, as well as immediate responses (greetings, non-ERP, etc.).
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Optional, List, Dict

from utils.logger import log
from utils.output_sanitizer import sanitize_payload
from pipeline.intent_classifier import Intent
from pipeline.query_context import QueryContext, _format_date_range_label
from agents.state import AgentState

if TYPE_CHECKING:
    from agents.dependencies import AgentDependencies


_SQL_FUNCTIONS = frozenset({
    "DATEFROMPARTS", "YEAR", "MONTH", "DAY", "GETDATE", "DATEADD", "DATEDIFF",
    "SUM", "COUNT", "AVG", "MIN", "MAX", "CAST", "CONVERT", "ISNULL", "COALESCE",
    "ROW_NUMBER", "RANK", "DENSE_RANK", "NTILE", "LEAD", "LAG",
    "FIRST_VALUE", "LAST_VALUE", "CASE", "NULLIF",
})

_TIME_KEYWORDS = {
    "today": "today", "yesterday": "yesterday",
    "this week": "this week", "last week": "last week",
    "this month": "this month", "last month": "last month",
    "this year": "this year", "last year": "last year",
}

_MONTH_NAMES = (
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
)
_MONTH_NAMES_TITLE = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)

_INTENT_MAP = {
    "db_query": Intent.AGGREGATION,   # Fallback; detect_category refines below
    "pdf_query": Intent.UNKNOWN,
    "greeting": Intent.GREETING,
    "farewell": Intent.FAREWELL,
    "thanks": Intent.THANKS,
    "chitchat": Intent.SMALL_TALK,
    "non_erp": Intent.NON_ERP,
    "vague": Intent.UNKNOWN,
    "meta_followup": Intent.FOLLOWUP,
    "schema_query": Intent.SCHEMA_QUERY,
}

_NULL_NUMERIC_AGGREGATE_TOKENS = frozenset({
    "TOTAL", "SUM", "AMOUNT", "SALES", "REVENUE", "BALANCE", "GROSS",
    "NET", "VALUE", "COST", "PRICE", "VAT", "GST", "TAX", "COUNT",
    "QTY", "QUANTITY",
})


def _is_null_numeric_aggregate_alias(col: str) -> bool:
    split_camel = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(col or ""))
    tokens = set(re.findall(r"[A-Za-z]+", split_camel.upper()))
    return bool(tokens & _NULL_NUMERIC_AGGREGATE_TOKENS)


def _normalize_null_numeric_aggregate_rows(rows: list) -> list:
    """Treat SQL NULL from empty SUM-style aggregates as display zero."""
    if not rows or len(rows) != 1 or not isinstance(rows[0], dict):
        return rows
    row = rows[0]
    if not row or not all(value is None for value in row.values()):
        return rows
    if not all(_is_null_numeric_aggregate_alias(str(col or "")) for col in row):
        return rows
    return [{col: 0 for col in row}]


def _build_query_context(
    sql: str,
    query: str,
    rows: list,
    base_question: Optional[str] = None,
    is_followup: bool = False,
) -> QueryContext:
    """Rebuild QueryContext from final SQL and query (mirrors app.py:_build_query_context)."""
    ctx = QueryContext()
    ctx.is_followup = bool(is_followup)
    ctx.base_question = base_question
    sql_upper = (sql or "").upper()
    q_lower = (query or "").lower()

    for fn in ("SUM", "COUNT", "AVG", "MAX", "MIN"):
        if fn + "(" in sql_upper:
            ctx.agg_fn = fn
            break

    agg_match = re.search(r'(?:SUM|COUNT|AVG|MAX|MIN)\s*\(\s*(?:\w+\.)?([\w]+)\s*\)', sql or '', re.IGNORECASE)
    if agg_match:
        ctx.metric = agg_match.group(1)

    # Find first GROUP BY column — skip SQL function names (DATEFROMPARTS, YEAR, MONTH etc.)
    # and handle bracket-enclosed column names like [Product Name].
    for gb_match in re.finditer(r'GROUP\s+BY\s+(?:(\[[^\]]+\])|([\w]+))', sql or '', re.IGNORECASE):
        dim = gb_match.group(1) or gb_match.group(2)
        if dim and dim.upper() not in _SQL_FUNCTIONS:
            ctx.dimension = dim.strip('[]')
            break

    top_match = re.search(r'TOP\s+(\d+)', sql or '', re.IGNORECASE)
    if top_match:
        ctx.top_n = int(top_match.group(1))

    for phrase, label in _TIME_KEYWORDS.items():
        if phrase in q_lower:
            ctx.time_period = label
            break

    if not ctx.time_period:
        for mn in _MONTH_NAMES:
            if mn in q_lower:
                ctx.time_period = mn.title()
                break

    if not ctx.time_period and sql:
        dates = re.findall(r"'(\d{4}-\d{2}-\d{2})'", sql)
        if len(dates) >= 2:
            ctx.time_period = _format_date_range_label(dates[0], dates[-1])
        elif len(dates) == 1:
            ctx.time_period = _format_date_range_label(dates[0], dates[0])

    if not ctx.dimension and rows:
        for k in list(rows[0].keys()):
            if "DATE" in k.upper():
                ctx.dimension = k
                break

    return ctx


def _month_year_label(year: int, month: int) -> str:
    if 1 <= month <= 12:
        return f"{_MONTH_NAMES_TITLE[month - 1]} {year}"
    return str(year)


def _today_label() -> str:
    from datetime import date

    today = date.today()
    return f"{today.day} {_MONTH_NAMES_TITLE[today.month - 1]} {today.year}"


def _period_label_from_keyword(keyword: Optional[str]) -> str:
    if not keyword:
        return ""
    try:
        from pipeline.response_formatter_llm import period_label_lookup

        info = period_label_lookup(keyword)
        if info.get("period"):
            return str(info["period"])
    except Exception:
        pass
    try:
        from pipeline.context_resolver import period_label_from_keyword

        return period_label_from_keyword(keyword) or ""
    except Exception:
        return ""


def _scope_note_from_sql(sql: str) -> tuple[str, str]:
    """Return a user-facing scope note derived from the executed SQL."""
    if not sql:
        return ("Time period", "All time")

    compact = re.sub(r"\s+", " ", sql or "")
    compact_upper = compact.upper()

    month_match = re.search(
        r"DATEFROMPARTS\s*\(\s*(\d{4})\s*,\s*(\d{1,2})\s*,\s*1\s*\)",
        compact,
        re.IGNORECASE,
    )
    if month_match:
        year = int(month_match.group(1))
        month = int(month_match.group(2))
        return ("Time period", _month_year_label(year, month))

    if re.search(
        r"DATEFROMPARTS\s*\(\s*YEAR\s*\(\s*GETDATE\s*\(\s*\)\s*\)\s*,\s*MONTH\s*\(\s*GETDATE\s*\(\s*\)\s*\)\s*,\s*1\s*\)",
        compact,
        re.IGNORECASE,
    ):
        from datetime import date

        today = date.today()
        return ("Time period", _month_year_label(today.year, today.month))

    older_match = re.search(
        r"DATEDIFF\s*\(\s*DAY\b.+?GETDATE\s*\(\s*\).+?\)\s*>\s*(\d+)",
        compact,
        re.IGNORECASE,
    )
    if not older_match:
        older_match = re.search(
            r"DATEADD\s*\(\s*DAY\s*,\s*-(\d+)\s*,\s*(?:CAST\s*\(\s*)?GETDATE\s*\(\s*\)",
            compact,
            re.IGNORECASE,
        )
    if older_match:
        return ("Date basis", f"Older than {older_match.group(1)} days as of {_today_label()}")

    if "GETDATE()" in compact_upper:
        return ("Date basis", f"As of {_today_label()}")

    return ("Time period", "All time")


def _scope_note_from_state(state: AgentState, sql: str, existing_period_label: str = "") -> tuple[str, str]:
    """Prefer the resolved frame period, then fall back to SQL-derived scope."""
    if existing_period_label:
        return ("Time period", existing_period_label)

    query_frame = state.get("query_frame") or {}
    keyword = (
        state.get("date_keyword")
        or query_frame.get("period_keyword")
        or state.get("effective_period")
    )
    label = _period_label_from_keyword(keyword)
    if label:
        return ("Time period", label)

    return _scope_note_from_sql(sql)


def _append_scope_note(message: str, note_label: str, note_value: str) -> str:
    """Append a deterministic date/scope note without changing response shape."""
    if not message or not note_value:
        return message
    note = f"{note_label}: {note_value}."
    if note.lower() in message.lower():
        return message
    return message.rstrip() + f"\n\n{note}"


def _append_business_context_notes(message: str, state: AgentState, row_count: int) -> str:
    """Append deterministic business context users need to trust the answer."""
    frame = state.get("query_frame") or {}
    notes = []

    tax_mode = frame.get("tax_mode")
    if tax_mode == "excluding_gst":
        notes.append("GST mode: Excluding GST.")
    elif tax_mode == "including_gst":
        notes.append("GST mode: Including GST.")

    if row_count > 0:
        notes.append(f"Rows shown: {row_count}.")

    if not notes:
        return message

    existing = (message or "").lower()
    new_notes = [note for note in notes if note.lower() not in existing]
    if not new_notes:
        return message
    return message.rstrip() + "\n" + "\n".join(new_notes)


def _detect_intent(state: AgentState, example_store) -> Intent:
    """Infer the best Intent for the response formatter."""
    router_intent = state.get("intent", "db_query")
    if router_intent in _INTENT_MAP and router_intent != "db_query":
        return _INTENT_MAP[router_intent]

    # For db_query: use example_store.detect_category if available
    query = state.get("standalone_query", "")
    sql = state.get("final_sql", "")
    if example_store and query:
        try:
            cat = example_store.detect_category(query)
            cat_map = {
                "ranking": Intent.RANKING,
                "aggregation": Intent.AGGREGATION,
                "listing": Intent.LIST,
                "filtering": Intent.FILTER,
                "comparison": Intent.COMPARISON,
                "trend": Intent.TREND,
                "lookup": Intent.ENTITY_LOOKUP,
            }
            intent = cat_map.get(cat, Intent.LIST)
            # SQL-based override for ranking
            if intent != Intent.RANKING and sql:
                q_lower = query.lower().lstrip()
                if re.search(r"\bTOP\s+\d+\b", sql, re.IGNORECASE) and \
                   any(q_lower.startswith(w) for w in ("top ", "best ", "highest ", "most ")):
                    intent = Intent.RANKING
            return intent
        except Exception:
            pass

    return Intent.LIST


def _build_pipeline_failure_message(state: AgentState) -> str:
    """Return a neutral user message for an internal SQL pipeline failure."""
    response_class = state.get("response_class")
    execution_error = state.get("execution_error") or ""

    if response_class == "sql_generation_error":
        return (
            "I couldn't prepare the requested report correctly. "
            "Please try again, or rephrase the request with the details you need."
        )
    if response_class == "sql_validation_error":
        return "I couldn't safely process that request. Please try rephrasing it."
    if response_class == "semantic_contract_error":
        return (
            "I couldn't complete this request accurately. "
            "Please rephrase it or provide a little more detail."
        )

    from pipeline.error_mapper import classify_error
    try:
        classified = classify_error(execution_error)
        if classified.category in {"POOL_EXHAUSTED", "CONNECTION", "TIMEOUT", "PERMISSION"}:
            return classified.user_message
    except Exception:
        pass
    return (
        "I ran into a problem while preparing the requested report. "
        "Please try again or rephrase the request."
    )


def make_presenter_node(deps: "AgentDependencies"):
    """Return a LangGraph node function for the Presenter (deterministic)."""

    example_store = deps.example_store

    def presenter_node(state: AgentState) -> dict:
        intent_str = state.get("intent", "")
        immediate = state.get("immediate_response")
        clarif_payload = state.get("clarification_payload") if state.get("needs_clarification") else None
        execution_error = state.get("execution_error")
        response_class = state.get("response_class")

        # ── 1. Short-circuit responses (greetings, non-erp, vague) ─────────
        if immediate:
            log.info("[Presenter] immediate_response for intent=%s", intent_str)
            final_intent = _INTENT_MAP.get(intent_str, Intent.UNKNOWN)
            return sanitize_payload({
                "final_response": immediate,
                "final_intent": final_intent.value,
            })

        # ── 2. PDF / knowledge answer ────────────────────────────────────────
        # Internal SQL failures are not missing-information clarifications.
        # Handle them first so users never see guessed frame details after a
        # generation, validation, semantic-contract, or execution failure.
        if response_class or execution_error:
            msg = _build_pipeline_failure_message(state)
            log.info(
                "[Presenter] pipeline failure stage=%s class=%s",
                state.get("failure_stage"),
                response_class or "unclassified",
            )
            return sanitize_payload({
                "final_response": msg,
                "final_intent": Intent.UNKNOWN.value,
                "response_class": response_class or "sql_execution_error",
            })

        if isinstance(clarif_payload, dict) and clarif_payload.get("question"):
            question = clarif_payload.get("question", "Please clarify:")
            log.info("[Presenter] clarification payload preserved")
            return sanitize_payload({
                "final_response": question,
                "final_intent": Intent.UNKNOWN.value,
                "needs_clarification": True,
                "clarification_payload": clarif_payload,
            })

        if intent_str == "pdf_query":
            pdf_answer = state.get("pdf_answer") or "No documentation found."
            pdf_sources = state.get("pdf_sources", [])
            if pdf_sources:
                src_lines = []
                for s in pdf_sources[:3]:
                    if isinstance(s, dict):
                        page = s.get("page") or s.get("page_number")
                        section = s.get("section") or s.get("title", "")
                        if page:
                            src_lines.append(f"p.{page}" + (f" — {section}" if section else ""))
                if src_lines:
                    pdf_answer += f"\n\n📖 *Source: {', '.join(src_lines)}*"
            log.info("[Presenter] PDF answer → %d chars", len(pdf_answer))
            return sanitize_payload({
                "final_response": pdf_answer,
                "final_intent": Intent.PDF_QUERY.value,
            })

        # ── 3. Schema query ─────────────────────────────────────────────────
        # SECURITY: never expose internal table/view names, column names, or
        # database structure. Describe business capabilities only. Schema
        # introspection probes ("what tables", "all columns", "describe table",
        # "data dictionary", etc.) are routed here by:
        #   - Layer 1: SCHEMA regex in pipeline/intent_classifier.py
        #   - Layer 2: LLM router prompt rule in agents/prompts.py
        # Output is still passed through Layer 4 (sanitize_payload) as a
        # final safety net in case anything internal slips into the response.
        if intent_str == "schema_query":
            schema_msg = (
                "I can help you with sales information, including:\n"
                "- **Sales Invoices** — totals, customers, dates, salesman\n"
                "- **Quotations** — value, status, and conversion to invoice\n"
                "- **Enquiries** — pipeline activity and follow-ups\n"
                "- **Sales Returns** — return totals and reasons\n\n"
                "Ask me about sales totals, customer activity, product revenue, "
                "salesman performance, quotation conversions, outstanding balances, "
                "and more.\n\n"
                "_I don't share internal database structure (table names, column "
                "names, schema details)._"
            )
            return sanitize_payload({"final_response": schema_msg, "final_intent": Intent.SCHEMA_QUERY.value})

        # ── 4. DB query result (main path) ──────────────────────────────────
        from pipeline.response_formatter import format_response
        from pipeline.date_utils import detect_date_keyword
        from pipeline.response_formatter_llm import generate_period_label, period_label_lookup

        query = state.get("standalone_query", "")
        sql = state.get("final_sql") or state.get("generated_sql") or ""
        rows = state.get("rows", [])
        rows = _normalize_null_numeric_aggregate_rows(rows)
        is_followup = state.get("is_followup", False)
        base_question = state.get("base_question")
        warnings: List[str] = state.get("warnings", [])
        suggestions: List[str] = state.get("suggestions", [])

        # A DB turn without SQL is an internal generation failure. Genuine
        # missing information is handled above through clarification_payload.
        if not sql:
            failure_state = dict(state)
            failure_state["response_class"] = "sql_generation_error"
            msg = _build_pipeline_failure_message(failure_state)
            log.info("[Presenter] no SQL returned; classified as sql_generation_error")
            return sanitize_payload({
                "final_response": msg,
                "final_intent": Intent.UNKNOWN.value,
                "response_class": "sql_generation_error",
            })

        intent = _detect_intent(state, example_store)
        query_ctx = _build_query_context(sql, query, rows, base_question=base_question, is_followup=is_followup)

        try:
            msg = format_response(
                query,
                rows=rows,
                sql=sql,
                intent=intent,
                context=query_ctx,
            )
        except Exception as exc:
            log.warning("[Presenter] format_response error: %s", exc)
            msg = f"Found {len(rows)} result(s)." if rows else "No data found."

        # Check if date footer will be added - compute this FIRST to decide on fallback message
        _will_show_date_footer = False
        _period_label = ""
        try:
            from pipeline.nl2sql_business_rules import sql_has_identifier_lookup
            has_identifier_pin = sql_has_identifier_lookup(sql)
        except Exception:
            has_identifier_pin = False

        if not has_identifier_pin:
            dk = detect_date_keyword(query)
            period_info = period_label_lookup(dk)
            # Merge B: when the formatter LLM's combined response already
            # returned a period label, reuse it to skip generate_period_label.
            # Falls through to here only when the critic didn't compute period
            # (e.g. verifier disabled or LLM call failed).
            if not period_info.get("period"):
                _cached = getattr(query_ctx, "llm_period_info", None)
                if _cached and _cached.get("period"):
                    period_info = _cached
                    log.info("[Presenter] reusing merged period_info from formatter call")
            if not period_info.get("period") and dk == "EXPLICIT":
                try:
                    from config import LLM_MODEL
                    from utils.llm_client import create_llm_client
                    _gc = create_llm_client(timeout=20.0)
                    from datetime import datetime
                    period_info = generate_period_label(
                        _gc, LLM_MODEL, query, sql, datetime.today().date().isoformat()
                    )
                except Exception:
                    period_info = {}
            _period_label = period_info.get("period") or ""
            period_alts = period_info.get("alternatives") or []

            # Fallback: if regex missed the period (e.g. user typed "yesterdays", "todays",
            # "this months") but _build_query_context already resolved it via substring
            # matching, use that resolved time_period directly.
            if not _period_label and query_ctx and query_ctx.time_period:
                _tp = query_ctx.time_period.lower()
                _keyword_map = {
                    "today": "TODAY", "yesterday": "YESTERDAY",
                    "this week": "THIS_WEEK", "last week": "LAST_WEEK",
                    "this month": "THIS_MONTH", "last month": "LAST_MONTH",
                    "this year": "THIS_YEAR", "last year": "LAST_YEAR",
                }
                _fallback_kw = _keyword_map.get(_tp)
                if _fallback_kw:
                    _fb = period_label_lookup(_fallback_kw)
                    if _fb.get("period"):
                        _period_label = _fb["period"]
                        period_alts = _fb.get("alternatives") or []

            _will_show_date_footer = bool(_period_label and not rows)

        # Cross-column clarification empty-result message — overrides the generic
        # "No data found" when the user picked a column type (Customer / Salesman /
        # Location) but that column returned 0 rows. Surfaces the other columns
        # that DID match so the user can redirect without rephrasing from scratch.
        _resolved_e = state.get("resolved_entities") or {}
        _cc_collision = _resolved_e.get("_cross_column_collision") if isinstance(_resolved_e, dict) else None
        if not rows and _cc_collision:
            _ref = (_cc_collision.get("ref") or "").strip()
            _chosen = (_cc_collision.get("chosen") or "").lower()
            _others = [c for c in (_cc_collision.get("other_cols") or []) if c and c != _chosen]
            _period_phrase = f" in {_period_label}" if _period_label else ""
            _chosen_label = _chosen.title() if _chosen else "the chosen column"
            _ref_label = _ref.title() if _ref else "that"
            _cc_msg = f"No sales found for **{_ref_label}** (as a {_chosen_label}){_period_phrase}."
            if _others:
                _readable = [c.title() for c in _others]
                if len(_readable) == 1:
                    _alt_str = f"a {_readable[0]}"
                elif len(_readable) == 2:
                    _alt_str = f"a {_readable[0]} or {_readable[1]}"
                else:
                    _alt_str = (
                        "a " + ", ".join(_readable[:-1]) + f", or {_readable[-1]}"
                    )
                _cc_msg += (
                    f" '{_ref_label}' also matches {_alt_str} — reply with "
                    + " / ".join(f"'{c.lower()}'" for c in _readable)
                    + " to try a different column."
                )
            msg = _cc_msg
            _will_show_date_footer = False  # suppress generic date footer
            log.info("[Presenter] cross-column empty → friendly message with %d alt(s)", len(_others))

        # Only set fallback message if NO date footer will be shown (date footer will handle the message)
        if not msg or len(msg.strip()) < 3:
            if not _will_show_date_footer:
                msg = "No data found for your query." if not rows else f"Found {len(rows)} records."

        # Append date footer if applicable
        if _period_label and not rows and not _cc_collision:
            alt_str = ", ".join(period_alts[:4])
            footer = f"\n\n📅 No data found for {_period_label}."
            if alt_str:
                footer += f" Try {alt_str}."
            msg += footer

        log.info("[Presenter] DB response → %d chars, intent=%s", len(msg), intent.value)
        # Layer 4 — final sanitizer pass on the LLM-generated response.
        # Guarantees no internal view/column identifier or ODBC artifact
        # reaches the user even if the LLM included one by accident.
        if rows:
            scope_label, scope_value = _scope_note_from_state(state, sql, _period_label)
            msg = _append_scope_note(msg, scope_label, scope_value)
            msg = _append_business_context_notes(msg, state, len(rows))

        return sanitize_payload({
            "final_response": msg,
            "final_intent": intent.value,
        })

    return presenter_node
