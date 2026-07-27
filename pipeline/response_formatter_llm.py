"""
LLM-based natural reply for ALL query result shapes.

Used by response_formatter.format_response() as the PRIMARY path for every
result — single-row scalars, ranked lists, trends, entity lookups, etc.
Template formatters are kept as a silent fallback in case the LLM fails.

Follow-up handling uses native multi-turn messages (role: user / assistant)
so the model treats the prior Q&A as a real prior turn and naturally carries
the subject, filters, and time period forward.
"""

import re
from datetime import datetime as _dt
from decimal import Decimal
from typing import Optional, Union
from utils.logger import log
from utils.prompt_contracts import (
    UNTRUSTED_DATA_RULES,
    create_short_chat_completion,
    create_structured_chat_completion,
)


_SYSTEM_PROMPT_TEMPLATE = (
    "You are a professional ERP assistant. Convert a database query result into "
    "a clear, concise, user-friendly English response.\n\n"
    "RULES:\n"
    "- No preamble ('Sure!', 'Great!', 'Certainly!'). Get straight to the answer.\n"
    "- SINGLE scalar result: reply in ONE short sentence (≤30 words).\n"
    "- RANKED / TOP-N list: one-line intro + numbered list, "
    "e.g. '1. Ahmed — {currency} 45,000'. Show all rows provided.\n"
    "- TREND (monthly/weekly/daily breakdown): one-line intro + each period on its own line.\n"
    "- MULTIPLE records: short intro mentioning the count + a compact numbered list.\n"
    "  List EXACTLY the rows provided in the data — do not skip any, do not invent extras.\n"
    "  If the data ends with '(and X more rows)', append EXACTLY '...and X more.' where X is the\n"
    "  number stated in that note — copy it verbatim, never recalculate it yourself.\n"
    "  NEVER add '...and 0 more.' — omit the suffix entirely when there are no hidden rows.\n"
    "- SUPERLATIVE queries (highest, lowest, most, least, best, worst): always state BOTH "
    "the identifying attribute (date, name, period) AND the numeric value in the same sentence. "
    "Example: 'The highest sales were on 27 January 2026 with {currency} 75,000.'\n"
    "- DATES: always display as 'DD Month YYYY' (e.g. '27 January 2026'). "
    "Never output YYYY-MM-DD format.\n"
    "- Use EXACT numbers from the database — copy them digit-for-digit, do NOT re-round.\n"
    "- IDENTIFIERS: invoice/order/receipt numbers, codes, and IDs are literal labels, "
    "not quantities. Never add thousands separators or currency to them.\n"
    "- CURRENCY: prefix all monetary values with '{currency}' only (never $, USD, INR, Rs, SAR).\n"
    "- MONTH NUMBERS: convert numeric months to full names (e.g. 4→April, 11→November).\n"
    "- YEAR values: display as plain 4-digit years. Never add currency prefix to a year.\n"
    "- If value is 0 or null, say so plainly (e.g. 'no sales recorded').\n"
    "- Mention the time period naturally if one is provided (e.g. 'in 2026', "
    "'for January 2026', 'this year').\n"
    "- Use minimal **bold** only for column names in list headers. "
    "No markdown headers (#) or code blocks.\n"
    "- On a follow-up, carry the prior subject/filters/period forward so the "
    "sentence stands alone without the user needing to re-read the question."
)
_SYSTEM_PROMPT_TEMPLATE += UNTRUSTED_DATA_RULES

# Compact production prompt. The formatter sees only a small row preview and a
# total row count, so the instruction block should stay short and stable.
_SYSTEM_PROMPT_TEMPLATE = (
    "You are a professional ERP assistant. Turn database results into concise, "
    "user-friendly business answers.\n"
    "Rules:\n"
    "- No preamble. Answer directly.\n"
    "- Use the exact values provided; do not invent, recalculate, or re-round.\n"
    "- For one scalar, answer in one short sentence.\n"
    "- For ranked/list results, mention total row count, then show a compact "
    "numbered preview using the rows provided.\n"
    "- If the data includes '(and X more rows)', end with exactly '...and X more.'; "
    "never say '...and 0 more.'\n"
    "- Dates must be human-readable, e.g. '10 March 2026', not YYYY-MM-DD.\n"
    "- Invoice/order/receipt/quotation numbers, codes, IDs, years, and month "
    "numbers are labels, not amounts; never add currency or thousands separators "
    "to them.\n"
    "- Monetary values use only this currency prefix: '{currency}'.\n"
    "- Mention the time period naturally when one is supplied.\n"
    "- On follow-ups, make the answer stand alone using the current resolved "
    "question and result.\n"
)
_SYSTEM_PROMPT_TEMPLATE += UNTRUSTED_DATA_RULES

# Hard cap on rows shown in the chat preview.
# For more rows the response ends with "...and X more." and the user downloads Excel.
# Set to 3 (down from 5): reduces input tokens to the response formatter by ~25%
# for multi-row results while still giving enough context for a meaningful reply.
# Full data is always available in the Excel download.
_MAX_LLM_ROWS = 3

# Identifier-column name tokens that must NOT receive comma-formatting
# (year 2025 must not become "2,025"; month 1 stays "1" for the LLM to name).
_ID_COL_TOKENS = frozenset({
    "NO", "NUMBER", "CODE", "ID", "YEAR", "MONTH", "DAY",
    "WEEK", "QUARTER", "DATE",
})
_MONEY_COL_TOKENS = frozenset({
    "AMOUNT", "BALANCE", "COST", "DISCOUNT", "GROSS", "NET", "PRICE",
    "REVENUE", "SALES", "TOTAL", "VALUE", "VAT", "GST", "TAX",
})
_NON_MONEY_COL_TOKENS = frozenset({
    "COUNT", "DATE", "DAY", "ID", "MONTH", "NO", "NUMBER", "QTY",
    "QUANTITY", "WEEK", "YEAR",
})

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(:\d{2})?)?$")
_MONTH_NAMES_FULL = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]


def _reformat_iso_date(v: str) -> str:
    """Convert '2026-01-27' or '2026-01-27T...' → '27 January 2026'."""
    try:
        parts = str(v)[:10].split("-")
        year, month, day = int(parts[0]), int(parts[1]), int(parts[2])
        return f"{day} {_MONTH_NAMES_FULL[month - 1]} {year}"
    except Exception:
        return v


def _is_id_col(col: str) -> bool:
    raw = str(col or "")
    split_camel = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", raw)
    tokens = re.findall(r"[A-Za-z]+", split_camel.upper())
    compact = "".join(tokens)
    return (
        any(t in _ID_COL_TOKENS for t in tokens)
        or any(compact.endswith(t) for t in ("NO", "NUMBER", "CODE", "ID"))
    )


def _is_money_col(col: str) -> bool:
    raw = str(col or "")
    split_camel = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", raw)
    tokens = set(re.findall(r"[A-Za-z]+", split_camel.upper()))
    if not tokens or tokens & _NON_MONEY_COL_TOKENS:
        return False
    return bool(tokens & _MONEY_COL_TOKENS)


def _is_null_as_zero_col(col: str) -> bool:
    raw = str(col or "")
    split_camel = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", raw)
    tokens = set(re.findall(r"[A-Za-z]+", split_camel.upper()))
    compact = "".join(tokens)
    zero_tokens = _MONEY_COL_TOKENS | {"COUNT", "QTY", "QUANTITY", "SUM"}
    return bool(tokens & zero_tokens) or any(token in compact for token in zero_tokens)


def _numeric_fingerprint(value) -> Optional[str]:
    text = str(value if value is not None else "").strip()
    if not text:
        return None
    text = re.sub(r"[^\d+\-.,]", "", text)
    text = text.replace(",", "")
    if not re.search(r"\d", text):
        return None
    try:
        dec = Decimal(text)
    except Exception:
        return None
    if dec == dec.to_integral_value():
        return str(int(dec))
    return format(dec.normalize(), "f").rstrip("0").rstrip(".")


def _reply_number_fingerprints(reply: str) -> set[str]:
    out: set[str] = set()
    for match in re.findall(r"(?<![A-Za-z])[-+]?\d[\d,]*(?:\.\d+)?", str(reply or "")):
        fp = _numeric_fingerprint(match)
        if fp is not None:
            out.add(fp)
    return out


def _preview_money_values(rows: Union[dict, list]) -> list[dict]:
    row_list = [rows] if isinstance(rows, dict) else list(rows or [])[:_MAX_LLM_ROWS]
    values: list[dict] = []
    for row in row_list:
        if not isinstance(row, dict):
            continue
        formatted = _preformat_row(row)
        for col, raw_value in row.items():
            if not _is_money_col(col):
                continue
            fp = _numeric_fingerprint(raw_value)
            if fp is None or fp == "0":
                continue
            values.append({
                "column": col,
                "fingerprint": fp,
                "display": str(formatted.get(col, raw_value)),
            })
    return values


def _enforce_money_fidelity(reply: str, rows: Union[dict, list], currency: str) -> Optional[str]:
    """Reject or repair LLM replies that changed DB monetary values.

    The reply model may phrase the answer, but it is not allowed to calculate.
    This guard compares the prose against the exact row preview sent to it.
    """
    expected = _preview_money_values(rows)
    if not expected or not reply:
        return reply

    reply_numbers = _reply_number_fingerprints(reply)
    missing = [item for item in expected if item["fingerprint"] not in reply_numbers]
    if not missing:
        return reply

    has_currency = bool(re.search(rf"{re.escape(currency)}\s*[-+]?\d", reply, re.IGNORECASE))
    has_amount_word = bool(re.search(r"\b(amount|balance|cost|gross|net|price|revenue|sales|total|value|vat|gst|tax)\b", reply, re.IGNORECASE))
    has_wrong_zero = bool(re.search(rf"{re.escape(currency)}\s*0(?:\.00)?\b", reply, re.IGNORECASE))

    # Safe repair for the common single-row/single-amount failure: the LLM
    # copied the shape correctly but replaced the amount with zero.
    if has_wrong_zero and len(expected) == 1:
        fixed = re.sub(
            rf"{re.escape(currency)}\s*0(?:\.00)?\b",
            f"{currency} {expected[0]['display']}",
            reply,
            count=1,
            flags=re.IGNORECASE,
        )
        log.warning(
            "REPLY-LLM money fidelity repaired: column=%s expected=%s",
            expected[0]["column"],
            expected[0]["display"],
        )
        return fixed

    if has_wrong_zero or has_currency or has_amount_word:
        log.warning(
            "REPLY-LLM money fidelity failed: missing=%s reply=%r",
            [(item["column"], item["display"]) for item in missing[:5]],
            reply[:200],
        )
        return None
    return reply


def _format_identifier_value(value):
    """Render numeric identifiers literally, including already-formatted values."""
    if isinstance(value, Decimal):
        return str(int(value)) if value == value.to_integral_value() else str(value)
    if isinstance(value, float) and value == int(value):
        return str(int(value))
    if isinstance(value, int):
        return str(value)
    if isinstance(value, str) and re.fullmatch(r"\s*[+-]?\d{1,3}(?:,\d{3})+\s*", value):
        return value.strip().replace(",", "")
    return value


def _normalize_identifier_rendering(reply: str, rows: Union[dict, list]) -> str:
    """Remove thousands separators the LLM may add to numeric identifiers."""
    row_list = [rows] if isinstance(rows, dict) else rows
    for row in row_list or []:
        for col, value in row.items():
            if not _is_id_col(col):
                continue
            literal = str(_format_identifier_value(value)).strip()
            if not re.fullmatch(r"[+-]?\d+", literal):
                continue
            grouped = f"{int(literal):,}"
            if grouped != literal:
                reply = re.sub(rf"(?<!\d){re.escape(grouped)}(?!\d)", literal, reply)
    return reply


def _strip_wrong_currency(text: str, currency: str) -> str:
    """Replace any $ / USD / INR / Rs. / SAR the model emitted with the
    company's configured currency symbol."""
    if not text:
        return text
    text = re.sub(r"\$\s*(?=[\d])", f"{currency} ", text)
    text = re.sub(
        r"\b(?:USD|INR|Rs\.?|SAR|SR|ر\.س|₹)\s*(?=[\d])",
        f"{currency} ",
        text,
        flags=re.IGNORECASE,
    )
    return text


def _preformat_row(row: dict) -> dict:
    """Format numeric values with commas for display, but skip identifier/
    year/month/day columns so '2025' stays '2025', not '2,025'.
    Converts ISO date strings to 'DD Month YYYY' before sending to the LLM."""
    out = {}
    for k, v in row.items():
        if v is None and _is_null_as_zero_col(k):
            out[k] = "0"
        elif isinstance(v, str) and _ISO_DATE_RE.match(v):
            out[k] = _reformat_iso_date(v)
        elif _is_id_col(k):
            # Keep raw — LLM will interpret year/month numbers correctly
            out[k] = _format_identifier_value(v)
        elif isinstance(v, float) and v == int(v):
            out[k] = f"{int(v):,}"
        elif isinstance(v, int):
            out[k] = f"{v:,}"
        elif isinstance(v, Decimal):
            if v == v.to_integral_value():
                out[k] = f"{int(v):,}"
            else:
                out[k] = f"{v:,.2f}"
        else:
            out[k] = v
    return out


def _rows_to_text(rows: list) -> str:
    """Render up to _MAX_LLM_ROWS as compact key=value lines for the LLM."""
    n = len(rows)
    display = rows[:_MAX_LLM_ROWS]
    lines = []
    for row in display:
        formatted = _preformat_row(row)
        pairs = ", ".join(f"{c}={v!r}" for c, v in formatted.items())
        lines.append(f"  {{{pairs}}}")
    result = "\n".join(lines)
    if n > _MAX_LLM_ROWS:
        result += f"\n  (and {n - _MAX_LLM_ROWS} more rows)"
    return result


def _format_current_user_message(
    user_query: str,
    rows: Union[dict, list],
    date_label: str,
    is_followup: bool,
) -> str:
    """Build the current-turn user message with the question and DB result."""
    parts = [user_query.strip()]

    if isinstance(rows, dict):
        # Single row (legacy call path)
        row_fmt = _preformat_row(rows)
        pairs = ", ".join(f"{c} = {v!r}" for c, v in row_fmt.items())
        result_block = f"(Database result: {pairs}"
        if date_label:
            result_block += f"; period: {date_label}"
        result_block += ".)"
    else:
        # List of rows
        rows_text = _rows_to_text(rows)
        result_block = f"(Database result — {len(rows)} row(s)"
        if date_label:
            result_block += f"; period: {date_label}"
        result_block += f":\n{rows_text}\n)"

    parts.append(result_block)

    if is_followup:
        parts.append(
            "Follow-up context provided. Re-state the subject/period from the earlier turn "
            "only if the current question is about the SAME subject. If the question names "
            "its own subject, answer it standalone and ignore the earlier subject."
        )
    return "\n\n".join(parts)


def try_llm_reply(
    groq_client,
    model: str,
    user_query: str,
    rows: Union[dict, list],
    date_label: str = "",
    context=None,
    sql_for_period: str = "",
    today_iso: str = "",
) -> Optional[str]:
    """Ask the LLM for a natural-language reply for any result shape.

    Accepts either a single row (dict) or multiple rows (list of dicts).
    Returns the reply string on success, or None on any failure so the caller
    can fall back to the template formatter.

    Merge B: when both `sql_for_period` and `today_iso` are supplied, the same
    LLM call also emits a period label + alternatives. Result is stored on
    `context.llm_period_info` so the presenter can skip its own period_labeler
    LLM call. The returned string still contains only the reply text.
    """
    if not groq_client or not model or rows is None:
        return None
    if isinstance(rows, list) and len(rows) == 0:
        return None

    is_followup = bool(context is not None and getattr(context, "is_followup", False))

    current_user_msg = _format_current_user_message(
        user_query, rows, date_label, is_followup,
    )

    # Merge B: extend the user message with SQL WHERE + today so the model can
    # also identify the active period filter in the same response.
    want_period = bool(sql_for_period and today_iso)
    if want_period:
        _where = ""
        _wm = re.search(
            r"\bWHERE\b(.+?)(?:\bGROUP\b|\bORDER\b|\bHAVING\b|$)",
            sql_for_period, re.IGNORECASE | re.DOTALL,
        )
        if _wm:
            _where = _wm.group(1).strip()[:600]
        current_user_msg += (
            f"\n\nPERIOD CONTEXT:\n"
            f"Today: {today_iso}\n"
            f"SQL WHERE: {_where or '(none)'}"
        )

    try:
        from pipeline.response_formatter import get_currency_symbol
        currency_symbol = get_currency_symbol()
    except Exception:
        currency_symbol = "Rs"

    system_prompt = _SYSTEM_PROMPT_TEMPLATE.format(currency=currency_symbol)
    if want_period:
        # Append period-emission instructions and switch response shape to JSON.
        system_prompt += (
            "\n\nOUTPUT FORMAT — strict JSON, one object, no markdown:\n"
            '{"reply": "<the prose answer per the rules above>",'
            ' "period": "<short label, e.g. \'Jan 2026\', \'last 3 months\', \'\'>",'
            ' "alternatives": ["<peer period 1>", "<peer period 2>", "<peer period 3>"]}\n'
            "Rules for the period block:\n"
            "- period: short human label tied to the SQL WHERE clause and today's date. "
            'Empty string "" if no date filter exists.\n'
            "- alternatives: 3 sensible peer periods the user could switch to "
            "(never repeat period itself).\n"
            "- reply: same formatting/rules as defined above — prose only, no JSON inside."
        )
    messages = [{"role": "system", "content": system_prompt}]

    prior_q_used = ""
    prior_a_used = ""
    if is_followup:
        prior_q = (getattr(context, "prior_question", None) or "").strip()
        prior_a = (getattr(context, "prior_answer", None) or "").strip()
        prior_a_short = prior_a.split("\n", 1)[0].strip() if prior_a else ""
        if prior_q and prior_a_short:
            messages.append({"role": "user", "content": prior_q})
            messages.append({"role": "assistant", "content": prior_a_short})
            prior_q_used = prior_q
            prior_a_used = prior_a_short

    messages.append({"role": "user", "content": current_user_msg})

    # Budget by display cells (rows × cols). A side-by-side multi-metric merge
    # is shaped as 1 row × N labeled columns and needs more than the old
    # scalar budget — otherwise the reply truncates after the first metric.
    n_rows = 1 if isinstance(rows, dict) else len(rows)
    if isinstance(rows, dict):
        n_cols = len(rows)
    elif rows and isinstance(rows[0], dict):
        n_cols = len(rows[0])
    else:
        n_cols = 1
    # Budget: at most _MAX_LLM_ROWS rows shown in chat, 400-token cap keeps
    # responses concise and cost-controlled.  Full data is in the Excel download.
    max_tokens = max(120, min(80 + min(n_rows, _MAX_LLM_ROWS) * n_cols * 12, 400))

    try:
        log.info(
            "REPLY-LLM request: followup=%s rows=%d prior_q=%r current=%r",
            is_followup,
            n_rows,
            prior_q_used[:80],
            current_user_msg[:200].replace("\n", " | "),
        )
    except Exception:
        pass

    try:
        _call_kwargs = dict(
            model=model,
            messages=messages,
            max_tokens=max_tokens + (60 if want_period else 0),
            temperature=0,
            timeout=20,
        )
        if want_period:
            _call_kwargs["response_format"] = {"type": "json_object"}
            resp = create_structured_chat_completion(
                groq_client,
                _call_kwargs,
                caller="RESPONSE FORMATTER WITH PERIOD",
            )
        else:
            resp = create_short_chat_completion(
                groq_client,
                _call_kwargs,
                caller="RESPONSE FORMATTER",
                minimum_output_tokens=512,
            )
        raw_content = (resp.choices[0].message.content or "").strip()

        # Merge B: when JSON mode is on, the response is {reply, period, alternatives}.
        # Otherwise it's plain prose. Period info is stashed on the context.
        reply = raw_content
        if want_period:
            import json as _json
            try:
                _data = _json.loads(raw_content)
                if isinstance(_data, dict):
                    reply = str(_data.get("reply") or "").strip()
                    _period = str(_data.get("period") or "").strip()
                    _alts_raw = _data.get("alternatives") or []
                    _alts = [str(a) for a in _alts_raw if a][:4] if isinstance(_alts_raw, list) else []
                    if context is not None and _period:
                        try:
                            context.llm_period_info = {"period": _period, "alternatives": _alts}
                            log.info(
                                "PERIOD-LABEL (merged): '%s' | alts=%s",
                                _period, _alts,
                            )
                        except Exception:
                            pass
            except Exception as _je:
                log.debug("merged JSON parse failed (%s) — falling back to template", _je)
                return None

        # Token tracking
        try:
            usage = getattr(resp, "usage", None)
            if usage and getattr(usage, "prompt_tokens", None) is not None:
                from utils.token_tracker import track_token_usage
                track_token_usage(
                    input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                    output_tokens=getattr(usage, "completion_tokens", 0) or 0,
                    caller="response_formatter_llm",
                )
            else:
                from utils.token_tracker import update_token_counts
                prompt_text = "\n".join(m["content"] for m in messages)
                update_token_counts(
                    prompt_text, reply,
                    caller="response_formatter_llm",
                )
        except Exception as tok_err:
            log.debug("token tracking failed for response_formatter_llm: %s", tok_err)

        if reply.startswith('"') and reply.endswith('"'):
            reply = reply[1:-1].strip()
        reply = _strip_wrong_currency(reply, currency_symbol)
        reply = _normalize_identifier_rendering(reply, rows)
        reply = _enforce_money_fidelity(reply, rows, currency_symbol)
        if reply is None:
            return None
        # Strip "...and 0 more." — LLM sometimes emits this when all rows are shown.
        # All other "...and X more." suffixes are correct (X rows were hidden).
        reply = re.sub(r"\s*\.\.\.and 0 more\.?", "", reply, flags=re.IGNORECASE).strip()
        if len(reply) < 3:
            return None
        log.info("REPLY-LLM response (followup=%s, rows=%d): %s", is_followup, n_rows, reply[:200])
        return reply

    except Exception as e:
        log.debug("LLM reply failed (%s) — falling back to template", e)
        return None


def period_label_lookup(date_keyword: str) -> dict:
    """Deterministic period label — no LLM, no tokens."""
    from config import PERIOD_LABEL_MAP
    from pipeline.response_formatter import _resolve_period_display

    _empty: dict = {"period": "", "alternatives": []}
    if not date_keyword or date_keyword == "EXPLICIT":
        return _empty
    entry = PERIOD_LABEL_MAP.get(date_keyword)
    if not entry:
        return _empty
    label, alts = entry
    resolved = _resolve_period_display(label) or label
    log.info("PERIOD-LABEL (deterministic): %s → %s | alts=%s", date_keyword, resolved, list(alts))
    return {"period": resolved, "alternatives": list(alts)}


def _explicit_period_alternatives(keyword: str) -> list[str]:
    """Suggest nearby periods for explicit month/range keywords."""
    if not keyword:
        return []

    m = re.match(r"^EXPLICIT_M(\d{1,2})_(\d{4})$", keyword)
    if m:
        month = int(m.group(1))
        year = int(m.group(2))
        prev_month = month - 1 or 12
        prev_year = year - 1 if month == 1 else year
        next_month = month + 1 if month < 12 else 1
        next_year = year + 1 if month == 12 else year
        same_month_last_year = f"{_MONTH_NAMES_FULL[month - 1]} {year - 1}"
        return [
            f"{_MONTH_NAMES_FULL[prev_month - 1]} {prev_year}",
            f"{_MONTH_NAMES_FULL[next_month - 1]} {next_year}",
            same_month_last_year,
        ]

    m = re.match(r"^EXPLICIT_RANGE_(\d{4}-\d{2}-\d{2})_(\d{4}-\d{2}-\d{2})$", keyword)
    if m:
        try:
            start = _dt.fromisoformat(m.group(1)).date()
            end = _dt.fromisoformat(m.group(2)).date()
            span_days = max(1, (end - start).days)
        except Exception:
            return ["last month", "this month", "last 3 months"]

        if span_days <= 31:
            return ["last month", "this month", "last 3 months"]
        if span_days <= 92:
            return ["this quarter", "last 3 months", "last 6 months"]
        if span_days <= 183:
            return ["last 6 months", "this year", "last 12 months"]
        return ["this year", "last year", "last 12 months"]

    return []


_PERIOD_LABEL_SYSTEM = (
    "You are an ERP assistant. Given a user query and a T-SQL WHERE clause, "
    "identify the active time filter and return STRICT JSON (no extra text):\n"
    '{"period":"<label>","alternatives":["<alt1>","<alt2>","<alt3>"]}\n'
    "Rules:\n"
    '- period: short human label like "this month", "last 3 months", "Q1 2026", '
    '"Jan 2026", "last 7 days". Empty string "" if no date filter exists.\n'
    "- alternatives: 3 sensible peer periods the user could switch to (never repeat period).\n"
    "- Use today's date context if needed.\n"
    "Output ONLY the JSON object, nothing else."
)


def generate_period_label(
    groq_client,
    model: str,
    rewritten_query: str,
    sql: str,
    today_iso: str,
) -> dict:
    """Ask the LLM to phrase the active time filter as a human label + alternatives."""
    _empty = {"period": "", "alternatives": []}
    if not groq_client or not model:
        return _empty

    from pipeline.context_resolver import period_label_from_keyword
    from pipeline.date_utils import detect_date_keyword, parse_explicit_date_keyword

    import re as _re
    _where = ""
    _wm = _re.search(r"\bWHERE\b(.+?)(?:\bGROUP\b|\bORDER\b|\bHAVING\b|$)",
                     (sql or ""), _re.IGNORECASE | _re.DOTALL)
    if _wm:
        _where = _wm.group(1).strip()[:600]

    user_msg = (
        f"Today: {today_iso}\n"
        f"User query: {(rewritten_query or '')[:200]}\n"
        f"SQL WHERE: {_where or '(none)'}"
    )

    try:
        resp = create_structured_chat_completion(
            groq_client,
            {
                "model": model,
                "messages": [
                    {"role": "system", "content": _PERIOD_LABEL_SYSTEM},
                    {"role": "user", "content": user_msg},
                ],
                "max_tokens": 90,
                "temperature": 0,
                "timeout": 10,
                "response_format": {"type": "json_object"},
            },
            caller="PERIOD LABELER",
        )
        raw = (resp.choices[0].message.content or "").strip()

        try:
            usage = getattr(resp, "usage", None)
            if usage and getattr(usage, "prompt_tokens", None) is not None:
                from utils.token_tracker import track_token_usage
                track_token_usage(
                    input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                    output_tokens=getattr(usage, "completion_tokens", 0) or 0,
                    caller="period_labeler",
                )
            else:
                from utils.token_tracker import update_token_counts
                update_token_counts(_PERIOD_LABEL_SYSTEM + user_msg, raw, caller="period_labeler")
        except Exception:
            pass

        _jm = _re.search(r"\{.*\}", raw, _re.DOTALL)
        if _jm:
            import json as _json
            try:
                data = _json.loads(_jm.group(0))
                period = (data.get("period") or "").strip()
                alts = [str(a) for a in (data.get("alternatives") or []) if a][:4]
                if not period:
                    log.debug("period_label JSON returned empty period â€” using deterministic fallback")
                    raise ValueError("empty period")
                log.info("PERIOD-LABEL: '%s' | alts=%s", period, alts)
                return {"period": period, "alternatives": alts}
            except Exception as _je:
                log.debug("period_label JSON parse failed (%s) — using deterministic fallback", _je)
    except Exception as e:
        log.debug("generate_period_label failed (%s)", e)

    keyword = detect_date_keyword(rewritten_query) or detect_date_keyword(sql or "")
    if keyword == "EXPLICIT":
        keyword = parse_explicit_date_keyword(rewritten_query or sql or "")
    period_info = period_label_lookup(keyword)
    if period_info.get("period") or period_info.get("alternatives"):
        log.info(
            "PERIOD-LABEL (deterministic fallback): %s → %s | alts=%s",
            keyword,
            period_info.get("period", ""),
            period_info.get("alternatives", []),
        )
        return period_info

    period = period_label_from_keyword(keyword)
    if period:
        alts = _explicit_period_alternatives(keyword)
        log.info("PERIOD-LABEL (deterministic fallback): %s → %s | alts=%s", keyword, period, alts)
        return {"period": period, "alternatives": alts}

    return _empty
