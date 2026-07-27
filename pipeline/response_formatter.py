"""
Response Formatter - compact LLM summaries with deterministic template fallback.

Generates natural language responses from query results using templates.
LLM is only used as a last resort for truly ambiguous result shapes.
"""

import re
import random
from decimal import Decimal
from datetime import datetime, date
from typing import List, Optional, TYPE_CHECKING

from utils.logger import log
from pipeline.intent_classifier import Intent
from pipeline.query_context import QueryContext, _METRIC_DISPLAY, _AGG_DISPLAY

if TYPE_CHECKING:
    pass


# ── Random Professional Intro Templates ──

_INTROS = {
    "entity_detail": [
        "Here's a comprehensive overview{date}:",
        "I've pulled up the full details{date}:",
        "The following information was retrieved{date}:",
        "Here are the details on record{date}:",
        "Below is the profile information{date}:",
    ],
    "list": [
        "I found {count} matching records{date} — here's a summary:",
        "The query returned {count} results{date} for your review:",
        "Here's what I retrieved — {count} records{date}:",
        "I've fetched {count} entries{date}. Here are the highlights:",
        "Below are the results — {count} records{date} matched your criteria:",
    ],
    "ranking": [
        "Here are the top performers{date}:",
        "I've ranked the results{date} — here's what stands out:",
        "The leading entries{date} are as follows:",
        "Here's your performance ranking{date}:",
        "Below are the top-ranked results{date}:",
    ],
    "filter": [
        "Here are the filtered results{date}:",
        "I found the following records matching your criteria{date}:",
        "The system returned these results{date}:",
        "Below are the entries that matched your search{date}:",
        "Here's what came up based on your filter{date}:",
    ],
    "comparison": [
        "Here's a side-by-side comparison for your review:",
        "I've prepared the period comparison — here's the breakdown:",
        "The following figures reflect the comparison you requested:",
        "Here are the comparative results for the selected periods:",
        "Below is the performance comparison you asked for:",
    ],
    "trend": [
        "Here's the trend breakdown{date}:",
        "The following shows the performance trend{date}:",
        "I've compiled the trend data{date} for you:",
        "Below is the chronological breakdown{date}:",
        "Here's how the numbers trended{date}:",
    ],
    "aggregation": [
        "Here's what I found{date}:",
        "Got it! Here's the result{date}:",
        "Here's the number you're looking {date}:",
        "Here's the figure{date}:",
        "Found it — here's the data{date}:",
    ],
    
}


def _resolve_period_display(time_period: str) -> str:
    """Convert a named period label to a resolved human-readable date string.

    'this month' → 'Feb 2026', 'last year' → '2025', 'today' → '27 Feb 2026', etc.
    Already-resolved labels (e.g. '01-Mar-2020 to 31-Mar-2020') are returned unchanged.
    """
    if not time_period:
        return time_period
    from datetime import date as _d, timedelta as _td
    today = _d.today()
    _mn = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
           "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    tp = time_period.strip().lower()
    if tp == "today":
        return f"{today.day} {_mn[today.month - 1]} {today.year}"
    if tp == "yesterday":
        y = today - _td(days=1)
        return f"{y.day} {_mn[y.month - 1]} {y.year}"
    if tp == "this week":
        mon = today - _td(days=today.weekday())
        sun = mon + _td(days=6)
        return f"{mon.day} {_mn[mon.month - 1]} – {sun.day} {_mn[sun.month - 1]} {sun.year}"
    if tp == "last week":
        mon = today - _td(days=today.weekday() + 7)
        sun = mon + _td(days=6)
        return f"{mon.day} {_mn[mon.month - 1]} – {sun.day} {_mn[sun.month - 1]} {sun.year}"
    if tp == "this month":
        return f"{_mn[today.month - 1]} {today.year}"
    if tp == "last month":
        first = today.replace(day=1)
        lm = first - _td(days=1)
        return f"{_mn[lm.month - 1]} {lm.year}"
    if tp == "this year":
        return str(today.year)
    if tp == "last year":
        return str(today.year - 1)
    if tp == "upcoming":
        return "upcoming"
    return time_period  # already a resolved range or specific date


def _random_intro(template_key: str, entity: str = "", date_phrase: str = "", count: int = 0) -> str:
    """Return a randomly selected professional intro sentence."""
    templates = _INTROS.get(template_key, [])
    if not templates:
        return ""
    tpl = random.choice(templates)
    date_str = f" for {date_phrase}" if date_phrase else ""
    return tpl.format(entity=entity, date=date_str, count=count)


# ── Helpers ──

_MONTH_NAMES: dict = {
    1: "January", 2: "February", 3: "March", 4: "April",
    5: "May", 6: "June", 7: "July", 8: "August",
    9: "September", 10: "October", 11: "November", 12: "December",
}

# Identifier-column name tokens. Columns whose name tokens include any of these
# should NOT get thousands-separator formatting even when their values are numeric
# (e.g. Invoice No = 10001, not 10,001). Token-based match (not substring) so
# "NetTotal" does not trip "NO" and "CustomerCode" does trip "CODE".
_ID_COL_KEYS = frozenset({"NO", "NUMBER", "CODE", "ID", "YEAR", "MONTH", "DAY"})

# Column-name tokens that mark a monetary column. Keep in sync with _get_key_columns().
_AMOUNT_COL_KEYS = ("TOTAL", "AMOUNT", "BALANCE", "SALES", "REVENUE",
                    "GROSS", "NET", "DISCOUNT", "VAT", "PRICE", "COST", "VALUE")
# Non-monetary columns that happen to contain an amount keyword.
_AMOUNT_COL_SUFFIXES_NONMONEY = (
    "MAN", "PERSON", "REP",
    "PRODUCTS", "ITEMS", "ORDERS", "INVOICES", "CUSTOMERS",
    "QUOTATIONS", "INQUIRIES", "ENQUIRIES", "RETURNS",
    "DELIVERIES", "SUPPLIERS", "USERS", "SALESMEN",
    "CONVERTED", "CREATED", "PLACED", "PROCESSED", "COMPLETED",
)
_NULL_AS_ZERO_COL_KEYS = (
    "TOTAL", "SUM", "AMOUNT", "SALES", "REVENUE", "BALANCE", "GROSS",
    "NET", "DISCOUNT", "VAT", "GST", "TAX", "PRICE", "COST", "VALUE",
    "COUNT", "QTY", "QUANTITY",
)


def _is_id_col(col) -> bool:
    """True for identifier columns that should bypass thousands-separator formatting."""
    if not col:
        return False
    import re as _re
    raw = str(col)
    split_camel = _re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", raw)
    tokens = _re.findall(r"[A-Za-z]+", split_camel.upper())
    compact = "".join(tokens)
    return (
        any(t in _ID_COL_KEYS for t in tokens)
        or any(compact.endswith(t) for t in ("NO", "NUMBER", "CODE", "ID"))
    )


def _is_amount_col(col) -> bool:
    """True for monetary columns that should be rendered with the company currency."""
    if not col:
        return False
    col_upper = str(col).upper()
    if any(col_upper.endswith(s) for s in _AMOUNT_COL_SUFFIXES_NONMONEY):
        return False
    if "DATE" in col_upper or "COUNT" in col_upper or "QTY" in col_upper or "QUANTITY" in col_upper:
        return False
    return any(k in col_upper for k in _AMOUNT_COL_KEYS)


def _is_null_as_zero_col(col) -> bool:
    if not col:
        return False
    raw = str(col)
    split_camel = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", raw)
    tokens = set(re.findall(r"[A-Za-z]+", split_camel.upper()))
    compact = "".join(tokens)
    return bool(tokens & set(_NULL_AS_ZERO_COL_KEYS)) or any(k in compact for k in _NULL_AS_ZERO_COL_KEYS)


def _normalize_null_aggregate_rows(rows: list) -> list:
    if not rows or len(rows) != 1 or not isinstance(rows[0], dict):
        return rows
    row = rows[0]
    if not row or not all(value is None for value in row.values()):
        return rows
    if not all(_is_null_as_zero_col(col) for col in row):
        return rows
    return [{col: 0 for col in row}]


def _fmt_number(value, col=None) -> str:
    """Format a number for display (comma-separated, 2 decimal places for floats).
    Amount columns are prefixed with the company currency symbol (Rs / SAR)."""
    if value is None:
        return "0"
    if _is_id_col(col):
        if isinstance(value, Decimal):
            value = int(value) if value == value.to_integral_value() else float(value)
        if isinstance(value, float) and value == int(value):
            return str(int(value))
        if isinstance(value, int):
            return str(value)
        if isinstance(value, str) and re.fullmatch(r"\s*[+-]?\d{1,3}(?:,\d{3})+\s*", value):
            return value.strip().replace(",", "")
        return str(value)
    if isinstance(value, Decimal):
        if value == value.to_integral_value():
            formatted = f"{int(value):,}"
        else:
            _, _, exponent = value.as_tuple()
            decimal_places = max(2, -exponent)
            formatted = format(value, f",.{decimal_places}f")
    elif isinstance(value, float):
        formatted = f"{int(value):,}" if value == int(value) else f"{value:,.2f}"
    elif isinstance(value, int):
        formatted = f"{value:,}"
    else:
        return str(value)
    if _is_amount_col(col) and _CURRENCY_SYMBOL:
        return f"{_CURRENCY_SYMBOL} {formatted}"
    return formatted


def humanize_alias(alias: str) -> str:
    """Convert a SQL alias to a human-readable label.

    Strips common metric suffixes and splits camelCase.
    e.g. "EnquiriesGeneratedThisWeekNo" → "Enquiries Generated This Week"
    """
    for suf in ("No", "Count", "Amount", "Total", "Sum", "Qty", "Num"):
        if alias.endswith(suf) and len(alias) > len(suf) + 2:
            alias = alias[: -len(suf)]
    # split camelCase: "ThisWeek" → "This Week"
    alias = re.sub(r"([a-z])([A-Z])", r"\1 \2", alias)
    alias = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", alias)
    return alias.strip()


def _format_scalar_deterministic(row: dict, date_label: str) -> Optional[str]:
    """Template reply for single-row scalar results — zero LLM calls.

    Covers "how many X" / "total Y" shapes.
    Returns None when the row shape is unexpected (caller falls through to LLM/template).
    """
    if not row:
        return None
    items = list(row.items())
    if len(items) == 1:
        col, val = items[0]
        label = humanize_alias(col)
        formatted = _fmt_value(val, col)
        if date_label:
            return f"{date_label}: {label} is {formatted}."
        return f"{label}: {formatted}."
    if len(items) == 2:
        col0, val0 = items[0]
        col1, val1 = items[1]
        label = humanize_alias(col1)
        formatted = _fmt_value(val1, col1)
        period_str = str(val0).strip() if val0 is not None else humanize_alias(col0)
        # Convert numeric month value (1–12) to a month name so the reply reads
        # "January 2026: Total Sales is Rs ..." instead of "1: ..." or "2026: ...".
        _is_month_col = "month" in col0.lower()
        if _is_month_col and isinstance(val0, (int, float)) and 1 <= int(val0) <= 12:
            period_str = _MONTH_NAMES[int(val0)]
            if date_label:
                return f"{period_str} {date_label}: {label} is {formatted}."
            return f"{period_str}: {label} is {formatted}."
        if date_label:
            return f"{date_label}: {label} is {formatted}."
        return f"{period_str}: {label} is {formatted}."
    return None


def _build_no_data_message(
    user_query: str,
    context: Optional[QueryContext] = None,
) -> str:
    """Return a contextual no-data message instead of a generic dead-end."""
    q_lower = (user_query or "").lower()
    parts: list[str] = []

    period = _resolve_period_display(context.time_period) if context and context.time_period else ""
    metric = getattr(context, "metric", None) or ""
    dimension = getattr(context, "dimension", None) or ""
    top_n = getattr(context, "top_n", None)

    if top_n and dimension:
        parts.append(f"I couldn’t find any {dimension.lower()} for your top {top_n} request.")
    elif dimension:
        parts.append(f"I couldn’t find any {dimension.lower()} matching your request.")
    elif any(w in q_lower for w in ("customer", "invoice", "sale", "product", "payment", "balance")):
        parts.append("I couldn’t find any matching records.")
    else:
        parts.append("I couldn’t find any matching data.")

    if metric and period:
        parts.append(f"You were asking about {metric} for {period}.")
    elif metric:
        parts.append(f"You were asking about {metric}.")
    elif period:
        parts.append(f"You were asking about {period}.")

    parts.append("Try a wider date range or a more specific customer/product name.")
    return " ".join(parts).strip()


def _build_non_erp_message(user_query: str, context: Optional[QueryContext] = None) -> str:
    """Return a softer redirect when the query is outside ERP data scope."""
    clean = (user_query or "").strip()
    if clean:
        return (
            f"I can’t answer **{clean}** from ERP data, but I can help with customers, "
            "invoices, sales, products, and related reports. Try rephrasing it in that direction."
        )
    return (
        "I can help with customers, invoices, sales, products, and related ERP reports. "
        "Try rephrasing your question in that direction."
    )


def _build_gibberish_message(user_query: str, context: Optional[QueryContext] = None) -> str:
    """Return a gentle prompt when the input is too unclear to route."""
    clean = (user_query or "").strip()
    if clean:
        return (
            f"I’m not fully sure what you mean by **{clean}** yet. "
            "If you want, mention a customer, invoice, product, sales figure, or date period."
        )
    return (
        "I’m not fully sure what you mean yet. "
        "If you want, mention a customer, invoice, product, sales figure, or date period."
    )


def _build_generic_summary_message(user_query: str, rows: list, context: Optional[QueryContext] = None) -> str:
    """Return a short contextual summary when no template fit the row shape."""
    count = len(rows)
    clean = (user_query or "").strip()
    if clean:
        return (
            f"I found {count} record{'s' if count != 1 else ''} for **{clean}**, "
            "but the result shape is a bit unusual. "
            "If you want, narrow it by date, customer, product, or metric and I’ll keep the thread moving."
        )
    return (
        f"I found {count} record{'s' if count != 1 else ''}, but the result shape is a bit unusual. "
        "If you want, narrow it by date, customer, product, or metric and I’ll keep the thread moving."
    )


def _build_fallback_message(
    user_query: str,
    context: Optional[QueryContext] = None,
    rows: Optional[list] = None,
) -> str:
    """Produce a more conversational fallback when formatting fails."""
    parts: list[str] = []
    if context and context.time_period:
        parts.append(f"I kept the {context.time_period} context.")
    if context and context.metric:
        parts.append(f"I was trying to show {context.metric}.")
    if context and context.dimension:
        parts.append(f"The query was grouped by {context.dimension}.")
    clean = (user_query or "").strip()
    if clean and not any(clean.lower() in piece.lower() for piece in parts):
        parts.append(f"The question was **{clean}**.")
    if rows:
        parts.append(f"I still found {len(rows)} record{'s' if len(rows) > 1 else ''}.")
    if parts:
        parts.append("I ran into a formatting hiccup, so send the same question again or narrow it a little and I’ll keep the context.")
        return " ".join(parts).strip()
    return (
        "I ran into a formatting hiccup. Send the same question again, "
        "or tell me the metric, customer, product, or date period you want and I’ll keep going."
    )


def humanize_alias(alias: str) -> str:
    """Convert a SQL alias to a human-readable label.

    Strips common metric suffixes and splits camelCase.
    e.g. "EnquiriesGeneratedThisWeekNo" → "Enquiries Generated This Week"
    """
    for suf in ("No", "Count", "Amount", "Total", "Sum", "Qty", "Num"):
        if alias.endswith(suf) and len(alias) > len(suf) + 2:
            alias = alias[: -len(suf)]
    # split camelCase: "ThisWeek" → "This Week"
    alias = re.sub(r"([a-z])([A-Z])", r"\1 \2", alias)
    alias = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", alias)
    return alias.strip()


def _format_scalar_deterministic(row: dict, date_label: str) -> Optional[str]:
    """Template reply for single-row scalar results — zero LLM calls.

    Covers "how many X" / "total Y" shapes.
    Returns None when the row shape is unexpected (caller falls through to LLM/template).
    """
    if not row:
        return None
    items = list(row.items())
    if len(items) == 1:
        col, val = items[0]
        label = humanize_alias(col)
        formatted = _fmt_value(val, col)
        if date_label:
            return f"{date_label}: {label} is {formatted}."
        return f"{label}: {formatted}."
    if len(items) == 2:
        col0, val0 = items[0]
        col1, val1 = items[1]
        label = humanize_alias(col1)
        formatted = _fmt_value(val1, col1)
        period_str = str(val0).strip() if val0 is not None else humanize_alias(col0)
        # Convert numeric month value (1–12) to a month name so the reply reads
        # "January 2026: Total Sales is Rs ..." instead of "1: ..." or "2026: ...".
        _is_month_col = "month" in col0.lower()
        if _is_month_col and isinstance(val0, (int, float)) and 1 <= int(val0) <= 12:
            period_str = _MONTH_NAMES[int(val0)]
            if date_label:
                return f"{period_str} {date_label}: {label} is {formatted}."
            return f"{period_str}: {label} is {formatted}."
        if date_label:
            return f"{date_label}: {label} is {formatted}."
        return f"{period_str}: {label} is {formatted}."
    return None


def _fmt_value(value, col=None) -> str:
    """Format any value for display."""
    if value is None:
        return "0" if _is_null_as_zero_col(col) else "-"
    if isinstance(value, Decimal):
        return _fmt_number(value, col)
    if isinstance(value, (int, float)):
        return _fmt_number(value, col)
    if isinstance(value, datetime):
        return value.strftime("%d-%b-%Y %I:%M %p")
    if isinstance(value, date):
        return value.strftime("%d-%b-%Y")
    return str(value)


def _get_key_columns(rows: list) -> dict:
    """Identify which columns contain names, amounts, dates, counts."""
    if not rows:
        return {}
    first = rows[0]
    info = {}
    # Amount keywords checked first — prevents "CustomerBalance" being mis-classified
    # as name_col because "CUSTOMER" appears in the column name.
    _AMOUNT_KEYS = ("TOTAL", "AMOUNT", "BALANCE", "SALES", "REVENUE", "GROSS", "NET", "DISCOUNT", "VAT")
    # Exclude entity/dimension columns whose names happen to contain an amount keyword,
    # e.g. "SALESMAN" contains "SALES", "SALESPERSON" contains "SALES".
    _ENTITY_SUFFIXES = ("MAN", "PERSON", "REP")
    for col, val in first.items():
        col_upper = col.upper()
        if (any(k in col_upper for k in _AMOUNT_KEYS)
                and not any(col_upper.endswith(s) for s in _ENTITY_SUFFIXES)
                and "DATE" not in col_upper):
            if "amount_col" not in info:          # first match wins; no overwrite
                info["amount_col"] = col
        elif (("NAME" in col_upper or "CUSTOMER" in col_upper
               or col_upper in ("STATE", "REGION", "COUNTRY", "AREA", "CATEGORY",
                                "PRODUCTTYPE", "TYPE", "DEPARTMENT", "WAREHOUSE",
                                "BRAND", "GROUP", "ZONE"))
              and "CODE" not in col_upper):
            if "name_col" not in info:            # first match wins; e.g. CustomerName before ProductName
                info["name_col"] = col
        elif "COUNT" in col_upper or "INVOICECOUNT" in col_upper:
            info["count_col"] = col
        elif "QUANTITY" in col_upper or "QTY" in col_upper:
            info["qty_col"] = col
        elif "DATE" in col_upper:
            info["date_col"] = col
        elif "INVOICE" in col_upper and "NO" in col_upper:
            info["invoice_col"] = col

    # When no name_col found but date_col exists, use date_col as dimension
    # e.g. "on which day highest sales happened" → {SalesDate, TotalSales}
    if "name_col" not in info and "date_col" in info:
        info["name_col"] = info["date_col"]

    return info


# ── Dimension display helper ──
# Populated from schema_registry via configure(). No hardcoded column names.
_DIM_DISPLAY: dict = {}
_DIMENSION_COLS: set = set()
_METRIC_LABELS: dict = {}

# LLM client for natural DB replies (optional — template fallback
# runs if these stay None).
_LLM_CLIENT = None
_LLM_MODEL: str = ""


def _should_use_llm_formatter(rows: list, intent, context) -> bool:
    """Decide whether to spend an LLM call on this result.

    Returns False (template-only) for trivial result shapes the deterministic
    formatter already handles well:
      - single scalar (1 row × 1 col, numeric)
      - single-row aggregate (COUNT/SUM/AVG/MIN/MAX with one value)
      - empty result set (caller already returned before reaching here, defence)
      - GREETING/FAREWELL/THANKS/NON_ERP intents (no DB data to summarise)

    Returns True (use LLM) for:
      - complex analytical shapes where templates cannot phrase the answer safely
      - trends/comparisons that benefit from narrative synthesis
      - multi-column single rows (entity lookups with name + amount + date etc.)
      - unusual multi-row result shapes

    Honors the LLM_FORMATTER_FOR_SCALARS escape hatch — set it to True via env
    to force the legacy behaviour where the LLM formats everything.
    """
    # Current production policy: templates are fallback only. Successful DB
    # result rows use the compact LLM formatter for user-friendly summaries.
    try:
        from config import LLM_FORMATTER_FOR_SCALARS
    except ImportError:
        LLM_FORMATTER_FOR_SCALARS = False

    if not rows:
        return False

    trivial_intents = {Intent.GREETING, Intent.FAREWELL, Intent.THANKS, Intent.NON_ERP}
    if intent in trivial_intents:
        return False

    if LLM_FORMATTER_FOR_SCALARS:
        return True

    # Natural ERP summaries are the default UX path for successful DB results.
    # Cost is controlled by response_formatter_llm, which sends only a compact
    # preview of the data and the hidden-row count.
    return True

# Company currency symbol ("Rs" / "SAR"), resolved from tblCompany.Country
# at configure() time and prepended to amount columns by _fmt_number().
_CURRENCY_SYMBOL: str = ""


def configure(schema_registry, groq_client=None, llm_model: str = "") -> None:
    """Load dimension/metric display labels from metadata.json column_roles.

    Call once at app startup. Without this, _DIM_DISPLAY and _METRIC_LABELS
    remain empty and helpers fall back to heuristic English pluralization.

    If groq_client + llm_model are provided, _format_aggregation will use them
    to generate natural replies for single-row results.
    """
    global _DIM_DISPLAY, _DIMENSION_COLS, _METRIC_LABELS, _LLM_CLIENT, _LLM_MODEL, _CURRENCY_SYMBOL
    _LLM_CLIENT = groq_client
    _LLM_MODEL = llm_model or ""
    try:
        from utils.currency import get_company_currency
        _CURRENCY_SYMBOL = get_company_currency()
    except Exception as e:
        log.error("response_formatter: currency resolution failed: %s", e)
        _CURRENCY_SYMBOL = "Rs"
    if not schema_registry:
        return
    labels = schema_registry.get_display_labels() or {}
    dim_cols = schema_registry.get_dimension_columns() or []
    _DIMENSION_COLS = set(dim_cols)
    # Split labels into dimension labels (cols in dim_cols) and metric labels.
    _DIM_DISPLAY = {col: labels[col] for col in dim_cols if col in labels}
    _METRIC_LABELS = {k: v for k, v in labels.items() if k not in _DIMENSION_COLS}


def _dim_display(dimension: str) -> str:
    if not dimension:
        return "results"
    return _DIM_DISPLAY.get(dimension, dimension.lower() + "s")


def get_currency_symbol() -> str:
    """Current company currency symbol (populated by configure())."""
    return _CURRENCY_SYMBOL or "Rs"


# ── Template Formatters per Intent ──

def _format_aggregation(rows: list, user_query: str, context: QueryContext = None) -> str:
    """Format aggregation results: total, count, average, etc."""
    if not rows or len(rows) == 0:
        return ""

    date_label = _resolve_period_display(context.time_period) if context and context.time_period else ""
    q_lower = user_query.lower()

    first_row = rows[0]
    keys = list(first_row.keys())

    # Single aggregation value (no GROUP BY): e.g., {"TotalNetTotal": 500000}
    if len(rows) == 1 and len(keys) <= 2:
        # _DIMENSION_COLS comes from schema_registry via configure()
        has_name = any("name" in k.lower() or k in _DIMENSION_COLS for k in keys)

        if not has_name:
            val_key = keys[-1]  # aggregation alias is usually last
            value = first_row[val_key]

            # Identifier column (EnquiryNo, InvoiceNo...) — don't call it a "total".
            if _is_identifier_col(val_key):
                return _format_single_column(rows, val_key, user_query, date_label, intro_key="aggregation")

            # Determine aggregation label from context or heuristic
            if context and context.agg_fn:
                agg_label = _AGG_DISPLAY.get(context.agg_fn.upper(), "total")
            else:
                val_key_lower = val_key.lower()
                if "count" in val_key_lower or "count" in q_lower or "how many" in q_lower:
                    agg_label = "count"
                elif "avg" in val_key_lower or "average" in q_lower:
                    agg_label = "average"
                elif "max" in val_key_lower:
                    agg_label = "maximum"
                elif "min" in val_key_lower:
                    agg_label = "minimum"
                else:
                    agg_label = "total"

            # Determine metric name from context or heuristic
            if context and context.metric:
                metric_name = _METRIC_DISPLAY.get(context.metric, _guess_metric_name(user_query, val_key))
            else:
                metric_name = _guess_metric_name(user_query, val_key)

            # Natural phrasing based on date label
            intro = _random_intro("aggregation", date_phrase=date_label)
            if date_label in ("today", "yesterday"):
                sentence = f"{date_label.title()}'s {agg_label} {metric_name} is {_fmt_number(value)}."
            elif date_label:
                sentence = f"The {agg_label} {metric_name} for {date_label} is {_fmt_number(value)}."
            else:
                sentence = f"The {agg_label} {metric_name} is {_fmt_number(value)}."
            return f"{intro}\n{sentence}"

    # Single column with any row count — render as sentence/list, never "X | X".
    # Covers both multi-row (e.g. SELECT EnquiryNo returning 9 IDs) and the gap
    # case of 1 row with a name column (e.g. "items with zero sales" → ProductName)
    # that has_name guard above skips, which otherwise falls through to return "".
    if len(keys) == 1:
        return _format_single_column(rows, keys[0], user_query, date_label, intro_key="aggregation")

    # Grouped aggregation: multiple rows with name + value
    if len(rows) > 1 or (len(rows) == 1 and len(keys) >= 2):
        key_info = _get_key_columns(rows)
        # Use query dimension from context (e.g. ProductName) when available
        if context and context.dimension and context.dimension in keys:
            name_col = context.dimension
        else:
            name_col = key_info.get("name_col", keys[0])
        val_col = key_info.get("amount_col") or key_info.get("count_col") or key_info.get("qty_col") or keys[-1]
        # Guard against picking the same column twice.
        if val_col == name_col and len(keys) >= 2:
            val_col = keys[-1] if keys[-1] != name_col else keys[0]

        metric_name = _guess_metric_name(user_query, val_col)

        # Build header for grouped results
        header = f"**{_clean_col_name(name_col)} | {_clean_col_name(val_col)}**"

        parts = []
        _name_is_month = "month" in name_col.lower()
        for i, row in enumerate(rows[:5]):
            name = row.get(name_col, "Unknown")
            val = row.get(val_col, 0)
            if _name_is_month and isinstance(name, (int, float)) and 1 <= int(name) <= 12:
                name = _MONTH_NAMES[int(name)]
            parts.append(f"{i+1}. {name} — {_fmt_number(val, val_col)}")

        intro = _random_intro("aggregation", date_phrase=date_label)
        summary = "\n".join(parts)

        if len(rows) > 5:
            return f"{intro}\n{header}\n{summary}\n...and {len(rows) - 5} more. Download Excel for the full list."
        return f"{intro}\n{header}\n{summary}"

    return ""


def _format_ranking(rows: list, user_query: str, context: QueryContext = None) -> str:
    """Format ranking results: top N customers/products."""
    if not rows:
        return ""

    date_label = _resolve_period_display(context.time_period) if context and context.time_period else ""
    q_lower = user_query.lower()

    keys = list(rows[0].keys())
    key_info = _get_key_columns(rows)
    # Use the query dimension (e.g. ProductName, CustomerName) as the display column
    # when available — this overrides _get_key_columns() which may pick CustomerName
    # first if AlwaysIncludeCustomerName injected it at position 0.
    if context and context.dimension and context.dimension in keys:
        name_col = context.dimension
    else:
        name_col = key_info.get("name_col", keys[0])
    amount_col = key_info.get("amount_col")
    count_col  = key_info.get("count_col")
    qty_col    = key_info.get("qty_col")
    date_col   = key_info.get("date_col")
    val_col    = amount_col or count_col or qty_col or keys[-1]

    metric_label = (
        _METRIC_DISPLAY.get(context.metric, _guess_metric_name(user_query, val_col))
        if (context and context.metric)
        else _guess_metric_name(user_query, val_col)
    )
    top_n = context.top_n if context else None
    
    # Detect entity from query text — more reliable than SQL-parsed column names
    _entity_label = "items"
    for word in ["product", "customer", "client", "salesman", "item", "city"]:
        if word in q_lower:
            _entity_label = word + "s"
            break
    
    dimension_label = _dim_display(context.dimension) if (context and context.dimension) else "items"
    # If dimension looks like a raw column name (contains spaces, uppercase SQL function),
    # prefer the query-text entity detection instead.
    if context and context.dimension:
        _d = context.dimension
        if " " in _d or _d.isupper():
            dimension_label = _entity_label

    _ranking_templates = [
        "Here are the top {n} {dim} by {metric}{date}:",
        "I've ranked the top {n} {dim} by {metric}{date}:",
        "Showing the top {n} {dim} by {metric}{date}:",
        "The leading {n} {dim} by {metric}{date}:",
    ]
    date_str = f" for {date_label}" if date_label else ""
    n_str    = str(top_n) if top_n else ""
    template = random.choice(_ranking_templates)
    intro    = re.sub(r'\s{2,}', ' ',
                   template.format(n=n_str, dim=dimension_label,
                                   metric=metric_label, date=date_str).strip())

    # Single-column result (e.g. "products not sold" returns only ProductName):
    # avoid "Product Name | Product Name:" duplicate header and double-rendering.
    if name_col == val_col:
        col_header = f"{_clean_col_name(name_col)}:"
        parts = []
        for i, row in enumerate(rows[:10]):
            parts.append(f"{i+1}. {row.get(name_col, 'Unknown')}")
        return f"{intro}\n{col_header}\n" + "\n".join(parts)

    # Simple column header showing the two primary columns
    col_header = f"{_clean_col_name(name_col)} | {_clean_col_name(val_col)}:"

    # Numbered rows — primary value only (all columns available in Excel download)
    parts = []
    _name_is_month = "month" in name_col.lower()
    for i, row in enumerate(rows[:10]):
        name = row.get(name_col, "Unknown")
        val  = row.get(val_col, 0)
        if _name_is_month and isinstance(name, (int, float)) and 1 <= int(name) <= 12:
            name = _MONTH_NAMES[int(name)]
        parts.append(f"{i+1}. {name} — {_fmt_number(val, val_col)}")

    return f"{intro}\n{col_header}\n" + "\n".join(parts)


def _format_entity_lookup(rows: list, user_query: str, context: QueryContext = None) -> str:
    """Format entity detail results."""
    if not rows:
        return ""

    key_info = _get_key_columns(rows)
    name_col = key_info.get("name_col")
    entity_name = rows[0].get(name_col, "") if name_col else ""
    date_label = _resolve_period_display(context.time_period) if context and context.time_period else ""

    if len(rows) == 1:
        row = rows[0]
        parts = []
        for col, val in row.items():
            if val is not None and str(val).strip():
                parts.append(f"**{_clean_col_name(col)}**: {_fmt_value(val, col)}")
        intro = _random_intro("entity_detail", entity=entity_name, date_phrase=date_label)
        body = "\n".join(parts)
        return f"{intro}\n{body}" if intro else body

    # Multiple rows — show name + primary value only
    keys_list = list(rows[0].keys())
    name_col = key_info.get("name_col", keys_list[0])
    val_col  = key_info.get("amount_col") or key_info.get("count_col") or keys_list[-1]
    header = f"**{_clean_col_name(name_col)} | {_clean_col_name(val_col)}**"
    parts = []
    for i, row in enumerate(rows[:5]):
        name = row.get(name_col, "Unknown")
        val  = row.get(val_col, 0)
        parts.append(f"{i+1}. {name} — {_fmt_number(val, val_col) if isinstance(val, (int, float, Decimal)) else _fmt_value(val, val_col)}")
    intro  = _random_intro("list", entity=entity_name, date_phrase=date_label, count=len(rows))
    result = f"{intro}\n{header}\n" + "\n".join(parts)
    if len(rows) > 5:
        result += f"\n...and {len(rows) - 5} more. Download Excel for the full list."
    return result


def _format_filter(rows: list, user_query: str, context: QueryContext = None) -> str:
    """Format filter results."""
    if not rows:
        return ""

    date_label = _resolve_period_display(context.time_period) if context and context.time_period else ""

    keys = list(rows[0].keys())

    # Single-column result (e.g. a lone COUNT/SUM alias, or a list of IDs) —
    # render as a sentence or a flat list instead of a duplicated "X | X" header.
    if len(keys) == 1:
        return _format_single_column(rows, keys[0], user_query, date_label, intro_key="filter")

    key_info = _get_key_columns(rows)
    name_col = key_info.get("name_col", keys[0])
    val_col = key_info.get("amount_col") or key_info.get("count_col") or keys[-1]

    # Guard against name_col == val_col producing a duplicated "X | X" header.
    if val_col == name_col and len(keys) >= 2:
        val_col = keys[-1] if keys[-1] != name_col else keys[0]

    col_header = f"**{_clean_col_name(name_col)} | {_clean_col_name(val_col)}**"
    parts = []
    for i, row in enumerate(rows[:5]):
        name = row.get(name_col, "Unknown")
        val = row.get(val_col, "")
        parts.append(f"{i+1}. {name} — {_fmt_number(val, val_col) if isinstance(val, (int, float, Decimal)) else _fmt_value(val, val_col)}")

    intro = _random_intro("filter", date_phrase=date_label)
    result = f"{intro}\n{col_header}\n" + "\n".join(parts)
    if len(rows) > 5:
        result += f"\n...and {len(rows) - 5} more. Download Excel for the full list."
    return result


def _format_list(rows: list, user_query: str, context: QueryContext = None) -> str:
    """Format list results (default for general queries)."""
    if not rows:
        return ""

    date_label = _resolve_period_display(context.time_period) if context and context.time_period else ""
    total = len(rows)

    keys = list(rows[0].keys())
    key_info = _get_key_columns(rows)

    # Single-column result (e.g. a lone SUM alias, or a list of identifiers) —
    # render as a sentence instead of a duplicated "X | X" header.
    if len(keys) == 1:
        return _format_single_column(rows, keys[0], user_query, date_label, intro_key="aggregation")

    # Short list (1-3 rows): use column-header format for 2-3 col results
    if total <= 3:
        if len(keys) <= 3:
            # Clean header + value rows (like rankings)
            name_col = key_info.get("name_col", keys[0])
            val_col = key_info.get("amount_col") or key_info.get("count_col") or key_info.get("qty_col") or keys[-1]
            # Guard against name_col == val_col (single distinct column) producing
            # a duplicated "X | X" header.
            if val_col == name_col and len(keys) >= 2:
                val_col = keys[-1] if keys[-1] != name_col else keys[0]
            col_header = f"**{_clean_col_name(name_col)} | {_clean_col_name(val_col)}**"
            parts = []
            for i, row in enumerate(rows):
                name = row.get(name_col, "Unknown")
                val = row.get(val_col, 0)
                parts.append(f"{i+1}. {name} — {_fmt_value(val, val_col)}")
            intro = _random_intro("list", date_phrase=date_label, count=total)
            body = f"{col_header}\n" + "\n".join(parts)
            return f"{intro}\n{body}" if intro else body
        else:
            # Many columns: show all as key-value inline
            parts = []
            for i, row in enumerate(rows):
                row_parts = []
                for col in keys:
                    val = row.get(col)
                    if val is not None and str(val).strip():
                        row_parts.append(f"{_clean_col_name(col)}: {_fmt_value(val, col)}")
                parts.append(f"{i+1}. {', '.join(row_parts)}")
            intro = _random_intro("list", date_phrase=date_label, count=total)
            body = "\n".join(parts)
            return f"{intro}\n{body}" if intro else body

    # Long list: summary + Excel prompt
    name_col = key_info.get("name_col")
    amount_col = key_info.get("amount_col")
    invoice_col = key_info.get("invoice_col")
    date_col = key_info.get("date_col")

    # Build header — show only Invoice Date and Net Total in the chat preview
    header_parts = []
    if date_col:
        header_parts.append(_clean_col_name(date_col))
    if amount_col:
        header_parts.append(_clean_col_name(amount_col))

    parts = []
    for i, row in enumerate(rows[:3]):
        bits = []
        if date_col:
            bits.append(_fmt_value(row.get(date_col, ""), date_col))
        if amount_col:
            bits.append(_fmt_number(row.get(amount_col, 0), amount_col))
        parts.append(f"  {i+1}. {' | '.join(bits)}")

    preview = "\n".join(parts)
    intro = _random_intro("list", date_phrase=date_label, count=total)
    header_line = f"**{' | '.join(header_parts)}**\n" if header_parts else ""
    return f"{intro}\n{header_line}{preview}\n\nDownload the Excel file for the complete list."


def _format_comparison(rows: list, user_query: str, context: QueryContext = None) -> str:
    """Format comparison results: side-by-side period comparison."""
    if not rows:
        return ""

    # Check if rows have Period column (from comparison execution)
    if "Period" in rows[0]:
        # Group by period
        periods = {}
        for row in rows:
            period = row.get("Period", "Unknown")
            if period not in periods:
                periods[period] = row

        parts = []
        for period_name, row in periods.items():
            # Get the value columns (everything except Period)
            vals = []
            for col, val in row.items():
                if col != "Period" and val is not None:
                    vals.append(f"{_clean_col_name(col)}: {_fmt_number(val, col)}")
            parts.append(f"**{period_name}**: {', '.join(vals)}")

        intro = _random_intro("comparison")
        return f"{intro}\n" + "\n".join(parts)

    # Fallback to list format
    return _format_list(rows, user_query, context)


def _format_trend(rows: list, user_query: str, context: QueryContext = None) -> str:
    """Format trend results: monthly/weekly/daily breakdown."""
    if not rows:
        return ""

    keys = list(rows[0].keys())
    key_info = _get_key_columns(rows)

    # Detect the period column (MonthNum, WeekNum, DayNum)
    period_col = None
    for k in keys:
        if any(p in k.lower() for p in ["month", "week", "day"]):
            period_col = k
            break

    if not period_col:
        return _format_list(rows, user_query, context)

    val_col = key_info.get("amount_col") or key_info.get("count_col") or keys[-1]
    metric_name = (
        _METRIC_DISPLAY.get(context.metric, _guess_metric_name(user_query, val_col))
        if (context and context.metric)
        else _guess_metric_name(user_query, val_col)
    )

    date_label = _resolve_period_display(context.time_period) if context and context.time_period else ""

    granularity = (
        "Monthly" if "month" in period_col.lower()
        else "Weekly" if "week" in period_col.lower()
        else "Daily"
    )

    _trend_templates = [
        "{gran} {metric} trend{date}:",
        "Here's the {gran_lower} {metric} breakdown{date}:",
        "I've compiled the {gran_lower} {metric} figures{date}:",
        "Below is the {gran_lower} {metric} trend{date}:",
    ]
    date_str = f" for {date_label}" if date_label else ""
    template = random.choice(_trend_templates)
    intro    = template.format(gran=granularity, gran_lower=granularity.lower(),
                               metric=metric_name, date=date_str)

    parts = []
    for row in rows:
        period_val = row.get(period_col, "")
        val = row.get(val_col, 0)

        # Convert month numbers to names
        if "month" in period_col.lower() and isinstance(period_val, (int, float)):
            period_label = _MONTH_NAMES.get(int(period_val), f"Month {int(period_val)}")
        elif "week" in period_col.lower():
            week_range = _week_date_range(int(period_val), context.time_period if context else "")
            period_label = f"Week {period_val} ({week_range})" if week_range else f"Week {period_val}"
        else:
            period_label = str(period_val)

        parts.append(f"  {period_label}: {_fmt_number(val)}")

    return f"{intro}\n" + "\n".join(parts)


def _format_followup(rows: list, user_query: str, context: QueryContext = None) -> str:
    """Format follow-up query results — reuse list/entity format."""
    if not rows:
        return ""
    # Follow-ups can be anything — use smart detection
    keys = list(rows[0].keys())
    if len(keys) <= 4 and len(rows) == 1:
        return _format_entity_lookup(rows, user_query, context)
    return _format_list(rows, user_query, context)


# ── Utility ──

def _clean_col_name(col: str) -> str:
    """Convert DB column name to readable form: 'CustomerName' -> 'Customer Name'."""
    name = re.sub(r"([a-z])([A-Z])", r"\1 \2", col)
    name = name.replace("Net Total", "Net Total").replace("E Mail", "Email")
    return name


def _week_date_range(week_num: int, time_period: str) -> str:
    """Return a date range string like 'Mar 1–7' for a week-within-month number.

    Mirrors the SQL Server DATEDIFF(WEEK, first_of_month, date)+1 expression:
    - Week 1 always starts at the first day of the month.
    - Each new week starts on the next Sunday boundary.
    - The range is capped to the last day of the month.
    Returns empty string if the week falls entirely outside the month.
    """
    from datetime import date, timedelta
    import calendar

    today = date.today()
    tp = (time_period or "").strip().lower()

    if "last month" in tp:
        first_of_month = (today.replace(day=1) - timedelta(days=1)).replace(day=1)
    else:
        first_of_month = today.replace(day=1)

    last_day = date(
        first_of_month.year,
        first_of_month.month,
        calendar.monthrange(first_of_month.year, first_of_month.month)[1],
    )

    # Python weekday: Mon=0 … Sat=5, Sun=6
    weekday = first_of_month.weekday()
    # days until the first Sunday on or after first_of_month
    days_to_sunday = (6 - weekday) % 7

    if week_num == 1:
        week_start = first_of_month
        if days_to_sunday == 0:
            # First of month IS Sunday → week 1 spans a full 7 days
            week_end = first_of_month + timedelta(days=6)
        else:
            # Week 1 ends the day before the first Sunday
            week_end = first_of_month + timedelta(days=days_to_sunday - 1)
    else:
        if days_to_sunday == 0:
            # First of month IS Sunday: each week is a clean 7-day block from that day
            week_start = first_of_month + timedelta(weeks=week_num - 1)
        else:
            # First Sunday after the 1st — week 2 starts there, week 3 a week later, etc.
            first_sunday = first_of_month + timedelta(days=days_to_sunday)
            week_start = first_sunday + timedelta(weeks=week_num - 2)
        week_end = week_start + timedelta(days=6)

    # Week lies entirely outside the month — skip range label
    if week_start > last_day:
        return ""

    week_end = min(week_end, last_day)

    mn = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    if week_start.month == week_end.month:
        return f"{mn[week_start.month - 1]} {week_start.day}–{week_end.day}"
    return f"{mn[week_start.month - 1]} {week_start.day}–{mn[week_end.month - 1]} {week_end.day}"


_ID_SUFFIXES = ("NO", "NUMBER", "ID", "CODE")
_ID_TOKENS = ("INVOICENO", "ENQUIRYNO", "INQUIRYNO", "QUOTATIONNO",
              "ORDERNO", "RECEIPTNO", "VOUCHERNO", "BILLNO", "DOCNO")
# Entity words that, when they appear in a single-column result, usually mean
# the column is a list of entity identifiers (EnquiryNo, InvoiceNo, ...) even
# if the SQL alias doesn't end in "No"/"Number" (e.g. "ConvertedInquiry").
_ENTITY_WORDS = ("INQUIRY", "ENQUIRY", "INVOICE", "QUOTATION", "ORDER",
                 "RECEIPT", "VOUCHER", "BILL", "ENQ", "INQ")
# Aggregate prefixes that veto entity-word detection: "TotalInvoices" is a
# count, not a list of invoice numbers.
_AGG_PREFIXES = ("TOTAL", "SUM", "COUNT", "AVG", "AVERAGE", "MAX", "MIN",
                 "NUMBEROF", "NOOF")


def _is_identifier_col(col: str) -> bool:
    """True if the column looks like an identifier (e.g. EnquiryNo, ConvertedInquiry)."""
    if not col:
        return False
    c = col.upper().replace("_", "")
    if any(tok in c for tok in _ID_TOKENS):
        return True
    if any(c.endswith(s) for s in _ID_SUFFIXES):
        return True
    # Entity-word heuristic, but only when not prefixed by an aggregate word.
    if any(c.startswith(p) for p in _AGG_PREFIXES):
        return False
    if any(w in c for w in _ENTITY_WORDS):
        return True
    return False


_ENTITY_NOUNS = ("enquiry", "inquiry", "invoice", "quotation", "order",
                 "receipt", "voucher", "bill")


def _entity_from_id_col(col: str, user_query: str = "") -> str:
    """Extract a readable entity label from an identifier column.

    'EnquiryNo' → 'enquiry', 'ConvertedInquiry' → 'inquiry',
    'InvoiceNo' → 'invoice', 'QuotationNo' → 'quotation'.
    """
    readable = _clean_col_name(col).lower()
    # Prefer core entity noun if present (handles 'converted inquiry', 'pending invoice', etc.)
    for noun in _ENTITY_NOUNS:
        if noun in readable:
            return noun
    q_lower = (user_query or "").lower()
    for noun in _ENTITY_NOUNS:
        if noun in q_lower:
            return noun
    stripped = re.sub(r"\s*(No\.?|Number|Id|ID|Code)\s*$", "", readable, flags=re.IGNORECASE).strip()
    return stripped or readable


def _format_single_column(rows: list, val_col: str, user_query: str,
                          date_label: str = "", intro_key: str = "aggregation") -> str:
    """Render a one-column result as a natural sentence (no duplicate X|X header).

    - Identifier columns (EnquiryNo, InvoiceNo...) → "The enquiry ... is No. 11"
      or a comma-separated list for multi-row results.
    - Numeric aggregates → "The total <metric> is N".
    """
    intro = _random_intro(intro_key, date_phrase=date_label)

    if _is_identifier_col(val_col):
        entity = _entity_from_id_col(val_col, user_query)
        # Render identifiers as plain strings (no thousands separators — '8715' not '8,715').
        ids = [str(r.get(val_col)).strip() for r in rows if r.get(val_col) is not None]
        q_lower = (user_query or "").lower()
        action = ""
        for phrase, label in (
            ("converted to quotation", "converted to quotation"),
            ("converted to invoice", "converted to invoice"),
            ("converted to order", "converted to order"),
            ("cancelled", "cancelled"),
            ("pending", "pending"),
            ("approved", "approved"),
        ):
            if phrase in q_lower:
                action = f" {label}"
                break
        date_suffix = f" for {date_label}" if date_label else ""
        # Build a clean value label — "Enquiry No 11" when the column ends in No/Number,
        # else just "Enquiry 8715".
        col_upper = val_col.upper().replace("_", "")
        if col_upper.endswith(("NO", "NUMBER")):
            value_label = _clean_col_name(val_col)
        else:
            value_label = entity.title() + " No"
        if entity.endswith("y"):
            entity_plural = entity[:-1] + "ies"
        elif entity.endswith(("s", "x", "z", "ch", "sh")):
            entity_plural = entity + "es"
        else:
            entity_plural = entity + "s"
        if len(ids) == 1:
            sentence = f"The {entity}{action}{date_suffix} is {value_label} {ids[0]}."
        elif len(ids) <= 10:
            joined = ", ".join(ids)
            sentence = f"The {entity_plural}{action}{date_suffix} are: {joined}."
        else:
            joined = ", ".join(ids[:10])
            sentence = (f"Found {len(ids)} {entity_plural}{action}{date_suffix}. "
                        f"First 10: {joined}. Download Excel for the full list.")
        return f"{intro}\n{sentence}" if intro else sentence

    value = rows[0].get(val_col)

    # Text-value branch: when the column holds names/strings (e.g. SalesmanName,
    # CustomerName, ProductName) rather than numeric aggregates, render as a
    # list of named entities. Without this, any non-identifier, non-numeric
    # column falls through to the "The total X is Y" template and produces
    # nonsense like "The total sales is ANSAR." for a follow-up like
    # "who are they?" that returns salesman names.
    _numeric_sample = next(
        (r.get(val_col) for r in rows if r.get(val_col) is not None),
        None,
    )
    _is_numeric = isinstance(_numeric_sample, (int, float, Decimal))
    if _numeric_sample is not None and not _is_numeric:
        names: list = []
        seen: set = set()
        for r in rows:
            v = r.get(val_col)
            if v is None:
                continue
            s = str(v).strip()
            if not s or s in seen:
                continue
            seen.add(s)
            names.append(s)
        label = _clean_col_name(val_col).lower()
        label_singular = re.sub(r"s$", "", label) if label.endswith("s") else label
        date_suffix = f" for {date_label}" if date_label else ""
        if len(names) == 1:
            sentence = f"The {label_singular}{date_suffix} is {names[0]}."
        elif len(names) <= 20:
            joined = ", ".join(names)
            sentence = f"The {label}{date_suffix}: {joined}."
        else:
            joined = ", ".join(names[:20])
            sentence = (f"Found {len(names)} {label}{date_suffix}. "
                        f"First 20: {joined}. Download Excel for the full list.")
        return f"{intro}\n{sentence}" if intro else sentence

    metric_name = _guess_metric_name(user_query, val_col)
    # Pick an aggregation label that matches the column/query so we don't end up
    # with "The total total enquiries..." when the column is already TotalEnquiries.
    q_lower = (user_query or "").lower()
    col_lower = (val_col or "").lower()
    if "count" in col_lower or "count" in q_lower or "how many" in q_lower:
        agg_word = "count of"
    elif "avg" in col_lower or "average" in q_lower:
        agg_word = "average"
    elif "max" in col_lower:
        agg_word = "maximum"
    elif "min" in col_lower:
        agg_word = "minimum"
    else:
        agg_word = "total"
    # Strip a duplicate leading aggregate word from the metric name (e.g. "total enquiries").
    metric_clean = re.sub(r"^(total|count of|count|average|avg|maximum|max|minimum|min)\s+",
                          "", metric_name, flags=re.IGNORECASE).strip() or metric_name
    if date_label:
        sentence = f"The {agg_word} {metric_clean} for {date_label} is {_fmt_number(value)}."
    else:
        sentence = f"The {agg_word} {metric_clean} is {_fmt_number(value)}."
    return f"{intro}\n{sentence}" if intro else sentence


def _guess_metric_name(user_query: str, val_col: str) -> str:
    """Guess a human-readable metric name from query and column."""
    q_lower = user_query.lower()
    for word in ["sales", "revenue", "balance", "amount", "quantity", "invoices", "discount", "vat", "tax", "collection"]:
        if word in q_lower:
            return word
    # Fall back to column name — _METRIC_LABELS is loaded from metadata.json
    # display_labels via configure(); empty if registry not configured.
    return _METRIC_LABELS.get(val_col, _clean_col_name(val_col).lower())


# ── Multi-result-set helpers (executor may return >1 result set via nextset()) ──

_META_COLS = frozenset({"_result_set"})


def _strip_meta_columns(rows: list) -> list:
    """Remove internal metadata columns (_result_set, etc.) from rows."""
    return [
        {k: v for k, v in row.items() if k not in _META_COLS}
        for row in rows
    ]


def _group_by_result_set(rows: list) -> list:
    """Split rows into groups by _result_set column. Returns [group_rows, ...]."""
    groups: dict = {}
    for row in rows:
        rs = row.get("_result_set", 0)
        groups.setdefault(rs, []).append(row)
    if not groups:
        return [rows]
    return [groups[k] for k in sorted(groups.keys())]


def _pick_group_intent(group_rows: list, user_query: str) -> str:
    """Heuristically pick the best intent label for a single result-set group."""
    q_lower = user_query.lower()
    if not group_rows:
        return "list"
    keys = list(group_rows[0].keys())
    has_month = any("month" in k.lower() for k in keys)
    has_week = any("week" in k.lower() for k in keys)
    has_period = has_month or has_week or any("date" in k.lower() for k in keys)
    if has_period:
        return "trend"
    has_amount = any(_is_amount_col(k) for k in keys)
    has_name = any("name" in k.lower() or "product" in k.lower()
                   or "customer" in k.lower() for k in keys)
    if has_name and has_amount and ("top" in q_lower or "ranking" in q_lower):
        return "ranking"
    if has_name and has_amount:
        return "ranking"
    if len(keys) <= 2 and has_name:
        return "list"
    return "list"


# ── Main Entry Point ──

def format_response(
    user_query: str,
    rows: list = None,
    sql: str = None,           # kept for backward compat (not passed to formatters)
    intent: Intent = None,
    context: QueryContext = None,   # structured semantic data from LLM parse
) -> str:
    """
    Generate a natural language response from query results.

    Uses the compact LLM formatter for successful DB result rows when an LLM
    client is configured. Intent-specific templates remain the fallback path.

    Args:
        user_query: Original user query
        rows: Query result rows (list of dicts)
        sql: The SQL that was executed (kept for backward compat, not used internally)
        intent: Already-classified intent from the pipeline
        context: Structured QueryContext carrying time_period, metric, agg_fn, etc.
    """
    try:
        # 1. Gibberish check — skip when we have rows (query clearly worked,
        # e.g. a clarification reply like "1" that resolved to a real query).
        if not rows:
            query_lower = re.sub(r"[^a-z\s]", "", user_query.lower()).strip()
            if len(query_lower) <= 2 and not query_lower.isalpha():
                return _build_gibberish_message(user_query, context)

        # 2. Non-query intents (already handled in app.py, but safety net)
        if intent == Intent.GREETING:
            return "Hi! How can I help you with ERP data?"
        if intent == Intent.FAREWELL:
            return "Goodbye! Have a great day."
        if intent == Intent.THANKS:
            return "You're welcome! Let me know if you need anything else."
        if intent == Intent.NON_ERP:
            return _build_non_erp_message(user_query, context)

        # 2b. Single-row all-NULL aggregate (e.g. SUM/COUNT with no matching rows) → treat as "no data"
        # so the user sees a clean "no sales found" message instead of "None / -".
        rows = _normalize_null_aggregate_rows(rows)

        # 3. No data — provide helpful context
        if not rows or len(rows) == 0:
            date_label = _resolve_period_display(context.time_period) if context and context.time_period else ""
            q_lower = user_query.lower()

            # Detect what entity was being queried
            entity_type = "data"
            for word in ["customer", "invoice", "sale", "product", "collection", "payment"]:
                if word in q_lower:
                    entity_type = word + "s"
                    break

            if date_label:
                return ""  # Empty - let app.py date footer handle it
            return _build_no_data_message(user_query, context)

        # 3b. Multi-result-set data — split and format each section separately.
        _result_groups = _group_by_result_set(rows)
        if len(_result_groups) > 1:
            _group_fmt = {
                "trend": _format_trend, "ranking": _format_ranking,
                "list": _format_list, "aggregation": _format_aggregation,
                "entity_lookup": _format_entity_lookup, "filter": _format_filter,
                "comparison": _format_comparison, "followup": _format_followup,
            }
            parts = []
            for group in _result_groups:
                group_rows = _strip_meta_columns(group)
                if not group_rows:
                    continue
                g_intent = _pick_group_intent(group_rows, user_query)
                fmt = _group_fmt.get(g_intent, _format_list)
                part = fmt(group_rows, user_query, context)
                if part:
                    parts.append(part)
            if parts:
                return "\n\n".join(parts)

        # 3c. Single result set — strip meta columns and try LLM summary.
        rows = _strip_meta_columns(rows)

        if _LLM_CLIENT and _LLM_MODEL and _should_use_llm_formatter(rows, intent, context):
            _date_label = (
                _resolve_period_display(context.time_period)
                if context and context.time_period
                else ""
            )
            try:
                from pipeline.response_formatter_llm import try_llm_reply
                # Merge B: pass SQL + today so the same LLM call can also emit
                # the period label + alternatives, eliminating the separate
                # period_labeler call that runs in the presenter for EXPLICIT
                # dates. The period info is stashed on `context.llm_period_info`.
                from datetime import datetime as _dt
                _llm_reply = try_llm_reply(
                    _LLM_CLIENT, _LLM_MODEL, user_query, rows, _date_label,
                    context=context,
                    sql_for_period=sql or "",
                    today_iso=_dt.today().date().isoformat(),
                )
                if _llm_reply:
                    log.info("RESPONSE: LLM reply (intent=%s, rows=%d)",
                             intent.value if intent else "default", len(rows))
                    return _llm_reply
            except Exception as _llm_err:
                log.debug("LLM reply error (%s) — falling back to templates", _llm_err)
        elif _LLM_CLIENT and _LLM_MODEL:
            log.info(
                "RESPONSE: skipping LLM formatter (non-DB/no-data shape: rows=%d cols=%d intent=%s) — using template",
                len(rows),
                len(rows[0]) if isinstance(rows[0], dict) else 1,
                intent.value if intent else "default",
            )

        # 4. Template fallback — used only when LLM is unavailable or fails.
        formatter_map = {
            Intent.AGGREGATION:   _format_aggregation,
            Intent.RANKING:       _format_ranking,
            Intent.ENTITY_LOOKUP: _format_entity_lookup,
            Intent.FILTER:        _format_filter,
            Intent.LIST:          _format_list,
            Intent.FOLLOWUP:      _format_followup,
            Intent.COMPARISON:    _format_comparison,
            Intent.TREND:         _format_trend,
        }

        formatter = formatter_map.get(intent, _format_list)
        response = formatter(rows, user_query, context)

        if response and len(response.strip()) > 3:
            log.debug("RESPONSE: Template fallback (%s)", intent.value if intent else "default")
            return response

        # 5. Fallback: generic summary (still no LLM)
        return _build_generic_summary_message(user_query, rows, context)

    except Exception as e:
        log.debug(f"Response formatting failed: {e}")
        return _build_fallback_message(user_query, context, rows)
