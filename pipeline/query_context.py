"""
QueryContext — Structured semantic data carrier from parser to formatter.

Eliminates SQL string inspection in the response formatter by providing
structured metadata about what was queried (time period, metric, dimension, etc.).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date as _date_cls, timedelta
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from pipeline.entity_extractor import ExtractedEntities


# ── Lookup tables ─────────────────────────────────────────────────────────────

_DATE_KEYWORD_TO_LABEL: dict = {
    "TODAY":      "today",
    "THIS_WEEK":  "this week",
    "LAST_WEEK":  "last week",
    "THIS_MONTH": "this month",
    "LAST_MONTH": "last month",
    "THIS_YEAR":  "this year",
    "LAST_YEAR":  "last year",
    "FUTURE":     "upcoming",
}

# Populated from schema_registry.get_display_labels() via configure().
# Empty dict until configure() is called at startup.
_METRIC_DISPLAY: dict = {}


def configure(schema_registry) -> None:
    """Load metric display labels from metadata.json column_roles.display_labels."""
    global _METRIC_DISPLAY
    if not schema_registry:
        return
    _METRIC_DISPLAY = dict(schema_registry.get_display_labels() or {})

_AGG_DISPLAY: dict = {
    "SUM":   "total",
    "COUNT": "count",
    "AVG":   "average",
    "MAX":   "maximum",
    "MIN":   "minimum",
}


# ── QueryContext dataclass ────────────────────────────────────────────────────

@dataclass
class QueryContext:
    metric: Optional[str] = None            # "NetTotal", "Quantity", etc.
    agg_fn: Optional[str] = None            # "SUM", "COUNT", "AVG", "MAX", "MIN"
    dimension: Optional[str] = None         # "CustomerName", "ProductName", etc.
    time_period: Optional[str] = None       # "today", "this month", "last year", "27-Feb-2026"
    top_n: Optional[int] = None             # plan.limit value
    comparison_period: Optional[str] = None # "This Month vs Last Month"
    is_inherited_time: bool = False         # True if time came from session, not current query
    # Follow-up carry-over: the answer LLM uses the prior Q&A verbatim to
    # naturally re-state whatever context the user established earlier
    # (salesman/customer/period/etc.). No schema-specific regex needed.
    is_followup: bool = False
    prior_question: Optional[str] = None
    prior_answer: Optional[str] = None
    # Merge B: filled in by response_formatter_llm when the combined reply +
    # period call ran. Presenter reads this to skip its own generate_period_label
    # LLM round-trip.
    # Shape: {"period": "Jan 2026", "alternatives": ["Dec 2025", "Feb 2026", ...]}
    # or None when the combined call did not produce period info.
    llm_period_info: Optional[dict] = None


# ── Date range → human label ─────────────────────────────────────────────────

def _parse_iso(s: str) -> Optional[_date_cls]:
    if not s:
        return None
    try:
        return _date_cls.fromisoformat(s.strip())
    except (ValueError, AttributeError):
        return None


def _format_date_range_label(
    date_from: Optional[str],
    date_to: Optional[str],
) -> Optional[str]:
    """Convert ISO date strings to a human-readable period label."""
    if not date_from and not date_to:
        return None

    today     = _date_cls.today()
    yesterday = today - timedelta(days=1)

    d_from = _parse_iso(date_from)
    d_to   = _parse_iso(date_to)

    # ── Single-day range ──────────────────────────────────────────────────────
    if d_from and d_to and d_from == d_to:
        if d_from == today:
            return "today"
        if d_from == yesterday:
            return "yesterday"
        return d_from.strftime("%d-%b-%Y")

    # ── Named multi-day ranges ────────────────────────────────────────────────
    if d_from and d_to:
        # Last 30 days default
        if d_to == today and (today - d_from).days == 30:
            return "last 30 days"

        month_start = today.replace(day=1)
        year_start  = today.replace(month=1, day=1)

        if d_from == month_start and d_to == today:
            return "this month"
        if d_from == year_start and d_to == today:
            return "this year"

        lme = month_start - timedelta(days=1)
        lms = lme.replace(day=1)
        if d_from == lms and d_to == lme:
            return "last month"

        last_year = today.year - 1
        if d_from == _date_cls(last_year, 1, 1) and d_to == _date_cls(last_year, 12, 31):
            return "last year"

        tws = today - timedelta(days=today.weekday())
        twe = tws + timedelta(days=6)
        if d_from == tws and d_to == twe:
            return "this week"

        lws = tws - timedelta(days=7)
        lwe = tws - timedelta(days=1)
        if d_from == lws and d_to == lwe:
            return "last week"

        # Generic range
        return f"{d_from.strftime('%d-%b-%Y')} to {d_to.strftime('%d-%b-%Y')}"

    # ── Single bound ──────────────────────────────────────────────────────────
    d = d_from or d_to
    if d == today:
        return "today"
    if d == yesterday:
        return "yesterday"
    return d.strftime("%d-%b-%Y") if d else None

