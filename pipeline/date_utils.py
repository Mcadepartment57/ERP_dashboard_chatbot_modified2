"""
Date detection and resolution for the NL2SQL pipeline.

Provides:
  detect_date_keyword(query)        → canonical keyword or "EXPLICIT" or None
  parse_explicit_date_keyword(query)→ "EXPLICIT_M{m}_{y}" for month refs,
                                      "EXPLICIT_RANGE_{start}_{end}" for ranges
  DateRangeResolver                 → resolves 40+ patterns → (start, end) datetimes
  build_date_sql_param(date_col, start, end) → (sql_fragment, params)

All (start, end) pairs are half-open intervals: start_inclusive, end_exclusive.
"""

import re
import logging
import calendar
from datetime import datetime, date, timedelta
from typing import Optional, Tuple

log = logging.getLogger("erp")

_MONTH_MAP: dict[str, int] = {
    "january": 1, "february": 2, "march": 3, "april": 4,
    "may": 5, "june": 6, "july": 7, "august": 8,
    "september": 9, "october": 10, "november": 11, "december": 12,
    "jan": 1, "feb": 2, "mar": 3, "apr": 4,
    "jun": 6, "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}

_MONTH_NAME_PAT = re.compile(
    r"\b(january|february|march|april|may|june|july|august|september"
    r"|october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|oct|nov|dec)\b",
    re.IGNORECASE,
)
_YEAR_PAT = re.compile(r"\b(19|20)\d{2}\b")

_VALID_KEYWORDS = frozenset({
    "TODAY", "YESTERDAY",
    "THIS_WEEK", "LAST_WEEK",
    "THIS_MONTH", "LAST_MONTH",
    "THIS_YEAR", "LAST_YEAR",
    "THIS_QUARTER", "LAST_QUARTER",
    "YEAR_TO_DATE",
    "FISCAL_YEAR_TO_DATE", "THIS_FISCAL_YEAR", "LAST_FISCAL_YEAR",
    "LAST_7_DAYS", "LAST_30_DAYS", "LAST_90_DAYS", "LAST_180_DAYS",
})

# Ordered patterns: most specific first.
_DATE_PATTERNS = [
    # ── Exact period keywords ──────────────────────────────────────────────
    (r"\btoday\b|\bright now\b",                             "TODAY"),
    (r"\byesterday\b",                                       "YESTERDAY"),
    (r"\bthis\s+weeks?\b|\bcurrent\s+weeks?\b",            "THIS_WEEK"),
    (r"\blast\s+weeks?\b|\bprevious\s+weeks?\b|\bpast\s+weeks?\b","LAST_WEEK"),
    (r"\bthis\s+months?\b|\bcurrent\s+months?\b",          "THIS_MONTH"),
    (r"\blast\s+months?\b|\bprevious\s+months?\b",         "LAST_MONTH"),
    # Quarter patterns before year patterns so "this quarter" doesn't match year
    (r"\bthis\s+quarters?\b|\bcurrent\s+quarters?\b",      "THIS_QUARTER"),
    (r"\blast\s+quarters?\b|\bprevious\s+quarters?\b",     "LAST_QUARTER"),
    # Fiscal year patterns BEFORE plain year-to-date (fiscal year to date contains "year to date")
    (r"\bfiscal\s+year\s+to\s+date\b|\bfytd\b",            "FISCAL_YEAR_TO_DATE"),
    (r"\bthis\s+fiscal\s+years?\b|\bcurrent\s+fiscal\s+years?\b","THIS_FISCAL_YEAR"),
    (r"\blast\s+fiscal\s+years?\b|\bprevious\s+fiscal\s+years?\b","LAST_FISCAL_YEAR"),
    # Multi-month range: "march and april", "jan and feb this year"
    # Must appear BEFORE "this year" so the month names take priority
    (r"\b(?:january|february|march|april|may|june|july|august|september|october|november|december"
     r"|jan|feb|mar|apr|jun|jul|aug|sep|oct|nov|dec)\s+and\s+"
     r"(?:january|february|march|april|may|june|july|august|september|october|november|december"
     r"|jan|feb|mar|apr|jun|jul|aug|sep|oct|nov|dec)\b",    "EXPLICIT"),
    # Year-to-date before "this year" to avoid partial match
    (r"\byear\s+to\s+date\b|\bytd\b",                       "YEAR_TO_DATE"),
    (r"\bthis\s+years?\b|\bcurrent\s+years?\b",            "THIS_YEAR"),
    (r"\blast\s+years?\b|\bprevious\s+years?\b",           "LAST_YEAR"),
    # Named N-day shortcuts before generic last-N pattern
    (r"\blast\s+7\s+days?\b|\bpast\s+7\s+days?\b",          "LAST_7_DAYS"),
    (r"\blast\s+30\s+days?\b|\bpast\s+30\s+days?\b",        "LAST_30_DAYS"),
    (r"\blast\s+90\s+days?\b|\bpast\s+90\s+days?\b",        "LAST_90_DAYS"),
    (r"\blast\s+180\s+days?\b|\bpast\s+180\s+days?\b",      "LAST_180_DAYS"),

    # ── EXPLICIT: user mentioned a time but needs DateRangeResolver ────────
    # Quarters with optional year: Q1 2025, q3, etc.
    (r"\bq[1-4]\b",                                          "EXPLICIT"),
    # Month names
    (r"\b(?:january|february|march|april|may|june|july|august|september|october|november|december)\b",
                                                             "EXPLICIT"),
    (r"\b(?:jan|feb|mar|apr|jun|jul|aug|sep|oct|nov|dec)\b","EXPLICIT"),
    # "between ... and ..." date range
    (r"\bbetween\s+\w+\s+and\s+",                           "EXPLICIT"),
    # "last N days/months/weeks/years" (arbitrary N)
    (r"\blast\s+\d+\s+(?:days?|months?|weeks?|years?)\b",   "EXPLICIT"),
    (r"\bpast\s+\d+\s+(?:days?|months?|weeks?|years?)\b",   "EXPLICIT"),
    # "from X to Y"
    (r"\bfrom\s+.+?\s+to\s+",                               "EXPLICIT"),
    # ISO / DD-MM-YYYY dates
    (r"\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b",                   "EXPLICIT"),
    (r"\b\d{1,2}[-/]\d{1,2}[-/]\d{4}\b",                   "EXPLICIT"),
    # Standalone 4-digit year — last so full date patterns match first
    (r"\b(?:19|20)\d{2}\b",                                  "EXPLICIT"),
]

_COMPILED_PATTERNS = [(re.compile(pat, re.IGNORECASE), kw) for pat, kw in _DATE_PATTERNS]


def detect_date_keyword(query: str, groq_client=None) -> str | None:
    """
    Regex-based detection of time period references in a query.

    Returns:
        A standard keyword from _VALID_KEYWORDS — deterministic date filter.
        "EXPLICIT" — user mentioned a time that requires DateRangeResolver.
        None — no time period mentioned (callers default to LAST_30_DAYS).
    """
    q = query.lower().strip()
    for pattern, keyword in _COMPILED_PATTERNS:
        if pattern.search(q):
            log.info("DATE DETECTOR: '%s' → %s", query[:80], keyword)
            return keyword
    log.info("DATE DETECTOR: '%s' → no date found", query[:80])
    return None


def parse_explicit_date_keyword(query: str) -> str | None:
    """Convert an EXPLICIT date reference to a resolvable keyword.

    Priority:
      1. "EXPLICIT_M{month}_{year}" — single month reference (legacy format,
         still used by _query_distinct_with_date directly).
      2. "EXPLICIT_RANGE_{start_iso}_{end_iso}" — any range DateRangeResolver
         can handle (e.g. "Q1 2025", "last 3 months", "between April and June").
      3. None — not resolvable.
    """
    # Try single-month resolution first (fast path, backward-compatible)
    m = _MONTH_NAME_PAT.search(query)
    if m:
        # Let resolver handle "between X and Y" and "MONTH1 and MONTH2" ranges
        if not re.search(r"\bbetween\b", query, re.IGNORECASE):
            # Two distinct month names → multi-month range; skip fast path
            all_months = _MONTH_NAME_PAT.findall(query)
            if len(all_months) < 2:
                month = _MONTH_MAP[m.group(1).lower()]
                y = _YEAR_PAT.search(query)
                year = int(y.group()) if y else datetime.now().year
                return f"EXPLICIT_M{month}_{year}"

    # Fall back to DateRangeResolver for everything else
    from config import FISCAL_YEAR_START_MONTH
    resolver = DateRangeResolver(fiscal_year_start_month=FISCAL_YEAR_START_MONTH)
    result = resolver.resolve(query)
    if result:
        start, end = result
        return f"EXPLICIT_RANGE_{start.date().isoformat()}_{end.date().isoformat()}"

    return None


# ---------------------------------------------------------------------------
# DateRangeResolver
# ---------------------------------------------------------------------------

class DateRangeResolver:
    """
    Resolves 40+ natural language date patterns to half-open (start, end) pairs.

    All returned datetimes are naive (no tzinfo). The convention is:
        start_inclusive <= record_date < end_exclusive
    which maps cleanly to SQL: col >= start AND col < end
    """

    _LAST_N_DAYS_PAT   = re.compile(r"\b(?:last|past)\s+(\d+)\s+days?\b",   re.IGNORECASE)
    _LAST_N_WEEKS_PAT  = re.compile(r"\b(?:last|past)\s+(\d+)\s+weeks?\b",  re.IGNORECASE)
    _LAST_N_MONTHS_PAT = re.compile(r"\b(?:last|past)\s+(\d+)\s+months?\b", re.IGNORECASE)
    _LAST_N_YEARS_PAT  = re.compile(r"\b(?:last|past)\s+(\d+)\s+years?\b",  re.IGNORECASE)
    _QUARTER_YEAR_PAT  = re.compile(r"\bq([1-4])(?:\s+(\d{4}))?\b",         re.IGNORECASE)
    _ISO_DATE_PAT      = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")
    _DMY_DATE_PAT      = re.compile(r"\b(\d{1,2})[/\-](\d{1,2})[/\-](\d{4})\b")
    _BETWEEN_PAT       = re.compile(
        r"\bbetween\s+(january|february|march|april|may|june|july|august|"
        r"september|october|november|december|jan|feb|mar|apr|jun|jul|aug|"
        r"sep|oct|nov|dec)\s+and\s+(january|february|march|april|may|june|"
        r"july|august|september|october|november|december|jan|feb|mar|apr|"
        r"jun|jul|aug|sep|oct|nov|dec)(?:\s+(\d{4}))?",
        re.IGNORECASE,
    )
    _MULTI_MONTH_PAT   = re.compile(
        r"\b(january|february|march|april|may|june|july|august|"
        r"september|october|november|december|jan|feb|mar|apr|jun|jul|aug|"
        r"sep|oct|nov|dec)\s+and\s+(january|february|march|april|may|june|"
        r"july|august|september|october|november|december|jan|feb|mar|apr|"
        r"jun|jul|aug|sep|oct|nov|dec)\b",
        re.IGNORECASE,
    )

    def __init__(self, fiscal_year_start_month: int = 4):
        self.fiscal_year_start_month = max(1, min(12, fiscal_year_start_month))

    def resolve(self, query: str, ref: datetime = None) -> Optional[Tuple[datetime, datetime]]:
        """Resolve a natural language date reference to (start_inclusive, end_exclusive).

        Returns None when no date pattern is found.
        """
        if ref is None:
            ref = datetime.now()
        today = ref.date()
        tomorrow = today + timedelta(days=1)

        q = query.lower().strip()

        def _dt(d: date) -> datetime:
            return datetime(d.year, d.month, d.day)

        # ── Today / Yesterday ──────────────────────────────────────────────
        if re.search(r"\btoday\b|\bright now\b", q):
            return _dt(today), _dt(tomorrow)
        if re.search(r"\byesterday\b", q):
            yesterday = today - timedelta(days=1)
            return _dt(yesterday), _dt(today)

        # ── This/Last Week (ISO: Mon–Sun) ─────────────────────────────────
        if re.search(r"\bthis\s+week\b|\bcurrent\s+week\b", q):
            mon = today - timedelta(days=today.weekday())
            return _dt(mon), _dt(mon + timedelta(days=7))
        if re.search(r"\blast\s+week\b|\bprevious\s+week\b", q):
            mon = today - timedelta(days=today.weekday())
            last_mon = mon - timedelta(days=7)
            return _dt(last_mon), _dt(mon)

        # ── This/Last Month ───────────────────────────────────────────────
        if re.search(r"\bthis\s+month\b|\bcurrent\s+month\b", q):
            start = date(today.year, today.month, 1)
            return _dt(start), _dt(self._add_months(start, 1))
        if re.search(r"\blast\s+month\b|\bprevious\s+month\b", q):
            this_start = date(today.year, today.month, 1)
            last_start = self._subtract_months(this_start, 1)
            return _dt(last_start), _dt(this_start)

        # ── This/Last Quarter ─────────────────────────────────────────────
        if re.search(r"\bthis\s+quarter\b|\bcurrent\s+quarter\b", q):
            qs, qe = self._current_quarter(today)
            return _dt(qs), _dt(qe)
        if re.search(r"\blast\s+quarter\b|\bprevious\s+quarter\b", q):
            qs, qe = self._last_quarter(today)
            return _dt(qs), _dt(qe)

        # ── Q1–Q4 [YEAR] ──────────────────────────────────────────────────
        qm = self._QUARTER_YEAR_PAT.search(q)
        if qm:
            qn = int(qm.group(1))
            year = int(qm.group(2)) if qm.group(2) else today.year
            qs = date(year, (qn - 1) * 3 + 1, 1)
            qe = date(year + 1, 1, 1) if qn == 4 else date(year, qn * 3 + 1, 1)
            return _dt(qs), _dt(qe)

        # ── Fiscal year patterns (before YTD — "fiscal year to date" contains "year to date") ──
        if re.search(r"\bfiscal\s+year\s+to\s+date\b|\bfytd\b", q):
            fstart = self._fiscal_year_start(today)
            return _dt(fstart), _dt(tomorrow)
        if re.search(r"\bthis\s+fiscal\s+year\b|\bcurrent\s+fiscal\s+year\b", q):
            fstart = self._fiscal_year_start(today)
            fend = date(fstart.year + 1, self.fiscal_year_start_month, 1)
            return _dt(fstart), _dt(fend)
        if re.search(r"\blast\s+fiscal\s+year\b|\bprevious\s+fiscal\s+year\b", q):
            fstart = self._fiscal_year_start(today)
            prev_fstart = date(fstart.year - 1, self.fiscal_year_start_month, 1)
            return _dt(prev_fstart), _dt(fstart)

        # ── Year-to-date / YTD ────────────────────────────────────────────
        if re.search(r"\byear\s+to\s+date\b|\bytd\b", q):
            return _dt(date(today.year, 1, 1)), _dt(tomorrow)

        # ── MONTH1 and MONTH2 [YEAR/this year] — e.g. "march and april this year" ─
        # Must precede "this year" so specific months take priority
        mm2 = self._MULTI_MONTH_PAT.search(q)
        if mm2:
            m1 = _MONTH_MAP[mm2.group(1).lower()]
            m2 = _MONTH_MAP[mm2.group(2).lower()]
            y = _YEAR_PAT.search(q)
            year = int(y.group()) if y else today.year
            start = date(year, m1, 1)
            end = self._add_months(date(year, m2, 1), 1)
            return _dt(start), _dt(end)

        # ── This/Last Year ────────────────────────────────────────────────
        if re.search(r"\bthis\s+year\b|\bcurrent\s+year\b", q):
            return _dt(date(today.year, 1, 1)), _dt(date(today.year + 1, 1, 1))
        if re.search(r"\blast\s+year\b|\bprevious\s+year\b", q):
            return _dt(date(today.year - 1, 1, 1)), _dt(date(today.year, 1, 1))

        # ── Named N-day shortcuts ─────────────────────────────────────────
        if re.search(r"\blast\s+7\s+days?\b|\bpast\s+7\s+days?\b", q):
            return _dt(today - timedelta(days=7)), _dt(tomorrow)
        if re.search(r"\blast\s+30\s+days?\b|\bpast\s+30\s+days?\b", q):
            return _dt(today - timedelta(days=30)), _dt(tomorrow)
        if re.search(r"\blast\s+90\s+days?\b|\bpast\s+90\s+days?\b", q):
            return _dt(today - timedelta(days=90)), _dt(tomorrow)
        if re.search(r"\blast\s+180\s+days?\b|\bpast\s+180\s+days?\b", q):
            return _dt(today - timedelta(days=180)), _dt(tomorrow)

        # ── Last N days/weeks/months/years (arbitrary N) ──────────────────
        m = self._LAST_N_DAYS_PAT.search(q)
        if m:
            n = int(m.group(1))
            return _dt(today - timedelta(days=n)), _dt(tomorrow)

        m = self._LAST_N_WEEKS_PAT.search(q)
        if m:
            n = int(m.group(1))
            return _dt(today - timedelta(weeks=n)), _dt(tomorrow)

        m = self._LAST_N_MONTHS_PAT.search(q)
        if m:
            n = int(m.group(1))
            start = self._subtract_months(today, n)
            return _dt(start), _dt(tomorrow)

        m = self._LAST_N_YEARS_PAT.search(q)
        if m:
            n = int(m.group(1))
            # Subtract N years (handle leap-year edge: Feb 29 → Feb 28)
            try:
                start = today.replace(year=today.year - n)
            except ValueError:
                start = today.replace(year=today.year - n, day=28)
            return _dt(start), _dt(tomorrow)

        # ── Between MONTH1 and MONTH2 [YEAR] ─────────────────────────────
        bm = self._BETWEEN_PAT.search(q)
        if bm:
            m1 = _MONTH_MAP[bm.group(1).lower()]
            m2 = _MONTH_MAP[bm.group(2).lower()]
            year = int(bm.group(3)) if bm.group(3) else today.year
            start = date(year, m1, 1)
            end = self._add_months(date(year, m2, 1), 1)
            return _dt(start), _dt(end)

        # ── ISO date YYYY-MM-DD ───────────────────────────────────────────
        im = self._ISO_DATE_PAT.search(query)  # use original case
        if im:
            d = date(int(im.group(1)), int(im.group(2)), int(im.group(3)))
            return _dt(d), _dt(d + timedelta(days=1))

        # ── DD/MM/YYYY or DD-MM-YYYY ──────────────────────────────────────
        dm = self._DMY_DATE_PAT.search(query)
        if dm:
            d = date(int(dm.group(3)), int(dm.group(2)), int(dm.group(1)))
            return _dt(d), _dt(d + timedelta(days=1))

        # ── Specific month name [YEAR] ────────────────────────────────────
        mm = _MONTH_NAME_PAT.search(query)
        if mm:
            month = _MONTH_MAP[mm.group(1).lower()]
            y = _YEAR_PAT.search(query)
            year = int(y.group()) if y else today.year
            start = date(year, month, 1)
            return _dt(start), _dt(self._add_months(start, 1))

        # ── Standalone 4-digit year ───────────────────────────────────────
        y = _YEAR_PAT.search(query)
        if y:
            year = int(y.group())
            return _dt(date(year, 1, 1)), _dt(date(year + 1, 1, 1))

        return None

    # ── Private helpers ───────────────────────────────────────────────────

    def _current_quarter(self, today: date) -> Tuple[date, date]:
        q = (today.month - 1) // 3        # 0-based quarter index
        start = date(today.year, q * 3 + 1, 1)
        end = date(today.year + 1, 1, 1) if q == 3 else date(today.year, (q + 1) * 3 + 1, 1)
        return start, end

    def _last_quarter(self, today: date) -> Tuple[date, date]:
        qs, _ = self._current_quarter(today)
        prev = self._subtract_months(qs, 3)
        return prev, qs

    def _fiscal_year_start(self, today: date) -> date:
        fsm = self.fiscal_year_start_month
        if today.month >= fsm:
            return date(today.year, fsm, 1)
        return date(today.year - 1, fsm, 1)

    @staticmethod
    def _add_months(d: date, n: int) -> date:
        month = d.month + n
        year = d.year + (month - 1) // 12
        month = (month - 1) % 12 + 1
        return date(year, month, 1)

    @staticmethod
    def _subtract_months(d: date, n: int) -> date:
        month = d.month - n
        year = d.year
        while month <= 0:
            month += 12
            year -= 1
        return date(year, month, 1)


# ---------------------------------------------------------------------------
# Parameterized SQL helper
# ---------------------------------------------------------------------------

def build_date_sql_param(date_col: str, start: datetime, end: datetime) -> Tuple[str, list]:
    """Build a parameterized SQL fragment for a half-open [start, end) date range.

    Returns (sql_fragment, [start_date, end_date]) where the fragment uses
    two '?' placeholders.  Callers must append these params to their existing
    parameter list.

    Example:
        sql_frag, params = build_date_sql_param("[Invoice Date]", start, end)
        full_sql = f"SELECT ... WHERE {sql_frag} AND [Customer Name] LIKE ?"
        execute_sql(full_sql, params + [like_pattern])
    """
    dc = f"[{date_col}]" if (" " in date_col or not date_col.isidentifier()) else date_col
    sql = f"CAST({dc} AS DATE) >= ? AND CAST({dc} AS DATE) < ?"
    return sql, [start.date(), end.date()]
