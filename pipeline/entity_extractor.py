"""
Entity Extractor: DB-backed fuzzy matching for customer/product/salesman/city resolution.

The LLM (llm_query_parser) extracts entity references from queries and passes raw
name strings here. This module resolves them against actual DB values via fuzzy matching.
No regex-based extraction — that is fully handled by the LLM.
"""

import re
from dataclasses import dataclass, field
from typing import Optional, List, Dict
from datetime import date as date_type

from utils.logger import log

from rapidfuzz import fuzz, process
from pipeline.executor import execute_sql

# Words that describe ranking/aggregation intent — never entity names.
# Used by _fuzzy_match_multiple() and nl2sql_pipeline._is_pure_ranking_query().
RANKING_STOPWORDS: frozenset = frozenset({
    "top", "bottom", "best", "worst", "highest", "lowest",
    "most", "least", "maximum", "minimum", "max", "min",
    "first", "last", "latest", "recent", "newest", "oldest",
    "largest", "smallest", "biggest",
})
GENERIC_STOPWORDS: frozenset = frozenset({
    "all", "any", "every", "some", "sold", "purchased", "bought",
    "ordered", "delivered", "active", "inactive",
    "current", "previous", "show", "list", "give", "find",
    "which", "what", "who", "many", "much", "number",
    "count", "total", "sum", "average", "avg",
    "sold", "products", "product", "customers", "customer",
    "salesman", "salesmen", "sales", "invoice", "invoices",
    "items", "item", "quantity", "revenue", "amount", "value",
    "wise", "based", "year", "month", "week", "today",
    "stock", "stocks", "inventory",
})
ENTITY_STOPWORDS: frozenset = RANKING_STOPWORDS | GENERIC_STOPWORDS


@dataclass
class DateRange:
    """Used by QueryPlanner.plan() (test path only). LLM path uses ISO date strings directly."""
    range_type: str
    label: str
    month: Optional[int] = None
    year: Optional[int] = None
    days: Optional[int] = None
    specific_date: Optional[date_type] = None


@dataclass
class ExtractedEntities:
    raw_query: str = ""
    customer_names: List[str] = field(default_factory=list)
    product_names: List[str] = field(default_factory=list)
    invoice_numbers: List[str] = field(default_factory=list)
    date_range: Optional[DateRange] = None
    numeric_values: List[float] = field(default_factory=list)
    limit: Optional[int] = None
    sort_direction: Optional[str] = None
    metric: Optional[str] = None
    columns_requested: List[str] = field(default_factory=list)
    group_by_entity: Optional[str] = None
    comparison_operator: Optional[str] = None
    salesman: Optional[str] = None
    city: Optional[str] = None
    has_compound_filter: bool = False
    compound_operator: Optional[str] = None
    secondary_metric: Optional[str] = None
    secondary_comparison_op: Optional[str] = None
    secondary_numeric_values: List[float] = field(default_factory=list)
    state_name: Optional[str] = None          # For state-level filtering
    location: Optional[str] = None            # For location-level filtering
    unresolved_refs: List[dict] = field(default_factory=list)  # cross-column ambiguous refs
    customer_ambiguous: List[dict] = field(default_factory=list)  # [{"ref": "prestige", "matches": [...]}]
    product_ambiguous: List[dict] = field(default_factory=list)   # [{"ref": "jaquar", "matches": [...]}]
    salesman_ambiguous: List[dict] = field(default_factory=list)  # [{"ref": "dilshad", "matches": [...]}]
    column_hint_not_found: List[dict] = field(default_factory=list)  # [{"ref": "prestige", "col": "customer"}]
    product_aggregate_refs: List[dict] = field(default_factory=list)  # unused; kept for backward compat — always empty
    product_brand_refs: List[dict] = field(default_factory=list)     # [{"ref": "berger", "count": 6}] — brand-like → LIKE filter


def _fuzzy_match(query_term: str, known_values: List[str], threshold: float = 0.6) -> Optional[str]:
    """Fuzzy match a raw name against a list of known DB values."""
    query_lower = query_term.lower().strip()
    # Require at least 4 characters — short strings (e.g. "ghi", "abc") cause
    # false-positive partial_ratio matches inside long customer/product names.
    if not query_lower or len(query_lower) < 4:
        return None

    # Exact match (fast path)
    for known in known_values:
        if query_lower == known.lower():
            return known

    # Space-normalized matching: handle queries like "prestigeenterprisespandeshwara"
    # where user types without spaces but DB has "PRESTIGE ENTERPRISES PANDESHWARA"
    query_nospaces = query_lower.replace(" ", "")
    best_match = None
    best_score = 0.0
    for known in known_values:
        known_nospaces = known.lower().replace(" ", "")
        if query_nospaces in known_nospaces and len(query_nospaces) >= 4:
            score = min(0.95, len(query_nospaces) / len(known_nospaces) + 0.1)
            if score > best_score:
                best_score = score
                best_match = known

    if best_match:
        return best_match

    query_tokens = [t for t in query_lower.split() if len(t) >= 3]

    try:
        # Step 1: Fast candidate pool via token_set_ratio
        pool = process.extract(
            query_lower,
            [k.lower() for k in known_values],
            scorer=fuzz.token_set_ratio,
            limit=15,
        )

        for _, ts_score_raw, idx in pool:
            ts_score = ts_score_raw / 100.0
            known_orig = known_values[idx]
            known_tokens = known_orig.lower().strip().split()

            # Step 2: Token-level gate — does any query word match a candidate word?
            best_tok_sim = 0.0
            for qt in query_tokens:
                for kt in known_tokens:
                    if len(kt) < 3:
                        continue
                    if qt == kt:
                        best_tok_sim = 1.0
                        break
                    sim = fuzz.ratio(qt, kt) / 100.0
                    if sim > best_tok_sim:
                        best_tok_sim = sim
                if best_tok_sim == 1.0:
                    break

            # Step 3: Score and gate.
            # Token comparison needs a floor of 0.70 — a 0.5 ratio threshold is too
            # loose for short token pairs (e.g. fuzz.ratio("artize","water") ≈ 0.545).
            tok_threshold = max(threshold, 0.70)
            if best_tok_sim >= tok_threshold:
                final_score = max(best_tok_sim, ts_score * 0.9)
            elif ts_score >= 0.85:
                # Very strong whole-string match even without token match
                # (catches complex multi-word queries like "jaquar cp bidet")
                final_score = ts_score * 0.85
            else:
                continue  # REJECT: no meaningful word-level match

            if final_score > best_score:
                best_score = final_score
                best_match = known_orig

    except ImportError:
        for known in known_values:
            known_lower = known.lower()
            if query_lower in known_lower and len(query_lower) >= 3:
                score = len(query_lower) / len(known_lower)
                if score > best_score:
                    best_score = score
                    best_match = known
            if known_lower.startswith(query_lower) and len(query_lower) >= 3:
                score = len(query_lower) / len(known_lower) + 0.1
                if score > best_score:
                    best_score = score
                    best_match = known

    return best_match if best_score >= threshold else None


def _fuzzy_match_multiple(query_term: str, known_values: List[str], threshold: float = 0.6, max_results: int = 5) -> List[str]:
    """Return all known values with fuzzy score >= threshold, sorted by score desc."""
    query_lower = query_term.lower().strip()
    if not query_lower or len(query_lower) < 4:
        return []

    # Reject terms that are entirely ranking/generic operators ("top sold", "most sold", etc.)
    # These are never entity names and cause false-positive matches on product/customer names.
    alpha_tokens = [t for t in re.findall(r"[a-z]+", query_lower) if len(t) >= 3]
    if alpha_tokens and all(t in ENTITY_STOPWORDS for t in alpha_tokens):
        return []

    # Exact match: return immediately as single-item list
    for known in known_values:
        if query_lower == known.lower():
            return [known]

    # Space-normalized matching: handle queries like "prestigeenterprisespandeshwara"
    # where user types without spaces but DB has "PRESTIGE ENTERPRISES PANDESHWARA"
    query_nospaces = query_lower.replace(" ", "")
    scored: Dict[str, float] = {}
    for known in known_values:
        known_nospaces = known.lower().replace(" ", "")
        if query_nospaces in known_nospaces and len(query_nospaces) >= 4:
            score = min(0.95, len(query_nospaces) / len(known_nospaces) + 0.1)
            if score > scored.get(known, 0.0):
                scored[known] = score

    query_tokens = [t for t in query_lower.split() if len(t) >= 3]

    try:
        # Step 1: Fast candidate pool via token_set_ratio
        pool = process.extract(
            query_lower,
            [k.lower() for k in known_values],
            scorer=fuzz.token_set_ratio,
            limit=max(30, max_results * 5),
        )

        for _, ts_score_raw, idx in pool:
            ts_score = ts_score_raw / 100.0
            known_orig = known_values[idx]
            known_lower_val = known_orig.lower().strip()
            known_tokens = known_lower_val.split()

            # Step 2 + 3: Token-level gate and scoring.
            # Multi-word queries: require EVERY query token to clear 0.70 against
            # some candidate token — prevents false matches for phrases like
            # "inspired interiors" where only one word matches the candidate.
            # Single-token queries: original ANY-token gate preserved.
            tok_threshold = max(threshold, 0.70)

            if len(query_tokens) >= 2:
                per_tok_best = []
                for qt in query_tokens:
                    best = 0.0
                    for kt in known_tokens:
                        if len(kt) < 3:
                            continue
                        if qt == kt:
                            best = 1.0
                            break
                        sim = fuzz.ratio(qt, kt) / 100.0
                        if sim > best:
                            best = sim
                    per_tok_best.append(best)
                if all(s >= tok_threshold for s in per_tok_best):
                    final_score = max(min(per_tok_best), ts_score * 0.9)
                elif ts_score >= 0.90:
                    final_score = ts_score * 0.85
                else:
                    continue  # REJECT: not all query tokens matched
            else:
                best_tok_sim = 0.0
                for qt in query_tokens:
                    for kt in known_tokens:
                        if len(kt) < 3:
                            continue
                        if qt == kt:
                            best_tok_sim = 1.0
                            break
                        sim = fuzz.ratio(qt, kt) / 100.0
                        if sim > best_tok_sim:
                            best_tok_sim = sim
                    if best_tok_sim == 1.0:
                        break
                if best_tok_sim >= tok_threshold:
                    final_score = max(best_tok_sim, ts_score * 0.9)
                elif ts_score >= 0.85:
                    final_score = ts_score * 0.85
                else:
                    continue  # REJECT: no meaningful word-level match

            if final_score >= threshold:
                if final_score > scored.get(known_orig, 0.0):
                    scored[known_orig] = final_score

    except ImportError:
        for known in known_values:
            known_lower = known.lower()
            if query_lower in known_lower and len(query_lower) >= 3:
                score = len(query_lower) / len(known_lower)
                if score >= threshold:
                    scored[known] = max(scored.get(known, 0.0), score)

    # Sort by score descending, cap at max_results
    return [k for k, _ in sorted(scored.items(), key=lambda x: -x[1])][:max_results]


def _build_date_where(date_col: str) -> dict:
    """Build date WHERE clause templates using the given date column name.

    `date_col` is required — callers must pass the date column from
    schema_registry.get_date_column(). No hardcoded fallback.

    All range expressions are half-open: col >= start AND col < end.
    """
    if not date_col:
        raise ValueError("_build_date_where requires a date_col from schema_registry")
    dc = f"[{date_col}]" if (" " in date_col or not date_col.isidentifier()) else date_col
    # Reusable sub-expressions
    _q_start = f"DATEFROMPARTS(YEAR(GETDATE()), ((DATEPART(QUARTER,GETDATE())-1)*3)+1, 1)"
    return {
        "TODAY":      f"CAST({dc} AS DATE) = CAST(GETDATE() AS DATE)",
        "YESTERDAY":  f"CAST({dc} AS DATE) = CAST(DATEADD(DAY,-1,GETDATE()) AS DATE)",
        "THIS_WEEK":  (f"{dc} >= DATEADD(DAY, 1-DATEPART(WEEKDAY,GETDATE()), CAST(GETDATE() AS DATE)) "
                       f"AND {dc} < DATEADD(DAY, 8-DATEPART(WEEKDAY,GETDATE()), CAST(GETDATE() AS DATE))"),
        "LAST_WEEK":  (f"{dc} >= DATEADD(DAY, -6-DATEPART(WEEKDAY,GETDATE()), CAST(GETDATE() AS DATE)) "
                       f"AND {dc} < DATEADD(DAY, 1-DATEPART(WEEKDAY,GETDATE()), CAST(GETDATE() AS DATE))"),
        "THIS_MONTH": (f"{dc} >= DATEFROMPARTS(YEAR(GETDATE()),MONTH(GETDATE()),1) "
                       f"AND {dc} < DATEADD(MONTH,1,DATEFROMPARTS(YEAR(GETDATE()),MONTH(GETDATE()),1))"),
        "LAST_MONTH": (f"{dc} >= DATEFROMPARTS(YEAR(DATEADD(MONTH,-1,GETDATE())),MONTH(DATEADD(MONTH,-1,GETDATE())),1) "
                       f"AND {dc} < DATEFROMPARTS(YEAR(GETDATE()),MONTH(GETDATE()),1)"),
        "THIS_QUARTER": (f"{dc} >= {_q_start} "
                         f"AND {dc} < DATEADD(QUARTER,1,{_q_start})"),
        "LAST_QUARTER": (f"{dc} >= DATEADD(QUARTER,-1,{_q_start}) "
                         f"AND {dc} < {_q_start}"),
        "THIS_YEAR":  (f"{dc} >= DATEFROMPARTS(YEAR(GETDATE()),1,1) "
                       f"AND {dc} < DATEFROMPARTS(YEAR(GETDATE())+1,1,1)"),
        "LAST_YEAR":  (f"{dc} >= DATEFROMPARTS(YEAR(GETDATE())-1,1,1) "
                       f"AND {dc} < DATEFROMPARTS(YEAR(GETDATE()),1,1)"),
        "YEAR_TO_DATE": (f"{dc} >= DATEFROMPARTS(YEAR(GETDATE()),1,1) "
                         f"AND CAST({dc} AS DATE) <= CAST(GETDATE() AS DATE)"),
        "LAST_7_DAYS":   f"{dc} > DATEADD(DAY,  -7, CAST(GETDATE() AS DATE))",
        "LAST_30_DAYS":  f"{dc} > DATEADD(DAY, -30, CAST(GETDATE() AS DATE))",
        "LAST_90_DAYS":  f"{dc} > DATEADD(DAY, -90, CAST(GETDATE() AS DATE))",
        "LAST_180_DAYS": f"{dc} > DATEADD(DAY,-180, CAST(GETDATE() AS DATE))",
    }


def _query_distinct_with_date(column: str, name_ref: str, date_keyword: str,
                               max_results: int = 6, view: str = "V_InvoiceDetail",
                               date_col: str = "", net_total_col: str = "",
                               source_query: str = "") -> List[str]:
    """Query distinct column values matching name_ref pattern AND within date_keyword period.

    date_keyword may be:
      - A standard keyword (TODAY, THIS_MONTH, THIS_QUARTER, …) → static SQL template
      - EXPLICIT_M{month}_{year} → legacy single-month filter
      - EXPLICIT_RANGE_{start_iso}_{end_iso} → parameterized half-open range
      - EXPLICIT (+ source_query) → DateRangeResolver fallback
      - Anything else → returns [] (no date filtering possible)

    When net_total_col is provided, only rows where SUM(net_total_col) > 0 are returned.
    """
    if not column or not date_col:
        return []
    kw_upper = date_keyword.upper().strip()
    date_sql = ""
    date_params: list = []

    if kw_upper.startswith("EXPLICIT_M"):
        # Legacy: EXPLICIT_M{month}_{year}
        try:
            _, rest = kw_upper.split("_M", 1)
            month_str, year_str = rest.split("_", 1)
            month, year = int(month_str), int(year_str)
            dc = f"[{date_col}]" if (" " in date_col or not date_col.isidentifier()) else date_col
            date_sql = f"MONTH({dc}) = {month} AND YEAR({dc}) = {year}"
        except (ValueError, IndexError):
            return []

    elif kw_upper.startswith("EXPLICIT_RANGE_"):
        # Parameterized range: EXPLICIT_RANGE_{start_iso}_{end_iso}
        try:
            parts = kw_upper[len("EXPLICIT_RANGE_"):].split("_")
            # Format: YYYY-MM-DD_YYYY-MM-DD  (each date is 10 chars)
            raw = date_keyword[len("EXPLICIT_RANGE_"):]  # preserve case for date parsing
            start_str, end_str = raw.split("_", 1)
            from pipeline.date_utils import build_date_sql_param
            from datetime import datetime as _dt
            start = _dt.fromisoformat(start_str)
            end = _dt.fromisoformat(end_str)
            date_sql, date_params = build_date_sql_param(date_col, start, end)
        except Exception:
            return []

    else:
        date_sql = _build_date_where(date_col).get(kw_upper, "")
        if not date_sql and kw_upper == "EXPLICIT" and source_query:
            # Last resort: use DateRangeResolver on the original query
            try:
                from pipeline.date_utils import DateRangeResolver, build_date_sql_param
                from config import FISCAL_YEAR_START_MONTH
                resolver = DateRangeResolver(fiscal_year_start_month=FISCAL_YEAR_START_MONTH)
                result = resolver.resolve(source_query)
                if result:
                    date_sql, date_params = build_date_sql_param(date_col, *result)
            except Exception:
                pass

    if not date_sql:
        return []
    tokens = [t for t in name_ref.upper().split() if len(t) >= 2]
    if not tokens:
        return []
    like_pattern = f"%{tokens[0]}%"
    if net_total_col:
        nc = f"[{net_total_col}]" if (" " in net_total_col or not net_total_col.isidentifier()) else net_total_col
        sql = (
            f"SELECT [{column}] FROM [{view}] WITH (NOLOCK) "
            f"WHERE [{column}] IS NOT NULL AND [{column}] != '' "
            f"AND {date_sql} "
            f"AND UPPER([{column}]) LIKE ? "
            f"GROUP BY [{column}] "
            f"HAVING SUM({nc}) > 0"
        )
    else:
        sql = (
            f"SELECT DISTINCT [{column}] FROM [{view}] WITH (NOLOCK) "
            f"WHERE [{column}] IS NOT NULL AND [{column}] != '' "
            f"AND {date_sql} "
            f"AND UPPER([{column}]) LIKE ?"
        )
    try:
        # date_params comes first so the SQL ? placeholders appear in order:
        # date param(s) → LIKE pattern
        result = execute_sql(sql, date_params + [like_pattern])
        date_vals = [str(r[column]) for r in result.get("rows", []) if r.get(column)]
        if not date_vals:
            return []
        # The SQL LIKE filter already guarantees every value contains the term.
        # Use fuzzy matching only for ranking (best matches first), not filtering —
        # pass threshold=0.0 so no valid SQL result is dropped by the scorer.
        if len(name_ref.strip()) < 4:
            return date_vals[:max_results]
        ranked = _fuzzy_match_multiple(name_ref, date_vals, threshold=0.0, max_results=max_results)
        # _fuzzy_match_multiple may skip values whose score is exactly 0; fill any
        # gaps from the original SQL list so nothing is lost.
        ranked_set = set(r.lower() for r in ranked)
        for v in date_vals:
            if v.lower() not in ranked_set and len(ranked) < max_results:
                ranked.append(v)
                ranked_set.add(v.lower())
        return ranked
    except Exception as e:
        log.warning("Date-filtered %s query failed: %s", column, e)
        return []


def _load_distinct_values(column: str, view: str = "V_InvoiceDetail") -> List[str]:
    """Load distinct non-null values for a column from the DB."""
    try:
        
        sql = f"SELECT DISTINCT [{column}] FROM [{view}] WHERE [{column}] IS NOT NULL AND [{column}] != ''"
        result = execute_sql(sql, [])
        values = [str(row[column]) for row in result.get("rows", []) if row.get(column)]
        log.info("Loaded %d distinct %s values from %s", len(values), column, view)
        return values
    except Exception as e:
        log.warning("Failed to load distinct %s values: %s", column, e)
        return []


class EntityExtractor:
    """Resolve raw entity name references against actual DB values via fuzzy matching."""

    def __init__(self, all_metadata=None, view_router=None, schema_registry=None):
        # DB-backed known values (lazy-loaded on first use)
        self._known_customers: Optional[List[str]] = None
        self._known_products: Optional[List[str]] = None
        self._known_salesman: Optional[List[str]] = None
        self._known_locations: Optional[List[str]] = None
        self._product_name_to_code: Dict[str, str] = {}  # ProductName → ProductCode
        self._customer_name_to_codes: Dict[str, List[str]] = {}  # CustomerName → [CustomerCode, …]
        self._db_load_attempted = False
        self._schema_registry = schema_registry

        # Entity / filter / date column names — read from schema_registry
        # (metadata.json column_roles). schema_registry is REQUIRED; no hardcoded
        # fallbacks. Misconfiguration in metadata.json should fail loud.
        if not schema_registry:
            raise ValueError(
                "EntityExtractor requires schema_registry — no hardcoded column fallbacks"
            )
        # Merge entity_columns from ALL tables so customer/product/salesman/location
        # are found regardless of which table appears first in column_roles.
        # But PRIORITIZE V_InvoiceHeader and V_InvoiceDetail mappings (most important tables)
        _entity_cols: dict = {}
        # First pass: collect all mappings
        for _tname in schema_registry.column_roles:
            _entity_cols.update(schema_registry.get_entity_columns(_tname))
        # Second pass: ensure V_InvoiceHeader and V_InvoiceDetail mappings override
        if "V_InvoiceHeader" in schema_registry.column_roles:
            _entity_cols.update(schema_registry.get_entity_columns("V_InvoiceHeader"))
        if "V_InvoiceDetail" in schema_registry.column_roles:
            _entity_cols.update(schema_registry.get_entity_columns("V_InvoiceDetail"))
        self._entity_col_map = _entity_cols
        # Fallback to standard column names if not set
        self._customer_col = self._entity_col_map.get("customer", "Customer Name")
        self._product_col = self._entity_col_map.get("product", "Product Name")
        self._salesman_col = self._entity_col_map.get("salesman", "Salesman")
        self._location_col = self._entity_col_map.get("location", "Location Name")
        # Filter columns (used in lookup SQL queries below)
        # Merge filter_columns from ALL tables so keys like product_code are
        # found even when they live in a different table than the first one.
        _filter_cols: dict = {}
        for _tname in schema_registry.column_roles:
            _filter_cols.update(schema_registry.get_filter_columns(_tname))
        self._customer_code_col = _filter_cols.get("customer_code")
        self._product_code_col = _filter_cols.get("product_code")
        # Date column for date-filtered queries. Prefer invoice views first so
        # date-driven follow-ups don't inherit an unrelated first-table default.
        self._date_col = (
            schema_registry.get_date_column("V_InvoiceHeader")
            or schema_registry.get_date_column("V_InvoiceDetail")
            or schema_registry.get_date_column()
        )

    def _view_for_column(self, column: str, fallback: str) -> str:
        """Pick a view that actually contains `column`. Prefers Header/Detail
        invoice views; falls back to the first table that has the column,
        and finally to `fallback` if the registry has no record of it."""
        if not column:
            return fallback
        idx = getattr(self._schema_registry, "column_index", {}) or {}
        candidates = [c.table for c in idx.get(column.lower(), []) if c.table]
        if not candidates:
            return fallback
        for preferred in ("V_InvoiceHeader", "V_InvoiceDetail"):
            if preferred in candidates:
                return preferred
        return candidates[0]

    def _ensure_db_values_loaded(self):
        if self._db_load_attempted:
            return
        self._db_load_attempted = True
        log.info("[EntityExtractor] Loading DB values: customer_col=%s, product_col=%s, salesman_col=%s, location_col=%s",
                 self._customer_col, self._product_col, self._salesman_col, self._location_col)
        try:
            if self._customer_col:
                # Customer should come from V_InvoiceHeader (Customer Name column)
                customer_view = "V_InvoiceHeader"
                self._known_customers = _load_distinct_values(self._customer_col, customer_view)
                log.info("[EntityExtractor] Loaded %d customers from %s", len(self._known_customers or []), customer_view)
            if self._product_col:
                # Product should come from V_InvoiceDetail (Product Name column)
                product_view = "V_InvoiceDetail"
                self._known_products = _load_distinct_values(self._product_col, product_view)
                log.info("[EntityExtractor] Loaded %d products from %s", len(self._known_products or []), product_view)
            if self._salesman_col:
                # Salesman should come from V_InvoiceHeader (Salesman column)
                salesman_view = "V_InvoiceHeader"
                self._known_salesman = _load_distinct_values(self._salesman_col, salesman_view)
                log.info("[EntityExtractor] Loaded %d salesmen from %s", len(self._known_salesman or []), salesman_view)
            if self._location_col:
                # Location should come from V_InvoiceDetail (Location Name column)
                location_view = "V_InvoiceDetail"
                self._known_locations = _load_distinct_values(self._location_col, location_view)
                log.info("[EntityExtractor] Loaded %d locations from %s", len(self._known_locations or []), location_view)
            # Load ProductName → ProductCode mapping for stable lookups
            _pname = self._product_col
            _pcode = self._product_code_col
            if _pname and _pcode:
                try:
                    _pc_sql = (
                        f"SELECT DISTINCT [{_pname}], [{_pcode}] FROM [V_InvoiceDetail] "
                        f"WHERE [{_pname}] IS NOT NULL AND [{_pcode}] IS NOT NULL"
                    )
                    _pc_result = execute_sql(_pc_sql, [])
                    self._product_name_to_code = {
                        str(r[_pname]): str(r[_pcode])
                        for r in _pc_result.get("rows", [])
                        if r.get(_pname) and r.get(_pcode)
                    }
                    log.info("Loaded %d %s→%s mappings", len(self._product_name_to_code), _pname, _pcode)
                except Exception as _e:
                    log.warning("Failed to load %s→%s mapping: %s", _pname, _pcode, _e)
            # Load CustomerName → [CustomerCode, …] mapping so same-named customers
            # can be disambiguated by code.
            _cname = self._customer_col
            _ccode = self._customer_code_col
            if _cname and _ccode:
                try:
                    _cc_sql = (
                        f"SELECT DISTINCT [{_cname}], [{_ccode}] FROM [V_InvoiceHeader] "
                        f"WHERE [{_cname}] IS NOT NULL AND [{_ccode}] IS NOT NULL"
                    )
                    _cc_result = execute_sql(_cc_sql, [])
                    _name_to_codes: Dict[str, List[str]] = {}
                    for r in _cc_result.get("rows", []):
                        _n = r.get(_cname)
                        _c = r.get(_ccode)
                        if _n and _c:
                            _name_to_codes.setdefault(str(_n), []).append(str(_c))
                    self._customer_name_to_codes = _name_to_codes
                    log.info("Loaded %d %s→%s mappings", len(self._customer_name_to_codes), _cname, _ccode)
                except Exception as _e:
                    log.warning("Failed to load %s→%s mapping: %s", _cname, _ccode, _e)
        except Exception as e:
            log.warning("DB value loading failed: %s", e)
            self._known_customers = []
            self._known_products  = []
            self._known_salesman  = []
            self._known_locations = []

    def resolve_customer(self, name_ref: str) -> Optional[str]:
        self._ensure_db_values_loaded()
        return _fuzzy_match(name_ref, self._known_customers or [], threshold=0.62)

    def resolve_product(self, name_ref: str) -> Optional[str]:
        self._ensure_db_values_loaded()
        return _fuzzy_match(name_ref, self._known_products or [], threshold=0.5)

    def resolve_salesman(self, name_ref: str) -> Optional[str]:
        self._ensure_db_values_loaded()
        return _fuzzy_match(name_ref, self._known_salesman or [], threshold=0.5)

    def resolve_city(self, name_ref: str) -> Optional[str]:
        return None

    def resolve_location(self, name_ref: str) -> Optional[str]:
        self._ensure_db_values_loaded()
        return _fuzzy_match(name_ref, self._known_locations or [], threshold=0.5)

    def get_product_code(self, product_name: str) -> Optional[str]:
        """Look up ProductCode for a given ProductName. Returns None if not found."""
        self._ensure_db_values_loaded()
        return self._product_name_to_code.get(product_name)

    def is_product_code(self, token: str) -> bool:
        """Return True if token exactly matches a known ProductCode (case-insensitive)."""
        self._ensure_db_values_loaded()
        if not token:
            return False
        if not hasattr(self, '_known_product_codes_upper'):
            self._known_product_codes_upper = {
                c.upper() for c in self._product_name_to_code.values() if c
            }
        return token.upper() in self._known_product_codes_upper

    def find_product_exact(self, user_input: str):
        """
        Exact lookup for a product by code or name (case-insensitive).
        Returns:
          ('code', original_code)              — input matched a ProductCode
          ('name', exact_name, code_or_None)   — input matched a ProductName
          None                                 — no match found
        """
        self._ensure_db_values_loaded()
        if not user_input:
            return None
        upper = user_input.strip().upper()
        # Lazy-build upper→original maps
        if not hasattr(self, '_product_codes_map_upper'):
            self._product_codes_map_upper = {
                c.upper(): c for c in self._product_name_to_code.values() if c
            }
        if not hasattr(self, '_product_names_map_upper'):
            self._product_names_map_upper = {
                n.upper(): (n, c) for n, c in self._product_name_to_code.items()
            }
        if upper in self._product_codes_map_upper:
            return ('code', self._product_codes_map_upper[upper])
        if upper in self._product_names_map_upper:
            exact_name, code = self._product_names_map_upper[upper]
            return ('name', exact_name, code)
        return None

    # ── Multi-match resolvers ───────────────────────────────────────────────

    def resolve_customer_multiple(self, name_ref: str, max_results: int = 5) -> List[str]:
        self._ensure_db_values_loaded()
        customers = self._known_customers or []
        if len(name_ref.strip()) < 4:
            term = name_ref.upper().strip().replace(" ", "")
            return [c for c in customers if term in c.upper().replace(" ", "")][:max_results]
        return _fuzzy_match_multiple(name_ref, customers, threshold=0.62, max_results=max_results)

    def get_customer_codes(self, customer_name: str) -> List[str]:
        """Return all CustomerCodes associated with a given CustomerName.
        Multiple codes mean the DB has distinct customers sharing the same name."""
        self._ensure_db_values_loaded()
        return list(self._customer_name_to_codes.get(customer_name, []))

    def expand_customers_with_codes(self, names: List[str]) -> List[Dict[str, str]]:
        """Expand a list of customer names into (name, code) entries so that
        same-named customers with different codes each get their own option.
        Returns [{"name": ..., "code": ...}, ...]; preserves input order."""
        self._ensure_db_values_loaded()
        out: List[Dict[str, str]] = []
        for n in names:
            codes = self._customer_name_to_codes.get(n) or []
            if codes:
                for c in codes:
                    out.append({"name": n, "code": c})
            else:
                out.append({"name": n, "code": ""})
        return out

    def resolve_product_multiple(self, name_ref: str, max_results: int = 5) -> List[str]:
        self._ensure_db_values_loaded()
        products = self._known_products or []
        if len(name_ref.strip()) < 4:
            term = name_ref.upper().strip().replace(" ", "")
            return [p for p in products if term in p.upper().replace(" ", "")][:max_results]
        return _fuzzy_match_multiple(name_ref, products, threshold=0.62, max_results=max_results)

    def resolve_salesman_multiple(self, name_ref: str, max_results: int = 5) -> List[str]:
        self._ensure_db_values_loaded()
        salesmen = self._known_salesman or []
        if len(name_ref.strip()) < 4:
            term = name_ref.upper().strip().replace(" ", "")
            return [s for s in salesmen if term in s.upper().replace(" ", "")][:max_results]
        return _fuzzy_match_multiple(name_ref, salesmen, threshold=0.5, max_results=max_results)

    def resolve_location_multiple(self, name_ref: str, max_results: int = 5) -> List[str]:
        self._ensure_db_values_loaded()
        locs = self._known_locations or []
        if len(name_ref.strip()) < 4:
            term = name_ref.upper().strip().replace(" ", "")
            return [l for l in locs if term in l.upper().replace(" ", "")][:max_results]
        return _fuzzy_match_multiple(name_ref, locs, threshold=0.62, max_results=max_results)

    def resolve_city_multiple(self, name_ref: str) -> List[str]:
        return self.resolve_location_multiple(name_ref)

    def resolve_any(self, name_ref: str) -> Dict[str, List[str]]:
        """Search columns sequentially: Customer → Salesman → Product → City.
        Stops at the FIRST column that returns ≥1 result and returns only that column.
        If zero matches in ALL columns, returns {}.
        """
        self._ensure_db_values_loaded()
        order = [
            ("customer", self._known_customers or [], 0.62),
            ("product",  self._known_products or [],  0.5),
            ("salesman", self._known_salesman or [], 0.5),
        ]
        for col_name, known_vals, thresh in order:
            matches = _fuzzy_match_multiple(name_ref, known_vals, threshold=thresh)
            if matches:
                return {col_name: matches}
        return {}

    # ── Date-filtered resolvers ─────────────────────────────────────────────

    def query_products_with_date(self, name_ref: str, date_keyword: str, max_results: int = 6,
                                  source_query: str = "") -> List[str]:
        """Return products matching name_ref that have actual sales (net total > 0) within date_keyword period."""
        self._ensure_db_values_loaded()
        # Skip if no product column defined
        if not self._product_col:
            return []
        # Use V_InvoiceDetail for products - has proper date and net total columns
        view = "V_InvoiceDetail"
        net_total_col = ""
        view_date_col = ""
        try:
            _metrics = self._schema_registry.get_metric_columns(view)
            net_total_col = _metrics.get("invoice_line_net_total", "") or _metrics.get("net_total", "")
        except Exception:
            pass
        try:
            view_date_col = self._schema_registry.get_date_column(view) or self._date_col
        except Exception:
            view_date_col = self._date_col
        if not net_total_col or not view_date_col:
            log.warning("[EntityExtractor] query_products_with_date: missing net_total_col=%s or date_col=%s", net_total_col, view_date_col)
            return []
        return _query_distinct_with_date(
            self._product_col, name_ref, date_keyword, max_results,
            view=view, date_col=view_date_col, net_total_col=net_total_col,
            source_query=source_query,
        )

    def query_customers_with_date(self, name_ref: str, date_keyword: str, max_results: int = 20,
                                   source_query: str = "") -> List[str]:
        """Return customers matching name_ref that have actual sales (net total > 0) within date_keyword period."""
        self._ensure_db_values_loaded()
        # Skip if no customer column defined
        if not self._customer_col:
            return []
        # Use V_InvoiceHeader for customers - has proper date and net total columns
        view = "V_InvoiceHeader"
        net_total_col = ""
        view_date_col = ""
        try:
            _metrics = self._schema_registry.get_metric_columns(view)
            net_total_col = _metrics.get("net_total", "")
        except Exception:
            pass
        try:
            view_date_col = self._schema_registry.get_date_column(view) or self._date_col
        except Exception:
            view_date_col = self._date_col
        if not net_total_col or not view_date_col:
            log.warning("[EntityExtractor] query_customers_with_date: missing net_total_col=%s or date_col=%s", net_total_col, view_date_col)
            return []
        # Skip if customer column doesn't exist in this view
        idx = getattr(self._schema_registry, "column_index", {}) or {}
        if self._customer_col.lower() not in idx:
            log.warning("[EntityExtractor] query_customers_with_date: column '%s' not in view '%s'", self._customer_col, view)
            return []
        return _query_distinct_with_date(
            self._customer_col, name_ref, date_keyword, max_results,
            view=view, date_col=view_date_col, net_total_col=net_total_col,
            source_query=source_query,
        )

    def query_entity_in_view(
        self,
        entity_col: str,
        name_ref: str,
        date_keyword: str,
        view: str,
        max_results: int = 5,
    ) -> List[str]:
        """Check if an entity (customer/salesman) exists in a specific view within a date period.

        Unlike query_customers_with_date, this does NOT filter by net_total > 0 —
        it only checks existence.  Useful for balance/ledger/return queries where
        the entity may have activity in non-invoice tables (e.g.
        V_CustomerJournalTransactions).

        The date column is resolved dynamically from the SchemaRegistry for the
        given view, so no hardcoded table names or columns are required.
        """
        if not entity_col or not view:
            return []
        date_col = ""
        try:
            date_col = self._schema_registry.get_date_column(view) or self._date_col
        except Exception:
            date_col = self._date_col
        if not date_col:
            return []
        return _query_distinct_with_date(
            entity_col, name_ref, date_keyword, max_results,
            view=view, date_col=date_col, net_total_col=None,
        )

    def query_salesman_with_date(self, name_ref: str, date_keyword: str, max_results: int = 20,
                                   source_query: str = "") -> List[str]:
        """Return salesmen matching name_ref that have actual sales (net total > 0) within date_keyword period."""
        self._ensure_db_values_loaded()
        # Skip if no salesman column defined
        if not self._salesman_col:
            return []
        # Use V_InvoiceHeader for salesmen - has proper date and net total columns
        view = "V_InvoiceHeader"
        net_total_col = ""
        view_date_col = ""
        try:
            _metrics = self._schema_registry.get_metric_columns(view)
            net_total_col = _metrics.get("net_total", "")
        except Exception:
            pass
        try:
            view_date_col = self._schema_registry.get_date_column(view) or self._date_col
        except Exception:
            view_date_col = self._date_col
        if not net_total_col or not view_date_col:
            log.warning("[EntityExtractor] query_salesman_with_date: missing net_total_col=%s or date_col=%s", net_total_col, view_date_col)
            return []
        # Skip if salesman column doesn't exist in this view
        idx = getattr(self._schema_registry, "column_index", {}) or {}
        if self._salesman_col.lower() not in idx:
            log.warning("[EntityExtractor] query_salesman_with_date: column '%s' not in view '%s'", self._salesman_col, view)
            return []
        return _query_distinct_with_date(
            self._salesman_col, name_ref, date_keyword, max_results,
            view=view, date_col=view_date_col, net_total_col=net_total_col,
            source_query=source_query,
        )

