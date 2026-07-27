"""
SQL Author Agent node.

Replaces the agentic LLM tool-calling loop with a deterministic sequential
pipeline. The ONLY LLM call in this node is the one inside NL2SQLGenerator.generate()
(already tracked as nl2sql_generator). Everything else is deterministic.

Pipeline (per step):
  1. generate_sql        — NL2SQLGenerator.generate()       (1 LLM call)
  2. validate_sql        — sql_validator.validate_sql()     (deterministic)
  3. auto_fix_sql        — sql_auto_fixer.auto_fix_sql()    (deterministic, on errors)
  4. apply_business_rules — nl2sql_business_rules            (deterministic, AST)
  4b. fix_antipatterns    — sql_antipattern_fixer            (deterministic, AST)
  5. execute_sql         — executor.execute_sql()            (deterministic)
  6. auto_fix + correct  — on execution error               (1 LLM call max, optional)

Multi-step plans: when the Planner returns more than one SQL step, the same
per-step pipeline runs for each step's self-contained query, and the per-step
result sets are combined by `agents.result_merger.merge_step_results` using
the planner's `merge_strategy` (defaults to union).

LLM calls this node: 0 in the node itself (1 inside nl2sql_generator = happy
path per step). Max 1 extra LLM call per step if SQL execution fails and
requires LLM correction.
"""

from __future__ import annotations

import json
from datetime import date, datetime
from typing import TYPE_CHECKING, Dict, List, Any, Optional

import re

import config
from utils.logger import log, log_json
from utils.prompt_contracts import (
    UNTRUSTED_DATA_RULES,
    create_structured_chat_completion,
)
from utils.token_tracker import track_token_usage
from agents.state import AgentState
from pipeline.sql_date_introspection import (
    date_columns_in_sql as _date_columns_in_sql,
    normalize_sql_name as _normalize_sql_name,
    sql_has_period_filter as _metadata_sql_has_period_filter,
)


# ── LIKE retry helpers (mirrors pipeline/nl2sql_pipeline.py) ─────────────────

def _entity_col_variants(entity_extractor) -> List[str]:
    """Return all entity-column name variants (bracketed + bare) to scan in SQL.

    Pulls live column names from the entity_extractor so [Salesman],
    [Location Name], etc. all trigger the LIKE retry — not just the
    previously hard-coded [Customer Name]/[Product Name]/Salesman trio.
    """
    cols: List[str] = []
    if entity_extractor is None:
        return ["[Customer Name]", "[Product Name]", "[Salesman]", "Salesman", "[Location Name]"]
    seen = set()
    for attr in ("_customer_col", "_product_col", "_salesman_col", "_location_col"):
        name = getattr(entity_extractor, attr, None)
        if not name:
            continue
        bracketed = f"[{name}]"
        if bracketed not in seen:
            cols.append(bracketed)
            seen.add(bracketed)
        if " " not in name and name not in seen:
            cols.append(name)
            seen.add(name)
    return cols


def _canonical_entities_from_resolved(
    resolved_entities: Optional[Dict[str, Any]],
    entity_extractor,
) -> Dict[str, str]:
    """Map resolved DB column names to query-frame entity slots."""
    if not isinstance(resolved_entities, dict):
        return {}

    col_to_slot: Dict[str, str] = {}
    if entity_extractor is not None:
        for attr, slot in (
            ("_customer_col", "customer"),
            ("_product_col", "product"),
            ("_salesman_col", "salesman"),
            ("_location_col", "location"),
        ):
            col = getattr(entity_extractor, attr, None)
            if isinstance(col, str) and col.strip():
                col_to_slot[col.strip().lower()] = slot

    col_to_slot.update({
        "customer name": "customer",
        "customer": "customer",
        "product name": "product",
        "product": "product",
        "salesman": "salesman",
        "salesman name": "salesman",
        "location": "location",
        "location name": "location",
        "city": "location",
    })

    canonical: Dict[str, str] = {}
    for key, value in resolved_entities.items():
        if not isinstance(key, str) or key.startswith("_"):
            continue
        slot = col_to_slot.get(key.strip().lower())
        if not slot:
            continue
        if isinstance(value, str) and value.strip():
            canonical[slot] = value.strip()
        elif isinstance(value, list):
            first = next((v.strip() for v in value if isinstance(v, str) and v.strip()), "")
            if first:
                canonical[slot] = first

    brand_filters = resolved_entities.get("_brand_filters")
    if isinstance(brand_filters, dict):
        for key, value in brand_filters.items():
            slot = col_to_slot.get(str(key or "").strip().lower())
            if not slot:
                continue
            if isinstance(value, str) and value.strip():
                canonical[slot] = value.strip()
            elif isinstance(value, list):
                first = next((v.strip() for v in value if isinstance(v, str) and v.strip()), "")
                if first:
                    canonical[slot] = first

    return canonical


def _frame_with_resolved_entities(
    query_frame: Optional[Dict[str, Any]],
    resolved_entities: Optional[Dict[str, Any]],
    entity_extractor,
    *,
    topic_shifted: bool = False,
) -> Dict[str, Any]:
    frame = dict(query_frame or {})
    canonical = _canonical_entities_from_resolved(resolved_entities, entity_extractor)
    if not canonical:
        return frame

    existing = frame.get("entities") if isinstance(frame.get("entities"), dict) else {}
    merged = dict(existing or {})
    if topic_shifted:
        # A fresh entity in a topic-shift turn should not carry the previous subject forward.
        merged = {}
    merged.update(canonical)
    frame["entities"] = merged
    return frame


def _has_string_entity_filter(sql: str, entity_cols: List[str]) -> bool:
    return any(col in sql for col in entity_cols)


def _convert_exact_to_like(sql: str, entity_cols: List[str]) -> str:
    """Convert = 'value' to LIKE '%value%' for entity columns."""
    new_sql = sql
    for col in entity_cols:
        pattern = f"{col} = "
        if pattern in new_sql:
            match = re.search(rf"{re.escape(pattern)}'([^']+)'", new_sql)
            if match:
                old = f"{pattern}'{match.group(1)}'"
                new = f"{col} LIKE '%{match.group(1)}%'"
                new_sql = new_sql.replace(old, new)
    return new_sql


def _extract_like_entity_filters(sql: str, entity_cols: List[str]) -> Dict[str, str]:
    """Extract effective LIKE filters from the SQL using live entity columns."""
    filters: Dict[str, str] = {}
    for col in entity_cols:
        col_pattern = re.escape(col)
        match = re.search(rf"{col_pattern}\s+LIKE\s+'%([^']+)%'", sql or "", re.IGNORECASE)
        if not match:
            continue
        col_name = col.strip().strip("[]")
        filters[col_name] = match.group(1)
    return filters


def _convert_like_to_word_tokens(sql: str, entity_cols: List[str]) -> str:
    """Split LIKE phrase into 6-char prefix stems ANDed together.

    Handles DB-side typos where full-phrase LIKE fails but each word's
    leading stem still matches. e.g. 'Inspired Interiors' →
    LIKE '%Inspir%' AND LIKE '%Interi%' — matches 'INSPIRED INTERIRORS'.
    Only triggers when phrase has at least two words longer than 3 chars.
    """
    new_sql = sql
    for col in entity_cols:
        col_esc = re.escape(col)
        m = re.search(rf"{col_esc} LIKE '%([^']+)%'", new_sql)
        if m:
            phrase = m.group(1)
            words = [w for w in phrase.split() if len(w) > 3]
            if len(words) >= 2:
                stems = [w[:6] if len(w) > 6 else w for w in words]
                conditions = " AND ".join(f"{col} LIKE '%{s}%'" for s in stems)
                old_like = f"{col} LIKE '%{phrase}%'"
                new_sql = new_sql.replace(old_like, f"({conditions})")
    return new_sql


def _is_null_aggregate(rows: list) -> bool:
    """Return True when SQL returned exactly 1 row and every column is NULL.

    Aggregate functions (SUM, COUNT, AVG …) return a single row with NULL
    when no rows match the WHERE clause.  This looks like data-present to
    len(exec_rows) but is semantically identical to 0 rows — we want to
    trigger the LIKE retry in this case too.
    """
    if len(rows) != 1:
        return False
    row = rows[0]
    if not row:
        return True
    return all(v is None for v in row.values())


def _sql_has_period_filter(sql: str, schema_registry=None) -> bool:
    """True iff the generated SQL contains a comparison on the date column.

    Inspects the emitted SQL string for a date column reference paired with
    a range operator inside a WHERE — this is structural checking of the
    SQL we produced, not pattern-matching the user's question.
    """
    return _metadata_sql_has_period_filter(sql, schema_registry)


def _date_filter_matches_keyword(sql: str, date_keyword: str, schema_registry=None) -> bool:
    """Check whether the SQL's date filter matches the expected month from date_keyword.

    Only validates EXPLICIT_M{month}_{year} keywords. Returns True for other keyword
    formats (can't validate) or when no DATEFROMPARTS literal is found.
    """
    import re
    m = re.match(r'^EXPLICIT_M(\d+)_(\d{4})$', date_keyword)
    if not m:
        return True
    expected_month = int(m.group(1))
    expected_year = int(m.group(2))
    next_month = expected_month + 1
    next_year = expected_year
    if next_month == 13:
        next_month = 1
        next_year += 1

    if not _date_columns_in_sql(sql, schema_registry):
        return True

    dfp_matches = re.findall(r'DATEFROMPARTS\s*\(\s*(\d{4})\s*,\s*(\d{1,2})\s*,', sql.upper())
    if not dfp_matches:
        return True

    actual = {(int(year), int(month)) for year, month in dfp_matches}
    expected_start = (expected_year, expected_month)
    expected_end = (next_year, next_month)
    if expected_start not in actual:
        return False
    if len(actual) >= 2 and expected_end not in actual:
        return False
    return True


def _strip_date_filter(sql: str, schema_registry=None) -> str:
    """Remove date-column conditions from the WHERE clause using sqlglot AST.

    Walks the WHERE expression tree, collects top-level AND conjuncts,
    removes any that reference a date column, and rebuilds the tree.
    All downstream stages (validation, business rules, execution) still
    run on the stripped SQL, so this is the safety net only.
    """
    import sqlglot
    import sqlglot.expressions as exp

    date_names = _date_columns_in_sql(sql, schema_registry)
    if not date_names:
        return sql

    try:
        tree = sqlglot.parse_one(sql, dialect="tsql")
    except Exception:
        return sql

    where = tree.find(exp.Where)
    if where is None:
        return sql

    def _collect_conjuncts(node: exp.Expression) -> list[exp.Expression]:
        if isinstance(node, exp.And):
            return _collect_conjuncts(node.left) + _collect_conjuncts(node.right)
        return [node]

    def _references_date_col(node: exp.Expression) -> bool:
        for col in node.find_all(exp.Column):
            col_lower = col.name.lower()
            for dc in date_names:
                if dc and dc.lower() == col_lower:
                    return True
        return False

    condition = where.this
    conjuncts = _collect_conjuncts(condition)
    remaining = [c for c in conjuncts if not _references_date_col(c)]

    if not remaining:
        tree.set("where", None)
    elif len(remaining) == 1:
        where.set("this", remaining[0])
    else:
        result = remaining[0]
        for c in remaining[1:]:
            result = exp.And(this=result, expression=c)
        where.set("this", result)

    try:
        return tree.sql(dialect="tsql")
    except Exception:
        return sql


def _qident(name: str) -> str:
    """Bracket a SQL identifier."""
    if not name:
        return name
    clean = str(name).strip().strip("[]")
    return f"[{clean}]"


def _column_dtype(schema_registry, table_name: str, column_name: str) -> str:
    try:
        table = schema_registry.get_table(table_name)
        for col in getattr(table, "columns", []) or []:
            if getattr(col, "name", "").strip().lower() == column_name.strip().lower():
                return getattr(col, "dtype", "") or ""
    except Exception:
        pass
    return ""


def _decimal_expr(table_name: str, column_name: str, schema_registry) -> str:
    """Return a numeric-safe expression for metadata-declared amount columns."""
    col = _qident(column_name)
    dtype = _column_dtype(schema_registry, table_name, column_name).lower()
    if any(kind in dtype for kind in ("char", "text", "string")):
        return f"CONVERT(DECIMAL(18,2), NULLIF({col}, ''))"
    return f"CONVERT(DECIMAL(18,2), {col})"


def _resolve_keyword_range(keyword: str) -> Optional[tuple[date, date]]:
    """Resolve a frame period keyword to a half-open date range."""
    if not keyword:
        return None
    kw = str(keyword).strip().upper()
    month_match = re.match(r"^EXPLICIT_M(\d+)_(\d{4})$", kw)
    if month_match:
        month = int(month_match.group(1))
        year = int(month_match.group(2))
        start = date(year, month, 1)
        end = date(year + (1 if month == 12 else 0), 1 if month == 12 else month + 1, 1)
        return start, end
    range_match = re.match(r"^EXPLICIT_RANGE_(\d{4}-\d{2}-\d{2})_(\d{4}-\d{2}-\d{2})$", kw)
    if range_match:
        return date.fromisoformat(range_match.group(1)), date.fromisoformat(range_match.group(2))
    try:
        from pipeline.date_utils import DateRangeResolver

        resolver = DateRangeResolver(
            fiscal_year_start_month=getattr(config, "FISCAL_YEAR_START_MONTH", 4)
        )
        resolved = resolver.resolve(kw.replace("_", " ").lower())
        if not resolved:
            return None
        start_dt, end_dt = resolved
        return start_dt.date(), end_dt.date()
    except Exception:
        return None


def _table_has_column(schema_registry, table_name: str, column_name: str) -> bool:
    try:
        return bool(schema_registry.column_exists(column_name, table_name))
    except Exception:
        pass
    try:
        table = schema_registry.get_table(table_name)
        return any(
            getattr(col, "name", "").strip().lower() == column_name.strip().lower()
            for col in getattr(table, "columns", []) or []
        )
    except Exception:
        return False


def _metric_role_candidates(metric: str, metric_family: str) -> List[str]:
    metric_norm = (metric or "").strip().lower()
    family_norm = (metric_family or "").strip().lower()
    if metric_norm in {"sales", "sale", "revenue", "amount", "total"} or family_norm == "taxable_sales":
        return ["net_total", "amount", "gross_total"]
    if metric_norm in {"pending", "outstanding", "balance", "due"}:
        return ["pending_amount", "balance", "net_balance", "amount"]
    if metric_norm in {"paid", "payment", "payments", "collected"}:
        return ["paid_amount", "amount"]
    if metric_norm:
        normalized = re.sub(r"[^a-z0-9]+", "_", metric_norm).strip("_")
        return [normalized, "amount", "net_total"]
    return ["net_total", "amount"]


def _tax_amount_column(table_name: str, schema_registry, company_country: str = "") -> Optional[str]:
    is_india = (company_country or "").strip().lower() in {"india", "bharat", "in"}
    preferred = (
        ["gst_amount", "GST Amount", "GSTAmount", "tax_amount", "Tax Amount", "vat_amount", "VAT Amount", "VATAmount"]
        if is_india or not company_country
        else ["vat_amount", "VAT Amount", "VATAmount", "tax_amount", "Tax Amount", "gst_amount", "GST Amount", "GSTAmount"]
    )
    try:
        metrics = schema_registry.get_metric_columns(table_name) or {}
    except Exception:
        metrics = {}
    for key in preferred:
        value = metrics.get(key)
        if value and _table_has_column(schema_registry, table_name, value):
            return value
    for candidate in preferred:
        if _table_has_column(schema_registry, table_name, candidate):
            return candidate
    return None


def _dimension_column_for_frame(table_name: str, dimension: str, schema_registry) -> Optional[str]:
    dim = (dimension or "").strip().lower()
    if not dim:
        return None
    wanted = "customer" if "customer" in dim or "client" in dim else None
    if wanted is None and ("product" in dim or "item" in dim):
        wanted = "product"
    if wanted is None and ("salesman" in dim or "salesperson" in dim or "salesmen" in dim):
        wanted = "salesman"
    if wanted is None and ("location" in dim or "region" in dim or "city" in dim):
        wanted = "location"
    if wanted is None:
        return None
    try:
        roles = schema_registry.get_roles(table_name) or {}
        entity_cols = roles.get("entity_columns") or {}
        if entity_cols.get(wanted):
            return entity_cols[wanted]
        for col in roles.get("dimension_columns") or []:
            if wanted in str(col).lower():
                return str(col)
    except Exception:
        return None
    return None


def _select_comparison_table(
    query_frame: Dict[str, Any],
    schema_registry,
    selected_tables: Optional[List[str]] = None,
) -> Optional[Dict[str, str]]:
    """Find one metadata-backed table that can answer a grouped period comparison."""
    dimension = str(query_frame.get("dimension") or "")
    metric_keys = _metric_role_candidates(
        str(query_frame.get("metric") or ""),
        str(query_frame.get("metric_family") or ""),
    )
    selected = {str(t).lower() for t in (selected_tables or [])}
    candidates: List[tuple[int, Dict[str, str]]] = []
    for table_name in getattr(schema_registry, "column_roles", {}) or {}:
        dim_col = _dimension_column_for_frame(table_name, dimension, schema_registry)
        date_col = schema_registry.get_date_column(table_name)
        try:
            metrics = schema_registry.get_metric_columns(table_name) or {}
        except Exception:
            metrics = {}
        metric_col = None
        for key in metric_keys:
            if metrics.get(key):
                metric_col = metrics[key]
                break
        if not (dim_col and date_col and metric_col):
            continue
        if not all(_table_has_column(schema_registry, table_name, col) for col in (dim_col, date_col, metric_col)):
            continue
        table = schema_registry.get_table(table_name)
        text = " ".join([
            table_name,
            getattr(table, "business_purpose", "") or "",
            " ".join(getattr(table, "common_queries", []) or []),
            getattr(table, "grain", "") or "",
        ]).lower()
        score = 0
        if table_name.lower() in selected:
            score += 30
        if "invoice" in table_name.lower() or "invoice" in text:
            score += 20
        if "sales" in text or "revenue" in text:
            score += 10
        if "return" in table_name.lower() or "return" in text:
            score -= 25
        try:
            score += max(0, 100 - int(getattr(table, "priority", 100))) // 5
        except Exception:
            pass
        candidates.append((score, {
            "table": table_name,
            "dimension_col": dim_col,
            "date_col": date_col,
            "metric_col": metric_col,
        }))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def _build_period_comparison_sql(
    query_frame: Dict[str, Any],
    schema_registry,
    *,
    company_country: str = "",
    selected_tables: Optional[List[str]] = None,
    effective_limit: Optional[int] = None,
) -> Optional[str]:
    """Build one SQL statement for frame-defined grouped period comparisons.

    This is intentionally frame-driven, not wording-driven: when the resolver
    has already produced period_keyword + comparison_period_keyword + metric +
    dimension, a conditional aggregate/CTE query is safer and cheaper than
    asking the LLM to invent the comparison shape.
    """
    if not query_frame or not query_frame.get("comparison_period_keyword"):
        return None
    if not query_frame.get("period_keyword") or not query_frame.get("dimension"):
        return None
    primary_range = _resolve_keyword_range(str(query_frame.get("period_keyword")))
    comparison_range = _resolve_keyword_range(str(query_frame.get("comparison_period_keyword")))
    if not primary_range or not comparison_range:
        return None
    table_info = _select_comparison_table(query_frame, schema_registry, selected_tables)
    if not table_info:
        return None

    table = table_info["table"]
    dim_col = table_info["dimension_col"]
    date_col = table_info["date_col"]
    metric_col = table_info["metric_col"]
    metric_expr = _decimal_expr(table, metric_col, schema_registry)
    if query_frame.get("tax_mode") == "excluding_gst":
        tax_col = _tax_amount_column(table, schema_registry, company_country)
        if not tax_col:
            return None
        metric_expr = (
            f"{metric_expr} - COALESCE({_decimal_expr(table, tax_col, schema_registry)}, 0)"
        )

    filters = []
    try:
        customer_type_col = (schema_registry.get_filter_columns(table) or {}).get("customer_type")
    except Exception:
        customer_type_col = None
    if customer_type_col and _table_has_column(schema_registry, table, customer_type_col):
        filters.append(f"{_qident(customer_type_col)} IN ('Customer', 'Both')")

    def period_where(start_end: tuple[date, date]) -> str:
        start, end = start_end
        parts = [
            f"{_qident(date_col)} >= '{start.isoformat()}'",
            f"{_qident(date_col)} < '{end.isoformat()}'",
        ] + filters
        return " AND ".join(parts)

    limit = query_frame.get("limit") or effective_limit
    try:
        top_clause = f"TOP {int(limit)} " if limit is not None and int(limit) > 0 else ""
    except Exception:
        top_clause = ""
    sort_dir = "ASC" if str(query_frame.get("sort") or "").lower() == "asc" else "DESC"

    dim = _qident(dim_col)
    return (
        "WITH CurrentPeriod AS (\n"
        f"    SELECT {dim} AS {dim}, SUM({metric_expr}) AS CurrentAmount\n"
        f"    FROM {table}\n"
        f"    WHERE {period_where(primary_range)}\n"
        f"    GROUP BY {dim}\n"
        "),\n"
        "ComparisonPeriod AS (\n"
        f"    SELECT {dim} AS {dim}, SUM({metric_expr}) AS ComparisonAmount\n"
        f"    FROM {table}\n"
        f"    WHERE {period_where(comparison_range)}\n"
        f"    GROUP BY {dim}\n"
        ")\n"
        f"SELECT {top_clause}c.{dim} AS {dim},\n"
        "       c.CurrentAmount AS CurrentPeriodAmount,\n"
        "       COALESCE(p.ComparisonAmount, 0) AS ComparisonPeriodAmount,\n"
        "       c.CurrentAmount - COALESCE(p.ComparisonAmount, 0) AS DifferenceAmount\n"
        "FROM CurrentPeriod c\n"
        f"LEFT JOIN ComparisonPeriod p ON p.{dim} = c.{dim}\n"
        f"ORDER BY c.CurrentAmount {sort_dir}"
    )


def _has_entity_value(parent_rows: list) -> bool:
    """True iff any parent row has a value that looks like an entity identifier
    (non-empty string, not a pure number-as-string, not an internal marker).

    Pure numeric aggregate results (e.g. {"TotalSales": Decimal("61M")}) have
    nothing to substitute into a follow-up question — calling the rewriter on
    them produces nonsense like 'who is the top customer, given that the total
    sales is $61,220...' which derails NL2SQL. This check is purely structural
    (type inspection of row values), not pattern matching on the user's query.
    """
    from decimal import Decimal
    import datetime as _dt
    for row in parent_rows:
        if not isinstance(row, dict):
            continue
        for k, v in row.items():
            if isinstance(k, str) and k.startswith("_"):
                continue
            if v is None:
                continue
            if isinstance(v, (int, float, Decimal, _dt.date, _dt.datetime)):
                continue  # numeric / temporal — never an entity identifier
            if isinstance(v, bool):
                continue
            if isinstance(v, str):
                s = v.strip()
                if not s:
                    continue
                # A bare number stringified ("123", "1.5") isn't an entity name
                try:
                    float(s.replace(",", ""))
                    continue
                except ValueError:
                    return True
            # Anything else (list, custom object) — treat as entity-like
            return True
    return False


_GST_MODIFIER_PAT = re.compile(
    r"\b(?:before|after|with|without|including|excluding|inclusive|exclusive|"
    r"ex|excl|incl)\s*[- ]?\s*(?:gst|vat|tax)\b",
    re.IGNORECASE,
)


def _business_rule_query(standalone_query: str, raw_query: str) -> str:
    """Merge raw modifiers into the query seen by deterministic SQL rules."""
    query = standalone_query or ""
    raw = raw_query or ""
    if raw and _GST_MODIFIER_PAT.search(raw) and raw.lower() not in query.lower():
        return f"{query} {raw}".strip()
    return query


def _rewrite_dependent_step(
    groq_client,
    model: str,
    parent_rows: list,
    step_query: str,
) -> str:
    """Ask the LLM to rewrite a dependent step's NL query using parent rows.

    Returns the rewritten plain-English query. On failure returns the
    original step_query unchanged.
    """
    if not parent_rows:
        return step_query
    # Aggregate-only parent (totals/sums/counts with no entity column) → nothing
    # meaningful to substitute. Skip the LLM call entirely; the step query
    # already carries the period from the planner's period-inheritance rule.
    if not _has_entity_value(parent_rows):
        log.info(
            "[SQLAuthor] dependent rewriter skipped — parent rows have no entity value"
        )
        return step_query
    sample = parent_rows[:3]
    system = (
        "Rewrite the user's follow-up question so it is fully self-contained "
        "by inserting the entity name(s) from the prior result. "
        "Rules: (1) Only substitute entity identifiers (names, codes, IDs) — "
        "NEVER substitute numeric totals or aggregate values as 'given' clauses; "
        "(2) Preserve any time period mentioned in the follow-up; "
        "(3) Keep the question short and direct — do not add explanatory clauses. "
        'Return ONLY JSON: {"query": "<self-contained plain English question>"}. '
        "No SQL, no placeholders, no markdown fences."
        + UNTRUSTED_DATA_RULES
    )
    user = (
        f"Prior result rows (first {len(sample)}): {sample}\n"
        f"Follow-up question: {step_query}\n"
        "Produce one short self-contained question that names the concrete "
        "entity from the prior result. Preserve the time period from the "
        "follow-up."
    )
    try:
        resp = create_structured_chat_completion(
            groq_client,
            {
                "model": model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "temperature": 0,
                "max_tokens": 160,
                "response_format": {"type": "json_object"},
            },
            caller="DEPENDENT STEP REWRITER",
        )
        raw = resp.choices[0].message.content or "{}"
        try:
            from utils.token_tracker import track_token_usage
            in_tok = getattr(resp.usage, "prompt_tokens", 0)
            out_tok = getattr(resp.usage, "completion_tokens", 0)
            track_token_usage(in_tok, out_tok, caller="dependent_step_rewriter")
        except Exception:
            pass
        data = json.loads(raw) if raw.strip() else {}
        new_q = (data.get("query") or "").strip()
        return new_q or step_query
    except Exception as exc:
        log.warning("[SQLAuthor] dependent-step rewriter failed: %s — using original", exc)
        return step_query


if TYPE_CHECKING:
    from agents.dependencies import AgentDependencies


def make_sql_author_node(deps: "AgentDependencies"):
    """Return a LangGraph node function for the SQL Author agent."""

    nl2sql_generator = deps.nl2sql_generator
    schema_registry = deps.schema_registry
    max_corrections = deps.max_corrections
    entity_cols_for_retry = _entity_col_variants(getattr(deps, "entity_extractor", None))
    rewriter_client = deps.groq_client
    rewriter_model = deps.llm_model_main

    def sql_author_node(state: AgentState) -> dict:
        standalone_query = state["standalone_query"]
        raw_user_query = state.get("preprocessed_query") or state.get("user_query") or standalone_query
        query_frame = state.get("query_frame") or {}
        schema_ddl = state.get("schema_ddl", "")
        resolved_entities = state.get("resolved_entities", {})
        few_shot_examples = state.get("few_shot_examples", [])
        date_keyword = state.get("date_keyword")
        if not date_keyword and query_frame.get("period_keyword"):
            date_keyword = query_frame.get("period_keyword")
            log.info("[SQLAuthor] date inherited from query_frame: %s", date_keyword)
        _period_explicitly_cleared = "period_keyword" in (
            (state.get("frame_delta") or {}).get("clear_slots") or []
        )
        session_date_keyword = None if _period_explicitly_cleared else state.get("last_date_keyword")
        session_date_from = None if _period_explicitly_cleared else state.get("last_date_from")
        session_date_to = None if _period_explicitly_cleared else state.get("last_date_to")
        if (
            not date_keyword
            and state.get("base_question")
            and session_date_keyword
            and not state.get("clear_context")
            and not _period_explicitly_cleared
        ):
            date_keyword = session_date_keyword
            log.info("[SQLAuthor] date inherited from session last_date_keyword: %s", date_keyword)
        is_followup = state.get("is_followup", False)
        base_question = state.get("base_question")
        base_sql = state.get("base_sql")
        base_structural = state.get("base_structural") or {}
        corrections_done = state.get("corrections", 0)
        replan_hint = state.get("replan_hint")
        entities_raw = resolved_entities.get("_raw") if isinstance(resolved_entities, dict) else None
        has_explicit_entities = bool(
            getattr(entities_raw, "product_names", None) or
            getattr(entities_raw, "customer_names", None) or
            getattr(entities_raw, "product_brand_refs", None) or
            getattr(entities_raw, "salesman_names", None) or
            getattr(entities_raw, "location_names", None)
        ) if entities_raw else False
        current_turn_entities = _canonical_entities_from_resolved(
            resolved_entities,
            getattr(deps, "entity_extractor", None),
        )
        current_turn_topic_shift = bool(
            state.get("topic_shifted", False)
            or (
                is_followup
                and bool(current_turn_entities)
                and not (state.get("inherited_entities") or {})
            )
        )
        if current_turn_entities:
            query_frame = _frame_with_resolved_entities(
                query_frame,
                resolved_entities,
                getattr(deps, "entity_extractor", None),
                topic_shifted=current_turn_topic_shift,
            )
            state["query_frame"] = query_frame
            log.info(
                "[SQLAuthor] query_frame entities enriched from resolver: %s topic_shift=%s",
                query_frame.get("entities"), current_turn_topic_shift,
            )

        def _period_keyword_from_text(text: str) -> Optional[str]:
            if not text:
                return None
            try:
                from pipeline.date_utils import detect_date_keyword, parse_explicit_date_keyword

                keyword = detect_date_keyword(text)
                if keyword == "EXPLICIT":
                    return parse_explicit_date_keyword(text)
                return keyword
            except Exception:
                return None

        def _query_frame_for_sql_step(step: Dict[str, Any], step_query: str) -> Dict[str, Any]:
            step_frame = dict(query_frame or {})
            if not step_frame.get("comparison_period_keyword"):
                return step_frame
            step_text = " ".join(
                str(part or "") for part in (step_query, step.get("label"), step.get("query"))
            )
            step_period = _period_keyword_from_text(step_text)
            if not step_period:
                return step_frame
            step_frame["period_keyword"] = step_period
            step_frame.pop("comparison_period_keyword", None)
            return step_frame

        def _run_step(
            step_query: str,
            pre_generated_sql: Optional[str] = None,
            step_query_frame: Optional[Dict[str, Any]] = None,
        ) -> Dict[str, Any]:
            """Run the full single-query pipeline for `step_query`.

            When ``pre_generated_sql`` is supplied (from the multi-step batched
            NL2SQL call), the initial generate() LLM call is skipped and the
            given SQL is used as the seed. All downstream stages (validate,
            business rules, date-filter safety net, execute, correction loop)
            still run normally so per-step accuracy is preserved.

            Returns the same shape the legacy single-step path returned.
            All per-step mutable state lives inside this closure so multi-step
            invocations cannot leak state between steps.
            """
            query = step_query
            effective_query_frame = step_query_frame or query_frame
            rule_query = _business_rule_query(query, raw_user_query)
            if effective_query_frame.get("tax_mode") == "excluding_gst" and "gst" not in rule_query.lower():
                rule_query = f"{rule_query} before GST"
            elif effective_query_frame.get("tax_mode") == "including_gst" and "gst" not in rule_query.lower():
                rule_query = f"{rule_query} after GST"

            # ── Shared mutable state ────────────────────────────────────────────
            current_sql: Optional[str] = pre_generated_sql
            exec_rows: List[Dict] = []
            exec_columns: List[str] = []
            exec_error: Optional[str] = None
            final_sql: Optional[str] = None
            corrections_this_node: int = 0
            sql_reasoning: Optional[str] = None

            # ── Tool implementations (same logic, called directly — no LLM routing) ──

            def _do_generate_sql(hint: str = "") -> dict:
                nonlocal current_sql, sql_reasoning

                # On a replan (hint set + previous SQL exists), use the lightweight
                # correct() path instead of a full generate() — saves ~2000 tokens.
                if hint and replan_hint:
                    prev_sql = state.get("generated_sql") or state.get("final_sql")
                    if prev_sql:
                        ddl = schema_ddl or schema_registry.format_ddl()
                        try:
                            corrected = nl2sql_generator.correct(prev_sql, [hint], query, ddl)
                            if corrected:
                                current_sql = corrected
                                log.info("[SQLAuthor] replan via correct() → %d chars", len(corrected))
                                return {"ok": True, "tables": []}
                        except Exception as exc:
                            log.warning("[SQLAuthor] correct() for replan failed: %s — falling back to generate()", exc)

                nl2sql_ctx = {"company_country": state.get("company_country", "")}
                if effective_query_frame:
                    nl2sql_ctx["query_frame"] = effective_query_frame
                if state.get("recent_turns"):
                    nl2sql_ctx["recent_turns"] = state.get("recent_turns") or []
                if state.get("last_result_shape"):
                    nl2sql_ctx["last_result_shape"] = state.get("last_result_shape")
                if state.get("last_result_top_entity"):
                    nl2sql_ctx["last_result_top_entity"] = state.get("last_result_top_entity")
                if base_question:
                    # Use the router's actual was_rewritten signal rather than always
                    # claiming the standalone is fully self-contained. When the router
                    # only swapped pronouns, the NL2SQL prompt still benefits from
                    # seeing the prior SQL; when the router produced a full rewrite,
                    # showing the old SQL biases the LLM toward copy-pasting it.
                    _was_rewritten = bool(state.get("was_rewritten", False))
                    nl2sql_ctx.update({
                        "last_question": base_question,
                        "last_sql": None if has_explicit_entities else base_sql,
                        "is_followup": is_followup,
                        "was_rewritten": _was_rewritten,
                        "base_question": base_question,
                        "base_sql": None if has_explicit_entities else base_sql,
                        "base_structural": base_structural,
                        "base_result_summary": state.get("base_result_summary"),
                    })

                    # Structured inherited filters — injected on follow-ups so the
                    # NL2SQL generator has explicit (entity, period, prior-row-set)
                    # context even when the rewriter produced a terse standalone.
                    # Skip the entity block when the current turn extracted its own
                    # entity (e.g. user switched from Madau to Prestige) — the fresh
                    # resolution wins, we just keep date + prior-rows context.
                    # Also skip when schema_entity detected a topic shift.
                    _topic_shifted_inh = bool(state.get("topic_shifted", False))
                    _inh_entity = (
                        {} if (has_explicit_entities or _topic_shifted_inh) else {
                            k: v for k, v in (resolved_entities or {}).items()
                            if k != "_raw" and isinstance(v, str) and v
                        }
                    )
                    # Only carry prior-result rows into the NL2SQL prompt when the
                    # user is explicitly referencing the prior result set with a
                    # deictic phrase ("in this", "among those", etc.).  Passing rows
                    # unconditionally teaches the NL2SQL LLM to treat prior customer/
                    # product names as a WHERE IN filter on every follow-up query,
                    # which is wrong for generic questions like "show customers with
                    # negative balance".
                    _deictic_pat = re.compile(
                        r'\b(in this|among these|among those|from those|of these|of those|in that|they|them)\b',
                        re.IGNORECASE,
                    )
                    _raw_q_inh = state.get("preprocessed_query") or query or ""
                    _frame_scope = (effective_query_frame or {}).get("result_scope")
                    _has_result_deictic = bool(_deictic_pat.search(_raw_q_inh) or _frame_scope == "prior_result")
                    _inh_prior_rows = (
                        (state.get("last_result_rows_compact") or [])
                        if (_has_result_deictic and not _topic_shifted_inh)
                        else []
                    )
                    _inh_filters = {
                        "entity": _inh_entity,
                        "date_keyword": date_keyword,
                        "last_date_keyword": session_date_keyword,
                        "last_date_from": session_date_from,
                        "last_date_to": session_date_to,
                        "date_inherited_from_session": bool(
                            state.get("date_inherited_from_session") and not _period_explicitly_cleared
                        ),
                        "prior_rows": _inh_prior_rows,
                    }
                    if any([_inh_entity, _inh_filters["date_keyword"], _inh_prior_rows,
                            _inh_filters["last_date_keyword"]]):
                        nl2sql_ctx["inherited_filters"] = _inh_filters
                        log.info(
                            "[SQLAuthor] inherited_filters → entity=%d, date=%s, prior_rows=%d",
                            len(_inh_entity), _inh_filters["date_keyword"] or _inh_filters["last_date_keyword"] or "none",
                            len(_inh_prior_rows),
                        )

                gen_entities = {k: v for k, v in resolved_entities.items() if k != "_raw"}

                # LLM-first topic-shift defense: if the Router LLM returned
                # inherited_entities={} (topic shift), drop all inherited string-
                # valued entity columns from the NL2SQL hint. The Router is now the
                # single source of truth — we no longer regex-scan the raw query here.
                # Internal markers (_brand_filters, _known_values) are always kept.
                _router_inherited = state.get("inherited_entities") or {}
                if is_followup and gen_entities and not has_explicit_entities and not _router_inherited:
                    _filtered: Dict[str, Any] = {}
                    _dropped: Dict[str, Any] = {}
                    for col, val in gen_entities.items():
                        if col.startswith("_"):
                            _filtered[col] = val
                            continue
                        if isinstance(val, str) and val.strip():
                            _dropped[col] = val
                        elif isinstance(val, list):
                            _dropped[col] = val
                        else:
                                _filtered[col] = val
                        if _dropped:
                            log.info(
                                "[SQLAuthor] Topic shift — dropping inherited gen_entities: %s",
                                _dropped,
                            )
                            gen_entities = _filtered

                if hint:
                    gen_entities["_replan_hint"] = hint

                try:
                    sql, tables_used, reasoning = nl2sql_generator.generate(
                        query=query,
                        resolved_entities=gen_entities if gen_entities else None,
                        session_context=nl2sql_ctx,
                    )
                    sql_reasoning = reasoning
                    current_sql = sql
                    table_names = [t.name if hasattr(t, "name") else str(t) for t in (tables_used or [])]
                    log.info("[SQLAuthor] generate_sql → %d chars, tables=%s", len(sql), table_names)
                    return {"ok": True, "tables": table_names}
                except Exception as exc:
                    log.warning("[SQLAuthor] generate_sql error: %s", exc)
                    return {"error": str(exc)}

            def _do_validate_sql() -> dict:
                """Returns {"valid": bool, "errors": [...]}"""
                sql = current_sql or ""
                try:
                    from pipeline.sql_validator import validate_sql
                    errors = validate_sql(sql, schema_registry)   # Fixed: pass schema_registry
                    valid = len(errors) == 0
                    if not valid:
                        log.info("[SQLAuthor] validate_sql → %d errors", len(errors))
                    return {"valid": valid, "errors": errors[:3]}
                except Exception as exc:
                    log.warning("[SQLAuthor] validate_sql error: %s", exc)
                    return {"valid": False, "errors": [str(exc)]}

            def _do_validate_candidate_sql(candidate_sql: str) -> dict:
                """Validate a candidate SQL string without mutating the active SQL."""
                nonlocal current_sql
                original_sql = current_sql
                try:
                    current_sql = candidate_sql
                    return _do_validate_sql()
                finally:
                    current_sql = original_sql

            def _do_auto_fix_sql(errors: List[str] = None) -> bool:
                """Run deterministic fixer. Returns True if SQL was modified."""
                nonlocal current_sql
                sql = current_sql or ""
                try:
                    from pipeline.sql_auto_fixer import auto_fix_sql
                    fixed = auto_fix_sql(sql, errors or [], schema_registry)
                    if fixed and fixed != sql:
                        current_sql = fixed
                        log.info("[SQLAuthor] auto_fix_sql → modified")
                        return True
                    return False
                except Exception as exc:
                    log.warning("[SQLAuthor] auto_fix_sql error: %s", exc)
                    return False

            def _do_apply_business_rules() -> None:
                nonlocal current_sql
                sql = current_sql or ""
                try:
                    from pipeline.nl2sql_business_rules import (
                        apply_business_rules, inject_date_filter_for_keyword,
                        fix_structural_antipatterns,
                    )
                    from pipeline.sql_roundtrip import is_valid_sql

                    gen_entities = {k: v for k, v in resolved_entities.items() if k != "_raw"}

                    # --- Multi-strategy recovery chain ---
                    # Strategy A: Full business rules (domain + structural)
                    # Strategy B: Structural antipatterns only (safe, no domain injection)
                    # Strategy C: Raw SQL unchanged
                    strategies = ["full", "structural_only"]
                    chosen = None
                    ruled = None

                    for strategy in strategies:
                        if strategy == "full":
                            ruled = apply_business_rules(
                                sql, rule_query,
                                date_keyword=date_keyword,
                                entity_resolved_without_date=state.get("entity_resolved_without_date", False),
                                resolved_entities=gen_entities if gen_entities else None,
                                company_country=state.get("company_country", ""),
                            )
                        elif strategy == "structural_only":
                            ruled = fix_structural_antipatterns(sql) or sql

                        # Validate: output must be parseable and different from input
                        if ruled and ruled != sql and is_valid_sql(ruled):
                            chosen = strategy
                            break
                        ruled = None

                    if chosen is None:
                        log.info("[SQLAuthor] all business-rule strategies produced invalid SQL — keeping original")
                        return

                    log.info("[SQLAuthor] apply_business_rules → %s strategy applied", chosen)

                    # Safety net: when the user mentioned a period, validate the
                    # SQL's date filter matches the expected month. If missing or
                    # wrong, strip and re-inject the correct filter. This catches
                    # both "NL2SQL missed the period" and "NL2SQL used wrong month"
                    # (e.g. MONTH(...)-2 instead of March 2026).
                    if date_keyword:
                        if _sql_has_period_filter(ruled, schema_registry):
                            if not _date_filter_matches_keyword(ruled, date_keyword, schema_registry):
                                stripped = _strip_date_filter(ruled, schema_registry)
                                forced = inject_date_filter_for_keyword(stripped, date_keyword)
                                if forced and forced != ruled:
                                    log.info(
                                        "[SQLAuthor] replaced incorrect date filter with %s",
                                        date_keyword,
                                    )
                                    ruled = forced
                        else:
                            forced = inject_date_filter_for_keyword(ruled, date_keyword)
                            if forced and forced != ruled:
                                log.info(
                                    "[SQLAuthor] forced date filter for %s (NL2SQL missed it)",
                                    date_keyword,
                                )
                                ruled = forced

                    current_sql = ruled
                except Exception as exc:
                    log.warning("[SQLAuthor] apply_business_rules error: %s", exc)

            def _do_fix_antipatterns() -> None:
                """Re-run only the structural anti-pattern rewrites (Rules 10-12).

                `apply_business_rules` already runs these rules once. After the
                LLM `correct_sql` step we re-apply *only* the structural rules
                — running the full chain again would risk double-injecting
                domain filters like default-date or customer-type.
                """
                nonlocal current_sql
                sql = current_sql or ""
                if not sql.strip():
                    return
                try:
                    from pipeline.nl2sql_business_rules import fix_structural_antipatterns
                    fixed = fix_structural_antipatterns(sql)
                    if fixed and fixed != sql:
                        current_sql = fixed
                        log.info("[SQLAuthor] structural antipattern fix applied")
                except Exception as exc:
                    log.warning("[SQLAuthor] fix_structural_antipatterns error: %s — skipping", exc)

            def _do_execute_sql() -> dict:
                nonlocal exec_rows, exec_columns, exec_error, final_sql, current_sql
                from pipeline.sql_validator import ensure_safety
                sql = ensure_safety(
                    current_sql or "",
                    user_query=query,
                    query_frame=effective_query_frame,
                )
                current_sql = sql
                try:
                    from pipeline.executor import execute_sql as _exec
                    result = _exec(sql, [])
                    exec_rows = result.get("rows", [])
                    exec_columns = result.get("columns", [])
                    exec_error = None
                    final_sql = sql
                    log.info("[SQLAuthor] execute_sql → %d rows", len(exec_rows))
                    log_json(
                        "sql_execution_success",
                        trace_id=state.get("trace_id"),
                        row_count=len(exec_rows),
                        sql_preview=sql[:600],
                        corrections=corrections_done + corrections_this_node,
                    )
                    return {"success": True, "row_count": len(exec_rows)}
                except RuntimeError as exc:
                    exec_error = str(exc)
                    log.warning("[SQLAuthor] execute_sql error: %s", exc)
                    log_json(
                        "sql_execution_error",
                        trace_id=state.get("trace_id"),
                        error=exec_error[:600],
                        sql_preview=sql[:600],
                        corrections=corrections_done + corrections_this_node,
                    )
                    return {"success": False, "error": exec_error}

            def _do_correct_sql(error_override: Optional[str] = None) -> bool:
                """LLM-based correction. Returns True if SQL was changed."""
                nonlocal current_sql, corrections_this_node
                if corrections_done + corrections_this_node >= max_corrections:
                    log.info("[SQLAuthor] Max corrections reached — skipping")
                    return False
                sql = current_sql or ""
                error = error_override or exec_error or "Unknown error"
                ddl = schema_ddl or schema_registry.format_ddl()
                try:
                    corrected = nl2sql_generator.correct(sql, [error], query, ddl)
                    if corrected:
                        current_sql = corrected
                        corrections_this_node += 1
                        log.info(
                            "[SQLAuthor] correct_sql → corrected (total=%d)",
                            corrections_done + corrections_this_node,
                        )
                        return True
                    return False
                except Exception as exc:
                    log.warning("[SQLAuthor] correct_sql error: %s", exc)
                    return False

            # ── Sequential pipeline (no LLM routing — order is always the same) ──

            # Step 1: Generate SQL (or reuse the batched seed when supplied)
            if pre_generated_sql:
                log.info(
                    "[SQLAuthor] step using batched SQL → %d chars (skipped generate())",
                    len(pre_generated_sql),
                )
            else:
                gen_result = _do_generate_sql(hint=replan_hint or "")
                if gen_result.get("error") or not current_sql:
                    log.warning("[SQLAuthor] SQL generation failed: %s", gen_result.get("error"))
                    return _error_state(
                        "Failed to generate SQL for this query.",
                        corrections_done + corrections_this_node,
                        failure_stage="sql_generation",
                        response_class="sql_generation_error",
                    )

            # Step 2: Validate (deterministic safety + syntax check)
            val_result = _do_validate_sql()
            if not val_result["valid"] and val_result["errors"]:
                # Try deterministic fix first before any LLM call
                _do_auto_fix_sql(val_result["errors"])
                val_result = _do_validate_sql()

            if not val_result["valid"]:
                log.warning(
                    "[SQLAuthor] validation failed after deterministic fix: %s",
                    val_result["errors"],
                )
                return _error_state(
                    "Generated SQL failed validation before execution.",
                    corrections_done + corrections_this_node,
                    failure_stage="sql_validation",
                    response_class="sql_validation_error",
                )

            # Step 3: Apply business rules (AST-based date filters, balance
            # constraints, AND structural anti-pattern rewrites — Rules 10-12).
            _do_apply_business_rules()

            post_rule_validation = _do_validate_sql()
            if not post_rule_validation["valid"] and post_rule_validation["errors"]:
                if _do_auto_fix_sql(post_rule_validation["errors"]):
                    _do_fix_antipatterns()
                    post_rule_validation = _do_validate_sql()

            if not post_rule_validation["valid"]:
                log.warning(
                    "[SQLAuthor] validation failed after business rules: %s",
                    post_rule_validation["errors"],
                )
                return _error_state(
                    "Generated SQL could not be validated safely after rewrites.",
                    corrections_done + corrections_this_node,
                    failure_stage="sql_validation",
                    response_class="sql_validation_error",
                )

            # Step 4: enforce the resolved frame before any database execution.
            if config.PREEXEC_SEMANTIC_CONTRACT_ENABLED and effective_query_frame:
                from pipeline.semantic_contract import validate_semantic_contract
                from pipeline.sql_validator import ensure_safety

                current_sql = ensure_safety(
                    current_sql or "",
                    user_query=query,
                    query_frame=effective_query_frame,
                )
                contract = validate_semantic_contract(
                    current_sql or "",
                    effective_query_frame,
                    schema_registry,
                    query_text=query,
                    raw_query=raw_user_query,
                )
                log.info(
                    "[SQLAuthor/Contract] valid=%s expected=%s issues=%s",
                    contract.valid, contract.expected, contract.issues[:4],
                )
                log_json(
                    "sql_semantic_contract",
                    trace_id=state.get("trace_id"),
                    valid=contract.valid,
                    expected=contract.expected,
                    issues=contract.issues[:4],
                    sql_preview=(current_sql or "")[:600],
                    correction_attempt=corrections_done + corrections_this_node,
                )
                if not contract.valid:
                    if _do_correct_sql(
                        "The SQL failed the pre-execution semantic contract. "
                        + contract.correction_hint
                    ):
                        _do_fix_antipatterns()
                        corrected_validation = _do_validate_sql()
                        if corrected_validation["valid"]:
                            contract = validate_semantic_contract(
                                current_sql or "",
                                effective_query_frame,
                                schema_registry,
                                query_text=query,
                                raw_query=raw_user_query,
                            )
                    if not contract.valid:
                        return _contract_failure_state(
                            query=query,
                            query_frame=effective_query_frame,
                            issues=contract.issues,
                            corrections=corrections_done + corrections_this_node,
                        )

            # Step 5: Execute
            exec_result = _do_execute_sql()

            # Step 5: Recovery on execution error — auto_fix first, then 1 LLM correction max
            if not exec_result["success"] and exec_error:
                # 5a: deterministic fixer
                if _do_auto_fix_sql([exec_error]):
                    recovery_validation = _do_validate_sql()
                    if not recovery_validation["valid"]:
                        log.warning(
                            "[SQLAuthor] validation failed after execution recovery fix: %s",
                            recovery_validation["errors"],
                        )
                        return _error_state(
                            "Generated SQL could not be validated safely after execution recovery.",
                            corrections_done + corrections_this_node,
                            failure_stage="sql_validation",
                            response_class="sql_validation_error",
                        )
                    if config.PREEXEC_SEMANTIC_CONTRACT_ENABLED and effective_query_frame:
                        from pipeline.semantic_contract import validate_semantic_contract
                        recovery_contract = validate_semantic_contract(
                            current_sql or "",
                            effective_query_frame,
                            schema_registry,
                            query_text=query,
                            raw_query=raw_user_query,
                        )
                        if not recovery_contract.valid:
                            log.warning(
                                "[SQLAuthor] semantic contract failed after execution recovery: %s",
                                recovery_contract.issues[:4],
                            )
                            return _contract_failure_state(
                                query=query,
                                query_frame=effective_query_frame,
                                issues=recovery_contract.issues,
                                corrections=corrections_done + corrections_this_node,
                            )
                    exec_result = _do_execute_sql()

                # 5b: LLM correction (at most once)
                if not exec_result["success"] and exec_error:
                    if _do_correct_sql():
                        # Re-run the AST fixer after LLM correction — correction
                        # may have introduced its own outer-wrapper or alias bugs.
                        _do_apply_business_rules()
                        recovery_validation = _do_validate_sql()
                        if not recovery_validation["valid"]:
                            log.warning(
                                "[SQLAuthor] validation failed after LLM recovery: %s",
                                recovery_validation["errors"],
                            )
                            return _error_state(
                                "Generated SQL could not be validated safely after correction.",
                                corrections_done + corrections_this_node,
                                failure_stage="sql_validation",
                                response_class="sql_validation_error",
                            )
                        if config.PREEXEC_SEMANTIC_CONTRACT_ENABLED and effective_query_frame:
                            from pipeline.semantic_contract import validate_semantic_contract
                            recovery_contract = validate_semantic_contract(
                                current_sql or "",
                                effective_query_frame,
                                schema_registry,
                                query_text=query,
                                raw_query=raw_user_query,
                            )
                            if not recovery_contract.valid:
                                log.warning(
                                    "[SQLAuthor] semantic contract failed after LLM recovery: %s",
                                    recovery_contract.issues[:4],
                                )
                                return _contract_failure_state(
                                    query=query,
                                    query_frame=effective_query_frame,
                                    issues=recovery_contract.issues,
                                    corrections=corrections_done + corrections_this_node,
                                )
                        exec_result = _do_execute_sql()

            # Step 6: LIKE retry — if SQL executed but returned 0 rows (or a null aggregate),
            # try LIKE '%value%' then word-prefix stems to handle typos / fuzzy entity names.
            if exec_result["success"] and (len(exec_rows) == 0 or _is_null_aggregate(exec_rows)):
                _sql_for_retry = final_sql or current_sql or ""
                if _sql_for_retry and _has_string_entity_filter(_sql_for_retry, entity_cols_for_retry):
                    log.info("[SQLAuthor] 0 rows with exact match, retrying with LIKE...")
                    _retry_sql = _convert_exact_to_like(_sql_for_retry, entity_cols_for_retry)
                    if _retry_sql != _sql_for_retry:
                        retry_validation = _do_validate_candidate_sql(_retry_sql)
                        if not retry_validation["valid"]:
                            log.warning(
                                "[SQLAuthor] LIKE retry validation failed: %s",
                                retry_validation["errors"],
                            )
                            retry_validation = None
                        else:
                            current_sql = _retry_sql
                            final_sql = _retry_sql
                        try:
                            if retry_validation and retry_validation["valid"]:
                                from pipeline.executor import execute_sql as _exec_retry
                                _retry_res = _exec_retry(_retry_sql, [])
                                _like_rows = _retry_res.get("rows", [])
                                _like_ok = bool(_like_rows) and not _is_null_aggregate(_like_rows)
                                if _like_ok:
                                    exec_rows = _like_rows
                                    exec_columns = _retry_res.get("columns", [])
                                    _effective_filters = _extract_like_entity_filters(
                                        _retry_sql, entity_cols_for_retry
                                    )
                                    if _effective_filters:
                                        resolved_entities.setdefault("_brand_filters", {}).update(_effective_filters)
                                        log.info(
                                            "[SQLAuthor] persisted LIKE entity filters for follow-up: %s",
                                            _effective_filters,
                                        )
                                    log.info("[SQLAuthor] LIKE retry succeeded: %d rows", len(exec_rows))
                                else:
                                    # Third-level: word-prefix token LIKE (handles DB-side typos)
                                    _word_sql = _convert_like_to_word_tokens(_retry_sql, entity_cols_for_retry)
                                    if _word_sql != _retry_sql:
                                        word_validation = _do_validate_candidate_sql(_word_sql)
                                        if not word_validation["valid"]:
                                            log.warning(
                                                "[SQLAuthor] word-prefix LIKE validation failed: %s",
                                                word_validation["errors"],
                                            )
                                        else:
                                            log.info("[SQLAuthor] retrying with word-prefix LIKE...")
                                            try:
                                                current_sql = _word_sql
                                                final_sql = _word_sql
                                                _word_res = _exec_retry(_word_sql, [])
                                                _word_rows = _word_res.get("rows", [])
                                                if _word_rows and not _is_null_aggregate(_word_rows):
                                                    exec_rows = _word_rows
                                                    exec_columns = _word_res.get("columns", [])
                                                    _effective_filters = _extract_like_entity_filters(
                                                        _retry_sql, entity_cols_for_retry
                                                    )
                                                    if _effective_filters:
                                                        resolved_entities.setdefault("_brand_filters", {}).update(_effective_filters)
                                                        log.info(
                                                            "[SQLAuthor] persisted word-prefix entity filters for follow-up: %s",
                                                            _effective_filters,
                                                        )
                                                    log.info("[SQLAuthor] word-prefix LIKE succeeded: %d rows", len(exec_rows))
                                            except Exception as _we:
                                                log.warning("[SQLAuthor] word-prefix LIKE failed: %s", _we)
                        except Exception as _le:
                            log.warning("[SQLAuthor] LIKE retry failed: %s", _le)

            # ── Build return state ──────────────────────────────────────────────
            columns_out = exec_columns or (list(exec_rows[0].keys()) if exec_rows else [])

            log.info(
                "[SQLAuthor] step complete → sql=%s rows=%d error=%s corrections=%d",
                bool(final_sql or current_sql), len(exec_rows), exec_error,
                corrections_this_node,
            )

            return {
                "generated_sql": current_sql,
                "final_sql": final_sql or current_sql,
                "rows": exec_rows,
                "columns": columns_out,
                "row_count": len(exec_rows),
                "execution_error": exec_error,
                "failure_stage": "database_execution" if exec_error else None,
                "response_class": "sql_execution_error" if exec_error else None,
                "corrections": corrections_done + corrections_this_node,
                "sql_reasoning": sql_reasoning,
                "resolved_entities": resolved_entities,
            }

        # ── Multi-step dispatch ────────────────────────────────────────────────
        plan_steps = state.get("plan_steps") or []
        sql_steps = [s for s in plan_steps if s.get("kind") == "sql"]

        if len(sql_steps) > 1 and any(isinstance(s.get("depends_on"), int) for s in sql_steps):
            log.info(
                "[SQLAuthor] defensive collapse of dependent DB plan -> one relational SQL"
            )
            return _run_step(standalone_query)

        if len(sql_steps) > 1:
            log.info("[SQLAuthor] Multi-step plan → executing %d SQL steps", len(sql_steps))
            step_results: List[Dict[str, Any]] = []
            per_step_sqls: List[str] = []
            last_step: Dict[str, Any] = {}
            corrections_total = corrections_done

            # ── Batched NL2SQL for ALL parallel (independent) steps ───────
            # Any step with depends_on=None is independent of the others, so
            # one batch LLM call can produce all of their SQLs at once. We
            # used to require merge_strategy=='side_by_side', but that left
            # 'union' / null compound plans paying N separate NL2SQL calls
            # for no reason — the batch call only changes HOW the SQLs are
            # generated; the result_merger still uses whatever merge_strategy
            # the planner chose, so downstream merging is unaffected.
            # Each pre-generated SQL still flows through the per-step
            # validate → business-rules → execute → correction pipeline, so
            # safety nets are unchanged.
            batch_sqls: Dict[int, str] = {}
            parallel_indices = [
                i for i, s in enumerate(sql_steps)
                if s.get("depends_on") is None
            ]
            if len(parallel_indices) >= 2:
                batch_queries = [
                    (sql_steps[i].get("query") or "").strip() or standalone_query
                    for i in parallel_indices
                ]
                batch_entities = {
                    k: v for k, v in (resolved_entities or {}).items()
                    if k != "_raw"
                } or None
                batch_ctx = {
                    "company_country": state.get("company_country", ""),
                    "query_frame": query_frame or {},
                    "recent_turns": state.get("recent_turns") or [],
                    "last_result_shape": state.get("last_result_shape"),
                    "last_result_top_entity": state.get("last_result_top_entity"),
                }
                if base_question:
                    batch_ctx.update({
                        "last_question": base_question,
                        "last_sql": None if has_explicit_entities else base_sql,
                        "is_followup": is_followup,
                        "was_rewritten": bool(state.get("was_rewritten", False)),
                        "base_question": base_question,
                        "base_sql": None if has_explicit_entities else base_sql,
                        "base_structural": base_structural,
                        "base_result_summary": state.get("base_result_summary"),
                    })
                try:
                    batch_out = nl2sql_generator.generate_batch(
                        batch_queries,
                        resolved_entities=batch_entities,
                        session_context=batch_ctx,
                    )
                    for idx, entry in zip(parallel_indices, batch_out):
                        sql_ = (entry.get("sql") or "").strip()
                        if sql_:
                            batch_sqls[idx] = sql_
                except Exception as exc:
                    log.warning(
                        "[SQLAuthor] batch NL2SQL failed: %s — per-step fallback",
                        exc,
                    )

            for i, step in enumerate(sql_steps):
                step_query = (step.get("query") or "").strip() or standalone_query
                # Dependent step: rewrite using concrete values from the
                # parent step's rows before running NL2SQL — but ONLY when
                # the planner flagged the step as needing substitution. If
                # the LLM already named the concrete entity in step.query,
                # skip the extra rewriter call.
                depends = step.get("depends_on")
                if (
                    isinstance(depends, int)
                    and step.get("needs_parent_substitution")
                    and 0 <= depends < i
                    and depends < len(step_results)
                    and step_results[depends].get("rows")
                ):
                    new_q = _rewrite_dependent_step(
                        rewriter_client, rewriter_model,
                        step_results[depends]["rows"], step_query,
                    )
                    if new_q and new_q != step_query:
                        log.info(
                            "[SQLAuthor] step %d rewritten with parent values: %s",
                            i + 1, new_q[:120],
                        )
                        step_query = new_q
                        # Dependent step's NL changed → don't reuse any batched
                        # SQL that might have been pre-generated for this slot.
                        batch_sqls.pop(i, None)
                log.info(
                    "[SQLAuthor] step %d/%d → %s",
                    i + 1, len(sql_steps), step_query[:120],
                )
                r = _run_step(
                    step_query,
                    pre_generated_sql=batch_sqls.get(i),
                    step_query_frame=_query_frame_for_sql_step(step, step_query),
                )
                last_step = r
                # Each step's `corrections` already includes corrections_done at
                # entry — track the max across steps to avoid double-counting.
                corrections_total = max(corrections_total, r.get("corrections", 0))
                step_results.append({
                    "rows": r.get("rows", []) or [],
                    "columns": r.get("columns", []) or [],
                })
                if r.get("final_sql"):
                    per_step_sqls.append(r["final_sql"])

            try:
                from agents.result_merger import merge_step_results
                merged = merge_step_results(step_results, sql_steps)
            except Exception as exc:
                log.warning("[SQLAuthor] result_merger error: %s — falling back to last step", exc)
                merged = {
                    "rows": last_step.get("rows", []),
                    "columns": last_step.get("columns", []),
                    "merge_note": "merge_error_fallback",
                }

            joined_sql = "\n;\n".join(per_step_sqls) if per_step_sqls else None
            merged_rows = merged.get("rows", []) or []
            merged_cols = merged.get("columns", []) or []

            log.info(
                "[SQLAuthor] Multi-step complete → merged rows=%d cols=%d note=%s",
                len(merged_rows), len(merged_cols), merged.get("merge_note", ""),
            )

            return {
                "generated_sql": joined_sql,
                "final_sql": joined_sql,
                "rows": merged_rows,
                "columns": merged_cols,
                "row_count": len(merged_rows),
                "execution_error": last_step.get("execution_error"),
                "failure_stage": last_step.get("failure_stage"),
                "response_class": last_step.get("response_class"),
                "corrections": corrections_total,
                "sql_reasoning": last_step.get("sql_reasoning"),
            }

        # ── Single-step path (default — same shape as legacy behavior) ─────────
        effective_limit = None
        try:
            base_top_n = (state.get("base_structural") or {}).get("top_n")
            if base_top_n and query_frame.get("intent") in {"top", "bottom"}:
                effective_limit = int(base_top_n)
        except Exception:
            effective_limit = None
        deterministic_sql = _build_period_comparison_sql(
            query_frame,
            schema_registry,
            company_country=state.get("company_country", ""),
            selected_tables=state.get("selected_tables") or [],
            effective_limit=effective_limit,
        )
        if deterministic_sql:
            log.info(
                "[SQLAuthor] frame comparison SQL seed -> %d chars (skipped NL2SQL generate)",
                len(deterministic_sql),
            )
        return _run_step(standalone_query, pre_generated_sql=deterministic_sql)

    return sql_author_node


def _error_state(
    message: str,
    corrections: int,
    *,
    failure_stage: str,
    response_class: str,
) -> dict:
    return {
        "generated_sql": None,
        "final_sql": None,
        "rows": [],
        "columns": [],
        "row_count": 0,
        "execution_error": message,
        "failure_stage": failure_stage,
        "response_class": response_class,
        "corrections": corrections,
    }


def _contract_failure_state(
    *,
    query: str,
    query_frame: Dict[str, Any],
    issues: List[str],
    corrections: int,
) -> dict:
    return {
        "generated_sql": None,
        "final_sql": None,
        "rows": [],
        "columns": [],
        "row_count": 0,
        "execution_error": "Generated SQL did not satisfy the resolved semantic contract.",
        "failure_stage": "semantic_contract",
        "response_class": "semantic_contract_error",
        "corrections": corrections,
        "needs_clarification": False,
        "clarification_payload": None,
        "semantic_contract_issues": issues[:6],
    }
