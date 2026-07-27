"""Pre-execution semantic contract for generated ERP SQL."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
import re
from typing import Any, Dict, List, Optional

import sqlglot
from sqlglot import exp

from pipeline.critic_validator import CriticValidator
from pipeline.sql_validator import validate_sql


@dataclass
class SemanticContractResult:
    valid: bool
    issues: List[str] = field(default_factory=list)
    expected: Dict[str, Any] = field(default_factory=dict)

    @property
    def correction_hint(self) -> str:
        return " ".join(self.issues[:4])


def build_expected_contract(
    query_frame: Dict[str, Any],
    *,
    query_text: str = "",
    raw_query: str = "",
    schema_registry=None,
) -> Dict[str, Any]:
    frame = query_frame or {}
    expected = {
        key: frame.get(key)
        for key in (
            "intent", "metric", "dimension", "period_keyword", "tax_mode", "entities",
            "metric_family", "comparison_period_keyword", "result_scope", "sort", "limit", "rank_position", "grain",
            "conversion_status", "source_document", "target_document", "document_type",
        )
        if frame.get(key) not in (None, "", [], {})
    }
    expected["read_only"] = True
    frame_conversion_text = ""
    if frame.get("conversion_status") and frame.get("source_document"):
        polarity = "not converted" if frame.get("conversion_status") == "not_converted" else "converted"
        target = frame.get("target_document") or ""
        frame_conversion_text = f"{frame.get('source_document')} {polarity} to {target}"
    conversion_path = _infer_conversion_path(
        " ".join(str(part or "") for part in (query_text, raw_query, frame_conversion_text)),
        schema_registry,
    )
    if conversion_path:
        expected["conversion_path"] = conversion_path
    if frame.get("document_type"):
        document_identifier = _infer_document_identifier(
            frame.get("document_type"),
            " ".join(str(part or "") for part in (query_text, raw_query)),
            schema_registry,
        )
        if document_identifier:
            expected["document_identifier"] = document_identifier
            document_row_columns = _infer_document_row_columns(
                document_identifier,
                schema_registry,
            )
            if document_row_columns:
                expected["document_row_columns"] = document_row_columns
    modifier_text = " ".join(str(part or "") for part in (query_text, raw_query))
    try:
        from pipeline.query_frame import infer_requested_limit, infer_requested_sort

        requested_limit = infer_requested_limit(modifier_text)
        if requested_limit and expected.get("limit") is None:
            expected["limit"] = requested_limit
        requested_sort = infer_requested_sort(modifier_text)
        if requested_sort and not expected.get("sort"):
            expected["sort"] = requested_sort
    except Exception:
        pass
    business_terms = _infer_business_term_requirements(
        " ".join(str(part or "") for part in (query_text, raw_query, frame.get("metric"))),
        schema_registry,
    )
    if business_terms:
        expected["business_terms"] = business_terms
    return expected


def _outer_query_limit_value(sql: str) -> Optional[int]:
    """Return the outer result row cap from TOP/FETCH/LIMIT when available."""
    try:
        tree = sqlglot.parse_one(sql, dialect="tsql")
    except Exception:
        match = re.search(
            r"\b(?:TOP|LIMIT|FETCH\s+(?:NEXT|FIRST))\s+\(?(\d+)\)?\b",
            sql or "",
            re.IGNORECASE,
        )
        return int(match.group(1)) if match else None
    final_query = tree
    while isinstance(final_query, (exp.Subquery, exp.Paren)):
        final_query = final_query.this
    if not isinstance(final_query, exp.Select):
        final_query = next(tree.find_all(exp.Select), None)
    if not final_query:
        return None
    limit_expr = getattr(final_query, "args", {}).get("limit")
    if not limit_expr:
        return None
    candidates = [
        getattr(limit_expr, "expression", None),
        getattr(limit_expr, "args", {}).get("expression"),
        getattr(limit_expr, "args", {}).get("count"),
    ]
    for candidate in candidates:
        if isinstance(candidate, exp.Literal):
            try:
                return int(candidate.this)
            except Exception:
                continue
        if candidate is not None:
            try:
                return int(str(candidate).strip())
            except Exception:
                continue
    return None


def _outer_query_has_limit(sql: str) -> bool:
    """Return whether the final result-producing query has TOP/LIMIT."""
    return _outer_query_limit_value(sql) is not None


def _expr_contains_column(expr: exp.Expression, names: set[str]) -> bool:
    if isinstance(expr, exp.Column) and expr.name.strip().strip("[]").lower() in names:
        return True
    for col in expr.find_all(exp.Column):
        if col.name.strip().strip("[]").lower() in names:
            return True
    return False


def _sql_subtracts_tax_from_sales(sql: str) -> bool:
    """Detect tax-exclusion arithmetic, independent of aliases/CTE shape."""
    try:
        tree = sqlglot.parse_one(sql, dialect="tsql")
    except Exception:
        return False
    sales_cols = {"net total", "gross total", "invoice line net total"}
    tax_cols = {"gst amount", "vat amount", "tax amount", "gstamount", "vatamount"}
    for sub in tree.find_all(exp.Sub):
        left = sub.this
        right = sub.expression
        if not left or not right:
            continue
        if _expr_contains_column(left, sales_cols) and _expr_contains_column(right, tax_cols):
            return True
    return False


def _sql_has_unrequested_current_period_filter(sql: str) -> bool:
    """Detect the common implicit current-month window added without a frame period."""
    sql_upper = re.sub(r"\s+", " ", (sql or "").upper())
    return bool(
        "DATEFROMPARTS(YEAR(GETDATE()), MONTH(GETDATE()), 1)" in sql_upper
        or "DATEFROMPARTS(YEAR(GETDATE()),MONTH(GETDATE()),1)" in sql_upper
    )


def _keyword_date_range(keyword: str) -> tuple[date, date] | None:
    kw = str(keyword or "").strip().upper()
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
        import config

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


def _sql_mentions_date_range(sql: str, keyword: str) -> bool:
    rng = _keyword_date_range(keyword)
    if not rng:
        return True
    start, end = rng
    compact = re.sub(r"\s+", "", (sql or "").upper())
    if start.isoformat().upper() in compact and end.isoformat().upper() in compact:
        return True
    start_dfp = f"DATEFROMPARTS({start.year},{start.month},{start.day})"
    end_dfp = f"DATEFROMPARTS({end.year},{end.month},{end.day})"
    if start_dfp in compact and end_dfp in compact:
        return True
    if keyword == "THIS_YEAR":
        return "DATEFROMPARTS(YEAR(GETDATE()),1,1)" in compact
    if keyword == "LAST_YEAR":
        return (
            "DATEFROMPARTS(YEAR(GETDATE())-1,1,1)" in compact
            or "DATEFROMPARTS(YEAR(GETDATE()) - 1,1,1)" in compact
        )
    return False


def _normalize_token(token: str) -> str:
    token = re.sub(r"[^a-z0-9]+", "", str(token or "").lower())
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("ed") and len(token) > 4:
        token = token[:-2]
    if token.endswith("s") and len(token) > 3:
        token = token[:-1]
    return token


def _semantic_tokens(text: str) -> set[str]:
    words = {_normalize_token(tok) for tok in re.findall(r"[a-zA-Z0-9]+", str(text or ""))}
    stop = {
        "", "a", "an", "and", "as", "by", "column", "directly", "did", "empty",
        "for", "from", "going", "instead", "is", "it", "not", "of", "on", "or",
        "path", "query", "queries", "the", "this", "through", "to", "use", "when",
        "with", "without",
    }
    aliases = {
        "quote": "quotation",
        "quotes": "quotation",
        "invoice": "invoice",
        "invoices": "invoice",
        "salesorder": "order",
        "saleorder": "order",
        "orders": "order",
    }
    return {aliases.get(tok, tok) for tok in words if tok not in stop}


def _iter_conversion_column_candidates(schema_registry) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    if not schema_registry:
        return candidates
    for table in getattr(schema_registry, "tables", {}).values():
        for column in getattr(table, "columns", []) or []:
            aliases = [
                str(alias or "")
                for alias in (getattr(column, "business_alias", []) or [])
                if str(alias or "").strip()
            ]
            meaning = str(getattr(column, "semantic_meaning", "") or "")
            evidence = " ".join(aliases + [meaning])
            evidence_tokens = _semantic_tokens(evidence)
            if "convert" not in evidence_tokens and "order" not in evidence_tokens:
                continue
            if not ({"quotation", "inquiry"} & evidence_tokens):
                continue
            if not ({"invoice", "order", "sales"} & evidence_tokens):
                continue
            candidates.append({
                "table": getattr(table, "name", ""),
                "column": getattr(column, "name", ""),
                "aliases": aliases,
                "semantic_meaning": meaning,
                "tokens": evidence_tokens,
            })
    return candidates


def _infer_conversion_path(text: str, schema_registry) -> Optional[dict[str, Any]]:
    """Infer expected conversion linkage from metadata aliases, not SQL wording patches."""
    request_tokens = _semantic_tokens(text)
    if not request_tokens or "convert" not in request_tokens:
        return None
    candidates = _iter_conversion_column_candidates(schema_registry)
    scored: list[tuple[int, int, dict[str, Any]]] = []
    for candidate in candidates:
        tokens = set(candidate.get("tokens") or set())
        overlap = request_tokens & tokens
        has_source = bool(overlap & {"quotation", "inquiry"})
        has_target = bool(overlap & {"invoice", "order", "sales"})
        if not (has_source and has_target):
            continue
        score = len(overlap)
        # Prefer exact business aliases over long semantic prose when both match.
        alias_bonus = 0
        for alias in candidate.get("aliases") or []:
            alias_tokens = _semantic_tokens(alias)
            if alias_tokens and alias_tokens <= request_tokens:
                alias_bonus = max(alias_bonus, len(alias_tokens))
        scored.append((score, alias_bonus, candidate))
    if not scored:
        return None
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    best_score, best_alias_score, best = scored[0]
    if len(scored) > 1 and (scored[1][0], scored[1][1]) == (best_score, best_alias_score):
        return None

    best_tokens = set(best.get("tokens") or set())
    source = "quotation" if "quotation" in (request_tokens & best_tokens) else "inquiry"
    if "invoice" in (request_tokens & best_tokens):
        target = "invoice"
    elif "order" in (request_tokens & best_tokens) or "sales" in (request_tokens & best_tokens):
        target = "sales_order"
    else:
        target = "unknown"

    avoid_columns = [
        cand["column"]
        for cand in candidates
        if cand["table"] == best["table"]
        and cand["column"] != best["column"]
        and source in set(cand.get("tokens") or set())
    ]
    return {
        "source_document": source,
        "target_document": target,
        "link_table": best["table"],
        "link_column": best["column"],
        "avoid_columns": sorted(set(avoid_columns)),
    }


_DOCUMENT_TOKEN_REQUIREMENTS: dict[str, set[str]] = {
    "invoice": {"invoice"},
    "quotation": {"quotation"},
    "inquiry": {"inquiry"},
    "sales_order": {"sale", "order"},
    "order": {"order"},
    "sales_return": {"sale", "return"},
    "delivery_note": {"delivery", "note"},
}


def _iter_document_identifier_candidates(schema_registry) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    if not schema_registry:
        return candidates
    primary_by_table: dict[str, set[str]] = {}
    for table_name, roles in (getattr(schema_registry, "column_roles", {}) or {}).items():
        keys = roles.get("primary_keys") or roles.get("primary_key") or []
        if isinstance(keys, str):
            keys = [keys]
        primary_by_table[str(table_name)] = {str(k).strip().lower() for k in keys if str(k).strip()}

    for table in getattr(schema_registry, "tables", {}).values():
        table_name = getattr(table, "name", "")
        table_tokens = _semantic_tokens(table_name)
        table_primary = primary_by_table.get(str(table_name), set())
        for column in getattr(table, "columns", []) or []:
            column_name = getattr(column, "name", "")
            aliases = [
                str(alias or "")
                for alias in (getattr(column, "business_alias", []) or [])
                if str(alias or "").strip()
            ]
            meaning = str(getattr(column, "semantic_meaning", "") or "")
            evidence = " ".join([column_name, meaning, *aliases, table_name])
            tokens = _semantic_tokens(evidence)
            name_tokens = _semantic_tokens(column_name)
            if not ({"no", "number", "id", "code"} & tokens or "no" in name_tokens):
                continue
            if not (
                getattr(column, "never_aggregate", False)
                or getattr(column, "is_display_column", False)
                or "no" in name_tokens
                or "number" in name_tokens
            ):
                continue
            candidates.append({
                "table": table_name,
                "column": column_name,
                "aliases": aliases,
                "semantic_meaning": meaning,
                "tokens": tokens,
                "name_tokens": name_tokens,
                "table_tokens": table_tokens,
                "is_primary": column_name.strip().lower() in table_primary,
                "is_display": bool(getattr(column, "is_display_column", False)),
            })
    return candidates


def _infer_document_identifier(
    document_type: Any,
    text: str,
    schema_registry,
) -> Optional[dict[str, Any]]:
    doc = str(document_type or "").strip().lower()
    request_tokens = _semantic_tokens(" ".join([doc.replace("_", " "), text or ""]))
    requirements = _DOCUMENT_TOKEN_REQUIREMENTS.get(doc)
    if not requirements:
        for candidate_doc, required in _DOCUMENT_TOKEN_REQUIREMENTS.items():
            if required <= request_tokens:
                doc = candidate_doc
                requirements = required
                break
    if not doc or not requirements:
        return None

    scored: list[tuple[int, dict[str, Any]]] = []
    for candidate in _iter_document_identifier_candidates(schema_registry):
        tokens = set(candidate.get("tokens") or set())
        name_tokens = set(candidate.get("name_tokens") or set())
        if not requirements <= tokens:
            continue
        score = len(requirements & name_tokens) * 4
        score += len(requirements & tokens)
        if candidate.get("is_primary"):
            score += 3
        if candidate.get("is_display"):
            score += 1
        table_tokens = set(candidate.get("table_tokens") or set())
        if requirements & table_tokens:
            score += 1
        # Prefer document header rows over detail rows when both expose the same
        # identifier. Detail rows duplicate document IDs by line item.
        table_name = str(candidate.get("table") or "").lower()
        doc_parts = [part for part in re.split(r"[_\s]+", doc) if part]
        doc_compact = "".join(doc_parts)
        table_compact = _normalize_identifier(table_name)
        if doc_compact and doc_compact in table_compact:
            score += 6
        elif doc_parts and all(part in table_compact for part in doc_parts):
            score += 4
        for other_doc in _DOCUMENT_TOKEN_REQUIREMENTS:
            if other_doc == doc:
                continue
            other_compact = _normalize_identifier(other_doc)
            if other_compact and other_compact in table_compact:
                score -= 3
        if "detail" in table_name or table_name.endswith("_det"):
            score -= 2
        if "header" in table_name or table_name.endswith("_head"):
            score += 2
        scored.append((score, candidate))
    if not scored:
        return None
    scored.sort(key=lambda item: item[0], reverse=True)
    if len(scored) > 1 and scored[1][0] == scored[0][0]:
        return None
    best = scored[0][1]
    return {
        "document_type": doc,
        "table": best["table"],
        "column": best["column"],
    }


def _infer_document_row_columns(
    document_identifier: dict[str, Any],
    schema_registry,
) -> list[str]:
    """Infer the row-level display shape for a document list from metadata."""
    if not document_identifier or not schema_registry:
        return []
    table = document_identifier.get("table")
    identifier = document_identifier.get("column")
    if not table or not identifier:
        return []

    try:
        roles = schema_registry.get_roles(table) or {}
    except Exception:
        roles = {}

    columns: list[str] = []

    def _add(column: Any) -> None:
        col = str(column or "").strip()
        if col and col.lower() not in {c.lower() for c in columns}:
            columns.append(col)

    _add(identifier)
    _add(roles.get("date_column"))

    entity_columns = roles.get("entity_columns") or {}
    if isinstance(entity_columns, dict):
        _add(entity_columns.get("customer"))
        if len(columns) < 3:
            for value in entity_columns.values():
                _add(value)
                if len(columns) >= 3:
                    break

    metric_columns = roles.get("metric_columns") or {}
    if isinstance(metric_columns, dict):
        _add(metric_columns.get("net_total"))
        if not any("total" in c.lower() or "amount" in c.lower() for c in columns):
            for key, value in metric_columns.items():
                key_lc = str(key or "").lower()
                value_lc = str(value or "").lower()
                if any(term in f"{key_lc} {value_lc}" for term in ("net", "total", "amount")):
                    _add(value)
                    break

    return columns[:5]


def _infer_document_identifier_from_sql(
    sql: str,
    document_type: Any,
    schema_registry,
) -> Optional[dict[str, Any]]:
    """Infer the document identifier from the SQL's selected table metadata."""
    if not sql or not document_type or not schema_registry:
        return None
    doc = str(document_type or "").strip().lower()
    requirements = _DOCUMENT_TOKEN_REQUIREMENTS.get(doc)
    if not requirements:
        return None
    try:
        tree = sqlglot.parse_one(sql, dialect="tsql")
        table_names = [table.name for table in tree.find_all(exp.Table) if table.name]
    except Exception:
        table_names = re.findall(r"\bFROM\s+([A-Za-z_][A-Za-z0-9_]*)", str(sql or ""), flags=re.IGNORECASE)
    if not table_names:
        return None

    scored: list[tuple[int, dict[str, Any]]] = []
    for table_name in table_names:
        try:
            roles = schema_registry.get_roles(table_name) or {}
        except Exception:
            roles = {}
        primary_key = str(roles.get("primary_key") or "").strip()
        if not primary_key:
            continue
        evidence = " ".join([doc.replace("_", " "), table_name, primary_key])
        tokens = _semantic_tokens(evidence)
        name_tokens = _semantic_tokens(primary_key)
        if not requirements <= tokens:
            continue
        score = len(requirements & name_tokens) * 4 + len(requirements & tokens)
        table_compact = _normalize_identifier(table_name)
        doc_compact = _normalize_identifier(doc)
        if doc_compact and doc_compact in table_compact:
            score += 6
        elif all(part in table_compact for part in re.split(r"[_\s]+", doc) if part):
            score += 4
        if "detail" in table_compact or table_compact.endswith("det"):
            score -= 2
        if "header" in table_compact or table_compact.endswith("head"):
            score += 2
        scored.append((score, {
            "document_type": doc,
            "table": table_name,
            "column": primary_key,
        }))
    if not scored:
        return None
    scored.sort(key=lambda item: item[0], reverse=True)
    return scored[0][1]


def _normalize_identifier(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(text or "").lower())


def _sql_table_aliases(tree: exp.Expression) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for table in tree.find_all(exp.Table):
        table_name = table.name or ""
        if not table_name:
            continue
        aliases[_normalize_identifier(table_name)] = table_name
        alias = table.alias_or_name
        if alias:
            aliases[_normalize_identifier(alias)] = table_name
    return aliases


def _sql_uses_table_column(sql: str, table_name: str, column_name: str) -> bool:
    try:
        tree = sqlglot.parse_one(sql, dialect="tsql")
    except Exception:
        compact = _normalize_identifier(sql)
        return _normalize_identifier(table_name) in compact and _normalize_identifier(column_name) in compact

    aliases = _sql_table_aliases(tree)
    wanted_table = _normalize_identifier(table_name)
    wanted_col = _normalize_identifier(column_name)
    unqualified_possible = wanted_table in {_normalize_identifier(t) for t in aliases.values()}
    for col in tree.find_all(exp.Column):
        if _normalize_identifier(col.name) != wanted_col:
            continue
        qualifier = _normalize_identifier(col.table or "")
        if qualifier:
            if _normalize_identifier(aliases.get(qualifier, qualifier)) == wanted_table:
                return True
        elif unqualified_possible:
            return True
    return False


def _conversion_path_issues(sql: str, expected: Dict[str, Any]) -> List[str]:
    conversion = expected.get("conversion_path") or {}
    table = conversion.get("link_table")
    required = conversion.get("link_column")
    if not table or not required:
        return []

    issues: list[str] = []
    if not _sql_uses_table_column(sql, table, required):
        issues.append(
            "Query asks for "
            f"{conversion.get('source_document')} converted to {conversion.get('target_document')}, "
            f"but SQL does not use {table}.[{required}] as the conversion linkage column."
        )
    for forbidden in conversion.get("avoid_columns") or []:
        if _sql_uses_table_column(sql, table, forbidden):
            issues.append(
                "SQL uses the wrong conversion linkage column "
                f"{table}.[{forbidden}] for this conversion path. Use {table}.[{required}] "
                "and preserve the quotation/inquiry date filters and selected display columns."
            )
    return issues


def _sql_selects_or_counts_column(sql: str, table_name: str, column_name: str) -> bool:
    try:
        tree = sqlglot.parse_one(sql, dialect="tsql")
    except Exception:
        compact = _normalize_identifier(sql)
        return _normalize_identifier(column_name) in compact and (
            "select" in compact or "count" in compact
        )

    aliases = _sql_table_aliases(tree)
    wanted_table = _normalize_identifier(table_name)
    wanted_col = _normalize_identifier(column_name)

    def _is_wanted(col: exp.Column) -> bool:
        if _normalize_identifier(col.name) != wanted_col:
            return False
        qualifier = _normalize_identifier(col.table or "")
        if not qualifier:
            return True
        return _normalize_identifier(aliases.get(qualifier, qualifier)) == wanted_table

    for select in tree.find_all(exp.Select):
        for expr in select.expressions or []:
            if isinstance(expr, exp.Star):
                return True
            for col in expr.find_all(exp.Column):
                if _is_wanted(col):
                    return True
    return False


def _outer_select_projection_has_detail_column(sql: str, table_name: str, column_name: str) -> bool:
    """True when the final result projects the identifier as row detail.

    COUNT(DISTINCT [Doc No]) proves the SQL knows the right column, but it does
    not give the presenter any document numbers to show. For list/identifier
    frames, require the final SELECT to expose the identifier outside aggregate
    functions. NULLIF/CAST wrappers are acceptable because they still render a
    row-level value.
    """
    try:
        tree = sqlglot.parse_one(sql, dialect="tsql")
    except Exception:
        return False
    if not isinstance(tree, exp.Select):
        select = next(tree.find_all(exp.Select), None)
    else:
        select = tree
    if not select:
        return False

    aliases = _sql_table_aliases(tree)
    wanted_table = _normalize_identifier(table_name)
    wanted_col = _normalize_identifier(column_name)

    def _is_wanted(col: exp.Column) -> bool:
        if _normalize_identifier(col.name) != wanted_col:
            return False
        qualifier = _normalize_identifier(col.table or "")
        if not qualifier:
            return True
        return _normalize_identifier(aliases.get(qualifier, qualifier)) == wanted_table

    def _is_inside_aggregate(col: exp.Column, boundary: exp.Expression) -> bool:
        parent = col.parent
        while parent is not None and parent is not boundary:
            if isinstance(parent, exp.AggFunc):
                return True
            parent = parent.parent
        return False

    for projection in select.expressions or []:
        if isinstance(projection, exp.Star):
            return True
        for col in projection.find_all(exp.Column):
            if _is_wanted(col) and not _is_inside_aggregate(col, projection):
                return True
    return False


def _outer_select_row_level_columns(sql: str) -> set[str]:
    try:
        tree = sqlglot.parse_one(sql, dialect="tsql")
    except Exception:
        return set()
    select = tree if isinstance(tree, exp.Select) else next(tree.find_all(exp.Select), None)
    if not select:
        return set()

    columns: set[str] = set()

    def _is_inside_aggregate(col: exp.Column, boundary: exp.Expression) -> bool:
        parent = col.parent
        while parent is not None and parent is not boundary:
            if isinstance(parent, exp.AggFunc):
                return True
            parent = parent.parent
        return False

    for projection in select.expressions or []:
        if isinstance(projection, exp.Star):
            return {"*"}
        for col in projection.find_all(exp.Column):
            if not _is_inside_aggregate(col, projection):
                name = col.name.strip().strip("[]")
                if name:
                    columns.add(name.lower())
    return columns


def _identifier_list_requires_detail(expected: Dict[str, Any]) -> bool:
    intent = str(expected.get("intent") or "").strip().lower()
    metric_family = str(expected.get("metric_family") or "").strip().lower()
    metric = str(expected.get("metric") or "").strip().lower()
    if metric_family != "identifier":
        return False
    if intent in {"count", "aggregation", "total"}:
        return False
    if metric in {"count", "number of", "total number"}:
        return False
    return True


def _sql_has_monetary_aggregate(sql: str) -> bool:
    try:
        tree = sqlglot.parse_one(sql, dialect="tsql")
    except Exception:
        compact = _normalize_identifier(sql)
        return "sum" in compact and any(
            key in compact for key in ("nettotal", "grosstotal", "amount", "total")
        )
    money_cols = {
        "net total", "gross total", "invoice line net total", "quotation line net total",
        "inquiry line net total", "pending amount", "paid amount", "vat amount",
        "gst amount", "amount", "total",
    }
    for func in tree.find_all(exp.Sum):
        for col in func.find_all(exp.Column):
            if col.name.strip().strip("[]").lower() in money_cols:
                return True
    return False


def _document_identifier_issues(sql: str, expected: Dict[str, Any]) -> List[str]:
    document = expected.get("document_identifier") or {}
    table = document.get("table")
    column = document.get("column")
    if not table or not column:
        return []
    issues: list[str] = []
    if not _sql_selects_or_counts_column(sql, table, column):
        issues.append(
            "Query asks for "
            f"{document.get('document_type')} documents, but SQL does not select or count "
            f"{table}.[{column}] as the document identifier."
        )
    if _identifier_list_requires_detail(expected) and not _outer_select_projection_has_detail_column(sql, table, column):
        issues.append(
            "Query frame asks to list document identifiers, but SQL only returns an aggregate/count. "
            f"Return row-level details by selecting DISTINCT {table}.[{column}] plus useful display columns "
            "such as date, customer, and amount. Use COUNT only when the user explicitly asks how many."
        )
    if _identifier_list_requires_detail(expected):
        row_columns = _outer_select_row_level_columns(sql)
        required_columns = [
            str(col or "").strip()
            for col in (expected.get("document_row_columns") or [])
            if str(col or "").strip()
        ]
        if "*" not in row_columns and required_columns:
            missing = [
                col for col in required_columns
                if col.lower() not in row_columns
            ]
            if missing:
                issues.append(
                    "Query frame asks to list document records, but SQL is missing required row-level display columns: "
                    + ", ".join(f"[{col}]" for col in missing)
                    + ". Return one row per document with the document identifier, date, customer/entity, and amount columns from metadata."
                )
    if _sql_has_monetary_aggregate(sql):
        issues.append(
            "Query asks for document records, but SQL answers with a monetary aggregate. "
            f"Select or COUNT DISTINCT {table}.[{column}] and only include amount columns when explicitly requested."
        )
    return issues


def _extract_expression_columns(expression: str) -> set[str]:
    return {
        match.strip().lower()
        for match in re.findall(r"\[([^\]]+)\]", str(expression or ""))
        if match.strip()
    }


def _infer_business_term_requirements(text: str, schema_registry) -> list[dict[str, Any]]:
    if not schema_registry or not text:
        return []
    try:
        terms = schema_registry.get_business_terms() or {}
    except Exception:
        return []
    text_lc = re.sub(r"\s+", " ", str(text or "").lower())
    out: list[dict[str, Any]] = []
    for term, expression in terms.items():
        term_lc = re.sub(r"\s+", " ", str(term or "").strip().lower())
        if not term_lc or not expression:
            continue
        if re.search(rf"(?<![a-z0-9]){re.escape(term_lc)}(?![a-z0-9])", text_lc):
            cols = sorted(_extract_expression_columns(str(expression)))
            if cols:
                out.append({"term": term_lc, "expression": str(expression), "columns": cols})
    # Prefer longer/more specific terms and avoid duplicate column checks.
    out.sort(key=lambda item: len(item.get("term", "")), reverse=True)
    return out[:5]


def _business_term_issues(sql: str, expected: Dict[str, Any]) -> List[str]:
    requirements = expected.get("business_terms") or []
    if not requirements:
        return []
    sql_cols = {
        match.strip().lower()
        for match in re.findall(r"\[([^\]]+)\]", str(sql or ""))
        if match.strip()
    }
    issues: list[str] = []
    for req in requirements:
        cols = set(req.get("columns") or [])
        if not cols:
            continue
        missing = sorted(cols - sql_cols)
        # Allow compact equivalent for simple aliases without brackets.
        still_missing = []
        compact_sql = _normalize_identifier(sql)
        for col in missing:
            if _normalize_identifier(col) not in compact_sql:
                still_missing.append(col)
        if still_missing:
            issues.append(
                f"Query asks for business term '{req.get('term')}', but SQL does not use required metadata columns: "
                + ", ".join(f"[{col}]" for col in still_missing)
            )
    return issues


def _metric_has_metadata_definition(metric: Any, schema_registry) -> bool:
    metric_lc = str(metric or "").strip().lower()
    if not metric_lc:
        return True
    try:
        from schema.semantic_layer import METRIC_DEFINITIONS
        if metric_lc in METRIC_DEFINITIONS:
            return True
    except Exception:
        pass
    if not schema_registry or not hasattr(schema_registry, "get_business_terms"):
        return False
    try:
        terms = schema_registry.get_business_terms() or {}
    except Exception:
        return False
    return metric_lc in {
        re.sub(r"\s+", " ", str(term or "").strip().lower())
        for term in terms
        if str(term or "").strip()
    }


def _unresolved_metric_issues(expected: Dict[str, Any], schema_registry) -> List[str]:
    """Reject invented formulas for financial metrics missing from metadata.

    In production NL2SQL, ambiguous business measures such as profit, margin,
    cost-to-serve, and similar terms must come from the semantic layer or table
    metadata. If the metric has no definition, allowing the LLM to approximate
    it with sales totals produces confident but wrong answers.
    """
    metric = str(expected.get("metric") or "").strip().lower()
    metric_family = str(expected.get("metric_family") or "").strip().lower()
    if not metric or metric_family != "financial":
        return []
    if _metric_has_metadata_definition(metric, schema_registry):
        return []
    return [
        f"Query asks for financial metric '{metric}', but schema metadata has no business-term formula for it. "
        "Do not approximate this metric with sales, revenue, amount, or [Net Total]. "
        "Add a semantic business term/formula for this metric before generating SQL."
    ]


def validate_semantic_contract(
    sql: str,
    query_frame: Dict[str, Any],
    schema_registry,
    *,
    query_text: str = "",
    raw_query: str = "",
) -> SemanticContractResult:
    """Reject SQL that is safe syntactically but contradicts the active frame."""
    expected = build_expected_contract(
        query_frame,
        query_text=query_text,
        raw_query=raw_query,
        schema_registry=schema_registry,
    )
    if expected.get("document_type") and not expected.get("document_identifier"):
        document_identifier = _infer_document_identifier_from_sql(
            sql,
            expected.get("document_type"),
            schema_registry,
        )
        if document_identifier:
            expected["document_identifier"] = document_identifier
            document_row_columns = _infer_document_row_columns(document_identifier, schema_registry)
            if document_row_columns:
                expected["document_row_columns"] = document_row_columns
    issues = list(validate_sql(sql, schema_registry))
    from pipeline.sql_validator import ensure_safety
    if ensure_safety(sql, query_frame=query_frame) != sql:
        issues.append("SQL does not preserve the explicit requested row limit.")

    critic = CriticValidator(schema_registry)
    for warning in critic._check_query_frame_alignment(sql, expected):
        if warning.severity == "high":
            issues.append(warning.message)

    sql_lower = (sql or "").lower()
    if (
        expected.get("result_scope") == "all"
        and expected.get("limit") is None
        and str(expected.get("intent") or "").lower() not in {"top", "bottom"}
        and _outer_query_has_limit(sql)
    ):
        issues.append(
            "Query frame requires the full result set, but SQL adds an unrequested TOP/LIMIT."
        )

    if expected.get("tax_mode") != "excluding_gst" and _sql_subtracts_tax_from_sales(sql):
        issues.append(
            "Query frame does not request tax exclusion, but SQL subtracts GST/VAT from the sales amount. "
            "Use the normal sales total without GST/VAT subtraction unless tax_mode is excluding_gst."
        )

    if not expected.get("period_keyword") and _sql_has_unrequested_current_period_filter(sql):
        issues.append(
            "Query frame has no requested period, but SQL adds a current-month date filter. "
            "Remove the date filter unless the user explicitly asks for a time period."
        )

    if expected.get("comparison_period_keyword"):
        if not expected.get("period_keyword"):
            issues.append(
                "Query frame asks for a period comparison, but the active base period is missing."
            )
        elif not _sql_mentions_date_range(sql, str(expected.get("period_keyword"))):
            issues.append(
                "Query frame asks for a period comparison, but SQL does not preserve the active base period."
            )
        if not _sql_mentions_date_range(sql, str(expected.get("comparison_period_keyword"))):
            issues.append(
                "Query frame asks for a period comparison, but SQL does not include the comparison period."
            )

    issues.extend(_conversion_path_issues(sql, expected))
    issues.extend(_document_identifier_issues(sql, expected))
    issues.extend(_business_term_issues(sql, expected))
    issues.extend(_unresolved_metric_issues(expected, schema_registry))

    # Rank-reference guard: when result_scope == "prior_result" and the entity
    # value is a rank indicator ("no1", "first", "top one"), skip enforcing the
    # literal value. The NL2SQL resolves these to actual entity names from the
    # prior result — the contract must not second-guess that resolution.
    _RANK_ENTITY_PAT = re.compile(
        r'^(?:no\s*|number\s*|#)?(\d+)$|^(first|second|third|fourth|fifth|top one|the top)$',
        re.IGNORECASE,
    )
    _result_scope = expected.get("result_scope")
    for entity_type, value in (expected.get("entities") or {}).items():
        if isinstance(value, str) and value.strip():
            if _result_scope == "prior_result" and _RANK_ENTITY_PAT.match(value.strip()):
                continue
            normalized = re.sub(r"\s+", " ", value.strip().lower())
            if normalized not in re.sub(r"\s+", " ", sql_lower):
                issues.append(
                    f"Query frame requires {entity_type} '{value}', but SQL does not preserve that entity filter."
                )

    product_value = (expected.get("entities") or {}).get("product")
    if isinstance(product_value, str) and product_value.strip():
        uses_product_name = _sql_uses_table_column(sql, "V_InvoiceDetail", "Product Name")
        uses_product_code = _sql_uses_table_column(sql, "V_InvoiceDetail", "Product Code")
        if not (uses_product_name or uses_product_code):
            issues.append(
                "Query frame requires a product entity filter, but SQL does not use "
                "V_InvoiceDetail.[Product Name] or V_InvoiceDetail.[Product Code]. "
                "Product data lives in V_InvoiceDetail; do not filter Product Name on V_InvoiceHeader "
                "and do not drop the product filter during correction."
            )

    return SemanticContractResult(valid=not issues, issues=issues, expected=expected)
