"""
SQL Validator: Validates and sanitizes LLM-generated SQL.

Uses sqlglot for AST parsing and validation, checks against
the schema registry, and blocks dangerous patterns.
Provides a self-correction loop (1 retry) for invalid SQL.
"""

import re
from typing import Any, Dict, List, Tuple, Optional

import sqlglot
from sqlglot import exp

from utils.logger import log
from schema.schema_registry import SchemaRegistry


# Dangerous SQL patterns to block
_BLOCKED_PATTERNS = [
    r"\bXP_CMDSHELL\b",
    r"\bOPENROWSET\b",
    r"\bOPENQUERY\b",
    r"\bEXEC\s",
    r"\bEXECUTE\s",
    r"\bSP_\w+",
    r"\bINSERT\s+INTO\b",
    r"\bUPDATE\s+\w+\s+SET\b",
    r"\bDELETE\s+FROM\b",
    r"\bDROP\s+",
    r"\bALTER\s+",
    r"\bCREATE\s+",
    r"\bTRUNCATE\s+",
    r"\bGRANT\s+",
    r"\bREVOKE\s+",
    r"\bDBCC\b",
    r"\bSHUTDOWN\b",
    r"\bMERGE\s+INTO\b",
    r"\bWAITFOR\s+DELAY\b",
    r"\bBEGIN\s+TRAN\b",
    r"\bCOMMIT\b",
    r"\bROLLBACK\b",
    r"\bUSE\s+\w+",
    r"\bDECLARE\s+@",
    r"\bSET\s+@",
]

# Max rows safety cap
SAFETY_ROW_LIMIT = 1000


class SQLValidationError(Exception):
    """Raised when SQL validation fails after all retries."""
    def __init__(self, errors: List[str]):
        self.errors = errors
        super().__init__(f"SQL validation failed: {'; '.join(errors)}")


def validate_sql(sql: str, schema_registry: SchemaRegistry) -> List[str]:
    """
    Validate a SQL string against schema and safety rules.

    Returns a list of error strings. Empty list = valid.
    """
    errors = []

    if not sql or not sql.strip():
        return ["Empty SQL query"]

    # 1. Blocked pattern check (before parsing — catches even unparseable dangerous input)
    sql_upper = sql.upper()
    for pattern in _BLOCKED_PATTERNS:
        if re.search(pattern, sql_upper):
            errors.append(f"Blocked dangerous pattern: {pattern}")

    # 2. Parse with sqlglot (supports multi-statement SQL for multi-part queries)
    try:
        statements = sqlglot.parse(sql, dialect="tsql")
    except (sqlglot.errors.ParseError, sqlglot.errors.TokenError) as e:
        return [f"SQL syntax error: {e}"]

    if not statements:
        return ["Failed to parse SQL — no statements found"]

    for idx, tree in enumerate(statements, start=1):
        if not _is_select_query(tree):
            errors.append(f"Statement {idx}: only SELECT/CTE queries are allowed")
            continue
        cte_aliases: set[str] = set()
        cte_output_columns: dict[str, set[str]] = {}
        for cte in tree.find_all(exp.CTE):
            if hasattr(cte, "alias") and cte.alias:
                alias_name = str(cte.alias).strip().lower()
                cte_aliases.add(alias_name)
                cte_output_columns[alias_name] = _projected_column_names(cte.this)

        table_aliases: dict[str, str] = {}
        subquery_aliases: set[str] = set()
        subquery_output_columns: dict[str, set[str]] = {}
        for subq in tree.find_all(exp.Subquery):
            alias = getattr(subq, "alias", None)
            alias_name = ""
            if alias:
                alias_name = str(alias).strip().lower()
            elif hasattr(subq, "alias_or_name"):
                try:
                    alias_name = str(subq.alias_or_name).strip().lower()
                except Exception:
                    pass
            if alias_name:
                subquery_aliases.add(alias_name)
                subquery_output_columns[alias_name] = _projected_column_names(subq)
        for table_node in tree.find_all(exp.Table):
            table_name = table_node.name
            table_alias = getattr(table_node, "alias", None)
            alias_name = ""
            if table_alias:
                alias_name = getattr(table_alias, "name", "") or str(table_alias)
            elif hasattr(table_node, "alias_or_name"):
                try:
                    alias_name = str(table_node.alias_or_name)
                except Exception:
                    alias_name = ""
            if alias_name and table_name and alias_name.lower() != table_name.lower():
                table_aliases[alias_name.lower()] = table_name

            if table_name and table_name.lower() not in cte_aliases and not schema_registry.get_table(table_name):
                errors.append(f"Statement {idx}: unknown table/view: '{table_name}'")
        _check_group_by_consistency(tree, errors)

        select_aliases: set[str] = set()
        for select in tree.find_all(exp.Select):
            for expr in select.expressions or []:
                alias = getattr(expr, "alias", None)
                if alias:
                    select_aliases.add(str(alias).strip().lower())

        for col_node in tree.find_all(exp.Column):
            col_name = col_node.name
            if not col_name or col_name.lower() in ("rnk", "rn", "rownum", "rank"):
                continue
            if col_name.lower() in select_aliases:
                continue
            qualifier = (getattr(col_node, "table", "") or "").strip().lower()
            if qualifier:
                resolved_table = table_aliases.get(qualifier, qualifier)
                if resolved_table in cte_aliases:
                    allowed_cols = cte_output_columns.get(resolved_table) or set()
                    if allowed_cols and col_name.lower() not in allowed_cols:
                        errors.append(
                            f"Statement {idx}: unknown column '{col_name}' in CTE '{resolved_table}'"
                        )
                    continue
                if resolved_table in subquery_aliases:
                    allowed_cols = subquery_output_columns.get(resolved_table) or set()
                    if allowed_cols and col_name.lower() not in allowed_cols:
                        errors.append(
                            f"Statement {idx}: unknown column '{col_name}' in subquery '{resolved_table}'"
                        )
                    continue
                if schema_registry.get_table(resolved_table):
                    if not schema_registry.column_exists(col_name, resolved_table):
                        errors.append(
                            f"Statement {idx}: unknown column '{col_name}' in table '{resolved_table}'"
                        )
                else:
                    errors.append(
                        f"Statement {idx}: unknown table/alias '{resolved_table}' for column '{col_name}'"
                    )
                continue
            virtual_sources = _virtual_sources_in_column_scope(
                col_node, cte_output_columns, subquery_output_columns
            )
            if any(
                col_name.lower() in outputs
                for outputs in virtual_sources.values()
            ):
                continue
            if virtual_sources and not _scope_has_physical_table(col_node, cte_aliases):
                errors.append(
                    f"Statement {idx}: unknown column '{col_name}' in local CTE/subquery scope"
                )
                continue
            if not schema_registry.column_exists(col_name):
                errors.append(f"Statement {idx}: unknown column '{col_name}'")
    return errors


def _is_select_query(tree) -> bool:
    """Check if the parsed tree is a SELECT or CTE+SELECT."""
    return tree.__class__.__name__ in {"Select", "Union", "Intersect", "Except"}


def _projected_column_names(node) -> set[str]:
    """Return output column names projected by a SELECT/CTE/subquery."""
    names: set[str] = set()
    if not node:
        return names
    select_node = node if isinstance(node, exp.Select) else node.find(exp.Select)
    if not select_node:
        return names
    for expr in select_node.expressions or []:
        alias = getattr(expr, "alias", None)
        if alias:
            names.add(str(alias).strip().strip("[]").lower())
            continue
        try:
            alias_or_name = getattr(expr, "alias_or_name", None)
            if alias_or_name:
                names.add(str(alias_or_name).strip().strip("[]").lower())
                continue
        except Exception:
            pass
        if isinstance(expr, exp.Column) and expr.name:
            names.add(str(expr.name).strip().strip("[]").lower())
    return names


def _nearest_select(node):
    current = node
    while current is not None:
        if isinstance(current, exp.Select):
            return current
        current = getattr(current, "parent", None)
    return None


def _virtual_sources_in_column_scope(
    col_node,
    cte_output_columns: dict[str, set[str]],
    subquery_output_columns: dict[str, set[str]],
) -> dict[str, set[str]]:
    """Return only virtual sources visible in the column's nearest SELECT."""
    select = _nearest_select(col_node)
    if select is None:
        return {}
    visible: dict[str, set[str]] = {}
    for table in select.find_all(exp.Table):
        if _nearest_select(table) is not select:
            continue
        alias = str(getattr(table, "alias_or_name", "") or table.name).strip().lower()
        name = str(table.name or "").strip().lower()
        source = name if name in cte_output_columns else alias
        if source in cte_output_columns:
            visible[source] = cte_output_columns[source]
        elif source in subquery_output_columns:
            visible[source] = subquery_output_columns[source]
    for subquery in select.find_all(exp.Subquery):
        if _nearest_select(subquery) is not select:
            continue
        alias = str(getattr(subquery, "alias_or_name", "") or "").strip().lower()
        if alias in subquery_output_columns:
            visible[alias] = subquery_output_columns[alias]
    return visible


def _scope_has_physical_table(col_node, cte_aliases: set[str]) -> bool:
    select = _nearest_select(col_node)
    if select is None:
        return False
    for table in select.find_all(exp.Table):
        if _nearest_select(table) is select and str(table.name or "").lower() not in cte_aliases:
            return True
    return False


def _check_group_by_consistency(tree, errors: list) -> None:
    """Check that non-aggregated SELECT columns appear in GROUP BY when aggregates are used."""
    # Only check the outermost SELECT (not subqueries/CTEs)
    select_node = tree if isinstance(tree, exp.Select) else tree.find(exp.Select)
    if not select_node:
        return

    # Collect CTE alias names — they are virtual tables in the outer SELECT and
    # don't need to appear in GROUP BY (they represent already-computed result sets)
    cte_aliases: set = set()
    for cte in tree.find_all(exp.CTE):
        if hasattr(cte, "alias") and cte.alias:
            cte_aliases.add(str(cte.alias).upper())

    # Check if any SELECT expression uses an aggregate function
    has_aggregate = any(expr.find(exp.AggFunc) for expr in select_node.expressions)
    if not has_aggregate:
        return

    # Get GROUP BY column names
    group_by = select_node.args.get("group")
    group_cols: set = set()
    if group_by:
        for g in group_by.expressions:
            if isinstance(g, exp.Alias):
                errors.append(
                    f"GROUP BY uses alias '{g.alias}' â€” T-SQL requires the underlying column/expression."
                )
                continue
            # Handles bare columns and wrapped expressions like CAST(col AS DATE)
            for col in g.find_all(exp.Column):
                group_cols.add(col.name.upper())

    # Check each SELECT expression that is NOT an aggregate or window function
    for expr in select_node.expressions:
        # Aggregates are fine — they collapse multiple rows into one value
        if expr.find(exp.AggFunc):
            continue
        # Window functions (ROW_NUMBER() OVER ...) operate over rows independently
        # of GROUP BY and are always valid alongside aggregates in T-SQL
        if expr.find(exp.Window):
            continue
        # Columns inside a subquery within the SELECT list reference the subquery's
        # own scope, not the outer GROUP BY — collect their ids to skip them
        subquery_col_ids = {
            id(c)
            for subq in expr.find_all(exp.Subquery)
            for c in subq.find_all(exp.Column)
        }
        for col in expr.find_all(exp.Column):
            if id(col) in subquery_col_ids:
                continue
            if col.name.upper() in cte_aliases:
                continue
            if col.name.upper() not in group_cols:
                errors.append(
                    f"Column '{col.name}' is in SELECT with aggregates but missing from GROUP BY"
                )


def _is_aggregate_only(sql: str) -> bool:
    """Return True if the query is a pure aggregate (no GROUP BY) that returns a single row."""
    upper = sql.upper()
    # Must have an aggregate function
    has_agg = bool(re.search(r'\b(COUNT|SUM|AVG|MIN|MAX)\s*\(', upper))
    # Must NOT have GROUP BY (which could return many rows)
    has_group_by = bool(re.search(r'\bGROUP\s+BY\b', upper))
    return has_agg and not has_group_by


def is_sql_usable(sql: str) -> bool:
    """Quick check: does this string look like actual SQL, not LLM prose?

    Returns False if empty, doesn't start with SELECT/WITH, or contains
    tell-tale LLM explanation phrases.
    """
    if not sql or not sql.strip():
        return False
    upper = sql.strip().upper()
    if not (upper.startswith("SELECT") or upper.startswith("WITH")):
        return False
    lower_100 = sql.strip()[:100].lower()
    for pattern in ["the error", "error message", "i cannot", "i can't", "here is", "note:"]:
        if pattern in lower_100:
            return False
    return True




def _find_outer_select_start(sql: str) -> int:
    """Return the index of the top-level SELECT, ignoring CTE/subquery SELECTs."""
    text = sql or ""
    depth = 0
    in_single = False
    in_bracket = False
    i = 0
    while i < len(text):
        ch = text[i]
        if in_single:
            if ch == "'" and i + 1 < len(text) and text[i + 1] == "'":
                i += 2
                continue
            if ch == "'":
                in_single = False
            i += 1
            continue
        if in_bracket:
            if ch == "]":
                in_bracket = False
            i += 1
            continue
        if ch == "'":
            in_single = True
            i += 1
            continue
        if ch == "[":
            in_bracket = True
            i += 1
            continue
        if ch == "(":
            depth += 1
            i += 1
            continue
        if ch == ")":
            depth = max(0, depth - 1)
            i += 1
            continue
        if depth == 0 and text[i:i + 6].upper() == "SELECT":
            before = text[i - 1] if i > 0 else " "
            after = text[i + 6] if i + 6 < len(text) else " "
            if not (before.isalnum() or before == "_") and not (after.isalnum() or after == "_"):
                return i
        i += 1
    return -1


def _outer_select_has_cap(sql: str) -> bool:
    """Check whether the outer SELECT has TOP/OFFSET/FETCH/LIMIT."""
    idx = _find_outer_select_start(sql)
    if idx < 0:
        return False
    segment = sql[idx:]
    after_select = segment[6:].lstrip()
    after_select = re.sub(r"(?i)^DISTINCT\s+", "", after_select).lstrip()
    if re.match(r"(?i)^TOP\s+\(?\d+\)?\b", after_select):
        return True
    return bool(re.search(r"(?i)\b(OFFSET\s+\d+|FETCH\s+(?:NEXT|FIRST)\s+\d+|LIMIT\s+\d+)\b", segment))


def _has_top_clause(tree) -> bool:
    """Check if the outer query has a row cap."""
    return _outer_select_has_cap(tree.sql(dialect="tsql"))


def _inject_top(sql: str, limit: int) -> str:
    """Inject TOP N into a SELECT query if not already present."""
    if _outer_select_has_cap(sql):
        return sql
    idx = _find_outer_select_start(sql)
    if idx < 0:
        return sql
    insert_at = idx + len("SELECT")
    rest = sql[insert_at:]
    distinct_match = re.match(r"(\s+DISTINCT\b)", rest, re.IGNORECASE)
    if distinct_match:
        insert_at += len(distinct_match.group(1))
    return sql[:insert_at] + f" TOP {limit}" + sql[insert_at:]



def _should_cap_statement(tree) -> bool:
    if not _is_select_query(tree) or _has_top_clause(tree):
        return False
    select_node = tree if isinstance(tree, exp.Select) else tree.find(exp.Select)
    if not select_node or select_node.args.get("group"):
        return False
    if any(expr.find(exp.AggFunc) for expr in (select_node.expressions or [])):
        return False
    return True


def _explicit_requested_limit(
    user_query: Optional[str],
    query_frame: Optional[Dict[str, Any]],
) -> Optional[int]:
    """Return only a user-requested row limit; never invent a default."""
    frame_limit = (query_frame or {}).get("limit")
    try:
        if frame_limit is not None and int(frame_limit) > 0:
            return int(frame_limit)
    except (TypeError, ValueError):
        pass

    try:
        from pipeline.query_frame import infer_requested_limit

        return infer_requested_limit(user_query or "")
    except Exception:
        match = re.search(r"\btop\s+(\d+)\b", user_query or "", re.IGNORECASE)
        return int(match.group(1)) if match else None


def ensure_safety(
    sql: str,
    user_query: Optional[str] = None,
    query_frame: Optional[Dict[str, Any]] = None,
) -> str:
    """Apply only explicit user-requested TOP limits.

    Ordinary broad queries and explicit "all" queries remain uncapped. SQL
    validation still enforces read-only SELECT/CTE execution.
    """
    try:
        statements = sqlglot.parse(sql, dialect="tsql")
    except Exception:
        return sql
    if not statements:
        return sql

    limit = _explicit_requested_limit(user_query, query_frame)
    if limit is None:
        return sql

    out = []
    changed = False
    for stmt in statements:
        stmt_sql = stmt.sql(dialect="tsql")
        if _should_cap_statement(stmt):
            capped = _inject_top(stmt_sql, limit)
            if capped != stmt_sql:
                stmt_sql = capped
                changed = True
        out.append(stmt_sql)
    return ";\n".join(out) if changed else sql


def generate_with_validation(
    nl2sql_generator,
    query: str,
    resolved_entities: dict = None,
    session_context: dict = None,
    schema_registry: SchemaRegistry = None,
    max_retries: int = 1,
) -> Tuple[str, list]:
    """
    Generate SQL with validation and self-correction.

    Returns (validated_sql, selected_tables).
    Raises SQLValidationError if validation fails after retries.
    """
    # First attempt
    sql, selected_tables, _ = nl2sql_generator.generate(
        query, resolved_entities, session_context
    )

    errors = validate_sql(sql, schema_registry)

    # Handle empty generation separately — regenerate instead of correct
    if errors == ["Empty SQL query"] and max_retries > 0:
        log.warning("SQL generation returned empty. Attempting regeneration with schema context...")
        schema_ddl = schema_registry.format_ddl(selected_tables)
        sql = nl2sql_generator.regenerate(query, schema_ddl)
        errors = validate_sql(sql, schema_registry)
        if not errors:
            log.info("SQL regeneration succeeded")
            sql = ensure_safety(sql, query)
            return sql, selected_tables
        log.warning("SQL regeneration still has errors: %s", errors)
        # Fall through to correction below if regenerated SQL has non-empty errors

    # Retry chain: auto-fix → correct (single pass — regenerate disabled to cap token cost)
    if errors and max_retries > 0:
        # --- Attempt 0: deterministic auto-fix (no LLM, ~0ms) ---
        from pipeline.sql_auto_fixer import auto_fix_sql
        auto_fixed = auto_fix_sql(sql, errors, schema_registry)
        if auto_fixed:
            fix_errors = validate_sql(auto_fixed, schema_registry)
            if not fix_errors:
                log.info("SQL auto-fix succeeded (no LLM needed)")
                sql = ensure_safety(auto_fixed, query)
                return sql, selected_tables
            else:
                log.warning("Auto-fix produced SQL with new errors: %s", fix_errors)
                sql = auto_fixed  # use partially-fixed SQL for LLM correction
                errors = fix_errors

        schema_ddl = schema_registry.format_ddl(selected_tables)

        # --- Attempt 1: correct ---
        log.warning("SQL validation failed: %s. Attempting correction...", errors)
        corrected_sql = nl2sql_generator.correct(sql, errors, query, schema_ddl)

        if is_sql_usable(corrected_sql):
            corr_errors = validate_sql(corrected_sql, schema_registry)
            if not corr_errors:
                log.info("SQL self-correction succeeded")
                sql = corrected_sql
                errors = []
            else:
                log.warning("Corrected SQL has validation errors: %s", corr_errors)
        else:
            log.warning("Correction returned unusable output")

        # Attempts 2+3 (regenerate + re-correct) disabled — regenerate() injects full
        # DDL unconditionally (~7k+ tokens). If correct() failed, surface the error.

    if errors:
        raise SQLValidationError(errors)

    # Semantic check: ordinal queries (second, third, Nth) must use DENSE_RANK/ROW_NUMBER
    sql = _fix_ordinal_query_if_needed(sql, query, selected_tables, nl2sql_generator, schema_registry)

    # Wrap aggregates with ISNULL(..., 0) so empty results show 0 instead of NULL
    from pipeline.sql_auto_fixer import wrap_aggregates_with_isnull, fix_union_this_period_dates
    sql = wrap_aggregates_with_isnull(sql)
    sql = fix_union_this_period_dates(sql)

    # Apply safety measures
    sql = ensure_safety(sql, query)

    final_errors = validate_sql(sql, schema_registry)
    if final_errors:
        raise SQLValidationError(final_errors)

    return sql, selected_tables


# Pattern to detect ordinal/Nth queries
_ORDINAL_PATTERN = re.compile(
    r'\b(second|third|fourth|fifth|2nd|3rd|4th|5th|\d+(?:st|nd|rd|th))\b',
    re.IGNORECASE,
)


def _fix_ordinal_query_if_needed(sql, query, selected_tables, nl2sql_generator, schema_registry):
    """If query asks for Nth rank but SQL uses TOP instead of DENSE_RANK, correct it."""
    if not _ORDINAL_PATTERN.search(query):
        return sql
    try:
        from pipeline.query_frame import _infer_rank_position
        from pipeline.critic_validator import _sql_satisfies_rank_position

        rank_position = _infer_rank_position(query) or 0
        if rank_position <= 1:
            return sql
        if _sql_satisfies_rank_position(sql, rank_position):
            return sql
    except Exception:
        pass
    sql_upper = sql.upper()
    if 'DENSE_RANK' in sql_upper or 'ROW_NUMBER' in sql_upper:
        return sql  # Already correct
    if 'TOP' not in sql_upper:
        return sql  # Not a ranking query at all

    log.warning("Ordinal query detected but SQL uses TOP instead of DENSE_RANK. Correcting...")
    schema_ddl = schema_registry.format_ddl(selected_tables)
    corrected = nl2sql_generator.correct(
        sql,
        ["Query asks for a specific rank position (e.g. second, third) but SQL uses TOP instead of DENSE_RANK(). "
         "Use WITH CTE + DENSE_RANK() OVER (ORDER BY ...) and filter WHERE rnk = N in outer query."],
        query,
        schema_ddl,
        force_schema=True,
    )
    errors = validate_sql(corrected, schema_registry)
    if not errors:
        log.info("Ordinal query correction succeeded")
        return corrected
    log.warning("Ordinal query correction failed, using original SQL")
    return sql
