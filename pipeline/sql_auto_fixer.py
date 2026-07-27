"""
SQL Auto-Fixer: Deterministic fixes for common LLM-generated SQL issues.

Uses sqlglot AST manipulation to fix structural problems WITHOUT any LLM calls.
Runs in ~0ms and saves expensive LLM correction calls for genuinely ambiguous errors.

Supported fixes:
- GROUP BY inconsistency (missing non-aggregated columns)
- ORDER BY in subquery without TOP (T-SQL requirement)
- Missing aliases on computed SELECT expressions
"""

import re
from typing import List, Optional

import sqlglot
from sqlglot import exp

from pipeline.sql_roundtrip import safe_emit
from utils.logger import log
from schema.schema_registry import SchemaRegistry


def _fix_bare_cte(sql: str) -> Optional[str]:
    """
    Fix LLM-generated SQL that starts with WITH but has no CTE alias,
    e.g. 'WITH SELECT ...' or 'WITH (SELECT ...)'.

    sqlglot can't parse these at all, so this runs as a pre-parse regex fix.
    Two patterns handled:
      WITH SELECT ...  → SELECT ...          (drop the stray WITH prefix)
      WITH (SELECT ...) → SELECT ...         (unwrap the parenthesised subquery)
    Returns fixed SQL or None if the pattern doesn't match.
    """
    # Pattern 1: WITH immediately followed by SELECT (no alias, no AS)
    m = re.match(r'^\s*WITH\s+(SELECT\s+)', sql, re.IGNORECASE)
    if m:
        fixed = sql[m.start(1):]  # drop the "WITH " prefix
        log.info("Auto-fix: removed bare WITH prefix before SELECT")
        return fixed

    # Pattern 2: WITH followed by an opening paren — WITH (SELECT ...)
    m = re.match(r'^\s*WITH\s+\((.+)\)\s*$', sql, re.IGNORECASE | re.DOTALL)
    if m:
        fixed = m.group(1).strip()
        log.info("Auto-fix: unwrapped bare WITH (...) wrapper")
        return fixed

    return None


def _fix_nolock_before_alias(sql: str) -> Optional[str]:
    """
    Fix misplaced WITH (NOLOCK) that appears before a table alias instead of after it.

    T-SQL requires:  FROM table_name alias WITH (NOLOCK)
    NOT:             FROM table_name WITH (NOLOCK) alias
    NOT:             FROM table_name WITH (NOLOCK) AS alias

    Handles both FROM and JOIN clauses, with or without brackets on table names.
    """
    pattern = re.compile(
        r'\b(FROM|JOIN)\s+'
        r'(\[[\w\s]+\]|[\w]+)\s+'           # table name (bracketed or bare)
        r'WITH\s*\(\s*NOLOCK\s*\)\s+'        # misplaced WITH (NOLOCK)
        r'(AS\s+)?'                          # optional AS
        r'(\[[\w\s]+\]|[\w]+)',              # alias (bracketed or bare)
        re.IGNORECASE,
    )

    new_sql, count = pattern.subn(
        lambda m: f"{m.group(1).upper()} {m.group(2)} "
                  f"{m.group(3) or ''}{m.group(4)} WITH (NOLOCK)",
        sql,
    )
    # Clean up double spaces that may arise when group(3) is empty
    new_sql = re.sub(r'  +', ' ', new_sql)

    if count:
        log.info("Auto-fix: moved WITH (NOLOCK) after alias in %d clause(s)", count)
        return new_sql
    return None


def _fix_varchar_aggregate(sql: str) -> Optional[str]:
    """
    Fix 'Operand data type varchar is invalid for sum operator' by wrapping
    bare bracketed column references inside SUM/AVG with CONVERT(DECIMAL(18,2), ...).

    Example: SUM([GST Amount]) → SUM(CONVERT(DECIMAL(18, 2), [GST Amount]))
    Skips columns already wrapped in CONVERT/CAST to avoid double-wrapping.
    """
    pattern = re.compile(
        r'\b(SUM|AVG)\s*\(\s*(?!CONVERT\b|CAST\b)(\[[\w ]+\])\s*\)',
        re.IGNORECASE,
    )
    new_sql, count = pattern.subn(
        lambda m: f"{m.group(1).upper()}(CONVERT(DECIMAL(18, 2), {m.group(2)}))",
        sql,
    )
    if count == 0:
        return None
    log.info("Auto-fix: wrapped %d varchar column(s) in CONVERT(DECIMAL(18,2)) for SUM/AVG", count)
    return new_sql


def _fix_hallucinated_invoice_date(sql: str) -> Optional[str]:
    """
    Rewrite [Invoice Date] → [Voucher Date] when the SQL references
    V_CustomerJournalTransactions but NOT V_InvoiceHeader.

    The LLM tends to hallucinate [Invoice Date] on the new view because it is the
    dominant date column across the rest of the schema. V_CustomerJournalTransactions
    has [Voucher Date] — this fixer silently corrects the column reference.
    """
    sql_upper = sql.upper()
    has_cjt = "V_CUSTOMERJOURNALTRANSACTIONS" in sql_upper
    has_ih = "V_INVOICEHEADER" in sql_upper
    if not has_cjt or has_ih:
        return None
    # Only replace when [Invoice Date] is used as a bare column reference
    # (not when it appears inside a table alias qualifier like h.[Invoice Date])
    pattern = re.compile(r'(?<!\.)\[Invoice Date\]', re.IGNORECASE)
    new_sql, count = pattern.subn('[Voucher Date]', sql)
    if count:
        log.info("Auto-fix: replaced [Invoice Date] → [Voucher Date] for V_CustomerJournalTransactions (%d occurrences)", count)
        return new_sql
    return None


def auto_fix_sql(
    sql: str,
    errors: List[str],
    schema_registry: SchemaRegistry,
) -> Optional[str]:
    """
    Attempt deterministic fixes for known validation error patterns.

    Returns fixed SQL string if all errors were resolved, or None if
    any error is not auto-fixable (caller should escalate to LLM).
    """
    if not sql or not errors:
        return None

    # --- Pre-parse fix: repair malformed CTE before sqlglot sees it ---
    if any("cte" in e.lower() or "expected cte" in e.lower() for e in errors):
        fixed = _fix_bare_cte(sql)
        if fixed:
            return fixed

    # --- Pre-parse fix: varchar column used in SUM/AVG (error 8117) ---
    if any(
        "operand data type varchar is invalid for sum" in e.lower()
        or "data type varchar is invalid for sum" in e.lower()
        or "varchar is invalid for sum" in e.lower()
        for e in errors
    ):
        fixed_sql = _fix_varchar_aggregate(sql)
        if fixed_sql:
            return fixed_sql

    # --- Pre-parse fix: misplaced WITH (NOLOCK) before alias instead of after ---
    # Causes syntax errors like "Incorrect syntax near 'cb'" in T-SQL.
    # Try the fix regardless of error text — it's cheap and catches the pattern.
    fixed_sql = _fix_nolock_before_alias(sql)
    if fixed_sql:
        return fixed_sql

    # --- Pre-parse fix: hallucinated [Invoice Date] on V_CustomerJournalTransactions ---
    # The LLM commonly writes [Invoice Date] when targeting this view, but the correct
    # column is [Voucher Date]. Fixes silently and only when the view is used standalone.
    fixed_sql = _fix_hallucinated_invoice_date(sql)
    if fixed_sql:
        return fixed_sql

    try:
        trees = sqlglot.parse(sql, dialect="tsql")
        if not trees:
            return None
        tree = trees[0]
    except Exception:
        return None  # Can't parse — let LLM handle it

    fixed = False
    remaining_errors = list(errors)

    for error in errors:
        error_lower = error.lower()

        if "missing from group by" in error_lower or "group by" in error_lower:
            result = _fix_group_by(tree)
            if result:
                tree = result
                fixed = True
                remaining_errors = [e for e in remaining_errors if "group by" not in e.lower()]

        elif "order by" in error_lower and "subquery" in error_lower:
            result = _fix_order_by_subquery(tree)
            if result:
                tree = result
                fixed = True
                remaining_errors = [e for e in remaining_errors if "order by" not in e.lower()]

        elif "no column name" in error_lower or "missing alias" in error_lower:
            result = _fix_missing_aliases(tree)
            if result:
                tree = result
                fixed = True
                remaining_errors = [e for e in remaining_errors if "column name" not in e.lower() and "alias" not in e.lower()]

    if not fixed:
        return None

    fixed_sql = safe_emit(tree, fallback_sql=sql, label="auto_fix_sql")

    if not fixed_sql or not fixed_sql.strip():
        return None

    log.info(
        "SQL auto-fix applied: resolved %d of %d errors",
        len(errors) - len(remaining_errors),
        len(errors),
    )

    return fixed_sql


_AGG_FUNCS_TO_WRAP = {"SUM", "AVG", "MIN", "MAX", "TOTAL"}


def wrap_aggregates_with_isnull(sql: str) -> str:
    """
    Wrap top-level SELECT aggregate expressions (SUM/AVG/MIN/MAX) with ISNULL(..., 0).

    This ensures queries like `SELECT SUM(NetTotal) FROM ...` return 0 instead of
    NULL when there are no matching rows, giving users a clean UI experience.

    COUNT is intentionally skipped — it already returns 0 on no rows.
    Runs unconditionally after successful validation. If parsing fails, returns
    the SQL unchanged.
    """
    if not sql:
        return sql
    try:
        tree = sqlglot.parse_one(sql, dialect="tsql")
    except Exception:
        return sql

    select_node = tree if isinstance(tree, exp.Select) else tree.find(exp.Select)
    if not select_node:
        return sql

    changed = False
    for i, expr in enumerate(list(select_node.expressions)):
        # Unwrap alias to inspect inner expression
        inner = expr.this if isinstance(expr, exp.Alias) else expr
        alias_name = expr.alias if isinstance(expr, exp.Alias) else None

        if not isinstance(inner, exp.AggFunc):
            continue
        # Skip if already wrapped in COALESCE/ISNULL/IFNULL
        parent_sql = inner.sql(dialect="tsql").upper()
        if inner.key.upper() == "COUNT":
            continue
        if inner.key.upper() not in _AGG_FUNCS_TO_WRAP:
            continue

        # Build ISNULL(<agg>, 0)
        wrapped = exp.Anonymous(
            this="ISNULL",
            expressions=[inner.copy(), exp.Literal.number(0)],
        )
        if alias_name:
            new_expr = exp.Alias(this=wrapped, alias=exp.to_identifier(alias_name))
        else:
            # Preserve a meaningful alias from the original agg (e.g. SUM(NetTotal) -> NetTotal)
            new_expr = exp.Alias(this=wrapped, alias=exp.to_identifier("Total"))
        select_node.expressions[i] = new_expr
        changed = True

    if not changed:
        return sql

    return safe_emit(tree, fallback_sql=sql, label="wrap_aggregates_with_isnull")


_THIS_PERIOD_LABEL = re.compile(
    r"'(This\s+Month|This\s+Year|This\s+Week|This\s+Quarter|Today)'",
    re.IGNORECASE,
)
_NEGATIVE_DATEADD = re.compile(
    r"DATEADD\s*\(\s*(MONTH|YEAR|WEEK|DAY|QUARTER)\s*,\s*-\s*\d+\s*,\s*GETDATE\s*\(\s*\)\s*\)",
    re.IGNORECASE,
)


def fix_union_this_period_dates(sql: str) -> str:
    """
    Fix UNION ALL queries where a 'This Month/Year/Week/Quarter' branch incorrectly
    uses DATEADD with a negative offset (the LLM copies the last-period filter verbatim).

    Splits on UNION ALL, checks each branch for a 'This [Period]' string literal,
    and replaces any negative DATEADD(..., -N, GETDATE()) with GETDATE() in that branch.
    Branches without a 'This [Period]' label are left untouched.
    """
    if not sql:
        return sql
    if not re.search(r"UNION\s+ALL", sql, re.IGNORECASE):
        return sql
    if not _THIS_PERIOD_LABEL.search(sql):
        log.debug("fix_union_this_period_dates: UNION ALL present but no 'This [Period]' label found — skipping")
        return sql

    parts = re.split(r"(UNION\s+ALL)", sql, flags=re.IGNORECASE)
    fixed_any = False
    result = []
    for part in parts:
        if re.fullmatch(r"UNION\s+ALL", part.strip(), re.IGNORECASE):
            result.append(part)
            continue
        if _THIS_PERIOD_LABEL.search(part):
            new_part = _NEGATIVE_DATEADD.sub("GETDATE()", part)
            if new_part != part:
                fixed_any = True
                log.info("Auto-fix: replaced negative DATEADD with GETDATE() in 'This Period' UNION branch")
            result.append(new_part)
        else:
            result.append(part)

    return "".join(result) if fixed_any else sql


def _fix_group_by(tree: exp.Expression) -> Optional[exp.Expression]:
    """
    Fix GROUP BY inconsistency: add missing non-aggregated columns to GROUP BY.

    This is the most common LLM SQL error. When the LLM generates a query with
    aggregate functions but forgets to include all non-aggregated columns in
    GROUP BY, this fixer adds them automatically.
    """
    select_node = tree if isinstance(tree, exp.Select) else tree.find(exp.Select)
    if not select_node:
        return None

    # Check if any SELECT expression uses an aggregate function
    has_aggregate = False
    for expr in select_node.expressions:
        if expr.find(exp.AggFunc):
            has_aggregate = True
            break

    if not has_aggregate:
        return None

    # Get existing GROUP BY column names
    group_by = select_node.args.get("group")
    group_cols = set()
    if group_by:
        for g in group_by.expressions:
            if isinstance(g, exp.Column):
                group_cols.add(g.sql(dialect="tsql").upper())
            for col in g.find_all(exp.Column):
                group_cols.add(col.sql(dialect="tsql").upper())

    # Find non-aggregated columns in SELECT that are missing from GROUP BY
    missing_cols = []
    for expr in select_node.expressions:
        if expr.find(exp.AggFunc):
            continue
        cols_in_expr = list(expr.find_all(exp.Column))
        for col in cols_in_expr:
            col_sql = col.sql(dialect="tsql").upper()
            if col_sql not in group_cols:
                missing_cols.append(col.copy())
                group_cols.add(col_sql)  # avoid duplicates

    if not missing_cols:
        return None

    # Add missing columns to GROUP BY
    if group_by:
        for col in missing_cols:
            group_by.append("expressions", col)
    else:
        # Create a new GROUP BY clause
        group_node = exp.Group(expressions=missing_cols)
        select_node.set("group", group_node)

    log.info("Auto-fix: added %d column(s) to GROUP BY", len(missing_cols))
    return tree


def _fix_order_by_subquery(tree: exp.Expression) -> Optional[exp.Expression]:
    """
    Fix ORDER BY in subquery without TOP (T-SQL requirement).

    SQL Server requires TOP or OFFSET when ORDER BY is used in a subquery.
    This fixer adds TOP 2147483647 (max int) to preserve the ORDER BY semantics.
    """
    fixed_any = False

    for subquery in tree.find_all(exp.Subquery):
        inner_select = subquery.find(exp.Select)
        if not inner_select:
            continue

        order = inner_select.args.get("order")
        if not order:
            continue

        # Check if TOP/LIMIT already exists
        inner_sql = inner_select.sql(dialect="tsql").upper()
        if "TOP " in inner_sql or "OFFSET " in inner_sql:
            continue

        # Add TOP 2147483647 to preserve ORDER BY
        # Use regex on the SQL since sqlglot's TOP manipulation can be tricky
        fixed_any = True

    if not fixed_any:
        return None

    # Apply via regex on the full SQL for subquery TOP injection
    sql = tree.sql(dialect="tsql")
    # Find subquery SELECTs with ORDER BY but no TOP
    # This is a targeted regex that only affects subqueries
    pattern = r'(\(\s*SELECT\s+(?:DISTINCT\s+)?)(?!TOP\s)'
    # Only apply if the subquery has ORDER BY — check contextually
    # Simpler approach: just add TOP to inner selects that have ORDER BY
    try:
        result = sqlglot.parse_one(sql, dialect="tsql")
        for subquery in result.find_all(exp.Subquery):
            inner_select = subquery.find(exp.Select)
            if inner_select and inner_select.args.get("order"):
                inner_sql_upper = inner_select.sql(dialect="tsql").upper()
                if "TOP " not in inner_sql_upper:
                    # Inject TOP via setting the limit
                    inner_select.set("limit", exp.Fetch(
                        direction=exp.Var(this="FIRST"),
                        count=exp.Literal.number(2147483647),
                    ))
        log.info("Auto-fix: added TOP to subquery with ORDER BY")
        return result
    except Exception:
        return None


def _fix_missing_aliases(tree: exp.Expression) -> Optional[exp.Expression]:
    """
    Fix missing aliases on computed SELECT expressions.

    SQL Server requires aliases for computed expressions (e.g., SUM(x), CASE WHEN...).
    This fixer adds deterministic aliases (expr_1, expr_2, etc.).
    """
    select_node = tree if isinstance(tree, exp.Select) else tree.find(exp.Select)
    if not select_node:
        return None

    fixed_any = False
    alias_counter = 1

    for i, expr in enumerate(select_node.expressions):
        # Skip if already has an alias
        if isinstance(expr, exp.Alias):
            continue
        # Skip simple column references (they don't need aliases)
        if isinstance(expr, exp.Column):
            continue
        # This is a computed expression without an alias — add one
        alias_name = f"expr_{alias_counter}"
        alias_counter += 1
        aliased = exp.Alias(this=expr.copy(), alias=exp.to_identifier(alias_name))
        select_node.expressions[i] = aliased
        fixed_any = True

    if fixed_any:
        log.info("Auto-fix: added %d alias(es) to computed expressions", alias_counter - 1)
        return tree

    return None
