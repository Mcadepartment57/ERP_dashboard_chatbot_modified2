"""
NL2SQL Business Rules Engine.

Applies domain-specific rules to LLM-generated SQL by manipulating
the sqlglot AST. Replaces the old QueryPlan-based business_rules.py.

Rules:
1. PendingPaymentFilter: balance/outstanding queries → balance_col > 0
2. CustomerTypeFilter: customer queries → customer_type_col IN ('Customer','Both')

Column names are read from schema_registry (metadata.json column_roles),
not hardcoded.
"""

import re
from typing import Optional, Dict, List

import sqlglot
from sqlglot import exp

from utils.logger import log


# Module-level column name cache — populated via configure() from metadata.json.
# These remain None until configure() is called; callers must ensure configuration
# happens at startup. No hardcoded fallbacks — metadata.json is the source of truth.
_balance_col: Optional[str] = None
_net_total_col: Optional[str] = None
_vat_amount_col: Optional[str] = None   # VAT Amount column (maps to GST/VAT queries)
_customer_type_col: Optional[str] = None
_customer_name_col: Optional[str] = None
_date_col: Optional[str] = None
_schema_registry = None
_entity_columns: Dict[str, str] = {}
_dimension_columns: List[str] = []  # dimension columns for grouping

# Per-table date-column map built from metadata.json column_roles at startup.
# Keys are UPPER-CASED table names; values are the date column name.
# Example: {"V_INVOICEHEADER": "Invoice Date", "V_JOURNALTRANSACTIONS": "Voucher Date", ...}
# Used by _resolve_date_col_for_sql() — add a new view to metadata.json with
# column_roles.date_column and no code change is needed here.
_table_date_col_map: Dict[str, str] = {}

# Invoice views always take date-column priority when mixed with other views.
_INVOICE_VIEWS_UPPER = frozenset({"V_INVOICEHEADER", "V_INVOICEDETAIL"})


def _resolve_date_col_for_sql(sql_upper: str) -> str:
    """Dynamically pick the correct date column for date-filter injection.

    Reads ``_table_date_col_map`` (built from metadata.json column_roles at
    startup) so any new view added to metadata.json with a ``date_column``
    defined in its ``column_roles`` is automatically handled — zero code
    changes needed here.

    Priority:
      1. Invoice views (V_InvoiceHeader / V_InvoiceDetail) always win when
         present in the SQL, regardless of what other views are also used.
      2. Otherwise scan ``_table_date_col_map`` for any registered view
         present in the SQL and return its date column.
      3. Final fallback: ``_date_col`` (Invoice Date — the global default).
    """
    # Invoice views define the global default and always win when present.
    if any(v in sql_upper for v in _INVOICE_VIEWS_UPPER):
        return _date_col or ""

    # Dynamic registry lookup — works for any view in metadata.json.
    if _table_date_col_map:
        for table_upper, date_col in _table_date_col_map.items():
            if table_upper in _INVOICE_VIEWS_UPPER:
                continue  # already handled above
            if table_upper in sql_upper and date_col:
                return date_col

    # Global fallback: only when SQL also references a table that has a
    # registered date column in _table_date_col_map.  If no referenced table
    # has a date column, return "" so callers don't inject an invalid filter.
    if _table_date_col_map:
        for table_upper in _table_date_col_map:
            if table_upper in sql_upper:
                return _date_col or ""
    return ""


def _q(name: str) -> str:
    """Wrap a column name in [brackets] if it contains spaces or non-identifier chars."""
    if not name:
        return name
    return f"[{name}]" if (" " in name or not name.isidentifier()) else name


# Keywords that signal the user wants VAT/GST excluded from a sales metric.
_EXCLUDE_GST_KEYWORDS = frozenset([
    "excluding gst", "excluding vat", "excluding tax",
    "ex gst", "ex-gst", "ex vat", "ex-vat",
    "excl gst", "excl vat", "excl. gst", "excl. vat",
    "without gst", "without vat", "without tax",
    "net of gst", "net of vat", "net of tax",
    "before gst", "before vat", "before tax",
])

# Column names that may hold the VAT/GST amount, in priority order.
_VAT_COLUMN_CANDIDATES = ["VAT Amount", "GST Amount", "Tax Amount", "VATAmount", "GSTAmount"]


def _discover_vat_amount_col(schema_registry) -> Optional[str]:
    """Return the canonical VAT/GST amount column name from the schema, or None."""
    try:
        for tbl in ("V_InvoiceHeader", "V_QuotationHeader", "V_InquiryHeader"):
            cols = schema_registry.get_columns(tbl) if hasattr(schema_registry, "get_columns") else []
            for candidate in _VAT_COLUMN_CANDIDATES:
                for col in cols:
                    col_name = getattr(col, "name", col) if not isinstance(col, str) else col
                    if col_name.lower() == candidate.lower():
                        return col_name
        # Fallback: scan all tables
        for candidate in _VAT_COLUMN_CANDIDATES:
            try:
                info = schema_registry.resolve_column(candidate)
                if info:
                    return candidate
            except Exception:
                pass
    except Exception:
        pass
    return None


def _resolve_tax_amount_col(tree, query_lower: str, company_country: str = "") -> Optional[str]:
    """Resolve the tax amount column for this request and its referenced tables.

    Some ERP views expose both GST and VAT display columns even though both are
    derived from the same physical source. The company country and the user's
    explicit tax wording determine which semantic column contains values.
    """
    explicit_gst = "gst" in query_lower
    explicit_vat = "vat" in query_lower
    is_india = company_country.strip().lower() in {"india", "bharat", "in"}

    if company_country.strip() and is_india:
        preferred = ["GST Amount", "GSTAmount", "Tax Amount", "VAT Amount", "VATAmount"]
    elif company_country.strip():
        preferred = ["VAT Amount", "VATAmount", "Tax Amount", "GST Amount", "GSTAmount"]
    elif explicit_gst and not explicit_vat:
        preferred = ["GST Amount", "GSTAmount", "Tax Amount", "VAT Amount", "VATAmount"]
    elif explicit_vat and not explicit_gst:
        preferred = ["VAT Amount", "VATAmount", "Tax Amount", "GST Amount", "GSTAmount"]
    else:
        preferred = ["VAT Amount", "VATAmount", "Tax Amount", "GST Amount", "GSTAmount"]

    if _schema_registry:
        table_names = []
        for table in tree.find_all(exp.Table):
            name = table.name
            if name and name not in table_names:
                table_names.append(name)
        for table_name in table_names:
            try:
                if hasattr(_schema_registry, "get_columns_for_table"):
                    columns = _schema_registry.get_columns_for_table(table_name)
                else:
                    columns = _schema_registry.get_columns(table_name)
            except Exception:
                columns = []
            available = {
                (getattr(col, "name", col) if not isinstance(col, str) else col).lower():
                (getattr(col, "name", col) if not isinstance(col, str) else col)
                for col in columns
            }
            for candidate in preferred:
                if candidate.lower() in available:
                    return available[candidate.lower()]

    # Never map a known India company to VAT merely because schema inspection
    # failed. The view leaves the non-applicable semantic tax column empty.
    if company_country.strip() and is_india:
        return "GST Amount"
    if company_country.strip():
        return "VAT Amount"

    # Preserve compatibility for schemas that only expose one tax amount
    # column and cannot be inspected table-by-table when country is unknown.
    return _vat_amount_col


def configure(schema_registry) -> None:
    """Read dynamic column names from schema_registry. Call once at startup."""
    global _balance_col, _net_total_col, _vat_amount_col, _customer_type_col, \
           _customer_name_col, _date_col, _schema_registry, _entity_columns, \
           _dimension_columns, _table_date_col_map
    _schema_registry = schema_registry
    if not schema_registry:
        return

    def _find_role_value(role_getter, key: str, preferred_tables: tuple[str, ...] = ()) -> Optional[str]:
        """Find a role value by key, preferring known high-signal tables first."""
        for table_name in preferred_tables:
            try:
                roles = role_getter(table_name)
            except Exception:
                roles = {}
            value = (roles or {}).get(key)
            if value:
                return value
        try:
            for table_name in schema_registry.column_roles:
                if table_name in preferred_tables:
                    continue
                roles = role_getter(table_name)
                value = (roles or {}).get(key)
                if value:
                    return value
        except Exception:
            pass
        return None

    _balance_col = schema_registry.get_merged_metric_columns().get("balance")
    _net_total_col = _find_role_value(
        schema_registry.get_metric_columns,
        "net_total",
        preferred_tables=("V_InvoiceHeader", "V_InvoiceDetail"),
    )
    # Discover VAT Amount column: look in V_InvoiceHeader columns first, then any table
    _vat_amount_col = _discover_vat_amount_col(schema_registry)
    _customer_type_col = _find_role_value(
        schema_registry.get_filter_columns,
        "customer_type",
        preferred_tables=("V_InvoiceHeader", "V_InvoiceDetail"),
    )
    _customer_name_col = _find_role_value(
        schema_registry.get_entity_columns,
        "customer",
        preferred_tables=("V_InvoiceHeader", "V_InvoiceDetail"),
    )
    # Prefer the V_InvoiceHeader date column as the primary invoice date.
    # get_date_column() with no arg returns the first table's date col, which
    # may be "Document Date" (a sales-return view) — wrong for invoice queries.
    _date_col = (
        schema_registry.get_date_column("V_InvoiceHeader")
        or schema_registry.get_date_column("V_InvoiceDetail")
        or schema_registry.get_date_column()
    )
    _entity_columns = {}
    for _tname in schema_registry.column_roles:
        try:
            _entity_columns.update(schema_registry.get_entity_columns(_tname))
        except Exception:
            continue
    # Aggregate dimension_columns from ALL tables so Product Name, Salesman, etc.
    # are all included regardless of which table is the primary one.
    _all_dims: list = []
    _seen_dims: set = set()
    for _tname in schema_registry.column_roles:
        for _col in schema_registry.get_dimension_columns(_tname):
            if _col and _col.lower() not in _seen_dims:
                _all_dims.append(_col)
                _seen_dims.add(_col.lower())
    _dimension_columns = _all_dims

    # Build the per-table date-column map from metadata.json column_roles.
    # This makes _resolve_date_col_for_sql() fully metadata-driven — any new
    # view added to metadata.json with column_roles.date_column defined will
    # automatically get the right date column without touching this file.
    _table_date_col_map = {}
    for _tname in schema_registry.column_roles:
        _dc = schema_registry.get_date_column(_tname)
        if _dc:
            _table_date_col_map[_tname.upper()] = _dc
    log.info(
        "[BusinessRules] date-column map: %s",
        {k: v for k, v in _table_date_col_map.items()},
    )


def apply_business_rules(
    sql: str,
    user_query: str,
    date_keyword: str = None,
    entity_resolved_without_date: bool = False,
    resolved_entities: Optional[Dict] = None,
    company_country: str = "",
) -> str:
    """
    Apply all business rules to the SQL string.

    Args:
        sql: The validated SQL string
        user_query: Original user query (for keyword detection)
        date_keyword: Result from LLM date detector (None = no date mentioned)
        resolved_entities: Dict of exact DB entity values from entity extractor.
            Used to enforce verbatim literals in the WHERE clause.

    Returns:
        Modified SQL string with business rules applied.
    """
    # Phase 0: Preserve fragile SQL constructs (WITH (NOLOCK), etc.) that
    # sqlglot's TSQL emitter mangles during round-trip.  Strip them before
    # AST processing, restore after.
    from pipeline.sql_preserver import SQLPreserver
    from pipeline.sql_roundtrip import safe_emit
    from pipeline.sql_validator import validate_sql

    preserver = SQLPreserver()
    clean_sql, artifacts = preserver.preserve(sql)

    # Strip OPTION (TABLE HINT ...) before parsing — SQL Server rejects this clause
    # when the same NOLOCK hint is already applied inline via WITH (NOLOCK) on the
    # table references.  The inline hints (which the NL2SQL prompt always adds) are
    # sufficient; the OPTION form is redundant and causes error 8722.
    clean_sql = re.sub(
        r"\s*OPTION\s*\(\s*TABLE\s+HINT\s*\([^)]*\)(?:\s*,\s*TABLE\s+HINT\s*\([^)]*\))*\s*\)",
        "",
        clean_sql,
        flags=re.IGNORECASE,
    ).strip()

    try:
        trees = sqlglot.parse(clean_sql, dialect="tsql")
        if not trees:
            log.warning("Business rules: parse returned empty list")
            return sql
    except Exception as e:
        log.warning("Business rules: cannot parse SQL: %s", e)
        return sql

    query_lower = user_query.lower()

    results = []
    for tree in trees:
        if tree is None:
            continue

        # Rule 0: Enforce exact resolved entity literals
        if resolved_entities:
            tree = _enforce_resolved_entity_literals(tree, resolved_entities)

        # Rule 1: Pending payment filter
        tree = _apply_pending_payment_filter(tree, query_lower)

        # Rule 2: Customer type filter
        tree = _apply_customer_type_filter(tree, query_lower)

        # Rule 2a: Transaction Type filter for V_InvoiceDetail
        tree = _apply_transaction_type_filter(tree)

        # Rule 3: Default date filter (this month if no date in query)
        tree = _apply_default_date_filter(
            tree, clean_sql, date_keyword,
            entity_resolved_without_date=entity_resolved_without_date,
        )

        # Rule 5: Exclude NULL and 0 placeholders from COUNT(DISTINCT col)
        tree = _enforce_count_distinct_not_null_nonzero(tree)

        # Rule 6: Exclude NULL and empty values from entity columns in SELECT output
        tree = _enforce_entity_not_null_filter(tree)

        # Rule 7: Replace Customer Balance with Net Total for sales/revenue queries
        tree = _fix_sales_metric_column(tree, query_lower)

        # Rule 8: When LIKE filter on a dimension column and aggregates present,
        # ensure that column is in SELECT and GROUP BY
        tree = _enforce_like_filter_group_by(tree)

        # Production SQL Server compatibility does not support TRY_CONVERT.
        tree = _rewrite_unsupported_try_convert(tree)

        # Rule 9: "Excluding GST/VAT" — rewrite SUM([Net Total]) → SUM([Net Total] - [GST/VAT Amount])
        tree = _apply_exclude_gst_rule(tree, query_lower, company_country)

        # Rules 10-12: structural anti-patterns (recurring LLM bugs that
        # prompt rules cannot reliably prevent). Pure AST rewrites — no
        # domain knowledge required.
        new_tree = _unwrap_destructive_outer_top(tree)
        if new_tree is not tree:
            tree = new_tree
        _normalize_union_aliases(tree)
        new_tree = _collapse_identical_union_branches(tree)
        if new_tree is not tree:
            tree = new_tree

        # Safe emit: validate the output is parseable; fall back to clean_sql on failure.
        stmt_sql = safe_emit(tree, fallback_sql=clean_sql, label="apply_business_rules")
        # Rule 4: Strip spurious ProductType filter (post-process on string).
        stmt_sql = _strip_spurious_product_type_filter(stmt_sql, query_lower)
        # Post-emit structural pass: sqlglot's T-SQL emitter normalises a
        # UNION ALL with ORDER BY in both members by wrapping the whole
        # statement in SELECT TOP N * FROM (...) ORDER BY — which destroys
        # the top+bottom pattern.  Re-parse and fix after emission.
        stmt_sql = fix_structural_antipatterns(stmt_sql)
        post_errors = validate_sql(stmt_sql, _schema_registry)
        if post_errors:
            log.warning(
                "[BusinessRules] post-emit validation failed after structural pass: %s",
                post_errors[:3],
            )
            stmt_sql = clean_sql
        results.append(stmt_sql)

    result = "\n\n".join(results)
    # Phase X: Restore fragile constructs (WITH (NOLOCK) etc.) into the
    # final SQL after all AST passes.
    result = preserver.restore(result, artifacts)
    return result


def _enforce_resolved_entity_literals(tree, resolved_entities: Dict):
    """
    Rewrite WHERE EQ/IN literals to match exact DB values in resolved_entities.

    The LLM may strip trailing punctuation (e.g. a trailing comma in a product
    name) when writing a string literal. This rule walks the AST and replaces
    any near-match literal with the canonical DB value so the SQL actually hits
    the right row.

    Only fires when the normalized (strip+lower) form of the LLM-written literal
    matches a resolved entity value. LIKE predicates are intentionally skipped.
    Keys starting with '_' (meta-keys like '_known_values') are ignored.
    """
    where = tree.find(exp.Where)
    if not where:
        return tree

    for col_name, values in resolved_entities.items():
        if col_name.startswith("_"):
            continue
        if not values:
            continue
        # Normalise to a list for uniform handling
        if isinstance(values, str):
            value_list = [values]
        else:
            value_list = list(values)

        # Build normalized → canonical lookup (strip whitespace + lowercase)
        lookup = {v.strip().lower(): v for v in value_list if isinstance(v, str) and v.strip()}
        if not lookup:
            continue

        col_lower = col_name.strip().strip("[]").lower()

        # Walk all EQ nodes in the WHERE subtree
        for eq_node in where.find_all(exp.EQ):
            lhs, rhs = eq_node.left, eq_node.right
            if not isinstance(rhs, exp.Literal) or not rhs.is_string:
                continue
            # Check column name matches (strip brackets, case-insensitive)
            if not _col_matches(lhs, col_lower):
                continue
            rhs_norm = rhs.this.strip().lower()
            if rhs_norm in lookup and rhs.this != lookup[rhs_norm]:
                canonical = lookup[rhs_norm]
                eq_node.set("right", exp.Literal.string(canonical))
                log.debug(
                    "RULE APPLIED: enforce_resolved_entity_literals → [%s] = '%s'",
                    col_name, canonical,
                )

        # Walk all IN nodes in the WHERE subtree
        for in_node in where.find_all(exp.In):
            lhs = in_node.this
            if not _col_matches(lhs, col_lower):
                continue
            expressions = in_node.args.get("expressions") or []
            for i, elem in enumerate(expressions):
                if not isinstance(elem, exp.Literal) or not elem.is_string:
                    continue
                elem_norm = elem.this.strip().lower()
                if elem_norm in lookup and elem.this != lookup[elem_norm]:
                    canonical = lookup[elem_norm]
                    expressions[i] = exp.Literal.string(canonical)
                    log.debug(
                        "RULE APPLIED: enforce_resolved_entity_literals → [%s] IN (...'%s'...)",
                        col_name, canonical,
                    )

    return tree


def _col_matches(node, col_lower: str) -> bool:
    """Return True if the AST node represents a column with the given name."""
    if not isinstance(node, exp.Column):
        return False
    name = (node.name or "").strip().strip("[]").lower()
    return name == col_lower


# Patterns that match `[AND ]ProductType = 'X'` or `ProductType IN (...)`,
# optionally with table alias prefix. Case-insensitive.
_PRODUCT_TYPE_EQ_RE = re.compile(
    r"\s*(?:AND\s+)?(?:\w+\.)?\[?Product Type\]?\s*=\s*'[^']*'",
    re.IGNORECASE,
)
_PRODUCT_TYPE_IN_RE = re.compile(
    r"\s*(?:AND\s+)?(?:\w+\.)?\[?Product Type\]?\s+IN\s*\([^)]*\)",
    re.IGNORECASE,
)


def _strip_spurious_product_type_filter(sql: str, query_lower: str) -> str:
    """Remove ProductType filter unless user explicitly asked about it.

    "both" alone in a clarification reply is NOT a request for ProductType.
    """
    if "product type" in query_lower or "category type" in query_lower or "[product type]" in query_lower:
        return sql

    original = sql
    sql = _PRODUCT_TYPE_IN_RE.sub("", sql)
    sql = _PRODUCT_TYPE_EQ_RE.sub("", sql)

    if sql != original:
        # Clean up dangling "WHERE AND" / "WHERE )" left by the strip.
        sql = re.sub(r"\bWHERE\s+AND\b", "WHERE", sql, flags=re.IGNORECASE)
        sql = re.sub(r"\bAND\s+AND\b", "AND", sql, flags=re.IGNORECASE)
        sql = re.sub(r"\bWHERE\s+(GROUP|ORDER|HAVING)\b", r"\1", sql, flags=re.IGNORECASE)
        log.debug("RULE APPLIED: stripped spurious ProductType filter")
    return sql


def _apply_pending_payment_filter(tree, query_lower: str):
    """
    For balance/outstanding/pending queries, ensure balance_col > 0 is in WHERE.
    """
    balance_keywords = [
        "pending", "outstanding", "unpaid", "due", "owed",
        "receivable", "arrears", "overdue", "balance",
    ]

    if not any(kw in query_lower for kw in balance_keywords):
        return tree

    if not _balance_col:
        return tree

    if not _references_column(tree, _balance_col):
        return tree

    if _has_where_condition(tree, _balance_col, ">"):
        return tree

    condition = sqlglot.parse_one(f"{_q(_balance_col)} > 0", dialect="tsql")
    tree = _inject_where(tree, condition)

    log.debug("RULE APPLIED: pending_payment_filter → %s > 0", _balance_col)
    return tree


_CUSTOMER_TYPE_VIEWS = frozenset({
    "V_INVOICEHEADER", "V_QUOTATIONHEADER", "V_INQUIRYHEADER", "V_SLRETURN_HEAD",
})


def _apply_customer_type_filter(tree, query_lower: str):
    """
    For customer-related queries, ensure customer_type_col IN ('Customer', 'Both').
    Only fires when the SQL references a view that actually has the Customer Type
    column (header views). Detail-only views (V_InvoiceDetail, etc.) do not have
    this column and would produce an invalid column error if the filter were added.
    """
    customer_keywords = [
        "customer", "customers", "client", "clients", "buyer", "buyers",
    ]

    if not any(kw in query_lower for kw in customer_keywords):
        if not _has_group_by(tree, _customer_name_col):
            return tree

    if _has_where_condition(tree, _customer_type_col):
        return tree

    # Guard: only inject when a view that has Customer Type is in the SQL.
    sql_upper = tree.sql(dialect="tsql").upper()
    if not any(v in sql_upper for v in _CUSTOMER_TYPE_VIEWS):
        log.debug(
            "customer_type_filter SKIPPED: no header view with Customer Type in SQL"
        )
        return tree

    condition = sqlglot.parse_one(
        f"{_q(_customer_type_col)} IN ('Customer', 'Both')", dialect="tsql"
    )
    tree = _inject_where(tree, condition)

    log.debug("RULE APPLIED: customer_type_filter → %s IN ('Customer','Both')", _customer_type_col)
    return tree


_TRANSACTION_TYPE_VIEWS = frozenset({
    "V_INVOICEDETAIL",
})


def _apply_transaction_type_filter(tree):
    """
    For V_InvoiceDetail queries, ensure [Transaction Type] = 'Trading'.
    This filters out non-trading transactions (like Manpower, Equipment).
    Only fires when V_InvoiceDetail is used in the SQL.
    """
    _transaction_type_col = "Transaction Type"
    _transaction_type_value = "Trading"

    if _has_where_condition(tree, _transaction_type_col):
        return tree

    sql_upper = tree.sql(dialect="tsql").upper()
    if not any(v in sql_upper for v in _TRANSACTION_TYPE_VIEWS):
        log.debug(
            "transaction_type_filter SKIPPED: V_InvoiceDetail not in SQL"
        )
        return tree

    condition = sqlglot.parse_one(
        f"{_q(_transaction_type_col)} = '{_transaction_type_value}'", dialect="tsql"
    )
    tree = _inject_where(tree, condition)

    log.debug("RULE APPLIED: transaction_type_filter → %s = '%s'", _transaction_type_col, _transaction_type_value)
    return tree


# ── AST Helper Functions ────────────────────────────────────────────────────


def _references_column(tree, column_name: str) -> bool:
    """Check if the SQL AST references a specific column anywhere."""
    if not column_name:
        return False
    for col in tree.find_all(exp.Column):
        if col.name and col.name.lower() == column_name.lower():
            return True
    # Also check in string form (aliases, etc.)
    return column_name.lower() in tree.sql(dialect="tsql").lower()


def _has_where_condition(tree, column_name: str, operator: str = None) -> bool:
    """Check if a WHERE condition already exists for a column."""
    where = tree.find(exp.Where)
    if not where:
        return False

    sql_str = where.sql(dialect="tsql").upper()
    col_upper = column_name.upper()

    if operator:
        return f"{col_upper} {operator}" in sql_str
    return col_upper in sql_str


def _has_group_by(tree, column_name: str) -> bool:
    """Check if a GROUP BY clause contains a specific column."""
    group = tree.find(exp.Group)
    if not group:
        return False
    return column_name.lower() in group.sql(dialect="tsql").lower()


def _collect_selects(node) -> list:
    """Recursively collect all Select nodes from a UNION tree."""
    if isinstance(node, exp.Select):
        return [node]
    if isinstance(node, exp.Union):
        return _collect_selects(node.this) + _collect_selects(node.expression)
    return []


def _inject_where(tree, condition) -> exp.Expression:
    """
    Add a condition to every SELECT branch's WHERE clause.

    For UNION ALL queries, each branch's WHERE is modified independently so
    that per-branch date filters (e.g. 'Last Month' vs 'This Month') are
    preserved. Without this, tree.transform() would stamp the same WHERE
    (built from the first branch) over all branches.
    """
    selects = _collect_selects(tree)

    if len(selects) > 1:
        for select in selects:
            existing = select.args.get("where")
            if existing:
                select.set("where", exp.Where(
                    this=exp.And(this=existing.this.copy(), expression=condition.copy())
                ))
            else:
                select.set("where", exp.Where(this=condition.copy()))
        return tree

    # Single SELECT — original fast path
    where = tree.find(exp.Where)
    if where:
        new_where = exp.Where(
            this=exp.And(this=where.this, expression=condition)
        )
        tree = tree.transform(lambda node: new_where if isinstance(node, exp.Where) else node)
    else:
        tree = tree.where(condition)

    return tree


# Document/record identifier columns. When any of these appears in a WHERE
# as `col = <literal>` or `col IN (<literals>)`, the user is asking for a
# specific record and the default last-30-days filter must NOT be injected.
_IDENTIFIER_COLUMNS = {
    # V_InvoiceHeader / V_InvoiceDetail (spaced) and V_QuotationHeader/Detail — both forms kept
    "invoice no", "invoiceno",
    "quotation no", "quotationno", "quotationdocno",
    "ordered quotation no", "orderedquotationno",
    "sales order no", "salesorderno",
    "ordered inquiry no", "orderedinquiryno",
    "inquiry no", "inquiryno",
    "order no", "orderno",
    "delivery note no", "deliverynoteno",
    "return invoice no", "returninvoiceno",
    "sales return no", "salesreturnno",
    "documentno",
    # Conversion linkage columns on V_QuotationHeader — presence/absence predicates
    # (e.g. `<> ''`, `IS NOT NULL`) on these define a constrained subset and
    # should not be silently capped to the last 30 days.
    "converted inquiry no", "convertedinquiryno",
    "converted quotation no", "convertedquotationno",
    "converted order no", "convertedorderno",
}


def _where_has_identifier_lookup(where) -> bool:
    """Return True only when the WHERE *pins a specific record* by identifier —
    equals a non-empty literal, IN (literals), or LIKE a literal. Those
    predicates mean "give me this exact record(s)" and the default THIS_MONTH
    window must NOT be injected on top of them.

    Presence predicates (<> '', IS NOT NULL, IS NULL) are NOT record pins —
    they just assert "has any value / no value" and should still receive the
    default date window.

    Column-to-column comparisons (joins) do NOT count."""
    if where is None:
        return False

    def _is_identifier_col(node) -> bool:
        return isinstance(node, exp.Column) and node.name and node.name.lower() in _IDENTIFIER_COLUMNS

    def _non_empty_literal(node) -> bool:
        if not isinstance(node, exp.Literal):
            return False
        val = node.this if hasattr(node, "this") else None
        return val not in (None, "", "0", 0)

    def _one_side_is_id_other_is_nonempty_literal(node) -> bool:
        left, right = node.this, node.expression
        if _is_identifier_col(left) and _non_empty_literal(right):
            return True
        if _is_identifier_col(right) and _non_empty_literal(left):
            return True
        return False

    # = <non-empty literal>  (e.g. [Invoice No] = 'INV123'). Empty-string
    # equality is a placeholder check, not a record pin.
    for node in where.find_all(exp.EQ):
        if _one_side_is_id_other_is_nonempty_literal(node):
            return True

    # LIKE / ILIKE <non-empty literal>
    for node in where.find_all(exp.Like):
        if _one_side_is_id_other_is_nonempty_literal(node):
            return True
    ilike_cls = getattr(exp, "ILike", None)
    if ilike_cls is not None:
        for node in where.find_all(ilike_cls):
            if _one_side_is_id_other_is_nonempty_literal(node):
                return True

    # IN (literal, literal, ...)
    for in_node in where.find_all(exp.In):
        target = in_node.this
        if not _is_identifier_col(target):
            continue
        exprs = in_node.args.get("expressions") or []
        if exprs and all(isinstance(e, exp.Literal) for e in exprs):
            return True

    return False


def sql_has_identifier_lookup(sql: str) -> bool:
    """Public wrapper: True iff the SQL's WHERE pins a specific record by
    identifier (e.g. [Invoice No] = 10817). Used by the response formatter
    to suppress the default-period hint when no date filter was injected."""
    if not sql:
        return False
    try:
        tree = sqlglot.parse_one(sql, dialect="tsql")
    except Exception:
        return False
    if tree is None:
        return False
    return _where_has_identifier_lookup(tree.find(exp.Where))


def _strip_today_equality(tree, date_col: str):
    """Remove EQ nodes that compare date_col (or its CAST) to CAST(GETDATE() AS DATE).

    The LLM occasionally emits `CAST([Invoice Date] AS DATE) = CAST(GETDATE() AS DATE)`
    when the user asks a no-date query. This helper strips that predicate so the
    caller can inject the correct THIS_MONTH window instead.
    """
    where = tree.find(exp.Where)
    if not where:
        return tree

    date_col_lower = date_col.strip().strip("[]").lower()

    def _is_date_col_node(node) -> bool:
        """True if `node` ultimately references date_col (with or without CAST)."""
        if isinstance(node, exp.Cast):
            node = node.this
        if isinstance(node, exp.Column):
            return node.name.strip("[]").lower() == date_col_lower
        return False

    def _is_getdate_cast(node) -> bool:
        """True if `node` is CAST(GETDATE() AS DATE) or bare GETDATE()."""
        if isinstance(node, exp.Anonymous) and node.name.upper() == "GETDATE":
            return True
        if isinstance(node, exp.Cast):
            inner = node.this
            return isinstance(inner, exp.Anonymous) and inner.name.upper() == "GETDATE"
        return False

    stripped_any = False
    for eq_node in list(where.find_all(exp.EQ)):
        left, right = eq_node.left, eq_node.right
        if (
            (_is_date_col_node(left) and _is_getdate_cast(right))
            or (_is_date_col_node(right) and _is_getdate_cast(left))
        ):
            eq_node.replace(exp.true())
            stripped_any = True

    if stripped_any:
        log.debug("default_date_filter: stripped TODAY-equality on %s", date_col)
    return tree


def _strip_llm_date_predicates(sql: str, date_col: str) -> str:
    """Strip GETDATE()-based date predicates the LLM injects for 'no period' queries.

    The NL2SQL system prompt instructs the LLM to default to THIS MONTH when no
    period is mentioned.  When the user is asking for an entity's full history
    (entity_resolved_without_date=True) that default is wrong.  This helper
    removes those predicates from the SQL string so the caller can reparse a
    clean tree without any date restriction.

    Patterns removed:
    - AND MONTH([alias.]col) = MONTH(GETDATE())
    - AND YEAR([alias.]col) = YEAR(GETDATE())
    - AND DATEPART(part, [alias.]col) = DATEPART(part, GETDATE())
    """
    dc = re.escape(date_col.strip("[]"))
    col_pat = r'(?:\w+\.)?(?:\[)?' + dc + r'(?:\])?'

    # AND <func>(col) = <func>(GETDATE())  — covers MONTH, YEAR, etc.
    result = re.sub(
        r'\s+AND\s+\w+\s*\(\s*' + col_pat + r'\s*\)\s*=\s*\w+\s*\(\s*GETDATE\s*\(\s*\)\s*\)',
        '', sql, flags=re.IGNORECASE,
    )
    # AND DATEPART(part, col) = DATEPART(part, GETDATE())
    result = re.sub(
        r'\s+AND\s+DATEPART\s*\(\s*\w+\s*,\s*' + col_pat + r'\s*\)\s*=\s*DATEPART\s*\(\s*\w+\s*,\s*GETDATE\s*\(\s*\)\s*\)',
        '', result, flags=re.IGNORECASE,
    )
    return result


def _apply_default_date_filter(
    tree,
    original_sql: str,
    date_keyword: str = None,
    entity_resolved_without_date: bool = False,
):
    """
    Apply only explicit period filters. A production NL2SQL system must not
    silently invent a current-month window for a no-period question; those
    results are misleading unless the user asked for that period or the frame
    carried it explicitly.
    """
    if date_keyword is not None:
        return tree

    log.debug("default_date_filter SKIPPED: no explicit period in frame/query")
    return tree

    # When the user named a specific entity but no date, they want the full
    # history — do not inject the default window.  The LLM sometimes follows
    # "no period → THIS MONTH" in its system prompt and writes the predicate
    # itself; strip it here so the user gets all-time data for that entity.
    if entity_resolved_without_date:
        sql_upper = original_sql.upper()
        _edate_col = _resolve_date_col_for_sql(sql_upper)
        if _edate_col:
            # Strip from the CURRENT tree SQL (not original_sql) so we preserve
            # any CustomerType / entity literal rewrites from Rules 0-2.
            current_tree_sql = tree.sql(dialect="tsql")
            stripped = _strip_llm_date_predicates(current_tree_sql, _edate_col)
            if stripped != current_tree_sql:
                try:
                    tree = sqlglot.parse_one(stripped, dialect="tsql")
                    log.debug(
                        "default_date_filter STRIPPED: removed LLM-injected date predicate "
                        "(entity resolved without date)"
                    )
                except Exception:
                    pass  # keep original tree if reparse fails
            else:
                log.debug("default_date_filter SKIPPED: entity resolved without explicit date")
        else:
            log.debug("default_date_filter SKIPPED: entity resolved without explicit date")
        return tree

    # Determine the correct date column based on which view is in the SQL.
    # Fully metadata-driven via _resolve_date_col_for_sql() — no hardcoded
    # view names. New views added to metadata.json are handled automatically.
    sql_upper = original_sql.upper()
    date_col = _resolve_date_col_for_sql(sql_upper)

    # Guard: if no date column available, skip injection
    if not date_col:
        log.debug("default_date_filter SKIPPED: no date column configured")
        return tree

    # If the WHERE pins a specific record by identifier (e.g. InvoiceNo = 'INV123'),
    # do NOT inject the default window — the user wants that exact record
    # regardless of when it was issued. Presence predicates (<> '', IS NOT NULL)
    # are not record pins and still receive the default window.
    where = tree.find(exp.Where)
    if _where_has_identifier_lookup(where):
        log.debug("default_date_filter SKIPPED: identifier constraint in WHERE")
        return tree

    # Check if the SQL already has a date condition (LLM followed the instruction)
    if where:
        where_sql = where.sql(dialect="tsql").upper()
        if date_col.upper() in where_sql:
            # Only skip injection when WHERE has a genuine period-range filter.
            # A bare CAST(GETDATE() AS DATE) today-equality does NOT count — strip
            # it first so the THIS_MONTH default can still be injected below.
            _has_period_range = (
                "DATEFROMPARTS" in where_sql
                or re.search(r"DATEADD\s*\(\s*(?:MONTH|YEAR|WEEK|QUARTER|DAY)", where_sql)
                or "ISO_WEEK" in where_sql
                or re.search(r"MONTH\s*\([^)]+\)\s*=\s*MONTH\s*\(\s*GETDATE", where_sql)
                or re.search(r"YEAR\s*\([^)]+\)\s*=\s*YEAR\s*\(\s*GETDATE", where_sql)
            )
            if _has_period_range:
                return tree  # LLM already added a real period filter
            # The LLM generated only a TODAY-equality on the date column — strip it
            # so the THIS_MONTH injection below replaces it correctly.
            tree = _strip_today_equality(tree, date_col)
        elif "GETDATE()" in where_sql:
            # GETDATE() in WHERE without the date column — skip to be safe
            return tree

    # Inject default: THIS MONTH (first-of-month to first-of-next-month, half-open)
    # When the query JOINs V_InvoiceHeader + V_InvoiceDetail, the date column is
    # present in BOTH views. Qualify it with the header alias to avoid SQL Server
    # error "Ambiguous column name 'Invoice Date'".
    dc = _q(date_col)
    if date_col == _date_col:
        # Only qualifying Invoice Date (not Document Date — that column lives in
        # a single view and is never ambiguous on header+detail JOINs).
        _has_header = "V_INVOICEHEADER" in sql_upper
        _has_detail  = "V_INVOICEDETAIL" in sql_upper
        if _has_header and _has_detail:
            # Find the alias the LLM assigned to V_InvoiceHeader (commonly 'h').
            # Must exclude SQL keywords like WITH (from WITH NOLOCK), INNER, etc.
            # Use alias if LLM provided one, otherwise use table name as qualifier.
            _sql_keywords = {"WITH", "INNER", "LEFT", "RIGHT", "OUTER", "CROSS", "ON", "WHERE", "GROUP", "ORDER", "HAVING", "UNION", "LIMIT", "SET"}
            _alias_match = re.search(
                r'\bV_InvoiceHeader\b\s+(?:AS\s+)?([a-zA-Z_][a-zA-Z0-9_]*)',
                original_sql,
                re.IGNORECASE,
            )
            _header_alias = None
            if _alias_match:
                potential_alias = _alias_match.group(1)
                if potential_alias.upper() not in _sql_keywords:
                    _header_alias = potential_alias
            
            if _header_alias:
                dc = f"{_header_alias}.{_q(date_col)}"
            else:
                # No alias provided - use table name as qualifier to avoid ambiguity
                dc = f"V_InvoiceHeader.{_q(date_col)}"

    condition = sqlglot.parse_one(
        f"({dc} >= DATEFROMPARTS(YEAR(GETDATE()),MONTH(GETDATE()),1) "
        f"AND {dc} < DATEADD(MONTH,1,DATEFROMPARTS(YEAR(GETDATE()),MONTH(GETDATE()),1)))",
        dialect="tsql",
    )
    tree = _inject_where(tree, condition)

    log.debug("RULE APPLIED: default_date_filter → %s in THIS_MONTH", date_col)
    return tree


def inject_date_filter_for_keyword(sql: str, date_keyword: str) -> str:
    """Force a [Invoice Date] / [Document Date] half-open range filter on SQL.

    Safety net for the multi-step path where step queries may have been
    rewritten without the period phrase, leaving NL2SQL nothing to detect.
    Idempotent: returns sql unchanged when the SQL already has a real
    period predicate on the date column.

    Args:
        sql: T-SQL string (possibly multi-statement, possibly UNION).
        date_keyword: standard keyword from detect_date_keyword
            (LAST_MONTH, THIS_MONTH, LAST_YEAR, etc.).

    Returns:
        SQL with WHERE [Invoice Date] >= start AND [Invoice Date] < end
        injected on every branch that lacks one. Unchanged on parse failure.
    """
    if not sql or not date_keyword:
        return sql
    try:
        from pipeline.date_utils import DateRangeResolver
        from config import FISCAL_YEAR_START_MONTH

        resolver = DateRangeResolver(fiscal_year_start_month=FISCAL_YEAR_START_MONTH)
        rng = resolver.resolve(date_keyword.replace("_", " ").lower())
        if not rng:
            return sql
        start, end = rng

        trees = sqlglot.parse(sql, dialect="tsql")
        if not trees:
            return sql

        # Metadata-driven: pick the date column for whichever view is in the SQL.
        sql_upper = sql.upper()
        col = _resolve_date_col_for_sql(sql_upper)
        if not col:
            return sql

        cond_sql = (
            f"{_q(col)} >= '{start.date().isoformat()}' "
            f"AND {_q(col)} < '{end.date().isoformat()}'"
        )

        out = []
        for tree in trees:
            if tree is None:
                continue
            where = tree.find(exp.Where)
            where_sql = where.sql(dialect="tsql").upper() if where else ""
            # Skip when this branch already has a real period predicate.
            if col.upper() in where_sql and (">=" in where_sql or "BETWEEN" in where_sql):
                out.append(tree.sql(dialect="tsql"))
                continue
            try:
                cond = sqlglot.parse_one(cond_sql, dialect="tsql")
                tree = _inject_where(tree, cond)
            except Exception:
                pass
            out.append(tree.sql(dialect="tsql"))

        return "\n\n".join(out) if out else sql
    except Exception as e:
        log.warning("inject_date_filter_for_keyword failed: %s", e)
        return sql


# ── Rule 5: COUNT(DISTINCT col) must exclude NULL and 0 placeholders ──────


def _column_is_numeric(col_name: str, table_names: list = None) -> bool:
    """Return True if col_name is a numeric dtype in any of the given tables.

    table_names: list of table names present in the SQL's FROM clause.  When
    provided we look up the column in those tables first so that a column
    whose dtype differs across tables (e.g. Invoice No is numeric in
    V_InvoiceHeader but varchar in V_SLRETURN_HEAD) resolves correctly.
    Falls back to the global column_index[0] entry when no table context is
    available.
    """
    if not _schema_registry:
        return False
    numeric_kinds = ("int", "numeric", "decimal", "float", "real", "money", "bigint", "smallint", "tinyint")
    col_lower = col_name.lower().strip("[]").strip()
    try:
        if table_names:
            for tname in table_names:
                tbl = _schema_registry.get_table(tname)
                if not tbl:
                    continue
                for col in tbl.columns:
                    if col.name.lower() == col_lower and col.dtype:
                        return any(k in col.dtype.lower() for k in numeric_kinds)
        # Fallback: check all entries in the column index; return True only if
        # every table that carries this column treats it as numeric (conservative).
        entries = _schema_registry.column_index.get(col_lower, [])
        if not entries:
            return False
        return all(any(k in (c.dtype or "").lower() for k in numeric_kinds) for c in entries)
    except Exception:
        return False


def _enforce_count_distinct_not_null_nonzero(tree):
    """For every COUNT(DISTINCT col) in any SELECT in the tree, ensure that
    SELECT's WHERE excludes NULL and the 0 / '0' placeholder for `col`.

    Each enclosing SELECT is treated independently so subqueries get their
    own predicate. Predicates already present (case-insensitive substring
    match) are not re-added.
    """
    try:
        modified = False
        for select in tree.find_all(exp.Select):
            # Collect distinct counted column names referenced in this SELECT's
            # projection list (not in subqueries — those have their own Select).
            counted_cols = []
            for proj in select.expressions or []:
                for count_node in proj.find_all(exp.Count):
                    # Stop at subquery boundaries
                    enclosing = count_node.find_ancestor(exp.Select)
                    if enclosing is not select:
                        continue
                    arg = count_node.this
                    if not isinstance(arg, exp.Distinct):
                        continue
                    # Distinct.expressions is a list
                    for d_expr in (arg.expressions or []):
                        col = d_expr if isinstance(d_expr, exp.Column) else d_expr.find(exp.Column)
                        if col and col.name and col.name not in counted_cols:
                            counted_cols.append(col.name)

            if not counted_cols:
                continue

            # Collect table names from the FROM clause for dtype-aware lookup.
            from_tables = []
            from_clause = select.find(exp.From)
            if from_clause:
                for tnode in from_clause.find_all(exp.Table):
                    if tnode.name:
                        from_tables.append(tnode.name)

            where = select.args.get("where")
            existing_sql = where.sql(dialect="tsql").upper() if where else ""

            for col_name in counted_cols:
                col_upper = col_name.upper()
                # Skip if already constrained against null/zero in this SELECT.
                # Tolerate optional [brackets] (T-SQL identifier quoting) and
                # sqlglot's round-trip rewrite of `col IS NOT NULL` into
                # `NOT col IS NULL` — without this, a second pass of the rule
                # re-appends the predicate and produces a duplicated WHERE.
                col_ref = rf"\[?{re.escape(col_upper)}\]?"
                not_null_present = (
                    re.search(rf"{col_ref}\s+IS\s+NOT\s+NULL", existing_sql) is not None
                    or re.search(rf"NOT\s+{col_ref}\s+IS\s+NULL", existing_sql) is not None
                )
                zero_excluded = (
                    re.search(rf"{col_ref}\s*<>\s*'?0'?", existing_sql) is not None
                    or re.search(rf"NULLIF\s*\(\s*{col_ref}", existing_sql) is not None
                )
                if not_null_present and zero_excluded:
                    continue

                qcol = _q(col_name)
                if _column_is_numeric(col_name, from_tables):
                    pred_sql = f"{qcol} IS NOT NULL AND {qcol} <> 0"
                else:
                    pred_sql = (
                        f"{qcol} IS NOT NULL AND {qcol} <> '' "
                        f"AND {qcol} <> '0'"
                    )
                try:
                    condition = sqlglot.parse_one(pred_sql, dialect="tsql")
                except Exception as e:
                    log.warning("count_distinct rule: cannot parse predicate %s: %s", pred_sql, e)
                    continue

                if where:
                    new_where = exp.Where(
                        this=exp.And(this=where.this, expression=condition)
                    )
                    select.set("where", new_where)
                    where = new_where
                else:
                    select.set("where", exp.Where(this=condition))
                    where = select.args["where"]
                existing_sql = where.sql(dialect="tsql").upper()
                modified = True
                log.debug("RULE APPLIED: count_distinct_not_null_nonzero → %s", col_name)

        return tree
    except Exception as e:
        log.warning("count_distinct_not_null_nonzero rule failed: %s", e)
        return tree


# ── Rule 6: Entity columns in SELECT must exclude NULL and empty values ──────


def _select_has_aggregation(select) -> bool:
    """Return True if the SELECT has GROUP BY or any aggregate function in its projection."""
    if select.args.get("group"):
        return True
    agg_types = (exp.Sum, exp.Count, exp.Avg, exp.Max, exp.Min)
    for expr in select.expressions or []:
        if isinstance(expr, agg_types):
            return True
        if isinstance(expr, exp.Alias) and isinstance(expr.this, agg_types):
            return True
    return False


def _enforce_entity_not_null_filter(tree):
    """For aggregation queries (GROUP BY or aggregate functions), ensure WHERE excludes
    NULL and empty placeholders for entity/dimension columns used in grouping or SELECT.

    Only fires when the SELECT has aggregation — plain detail-record SELECTs must NOT
    filter out rows with empty entity fields (e.g. a return invoice with no Location Name
    is still a valid record).
    """
    if not _schema_registry:
        log.debug("entity_not_null_filter SKIPPED: no schema registry")
        return tree

    entity_col_names = [col.lower() for col in _entity_columns.values() if col]
    dimension_col_names = [col.lower() for col in _dimension_columns if col]
    all_entity_cols = set(entity_col_names + dimension_col_names)

    if not all_entity_cols:
        log.debug("entity_not_null_filter SKIPPED: no entity/dimension column names")
        return tree

    try:
        modified = False
        for select in tree.find_all(exp.Select):
            # Only apply to queries with aggregation — not plain detail-record SELECTs
            if not _select_has_aggregation(select):
                continue

            where = select.args.get("where")
            existing_sql = where.sql(dialect="tsql").upper() if where else ""

            cols_to_filter = set()

            group = select.args.get("group")
            if group:
                for node in group.expressions or []:
                    col = _extract_column_from_expression(node)
                    if col and col.name:
                        col_lower = col.name.strip().strip("[]").lower()
                        if col_lower in all_entity_cols:
                            cols_to_filter.add(col_lower)

            # Also include entity columns from SELECT that appear alongside GROUP BY
            for expr in select.expressions or []:
                col = _extract_column_from_expression(expr)
                if col and col.name:
                    col_lower = col.name.strip().strip("[]").lower()
                    if col_lower in all_entity_cols and group:
                        cols_to_filter.add(col_lower)

            if not cols_to_filter:
                continue

            # Collect table names from FROM clause for dtype-aware lookup.
            ef_from_tables = []
            ef_from_clause = select.find(exp.From)
            if ef_from_clause:
                for tnode in ef_from_clause.find_all(exp.Table):
                    if tnode.name:
                        ef_from_tables.append(tnode.name)

            for col_lower in cols_to_filter:
                col_upper = col_lower.upper()
                col_ref = rf"\[?{re.escape(col_upper)}\]?"

                not_null_present = (
                    re.search(rf"{col_ref}\s+IS\s+NOT\s+NULL", existing_sql) is not None
                    or re.search(rf"NOT\s+{col_ref}\s+IS\s+NULL", existing_sql) is not None
                )
                zero_excluded = (
                    re.search(rf"{col_ref}\s*<>\s*'?0'?", existing_sql) is not None
                    or re.search(rf"{col_ref}\s*<>\s*''", existing_sql) is not None
                    or re.search(rf"NULLIF\s*\(\s*{col_ref}", existing_sql) is not None
                )
                if not_null_present and zero_excluded:
                    continue

                if _column_is_numeric(col_lower, ef_from_tables):
                    pred_sql = f"[{col_upper}] IS NOT NULL AND [{col_upper}] <> 0"
                else:
                    pred_sql = (
                        f"[{col_upper}] IS NOT NULL AND [{col_upper}] <> '' "
                        f"AND [{col_upper}] <> '0'"
                    )

                try:
                    condition = sqlglot.parse_one(pred_sql, dialect="tsql")
                except Exception as e:
                    log.warning("entity_not_null_filter: cannot parse predicate %s: %s", pred_sql, e)
                    continue

                if where:
                    new_where = exp.Where(
                        this=exp.And(this=where.this, expression=condition)
                    )
                    select.set("where", new_where)
                    where = new_where
                else:
                    select.set("where", exp.Where(this=condition))
                    where = select.args["where"]
                existing_sql = where.sql(dialect="tsql").upper()
                modified = True
                log.debug("RULE APPLIED: entity_not_null_filter → %s", col_upper)

        if modified:
            log.debug("RULE APPLIED: entity_not_null_filter executed")
        return tree
    except Exception as e:
        log.warning("entity_not_null_filter rule failed: %s", e)
        return tree


def _extract_column_from_expression(node):
    """Extract column from expression node (handle aliases, funcalls, etc.)."""
    if isinstance(node, exp.Column):
        return node
    if isinstance(node, exp.Alias):
        return node.this
    if isinstance(node, exp.Func):
        for child in node.iter_expressions():
            if isinstance(child, exp.Column):
                return child
    return None


_SALES_KEYWORDS = frozenset(["sales", "revenue", "turnover", "amount sold", "sold", "invoiced"])


def _fix_sales_metric_column(tree, query_lower: str):
    """Replace [Customer Balance] with [Net Total] on sales/revenue queries.
    
    Guard: When the SQL references V_CustomerJournalTransactions, skip this rule
    because that view has [Customer Balance] but NOT [Net Total] — replacing
    would produce an invalid column error.
    """
    if not _net_total_col or not _balance_col:
        return tree
    if not any(kw in query_lower for kw in _SALES_KEYWORDS):
        return tree

    # Skip when V_CustomerJournalTransactions is referenced — it has no [Net Total]
    sql_upper = tree.sql(dialect="tsql").upper()
    if "V_CUSTOMERJOURNALTRANSACTIONS" in sql_upper:
        log.debug("Rule 7 SKIPPED: V_CustomerJournalTransactions referenced (no [Net Total] column)")
        return tree

    balance_lower = _balance_col.lower()

    try:
        modified = False
        for select in tree.find_all(exp.Select):
            for expr in select.expressions or []:
                # Look for SUM([Customer Balance]) or SUM(Customer Balance)
                for agg in expr.find_all(exp.Sum):
                    for col in agg.find_all(exp.Column):
                        if col.name.strip("[]").lower() == balance_lower:
                            col.set("this", exp.Identifier(this=_net_total_col, quoted=True))
                            modified = True
        if modified:
            log.info("RULE 7 APPLIED: Customer Balance → Net Total for sales query")
    except Exception as e:
        log.warning("fix_sales_metric_column rule failed: %s", e)
    return tree


def _enforce_like_filter_group_by(tree):
    """When a LIKE predicate exists on a dimension column AND the SELECT has aggregates,
    ensure that column is included in SELECT (first) and GROUP BY.

    Example: WHERE [Customer Name] LIKE '%Prestige%' + SUM([Net Total])
    → SELECT [Customer Name], SUM([Net Total]) ... GROUP BY [Customer Name]
    """
    if not _dimension_columns:
        return tree

    dim_lower = {c.lower(): c for c in _dimension_columns if c}

    try:
        for select in tree.find_all(exp.Select):
            where = select.args.get("where")
            if not where:
                continue

            # Find all LIKE predicates on dimension columns
            like_dim_cols = []
            for like_node in where.find_all(exp.Like):
                lhs = like_node.this
                if isinstance(lhs, exp.Column):
                    col_name = lhs.name.strip("[]")
                    canonical = dim_lower.get(col_name.lower())
                    if canonical:
                        like_dim_cols.append(canonical)

            if not like_dim_cols:
                continue

            # Check that SELECT has at least one aggregate
            has_agg = any(
                isinstance(expr, (exp.Sum, exp.Count, exp.Avg, exp.Max, exp.Min))
                or (isinstance(expr, exp.Alias) and isinstance(expr.this, (exp.Sum, exp.Count, exp.Avg, exp.Max, exp.Min)))
                for expr in (select.expressions or [])
            )
            if not has_agg:
                continue

            # Determine which LIKE columns are missing from SELECT
            existing_select_cols = set()
            for expr in (select.expressions or []):
                col = _extract_column_from_expression(expr)
                if col and col.name:
                    existing_select_cols.add(col.name.strip("[]").lower())

            # Add missing dimension columns to the front of SELECT
            added = []
            for col_name in like_dim_cols:
                if col_name.lower() not in existing_select_cols:
                    new_col = sqlglot.parse_one(f"[{col_name}]", dialect="tsql")
                    select.expressions.insert(0, new_col)
                    added.append(col_name)

            if not added:
                continue

            # Ensure GROUP BY includes the dimension columns
            group = select.args.get("group")
            existing_group_cols = set()
            if group:
                for node in group.expressions or []:
                    col = _extract_column_from_expression(node)
                    if col and col.name:
                        existing_group_cols.add(col.name.strip("[]").lower())

            for col_name in like_dim_cols:
                if col_name.lower() not in existing_group_cols:
                    new_col = sqlglot.parse_one(f"[{col_name}]", dialect="tsql")
                    if group:
                        group.expressions.append(new_col)
                    else:
                        new_group = exp.Group(expressions=[new_col])
                        select.set("group", new_group)
                        group = select.args["group"]
                    existing_group_cols.add(col_name.lower())

            log.info("RULE 8 APPLIED: added GROUP BY [%s] for LIKE filter", ", ".join(added))

    except Exception as e:
        log.warning("enforce_like_filter_group_by rule failed: %s", e)
    return tree


_COUNTRY_TAX_VARCHAR_COLUMNS = frozenset({
    "gst amount", "gst percentage", "vat amount", "vat percentage",
})


def _rewrite_unsupported_try_convert(tree):
    """Replace TRY_CONVERT with compatibility-safe CONVERT forms."""
    modified = False
    for convert in tree.find_all(exp.Convert):
        if not convert.args.get("safe"):
            continue
        value_expr = convert.args.get("expression")
        column_names = {
            col.name.strip().strip("[]").lower()
            for col in value_expr.find_all(exp.Column)
        } if value_expr is not None else set()
        if column_names & _COUNTRY_TAX_VARCHAR_COLUMNS:
            convert.set(
                "expression",
                exp.Nullif(
                    this=value_expr.copy(),
                    expression=exp.Literal.string(""),
                ),
            )
        convert.set("safe", False)
        convert.set("strict", True)
        modified = True
    if modified:
        log.info("SQL COMPATIBILITY APPLIED: TRY_CONVERT normalized to CONVERT/NULLIF")
    return tree


def _expr_contains_column(expr: exp.Expression, names: set[str]) -> bool:
    if isinstance(expr, exp.Column) and expr.name.strip().strip("[]").lower() in names:
        return True
    for col in expr.find_all(exp.Column):
        if col.name.strip().strip("[]").lower() in names:
            return True
    return False


def _expr_subtracts_tax_from_net(expr: exp.Expression, net_name: str, tax_name: str) -> bool:
    """Return True when an expression already computes Net Total minus tax."""
    net_names = {net_name.strip().strip("[]").lower()}
    tax_names = {tax_name.strip().strip("[]").lower()}
    for sub in expr.find_all(exp.Sub):
        left = sub.this
        right = sub.expression
        if not left or not right:
            continue
        if _expr_contains_column(left, net_names) and _expr_contains_column(right, tax_names):
            return True
    return False


def _expr_has_sum_of_column(expr: exp.Expression, name: str) -> bool:
    names = {name.strip().strip("[]").lower()}
    for sum_node in expr.find_all(exp.Sum):
        if _expr_contains_column(sum_node, names):
            return True
    return False


def _projection_has_outer_tax_subtraction(expr: exp.Expression, net_name: str, tax_name: str) -> bool:
    """Detect projection-level SUM(Net) - SUM(tax), not SUM(Net - tax)."""
    tax_names = {tax_name.strip().strip("[]").lower()}
    for sub in expr.find_all(exp.Sub):
        left = sub.this
        right = sub.expression
        if not left or not right:
            continue
        if _expr_has_sum_of_column(left, net_name) and _expr_contains_column(right, tax_names):
            return True
    return False


def _apply_exclude_gst_rule(tree, query_lower: str, company_country: str = ""):
    """Rule 9: When user says 'excluding GST/VAT', rewrite every SUM([Net Total]) in
    SELECT to SUM([Net Total] - [tax amount]) only when the schema exposes a
    trustworthy GST/VAT amount column.

    Only fires when the query contains an explicit exclusion keyword, a SUM of the
    net-total column is present, and the schema exposes a GST/VAT amount column.
    Does not fire if a tax column is already subtracted.
    """
    if not any(kw in query_lower for kw in _EXCLUDE_GST_KEYWORDS):
        return tree

    net_col = _net_total_col or "Net Total"

    # Resolve per request. A view can expose both columns while populating only
    # GST for India and only VAT elsewhere.
    tax_col = _resolve_tax_amount_col(tree, query_lower, company_country)
    if not tax_col:
        log.warning("RULE 9 skipped: no GST/VAT amount column discovered in schema")
        return tree

    net_lower = net_col.strip().strip("[]").lower()
    try:
        modified = False
        for select in tree.find_all(exp.Select):
            for proj in select.expressions or []:
                if _projection_has_outer_tax_subtraction(proj, net_lower, tax_col):
                    continue
                for sum_node in proj.find_all(exp.Sum):
                    # Check inner column is net_total
                    inner = sum_node.this
                    col_node = inner if isinstance(inner, exp.Column) else inner.find(exp.Column)
                    if not col_node:
                        continue
                    if col_node.name.strip().strip("[]").lower() != net_lower:
                        continue

                    # Preserve a country-compatible subtraction, but repair one
                    # that uses the semantic column left empty for this company.
                    expected_tax_name = tax_col.strip().strip("[]").lower()
                    has_expected_tax_subtraction = any(
                        isinstance(sub, exp.Sub)
                        and any(
                            col.name.strip().strip("[]").lower() == expected_tax_name
                            for col in sub.find_all(exp.Column)
                        )
                        for sub in sum_node.find_all(exp.Sub)
                    )
                    sum_sql_upper = sum_node.sql(dialect="tsql").upper()
                    if (
                        has_expected_tax_subtraction
                        and "CONVERT" in sum_sql_upper
                        and "NULLIF" in sum_sql_upper
                    ):
                        continue

                    # Rewrite: SUM([Net Total]) → SUM([Net Total] - [GST/VAT Amount])
                    # The view exposes country-inapplicable tax values as empty
                    # strings, so use conversion-safe arithmetic.
                    new_expr = sqlglot.parse_one(
                        "SUM("
                        f"CONVERT(DECIMAL(18,2), {_q(net_col)}) - "
                        f"COALESCE(CONVERT(DECIMAL(18,2), NULLIF({_q(tax_col)}, '')), 0)"
                        ")",
                        dialect="tsql",
                    )
                    sum_node.replace(new_expr)
                    modified = True

        if modified:
            log.info(
                "RULE 9 APPLIED: excluding tax (company_country=%s) → SUM([%s] - [%s])",
                company_country or "unknown", net_col, tax_col,
            )
    except Exception as e:
        log.warning("apply_exclude_gst_rule failed: %s", e)
    return tree


# ── Rules 10-12: structural anti-pattern rewriters ───────────────────────────
#
# These catch recurring LLM-generated bugs that no prompt rule reliably
# prevents:
#   10. Destructive outer  SELECT TOP N * FROM (UNION ALL …) ORDER BY <col>
#       wrapper that collapses one half of a top+bottom pattern.
#   11. UNION ALL branches with mismatched column aliases — UNION ALL uses
#       positional column matching, so the second branch silently ships a
#       confusing column header.
#   12. UNION ALL where every branch has identical WHERE and identical
#       ORDER BY — the union is redundant.
#
# Concerns are different from Rules 1-9 (those encode ERP semantics; these
# are pure SQL correctness). They live in this file because they share the
# parse/walk/emit infrastructure — splitting them into a separate module
# would double the parse work and duplicate sqlglot wiring.


def _fix_nolock_before_alias(sql: str) -> Optional[str]:
    """
    Fix misplaced WITH (NOLOCK) that appears before a table alias instead of after it.
    T-SQL requires:  FROM table_name alias WITH (NOLOCK)
    NOT:             FROM table_name WITH (NOLOCK) alias
    """
    pattern = re.compile(
        r'\b(FROM|JOIN)\s+'
        r'(\[[\w\s]+\]|[\w]+)\s+'
        r'WITH\s*\(\s*NOLOCK\s*\)\s+'
        r'(AS\s+)?'
        r'(\[[\w\s]+\]|[\w]+)',
        re.IGNORECASE,
    )
    new_sql, count = pattern.subn(
        lambda m: f"{m.group(1).upper()} {m.group(2)} "
                  f"{m.group(3) or ''}{m.group(4)} WITH (NOLOCK)",
        sql,
    )
    new_sql = re.sub(r'  +', ' ', new_sql)
    if count:
        log.info("[Antipattern] fix_nolock: moved WITH (NOLOCK) after alias in %d clause(s)", count)
        return new_sql
    return None


def fix_structural_antipatterns(sql: str) -> str:
    """Run only the structural-anti-pattern rewrites (Rules 10-12) on `sql`.

    Useful after `correct_sql` (which may introduce a destructive outer
    wrapper), where re-running the full domain business rules could double-
    inject default date filters or customer-type filters.

    Pure AST rewrite — zero LLM calls, zero DB queries. On parse failure or
    unexpected error, returns the input SQL unchanged.
    """
    if not sql or not sql.strip():
        return sql

    # Preserve fragile constructs that sqlglot's emitter mangles, then
    # restore them after the AST passes complete.
    from pipeline.sql_preserver import SQLPreserver
    from pipeline.sql_roundtrip import safe_emit
    from pipeline.sql_validator import validate_sql

    preserver = SQLPreserver()
    clean_sql, artifacts = preserver.preserve(sql)

    try:
        tree = sqlglot.parse_one(clean_sql, dialect="tsql")
    except Exception as exc:
        log.debug("[Antipattern] parse failed: %s — returning unchanged", exc)
        return sql
    if tree is None:
        return sql

    rewrites: List[str] = []
    new_tree = _unwrap_destructive_outer_top(tree)
    if new_tree is not tree:
        tree = new_tree
        rewrites.append("unwrap_outer_top")
    if _normalize_union_aliases(tree):
        rewrites.append("normalize_union_aliases")
    new_tree = _collapse_identical_union_branches(tree)
    if new_tree is not tree:
        tree = new_tree
        rewrites.append("collapse_identical_union")

    if not rewrites:
        return preserver.restore(sql, artifacts)

    rewritten = safe_emit(tree, fallback_sql=clean_sql, label="fix_structural_antipatterns")
    rewritten = preserver.restore(rewritten, artifacts)
    log.info("RULES 10-12 APPLIED: %s", ", ".join(rewrites))
    return rewritten


def _unwrap_destructive_outer_top(tree):
    """Rule 10.  Detect `SELECT TOP N * FROM (UNION ALL …) ORDER BY <col>`
    where each inner branch has GROUP BY; return the inner UNION instead.

    Such an outer wrapper is generated by sqlglot's T-SQL emitter when a
    UNION ALL has ORDER BY in both members: it strips TOP+ORDER BY from the
    second member and wraps the whole statement in an outer SELECT TOP N *
    FROM (…) ORDER BY.  Before unwrapping we restore the stripped limit and
    order to the second branch, recovering the original top+bottom intent.
    """
    if not isinstance(tree, exp.Select):
        return tree
    outer_limit = tree.args.get("limit")
    if outer_limit is None:
        return tree
    select_exprs = tree.expressions or []
    if not (len(select_exprs) == 1 and isinstance(select_exprs[0], exp.Star)):
        return tree

    from_clause = tree.args.get("from")
    if not from_clause:
        return tree
    sources = (
        list(from_clause.expressions)
        if hasattr(from_clause, "expressions") and from_clause.expressions
        else ([from_clause.this] if from_clause.this is not None else [])
    )
    if len(sources) != 1 or not isinstance(sources[0], exp.Subquery):
        return tree

    inner = sources[0].this
    if not isinstance(inner, exp.Union):
        return tree

    branches = _union_branches(inner)
    if len(branches) < 2:
        return tree
    if not all(b.args.get("group") for b in branches):
        return tree

    # Restore stripped TOP+ORDER BY to the last branch when the outer wrapper
    # carried them (sqlglot normalization side-effect).  Only do this when
    # the first branch already has a limit (so both are TOP-N queries) and
    # the outer has an ORDER BY that we can restore.
    outer_order = tree.args.get("order")
    first_branch = branches[0]
    last_branch = branches[-1]
    if (
        first_branch.args.get("limit") is not None
        and last_branch.args.get("limit") is None
        and outer_order is not None
    ):
        last_branch.set("limit", outer_limit.copy())
        last_branch.set("order", outer_order.copy())
        log.debug("RULE 10: restored TOP+ORDER BY to branch %d before unwrap", len(branches))

    log.debug(
        "RULE 10 APPLIED: unwrap outer SELECT TOP * FROM (UNION ALL …) ORDER BY "
        "wrapping %d GROUP-BY branches",
        len(branches),
    )
    return inner.copy()


def _normalize_union_aliases(tree) -> bool:
    """Rule 11. Rename mismatched aliases across UNION ALL branches so each
    positional column has the same name as the first branch.  In-place; returns
    True if anything changed.
    """
    changed = False
    for union in tree.find_all(exp.Union):
        if union.args.get("distinct"):
            continue
        branches = _union_branches(union)
        if len(branches) < 2:
            continue
        canonical = _branch_output_names(branches[0])
        if not canonical:
            continue
        for branch in branches[1:]:
            other = _branch_output_names(branch)
            if len(other) != len(canonical):
                continue
            for idx, (want, have) in enumerate(zip(canonical, other)):
                if want and have and want != have:
                    if _rename_branch_output(branch, idx, want):
                        changed = True
    if changed:
        log.debug("RULE 11 APPLIED: normalized mismatched UNION ALL aliases")
    return changed


def _collapse_identical_union_branches(tree):
    """Rule 12. Collapse UNION ALL where every branch has identical WHERE
    AND identical ORDER BY into a single branch.  When the union is the parse
    root, `replace()` cannot bubble back to the caller, so we return the
    replacement subtree directly.
    """
    new_root = None
    for union in list(tree.find_all(exp.Union)):
        if union.args.get("distinct"):
            continue
        branches = _union_branches(union)
        if len(branches) < 2:
            continue
        wheres = {_normalized_where(b) for b in branches}
        if len(wheres) != 1:
            continue  # WHEREs differ — not a redundant union
        orders = {_normalized_order(b) for b in branches}
        if len(orders) != 1:
            continue  # ORDER BY differs (likely top+bottom) — keep branches

        log.debug("RULE 12 APPLIED: collapsed %d identical UNION ALL branches", len(branches))
        replacement = branches[0].copy()
        if union is tree:
            new_root = replacement
        else:
            union.replace(replacement)
    return new_root if new_root is not None else tree


def _union_branches(union):
    """Recursively flatten a UNION tree into its leaf SELECT branches."""
    branches: List = []

    def _walk(node):
        if isinstance(node, exp.Union):
            _walk(node.this)
            _walk(node.expression)
        elif isinstance(node, exp.Select):
            branches.append(node)
        elif isinstance(node, exp.Subquery):
            _walk(node.this)

    _walk(union)
    return branches


def _branch_output_names(sel) -> List[Optional[str]]:
    """Positional output names — alias if present, column name otherwise."""
    out: List[Optional[str]] = []
    for expr in sel.expressions or []:
        if isinstance(expr, exp.Alias):
            out.append(expr.alias)
        elif isinstance(expr, exp.Column):
            out.append(expr.name)
        else:
            out.append(None)
    return out


def _rename_branch_output(sel, idx: int, new_name: str) -> bool:
    """Rename SELECT-list element at `idx` to alias `new_name`."""
    exprs = sel.expressions or []
    if idx >= len(exprs):
        return False
    target = exprs[idx]
    if isinstance(target, exp.Alias):
        target.set("alias", exp.to_identifier(new_name, quoted=False))
        return True
    exprs[idx] = exp.alias_(target.copy(), new_name)
    sel.set("expressions", exprs)
    return True


def _normalized_where(sel) -> str:
    w = sel.args.get("where")
    return (w.sql() if w else "").lower().strip()


def _normalized_order(sel) -> str:
    o = sel.args.get("order")
    return (o.sql() if o else "").lower().strip()
