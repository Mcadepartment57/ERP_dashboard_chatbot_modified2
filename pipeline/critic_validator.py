"""
CriticValidator: Deterministic, zero-query SQL validation for the Critic agent.

Validates generated SQL against:
1. Metric definitions â€” does SQL use the correct column/table for the requested business term?
2. Business rules â€” are mandatory filters present? (inversion of nl2sql_business_rules)
3. SQL self-consistency â€” GROUP BY matches SELECT, no aggregate on ID columns, etc.
4. Result shape expectations â€” row count matches intent

All checks are zero-cost â€” no additional DB queries or LLM calls.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, TYPE_CHECKING

import sqlglot
from sqlglot import exp

from utils.logger import log
from pipeline.sql_date_introspection import sql_has_date_context

if TYPE_CHECKING:
    from schema.schema_registry import SchemaRegistry


# Severity levels for validation findings
SEVERITY_HIGH = "high"
SEVERITY_MEDIUM = "medium"
SEVERITY_LOW = "low"


@dataclass
class ValidationWarning:
    severity: str          # SEVERITY_HIGH | SEVERITY_MEDIUM | SEVERITY_LOW
    category: str          # e.g. "metric_compliance", "missing_filter", "structural"
    message: str           # Human-readable explanation
    suggestion: str        # Actionable hint for SQL correction
    fixable: bool          # True if this can be fixed by a corrective SQL rewrite


@dataclass
class ValidatorResult:
    warnings: List[ValidationWarning]
    has_high_severity: bool
    has_medium_severity: bool
    replan_hints: List[str]          # All HIGH-severity hints
    best_replan_hint: Optional[str]  # First HIGH hint (used as replan_hint)
    confidence_override: Optional[str]  # None = no override

    @classmethod
    def clean(cls) -> "ValidatorResult":
        return cls(
            warnings=[],
            has_high_severity=False,
            has_medium_severity=False,
            replan_hints=[],
            best_replan_hint=None,
            confidence_override=None,
        )

def _frame_allows_scalar_prior_total(query_frame: Dict[str, Any]) -> bool:
    """Allow inherited dimensions to act as context for scalar total follow-ups."""
    if not query_frame:
        return False
    intent = str(query_frame.get("intent") or "").strip().lower()
    metric = str(query_frame.get("metric") or "").strip().lower()
    metric_family = str(query_frame.get("metric_family") or "").strip().lower()
    result_scope = str(query_frame.get("result_scope") or "").strip().lower()
    if result_scope != "prior_result":
        return False
    if query_frame.get("limit") or query_frame.get("sort") or query_frame.get("grain"):
        return False
    return (
        intent in {"total_amounts", "total", "aggregation"}
        and metric in {"total_amount", "total", "amount", "net_total", "sales"}
        and metric_family in {"financial", "taxable_sales", ""}
    )


def _sql_satisfies_rank_position(sql: str, rank_position: int) -> bool:
    """Return whether SQL asks for one ordinal rank, not a top-N list."""
    if rank_position <= 0:
        return False
    # Rank 1 is semantically equivalent to a single ordered result. A plain
    # TOP 1/FETCH 1 + ORDER BY is the normal efficient form for "highest",
    # "top", "best", etc.; requiring a window function here rejects correct SQL.
    if rank_position == 1 and _outer_limit_value(sql) == 1 and _outer_order_direction(sql):
        return True
    normalized = re.sub(r"\s+", " ", sql or "")
    if not re.search(r"\b(?:DENSE_RANK|ROW_NUMBER|RANK)\s*\(\s*\)\s*OVER\s*\(", normalized, re.IGNORECASE):
        return False
    return bool(re.search(
        rf"\b(?:rank|rnk|rn|rownum|row_number)\b\s*=\s*{rank_position}\b",
        normalized,
        re.IGNORECASE,
    ))


def _outer_select(sql: str) -> Optional[exp.Select]:
    """Return the final result-producing SELECT when it can be parsed."""
    try:
        tree = sqlglot.parse_one(sql or "", dialect="tsql")
    except Exception:
        return None
    node = tree
    while isinstance(node, (exp.Subquery, exp.Paren)):
        node = node.this
    if isinstance(node, exp.Select):
        return node
    if isinstance(node, exp.Union):
        right = node.expression
        while isinstance(right, (exp.Subquery, exp.Paren)):
            right = right.this
        if isinstance(right, exp.Select):
            return right
    return next(tree.find_all(exp.Select), None)


def _outer_limit_value(sql: str) -> Optional[int]:
    """Extract the outer row cap from TOP/FETCH/LIMIT via SQL AST evidence."""
    select = _outer_select(sql)
    if not select:
        return None
    limit_expr = select.args.get("limit")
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
    match = re.search(r"\b(?:TOP|LIMIT|FETCH\s+(?:NEXT|FIRST))\s+\(?(\d+)\)?\b", sql or "", re.IGNORECASE)
    return int(match.group(1)) if match else None


def _outer_order_direction(sql: str) -> Optional[str]:
    """Return ASC/DESC for the outer ORDER BY's first sort expression."""
    select = _outer_select(sql)
    order = select.args.get("order") if select else None
    if not order:
        return None
    expressions = getattr(order, "expressions", None) or []
    if not expressions:
        return None
    first = expressions[0]
    if not isinstance(first, exp.Ordered):
        return None
    return "desc" if bool(first.args.get("desc")) else "asc"

class CriticValidator:
    """
    Runs all deterministic SQL validation checks.

    Designed to be called by the Critic agent after SQL execution.
    Zero LLM calls, zero DB queries.
    """

    def __init__(
        self,
        schema_registry: "SchemaRegistry",
    ):
        self._registry = schema_registry

    def validate_all(
        self,
        sql: str,
        query: str,
        rows: List[dict],
        row_count: int,
        intent: str,
        columns: List[str],
        query_frame: Optional[Dict[str, Any]] = None,
    ) -> ValidatorResult:
        """
        Run all validation layers and aggregate results.

        Args:
            sql: The generated SQL query
            query: The original user query
            rows: Result rows from execution
            row_count: Number of rows returned
            intent: Router intent (e.g. "db_query")
            columns: Column names from the result
        """
        all_warnings: List[ValidationWarning] = []

        all_warnings.extend(self._check_metric_compliance(sql, query))
        all_warnings.extend(self._check_business_rules(sql, query))
        all_warnings.extend(self._check_sql_self_consistency(sql))
        all_warnings.extend(self._check_result_shape(sql, query, rows, row_count, intent, columns))
        all_warnings.extend(self._check_query_frame_alignment(sql, query_frame or {}))

        # â”€â”€ Anti-pattern cluster escalation â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        # A cluster of structural warnings on SELECT-vs-GROUP-BY mismatches
        # almost always means a malformed UNION ALL (mismatched aliases /
        # non-aggregated columns across branches). Individually those are
        # SEVERITY_MEDIUM, so the existing replan path at agents/critic.py
        # never triggers. Promote the cluster to a single SEVERITY_HIGH
        # warning with a focused fix instruction so the Critic's replan loop
        # can take one corrective pass.
        structural_groupby = [
            w for w in all_warnings
            if w.category == "structural"
            and "not present in GROUP BY" in w.message
        ]
        sql_has_union = bool(sql) and "UNION ALL" in sql.upper()
        if sql_has_union and len(structural_groupby) >= 3:
            all_warnings.append(ValidationWarning(
                severity=SEVERITY_HIGH,
                category="structural",
                message=(
                    "UNION ALL has multiple non-aggregated SELECT columns "
                    "missing from GROUP BY across branches â€” likely mismatched "
                    "aliases. UNION ALL uses positional column matching, so "
                    "all branches must select identical column names."
                ),
                suggestion=(
                    "Rewrite the UNION ALL so every branch uses identical "
                    "column aliases. If the query asks for two distinct "
                    "result sets (e.g. top + bottom), split into separate "
                    "plan_steps and let the merger combine them â€” do not "
                    "label branches with different first-column names like "
                    "TopCustomer vs LastCustomer."
                ),
                fixable=True,
            ))

        has_high = any(w.severity == SEVERITY_HIGH for w in all_warnings)
        has_medium = any(w.severity == SEVERITY_MEDIUM for w in all_warnings)
        replan_hints = [w.suggestion for w in all_warnings if w.severity == SEVERITY_HIGH]

        confidence_override: Optional[str] = None
        if has_high:
            confidence_override = "low"
        elif has_medium:
            confidence_override = "medium"

        result = ValidatorResult(
            warnings=all_warnings,
            has_high_severity=has_high,
            has_medium_severity=has_medium,
            replan_hints=replan_hints,
            best_replan_hint=replan_hints[0] if replan_hints else None,
            confidence_override=confidence_override,
        )

        log.debug(
            "[CriticValidator] sql=%s severity=high=%s medium=%s hints=%s",
            bool(sql), has_high, has_medium, len(replan_hints),
        )

        return result

    # â”€â”€ Layer 1: Metric Compliance â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    def _check_metric_compliance(self, sql: str, query: str) -> List[ValidationWarning]:
        """
        Check if the SQL uses the correct column/table for business terms in the query.

        Uses METRIC_DEFINITIONS from semantic_layer to pin business terms to exact
        SQL expressions. E.g.:
        - "quantity" â†’ must use v_invoicedetail (not V_InvoiceHeader)
        - "revenue" â†’ must reference returns table for net-of-returns calculation
        - "sales" â†’ must use [Net Total] (not [Gross Total])
        """
        warnings: List[ValidationWarning] = []
        sql_upper = sql.upper()
        q_lower = query.lower()

        # Quantity check: must use V_InvoiceDetail (one row per line item)
        # V_InvoiceHeader has one row per invoice, so SUM(InvoiceQty) on header is wrong
        quantity_terms = {"quantity", "quantities", "units sold", "units", "invoice qty", "product quantity"}
        if any(term in q_lower for term in quantity_terms):
            if "V_INVOICEDETAIL" not in sql_upper and "V_INVOICEHEADER" in sql_upper:
                # Only flag if InvoiceQty column appears in the SQL
                invoice_qty_in_sql = "[INVOICE QTY]" in sql_upper or "[Invoice Qty]" in sql_upper
                if invoice_qty_in_sql or "SUM(" in sql_upper:
                    warnings.append(ValidationWarning(
                        severity=SEVERITY_HIGH,
                        category="metric_compliance",
                        message="Query asks for quantity but SQL uses V_InvoiceHeader. "
                                "V_InvoiceHeader has one row per invoice (aggregate), "
                                "while quantity data lives in V_InvoiceDetail (one row per line item). "
                                "SUM([Invoice Qty]) on V_InvoiceHeader will give wrong results.",
                        suggestion="Join V_InvoiceDetail instead of V_InvoiceHeader for quantity aggregates, "
                                  "or use SUM(v_invoicedetail.[Invoice Qty]).",
                        fixable=True,
                    ))

        # Revenue check: must include returns subtraction
        revenue_terms = {"revenue", "net revenue"}
        if any(term in q_lower for term in revenue_terms):
            # METRIC_DEFINITIONS["revenue"] says "net-of-returns subtract SUM(V_SLRETURN_HEAD.[Net Total])"
            if "V_SLRETURN_HEAD" not in sql_upper and "SLRETURN" not in sql_upper:
                # Revenue without returns subtraction
                warnings.append(ValidationWarning(
                    severity=SEVERITY_MEDIUM,
                    category="metric_compliance",
                    message="Query asks for 'revenue' but SQL does not reference the sales returns table. "
                            "Revenue = Invoice Net Total minus Sales Returns. "
                            "Without V_SLRETURN_HEAD, returns are not excluded.",
                    suggestion="Add LEFT JOIN to V_SLRETURN_HEAD and subtract SUM(V_SLRETURN_HEAD.[Net Total]) "
                              "from SUM(V_InvoiceHeader.[Net Total]).",
                    fixable=True,
                ))

        # Gross sales check: must use Gross Total, not Net Total
        gross_terms = {"gross sales", "gross total", "gross revenue", "vat inclusive sales"}
        if any(term in q_lower for term in gross_terms):
            if "GROSS TOTAL" in sql_upper and "NET TOTAL" not in sql_upper:
                pass  # Correct: using Gross Total but not Net Total
            elif "NET TOTAL" in sql_upper and "GROSS TOTAL" not in sql_upper:
                warnings.append(ValidationWarning(
                    severity=SEVERITY_MEDIUM,
                    category="metric_compliance",
                    message="Query asks for gross sales but SQL uses [Net Total] column. "
                            "Gross total = Net Total + VAT (typically 5-18% higher).",
                    suggestion="Replace SUM([Net Total]) with SUM([Gross Total]) in V_InvoiceHeader.",
                    fixable=True,
                ))

        # Sales/Net total: should use Net Total, not Gross Total (if Gross Total is present)
        sales_terms = {"total sales", "net sales", "sales amount"}
        if any(term in q_lower for term in sales_terms):
            if "GROSS TOTAL" in sql_upper and "NET TOTAL" not in sql_upper:
                # Check if it's an aggregation (sum/avg) vs display column
                if "SUM(" in sql_upper or "AVG(" in sql_upper:
                    warnings.append(ValidationWarning(
                        severity=SEVERITY_MEDIUM,
                        category="metric_compliance",
                        message="Query asks for sales but SQL uses [Gross Total] instead of [Net Total]. "
                                "Net Total (VAT-exclusive) is the standard 'sales' figure.",
                        suggestion="Replace SUM([Gross Total]) with SUM([Net Total]).",
                        fixable=True,
                    ))

        exclude_tax_terms = (
            "before gst", "before vat", "before tax",
            "excluding gst", "excluding vat", "excluding tax",
            "without gst", "without vat", "without tax",
            "ex gst", "ex-gst", "ex vat", "ex-vat",
            "net of gst", "net of vat", "net of tax",
        )
        include_tax_terms = (
            "after gst", "after vat", "after tax",
            "including gst", "including vat", "including tax",
            "with gst", "with vat", "with tax",
        )
        asks_excluding_tax = any(term in q_lower for term in exclude_tax_terms)
        asks_including_tax = any(term in q_lower for term in include_tax_terms)
        tax_col_present = "GST AMOUNT" in sql_upper or "VAT AMOUNT" in sql_upper
        net_pos = sql_upper.find("NET TOTAL")
        minus_pos = sql_upper.find("-", net_pos if net_pos >= 0 else 0)
        tax_after_minus = (
            minus_pos >= 0
            and (
                sql_upper.find("GST AMOUNT", minus_pos) >= 0
                or sql_upper.find("VAT AMOUNT", minus_pos) >= 0
            )
        )
        subtracts_tax = bool(tax_col_present and net_pos >= 0 and tax_after_minus)
        if asks_excluding_tax and not subtracts_tax:
            warnings.append(ValidationWarning(
                severity=SEVERITY_HIGH,
                category="metric_compliance",
                message="Query asks for sales before/excluding GST or VAT, but SQL does not subtract the tax amount from Net Total.",
                suggestion=(
                    "For before/excluding GST/VAT sales, use "
                    "SUM([Net Total] - CONVERT(DECIMAL(18,2), [GST Amount])) "
                    "or the available VAT Amount column. Preserve all GROUP BY, "
                    "filters, TOP, and ORDER BY clauses."
                ),
                fixable=True,
            ))
        if asks_including_tax and subtracts_tax:
            warnings.append(ValidationWarning(
                severity=SEVERITY_HIGH,
                category="metric_compliance",
                message="Query asks for sales after/including GST or VAT, but SQL subtracts the tax amount.",
                suggestion=(
                    "For after/including GST/VAT sales, use SUM([Net Total]) "
                    "without subtracting GST/VAT Amount. Preserve all GROUP BY, "
                    "filters, TOP, and ORDER BY clauses."
                ),
                fixable=True,
            ))

        return warnings

    def _check_query_frame_alignment(
        self,
        sql: str,
        query_frame: Dict[str, Any],
    ) -> List[ValidationWarning]:
        """Validate SQL against the normalized conversation frame.

        This catches continuation failures where the standalone text is terse
        but the frame still knows the intended metric, dimension, limit, sort,
        period, and tax mode.
        """
        warnings: List[ValidationWarning] = []
        if not sql or not query_frame:
            return warnings

        sql_upper = sql.upper()

        limit = query_frame.get("limit")
        try:
            limit_int = int(limit) if limit is not None else None
        except Exception:
            limit_int = None
        try:
            rank_position = int(query_frame.get("rank_position") or 0)
        except Exception:
            rank_position = 0
        actual_limit = _outer_limit_value(sql)
        if rank_position and not _sql_satisfies_rank_position(sql, rank_position):
            warnings.append(ValidationWarning(
                severity=SEVERITY_HIGH,
                category="frame_alignment",
                message=(
                    f"Query frame asks for rank position {rank_position}, but SQL does not filter "
                    f"a window rank to {rank_position}."
                ),
                suggestion=(
                    "Use DENSE_RANK() or ROW_NUMBER() over the requested metric and filter the "
                    f"outer query to rank_position {rank_position}. Preserve the frame dimension, "
                    "period, filters, and sort direction."
                ),
                fixable=True,
            ))
        if limit_int and not rank_position:
            if actual_limit != limit_int:
                warnings.append(ValidationWarning(
                    severity=SEVERITY_HIGH,
                    category="frame_alignment",
                    message=(
                        f"Query frame asks for {limit_int} result rows, but SQL outer row limit "
                        f"is {actual_limit if actual_limit is not None else 'missing'}."
                    ),
                    suggestion=(
                        f"Preserve the query_frame limit. Add an outer TOP/FETCH limit of {limit_int} "
                        "and keep all existing filters, joins, GROUP BY, and metric expressions."
                    ),
                    fixable=True,
                ))
            expected_sort = (query_frame.get("sort") or "desc").lower()
            if expected_sort in {"asc", "desc"}:
                actual_sort = _outer_order_direction(sql)
                if not actual_sort:
                    warnings.append(ValidationWarning(
                        severity=SEVERITY_HIGH,
                        category="frame_alignment",
                        message=f"Query frame asks for a ranked result, but SQL has no ORDER BY {expected_sort.upper()}.",
                        suggestion=(
                            "Add ORDER BY on the aggregate metric in the "
                            f"{expected_sort.upper()} direction. Preserve the "
                            "query_frame dimension, limit, period, and filters."
                        ),
                        fixable=True,
                    ))
                elif actual_sort != expected_sort:
                    warnings.append(ValidationWarning(
                        severity=SEVERITY_HIGH,
                        category="frame_alignment",
                        message=(
                            "Query frame sort direction does not match SQL "
                            f"ORDER BY direction. Expected {expected_sort.upper()}."
                        ),
                        suggestion=(
                            "Change the ORDER BY direction to "
                            f"{expected_sort.upper()} while preserving the same "
                            "aggregate metric and filters."
                        ),
                        fixable=True,
                    ))

        dimension = (query_frame.get("dimension") or "").lower()
        dim_candidates = self._dimension_candidates(dimension)
        if (
            dim_candidates
            and not _frame_allows_scalar_prior_total(query_frame)
            and not _sql_contains_any_column(sql, dim_candidates)
        ):
            warnings.append(ValidationWarning(
                severity=SEVERITY_HIGH,
                category="frame_alignment",
                message=(
                    f"Query frame dimension is '{query_frame.get('dimension')}', "
                    "but SQL does not select or group by a matching dimension column."
                ),
                suggestion=(
                    "Regenerate SQL using the query_frame dimension. Select that "
                    "dimension column, GROUP BY it when aggregating, and preserve "
                    "the metric, period, tax mode, TOP, and ORDER BY."
                ),
                fixable=True,
            ))

        period_keyword = query_frame.get("period_keyword")
        if period_keyword and not _sql_has_date_filter(sql_upper, self._registry):
            warnings.append(ValidationWarning(
                severity=SEVERITY_HIGH,
                category="frame_alignment",
                message=(
                    f"Query frame period is '{period_keyword}', but SQL does not show a date filter."
                ),
                suggestion=(
                    "Add a WHERE date filter that matches the query_frame period. "
                    "Use the date column from the schema registry and preserve "
                    "the frame's dimension, metric, tax mode, TOP, and ORDER BY."
                ),
                fixable=True,
            ))
        elif period_keyword:
            period_match = _date_filter_matches_keyword(sql, str(period_keyword), self._registry)
            if period_match is False:
                warnings.append(ValidationWarning(
                    severity=SEVERITY_HIGH,
                    category="frame_alignment",
                    message=(
                        f"Query frame period is '{period_keyword}', but SQL date literals "
                        "do not match that month."
                    ),
                    suggestion=(
                        "Replace the existing date predicate with a half-open "
                        f"range for date_keyword={period_keyword}. Preserve the "
                        "frame's dimension, metric, tax mode, TOP, and ORDER BY."
                    ),
                    fixable=True,
                ))

        metric = (query_frame.get("metric") or "").lower()
        if metric == "sales" and "GROSS TOTAL" in sql_upper and "NET TOTAL" not in sql_upper:
            warnings.append(ValidationWarning(
                severity=SEVERITY_HIGH,
                category="frame_alignment",
                message="Query frame metric is sales, but SQL uses Gross Total instead of Net Total.",
                suggestion="Use SUM([Net Total]) for sales unless query_frame tax_mode says to subtract GST/VAT.",
                fixable=True,
            ))

        tax_mode = query_frame.get("tax_mode")
        subtracts_tax = _sql_subtracts_tax(sql_upper)
        if tax_mode == "excluding_gst" and not subtracts_tax:
            warnings.append(ValidationWarning(
                severity=SEVERITY_HIGH,
                category="frame_alignment",
                message="Query frame tax_mode is excluding_gst, but SQL does not subtract GST/VAT amount.",
                suggestion=(
                    "Use SUM([Net Total] - CONVERT(DECIMAL(18,2), [GST Amount])) "
                    "or the available VAT Amount column. Preserve the frame's "
                    "dimension, period, TOP, and ORDER BY."
                ),
                fixable=True,
            ))
        elif tax_mode == "including_gst" and subtracts_tax:
            warnings.append(ValidationWarning(
                severity=SEVERITY_HIGH,
                category="frame_alignment",
                message="Query frame tax_mode is including_gst, but SQL subtracts GST/VAT amount.",
                suggestion=(
                    "Use SUM([Net Total]) without subtracting GST/VAT Amount. "
                    "Preserve the frame's dimension, period, TOP, and ORDER BY."
                ),
                fixable=True,
            ))

        return warnings

    # â”€â”€ Layer 2: Business Rule Inversion â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    def _check_business_rules(self, sql: str, query: str) -> List[ValidationWarning]:
        """
        Invert the rules from nl2sql_business_rules.py to detect missing mandatory filters.

        Checks:
        - V_InvoiceDetail â†’ [Transaction Type] = 'Trading'
        - Customer queries â†’ [Customer Type] IN ('Customer', 'Both')
        - Balance/outstanding â†’ balance_col > 0
        """
        warnings: List[ValidationWarning] = []
        sql_upper = sql.upper()
        sql_lower = sql.lower()
        q_lower = query.lower()

        # Transaction Type filter for V_InvoiceDetail
        # V_InvoiceDetail contains Trading + Manpower + Equipment transactions.
        # User typically wants Trading only unless explicitly asking about all types.
        if "V_INVOICEDETAIL" in sql_upper:
            tx_filter_present = "[TRANSACTION TYPE]" in sql_upper and "TRADING" in sql_upper
            if not tx_filter_present:
                # Check if it's an aggregation query (not a raw lookup by type)
                is_aggregation = "SUM(" in sql_upper or "COUNT(" in sql_upper or "AVG(" in sql_upper
                if is_aggregation or "GROUP BY" not in sql_upper:
                    warnings.append(ValidationWarning(
                        severity=SEVERITY_HIGH,
                        category="missing_filter",
                        message="V_InvoiceDetail is used but [Transaction Type] = 'Trading' filter is missing. "
                                "V_InvoiceDetail contains Trading, Manpower, and Equipment transactions. "
                                "Without this filter, quantity/amount aggregates will include non-trading rows.",
                        suggestion="Add AND [Transaction Type] = 'Trading' to the WHERE clause.",
                        fixable=True,
                    ))

        # Customer Type filter
        customer_keywords = {
            "customer", "customers", "client", "clients",
            "buyer", "buyers",
        }
        is_customer_query = any(kw in q_lower for kw in customer_keywords)
        if is_customer_query and "V_INVOICEHEADER" in sql_upper:
            ct_filter_present = "[CUSTOMER TYPE]" in sql_upper
            if not ct_filter_present:
                warnings.append(ValidationWarning(
                    severity=SEVERITY_MEDIUM,
                    category="missing_filter",
                    message="Customer query uses V_InvoiceHeader but [Customer Type] filter is missing. "
                            "V_InvoiceHeader includes Customer + Both + Supplier rows. "
                            "Without Customer Type = 'Customer' or 'Both', Supplier invoices are included.",
                    suggestion="Add AND [Customer Type] IN ('Customer', 'Both') to the WHERE clause.",
                    fixable=True,
                ))

        # Balance/Outstanding/Pending queries
        balance_keywords = {
            "pending", "outstanding", "unpaid", "due", "owed",
            "receivable", "arrears", "overdue", "balance",
        }
        is_balance_query = any(kw in q_lower for kw in balance_keywords)
        if is_balance_query and ("V_INVOICEHEADER" in sql_upper or "V_CUSTOMERBALANCES" in sql_upper):
            # Check if balance column is filtered (should be > 0)
            # First, get the balance column name from schema registry
            balance_col = self._get_balance_column()
            if balance_col:
                col_lower = balance_col.lower()
                has_balance_filter = (
                    col_lower in sql_lower
                    and (
                        "> 0" in sql_lower
                        or "<>" in sql_lower
                        or "!=" in sql_lower
                    )
                )
                if not has_balance_filter:
                    warnings.append(ValidationWarning(
                        severity=SEVERITY_MEDIUM,
                        category="missing_filter",
                        message=f"Balance/outstanding query but [{balance_col}] > 0 filter is missing. "
                                f"Without this, zero or credit-balance entries are included.",
                        suggestion=f"Add AND [{balance_col}] > 0 to the WHERE clause.",
                        fixable=True,
                    ))

        return warnings

    # â”€â”€ Layer 3: SQL Self-Consistency â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    def _check_sql_self_consistency(self, sql: str) -> List[ValidationWarning]:
        """
        Parse SQL AST and check structural correctness.

        Uses sqlglot (already a project dependency) to:
        - Detect SUM/AVG/COUNT on never-aggregate columns (ID/Code columns)
        - Verify GROUP BY columns match non-aggregate SELECT columns
        - Detect LIKE on dimension col without SELECT/GROUP BY inclusion
        """
        warnings: List[ValidationWarning] = []

        try:
            import sqlglot
            from sqlglot import exp
        except ImportError:
            log.warning("[CriticValidator] sqlglot not available â€” skipping self-consistency checks")
            return warnings

        if not sql or not sql.strip():
            return warnings

        try:
            tree = sqlglot.parse_one(sql, dialect="tsql")
        except Exception as exc:
            log.debug("[CriticValidator] SQL parse failed: %s", exc)
            return warnings

        # Check 1: No aggregate on never_aggregate columns
        # Get columns with never_aggregate=True from schema
        # COUNT(DISTINCT id_col) is always valid â€” it counts unique records.
        # Only SUM/AVG/Max/Min make no sense on ID columns.
        never_agg_cols = self._get_never_aggregate_columns()
        if never_agg_cols:
            for node in tree.walk():
                if isinstance(node, (exp.Sum, exp.Avg, exp.Max, exp.Min)):
                    # Check if the aggregate operates on a never-aggregate column
                    for col in node.find_all(exp.Column):
                        col_name = col.name.strip().strip("[]").lower()
                        if col_name in never_agg_cols:
                            warnings.append(ValidationWarning(
                                severity=SEVERITY_HIGH,
                                category="structural",
                                message=f"SQL uses {node.__class__.__name__} on column [{col.name}] "
                                        "which is an ID/Code column and should never be aggregated.",
                                suggestion=f"Remove {node.__class__.__name__}([{col.name}]) â€” aggregate on "
                                          "metric columns (amount, quantity, balance) instead.",
                                fixable=True,
                            ))
                elif isinstance(node, exp.Count):
                    # COUNT(col) without DISTINCT on an ID column is suspicious (use COUNT(*) instead).
                    # COUNT(DISTINCT id_col) is valid and must NOT be flagged.
                    arg = node.this
                    if isinstance(arg, exp.Distinct):
                        continue  # COUNT(DISTINCT ...) â€” always valid
                    for col in node.find_all(exp.Column):
                        col_name = col.name.strip().strip("[]").lower()
                        if col_name in never_agg_cols:
                            warnings.append(ValidationWarning(
                                severity=SEVERITY_HIGH,
                                category="structural",
                                message=f"SQL uses Count on column [{col.name}] "
                                        "which is an ID/Code column and should never be aggregated.",
                                suggestion=f"Replace Count([{col.name}]) with COUNT(*) to count all rows, "
                                          "or COUNT(DISTINCT [{col.name}]) to count unique records.",
                                fixable=True,
                            ))

        # Check 2: GROUP BY must include all non-aggregate SELECT columns
        for select in tree.find_all(exp.Select):
            # Collect columns in SELECT that are not wrapped in aggregates
            select_expressions = select.expressions or []
            group_by = select.args.get("group")

            if group_by and select_expressions:
                # Get GROUP BY column names
                group_by_cols: set = set()
                for node in group_by.expressions:
                    if isinstance(node, exp.Column):
                        group_by_cols.add(node.name.strip().strip("[]").lower())
                    if isinstance(node, exp.Alias):
                        warnings.append(ValidationWarning(
                            severity=SEVERITY_MEDIUM,
                            category="structural",
                            message=f"GROUP BY uses alias [{node.alias}] â€” T-SQL requires actual column names, not aliases.",
                            suggestion=f"Replace [{node.alias}] with the actual column name in GROUP BY.",
                            fixable=True,
                        ))

                # Check each SELECT column that has an aggregate
                for expr in select_expressions:
                    # This is a non-aggregate column if it has no aggregate wrapping
                    has_agg = any(
                        isinstance(expr, (exp.Sum, exp.Avg, exp.Count, exp.Max, exp.Min))
                        or (isinstance(expr, exp.Alias) and isinstance(expr.this, (exp.Sum, exp.Avg, exp.Count, exp.Max, exp.Min)))
                        for _ in [1]
                    )
                    if has_agg:
                        continue
                    # Non-aggregate column in SELECT
                    col_in_select = _get_select_column_name(expr)
                    if col_in_select:
                        col_lower = col_in_select.lower().strip().strip("[]")
                        if col_lower not in group_by_cols:
                            # It's a column reference (not an aggregate, not a literal)
                            # Check if it's a valid column (not SQL function)
                            if col_lower.upper() not in {"TOP", "DISTINCT", "ALL"}:
                                warnings.append(ValidationWarning(
                                    severity=SEVERITY_MEDIUM,
                                    category="structural",
                                    message=f"SELECT has column [{col_in_select}] not present in GROUP BY. "
                                            "In T-SQL with aggregate+GROUP BY, all non-aggregate columns "
                                            "must appear in GROUP BY.",
                                    suggestion=f"Add [{col_in_select}] to GROUP BY clause, or wrap in aggregate.",
                                    fixable=True,
                                ))

        # Check 3: LIKE on dimension column without GROUP BY
        # This is already handled by nl2sql_business_rules._enforce_like_filter_group_by
        # But we can add a heuristic here for early detection
        q_lower = sql.lower()
        like_dim_patterns = ["[customer name] like", "[product name] like", "[salesman] like"]
        has_like = any(p in q_lower for p in like_dim_patterns)
        has_agg_like = has_like and ("sum(" in q_lower or "count(" in q_lower)
        if has_agg_like:
            # Check if the LIKE'd dimension column is in the SELECT list
            # This is advisory â€” nl2sql_business_rules handles the actual fix
            pass  # Advisory only â€” no warning here since business rules handles it

        return warnings

    # â”€â”€ Layer 4: Result Shape â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    def _check_result_shape(
        self,
        sql: str,
        query: str,
        rows: List[dict],
        row_count: int,
        intent: str,
        columns: List[str],
    ) -> List[ValidationWarning]:
        """
        Check if the result shape matches user expectations based on query intent.

        Not definitive â€” shape mismatches can be legitimate data (e.g., no sales this month).
        Only flags as MEDIUM severity to avoid blocking valid empty/short results.
        """
        warnings: List[ValidationWarning] = []
        q_lower = query.lower()

        # Aggregation query without GROUP BY should return 1 row
        agg_keywords = {"total", "sum", "count", "average", "avg", "how much", "how many"}
        is_agg_query = any(kw in q_lower for kw in agg_keywords)
        has_group_by = "GROUP BY" in (sql or "").upper()

        if is_agg_query and not has_group_by:
            # Expecting 1 row
            if row_count == 0:
                # Zero rows for an aggregation is unusual but legitimate (no data)
                warnings.append(ValidationWarning(
                    severity=SEVERITY_MEDIUM,
                    category="result_shape",
                    message="Aggregation query returned 0 rows. "
                            "Either there is no data for this query, or the WHERE clause is too restrictive.",
                    suggestion="Check if the date filter and entity filters are correct.",
                    fixable=False,  # Not fixable by SQL rewrite â€” it's a data issue
                ))
            elif row_count > 5:
                # Aggregation returning many rows â€” possibly unintended GROUP BY
                warnings.append(ValidationWarning(
                    severity=SEVERITY_MEDIUM,
                    category="result_shape",
                    message=f"Aggregation query returned {row_count} rows. "
                            "Expected 1 row for a total/sum/count query. "
                            "The SQL may have an unintended GROUP BY clause.",
                    suggestion="Review SQL â€” remove GROUP BY if not intended, or add TOP 1 if only the first result is needed.",
                    fixable=True,
                ))

        # Ranking query (top N)
        top_match = _extract_top_n(query)
        if top_match:
            expected_n = top_match
            if row_count > expected_n + 5:  # Allow small margin for ties
                warnings.append(ValidationWarning(
                    severity=SEVERITY_MEDIUM,
                    category="result_shape",
                    message=f"Query asks for top {expected_n} but returned {row_count} rows. "
                            "Expected at most {expected_n} rows (allowing extra for ties).",
                    suggestion=f"Add TOP {expected_n} to the SELECT clause.",
                    fixable=True,
                ))

        # List all / show all with very few rows
        list_all_keywords = {"list all", "show all", "get all", "display all"}
        is_list_all = any(kw in q_lower for kw in list_all_keywords)
        if is_list_all and row_count == 1:
            warnings.append(ValidationWarning(
                severity=SEVERITY_LOW,
                category="result_shape",
                message="'List all' returned only 1 row. Expected multiple results. "
                        "Either there is only one matching record, or filters may be too restrictive.",
                suggestion="Verify the filters â€” if no date was specified, the query defaults to this month.",
                fixable=False,
            ))

        return warnings

    # â”€â”€ Helpers â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    def _get_balance_column(self) -> Optional[str]:
        """Get the balance/outstanding column name from schema registry.
        Uses get_merged_metric_columns() to find "balance" across all tables."""
        try:
            if not self._registry:
                return None
            metric_cols = self._registry.get_merged_metric_columns()
            return metric_cols.get("balance") or metric_cols.get("net_total")
        except Exception:
            return None

    def _get_never_aggregate_columns(self) -> set:
        """Get all column names flagged as never_aggregate from schema."""
        cols: set = set()
        try:
            for table in self._registry.tables.values():
                for col in table.columns:
                    if getattr(col, "never_aggregate", False):
                        cols.add(col.name.strip().strip("[]").lower())
        except Exception:
            pass
        return cols

    def _dimension_candidates(self, dimension: str) -> List[str]:
        """Return schema columns that can satisfy a frame dimension."""
        if not dimension or not self._registry:
            return []
        dim = dimension.lower()
        wanted = None
        if "customer" in dim or "client" in dim:
            wanted = "customer"
        elif "product" in dim or "item" in dim:
            wanted = "product"
        elif "salesman" in dim or "salesperson" in dim or "salesmen" in dim:
            wanted = "salesman"
        elif "location" in dim or "city" in dim or "region" in dim:
            wanted = "location"
        if not wanted:
            return []

        candidates: List[str] = []
        try:
            for tname in self._registry.column_roles:
                roles = self._registry.get_roles(tname)
                for key, col in (roles.get("entity_columns") or {}).items():
                    if wanted in str(key).lower() and col:
                        candidates.append(str(col))
                for col in roles.get("dimension_columns") or []:
                    if wanted in str(col).lower():
                        candidates.append(str(col))
        except Exception:
            pass
        if not candidates:
            candidates.append(wanted)
        return sorted(set(candidates))


# â”€â”€ Utility functions â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def _normalize_sql_identifier(text: str) -> str:
    return re.sub(r"[^A-Z0-9]+", "", (text or "").upper())


def _sql_contains_any_column(sql: str, columns: List[str]) -> bool:
    normalized_sql = _normalize_sql_identifier(sql)
    return any(_normalize_sql_identifier(col) in normalized_sql for col in columns if col)


def _sql_subtracts_tax(sql_upper: str) -> bool:
    tax_col_present = "GST AMOUNT" in sql_upper or "VAT AMOUNT" in sql_upper
    net_pos = sql_upper.find("NET TOTAL")
    minus_pos = sql_upper.find("-", net_pos if net_pos >= 0 else 0)
    tax_after_minus = (
        minus_pos >= 0
        and (
            sql_upper.find("GST AMOUNT", minus_pos) >= 0
            or sql_upper.find("VAT AMOUNT", minus_pos) >= 0
        )
    )
    return bool(tax_col_present and net_pos >= 0 and tax_after_minus)


def _sql_has_date_filter(sql_upper: str, schema_registry=None) -> bool:
    return sql_has_date_context(sql_upper, schema_registry)


def _date_filter_matches_keyword(sql: str, date_keyword: str, schema_registry=None) -> Optional[bool]:
    """Validate DATEFROMPARTS month literals for explicit month frames.

    Returns None when the SQL shape cannot be checked deterministically.
    """
    match = re.match(r"^EXPLICIT_M(\d+)_(\d{4})$", str(date_keyword or "").upper())
    if not match:
        return None

    expected_month = int(match.group(1))
    expected_year = int(match.group(2))
    next_month = expected_month + 1
    next_year = expected_year
    if next_month == 13:
        next_month = 1
        next_year += 1

    if not sql_has_date_context(sql, schema_registry):
        return None

    pairs = re.findall(
        r"DATEFROMPARTS\s*\(\s*(\d{4})\s*,\s*(\d{1,2})\s*,",
        (sql or "").upper(),
    )
    if not pairs:
        return None

    actual = {(int(year), int(month)) for year, month in pairs}
    expected_start = (expected_year, expected_month)
    expected_end = (next_year, next_month)
    if expected_start not in actual:
        return False
    if len(actual) >= 2 and expected_end not in actual:
        return False
    return True


def _get_select_column_name(expr) -> Optional[str]:
    """Extract the column name from a SELECT expression.

    When the expression is an Alias wrapping a Column, returns the
    *underlying* column name (not the alias) so GROUP BY matching works
    correctly.  E.g. ``[Customer Name] AS CustomerName`` returns
    ``"Customer Name"``, which matches ``GROUP BY [Customer Name]``.
    """
    from sqlglot import exp
    if isinstance(expr, exp.Column):
        return expr.name
    if isinstance(expr, exp.Alias):
        if isinstance(expr.this, exp.Column):
            return expr.this.name
        return expr.alias
    return None


def _extract_top_n(query: str) -> Optional[int]:
    """Extract TOP N number from query text."""
    import re
    match = re.search(r"\btop\s*(\d+)", query, re.IGNORECASE)
    if match:
        return int(match.group(1))
    # Also match "first 5", "best 10", "highest 3"
    match = re.search(r"\b(first|best|highest|lowest|top)\s*(\d+)", query, re.IGNORECASE)
    if match:
        return int(match.group(2))
    return None


def combine_validator_results(results: List[ValidatorResult]) -> ValidatorResult:
    """
    Combine results from multiple validators (used for multi-step query plans).

    Merges warnings, takes worst-case severity, collects all replan hints.
    """
    all_warnings: List[ValidationWarning] = []
    for r in results:
        all_warnings.extend(r.warnings)

    has_high = any(r.has_high_severity for r in results)
    has_medium = any(r.has_medium_severity for r in results)
    all_hints = [hint for r in results for hint in r.replan_hints]

    confidence_override = None
    if has_high:
        confidence_override = "low"
    elif has_medium:
        confidence_override = "medium"

    return ValidatorResult(
        warnings=all_warnings,
        has_high_severity=has_high,
        has_medium_severity=has_medium,
        replan_hints=all_hints,
        best_replan_hint=all_hints[0] if all_hints else None,
        confidence_override=confidence_override,
    )

