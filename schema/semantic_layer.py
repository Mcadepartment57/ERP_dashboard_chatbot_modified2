"""
Semantic Layer — Business Term → Column/Expression Resolver.

Phase 1 of the agentic upgrade. Bridges the gap between natural business
language and physical DB column names without requiring SQL examples.

How it works:
  1. At startup, SemanticLayer.build() reads business_terms from every table
     in SchemaRegistry and builds a flat lookup.
  2. NL2SQLGenerator calls resolve_terms(query) to inject a small "business
     glossary" block into the SQL prompt alongside the DDL.
  3. SchemaLinker calls score_query(query) to get a relevance bonus for tables
     that have matching business terms.

Adding support for a new table:
  - Add "business_terms": {"balance": "[Customer Balance]", ...} to
    that table's entry in metadata.json.
  - Run index_schema.py (or wait for auto-detect on next startup).
  - No SQL examples or code changes needed.

Examples of business_terms in metadata.json:
  "business_terms": {
      "balance":          "[Customer Balance]",
      "overdue":          "[Due Date] < GETDATE() AND [Pending Amount] > 0",
      "outstanding":      "[Pending Amount]",
      "conversion rate":  "CAST(COUNT(DISTINCT [Invoice No]) AS FLOAT) / NULLIF(COUNT(DISTINCT [Inquiry No]),0) * 100",
      "inactive customer":"[Customer Name] NOT IN (SELECT [Customer Name] FROM V_InvoiceHeader WHERE [Invoice Date] >= DATEADD(DAY,-90,GETDATE()))"
  }
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Set, Tuple, TYPE_CHECKING

from utils.logger import log

if TYPE_CHECKING:
    from schema.schema_registry import SchemaRegistry


# ---------------------------------------------------------------------------
# Canonical metric definitions — injected into every NL2SQL prompt so the
# LLM always picks the right column instead of guessing.
#
# Problem: "show me sales" could map to [Net Total], [Gross Total], [Invoice Qty],
# or [Invoice Line Net Total] — all plausible. Without this table the LLM picks
# one at random, producing answers that differ by 5-15% (the VAT spread).
#
# Extend this dict when users discover new ambiguous terms.
# ---------------------------------------------------------------------------
METRIC_DEFINITIONS: Dict[str, Dict[str, str]] = {
    "sales": {
        "family": "taxable_sales",
        "column": "[Net Total]",
        "table": "V_InvoiceHeader",
        "sql": "SUM([Net Total])",
        "description": "GST-inclusive invoice total — the standard sales figure",
    },
    "revenue": {
        "family": "taxable_sales",
        "column": "[Net Total]",
        "table": "V_InvoiceHeader",
        "sql": "SUM([Net Total])",
        "description": "GST-inclusive revenue; for net-of-returns subtract SUM(V_SLRETURN_HEAD.[Net Total])",
    },
    "gross sales": {
        "family": "taxable_sales",
        "column": "[Gross Total]",
        "table": "V_InvoiceHeader",
        "sql": "SUM([Gross Total])",
        "description": "Invoice gross amount inclusive of VAT/tax — typically 5-15% above Net Total",
    },
    "gross total": {
        "family": "taxable_sales",
        "column": "[Gross Total]",
        "table": "V_InvoiceHeader",
        "sql": "SUM([Gross Total])",
        "description": "Same as gross sales — VAT-inclusive invoice amount",
    },
    "net total": {
        "family": "taxable_sales",
        "column": "[Net Total]",
        "table": "V_InvoiceHeader",
        "sql": "SUM([Net Total])",
        "description": "GST-inclusive invoice total (same as 'sales')",
    },
    "amount": {
        "family": "taxable_sales",
        "column": "[Net Total]",
        "table": "V_InvoiceHeader",
        "sql": "SUM([Net Total])",
        "description": "Alias for 'sales' — GST-inclusive net amount",
    },
    "quantity": {
        "family": "quantity",
        "column": "[Invoice Qty]",
        "table": "v_invoicedetail",
        "sql": "SUM([Invoice Qty])",
        "description": "Units sold per invoice line — use v_invoicedetail, NOT V_InvoiceHeader",
    },
    "units": {
        "family": "quantity",
        "column": "[Invoice Qty]",
        "table": "v_invoicedetail",
        "sql": "SUM([Invoice Qty])",
        "description": "Same as quantity — number of units per line item",
    },
    "vat": {
        "family": "tax_amount",
        "column": "[VAT Amount]",
        "table": "V_InvoiceHeader",
        "sql": "SUM(COALESCE(CONVERT(DECIMAL(18,2), NULLIF([VAT Amount], '')), 0))",
        "description": "Tax amount for non-Indian companies; country-conditioned varchar field, empty for India",
    },
    "gst": {
        "family": "tax_amount",
        "column": "[GST Amount]",
        "table": "V_InvoiceHeader",
        "sql": "SUM(COALESCE(CONVERT(DECIMAL(18,2), NULLIF([GST Amount], '')), 0))",
        "description": "Tax amount for Indian companies; country-conditioned varchar field, empty for non-India",
    },
    "discount": {
        "family": "financial",
        "column": "Discount",
        "table": "V_InvoiceHeader",
        "sql": "SUM(Discount)",
        "description": "Discount given on invoices",
    },
    "balance": {
        "family": "financial",
        "column": "[Customer Balance]",
        "table": "V_CustomerJournalTransactions",
        "sql": "MAX([Customer Balance])",
        "description": "Customer account balance — CRITICAL: [Customer Balance] repeats per row, NEVER use SUM, always MAX with GROUP BY",
    },
    "customer balance": {
        "family": "financial",
        "column": "[Customer Balance]",
        "table": "V_CustomerJournalTransactions",
        "sql": "MAX([Customer Balance])",
        "description": "Same as balance — use MAX([Customer Balance]) with GROUP BY [Customer Code]",
    },
    "debit balance": {
        "family": "financial",
        "column": "[Debit Balance]",
        "table": "V_CustomerJournalTransactions",
        "sql": "MAX([Debit Balance])",
        "description": "Customer debit balance from journal vouchers",
    },
    "credit balance": {
        "family": "financial",
        "column": "[Credit Balance]",
        "table": "V_CustomerJournalTransactions",
        "sql": "MAX([Credit Balance])",
        "description": "Customer credit balance from journal vouchers",
    },
    "debit amount": {
        "family": "financial",
        "column": "[Debit Amount]",
        "table": "V_CustomerJournalTransactions",
        "sql": "SUM([Debit Amount])",
        "description": "Sum of debit amounts per journal line",
    },
    "credit amount": {
        "family": "financial",
        "column": "[Credit Amount]",
        "table": "V_CustomerJournalTransactions",
        "sql": "SUM([Credit Amount])",
        "description": "Sum of credit amounts per journal line",
    },
}


def _families_for_metric(metric: Optional[str]) -> Set[str]:
    """Return metric families implied by an exact metric term."""
    if not metric:
        return set()
    definition = METRIC_DEFINITIONS.get(str(metric).strip().lower()) or {}
    family = definition.get("family")
    return {family} if family else set()


def get_metric_reference_block(
    metric_family: Optional[str] = None,
    metric: Optional[str] = None,
    include_tax: bool = False,
) -> str:
    """
    Return a compact prompt block that pins ambiguous metric names to exact columns.

    With no arguments, preserves the legacy behaviour and emits every metric.
    With a query frame family, emits only matching definitions so prompt tokens
    drop without removing the business grounding for the current question.
    """
    allowed_families: Set[str] = set()
    if metric_family:
        family_norm = str(metric_family).strip().lower()
        if family_norm and family_norm != "unknown":
            allowed_families.add(family_norm)
    allowed_families.update(_families_for_metric(metric))
    if include_tax:
        allowed_families.add("tax_amount")

    lines = ["\nMETRIC DEFINITIONS (always use the exact column shown — never guess):"]
    for term, defn in METRIC_DEFINITIONS.items():
        if allowed_families and defn.get("family") not in allowed_families:
            continue
        lines.append(
            f'  "{term}" → {defn["sql"]} FROM {defn["table"]}'
            f'  -- {defn["description"]}'
        )
    if len(lines) == 1:
        return ""
    return "\n".join(lines) + "\n"


class SemanticLayer:
    """
    Resolves business terms (e.g. "balance", "overdue") to SQL expressions
    and injects a glossary block into the NL2SQL prompt.

    Instantiated once at startup from SchemaRegistry. Automatically picks up
    new tables and terms when the registry is refreshed.
    """

    def __init__(self, schema_registry: "SchemaRegistry"):
        self._registry = schema_registry
        # term_lower → (table_name, sql_expression)
        self._term_index: Dict[str, Tuple[str, str]] = {}
        self._build_index()

    def _build_index(self) -> None:
        """Build flat index from all table business_terms in the registry."""
        self._term_index.clear()
        for table_name, table in self._registry.tables.items():
            for term, expr in table.business_terms.items():
                self._term_index[term.lower()] = (table_name, expr)
        log.info("[SemanticLayer] Indexed %d business terms across %d tables",
                 len(self._term_index), len(self._registry.tables))

    def refresh(self) -> None:
        """Re-index after registry is refreshed (e.g. auto schema detection)."""
        self._build_index()

    def resolve_terms(self, query: str) -> Dict[str, str]:
        """
        Find business terms mentioned in the query and return their SQL expressions.

        Returns: {term: sql_expression} for all matched terms.

        Example:
            query = "show overdue customers with high balance"
            returns = {
                "overdue": "[Due Date] < GETDATE() AND ...",
                "balance": "[Net Total] - [Paid Amount]"
            }
        """
        q_lower = query.lower()
        matched: Dict[str, str] = {}
        for term, (table_name, expr) in self._term_index.items():
            # Whole-word match to avoid "total" matching "totalcount"
            if re.search(r'\b' + re.escape(term) + r'\b', q_lower):
                matched[term] = expr
        if matched:
            log.info("[SemanticLayer] Resolved terms: %s", list(matched.keys()))
        return matched

    def format_glossary_block(self, query: str) -> str:
        """
        Format matched business terms as a SQL comment block for injection
        into the NL2SQL system prompt alongside the DDL.

        Returns empty string if no terms matched (zero-cost for most queries).

        Example output:
            -- BUSINESS TERM GLOSSARY (use these exact expressions):
            -- "balance" = [Net Total] - [Paid Amount]
            -- "overdue" = [Due Date] < GETDATE() AND [Outstanding Balance] > 0
        """
        matched = self.resolve_terms(query)
        if not matched:
            return ""
        lines = ["-- BUSINESS TERM GLOSSARY (use these exact SQL expressions):"]
        for term, expr in matched.items():
            lines.append(f'-- "{term}" = {expr}')
        return "\n".join(lines)

    def score_query_for_table(self, query: str, table_name: str) -> int:
        """
        Return a relevance bonus score for a table based on business term matches.
        Used by SchemaLinker._score_tables() to boost tables with matching semantics.
        """
        q_lower = query.lower()
        score = 0
        table = self._registry.get_table(table_name)
        if not table:
            return 0
        for term in table.business_terms:
            if re.search(r'\b' + re.escape(term.lower()) + r'\b', q_lower):
                score += 12  # Same order of magnitude as table synonym match (8) + boost
        return score

    def get_all_terms(self) -> List[str]:
        """Return all indexed business term strings (for debugging)."""
        return list(self._term_index.keys())

    def get_term_expression(self, term: str) -> Optional[str]:
        """Look up a single term by exact name. Returns SQL expression or None."""
        entry = self._term_index.get(term.lower())
        return entry[1] if entry else None
