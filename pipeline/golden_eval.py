"""Golden evaluation helpers for production NL2SQL accuracy checks.

This module is intentionally runtime-independent: callers provide the actual
pipeline output for each question, and the evaluator records expected-vs-actual
frame, SQL, row-count, and response checks as JSONL.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional


@dataclass(frozen=True)
class GoldenCase:
    case_id: str
    category: str
    question: str
    conversation_id: str = ""
    turn_index: int = 1
    prior_case_id: str = ""
    expected_intent: str = ""
    expected_frame: Dict[str, Any] = field(default_factory=dict)
    expected_sql_contains: List[str] = field(default_factory=list)
    expected_sql_excludes: List[str] = field(default_factory=list)
    notes: str = ""


@dataclass
class GoldenResult:
    case_id: str
    category: str
    question: str
    passed: bool
    failures: List[str]
    expected: Dict[str, Any]
    actual: Dict[str, Any]


def _contains_frame_subset(expected: Dict[str, Any], actual: Dict[str, Any]) -> List[str]:
    failures: List[str] = []
    actual = actual or {}
    for key, expected_value in (expected or {}).items():
        actual_value = actual.get(key)
        if isinstance(expected_value, dict):
            nested = _contains_frame_subset(expected_value, actual_value if isinstance(actual_value, dict) else {})
            failures.extend(f"{key}.{item}" for item in nested)
        elif actual_value != expected_value:
            failures.append(f"frame[{key!r}] expected {expected_value!r}, got {actual_value!r}")
    return failures


def evaluate_case(case: GoldenCase, actual: Dict[str, Any]) -> GoldenResult:
    """Compare one golden case against a pipeline result dict."""
    failures: List[str] = []
    actual = actual or {}

    if case.expected_intent:
        actual_intent = actual.get("intent") or actual.get("final_intent")
        if actual_intent != case.expected_intent:
            failures.append(f"intent expected {case.expected_intent!r}, got {actual_intent!r}")

    failures.extend(_contains_frame_subset(case.expected_frame, actual.get("query_frame") or actual.get("frame") or {}))

    sql = str(actual.get("sql") or actual.get("final_sql") or actual.get("generated_sql") or "")
    sql_upper = sql.upper()
    for fragment in case.expected_sql_contains:
        if fragment.upper() not in sql_upper:
            failures.append(f"SQL missing {fragment!r}")
    for fragment in case.expected_sql_excludes:
        if fragment.upper() in sql_upper:
            failures.append(f"SQL should not contain {fragment!r}")

    return GoldenResult(
        case_id=case.case_id,
        category=case.category,
        question=case.question,
        passed=not failures,
        failures=failures,
        expected={
            "intent": case.expected_intent,
            "frame": case.expected_frame,
            "sql_contains": case.expected_sql_contains,
            "sql_excludes": case.expected_sql_excludes,
        },
        actual={
            "intent": actual.get("intent") or actual.get("final_intent"),
            "frame": actual.get("query_frame") or actual.get("frame") or {},
            "sql": sql,
            "row_count": actual.get("row_count") or actual.get("rows_count"),
            "response": actual.get("response") or actual.get("final_response"),
        },
    )


def evaluate_cases(
    cases: Iterable[GoldenCase],
    runner: Callable[[GoldenCase], Dict[str, Any]],
) -> List[GoldenResult]:
    """Run cases through a caller-provided pipeline runner and evaluate them."""
    return [evaluate_case(case, runner(case)) for case in cases]


def write_jsonl_report(results: Iterable[GoldenResult], path: str | Path) -> None:
    """Write expected-vs-actual results as JSONL for manual inspection."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for result in results:
            handle.write(json.dumps(asdict(result), default=str, ensure_ascii=False) + "\n")


STARTER_GOLDEN_CASES: List[GoldenCase] = [
    GoldenCase("fresh_sales_month", "fresh_db", "Show sales in March 2026", expected_intent="db_query", expected_frame={"metric": "sales", "period_keyword": "EXPLICIT_M3_2026"}),
    GoldenCase("fresh_top_customers", "fresh_db", "Show top 5 customers by sales in April 2026", expected_intent="db_query", expected_frame={"dimension": "customers", "limit": 5, "period_keyword": "EXPLICIT_M4_2026"}),
    GoldenCase("cont_period", "continuation", "in March 2026", prior_case_id="fresh_top_customers", expected_intent="db_query", expected_frame={"period_keyword": "EXPLICIT_M3_2026"}),
    GoldenCase("cont_after_gst", "continuation", "after GST", prior_case_id="cont_period", expected_intent="db_query", expected_frame={"tax_mode": "including_gst"}),
    GoldenCase("cont_before_gst", "continuation", "before GST", prior_case_id="cont_after_gst", expected_intent="db_query", expected_frame={"tax_mode": "excluding_gst"}, expected_sql_contains=["GST Amount"], expected_sql_excludes=["VAT Amount"]),
    GoldenCase("topic_product_sales", "topic_shift", "give me sales of products in january", prior_case_id="cont_before_gst", expected_intent="db_query", expected_frame={"dimension": "products", "period_keyword": "EXPLICIT_M1"}),
    GoldenCase("ranked_customer", "entity_reference", "Show the top 1 customer by sales in February 2026", expected_intent="db_query", expected_frame={"dimension": "customers", "limit": 1, "period_keyword": "EXPLICIT_M2_2026"}),
    GoldenCase("ranked_customer_period", "entity_reference", "January 2026", prior_case_id="ranked_customer", expected_intent="db_query", expected_frame={"period_keyword": "EXPLICIT_M1_2026"}),
    GoldenCase("invoice_that_customer", "entity_reference", "Show invoice numbers of that customer", prior_case_id="ranked_customer_period", expected_intent="db_query", expected_frame={"document_type": "invoice"}),
    GoldenCase("quotation_created", "conversion", "Show quotations created in March", expected_intent="db_query", expected_frame={"document_type": "quotation", "period_keyword": "EXPLICIT_M3"}),
    GoldenCase("quotation_converted_invoice", "conversion", "Which were converted into invoices", prior_case_id="quotation_created", expected_intent="db_query", expected_frame={"source_document": "quotation", "target_document": "invoice", "conversion_status": "converted"}),
    GoldenCase("quotation_not_converted", "conversion", "then which all are not converted", prior_case_id="quotation_converted_invoice", expected_intent="db_query", expected_frame={"conversion_status": "not_converted"}),
    GoldenCase("sales_order_created", "document_identifier", "show sales order created in march", expected_intent="db_query", expected_frame={"document_type": "sales_order", "metric_family": "identifier"}),
    GoldenCase("salesorder_compact", "document_identifier", "show salesorders created in march", expected_intent="db_query", expected_frame={"document_type": "sales_order", "metric_family": "identifier"}),
    GoldenCase("overdue", "pending_overdue", "Show overdue invoices", expected_intent="db_query", expected_sql_contains=["Pending Amount"]),
    GoldenCase("older_than_30", "pending_overdue", "Older than 30 days", prior_case_id="overdue", expected_intent="db_query"),
    GoldenCase("group_by_customer", "pending_overdue", "show based on the customer", prior_case_id="older_than_30", expected_intent="db_query", expected_frame={"dimension": "customers"}),
    GoldenCase("pending_quotations", "topic_shift", "Show pending quotations", prior_case_id="group_by_customer", expected_intent="db_query", expected_frame={"document_type": "quotation"}),
    GoldenCase("ambiguous_entity", "entity_ambiguity", "Show invoices for Prestige in March 2026", expected_intent="db_query", expected_frame={"period_keyword": "EXPLICIT_M3_2026"}),
    GoldenCase("clarification_answer", "entity_ambiguity", "customer", prior_case_id="ambiguous_entity", expected_intent="db_query"),
    GoldenCase("pdf_help", "pdf_help", "How to create a quotation?", expected_intent="pdf_query"),
    GoldenCase("pdf_followup", "pdf_help", "show the steps", prior_case_id="pdf_help", expected_intent="pdf_query"),
    GoldenCase("fresh_db_after_pdf", "pdf_vs_db", "Show top customers this year", prior_case_id="pdf_followup", expected_intent="db_query", expected_frame={"dimension": "customers", "period_keyword": "THIS_YEAR"}),
    GoldenCase("broad_list", "broad_list", "Show all invoices", expected_intent="db_query", expected_frame={"document_type": "invoice"}),
]
