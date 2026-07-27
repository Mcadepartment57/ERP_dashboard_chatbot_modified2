"""
Verifier Agent node.

Phase 5 of the agentic upgrade. Runs BEFORE the critic agent to perform
semantic cross-checking of SQL results against the user's question.

The verifier checks:
1. Column correctness: Does result have the columns the user asked for?
2. Aggregate reasonableness: Does the total look plausible?
3. Top results correctness: For "top N" queries, are results actually top?
4. Date filter presence: Did we filter by the time period the user mentioned?
5. Row count sanity: Does row count match what the user asked for?

Output: "CORRECT" or "ISSUE: <specific problem>"
The verifier_issues are fed into the critic's replan decision.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, List, Dict, Optional

from utils.logger import log
from agents.state import AgentState
from pipeline.sql_date_introspection import sql_has_date_context

import config

if TYPE_CHECKING:
    from agents.dependencies import AgentDependencies


# Heuristic rules for verification (zero LLM cost)
def _check_column_correctness(query: str, columns: List[str]) -> List[str]:
    """Check if result has expected columns based on query."""
    issues = []
    query_lower = query.lower()

    # Check for specific column expectations
    if "customer" in query_lower or "client" in query_lower:
        if not any("customer" in c.lower() for c in columns):
            issues.append("No customer column in result")

    if "product" in query_lower:
        if not any("product" in c.lower() for c in columns):
            issues.append("No product column in result")

    if "amount" in query_lower or "revenue" in query_lower or "sales" in query_lower:
        if not any("total" in c.lower() or "amount" in c.lower() or "net" in c.lower() for c in columns):
            issues.append("No amount/revenue column in result")

    return issues


def _check_aggregate_reasonableness(rows: List[Dict], columns: List[str]) -> List[str]:
    """Check if aggregate values are reasonable."""
    issues = []

    if not rows:
        return issues  # Empty is handled elsewhere

    # Find numeric columns (potential aggregates)
    numeric_cols = []
    for col in columns:
        sample_val = rows[0].get(col)
        if sample_val is not None:
            try:
                float(sample_val)
                numeric_cols.append(col)
            except (ValueError, TypeError):
                pass

    # Check for suspiciously large values
    for col in numeric_cols:
        values = [row.get(col) for row in rows[:5] if row.get(col) is not None]
        try:
            numeric_values = [abs(float(v)) for v in values if v]
            if numeric_values:
                max_val = max(numeric_values)
                # Flag extremely large values (> 1 billion) as suspicious
                if max_val > 1_000_000_000:
                    issues.append(f"Suspiciously large value in {col}: {max_val:,.0f}")
        except (ValueError, TypeError):
            pass

    return issues


def _check_date_filter(
    query: str,
    sql: str,
    date_keyword: Optional[str] = None,
    schema_registry=None,
) -> List[str]:
    """Check if date filter is present when user mentioned a time period.

    Skipped when the SQL already contains a deterministic date construct
    (DATEFROMPARTS, DATEADD, DATEDIFF, GETDATE, YEAR(), MONTH()) — those are
    a strong proof of date filtering and were producing false positives
    against queries that filter via DATEFROMPARTS rather than a BETWEEN.
    """
    issues = []
    query_lower = query.lower()

    time_keywords = [
        "this month", "last month", "this year", "last year",
        "today", "yesterday", "this week", "last week",
        "january", "february", "march", "april", "may", "june",
        "july", "august", "september", "october", "november", "december",
    ]

    has_time_context = bool(date_keyword) or any(kw in query_lower for kw in time_keywords)
    if not has_time_context:
        return issues

    has_date_filter = sql_has_date_context(sql, schema_registry)

    if not has_date_filter:
        issues.append("User mentioned time period but SQL has no date filter")

    return issues


def _check_row_count_sanity(query: str, row_count: int, is_multi_step: bool = False) -> List[str]:
    """Check if row count matches user expectations.

    Skipped for multi-step batch results — those legitimately return many
    rows under one label and produce false positives on "how many"/"count"
    triggers when the query is one piece of a compound question.
    """
    issues = []
    if is_multi_step:
        return issues

    query_lower = query.lower()

    if "list all" in query_lower or "show all" in query_lower:
        if row_count <= 1:
            issues.append("User asked to 'list all' but got only 1 row")

    if query_lower.startswith("how many") or "count" in query_lower:
        if row_count != 1:
            issues.append("User asked 'how many' but got multiple rows")

    return issues


def _frame_requests_ranking(query_frame: Optional[Dict] = None) -> bool:
    frame = query_frame or {}
    intent = str(frame.get("intent") or "").strip().lower()
    sort = str(frame.get("sort") or "").strip().lower()
    if intent in {"ranking", "top", "bottom"}:
        return True
    if frame.get("limit") not in (None, "", 0):
        return True
    return sort in {"top", "bottom", "highest", "lowest", "most", "least", "best", "worst"}


def _check_top_results(
    rows: List[Dict],
    query: str,
    columns: List[str],
    sql: str = "",
    query_frame: Optional[Dict] = None,
) -> List[str]:
    """For TOP N queries, check if results are actually sorted correctly.

    Skipped when the SQL already contains TOP N + ORDER BY ... DESC — that is
    deterministic proof the result is sorted, no need to LLM-verify it.
    """
    issues = []
    if query_frame and not _frame_requests_ranking(query_frame):
        return issues

    query_lower = query.lower()
    ranking_text = re.sub(
        r"\b(?:last|previous|this|current)\s+(?:weeks?|months?|quarters?|years?|fiscal\s+years?)\b",
        " ",
        query_lower,
        flags=re.IGNORECASE,
    )

    top_match = re.search(r"\btop\s*(\d+)", ranking_text)
    expected_n = int(top_match.group(1)) if top_match else None
    if expected_n is None and re.search(
        r"\b(highest|lowest|most|least|best|worst|largest|smallest|maximum|minimum)\b",
        ranking_text,
    ):
        expected_n = 1
    if expected_n is None:
        return issues

    has_top = bool(re.search(r"\bTOP\s+\d+\b", sql or "", re.IGNORECASE))
    has_rank_window = bool(
        re.search(r"\b(?:DENSE_RANK|ROW_NUMBER|RANK)\s*\(\s*\)\s*OVER\s*\(", sql or "", re.IGNORECASE)
    )
    has_rank_cap = bool(
        re.search(
            rf"\b(?:rank|rnk|rn|rownum|row_number)\b\s*(?:=|<=)\s*{expected_n}\b",
            sql or "",
            re.IGNORECASE,
        )
    )
    has_valid_ranking_cap = has_top or (has_rank_window and has_rank_cap)
    has_order = bool(re.search(r"\bORDER\s+BY\b", sql or "", re.IGNORECASE))
    wants_ascending = bool(
        re.search(r"\b(bottom|lowest|least|worst|smallest|minimum)\b", ranking_text)
    )
    expected_dir = "ASC" if wants_ascending else "DESC"
    has_expected_dir = bool(
        re.search(r"\bORDER\s+BY\b.+\b" + expected_dir + r"\b", sql or "", re.IGNORECASE | re.DOTALL)
    )

    if not has_valid_ranking_cap:
        issues.append(f"Top {expected_n} query SQL is missing TOP {expected_n}")
    elif row_count := len(rows):
        if row_count > expected_n + 5:
            issues.append(f"Top {expected_n} query returned {row_count} rows")

    if not has_order:
        issues.append(f"Top {expected_n} query SQL is missing ORDER BY")
    elif not has_expected_dir:
        issues.append(f"Top {expected_n} query SQL should ORDER BY {expected_dir}")

    if not issues and sql and has_valid_ranking_cap and has_expected_dir:
        return issues

    return issues


def _should_skip_verifier(query: str, sql: str, rows: List[Dict], columns: List[str]) -> bool:
    """Return True when the result shape is too simple to be worth verifying.

    Skips verification for:
      - empty result sets (handled by date footer / "no data" path)
      - single-row, single-column numeric aggregates (COUNT/SUM scalars)
      - identifier lookups: SQL has an equality on a code/id column AND
        the result has at most one row
    """
    if not rows:
        return True

    if len(rows) == 1 and isinstance(rows[0], dict) and len(rows[0]) == 1:
        try:
            float(next(iter(rows[0].values())))
            sql_upper = (sql or "").upper()
            if any(fn in sql_upper for fn in ("COUNT(", "SUM(", "AVG(", "MIN(", "MAX(")):
                return True
        except (TypeError, ValueError):
            pass

    return False


def make_verifier_node(deps: "AgentDependencies"):
    """Return a LangGraph node function for the Verifier agent."""

    def verifier_node(state: AgentState) -> dict:
        """Verify SQL results match the user's question."""
        if not config.VERIFIER_ENABLED:
            return {"verifier_result": "SKIPPED", "verifier_issues": []}

        query = state.get("standalone_query", "")
        sql = state.get("generated_sql") or state.get("final_sql", "")
        rows = state.get("rows", [])
        columns = state.get("columns", [])

        if not query or not sql:
            log.debug("[Verifier] Missing query or SQL — skipping")
            return {"verifier_result": "SKIPPED", "verifier_issues": []}

        # Short-circuit on result shapes too simple to be worth verifying.
        if _should_skip_verifier(query, sql, rows, columns):
            log.info("[Verifier] Result shape trivial — skipping verification")
            return {"verifier_result": "SKIPPED", "verifier_issues": []}

        log.info("[Verifier] Checking query: %s", query[:80])

        # Phase 1: Run heuristic checks (zero LLM cost)
        all_issues = []
        is_multi_step = bool(state.get("is_multi_step", False))

        all_issues.extend(_check_column_correctness(query, columns))
        all_issues.extend(_check_aggregate_reasonableness(rows, columns))
        query_frame = state.get("query_frame") or {}
        all_issues.extend(_check_top_results(rows, query, columns, sql, query_frame))
        date_keyword = state.get("date_keyword") or query_frame.get("period_keyword")
        all_issues.extend(_check_date_filter(query, sql, date_keyword, deps.schema_registry))
        all_issues.extend(_check_row_count_sanity(query, len(rows), is_multi_step))

        # Final verdict — purely heuristic, no LLM call.
        # The CriticValidator (run in the critic node) handles all deterministic
        # structural checks, business rules, metric compliance, and polarity drift.
        if all_issues:
            log.info("[Verifier] ISSUES: %s", all_issues)
            return {
                "verifier_result": "ISSUE",
                "verifier_issues": all_issues,
            }

        log.info("[Verifier] CORRECT — SQL matches query")
        return {
            "verifier_result": "CORRECT",
            "verifier_issues": [],
        }

    return verifier_node
