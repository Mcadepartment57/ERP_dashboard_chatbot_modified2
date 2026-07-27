"""
Critic Agent node.

Deterministic SQL validation — no LLM call.
Validates generated SQL against metric definitions, business rules,
SQL self-consistency (via sqlglot AST), and result shape expectations.
Falls back to SQL Author with a replan hint if HIGH-severity issues are found.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from utils.logger import log
from agents.state import AgentState

if TYPE_CHECKING:
    from agents.dependencies import AgentDependencies


def _compute_confidence(
    state: AgentState,
    validator_result,
) -> str:
    """
    Compute final confidence after heuristic + validator.

    Rules (in order):
    1. Execution error → low
    2. HIGH-severity validator findings → low
    3. Row count = 0 + verifier confirmed CORRECT → high
    4. Row count = 0 → medium
    5. MEDIUM-severity validator findings → medium
    6. Corrections > 0 → medium
    7. Row count > 0 → high
    """
    row_count = state.get("row_count", 0)
    exec_error = state.get("execution_error")
    corrections = state.get("corrections", 0)
    verifier_result = state.get("verifier_result")

    # Validator overrides take precedence
    if validator_result and validator_result.confidence_override:
        return validator_result.confidence_override

    # Execution error is always low
    if exec_error:
        return "low"

    # Escalate to LOW when the verifier detected a missing date filter and
    # the state has a date_keyword — without this, row_count>0 keeps
    # confidence at "medium" and the replan never fires.
    query_frame = state.get("query_frame") or {}
    effective_date_keyword = state.get("date_keyword") or query_frame.get("period_keyword")
    verifier_issues = state.get("verifier_issues") or []
    if effective_date_keyword and any(
        "no date filter" in iss.lower() or "time period" in iss.lower()
        for iss in verifier_issues
    ):
        return "low"

    if any(
        "missing top" in iss.lower()
        or "missing order by" in iss.lower()
        or "should order by" in iss.lower()
        for iss in verifier_issues
    ):
        return "low"

    # Legitimately empty result (verifier confirmed correct)
    if row_count == 0 and verifier_result == "CORRECT":
        return "high"

    # Empty result without verifier confirmation
    if row_count == 0:
        return "medium"

    # Previous corrections → be cautious
    if corrections > 0:
        return "medium"

    # Happy path
    if row_count > 0:
        return "high"

    return "medium"


def make_critic_node(deps: "AgentDependencies"):
    """Return a LangGraph node function for the Critic agent."""

    from pipeline.critic_validator import CriticValidator

    max_replans = deps.max_replans

    # Instantiate validator once (reused across calls).
    validator = CriticValidator(deps.schema_registry)

    def critic_node(state: AgentState) -> dict:
        query = state["standalone_query"]
        final_sql = state.get("generated_sql") or state.get("final_sql") or ""
        rows = state.get("rows", [])
        row_count = state.get("row_count", 0)
        exec_error = state.get("execution_error")
        replans = state.get("replans", 0)
        intent = state.get("intent", "")
        columns = state.get("columns", [])

        # ── Step 1: Run all deterministic validators ───────────────────────
        val_result = validator.validate_all(
            sql=final_sql,
            query=query,
            rows=rows,
            row_count=row_count,
            intent=intent,
            columns=columns,
            query_frame=state.get("query_frame") or {},
        )

        if val_result.warnings:
            for w in val_result.warnings:
                log.info(
                    "[Critic] Validator [%s] severity=%s: %s",
                    w.category, w.severity, w.message,
                )

        # ── Step 2: Compute confidence ─────────────────────────────────────
        confidence = _compute_confidence(state, val_result)

        # ── Step 3: Determine replan ───────────────────────────────────────
        # Only replan if confidence is "low" AND we have a fixable hint
        # AND replan budget is available
        replan_hint = None
        if confidence == "low" and replans < max_replans:
            query_frame = state.get("query_frame") or {}
            effective_date_keyword = state.get("date_keyword") or query_frame.get("period_keyword")
            if val_result.best_replan_hint:
                replan_hint = val_result.best_replan_hint
            elif effective_date_keyword and any(
                "date filter" in iss.lower() or "time period" in iss.lower()
                for iss in (state.get("verifier_issues") or [])
            ):
                date_col = (
                    deps.schema_registry.get_date_column("V_InvoiceHeader")
                    or deps.schema_registry.get_date_column("V_InvoiceDetail")
                    or deps.schema_registry.get_date_column()
                    or "[Invoice Date]"
                )
                sql_for_check = (state.get("generated_sql") or state.get("final_sql") or "").upper()
                has_datable_table = any(
                    v in sql_for_check
                    for v in ("V_INVOICEHEADER", "V_INVOICEDETAIL",
                              "V_QUOTATIONHEADER", "V_QUOTATIONDETAIL",
                              "V_INQUIRYHEADER")
                )
                if has_datable_table:
                    replan_hint = (
                        f"Add a WHERE filter on {date_col} for date_keyword="
                        f"{effective_date_keyword}. Use a half-open range "
                        "(>= start AND < end). Keep all existing filters."
                    )
            elif any(
                "missing top" in iss.lower()
                or "missing order by" in iss.lower()
                or "should order by" in iss.lower()
                for iss in (state.get("verifier_issues") or [])
            ):
                replan_hint = (
                    "Fix the ranking query shape. Preserve the user's requested "
                    "dimension, metric, filters, and period. Add the requested "
                    "TOP N and an ORDER BY on the aggregate metric in the correct "
                    "direction: DESC for top/highest/most/best, ASC for "
                    "bottom/lowest/least/worst/last."
                )

        log.info(
            "[Critic] confidence=%s high=%s medium=%s replan=%s hint=%s rows=%d",
            confidence,
            val_result.has_high_severity,
            val_result.has_medium_severity,
            bool(replan_hint),
            replan_hint[:80] if replan_hint else None,
            row_count,
        )

        # ── Step 4: Build result ───────────────────────────────────────────
        # warnings/suggestions are intentionally empty — not surfaced to user
        return {
            "confidence": confidence,
            "warnings": [],
            "suggestions": [],
            "replan_hint": replan_hint,
        }

    return critic_node
