"""
LangGraph multi-agent graph builder.

Topology:
  router → planner → schema_node → entity_node → sql_author → critic → presenter
         ↘ knowledge ──────────────────────────────────────────↗
         ↘ general_chat ───────────────────────────────────────↗
         ↘ presenter (for greetings)
         ↘ clarifier (low confidence or entity ambiguity)

Planner is feature-flagged via config.PLANNER_ENABLED.
General chat is feature-flagged via config.GENERAL_CHAT_ENABLED.

Interrupts:
  entity_node may call interrupt() when entity resolution is ambiguous.
  The graph checkpoints state; app.py resumes with Command(resume=user_choice).
  clarifier emits needs_clarification=True which app.py also handles.

Usage:
    deps = AgentDependencies(...)
    graph = build_graph(deps)

    # New query
    result = graph.invoke(initial_state, config={"configurable": {"thread_id": session_id}})

    # Resume after clarification
    from langgraph.types import Command
    result = graph.invoke(Command(resume=user_choice), config={"configurable": {"thread_id": session_id}})
"""

from __future__ import annotations

import inspect
import time
from typing import Literal, TYPE_CHECKING

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from agents.state import AgentState
from agents.router import make_router_node
from agents.context_resolver_node import make_context_resolver_node
from agents.planner import make_planner_node
from agents.clarifier import make_clarifier_node
from agents.schema_entity import make_schema_node, make_entity_node
from agents.pattern_matcher import make_pattern_matcher_node
from agents.sql_author import make_sql_author_node
from agents.verifier import make_verifier_node
from agents.critic import make_critic_node
from agents.knowledge import make_knowledge_node
from agents.general_chat import make_general_chat_node
from agents.presenter import make_presenter_node

import config
from utils.logger import log_json
from utils.token_tracker import get_query_token_data

if TYPE_CHECKING:
    from agents.dependencies import AgentDependencies


# ── Routing functions ──────────────────────────────────────────────────────────

def _route_after_router(state: AgentState) -> Literal[
    "planner", "schema_node", "knowledge", "general_chat", "clarifier", "presenter"
]:
    intent = state.get("intent", "")

    if state.get("needs_clarification") and state.get("clarification_payload"):
        return "clarifier"

    # Immediate responses (greetings etc.) skip planner entirely
    if state.get("immediate_response"):
        return "presenter"

    if intent == "db_query":
        return "planner" if config.PLANNER_ENABLED else "schema_node"

    if intent == "pdf_query":
        return "planner" if config.PLANNER_ENABLED else "knowledge"

    if intent in ("non_erp", "vague", "chitchat"):
        if config.GENERAL_CHAT_ENABLED:
            return "planner" if config.PLANNER_ENABLED else "general_chat"
        return "presenter"

    # greeting / farewell / thanks / meta_followup / schema_query
    # Also handles router errors (empty intent) — default to db_query path
    if not intent or state.get("error"):
        return "planner" if config.PLANNER_ENABLED else "schema_node"

    return "presenter"


def _route_after_context_resolver(state: AgentState) -> Literal["router"]:
    """LLM-first: context_resolver is always followed by the Router LLM.

    The skip_router short-circuit is removed — the resolver is now a
    hint-builder only and never makes the routing decision itself.
    """
    return "router"


def _route_after_planner(state: AgentState) -> Literal[
    "schema_node", "knowledge", "general_chat", "clarifier", "presenter"
]:
    plan_steps = state.get("plan_steps", [])
    confidence = state.get("plan_confidence", 1.0)

    if not plan_steps:
        return "schema_node"

    first_kind = plan_steps[0].get("kind", "sql")

    if first_kind == "clarify":
        return "clarifier"

    if first_kind == "pdf":
        return "knowledge"

    if first_kind == "general":
        return "general_chat"

    # sql step(s)
    if confidence < config.PLANNER_CONFIDENCE_THRESHOLD:
        return "clarifier"

    # Log multi-step plans so plan-execution is visible at runtime.
    n_sql_steps = sum(1 for s in plan_steps if s.get("kind") == "sql")
    if n_sql_steps > 1:
        from utils.logger import log as _log
        _log.info("[Graph] multi-step plan → %d sql steps", n_sql_steps)

    return "schema_node"


def _route_after_entity_node(state: AgentState) -> Literal["pattern_matcher", "presenter", "router", "clarifier"]:
    """Route to pattern_matcher after entity resolution, or divert on special cases."""
    if state.get("restart_with_query"):
        return "router"
    if state.get("needs_clarification") and state.get("clarification_payload"):
        return "clarifier"
    if state.get("immediate_response"):
        return "presenter"
    return "pattern_matcher"


def _route_after_pattern_matcher(state: AgentState) -> Literal["sql_author", "verifier"]:
    """Phase 4: If pattern matched, go to verifier (skip sql_author). Otherwise, go to sql_author."""
    if state.get("pattern_matched"):
        return "verifier"
    return "sql_author"


def _route_after_sql_author(state: AgentState) -> Literal["verifier", "clarifier"]:
    if state.get("needs_clarification") and state.get("clarification_payload"):
        return "clarifier"
    return "verifier"


def _make_route_after_critic(max_replans: int):
    def _route(state: AgentState) -> Literal["sql_author", "presenter"]:
        replan_hint = state.get("replan_hint")
        replans = state.get("replans", 0)
        if replan_hint and replans < max_replans:
            return "sql_author"
        return "presenter"
    return _route


def _increment_replans(state: AgentState) -> dict:
    return {"replans": state.get("replans", 0) + 1}


def _node_trace_fields(state: AgentState, result: dict | None = None) -> dict:
    result = result or {}
    frame = result.get("query_frame") or state.get("query_frame") or {}
    rows = result.get("rows") or state.get("rows") or []
    selected_tables = result.get("selected_tables") or state.get("selected_tables") or []
    try:
        row_count = len(rows or [])
    except Exception:
        row_count = None
    return {
        "trace_id": state.get("trace_id"),
        "intent": result.get("intent") or state.get("intent"),
        "execution_shape": result.get("execution_shape") or state.get("execution_shape"),
        "frame_action": result.get("query_frame_action") or state.get("query_frame_action"),
        "frame_confidence": result.get("query_frame_confidence") or state.get("query_frame_confidence"),
        "transition_type": result.get("transition_type") or state.get("transition_type"),
        "transition_authority": result.get("transition_authority") or state.get("transition_authority"),
        "frame": frame,
        "selected_tables": selected_tables,
        "row_count": row_count,
        "failure_stage": result.get("failure_stage") or state.get("failure_stage"),
        "response_class": result.get("response_class") or state.get("response_class"),
        "tokens_total": get_query_token_data().get("total_tokens", 0),
    }


def _observed_node(node_name: str, node):
    async def _call_async(state: AgentState):
        started = time.perf_counter()
        log_json("agent_node_start", node=node_name, **_node_trace_fields(state))
        try:
            if inspect.iscoroutinefunction(node):
                result = await node(state)
            else:
                maybe = node(state)
                result = await maybe if inspect.isawaitable(maybe) else maybe
            latency_ms = round((time.perf_counter() - started) * 1000, 2)
            log_json(
                "agent_node_end",
                node=node_name,
                latency_ms=latency_ms,
                **_node_trace_fields(state, result if isinstance(result, dict) else {}),
            )
            return result
        except Exception as exc:
            latency_ms = round((time.perf_counter() - started) * 1000, 2)
            log_json(
                "agent_node_error",
                node=node_name,
                latency_ms=latency_ms,
                error_type=type(exc).__name__,
                error=str(exc)[:500],
                **_node_trace_fields(state),
            )
            raise
    return _call_async


# ── Graph builder ──────────────────────────────────────────────────────────────

def build_graph(deps: "AgentDependencies"):
    """
    Compile and return the LangGraph StateGraph for the multi-agent ERP chatbot.

    Args:
        deps: AgentDependencies instance with all pipeline objects.

    Returns:
        A compiled LangGraph graph ready for .invoke() / .astream().
    """
    builder = StateGraph(AgentState)

    # ── Register nodes ─────────────────────────────────────────────────────
    # context_resolver is the new entry point when
    # config.BACKEND_CONTEXT_RESOLVER_ENABLED is true (default False in PR 2).
    # It populates standalone_query, is_followup, followup_kind, clear_context
    # deterministically from session state, then ALWAYS flows into the Router.
    # The Router short-circuit (resolver_skipped_router=True) is wired in
    # PR 4 alongside the slim Router prompt.
    builder.add_node("context_resolver", _observed_node("context_resolver", make_context_resolver_node(deps)))
    builder.add_node("router", _observed_node("router", make_router_node(deps)))
    builder.add_node("planner", _observed_node("planner", make_planner_node(deps)))
    builder.add_node("clarifier", _observed_node("clarifier", make_clarifier_node(deps)))
    # schema_node: deterministic FAISS + date + examples (zero LLM calls)
    builder.add_node("schema_node", _observed_node("schema_node", make_schema_node(deps)))
    # entity_node: LLM-conditional entity extraction (skipped for ~60 % of queries)
    builder.add_node("entity_node", _observed_node("entity_node", make_entity_node(deps)))
    builder.add_node("pattern_matcher", _observed_node("pattern_matcher", make_pattern_matcher_node(deps)))
    builder.add_node("sql_author", _observed_node("sql_author", make_sql_author_node(deps)))
    builder.add_node("verifier", _observed_node("verifier", make_verifier_node(deps)))
    builder.add_node("_increment_replans", _observed_node("_increment_replans", _increment_replans))
    builder.add_node("critic", _observed_node("critic", make_critic_node(deps)))
    builder.add_node("knowledge", _observed_node("knowledge", make_knowledge_node(deps)))
    builder.add_node("general_chat", _observed_node("general_chat", make_general_chat_node(deps)))
    builder.add_node("presenter", _observed_node("presenter", make_presenter_node(deps)))

    # ── Entry point ────────────────────────────────────────────────────────
    # Flag-gated (PR 2 + PR 4). With the resolver enabled, every turn first
    # passes through the deterministic resolver. PR 4 adds the conditional
    # skip-router edge: when the resolver is highly confident AND quick_classify
    # would not have caught the raw query, the Router LLM call is bypassed
    # entirely and the standalone_query flows straight to the planner /
    # schema_node (mirroring what Router would have picked for db_query).
    # With the flag off, behaviour is identical to the legacy router-as-entry
    # path.
    if config.BACKEND_CONTEXT_RESOLVER_ENABLED:
        builder.set_entry_point("context_resolver")
        builder.add_conditional_edges(
            "context_resolver",
            _route_after_context_resolver,
            {
                "router": "router",
                "planner": "planner",
                "schema_node": "schema_node",
            },
        )
    else:
        builder.set_entry_point("router")

    # ── Edges ──────────────────────────────────────────────────────────────
    builder.add_conditional_edges(
        "router",
        _route_after_router,
        {
            "planner": "planner",
            "schema_node": "schema_node",
            "knowledge": "knowledge",
            "general_chat": "general_chat",
            "clarifier": "clarifier",
            "presenter": "presenter",
        },
    )

    builder.add_conditional_edges(
        "planner",
        _route_after_planner,
        {
            "schema_node": "schema_node",
            "knowledge": "knowledge",
            "general_chat": "general_chat",
            "clarifier": "clarifier",
            "presenter": "presenter",
        },
    )

    # schema_node is always deterministic → always advances to entity_node
    builder.add_edge("schema_node", "entity_node")

    builder.add_conditional_edges(
        "entity_node",
        _route_after_entity_node,
        {
            "pattern_matcher": "pattern_matcher",
            "presenter": "presenter",
            "router": "router",
            "clarifier": "clarifier",
        },
    )

    # Phase 4: pattern_matcher routing
    builder.add_conditional_edges(
        "pattern_matcher",
        _route_after_pattern_matcher,
        {
            "sql_author": "sql_author",
            "verifier": "verifier",  # Phase 5: route to verifier when pattern matched
        },
    )

    # Phase 5: sql_author → verifier → critic
    builder.add_conditional_edges(
        "sql_author",
        _route_after_sql_author,
        {
            "verifier": "verifier",
            "clarifier": "clarifier",
        },
    )
    builder.add_edge("verifier", "critic")

    builder.add_conditional_edges(
        "critic",
        _make_route_after_critic(deps.max_replans),
        {
            "sql_author": "_increment_replans",
            "presenter": "presenter",
        },
    )

    builder.add_edge("_increment_replans", "sql_author")
    builder.add_edge("knowledge", "presenter")
    builder.add_edge("general_chat", "presenter")
    builder.add_edge("clarifier", "presenter")
    builder.add_edge("presenter", END)

    # ── Checkpointer for interrupt/resume support ──────────────────────────
    checkpointer = MemorySaver()

    return builder.compile(checkpointer=checkpointer)
