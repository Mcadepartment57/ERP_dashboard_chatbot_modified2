"""
LangGraph node wrapper for the Backend Context Resolver (LLM-first refactor).

Single responsibility: pack ``AgentState`` fields into a call to
``pipeline.context_resolver.resolve_context``, then forward the returned HINT
fields into state for the Router LLM to consume.

The resolver no longer decides ``is_followup`` / ``standalone_query`` /
inheritance. The Router LLM is the load-bearing decision-maker; the resolver
is a structured hint-builder. The ``skip_router`` short-circuit is removed:
the Router LLM unconditionally runs for every non-``quick_classify`` turn.
``quick_classify`` (greetings / non-ERP / schema / supplier) still runs inside
``agents/router.py`` itself — no need to duplicate it here.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from agents.state import AgentState
from agents.timeout_utils import with_node_timeout
from pipeline.context_resolver import resolve_context
from utils.logger import log

if TYPE_CHECKING:
    from agents.dependencies import AgentDependencies


def make_context_resolver_node(deps: "AgentDependencies"):
    """Return a LangGraph node that runs the Backend Context Resolver.

    ``deps`` is accepted for signature symmetry with the other node factories
    (`make_router_node`, `make_planner_node`, ...) but the resolver doesn't
    need any dependency — it's pure-functional over AgentState.
    """
    del deps  # unused in PR 2; reserved for future extensions

    @with_node_timeout("context_resolver")
    async def context_resolver_node(state: AgentState) -> dict:
        raw_query = state.get("preprocessed_query") or state.get("user_query") or ""

        result = resolve_context(
            raw_query=raw_query,
            last_date_keyword=state.get("last_date_keyword"),
            last_date_from=state.get("last_date_from"),
            last_date_to=state.get("last_date_to"),
            last_intent=state.get("last_intent"),
            base_question=state.get("base_question"),
            pre_resolved_entities=state.get("pre_resolved_entities") or {},
            last_result_top_entity=state.get("last_result_top_entity"),
            last_result_rows_compact=state.get("last_result_rows_compact") or [],
            has_session_context=state.get("has_session_context", False),
        )

        log.info(
            "[ContextResolver] hints: reset=%s deictic=%s pronoun=%s raw_date=%s top_entity=%s trace=%s",
            result.clear_context,
            result.has_result_deictic,
            result.has_pronoun,
            result.raw_date_keyword,
            (result.prior_top_entity or {}).get("name") if result.prior_top_entity else None,
            result.trace,
        )

        # State delta — LLM-first architecture. The resolver no longer decides
        # is_followup / standalone_query; the Router LLM is the load-bearing
        # decision-maker. We forward the resolver's HINT fields so the Router
        # has rich structured context to reason over.
        return {
            "standalone_query": raw_query,            # Router LLM will refine.
            "is_followup": False,                     # Router LLM will decide.
            "followup_kind": "new",                   # Router LLM will decide.
            "clear_context": result.clear_context,    # Hint: reset detected.
            "was_rewritten": False,
            "resolver_trace": list(result.trace),
            # Structured hints for the Router LLM's user-prompt builder.
            "resolver_has_result_deictic": result.has_result_deictic,
            "resolver_has_pronoun": result.has_pronoun,
            "resolver_raw_date_keyword": result.raw_date_keyword,
            "resolver_prior_top_entity": result.prior_top_entity,
            "resolver_prior_date_keyword": result.prior_date_keyword,
            "resolver_prior_rows_compact": result.prior_rows_compact,
        }

    return context_resolver_node
