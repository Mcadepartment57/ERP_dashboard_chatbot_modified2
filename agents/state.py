"""
AgentState: the shared TypedDict that flows through the LangGraph state machine.

Full data (rows, schema_ddl) lives here; each LLM agent only sees compressed
summaries. This keeps token usage bounded while remaining fully observable.
"""

from typing import TypedDict, List, Dict, Optional, Annotated
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    # ── Input ──────────────────────────────────────────────────────────────
    user_query: str                      # Raw user input
    preprocessed_query: str             # After typo correction + pronoun resolution
    standalone_query: str               # After follow-up rewrite (set by Router agent)
    session_id: str
    source_route_override: Optional[str]  # Validated upstream db_query/pdf_query decision
    source_route_confidence: float        # Confidence assigned by the upstream source gate
    source_route_authority: Optional[str] # embedding | llm_adjudicator | user_choice
    pdf_request_plan: Optional[Dict]       # Reusable PDF intent/module plan from source adjudication

    # ── Session anchor (from ConversationSession) ──────────────────────────
    base_question: Optional[str]        # Anchor question for follow-up chains (last non-followup)
    last_standalone_query: Optional[str]  # Rewritten standalone of MOST RECENT turn (follow-up aware)
    recent_turns: List[Dict]            # Compact recent transcript excerpt for continuity prompts
    base_sql: Optional[str]             # Anchor SQL for follow-up chains
    base_structural: Optional[Dict]     # Structural extract of anchor SQL
    base_result_summary: Optional[str]  # Compact result of anchor query e.g. "Month=4 (April), Sales=1049634"
    last_intent: Optional[str]          # Last resolved intent value
    has_session_context: bool           # Whether session has prior context
    pre_resolved_entities: Optional[Dict]  # Previously resolved entities from prior turn
    last_result_top_entity: Optional[Dict]  # Top-ranked entity from prior result for pronoun resolution
    last_result_shape: Optional[Dict]    # Compact shape of prior result (row/column counts, flags, group keys)
    query_chain: List[Dict]               # Last 3 turns: [{question, top_entity, result_summary}, ...]
    prior_query_frame: Optional[Dict]      # Normalized frame from previous DB turn
    query_frame: Optional[Dict]            # Resolved normalized frame for this turn
    query_frame_action: Optional[str]      # new_query | modify_previous | reset | clarify
    query_frame_confidence: float
    query_frame_rationale: Optional[str]
    frame_transition: Dict                    # replace/update/reference/clarify decision and evidence
    frame_delta: Dict                       # Validated slots changed/cleared by frame-v2
    reference_bindings: List[Dict]          # Typed prior-result/top-entity bindings
    transition_type: Optional[str]          # reset | new_topic | modifier_update | prior_result_reference | top_entity_reference | ambiguous
    transition_confidence: float            # Confidence from the authoritative transition reducer
    transition_authority: Optional[str]     # frame_v2 when FrameV2 owns continuity/topic-shift state
    company_country: str                  # User's company country for tax disambiguation
    last_date_keyword: Optional[str]      # Prior-turn date_keyword (e.g. "EXPLICIT_M1_2026") for date inheritance
    last_date_from: Optional[str]         # Prior-turn date range start (ISO string)
    last_date_to: Optional[str]           # Prior-turn date range end (ISO string)
    last_result_rows_compact: List[Dict]  # Top 10 rows of prior result, key columns only — for "in this"/"among those" resolution
    date_inherited_from_session: bool     # True when current turn's date_keyword was carried forward from prior turn

    # ── Router agent output ────────────────────────────────────────────────
    intent: str
    # Values: db_query | pdf_query | greeting | farewell | thanks | chitchat
    #         non_erp | vague | meta_followup | schema_query
    is_followup: bool
    followup_kind: str                  # new | data_followup | meta_followup
    is_multi_step: bool                 # True when query has sequential dependency (e.g. "top product, then their trend")
    immediate_response: Optional[str]   # Pre-built reply for greetings/non-erp/vague
    matched_rule: Optional[str]         # Which regex rule matched (for logging)
    was_rewritten: bool                 # True when router produced a self-contained standalone_query distinct from the raw input
    clear_context: bool                 # True when user explicitly rejected prior subject ("not asking about X", "ignore that") — wipes session.last_resolved_entities for next turn

    # ── LLM-first Router structured-output fields ────────────────────────
    # Populated by agents/router.py from the Router LLM's JSON response.
    # Downstream nodes (schema_entity, sql_author) consume inherited_entities
    # as the source of truth for entity inheritance — they MUST NOT
    # synthesize their own inheritance from last_result_top_entity.
    inherited_entities: Dict[str, str]            # {"customer": "WASIM"} or {}
    inherited_period_keyword: Optional[str]       # "THIS_YEAR" / "EXPLICIT_M1_2025" / None
    router_rationale: Optional[str]               # LLM's short why-string for audit
    router_plan_steps: Optional[List[Dict]]       # Plan steps from merged router+planner LLM (Tier 2.1); None when planner runs its own LLM
    # Merge C: proper-noun entities extracted by the router LLM in the same
    # call that classifies continuation + actions. None when the router LLM
    # did not fire (fresh query); [] when it ran and found no entities;
    # ["VEEN", ...] otherwise. schema_entity_node consumes this to skip its
    # own LLM gate call.
    router_extracted_entities: Optional[List[str]]

    # ── Backend Context Resolver hints (LLM-first refactor) ──────────────
    # The resolver is now a HINT BUILDER, not a decision-maker. These fields
    # are consumed by the Router LLM's user-prompt builder so it has rich
    # structured context to decide is_followup / inheritance / clear_context.
    resolver_trace: List[str]                     # Debug breadcrumb (e.g. ["hint:reset", "hint:raw-date=THIS_YEAR"])
    resolver_has_result_deictic: bool             # "in this list" / "among those" / "of the top N" in raw
    resolver_has_pronoun: bool                    # IMPLICIT_FOLLOWUP_PAT matched in raw (informational)
    resolver_raw_date_keyword: Optional[str]      # User-supplied date keyword in raw, if any
    resolver_prior_top_entity: Optional[Dict]     # Pass-through of prior turn's top entity
    resolver_prior_date_keyword: Optional[str]    # Pass-through of prior turn's date keyword
    resolver_prior_rows_compact: List[Dict]       # Pass-through of prior turn's compact rows

    # ── Schema + Entity agent output ──────────────────────────────────────
    selected_tables: List[str]
    schema_ddl: str
    resolved_entities: Dict             # {customer_names, product_names, etc.}
    few_shot_examples: List[Dict]
    date_keyword: Optional[str]
    entity_resolved_without_date: bool  # True when customer resolved with no date
    topic_shifted: bool                 # True when schema_entity detected the user moved away from the prior subject (no continuation signal AND no entity name in raw query) — signals app.py to wipe stale session.last_resolved_entities / last_result_top_entity

    # ── Clarification ──────────────────────────────────────────────────────
    needs_clarification: bool
    clarification_payload: Optional[Dict]   # Serialised ClarificationRequest

    # ── SQL Author agent output ────────────────────────────────────────────
    generated_sql: Optional[str]
    final_sql: Optional[str]
    rows: List[Dict]                    # Full result data (never sent to LLM)
    columns: List[str]
    row_count: int
    execution_error: Optional[str]
    failure_stage: Optional[str]         # sql_generation | sql_validation | semantic_contract | database_execution
    response_class: Optional[str]       # Stable user-response classification for internal failures
    corrections: int                    # LLM-based SQL corrections attempted (cap: 1)
    semantic_contract_issues: List[str] # Pre-execution frame-vs-SQL violations

    # ── Knowledge agent output ─────────────────────────────────────────────
    pdf_answer: Optional[str]
    pdf_sources: List[Dict]
    pdf_images: List[Dict]
    pdf_ui_controls: List[Dict]
    pdf_navigation_actions: List[Dict]
    pdf_section: Optional[str]
    pdf_topic: Optional[str]
    pdf_chat_history: List[Dict]   # Session PDF Q&A history passed in for multi-turn continuity
    pdf_conversation_memory: Dict  # Bounded module/topic-aware PDF memory for long conversations

    # ── Planner agent output ──────────────────────────────────────────────
    plan_steps: List[Dict]              # [{kind, query, depends_on, merge_strategy}]
    plan_confidence: float              # 0.0–1.0 planner confidence score
    plan_rationale: Optional[str]       # Short trace string
    step_results: List[Dict]            # Per-step SQL results for multi-step plans
    execution_shape: Optional[str]      # single_sql | parallel_sql | mixed_workflow | clarify

    # ── Phase 2: Chain-of-Thought SQL reasoning ───────────────────────────
    sql_reasoning: Optional[str]        # CoT reasoning text from NL2SQLGenerator (logged, not sent to users)

    # ── Phase 4: Pattern Library ──────────────────────────────────────────
    pattern_matched: bool               # True when pattern_matcher found a verified pattern
    pattern_id: Optional[str]           # Matched pattern ID (e.g. "top_N_by_metric_for_period")
    pattern_sql: Optional[str]          # Template-filled SQL from pattern library (bypasses sql_author)

    # ── Phase 5: Verifier agent output ───────────────────────────────────
    verifier_result: Optional[str]      # "CORRECT" | "ISSUE" | "SKIPPED"
    verifier_issues: List[str]          # List of specific issues found by verifier

    # ── Critic agent output ────────────────────────────────────────────────
    confidence: str                     # high | medium | low
    warnings: List[str]
    suggestions: List[str]
    replans: int                        # SQL Author replans triggered (cap: 1)
    replan_hint: Optional[str]          # Reason for replan (feeds back to sql_author)

    # ── General-chat agent output ─────────────────────────────────────────
    general_chat_answer: Optional[str]

    # ── Reflector / learning ──────────────────────────────────────────────
    turn_summary: Optional[str]         # "top_n customer, 5 rows, success" — for reflector

    # ── Graph restart signal ──────────────────────────────────────────────
    restart_with_query: Optional[str]   # Set by schema_entity to re-route new query via router

    # ── Presenter output ───────────────────────────────────────────────────
    final_response: Optional[str]       # The formatted natural language response
    final_intent: Optional[str]         # Intent enum value for logging

    # ── Agent trace messages ───────────────────────────────────────────────
    messages: Annotated[list, add_messages]


def make_initial_state(
    user_query: str,
    preprocessed_query: str,
    session_id: str,
    base_question: Optional[str] = None,
    last_standalone_query: Optional[str] = None,
    recent_turns: Optional[list] = None,
    base_sql: Optional[str] = None,
    base_structural: Optional[Dict] = None,
    base_result_summary: Optional[str] = None,
    last_intent: Optional[str] = None,
    has_session_context: bool = False,
    pre_resolved_entities: Optional[Dict] = None,
    is_followup: bool = False,
    last_result_top_entity: Optional[Dict] = None,
    last_result_shape: Optional[Dict] = None,
    query_chain: Optional[list] = None,
    prior_query_frame: Optional[Dict] = None,
    query_frame_action: Optional[str] = None,
    query_frame_confidence: float = 0.0,
    query_frame_rationale: Optional[str] = None,
    company_country: str = "",
    last_date_keyword: Optional[str] = None,
    last_date_from: Optional[str] = None,
    last_date_to: Optional[str] = None,
    last_result_rows_compact: Optional[list] = None,
    pdf_chat_history: Optional[list] = None,
    pdf_conversation_memory: Optional[Dict] = None,
    source_route_override: Optional[str] = None,
    source_route_confidence: float = 0.0,
    source_route_authority: Optional[str] = None,
    pdf_request_plan: Optional[Dict] = None,
) -> AgentState:
    """Create a fresh AgentState for a new query."""
    return AgentState(
        user_query=user_query,
        preprocessed_query=preprocessed_query,
        standalone_query=preprocessed_query,
        session_id=session_id,
        source_route_override=source_route_override,
        source_route_confidence=source_route_confidence or 0.0,
        source_route_authority=source_route_authority,
        pdf_request_plan=pdf_request_plan,
        base_question=base_question,
        last_standalone_query=last_standalone_query,
        recent_turns=recent_turns or [],
        base_sql=base_sql,
        base_structural=base_structural,
        base_result_summary=base_result_summary,
        last_intent=last_intent,
        has_session_context=has_session_context,
        pre_resolved_entities=pre_resolved_entities or {},
        last_result_top_entity=last_result_top_entity,
        last_result_shape=last_result_shape,
        query_chain=query_chain or [],
        prior_query_frame=prior_query_frame or {},
        query_frame=None,
        query_frame_action=query_frame_action,
        query_frame_confidence=query_frame_confidence or 0.0,
        query_frame_rationale=query_frame_rationale,
        frame_transition={},
        frame_delta={},
        reference_bindings=[],
        transition_type=None,
        transition_confidence=0.0,
        transition_authority=None,
        company_country=company_country,
        last_date_keyword=last_date_keyword,
        last_date_from=last_date_from,
        last_date_to=last_date_to,
        last_result_rows_compact=last_result_rows_compact or [],
        date_inherited_from_session=False,
        intent="",
        is_followup=is_followup,
        followup_kind="new",
        is_multi_step=False,
        immediate_response=None,
        matched_rule=None,
        was_rewritten=False,
        clear_context=False,
        inherited_entities={},
        inherited_period_keyword=None,
        router_rationale=None,
        router_plan_steps=None,
        router_extracted_entities=None,
        resolver_trace=[],
        resolver_has_result_deictic=False,
        resolver_has_pronoun=False,
        resolver_raw_date_keyword=None,
        resolver_prior_top_entity=None,
        resolver_prior_date_keyword=None,
        resolver_prior_rows_compact=[],
        selected_tables=[],
        schema_ddl="",
        resolved_entities={},
        few_shot_examples=[],
        date_keyword=None,
        entity_resolved_without_date=False,
        topic_shifted=False,
        needs_clarification=False,
        clarification_payload=None,
        generated_sql=None,
        final_sql=None,
        rows=[],
        columns=[],
        row_count=0,
        execution_error=None,
        failure_stage=None,
        response_class=None,
        corrections=0,
        semantic_contract_issues=[],
        pdf_answer=None,
        pdf_sources=[],
        pdf_images=[],
        pdf_ui_controls=[],
        pdf_navigation_actions=[],
        pdf_section=None,
        pdf_topic=None,
        pdf_chat_history=pdf_chat_history or [],
        pdf_conversation_memory=pdf_conversation_memory or {},
        plan_steps=[],
        plan_confidence=1.0,
        plan_rationale=None,
        step_results=[],
        execution_shape=None,
        sql_reasoning=None,
        pattern_matched=False,
        pattern_id=None,
        pattern_sql=None,
        verifier_result=None,
        verifier_issues=[],
        confidence="medium",
        warnings=[],
        suggestions=[],
        replans=0,
        replan_hint=None,
        general_chat_answer=None,
        turn_summary=None,
        restart_with_query=None,
        final_response=None,
        final_intent=None,
        messages=[],
    )
