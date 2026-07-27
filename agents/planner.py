"""
Planner Agent node.

Runs after the Router on db_query / pdf_query / vague intents.
Decomposes the query into ordered steps with semantic labels, assigns
confidence, and routes to schema_entity, general_chat, clarifier, or
knowledge accordingly.

Design (LLM-driven, no regex pattern matching):
- The LLM is the semantic parser. The harness enforces structure via a
  pydantic schema and rejects/re-prompts on structural failures.
- Uses AGENT_MODEL_MAIN (the same strong model used by Router/SQL Author);
  multi-step decomposition is the highest-leverage decision in the pipeline.
- One validation-retry round: if the first response fails the pydantic
  schema (SQL in `query`, placeholders, missing `label`), re-prompt with
  the exact error and ask for a fresh plan.

SQL detection (Issue 1 fix):
- Replaced naive `_FORBIDDEN_SQL_TOKENS` substring scan with context-aware
  regex patterns.  "FROM" is only flagged when followed by a DB identifier
  (V_Xxx, [Xxx], schema.table, or a word followed by a SQL clause keyword)
  so natural English like "enquiries from last month" is never rejected.
- All other patterns follow the same principle: detect SQL *structure*, not
  isolated keywords that also appear in plain English.
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import TYPE_CHECKING, List, Dict, Literal, Optional

from pydantic import BaseModel, Field, ValidationError, field_validator

from utils.logger import log
from utils.prompt_contracts import create_structured_chat_completion
from utils.token_tracker import track_token_usage
from agents.prompts import PLANNER_SYSTEM_PROMPT
from agents.state import AgentState
from agents.timeout_utils import with_node_timeout
from pipeline.query_frame import frame_to_query

import config

if TYPE_CHECKING:
    from agents.dependencies import AgentDependencies


# ── SQL structural detection (context-aware regex) ───────────────────────────
#
# Production principle: detect SQL *structure*, not isolated keywords.
# "FROM" is a SQL keyword but also a common English preposition ("enquiries
# from last month").  Each pattern below fires only when the keyword appears
# in a genuine SQL syntactic context, eliminating false positives.
#
# Preference: false negatives (letting mild SQL slip) over false positives
# (rejecting valid English).  The SQL Author validates and refuses unsafe
# SQL anyway, so mild slip-through has no security impact.

_SQL_STRUCTURAL_PATTERNS: tuple[tuple[re.Pattern, str], ...] = (
    # SELECT — the definitive SQL marker; never appears in a plain-English plan step
    (re.compile(r"\bSELECT\b", re.IGNORECASE), "SELECT"),

    # FROM followed by a SQL identifier:
    #   V_Something / v_something  — ERP view prefix (all views in this system)
    #   [BracketedName]            — SQL Server bracket syntax
    #   schema.table               — dot-qualified name (dbo.Orders, etc.)
    #
    # NOT matched: "from last month", "from January", "from customer X",
    #              "from March on", "from operations where applicable"
    #
    # Deliberately omits the sub-pattern `\w+\s+(?:WITH|WHERE|JOIN|ON)` that
    # was here earlier: it caused false positives on "from January where",
    # "from Q1 on", "from operations where" etc.  The SQL Author validates all
    # generated SQL anyway, so missing a non-prefixed table name is harmless.
    (re.compile(
        r"\bFROM\s+(?:"
        r"V_\w+"              # ERP view prefix (V_InquiryHeader, V_InvoiceHeader …)
        r"|v_\w+"             # lowercase variant
        r"|\[[^\]]+\]"        # SQL Server bracket syntax: [TableName]
        r"|\w{2,}\.[A-Za-z_]\w+"  # schema-qualified: dbo.Orders, hr.Employees
                              # \w{2,} → schema ≥2 chars (excludes "e" in "e.g.")
                              # [A-Za-z_] → table starts with letter (excludes
                              #             digit tokens like "2026" in "Q1.2026")
        r")",
        re.IGNORECASE,
    ), "FROM <table>"),

    # WHERE with a SQL condition expression (column op value)
    # NOT matched: "show me where the revenue goes" (no comparison operator)
    (re.compile(
        r"\bWHERE\s+\[?\w[\w\s]*\]?\s*(?:=|<>|!=|>=|<=|>|<)\s*['\"]?\w",
        re.IGNORECASE,
    ), "WHERE <col>=<val>"),
    (re.compile(r"\bWHERE\s+\[?\w[\w\s]*\]?\s+IS\s+(?:NOT\s+)?NULL\b", re.IGNORECASE),
     "WHERE IS NULL"),
    (re.compile(r"\bWHERE\s+\[?\w[\w\s]*\]?\s+IN\s*\(", re.IGNORECASE),
     "WHERE IN(...)"),

    # JOIN with an explicit type qualifier — always SQL
    (re.compile(r"\b(?:INNER|LEFT|RIGHT|FULL|OUTER|CROSS)\s+JOIN\b", re.IGNORECASE),
     "<type> JOIN"),

    # Bare JOIN only when followed by a table identifier (not "join the team")
    (re.compile(r"\bJOIN\s+(?:V_|v_|\[|\w+\.)", re.IGNORECASE), "JOIN <table>"),

    # ORDER BY and GROUP BY are intentionally NOT checked here.
    # Both appear naturally in plan-step English:
    #   "in order by date", "rank in order by sales"
    #   "group by region", "breakdown grouped by customer"
    # When the LLM accidentally writes full SQL (SELECT … ORDER BY … GROUP BY),
    # the SELECT or FROM <table> patterns above already catch it before we get here.
    # A lone ORDER BY / GROUP BY fragment without SELECT/FROM is a degenerate case
    # that the NL2SQL generator handles safely (treats as context, not execution).

    # HAVING only when followed by an aggregate function — that combination
    # never appears in plain English plan steps.
    (re.compile(r"\bHAVING\s+(?:COUNT|SUM|AVG|MAX|MIN)\b", re.IGNORECASE),
     "HAVING <agg>"),

    # SQL Server paging syntax — always carries a digit
    (re.compile(r"\bLIMIT\s+\d+\b", re.IGNORECASE), "LIMIT <n>"),
    (re.compile(r"\bOFFSET\s+\d+\b", re.IGNORECASE), "OFFSET <n>"),
    (re.compile(r"\bFETCH\s+(?:NEXT|FIRST)\s+\d+\b", re.IGNORECASE), "FETCH NEXT/FIRST <n>"),

    # UNION only when immediately followed by SELECT (UNION alone can appear in English)
    (re.compile(r"\bUNION\s+(?:ALL\s+)?SELECT\b", re.IGNORECASE), "UNION SELECT"),
)

# Placeholder tokens — structural injection markers, never valid in English steps
_PLACEHOLDER_PATTERNS: tuple[tuple[re.Pattern, str], ...] = (
    (re.compile(r"@\w+"), "@variable"),
    (re.compile(r":result_from_step\b"), ":result_from_step"),
    (re.compile(r"<[A-Za-z][^>]*>"), "<...>"),
    (re.compile(r"\bIN\s*\(\s*\)", re.IGNORECASE), "IN()"),
    (re.compile(r"\bIN\s*\(\s*,", re.IGNORECASE), "IN(,)"),
)


# ── Pydantic schema for plan validation ─────────────────────────────────────

class PlanStep(BaseModel):
    kind: Literal["sql", "pdf", "general", "clarify"]
    query: str = Field(..., min_length=3)
    label: str = Field("", max_length=40)
    depends_on: Optional[int] = None
    merge_strategy: Optional[Literal[
        "side_by_side", "union", "join_on_key", "llm_summary"
    ]] = None
    # The LLM sets this true only when a dependent step's query refers back to
    # the parent's result without naming the concrete value (e.g. "their trend",
    # "for the top one"). The SQL Author uses the flag to decide whether to
    # spend a rewriter LLM call before NL2SQL.
    needs_parent_substitution: bool = False

    @field_validator("query")
    @classmethod
    def must_be_plain_english(cls, v: str) -> str:
        """Reject if the query looks like SQL or contains placeholder tokens.

        Uses structural regex patterns instead of keyword substring matching,
        so common English words like 'from', 'where', 'order' are never
        falsely flagged when they appear as prepositions or conjunctions.
        """
        for pattern, label in _SQL_STRUCTURAL_PATTERNS:
            if pattern.search(v):
                raise ValueError(
                    f"step.query is SQL, not plain English (matched: '{label}')"
                )
        for pattern, label in _PLACEHOLDER_PATTERNS:
            if pattern.search(v):
                raise ValueError(
                    f"step.query contains a placeholder token ('{label}')"
                )
        return v.strip()


class PlanResponse(BaseModel):
    steps: List[PlanStep] = Field(..., min_length=1, max_length=3)
    confidence: float = Field(0.7, ge=0.0, le=1.0)
    rationale: str = ""


# ── Helpers ─────────────────────────────────────────────────────────────────

def _parse_planner_json(raw: str) -> dict:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.MULTILINE)
        text = re.sub(r"\s*```$", "", text, flags=re.MULTILINE)
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass
    return {}


def _single_step(query: str, kind: str = "sql", label: str = "") -> List[Dict]:
    return [{
        "kind": kind,
        "query": query,
        "label": label or "Result",
        "depends_on": None,
        "merge_strategy": None,
    }]


def _frame_has_actionable_slots(frame: Optional[Dict]) -> bool:
    if not isinstance(frame, dict) or not frame:
        return False
    for key in ("metric", "dimension", "period_keyword", "tax_mode", "result_scope", "sort", "grain"):
        val = frame.get(key)
        if val not in (None, "", [], {}):
            return True
    if frame.get("limit") not in (None, "", [], {}):
        return True
    entities = frame.get("entities") or {}
    return bool(entities)


# Compound/comparison markers — gate for the planner LLM early-exit.
#
# When the router says is_multi_step=False and NONE of these markers appear,
# the query is treated as a single step without calling the LLM planner.
# When a marker IS found, the LLM planner runs to decide the exact structure.
#
# Design: include ONLY patterns that signal a genuine parallel comparison or
# explicit conjunction between two separate data requests.  Superlatives
# (highest/lowest/top/bottom/last/worst/least) are excluded — they produce a
# single TOP-N SQL and are handled entirely by the NL2SQL generator.
# Including "last " previously caused "last month" queries to call the planner
# unnecessarily (two wasted LLM calls + ~1700 tokens per query).
_COMPOUND_MARKERS = (
    " and ",        # "top customer and their monthly trend", "sales and purchases"
    " vs",          # "this month vs last month", "vs." abbreviation
    " versus ",     # "january versus february"
    " against ",    # "compare X against Y"
    "compare ",     # "compare monthly sales of A and B"
    " both ",       # "show both this and last month"
)

# ── Ranking-word set for clause similarity check ─────────────────────────────
# The second clause must contain at least one of these for the embedding-based
# fast-path to consider it a "ranking modifier on same data".
_RANKING_WORDS: frozenset = frozenset({
    "most", "highest", "top", "best", "maximum", "max",
    "greatest", "largest", "more", "greater", "higher",
    "minimum", "min", "lowest", "least", "bottom", "worst",
    "smallest", "less", "lower", "performer", "leading",
})

# Complementary opposite pairs — when both clauses carry one of these, the
# query asks for BOTH ends of a distribution (top+bottom, best+worst).
# That is a genuine 2-step parallel comparison; do NOT merge into 1 step.
_COMPLEMENTARY_PAIRS: frozenset = frozenset({
    frozenset({"top", "bottom"}),
    frozenset({"highest", "lowest"}),
    frozenset({"most", "least"}),
    frozenset({"best", "worst"}),
    frozenset({"maximum", "minimum"}),
    frozenset({"max", "min"}),
    frozenset({"first", "last"}),
    frozenset({"largest", "smallest"}),
})


def _is_same_dimension_ranking(query: str) -> bool:
    """Return True when a compound query is asking for the same data sorted two ways.

    Uses embedding cosine similarity to check whether the two parts of the query
    are about the same data dimension.  Falls back to False on any error so the
    LLM planner always runs in the worst case.

    Principle: 'X for all Y AND who has the most X' is ONE sorted SQL query.
    The second clause is not a new data request — it is just a ranking of the
    same result set.  Order by X DESC; the answer to 'who has the most' is row 1.

    Genuine 2-step queries have LOW similarity between clauses:
      'top customer AND their monthly trend'  → different data dimensions → LLM
    """
    # ── 1. Split at " and " ───────────────────────────────────────────────
    q_lc = query.lower()
    split_idx = q_lc.find(" and ")
    if split_idx == -1:
        return False

    clause1 = query[:split_idx].strip()
    clause2 = query[split_idx + 5:].strip()
    if not clause1 or len(clause2) < 4:
        return False

    # ── 2. Check that clause2 contains a ranking/extremum word ───────────
    c2_tokens = set(re.findall(r"[a-z]+", clause2.lower()))
    c2_ranking = c2_tokens & _RANKING_WORDS
    if not c2_ranking:
        return False  # No ranking intent in clause2 → LLM decides

    # ── 3. Guard: complementary-pair queries are genuine 2-step ──────────
    c1_tokens = set(re.findall(r"[a-z]+", clause1.lower()))
    c1_ranking = c1_tokens & _RANKING_WORDS
    if c1_ranking:
        for pair in _COMPLEMENTARY_PAIRS:
            if c1_ranking & pair and c2_ranking & pair:
                log.info("[Planner] Complementary pair detected → 2-step parallel")
                return False  # e.g. "top X and bottom X"

    # ── 4. Embedding cosine similarity between the two clauses ───────────
    try:
        from pipeline.embedding_router import _ensure_ready, _model as _emb_model
        import numpy as np

        if not _ensure_ready() or _emb_model is None:
            return False

        vecs = _emb_model.encode(
            [clause1, clause2], normalize_embeddings=True
        )
        similarity = float(np.dot(vecs[0], vecs[1]))
        log.info(
            "[Planner] Clause similarity=%.3f | c1=%r c2=%r",
            similarity, clause1[:50], clause2[:40],
        )
        # High similarity + ranking word in clause2 → same data, single sorted step.
        # Threshold 0.72: tuned to pass "discount for all customers / who has most
        # discount" (≈0.80) while rejecting "top customer / their monthly trend" (≈0.55).
        return similarity >= 0.72

    except Exception as exc:
        log.warning("[Planner] Clause similarity check failed: %s — falling through to LLM", exc)
        return False


def make_planner_node(deps: "AgentDependencies"):
    """Return a LangGraph node function for the Planner agent."""

    groq_client = deps.groq_client
    # Use the MAIN model — multi-step decomposition is too important for the
    # small/fast tier (8B disobeyed the "plain English" rule in production).
    model = deps.llm_model_main

    @with_node_timeout("planner")
    async def planner_node(state: AgentState) -> dict:
        if not config.PLANNER_ENABLED:
            query = state["standalone_query"]
            intent = state.get("intent", "db_query")
            kind = "sql" if intent == "db_query" else ("pdf" if intent == "pdf_query" else "general")
            return {
                "plan_steps": _single_step(query, kind),
                "plan_confidence": 1.0,
                "plan_rationale": "planner_disabled",
                "execution_shape": "single_sql" if kind == "sql" else kind,
            }

        query = state["standalone_query"]
        intent = state.get("intent", "db_query")
        base_question = state.get("base_question")
        is_multi_step = state.get("is_multi_step", False)
        query_frame = state.get("query_frame") or {}

        # ── Zero-LLM fast pass: router already merged the plan in Stage 0 ──
        # When MERGE_ROUTER_PLANNER is on and the router fired the merged
        # ROUTER_INTENT_AND_PLAN_PROMPT, plan_steps is already populated and
        # validated by the same JSON contract this node would re-validate.
        # Adopt them verbatim — saves one LLM round-trip on compound queries.
        router_plan_steps = state.get("router_plan_steps")
        if router_plan_steps and intent == "db_query":
            try:
                parsed = PlanResponse.model_validate({
                    "steps": router_plan_steps,
                    "confidence": 0.9,
                    "rationale": "from merged router+planner",
                })
                log.info(
                    "[Planner] adopting %d step(s) from merged router+planner — no LLM call",
                    len(parsed.steps),
                )
                adopted_steps = [s.model_dump() for s in parsed.steps]
                if any(isinstance(s.get("depends_on"), int) for s in adopted_steps):
                    adopted_steps = _single_step(query, "sql", "Result")
                    execution_shape = "single_sql"
                    rationale = "dependent DB request collapsed to one relational SQL"
                else:
                    execution_shape = "parallel_sql" if len(adopted_steps) > 1 else "single_sql"
                    rationale = parsed.rationale
                return {
                    "plan_steps": adopted_steps,
                    "plan_confidence": parsed.confidence,
                    "plan_rationale": rationale,
                    "execution_shape": execution_shape,
                }
            except ValidationError as exc:
                log.warning(
                    "[Planner] router plan_steps failed validation (%s) — falling back to LLM planner",
                    str(exc)[:160],
                )

        # ── Fast pass for non-db intents ───────────────────────────────────
        if intent == "pdf_query":
            return {
                "plan_steps": _single_step(query, "pdf", "Documentation"),
                "plan_confidence": 1.0,
                "plan_rationale": "pdf route",
                "execution_shape": "pdf",
            }

        if intent in ("greeting", "farewell", "thanks", "chitchat"):
            return {
                "plan_steps": _single_step(query, "general", "Reply"),
                "plan_confidence": 1.0,
                "plan_rationale": "social intent",
                "execution_shape": "general",
            }

        # ── Cheap early exit: no compound markers and no validated router plan
        # means one relational SQL statement. The router can mark terse
        # follow-ups as multi-step merely because they depend on prior context;
        # that dependency is handled by frame/session state, not by the planner.
        if intent == "db_query":
            q_lc = query.lower()
            if not any(s in q_lc for s in _COMPOUND_MARKERS):
                if is_multi_step:
                    log.info(
                        "[Planner] Router multi_step ignored: no compound markers → single sql step (no LLM)"
                    )
                else:
                    log.info("[Planner] No compound markers → single sql step (no LLM)")
                return {
                    "plan_steps": _single_step(query, "sql", "Result"),
                    "plan_confidence": 0.9,
                    "plan_rationale": "single step (no compound markers)",
                    "execution_shape": "single_sql",
                }

            # ── Semantic same-dimension fast pass (no LLM) ───────────────
            # Uses embedding cosine similarity to detect "list all X AND who
            # has the most X" — same data, different aggregation → 1 sorted step.
            # Handles any phrasing without brittle regex patterns.
            if _is_same_dimension_ranking(query):
                log.info(
                    "[Planner] Same-dimension ranking detected (embedding similarity) "
                    "→ single sorted step (no LLM)"
                )
                return {
                    "plan_steps": _single_step(query, "sql", "Result"),
                    "plan_confidence": 0.9,
                    "plan_rationale": "single sorted list — same-dimension ranking modifier",
                }

        # ── LLM planner with validation + 1 retry ──────────────────────────
        # PR 4: when the resolver is enabled, it already guarantees period
        # inlining in `query`, so the period_hint suffix is redundant. We
        # still emit it under the legacy prompt for rollback safety.
        date_keyword = state.get("date_keyword")
        period_hint = ""
        if date_keyword:
            period_label = date_keyword.replace("_", " ").lower()
            period_hint = (
                f"\nThe user's query implies the time period '{period_label}'. "
                "Every step's query MUST include that period in plain English."
            )

        anchor_hint = f"\nPrior context: {base_question[:120]}" if base_question else ""
        user_content = (
            f"User query: {query}{anchor_hint}{period_hint}\n"
            f"Current intent: {intent}"
        )

        active_planner_prompt = PLANNER_SYSTEM_PROMPT

        parsed: Optional[PlanResponse] = None
        last_error: Optional[str] = None

        for attempt in range(2):  # 1 normal + 1 retry-with-feedback
            messages = [
                {"role": "system", "content": active_planner_prompt},
                {"role": "user", "content": user_content},
            ]
            if attempt == 1 and last_error:
                messages.append({
                    "role": "user",
                    "content": (
                        f"Your previous answer was rejected: {last_error}\n"
                        "Re-emit a valid plan. Remember: step.query is plain English "
                        "ONLY (no SQL, no placeholders), every step must include the "
                        "period if the user mentioned one, and parallel comparisons "
                        "use EXACTLY 2 steps (never a 3rd combine step)."
                    ),
                })

            try:
                resp = await asyncio.to_thread(
                    create_structured_chat_completion,
                    groq_client,
                    {
                        "model": model,
                        "messages": messages,
                        "temperature": 0,
                        "max_tokens": 500,
                        "response_format": {"type": "json_object"},
                    },
                    caller="AGENT PLANNER",
                    reasoning_effort="medium",
                )
            except Exception as exc:
                log.warning("[Planner] LLM call failed (attempt %d): %s", attempt + 1, exc)
                break

            raw = resp.choices[0].message.content or ""
            in_tok = getattr(resp.usage, "prompt_tokens", 0)
            out_tok = getattr(resp.usage, "completion_tokens", 0)
            track_token_usage(in_tok, out_tok, caller="agent_planner")
            log.info(
                "[Planner] LLM (attempt %d) → %s | tokens in=%d out=%d",
                attempt + 1, raw[:120], in_tok, out_tok,
            )

            parsed_dict = _parse_planner_json(raw) or {}
            try:
                parsed = PlanResponse.model_validate(parsed_dict)
                break  # success
            except ValidationError as ve:
                last_error = "; ".join(
                    f"{'.'.join(str(x) for x in e['loc'])}: {e['msg']}"
                    for e in ve.errors()
                )[:300]
                log.warning(
                    "[Planner] validation failed (attempt %d): %s",
                    attempt + 1, last_error,
                )
                parsed = None

        if parsed is None:
            log.warning("[Planner] no valid plan after retries — falling back to single step")
            return {
                "plan_steps": _single_step(query, "sql", "Result"),
                "plan_confidence": 0.6,
                "plan_rationale": "planner_validation_failed",
                "execution_shape": "single_sql",
            }

        if (
            intent == "db_query"
            and parsed.steps
            and parsed.steps[0].kind == "clarify"
            and parsed.confidence < config.PLANNER_CONFIDENCE_THRESHOLD
            and _frame_has_actionable_slots(query_frame)
            and not config.FRAME_V2_ENABLED
        ):
            rescued_query = frame_to_query(query_frame) or query
            log.info("[Planner] clarify rescued by query_frame → single sql step")
            return {
                "plan_steps": _single_step(rescued_query, "sql", "Result"),
                "plan_confidence": max(parsed.confidence, config.PLANNER_CONFIDENCE_THRESHOLD),
                "plan_rationale": "frame-rescued clarify",
                "standalone_query": rescued_query,
                "execution_shape": "single_sql",
            }

        steps = [s.model_dump() for s in parsed.steps]
        if intent == "db_query" and any(isinstance(s.get("depends_on"), int) for s in steps):
            log.info("[Planner] dependent DB plan collapsed to one relational SQL")
            steps = _single_step(query, "sql", "Result")
            execution_shape = "single_sql"
        elif intent == "db_query":
            execution_shape = "parallel_sql" if len(steps) > 1 else "single_sql"
        else:
            execution_shape = "mixed_workflow" if len(steps) > 1 else steps[0].get("kind", "general")

        # Backfill labels if the LLM left any blank (validator allowed empty).
        for i, s in enumerate(steps):
            if not (s.get("label") or "").strip():
                s["label"] = f"Q{i + 1}"

        # Structural cap on parallel side_by_side steps (count only — not
        # parsing the query meaning).
        parallel_sbs = sum(
            1 for s in steps if (s.get("merge_strategy") or "") == "side_by_side"
        )
        if parallel_sbs > 2:
            log.warning(
                "[Planner] %d parallel side_by_side steps — capping at 2",
                parallel_sbs,
            )
            kept: List[Dict] = []
            sbs_count = 0
            for s in steps:
                if (s.get("merge_strategy") or "") == "side_by_side":
                    if sbs_count < 2:
                        kept.append(s)
                        sbs_count += 1
                else:
                    kept.append(s)
            steps = kept

        # Absolute ceiling
        if len(steps) > config.MAX_PLAN_STEPS:
            log.warning(
                "[Planner] %d steps > MAX_PLAN_STEPS=%d → forcing clarify",
                len(steps), config.MAX_PLAN_STEPS,
            )
            steps = [{
                "kind": "clarify", "query": query, "label": "Clarify",
                "depends_on": None, "merge_strategy": None,
            }]
            parsed = PlanResponse(
                steps=[PlanStep(**steps[0])],
                confidence=0.3,
                rationale="over_cap_forced_clarify",
            )

        log.info(
            "[Planner] steps=%d labels=%s confidence=%.2f rationale=%s",
            len(steps),
            [s.get("label") for s in steps],
            parsed.confidence,
            (parsed.rationale or "")[:80],
        )

        result: dict = {
            "plan_steps": steps,
            "plan_confidence": parsed.confidence,
            "plan_rationale": parsed.rationale,
            "execution_shape": execution_shape,
        }
        if steps and steps[0].get("kind") == "sql":
            enriched = (steps[0].get("query") or "").strip()
            if enriched and enriched != query:
                result["standalone_query"] = enriched
                log.info("[Planner] enriched standalone_query → %r", enriched[:120])
        return result

    return planner_node
