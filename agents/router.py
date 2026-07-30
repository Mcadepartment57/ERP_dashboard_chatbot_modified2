"""
Router Agent node — two-stage decoupled router with typed actions.

Architecture (replaces the legacy single-call router):

  quick_classify          regex shortcuts (greetings, schema queries, non-erp)
        â”‚
        â–¼
  Stage 0 — INTENT        one LLM call: db_query | pdf_query | â€¦ (no follow-up logic)
        â”‚
        â–¼
  Stage A — CONTINUATION  one LLM call (self-consistency vote): CONTINUATION | NEW_TOPIC | RESET
        â”‚  + semantic topic-shift override (pipeline/semantic_guard.py)
        â–¼
  Stage B — ACTIONS       one LLM call (only on CONTINUATION): typed action list
        â”‚  validated against state.last_resolved_entities + period_label parser
        â–¼
  build_standalone        mechanical assembly from validated actions — no free-form rewrite
        â”‚
        â–¼
  Information-preservation invariant (semantic_guard.information_preserved)
        â”‚
        â–¼
  return router decision

Why this design:
  â€¢ The LLM cannot rewrite the query text. It can only emit typed actions
    (INHERIT_ENTITY / INHERIT_PERIOD / INJECT_PRIOR_SUBJECT). build_standalone
    consumes them mechanically, so polarity / qualifiers / scope in the raw
    query are physically impossible to lose.
  â€¢ Stage A is so narrow (one token output) that self-consistency voting is
    cheap and meaningful — two samples agreeing makes inheritance deterministic
    even on a free-tier LLM.
  â€¢ The two semantic guards (topic-shift, information-preservation) generalise
    to any phrasing without keyword poles.
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import TYPE_CHECKING, Optional

import config
from utils.logger import log
from utils.prompt_contracts import (
    create_structured_chat_completion,
    extract_json_object,
)
from utils.token_tracker import track_token_usage
from pipeline.intent_classifier import (
    quick_classify,
    RESET_CONTEXT_PAT,
    followup_micro_classify,
    _is_bare_followup,
)
from pipeline.context_resolver import period_label_from_keyword
from pipeline.query_frame import (
    normalize_frame_router,
    normalize_frame_delta,
    frame_to_query,
    reduce_frame_v2,
    resolve_frame_delta_locally,
    seed_query_frame_from_query,
)
from pipeline import semantic_guard
from agents.prompts import (
    ROUTER_INTENT_PROMPT,
    ROUTER_INTENT_AND_PLAN_PROMPT,
    ROUTER_CONTINUATION_AND_ACTIONS_PROMPT,
    ROUTER_ACTIONS_PROMPT,
)


# Keep in sync with agents.planner._COMPOUND_MARKERS — these are the only
# patterns that would have caused the legacy planner LLM to fire. We use the
# same trigger to decide when to swap Stage 0 for the merged intent+plan call.
_ROUTER_PLANNER_COMPOUND_MARKERS = (
    " and ",
    " vs",
    " versus ",
    " against ",
    "compare ",
    " both ",
)


def _looks_compound(query: str) -> bool:
    q = (query or "").lower()
    return any(m in q for m in _ROUTER_PLANNER_COMPOUND_MARKERS)


_HELP_SIGNALS = (
    "how to", "how do", "how can", "steps", "step by step", "guide",
    "procedure", "explain", "what is", "what are", "screen", "form",
    "field", "fields", "setup", "configure", "configuration", "menu",
    "button", "tab", "help", "what can i do",
)


_DB_CONTACT_WORDS = (
    "email", "e-mail", "mail", "mobile", "phone", "telephone", "contact",
    "fax", "address", "gst", "trn",
)
_DB_CONTACT_ENTITY_WORDS = (
    "customer", "client", "party", "product", "item", "salesman",
    "salesperson", "branch", "location",
)
_DB_CONTACT_HELP_WORDS = (
    "how to", "how do", "how can", "steps", "step by step", "procedure",
    "guide", "setup", "configure", "configuration", "screen", "form",
    "field", "fields", "menu", "button", "tab",
)


def _is_db_contact_lookup(query: str) -> bool:
    """Route entity contact/detail lookups to DB before embedding can choose PDF."""
    q = (query or "").lower()
    if not q:
        return False
    if any(sig in q for sig in _DB_CONTACT_HELP_WORDS):
        return False
    if not any(word in q for word in _DB_CONTACT_WORDS):
        return False
    if not any(word in q for word in _DB_CONTACT_ENTITY_WORDS):
        return False
    return bool(re.search(
        r"\b(?:named?|called|for|of|by|from)\b|\b(?:give|show|get|find|fetch|display|tell)\b",
        q,
    ))


def _deterministic_stage0_fallback(query: str) -> dict:
    """Small intent fallback for Stage 0 when the LLM call fails."""
    q = (query or "").lower()
    from pipeline.intent_classifier import _deterministic_intent_fallback

    if any(sig in q for sig in _HELP_SIGNALS):
        return {
            "intent": "pdf_query",
            "immediate_response": None,
            "is_multi_step": False,
            "rationale": "stage0_help_fallback",
            "plan_steps": None,
        }

    intent_fallback = _deterministic_intent_fallback(query)
    if intent_fallback == "NOT_ERP":
        return {
            "intent": "non_erp",
            "immediate_response": _NON_ERP_REPLY,
            "is_multi_step": False,
            "rationale": "stage0_non_erp_fallback",
            "plan_steps": None,
        }

    return {
        "intent": "db_query",
        "immediate_response": None,
        "is_multi_step": False,
        "rationale": "stage0_db_fallback",
        "plan_steps": None,
    }
from agents.state import AgentState
from agents.timeout_utils import with_node_timeout

if TYPE_CHECKING:
    from agents.dependencies import AgentDependencies


_NON_ERP_REPLY = (
    "I'm the MyzzBooks ERP assistant. I help with sales data, invoices, customers, "
    "products, and system usage. Please ask something related to MyzzBooks."
)

# Maps the short keys the Stage-0 LLM emits to full reply text.
_LLM_IMMEDIATE_RESPONSES = {
    "GREETING": "Hi! How can I help you with ERP data today?",
    "FAREWELL": "Goodbye! Have a great day.",
    "THANKS": "You are welcome! Let me know if you need anything else.",
    "NON_ERP": _NON_ERP_REPLY,
}

_VALID_INTENTS = frozenset({
    "db_query", "pdf_query", "greeting", "farewell", "thanks", "chitchat",
    "non_erp", "vague", "meta_followup", "schema_query",
})

_VALID_ENTITY_COLS = frozenset({"customer", "product", "salesman", "location"})

_CONTINUATION_VALUES = frozenset({"CONTINUATION", "NEW_TOPIC", "RESET"})


# ---------------------------------------------------------------------------
# Subject assembly helpers  (used by build_standalone)
# ---------------------------------------------------------------------------
# DESIGN PRINCIPLE: The LLM emits typed actions (Stage B). These helpers do
# the mechanical text assembly the actions describe — no regex decides intent.

# Used ONLY for date extraction (structural pattern — appropriate for regex).
_DATE_EXTRACT_PAT = re.compile(
    r"(?:(?:for|in)\s+)?"
    r"(?:"
    r"today|yesterday|"
    r"this\s+week|last\s+week|next\s+week|"
    r"this\s+month|last\s+month|next\s+month|"
    r"this\s+year|last\s+year|next\s+year|"
    r"this\s+(?:fiscal\s+year|quarter)|last\s+(?:fiscal\s+year|quarter)|"
    r"last\s+\d+\s+(?:days?|weeks?|months?|years?)|"
    r"q[1-4](?:\s+\d{4})?|"
    r"(?:january|february|march|april|may|june|july|august|"
    r"september|october|november|december)(?:\s+\d{4})?)",
    re.I,
)

# Strips trailing date/period from a question to isolate the subject.
_TRAILING_DATE_PAT = re.compile(
    r"\s+(?:(?:for|in)\s+)?"
    r"(?:today|yesterday|"
    r"this\s+week|last\s+week|next\s+week|"
    r"this\s+month|last\s+month|next\s+month|"
    r"this\s+year|last\s+year|next\s+year|"
    r"this\s+(?:fiscal\s+year|quarter)|last\s+(?:fiscal\s+year|quarter)|"
    r"last\s+\d+\s+(?:days?|weeks?|months?|years?)|"
    r"q[1-4](?:\s+\d{4})?|"
    r"(?:january|february|march|april|may|june|july|august|"
    r"september|october|november|december)(?:\s+\d{4})?)\s*$",
    re.I,
)

# Strips common filler prefixes from base_question to surface the core subject.
_QUESTION_FILLER_PAT = re.compile(
    r"^(?:give(?:\s+me)?|show(?:\s+me)?|get(?:\s+me)?|"
    r"list(?:\s+(?:me|all))?|fetch|display|find|"
    r"tell\s+me(?:\s+about)?|"
    r"can\s+you(?:\s+(?:show|give|get)(?:\s+me)?)?|"
    r"please(?:\s+(?:show|give|get)(?:\s+me)?)?|"
    r"i\s+want(?:\s+to\s+see)?|"
    r"what\s+(?:are|is|were|was))\s+",
    re.I,
)


def _extract_prior_subject(base_question: str) -> str:
    """Strip filler prefixes and trailing date phrases to isolate the core subject."""
    subj = _QUESTION_FILLER_PAT.sub("", base_question).strip()
    subj = _TRAILING_DATE_PAT.sub("", subj).rstrip(" .?!;:")
    return subj


# Closed-class English function words used to find the boundary between the
# noun-phrase core of a question and its qualifiers / modifiers. These are
# universal English grammar markers, not domain keywords — they describe
# sentence STRUCTURE, not business meaning.
_NP_BOUNDARY_PREPOSITIONS = frozenset({
    "before", "after", "with", "without", "including", "excluding",
    "of", "for", "in", "on", "at", "from", "by", "to", "as",
    "and", "or", "but", "not",
    "above", "below", "over", "under", "between", "during",
    "ex", "incl", "excl",
})

# Articles / leading discourse markers that are always droppable at the start
# of a noun phrase.
_LEADING_FUNCTION_WORDS = frozenset({
    "the", "a", "an",
    "now", "also", "still", "actually", "so", "then", "ok", "okay",
    "i", "me", "my", "we", "our", "you", "your",
    "is", "are", "be", "was", "were", "do", "does", "did",
    "please", "show", "give", "list", "fetch", "display", "want",
    "tell", "can", "could", "would", "will", "what",
})

_TOKEN_PAT = re.compile(r"[a-zA-Z]+|\d+")


def _extract_core_noun_phrase(base_question: str) -> str:
    """Extract the noun-phrase head of a question, stopping at the first English
    preposition / conjunction. Used by build_standalone when the user's raw
    query carries a NEW qualifier that must override the prior question's
    qualifier.

    Examples:
      "what is the revenue before gst"          → "revenue"
      "give me quotations converted to orders"  → "quotations converted"
      "show top 5 customers for last month"     → "top 5 customers"
      "total sales this year"                   → "total sales this year"  (no prep)
    """
    text = _QUESTION_FILLER_PAT.sub("", (base_question or "").strip()).strip()
    text = _TRAILING_DATE_PAT.sub("", text).strip()
    out: list[str] = []
    for tok in _TOKEN_PAT.findall(text):
        wl = tok.lower()
        if wl in _LEADING_FUNCTION_WORDS and not out:
            continue  # skip articles / fillers at the start
        if wl in _NP_BOUNDARY_PREPOSITIONS and out:
            break  # hit a preposition after some content — qualifier starts here
        out.append(tok)
    return " ".join(out) if out else text


def _has_substantive_content(raw_query: str) -> bool:
    """True iff the raw query carries content beyond dates and function words.

    A query like 'i want for last month' has no substantive content (only a
    date swap), so it is safe to discard the user's text and use the prior
    subject. A query like 'after gst' or 'without discount' DOES carry
    substantive content (a qualifier) and must be preserved.

    This is the structural check that prevents INJECT_PRIOR_SUBJECT from
    silently dropping a user-provided qualifier — the failure mode that
    caused 'after gst' to be rewritten to 'revenue before gst' on a polarity
    flip follow-up.
    """
    if not raw_query:
        return False
    no_date = _DATE_EXTRACT_PAT.sub(" ", raw_query)
    for tok in _TOKEN_PAT.findall(no_date):
        if tok.lower() not in _LEADING_FUNCTION_WORDS:
            return True
    return False


# Broader strip-set for the business-subject check.
# Extends _LEADING_FUNCTION_WORDS with prepositions ("for", "of", "in" â€¦)
# that appear in pure date-swap phrases ("for last month", "same for yesterday")
# but carry NO subject meaning of their own.
# DESIGN NOTE: "after", "before", "with", "without" are deliberately ABSENT —
# they are polarity carriers (as in "revenue after gst" vs "revenue before gst")
# and should NOT be stripped when testing for a business subject.
_BUSINESS_SUBJECT_SKIP_WORDS: frozenset = _LEADING_FUNCTION_WORDS | frozenset({
    # Prepositions common in date-swap phrases
    "for", "of", "in", "on", "at", "from", "by", "to",
    # Anaphoric / context-reference words
    "same", "similar",
    # Broad determiners / quantifiers
    "all", "both", "every", "each", "any",
    # Demonstratives
    "this", "that", "these", "those",
    # Filler adverbs not already in _LEADING_FUNCTION_WORDS
    "just", "only", "yet", "too", "even",
    # Conjunctions
    "and", "or", "but",
    # Auxiliaries not already covered
    "get", "have", "has", "had", "been",
})


def _has_business_subject(raw_query: str) -> bool:
    """True iff the raw query contains a genuine business noun beyond dates,
    prepositions, and common filler words.

    Stricter than _has_substantive_content: it also strips prepositions so
    that pure date-swap phrases like 'for last month' or 'same for yesterday'
    return False — those have no business subject of their own.

    Used by the structural NEW_TOPIC shortcut in router_node to decide
    (in zero LLM tokens) when a query is self-contained:
      True  examples: 'pending bills of january', 'total sales this month',
                      'outstanding invoices for Q1 2026'
      False examples: 'for last month', 'i want for this week',
                      'same for yesterday', 'after gst' (no date either)
    """
    if not raw_query:
        return False
    no_date = _DATE_EXTRACT_PAT.sub(" ", raw_query)
    for tok in _TOKEN_PAT.findall(no_date):
        if tok.lower() not in _BUSINESS_SUBJECT_SKIP_WORDS:
            return True
    return False


def _is_modifier_only_followup(raw_query: str, raw_date_keyword: "str | None" = None) -> bool:
    """True for context-dependent turns like "in March" or "before GST"."""
    if not raw_query:
        return False
    if _has_business_subject(raw_query):
        return False
    if raw_date_keyword:
        return True
    return _has_substantive_content(raw_query)


def _is_structural_new_topic(raw_query: str, state: AgentState) -> bool:
    """True when the current turn is independently executable."""
    return bool(
        _has_business_subject(raw_query)
        and state.get("resolver_raw_date_keyword")
        and not state.get("resolver_has_pronoun")
        and not state.get("resolver_has_result_deictic")
    )


def build_standalone(
    raw_query: str,
    inherited_entities: dict,
    inherited_period_keyword: "str | None",
    raw_has_date_kw: "str | None",
    base_question: "str | None" = None,
    inject_prior_subject: bool = False,
    inject_prior_rewrite: "str | None" = None,
) -> str:
    """Assemble a self-contained standalone_query deterministically.

    Rules (in priority order):
      1. INJECT_PRIOR_SUBJECT action: current query has no subject of its own
         (just a date/filter swap). Rebuild as "{prior_subject} {current_date}".
      2. Append "for <period_label>" iff an INHERIT_PERIOD action ran AND the
         raw query has no date keyword of its own.
      3. Append "for <col> <name>" for each INHERIT_ENTITY action where the
         entity name is not already mentioned in the raw query.
    """
    base = (raw_query or "").rstrip(" .?!;:")
    if not base:
        return raw_query or ""

    if inject_prior_subject and base_question and not inherited_entities:
        if inject_prior_rewrite:
            # Primary path: the Stage-B LLM provided the semantically-correct
            # merged standalone. Use it directly and fall through so INHERIT_PERIOD
            # and INHERIT_ENTITY can still append their phrases if emitted.
            log.info(
                "[Router] INJECT_PRIOR_SUBJECT LLM-rewrite → %r  (was: %r)",
                inject_prior_rewrite[:120], base[:60],
            )
            base = inject_prior_rewrite
        elif _has_substantive_content(raw_query):
            # Fallback A: LLM omitted 'rewritten' but raw query has a qualifier
            # modifier. Structurally merge the prior noun-phrase head with the
            # raw modifier (e.g. "after gst" → "revenue after gst").
            core = _extract_core_noun_phrase(base_question)
            if core and core.lower() not in base.lower():
                base = f"{core} {base}"
                log.info(
                    "[Router] INJECT_PRIOR_SUBJECT merge (fallback) → %r  (was: %r)",
                    base[:120], raw_query[:60],
                )
        else:
            # Fallback B: pure date-only swap — original behaviour.
            subject = _extract_prior_subject(base_question)
            if subject:
                date_match = _DATE_EXTRACT_PAT.search(base)
                if date_match:
                    date_raw = date_match.group(0).strip()
                    date_phrase = date_raw if re.match(r"^(?:for|in)\s+", date_raw, re.I) else f"for {date_raw}"
                    rebuilt = f"{subject} {date_phrase}"
                else:
                    rebuilt = subject
                log.info(
                    "[Router] INJECT_PRIOR_SUBJECT → rebuilt: %r  (was: %r)",
                    rebuilt[:120], base[:60],
                )
                return rebuilt

    parts = [base]
    appended_text = base.lower()

    if inherited_period_keyword and not raw_has_date_kw:
        label = period_label_from_keyword(inherited_period_keyword)
        if label and label.lower() not in appended_text:
            phrase = f"for {label}"
            parts.append(phrase)
            appended_text += " " + phrase.lower()

    for col, name in (inherited_entities or {}).items():
        if not (isinstance(col, str) and isinstance(name, str) and name.strip()):
            continue
        name_clean = name.strip()
        if name_clean.lower() in appended_text:
            continue
        phrase = f"for {col.strip()} {name_clean}"
        parts.append(phrase)
        appended_text += " " + phrase.lower()

    return " ".join(parts)


# ---------------------------------------------------------------------------
# Shared parse / state helpers
# ---------------------------------------------------------------------------

def _parse_json(raw: str) -> dict:
    """Extract JSON from LLM response, tolerating markdown fences."""
    return extract_json_object(raw)


async def _create_json_completion(groq_client, **kwargs):
    """Use provider JSON mode when available, with a validated-text fallback."""
    call_kwargs = dict(kwargs)
    call_kwargs["response_format"] = {"type": "json_object"}
    return await asyncio.to_thread(
        create_structured_chat_completion,
        groq_client,
        call_kwargs,
        caller="AGENT ROUTER",
    )


def _build_prior_turn_block(
    state: AgentState,
    base_question: "str | None",
    current_query: str = "",
) -> str:
    """Format the structured PRIOR_TURN block fed to Stage A and Stage B.

    current_query is used to compute current_has_own_subject — a flag that
    lets the LLM apply the self-containment rule mechanically without having
    to infer subject presence from free text.
    """
    prior_top_entity = state.get("resolver_prior_top_entity") or state.get("last_result_top_entity")
    prior_date_kw = state.get("resolver_prior_date_keyword") or state.get("last_date_keyword")
    prior_rows = state.get("resolver_prior_rows_compact") or state.get("last_result_rows_compact") or []
    prior_shape = state.get("last_result_shape") or {}

    if prior_top_entity:
        src = prior_top_entity.get("source", "result_incidental")
        top_entity_str = (
            f"{prior_top_entity.get('type', 'item')}:"
            f"{prior_top_entity.get('name', '')} [src={src}]"
        )
    else:
        top_entity_str = "none"

    prior_rows_preview = ""
    if prior_rows and state.get("resolver_has_result_deictic"):
        serialized: list[str] = []
        for r in prior_rows[:3]:
            if isinstance(r, dict):
                serialized.append(", ".join(f"{k}={v}" for k, v in list(r.items())[:4]))
        if serialized:
            prior_rows_preview = "  prior_rows (sample):\n    - " + "\n    - ".join(serialized)

    prior_shape_preview = ""
    if isinstance(prior_shape, dict) and prior_shape:
        shape_bits = []
        for key in ("row_count", "column_count", "has_dates", "has_amounts"):
            val = prior_shape.get(key)
            if val not in (None, "", [], {}):
                shape_bits.append(f"{key}={val}")
        group_keys = prior_shape.get("group_keys") or []
        if group_keys:
            shape_bits.append("group_keys=" + ", ".join(str(k) for k in group_keys[:5]))
        if shape_bits:
            prior_shape_preview = "  result_shape:\n    - " + "\n    - ".join(shape_bits)

    recent_turns = state.get("recent_turns") or []
    recent_turns_preview = ""
    if recent_turns:
        recent_lines: list[str] = []
        for turn in recent_turns[-4:]:
            if not isinstance(turn, dict):
                continue
            role = "User" if (turn.get("role") or "").lower() == "user" else "Assistant"
            content = (turn.get("content") or "").strip()
            if content:
                recent_lines.append(f"    - {role}: {content[:220]}")
        if recent_lines:
            recent_turns_preview = "  recent_turns:\n" + "\n".join(recent_lines)

    # current_has_own_subject: True when the raw query contains a genuine
    # business noun (not just dates, prepositions, or filler words). Computed
    # deterministically so the LLM doesn't have to guess.
    has_own_subject = _has_business_subject(current_query) if current_query else False

    return (
        "PRIOR_TURN:\n"
        f"  question: {base_question or 'none'}\n"
        f"  top_entity: {top_entity_str}\n"
        f"  date_keyword: {prior_date_kw or 'none'}\n"
        f"  result_deictic_in_current: {bool(state.get('resolver_has_result_deictic'))}\n"
        f"  explicit_reset_in_current: {bool(state.get('clear_context'))}\n"
        f"  pronoun_in_current: {bool(state.get('resolver_has_pronoun'))}\n"
        f"  current_has_own_date: {bool(state.get('resolver_raw_date_keyword'))}\n"
        f"  current_has_own_subject: {has_own_subject}\n"
        + (prior_rows_preview + "\n" if prior_rows_preview else "")
        + (prior_shape_preview + "\n" if prior_shape_preview else "")
        + (recent_turns_preview + "\n" if recent_turns_preview else "")
    )


def _allowed_entity_names(state: AgentState) -> set:
    """Names the LLM is permitted to inherit. Anything else is rejected."""
    names: set = set()
    for v in (state.get("last_resolved_entities") or {}).values():
        if isinstance(v, str) and v.strip():
            names.add(v.strip().lower())
    top = state.get("resolver_prior_top_entity") or state.get("last_result_top_entity")
    if isinstance(top, dict):
        n = top.get("name")
        if isinstance(n, str) and n.strip():
            names.add(n.strip().lower())
    return names


def _bind_prior_top_entity_to_frame(frame_state: dict, state: AgentState) -> dict:
    """Ground deictic frame follow-ups ("that customer") in the prior top entity."""
    if not frame_state or not isinstance(frame_state.get("frame"), dict):
        return frame_state
    raw_q = (state.get("preprocessed_query") or state.get("user_query") or "").lower()
    has_entity_deictic = bool(
        state.get("resolver_has_result_deictic")
        or re.search(r"\b(?:that|this|those|these)\s+(?:customer|client|product|item|salesman|salesperson|location)\b", raw_q)
        or re.search(r"\b(?:his|her|their|its)\b", raw_q)
    )
    if not has_entity_deictic:
        return frame_state
    top = state.get("resolver_prior_top_entity") or state.get("last_result_top_entity") or {}
    name = (top.get("name") or "").strip() if isinstance(top, dict) else ""
    typ = (top.get("type") or "").strip().lower().rstrip("s") if isinstance(top, dict) else ""
    if not name or typ not in _VALID_ENTITY_COLS:
        return frame_state

    frame = dict(frame_state.get("frame") or {})
    entities = dict(frame.get("entities") or {})
    if not entities.get(typ):
        entities[typ] = name
        frame["entities"] = entities

    standalone = (frame_state.get("standalone_query") or "").strip()
    if standalone:
        repl = f"{typ} {name}"
        standalone = re.sub(rf"\bthat\s+{re.escape(typ)}\b", repl, standalone, flags=re.I)
        standalone = re.sub(r"\bthat\b", name, standalone, count=1, flags=re.I)
        if name.lower() not in standalone.lower():
            standalone = f"{standalone.rstrip(' .?!;:')} for {typ} {name}"
    else:
        standalone = frame_to_query(frame)

    period_label = period_label_from_keyword(frame.get("period_keyword"))
    if period_label and period_label.lower() not in standalone.lower():
        standalone = f"{standalone.rstrip(' .?!;:')} for {period_label}"

    updated = dict(frame_state)
    updated["frame"] = frame
    updated["standalone_query"] = standalone
    updated["rationale"] = (updated.get("rationale") or "")[:160] + " | bound prior top entity"
    log.info("[Router/Frame] bound prior top entity: %s=%s", typ, name)
    return updated


# ---------------------------------------------------------------------------
# Stage 0 — INTENT classification
# ---------------------------------------------------------------------------

async def _stage_intent(groq_client, model: str, query: str) -> dict:
    """Return {intent, immediate_response, is_multi_step, rationale, plan_steps?}.

    On any failure → safe default of db_query / null immediate / not multi-step.

    When config.MERGE_ROUTER_PLANNER is enabled AND the query has compound
    markers (the same triggers that would have caused the legacy planner LLM
    to fire), the merged ROUTER_INTENT_AND_PLAN_PROMPT is used. The response
    then carries an optional plan_steps array that the planner node picks up
    via state, eliminating one LLM round-trip on every compound query.
    """
    use_merged = (
        getattr(config, "MERGE_ROUTER_PLANNER", False)
        and _looks_compound(query)
    )
    system_prompt = ROUTER_INTENT_AND_PLAN_PROMPT if use_merged else ROUTER_INTENT_PROMPT
    caller = "agent_router_intent_and_plan" if use_merged else "agent_router_intent"
    max_toks = 400 if use_merged else 120

    user = f"USER_QUERY:\n  {query}"
    try:
        resp = await _create_json_completion(
            groq_client,
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user},
            ],
            temperature=0,
            max_tokens=max_toks,
        )
        raw = resp.choices[0].message.content or ""
        track_token_usage(
            getattr(resp.usage, "prompt_tokens", 0),
            getattr(resp.usage, "completion_tokens", 0),
            caller=caller,
        )
        log.info("[Router/%s] %s", "Stage0+Plan" if use_merged else "Stage0", raw[:160])
    except Exception as exc:
        fallback = _deterministic_stage0_fallback(query)
        log.warning(
            "[Router/Stage0] LLM failed: %s — deterministic fallback=%s",
            exc,
            fallback.get("intent"),
        )
        return fallback

    parsed = _parse_json(raw)
    intent = parsed.get("intent")
    if intent not in _VALID_INTENTS:
        intent = "db_query"
    imm = parsed.get("immediate_response")
    if isinstance(imm, str) and imm.lower() in ("null", "none", ""):
        imm = None

    plan_steps = parsed.get("plan_steps") if use_merged else None
    if plan_steps is not None and not isinstance(plan_steps, list):
        plan_steps = None
    # plan_steps must only apply to db_query — defence against the model
    # emitting steps under a wrong intent.
    if intent != "db_query":
        plan_steps = None

    is_multi_step = bool(parsed.get("is_multi_step", False))
    # If the merged call gave us >1 plan steps, force is_multi_step=True so
    # downstream batching kicks in regardless of what the LLM put in the flag.
    if plan_steps and len(plan_steps) > 1:
        is_multi_step = True

    return {
        "intent": intent,
        "immediate_response": imm,
        "is_multi_step": is_multi_step,
        "rationale": (parsed.get("rationale") or "")[:200],
        "plan_steps": plan_steps,
    }


# ---------------------------------------------------------------------------
# Stage A+B — CONTINUATION classification + ACTIONS in one combined call
# ---------------------------------------------------------------------------

async def _stage_ab_combined(
    groq_client, model: str, query: str, prior_block: str
) -> dict:
    """Single call replacing Stage A (two self-consistency votes) + Stage B.

    Returns {"result": "CONTINUATION|NEW_TOPIC|RESET", "actions": [...], "entities": [...]}
    Saves ~1173 input tokens vs the three-call path (432+432+909 → ~600).

    Merge C: the same call also extracts proper-noun entities from CURRENT_QUERY
    so the downstream schema_entity_node can skip its own LLM gate.
    """
    user = f"{prior_block}CURRENT_QUERY:\n  {query}"
    try:
        resp = await _create_json_completion(
            groq_client,
            model=model,
            messages=[
                {"role": "system", "content": ROUTER_CONTINUATION_AND_ACTIONS_PROMPT},
                {"role": "user", "content": user},
            ],
            temperature=0,
            max_tokens=220,
        )
        raw = resp.choices[0].message.content or ""
        track_token_usage(
            getattr(resp.usage, "prompt_tokens", 0),
            getattr(resp.usage, "completion_tokens", 0),
            caller="agent_router_continuation_and_actions",
        )
        log.info("[Router/StageAB] %s", raw[:160])
    except Exception as exc:
        structural_followup = _is_bare_followup(query)
        result = "CONTINUATION" if structural_followup else "NEW_TOPIC"
        log.warning(
            "[Router/StageAB] LLM failed: %s — structural fallback=%s",
            exc,
            result,
        )
        return {"result": result, "actions": [], "entities": None}

    parsed = _parse_json(raw)
    result = (parsed.get("result") or "").strip().upper()
    if result not in _CONTINUATION_VALUES:
        result = "NEW_TOPIC"
    actions = parsed.get("actions")
    entities_raw = parsed.get("entities")
    entities: Optional[list] = None
    if isinstance(entities_raw, list):
        entities = [str(e).strip() for e in entities_raw if isinstance(e, (str, int, float)) and str(e).strip()]
    return {
        "result": result,
        "actions": actions if isinstance(actions, list) else [],
        "entities": entities,
    }


# ---------------------------------------------------------------------------
# Stage B — ACTIONS classification
# ---------------------------------------------------------------------------

async def _stage_b_actions(
    groq_client, model: str, query: str, prior_block: str
) -> dict:
    """Return {actions, entities} from the Stage B LLM. Validation happens later.

    Merge C: this call now also returns proper-noun entities so the
    downstream schema_entity_node can skip its own LLM gate.
    """
    user = f"{prior_block}CURRENT_QUERY:\n  {query}"
    try:
        resp = await _create_json_completion(
            groq_client,
            model=model,
            messages=[
                {"role": "system", "content": ROUTER_ACTIONS_PROMPT},
                {"role": "user", "content": user},
            ],
            temperature=0,
            max_tokens=220,
        )
        raw = resp.choices[0].message.content or ""
        track_token_usage(
            getattr(resp.usage, "prompt_tokens", 0),
            getattr(resp.usage, "completion_tokens", 0),
            caller="agent_router_actions",
        )
        log.info("[Router/StageB] %s", raw[:160])
    except Exception as exc:
        log.warning("[Router/StageB] LLM failed: %s — empty action list", exc)
        return {"actions": [], "entities": None}
    parsed = _parse_json(raw)
    actions = parsed.get("actions")
    entities_raw = parsed.get("entities")
    entities: Optional[list] = None
    if isinstance(entities_raw, list):
        entities = [str(e).strip() for e in entities_raw if isinstance(e, (str, int, float)) and str(e).strip()]
    return {
        "actions": actions if isinstance(actions, list) else [],
        "entities": entities,
    }


def _apply_actions(actions: list, state: AgentState) -> tuple[dict, "str | None", bool, "str | None"]:
    """Validate and decompose the action list into the legacy fields used by
    build_standalone.

    Returns:
        inherited_entities, inherited_period_keyword, inject_prior_subject, inject_prior_rewrite
    """
    inherited_entities: dict = {}
    inherited_period_keyword: Optional[str] = None
    inject_prior_subject = False
    inject_prior_rewrite: Optional[str] = None

    allowed_names = _allowed_entity_names(state)

    for a in actions or []:
        if not isinstance(a, dict):
            continue
        op = (a.get("op") or "").upper()
        if op == "INHERIT_ENTITY":
            col = (a.get("col") or "").strip().lower()
            name = a.get("name")
            if col not in _VALID_ENTITY_COLS:
                log.info("[Router/Apply] reject INHERIT_ENTITY col=%r (not in %s)", col, _VALID_ENTITY_COLS)
                continue
            if not isinstance(name, str) or not name.strip():
                continue
            name_clean = name.strip()
            if name_clean.lower() not in allowed_names:
                log.info(
                    "[Router/Apply] reject INHERIT_ENTITY name=%r — not in allowed set %s",
                    name_clean, sorted(allowed_names),
                )
                continue
            inherited_entities[col] = name_clean
        elif op == "INHERIT_PERIOD":
            kw = a.get("keyword")
            if isinstance(kw, str) and kw.strip():
                label = period_label_from_keyword(kw.strip())
                if label:
                    inherited_period_keyword = kw.strip()
                else:
                    log.info("[Router/Apply] reject INHERIT_PERIOD keyword=%r (unparseable)", kw)
        elif op == "INJECT_PRIOR_SUBJECT":
            inject_prior_subject = True
            rewritten = (a.get("rewritten") or "").strip()
            if rewritten:
                inject_prior_rewrite = rewritten
                log.info("[Router/Apply] INJECT_PRIOR_SUBJECT rewritten=%r", rewritten[:100])
        else:
            log.info("[Router/Apply] unknown op=%r — ignored", op)

    return inherited_entities, inherited_period_keyword, inject_prior_subject, inject_prior_rewrite


# ---------------------------------------------------------------------------
# Router node entry point
# ---------------------------------------------------------------------------

def make_router_node(deps: "AgentDependencies"):
    """Return a LangGraph node function for the Router agent."""

    groq_client = deps.groq_client
    model_main = deps.llm_model_main

    @with_node_timeout("router")
    async def router_node(state: AgentState) -> dict:
        if state.get("restart_with_query"):
            log.info("[Router] Restart signal — processing new query: '%s'", state["restart_with_query"][:80])
        query = state["preprocessed_query"]
        base_question = state.get("base_question")
        has_context = state.get("has_session_context", False)
        source_route_override = state.get("source_route_override")
        if source_route_override not in {"db_query", "pdf_query"}:
            source_route_override = None

        # ── Regex short-circuit (zero tokens) ──────────────────────────────
        quick = quick_classify(query, has_session_context=has_context)
        _force_db_modifier_followup = False
        if quick is not None:
            intent_val = quick.intent.value
            log.info("[Router] quick_classify → %s (rule=%s)", intent_val, quick.matched_rule)

            intent_map = {
                "GREETING":   ("greeting",   "Hi! How can I help you with ERP data today?"),
                "FAREWELL":   ("farewell",   "Goodbye! Have a great day."),
                "THANKS":     ("thanks",     "You're welcome! Let me know if you need anything else."),
                "SMALL_TALK": ("chitchat",   _NON_ERP_REPLY),
                "NON_ERP":    ("non_erp",    _NON_ERP_REPLY),
            }

            if intent_val in intent_map:
                mapped_intent, reply = intent_map[intent_val]
                if intent_val == "NON_ERP" and quick.matched_rule == "supplier_unsupported":
                    reply = "Currently I only support sales-related queries. Supplier/vendor details are not available."
                return {
                    "intent": mapped_intent,
                    "is_followup": False,
                    "followup_kind": "new",
                    "standalone_query": query,
                    "immediate_response": reply,
                    "matched_rule": quick.matched_rule,
                    "final_intent": intent_val,
                    "restart_with_query": None,
                    "was_rewritten": False,
                }

            if intent_val == "SCHEMA_QUERY" and source_route_override != "pdf_query":
                return {
                    "intent": "schema_query",
                    "is_followup": False,
                    "followup_kind": "new",
                    "standalone_query": query,
                    "immediate_response": None,
                    "matched_rule": quick.matched_rule,
                    "final_intent": "SCHEMA_QUERY",
                    "restart_with_query": None,
                    "was_rewritten": False,
                }
            if intent_val == "SCHEMA_QUERY":
                log.info(
                    "[Router] schema fast-path deferred to authoritative "
                    "documentation route"
                )

            if intent_val == "FOLLOWUP":
                _force_db_modifier_followup = (
                    base_question is not None
                    and _is_modifier_only_followup(
                        query,
                        state.get("resolver_raw_date_keyword"),
                    )
                )
                log.info("[Router] quick_classify → FOLLOWUP (rule=%s) — falling through", quick.matched_rule)

        # ── Stage 0: INTENT classification ────────────────────────────────
        # Embedding pre-classifier: zero API tokens, <5 ms local inference.
        # Skips the LLM call entirely when cosine similarity to the winning
        # class centroid >= ROUTER_CONFIDENCE_SKIP (default 0.90).
        # Falls through to LLM when disabled, model unavailable, or confidence
        # is below the threshold.
        frame_override: Optional[dict] = None
        frame_state: dict = {}
        _embed_skipped_llm = False
        prior_frame_for_merged = state.get("prior_query_frame") or {}
        if source_route_override:
            intent = source_route_override
            is_multi_step = False
            immediate = None
            rationale = (
                f"upstream source route: {state.get('source_route_authority') or 'validated'} "
                f"confidence={float(state.get('source_route_confidence') or 0.0):.3f}"
            )
            router_plan_steps = None
            _embed_skipped_llm = True
            log.info(
                "[Router] authoritative source override -> %s (authority=%s confidence=%.3f)",
                source_route_override,
                state.get("source_route_authority"),
                float(state.get("source_route_confidence") or 0.0),
            )
        if (
            not source_route_override
            and getattr(config, "FRAME_ROUTER_MERGED_ENABLED", False)
            and base_question is not None
            and prior_frame_for_merged
            and not _force_db_modifier_followup
            and not _looks_compound(query)
        ):
            local_frame_state = resolve_frame_delta_locally(
                current_query=query,
                previous_frame=prior_frame_for_merged,
                raw_date_keyword=state.get("resolver_raw_date_keyword"),
            )
            if local_frame_state:
                frame_state = local_frame_state
                intent = "db_query"
                is_multi_step = False
                immediate = None
                rationale = "local slot-only frame delta"
                router_plan_steps = None
                _embed_skipped_llm = True
                log.info(
                    "[Router/FrameRouter] local frame delta skipped Stage0 standalone=%r",
                    (local_frame_state.get("standalone_query") or "")[:120],
                )
            else:
                merged_state = await asyncio.to_thread(
                    normalize_frame_router,
                    current_query=query,
                    previous_frame=prior_frame_for_merged,
                    prior_question=base_question,
                    raw_date_keyword=state.get("resolver_raw_date_keyword"),
                    groq_client=groq_client,
                    model=model_main,
                )
                if merged_state:
                    frame_state = merged_state
                    intent = merged_state.get("intent") or "db_query"
                    is_multi_step = bool(merged_state.get("is_multi_step", False))
                    raw_imm = merged_state.get("immediate_response")
                    immediate = _LLM_IMMEDIATE_RESPONSES.get(raw_imm, raw_imm) if raw_imm else None
                    rationale = merged_state.get("rationale") or "merged frame router"
                    router_plan_steps = None
                    _embed_skipped_llm = True
                    if intent in ("db_query", "pdf_query"):
                        immediate = None
                    log.info(
                        "[Router/FrameRouter] merged intent=%s action=%s conf=%.2f",
                        intent,
                        frame_state.get("action"),
                        float(frame_state.get("confidence") or 0.0),
                    )
        if source_route_override:
            pass
        elif _is_db_contact_lookup(query):
            intent = "db_query"
            is_multi_step = False
            immediate = None
            rationale = "deterministic contact/detail lookup"
            router_plan_steps = None
            _embed_skipped_llm = True
            log.info("[Router] contact/detail lookup -> db_query (skipping Stage 0)")
        elif _force_db_modifier_followup:
            intent = "db_query"
            is_multi_step = False
            immediate = None
            rationale = "quick modifier-only follow-up"
            router_plan_steps = None
            _embed_skipped_llm = True
            log.info("[Router] quick modifier-only follow-up -> db_query (skipping Stage 0)")
        elif config.EMBEDDING_ROUTER_ENABLED and not frame_state:
            try:
                from pipeline.embedding_router import classify as _embed_classify
                _embed_intent, _embed_conf = _embed_classify(query)
                # ROUTER_CONFIDENCE_SKIP (0.90): very high confidence → skip LLM
                # ROUTER_CONFIDENCE_FAST (0.70): high confidence → also skip LLM
                #   (the "fast model" tier reduces to the same skip since we use
                #    one model for both tiers; avoids router timeout on 0.70â€“0.90)
                _embed_threshold = min(
                    config.ROUTER_CONFIDENCE_SKIP,
                    config.ROUTER_CONFIDENCE_FAST,
                )
                if _embed_intent and _embed_conf >= _embed_threshold:
                    intent = _embed_intent
                    is_multi_step = False
                    immediate = None
                    rationale = f"embedding_skip conf={_embed_conf:.3f}"
                    router_plan_steps = None
                    _embed_skipped_llm = True
                    log.info(
                        "[Router] Embedding skip (conf=%.3f >= %.2f) → %s",
                        _embed_conf, _embed_threshold, intent,
                    )
            except Exception as _emb_exc:
                log.warning("[Router] Embedding classifier error: %s — using LLM", _emb_exc)

        if not _embed_skipped_llm:
            intent_decision = await _stage_intent(groq_client, model_main, query)
            intent = intent_decision["intent"]
            is_multi_step = intent_decision["is_multi_step"]
            raw_imm = intent_decision["immediate_response"]
            immediate = _LLM_IMMEDIATE_RESPONSES.get(raw_imm, raw_imm) if raw_imm else None
            rationale = intent_decision["rationale"]
            router_plan_steps = intent_decision.get("plan_steps")
            # Safety: db/pdf queries never carry an immediate response.
            if intent in ("db_query", "pdf_query"):
                immediate = None

        # Deterministic frame-only follow-up promotion:
        # if the current turn only changes slots like period, GST mode, or
        # prior-result scope, treat it as a DB continuation before vague intent
        # classification can downgrade it to a clarification.
        if (
            base_question is not None
            and not source_route_override
            and not frame_override
            and not frame_state
        ):
            prior_frame = state.get("prior_query_frame") or {}
            if prior_frame:
                local_frame_state = resolve_frame_delta_locally(
                    current_query=query,
                    previous_frame=prior_frame,
                    raw_date_keyword=state.get("resolver_raw_date_keyword"),
                )
                if local_frame_state:
                    local_action = local_frame_state.get("action")
                    local_conf = float(local_frame_state.get("confidence") or 0.0)
                    if local_action == "modify_previous" and local_conf >= 0.65 and local_frame_state.get("frame"):
                        frame_override = local_frame_state
                        intent = "db_query"
                        is_multi_step = False
                        immediate = None
                        rationale = "local slot-only frame delta"
                        router_plan_steps = None
                        _embed_skipped_llm = True
                        log.info(
                            "[Router] local frame delta promoted to db_query (conf=%.2f) standalone=%r",
                            local_conf,
                            (local_frame_state.get("standalone_query") or "")[:120],
                        )

        if (
            base_question is not None
            and intent == "vague"
            and _is_modifier_only_followup(
                query,
                state.get("resolver_raw_date_keyword"),
            )
        ):
            intent = "db_query"
            immediate = None
            rationale = "modifier-only follow-up with prior DB context"
            log.info("[Router] vague modifier-only turn upgraded to db_query for continuity")

        # Tiny semantic fallback for ambiguous continuations that are short
        # enough to look vague but still depend on prior conversational state.
        # This keeps us from enumerating every phrase variant in regex.
        if (
            base_question is not None
            and intent in ("vague", "meta_followup")
            and not frame_override
            and not _force_db_modifier_followup
            and has_context
        ):
            try:
                _is_followup_semantic = await asyncio.to_thread(
                    followup_micro_classify, query, groq_client
                )
            except Exception as _micro_exc:
                _is_followup_semantic = _is_bare_followup(query)
                log.warning(
                    "[Router] followup micro-classifier failed: %s — structural fallback=%s",
                    _micro_exc,
                    _is_followup_semantic,
                )
            if _is_followup_semantic:
                intent = "db_query"
                immediate = None
                rationale = "semantic micro-followup with prior DB context"
                log.info("[Router] semantic micro-followup promoted to db_query")

        # ── Decide whether to run Stages A/B ───────────────────────────────
        # Continuation logic only applies to data/follow-up flavours with prior context.
        needs_continuity_check = (
            base_question is not None
            and intent in ("db_query", "pdf_query", "meta_followup")
        )

        continuation: str = "NEW_TOPIC"
        inherited_entities: dict = {}
        inherited_period_keyword: Optional[str] = None
        inject_prior_subject = False
        inject_prior_rewrite: Optional[str] = None
        clear_context = False
        deterministic_modifier_followup = False
        frame_delta: dict = {}
        reference_bindings: list = []
        frame_clarification_reason: Optional[str] = None
        transition_type: Optional[str] = None
        transition_confidence: float = 0.0
        transition_authority: Optional[str] = None
        topic_shifted_by_frame = False

        # Merge C: entities emitted by the router LLM (Stage A+B or Stage B)
        # are propagated to state so schema_entity_node can skip its own LLM
        # gate. None = router LLM didn't fire OR didn't return entities;
        # [] = router LLM ran and found zero entities (authoritative).
        router_entities: Optional[list] = None

        if needs_continuity_check:
            # Pass current_query so the block includes current_has_own_subject.
            prior_block = _build_prior_turn_block(state, base_question, current_query=query)

            prior_frame = state.get("prior_query_frame") or {}
            skip_db_frame_for_pdf = (
                intent == "pdf_query"
                and (
                    source_route_override == "pdf_query"
                    or (frame_state and not (frame_state.get("frame") or {}))
                )
            )
            if skip_db_frame_for_pdf:
                log.info("[Router/FrameRouter] pdf_query with empty DB frame -> skip DB frame reducer")
            elif prior_frame:
                if frame_state:
                    log.info("[Router/Frame] using pre-resolved frame state: %s", frame_state)
                else:
                    frame_state = resolve_frame_delta_locally(
                        current_query=query,
                        previous_frame=prior_frame,
                        raw_date_keyword=state.get("resolver_raw_date_keyword"),
                    )
                    if frame_state:
                        log.info("[Router/Frame] local slot delta accepted: %s", frame_state)
                    else:
                        frame_state = await asyncio.to_thread(
                            normalize_frame_delta,
                            current_query=query,
                            previous_frame=prior_frame,
                            prior_question=base_question,
                            raw_date_keyword=state.get("resolver_raw_date_keyword"),
                            groq_client=groq_client,
                            model=model_main,
                        )
                if config.FRAME_V2_ENABLED or config.FRAME_V2_SHADOW:
                    v2_state = reduce_frame_v2(
                        previous_frame=prior_frame,
                        proposed_frame=frame_state.get("frame") or {},
                        current_query=query,
                        confidence=float(frame_state.get("confidence") or 0.0),
                        top_entity=state.get("resolver_prior_top_entity") or state.get("last_result_top_entity"),
                        prior_rows=state.get("resolver_prior_rows_compact") or state.get("last_result_rows_compact") or [],
                        explicit_reset=bool(RESET_CONTEXT_PAT.search(query)),
                        transition_hint=frame_state.get("transition"),
                    )
                    log.info(
                        "[Router/FrameV2] active=%s legacy_action=%s v2_action=%s transition=%s delta=%s bindings=%s clarify=%s",
                        config.FRAME_V2_ENABLED,
                        frame_state.get("action"),
                        v2_state.get("action"),
                        v2_state.get("transition"),
                        v2_state.get("delta"),
                        v2_state.get("reference_bindings"),
                        v2_state.get("clarification_reason"),
                    )
                    if config.FRAME_V2_ENABLED:
                        frame_state = v2_state
                        frame_delta = v2_state.get("delta") or {}
                        reference_bindings = v2_state.get("reference_bindings") or []
                        frame_clarification_reason = v2_state.get("clarification_reason")
                        transition_type = v2_state.get("transition_type")
                        transition_confidence = float(v2_state.get("transition_confidence") or 0.0)
                        transition_authority = v2_state.get("transition_authority")
                        topic_shifted_by_frame = bool(v2_state.get("topic_shifted", False))
                if not config.FRAME_V2_ENABLED:
                    frame_state = _bind_prior_top_entity_to_frame(frame_state, state)
                action = frame_state.get("action")
                confidence = float(frame_state.get("confidence") or 0.0)
                if frame_state.get("transition"):
                    log.info("[Router/FrameTransition] %s", frame_state.get("transition"))
                structural_new_topic = _is_structural_new_topic(query, state)
                if action == "reset":
                    continuation = "RESET"
                    clear_context = True
                    frame_override = frame_state
                    log.info("[Router/Frame] reset accepted conf=%.2f", confidence)
                elif action == "modify_previous" and structural_new_topic:
                    continuation = "NEW_TOPIC"
                    frame_override = {
                        "action": "new_query",
                        "frame": seed_query_frame_from_query(
                            query=query,
                            date_keyword=state.get("resolver_raw_date_keyword"),
                        ),
                        "standalone_query": query,
                        "confidence": 1.0,
                        "rationale": "structural new topic override: own subject and own period",
                        "transition": {
                            "dependency": "independent",
                            "explicit_slots": ["period_keyword"],
                            "clear_slots": [],
                            "references": [],
                            "reasons": ["current turn has its own subject and period"],
                        },
                    }
                    frame_state = frame_override
                    action = "new_query"
                    router_entities = None
                    log.info(
                        "[Router/Frame] modify_previous rejected: structural new topic standalone=%r",
                        query[:120],
                    )
                elif action == "modify_previous" and confidence >= 0.65 and frame_state.get("frame"):
                    continuation = "CONTINUATION"
                    frame_override = frame_state
                    router_entities = None if _has_business_subject(query) else []
                    log.info(
                        "[Router/Frame] modify_previous accepted conf=%.2f standalone=%r",
                        confidence,
                        (frame_state.get("standalone_query") or "")[:120],
                    )
                elif action == "new_query" and confidence >= 0.75 and frame_state.get("frame"):
                    continuation = "NEW_TOPIC"
                    frame_override = frame_state
                    log.info(
                        "[Router/Frame] new_query accepted conf=%.2f standalone=%r",
                        confidence,
                        (frame_state.get("standalone_query") or "")[:120],
                    )
                elif action == "clarify" and frame_state.get("frame"):
                    continuation = "CONTINUATION"
                    frame_override = frame_state
                    router_entities = None if _has_business_subject(query) else []
                    log.info("[Router/FrameV2] clarification required: %s", frame_clarification_reason)

                if (
                    frame_override
                    and action in {"modify_previous", "new_query", "clarify"}
                    and intent == "pdf_query"
                    and not source_route_override
                    and frame_state.get("frame")
                ):
                    intent = "db_query"
                    is_multi_step = False
                    immediate = None
                    router_plan_steps = None
                    rationale = f"{rationale}; frame-v2 db continuation override"
                    log.info(
                        "[Router/FrameV2] validated DB frame overrides prior pdf_query intent "
                        "(action=%s)",
                        action,
                    )

                if (
                    frame_override
                    and action in {"modify_previous", "new_query"}
                    and intent == "db_query"
                    and not router_plan_steps
                    and not _looks_compound(query)
                ):
                    if is_multi_step:
                        log.info(
                            "[Router/FrameV2] resolved single DB frame overrides stale multi_step flag"
                        )
                    is_multi_step = False

            # pending_actions holds the action list from the combined call so
            # Stage B is not re-invoked on the normal path.
            _pending_actions: Optional[list] = None

            # ── Deterministic shortcuts — skip LLM entirely ──────────────

            # RESET: explicit rejection phrases ("not asking about X", "ignore that")
            if frame_override:
                pass
            elif RESET_CONTEXT_PAT.search(query):
                continuation = "RESET"
                log.info("[Router] RESET_CONTEXT_PAT → continuation=RESET (no LLM)")

            # NEW_TOPIC (structural): query has its own business noun subject AND
            # its own date keyword AND no pronoun/deictic reference to prior result.
            # A query satisfying all three conditions is self-contained by definition —
            # no context from the prior turn is required or should be inherited.
            # Examples that fire: "pending bills of january", "total sales this month",
            #   "outstanding invoices for Q1 2026", "top customers by revenue last year"
            # Examples that do NOT fire (correctly go to LLM or CONTINUATION shortcut):
            #   "show their sales last month"  (pronoun → CONTINUATION shortcut below)
            #   "who is the top customer"      (no own date → LLM for INHERIT_PERIOD)
            #   "i want for last month"        (no business subject → LLM for INJECT)
            #   "for last month"               (no business subject → LLM for INJECT)
            elif (
                _has_business_subject(query)
                and state.get("resolver_raw_date_keyword")
                and not state.get("resolver_has_pronoun")
                and not state.get("resolver_has_result_deictic")
            ):
                continuation = "NEW_TOPIC"
                log.info(
                    "[Router] STRUCTURAL NEW_TOPIC: own business-noun subject + own date, "
                    "no pronoun/deictic → skip LLM continuation check"
                )

            # CONTINUATION: context resolver already detected an explicit pronoun
            # ("his/their/that customer") or result-deictic ("in this list").
            # Classification is unambiguous — skip the combined call and only
            # run Stage B for actions (1 call instead of 0+1 or 3→1).
            elif state.get("resolver_has_pronoun") or state.get("resolver_has_result_deictic"):
                continuation = "CONTINUATION"
                deterministic_modifier_followup = (
                    not state.get("resolver_has_result_deictic")
                    and _is_modifier_only_followup(
                        query,
                        state.get("resolver_raw_date_keyword"),
                    )
                )
                log.info(
                    "[Router] Explicit continuation signal (pronoun=%s deictic=%s) "
                    "→ CONTINUATION (skipping classification, fetching actions only)",
                    bool(state.get("resolver_has_pronoun")),
                    bool(state.get("resolver_has_result_deictic")),
                )
            else:
                # Combined Stage A + B: one call instead of three
                # (was: t0.0 vote + t0.3 vote + actions = ~1773 tokens / 3 calls)
                ab = await _stage_ab_combined(groq_client, model_main, query, prior_block)
                continuation = ab["result"]
                _pending_actions = ab["actions"]
                router_entities = ab.get("entities")

            # Semantic topic-shift override. If the combined call says CONTINUATION
            # but the query is semantically far from base_question, the user pivoted.
            # Gated on the ABSENCE of an explicit continuation signal: pronoun
            # follow-ups legitimately score low cosine ('show his trend' is
            # lexically far from 'top 5 customers' but shares the subject via 'his').
            has_continuation_signal = bool(
                state.get("resolver_has_pronoun")
                or state.get("resolver_has_result_deictic")
            )
            if (continuation == "CONTINUATION"
                    and not frame_override
                    and not has_continuation_signal
                    and not config.FRAME_V2_ENABLED
                    and semantic_guard.topic_shifted(query, base_question)):
                log.info("[Router] semantic topic-shift overriding CONTINUATION → NEW_TOPIC")
                continuation = "NEW_TOPIC"

            if continuation == "RESET":
                clear_context = True
            elif continuation == "CONTINUATION":
                if frame_override:
                    active_frame = frame_override.get("frame") or {}
                    inherited_entities = dict(active_frame.get("entities") or {})
                    inherited_period_keyword = active_frame.get("period_keyword")
                    inject_prior_subject = False
                    inject_prior_rewrite = None
                    router_entities = []
                    log.info("[Router/Frame] continuation handled by query frame")

                    # ── Resolve rank references in inherited entities ───────────
                    # When result_scope == "prior_result" and an entity value is a
                    # rank indicator ("no1", "first", "top one"), resolve it to the
                    # actual entity name from the prior result rows. The frame LLM
                    # may emit literal rank values; this deterministic step replaces
                    # them so downstream never tries to WHERE [Name] = 'no1'.
                    _RANK_PAT = re.compile(
                        r'^(?:no\s*|number\s*|#)?(\d+)$|^(first|second|third|fourth|fifth|top one|the top)$',
                        re.IGNORECASE,
                    )
                    if active_frame.get("result_scope") == "prior_result" and inherited_entities:
                        _prior_rows = (
                            state.get("resolver_prior_rows_compact")
                            or state.get("last_result_rows_compact")
                            or []
                        )
                        for _etype, _eval in list(inherited_entities.items()):
                            _m = _RANK_PAT.match(str(_eval).strip())
                            if not _m:
                                continue
                            _rank = int(_m.group(1)) if _m.group(1) else 1
                            if _rank < 1 or _rank > len(_prior_rows):
                                continue
                            _row = _prior_rows[_rank - 1]
                            if not isinstance(_row, dict):
                                continue
                            _etype_lower = _etype.strip().lower()
                            for _rk, _rv in _row.items():
                                if _rk.strip("[]").lower().startswith(_etype_lower) and isinstance(_rv, str) and _rv.strip():
                                    inherited_entities[_etype] = _rv.strip()
                                    log.info(
                                        "[Router] Resolved rank '%s' → '%s' (row %d, col '%s')",
                                        _eval, _rv, _rank, _rk,
                                    )
                                    break
                    # ── end rank resolution ─────────────────────────────────────

                elif deterministic_modifier_followup:
                    inherited_entities = {}
                    inherited_period_keyword = None
                    inject_prior_subject = True
                    inject_prior_rewrite = None
                    router_entities = []
                    log.info("[Router] deterministic modifier follow-up -> INJECT_PRIOR_SUBJECT")
                elif _pending_actions is not None:
                    # Actions came from the combined call — no second LLM call needed.
                    actions = _pending_actions
                else:
                    # Pronoun/deictic shortcut path: classification was skipped,
                    # so actions still need one Stage B call.
                    stage_b = await _stage_b_actions(groq_client, model_main, query, prior_block)
                    actions = stage_b["actions"]
                    router_entities = stage_b.get("entities")
                if not deterministic_modifier_followup and not frame_override:
                    inherited_entities, inherited_period_keyword, inject_prior_subject, inject_prior_rewrite = \
                        _apply_actions(actions, state)

                # ── Mechanical action override ──────────────────────────────
                # When the current query has its own business subject, the LLM
                # must NOT use INJECT_PRIOR_SUBJECT — that would overwrite the
                # user's stated subject with the prior turn's subject and may
                # hallucinate unrelated terms.  Correct to INHERIT_PERIOD when
                # a prior period exists.
                if inject_prior_subject and _has_business_subject(query):
                    log.warning(
                        "[Router] Mechanical override: current has own subject but LLM "
                        "chose INJECT_PRIOR_SUBJECT → converting to INHERIT_PERIOD"
                    )
                    inject_prior_subject = False
                    inject_prior_rewrite = None
                    if not inherited_period_keyword:
                        inherited_period_keyword = (
                            state.get("resolver_prior_date_keyword")
                            or state.get("last_date_keyword")
                        )
                # ── end override ────────────────────────────────────────────

                if not frame_override and not (inherited_entities or inherited_period_keyword or inject_prior_subject):
                    # Combined call (or Stage B) returned nothing actionable → no real continuation.
                    log.info("[Router] no valid actions — treating as NEW_TOPIC")
                    continuation = "NEW_TOPIC"

        # ── Map continuation decision → legacy follow-up fields ────────────
        if intent == "meta_followup":
            is_followup = True
            followup_kind = "meta_followup"
        elif continuation == "CONTINUATION":
            is_followup = True
            followup_kind = "data_followup"
        else:
            is_followup = False
            followup_kind = "new"

        # ── Mechanical standalone assembly ─────────────────────────────────
        raw_date_kw = state.get("resolver_raw_date_keyword")
        standalone = build_standalone(
            raw_query=query,
            inherited_entities=inherited_entities,
            inherited_period_keyword=inherited_period_keyword,
            raw_has_date_kw=raw_date_kw,
            base_question=base_question,
            inject_prior_subject=inject_prior_subject,
            inject_prior_rewrite=inject_prior_rewrite,
        )
        if frame_override:
            frame_standalone = (
                frame_override.get("standalone_query")
                or frame_to_query(frame_override.get("frame") or {})
            )
            if frame_standalone:
                standalone = frame_standalone

        # ── Information-preservation invariant (semantic) ─────────────────
        # When the standalone differs from the raw query, verify that every
        # content word in the raw is preserved in the rebuild.
        #
        # For INHERIT_ENTITY / INHERIT_PERIOD: build_standalone only APPENDs
        # period/entity to the raw, so the raw's words must all survive.
        #
        # For INJECT_PRIOR_SUBJECT: the action is intended ONLY for queries
        # with NO subject of their own (e.g. "i want for last month" → the
        # raw is a pure date-swap and divergence is intentional).  When the
        # raw DOES carry its own subject ("show me pending bills of january"),
        # the LLM has mis-applied the action and the rewrite silently drops
        # content words ("pending", "bills").  _has_substantive_content()
        # distinguishes the two cases:
        #   â€¢ pure date-swap ("i want for last month") → no substantive
        #     content → skip the check (rebuild is allowed to diverge).
        #   â€¢ own subject ("pending bills") → substantive content present
        #     → run the check; dropped words restore the raw query.
        _guard_active = (
            not inject_prior_subject          # normal INHERIT path — always check
            or _has_substantive_content(query)  # INJECT path but raw had own subject
        )
        if _guard_active and standalone.strip().lower() != query.strip().lower():
            drop_rebuild = False

            # Check 1: raw-query content words must survive
            if not semantic_guard.information_preserved(query, standalone):
                drop_rebuild = True
                log.warning(
                    "[Router] SEMANTIC INFO-LOSS GUARD: rebuilt %r dropped semantic content "
                    "from raw %r — restoring raw query as standalone",
                    standalone[:120], query[:60],
                )

            # Check 2: for INJECT rewrites, prior-context content must also survive
            if not drop_rebuild and inject_prior_subject and base_question:
                if not semantic_guard.prior_subject_preserved(base_question, standalone):
                    log.warning(
                        "[Router] PRIOR-SUBJECT GUARD: rebuilt %r dropped prior-context "
                        "content from %r — restoring raw query as standalone",
                        standalone[:120], base_question[:80],
                    )
                    drop_rebuild = True

            if drop_rebuild:
                standalone = query
                # Only the standalone text was lossy — preserve all context
                # (inherited_entities, inherited_period_keyword, is_followup)
                # so downstream nodes still inherit the correct customer and
                # date period from the conversation.  The raw query text is
                # used for NL2SQL so "full excel report with all details" is
                # present in the prompt.  Context inheritance was already
                # computed correctly before the guard fired.

        was_rewritten = standalone.strip().lower() != query.strip().lower()

        if intent == "db_query" and not frame_state:
            seeded_frame = seed_query_frame_from_query(
                query=query,
                date_keyword=state.get("resolver_raw_date_keyword"),
            )
            if seeded_frame:
                frame_state = {
                    "action": "new_query",
                    "frame": seeded_frame,
                    "standalone_query": standalone,
                    "confidence": 1.0,
                    "rationale": "deterministic first-turn frame seed",
                }
                log.info("[Router/Frame] seeded fresh DB frame: %s", seeded_frame)

        log.info(
            "[Router] intent=%s continuation=%s transition=%s is_followup=%s kind=%s multi_step=%s "
            "inherited_entities=%s inherited_period=%s clear_context=%s topic_shifted=%s rewritten=%s",
            intent, continuation, transition_type, is_followup, followup_kind, is_multi_step,
            inherited_entities, inherited_period_keyword, clear_context, topic_shifted_by_frame, was_rewritten,
        )
        if was_rewritten:
            log.info("[Router] standalone=%r", standalone[:120])

        # When the user explicitly reset, propagate downstream so schema_entity
        # discards pre_resolved_entities and app.py wipes last_resolved_entities.
        # NEW_TOPIC alone does NOT set clear_context (period-only followups,
        # multi-step chains, etc. may still need anchor-aware behaviour later).
        effective_clear_context = clear_context

        return {
            "intent": intent,
            "is_followup": is_followup,
            "followup_kind": followup_kind,
            "standalone_query": standalone,
            "immediate_response": immediate,
            "matched_rule": None,
            "final_intent": intent.upper() if intent not in ("db_query", "pdf_query") else None,
            "restart_with_query": None,
            "is_multi_step": is_multi_step,
            "was_rewritten": was_rewritten,
            "clear_context": effective_clear_context,
            "topic_shifted": topic_shifted_by_frame,
            "inherited_entities": inherited_entities,
            "inherited_period_keyword": inherited_period_keyword,
            "router_rationale": rationale,
            # When the merged ROUTER_INTENT_AND_PLAN_PROMPT fired, the plan
            # decomposition is already computed. The planner node consumes
            # this on entry and skips its own LLM call. None otherwise.
            "router_plan_steps": router_plan_steps,
            "query_frame": frame_state.get("frame") if frame_state else None,
            "query_frame_action": frame_state.get("action") if frame_state else None,
            "query_frame_confidence": float(frame_state.get("confidence") or 0.0) if frame_state else 0.0,
            "query_frame_rationale": frame_state.get("rationale") if frame_state else None,
            "frame_transition": frame_state.get("transition") if frame_state else {},
            "frame_delta": frame_delta,
            "reference_bindings": reference_bindings,
            "transition_type": transition_type or (frame_state.get("transition_type") if frame_state else None),
            "transition_confidence": transition_confidence or float((frame_state or {}).get("transition_confidence") or 0.0),
            "transition_authority": transition_authority or ((frame_state or {}).get("transition_authority")),
            "needs_clarification": bool(frame_clarification_reason),
            "clarification_payload": ({
                "question": frame_clarification_reason,
                "options": [],
                "field": "reference",
                "original_query": query,
            } if frame_clarification_reason else None),
            # Merge C: proper-noun entities extracted from the raw query by
            # the same router LLM call. schema_entity_node uses this to skip
            # its own LLM gate. None = router LLM did not fire / no entity
            # data was returned (downstream falls back to its own LLM gate).
            "router_extracted_entities": router_entities,
        }

    return router_node

