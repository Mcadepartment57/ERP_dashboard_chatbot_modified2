"""
Clarifier Agent node.

Fires when planner confidence < PLANNER_CONFIDENCE_THRESHOLD or when
schema_entity sets needs_clarification=True.

Ranking uses in-session signals only (no cross-session storage):
  1. Anchor entity from ConversationSession (last_customer / last_product)
  2. Existing clarification_payload options (from schema_entity / pipeline/clarification.py)
  3. Alphabetical as final tiebreak

If only one strong candidate exists after ranking and CLARIFIER_IMPLICIT_PICK is True,
auto-picks with a visible disclaimer ("Assuming X from your previous question.")
Otherwise emits a ranked ClarificationRequest.

Uses 8B model for natural-language phrasing only when no canned template fits.
"""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, List, Dict, Optional

from utils.logger import log
from utils.prompt_contracts import (
    create_structured_chat_completion,
    extract_json_object,
)
from utils.token_tracker import track_token_usage
from agents.prompts import CLARIFIER_SYSTEM_PROMPT
from agents.state import AgentState
from pipeline.clarification import ClarificationOption, ClarificationRequest

import config

if TYPE_CHECKING:
    from agents.dependencies import AgentDependencies


def _rank_options(
    options: List[Dict],
    anchor_label: Optional[str],
) -> List[Dict]:
    """Sort options: anchor-match first, then alphabetical."""
    def _score(opt: Dict) -> tuple:
        label = (opt.get("label") or "").lower()
        anchor = (anchor_label or "").lower()
        is_anchor = 1 if (anchor and anchor in label) else 0
        return (-is_anchor, label)

    return sorted(options, key=_score)


def _build_implicit_pick_response(label: str, query: str) -> str:
    return (
        f"Assuming **{label}** based on your previous question. "
        f"Reply 'no' or specify another name to change.\n\n"
        f"Searching for: {query}"
    )


def _build_contextual_question(state: AgentState, query: str) -> Optional[str]:
    frame = state.get("query_frame") or state.get("prior_query_frame") or {}
    base_question = (state.get("base_question") or "").strip()
    period = frame.get("period_keyword") or state.get("date_keyword") or state.get("last_date_keyword")
    metric = frame.get("metric")
    dimension = frame.get("dimension")
    limit = frame.get("limit")
    tax_mode = frame.get("tax_mode")
    if period:
        try:
            from pipeline.context_resolver import period_label_from_keyword
            period = period_label_from_keyword(period) or period
        except Exception:
            pass

    subject_bits = []
    if limit:
        subject_bits.append(f"top {limit}")
    if dimension:
        subject_bits.append(str(dimension).replace("_", " "))
    if metric:
        subject_bits.append(f"by {metric}")
    if period:
        subject_bits.append(f"for {period}")
    if tax_mode == "excluding_gst":
        subject_bits.append("before GST")
    elif tax_mode == "including_gst":
        subject_bits.append("after GST")

    if base_question and subject_bits:
        return (
            f"I can continue from **{base_question}**. "
            f"Right now I understand it as {' '.join(subject_bits)}. "
            "Tell me the missing piece and I’ll keep the rest of the context."
        )

    if base_question:
        return (
            f"I can continue from **{base_question}**, but I still need one missing piece. "
            f"Tell me the metric, entity, or date period and I’ll keep the rest."
        )

    clean = (query or "").strip()
    if clean:
        if subject_bits:
            return (
                f"I understand **{clean}** as {' '.join(subject_bits)}. "
                "If that isn’t right, tell me what should change."
            )
        return (
            f"I need one more detail for **{clean}**. "
            "Tell me the metric, entity, or date period and I’ll take it from there."
        )
    return None


def make_clarifier_node(deps: "AgentDependencies"):
    """Return a LangGraph node function for the Clarifier agent."""

    groq_client = deps.groq_client
    model = config.PLANNER_MODEL  # reuse fast model

    def clarifier_node(state: AgentState) -> dict:
        query = state["standalone_query"]
        confidence = state.get("plan_confidence", 1.0)
        clarif_payload = state.get("clarification_payload")
        pre_resolved = state.get("pre_resolved_entities") or {}

        # In-session anchor signals
        anchor_customer = pre_resolved.get("customer_names", [None])[0] if pre_resolved.get("customer_names") else None
        anchor_product = pre_resolved.get("product_names", [None])[0] if pre_resolved.get("product_names") else None
        anchor_label = anchor_customer or anchor_product

        # ── Case 1: schema_entity already built a ClarificationRequest payload ─
        # Check for "question" not "options" — cross_column CRs have options=[] intentionally
        # (user must type a column-type word) but still have a valid question to emit.
        if clarif_payload and clarif_payload.get("question"):
            raw_options: List[Dict] = clarif_payload.get("options") or []
            ranked = _rank_options(raw_options, anchor_label)

            # Auto-pick if only one candidate and confidence is high enough
            if (
                config.CLARIFIER_IMPLICIT_PICK
                and len(ranked) == 1
                and anchor_label
                and confidence >= config.PLANNER_CONFIDENCE_THRESHOLD
            ):
                picked = ranked[0]
                reply = _build_implicit_pick_response(picked["label"], query)
                log.info("[Clarifier] Auto-picked '%s' from in-session anchor", picked["label"])
                return {
                    "immediate_response": reply,
                    "needs_clarification": False,
                    "clarification_payload": None,
                    "final_intent": "CLARIFIER_AUTO_PICK",
                }

            # Emit ranked clarification
            clarif_payload["options"] = ranked
            clarif_payload["question"] = clarif_payload.get("question", "Which did you mean?")
            log.info(
                "[Clarifier] Emitting ranked clarification: %d options, anchor=%s",
                len(ranked), anchor_label,
            )
            return {
                "needs_clarification": True,
                "clarification_payload": clarif_payload,
            }

        # ── Case 2: Vague query from planner (confidence very low) ────────────
        if confidence < 0.4:
            question = _build_contextual_question(state, query) or _ask_for_clarification_llm(groq_client, model, query)
            log.info("[Clarifier] Very low confidence → asking: %s", question[:80])
            return {
                "needs_clarification": True,
                "clarification_payload": {
                    "question": question,
                    "options": [],
                    "field": "intent",
                },
            }

        # ── Case 3: Medium-low confidence — ask for date or entity ───────────
        question = _build_contextual_question(state, query) or _ask_for_clarification_llm(groq_client, model, query)
        log.info("[Clarifier] Low-medium confidence → asking: %s", question[:80])
        return {
            "needs_clarification": True,
            "clarification_payload": {
                "question": question,
                "options": [],
                "field": "intent",
            },
        }

    def _ask_for_clarification_llm(client, model_name: str, query: str) -> str:
        try:
            call_kwargs = {
                "model": model_name,
                "messages": [
                    {"role": "system", "content": CLARIFIER_SYSTEM_PROMPT},
                    {"role": "user", "content": f"User query: {query}"},
                ],
                "temperature": 0,
                "max_tokens": 100,
                "response_format": {"type": "json_object"},
            }
            resp = create_structured_chat_completion(
                client,
                call_kwargs,
                caller="AGENT CLARIFIER",
            )
            raw = resp.choices[0].message.content or ""
            in_tok = getattr(resp.usage, "prompt_tokens", 0)
            out_tok = getattr(resp.usage, "completion_tokens", 0)
            track_token_usage(in_tok, out_tok, caller="agent_clarifier")
            parsed = _parse_json(raw)
            contextual = _build_contextual_question(state, query)
            return parsed.get("question") or contextual or "I’m not fully sure how to continue yet. Tell me the missing detail and I’ll keep the rest of the context."
        except Exception as exc:
            log.warning("[Clarifier] LLM call failed: %s", exc)
            contextual = _build_contextual_question(state, query)
            if contextual:
                return contextual
            clean = (query or "").strip()
            if clean:
                return (
                    f"I’m not fully sure how to continue with **{clean}** yet. "
                    "Tell me the missing detail and I’ll keep the rest of the context."
                )
            return "I’m not fully sure how to continue yet. Tell me the missing detail and I’ll keep the rest of the context."

    return clarifier_node


def _parse_json(raw: str) -> dict:
    return extract_json_object(raw)
