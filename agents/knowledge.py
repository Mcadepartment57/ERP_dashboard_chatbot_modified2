"""
Knowledge Agent node — PDF / documentation RAG.

Wraps PDFRAGService._hybrid_search, BGE reranker, and LLM synthesis.
Routes to this node when Router classifies intent as 'pdf_query'.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, List, Dict

from utils.logger import log
from agents.prompts import KNOWLEDGE_SYSTEM_PROMPT
from agents.state import AgentState

if TYPE_CHECKING:
    from agents.dependencies import AgentDependencies


def _build_pdf_fallback(query: str, reason: str = "") -> str:
    clean = (query or "").strip()
    lead = f"I couldn’t retrieve documentation for **{clean}**." if clean else "I couldn’t retrieve the documentation you asked for."
    if reason:
        return f"{lead} {reason}"
    return f"{lead} Please ask another question or rephrase your request."


def make_knowledge_node(deps: "AgentDependencies"):
    """Return a LangGraph node function for the Knowledge (PDF RAG) agent."""

    pdf_rag_service = deps.pdf_rag_service
    groq_client = deps.groq_client
    model = deps.llm_model_main

    def knowledge_node(state: AgentState) -> dict:
        query = state["standalone_query"]

        if not pdf_rag_service.is_available:
            log.warning("[Knowledge] PDF RAG not available")
            return {
                "pdf_answer": _build_pdf_fallback(query, "The documentation search is not available right now."),
                "pdf_sources": [],
            }

        # Detect domain switch: user was asking DB questions, now asking about docs.
        # In this case, discard inherited DB context from chat history.
        last_intent = (state.get("last_intent") or "").lower()
        is_domain_switch = last_intent in ("db_query", "db")
        if is_domain_switch:
            log.info("[Knowledge] Domain switch detected (last_intent=%s) — clearing PDF chat history", last_intent)

        # PDF chat history for multi-turn continuity (cleared on domain switch)
        pdf_chat_history = [] if is_domain_switch else (state.get("pdf_chat_history") or [])
        pdf_conversation_memory = (
            {} if is_domain_switch else (state.get("pdf_conversation_memory") or {})
        )

        # Delegate to the existing PDFRAGService (which handles all RAG sub-steps)
        try:
            result = pdf_rag_service.query(
                query,
                chat_history=pdf_chat_history,
                conversation_memory=pdf_conversation_memory,
                is_domain_switch=is_domain_switch,
                request_plan=state.get("pdf_request_plan"),
            )
            log.info("[Knowledge] PDF RAG result type=%s", result.get("type", "?"))
        except Exception as exc:
            log.warning("[Knowledge] pdf_rag_service.query failed: %s", exc)
            return {
                "pdf_answer": _build_pdf_fallback(query, "Please ask another question or rephrase your request."),
                "pdf_sources": [],
            }

        result_type = result.get("type", "text")

        # Clarification response from PDF RAG — treat as a clarification to user
        if result_type == "clarification":
            clarif_payload = {
                "question": result.get("response", "Could you be more specific?"),
                "options": result.get("options", []),
                "field": result.get("field", "pdf_topic"),
                "original_query": query,
                "allow_free_text": result.get("allow_free_text", False),
                "input_locked": result.get("input_locked", False),
                "disable_input_until_choice": result.get(
                    "disable_input_until_choice",
                    False,
                ),
                "selection_required": result.get(
                    "selection_required",
                    False,
                ),
                "choice_input_mode": result.get(
                    "choice_input_mode",
                    "free_text",
                ),
                "lock_reason": result.get("lock_reason", ""),
            }
            log.info("[Knowledge] PDF RAG returned clarification")
            return {
                "pdf_answer": None,
                "pdf_sources": [],
                "needs_clarification": True,
                "clarification_payload": clarif_payload,
            }

        answer = result.get("response") or result.get("answer") or ""
        sources = result.get("sources", [])
        images = result.get("images", [])
        ui_controls = result.get("ui_controls", [])
        navigation_actions = result.get("navigation_actions", [])

        if not answer:
            answer = _build_pdf_fallback(query)

        log.info("[Knowledge] PDF RAG → %d chars, %d sources", len(answer), len(sources))

        return {
            "pdf_answer": answer,
            "pdf_sources": sources if isinstance(sources, list) else [],
            "pdf_images": images if isinstance(images, list) else [],
            "pdf_ui_controls": ui_controls if isinstance(ui_controls, list) else [],
            "pdf_navigation_actions": (
                navigation_actions if isinstance(navigation_actions, list) else []
            ),
            "pdf_section": result.get("section"),
            "pdf_topic": result.get("topic"),
        }

    return knowledge_node
