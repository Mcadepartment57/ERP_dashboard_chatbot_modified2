"""
General Chat Agent node.

Handles fully open-domain questions (non_erp intent, or planner step kind='general').
Uses AGENT_MODEL_FAST (8B) with a small byte-stable system prompt.

The anchor (base_question / base_sql) is NOT updated after a general-chat turn
so the ERP session context remains intact for the next data query.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from utils.logger import log
from utils.prompt_contracts import create_short_chat_completion
from utils.token_tracker import track_token_usage
from agents.prompts import GENERAL_CHAT_SYSTEM_PROMPT
from agents.state import AgentState

import config

if TYPE_CHECKING:
    from agents.dependencies import AgentDependencies


def _build_general_chat_fallback(query: str) -> str:
    clean = (query or "").strip()
    if clean:
        return (
            f"I’m thinking about **{clean}**, but I don’t have a solid answer yet. "
            "If you want, rephrase it a little or add one more detail and I’ll keep going."
        )
    return "I’m not fully sure what you mean yet. If you want, add one more detail and I’ll keep going."


def make_general_chat_node(deps: "AgentDependencies"):
    """Return a LangGraph node function for the General Chat agent."""

    groq_client = deps.groq_client
    model = deps.llm_model_fast  # 8B — general chat doesn't need 70B

    def general_chat_node(state: AgentState) -> dict:
        if not config.GENERAL_CHAT_ENABLED:
            fallback = (
                "I’m the MyzzBooks ERP assistant. I can help with sales data, invoices, "
                "customers, and products. What would you like to know?"
            )
            return {
                "general_chat_answer": fallback,
                "final_response": fallback,
                "final_intent": "NON_ERP",
            }

        query = state["standalone_query"]
        plan_steps = state.get("plan_steps", [])

        # Use the sub-query from the planner step if available
        if plan_steps and plan_steps[0].get("kind") == "general":
            query = plan_steps[0].get("query", query)

        try:
            resp = create_short_chat_completion(
                groq_client,
                {
                    "model": model,
                    "messages": [
                        {"role": "system", "content": GENERAL_CHAT_SYSTEM_PROMPT},
                        {"role": "user", "content": query},
                    ],
                    "temperature": 0.3,
                    "max_tokens": 250,
                },
                caller="AGENT GENERAL CHAT",
                minimum_output_tokens=512,
            )
            answer = (resp.choices[0].message.content or "").strip()
            in_tok = getattr(resp.usage, "prompt_tokens", 0)
            out_tok = getattr(resp.usage, "completion_tokens", 0)
            track_token_usage(in_tok, out_tok, caller="agent_general_chat")
            log.info("[GeneralChat] tokens in=%d out=%d | answer=%s", in_tok, out_tok, answer[:80])
        except Exception as exc:
            log.warning("[GeneralChat] LLM call failed: %s", exc)
            answer = _build_general_chat_fallback(query)

        return {
            "general_chat_answer": answer,
            "final_response": answer,
            "final_intent": "CHITCHAT",
        }

    return general_chat_node
