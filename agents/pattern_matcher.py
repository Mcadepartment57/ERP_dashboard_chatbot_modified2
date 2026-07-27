"""
Pattern Matcher Agent node — currently a pass-through.

PATTERN_LIBRARY_ENABLED controls whether pattern matching is active.
With no PatternLibrary wired into AgentDependencies this always falls
through to sql_author.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from utils.logger import log
from agents.state import AgentState

import config

if TYPE_CHECKING:
    from agents.dependencies import AgentDependencies


def make_pattern_matcher_node(deps: "AgentDependencies"):
    """Return a LangGraph node function for the Pattern Matcher agent."""

    def pattern_matcher_node(state: AgentState) -> dict:
        if not config.PATTERN_LIBRARY_ENABLED:
            log.debug("[PatternMatcher] Disabled — skipping to sql_author")
            return {"pattern_matched": False}

        log.debug("[PatternMatcher] No pattern library — skipping to sql_author")
        return {"pattern_matched": False}

    return pattern_matcher_node
