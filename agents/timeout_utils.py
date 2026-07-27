"""
Timeout utilities for LangGraph agent nodes.

Provides a decorator to wrap async node functions with configurable timeouts.
If a node exceeds its timeout, it returns an error that triggers a replan.
"""
import asyncio
import sys
from functools import wraps
from typing import Callable, Any

import config
from utils.logger import log

# async_timeout cancels the *current* task (no new Task is spawned), which
# preserves LangGraph's config ContextVar required by interrupt().
# Python 3.11+ ships this as asyncio.timeout(); for 3.10 we use the backport.
if sys.version_info >= (3, 11):
    _timeout_ctx = asyncio.timeout
else:
    try:
        from async_timeout import timeout as _timeout_ctx
    except ImportError:
        _timeout_ctx = None  # fallback: no timeout


DEFAULT_NODE_TIMEOUTS = {
    "router": 5,
    "planner": 10,
    "schema_entity": 10,
    "pattern_matcher": 5,
    "sql_author": 15,
    "verifier": 8,
    "critic": 10,
    "knowledge": 20,
    "general_chat": 15,
    "clarifier": 10,
    "presenter": 5,
}

NODE_TIMEOUT_CONFIG_MAP = {
    "router": config.NODE_TIMEOUT_ROUTER,
    "planner": config.NODE_TIMEOUT_PLANNER,
    "schema_entity": config.NODE_TIMEOUT_SCHEMA_ENTITY,
    "pattern_matcher": config.NODE_TIMEOUT_PATTERN_MATCHER,
    "sql_author": config.NODE_TIMEOUT_SQL_AUTHOR,
    "verifier": config.NODE_TIMEOUT_VERIFIER,
    "critic": config.NODE_TIMEOUT_CRITIC,
    "knowledge": config.NODE_TIMEOUT_KNOWLEDGE,
    "general_chat": config.NODE_TIMEOUT_GENERAL_CHAT,
    "clarifier": config.NODE_TIMEOUT_CLARIFIER,
    "presenter": config.NODE_TIMEOUT_PRESENTER,
}


def get_node_timeout(node_name: str) -> int:
    """Get timeout for a node from config or defaults."""
    return NODE_TIMEOUT_CONFIG_MAP.get(node_name, DEFAULT_NODE_TIMEOUTS.get(node_name, 10))


def with_node_timeout(node_name: str):
    """
    Decorator that adds timeout to an async node function.

    If the function exceeds its timeout, returns:
        {"error": "<node_name>_timeout", "replan": True}

    Usage:
        @with_node_timeout("sql_author")
        async def sql_author_node(state: AgentState) -> dict:
            # ... async logic ...
    """
    timeout_seconds = get_node_timeout(node_name)

    def decorator(func: Callable) -> Callable:
        @wraps(func)
        async def wrapper(*args, **kwargs) -> dict:
            try:
                if _timeout_ctx is not None:
                    # async_timeout / asyncio.timeout cancels the *current* task
                    # rather than spawning a new one, so LangGraph's config
                    # ContextVar (needed by interrupt()) stays visible.
                    async with _timeout_ctx(timeout_seconds):
                        return await func(*args, **kwargs)
                else:
                    return await func(*args, **kwargs)
            except asyncio.TimeoutError:
                log.warning("[%s] node timed out after %ds", node_name, timeout_seconds)
                return {"error": f"{node_name}_timeout", "replan": True}
            except Exception as e:
                # Re-raise LangGraph GraphInterrupt — it signals interrupt/resume
                # control flow and must propagate to the LangGraph runtime.
                try:
                    from langgraph.errors import GraphInterrupt
                    if isinstance(e, GraphInterrupt):
                        raise
                except ImportError:
                    pass
                log.warning("[%s] node error: %s", node_name, e)
                return {"error": f"{node_name}_error", "replan": True, "error_detail": str(e)}

        return wrapper

    return decorator