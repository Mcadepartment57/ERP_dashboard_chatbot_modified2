"""LLM client factory for OpenAI-compatible providers.

Groq remains the default provider. ChatGPT/OpenAI can be enabled for production
by setting LLM_PROVIDER=openai and OPENAI_* values in the environment.
"""

from __future__ import annotations

import httpx
from openai import OpenAI

import config
from utils.logger import log


def create_llm_client(*, timeout: float = 30.0, max_retries: int = 2) -> OpenAI:
    """Create the configured OpenAI-compatible LLM client.

    The rest of the app uses chat.completions.create(...), which is supported by
    Groq's OpenAI-compatible endpoint and by OpenAI's Chat Completions API.
    """
    if not config.LLM_API_KEY:
        log.warning(
            "[LLM] %s provider selected but no API key is configured",
            config.LLM_PROVIDER,
        )
    if not config.LLM_MODEL:
        log.warning(
            "[LLM] %s provider selected but no model is configured",
            config.LLM_PROVIDER,
        )

    log.info(
        "[LLM] provider=%s model=%s base_url=%s verify_ssl=%s",
        config.LLM_PROVIDER,
        config.LLM_MODEL or "<missing>",
        config.LLM_BASE_URL or "<default>",
        config.LLM_VERIFY_SSL,
    )

    return OpenAI(
        api_key=config.LLM_API_KEY,
        base_url=config.LLM_BASE_URL or None,
        timeout=timeout,
        max_retries=max(0, int(max_retries)),
        http_client=httpx.Client(verify=config.LLM_VERIFY_SSL),
    )
