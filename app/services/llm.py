"""
Chat completions over plain HTTP.

No provider SDK and no LangChain: just httpx against an OpenAI-compatible
/chat/completions endpoint. Groq, OpenAI and several others speak the same
shape, so switching provider is a base-URL change rather than a rewrite.
"""

from __future__ import annotations

import logging

import httpx

from app.config import get_settings

logger = logging.getLogger(__name__)

PROVIDER_BASE_URLS = {
    "groq": "https://api.groq.com/openai/v1",
    "openai": "https://api.openai.com/v1",
}

REQUEST_TIMEOUT_SECONDS = 60.0


class LLMError(RuntimeError):
    """Raised when the provider cannot be reached or returns an error."""


class LLMNotConfiguredError(LLMError):
    """Raised when no API key is set."""


def _base_url(provider: str) -> str:
    try:
        return PROVIDER_BASE_URLS[provider]
    except KeyError as exc:
        raise LLMError(
            f"Unknown LLM_PROVIDER '{provider}'. "
            f"Known: {', '.join(sorted(PROVIDER_BASE_URLS))}"
        ) from exc


def chat_completion(
    messages: list[dict],
    tools: list[dict] | None = None,
    temperature: float = 0.2,
    max_tokens: int = 700,
) -> dict:
    """
    Send a conversation to the model and return the assistant message.

    temperature is low by default. For grounded answers we want the model to
    stay close to the retrieved text rather than paraphrase creatively, and
    a low temperature makes the same question give a repeatable answer.

    Returns the raw message dict, which may contain `content`, `tool_calls`,
    or both, so the caller can decide what to do with a tool request.
    """
    settings = get_settings()

    if not settings.llm_api_key:
        raise LLMNotConfiguredError(
            "LLM_API_KEY is not set. Copy .env.example to .env and add a key."
        )

    payload: dict = {
        "model": settings.llm_model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"

    url = f"{_base_url(settings.llm_provider)}/chat/completions"
    headers = {
        "Authorization": f"Bearer {settings.llm_api_key}",
        "Content-Type": "application/json",
    }

    try:
        response = httpx.post(
            url, json=payload, headers=headers, timeout=REQUEST_TIMEOUT_SECONDS
        )
        response.raise_for_status()
    except httpx.TimeoutException as exc:
        raise LLMError("The language model did not respond in time.") from exc
    except httpx.HTTPStatusError as exc:
        # The body usually explains the refusal; the status alone does not.
        detail = exc.response.text[:300]
        logger.error("LLM returned %s: %s", exc.response.status_code, detail)
        raise LLMError(
            f"The language model rejected the request ({exc.response.status_code})."
        ) from exc
    except httpx.HTTPError as exc:
        raise LLMError("Could not reach the language model.") from exc

    try:
        return response.json()["choices"][0]["message"]
    except (KeyError, IndexError, ValueError) as exc:
        raise LLMError("The language model returned an unexpected response.") from exc
