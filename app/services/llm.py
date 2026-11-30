"""
Chat completions over plain HTTP.

No provider SDK and no LangChain: just httpx against an OpenAI-compatible
/chat/completions endpoint. Groq, OpenAI and several others speak the same
shape, so switching provider is a base-URL change rather than a rewrite.
"""

from __future__ import annotations

import logging
import re
import time

import httpx

from app.config import get_settings

logger = logging.getLogger(__name__)

PROVIDER_BASE_URLS = {
    "groq": "https://api.groq.com/openai/v1",
    "openai": "https://api.openai.com/v1",
}

REQUEST_TIMEOUT_SECONDS = 60.0

# A rate limit is temporary, so it is worth waiting out rather than failing.
MAX_RATE_LIMIT_RETRIES = 2
MAX_RATE_LIMIT_WAIT_SECONDS = 20.0


def _retry_after_seconds(response: httpx.Response) -> float | None:
    """
    Work out how long to wait from the provider's own response.

    Groq states the wait inside the error message; the standard header is
    checked first because not every provider does.
    """
    header = response.headers.get("retry-after")
    if header:
        try:
            return float(header)
        except ValueError:
            pass

    match = re.search(r"try again in ([0-9.]+)s", response.text)
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            pass
    return None


class LLMError(RuntimeError):
    """Raised when the provider cannot be reached or returns an error."""


class LLMNotConfiguredError(LLMError):
    """Raised when no API key is set."""


class LLMRateLimitError(LLMError):
    """
    Raised when the provider is rate limiting and retries did not clear it.

    Separate from LLMError because it is temporary: the caller should be told
    to retry rather than that the request was rejected.
    """

    def __init__(self, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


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

    for attempt in range(MAX_RATE_LIMIT_RETRIES + 1):
        try:
            response = httpx.post(
                url, json=payload, headers=headers, timeout=REQUEST_TIMEOUT_SECONDS
            )
            response.raise_for_status()
            break
        except httpx.TimeoutException as exc:
            raise LLMError("The language model did not respond in time.") from exc
        except httpx.HTTPStatusError as exc:
            status_code = exc.response.status_code
            # The body usually explains the refusal; the status alone does not.
            logger.error("LLM returned %s: %s", status_code, exc.response.text[:300])

            if status_code != 429:
                raise LLMError(
                    f"The language model rejected the request ({status_code})."
                ) from exc

            wait = _retry_after_seconds(exc.response)
            if attempt < MAX_RATE_LIMIT_RETRIES and wait is not None:
                pause = min(wait + 0.5, MAX_RATE_LIMIT_WAIT_SECONDS)
                logger.warning(
                    "Rate limited; waiting %.1fs before retry %d of %d",
                    pause,
                    attempt + 1,
                    MAX_RATE_LIMIT_RETRIES,
                )
                time.sleep(pause)
                continue

            raise LLMRateLimitError(
                "The language model is rate limiting requests. Please retry shortly.",
                retry_after=wait,
            ) from exc
        except httpx.HTTPError as exc:
            raise LLMError("Could not reach the language model.") from exc

    try:
        return response.json()["choices"][0]["message"]
    except (KeyError, IndexError, ValueError) as exc:
        raise LLMError("The language model returned an unexpected response.") from exc
