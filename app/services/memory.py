"""
Conversation history in Redis, one list per session.

Why Redis rather than the SQL database: chat history is short-lived, read on
every single turn, and fine to lose. A capped list with an expiry gives all
of that for free, and keeps the relational store for things that matter.

Layout:
    chat:{session_id} -> Redis list of JSON-encoded messages, oldest first
"""

from __future__ import annotations

import json
import logging
from functools import lru_cache

import redis

from app.config import get_settings

logger = logging.getLogger(__name__)

KEY_PREFIX = "chat:"


@lru_cache(maxsize=1)
def get_redis() -> redis.Redis:
    """One connection pool per process. decode_responses gives back str."""
    return redis.Redis.from_url(get_settings().redis_url, decode_responses=True)


def _key(session_id: str) -> str:
    return f"{KEY_PREFIX}{session_id}"


def load_history(session_id: str) -> list[dict]:
    """
    Return the stored turns for a session, oldest first.

    A missing key is an empty list, not an error: the first message of a new
    conversation is the normal case, not a failure.
    """
    raw = get_redis().lrange(_key(session_id), 0, -1)
    messages = []
    for item in raw:
        try:
            messages.append(json.loads(item))
        except json.JSONDecodeError:
            # One corrupt entry should not take down the whole conversation.
            logger.warning("Skipping unreadable history entry in %s", session_id)
    return messages


def append_turn(session_id: str, user_message: str, assistant_message: str) -> None:
    """
    Store one exchange and trim the history to the configured limit.

    Trimming happens on write rather than on read, so the key can never grow
    without bound. The TTL is refreshed on every turn, meaning a session
    expires after a period of silence rather than at a fixed time.
    """
    settings = get_settings()
    key = _key(session_id)
    client = get_redis()

    # max_turns counts exchanges; each exchange is two list entries.
    max_entries = settings.chat_history_max_turns * 2

    pipe = client.pipeline()
    pipe.rpush(
        key,
        json.dumps({"role": "user", "content": user_message}),
        json.dumps({"role": "assistant", "content": assistant_message}),
    )
    pipe.ltrim(key, -max_entries, -1)
    pipe.expire(key, settings.chat_history_ttl_seconds)
    pipe.execute()


def clear_history(session_id: str) -> int:
    """Delete a session's history. Returns 1 if something was removed."""
    return get_redis().delete(_key(session_id))
