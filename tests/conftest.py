"""
Shared test fixtures.

The environment variables below are set before `app` is imported anywhere,
because settings are read once at import time and cached. They point the
tests at a throwaway SQLite file, a separate Qdrant collection and a
separate Redis database, so running the suite never touches real data.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

TEST_DB = Path(tempfile.gettempdir()) / "rag_test.db"

os.environ["DATABASE_URL"] = f"sqlite:///{TEST_DB.as_posix()}"
os.environ["QDRANT_COLLECTION"] = "document_chunks_test"
os.environ["REDIS_URL"] = "redis://localhost:6379/15"
os.environ["LLM_API_KEY"] = "test-key-not-used"

# Imported after the environment is set, never before.
from fastapi.testclient import TestClient  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.main import app  # noqa: E402
from app.models.database import Base, engine  # noqa: E402


def _service_available(check) -> bool:
    try:
        check()
        return True
    except Exception:
        return False


def _qdrant_up() -> bool:
    from app.services.vector_store import get_client

    return _service_available(lambda: get_client().get_collections())


def _redis_up() -> bool:
    from app.services.memory import get_redis

    return _service_available(lambda: get_redis().ping())


needs_qdrant = pytest.mark.skipif(
    not _qdrant_up(), reason="Qdrant is not running (docker compose up -d)"
)
needs_redis = pytest.mark.skipif(
    not _redis_up(), reason="Redis is not running (docker compose up -d)"
)


@pytest.fixture(autouse=True)
def _clean_database():
    """Drop and recreate the tables around every test."""
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    yield
    Base.metadata.drop_all(bind=engine)


@pytest.fixture
def client():
    """A test client with the app's startup hooks run."""
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(autouse=True)
def _clean_vector_store():
    """
    Empty the test collection after each test.

    Deleting the collection and letting startup recreate it is simpler than
    tracking which document ids a test produced.
    """
    yield
    if not _qdrant_up():
        return
    from app.services.vector_store import ensure_collection, get_client

    client = get_client()
    name = get_settings().qdrant_collection
    if client.collection_exists(name):
        client.delete_collection(name)
    ensure_collection()


@pytest.fixture(autouse=True)
def _clean_redis():
    """Flush the test Redis database after each test."""
    yield
    if _redis_up():
        from app.services.memory import get_redis

        get_redis().flushdb()


@pytest.fixture
def stub_llm(monkeypatch):
    """
    Replace the model call with a scripted reply.

    Returns a function the test calls with the messages it wants the fake
    model to return, in order. Tests of retrieval, memory, prompt building
    and the tool loop then run with no network call and no API key, which
    makes them fast and repeatable.
    """
    calls: list[list[dict]] = []

    def _script(*replies: dict):
        remaining = list(replies)

        def fake_chat_completion(messages, tools=None, **kwargs):
            calls.append(messages)
            if not remaining:
                return {"role": "assistant", "content": "(no more scripted replies)"}
            return remaining.pop(0)

        monkeypatch.setattr(
            "app.services.chat.chat_completion", fake_chat_completion
        )
        return calls

    return _script


HANDBOOK_TEXT = """Leave Policy

Employees are entitled to 20 days of paid annual leave each calendar year.
Unused leave does not carry over into the following year.

Remote Access

The VPN client must be installed before remote access is granted. Requests go
through the IT service desk and are usually approved within one working day.

Expenses

Expense claims above 5000 require manager approval before submission.
"""


@pytest.fixture
def handbook_upload():
    """A multipart payload for the sample handbook."""
    return {"file": ("handbook.txt", HANDBOOK_TEXT.encode(), "text/plain")}
