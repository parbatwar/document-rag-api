"""
Endpoint tests.

The model is stubbed throughout. Everything around it is real: documents are
embedded and stored in Qdrant, history goes to Redis, bookings go to SQLite.
That keeps the tests fast and free while still exercising retrieval, prompt
building, the tool loop and the error mapping.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from app.models.database import Interview, SessionLocal
from app.services.llm import LLMError, LLMNotConfiguredError, LLMRateLimitError

from .conftest import needs_qdrant, needs_redis

pytestmark = [needs_qdrant, needs_redis]


def _assistant(content: str) -> dict:
    return {"role": "assistant", "content": content}


def _tool_call(name: str, arguments: dict, call_id: str = "call_1") -> dict:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }
        ],
    }


def _future_iso(days: int = 7) -> str:
    return (datetime.now(timezone.utc) + timedelta(days=days)).strftime(
        "%Y-%m-%dT%H:%M:%S"
    )


class TestHealth:
    def test_health_is_ok(self, client):
        assert client.get("/health").json() == {"status": "ok"}


class TestUpload:
    def test_uploads_a_text_file(self, client, handbook_upload):
        response = client.post("/documents/upload", files=handbook_upload)

        assert response.status_code == 201
        body = response.json()
        assert body["filename"] == "handbook.txt"
        assert body["chunk_count"] >= 1
        assert body["chunking_strategy"] == "recursive"
        assert body["character_count"] > 0

    def test_strategy_and_sizes_are_honoured(self, client, handbook_upload):
        response = client.post(
            "/documents/upload?strategy=fixed&chunk_size=60&chunk_overlap=10",
            files=handbook_upload,
        )
        body = response.json()
        assert body["chunking_strategy"] == "fixed"
        assert body["chunk_size"] == 60
        assert body["chunk_overlap"] == 10

    def test_unsupported_type_is_415(self, client):
        response = client.post(
            "/documents/upload",
            files={"file": ("notes.docx", b"content", "application/msword")},
        )
        assert response.status_code == 415

    def test_empty_file_is_400(self, client):
        response = client.post(
            "/documents/upload", files={"file": ("empty.txt", b"", "text/plain")}
        )
        assert response.status_code == 400

    def test_whitespace_only_file_is_422(self, client):
        response = client.post(
            "/documents/upload", files={"file": ("blank.txt", b"  \n\n ", "text/plain")}
        )
        assert response.status_code == 422

    def test_overlap_not_smaller_than_size_is_422(self, client, handbook_upload):
        response = client.post(
            "/documents/upload?chunk_size=100&chunk_overlap=100",
            files=handbook_upload,
        )
        assert response.status_code == 422

    def test_unknown_strategy_is_422(self, client, handbook_upload):
        response = client.post(
            "/documents/upload?strategy=banana", files=handbook_upload
        )
        assert response.status_code == 422


class TestDocumentListing:
    def test_listing_is_empty_to_begin_with(self, client):
        assert client.get("/documents").json() == []

    def test_uploaded_documents_appear(self, client, handbook_upload):
        client.post("/documents/upload", files=handbook_upload)
        documents = client.get("/documents").json()
        assert len(documents) == 1
        assert documents[0]["filename"] == "handbook.txt"


class TestDocumentDeletion:
    def test_deleting_removes_the_document(self, client, handbook_upload):
        document_id = client.post(
            "/documents/upload", files=handbook_upload
        ).json()["document_id"]

        assert client.delete(f"/documents/{document_id}").status_code == 204
        assert client.get("/documents").json() == []

    def test_deleting_removes_the_chunks_too(self, client, handbook_upload, stub_llm):
        """A deleted document must stop appearing in retrieval results."""
        stub_llm(_assistant("ok"))
        document_id = client.post(
            "/documents/upload", files=handbook_upload
        ).json()["document_id"]

        before = client.post("/chat", json={"message": "annual leave"}).json()
        assert before["sources"], "expected the document to be retrievable"

        client.delete(f"/documents/{document_id}")

        after = client.post("/chat", json={"message": "annual leave"}).json()
        assert after["sources"] == []

    def test_deleting_twice_is_404(self, client, handbook_upload):
        document_id = client.post(
            "/documents/upload", files=handbook_upload
        ).json()["document_id"]
        client.delete(f"/documents/{document_id}")
        assert client.delete(f"/documents/{document_id}").status_code == 404

    def test_deleting_an_unknown_id_is_404(self, client):
        assert client.delete("/documents/no-such-id").status_code == 404


class TestChat:
    def test_answers_and_reports_its_sources(self, client, handbook_upload, stub_llm):
        stub_llm(_assistant("You get 20 days. [handbook.txt]"))
        client.post("/documents/upload", files=handbook_upload)

        body = client.post(
            "/chat", json={"message": "How much annual leave do I get?"}
        ).json()

        assert body["answer"] == "You get 20 days. [handbook.txt]"
        assert body["sources"][0]["filename"] == "handbook.txt"
        assert body["session_id"]
        assert body["bookings"] == []

    def test_retrieved_text_is_put_in_the_prompt(
        self, client, handbook_upload, stub_llm
    ):
        """The point of RAG: the answer is built from retrieved text."""
        calls = stub_llm(_assistant("answer"))
        client.post("/documents/upload", files=handbook_upload)

        client.post("/chat", json={"message": "How much annual leave?"}).json()

        final_message = calls[0][-1]["content"]
        assert "CONTEXT:" in final_message
        assert "QUESTION:" in final_message
        assert "20 days of paid annual leave" in final_message

    def test_the_system_prompt_states_todays_date(
        self, client, handbook_upload, stub_llm
    ):
        """Without it, the model cannot resolve "tomorrow" correctly."""
        calls = stub_llm(_assistant("answer"))
        client.post("/documents/upload", files=handbook_upload)
        client.post("/chat", json={"message": "anything"})

        system_prompt = calls[0][0]["content"]
        assert datetime.now(timezone.utc).strftime("%Y-%m-%d") in system_prompt

    def test_an_empty_knowledge_base_still_answers(self, client, stub_llm):
        stub_llm(_assistant("I have no documents to work from."))
        body = client.post("/chat", json={"message": "anything?"}).json()
        assert body["sources"] == []

    def test_retrieval_can_be_limited_to_one_document(
        self, client, handbook_upload, stub_llm
    ):
        stub_llm(_assistant("a"), _assistant("b"))
        first = client.post("/documents/upload", files=handbook_upload).json()
        client.post(
            "/documents/upload",
            files={"file": ("other.txt", b"Totally unrelated content here.", "text/plain")},
        )

        body = client.post(
            "/chat",
            json={"message": "annual leave", "document_id": first["document_id"]},
        ).json()

        assert body["sources"]
        assert {s["document_id"] for s in body["sources"]} == {first["document_id"]}

    def test_an_empty_message_is_rejected(self, client):
        assert client.post("/chat", json={"message": ""}).status_code == 422


class TestConversationMemory:
    def test_the_second_turn_sees_the_first(self, client, handbook_upload, stub_llm):
        calls = stub_llm(_assistant("20 days."), _assistant("No, it does not."))
        client.post("/documents/upload", files=handbook_upload)

        first = client.post("/chat", json={"message": "How much annual leave?"}).json()
        client.post(
            "/chat",
            json={"message": "Does it carry over?", "session_id": first["session_id"]},
        )

        second_turn_messages = calls[1]
        roles_and_text = [
            (m["role"], m.get("content") or "") for m in second_turn_messages
        ]
        assert any(
            role == "user" and "How much annual leave?" in text
            for role, text in roles_and_text
        )
        assert any(
            role == "assistant" and "20 days." in text for role, text in roles_and_text
        )

    def test_separate_sessions_do_not_mix(self, client, stub_llm):
        calls = stub_llm(_assistant("one"), _assistant("two"))

        client.post("/chat", json={"message": "first question", "session_id": "a"})
        client.post("/chat", json={"message": "second question", "session_id": "b"})

        second_session_text = " ".join(
            m.get("content") or "" for m in calls[1]
        )
        assert "first question" not in second_session_text

    def test_history_can_be_cleared(self, client, stub_llm):
        calls = stub_llm(_assistant("one"), _assistant("two"))
        client.post("/chat", json={"message": "remember this", "session_id": "s"})

        assert client.delete("/chat/s").status_code == 204

        client.post("/chat", json={"message": "and now?", "session_id": "s"})
        assert "remember this" not in " ".join(
            m.get("content") or "" for m in calls[1]
        )

    def test_history_is_capped(self, client, stub_llm, monkeypatch):
        """Old turns fall off, so the prompt cannot grow without bound."""
        from app.services import memory

        monkeypatch.setattr(
            memory.get_settings(), "chat_history_max_turns", 2, raising=False
        )
        stub_llm(*[_assistant(f"reply {n}") for n in range(5)])

        for n in range(5):
            client.post("/chat", json={"message": f"question {n}", "session_id": "cap"})

        history = memory.load_history("cap")
        assert len(history) == 4  # 2 turns, two entries each
        assert "question 4" in history[-2]["content"]


class TestInterviewBooking:
    def test_a_tool_call_books_an_interview(self, client, stub_llm):
        stub_llm(
            _tool_call(
                "book_interview",
                {
                    "full_name": "Parbat Sunuwar",
                    "email": "parbat@example.com",
                    "scheduled_at": _future_iso(),
                },
            ),
            _assistant("Booked for you."),
        )

        body = client.post(
            "/chat", json={"message": "Book me an interview.", "session_id": "s"}
        ).json()

        assert len(body["bookings"]) == 1
        assert body["bookings"][0]["email"] == "parbat@example.com"
        assert body["answer"] == "Booked for you."

        db = SessionLocal()
        try:
            assert db.query(Interview).count() == 1
        finally:
            db.close()

    def test_the_booking_appears_in_the_listing(self, client, stub_llm):
        stub_llm(
            _tool_call(
                "book_interview",
                {
                    "full_name": "Parbat Sunuwar",
                    "email": "parbat@example.com",
                    "scheduled_at": _future_iso(),
                },
            ),
            _assistant("Done."),
        )
        client.post("/chat", json={"message": "book it"})

        interviews = client.get("/interviews").json()
        assert len(interviews) == 1
        assert interviews[0]["full_name"] == "Parbat Sunuwar"

    def test_an_invalid_date_is_reported_back_to_the_model(self, client, stub_llm):
        """
        A rejected booking must not fail the request.

        The error goes back as a tool result so the model can ask the person
        for a correction, which is what the second scripted reply represents.
        """
        calls = stub_llm(
            _tool_call(
                "book_interview",
                {
                    "full_name": "Parbat Sunuwar",
                    "email": "parbat@example.com",
                    "scheduled_at": "2020-01-01T09:00:00",
                },
            ),
            _assistant("That date has passed. Could you pick another?"),
        )

        body = client.post("/chat", json={"message": "book 2020"}).json()

        assert body["bookings"] == []
        assert "passed" in body["answer"]

        tool_results = [m for m in calls[1] if m.get("role") == "tool"]
        assert tool_results and "past" in tool_results[0]["content"].lower()

    def test_a_hallucinated_email_is_rejected(self, client, stub_llm):
        stub_llm(
            _tool_call(
                "book_interview",
                {
                    "full_name": "Parbat Sunuwar",
                    "email": "not-an-email",
                    "scheduled_at": _future_iso(),
                },
            ),
            _assistant("What is your email address?"),
        )

        body = client.post("/chat", json={"message": "book it"}).json()
        assert body["bookings"] == []

        db = SessionLocal()
        try:
            assert db.query(Interview).count() == 0
        finally:
            db.close()

    def test_an_unknown_tool_name_is_handled(self, client, stub_llm):
        calls = stub_llm(
            _tool_call("delete_everything", {}),
            _assistant("I cannot do that."),
        )

        body = client.post("/chat", json={"message": "drop the database"}).json()

        assert body["bookings"] == []
        tool_results = [m for m in calls[1] if m.get("role") == "tool"]
        assert "no tool named" in tool_results[0]["content"]

    def test_malformed_tool_arguments_are_handled(self, client, stub_llm):
        broken = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "book_interview", "arguments": "{not json"},
                }
            ],
        }
        calls = stub_llm(broken, _assistant("Sorry, could you repeat that?"))

        body = client.post("/chat", json={"message": "book it"}).json()

        assert body["bookings"] == []
        tool_results = [m for m in calls[1] if m.get("role") == "tool"]
        assert "valid JSON" in tool_results[0]["content"]


class TestLLMFailures:
    def test_an_unreachable_model_is_502(self, client, monkeypatch):
        def boom(*args, **kwargs):
            raise LLMError("Could not reach the language model.")

        monkeypatch.setattr("app.services.chat.chat_completion", boom)
        response = client.post("/chat", json={"message": "hello"})
        assert response.status_code == 502

    def test_a_missing_api_key_is_503(self, client, monkeypatch):
        def boom(*args, **kwargs):
            raise LLMNotConfiguredError("LLM_API_KEY is not set.")

        monkeypatch.setattr("app.services.chat.chat_completion", boom)
        response = client.post("/chat", json={"message": "hello"})
        assert response.status_code == 503

class TestRateLimiting:
    def test_a_rate_limit_is_429_not_502(self, client, monkeypatch):
        """
        A rate limit is temporary, so it must not read as a rejection.

        Found by running against the real provider: Groq's free tier caps
        tokens per minute, and the original code reported that as a 502.
        """

        def limited(*args, **kwargs):
            raise LLMRateLimitError("rate limited", retry_after=12.0)

        monkeypatch.setattr("app.services.chat.chat_completion", limited)
        response = client.post("/chat", json={"message": "hello"})

        assert response.status_code == 429
        assert response.headers["retry-after"] == "13"

    def test_a_rate_limit_without_a_hint_still_returns_429(self, client, monkeypatch):
        def limited(*args, **kwargs):
            raise LLMRateLimitError("rate limited", retry_after=None)

        monkeypatch.setattr("app.services.chat.chat_completion", limited)
        response = client.post("/chat", json={"message": "hello"})

        assert response.status_code == 429
        assert "retry-after" not in response.headers


class TestBookingSurvivesAFailure:
    def test_a_completed_booking_is_reported_even_if_the_model_then_fails(
        self, client, stub_llm, monkeypatch
    ):
        """
        The write already happened, so the caller must hear about it.

        Found by running live: the interview was stored, the follow-up model
        call hit a rate limit, and the response was a 502 that lost it.
        """
        scheduled = _future_iso()
        replies = [
            _tool_call(
                "book_interview",
                {
                    "full_name": "Parbat Sunuwar",
                    "email": "parbat@example.com",
                    "scheduled_at": scheduled,
                },
            )
        ]

        def flaky(messages, tools=None, **kwargs):
            if replies:
                return replies.pop(0)
            raise LLMRateLimitError("rate limited", retry_after=5.0)

        monkeypatch.setattr("app.services.chat.chat_completion", flaky)

        response = client.post("/chat", json={"message": "book it", "session_id": "s"})

        assert response.status_code == 200
        body = response.json()
        assert len(body["bookings"]) == 1
        assert "Booked for Parbat Sunuwar" in body["answer"]

        db = SessionLocal()
        try:
            assert db.query(Interview).count() == 1
        finally:
            db.close()

    def test_a_failure_with_no_booking_still_propagates(self, client, monkeypatch):
        """Only a completed booking justifies swallowing the error."""

        def boom(*args, **kwargs):
            raise LLMRateLimitError("rate limited", retry_after=5.0)

        monkeypatch.setattr("app.services.chat.chat_completion", boom)
        assert client.post("/chat", json={"message": "hello"}).status_code == 429


class TestPromptHygiene:
    def test_the_prompt_forbids_mentioning_formats_to_the_user(
        self, client, stub_llm
    ):
        """
        Found by running live: the assistant asked the person for "ISO 8601
        format", which is an implementation detail leaking into the chat.
        """
        calls = stub_llm(_assistant("ok"))
        client.post("/chat", json={"message": "book an interview"})

        system_prompt = calls[0][0]["content"]
        assert "ISO 8601" in system_prompt
        assert "Never mention" in system_prompt

    def test_the_prompt_forbids_claiming_unsent_confirmations(self, client, stub_llm):
        """
        Found by running live: the assistant said a confirmation email had
        been sent. Booking stores a row and sends nothing.
        """
        calls = stub_llm(_assistant("ok"))
        client.post("/chat", json={"message": "book an interview"})

        system_prompt = calls[0][0]["content"]
        assert "never say a confirmation" in system_prompt.lower()
