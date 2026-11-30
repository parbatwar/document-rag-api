"""
Tests for booking validation.

These matter more than they look. The arguments come from a language model,
so they are untrusted input: the model can hallucinate an email address or
a date that has already passed. Validation here is the only thing standing
between that and the database.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from app.models.database import Interview, SessionLocal
from app.services.booking import BookingValidationError, book_interview


@pytest.fixture
def db():
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()


def _future(days: int = 7) -> str:
    return (datetime.now(timezone.utc) + timedelta(days=days)).isoformat()


def _args(**overrides) -> dict:
    base = {
        "full_name": "Parbat Sunuwar",
        "email": "parbat@example.com",
        "scheduled_at": _future(),
    }
    base.update(overrides)
    return base


class TestAcceptedBookings:
    def test_stores_a_valid_booking(self, db):
        interview = book_interview(db, _args(), session_id="session-1")

        assert interview.full_name == "Parbat Sunuwar"
        assert interview.email == "parbat@example.com"
        assert interview.session_id == "session-1"
        assert db.get(Interview, interview.id) is not None

    def test_trims_surrounding_whitespace(self, db):
        interview = book_interview(
            db,
            _args(full_name="  Parbat Sunuwar  ", email="  parbat@example.com "),
            session_id="s",
        )
        assert interview.full_name == "Parbat Sunuwar"
        assert interview.email == "parbat@example.com"

    def test_accepts_a_trailing_z_for_utc(self, db):
        when = (datetime.now(timezone.utc) + timedelta(days=3)).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
        interview = book_interview(db, _args(scheduled_at=when), session_id="s")
        assert interview.scheduled_at.tzinfo is not None

    def test_a_naive_datetime_is_treated_as_utc(self, db):
        when = (datetime.now(timezone.utc) + timedelta(days=3)).strftime(
            "%Y-%m-%dT%H:%M:%S"
        )
        interview = book_interview(db, _args(scheduled_at=when), session_id="s")
        assert interview.scheduled_at.tzinfo == timezone.utc


class TestRejectedBookings:
    @pytest.mark.parametrize("name", ["", "   ", "X"])
    def test_rejects_a_missing_or_too_short_name(self, db, name):
        with pytest.raises(BookingValidationError):
            book_interview(db, _args(full_name=name), session_id="s")

    @pytest.mark.parametrize(
        "email",
        ["", "not-an-email", "missing@domain", "no-at-sign.com", "two @spaces.com"],
    )
    def test_rejects_a_malformed_email(self, db, email):
        with pytest.raises(BookingValidationError):
            book_interview(db, _args(email=email), session_id="s")

    @pytest.mark.parametrize(
        "when", ["", "tomorrow", "2026-13-45", "next Tuesday", "not a date"]
    )
    def test_rejects_an_unparseable_datetime(self, db, when):
        with pytest.raises(BookingValidationError):
            book_interview(db, _args(scheduled_at=when), session_id="s")

    def test_rejects_a_date_in_the_past(self, db):
        with pytest.raises(BookingValidationError) as exc:
            book_interview(db, _args(scheduled_at="2020-01-01T09:00:00"), session_id="s")
        assert "past" in str(exc.value).lower()

    def test_rejects_missing_keys_entirely(self, db):
        with pytest.raises(BookingValidationError):
            book_interview(db, {}, session_id="s")

    def test_nothing_is_stored_when_validation_fails(self, db):
        with pytest.raises(BookingValidationError):
            book_interview(db, _args(email="bad"), session_id="s")
        assert db.query(Interview).count() == 0
