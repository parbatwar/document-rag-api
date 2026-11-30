"""
Interview booking, exposed to the model as a callable tool.

The model decides *when* to book and extracts the details from the
conversation. It never writes to the database itself: it asks for the tool,
this module validates the arguments and performs the write. That split is
the whole safety story - an argument the model invents still has to survive
validation here.
"""

from __future__ import annotations

import logging
import re
import uuid
from datetime import datetime, timezone

from sqlalchemy.orm import Session

from app.models.database import Interview

logger = logging.getLogger(__name__)

# Deliberately permissive: enough to reject obvious nonsense, not an attempt
# to fully validate email addresses with a regex, which is a known trap.
EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

BOOK_INTERVIEW_TOOL = {
    "type": "function",
    "function": {
        "name": "book_interview",
        "description": (
            "Book an interview slot. Call this only once you know the person's "
            "full name, email address and the date and time they want. If any "
            "of those are missing, ask for them instead of guessing."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "full_name": {
                    "type": "string",
                    "description": "The person's full name.",
                },
                "email": {
                    "type": "string",
                    "description": "A contact email address.",
                },
                "scheduled_at": {
                    "type": "string",
                    "description": (
                        "The requested slot as an ISO 8601 datetime, "
                        "for example 2026-12-05T14:30:00."
                    ),
                },
            },
            "required": ["full_name", "email", "scheduled_at"],
        },
    },
}


class BookingValidationError(ValueError):
    """Raised when the model's arguments do not describe a usable booking."""


def _parse_datetime(value: str) -> datetime:
    """Parse an ISO 8601 string, tolerating a trailing Z for UTC."""
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (ValueError, AttributeError) as exc:
        raise BookingValidationError(
            f"'{value}' is not a valid date and time."
        ) from exc

    # A naive datetime is assumed to be UTC so comparisons never crash.
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def book_interview(db: Session, arguments: dict, session_id: str) -> Interview:
    """
    Validate the model's arguments and store the booking.

    Raises BookingValidationError, which the caller feeds back to the model
    as the tool's result. The model then asks the person to correct it,
    rather than the request failing with a 500.
    """
    full_name = (arguments.get("full_name") or "").strip()
    email = (arguments.get("email") or "").strip()
    raw_when = arguments.get("scheduled_at") or ""

    if len(full_name) < 2:
        raise BookingValidationError("A full name is required.")
    if not EMAIL_PATTERN.match(email):
        raise BookingValidationError(f"'{email}' does not look like an email address.")

    scheduled_at = _parse_datetime(raw_when)
    if scheduled_at <= datetime.now(timezone.utc):
        raise BookingValidationError(
            "That time is in the past. Please choose a future slot."
        )

    interview = Interview(
        id=str(uuid.uuid4()),
        full_name=full_name,
        email=email,
        scheduled_at=scheduled_at,
        session_id=session_id,
    )
    db.add(interview)
    db.commit()

    logger.info("Booked interview %s for %s", interview.id, email)
    return interview
