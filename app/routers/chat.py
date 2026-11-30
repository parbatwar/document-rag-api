"""Chat and interview endpoints."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.database import Interview, get_db
from app.schemas import ChatRequest, ChatResponse, InterviewSummary
from app.services import memory
from app.services.chat import answer_question
from app.services.llm import LLMError, LLMNotConfiguredError, LLMRateLimitError

router = APIRouter(tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest, db: Session = Depends(get_db)) -> ChatResponse:
    """
    Ask a question about the uploaded documents.

    The returned session_id continues the conversation when sent back, so
    follow-up questions like "and what about the second one?" resolve
    against what was already said.
    """
    session_id = request.session_id or str(uuid.uuid4())

    try:
        result = answer_question(
            db=db,
            session_id=session_id,
            question=request.message,
            document_id=request.document_id,
            top_k=request.top_k,
        )
    except LLMNotConfiguredError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc
    except LLMRateLimitError as exc:
        # Temporary, so 429 with a Retry-After rather than a 502 that reads
        # as though the request itself was wrong.
        headers = (
            {"Retry-After": str(int(exc.retry_after) + 1)}
            if exc.retry_after is not None
            else None
        )
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
            headers=headers,
        ) from exc
    except LLMError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)
        ) from exc

    return ChatResponse(**result)


@router.delete("/chat/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
def clear_session(session_id: str) -> None:
    """Forget a conversation's history."""
    memory.clear_history(session_id)


@router.get("/interviews", response_model=list[InterviewSummary])
def list_interviews(db: Session = Depends(get_db)) -> list[Interview]:
    """List booked interviews, soonest first."""
    stmt = select(Interview).order_by(Interview.scheduled_at)
    return list(db.scalars(stmt).all())
