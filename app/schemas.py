"""Request and response shapes for the API."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from app.services.chunking import ChunkingStrategy


class UploadResponse(BaseModel):
    """Returned after a document has been ingested."""

    document_id: str
    filename: str
    chunk_count: int
    chunking_strategy: ChunkingStrategy
    chunk_size: int
    chunk_overlap: int
    character_count: int


class DocumentSummary(BaseModel):
    """One document in the listing."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    filename: str
    chunk_count: int
    chunking_strategy: str
    character_count: int
    uploaded_at: datetime


class ChatRequest(BaseModel):
    """A single question in a conversation."""

    message: str = Field(..., min_length=1, max_length=4000)
    session_id: str | None = Field(
        None,
        max_length=64,
        description="Omit to start a new conversation; reuse it to continue one.",
    )
    document_id: str | None = Field(
        None, description="Restrict retrieval to a single document."
    )
    top_k: int | None = Field(None, ge=1, le=20)


class Source(BaseModel):
    """One retrieved chunk that informed the answer."""

    filename: str
    document_id: str
    chunk_index: int
    score: float


class Booking(BaseModel):
    """An interview booked during this turn."""

    interview_id: str
    full_name: str
    email: str
    scheduled_at: datetime


class ChatResponse(BaseModel):
    """The answer, what it was based on, and anything it booked."""

    session_id: str
    answer: str
    sources: list[Source]
    bookings: list[Booking]


class InterviewSummary(BaseModel):
    """One booked interview in the listing."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    full_name: str
    email: str
    scheduled_at: datetime
    created_at: datetime
