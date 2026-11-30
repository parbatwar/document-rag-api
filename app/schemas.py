"""Request and response shapes for the API."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict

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
