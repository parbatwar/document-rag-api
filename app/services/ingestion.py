"""
The ingestion pipeline: file in, searchable chunks out.

    bytes -> text -> chunks -> vectors -> Qdrant + metadata row

Each step lives in its own module; this function is only the order they run
in, plus the bookkeeping that ties them together.
"""

from __future__ import annotations

import logging
import uuid

from sqlalchemy.orm import Session

from app.models.database import Document
from app.services import vector_store
from app.services.chunking import ChunkingStrategy, chunk_text
from app.services.embeddings import embed_texts
from app.services.extraction import extract_text

logger = logging.getLogger(__name__)


class NoChunksError(ValueError):
    """Raised when a document yields text but no chunks."""


def ingest_document(
    db: Session,
    filename: str,
    data: bytes,
    strategy: ChunkingStrategy,
    chunk_size: int,
    chunk_overlap: int,
) -> Document:
    """
    Run the full pipeline and return the saved metadata row.

    Qdrant is written before the metadata row is committed. If the commit
    fails, the orphaned vectors are deleted so the two stores cannot drift
    apart and leave chunks that no document claims.
    """
    text = extract_text(filename, data)
    chunks = chunk_text(text, strategy, chunk_size, chunk_overlap)

    if not chunks:
        raise NoChunksError(f"'{filename}' produced no chunks")

    document_id = str(uuid.uuid4())
    vectors = embed_texts(chunks)
    vector_store.store_chunks(document_id, filename, chunks, vectors)

    document = Document(
        id=document_id,
        filename=filename,
        chunk_count=len(chunks),
        chunking_strategy=strategy.value,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        character_count=len(text),
    )

    try:
        db.add(document)
        db.commit()
    except Exception:
        db.rollback()
        logger.exception("Metadata commit failed; removing stored vectors")
        vector_store.delete_document(document_id)
        raise

    logger.info("Ingested %s as %s (%d chunks)", filename, document_id, len(chunks))
    return document
