"""Document upload and listing endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.models.database import Document, get_db
from app.schemas import DocumentSummary, UploadResponse
from app.services import vector_store
from app.services.chunking import ChunkingStrategy
from app.services.extraction import EmptyDocumentError, UnsupportedFileTypeError
from app.services.ingestion import NoChunksError, ingest_document

router = APIRouter(prefix="/documents", tags=["documents"])

MAX_UPLOAD_BYTES = 20 * 1024 * 1024


@router.post("/upload", response_model=UploadResponse, status_code=status.HTTP_201_CREATED)
async def upload_document(
    file: UploadFile = File(..., description="A .pdf or .txt file"),
    strategy: ChunkingStrategy = Query(
        ChunkingStrategy.RECURSIVE,
        description="Chunking strategy to use for this document",
    ),
    chunk_size: int | None = Query(None, ge=50, le=2000),
    chunk_overlap: int | None = Query(None, ge=0, le=500),
    db: Session = Depends(get_db),
) -> UploadResponse:
    """Extract, chunk, embed and store an uploaded document."""
    settings = get_settings()
    size = chunk_size or settings.chunk_size_words
    overlap = chunk_overlap if chunk_overlap is not None else settings.chunk_overlap_words

    if overlap >= size:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="chunk_overlap must be smaller than chunk_size",
        )

    data = await file.read()
    if not data:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty"
        )
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"File exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit",
        )

    try:
        document = ingest_document(
            db=db,
            filename=file.filename or "upload",
            data=data,
            strategy=strategy,
            chunk_size=size,
            chunk_overlap=overlap,
        )
    except UnsupportedFileTypeError as exc:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, detail=str(exc)
        ) from exc
    except (EmptyDocumentError, NoChunksError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)
        ) from exc

    return UploadResponse(
        document_id=document.id,
        filename=document.filename,
        chunk_count=document.chunk_count,
        chunking_strategy=ChunkingStrategy(document.chunking_strategy),
        chunk_size=document.chunk_size,
        chunk_overlap=document.chunk_overlap,
        character_count=document.character_count,
    )


@router.get("", response_model=list[DocumentSummary])
def list_documents(db: Session = Depends(get_db)) -> list[Document]:
    """List ingested documents, newest first."""
    stmt = select(Document).order_by(Document.uploaded_at.desc())
    return list(db.scalars(stmt).all())


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(document_id: str, db: Session = Depends(get_db)) -> None:
    """
    Remove a document from both stores.

    Qdrant is cleared first. If that fails the metadata row survives and the
    document can be deleted again; the reverse order would leave unreachable
    chunks behind with no record pointing at them.
    """
    document = db.get(Document, document_id)
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No document with id '{document_id}'",
        )

    vector_store.delete_document(document_id)
    db.delete(document)
    db.commit()
