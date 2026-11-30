"""
Qdrant wrapper: stores chunk vectors and searches them.

One collection holds every chunk from every document. Each point carries the
chunk text and its document metadata in the payload, so a search returns
everything needed to build an answer without a second lookup.
"""

from __future__ import annotations

import logging
import uuid
from functools import lru_cache

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from app.config import get_settings

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_client() -> QdrantClient:
    """One client per process, reused across requests."""
    return QdrantClient(url=get_settings().qdrant_url)


def ensure_collection() -> None:
    """
    Create the collection if it does not exist yet.

    Called at startup. Safe to run repeatedly, which matters because the app
    may restart many times against the same Qdrant volume.
    """
    settings = get_settings()
    client = get_client()

    if client.collection_exists(settings.qdrant_collection):
        return

    logger.info("Creating Qdrant collection %s", settings.qdrant_collection)
    client.create_collection(
        collection_name=settings.qdrant_collection,
        vectors_config=VectorParams(
            size=settings.embedding_dimension,
            distance=Distance.COSINE,
        ),
    )


def store_chunks(
    document_id: str,
    filename: str,
    chunks: list[str],
    vectors: list[list[float]],
) -> int:
    """
    Write one point per chunk and return how many were stored.

    Point ids are random UUIDs; the document is identified by the payload
    field instead, so re-uploading a file never silently overwrites another.
    """
    if len(chunks) != len(vectors):
        raise ValueError("chunks and vectors must be the same length")

    settings = get_settings()
    points = [
        PointStruct(
            id=str(uuid.uuid4()),
            vector=vector,
            payload={
                "document_id": document_id,
                "filename": filename,
                "chunk_index": index,
                "text": chunk,
            },
        )
        for index, (chunk, vector) in enumerate(zip(chunks, vectors))
    ]

    get_client().upsert(
        collection_name=settings.qdrant_collection,
        points=points,
        wait=True,
    )
    return len(points)


def search(
    query_vector: list[float],
    top_k: int,
    document_id: str | None = None,
) -> list[dict]:
    """
    Return the closest chunks, optionally restricted to one document.

    The filter is applied inside Qdrant rather than by discarding results
    afterwards, so top_k still yields top_k matches from that document.
    """
    settings = get_settings()

    query_filter = None
    if document_id:
        query_filter = Filter(
            must=[
                FieldCondition(
                    key="document_id",
                    match=MatchValue(value=document_id),
                )
            ]
        )

    hits = get_client().query_points(
        collection_name=settings.qdrant_collection,
        query=query_vector,
        limit=top_k,
        query_filter=query_filter,
        with_payload=True,
    ).points

    results: list[dict] = []
    for hit in hits:
        payload = hit.payload
        if not payload:
            # with_payload=True should make this impossible, but a point
            # written by anything other than store_chunks would carry none,
            # and skipping it beats raising on a key that is not there.
            logger.warning("Skipping search hit %s with no payload", hit.id)
            continue
        results.append(
            {
                "score": hit.score,
                "text": payload["text"],
                "document_id": payload["document_id"],
                "filename": payload["filename"],
                "chunk_index": payload["chunk_index"],
            }
        )
    return results


def delete_document(document_id: str) -> None:
    """Remove every chunk belonging to one document."""
    settings = get_settings()
    get_client().delete(
        collection_name=settings.qdrant_collection,
        points_selector=Filter(
            must=[
                FieldCondition(
                    key="document_id",
                    match=MatchValue(value=document_id),
                )
            ]
        ),
        wait=True,
    )
