"""
Turn text into vectors using a local sentence-transformers model.

The model is loaded once and reused. Loading takes a few seconds and about
90 MB of disk on first run; encoding afterwards is fast.

Vectors are L2-normalised, so a dot product between two of them equals their
cosine similarity. Qdrant is configured with the cosine metric to match.
"""

from __future__ import annotations

import logging
from functools import lru_cache

from sentence_transformers import SentenceTransformer

from app.config import get_settings

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:
    """Load the embedding model once per process."""
    settings = get_settings()
    logger.info("Loading embedding model %s", settings.embedding_model)
    return SentenceTransformer(settings.embedding_model)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """
    Embed a batch of texts, used when ingesting a document's chunks.

    Batching matters: encoding 50 chunks in one call is far quicker than
    50 separate calls, because the model processes them together.
    """
    if not texts:
        return []

    vectors = get_model().encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return [vector.tolist() for vector in vectors]


def embed_query(text: str) -> list[float]:
    """Embed a single search query with the same model used for documents."""
    return embed_texts([text])[0]
