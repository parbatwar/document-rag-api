"""
Two selectable strategies for splitting a document into chunks.

fixed      - cut every N words, repeating the last M words into the next chunk.
recursive  - split on paragraph breaks first, then sentences, packing pieces
             together until adding another would exceed the size limit.

Both return chunks of roughly the same target size. They differ in whether
they respect the document's own structure.
"""

from __future__ import annotations

import re
from enum import Enum


class ChunkingStrategy(str, Enum):
    """Strategies the caller can choose between when ingesting a document."""

    FIXED = "fixed"
    RECURSIVE = "recursive"


# Splits after . ! or ? when followed by whitespace. Good enough for prose;
# it will split "Dr. Smith" incorrectly, which is noted in the README.
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")


def chunk_fixed(text: str, chunk_size: int, overlap: int) -> list[str]:
    """
    Split into fixed word counts, with the tail of each chunk repeated.

    The step between chunk starts is (chunk_size - overlap), so consecutive
    chunks share `overlap` words. This keeps an idea that straddles a boundary
    whole in at least one chunk.
    """
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    words = text.split()
    if not words:
        return []

    step = chunk_size - overlap
    chunks: list[str] = []

    for start in range(0, len(words), step):
        window = words[start : start + chunk_size]
        if not window:
            break
        chunks.append(" ".join(window))
        if start + chunk_size >= len(words):
            break

    return chunks


def _split_oversized(piece: str, chunk_size: int) -> list[str]:
    """Break a too-large paragraph on sentence boundaries, then hard-cut."""
    sentences = _SENTENCE_BOUNDARY.split(piece)
    parts: list[str] = []
    current: list[str] = []

    for sentence in sentences:
        if len(current) + len(sentence.split()) > chunk_size and current:
            parts.append(" ".join(current))
            current = []
        current.extend(sentence.split())

    if current:
        parts.append(" ".join(current))

    # A single sentence longer than chunk_size still needs cutting.
    final: list[str] = []
    for part in parts:
        words = part.split()
        if len(words) <= chunk_size:
            final.append(part)
        else:
            final.extend(
                " ".join(words[i : i + chunk_size])
                for i in range(0, len(words), chunk_size)
            )
    return final


def chunk_recursive(text: str, chunk_size: int, overlap: int) -> list[str]:
    """
    Split on natural boundaries, packing paragraphs up to the size limit.

    Paragraphs are kept whole where possible. A paragraph larger than
    chunk_size falls back to sentence splitting. Overlap is applied by
    carrying the tail words of each finished chunk into the next.
    """
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    paragraphs = [p for p in (block.strip() for block in text.split("\n\n")) if p]
    if not paragraphs:
        return []

    pieces: list[str] = []
    for paragraph in paragraphs:
        if len(paragraph.split()) > chunk_size:
            pieces.extend(_split_oversized(paragraph, chunk_size))
        else:
            pieces.append(paragraph)

    chunks: list[str] = []
    current: list[str] = []

    for piece in pieces:
        piece_words = piece.split()
        if current and len(current) + len(piece_words) > chunk_size:
            chunks.append(" ".join(current))
            # Carry the tail forward, but only if the next piece still fits
            # alongside it. Otherwise the overlap would push the new chunk
            # past chunk_size.
            tail = current[-overlap:] if overlap else []
            current = tail if len(tail) + len(piece_words) <= chunk_size else []
        current.extend(piece_words)

    if current:
        chunks.append(" ".join(current))

    return chunks


def chunk_text(
    text: str,
    strategy: ChunkingStrategy,
    chunk_size: int,
    overlap: int,
) -> list[str]:
    """Dispatch to the chosen strategy."""
    if strategy is ChunkingStrategy.FIXED:
        return chunk_fixed(text, chunk_size, overlap)
    return chunk_recursive(text, chunk_size, overlap)
