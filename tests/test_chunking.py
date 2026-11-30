"""
Tests for the two chunking strategies.

The property test at the bottom is the one that caught a real bug: the
recursive strategy carried overlap words into a new chunk without checking
whether the next piece still fit beside them, producing chunks larger than
the limit.
"""

from __future__ import annotations

import random

import pytest

from app.services.chunking import (
    ChunkingStrategy,
    chunk_fixed,
    chunk_recursive,
    chunk_text,
)


class TestFixed:
    def test_splits_at_the_requested_size(self):
        text = " ".join(str(n) for n in range(100))
        chunks = chunk_fixed(text, chunk_size=40, overlap=0)
        assert [len(c.split()) for c in chunks] == [40, 40, 20]

    def test_consecutive_chunks_share_the_overlap(self):
        text = " ".join(str(n) for n in range(100))
        chunks = chunk_fixed(text, chunk_size=40, overlap=10)
        first_tail = chunks[0].split()[-10:]
        second_head = chunks[1].split()[:10]
        assert first_tail == second_head

    def test_short_text_is_a_single_chunk(self):
        chunks = chunk_fixed("only a few words here", chunk_size=40, overlap=10)
        assert chunks == ["only a few words here"]

    def test_empty_text_yields_nothing(self):
        assert chunk_fixed("", chunk_size=40, overlap=10) == []
        assert chunk_fixed("   \n  ", chunk_size=40, overlap=10) == []

    def test_overlap_must_be_smaller_than_chunk_size(self):
        with pytest.raises(ValueError):
            chunk_fixed("a b c", chunk_size=10, overlap=10)


class TestRecursive:
    def test_keeps_a_small_paragraph_whole(self):
        text = "First paragraph here.\n\nSecond paragraph here."
        chunks = chunk_recursive(text, chunk_size=50, overlap=5)
        assert len(chunks) == 1
        assert "First paragraph" in chunks[0]
        assert "Second paragraph" in chunks[0]

    def test_splits_an_oversized_paragraph_on_sentences(self):
        sentence = "This sentence has exactly eight words in it. "
        chunks = chunk_recursive(sentence * 10, chunk_size=20, overlap=0)
        assert len(chunks) > 1
        # Sentence boundaries are respected, so punctuation stays attached.
        assert all(chunk.strip().endswith(".") for chunk in chunks)

    def test_hard_cuts_a_single_oversized_sentence(self):
        # One sentence, no boundary to split on, longer than the limit.
        text = " ".join(["word"] * 100)
        chunks = chunk_recursive(text, chunk_size=30, overlap=0)
        assert len(chunks) > 1
        assert all(len(c.split()) <= 30 for c in chunks)

    def test_empty_text_yields_nothing(self):
        assert chunk_recursive("", chunk_size=40, overlap=10) == []
        assert chunk_recursive("\n\n  \n\n", chunk_size=40, overlap=10) == []

    def test_overlap_must_be_smaller_than_chunk_size(self):
        with pytest.raises(ValueError):
            chunk_recursive("a b c", chunk_size=10, overlap=10)


class TestDispatcher:
    def test_selects_the_requested_strategy(self):
        text = " ".join(str(n) for n in range(100))
        fixed = chunk_text(text, ChunkingStrategy.FIXED, 40, 10)
        recursive = chunk_text(text, ChunkingStrategy.RECURSIVE, 40, 10)
        assert fixed == chunk_fixed(text, 40, 10)
        assert recursive == chunk_recursive(text, 40, 10)


def _random_document(rng: random.Random) -> str:
    """Build a document with varied paragraph and sentence lengths."""
    paragraphs = []
    for _ in range(rng.randint(1, 6)):
        sentences = [
            " ".join(["word"] * rng.randint(1, 40)) + "."
            for _ in range(rng.randint(1, 5))
        ]
        paragraphs.append(" ".join(sentences))
    return "\n\n".join(paragraphs)


@pytest.mark.parametrize("strategy", list(ChunkingStrategy))
def test_no_chunk_ever_exceeds_the_limit(strategy):
    """
    Across many random documents, no chunk may be larger than chunk_size.

    This is the regression test for the overlap bug. Before the fix, the
    recursive strategy produced a 45-word chunk against a 40-word limit.
    """
    rng = random.Random(1234)
    violations = []

    for _ in range(300):
        size = rng.randint(10, 80)
        overlap = rng.randint(0, size - 1)
        document = _random_document(rng)

        for chunk in chunk_text(document, strategy, size, overlap):
            length = len(chunk.split())
            if length > size:
                violations.append((strategy.value, size, overlap, length))

    assert violations == [], f"{len(violations)} oversized chunks: {violations[:3]}"


@pytest.mark.parametrize("strategy", list(ChunkingStrategy))
def test_no_words_are_lost(strategy):
    """
    Every word of the source must appear in the output.

    Overlap means words can repeat, so this checks the set of words rather
    than the sequence. It would catch a chunker that silently drops a tail.
    """
    text = "\n\n".join(
        f"Paragraph {index} has several distinctive words such as alpha{index} "
        f"and beta{index} inside it."
        for index in range(8)
    )
    joined = " ".join(chunk_text(text, strategy, 25, 5))
    for word in text.split():
        assert word in joined
