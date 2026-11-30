"""Tests for text extraction and whitespace handling."""

from __future__ import annotations

import pytest

from app.services.extraction import (
    EmptyDocumentError,
    UnsupportedFileTypeError,
    extract_text,
    normalise_whitespace,
)


class TestFileTypes:
    def test_reads_a_text_file(self):
        text = extract_text("notes.txt", b"Hello there.")
        assert text == "Hello there."

    def test_extension_matching_ignores_case(self):
        assert extract_text("NOTES.TXT", b"Upper case name.") == "Upper case name."

    def test_uses_the_last_dot_in_the_name(self):
        # "my.report.txt" must be read as .txt, not .report.txt
        assert extract_text("my.report.txt", b"Fine.") == "Fine."

    def test_rejects_an_unsupported_extension(self):
        with pytest.raises(UnsupportedFileTypeError) as exc:
            extract_text("notes.docx", b"anything")
        assert ".docx" in str(exc.value)

    def test_rejects_a_name_with_no_extension(self):
        with pytest.raises(UnsupportedFileTypeError):
            extract_text("README", b"anything")

    def test_rejects_a_file_with_no_usable_text(self):
        with pytest.raises(EmptyDocumentError):
            extract_text("blank.txt", b"   \n\n   \t  ")

    def test_undecodable_bytes_do_not_crash(self):
        # errors="replace" keeps a mis-encoded file readable rather than
        # failing the whole upload.
        text = extract_text("odd.txt", b"caf\xe9 time")
        assert "time" in text


class TestWhitespace:
    def test_collapses_runs_of_spaces(self):
        assert normalise_whitespace("too    many     spaces") == "too many spaces"

    def test_preserves_paragraph_breaks(self):
        result = normalise_whitespace("First   para.\n\nSecond    para.")
        assert result == "First para.\n\nSecond para."

    def test_collapses_single_newlines_inside_a_paragraph(self):
        result = normalise_whitespace("a line\nwrapped here")
        assert result == "a line wrapped here"

    def test_drops_empty_paragraphs(self):
        result = normalise_whitespace("One.\n\n\n\n\n\nTwo.")
        assert result == "One.\n\nTwo."

    def test_empty_input_gives_empty_output(self):
        assert normalise_whitespace("") == ""
        assert normalise_whitespace("  \n \n ") == ""
