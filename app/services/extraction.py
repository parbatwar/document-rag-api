"""Extract plain text from uploaded documents."""

from __future__ import annotations

import io

from pypdf import PdfReader

SUPPORTED_EXTENSIONS: set[str] = {".pdf", ".txt"}


class UnsupportedFileTypeError(ValueError):
    """Raised when a file is neither a PDF nor a plain text file."""


class EmptyDocumentError(ValueError):
    """Raised when a document yields no usable text."""


def _extract_pdf(data: bytes) -> str:
    """Pull text out of every page of a PDF."""
    reader = PdfReader(io.BytesIO(data))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(pages)


def _extract_txt(data: bytes) -> str:
    """Decode a plain text file, replacing any undecodable bytes."""
    return data.decode("utf-8", errors="replace")


def normalise_whitespace(text: str) -> str:
    """Collapse runs of whitespace while keeping paragraph breaks intact."""
    paragraphs = [" ".join(block.split()) for block in text.split("\n\n")]
    return "\n\n".join(p for p in paragraphs if p)


def extract_text(filename: str, data: bytes) -> str:
    """
    Return the plain text of a .pdf or .txt file.

    Raises UnsupportedFileTypeError for other extensions and EmptyDocumentError
    when the file parses but contains no text, which happens with scanned PDFs
    that hold images rather than a text layer.
    """
    suffix = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""

    if suffix not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileTypeError(
            f"Unsupported file type '{suffix or filename}'. "
            f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    raw = _extract_pdf(data) if suffix == ".pdf" else _extract_txt(data)
    text = normalise_whitespace(raw)

    if not text:
        raise EmptyDocumentError(
            f"No text could be extracted from '{filename}'. "
            "If this is a scanned PDF it would need OCR, which is out of scope."
        )

    return text
