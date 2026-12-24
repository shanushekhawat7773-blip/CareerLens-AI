"""Unit tests for hardened PDF parsing."""

from __future__ import annotations

import pytest

from app.pdf_parser import PDFValidationError, extract_text_from_pdf


def test_valid_resume_pdf(sample_resume_pdf_bytes: bytes) -> None:
    res = extract_text_from_pdf(sample_resume_pdf_bytes)
    assert res.page_count == 1
    assert res.char_count > 200
    assert len(res.lines) > 10
    assert "Maya Lin" in res.text
    assert res.lines[0].line_number == 1


def test_empty_bytes_rejected() -> None:
    with pytest.raises(PDFValidationError, match="empty"):
        extract_text_from_pdf(b"")


def test_non_pdf_header_rejected() -> None:
    with pytest.raises(PDFValidationError, match="PDF header"):
        extract_text_from_pdf(b"NOT A PDF FILE CONTENT HERE")


def test_corrupt_pdf_rejected() -> None:
    with pytest.raises(PDFValidationError, match="Corrupted|unreadable|no readable|zero pages"):
        extract_text_from_pdf(b"%PDF-1.4\n%%corrupt-garbage-bytes")


def test_blank_pdf_rejected(blank_pdf_bytes: bytes) -> None:
    with pytest.raises(PDFValidationError, match="no readable text"):
        extract_text_from_pdf(blank_pdf_bytes)


def test_scanned_image_only_pdf_rejected(image_only_pdf_bytes: bytes) -> None:
    with pytest.raises(PDFValidationError, match="scanned or image-only"):
        extract_text_from_pdf(image_only_pdf_bytes)


def test_oversized_pdf_rejected(sample_resume_pdf_bytes: bytes) -> None:
    with pytest.raises(PDFValidationError, match="maximum allowed size"):
        extract_text_from_pdf(sample_resume_pdf_bytes, max_size_bytes=100)
