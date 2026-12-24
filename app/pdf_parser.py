"""Hardened PDF text extraction handling empty, corrupt, encrypted, and scanned PDFs."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from app.schemas import ResumeLine


class PDFValidationError(ValueError):
    """Raised when an uploaded PDF cannot be safely or usefully parsed."""


@dataclass
class ExtractedPDF:
    text: str
    lines: list[ResumeLine]
    page_count: int
    image_count: int
    char_count: int


def normalize_whitespace(text: str) -> str:
    """Collapse internal horizontal whitespace while keeping single spaces."""
    return re.sub(r"\s+", " ", text).strip()


def extract_lines(text: str) -> list[ResumeLine]:
    """Split extracted text into clean, 1-indexed non-empty lines."""
    lines: list[ResumeLine] = []
    idx = 1
    for raw in text.splitlines():
        cleaned = re.sub(r"[ \t]+", " ", raw).strip()
        if not cleaned:
            continue
        lines.append(ResumeLine(line_number=idx, text=cleaned))
        idx += 1
    return lines


def extract_text_from_pdf(
    pdf_bytes: bytes,
    max_size_bytes: int = 5 * 1024 * 1024,
) -> ExtractedPDF:
    """Extract and validate text from raw PDF bytes.

    Rejects:
    - Empty payloads
    - Oversized files
    - Non-PDF headers or corrupted PDF structures
    - Encrypted PDFs requiring a password
    - Scanned/image-only PDFs (no extractable text)
    - Blank PDFs with insufficient text
    """
    if not pdf_bytes:
        raise PDFValidationError("The uploaded PDF file is empty (0 bytes).")

    if len(pdf_bytes) > max_size_bytes:
        limit_mb = max_size_bytes / (1024 * 1024)
        raise PDFValidationError(
            f"PDF exceeds the maximum allowed size of {limit_mb:.1f} MB."
        )

    if not pdf_bytes.lstrip().startswith(b"%PDF-"):
        raise PDFValidationError(
            "Invalid file format: uploaded file does not have a valid PDF header."
        )

    try:
        reader = PdfReader(io.BytesIO(pdf_bytes), strict=False)
    except (PdfReadError, Exception) as exc:
        raise PDFValidationError(
            f"Corrupted or unreadable PDF file: {exc}"
        ) from exc

    if reader.is_encrypted:
        # Try empty password (some PDFs are restricted but unpassworded)
        try:
            decrypted = reader.decrypt("")
            if decrypted == 0:
                raise PDFValidationError(
                    "The PDF is password-protected. Please upload an unlocked PDF."
                )
        except PDFValidationError:
            raise
        except Exception as exc:
            raise PDFValidationError(
                "The PDF is encrypted and cannot be decrypted automatically."
            ) from exc

    page_count = len(reader.pages)
    if page_count == 0:
        raise PDFValidationError("The PDF contains zero pages.")

    page_texts: list[str] = []
    image_count = 0
    for page in reader.pages:
        try:
            page_text = page.extract_text() or ""
        except Exception:
            page_text = ""
        page_texts.append(page_text)
        try:
            image_count += len(getattr(page, "images", []))
        except Exception:
            pass

    full_text = "\n".join(page_texts).replace("\x00", "")
    # Normalize odd line breaks from PDF engines
    full_text = full_text.replace("\r\n", "\n").replace("\r", "\n")
    alnum_chars = len(re.findall(r"[A-Za-z0-9]", full_text))

    if alnum_chars < 25:
        if image_count > 0:
            raise PDFValidationError(
                "This appears to be a scanned or image-only PDF "
                f"({page_count} page(s), {image_count} image(s), almost no embedded text). "
                "Please export a text-selectable PDF or run OCR first."
            )
        raise PDFValidationError(
            "The PDF contains no readable text (blank or unsupported font encoding). "
            "Please upload a text-based PDF resume."
        )

    lines = extract_lines(full_text)
    normalized_text = "\n".join(line.text for line in lines)
    return ExtractedPDF(
        text=normalized_text,
        lines=lines,
        page_count=page_count,
        image_count=image_count,
        char_count=len(normalized_text),
    )
