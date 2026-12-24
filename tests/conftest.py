"""Shared pytest fixtures for AxiomForge tests."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from fpdf import FPDF

from app.rag import CareerRAGStore


@pytest.fixture
def sample_resume_text() -> str:
    path = Path(__file__).resolve().parent.parent / "samples" / "sample_resume.txt"
    return path.read_text(encoding="utf-8")


@pytest.fixture
def sample_jd_text() -> str:
    path = Path(__file__).resolve().parent.parent / "samples" / "sample_internship.txt"
    return path.read_text(encoding="utf-8")


@pytest.fixture
def sample_resume_pdf_bytes(sample_resume_text: str) -> bytes:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=10)
    for line in sample_resume_text.splitlines():
        safe = line.encode("latin-1", "replace").decode("latin-1")
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(
            pdf.epw,
            5,
            safe if safe.strip() else " ",
            new_x="LMARGIN",
            new_y="NEXT",
        )
    return bytes(pdf.output())


@pytest.fixture
def blank_pdf_bytes() -> bytes:
    pdf = FPDF()
    pdf.add_page()
    return bytes(pdf.output())


@pytest.fixture
def image_only_pdf_bytes() -> bytes:
    """Create a minimal scanned/image-only PDF containing a raster image and zero text."""
    import struct
    import zlib

    # Build a tiny 2x2 white RGB PNG in pure stdlib (no Pillow dependency needed)
    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    raw_rows = b"\x00" + b"\xff\xff\xff" * 2 + b"\x00" + b"\xff\xff\xff" * 2
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 2, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw_rows))
        + chunk(b"IEND", b"")
    )
    pdf = FPDF()
    pdf.add_page()
    pdf.image(io.BytesIO(png_bytes), x=10, y=10, w=50, h=50)
    return bytes(pdf.output())


@pytest.fixture
def memory_rag() -> CareerRAGStore:
    return CareerRAGStore(in_memory=True, embedding_backend="local_hash")
