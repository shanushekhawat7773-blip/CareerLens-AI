"""Generate fictional sample_resume.pdf from samples/sample_resume.txt using fpdf2."""

from __future__ import annotations

from pathlib import Path

from fpdf import FPDF

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_TXT = ROOT / "samples" / "sample_resume.txt"
SAMPLE_PDF = ROOT / "samples" / "sample_resume.pdf"


def render_text_to_pdf(text: str, output_path: Path) -> Path:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=14)
    pdf.add_page()
    pdf.set_font("Helvetica", size=10)

    lines = text.splitlines()
    for i, raw in enumerate(lines):
        # Replace unsupported Latin-1 characters cleanly
        safe = raw.encode("latin-1", "replace").decode("latin-1")
        if i == 0:
            pdf.set_font("Helvetica", "B", 16)
            pdf.cell(0, 9, safe, new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("Helvetica", size=10)
        elif safe.strip() in {
            "Education",
            "Technical Skills",
            "Experience",
            "Projects",
        }:
            pdf.ln(2)
            pdf.set_font("Helvetica", "B", 12)
            pdf.cell(0, 7, safe, new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("Helvetica", size=10)
        elif not safe.strip():
            pdf.ln(2)
        else:
            pdf.set_x(pdf.l_margin)
            pdf.multi_cell(pdf.epw, 5.2, safe, new_x="LMARGIN", new_y="NEXT")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(output_path))
    return output_path


def main() -> None:
    text = SAMPLE_TXT.read_text(encoding="utf-8")
    out = render_text_to_pdf(text, SAMPLE_PDF)
    print(f"Generated {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
