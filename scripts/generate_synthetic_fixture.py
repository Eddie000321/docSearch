#!/usr/bin/env python3
"""Generate the repository's deterministic, fictional PDF test fixture."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from reportlab.lib.colors import HexColor, white
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = REPOSITORY_ROOT / "tests" / "data" / "synthetic-evidence.pdf"

PAGES = (
    (
        "Synthetic Operations Handbook",
        "SYNTHETIC TEST FIXTURE - no real person or organization",
        "Incident Response",
        "The fictional Northstar Lab records each incident with a case identifier, "
        "severity, owner role, and review date. The API should return evidence snippets "
        "with a document identifier, source page, relevance score, and matched text.",
        "Verification",
        "A successful review confirms that every cited statement can be traced to this "
        "synthetic handbook. No customer records, employment history, or contact details "
        "belong in repository fixtures.",
    ),
    (
        "Retention and Recovery",
        "SYNTHETIC TEST FIXTURE - fictional operational policy",
        "Retention",
        "Fictional case records are retained for thirty days in this example. A scheduled "
        "job removes expired records and writes a count-only audit event.",
        "Recovery",
        "If the local vector index and metadata disagree, the prototype must stop rather "
        "than silently serving mismatched evidence. Production recovery requires an atomic "
        "storage design that is outside this local demonstration.",
    ),
)


def _draw_wrapped_text(
    pdf: canvas.Canvas,
    text: str,
    x: float,
    y: float,
    max_chars: int = 88,
) -> float:
    words = text.split()
    lines: list[str] = []
    current: list[str] = []
    for word in words:
        candidate = " ".join([*current, word])
        if current and len(candidate) > max_chars:
            lines.append(" ".join(current))
            current = [word]
        else:
            current.append(word)
    if current:
        lines.append(" ".join(current))

    pdf.setFont("Helvetica", 10.5)
    pdf.setFillColor(HexColor("#263238"))
    for line in lines:
        pdf.drawString(x, y, line)
        y -= 15
    return y


def generate_pdf(output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    pdf = canvas.Canvas(
        str(output),
        pagesize=letter,
        pageCompression=0,
        invariant=1,
    )
    pdf.setTitle("Synthetic Evidence Fixture")
    pdf.setAuthor("Evidence DocSearch test suite")
    width, height = letter

    for page_number, page in enumerate(PAGES, start=1):
        title, subtitle, heading_one, body_one, heading_two, body_two = page
        pdf.setFillColor(white)
        pdf.rect(0, 0, width, height, fill=1, stroke=0)
        pdf.setFillColor(HexColor("#123B4A"))
        pdf.rect(0, height - 94, width, 94, fill=1, stroke=0)
        pdf.setFillColor(HexColor("#FFFFFF"))
        pdf.setFont("Helvetica-Bold", 19)
        pdf.drawString(54, height - 54, title)
        pdf.setFont("Helvetica", 9)
        pdf.drawString(54, height - 74, subtitle)

        y = height - 136
        for heading, body in ((heading_one, body_one), (heading_two, body_two)):
            pdf.setFillColor(HexColor("#0B7285"))
            pdf.setFont("Helvetica-Bold", 13)
            pdf.drawString(54, y, heading)
            y = _draw_wrapped_text(pdf, body, 54, y - 23) - 24

        pdf.setStrokeColor(HexColor("#A7C7CE"))
        pdf.line(54, 54, width - 54, 54)
        pdf.setFillColor(HexColor("#607D86"))
        pdf.setFont("Helvetica", 8)
        pdf.drawString(54, 38, "Evidence DocSearch - synthetic fixture")
        pdf.drawRightString(width - 54, 38, f"Page {page_number} of {len(PAGES)}")
        pdf.showPage()

    pdf.save()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    if args.check:
        if not args.output.exists():
            raise SystemExit(f"Missing fixture: {args.output}")
        with tempfile.TemporaryDirectory() as temp_dir:
            candidate = Path(temp_dir) / args.output.name
            generate_pdf(candidate)
            if candidate.read_bytes() != args.output.read_bytes():
                raise SystemExit(
                    "Synthetic fixture is stale; rerun scripts/generate_synthetic_fixture.py"
                )
        relative_output = args.output.relative_to(REPOSITORY_ROOT)
        print(f"Synthetic fixture is reproducible: {relative_output}")
        return 0

    generate_pdf(args.output)
    print(f"Generated {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
