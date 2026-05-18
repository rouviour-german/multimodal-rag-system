"""Shared test fixtures."""

from __future__ import annotations

import io
from pathlib import Path

import pytest


FIXTURES_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture
def fixtures_dir() -> Path:
    return FIXTURES_DIR


@pytest.fixture
def sample_pdf_path(tmp_path: Path) -> Path:
    """Create a minimal PDF with text and an image for testing."""
    import fitz

    doc = fitz.open()

    # Page 1: text content
    page1 = doc.new_page(width=612, height=792)
    page1.insert_text(
        (72, 72),
        "Quarterly Financial Report Q3 2024",
        fontsize=18,
        fontname="helv",
    )
    page1.insert_text(
        (72, 120),
        "Revenue grew 15% year-over-year to $4.2 billion, driven by strong "
        "performance in the cloud services division. Operating margins expanded "
        "by 200 basis points to 28.5%, reflecting improved cost discipline and "
        "favorable product mix. The company repurchased $500 million of shares "
        "during the quarter.",
        fontsize=11,
        fontname="helv",
    )
    page1.insert_text(
        (72, 200),
        "Key Highlights",
        fontsize=14,
        fontname="helv",
    )
    page1.insert_text(
        (72, 230),
        "Cloud revenue reached $1.8 billion, up 32% from the prior year period. "
        "The company added 2,400 new enterprise customers during Q3, bringing the "
        "total customer base to over 45,000. Annual recurring revenue (ARR) crossed "
        "the $7 billion milestone for the first time.",
        fontsize=11,
        fontname="helv",
    )

    # Page 2: more text + an embedded image
    page2 = doc.new_page(width=612, height=792)
    page2.insert_text(
        (72, 72),
        "Figure 1: Revenue Growth Trend",
        fontsize=14,
        fontname="helv",
    )

    # Create a simple test image (red rectangle) and embed it
    from PIL import Image

    img = Image.new("RGB", (200, 150), color=(200, 50, 50))
    img_buf = io.BytesIO()
    img.save(img_buf, format="PNG")
    img_bytes = img_buf.getvalue()

    rect = fitz.Rect(72, 100, 350, 350)
    page2.insert_image(rect, stream=img_bytes)

    page2.insert_text(
        (72, 380),
        "The chart above shows consistent quarterly revenue growth over the past "
        "eight quarters. Growth acceleration in Q3 was primarily driven by new "
        "product launches and expansion within existing accounts.",
        fontsize=11,
        fontname="helv",
    )

    # Page 3: table-like text
    page3 = doc.new_page(width=612, height=792)
    page3.insert_text(
        (72, 72),
        "Financial Summary",
        fontsize=14,
        fontname="helv",
    )
    page3.insert_text(
        (72, 110),
        "Metric          Q3 2024    Q2 2024    Q3 2023\n"
        "Revenue         $4.2B      $3.9B      $3.7B\n"
        "Net Income      $890M      $820M      $750M\n"
        "EPS             $2.15      $1.98      $1.82\n"
        "Free Cash Flow  $1.1B      $0.95B     $0.88B",
        fontsize=10,
        fontname="cour",
    )
    page3.insert_text(
        (72, 250),
        "Looking ahead, management reaffirmed full-year guidance of $16.5-17.0 "
        "billion in revenue and expects continued margin expansion.",
        fontsize=11,
        fontname="helv",
    )

    out_path = tmp_path / "sample_financial_report.pdf"
    doc.save(str(out_path))
    doc.close()

    return out_path


@pytest.fixture
def sample_image_path(tmp_path: Path) -> Path:
    """Create a sample PNG image for testing."""
    from PIL import Image

    img = Image.new("RGB", (400, 300), color=(30, 100, 200))
    out_path = tmp_path / "sample_chart.png"
    img.save(str(out_path), format="PNG")
    return out_path


@pytest.fixture
def sample_html_path(tmp_path: Path) -> Path:
    """Create a sample HTML file for testing."""
    html = """<!DOCTYPE html>
<html>
<head><title>Test Document</title></head>
<body>
<h1>Introduction</h1>
<p>This is a test document about multimodal retrieval systems.</p>
<h2>Background</h2>
<p>Traditional RAG systems only handle text, losing information from images and tables.</p>
<h2>Methods</h2>
<p>We propose a unified index that treats all modalities equally.</p>
</body>
</html>"""
    out_path = tmp_path / "sample.html"
    out_path.write_text(html)
    return out_path
