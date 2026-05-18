"""Highlight rendering — render source pages with citation bboxes highlighted.

Given a citation with a page number and bounding box, render the source page
as a PNG with the relevant region highlighted. This is the "trust layer" —
it lets users see exactly where an answer came from.
"""

from __future__ import annotations

import io
import logging
from pathlib import Path

from multimodal_rag.schemas import BBox, Citation

logger = logging.getLogger(__name__)


def render_highlighted_page(
    document_path: str,
    page_number: int,
    bboxes: list[BBox],
    highlight_color: tuple[int, int, int, int] = (255, 255, 0, 80),
    border_color: tuple[int, int, int] = (255, 0, 0),
    border_width: int = 3,
    dpi: int = 150,
) -> bytes:
    """Render a PDF page with bounding boxes highlighted.

    Args:
        document_path: Path to the source PDF.
        page_number: 1-indexed page number.
        bboxes: List of bounding boxes to highlight.
        highlight_color: RGBA fill color for highlights.
        border_color: RGB border color.
        border_width: Border width in pixels.
        dpi: Resolution for page rendering.

    Returns:
        PNG image bytes of the highlighted page.
    """
    import fitz  # PyMuPDF

    doc = fitz.open(document_path)
    if page_number < 1 or page_number > len(doc):
        raise ValueError(f"Page {page_number} out of range (document has {len(doc)} pages)")

    page = doc[page_number - 1]  # 0-indexed

    # Render page to pixmap
    mat = fitz.Matrix(dpi / 72, dpi / 72)
    pix = page.get_pixmap(matrix=mat, alpha=False)

    # Convert to PIL for drawing
    from PIL import Image, ImageDraw

    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    draw = ImageDraw.Draw(img, "RGBA")

    # Scale factor from PDF points to pixels
    scale = dpi / 72.0

    for bbox in bboxes:
        # Convert PDF coordinates to pixel coordinates
        x0 = int(bbox.x0 * scale)
        y0 = int(bbox.y0 * scale)
        x1 = int(bbox.x1 * scale)
        y1 = int(bbox.y1 * scale)

        # Draw semi-transparent fill
        draw.rectangle([x0, y0, x1, y1], fill=highlight_color)
        # Draw border
        draw.rectangle(
            [x0, y0, x1, y1],
            outline=border_color + (255,),
            width=border_width,
        )

    doc.close()

    # Convert to PNG bytes
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def render_citation_highlight(
    citation: Citation,
    dpi: int = 150,
) -> bytes | None:
    """Render a highlighted page for a single citation.

    Returns PNG bytes, or None if the citation lacks bbox or document path.
    """
    if not citation.bbox or not citation.document_path:
        return None

    if not Path(citation.document_path).exists():
        logger.warning("Document not found: %s", citation.document_path)
        return None

    return render_highlighted_page(
        document_path=citation.document_path,
        page_number=citation.page_number,
        bboxes=[citation.bbox],
        dpi=dpi,
    )


def render_multi_citation_highlight(
    citations: list[Citation],
    document_path: str | None = None,
    page_number: int | None = None,
    dpi: int = 150,
) -> bytes | None:
    """Render multiple citation bboxes on a single page.

    If document_path and page_number are not provided, uses the first citation's values.
    Filters citations to only those on the same page.
    """
    if not citations:
        return None

    doc_path = document_path or citations[0].document_path
    page_num = page_number or citations[0].page_number

    if not doc_path or not Path(doc_path).exists():
        return None

    bboxes = [
        c.bbox
        for c in citations
        if c.bbox and c.document_path == doc_path and c.page_number == page_num
    ]

    if not bboxes:
        return None

    return render_highlighted_page(
        document_path=doc_path,
        page_number=page_num,
        bboxes=bboxes,
        dpi=dpi,
    )
