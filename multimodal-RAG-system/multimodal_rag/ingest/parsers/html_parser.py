"""HTML/Markdown parser."""

from __future__ import annotations

import hashlib
from pathlib import Path

from multimodal_rag.ingest.parsers._base import BaseParser
from multimodal_rag.schemas import Chunk, Document, Modality

_HTML_EXTENSIONS = {".html", ".htm", ".md", ".markdown"}


class HTMLParser(BaseParser):
    def supported_extensions(self) -> list[str]:
        return list(_HTML_EXTENSIONS)

    def can_parse(self, path: Path) -> bool:
        return path.suffix.lower() in _HTML_EXTENSIONS

    def parse(self, path: Path) -> tuple[Document, list[Chunk]]:
        file_bytes = path.read_bytes()
        doc_id = hashlib.sha256(file_bytes).hexdigest()[:16]
        text = file_bytes.decode("utf-8", errors="replace")

        suffix = path.suffix.lower()
        if suffix in (".html", ".htm"):
            from bs4 import BeautifulSoup

            soup = BeautifulSoup(text, "html.parser")
            title = soup.title.string if soup.title else path.stem
            # Extract text blocks from major elements
            chunks = self._parse_html(soup, doc_id, path, title)
        else:
            title = path.stem
            chunks = [
                Chunk(
                    document_id=doc_id,
                    document_path=str(path),
                    document_title=title,
                    modality=Modality.TEXT,
                    content_text=text,
                    page_number=1,
                    reading_order_index=0,
                )
            ]

        document = Document(
            id=doc_id, path=str(path), title=title, file_type=suffix.lstrip("."), num_pages=1
        )

        for i, chunk in enumerate(chunks):
            chunk.reading_order_index = i
            chunk.compute_id()

        return document, chunks

    def _parse_html(
        self, soup, doc_id: str, path: Path, title: str  # type: ignore[type-arg]
    ) -> list[Chunk]:
        """Extract text blocks preserving heading hierarchy."""
        from bs4 import Tag

        chunks: list[Chunk] = []
        heading_path: list[str] = []
        current_section = ""

        for element in soup.find_all(["h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "td"]):
            if not isinstance(element, Tag):
                continue
            text = element.get_text(strip=True)
            if not text or len(text) < 3:
                continue

            tag = element.name
            if tag and tag.startswith("h") and len(tag) == 2:
                level = int(tag[1])
                heading_path = heading_path[: level - 1] + [text]
                current_section = text

            chunks.append(
                Chunk(
                    document_id=doc_id,
                    document_path=str(path),
                    document_title=title,
                    modality=Modality.TEXT,
                    content_text=text,
                    page_number=1,
                    parent_section=current_section,
                    parent_heading_path=list(heading_path),
                )
            )

        return chunks
