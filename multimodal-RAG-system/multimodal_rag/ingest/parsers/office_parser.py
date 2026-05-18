"""Office document parser (docx, pptx)."""

from __future__ import annotations

import hashlib
from pathlib import Path

from multimodal_rag.ingest.parsers._base import BaseParser
from multimodal_rag.schemas import Chunk, Document, Modality

_OFFICE_EXTENSIONS = {".docx", ".pptx"}


class OfficeParser(BaseParser):
    def supported_extensions(self) -> list[str]:
        return list(_OFFICE_EXTENSIONS)

    def can_parse(self, path: Path) -> bool:
        return path.suffix.lower() in _OFFICE_EXTENSIONS

    def parse(self, path: Path) -> tuple[Document, list[Chunk]]:
        file_bytes = path.read_bytes()
        doc_id = hashlib.sha256(file_bytes).hexdigest()[:16]
        suffix = path.suffix.lower()

        if suffix == ".docx":
            return self._parse_docx(path, doc_id, file_bytes)
        elif suffix == ".pptx":
            return self._parse_pptx(path, doc_id, file_bytes)
        else:
            raise ValueError(f"Unsupported extension: {suffix}")

    def _parse_docx(
        self, path: Path, doc_id: str, file_bytes: bytes
    ) -> tuple[Document, list[Chunk]]:
        from docx import Document as DocxDocument

        doc = DocxDocument(path)
        title = doc.core_properties.title or path.stem

        document = Document(
            id=doc_id, path=str(path), title=title, file_type="docx", num_pages=1
        )

        chunks: list[Chunk] = []
        heading_path: list[str] = []
        section = ""

        for i, para in enumerate(doc.paragraphs):
            text = para.text.strip()
            if not text:
                continue

            style_name = para.style.name if para.style else ""
            if "Heading" in style_name:
                heading_path.append(text)
                section = text

            chunks.append(
                Chunk(
                    document_id=doc_id,
                    document_path=str(path),
                    document_title=title,
                    modality=Modality.TEXT,
                    content_text=text,
                    page_number=1,
                    reading_order_index=i,
                    parent_section=section,
                    parent_heading_path=list(heading_path),
                )
            )

        for chunk in chunks:
            chunk.compute_id()

        return document, chunks

    def _parse_pptx(
        self, path: Path, doc_id: str, file_bytes: bytes
    ) -> tuple[Document, list[Chunk]]:
        from pptx import Presentation

        prs = Presentation(path)
        title = path.stem

        document = Document(
            id=doc_id,
            path=str(path),
            title=title,
            file_type="pptx",
            num_pages=len(prs.slides),
        )

        chunks: list[Chunk] = []
        order = 0

        for slide_idx, slide in enumerate(prs.slides):
            slide_num = slide_idx + 1
            for shape in slide.shapes:
                if shape.has_text_frame:
                    text = shape.text_frame.text.strip()
                    if text:
                        chunks.append(
                            Chunk(
                                document_id=doc_id,
                                document_path=str(path),
                                document_title=title,
                                modality=Modality.TEXT,
                                content_text=text,
                                page_number=slide_num,
                                reading_order_index=order,
                            )
                        )
                        order += 1

        for chunk in chunks:
            chunk.compute_id()

        return document, chunks
