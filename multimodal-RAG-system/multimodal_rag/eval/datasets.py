"""Dataset loaders for RAG evaluation benchmarks.

Supported formats:
- **DocVQA** — Visual question answering on document images.
- **MMLongBench-Doc** — Multi-modal long-document QA.
- **Internal** — Simple JSON format for custom evaluation sets.

All loaders produce a homogeneous list of ``EvalSample`` dataclass instances so
the harness can consume them uniformly.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class EvalSample:
    """One evaluation example — the common currency across all datasets."""

    question: str
    expected_answer: str
    document_path: str
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# DocVQA
# ---------------------------------------------------------------------------


class DocVQADataset:
    """Load a DocVQA-style dataset.

    Expected directory layout::

        root/
          annotations.json   # or val.json / test.json
          images/
            <image_id>.png

    The annotations file should contain a list of entries, each with at least:
    ``question``, ``answers`` (list[str]), and ``image`` (filename).
    """

    def __init__(self, root: str | Path, split: str = "val") -> None:
        self.root = Path(root)
        self.split = split

    def load(self) -> list[EvalSample]:
        """Parse annotations and return ``EvalSample`` list."""
        # Try common annotation file names
        candidates = [
            self.root / f"{self.split}.json",
            self.root / "annotations.json",
            self.root / f"{self.split}_v1.0.json",
        ]
        ann_path: Path | None = None
        for c in candidates:
            if c.exists():
                ann_path = c
                break
        if ann_path is None:
            raise FileNotFoundError(
                f"No annotation file found in {self.root} for split '{self.split}'. "
                f"Tried: {[str(c) for c in candidates]}"
            )

        raw = json.loads(ann_path.read_text(encoding="utf-8"))

        # DocVQA wraps entries under a "data" key in some versions
        entries: list[dict[str, Any]] = raw if isinstance(raw, list) else raw.get("data", [])

        samples: list[EvalSample] = []
        for entry in entries:
            question = entry.get("question", "")
            # answers can be a list; take the first as the canonical answer
            answers = entry.get("answers", [])
            expected = answers[0] if answers else entry.get("answer", "")
            image_name = entry.get("image", "")
            image_path = str(self.root / "images" / image_name)

            samples.append(
                EvalSample(
                    question=question,
                    expected_answer=expected,
                    document_path=image_path,
                    metadata={
                        "dataset": "docvqa",
                        "split": self.split,
                        "all_answers": answers,
                        "image_name": image_name,
                        "question_id": entry.get("questionId", entry.get("question_id", "")),
                    },
                )
            )
        return samples


# ---------------------------------------------------------------------------
# MMLongBench-Doc
# ---------------------------------------------------------------------------


class MMLongBenchDataset:
    """Load MMLongBench-Doc evaluation data.

    Expected directory layout::

        root/
          questions.json
          documents/
            <document_id>/
              page_<N>.png

    ``questions.json`` is a list of dicts with keys: ``question``, ``answer``,
    ``document`` (id), ``page`` (1-based page number).
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def load(self) -> list[EvalSample]:
        """Parse questions and return ``EvalSample`` list."""
        candidates = [
            self.root / "questions.json",
            self.root / "test.json",
            self.root / "data.json",
        ]
        q_path: Path | None = None
        for c in candidates:
            if c.exists():
                q_path = c
                break
        if q_path is None:
            raise FileNotFoundError(
                f"No questions file found in {self.root}. "
                f"Tried: {[str(c) for c in candidates]}"
            )

        raw = json.loads(q_path.read_text(encoding="utf-8"))
        entries: list[dict[str, Any]] = raw if isinstance(raw, list) else raw.get("data", [])

        samples: list[EvalSample] = []
        for entry in entries:
            doc_id = entry.get("document", entry.get("doc_id", ""))
            page = entry.get("page", 1)
            doc_dir = self.root / "documents" / str(doc_id)
            doc_path = str(doc_dir / f"page_{page}.png")

            samples.append(
                EvalSample(
                    question=entry.get("question", ""),
                    expected_answer=entry.get("answer", ""),
                    document_path=doc_path,
                    metadata={
                        "dataset": "mmlongbench",
                        "document_id": doc_id,
                        "page": page,
                        "question_id": entry.get("question_id", entry.get("id", "")),
                    },
                )
            )
        return samples


# ---------------------------------------------------------------------------
# Internal / custom JSON dataset
# ---------------------------------------------------------------------------


class InternalDataset:
    """Load a custom evaluation set from a simple JSON file.

    Expected JSON schema::

        [
          {
            "question": "...",
            "expected_answer": "...",
            "document_path": "...",
            "relevant_chunk_ids": ["id1", "id2"]   // optional
          },
          ...
        ]
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def load(self) -> list[EvalSample]:
        """Parse the JSON file and return ``EvalSample`` list."""
        if not self.path.exists():
            raise FileNotFoundError(f"Eval dataset not found: {self.path}")

        raw = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raise ValueError(
                f"Expected a JSON array at top level in {self.path}, "
                f"got {type(raw).__name__}"
            )

        samples: list[EvalSample] = []
        for entry in raw:
            samples.append(
                EvalSample(
                    question=entry["question"],
                    expected_answer=entry["expected_answer"],
                    document_path=entry.get("document_path", ""),
                    metadata={
                        "dataset": "internal",
                        "relevant_chunk_ids": entry.get("relevant_chunk_ids", []),
                    },
                )
            )
        return samples
