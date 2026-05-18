"""Example: Querying Medical Records with Multimodal RAG.

Demonstrates ingesting clinical documents with lab results tables
and diagnostic imaging references, then querying for patient data.

NOTE: This uses synthetic data only. Never use real patient data
without proper HIPAA/privacy safeguards.

Run:
    python examples/medical_records.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import fitz

from multimodal_rag.config import IngestConfig
from multimodal_rag.index.hybrid import BM25Index
from multimodal_rag.index.memory_store import MemoryStore
from multimodal_rag.ingest.pipeline import IngestPipeline
from multimodal_rag.retrieve.retriever import HybridRetriever
from multimodal_rag.schemas import Query
from tests.mock_embedders import MockTextEmbedder, MockVisualEmbedder


def create_sample_record(path: Path) -> None:
    """Create a synthetic clinical document PDF."""
    doc = fitz.open()

    p1 = doc.new_page(width=612, height=792)
    p1.insert_text(
        (72, 72),
        "PATIENT DISCHARGE SUMMARY (SYNTHETIC DATA)\n\n"
        "Patient: Jane Doe (MRN: 000-00-0000)\n"
        "DOB: 01/15/1975  |  Age: 49  |  Sex: Female\n"
        "Admission: 03/10/2024  |  Discharge: 03/15/2024\n"
        "Attending: Dr. Smith, Internal Medicine\n\n"
        "CHIEF COMPLAINT\n"
        "Chest pain and shortness of breath for 2 days.\n\n"
        "HISTORY OF PRESENT ILLNESS\n"
        "49-year-old female with history of hypertension and\n"
        "hyperlipidemia presenting with substernal chest pressure\n"
        "radiating to left arm, onset 2 days prior to admission.\n"
        "Pain worsened with exertion, partially relieved with rest.\n"
        "Associated symptoms: dyspnea on exertion, mild diaphoresis.\n"
        "No syncope, palpitations, or leg swelling.\n\n"
        "PAST MEDICAL HISTORY\n"
        "  - Hypertension (diagnosed 2015)\n"
        "  - Hyperlipidemia (diagnosed 2018)\n"
        "  - Type 2 Diabetes Mellitus (diagnosed 2020)\n"
        "  - Family history: father with MI at age 55\n\n"
        "MEDICATIONS ON ADMISSION\n"
        "  - Lisinopril 20 mg daily\n"
        "  - Atorvastatin 40 mg daily\n"
        "  - Metformin 1000 mg twice daily\n"
        "  - Aspirin 81 mg daily\n",
        fontsize=10,
    )

    p2 = doc.new_page(width=612, height=792)
    p2.insert_text(
        (72, 72),
        "LABORATORY RESULTS\n\n"
        "  Test                  Result       Reference Range\n"
        "  --------------------------------------------------------\n"
        "  Troponin I            0.15 ng/mL   < 0.04 ng/mL  [HIGH]\n"
        "  BNP                   450 pg/mL    < 100 pg/mL   [HIGH]\n"
        "  Total Cholesterol     245 mg/dL    < 200 mg/dL   [HIGH]\n"
        "  LDL                   165 mg/dL    < 100 mg/dL   [HIGH]\n"
        "  HDL                   38 mg/dL     > 50 mg/dL    [LOW]\n"
        "  HbA1c                 7.8%         < 5.7%        [HIGH]\n"
        "  Creatinine            0.9 mg/dL    0.6-1.2 mg/dL\n"
        "  eGFR                  85 mL/min    > 60 mL/min\n"
        "  --------------------------------------------------------\n\n"
        "IMAGING\n\n"
        "  Chest X-Ray (03/10): Mild cardiomegaly. No pulmonary\n"
        "  edema or pleural effusion.\n\n"
        "  Echocardiogram (03/11): EF 45% (mildly reduced).\n"
        "  Mild mitral regurgitation. No pericardial effusion.\n\n"
        "  [Figure 1: 12-lead ECG showing ST depression in leads\n"
        "  V4-V6 consistent with lateral wall ischemia]\n\n"
        "DISCHARGE DIAGNOSIS\n"
        "  1. Non-ST elevation myocardial infarction (NSTEMI)\n"
        "  2. Uncontrolled type 2 diabetes mellitus\n"
        "  3. Hyperlipidemia, undertreated\n\n"
        "DISCHARGE MEDICATIONS\n"
        "  - Aspirin 81 mg daily\n"
        "  - Clopidogrel 75 mg daily (12 months)\n"
        "  - Atorvastatin 80 mg daily (increased)\n"
        "  - Metoprolol succinate 50 mg daily (new)\n"
        "  - Lisinopril 20 mg daily\n"
        "  - Metformin 1000 mg twice daily\n",
        fontsize=10,
    )

    doc.save(str(path))
    doc.close()
    print(f"[+] Created synthetic medical record: {path}")


def main() -> None:
    print("=" * 60)
    print("  Multimodal RAG: Medical Record Q&A (Synthetic Data)")
    print("=" * 60)

    with tempfile.TemporaryDirectory() as tmpdir:
        pdf_path = Path(tmpdir) / "discharge_summary.pdf"
        create_sample_record(pdf_path)

        pipeline = IngestPipeline(config=IngestConfig(chunk_size=256, chunk_overlap=32))
        document, chunks = pipeline.ingest(pdf_path)
        for c in chunks:
            c.compute_id()

        text_emb = MockTextEmbedder(dim=64)
        vis_emb = MockVisualEmbedder(dim=64)
        text_emb.embed_chunks(chunks)
        vis_emb.embed_chunks(chunks)

        store = MemoryStore()
        store.upsert(chunks)
        bm25 = BM25Index()
        bm25.build(chunks)

        retriever = HybridRetriever(
            store=store, text_embedder=text_emb,
            visual_embedder=vis_emb, bm25_index=bm25,
        )

        queries = [
            "What was the troponin level?",
            "What is the discharge diagnosis?",
            "What medications were added at discharge?",
            "What did the echocardiogram show?",
        ]

        for q in queries:
            results = retriever.retrieve(Query(text=q, top_k=5))
            print(f"\nQ: {q}")
            for rank, (chunk, score) in enumerate(results[:3], 1):
                preview = chunk.content_text[:90].replace("\n", " ")
                print(f"  [{rank}] {score:.4f} | {preview}...")

    print("\n  Done.")


if __name__ == "__main__":
    main()
