"""Tests for PIET corpus cleaning, filtering, and chunking."""

from pathlib import Path

from piet_rag.config import ChunkingConfig, FilteringConfig
from piet_rag.ingest import (
    IngestStats,
    _doc_stem_key,
    _passes_quality_filter,
    alpha_ratio,
    chunk_markdown,
    chunk_plain_text,
)


def test_chunk_markdown_preserves_heading_context() -> None:
    md = (
        "# PIET Departments\n\n"
        "General intro text about PIET.\n\n"
        "## CSE Department\n\n"
        "B.Tech CSE is NBA accredited with 300 seats.\n\n"
        "### AI & ML\n\n"
        "Specialized labs for machine learning and data science."
    )
    cfg = ChunkingConfig(chunk_size_chars=180, chunk_overlap_chars=30, min_chunk_chars=20)
    chunks = chunk_markdown(md, "PIET Departments", "curated_markdown", cfg)
    assert len(chunks) >= 3
    assert any("CSE Department" in c and "NBA accredited" in c for c in chunks)
    assert any("AI & ML" in c and "machine learning" in c for c in chunks)


def test_chunk_plain_text_splits_with_header() -> None:
    para = " ".join(["PIET Panipat offers B.Tech and MBA programs."] * 25)
    cfg = ChunkingConfig(chunk_size_chars=300, chunk_overlap_chars=40, min_chunk_chars=30)
    chunks = chunk_plain_text(para, "Admissions", "admissions_fees", cfg)
    assert len(chunks) > 1
    assert all(c.startswith("[Admissions | admissions_fees]\n") for c in chunks)


def test_quality_filter_drops_pii_low_alpha_and_excluded_category() -> None:
    flt = FilteringConfig(excluded_categories={"student_records"}, min_text_chars=20, min_alpha_ratio=0.4)
    stats = IngestStats()

    assert not _passes_quality_filter("Valid text long enough to pass.", "List", "student_records", flt, stats)
    assert not _passes_quality_filter("Valid text long enough to pass.", "John_Biodata.pdf", "general_doc", flt, stats)
    assert not _passes_quality_filter("12345 67890 !@#$% ^&*()", "Numbers", "general_doc", flt, stats)
    assert _passes_quality_filter("Panipat Institute of Engineering and Technology", "About", "overview", flt, stats)
    assert stats.dropped_category == 1
    assert stats.dropped_pii == 1
    assert stats.dropped_low_alpha == 1


def test_doc_stem_dedup_key_matches_docx_variants() -> None:
    assert _doc_stem_key("10_-IT_syllabus.docx") == _doc_stem_key("10_-IT_syllabus_docx.docx.txt")
    assert alpha_ratio("abc 123") == 0.5


def test_curated_2026_27_ingestion_and_pii_filter(tmp_path):
    import json
    from piet_rag.config import load_config
    from piet_rag.ingest import load_and_chunk_corpus

    ds = tmp_path / "piet_dataset"
    cur = ds / "curated_2026_27"
    cur.mkdir(parents=True)
    records = [
        {
            "id": "fee_fact_1",
            "source_type": "domain_qa",
            "title": "B.Tech Fee 2026-27",
            "text": "PIET B.Tech CSE 2026-27 annual total fee is Rs. 1,45,000 including Rs. 1,10,000 tuition.",
            "category": "fees_2026_27",
            "source": "https://www.piet.co.in/fees",
            "academic_year": "2026-27",
            "course": "B.Tech",
            "branch": "CSE",
            "semester": "Annual",
            "last_verified": "2026-12-03",
            "is_curated": True,
        },
        {
            "id": "fee_qa_1",
            "source_type": "domain_qa",
            "instruction": "What is B.Tech CSE fee for 2026-27 at PIET?",
            "output": "For 2026-27, B.Tech CSE total annual fee at PIET is Rs. 1,45,000.",
            "category": "fees_2026_27",
            "source": "https://www.piet.co.in/fees",
            "academic_year": "2026-27",
            "course": "B.Tech",
            "branch": "CSE",
            "semester": "Annual",
            "last_verified": "2026-12-03",
            "is_curated": True,
        },
        {
            "id": "pii_should_drop",
            "source_type": "domain_qa",
            "title": "Student Resume Biodata 2026",
            "text": "Personal student resume biodata record that must be dropped by the PII filter.",
            "category": "general",
            "source": "internal",
            "academic_year": "2026-27",
            "course": "All",
            "branch": "All",
            "semester": "All",
            "last_verified": "2026-12-03",
            "is_curated": True,
        },
    ]
    (cur / "fees.jsonl").write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir()
    cfg_path = cfg_dir / "rag.yaml"
    cfg_path.write_text(
        "paths:\n  dataset_root: ./piet_dataset\n  index_dir: ./data\nsources:\n  curated_2026_27_jsonl:\n    - curated_2026_27/fees.jsonl\n",
        encoding="utf-8",
    )

    chunks, stats = load_and_chunk_corpus(load_config(cfg_path))
    assert len(chunks) == 2
    assert stats.dropped_pii == 1
    assert all(c.is_curated for c in chunks)
    assert any("2026-27" in c.text and "1,45,000" in c.text for c in chunks)
