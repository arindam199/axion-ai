"""Unit tests for trained ML classifiers, NLP knowledge extractor, TextRank, and semantic grader."""

from __future__ import annotations

from pathlib import Path

from app.doc_processor import chunk_sections
from app.ml_models import LocalMLSuite
from app.nlp_extractor import extract_knowledge
from app.schemas import DocumentRecord


def test_ml_document_and_intent_classifiers(tmp_path: Path) -> None:
    suite = LocalMLSuite(bundle_path=tmp_path / "model.joblib")
    assert (tmp_path / "model.joblib").exists()

    cat_resume, conf_r, _ = suite.predict_document_category(
        "candidate_profile.pdf",
        "Work Experience: Backend Engineer using Python, FastAPI, Docker. Education: B.Tech CS, CGPA 8.7. Skills: SQL, PyTorch.",
    )
    assert cat_resume == "resume"
    assert conf_r > 0.35

    cat_study, conf_s, _ = suite.predict_document_category(
        "chapter3.pdf",
        "Theorem: Backpropagation computes loss gradients across neural network layers using the chain rule. Definition: Overfitting occurs when...",
    )
    assert cat_study == "study_material"
    assert conf_s > 0.35

    cat_biz, conf_b, _ = suite.predict_document_category(
        "q3_compliance_report.pdf",
        "Executive Summary: Quarterly audit findings, risk mitigation deliverables, stakeholders, and compliance timeline.",
    )
    assert cat_biz == "business_report"
    assert conf_b > 0.30

    intent_ask, _, _ = suite.predict_query_intent("ask me interview questions from my resume")
    assert intent_ask == "ask_user_questions"

    intent_notes, _, _ = suite.predict_query_intent("prepare study notes from this pdf")
    assert intent_notes == "prepare_notes"

    intent_q, _, _ = suite.predict_query_intent("prepare 10 mcq questions")
    assert intent_q == "prepare_questions"

    # Teach custom query example and verify retraining persists
    diag = suite.add_intent_example("grill me with oral questions on chapter 2", "ask_user_questions")
    assert diag["intent_classifier"]["training_samples"] > 60


def test_textrank_and_semantic_grader(tmp_path: Path) -> None:
    suite = LocalMLSuite(bundle_path=tmp_path / "model.joblib")
    sentences = [
        "Transformers replace recurrence with multi-head self-attention.",
        "Transformers replace recurrence with self-attention mechanisms.",
        "Positional encodings inject token order into embeddings.",
        "Gradient clipping prevents exploding gradients during training.",
        "Weather in spring is often mild.",
    ]
    picked = suite.textrank_mmr(sentences, top_k=3)
    assert len(picked) == 3

    score_hi, verdict_hi, strengths, missing, _ = suite.grade_answer(
        user_answer="Transformers use multi-head self-attention and positional encodings to model sequence order.",
        ideal_answer="Transformers replace recurrence with multi-head self-attention and use positional encodings.",
        what_to_cover=["self-attention", "positional encodings"],
    )
    assert score_hi >= 7
    assert verdict_hi in {"excellent", "good"}
    assert strengths
    assert not missing

    score_lo, verdict_lo, _, missing_lo, _ = suite.grade_answer(
        user_answer="I am not sure.",
        ideal_answer="Transformers replace recurrence with multi-head self-attention.",
        what_to_cover=["self-attention", "positional encodings"],
    )
    assert score_lo <= 3
    assert verdict_lo == "needs_work"
    assert len(missing_lo) == 2


def test_nlp_knowledge_extractor(tmp_path: Path) -> None:
    text = (
        "RAG (Retrieval-Augmented Generation): combines document retrieval with generation.\n"
        "Built a Python and FastAPI pipeline that reduced lookup latency by 45%.\n"
        "Skills: Python, FastAPI, Docker, PostgreSQL.\n"
    )
    sections = [("Overview", text)]
    chunks = chunk_sections("d1", sections)
    doc = DocumentRecord(
        id="d1",
        filename="resume.md",
        extension=".md",
        mime_type="text/markdown",
        size_bytes=len(text),
        page_count=1,
        word_count=len(text.split()),
        char_count=len(text),
        doc_category_hint="resume",
        extracted_preview=text,
        full_text=text,
        chunks=chunks,
        stored_path=str(tmp_path / "resume.md"),
        created_at="2026-12-07T00:00:00Z",
    )
    kg = extract_knowledge([doc])
    assert any(d.term == "RAG" for d in kg.definitions)
    assert "Python" in kg.all_skills
    assert "FastAPI" in kg.all_skills
    assert any(m[0] == "45%" for m in kg.metrics)
    assert kg.project_bullets
