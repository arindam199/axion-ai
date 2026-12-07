"""End-to-end integration tests for FastAPI endpoints powered by DocMind Local AI."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.store import WorkspaceStore, store


@pytest.fixture(autouse=True)
def isolated_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Redirect document/session storage per test for strict isolation."""
    test_store = WorkspaceStore(
        metadata_path=tmp_path / "documents.json",
        sessions_path=tmp_path / "sessions.json",
        uploads_dir=tmp_path / "uploads",
    )
    monkeypatch.setattr("app.main.store", test_store)
    monkeypatch.setattr("app.local_ai_engine.store", test_store)
    monkeypatch.setattr(store, "_documents", test_store._documents)
    monkeypatch.setattr(store, "_sessions", test_store._sessions)
    yield test_store


def _upload_sample_resume(client: TestClient) -> str:
    content = (
        "# Jane Doe\n"
        "Experience: Senior Python & FastAPI Engineer at Acme AI (2024-2026).\n"
        "Built a RAG (Retrieval-Augmented Generation) QA platform reducing lookup latency by 45%.\n"
        "Designed an automated document classifier using Scikit-learn and Docker.\n"
        "Skills: Python, FastAPI, Scikit-learn, PostgreSQL, Docker, PyTorch.\n"
        "Education: B.Tech in Computer Science, CGPA 8.9.\n"
    ).encode("utf-8")
    resp = client.post(
        "/api/documents/upload",
        files=[("files", ("jane_resume.md", content, "text/markdown"))],
    )
    assert resp.status_code == 200
    payload = resp.json()
    assert len(payload) == 1
    assert payload[0]["doc_category_hint"] == "resume"
    assert "Python" in payload[0]["detected_skills"]
    assert "45%" in payload[0]["detected_metrics"]
    return payload[0]["id"]


def _upload_sample_study_notes(client: TestClient) -> str:
    content = (
        "# Gradient Descent\n"
        "Gradient Descent: An iterative optimization algorithm that minimizes a differentiable loss function by moving opposite the gradient.\n"
        "Learning Rate: A hyperparameter that controls the step size during parameter updates.\n"
        "# Regularization\n"
        "L2 Regularization prevents overfitting because it penalizes large weight magnitudes.\n"
        "Dropout randomly disables neurons during training to improve generalization.\n"
    ).encode("utf-8")
    resp = client.post(
        "/api/documents/upload",
        files=[("files", ("ml_study_notes.md", content, "text/markdown"))],
    )
    assert resp.status_code == 200
    payload = resp.json()
    assert payload[0]["doc_category_hint"] == "study_material"
    return payload[0]["id"]


def test_health_model_lab_and_document_lifecycle() -> None:
    client = TestClient(app)

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["engine_mode"] == "local_ml"

    lab = client.get("/api/model-lab")
    assert lab.status_code == 200
    assert lab.json()["requires_external_api"] is False

    intent_pred = client.post("/api/model-lab/predict-intent", params={"q": "prepare notes from pdf"})
    assert intent_pred.status_code == 200
    assert intent_pred.json()["intent"] == "prepare_notes"

    doc_id = _upload_sample_resume(client)

    detail = client.get(f"/api/documents/{doc_id}")
    assert detail.status_code == 200
    assert detail.json()["intelligence"]["doc_category_hint"] == "resume"
    assert "FastAPI" in detail.json()["intelligence"]["detected_skills"]

    search = client.get(f"/api/documents/{doc_id}/search", params={"q": "latency RAG"})
    assert search.status_code == 200
    assert "45%" in search.json()[0]["text"]

    deleted = client.delete(f"/api/documents/{doc_id}")
    assert deleted.status_code == 200
    assert client.get("/api/documents").json() == []


def test_unsupported_upload_rejected() -> None:
    client = TestClient(app)
    resp = client.post(
        "/api/documents/upload",
        files=[("files", ("malware.exe", b"MZ...", "application/octet-stream"))],
    )
    assert resp.status_code == 400
    assert "Unsupported file type" in resp.json()["detail"]


def test_local_ai_query_stream_questions_notes_and_coach_end_to_end() -> None:
    client = TestClient(app)
    resume_id = _upload_sample_resume(client)
    study_id = _upload_sample_study_notes(client)

    # 1. Local AI Query (JSON + Table + SSE stream)
    q_res = client.post(
        "/api/query",
        json={"doc_ids": [resume_id], "query": "What latency reduction was achieved?"},
    )
    assert q_res.status_code == 200
    assert q_res.json()["mode"] == "local_ai"
    assert "45%" in q_res.json()["answer"]

    table_res = client.post(
        "/api/query",
        json={"doc_ids": [resume_id], "query": "Extract all skills in a table", "output_style": "table"},
    )
    assert table_res.status_code == 200
    assert "| Category | Detected Skills |" in table_res.json()["answer"]

    with client.stream(
        "POST",
        "/api/query/stream",
        json={"doc_ids": [study_id], "query": "Summarize this document"},
    ) as stream_resp:
        assert stream_resp.status_code == 200
        raw = "".join(stream_resp.iter_text())
        assert "event: meta" in raw
        assert "event: delta" in raw
        assert "event: done" in raw
        assert "Gradient Descent" in raw

    # 2. Prepare Questions (MCQs, True/False, Interview, Mixed)
    qbank_resp = client.post(
        "/api/questions/prepare",
        json={"doc_ids": [study_id], "question_type": "mixed", "difficulty": "mixed", "count": 4},
    )
    assert qbank_resp.status_code == 200
    questions = qbank_resp.json()["result"]["questions"]
    assert len(questions) == 4
    mcq = next(q for q in questions if q["question_type"] == "mcq")
    assert len(mcq["options"]) == 4
    assert mcq["correct_answer"] in mcq["options"]

    # 3. Prepare Notes & Flashcards
    notes_resp = client.post(
        "/api/notes/prepare",
        json={"doc_ids": [study_id], "style": "comprehensive"},
    )
    assert notes_resp.status_code == 200
    notes = notes_resp.json()["result"]
    assert notes["overview"]
    assert notes["sections"]
    assert notes["flashcards"]

    resume_notes = client.post(
        "/api/notes/prepare",
        json={"doc_ids": [resume_id], "style": "resume_brief"},
    )
    assert resume_notes.status_code == 200
    assert any("Technical Stack" in s["heading"] for s in resume_notes.json()["result"]["sections"])

    # 4. Interactive Coach Start + Skip + Answer Evaluation
    c_start = client.post(
        "/api/coach/start",
        json={"doc_ids": [resume_id], "persona": "interviewer", "difficulty": "adaptive"},
    )
    assert c_start.status_code == 200
    session_id = c_start.json()["session_id"]
    assert c_start.json()["turn_number"] == 1
    assert c_start.json()["question"]["question"]

    c_skip = client.post("/api/coach/skip", json={"session_id": session_id})
    assert c_skip.status_code == 200
    assert c_skip.json()["turn_number"] == 2

    c_ans = client.post(
        "/api/coach/answer",
        json={
            "session_id": session_id,
            "user_answer": "I built the RAG QA platform with Python and FastAPI, optimizing indexing to cut latency by 45%.",
        },
    )
    assert c_ans.status_code == 200
    eval_data = c_ans.json()["evaluation"]
    assert 0 <= eval_data["score"] <= 10
    assert eval_data["next_question"] is not None
    assert c_ans.json()["turn_number"] == 3


def test_business_report_detection_and_executive_brief() -> None:
    client = TestClient(app)
    report_bytes = (
        "# Q4 Compliance & Operations Report\n"
        "Executive Summary: Revenue increased by 18% in Q4 2026 across enterprise accounts.\n"
        "All teams must complete the security audit deliverable before December 15, 2026.\n"
        "SLA (Service Level Agreement): Guarantees 99.9% uptime for production workloads.\n"
    ).encode("utf-8")
    up = client.post(
        "/api/documents/upload",
        files=[("files", ("q4_compliance_report.md", report_bytes, "text/markdown"))],
    )
    assert up.status_code == 200
    summary = up.json()[0]
    assert summary["doc_category_hint"] == "business_report"
    assert summary["requirement_count"] >= 1
    assert "18%" in summary["detected_metrics"]

    brief = client.post(
        "/api/notes/prepare",
        json={"doc_ids": [summary["id"]], "style": "executive_brief"},
    )
    assert brief.status_code == 200
    headings = [s["heading"] for s in brief.json()["result"]["sections"]]
    assert "Requirements, Rules & Action Items" in headings


def test_interview_question_query_produces_rich_multi_question_response() -> None:
    client = TestClient(app)
    resume_id = _upload_sample_resume(client)

    res = client.post(
        "/api/query",
        json={
            "doc_ids": [resume_id],
            "query": "what question will be asked in the interview based on my resume",
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["detected_intent"] == "prepare_questions"
    assert body["intent_confidence"] >= 0.55
    assert "Q1." in body["answer"]
    assert "Q5." in body["answer"]
    assert "How to Answer" in body["answer"]
    assert len(body["answer"]) > 600

    # Also verify general Q&A produces rich structured breakdown
    qa = client.post(
        "/api/query",
        json={"doc_ids": [resume_id], "query": "what did the candidate achieve with the RAG QA platform?"},
    )
    assert qa.status_code == 200
    assert "Direct Answer" in qa.json()["answer"]
    assert "Detailed Breakdown from Document" in qa.json()["answer"]
    assert "45%" in qa.json()["answer"]
