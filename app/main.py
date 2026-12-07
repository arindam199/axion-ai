"""FastAPI application for DocMind AI — powered 100% by custom local ML & NLP models."""

from __future__ import annotations

import re
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import List

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.config import (
    AVAILABLE_MODELS,
    EXTENSION_MIME_MAP,
    MAX_UPLOAD_BYTES,
    MAX_UPLOAD_MB,
    STATIC_DIR,
    UPLOADS_DIR,
    settings,
)
from app.doc_processor import (
    chunk_sections,
    detect_mime_type,
    extract_document_content,
    search_chunks,
)
from app.local_ai_engine import local_ai_engine
from app.ml_models import ml_suite
from app.nlp_extractor import extract_knowledge
from app.schemas import (
    CoachAnswerRequest,
    CoachAnswerResponse,
    CoachSkipRequest,
    CoachStartRequest,
    CoachTurnResponse,
    DocumentRecord,
    DocumentSummary,
    PrepareNotesRequest,
    PrepareQuestionsRequest,
    QueryRequest,
    QueryResponse,
    RetrievedChunk,
    SettingsStatusResponse,
    SettingsUpdateRequest,
    TrainExampleRequest,
)
from app.store import store

def _reprocess_stored_documents() -> None:
    """Refresh extracted text/chunks/detections for persisted documents after parser upgrades."""
    for summary in store.list_summaries():
        doc = store.get_document(summary.id)
        if not doc:
            continue
        stored_path = Path(doc.stored_path)
        if not stored_path.exists():
            continue
        try:
            full_text, sections, page_count = extract_document_content(stored_path, doc.mime_type)
            chunks = chunk_sections(doc.id, sections)
            cat, conf, prob_map = ml_suite.predict_document_category(doc.filename, full_text, doc.mime_type)
            doc.full_text = full_text
            doc.chunks = chunks
            doc.page_count = page_count
            doc.word_count = len(full_text.split()) if full_text else 0
            doc.char_count = len(full_text)
            doc.doc_category_hint = cat
            doc.category_confidence = conf
            doc.category_probabilities = prob_map
            kg = extract_knowledge([doc])
            doc.detected_skills = kg.all_skills[:20]
            doc.detected_topics = kg.keyphrases[:12]
            doc.detected_metrics = [m[0] for m in kg.metrics[:10]]
            doc.detected_dates = kg.key_dates[:12]
            doc.definition_count = len(kg.definitions)
            doc.requirement_count = len(kg.requirements_and_actions)
            store.update_document(doc)
        except Exception:
            continue


@asynccontextmanager
async def _lifespan(_: FastAPI):
    _reprocess_stored_documents()
    yield


app = FastAPI(
    title="AxiomDocs",
    description="Self-contained Local AI Document Intelligence Studio for universal document analysis, Q&A, structured notes, question generation, and interactive coaching.",
    version="2.0.0",
    lifespan=_lifespan,
)

if Path("static").is_dir():
    app.mount("/static", StaticFiles(directory="static"), name="static")
elif STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _safe_filename(name: str) -> str:
    base = Path(name or "document.txt").name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    return cleaned or "document.txt"


def _to_summary(doc: DocumentRecord) -> DocumentSummary:
    return DocumentSummary(
        id=doc.id,
        filename=doc.filename,
        extension=doc.extension,
        mime_type=doc.mime_type,
        size_bytes=doc.size_bytes,
        page_count=doc.page_count,
        word_count=doc.word_count,
        char_count=doc.char_count,
        chunk_count=len(doc.chunks),
        doc_category_hint=doc.doc_category_hint,
        category_confidence=doc.category_confidence,
        detected_skills=doc.detected_skills,
        detected_topics=doc.detected_topics,
        detected_metrics=doc.detected_metrics,
        detected_dates=doc.detected_dates,
        definition_count=doc.definition_count,
        requirement_count=doc.requirement_count,
        extracted_preview=doc.extracted_preview,
        created_at=doc.created_at,
    )


def _settings_snapshot() -> SettingsStatusResponse:
    return SettingsStatusResponse(
        engine_mode="local_ml",
        engine_label="AxiomDocs Local AI Engine (Offline · Zero External APIs)",
        default_model=settings.default_model,
        available_models=list(AVAILABLE_MODELS.values()),
    )


@app.get("/", include_in_schema=False)
async def serve_index() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend assets not found.")
    return FileResponse(str(index_path))


@app.get("/api/health")
async def health() -> dict:
    return {
        "status": "ok",
        "engine_mode": "local_ml",
        "default_model": settings.default_model,
        "document_count": len(store.list_summaries()),
    }


@app.get("/api/settings", response_model=SettingsStatusResponse)
async def get_settings() -> SettingsStatusResponse:
    return _settings_snapshot()


@app.post("/api/settings", response_model=SettingsStatusResponse)
async def update_settings(payload: SettingsUpdateRequest) -> SettingsStatusResponse:
    if payload.default_model is not None:
        try:
            settings.set_default_model(payload.default_model)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _settings_snapshot()


@app.get("/api/model-lab")
async def get_model_lab() -> dict:
    return ml_suite.diagnostics()


@app.post("/api/model-lab/train")
async def train_model_lab(payload: TrainExampleRequest) -> dict:
    try:
        if payload.target == "intent":
            diag = ml_suite.add_intent_example(payload.text, payload.label)
        else:
            diag = ml_suite.add_doc_example(payload.text, payload.label)
        return {"ok": True, "diagnostics": diag}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/model-lab/predict-intent")
async def predict_intent(q: str = Query(..., min_length=1)) -> dict:
    intent, conf, probs = ml_suite.predict_query_intent(q)
    return {"query": q, "intent": intent, "confidence": conf, "probabilities": probs}


@app.get("/api/documents", response_model=List[DocumentSummary])
async def list_documents() -> List[DocumentSummary]:
    return store.list_summaries()


@app.post("/api/documents/upload", response_model=List[DocumentSummary])
async def upload_documents(files: List[UploadFile] = File(...)) -> List[DocumentSummary]:
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    settings.ensure_dirs()
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    uploaded_summaries: List[DocumentSummary] = []

    for upload in files:
        original_name = Path(upload.filename or "document.txt").name
        ext = Path(original_name).suffix.lower()
        if ext not in EXTENSION_MIME_MAP:
            supported = ", ".join(sorted(EXTENSION_MIME_MAP.keys()))
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type '{ext or 'unknown'}' for '{original_name}'. Supported: {supported}",
            )

        raw = await upload.read()
        if not raw:
            raise HTTPException(status_code=400, detail=f"Uploaded file '{original_name}' is empty.")
        if len(raw) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=400,
                detail=f"'{original_name}' exceeds the {MAX_UPLOAD_MB} MB upload limit.",
            )

        doc_id = uuid.uuid4().hex[:12]
        safe_name = _safe_filename(original_name)
        stored_path = store.uploads_dir / f"{doc_id}_{safe_name}"
        stored_path.write_bytes(raw)

        mime_type = detect_mime_type(original_name, upload.content_type)
        try:
            full_text, sections, page_count = extract_document_content(stored_path, mime_type)
        except Exception as exc:
            stored_path.unlink(missing_ok=True)
            raise HTTPException(
                status_code=400,
                detail=f"Could not parse '{original_name}': {exc}",
            ) from exc

        chunks = chunk_sections(doc_id, sections)
        category, confidence, prob_map = ml_suite.predict_document_category(
            original_name, full_text, mime_type
        )
        preview = (
            full_text[:600].strip() + ("..." if len(full_text) > 600 else "")
            if full_text
            else f"[{mime_type}] Binary/image file uploaded (no plain text extracted)."
        )
        word_count = len(full_text.split()) if full_text else 0

        record = DocumentRecord(
            id=doc_id,
            filename=original_name,
            extension=ext,
            mime_type=mime_type,
            size_bytes=len(raw),
            page_count=page_count,
            word_count=word_count,
            char_count=len(full_text),
            doc_category_hint=category,
            category_confidence=confidence,
            category_probabilities=prob_map,
            extracted_preview=preview,
            full_text=full_text,
            chunks=chunks,
            stored_path=str(stored_path),
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        kg = extract_knowledge([record])
        record.detected_skills = kg.all_skills[:20]
        record.detected_topics = kg.keyphrases[:12]
        record.detected_metrics = [m[0] for m in kg.metrics[:10]]
        record.detected_dates = kg.key_dates[:12]
        record.definition_count = len(kg.definitions)
        record.requirement_count = len(kg.requirements_and_actions)

        store.add_document(record)
        uploaded_summaries.append(_to_summary(record))

    return uploaded_summaries


@app.get("/api/documents/{doc_id}")
async def get_document_detail(doc_id: str) -> dict:
    doc = store.get_document(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    return {
        "summary": _to_summary(doc).model_dump(),
        "intelligence": local_ai_engine.analyze_document(doc),
        "chunks": [c.model_dump() for c in doc.chunks[:80]],
        "total_chunks": len(doc.chunks),
    }


@app.get("/api/documents/{doc_id}/search", response_model=List[RetrievedChunk])
async def search_single_document(
    doc_id: str,
    q: str = Query(..., min_length=1),
    limit: int = Query(6, ge=1, le=20),
) -> List[RetrievedChunk]:
    doc = store.get_document(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    return search_chunks(q, [doc], top_k=limit)


@app.delete("/api/documents/{doc_id}")
async def delete_document(doc_id: str) -> dict:
    doc = store.delete_document(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"deleted": True, "id": doc_id}


def _resolve_docs_or_404(doc_ids: List[str]) -> List[DocumentRecord]:
    try:
        return store.get_documents(doc_ids)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/query", response_model=QueryResponse)
async def query_documents(payload: QueryRequest) -> QueryResponse:
    docs = _resolve_docs_or_404(payload.doc_ids)
    return local_ai_engine.query_documents(payload, docs)


@app.post("/api/query/stream")
async def stream_query_documents(payload: QueryRequest) -> StreamingResponse:
    docs = _resolve_docs_or_404(payload.doc_ids)
    return StreamingResponse(
        local_ai_engine.stream_query_documents(payload, docs),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/questions/prepare")
async def prepare_questions(payload: PrepareQuestionsRequest) -> JSONResponse:
    docs = _resolve_docs_or_404(payload.doc_ids)
    result, model = local_ai_engine.prepare_questions(payload, docs)
    return JSONResponse({"result": result.model_dump(), "model": model})


@app.post("/api/notes/prepare")
async def prepare_notes(payload: PrepareNotesRequest) -> JSONResponse:
    docs = _resolve_docs_or_404(payload.doc_ids)
    result, model = local_ai_engine.prepare_notes(payload, docs)
    return JSONResponse({"result": result.model_dump(), "model": model})


@app.post("/api/coach/start", response_model=CoachTurnResponse)
async def start_coach(payload: CoachStartRequest) -> CoachTurnResponse:
    docs = _resolve_docs_or_404(payload.doc_ids)
    session_id = uuid.uuid4().hex[:12]
    try:
        return local_ai_engine.start_coach_session(payload, docs, session_id=session_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/coach/answer", response_model=CoachAnswerResponse)
async def answer_coach(payload: CoachAnswerRequest) -> CoachAnswerResponse:
    session = store.get_coach_session(payload.session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Coaching session not found.")
    docs = _resolve_docs_or_404(session.doc_ids)
    return local_ai_engine.evaluate_coach_answer(payload, session, docs)


@app.post("/api/coach/skip", response_model=CoachTurnResponse)
async def skip_coach(payload: CoachSkipRequest) -> CoachTurnResponse:
    session = store.get_coach_session(payload.session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Coaching session not found.")
    docs = _resolve_docs_or_404(session.doc_ids)
    return local_ai_engine.skip_coach_question(payload, session, docs)
