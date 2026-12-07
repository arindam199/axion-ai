"""Thread-safe JSON persistence for uploaded documents and interactive coaching sessions."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Dict, List, Optional

from app.config import DATA_DIR, METADATA_PATH, SESSIONS_PATH, UPLOADS_DIR
from app.schemas import CoachSessionRecord, DocumentRecord, DocumentSummary


class WorkspaceStore:
    """Stores document metadata, extracted chunks, and coaching sessions on disk."""

    def __init__(
        self,
        metadata_path: Path = METADATA_PATH,
        sessions_path: Path = SESSIONS_PATH,
        uploads_dir: Path = UPLOADS_DIR,
    ) -> None:
        self.metadata_path = metadata_path
        self.sessions_path = sessions_path
        self.uploads_dir = uploads_dir
        self._lock = threading.RLock()
        self._documents: Dict[str, DocumentRecord] = {}
        self._sessions: Dict[str, CoachSessionRecord] = {}
        self._ensure_storage()
        self._load()

    def _ensure_storage(self) -> None:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.metadata_path.parent.mkdir(parents=True, exist_ok=True)
        self.sessions_path.parent.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)

    def _load(self) -> None:
        with self._lock:
            if self.metadata_path.exists():
                raw = json.loads(self.metadata_path.read_text(encoding="utf-8") or "{}")
                self._documents = {
                    doc_id: DocumentRecord.model_validate(payload)
                    for doc_id, payload in raw.items()
                }
            if self.sessions_path.exists():
                raw_sessions = json.loads(self.sessions_path.read_text(encoding="utf-8") or "{}")
                self._sessions = {
                    sid: CoachSessionRecord.model_validate(payload)
                    for sid, payload in raw_sessions.items()
                }

    def _atomic_write(self, path: Path, payload: dict) -> None:
        tmp_path = path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_path, path)

    def _save_documents(self) -> None:
        serialized = {
            doc_id: doc.model_dump()
            for doc_id, doc in self._documents.items()
        }
        self._atomic_write(self.metadata_path, serialized)

    def _save_sessions(self) -> None:
        serialized = {
            sid: sess.model_dump()
            for sid, sess in self._sessions.items()
        }
        self._atomic_write(self.sessions_path, serialized)

    def add_document(self, doc: DocumentRecord) -> DocumentRecord:
        with self._lock:
            self._documents[doc.id] = doc
            self._save_documents()
            return doc

    def update_document(self, doc: DocumentRecord) -> DocumentRecord:
        with self._lock:
            self._documents[doc.id] = doc
            self._save_documents()
            return doc

    def get_document(self, doc_id: str) -> Optional[DocumentRecord]:
        with self._lock:
            return self._documents.get(doc_id)

    def get_documents(self, doc_ids: List[str]) -> List[DocumentRecord]:
        with self._lock:
            found: List[DocumentRecord] = []
            missing: List[str] = []
            for doc_id in doc_ids:
                doc = self._documents.get(doc_id)
                if doc is None:
                    missing.append(doc_id)
                else:
                    found.append(doc)
            if missing:
                raise KeyError(f"Unknown document ID(s): {', '.join(missing)}")
            return found

    def list_summaries(self) -> List[DocumentSummary]:
        with self._lock:
            summaries = [
                DocumentSummary(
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
                for doc in self._documents.values()
            ]
            summaries.sort(key=lambda d: d.created_at, reverse=True)
            return summaries

    def delete_document(self, doc_id: str) -> Optional[DocumentRecord]:
        with self._lock:
            doc = self._documents.pop(doc_id, None)
            if doc is not None:
                self._save_documents()
                stored = Path(doc.stored_path)
                if stored.exists():
                    stored.unlink(missing_ok=True)
            return doc

    def save_coach_session(self, session: CoachSessionRecord) -> CoachSessionRecord:
        with self._lock:
            self._sessions[session.session_id] = session
            self._save_sessions()
            return session

    def get_coach_session(self, session_id: str) -> Optional[CoachSessionRecord]:
        with self._lock:
            return self._sessions.get(session_id)


store = WorkspaceStore()
