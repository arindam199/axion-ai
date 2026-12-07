"""Application configuration and AxiomDocs Local AI Engine profiles."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
IS_VERCEL = bool(os.getenv("VERCEL") or os.getenv("VERCEL_ENV"))
DATA_DIR = (
    Path(os.getenv("AXIOMDOCS_DATA_DIR", "/tmp/axiomdocs_data"))
    if IS_VERCEL
    else (BASE_DIR / "data")
)
UPLOADS_DIR = DATA_DIR / "uploads"
METADATA_PATH = DATA_DIR / "documents.json"
SESSIONS_PATH = DATA_DIR / "coach_sessions.json"
STATIC_DIR = BASE_DIR / "static"
ENV_PATH = BASE_DIR / ".env"

load_dotenv(ENV_PATH)

MAX_UPLOAD_MB = 50
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024

AVAILABLE_MODELS: Dict[str, Dict[str, str]] = {
    "axiom-hybrid-v2": {
        "id": "axiom-hybrid-v2",
        "label": "Axiom Hybrid v2 (Classifier + LSA + TextRank)",
        "description": "Balanced local AI combining ML classification, BM25+LSA semantic retrieval, and TextRank summarization.",
    },
    "axiom-deep-v2": {
        "id": "axiom-deep-v2",
        "label": "Axiom Deep Synthesis v2 (Extended Context)",
        "description": "Extracts broader multi-section evidence, deeper definitions, and comprehensive synthesis.",
    },
    "axiom-fast-v2": {
        "id": "axiom-fast-v2",
        "label": "Axiom Rapid Precision v2 (Concise Mode)",
        "description": "High-speed concise answers focused on the top-ranked evidence.",
    },
}

EXTENSION_MIME_MAP: Dict[str, str] = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".doc": "application/msword",
    ".dotx": "application/vnd.openxmlformats-officedocument.wordprocessingml.template",
    ".odt": "application/vnd.oasis.opendocument.text",
    ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    ".ppt": "application/vnd.ms-powerpoint",
    ".odp": "application/vnd.oasis.opendocument.presentation",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".xls": "application/vnd.ms-excel",
    ".ods": "application/vnd.oasis.opendocument.spreadsheet",
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".csv": "text/csv",
    ".json": "application/json",
    ".py": "text/plain",
    ".js": "text/plain",
    ".ts": "text/plain",
    ".html": "text/html",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}

GEMINI_IMAGE_MIMES = {
    "image/png",
    "image/jpeg",
    "image/webp",
}

TEXT_LIKE_EXTENSIONS = {".txt", ".md", ".markdown", ".csv", ".json", ".py", ".js", ".ts", ".html"}


class RuntimeSettings:
    """In-process runtime settings for AxiomDocs Local AI."""

    def __init__(self) -> None:
        default_model = os.getenv("AXIOM_DEFAULT_MODEL", "axiom-hybrid-v2").strip()
        self.default_model: str = (
            default_model if default_model in AVAILABLE_MODELS else "axiom-hybrid-v2"
        )

    def ensure_dirs(self) -> None:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

    def set_default_model(self, model: str) -> str:
        if model not in AVAILABLE_MODELS:
            raise ValueError(f"Unsupported model '{model}'. Choose from: {', '.join(AVAILABLE_MODELS)}")
        self.default_model = model
        return self.default_model


settings = RuntimeSettings()
