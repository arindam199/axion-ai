"""Local document parsing, section extraction, chunking, and BM25-style retrieval."""

from __future__ import annotations

import math
import re
import zipfile
from collections import Counter
from pathlib import Path
from typing import Iterable, List, Tuple
from xml.etree import ElementTree as ET

from docx import Document as DocxDocument
from pypdf import PdfReader

from app.config import EXTENSION_MIME_MAP, GEMINI_IMAGE_MIMES, TEXT_LIKE_EXTENSIONS
from app.schemas import DocumentChunk, DocumentRecord, RetrievedChunk

_TOKEN_RE = re.compile(r"[A-Za-z0-9_+#.-]{2,}")
_STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
    "have", "has", "had", "will", "would", "can", "could", "should", "what",
    "when", "where", "which", "who", "how", "why", "into", "about", "your",
    "you", "our", "their", "they", "them", "been", "being", "than", "then",
    "also", "more", "most", "such", "only", "some", "any", "all", "not", "but",
}


def detect_mime_type(filename: str, provided_mime: str | None = None) -> str:
    """Resolve an accurate MIME type from extension first, falling back to provided MIME."""
    ext = Path(filename).suffix.lower()
    if ext in EXTENSION_MIME_MAP:
        return EXTENSION_MIME_MAP[ext]
    if provided_mime and provided_mime != "application/octet-stream":
        return provided_mime
    return "application/octet-stream"


def _clean_text(text: str) -> str:
    text = text.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


_BULLET_START_RE = re.compile(r"^(?:[•●▪◦▸►*-]|\d+[.)]|[A-Za-z]\))\s+")
_HEADING_OR_LABEL_RE = re.compile(
    r"^(?:[A-Z][A-Z\s/&,-]{2,40}|[A-Za-z][A-Za-z0-9\s/&+-]{1,35}:\s+\S)"
)


def _reflow_wrapped_lines(text: str) -> str:
    """Rejoin soft-wrapped PDF/document lines while preserving headings, bullets, and paragraph breaks."""
    cleaned = _clean_text(text)
    if not cleaned:
        return ""

    raw_lines = [ln.strip() for ln in cleaned.splitlines()]
    merged: List[str] = []

    for line in raw_lines:
        if not line:
            if merged and merged[-1] != "":
                merged.append("")
            continue

        is_new_block = (
            not merged
            or merged[-1] == ""
            or bool(_BULLET_START_RE.match(line))
            or bool(_HEADING_OR_LABEL_RE.match(line))
            or line.startswith("#")
        )
        if is_new_block:
            merged.append(line)
            continue

        prev = merged[-1]
        # If previous line ended sentence/clause strongly AND looks like a heading, start new line;
        # otherwise join soft-wrapped continuation line seamlessly.
        if prev.endswith((".", "!", "?")) and (len(prev) < 48 and prev.istitle()):
            merged.append(line)
        elif prev.endswith("-") and len(prev) > 2 and prev[-2].isalpha() and line[0].islower():
            merged[-1] = prev[:-1] + line
        else:
            merged[-1] = f"{prev} {line}"

    return re.sub(r"\n{3,}", "\n\n", "\n".join(merged)).strip()


def _extract_pdf(file_path: Path) -> Tuple[List[Tuple[str, str]], int]:
    reader = PdfReader(str(file_path))
    sections: List[Tuple[str, str]] = []
    for idx, page in enumerate(reader.pages, start=1):
        try:
            page_text = _reflow_wrapped_lines(page.extract_text() or "")
        except Exception:
            page_text = ""
        if page_text:
            sections.append((f"Page {idx}", page_text))
    return sections, len(reader.pages)


def _extract_docx(file_path: Path) -> Tuple[List[Tuple[str, str]], int]:
    doc = DocxDocument(str(file_path))
    sections: List[Tuple[str, str]] = []
    current_label = "Document Overview"
    buffer: List[str] = []

    for para in doc.paragraphs:
        txt = _clean_text(para.text)
        if not txt:
            continue
        style_name = (para.style.name or "").lower() if para.style else ""
        if "heading" in style_name or "title" in style_name:
            if buffer:
                sections.append((current_label, "\n".join(buffer)))
                buffer = []
            current_label = txt[:80]
        else:
            buffer.append(txt)

    if buffer:
        sections.append((current_label, "\n".join(buffer)))

    for table_idx, table in enumerate(doc.tables, start=1):
        rows = []
        for row in table.rows:
            cells = [_clean_text(cell.text).replace("\n", " ") for cell in row.cells]
            if any(cells):
                rows.append(" | ".join(cells))
        if rows:
            sections.append((f"Table {table_idx}", "\n".join(rows)))

    approx_pages = max(1, math.ceil(sum(len(s[1]) for s in sections) / 2200)) if sections else 1
    return sections, approx_pages


def _extract_pptx(file_path: Path) -> Tuple[List[Tuple[str, str]], int]:
    sections: List[Tuple[str, str]] = []
    with zipfile.ZipFile(file_path, "r") as zf:
        slide_names = sorted(
            [n for n in zf.namelist() if re.match(r"ppt/slides/slide\d+\.xml$", n)],
            key=lambda n: int(re.search(r"(\d+)", n).group(1)),
        )
        for idx, slide_name in enumerate(slide_names, start=1):
            root = ET.fromstring(zf.read(slide_name))
            texts = [t.text.strip() for t in root.iter() if t.tag.endswith("}t") and t.text and t.text.strip()]
            if texts:
                sections.append((f"Slide {idx}", "\n".join(texts)))
    return sections, max(1, len(sections))


def _extract_xlsx(file_path: Path) -> Tuple[List[Tuple[str, str]], int]:
    sections: List[Tuple[str, str]] = []
    with zipfile.ZipFile(file_path, "r") as zf:
        shared_strings: List[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root.iter():
                if si.tag.endswith("}si"):
                    parts = [t.text or "" for t in si.iter() if t.tag.endswith("}t")]
                    shared_strings.append("".join(parts))

        sheet_names = sorted(
            [n for n in zf.namelist() if re.match(r"xl/worksheets/sheet\d+\.xml$", n)],
            key=lambda n: int(re.search(r"(\d+)", n).group(1)),
        )
        for idx, sheet_path in enumerate(sheet_names, start=1):
            root = ET.fromstring(zf.read(sheet_path))
            row_lines: List[str] = []
            for row in root.iter():
                if not row.tag.endswith("}row"):
                    continue
                vals: List[str] = []
                for cell in row:
                    if not cell.tag.endswith("}c"):
                        continue
                    cell_type = cell.attrib.get("t", "")
                    val_text = ""
                    for child in cell:
                        if child.tag.endswith("}v") and child.text is not None:
                            if cell_type == "s" and child.text.isdigit():
                                s_idx = int(child.text)
                                val_text = shared_strings[s_idx] if s_idx < len(shared_strings) else child.text
                            else:
                                val_text = child.text
                        elif child.tag.endswith("}is"):
                            val_text = "".join(t.text or "" for t in child.iter() if t.tag.endswith("}t"))
                    if val_text:
                        vals.append(val_text.strip())
                if vals:
                    row_lines.append(" | ".join(vals))
            if row_lines:
                sections.append((f"Sheet {idx}", "\n".join(row_lines)))
    return sections, max(1, len(sections))


def _extract_plain_text(file_path: Path) -> Tuple[List[Tuple[str, str]], int]:
    raw_bytes = file_path.read_bytes()
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        text = raw_bytes.decode("latin-1", errors="replace")

    text = _clean_text(text)
    if not text:
        return [], 1

    # Split Markdown-style headings into logical sections if present.
    lines = text.splitlines()
    sections: List[Tuple[str, str]] = []
    current_label = "Section 1"
    buffer: List[str] = []
    for line in lines:
        if re.match(r"^#{1,3}\s+\S", line):
            if buffer:
                sections.append((current_label, "\n".join(buffer).strip()))
                buffer = []
            current_label = line.lstrip("#").strip()[:80]
        else:
            buffer.append(line)
    if buffer:
        sections.append((current_label, "\n".join(buffer).strip()))

    if not sections:
        sections = [("Full Text", text)]
    approx_pages = max(1, math.ceil(len(text) / 2500))
    return sections, approx_pages


def extract_document_content(file_path: Path, mime_type: str) -> Tuple[str, List[Tuple[str, str]], int]:
    """Extract normalized full text, labeled sections, and page/slide count from an uploaded file."""
    ext = file_path.suffix.lower()
    sections: List[Tuple[str, str]] = []
    page_count = 1

    if ext == ".pdf" or mime_type == "application/pdf":
        sections, page_count = _extract_pdf(file_path)
    elif ext == ".docx":
        sections, page_count = _extract_docx(file_path)
    elif ext == ".pptx":
        sections, page_count = _extract_pptx(file_path)
    elif ext == ".xlsx":
        sections, page_count = _extract_xlsx(file_path)
    elif ext in TEXT_LIKE_EXTENSIONS or mime_type.startswith("text/"):
        sections, page_count = _extract_plain_text(file_path)
    elif mime_type in GEMINI_IMAGE_MIMES:
        sections, page_count = [], 1

    full_text = "\n\n".join(f"[{label}]\n{body}" for label, body in sections if body.strip())
    return full_text.strip(), sections, page_count


def infer_document_category(filename: str, text: str, mime_type: str) -> str:
    """Classify uploaded document category using the local trained ML classifier."""
    from app.ml_models import ml_suite

    cat, _, _ = ml_suite.predict_document_category(filename, text, mime_type)
    return cat


def chunk_sections(
    doc_id: str,
    sections: List[Tuple[str, str]],
    max_chars: int = 1200,
    overlap: int = 180,
) -> List[DocumentChunk]:
    """Split labeled document sections into overlapping chunks for citation and local search."""
    chunks: List[DocumentChunk] = []
    idx = 0
    step = max(200, max_chars - overlap)

    for label, body in sections:
        cleaned = body.strip()
        if not cleaned:
            continue
        if len(cleaned) <= max_chars:
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc_id}-c{idx}",
                    index=idx,
                    page_or_section=label,
                    text=cleaned,
                    char_count=len(cleaned),
                )
            )
            idx += 1
            continue

        start = 0
        while start < len(cleaned):
            end = min(len(cleaned), start + max_chars)
            if end < len(cleaned):
                split_at = cleaned.rfind(" ", start + step // 2, end)
                if split_at > start:
                    end = split_at
            piece = cleaned[start:end].strip()
            if piece:
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{doc_id}-c{idx}",
                        index=idx,
                        page_or_section=label,
                        text=piece,
                        char_count=len(piece),
                    )
                )
                idx += 1
            if end >= len(cleaned):
                break
            start = max(start + 1, end - overlap)

    return chunks


def _tokenize(text: str) -> List[str]:
    return [
        tok.lower()
        for tok in _TOKEN_RE.findall(text)
        if tok.lower() not in _STOPWORDS
    ]


def search_chunks(
    query: str,
    docs: Iterable[DocumentRecord],
    top_k: int = 6,
) -> List[RetrievedChunk]:
    """Rank chunks across the selected documents using BM25 scoring."""
    all_items: List[Tuple[DocumentRecord, DocumentChunk, List[str]]] = []
    for doc in docs:
        for chunk in doc.chunks:
            all_items.append((doc, chunk, _tokenize(chunk.text)))

    if not all_items:
        return []

    query_tokens = _tokenize(query)
    if not query_tokens:
        # Return opening chunks as overview context if query contains only stopwords/punctuation.
        return [
            RetrievedChunk(
                doc_id=doc.id,
                filename=doc.filename,
                chunk_id=chunk.chunk_id,
                page_or_section=chunk.page_or_section,
                text=chunk.text,
                score=1.0,
            )
            for doc, chunk, _ in all_items[:top_k]
        ]

    n_docs = len(all_items)
    avg_dl = sum(len(toks) for _, _, toks in all_items) / max(1, n_docs)
    df: Counter[str] = Counter()
    for _, _, toks in all_items:
        df.update(set(toks))

    k1 = 1.5
    b = 0.75
    scored: List[RetrievedChunk] = []

    for doc, chunk, toks in all_items:
        if not toks:
            continue
        tf = Counter(toks)
        dl = len(toks)
        score = 0.0
        for q in query_tokens:
            if q not in tf:
                continue
            idf = math.log(1.0 + (n_docs - df[q] + 0.5) / (df[q] + 0.5))
            freq = tf[q]
            denom = freq + k1 * (1.0 - b + b * (dl / max(1.0, avg_dl)))
            score += idf * ((freq * (k1 + 1.0)) / denom)

        if score > 0:
            scored.append(
                RetrievedChunk(
                    doc_id=doc.id,
                    filename=doc.filename,
                    chunk_id=chunk.chunk_id,
                    page_or_section=chunk.page_or_section,
                    text=chunk.text,
                    score=round(score, 4),
                )
            )

    scored.sort(key=lambda item: item.score, reverse=True)
    return scored[:top_k]
