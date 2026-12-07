"""Unit tests for document extraction, category inference, chunking, and BM25 search."""

from __future__ import annotations

import zipfile
from pathlib import Path

from docx import Document as DocxDocument

from app.doc_processor import (
    chunk_sections,
    detect_mime_type,
    extract_document_content,
    infer_document_category,
    search_chunks,
)
from app.schemas import DocumentRecord


def test_detect_mime_type() -> None:
    assert detect_mime_type("notes.pdf") == "application/pdf"
    assert detect_mime_type("resume.docx") == (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    )
    assert detect_mime_type("slides.pptx") == (
        "application/vnd.openxmlformats-officedocument.presentationml.presentation"
    )
    assert detect_mime_type("photo.png") == "image/png"


def test_extract_markdown_sections_and_chunking(tmp_path: Path) -> None:
    md = tmp_path / "ml_notes.md"
    md.write_text(
        "# Gradient Descent\n"
        "Gradient descent minimizes a differentiable loss function iteratively.\n\n"
        "# Regularization\n"
        "L2 regularization adds squared parameter penalties to reduce overfitting.\n",
        encoding="utf-8",
    )

    full_text, sections, pages = extract_document_content(md, "text/markdown")
    assert pages >= 1
    assert len(sections) == 2
    assert sections[0][0] == "Gradient Descent"
    assert "overfitting" in full_text

    chunks = chunk_sections("doc1", sections, max_chars=70, overlap=15)
    assert len(chunks) >= 2
    assert chunks[0].page_or_section == "Gradient Descent"
    assert infer_document_category("ml_notes.md", full_text, "text/markdown") == "study_material"


def test_extract_docx_and_resume_inference(tmp_path: Path) -> None:
    docx_path = tmp_path / "candidate_resume.docx"
    doc = DocxDocument()
    doc.add_heading("Arindam Resume", level=1)
    doc.add_paragraph("Work Experience: Built RAG pipelines with Python and FastAPI.")
    doc.add_paragraph("Skills: Python, FastAPI, Docker, PyTorch, SQL")
    doc.add_paragraph("Education: B.Tech Computer Science, CGPA 8.9")
    doc.add_paragraph("Projects: Document QA System and Certifications in Data Analytics")
    doc.save(str(docx_path))

    full_text, sections, _ = extract_document_content(
        docx_path,
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )
    assert "RAG pipelines" in full_text
    assert sections
    assert infer_document_category("candidate_resume.docx", full_text, "application/pdf") == "resume"


def test_extract_pptx_slides(tmp_path: Path) -> None:
    pptx_path = tmp_path / "deck.pptx"
    slide_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
        'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
        "<p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>Transformer Attention</a:t></a:r></a:p>"
        "</p:txBody></p:sp></p:spTree></p:cSld></p:sld>"
    )
    with zipfile.ZipFile(pptx_path, "w") as zf:
        zf.writestr("ppt/slides/slide1.xml", slide_xml)

    full_text, sections, pages = extract_document_content(
        pptx_path,
        "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    )
    assert pages == 1
    assert sections == [("Slide 1", "Transformer Attention")]
    assert "Transformer Attention" in full_text


def test_bm25_chunk_search_ranking(tmp_path: Path) -> None:
    sections = [
        ("Page 1", "Introduction to neural networks, perceptrons, and activation functions."),
        ("Page 2", "Transformer self-attention uses query, key, and value matrices scaled by sqrt(d_k)."),
        ("Page 3", "Convolutional layers extract spatial hierarchies from images."),
    ]
    chunks = chunk_sections("doc-attn", sections)
    rec = DocumentRecord(
        id="doc-attn",
        filename="dl.pdf",
        extension=".pdf",
        mime_type="application/pdf",
        size_bytes=500,
        page_count=3,
        word_count=30,
        char_count=200,
        doc_category_hint="study_material",
        extracted_preview="Intro...",
        full_text="",
        chunks=chunks,
        stored_path=str(tmp_path / "dl.pdf"),
        created_at="2026-12-07T00:00:00Z",
    )
    hits = search_chunks("query key value self-attention", [rec], top_k=2)
    assert hits
    assert hits[0].page_or_section == "Page 2"


def test_extract_pdf_pages(tmp_path: Path) -> None:
    # Minimal single-page PDF with Helvetica text stream readable by pypdf.
    stream = b"BT /F1 12 Tf 72 720 Td (Machine Learning Syllabus and Notes) Tj ET"
    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n",
        f"4 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("ascii") + stream + b"\nendstream\nendobj\n",
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]
    pdf_bytes = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(pdf_bytes))
        pdf_bytes.extend(obj)
    xref_pos = len(pdf_bytes)
    pdf_bytes.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        pdf_bytes.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    pdf_bytes.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )

    pdf_path = tmp_path / "syllabus.pdf"
    pdf_path.write_bytes(bytes(pdf_bytes))

    full_text, sections, pages = extract_document_content(pdf_path, "application/pdf")
    assert pages == 1
    assert sections[0][0] == "Page 1"
    assert "Machine Learning Syllabus" in full_text


def test_reflow_wrapped_pdf_lines_preserves_complete_bullets() -> None:
    from app.doc_processor import _reflow_wrapped_lines
    from app.nlp_extractor import split_sentences

    wrapped = (
        "EXPERIENCE\n"
        "• Designed and deployed AI algorithms for industrial automation,\n"
        "achieving 25% increase in process efficiency; integrated real-time\n"
        "telemetry pipelines with FastAPI and PostgreSQL.\n"
        "• Skilled in Python, C++, JavaScript, React.js,\n"
        "FastAPI, Docker, and Neo4j.\n"
    )
    reflowed = _reflow_wrapped_lines(wrapped)
    sents = split_sentences(reflowed)
    assert any("25% increase in process efficiency" in s and "PostgreSQL." in s for s in sents)
    assert any("Python, C++, JavaScript, React.js, FastAPI, Docker, and Neo4j." in s for s in sents)
