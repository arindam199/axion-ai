# AxiomDocs — Local Document Intelligence & Knowledge Studio

A **100% offline, self-contained local AI studio** built with **FastAPI**, **Scikit-Learn**, **NumPy**, and custom **NLP knowledge extractors** — no external cloud APIs or API keys required.

Designed for **all document types**: academic textbooks & lecture notes, research papers, technical specifications, business/compliance reports, spreadsheets, presentations, and resumes/CVs.

## Built-in Local AI Components

1. **Trained Document Category Classifier (`app/ml_models.py`)** — `TF-IDF (1–2 n-grams) + Logistic Regression` distinguishing `study_material`, `technical_doc`, `business_report`, `spreadsheet_or_data`, `resume`, and `general` documents with calibrated probabilities.
2. **Trained Query Intent Classifier (`app/ml_models.py`)** — classifies queries across `ask_user_questions`, `prepare_questions`, `prepare_notes`, `extract_structured`, `summarize`, `compare`, `explain_concept`, and `qa_lookup`, and supports live retraining in the **Model Lab**.
3. **NLP Knowledge Extractor (`app/nlp_extractor.py`)** — extracts definitions, acronyms, requirements & action items (`must`/`shall`/`deliverable`), quantified metrics, dates/timelines, formulas, causal facts, comparisons, and categorized technical terms/skills.
4. **Hybrid Semantic Retriever (`app/ml_models.py`)** — combines **BM25**, **TF-IDF Cosine**, and **LSA (`TruncatedSVD`)** latent semantic similarity.
5. **Graph TextRank + MMR Summarizer** — generates structured notes, executive briefs, cheat sheets, exam prep guides, and interactive flashcards.
6. **Semantic Coach Grader** — evaluates user answers (`0–10`) via semantic cosine similarity and key-concept coverage.

## Quick Start (Windows PowerShell)

```powershell
cd c:\Users\Arindam\Desktop\docmind-ai
.\run.ps1
```

Open **http://127.0.0.1:8000** in your browser.

## Running Tests

```powershell
cd c:\Users\Arindam\Desktop\docmind-ai
.\.venv\Scripts\python.exe -m pytest -v
```
