# Axion AI — Local Document Intelligence & Knowledge Studio

[![Live Demo](https://img.shields.io/badge/Live_Demo-axion--ai--pink.vercel.app-0EA5E9?style=for-the-badge&logo=vercel&logoColor=white)](https://axion-ai-pink.vercel.app)
[![FastAPI](https://img.shields.io/badge/FastAPI-Python-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Scikit-Learn](https://img.shields.io/badge/ML-Scikit--Learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)

A **100% offline, self-contained local AI studio** built with **FastAPI**, **Scikit-Learn**, **NumPy**, and custom **NLP knowledge extractors** — zero external APIs or API keys required.

Designed for **all document types**: academic textbooks & lecture notes, research papers, technical specifications, business/compliance reports, spreadsheets, presentations, and resumes/CVs.

## Built-in Local AI Components

1. **Trained Document Category Classifier (`app/ml_models.py`)** — `TF-IDF (1–2 n-grams) + Logistic Regression` distinguishing `study_material`, `technical_doc`, `business_report`, `spreadsheet_or_data`, `resume`, and `general` documents with calibrated probabilities.
2. **Trained Query Intent Classifier (`app/ml_models.py`)** — classifies queries across `ask_user_questions`, `prepare_questions`, `prepare_notes`, `extract_structured`, `summarize`, `compare`, `explain_concept`, and `qa_lookup`, and supports live retraining in the **Model Lab**.
3. **NLP Knowledge Extractor (`app/nlp_extractor.py`)** — extracts definitions, acronyms, requirements & action items (`must`/`shall`/`deliverable`), quantified metrics, dates/timelines, formulas, causal facts, comparisons, and categorized technical terms/skills.
4. **Hybrid Semantic Retriever (`app/ml_models.py`)** — combines **BM25**, **TF-IDF Cosine**, and **LSA (`TruncatedSVD`)** latent semantic similarity.
5. **Graph TextRank + MMR Summarizer** — generates structured notes, executive briefs, cheat sheets, exam prep guides, and interactive 3D flashcards.
6. **Semantic Coach Grader** — evaluates user answers (`0–10`) via semantic cosine similarity and key-concept coverage.

## Quick Start

```powershell
git clone https://github.com/arindam199/axion-ai.git
cd axion-ai
.\run.ps1
```

Or run directly with Python:

```bash
pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** in your browser.

## Running Tests

```bash
pip install -r requirements-dev.txt
pytest -v
```
