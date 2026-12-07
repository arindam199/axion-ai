"""Structured NLP knowledge, entity, resume, and study-fact extraction."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from app.schemas import DocumentRecord

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])|\n+")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_URL_RE = re.compile(r"(?:https?://|www\.|(?:github|linkedin)\.com/)\S+", re.IGNORECASE)
_METRIC_RE = re.compile(
    r"(?:"
    r"\b\d{4}\s*[-–—]\s*(?:\d{4}|present|current)\b"
    r"|\$\d+(?:[.,]\d+)?\s*(?:[KMBkmb])?"
    r"|\b\d+(?:[.,]\d+)?\s*(?:%|\+)"
    r"|\b\d+(?:[.,]\d+)?\s*(?:x|ms|sec|GB|MB|TB|K|M|B)\b"
    r"|\b\d+\.\d+\b"
    r")",
    re.IGNORECASE,
)
_ACRONYM_RE = re.compile(r"\b([A-Z]{2,7})\s*\(([A-Za-z][A-Za-z0-9\s/-]{4,60})\)")
_DEF_COLON_RE = re.compile(r"^([A-Z][A-Za-z0-9\s/+#().-]{2,48}?)\s*(?::|—|–|-)\s+(.{20,300})$")
_DEF_IS_RE = re.compile(
    r"^([A-Z][A-Za-z0-9\s/+#().-]{2,48}?)\s+(?:is|are|refers to|means|represents|denotes|is defined as)\s+(.{18,300})$",
    re.IGNORECASE,
)
_FORMULA_RE = re.compile(r"(?:O\([^)]{1,20}\)|[A-Za-z_][A-Za-z0-9_]*\s*=\s*[^=\n]{3,60})")

_SKILL_TAXONOMY: Dict[str, List[str]] = {
    "Languages": [
        "Python", "Java", "JavaScript", "TypeScript", "C++", "C#", "C", "Go", "Rust",
        "SQL", "R", "Kotlin", "Swift", "Scala", "PHP", "Bash", "PowerShell",
    ],
    "AI / ML & Data": [
        "Machine Learning", "Deep Learning", "NLP", "Natural Language Processing", "RAG",
        "LLM", "LLMs", "PyTorch", "TensorFlow", "Keras", "Scikit-learn", "scikit-learn",
        "Pandas", "NumPy", "SciPy", "LangChain", "LlamaIndex", "Transformers", "Hugging Face",
        "OpenCV", "XGBoost", "LightGBM", "Computer Vision", "Reinforcement Learning",
        "Embeddings", "Vector Database", "FAISS", "Chroma", "Pinecone", "Generative AI",
    ],
    "Web & Backend": [
        "FastAPI", "Flask", "Django", "Node.js", "Express", "React", "Next.js", "Vue",
        "Angular", "Spring Boot", "REST API", "GraphQL", "gRPC", "WebSockets", "HTML", "CSS",
        "Tailwind", "Microservices",
    ],
    "Databases & Storage": [
        "PostgreSQL", "MySQL", "MongoDB", "Redis", "SQLite", "BigQuery", "Snowflake",
        "DynamoDB", "Firestore", "Supabase", "Elasticsearch", "Oracle",
    ],
    "Cloud & DevOps": [
        "Docker", "Kubernetes", "AWS", "GCP", "Google Cloud", "Azure", "Vercel", "Git",
        "GitHub", "CI/CD", "Terraform", "Linux", "Nginx", "Airflow", "Spark", "Kafka",
    ],
}

_ACTION_VERBS = (
    "built", "designed", "developed", "implemented", "created", "architected",
    "engineered", "led", "optimized", "reduced", "increased", "improved",
    "automated", "deployed", "trained", "fine-tuned", "integrated", "launched",
)

_CAUSAL_MARKERS = (
    "because", "therefore", "consequently", "reduces", "increases", "improves",
    "prevents", "causes", "enables", "results in", "leads to", "works by",
    "consists of", "depends on", "used to", "designed to", "in order to",
)

_COMPARISON_MARKERS = (
    " whereas ", " unlike ", " compared to ", " in contrast ", " on the other hand ",
    " versus ", " vs. ", " vs ", " faster than ", " better than ", " trade-off ",
)

_ACTION_REQ_RE = re.compile(
    r"\b(?:must|shall|required to|mandatory|recommend(?:ed|s)?|action item|ensure that|deadline|deliverable|milestone)\b",
    re.IGNORECASE,
)

_DATE_RE = re.compile(
    r"\b(?:(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{4}|Q[1-4]\s+\d{4}|\d{4}-\d{2}-\d{2}|(?:19|20)\d{2})\b"
)


@dataclass
class SentenceUnit:
    """One extracted sentence with document location metadata."""

    doc_id: str
    filename: str
    section: str
    text: str
    index: int


@dataclass
class DefinitionUnit:
    """A detected term + explanation pair."""

    term: str
    definition: str
    section: str
    filename: str


@dataclass
class KnowledgeGraph:
    """Structured knowledge extracted locally from one or more documents."""

    sentences: List[SentenceUnit] = field(default_factory=list)
    definitions: List[DefinitionUnit] = field(default_factory=list)
    causal_facts: List[SentenceUnit] = field(default_factory=list)
    comparisons: List[SentenceUnit] = field(default_factory=list)
    formulas: List[Tuple[str, str, str]] = field(default_factory=list)  # (expr, sentence, section)
    metrics: List[Tuple[str, str, str]] = field(default_factory=list)  # (metric, sentence, section)
    requirements_and_actions: List[SentenceUnit] = field(default_factory=list)
    key_dates: List[str] = field(default_factory=list)
    emails: List[str] = field(default_factory=list)
    urls: List[str] = field(default_factory=list)
    skills_by_group: Dict[str, List[str]] = field(default_factory=dict)
    all_skills: List[str] = field(default_factory=list)
    project_bullets: List[SentenceUnit] = field(default_factory=list)
    education_lines: List[SentenceUnit] = field(default_factory=list)
    experience_lines: List[SentenceUnit] = field(default_factory=list)
    keyphrases: List[str] = field(default_factory=list)
    candidate_name: str = ""
    section_names: List[str] = field(default_factory=list)


def split_sentences(text: str) -> List[str]:
    """Split text into complete, reflowed sentences/bullets without chopping wrapped lines mid-phrase."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")

    # First merge soft-wrapped lines within each paragraph/bullet block.
    blocks = re.split(r"\n{2,}", normalized)
    reflowed_blocks: List[str] = []
    bullet_start = re.compile(r"^(?:[•●▪◦▸►*-]|\d+[.)])\s+")
    label_start = re.compile(r"^[A-Z][A-Za-z0-9\s/&+-]{1,35}:\s+\S")

    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        merged: List[str] = []
        for ln in lines:
            if (
                not merged
                or bullet_start.match(ln)
                or label_start.match(ln)
                or ln.startswith("#")
                or (ln.isupper() and 3 <= len(ln) <= 45)
            ):
                merged.append(ln)
            else:
                prev = merged[-1]
                if prev.endswith((".", "!", "?")) and len(prev.split()) <= 5:
                    merged.append(ln)
                elif prev.endswith("-") and len(prev) > 2 and prev[-2].isalpha() and ln[0].islower():
                    merged[-1] = prev[:-1] + ln
                else:
                    merged[-1] = f"{prev} {ln}"
        reflowed_blocks.extend(merged)

    sentences: List[str] = []
    sent_split = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
    for block_line in reflowed_blocks:
        cleaned_block = re.sub(r"^[\s•●▪◦▸►*-]+", "", block_line).strip()
        cleaned_block = re.sub(r"\s+", " ", cleaned_block)
        if not cleaned_block:
            continue
        # Keep compact single-sentence label lines (like "Databases: PostgreSQL, MySQL") intact;
        # split multi-sentence prose cleanly.
        if len(cleaned_block) <= 160 and ":" in cleaned_block[:35] and ". " not in cleaned_block:
            parts = [cleaned_block]
        else:
            parts = sent_split.split(cleaned_block)
        for part in parts:
            s = part.strip()
            if len(s) >= 16 and any(ch.isalpha() for ch in s):
                sentences.append(s)
    return sentences


def _extract_section_sentences(doc: DocumentRecord) -> Tuple[List[SentenceUnit], List[str]]:
    units: List[SentenceUnit] = []
    section_names: List[str] = []
    seen_sections = set()
    idx = 0

    for chunk in doc.chunks:
        sec = chunk.page_or_section or "Document"
        if sec not in seen_sections:
            seen_sections.add(sec)
            section_names.append(sec)
        for sent in split_sentences(chunk.text):
            units.append(
                SentenceUnit(
                    doc_id=doc.id,
                    filename=doc.filename,
                    section=sec,
                    text=sent,
                    index=idx,
                )
            )
            idx += 1

    if not units and doc.full_text:
        for sent in split_sentences(doc.full_text):
            units.append(
                SentenceUnit(
                    doc_id=doc.id,
                    filename=doc.filename,
                    section="Document",
                    text=sent,
                    index=idx,
                )
            )
            idx += 1

    return units, section_names


def _extract_skills(text: str) -> Tuple[Dict[str, List[str]], List[str]]:
    grouped: Dict[str, List[str]] = {}
    all_found: List[str] = []
    seen_lower = set()

    for group, candidates in _SKILL_TAXONOMY.items():
        hits: List[str] = []
        for skill in candidates:
            escaped = re.escape(skill)
            pattern = rf"(?<![A-Za-z0-9]){escaped}(?![A-Za-z0-9])"
            if re.search(pattern, text, flags=re.IGNORECASE if len(skill) > 2 else 0):
                if skill.lower() not in seen_lower:
                    seen_lower.add(skill.lower())
                    hits.append(skill)
                    all_found.append(skill)
        if hits:
            grouped[group] = hits

    # Also inspect explicit "Skills: a, b, c" lines for custom domain skills.
    for line in text.splitlines():
        m = re.match(r"^(?:technical\s+)?skills?\s*[:\-]\s*(.+)$", line.strip(), re.IGNORECASE)
        if m:
            raw_items = re.split(r"[,;|/•]", m.group(1))
            custom_hits = []
            for item in raw_items:
                cleaned = item.strip(" .")
                if 2 <= len(cleaned) <= 32 and cleaned.lower() not in seen_lower:
                    seen_lower.add(cleaned.lower())
                    custom_hits.append(cleaned)
                    all_found.append(cleaned)
            if custom_hits:
                grouped.setdefault("Detected Skills", []).extend(custom_hits)

    return grouped, all_found


def _infer_candidate_name(docs: List[DocumentRecord]) -> str:
    for doc in docs:
        for line in doc.full_text.splitlines()[:12]:
            clean = line.strip(" []#*-")
            if not clean or clean.lower().startswith("page ") or "@" in clean or "http" in clean:
                continue
            m = re.match(r"^name\s*[:\-]\s*(.+)$", clean, re.IGNORECASE)
            if m:
                return m.group(1).strip()
            words = clean.split()
            if 2 <= len(words) <= 4 and all(w[0].isupper() and w.replace(".", "").isalpha() for w in words):
                if clean.lower() not in {"work experience", "technical skills", "sample resume", "curriculum vitae"}:
                    return clean
    return ""


def _extract_top_keyphrases(text: str, limit: int = 12) -> List[str]:
    # Extract capitalized multi-word terms and frequent meaningful words.
    caps = re.findall(r"\b[A-Z][a-zA-Z0-9+#.-]{2,}(?:\s+[A-Z][a-zA-Z0-9+#.-]{2,}){0,2}\b", text)
    stop_caps = {
        "The", "This", "That", "Page", "Section", "Document", "Summary", "Overview",
        "Experience", "Education", "Skills", "Projects", "Table", "Slide", "Sheet",
        "Introduction", "Conclusion", "Chapter", "Note", "Notes", "Question",
    }
    counts: Counter[str] = Counter()
    for term in caps:
        t = term.strip()
        if t in stop_caps or len(t) < 3 or t.isdigit():
            continue
        counts[t] += 1
    return [term for term, _ in counts.most_common(limit)]


def extract_knowledge(docs: List[DocumentRecord]) -> KnowledgeGraph:
    """Build a structured KnowledgeGraph across one or more uploaded documents."""
    kg = KnowledgeGraph()
    combined_parts: List[str] = []
    seen_defs = set()
    seen_sents = set()

    for doc in docs:
        combined_parts.append(doc.full_text or " ".join(c.text for c in doc.chunks))
        units, sec_names = _extract_section_sentences(doc)
        for s in sec_names:
            if s not in kg.section_names:
                kg.section_names.append(s)

        for unit in units:
            key = unit.text.lower()
            if key in seen_sents:
                continue
            seen_sents.add(key)
            kg.sentences.append(unit)
            lower = unit.text.lower()

            # Acronyms like RAG (Retrieval-Augmented Generation)
            for acr, expansion in _ACRONYM_RE.findall(unit.text):
                if acr.lower() not in seen_defs:
                    seen_defs.add(acr.lower())
                    kg.definitions.append(
                        DefinitionUnit(
                            term=acr,
                            definition=f"{expansion.strip()} — {unit.text}",
                            section=unit.section,
                            filename=unit.filename,
                        )
                    )

            # Definitions ("X: ..." or "X is defined as ...")
            m_colon = _DEF_COLON_RE.match(unit.text)
            m_is = _DEF_IS_RE.match(unit.text)
            if m_colon:
                term, desc = m_colon.group(1).strip(), m_colon.group(2).strip()
                if term.lower() not in seen_defs and len(term.split()) <= 6:
                    seen_defs.add(term.lower())
                    kg.definitions.append(
                        DefinitionUnit(term=term, definition=desc, section=unit.section, filename=unit.filename)
                    )
            elif m_is:
                term, desc = m_is.group(1).strip(), m_is.group(2).strip()
                if term.lower() not in seen_defs and len(term.split()) <= 6:
                    seen_defs.add(term.lower())
                    kg.definitions.append(
                        DefinitionUnit(term=term, definition=unit.text, section=unit.section, filename=unit.filename)
                    )

            if any(marker in lower for marker in _CAUSAL_MARKERS):
                kg.causal_facts.append(unit)
            if any(marker in f" {lower} " for marker in _COMPARISON_MARKERS):
                kg.comparisons.append(unit)

            for formula in _FORMULA_RE.findall(unit.text):
                if len(formula.strip()) >= 5:
                    kg.formulas.append((formula.strip(), unit.text, unit.section))

            for metric in _METRIC_RE.findall(unit.text):
                if len(kg.metrics) < 30:
                    kg.metrics.append((metric.strip(), unit.text, unit.section))

            if _ACTION_REQ_RE.search(unit.text):
                kg.requirements_and_actions.append(unit)

            if any(re.search(rf"\b{v}\b", lower) for v in _ACTION_VERBS):
                kg.project_bullets.append(unit)
            if any(k in lower for k in ("b.tech", "bachelor", "master", "university", "college", "degree", "cgpa", "gpa")):
                kg.education_lines.append(unit)
            if any(k in lower for k in ("engineer", "developer", "intern", "analyst", "manager", "scientist", "experience", "company")):
                kg.experience_lines.append(unit)

    combined_text = "\n".join(combined_parts)
    kg.key_dates = sorted(set(_DATE_RE.findall(combined_text)))[:16]
    kg.emails = sorted(set(_EMAIL_RE.findall(combined_text)))
    kg.urls = sorted(set(_URL_RE.findall(combined_text)))
    kg.skills_by_group, kg.all_skills = _extract_skills(combined_text)
    kg.keyphrases = _extract_top_keyphrases(combined_text, limit=14)
    kg.candidate_name = _infer_candidate_name(docs)
    return kg
