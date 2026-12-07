"""Self-contained Local AI Engine for document detection, Q&A, quiz/question prep, notes, and coaching."""

from __future__ import annotations

import json
import re
import time
import uuid
from datetime import datetime, timezone
from typing import Dict, Generator, List, Optional, Tuple

from app.config import AVAILABLE_MODELS, settings
from app.doc_processor import search_chunks
from app.ml_models import ml_suite
from app.nlp_extractor import KnowledgeGraph, SentenceUnit, extract_knowledge
from app.schemas import (
    CoachAnswerRequest,
    CoachAnswerResponse,
    CoachEvaluationOutput,
    CoachQuestionOutput,
    CoachSessionRecord,
    CoachSkipRequest,
    CoachStartRequest,
    CoachTurnResponse,
    DocumentRecord,
    Flashcard,
    KeyTerm,
    NoteSection,
    PreparedQuestion,
    PrepareNotesRequest,
    PrepareQuestionsRequest,
    QueryRequest,
    QueryResponse,
    QuestionBankOutput,
    RetrievedChunk,
    StudyNotesOutput,
)
from app.store import store

_FALLBACK_DISTRACTOR_POOL = [
    "Gradient Boosting", "Principal Component Analysis", "K-Means Clustering",
    "Transformer Self-Attention", "PostgreSQL Indexing", "Docker Containerization",
    "Load Balancing", "Hash Table Lookup", "Cross-Validation", "Batch Normalization",
    "Eventual Consistency", "RESTful Stateless Caching", "Backpropagation", "Tokenization",
]


class LocalAIEngine:
    """Custom local AI engine powered by trained ML classifiers, LSA retrieval, TextRank, and NLP extraction."""

    def __init__(self) -> None:
        self._thread_memory: Dict[str, dict] = {}

    @staticmethod
    def resolve_model(requested_model: Optional[str]) -> str:
        if requested_model and requested_model in AVAILABLE_MODELS:
            return requested_model
        return settings.default_model

    def analyze_document(self, doc: DocumentRecord) -> dict:
        """Detect category probabilities, skills, topics, metrics, and structure for one document."""
        cat, conf, probs = ml_suite.predict_document_category(doc.filename, doc.full_text, doc.mime_type)
        kg = extract_knowledge([doc])
        return {
            "doc_category_hint": cat,
            "category_confidence": conf,
            "category_probabilities": probs,
            "detected_skills": kg.all_skills[:20],
            "detected_topics": kg.keyphrases[:12],
            "detected_metrics": [m[0] for m in kg.metrics[:10]],
            "detected_dates": kg.key_dates[:12],
            "definition_count": len(kg.definitions),
            "requirement_count": len(kg.requirements_and_actions),
            "skills_by_group": kg.skills_by_group,
            "candidate_name": kg.candidate_name,
            "sections": kg.section_names[:20],
            "project_highlights": [p.text for p in kg.project_bullets[:6]],
            "requirements_highlights": [r.text for r in kg.requirements_and_actions[:6]],
            "sample_definitions": [
                {"term": d.term, "definition": d.definition, "section": d.section}
                for d in kg.definitions[:8]
            ],
        }

    def query_documents(self, req: QueryRequest, docs: List[DocumentRecord]) -> QueryResponse:
        model = self.resolve_model(req.model)
        thread_id = req.previous_interaction_id or f"local_{uuid.uuid4().hex[:10]}"

        effective_query = req.query.strip()
        if req.previous_interaction_id and req.previous_interaction_id in self._thread_memory:
            prev = self._thread_memory[req.previous_interaction_id]
            if len(effective_query.split()) <= 7 and any(
                pron in effective_query.lower()
                for pron in ("that", "it", "those", "them", "more", "above", "this", "table", "json")
            ):
                effective_query = f"{effective_query} ({prev.get('last_topic', '')})"

        intent, confidence, _ = ml_suite.predict_query_intent(effective_query)
        retrieved = search_chunks(effective_query, docs, top_k=6)
        kg = extract_knowledge(docs)

        answer = self._synthesize_chat_answer(
            query=req.query.strip(),
            effective_query=effective_query,
            intent=intent,
            confidence=confidence,
            output_style=req.output_style,
            model=model,
            docs=docs,
            kg=kg,
            retrieved=retrieved,
        )

        self._thread_memory[thread_id] = {
            "last_query": req.query.strip(),
            "last_topic": " ".join(kg.keyphrases[:4]) or req.query.strip(),
        }

        return QueryResponse(
            answer=answer,
            interaction_id=thread_id,
            detected_intent=intent,
            intent_confidence=confidence,
            model=model,
            mode="local_ai",
            retrieved_chunks=retrieved,
        )

    def stream_query_documents(
        self,
        req: QueryRequest,
        docs: List[DocumentRecord],
    ) -> Generator[str, None, None]:
        """Stream synthesized Local AI answer incrementally over SSE."""
        def sse(event: str, payload: dict) -> str:
            return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"

        res = self.query_documents(req, docs)
        yield sse(
            "meta",
            {
                "mode": "local_ai",
                "model": res.model,
                "detected_intent": res.detected_intent,
                "intent_confidence": res.intent_confidence,
                "retrieved_chunks": [c.model_dump() for c in res.retrieved_chunks],
            },
        )

        # Stream in clean readable chunks so UI feels responsive while remaining instant.
        tokens = re.findall(r"\S+\s*", res.answer)
        batch_size = 6
        for i in range(0, len(tokens), batch_size):
            chunk_text = "".join(tokens[i : i + batch_size])
            yield sse("delta", {"text": chunk_text})
            time.sleep(0.012)

        yield sse(
            "done",
            {
                "interaction_id": res.interaction_id,
                "mode": "local_ai",
                "model": res.model,
                "detected_intent": res.detected_intent,
            },
        )

    def _synthesize_chat_answer(
        self,
        query: str,
        effective_query: str,
        intent: str,
        confidence: float,
        output_style: str,
        model: str,
        docs: List[DocumentRecord],
        kg: KnowledgeGraph,
        retrieved: List[RetrievedChunk],
    ) -> str:
        if not kg.sentences:
            return (
                "No readable text was found inside the selected file(s). "
                "If you uploaded a scanned PDF or image-only file, upload a text-based PDF, DOCX, PPTX, XLSX, Markdown, or TXT document."
            )

        doc_names = ", ".join(d.filename for d in docs)
        is_resume = any(d.doc_category_hint == "resume" for d in docs)
        if output_style == "concise" or model == "axiom-fast-v2":
            max_sentences = 5
        elif output_style == "detailed" or model == "axiom-deep-v2":
            max_sentences = 18
        else:
            max_sentences = 12

        # 1. Explicit JSON format requested
        if output_style == "json" or re.search(r"\bjson\b", query.lower()):
            ranked_idx = ml_suite.rank_texts_hybrid(
                effective_query, [s.text for s in kg.sentences], top_k=max_sentences
            )
            payload = {
                "documents": [{"filename": d.filename, "detected_category": d.doc_category_hint} for d in docs],
                "detected_intent": intent,
                "candidate_name": kg.candidate_name or None,
                "skills_by_group": kg.skills_by_group,
                "key_topics": kg.keyphrases[:10],
                "metrics": [m[0] for m in kg.metrics[:10]],
                "definitions": [{"term": d.term, "definition": d.definition, "source": d.section} for d in kg.definitions[:8]],
                "top_matching_facts": [
                    {
                        "text": kg.sentences[i].text,
                        "source": f"{kg.sentences[i].filename} ({kg.sentences[i].section})",
                        "score": score,
                    }
                    for i, score in ranked_idx
                ],
            }
            return f"### Extracted Structured Data\n```json\n{json.dumps(payload, indent=2, ensure_ascii=False)}\n```"

        # 2. Explicit Table or Structured Extraction intent
        if output_style == "table" or intent == "extract_structured":
            return self._render_structured_extraction(query, docs, kg, retrieved)

        # 3. User asked AI to ask THEM questions in chat
        if intent == "ask_user_questions":
            q_req = PrepareQuestionsRequest(
                doc_ids=[d.id for d in docs],
                question_type="interview" if (is_resume or "interview" in query.lower()) else "mixed",
                difficulty="mixed",
                count=8,
                focus_topic=self._extract_focus_phrase(query),
                model=model,
            )
            bank, _ = self.prepare_questions(q_req, docs)
            lines = [
                f"### Questions for You *(Detected: {bank.detected_domain})*",
                f"Here are **{len(bank.questions)} tailored questions** grounded in **{doc_names}**. *(Switch to **AI Asks You (Coach)** for interactive turn-by-turn grading!)*\n",
            ]
            for q in bank.questions:
                lines.append(f"**{q.id}. [{q.difficulty.upper()} · {q.question_type}] {q.question}**")
                if q.options:
                    lines.append("   " + " | ".join(f"`{o}`" for o in q.options))
                lines.append(f"   *Anchor:* {q.source_reference}\n")
            return "\n".join(lines)

        # 4. User asked to prepare questions / what questions will be asked
        if intent == "prepare_questions":
            wants_interview = is_resume or "interview" in query.lower() or "viva" in query.lower()
            q_req = PrepareQuestionsRequest(
                doc_ids=[d.id for d in docs],
                question_type="interview" if wants_interview else "mixed",
                difficulty="mixed",
                count=10,
                focus_topic=self._extract_focus_phrase(query),
                model=model,
            )
            bank, _ = self.prepare_questions(q_req, docs)
            lines = [
                f"### Expected Questions & Preparation Guide — {bank.document_title}",
                f"*{bank.summary_context}*\n",
            ]
            for q in bank.questions:
                lines.append(f"#### Q{q.id}. {q.question}")
                lines.append(f"*Category:* `{q.question_type}` &middot; *Difficulty:* `{q.difficulty}` &middot; *Source:* {q.source_reference}")
                if q.options:
                    for opt in q.options:
                        lines.append(f"- {opt}")
                lines.append(f"> **How to Answer / Solution:** {q.correct_answer}")
                lines.append(f"> *Why it's asked:* {q.explanation}\n")
            return "\n".join(lines)

        # 5. User asked to prepare notes in chat
        if intent == "prepare_notes":
            style = "resume_brief" if is_resume else "comprehensive"
            notes, _ = self.prepare_notes(
                PrepareNotesRequest(
                    doc_ids=[d.id for d in docs],
                    style=style,
                    focus_topic=self._extract_focus_phrase(query),
                    model=model,
                ),
                docs,
            )
            lines = [f"### {notes.title}", notes.overview, "", "#### Key Takeaways"]
            lines.extend(f"- {t}" for t in notes.key_takeaways)
            lines.append("")
            for sec in notes.sections[:8]:
                lines.append(f"#### {sec.heading} *({sec.source_reference})*")
                if sec.summary:
                    lines.append(sec.summary)
                lines.extend(f"- {b}" for b in sec.bullet_points)
                lines.append("")
            if notes.key_terms_and_facts:
                lines.append("#### Key Terms, Skills & Facts")
                for kt in notes.key_terms_and_facts[:10]:
                    lines.append(f"- **{kt.term}:** {kt.definition}")
            return "\n".join(lines)

        # 6. Compare intent
        if intent == "compare":
            return self._render_comparison_answer(query, kg)

        # 7. Summarize intent
        if intent == "summarize":
            top_indices = ml_suite.textrank_mmr(
                [s.text for s in kg.sentences],
                top_k=min(len(kg.sentences), max_sentences),
                focus_query=self._extract_focus_phrase(query),
            )
            lines = [f"### Comprehensive Summary — {doc_names}"]
            if is_resume and kg.candidate_name:
                lines.append(f"**Profile:** {kg.candidate_name}" + (f" · **Core Stack:** {', '.join(kg.all_skills[:12])}" if kg.all_skills else ""))
            elif kg.keyphrases:
                lines.append(f"**Detected Key Topics:** {', '.join(kg.keyphrases[:10])}")
            lines.append("")

            # Executive overview paragraph
            overview_pts = [kg.sentences[idx].text for idx in top_indices[:4]]
            if overview_pts:
                lines.append("#### Executive Overview")
                lines.append(" ".join(overview_pts))
                lines.append("")

            # Section-by-section synthesis
            by_section: Dict[str, List[SentenceUnit]] = {}
            for u in kg.sentences:
                by_section.setdefault(u.section, []).append(u)
            lines.append("#### Detailed Key Points by Section")
            for sec_name, units in list(by_section.items())[:8]:
                sec_texts = [u.text for u in units]
                picked = ml_suite.textrank_mmr(sec_texts, top_k=min(4, len(sec_texts)))
                lines.append(f"**{sec_name}** *({units[0].filename})*")
                for i in picked:
                    lines.append(f"- {sec_texts[i]}")
                lines.append("")

            if kg.metrics:
                lines.append("**Key Metrics & Numbers:** " + ", ".join(f"`{m[0]}`" for m in kg.metrics[:10]))
            return "\n".join(lines)

        # 8. General Q&A / Explain Concept (Hybrid BM25 + TF-IDF + LSA + Context Window Expansion)
        sent_texts = [s.text for s in kg.sentences]
        ranked = ml_suite.rank_texts_hybrid(effective_query, sent_texts, top_k=min(len(sent_texts), max_sentences))

        q_lower = effective_query.lower()
        matched_defs = [
            d for d in kg.definitions
            if d.term.lower() in q_lower or any(w in d.term.lower() for w in q_lower.split() if len(w) > 3)
        ]

        relevant = [(idx, score) for idx, score in ranked if score > 0.03]
        if not relevant:
            # Fall back to TextRank overview sentences so broad queries still get rich answers.
            tr_idx = ml_suite.textrank_mmr(sent_texts, top_k=min(len(sent_texts), max_sentences))
            relevant = [(i, 0.25) for i in tr_idx]

        # Expand top matches with adjacent sentences in the same section for fuller coherence.
        expanded_indices: List[int] = []
        seen_idx = set()
        for idx, _ in relevant[:3 if output_style == "concise" else 6]:
            for neighbor in (idx - 1, idx, idx + 1):
                if 0 <= neighbor < len(kg.sentences) and neighbor not in seen_idx:
                    if kg.sentences[neighbor].section == kg.sentences[idx].section:
                        seen_idx.add(neighbor)
                        expanded_indices.append(neighbor)
        for idx, _ in relevant:
            if idx not in seen_idx and len(expanded_indices) < max_sentences:
                seen_idx.add(idx)
                expanded_indices.append(idx)

        lines = []
        if matched_defs:
            lines.append("#### Key Definition(s) & Terms")
            for d_item in matched_defs[:3]:
                lines.append(f"- **{d_item.term}** *({d_item.filename} — {d_item.section})*: {d_item.definition}")
            lines.append("")

        if output_style == "concise":
            lines.append("#### Direct Answer")
            for idx in expanded_indices[:5]:
                u = kg.sentences[idx]
                lines.append(f"- {u.text} *[{u.filename} — {u.section}]*")
        else:
            lead_idxs = [idx for idx, _ in relevant[:3]]
            lead_para = " ".join(kg.sentences[i].text for i in lead_idxs)
            lines.append("#### Direct Answer")
            lines.append(f"{lead_para}\n")

            lines.append("#### Detailed Breakdown from Document")
            for idx in expanded_indices[:max_sentences]:
                u = kg.sentences[idx]
                lines.append(f"- {u.text} *[{u.filename} — {u.section}]*")

            if kg.all_skills and any(w in q_lower for w in ("skill", "tech", "stack", "tool", "resume", "project", "work", "experience")):
                lines.append(f"\n**Detected Technical Stack:** {', '.join(kg.all_skills[:14])}")
            if kg.metrics:
                lines.append(f"**Detected Metrics / Dates:** {', '.join(m[0] for m in kg.metrics[:8])}")

        lines.append(
            f"\n*(Local AI intent: `{intent}` · confidence `{round(confidence * 100)}%` · matched `{len(expanded_indices)}` passages)*"
        )
        return "\n".join(lines)

    def _render_structured_extraction(
        self,
        query: str,
        docs: List[DocumentRecord],
        kg: KnowledgeGraph,
        retrieved: List[RetrievedChunk],
    ) -> str:
        lower = query.lower()
        is_resume = any(d.doc_category_hint == "resume" for d in docs)

        if is_resume or any(k in lower for k in ("skill", "project", "experience", "resume", "education", "weak", "gap")):
            lines = ["### Extracted Profile & Resume Data\n"]
            if kg.candidate_name or kg.emails or kg.urls:
                lines.append(
                    f"**Candidate:** {kg.candidate_name or 'Detected from document'} "
                    + (f"| **Email:** {', '.join(kg.emails)} " if kg.emails else "")
                    + (f"| **Links:** {', '.join(kg.urls[:3])}" if kg.urls else "")
                )
                lines.append("")

            if kg.skills_by_group:
                lines.append("| Category | Detected Skills |")
                lines.append("| --- | --- |")
                for grp, items in kg.skills_by_group.items():
                    lines.append(f"| {grp} | {', '.join(items)} |")
                lines.append("")

            if kg.project_bullets or kg.experience_lines:
                lines.append("| Highlights & Impact | Section |")
                lines.append("| --- | --- |")
                seen = set()
                for u in (kg.project_bullets + kg.experience_lines)[:8]:
                    if u.text not in seen:
                        seen.add(u.text)
                        lines.append(f"| {u.text.replace('|', '/')} | {u.section} |")
                lines.append("")

            if "weak" in lower or "gap" in lower:
                gaps = []
                if not kg.metrics:
                    gaps.append("Few quantified metrics (%, x, latency, revenue) were detected — add measurable outcomes.")
                if len(kg.all_skills) < 5:
                    gaps.append("Relatively few explicit technical keywords detected; add a dedicated Skills section.")
                if not kg.urls:
                    gaps.append("No GitHub/LinkedIn/portfolio URL detected in the document.")
                if not gaps:
                    gaps.append("Strong baseline structure! Consider tailoring project bullets with baseline-to-target metrics for the target job description.")
                lines.append("**Automated Resume Diagnostics:**")
                lines.extend(f"- {g}" for g in gaps)
            return "\n".join(lines)

        lines = ["### Extracted Document Knowledge & Data Table\n"]
        if kg.definitions:
            lines.append("| Term / Concept | Explanation / Specification | Source |")
            lines.append("| --- | --- | --- |")
            for d in kg.definitions[:12]:
                lines.append(f"| **{d.term}** | {d.definition.replace('|', '/')} | {d.section} |")
        if kg.requirements_and_actions:
            lines.append("\n**Detected Requirements, Rules & Action Items:**\n")
            lines.append("| Requirement / Action | Source |")
            lines.append("| --- | --- |")
            for r in kg.requirements_and_actions[:8]:
                lines.append(f"| {r.text.replace('|', '/')} | {r.section} |")
        if not kg.definitions and not kg.requirements_and_actions:
            lines.append("| Section | Key Extracted Content |")
            lines.append("| --- | --- |")
            for chunk in retrieved[:6]:
                snippet = chunk.text[:220].replace("\n", " ").replace("|", "/")
                lines.append(f"| {chunk.filename} — {chunk.page_or_section} | {snippet} |")

        if kg.metrics:
            lines.append("\n**Detected Metrics & Numbers:** " + ", ".join(f"`{m[0]}`" for m in kg.metrics[:10]))
        if kg.key_dates:
            lines.append("\n**Detected Dates / Timeline:** " + ", ".join(f"`{dt}`" for dt in kg.key_dates[:10]))
        return "\n".join(lines)

    def _render_comparison_answer(self, query: str, kg: KnowledgeGraph) -> str:
        m = re.search(r"(?:compare|difference between|contrast)\s+(.+?)\s+(?:and|vs\.?|versus)\s+(.+?)(?:\?|$)", query, re.IGNORECASE)
        if m:
            term_a, term_b = m.group(1).strip(), m.group(2).strip()
        else:
            parts = re.split(r"\b(?:vs\.?|versus)\b", query, maxsplit=1, flags=re.IGNORECASE)
            term_a = parts[0].strip()
            term_b = parts[1].strip() if len(parts) > 1 else ""

        sent_texts = [s.text for s in kg.sentences]
        hits_a = ml_suite.rank_texts_hybrid(term_a, sent_texts, top_k=3)
        hits_b = ml_suite.rank_texts_hybrid(term_b or query, sent_texts, top_k=3)

        lines = [f"### Comparison: {term_a} vs {term_b or 'Related Concepts'}\n"]
        if kg.comparisons:
            lines.append("**Direct Contrast Statements in Document:**")
            for u in kg.comparisons[:3]:
                lines.append(f"- {u.text} *[{u.section}]*")
            lines.append("")

        lines.append("| Aspect / Subject | Relevant Points from Document | Source |")
        lines.append("| --- | --- | --- |")
        for idx, _ in hits_a:
            u = kg.sentences[idx]
            lines.append(f"| **{term_a}** | {u.text.replace('|', '/')} | {u.section} |")
        if term_b:
            for idx, _ in hits_b:
                u = kg.sentences[idx]
                lines.append(f"| **{term_b}** | {u.text.replace('|', '/')} | {u.section} |")
        return "\n".join(lines)

    @staticmethod
    def _extract_focus_phrase(query: str) -> str:
        cleaned = re.sub(
            r"\b(prepare|make|create|generate|ask|me|some|few|please|from|based on|according to|this|the|document|notes|questions|mcqs|quiz)\b",
            " ",
            query,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" ?.,")
        return cleaned if len(cleaned) >= 3 else ""

    # ---------------- Question Bank Preparation ----------------
    def prepare_questions(
        self,
        req: PrepareQuestionsRequest,
        docs: List[DocumentRecord],
    ) -> Tuple[QuestionBankOutput, str]:
        model = self.resolve_model(req.model)
        kg = extract_knowledge(docs)
        doc_names = ", ".join(d.filename for d in docs)
        primary_cat = docs[0].doc_category_hint if docs else "general"
        is_resume = any(d.doc_category_hint == "resume" for d in docs)

        if not kg.sentences:
            return (
                QuestionBankOutput(
                    document_title=doc_names,
                    detected_domain=primary_cat,
                    summary_context="No extractable text found in the uploaded file.",
                    questions=[],
                ),
                model,
            )

        # Rank sentences around focus_topic if provided, else use TextRank centrality.
        sent_texts = [s.text for s in kg.sentences]
        if req.focus_topic.strip():
            ranked_indices = [i for i, _ in ml_suite.rank_texts_hybrid(req.focus_topic, sent_texts, top_k=min(len(sent_texts), 30))]
        else:
            ranked_indices = ml_suite.textrank_mmr(sent_texts, top_k=min(len(sent_texts), 30))
        prioritized_units = [kg.sentences[i] for i in ranked_indices]

        # Build distractor vocabulary from the document itself.
        distractor_pool: List[str] = []
        for item in [d.term for d in kg.definitions] + kg.all_skills + kg.keyphrases:
            if item and item not in distractor_pool:
                distractor_pool.append(item)
        for fallback in _FALLBACK_DISTRACTOR_POOL:
            if fallback not in distractor_pool:
                distractor_pool.append(fallback)

        if req.question_type == "mixed":
            type_cycle = (
                ["interview", "mcq", "short_answer", "true_false"]
                if is_resume
                else ["mcq", "short_answer", "true_false", "long_answer"]
            )
        else:
            type_cycle = [req.question_type]

        diff_cycle = ["easy", "medium", "hard"] if req.difficulty == "mixed" else [req.difficulty]

        questions: List[PreparedQuestion] = []
        used_stems = set()
        cursor = 0

        for q_num in range(1, req.count + 1):
            q_type = type_cycle[(q_num - 1) % len(type_cycle)]
            difficulty = diff_cycle[(q_num - 1) % len(diff_cycle)]

            built = self._build_single_question(
                q_id=q_num,
                q_type=q_type,
                difficulty=difficulty,
                kg=kg,
                prioritized_units=prioritized_units,
                distractor_pool=distractor_pool,
                is_resume=is_resume,
                cursor=cursor,
                used_stems=used_stems,
            )
            cursor += 1
            if built is not None:
                used_stems.add(built.question.lower()[:60])
                questions.append(built)

        domain_map = {
            "resume": "Resume / Candidate Profile",
            "study_material": "Academic / Study Material",
            "technical_doc": "Technical Specification / Architecture",
            "business_report": "Business / Policy / Operations Report",
            "spreadsheet_or_data": "Spreadsheet / Structured Dataset",
            "general": "General Document",
        }
        domain_label = domain_map.get(primary_cat, f"Document Analysis ({primary_cat})")
        return (
            QuestionBankOutput(
                document_title=kg.candidate_name or doc_names,
                detected_domain=domain_label,
                summary_context=(
                    f"Generated {len(questions)} {req.question_type} question(s) using AxiomDocs Local AI"
                    + (f" focused on '{req.focus_topic}'." if req.focus_topic.strip() else f" across {len(docs)} document(s).")
                ),
                questions=questions,
            ),
            model,
        )

    def _pick_distractors(self, correct: str, pool: List[str], seed: int) -> Tuple[List[str], str]:
        correct_clean = correct.strip()
        distractors = [
            item for item in pool
            if item.lower() != correct_clean.lower()
            and item.lower() not in correct_clean.lower()
            and correct_clean.lower() not in item.lower()
        ]
        chosen = distractors[:3]
        while len(chosen) < 3:
            chosen.append(f"Alternative Concept {len(chosen) + 1}")
        options = list(chosen)
        insert_pos = seed % 4
        options.insert(insert_pos, correct_clean)
        return options, correct_clean

    def _build_single_question(
        self,
        q_id: int,
        q_type: str,
        difficulty: str,
        kg: KnowledgeGraph,
        prioritized_units: List[SentenceUnit],
        distractor_pool: List[str],
        is_resume: bool,
        cursor: int,
        used_stems: set,
    ) -> Optional[PreparedQuestion]:
        # 1. MCQ
        if q_type == "mcq":
            if kg.definitions:
                d = kg.definitions[cursor % len(kg.definitions)]
                stem = f"According to '{d.section}', which term or concept matches: \"{d.definition}\"?"
                if stem.lower()[:60] not in used_stems and d.term.lower() not in d.definition.lower():
                    opts, ans = self._pick_distractors(d.term, distractor_pool, q_id)
                    return PreparedQuestion(
                        id=q_id,
                        question_type="mcq",
                        difficulty=difficulty,
                        question=stem,
                        options=opts,
                        correct_answer=ans,
                        explanation=f"{d.term}: {d.definition}",
                        source_reference=f"{d.filename} — {d.section}",
                    )

            unit = prioritized_units[cursor % len(prioritized_units)]
            # Mask a known skill or keyphrase inside the sentence for an authentic cloze MCQ.
            target_term = next(
                (t for t in (kg.all_skills + kg.keyphrases) if re.search(rf"\b{re.escape(t)}\b", unit.text, re.IGNORECASE)),
                None,
            )
            if target_term:
                masked = re.sub(rf"\b{re.escape(target_term)}\b", "______", unit.text, count=1, flags=re.IGNORECASE)
                opts, ans = self._pick_distractors(target_term, distractor_pool, q_id)
                return PreparedQuestion(
                    id=q_id,
                    question_type="mcq",
                    difficulty=difficulty,
                    question=f"Fill in the blank based on '{unit.section}': {masked}",
                    options=opts,
                    correct_answer=ans,
                    explanation=f"Exact statement in document: {unit.text}",
                    source_reference=f"{unit.filename} — {unit.section}",
                )

        # 2. True / False
        if q_type == "true_false":
            unit = prioritized_units[cursor % len(prioritized_units)]
            make_true = (q_id % 2 == 1)
            if make_true:
                return PreparedQuestion(
                    id=q_id,
                    question_type="true_false",
                    difficulty=difficulty,
                    question=f"True or False: {unit.text}",
                    options=["True", "False"],
                    correct_answer="True",
                    explanation=f"Verified directly in {unit.filename} ({unit.section}).",
                    source_reference=f"{unit.filename} — {unit.section}",
                )

            # Create a factual perturbation for False
            perturbed = unit.text
            swapped = False
            for term in kg.all_skills + kg.keyphrases:
                if re.search(rf"\b{re.escape(term)}\b", perturbed):
                    alt = next((x for x in distractor_pool if x.lower() != term.lower()), None)
                    if alt:
                        perturbed = re.sub(rf"\b{re.escape(term)}\b", alt, perturbed, count=1)
                        swapped = True
                        break
            if not swapped:
                if " is " in perturbed:
                    perturbed = perturbed.replace(" is ", " is NOT ", 1)
                elif " reduces " in perturbed:
                    perturbed = perturbed.replace(" reduces ", " increases ", 1)
                else:
                    perturbed = f"The document states the exact opposite of: {perturbed}"

            return PreparedQuestion(
                id=q_id,
                question_type="true_false",
                difficulty=difficulty,
                question=f"True or False: {perturbed}",
                options=["True", "False"],
                correct_answer="False",
                explanation=f"False — the document actually states: \"{unit.text}\"",
                source_reference=f"{unit.filename} — {unit.section}",
            )

        # 3. Interview / Applied Question
        if q_type == "interview":
            if is_resume:
                pool = kg.project_bullets + kg.experience_lines
                if pool and cursor < len(pool) * 2:
                    unit = pool[cursor % len(pool)]
                    snippet = unit.text[:240]
                    low = unit.text.lower()
                    if any(w in low for w in ("coordinator", "led", "managed", "served", "team", "organized")):
                        question = (
                            f"Regarding your role ('{snippet}'), what challenges did you face coordinating stakeholders or teams, "
                            "how did you resolve conflicts, and what concrete outcome did you deliver?"
                        )
                        ans = (
                            f"Structure your answer with STAR (Situation, Task, Action, Result) grounded in '{unit.section}': "
                            "describe your scope, decision-making process, collaboration approach, and final impact."
                        )
                    elif any(m[1] == unit.text for m in kg.metrics):
                        question = (
                            f"You highlighted '{snippet}'. How did you measure that result, what was the baseline beforehand, "
                            "and which technical optimization drove the biggest gain?"
                        )
                        ans = (
                            "Walk through the baseline metrics, benchmarking methodology, bottleneck diagnosis, "
                            f"and exact technical changes implemented using your stack ({', '.join(kg.all_skills[:6]) or 'relevant tools'})."
                        )
                    elif cursor % 2 == 0:
                        question = (
                            f"Walk me through the end-to-end architecture behind: '{snippet}'. "
                            "What key engineering trade-offs, failure modes, and scalability considerations did you evaluate?"
                        )
                        ans = (
                            f"Cover data flow, component boundaries, technology choices ({', '.join(kg.all_skills[:6]) or 'core tools'}), "
                            "latency/accuracy trade-offs, and how you tested reliability."
                        )
                    else:
                        question = (
                            f"In '{snippet}', why did you select those specific technologies/algorithms over alternatives, "
                            "and what would you redesign if scaling this 10x today?"
                        )
                        ans = (
                            "Compare your chosen stack against alternatives (cost, latency, maintainability), "
                            "and explain caching, indexing, async workers, or partitioning for 10x scale."
                        )
                    return PreparedQuestion(
                        id=q_id,
                        question_type="interview",
                        difficulty=difficulty,
                        question=question,
                        options=[],
                        correct_answer=ans,
                        explanation=f"Directly grounded in profile statement: \"{unit.text}\"",
                        source_reference=f"{unit.filename} — {unit.section}",
                    )
                if len(kg.all_skills) >= 2:
                    s1 = kg.all_skills[cursor % len(kg.all_skills)]
                    s2 = kg.all_skills[(cursor + 1) % len(kg.all_skills)]
                    return PreparedQuestion(
                        id=q_id,
                        question_type="interview",
                        difficulty=difficulty,
                        question=(
                            f"Your profile lists both {s1} and {s2}. How have you combined them in a production workflow, "
                            f"and what performance or debugging pitfalls do you watch out for when working with {s1}?"
                        ),
                        options=[],
                        correct_answer=(
                            f"Explain a real use case connecting {s1} and {s2}, best practices for performance/testing, "
                            "and concrete debugging techniques."
                        ),
                        explanation=f"Targets core listed skills: {s1}, {s2}.",
                        source_reference="Detected Technical Stack",
                    )

            unit = prioritized_units[cursor % len(prioritized_units)]
            topic = next((k for k in kg.keyphrases + kg.all_skills if k.lower() in unit.text.lower()), unit.section)
            return PreparedQuestion(
                id=q_id,
                question_type="interview",
                difficulty=difficulty,
                question=f"How would you apply or defend the concept in '{topic}' in a real-world scenario, based on: \"{unit.text[:200]}\"?",
                options=[],
                correct_answer=unit.text,
                explanation=f"Tests applied understanding of {unit.section}.",
                source_reference=f"{unit.filename} — {unit.section}",
            )

        # 4. Short / Long Answer
        if kg.definitions and q_type == "short_answer" and cursor < len(kg.definitions):
            d = kg.definitions[cursor % len(kg.definitions)]
            return PreparedQuestion(
                id=q_id,
                question_type="short_answer",
                difficulty=difficulty,
                question=f"Define '{d.term}' and explain its significance based on '{d.section}'.",
                options=[],
                correct_answer=d.definition,
                explanation=f"Extracted definition from {d.section}.",
                source_reference=f"{d.filename} — {d.section}",
            )

        unit = prioritized_units[cursor % len(prioritized_units)]
        prefix = (
            f"Analyze in detail (with mechanisms and supporting facts from '{unit.section}'):"
            if q_type == "long_answer"
            else f"Briefly explain based on '{unit.section}':"
        )
        topic_hint = next((k for k in kg.keyphrases + kg.all_skills if k.lower() in unit.text.lower()), unit.section)
        return PreparedQuestion(
            id=q_id,
            question_type=q_type if q_type in {"short_answer", "long_answer"} else "short_answer",
            difficulty=difficulty,
            question=f"{prefix} What does the document establish regarding {topic_hint}?",
            options=[],
            correct_answer=unit.text,
            explanation=f"Core statement ranked by TextRank/semantic relevance in {unit.section}.",
            source_reference=f"{unit.filename} — {unit.section}",
        )

    # ---------------- Notes & Flashcards Preparation ----------------
    def prepare_notes(
        self,
        req: PrepareNotesRequest,
        docs: List[DocumentRecord],
    ) -> Tuple[StudyNotesOutput, str]:
        model = self.resolve_model(req.model)
        kg = extract_knowledge(docs)
        doc_names = ", ".join(d.filename for d in docs)
        is_resume = any(d.doc_category_hint == "resume" for d in docs)

        if not kg.sentences:
            return (
                StudyNotesOutput(
                    title=doc_names,
                    document_type="Empty / Non-Text File",
                    overview="No extractable text found in the uploaded file.",
                    key_takeaways=[],
                    sections=[],
                    key_terms_and_facts=[],
                    flashcards=[],
                ),
                model,
            )

        sent_texts = [s.text for s in kg.sentences]
        overview_idx = ml_suite.textrank_mmr(sent_texts, top_k=3, focus_query=req.focus_topic)
        overview = " ".join(kg.sentences[i].text for i in overview_idx)

        takeaway_count = 4 if req.style == "cheat_sheet" else 6
        takeaway_idx = ml_suite.textrank_mmr(sent_texts, top_k=takeaway_count, focus_query=req.focus_topic)
        key_takeaways = [kg.sentences[i].text for i in takeaway_idx]

        # Build structured sections
        sections: List[NoteSection] = []
        if req.style == "executive_brief":
            if kg.requirements_and_actions:
                sections.append(
                    NoteSection(
                        heading="Requirements, Rules & Action Items",
                        summary="Actionable obligations, recommendations, and deliverables extracted from the document.",
                        bullet_points=[r.text for r in kg.requirements_and_actions[:8]],
                        source_reference=doc_names,
                    )
                )
            if kg.metrics or kg.key_dates:
                metric_bullets = [f"{m[0]} — {m[1]}" for m in kg.metrics[:6]]
                if kg.key_dates:
                    metric_bullets.append(f"Key Dates / Periods Referenced: {', '.join(kg.key_dates[:10])}")
                sections.append(
                    NoteSection(
                        heading="Key Metrics, Figures & Timeline",
                        summary="Quantitative indicators and chronological anchors detected across sections.",
                        bullet_points=metric_bullets,
                        source_reference=doc_names,
                    )
                )
            by_section: Dict[str, List[SentenceUnit]] = {}
            for u in kg.sentences:
                by_section.setdefault(u.section, []).append(u)
            for sec_name, units in list(by_section.items())[:6]:
                sec_texts = [u.text for u in units]
                picked = ml_suite.textrank_mmr(sec_texts, top_k=min(3, len(sec_texts)), focus_query=req.focus_topic)
                picked_texts = [sec_texts[i] for i in picked]
                sections.append(
                    NoteSection(
                        heading=sec_name,
                        summary=picked_texts[0] if picked_texts else "",
                        bullet_points=picked_texts,
                        source_reference=f"{units[0].filename} — {sec_name}",
                    )
                )
        elif req.style == "resume_brief" or (is_resume and req.style == "comprehensive"):
            if kg.skills_by_group:
                sections.append(
                    NoteSection(
                        heading="Technical Stack & Skills Breakdown",
                        summary=f"Detected {len(kg.all_skills)} distinct technical skills across {len(kg.skills_by_group)} categories.",
                        bullet_points=[f"{grp}: {', '.join(items)}" for grp, items in kg.skills_by_group.items()],
                        source_reference=doc_names,
                    )
                )
            if kg.project_bullets or kg.experience_lines:
                bullets = []
                seen = set()
                for u in kg.project_bullets + kg.experience_lines:
                    if u.text not in seen:
                        seen.add(u.text)
                        bullets.append(u.text)
                sections.append(
                    NoteSection(
                        heading="Projects, Experience & Quantified Impact",
                        summary="Action-oriented contributions and measurable achievements extracted from the document.",
                        bullet_points=bullets[:8],
                        source_reference=doc_names,
                    )
                )
            if kg.education_lines:
                sections.append(
                    NoteSection(
                        heading="Education & Credentials",
                        summary="Academic background and qualifications.",
                        bullet_points=[u.text for u in kg.education_lines[:4]],
                        source_reference=doc_names,
                    )
                )
        else:
            # Group sentences by section label and apply TextRank + MMR per section.
            by_section: Dict[str, List[SentenceUnit]] = {}
            for u in kg.sentences:
                by_section.setdefault(u.section, []).append(u)

            bullets_per_sec = 4 if req.style == "cheat_sheet" else 7
            for sec_name, units in list(by_section.items())[:12]:
                sec_texts = [u.text for u in units]
                picked = ml_suite.textrank_mmr(sec_texts, top_k=min(bullets_per_sec, len(sec_texts)), focus_query=req.focus_topic)
                picked_texts = [sec_texts[i] for i in picked]
                summary_text = " ".join(picked_texts[:2]) if picked_texts else ""
                sections.append(
                    NoteSection(
                        heading=sec_name,
                        summary=summary_text,
                        bullet_points=picked_texts,
                        source_reference=f"{units[0].filename} — {sec_name}",
                    )
                )

        # Glossary / Key Terms
        key_terms: List[KeyTerm] = [
            KeyTerm(term=d.term, definition=d.definition)
            for d in kg.definitions[:10]
        ]
        if len(key_terms) < 4:
            for expr, sent, _ in kg.formulas[:4]:
                key_terms.append(KeyTerm(term=expr, definition=sent))
        if len(key_terms) < 4 and kg.all_skills:
            for skill in kg.all_skills[:6]:
                match_sent = next((s.text for s in kg.sentences if skill.lower() in s.text.lower()), "")
                if match_sent:
                    key_terms.append(KeyTerm(term=skill, definition=match_sent))

        # Active-recall Flashcards
        flashcards: List[Flashcard] = []
        for d in kg.definitions[:5]:
            flashcards.append(Flashcard(front=f"What is {d.term}?", back=d.definition))
        for metric, sent, _ in kg.metrics[:3]:
            if len(flashcards) < 8:
                flashcards.append(Flashcard(front=f"What achievement or fact involves {metric}?", back=sent))
        for u in [kg.sentences[i] for i in takeaway_idx]:
            if len(flashcards) >= 8:
                break
            topic = next((k for k in kg.keyphrases + kg.all_skills if k.lower() in u.text.lower()), u.section)
            flashcards.append(Flashcard(front=f"Key insight about {topic} ({u.section})?", back=u.text))

        doc_type_labels = {
            "comprehensive": "Comprehensive Structured Notes",
            "executive_brief": "Executive & Action Brief",
            "cheat_sheet": "Quick-Reference Cheat Sheet",
            "exam_prep": "High-Yield Exam Prep Notes",
            "resume_brief": "Profile & Resume Brief",
        }
        return (
            StudyNotesOutput(
                title=f"{kg.candidate_name or doc_names} — {doc_type_labels.get(req.style, 'Notes')}",
                document_type=doc_type_labels.get(req.style, "Study Notes"),
                overview=overview,
                key_takeaways=key_takeaways,
                sections=sections,
                key_terms_and_facts=key_terms[:12],
                flashcards=flashcards[:8],
            ),
            model,
        )

    # ---------------- Interactive Coach / Mock Interviewer ----------------
    def start_coach_session(
        self,
        req: CoachStartRequest,
        docs: List[DocumentRecord],
        session_id: str,
    ) -> CoachTurnResponse:
        model = self.resolve_model(req.model)
        kg = extract_knowledge(docs)
        if not kg.sentences:
            raise ValueError("Selected document(s) contain no extractable text for questioning.")

        first_q = self._generate_coach_question(
            kg=kg,
            persona=req.persona,
            difficulty="medium" if req.difficulty == "adaptive" else req.difficulty,
            focus_topic=req.focus_topic,
            custom_goal=req.custom_goal,
            asked_questions=[],
            turn_index=0,
        )

        session = CoachSessionRecord(
            session_id=session_id,
            doc_ids=[d.id for d in docs],
            persona=req.persona,
            difficulty=req.difficulty,
            focus_topic=req.focus_topic,
            custom_goal=req.custom_goal,
            turn_number=1,
            current_question=first_q,
            history=[{"turn": 1, "question": first_q.model_dump()}],
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        store.save_coach_session(session)

        return CoachTurnResponse(
            session_id=session_id,
            turn_number=1,
            question=first_q,
            model=model,
        )

    def evaluate_coach_answer(
        self,
        req: CoachAnswerRequest,
        session: CoachSessionRecord,
        docs: List[DocumentRecord],
    ) -> CoachAnswerResponse:
        model = self.resolve_model(req.model)
        kg = extract_knowledge(docs)
        cur = session.current_question

        score, verdict, strengths, missing, sim_score = ml_suite.grade_answer(
            user_answer=req.user_answer,
            ideal_answer=cur.ideal_answer or " ".join(cur.what_to_cover),
            what_to_cover=cur.what_to_cover,
        )

        next_q: Optional[CoachQuestionOutput] = None
        if req.request_next:
            asked = [h["question"]["question"] for h in session.history if "question" in h]
            next_diff = session.difficulty
            if next_diff == "adaptive":
                next_diff = "hard" if score >= 8 else "medium" if score >= 5 else "easy"
            next_q = self._generate_coach_question(
                kg=kg,
                persona=session.persona,
                difficulty=next_diff,
                focus_topic=session.focus_topic,
                custom_goal=session.custom_goal,
                asked_questions=asked,
                turn_index=session.turn_number,
            )

        evaluation = CoachEvaluationOutput(
            score=score,
            verdict=verdict,  # type: ignore[arg-type]
            strengths=strengths or (["Relevant attempt captured." ] if score >= 4 else []),
            missing_points=missing,
            ideal_answer=cur.ideal_answer or "; ".join(cur.what_to_cover),
            source_reference=cur.source_reference,
            semantic_similarity=sim_score,
            next_question=next_q,
        )

        session.history.append(
            {
                "turn": session.turn_number,
                "user_answer": req.user_answer,
                "evaluation": evaluation.model_dump(),
            }
        )
        if next_q is not None:
            session.turn_number += 1
            session.current_question = next_q
            session.history.append({"turn": session.turn_number, "question": next_q.model_dump()})
        store.save_coach_session(session)

        return CoachAnswerResponse(
            session_id=session.session_id,
            turn_number=session.turn_number,
            evaluation=evaluation,
            model=model,
        )

    def skip_coach_question(
        self,
        req: CoachSkipRequest,
        session: CoachSessionRecord,
        docs: List[DocumentRecord],
    ) -> CoachTurnResponse:
        model = self.resolve_model(req.model)
        kg = extract_knowledge(docs)
        asked = [h["question"]["question"] for h in session.history if "question" in h]
        next_q = self._generate_coach_question(
            kg=kg,
            persona=session.persona,
            difficulty="medium" if session.difficulty == "adaptive" else session.difficulty,
            focus_topic=session.focus_topic,
            custom_goal=session.custom_goal,
            asked_questions=asked,
            turn_index=session.turn_number,
        )
        session.turn_number += 1
        session.current_question = next_q
        session.history.append({"turn": session.turn_number, "question": next_q.model_dump()})
        store.save_coach_session(session)
        return CoachTurnResponse(
            session_id=session.session_id,
            turn_number=session.turn_number,
            question=next_q,
            model=model,
        )

    def _generate_coach_question(
        self,
        kg: KnowledgeGraph,
        persona: str,
        difficulty: str,
        focus_topic: str,
        custom_goal: str,
        asked_questions: List[str],
        turn_index: int,
    ) -> CoachQuestionOutput:
        sent_texts = [s.text for s in kg.sentences]
        if focus_topic.strip():
            order = [i for i, _ in ml_suite.rank_texts_hybrid(focus_topic, sent_texts, top_k=len(sent_texts))]
        else:
            order = ml_suite.textrank_mmr(sent_texts, top_k=min(len(sent_texts), 20))

        # Choose candidate pools appropriate to persona
        candidates: List[Tuple[str, str, str, List[str], str]] = []
        # tuple: (question, q_type, hint, what_to_cover, source_ref)

        if persona == "interviewer":
            for u in kg.project_bullets + kg.experience_lines:
                keywords = [k for k in kg.all_skills + kg.keyphrases if k.lower() in u.text.lower()][:4]
                if not keywords:
                    keywords = [w for w in u.text.split() if len(w) > 5][:4]
                candidates.append((
                    f"Walk me through this experience/project from your document: \"{u.text[:140]}\". What design decisions and measurable outcomes mattered most?",
                    "Technical & Project Deep-Dive",
                    f"Reference specific tools ({', '.join(keywords[:3]) or 'your stack'}) and measurable impact.",
                    keywords or ["Problem context", "Architecture", "Impact"],
                    f"{u.filename} — {u.section} || {u.text}",
                ))

        for d in kg.definitions:
            keywords = [w for w in d.definition.split() if len(w) > 4][:4]
            candidates.append((
                f"In your own words, what is {d.term} and how is it described in '{d.section}'?",
                "Concept Check" if persona == "tutor" else "Oral Exam",
                f"Focus on the core purpose of {d.term} in {d.section}.",
                [d.term] + keywords[:3],
                f"{d.filename} — {d.section} || {d.definition}",
            ))

        for idx in order:
            u = kg.sentences[idx]
            topic = next((k for k in kg.keyphrases + kg.all_skills if k.lower() in u.text.lower()), u.section)
            keywords = [w.strip(".,;:") for w in u.text.split() if len(w.strip(".,;:")) > 5][:4]
            prompt = (
                f"[{custom_goal}] Based on '{u.section}', explain: {topic}?"
                if persona == "custom" and custom_goal.strip()
                else f"Based on '{u.section}', how does {topic} work or what key point is made about it?"
            )
            candidates.append((
                prompt,
                "Viva Examination" if persona == "viva_examiner" else "Concept Deep-Dive",
                f"Mention: {', '.join(keywords[:2]) or u.section}",
                keywords or [topic],
                f"{u.filename} — {u.section} || {u.text}",
            ))

        # Pick first candidate not yet asked
        asked_lower = {q.lower()[:70] for q in asked_questions}
        chosen = None
        for i in range(len(candidates)):
            cand = candidates[(turn_index + i) % len(candidates)]
            if cand[0].lower()[:70] not in asked_lower:
                chosen = cand
                break
        if chosen is None:
            chosen = candidates[turn_index % len(candidates)]

        q_text, q_type, hint, cover, raw_src = chosen
        source_ref, _, ideal = raw_src.partition(" || ")
        return CoachQuestionOutput(
            question=q_text,
            question_type=q_type,
            difficulty=difficulty if difficulty in {"easy", "medium", "hard"} else "medium",
            hint=hint,
            what_to_cover=cover[:4],
            ideal_answer=ideal,
            source_reference=source_ref,
        )


local_ai_engine = LocalAIEngine()
