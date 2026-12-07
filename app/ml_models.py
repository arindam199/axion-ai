"""Custom local ML models: trained Document Classifier, Query Intent Classifier, LSA Retriever, TextRank Summarizer, and Semantic Grader."""

from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer

from app.config import DATA_DIR

MODEL_BUNDLE_PATH = DATA_DIR / "models" / "axiomdocs_ml.joblib"

_TOKEN_RE = re.compile(r"[A-Za-z0-9_+#.-]{2,}")
_STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
    "have", "has", "had", "will", "would", "can", "could", "should", "what",
    "when", "where", "which", "who", "how", "why", "into", "about", "your",
    "you", "our", "their", "they", "them", "been", "being", "than", "then",
    "also", "more", "most", "such", "only", "some", "any", "all", "not", "but",
    "is", "in", "on", "at", "to", "of", "a", "an", "as", "by", "or", "it",
}

DEFAULT_DOC_TRAINING: List[Tuple[str, str]] = [
    # resume
    ("resume curriculum vitae work experience education technical skills projects internships", "resume"),
    ("senior software engineer built microservices fastapi python docker kubernetes reduced latency 40%", "resume"),
    ("b.tech computer science cgpa 8.9 github linkedin certifications awards achievements", "resume"),
    ("machine learning engineer intern trained pytorch models deployed rest api postgresql", "resume"),
    ("full stack developer react nextjs typescript nodejs cloud aws portfolio resume", "resume"),
    ("objective career summary professional experience key skills languages tools frameworks", "resume"),
    ("data analyst internship sql power bi tableau excel dashboard kpi reporting", "resume"),
    ("bachelor of engineering publications hackathons leadership volunteering contact email phone", "resume"),
    ("backend developer designed authentication payment pipeline improved throughput 3x", "resume"),
    ("ai engineer resume projects rag chatbot document qa vector database embeddings", "resume"),
    # study_material
    ("chapter 1 lecture notes introduction to machine learning supervised unsupervised reinforcement learning", "study_material"),
    ("theorem proof definition corollary lemma gradient descent backpropagation loss function", "study_material"),
    ("syllabus unit 2 module 3 exam preparation revision notes key formulas equations", "study_material"),
    ("neural networks activation functions relu sigmoid softmax overfitting regularization dropout", "study_material"),
    ("operating systems deadlock scheduling paging virtual memory semaphore mutex", "study_material"),
    ("database management normalization 1nf 2nf 3nf bcnf acid transactions concurrency control", "study_material"),
    ("data structures algorithms binary search tree graph bfs dfs dynamic programming complexity O(n log n)", "study_material"),
    ("photosynthesis cellular respiration mitosis meiosis genetics dna replication biology textbook", "study_material"),
    ("thermodynamics entropy enthalpy laws of motion newton kinematics physics study guide", "study_material"),
    ("linear algebra eigenvalues eigenvectors matrix decomposition svd calculus derivatives integrals", "study_material"),
    ("transformer self attention query key value positional encoding encoder decoder", "study_material"),
    ("computer networks tcp ip udp osi model routing congestion control http dns", "study_material"),
    # technical_doc
    ("api documentation endpoints request schema response payload authentication bearer token", "technical_doc"),
    ("system architecture diagram deployment workflow docker compose environment variables readme", "technical_doc"),
    ("installation setup configuration guide cli flags troubleshooting changelog v2.0", "technical_doc"),
    ("database schema migration foreign key index constraints specification rfc", "technical_doc"),
    ("sdk reference client initialization streaming events error codes rate limits", "technical_doc"),
    ("microservice architecture message broker kafka consumer producer observability tracing", "technical_doc"),
    ("security specification oauth2 jwt encryption tls certificate rotation policy", "technical_doc"),
    ("software requirements specification functional non-functional acceptance criteria", "technical_doc"),
    # spreadsheet_or_data
    ("sheet 1 csv rows columns revenue profit quarter q1 q2 q3 q4 total sum average", "spreadsheet_or_data"),
    ("dataset student marks attendance percentage grade id name department score", "spreadsheet_or_data"),
    ("sales inventory price quantity sku category discount margin monthly report", "spreadsheet_or_data"),
    ("financial ledger expenses budget forecast variance table metrics spreadsheet", "spreadsheet_or_data"),
    ("employee directory salary department hire date location performance rating", "spreadsheet_or_data"),
    ("benchmark results latency p95 p99 throughput accuracy f1 score precision recall table", "spreadsheet_or_data"),
    # business_report
    ("executive summary quarterly business review stakeholders revenue growth strategic roadmap", "business_report"),
    ("project proposal scope of work deliverables milestones budget timeline terms of agreement", "business_report"),
    ("compliance policy audit findings risk assessment governance controls mitigation plan", "business_report"),
    ("contract service level agreement sla confidentiality clause termination notice liability", "business_report"),
    ("market analysis competitive landscape customer acquisition cost churn retention strategy", "business_report"),
    ("annual report board presentation operational efficiency margin expansion forecast", "business_report"),
    ("meeting minutes action items decisions made follow up owners next quarter targets", "business_report"),
    # general
    ("cover letter dear hiring manager excited to apply for the position", "general"),
    ("article essay opinion analysis historical context narrative discussion", "general"),
    ("user manual quick start welcome handbook overview general information", "general"),
    ("news brief announcement press release event schedule summary", "general"),
    ("product review user feedback survey observations recommendations", "general"),
    ("personal letter essay reflection journal entry general notes", "general"),
]

DEFAULT_INTENT_TRAINING: List[Tuple[str, str]] = [
    # ask_user_questions (user wants the AI to ask THEM questions / quiz / interview them)
    ("ask me questions from this document", "ask_user_questions"),
    ("ask question based on my resume", "ask_user_questions"),
    ("interview me on my resume", "ask_user_questions"),
    ("take my mock interview", "ask_user_questions"),
    ("quiz me on this chapter", "ask_user_questions"),
    ("test my knowledge on these notes", "ask_user_questions"),
    ("ask me viva questions", "ask_user_questions"),
    ("ask me a question to check if i understood", "ask_user_questions"),
    ("tell the ai to ask question", "ask_user_questions"),
    ("can you question me on my projects", "ask_user_questions"),
    # prepare_questions (user wants a generated list / bank of questions & answers)
    ("prepare questions from this document", "prepare_questions"),
    ("prepare qestion according to the document", "prepare_questions"),
    ("what question will be asked in the interview", "prepare_questions"),
    ("what questions can be asked in the interview based on this", "prepare_questions"),
    ("what questions might be asked from this document", "prepare_questions"),
    ("which questions will be asked in my interview or viva", "prepare_questions"),
    ("possible interview questions from my resume", "prepare_questions"),
    ("probable questions and answers for exam", "prepare_questions"),
    ("expected questions from this syllabus", "prepare_questions"),
    ("generate 10 interview questions from my resume", "prepare_questions"),
    ("create mcq quiz questions with answers", "prepare_questions"),
    ("make practice test questions for exam", "prepare_questions"),
    ("give me important questions from this syllabus", "prepare_questions"),
    ("prepare short answer and long answer questions", "prepare_questions"),
    ("generate probable viva questions and answers", "prepare_questions"),
    ("create a question bank on machine learning", "prepare_questions"),
    ("give me 5 conceptual questions", "prepare_questions"),
    # prepare_notes
    ("prepare notes from this document", "prepare_notes"),
    ("make study notes on this subject", "prepare_notes"),
    ("prepare revision notes and flashcards", "prepare_notes"),
    ("create a cheat sheet from this pdf", "prepare_notes"),
    ("turn this chapter into bullet notes", "prepare_notes"),
    ("prepare exam notes with key definitions", "prepare_notes"),
    ("generate flashcards and key terms", "prepare_notes"),
    ("make short notes for quick revision", "prepare_notes"),
    ("prepare structured notes according to the document", "prepare_notes"),
    ("create study guide from uploaded file", "prepare_notes"),
    # extract_structured
    ("extract all skills and tools", "extract_structured"),
    ("list all projects and achievements", "extract_structured"),
    ("give me a table of skills and experience", "extract_structured"),
    ("extract education certifications and contact details", "extract_structured"),
    ("output skills and projects in json format", "extract_structured"),
    ("extract all dates metrics and numbers", "extract_structured"),
    ("list all formulas and definitions in a table", "extract_structured"),
    ("give me structured data from this resume", "extract_structured"),
    ("show all key entities and organizations", "extract_structured"),
    ("extract experience timeline and tech stack", "extract_structured"),
    # summarize
    ("summarize this document", "summarize"),
    ("give me an overview of the file", "summarize"),
    ("what is this document about", "summarize"),
    ("tldr main points and takeaways", "summarize"),
    ("summarize my resume profile", "summarize"),
    ("give a brief summary of chapter 3", "summarize"),
    ("key highlights of this presentation", "summarize"),
    ("main conclusions from this report", "summarize"),
    # compare
    ("compare supervised and unsupervised learning", "compare"),
    ("what is the difference between tcp and udp", "compare"),
    ("contrast bagging vs boosting", "compare"),
    ("compare the two projects in my resume", "compare"),
    ("pros and cons mentioned in the document", "compare"),
    ("differences between section 1 and section 2", "compare"),
    # explain_concept
    ("explain backpropagation clearly", "explain_concept"),
    ("what is gradient descent", "explain_concept"),
    ("how does self attention work", "explain_concept"),
    ("why do we use regularization", "explain_concept"),
    ("define normalization in databases", "explain_concept"),
    ("explain my rag project in simple terms", "explain_concept"),
    ("what does this theorem mean", "explain_concept"),
    ("how does the algorithm work step by step", "explain_concept"),
    # qa_lookup
    ("what percentage latency reduction was achieved", "qa_lookup"),
    ("which university did the candidate graduate from", "qa_lookup"),
    ("how many layers does the architecture have", "qa_lookup"),
    ("when did the internship take place", "qa_lookup"),
    ("what weak spots or gaps exist in my resume", "qa_lookup"),
    ("find information about docker deployment", "qa_lookup"),
    ("which database was used in the project", "qa_lookup"),
    ("give any data about python experience", "qa_lookup"),
]


def _tokenize(text: str) -> List[str]:
    return [
        t.lower()
        for t in _TOKEN_RE.findall(text)
        if t.lower() not in _STOPWORDS
    ]


class LocalMLSuite:
    """Self-contained trained ML classifiers + semantic LSA + TextRank engine."""

    def __init__(self, bundle_path: Path = MODEL_BUNDLE_PATH) -> None:
        self.bundle_path = bundle_path
        self.doc_samples: List[Tuple[str, str]] = list(DEFAULT_DOC_TRAINING)
        self.intent_samples: List[Tuple[str, str]] = list(DEFAULT_INTENT_TRAINING)
        self.doc_classifier: Pipeline = self._build_classifier()
        self.intent_classifier: Pipeline = self._build_classifier(c_value=4.0)
        self._load_or_train()

    @staticmethod
    def _build_classifier(c_value: float = 3.0) -> Pipeline:
        return Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
                ("clf", LogisticRegression(max_iter=600, C=c_value)),
            ]
        )

    def _load_or_train(self) -> None:
        if self.bundle_path.exists():
            try:
                bundle = joblib.load(self.bundle_path)
                if (
                    len(bundle.get("doc_samples", [])) >= len(DEFAULT_DOC_TRAINING)
                    and len(bundle.get("intent_samples", [])) >= len(DEFAULT_INTENT_TRAINING)
                ):
                    self.doc_samples = bundle["doc_samples"]
                    self.intent_samples = bundle["intent_samples"]
                    self.doc_classifier = bundle["doc_classifier"]
                    self.intent_classifier = bundle["intent_classifier"]
                    return
            except Exception:
                pass
        self.train_and_save()

    def train_and_save(self) -> dict:
        doc_texts, doc_labels = zip(*self.doc_samples)
        self.doc_classifier.fit(list(doc_texts), list(doc_labels))

        intent_texts, intent_labels = zip(*self.intent_samples)
        self.intent_classifier.fit(list(intent_texts), list(intent_labels))

        try:
            self.bundle_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(
                {
                    "doc_samples": self.doc_samples,
                    "intent_samples": self.intent_samples,
                    "doc_classifier": self.doc_classifier,
                    "intent_classifier": self.intent_classifier,
                },
                self.bundle_path,
            )
        except OSError:
            pass
        return self.diagnostics()

    def add_intent_example(self, query_text: str, intent_label: str) -> dict:
        valid_intents = {lbl for _, lbl in DEFAULT_INTENT_TRAINING}
        if intent_label not in valid_intents:
            raise ValueError(f"Unknown intent '{intent_label}'. Valid: {', '.join(sorted(valid_intents))}")
        cleaned = query_text.strip()
        if not cleaned:
            raise ValueError("Training query text cannot be empty.")
        self.intent_samples.append((cleaned, intent_label))
        return self.train_and_save()

    def add_doc_example(self, text_sample: str, category_label: str) -> dict:
        valid_cats = {lbl for _, lbl in DEFAULT_DOC_TRAINING}
        if category_label not in valid_cats:
            raise ValueError(f"Unknown category '{category_label}'. Valid: {', '.join(sorted(valid_cats))}")
        cleaned = text_sample.strip()
        if not cleaned:
            raise ValueError("Training document sample cannot be empty.")
        self.doc_samples.append((cleaned, category_label))
        return self.train_and_save()

    def predict_document_category(
        self,
        filename: str,
        text: str,
        mime_type: str = "",
    ) -> Tuple[str, float, Dict[str, float]]:
        if mime_type.startswith("image/"):
            return "image", 0.99, {"image": 0.99}

        sample = f"{filename.replace('_', ' ').replace('-', ' ')} {text[:3500]}".strip()
        if not sample:
            return "general", 0.5, {"general": 0.5}

        probs = self.doc_classifier.predict_proba([sample])[0]
        classes = list(self.doc_classifier.classes_)
        prob_map = {cls: round(float(p), 4) for cls, p in zip(classes, probs)}

        # Combine ML probability with strong explicit filename cues for higher precision.
        lower_name = filename.lower()
        if "resume" in lower_name or re.search(r"(?:^|[^a-z])cv(?:$|[^a-z])", lower_name):
            prob_map["resume"] = min(0.99, prob_map.get("resume", 0.0) + 0.35)
        if any(ext in lower_name for ext in (".csv", ".xlsx", ".xls", ".ods")):
            prob_map["spreadsheet_or_data"] = min(0.99, prob_map.get("spreadsheet_or_data", 0.0) + 0.35)
        if any(k in lower_name for k in ("notes", "study", "lecture", "syllabus", "prep", "guide", "chapter")):
            prob_map["study_material"] = min(0.99, prob_map.get("study_material", 0.0) + 0.30)

        best_cat = max(prob_map, key=lambda k: prob_map[k])
        total = sum(prob_map.values()) or 1.0
        norm_map = {k: round(v / total, 4) for k, v in sorted(prob_map.items(), key=lambda kv: -kv[1])}
        return best_cat, norm_map[best_cat], norm_map

    def predict_query_intent(self, query: str) -> Tuple[str, float, Dict[str, float]]:
        q = query.strip()
        probs = self.intent_classifier.predict_proba([q])[0]
        classes = list(self.intent_classifier.classes_)
        prob_map = {cls: round(float(p), 4) for cls, p in zip(classes, probs)}
        best = max(prob_map, key=lambda k: prob_map[k])

        # Explicit semantic disambiguation for unmistakable user phrasing
        lower = q.lower()
        if any(tok in lower for tok in ("json", "table", "tabular", "csv")) and prob_map.get("extract_structured", 0) > 0.08:
            best = "extract_structured"
        elif any(tok in lower for tok in ("vs", "versus", "difference between", "compare ")) and prob_map.get("compare", 0) > 0.08:
            best = "compare"
        elif any(tok in lower for tok in ("prepare note", "make note", "study note", "cheat sheet", "flashcard")) and prob_map.get("prepare_notes", 0) > 0.08:
            best = "prepare_notes"
        elif any(tok in lower for tok in ("ask me", "quiz me", "interview me", "test me")):
            best = "ask_user_questions"
        elif re.search(r"\b(?:what|which|possible|probable|expected|important|prepare|generate|give)\s+(?:kind\s+of\s+)?questions?\b", lower) or "interview question" in lower:
            best = "prepare_questions"

        return best, max(prob_map.get(best, 0.0), 0.72 if best != max(prob_map, key=lambda k: prob_map[k]) else prob_map[best]), dict(sorted(prob_map.items(), key=lambda kv: -kv[1]))

    @staticmethod
    def rank_texts_hybrid(
        query: str,
        candidates: Sequence[str],
        top_k: int = 8,
    ) -> List[Tuple[int, float]]:
        """Rank candidate passages/sentences via BM25 + TF-IDF cosine + LSA semantic similarity."""
        if not candidates:
            return []

        n = len(candidates)
        query_tokens = _tokenize(query)

        # 1. BM25 scores
        doc_tokens = [_tokenize(c) for c in candidates]
        avg_dl = sum(len(t) for t in doc_tokens) / max(1, n)
        df: Counter[str] = Counter()
        for toks in doc_tokens:
            df.update(set(toks))

        bm25_scores = np.zeros(n, dtype=float)
        k1, b = 1.5, 0.75
        for idx, toks in enumerate(doc_tokens):
            if not toks:
                continue
            tf = Counter(toks)
            dl = len(toks)
            s = 0.0
            for q in query_tokens:
                if q in tf:
                    idf = math.log(1.0 + (n - df[q] + 0.5) / (df[q] + 0.5))
                    freq = tf[q]
                    s += idf * ((freq * (k1 + 1.0)) / (freq + k1 * (1.0 - b + b * (dl / max(1.0, avg_dl)))))
            bm25_scores[idx] = s
        if bm25_scores.max() > 0:
            bm25_scores = bm25_scores / bm25_scores.max()

        # 2. TF-IDF + LSA cosine scores
        tfidf_scores = np.zeros(n, dtype=float)
        lsa_scores = np.zeros(n, dtype=float)
        try:
            vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
            mat = vec.fit_transform(list(candidates) + [query])
            doc_mat = mat[:-1]
            q_vec = mat[-1]
            cos_sim = (doc_mat @ q_vec.T).toarray().ravel()
            tfidf_scores = np.clip(cos_sim, 0.0, 1.0)

            n_comp = min(24, doc_mat.shape[0] - 1, doc_mat.shape[1] - 1)
            if n_comp >= 3:
                svd = TruncatedSVD(n_components=n_comp, random_state=42)
                norm = Normalizer(copy=False)
                all_lsa = norm.fit_transform(svd.fit_transform(mat))
                lsa_cos = all_lsa[:-1] @ all_lsa[-1]
                lsa_scores = np.clip(lsa_cos, 0.0, 1.0)
        except Exception:
            pass

        blended = 0.45 * bm25_scores + 0.35 * tfidf_scores + 0.20 * lsa_scores
        order = np.argsort(-blended)[:top_k]
        return [(int(i), round(float(blended[i]), 4)) for i in order]

    @staticmethod
    def textrank_mmr(
        sentences: Sequence[str],
        top_k: int = 5,
        focus_query: str = "",
        diversity: float = 0.72,
    ) -> List[int]:
        """Select high-centrality, non-redundant sentence indices using TextRank + MMR."""
        n = len(sentences)
        if n == 0:
            return []
        if n <= top_k:
            return list(range(n))

        try:
            vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
            x = vec.fit_transform(list(sentences))
            sim = (x @ x.T).toarray()
        except Exception:
            return list(range(min(top_k, n)))

        np.fill_diagonal(sim, 0.0)
        row_sums = sim.sum(axis=1, keepdims=True)
        trans = np.divide(sim, row_sums, out=np.full_like(sim, 1.0 / n), where=row_sums > 0)

        scores = np.full(n, 1.0 / n, dtype=float)
        damping = 0.85
        for _ in range(25):
            scores = (1.0 - damping) / n + damping * (trans.T @ scores)

        if focus_query.strip():
            focus_ranked = dict(LocalMLSuite.rank_texts_hybrid(focus_query, sentences, top_k=n))
            f_arr = np.array([focus_ranked.get(i, 0.0) for i in range(n)])
            if f_arr.max() > 0:
                scores = 0.45 * (scores / (scores.max() or 1.0)) + 0.55 * f_arr

        # MMR selection to avoid redundant sentences
        selected: List[int] = []
        remaining = set(range(n))
        norm_scores = scores / (scores.max() or 1.0)

        while remaining and len(selected) < top_k:
            best_idx = -1
            best_mmr = -1e9
            for idx in remaining:
                rel = float(norm_scores[idx])
                red = max((float(sim[idx, s]) for s in selected), default=0.0)
                mmr = diversity * rel - (1.0 - diversity) * red
                if mmr > best_mmr:
                    best_mmr = mmr
                    best_idx = idx
            selected.append(best_idx)
            remaining.remove(best_idx)

        selected.sort()
        return selected

    @staticmethod
    def grade_answer(
        user_answer: str,
        ideal_answer: str,
        what_to_cover: List[str],
    ) -> Tuple[int, str, List[str], List[str], float]:
        """Grade user's answer semantically against ideal answer and key concept points."""
        ans_clean = user_answer.strip()
        ans_lower = ans_clean.lower()
        ans_tokens = set(_tokenize(ans_clean))

        # 1. Semantic TF-IDF similarity
        sim_score = 0.0
        try:
            vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
            mat = vec.fit_transform([ideal_answer, ans_clean])
            sim_score = float((mat[0] @ mat[1].T).toarray()[0, 0])
        except Exception:
            sim_score = 0.0

        # 2. Concept coverage against what_to_cover
        covered: List[str] = []
        missed: List[str] = []
        for point in what_to_cover:
            point_tokens = set(_tokenize(point))
            if not point_tokens:
                continue
            overlap = len(ans_tokens & point_tokens)
            phrase_hit = point.lower() in ans_lower
            if phrase_hit or overlap >= max(1, math.ceil(len(point_tokens) * 0.4)):
                covered.append(point)
            else:
                missed.append(point)

        coverage_ratio = len(covered) / max(1, len(what_to_cover))
        word_count = len(ans_clean.split())
        depth_bonus = min(1.0, word_count / 22.0)

        raw_score = 10.0 * (0.48 * coverage_ratio + 0.37 * min(1.0, sim_score * 1.45) + 0.15 * depth_bonus)
        if word_count < 4:
            raw_score = min(raw_score, 3.0)
        score = max(0, min(10, round(raw_score)))

        if score >= 8:
            verdict = "excellent"
        elif score >= 6:
            verdict = "good"
        elif score >= 4:
            verdict = "partial"
        else:
            verdict = "needs_work"

        return score, verdict, covered, missed, round(sim_score, 4)

    def diagnostics(self) -> dict:
        return {
            "engine_name": "AxiomDocs Local ML & NLP Engine",
            "version": "2.0.0",
            "requires_external_api": False,
            "model_bundle_path": str(self.bundle_path),
            "document_classifier": {
                "algorithm": "TF-IDF (1-2 ngrams) + Logistic Regression",
                "classes": list(self.doc_classifier.classes_),
                "training_samples": len(self.doc_samples),
            },
            "intent_classifier": {
                "algorithm": "TF-IDF (1-2 ngrams) + Logistic Regression",
                "classes": list(self.intent_classifier.classes_),
                "training_samples": len(self.intent_samples),
            },
            "retrieval_and_summarization": {
                "retriever": "Hybrid BM25 + TF-IDF Cosine + LSA (TruncatedSVD)",
                "summarizer": "Graph TextRank + Maximal Marginal Relevance (MMR)",
                "grader": "Semantic Cosine + Key-Concept Coverage Evaluator",
            },
        }


ml_suite = LocalMLSuite()
