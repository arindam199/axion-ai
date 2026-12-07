"""Pydantic models for documents, local AI detection, Q&A, quiz/notes/coach outputs, and Model Lab."""

from __future__ import annotations

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class DocumentChunk(BaseModel):
    """A single indexed text chunk extracted from a document."""

    chunk_id: str
    index: int
    page_or_section: str
    text: str
    char_count: int


class DocumentRecord(BaseModel):
    """Full stored representation of an uploaded document."""

    id: str
    filename: str
    extension: str
    mime_type: str
    size_bytes: int
    page_count: int
    word_count: int
    char_count: int
    doc_category_hint: str
    category_confidence: float = 0.0
    category_probabilities: Dict[str, float] = Field(default_factory=dict)
    detected_skills: List[str] = Field(default_factory=list)
    detected_topics: List[str] = Field(default_factory=list)
    detected_metrics: List[str] = Field(default_factory=list)
    detected_dates: List[str] = Field(default_factory=list)
    definition_count: int = 0
    requirement_count: int = 0
    extracted_preview: str
    full_text: str = ""
    chunks: List[DocumentChunk] = Field(default_factory=list)
    stored_path: str
    created_at: str


class DocumentSummary(BaseModel):
    """Lightweight document metadata + AI detection highlights returned to the frontend."""

    id: str
    filename: str
    extension: str
    mime_type: str
    size_bytes: int
    page_count: int
    word_count: int
    char_count: int
    chunk_count: int
    doc_category_hint: str
    category_confidence: float = 0.0
    detected_skills: List[str] = Field(default_factory=list)
    detected_topics: List[str] = Field(default_factory=list)
    detected_metrics: List[str] = Field(default_factory=list)
    detected_dates: List[str] = Field(default_factory=list)
    definition_count: int = 0
    requirement_count: int = 0
    extracted_preview: str
    created_at: str


class RetrievedChunk(BaseModel):
    """A ranked chunk matched against a user query."""

    doc_id: str
    filename: str
    chunk_id: str
    page_or_section: str
    text: str
    score: float


class SettingsUpdateRequest(BaseModel):
    """Runtime settings update payload."""

    default_model: Optional[str] = None


class SettingsStatusResponse(BaseModel):
    """Model engine status snapshot."""

    engine_mode: Literal["local_ml"] = "local_ml"
    engine_label: str = "AxiomDocs Local AI Engine (Offline · Zero External APIs)"
    default_model: str
    available_models: List[dict]


class TrainExampleRequest(BaseModel):
    """Request to teach the local ML classifier a new query or document example."""

    target: Literal["intent", "document"] = "intent"
    text: str = Field(min_length=3)
    label: str = Field(min_length=2)


class QueryRequest(BaseModel):
    """Request for document-grounded Q&A, synthesis, or data extraction."""

    doc_ids: List[str] = Field(min_length=1)
    query: str = Field(min_length=1)
    model: Optional[str] = None
    previous_interaction_id: Optional[str] = None
    output_style: Literal["auto", "concise", "detailed", "table", "json"] = "auto"


class QueryResponse(BaseModel):
    """Response from document query endpoint."""

    answer: str
    interaction_id: Optional[str] = None
    detected_intent: str = "qa_lookup"
    intent_confidence: float = 0.0
    model: str
    mode: Literal["local_ai"] = "local_ai"
    retrieved_chunks: List[RetrievedChunk] = Field(default_factory=list)


class PreparedQuestion(BaseModel):
    """A single generated practice, quiz, or interview question."""

    id: int
    question_type: Literal["mcq", "short_answer", "long_answer", "interview", "true_false"]
    difficulty: Literal["easy", "medium", "hard"]
    question: str
    options: List[str] = Field(default_factory=list)
    correct_answer: str
    explanation: str
    source_reference: str


class QuestionBankOutput(BaseModel):
    """Structured question bank generated from one or more documents."""

    document_title: str
    detected_domain: str
    summary_context: str
    questions: List[PreparedQuestion]


class PrepareQuestionsRequest(BaseModel):
    """Request to prepare a structured question bank."""

    doc_ids: List[str] = Field(min_length=1)
    question_type: Literal["mixed", "mcq", "short_answer", "long_answer", "interview", "true_false"] = "mixed"
    difficulty: Literal["mixed", "easy", "medium", "hard"] = "mixed"
    count: int = Field(default=8, ge=1, le=25)
    focus_topic: str = ""
    model: Optional[str] = None


class NoteSection(BaseModel):
    """One structured section inside generated study notes."""

    heading: str
    summary: str
    bullet_points: List[str]
    source_reference: str


class KeyTerm(BaseModel):
    """An important term, formula, entity, or metric extracted from the document."""

    term: str
    definition: str


class Flashcard(BaseModel):
    """Active-recall flashcard derived from the document."""

    front: str
    back: str


class StudyNotesOutput(BaseModel):
    """Structured notes, glossary, and flashcards generated from uploaded documents."""

    title: str
    document_type: str
    overview: str
    key_takeaways: List[str]
    sections: List[NoteSection]
    key_terms_and_facts: List[KeyTerm]
    flashcards: List[Flashcard]


class PrepareNotesRequest(BaseModel):
    """Request to generate structured study notes."""

    doc_ids: List[str] = Field(min_length=1)
    style: Literal["comprehensive", "executive_brief", "cheat_sheet", "exam_prep", "resume_brief"] = "comprehensive"
    focus_topic: str = ""
    model: Optional[str] = None


class CoachQuestionOutput(BaseModel):
    """A single interactive question posed by the AI interviewer/tutor."""

    question: str
    question_type: str
    difficulty: Literal["easy", "medium", "hard"]
    hint: str
    what_to_cover: List[str]
    ideal_answer: str = ""
    source_reference: str


class CoachEvaluationOutput(BaseModel):
    """Structured evaluation of the user's answer plus optional next question."""

    score: int
    verdict: Literal["excellent", "good", "partial", "needs_work"]
    strengths: List[str]
    missing_points: List[str]
    ideal_answer: str
    source_reference: str
    semantic_similarity: float = 0.0
    next_question: Optional[CoachQuestionOutput] = None


class CoachStartRequest(BaseModel):
    """Request to start an interactive question-asking session."""

    doc_ids: List[str] = Field(min_length=1)
    persona: Literal["tutor", "viva_examiner", "interviewer", "custom"] = "tutor"
    difficulty: Literal["adaptive", "easy", "medium", "hard"] = "adaptive"
    focus_topic: str = ""
    custom_goal: str = ""
    model: Optional[str] = None


class CoachSkipRequest(BaseModel):
    """Request to skip the current question and serve a fresh one."""

    session_id: str
    model: Optional[str] = None


class CoachAnswerRequest(BaseModel):
    """Request to grade the user's answer and optionally ask the next question."""

    session_id: str
    user_answer: str = Field(min_length=1)
    request_next: bool = True
    model: Optional[str] = None


class CoachSessionRecord(BaseModel):
    """Persisted state of an interactive coaching session."""

    session_id: str
    doc_ids: List[str]
    persona: str
    difficulty: str
    focus_topic: str
    custom_goal: str
    turn_number: int
    current_question: CoachQuestionOutput
    history: List[dict] = Field(default_factory=list)
    created_at: str


class CoachTurnResponse(BaseModel):
    """Response when starting a coach session."""

    session_id: str
    turn_number: int
    question: CoachQuestionOutput
    model: str


class CoachAnswerResponse(BaseModel):
    """Response after evaluating a user's answer."""

    session_id: str
    turn_number: int
    evaluation: CoachEvaluationOutput
    model: str
