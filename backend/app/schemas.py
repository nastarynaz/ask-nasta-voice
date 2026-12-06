"""Pydantic schemas for API requests, responses, and strict LLM validation."""

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class PortfolioSourceItem(BaseModel):
    """Verified portfolio source entry returned to the client."""

    id: str
    title: str
    url: str
    repo_url: str | None = None
    live_demo: str | None = None
    tech_stack: list[str] = Field(default_factory=list)
    summary: str
    personal_contribution: str
    method: str
    results: str
    interpretation_limits: str
    score: float = 0.0


class STTResponse(BaseModel):
    """Speech-to-text response payload."""

    transcript: str
    duration_ms: int
    stt_latency_ms: float
    model: str
    language: str = "id"


class AskRequest(BaseModel):
    """Question request payload from voice-transcribed or typed input."""

    question: str = Field(..., min_length=2, max_length=600)
    mode: Literal["voice", "text"] = "text"


class CitationItem(BaseModel):
    """Grounded citation linking a claim to a retrieved source ID."""

    model_config = ConfigDict(extra="forbid", strict=True)

    source_id: str = Field(..., min_length=1)
    evidence_note: str = Field(..., min_length=1, max_length=240)


class LLMStructuredOutput(BaseModel):
    """Schema enforced on the LLM response before backend citation verification."""

    model_config = ConfigDict(extra="forbid", strict=True)

    grounded: bool
    answer: str = Field(..., min_length=1, max_length=2000)
    citations: list[CitationItem] = Field(max_length=3)


class AskTimings(BaseModel):
    """Per-stage latency measurements in milliseconds."""

    retrieval_ms: float
    llm_ms: float


class AskResponse(BaseModel):
    """Final grounded portfolio QA response."""

    answer: str
    spoken_preview: str
    grounded: bool
    abstention_reason: str | None = None
    citations: list[CitationItem] = Field(default_factory=list)
    sources: list[PortfolioSourceItem] = Field(default_factory=list)
    provider: str
    model: str
    timings: AskTimings


class TTSRequest(BaseModel):
    """Text-to-speech synthesis request."""

    text: str = Field(..., min_length=1, max_length=2500)


class HealthResponse(BaseModel):
    """Service readiness and dependency status."""

    status: Literal["ok", "degraded"]
    stt_model: str
    stt_ready: bool
    tts_model: str
    tts_ready: bool
    llm_provider: str
    llm_model: str
    llm_ready: bool
    sources_count: int
