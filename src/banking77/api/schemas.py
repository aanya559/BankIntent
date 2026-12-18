"""Pydantic v2 request and response schemas for the Banking77 serving API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=500, description="Customer support utterance (1-500 chars).")


class BatchPredictRequest(BaseModel):
    texts: list[str] = Field(
        ...,
        min_length=1,
        max_length=32,
        description="List of 1 to 32 customer utterances.",
    )


class TopIntent(BaseModel):
    label: str
    confidence: float


class PredictResponse(BaseModel):
    label: str
    confidence: float
    top_3: list[TopIntent]
    latency_ms: float


class BatchPredictResponse(BaseModel):
    predictions: list[PredictResponse]
    total_latency_ms: float


class WordContribution(BaseModel):
    word: str
    importance: float


class ExplainResponse(BaseModel):
    label: str
    confidence: float
    top_words: list[WordContribution]
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_dir: str
    num_labels: int
