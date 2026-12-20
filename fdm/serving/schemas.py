"""API request/response models."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

Decision = Literal["approve", "review", "decline"]


class ScoreRequest(BaseModel):
    txn_id: str = Field(min_length=1, max_length=64)
    ts: datetime = Field(description="authorisation time; naive values are treated as UTC")
    card_id: str = Field(min_length=1, max_length=64)
    device_id: str = Field(min_length=1, max_length=64)
    merchant_id: str = Field(min_length=1, max_length=64)
    merchant_category: str = Field(min_length=1, max_length=32)
    amount: float = Field(gt=0, lt=1_000_000)
    is_online: bool
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)


class Reason(BaseModel):
    feature: str
    description: str
    value: float
    contribution: float = Field(description="SHAP value, log-odds units")


class ScoreResponse(BaseModel):
    txn_id: str
    score: float = Field(description="calibrated fraud probability")
    decision: Decision
    reasons: list[Reason]
    model_version: str
    model_id: str
    latency_ms: float
    shadow_scored: bool = False


class LabelEvent(BaseModel):
    txn_id: str
    merchant_id: str
    label_ts: datetime


class LabelBatch(BaseModel):
    labels: list[LabelEvent] = Field(max_length=10_000)


class ExplainResponse(ScoreResponse):
    case_note: str
    case_note_provider: str
    case_note_degraded: bool = False
