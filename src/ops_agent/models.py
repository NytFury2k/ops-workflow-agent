from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator


class TicketCategory(str, Enum):
    BILLING_REFUND = "billing_refund"
    SUBSCRIPTION_ACCESS = "subscription_access"
    TECHNICAL_PLAYBACK = "technical_playback"
    AUTH_OTP = "auth_otp"
    CREATOR_PAYOUT = "creator_payout"
    CONTENT_REPORT = "content_report"
    GENERAL_INQUIRY = "general_inquiry"


class UrgencyLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class Sentiment(str, Enum):
    CALM = "calm"
    FRUSTRATED = "frustrated"
    ANGRY = "angry"


class RouteDecision(str, Enum):
    AUTO_DRAFT_READY = "auto_draft_ready"
    HUMAN_REVIEW_REQUIRED = "human_review_required"


class ExtractedEntities(BaseModel):
    user_id: str | None = None
    email: str | None = None
    phone: str | None = None
    transaction_id: str | None = None
    course_id: str | None = None
    device: str | None = None
    amount_inr: int | None = None


class TicketInput(BaseModel):
    ticket_id: str = Field(..., min_length=1)
    channel: str = Field(default="whatsapp")
    sender: str = Field(default="unknown")
    message: str = Field(..., min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ClassificationResult(BaseModel):
    category: TicketCategory
    urgency: UrgencyLevel
    sentiment: Sentiment = Sentiment.CALM
    language: str = Field(default="en")
    confidence: float = Field(..., ge=0.0, le=1.0)
    entities: ExtractedEntities = Field(default_factory=ExtractedEntities)
    requires_human_review: bool = False
    escalation_reason: str | None = None

    @field_validator("language")
    @classmethod
    def normalize_language(cls, v: str) -> str:
        val = v.strip().lower()
        return val if val in {"en", "hinglish", "hi"} else "en"


class ToolCallRecord(BaseModel):
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result: dict[str, Any] = Field(default_factory=dict)
    success: bool = True
    latency_ms: float = 0.0


class DraftResponse(BaseModel):
    reply_text: str = Field(..., min_length=1)
    next_actions: list[str] = Field(default_factory=list)
    grounded_facts: list[str] = Field(default_factory=list)


class TokenUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class WorkflowResult(BaseModel):
    ticket_id: str
    version: str
    route: RouteDecision
    classification: ClassificationResult | None = None
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    draft: DraftResponse | None = None
    json_valid: bool = True
    parse_error: str | None = None
    cache_hit: bool = False
    injection_detected: bool = False
    latency_ms: float = 0.0
    usage: TokenUsage = Field(default_factory=TokenUsage)
    estimated_cost_usd: float = 0.0
