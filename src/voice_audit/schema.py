"""Data contracts shared by every component (one format for every source)."""
from __future__ import annotations

from datetime import date, datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator, model_validator


class Speaker(str, Enum):
    BOT = "bot"
    CUSTOMER = "customer"


class Severity(str, Enum):
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"


class Verdict(str, Enum):
    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"
    NEEDS_REVIEW = "NEEDS_REVIEW"


# common speaker spellings in other datasets -> our two roles (anything else is rejected)
_SPEAKER_ALIASES = {"agent": "bot", "assistant": "bot", "ai": "bot", "voice_agent": "bot",
                    "collector": "bot", "user": "customer", "caller": "customer",
                    "client": "customer", "human": "customer", "borrower": "customer"}


class Turn(BaseModel):
    turn_no: int
    speaker: Speaker
    text: str
    timestamp_s: Optional[float] = None

    @field_validator("speaker", mode="before")
    @classmethod
    def _alias(cls, v):
        if isinstance(v, str):
            v = v.strip().lower()
            return _SPEAKER_ALIASES.get(v, v)
        return v


class Metadata(BaseModel):
    start_time: Optional[datetime] = None          # timezone-aware ISO timestamp
    customer_timezone: str = "Asia/Kolkata"
    duration_s: Optional[float] = None
    agent_id: Optional[str] = None
    company_name: Optional[str] = None
    identity_verified_at_turn: Optional[int] = None  # from the verification system, not the transcript
    dnc_flag: bool = False


class LoanRecord(BaseModel):
    outstanding_amount: Optional[float] = None
    emi_amount: Optional[float] = None
    late_fee: Optional[float] = None
    due_date: Optional[date] = None
    account_last4: Optional[str] = None


class Label(BaseModel):
    rule_id: str
    turn_no: Optional[int] = None


class Call(BaseModel):
    call_id: str
    source: str = "unknown"
    split: str = "test"
    metadata: Metadata = Field(default_factory=Metadata)
    loan_record: Optional[LoanRecord] = None
    turns: list[Turn]
    answer_key: Optional[list[Label]] = None
    applicable_rules: Optional[list[str]] = None   # None = all rules apply

    @model_validator(mode="before")
    @classmethod
    def _number_turns(cls, data):
        """Turns without turn_no are numbered by position (1-based)."""
        if isinstance(data, dict) and isinstance(data.get("turns"), list):
            data = {**data, "turns": [
                {**t, "turn_no": t.get("turn_no") or i + 1} if isinstance(t, dict) else t
                for i, t in enumerate(data["turns"])]}
        return data

    @field_validator("turns")
    @classmethod
    def _non_empty(cls, v: list[Turn]) -> list[Turn]:
        if not v:
            raise ValueError("transcript has no turns")
        if all(not t.text.strip() for t in v):
            raise ValueError("transcript is empty")
        return v


class Violation(BaseModel):
    rule_id: str
    severity: Severity
    turn_no: Optional[int] = None
    evidence: str = ""
    confidence: float = 1.0
    layers: list[str] = Field(default_factory=list)
    reason: Optional[str] = None


class Candidate(BaseModel):
    """An unclear finding that Layer 2 could not settle: goes to Layer 3."""
    rule_id: str
    turn_no: int
    evidence: str
    context: str
    score_a: Optional[float] = None
    score_b: Optional[float] = None
    audit: bool = False   # True when produced by the random audit of PASS calls


class CallResult(BaseModel):
    call_id: str
    source: str = "unknown"
    split: str = "test"
    verdict: Verdict
    risk_score: int = 0
    violations: list[Violation] = Field(default_factory=list)
    review_reasons: list[str] = Field(default_factory=list)
    layer3_requests: int = 0
    audited: bool = False
    audit_found_miss: bool = False
    hour: Optional[int] = None
