"""Loads policies.yaml into typed objects.  Nothing policy-specific is hard-coded elsewhere."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import yaml
from pydantic import BaseModel, Field

from .schema import Severity

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_POLICY = ROOT / "config" / "policies.yaml"


class Layer2Cfg(BaseModel):
    nli_model: str
    nli_revision: str = "main"
    embed_model: str
    embed_revision: str = "main"
    nli_gate: float = 0.0
    clean_below: float = 0.30
    violation_at: float = 0.85
    agree_min: float = 0.50
    disagreement: float = 0.50
    cosine_floor: float = 0.35
    cosine_ceiling: float = 0.75
    min_words: int = 3
    batch_size: int = 64


class Layer3Cfg(BaseModel):
    provider: str = "groq"
    model: str = "openai/gpt-oss-120b"
    base_url: str = "https://api.groq.com/openai/v1"
    prompt_version: str = "v1"
    timeout_s: float = 10
    max_retries: int = 3
    max_calls_per_call: int = 5
    min_confidence: float = 0.6
    evidence_min_similarity: int = 90
    circuit_breaker_failures: int = 5
    circuit_breaker_cooldown_s: float = 60
    random_audit_pct: float = 2
    rag_top_k: int = 3
    context_turns: int = 3


class MonitoringCfg(BaseModel):
    spike_sigma: float = 3.0
    min_hourly_calls: int = 10
    max_layer3_rate: float = 0.10
    max_review_rate: float = 0.05


class LabelCfg(BaseModel):
    side: str
    hypothesis: str
    extra_hypotheses: list[str] = Field(default_factory=list)   # signal A = max over all
    premise_template: Optional[str] = None     # e.g. 'A debt collector said: "{text}"'
    exemplars: list[str] = Field(default_factory=list)
    context: bool = False

    @property
    def all_hypotheses(self) -> list[str]:
        return [self.hypothesis] + list(self.extra_hypotheses)


class RuleCfg(BaseModel):
    name: str
    severity: Severity
    check_type: str
    description: str
    label: Optional[str] = None
    params: dict[str, Any] = Field(default_factory=dict)
    patterns: list[str] = Field(default_factory=list)
    ack_patterns: list[str] = Field(default_factory=list)


class VerdictCfg(BaseModel):
    fail_on_critical: bool = True
    fail_on_high_count: int = 2
    warn_on_high_count: int = 1
    warn_on_medium: bool = True


class Policy(BaseModel):
    version: str
    company: dict[str, str]
    severity_weights: dict[str, int]
    verdict: VerdictCfg
    layer2: Layer2Cfg
    layer3: Layer3Cfg
    monitoring: MonitoringCfg
    labels: dict[str, LabelCfg]
    rules: dict[str, RuleCfg]

    @property
    def default_company(self) -> str:
        return self.company.get("default_name", "")

    def severity(self, rule_id: str) -> Severity:
        return self.rules[rule_id].severity


def load_policy(path: Optional[str | Path] = None) -> Policy:
    p = Path(path) if path else DEFAULT_POLICY
    with open(p, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return Policy.model_validate(raw)
