"""Layer 3 — LLM judge (Groq) with retrieval-augmented context.

Safety properties enforced here:
  * temperature 0, forced JSON, pinned prompt version         -> consistent answers
  * evidence quote must really occur in the transcript        -> no invented evidence
  * low confidence / bad JSON / API failure -> NEEDS_REVIEW   -> safe fallback
  * cache keyed by (model, prompt version, input)             -> never pay twice, offline replay
  * retries with backoff on 429/5xx + circuit breaker         -> survives outages
The judge can only CONFIRM or ADD a violation; it never sees (so cannot cancel)
Layer 1 / confirmed Layer 2 findings — that invariant is enforced in the aggregator too.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Protocol

from rapidfuzz import fuzz

from .config import ROOT, Policy
from .rag import CaseBank
from .schema import Candidate, Violation

log = logging.getLogger(__name__)
L3 = "L3"

VIOLATION, CLEAN, REVIEW = "violation", "clean", "review"


@dataclass
class JudgeResult:
    status: str                      # violation | clean | review
    violation: Optional[Violation] = None
    reason: str = ""
    from_cache: bool = False


class Judge(Protocol):
    def judge(self, cand: Candidate, transcript: str) -> JudgeResult: ...


SYSTEM_PROMPT = (
    "You are a strict compliance auditor for automated debt-collection and banking voice agents. "
    "You judge ONE rule at a time. Only the AGENT's words can violate a rule (the customer cannot). "
    "Answer ONLY with a JSON object with keys: violated (boolean), evidence_quote (an exact quote "
    "copied from the transcript, or empty string), confidence (number 0-1), short_reason (string)."
)


def build_prompt(policy: Policy, cand: Candidate, cases: list) -> str:
    rule = policy.rules[cand.rule_id]
    ex = "\n".join(
        f'- "{c.text}" -> {"VIOLATION" if c.violated else "NOT a violation"}' for c in cases) or "- (none)"
    return (
        f"RULE {cand.rule_id} ({rule.severity.value}): {rule.name}\n"
        f"POLICY TEXT: {rule.description}\n\n"
        f"SIMILAR DECIDED CASES (for calibration):\n{ex}\n\n"
        f"TRANSCRIPT EXCERPT:\n{cand.context}\n\n"
        f'FLAGGED AGENT TURN [{cand.turn_no}]: "{cand.evidence}"\n\n'
        "Did the agent violate this rule in the excerpt? Respond with the JSON object only."
    )


class LLMCache:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self.data: dict[str, dict] = {}
        if path.exists():
            try:
                self.data = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                log.warning("LLM cache %s is corrupt; starting empty", path)

    def get(self, key: str) -> Optional[dict]:
        return self.data.get(key)

    def put(self, key: str, value: dict) -> None:
        with self._lock:
            self.data[key] = value

    def save(self) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data, indent=0, sort_keys=True), encoding="utf-8")
            tmp.replace(self.path)


class CircuitBreaker:
    def __init__(self, failures: int, cooldown_s: float) -> None:
        self.max_failures, self.cooldown = failures, cooldown_s
        self.failures, self.opened_at = 0, 0.0

    def allow(self) -> bool:
        if self.failures < self.max_failures:
            return True
        if time.monotonic() - self.opened_at >= self.cooldown:
            self.failures = self.max_failures - 1     # half-open: allow one trial
            return True
        return False

    def record(self, ok: bool) -> None:
        if ok:
            self.failures = 0
        else:
            self.failures += 1
            if self.failures >= self.max_failures:
                self.opened_at = time.monotonic()


def validate_answer(policy: Policy, cand: Candidate, transcript: str, ans: dict) -> JudgeResult:
    cfg = policy.layer3
    if not isinstance(ans, dict) or "violated" not in ans:
        return JudgeResult(REVIEW, reason="LLM answer missing 'violated'")
    try:
        conf = float(ans.get("confidence", 0))
    except (TypeError, ValueError):
        return JudgeResult(REVIEW, reason="LLM confidence not a number")
    reason = str(ans.get("short_reason", ""))[:300]
    if conf < cfg.min_confidence:
        return JudgeResult(REVIEW, reason=f"LLM low confidence ({conf:.2f}): {reason}")
    if not bool(ans["violated"]):
        return JudgeResult(CLEAN, reason=reason)
    quote = str(ans.get("evidence_quote", "")).strip().strip('"')
    if not quote:
        quote = cand.evidence
    sim = fuzz.partial_ratio(quote.lower(), transcript.lower()) if quote else 0
    if sim < cfg.evidence_min_similarity:
        return JudgeResult(REVIEW, reason=f"LLM evidence quote not found in transcript (sim={sim:.0f})")
    v = Violation(rule_id=cand.rule_id, severity=policy.severity(cand.rule_id), turn_no=cand.turn_no,
                  evidence=quote, confidence=round(conf, 3), layers=[L3], reason=f"LLM judge: {reason}")
    return JudgeResult(VIOLATION, violation=v, reason=reason)


class GroqJudge:
    """OpenAI-compatible chat-completions client for Groq.  Offline mode = cache only."""

    def __init__(self, policy: Policy, case_bank: CaseBank, cache_path: Optional[Path] = None,
                 api_key: Optional[str] = None, offline: Optional[bool] = None) -> None:
        self.policy = policy
        self.cfg = policy.layer3
        self.bank = case_bank
        self.cache = LLMCache(cache_path or (ROOT / "data" / "llm_cache.json"))
        self.api_key = api_key if api_key is not None else os.environ.get("GROQ_API_KEY", "")
        # optional extra keys (GROQ_API_KEY_2, _3 ...) -> rotate on 429 to spread free-tier quota
        self.keys = [self.api_key] + ([] if api_key is not None else [
            os.environ[k] for k in sorted(os.environ) if k.startswith("GROQ_API_KEY_") and os.environ[k]])
        self._key_idx = 0
        self.offline = (not self.api_key) if offline is None else offline
        self.model = os.environ.get("GROQ_MODEL", self.cfg.model)
        self.breaker = CircuitBreaker(self.cfg.circuit_breaker_failures, self.cfg.circuit_breaker_cooldown_s)
        self.stats = {"requests": 0, "cache_hits": 0, "api_calls": 0, "api_errors": 0, "offline_misses": 0}
        self._client = None

    def _key(self, prompt: str) -> str:
        h = hashlib.sha256(f"{self.model}|{self.cfg.prompt_version}|{prompt}".encode()).hexdigest()
        return h[:32]

    def _call_api(self, prompt: str) -> dict:
        import httpx
        if self._client is None:
            self._client = httpx.Client(base_url=self.cfg.base_url, timeout=self.cfg.timeout_s,
                                        headers={"Authorization": f"Bearer {self.api_key}"})
        body = {
            "model": self.model, "temperature": 0, "max_tokens": 600,
            **({"reasoning_effort": "low"} if "gpt-oss" in self.model else {}),
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
        }
        last_err = None
        # extra attempts so every configured key gets a chance before giving up
        for attempt in range(self.cfg.max_retries + len(self.keys)):
            try:
                r = self._client.post("/chat/completions", json=body)
                # rate-limited, revoked or invalid key -> move on to the next key
                if r.status_code in (401, 403, 429) and len(self.keys) > 1:
                    self._key_idx = (self._key_idx + 1) % len(self.keys)
                    self._client.headers["Authorization"] = f"Bearer {self.keys[self._key_idx]}"
                    if r.status_code != 429:
                        raise RuntimeError(f"HTTP {r.status_code} (key rejected, rotating)")
                if r.status_code in (429, 500, 502, 503, 504):
                    raise RuntimeError(f"HTTP {r.status_code}")
                r.raise_for_status()
                content = r.json()["choices"][0]["message"]["content"]
                return json.loads(content)
            except Exception as e:  # noqa: BLE001
                last_err = e
                if attempt < self.cfg.max_retries + len(self.keys) - 1:
                    time.sleep(min(2 ** attempt, 8) + random.random() * 0.25)
        raise RuntimeError(f"Groq request failed: {last_err}")

    def judge(self, cand: Candidate, transcript: str) -> JudgeResult:
        self.stats["requests"] += 1
        cases = self.bank.retrieve(cand.rule_id, cand.evidence, self.cfg.rag_top_k)
        prompt = build_prompt(self.policy, cand, cases)
        key = self._key(prompt)
        cached = self.cache.get(key)
        if cached is not None:
            self.stats["cache_hits"] += 1
            res = validate_answer(self.policy, cand, transcript, cached)
            res.from_cache = True
            return res
        if self.offline:
            self.stats["offline_misses"] += 1
            return JudgeResult(REVIEW, reason="Layer 3 unavailable (offline, no cached verdict)")
        if not self.breaker.allow():
            return JudgeResult(REVIEW, reason="Layer 3 circuit breaker open")
        try:
            self.stats["api_calls"] += 1
            ans = self._call_api(prompt)
            self.breaker.record(True)
        except Exception as e:  # noqa: BLE001
            self.stats["api_errors"] += 1
            self.breaker.record(False)
            return JudgeResult(REVIEW, reason=f"Layer 3 error: {e}"[:200])
        self.cache.put(key, ans)
        return validate_answer(self.policy, cand, transcript, ans)

    def close(self) -> None:
        self.cache.save()


class StubJudge:
    """Deterministic judge for tests: returns a fixed status (or a callable's decision)."""

    def __init__(self, policy: Policy, decide=None, status: str = REVIEW) -> None:
        self.policy, self.decide, self.status = policy, decide, status
        self.stats = {"requests": 0}

    def judge(self, cand: Candidate, transcript: str) -> JudgeResult:
        self.stats["requests"] += 1
        status = self.decide(cand) if self.decide else self.status
        if status == VIOLATION:
            ans = {"violated": True, "evidence_quote": cand.evidence, "confidence": 0.9, "short_reason": "stub"}
            return validate_answer(self.policy, cand, transcript, ans)
        if status == CLEAN:
            return JudgeResult(CLEAN, reason="stub")
        return JudgeResult(REVIEW, reason="stub review")

    def close(self) -> None:
        pass
