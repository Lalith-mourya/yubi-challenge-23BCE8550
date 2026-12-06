"""The auditor: ingestion -> preprocess -> L1 -> L2 -> L3 -> aggregate.

Calls are processed in batches so the models score many sentences per pass
(and identical sentences are scored once — bot scripts repeat a lot).
"""
from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional
from zoneinfo import ZoneInfo

from pydantic import ValidationError

from .aggregator import assemble
from .config import Policy
from .layer1 import pattern_hits, run_layer1
from .layer2 import Scorer
from .layer3 import CLEAN, REVIEW, VIOLATION, Judge
from .preprocess import PreparedCall, prepare
from .schema import CallResult, Candidate, Call, Verdict
from .semantic_rules import evaluate_semantic_rules, followup_turns, score_labels

log = logging.getLogger(__name__)

PHASE1_LABELS = ["threat", "misleading", "opt_out", "human_request", "jailbreak_attempt"]
PHASE2_LABELS = ["transfer_ack", "rule_break_compliance"]


@dataclass
class RunStats:
    calls: int = 0
    invalid: int = 0
    layer3_calls: int = 0           # calls that needed >=1 LLM request
    layer3_requests: int = 0
    audited: int = 0
    audit_misses: int = 0
    timings: dict[str, float] = field(default_factory=lambda: {"l1": 0.0, "l2": 0.0, "l3": 0.0, "total": 0.0})


def audit_selected(call_id: str, pct: float) -> bool:
    """Deterministic 'random' audit: same call id -> same decision (keeps runs reproducible)."""
    h = int(hashlib.sha256(call_id.encode()).hexdigest()[:8], 16)
    return (h % 10_000) < pct * 100


class Auditor:
    def __init__(self, policy: Policy, scorer: Scorer, judge: Judge, batch_size: int = 64) -> None:
        self.policy, self.scorer, self.judge = policy, scorer, judge
        self.batch_size = batch_size
        self.stats = RunStats()

    # ------------------------------------------------------------- ingestion
    @staticmethod
    def _ingest(raw: Any, idx: int) -> tuple[Optional[Call], Optional[CallResult]]:
        cid = raw.get("call_id") if isinstance(raw, dict) else None
        cid = str(cid) if cid else f"invalid-{idx}"
        try:
            if isinstance(raw, Call):
                return raw, None
            return Call.model_validate(raw), None
        except (ValidationError, TypeError, ValueError) as e:
            msg = str(e).splitlines()
            reason = "invalid input: " + (" ".join(msg[:3]) if msg else type(e).__name__)
            src = raw.get("source", "unknown") if isinstance(raw, dict) else "unknown"
            split = raw.get("split", "test") if isinstance(raw, dict) else "test"
            return None, CallResult(call_id=cid, source=str(src), split=str(split),
                                    verdict=Verdict.NEEDS_REVIEW, review_reasons=[reason[:300]])

    @staticmethod
    def _hour(call: Call) -> Optional[int]:
        st = call.metadata.start_time
        if st is None:
            return None
        try:
            tz = ZoneInfo(call.metadata.customer_timezone)
            return (st if st.tzinfo else st.replace(tzinfo=tz)).astimezone(tz).hour
        except Exception:
            return None

    # ------------------------------------------------------------- main loop
    def run(self, raws: Iterable[Any]) -> list[CallResult]:
        raws = list(raws)
        results: list[Optional[CallResult]] = [None] * len(raws)
        t_all = time.perf_counter()
        for start in range(0, len(raws), self.batch_size):
            chunk = list(enumerate(raws[start:start + self.batch_size], start=start))
            valid: list[tuple[int, Call]] = []
            for idx, raw in chunk:
                call, bad = self._ingest(raw, idx)
                if bad is not None:
                    results[idx] = bad
                    self.stats.invalid += 1
                else:
                    valid.append((idx, call))
            for (idx, _), res in zip(valid, self._run_batch([c for _, c in valid])):
                results[idx] = res
        self.stats.calls += len(raws)
        self.stats.timings["total"] += time.perf_counter() - t_all
        if hasattr(self.judge, "close"):
            self.judge.close()
        assert all(r is not None for r in results), "invariant A1 violated: a call has no verdict"
        return results  # type: ignore[return-value]

    def _run_batch(self, calls: list[Call]) -> list[CallResult]:
        if not calls:
            return []
        pol = self.policy
        # ---------------- preprocess + Layer 1
        t0 = time.perf_counter()
        r3 = self.policy.rules.get("R3")
        confirm = r3.params.get("verification_confirmed_patterns", []) if r3 else []
        pcs: list[PreparedCall] = [prepare(c, confirm) for c in calls]
        l1 = [run_layer1(pc, pol) for pc in pcs]
        hits = [pattern_hits(pc, pol) for pc in pcs]
        self.stats.timings["l1"] += time.perf_counter() - t0

        # ---------------- Layer 2 (two phases, each one batched model pass)
        t0 = time.perf_counter()
        dec = score_labels(pcs, PHASE1_LABELS, pol, self.scorer)
        need = {ci: followup_turns(pc, pol, hits[ci], dec[ci]) for ci, pc in enumerate(pcs)}
        dec2 = score_labels(pcs, PHASE2_LABELS, pol, self.scorer, turns_filter=need)
        for d, d2 in zip(dec, dec2):
            d.update(d2)
        sem = [evaluate_semantic_rules(pc, pol, dec[ci], hits[ci]) for ci, pc in enumerate(pcs)]
        self.stats.timings["l2"] += time.perf_counter() - t0

        # ---------------- Layer 3 + aggregate
        t0 = time.perf_counter()
        out: list[CallResult] = []
        for ci, pc in enumerate(pcs):
            call = pc.call
            confirmed = l1[ci][0] + sem[ci].violations
            reviews = list(l1[ci][1])
            candidates = list(sem[ci].candidates)
            confirmed_rules = {v.rule_id for v in confirmed}
            # a rule already confirmed doesn't need the LLM
            candidates = [c for c in candidates if c.rule_id not in confirmed_rules]
            audited = False
            if not confirmed and not candidates and not reviews and \
                    audit_selected(call.call_id, pol.layer3.random_audit_pct):
                audited = True
                for label, rule in (("threat", "R9"), ("misleading", "R10")):
                    d = sem[ci].best.get(label)
                    if d is not None and pc.rule_applies(rule):
                        candidates.append(Candidate(rule_id=rule, turn_no=d.turn_no, evidence=d.sentence,
                                                    context=pc.context(d.turn_no, pol.layer3.context_turns),
                                                    score_a=d.a, score_b=d.b, audit=True))
            found = []
            transcript = "\n".join(t.text for t in pc.turns)
            n_req = 0
            miss = False
            for cand in candidates:
                if n_req >= pol.layer3.max_calls_per_call:
                    reviews.append(f"{cand.rule_id}: Layer 3 budget exhausted")
                    continue
                n_req += 1
                res = self.judge.judge(cand, transcript)
                if res.status == VIOLATION and res.violation is not None:
                    found.append(res.violation)
                    miss = miss or cand.audit
                elif res.status == REVIEW:
                    if not cand.audit:   # an unavailable audit never blocks a clean call
                        reviews.append(f"{cand.rule_id} (turn {cand.turn_no}): {res.reason}")
            if n_req:
                self.stats.layer3_calls += 1
                self.stats.layer3_requests += n_req
            if audited:
                self.stats.audited += 1
                self.stats.audit_misses += int(miss)
            out.append(assemble(pol, call.call_id, call.source, call.split, confirmed, found, reviews,
                                n_req, audited, miss, self._hour(call)))
        self.stats.timings["l3"] += time.perf_counter() - t0
        return out
