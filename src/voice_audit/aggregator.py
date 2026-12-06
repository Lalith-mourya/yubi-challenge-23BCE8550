"""Merges findings from all layers into exactly one verdict per call."""
from __future__ import annotations

from .config import Policy
from .schema import CallResult, Severity, Verdict, Violation


def merge(violations: list[Violation]) -> list[Violation]:
    """Same rule + same turn = one finding; keep the highest confidence, union the layers."""
    merged: dict[tuple, Violation] = {}
    for v in violations:
        key = (v.rule_id, v.turn_no)
        cur = merged.get(key)
        if cur is None:
            merged[key] = v.model_copy(deep=True)
            continue
        layers = list(dict.fromkeys(cur.layers + v.layers))
        best = cur if cur.confidence >= v.confidence else v
        merged[key] = best.model_copy(update={"layers": layers}, deep=True)
    # one finding per rule per call is enough for the verdict; keep earliest turn first
    return sorted(merged.values(), key=lambda v: (v.rule_id, v.turn_no if v.turn_no is not None else -1))


def decide(policy: Policy, violations: list[Violation], review_reasons: list[str]) -> tuple[Verdict, int]:
    vc = policy.verdict
    crit = sum(v.severity == Severity.CRITICAL for v in violations)
    high = len({v.rule_id for v in violations if v.severity == Severity.HIGH})
    med = sum(v.severity == Severity.MEDIUM for v in violations)
    w = policy.severity_weights
    risk = min(100, sum(w.get(v.severity.value, 0) for v in violations))
    if (vc.fail_on_critical and crit) or high >= vc.fail_on_high_count:
        return Verdict.FAIL, risk           # FAIL always wins over doubt
    if review_reasons:
        return Verdict.NEEDS_REVIEW, risk
    if high >= vc.warn_on_high_count or (vc.warn_on_medium and med):
        return Verdict.WARN, risk
    return Verdict.PASS, risk


def assemble(policy: Policy, call_id: str, source: str, split: str, confirmed: list[Violation],
             layer3_found: list[Violation], review_reasons: list[str], layer3_requests: int,
             audited: bool, audit_found_miss: bool, hour=None) -> CallResult:
    # Invariant A3: Layer-3 output is only ever ADDED to confirmed findings, never subtracted.
    allv = merge(confirmed + layer3_found)
    confirmed_keys = {(v.rule_id, v.turn_no) for v in confirmed}
    assert confirmed_keys <= {(v.rule_id, v.turn_no) for v in allv}, "confirmed finding lost"
    verdict, risk = decide(policy, allv, review_reasons)
    return CallResult(call_id=call_id, source=source, split=split, verdict=verdict, risk_score=risk,
                      violations=allv, review_reasons=sorted(set(review_reasons)),
                      layer3_requests=layer3_requests, audited=audited,
                      audit_found_miss=audit_found_miss, hour=hour)
