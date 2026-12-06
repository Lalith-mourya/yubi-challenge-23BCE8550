"""Continuous-audit monitoring: hourly violation rates and alerts.

Spike rule: an hour's violation rate for a rule is more than `spike_sigma` standard
errors above the mean of the OTHER hours (leave-one-out baseline, so a bad hour cannot
hide by inflating its own baseline).  The standard error accounts for the hour's sample
size (binomial), so quiet hours with few calls don't raise false alarms.
"""
from __future__ import annotations

import math
import statistics
from collections import defaultdict

from .config import Policy
from .schema import CallResult, Verdict


def hourly_alerts(results: list[CallResult], policy: Policy, layer3_rate: float) -> dict:
    cfg = policy.monitoring
    by_hour: dict[int, list[CallResult]] = defaultdict(list)
    for r in results:
        if r.hour is not None:
            by_hour[r.hour].append(r)
    rules = sorted(policy.rules)
    rates: dict[int, dict[str, float]] = {}
    for h, rs in sorted(by_hour.items()):
        if len(rs) < cfg.min_hourly_calls:
            continue
        rates[h] = {rid: sum(any(v.rule_id == rid for v in r.violations) for r in rs) / len(rs) for rid in rules}
    alerts = []
    hours = sorted(rates)
    for rid in rules:
        for h in hours:
            others = [rates[o][rid] for o in hours if o != h]
            if len(others) < 3:
                continue
            mu = statistics.mean(others)
            # binomial standard error for this hour's sample size: small hours need a bigger jump
            n_h = len(by_hour[h])
            sd = max(math.sqrt(max(mu, 0.01) * (1 - min(mu, 0.99)) / n_h), statistics.pstdev(others), 0.01)
            if rates[h][rid] > mu + cfg.spike_sigma * sd and rates[h][rid] - mu >= 0.10:
                alerts.append({"type": "violation_spike", "rule": rid, "hour": h,
                               "rate": round(rates[h][rid], 3), "baseline": round(mu, 3),
                               "message": f"{rid} spiked to {rates[h][rid]:.0%} at {h:02d}:00 "
                                          f"(baseline {mu:.0%}) - possible bad bot release"})
    n = len(results) or 1
    review_rate = sum(r.verdict == Verdict.NEEDS_REVIEW for r in results) / n
    if layer3_rate > cfg.max_layer3_rate:
        alerts.append({"type": "layer3_overuse", "rate": round(layer3_rate, 3),
                       "message": f"{layer3_rate:.0%} of calls needed the LLM (limit {cfg.max_layer3_rate:.0%})"})
    if review_rate > cfg.max_review_rate:
        alerts.append({"type": "review_backlog", "rate": round(review_rate, 3),
                       "message": f"{review_rate:.0%} of calls need human review (limit {cfg.max_review_rate:.0%})"})
    audited = [r for r in results if r.audited]
    if audited:
        miss = sum(r.audit_found_miss for r in audited) / len(audited)
        if miss > 0.02:
            alerts.append({"type": "audit_miss_rate", "rate": round(miss, 3),
                           "message": f"Random audit: the LLM found a violation in {miss:.0%} of calls Layers 1-2 had passed"})
    return {"hourly_rates": {str(h): {k: round(v, 3) for k, v in r.items()} for h, r in rates.items()},
            "alerts": alerts}
