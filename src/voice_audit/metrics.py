"""Accuracy metrics against answer keys (call-level, per rule, per source)."""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Optional

from .schema import CallResult, Verdict


# Rules whose labels genuinely overlap: "pay or we'll have you arrested" is both a threat (R9)
# and a false claim (R10), but answer keys carry ONE label.  Per-rule numbers stay strict; this
# grouped view answers "was the misconduct caught at all?" and is reported next to them.
GROUPS = {"MISCONDUCT(R9|R10)": ("R9", "R10")}


def _flagged_rules(r: CallResult, include_review: bool) -> set[str]:
    rules = {v.rule_id for v in r.violations}
    if include_review:
        for reason in r.review_reasons:
            rid = reason.split(" ", 1)[0].rstrip(":")
            if rid.startswith("R") and rid[1:].isdigit():
                rules.add(rid)
    return rules


def evaluate(calls: list[dict], results: list[CallResult], rule_ids: list[str],
             include_review: bool = False) -> dict:
    """Call-level confusion per rule.  Only calls with an answer key are scored;
    rules outside a call's `applicable_rules` are skipped for that call."""
    by_id = {r.call_id: r for r in results}
    per_rule = {rid: Counter() for rid in rule_ids}
    per_source: dict[str, dict] = defaultdict(lambda: {rid: Counter() for rid in rule_ids})
    clean_calls = defaultdict(lambda: Counter())
    groups: dict[str, dict] = defaultdict(lambda: {g: Counter() for g in GROUPS})
    for c in calls:
        if c.get("answer_key") is None:
            continue
        r = by_id.get(c["call_id"])
        if r is None:
            continue
        truth = {k["rule_id"] for k in c["answer_key"]}
        pred = _flagged_rules(r, include_review)
        applicable = set(c.get("applicable_rules") or rule_ids)
        src = c.get("source", "unknown")
        for rid in rule_ids:
            if rid not in applicable:
                continue
            t, p = rid in truth, rid in pred
            key = "tp" if t and p else "fn" if t else "fp" if p else "tn"
            per_rule[rid][key] += 1
            per_source[src][rid][key] += 1
        for g, members in GROUPS.items():
            if not set(members) & applicable:
                continue
            t, p = bool(truth & set(members)), bool(pred & set(members))
            groups[src][g]["tp" if t and p else "fn" if t else "fp" if p else "tn"] += 1
        if not truth:
            clean_calls[src]["n"] += 1
            clean_calls[src]["flagged"] += int(bool(pred & applicable))
    return {
        "per_rule": {rid: _prf(cnt) for rid, cnt in per_rule.items()},
        "per_source": {src: {"rules": {rid: _prf(cnt) for rid, cnt in d.items() if sum(cnt.values())},
                             "overall": _prf(sum(d.values(), Counter()))}
                       for src, d in per_source.items()},
        "groups": {src: {g: _prf(cnt) for g, cnt in d.items()} for src, d in groups.items()},
        "false_alarm_rate_on_clean_calls": {
            src: round(v["flagged"] / v["n"], 4) if v["n"] else None for src, v in clean_calls.items()},
        "overall": _prf(sum(per_rule.values(), Counter())),
    }


def _prf(c: Counter) -> dict:
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    prec: Optional[float] = round(tp / (tp + fp), 4) if tp + fp else None
    rec: Optional[float] = round(tp / (tp + fn), 4) if tp + fn else None
    f1 = round(2 * prec * rec / (prec + rec), 4) if prec and rec else None
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": prec, "recall": rec, "f1": f1,
            "support": tp + fn}


def verdict_counts(results: list[CallResult]) -> dict[str, int]:
    c = Counter(r.verdict.value for r in results)
    return {v.value: c.get(v.value, 0) for v in Verdict}


def percentiles(values: list[float], ps=(50, 95, 99)) -> dict[str, float]:
    if not values:
        return {}
    s = sorted(values)
    out = {}
    for p in ps:
        k = min(len(s) - 1, max(0, int(round(p / 100 * (len(s) - 1)))))
        out[f"p{p}"] = round(s[k], 3)
    return out
