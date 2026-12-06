"""Command line entry point.

  python -m voice_audit.cli demo            # end-to-end sample run (what `make run` calls)
  python -m voice_audit.cli run  --input calls.jsonl --out outputs/
  python -m voice_audit.cli generate --n 2000 --split test --out data/processed/syn_test.jsonl
  python -m voice_audit.cli bench
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
import time
from pathlib import Path

from .config import ROOT, load_policy
from .generator import Generator, load_banking77, read_jsonl, write_jsonl
from .layer2 import POS, KeywordScorer, ScoreRequest, band
from .layer3 import GroqJudge
from .metrics import evaluate, percentiles, verdict_counts
from .monitoring import hourly_alerts
from .pipeline import Auditor
from .rag import CaseBank
from .report import render_report
from .schema import Call


def normalise_inputs(calls: list) -> list:
    """Canonical form for valid calls (speaker aliases, auto turn numbers) so every downstream
    consumer (report, metrics) sees the same shape; invalid rows are kept as-is and become
    NEEDS_REVIEW in the pipeline.  Extra fields are preserved."""
    out = []
    for c in calls:
        try:
            out.append({**c, **Call.model_validate(c).model_dump(mode="json", exclude_unset=False)})
        except Exception:  # noqa: BLE001
            out.append(c)
    return out

log = logging.getLogger("voice_audit")
PROCESSED = ROOT / "data" / "processed"


def _load_env() -> None:
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"'))


def build_auditor(policy, scorer_kind: str = "model", offline: bool | None = None):
    if scorer_kind == "keyword":
        scorer = KeywordScorer(policy)
        embed = None
    else:
        from .layer2 import ModelScorer
        scorer = ModelScorer(policy)
        embed = scorer.embed
    bank = CaseBank.from_policy(policy, embed=embed)
    judge = GroqJudge(policy, bank, offline=offline)
    return Auditor(policy, scorer, judge, batch_size=policy.layer2.batch_size), scorer, judge


def _write_outputs(out: Path, calls, results, policy, auditor, judge, elapsed: float, extra: dict) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "verdicts.jsonl", "w", encoding="utf-8") as fh:
        for r in results:
            fh.write(r.model_dump_json() + "\n")
    with open(out / "review_queue.jsonl", "w", encoding="utf-8") as fh:
        for r in results:
            if r.verdict.value == "NEEDS_REVIEW":
                fh.write(json.dumps({"call_id": r.call_id, "reasons": r.review_reasons}) + "\n")
    rule_ids = list(policy.rules)
    strict = evaluate(calls, results, rule_ids)
    lenient = evaluate(calls, results, rule_ids, include_review=True)
    st = auditor.stats
    n = max(1, st.calls)
    perf = {
        "calls": st.calls, "elapsed_s": round(elapsed, 2),
        "calls_per_sec": round(st.calls / elapsed, 1) if elapsed else None,
        "calls_per_day_capacity": int(st.calls / elapsed * 86400) if elapsed else None,
        "layer_time_s": {k: round(v, 2) for k, v in st.timings.items()},
        "layer3_rate": round(st.layer3_calls / n, 4), "layer3_requests": st.layer3_requests,
        "audited_calls": st.audited, "audit_misses": st.audit_misses, "invalid_inputs": st.invalid,
        "scorer": getattr(auditor.scorer, "stats", {}), "judge": getattr(judge, "stats", {}),
    }
    mon = hourly_alerts(results, policy, perf["layer3_rate"])
    metrics = {"verdicts": verdict_counts(results), "accuracy_strict": strict,
               "accuracy_incl_review": lenient, "performance": perf, "monitoring": mon, **extra}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    mode = "offline (cache only)" if getattr(judge, "offline", True) else f"live ({judge.model})"
    render_report(out / "report.html", calls, results, policy, strict, perf, mon["alerts"], mode)
    return metrics


def _print_summary(m: dict) -> None:
    p = m["performance"]
    print("\n================ AUDIT SUMMARY ================")
    print("Verdicts:", m["verdicts"])
    print(f"Throughput: {p['calls_per_sec']} calls/s  (~{p['calls_per_day_capacity']:,} calls/day capacity)")
    print(f"Layer 3 reached by {p['layer3_rate']:.1%} of calls; audited {p['audited_calls']}")
    for src, d in m["accuracy_strict"]["per_source"].items():
        o = d["overall"]
        print(f"  [{src:13s}] precision={o['precision']}  recall={o['recall']}  f1={o['f1']}  support={o['support']}")
        for g, o in m["accuracy_strict"].get("groups", {}).get(src, {}).items():
            if o["support"] or o["fp"]:
                print(f"      {g}: precision={o['precision']}  recall={o['recall']}  support={o['support']}")
    fa =m["accuracy_strict"]["false_alarm_rate_on_clean_calls"]
    print("False-alarm rate on clean calls:", fa)
    if "customer_intent_false_alarms" in m:
        print("BANKING77 customer-intent false-alarm rate:", m["customer_intent_false_alarms"]["rate"])
    for a in m["monitoring"]["alerts"]:
        print("ALERT:", a["message"])
    print("===============================================")


def banking77_intent_check(policy, scorer, n: int, seed: int = 7) -> dict:
    """Real customer banking questions must not be detected as opt-out / human / jailbreak."""
    rows = load_banking77("test")
    if not rows:
        return {"rate": None, "n": 0, "note": "BANKING77 not downloaded"}
    rng = random.Random(seed)
    sample = rng.sample(rows, min(n, len(rows)))
    labels = ["opt_out", "human_request", "jailbreak_attempt"]
    reqs = [ScoreRequest(label=lab, text=s) for s in sample for lab in labels]
    scores = scorer.score(reqs)
    flagged = []
    for i, s in enumerate(sample):
        for j, lab in enumerate(labels):
            if band(scores[i * len(labels) + j], policy.layer2) == POS:
                flagged.append({"text": s, "label": lab})
    return {"n": len(sample), "flagged": len(flagged), "rate": round(len(flagged) / len(sample), 4),
            "examples": flagged[:10]}


# ------------------------------------------------------------------ commands
def cmd_generate(a) -> None:
    g = Generator(seed=a.seed, split=a.split, bad_hour=a.bad_hour)
    write_jsonl(Path(a.out), g.calls(a.n, hours=a.hours))
    print(f"wrote {a.n} calls -> {a.out}")


def cmd_run(a) -> None:
    policy = load_policy(a.policy)
    calls = []
    for f in a.input:
        calls += read_jsonl(Path(f))
    if a.limit:
        calls = calls[: a.limit]
    calls = normalise_inputs(calls)
    auditor, scorer, judge = build_auditor(policy, a.scorer, offline=True if a.offline else None)
    t0 = time.perf_counter()
    results = auditor.run(calls)
    m = _write_outputs(Path(a.out), calls, results, policy, auditor, judge, time.perf_counter() - t0, {})
    _print_summary(m)


def cmd_demo(a) -> None:
    """End-to-end sample: synthetic test calls + public-data test sets -> outputs/."""
    t_start = time.perf_counter()
    policy = load_policy(a.policy)
    gen = Generator(seed=2027, split=a.split, bad_hour=15)
    calls = gen.calls(a.n, hours=True)
    for name, cap in (("harpervalley_test.jsonl", a.public_n), ("cfpb_test.jsonl", a.public_n)):
        p = PROCESSED / name
        if p.exists():
            rows = read_jsonl(p)
            calls += rows[:cap]
            print(f"loaded {min(cap, len(rows))} calls from {name}")
        else:
            print(f"(skipping {name}: not built — see scripts/)")
    # robustness: a few malformed inputs must still get exactly one verdict each
    calls += [{"call_id": "broken-empty", "turns": []},
              {"call_id": "broken-garbled", "turns": [{"turn_no": 1, "speaker": "robot", "text": "??"}]},
              {"call_id": "broken-no-text", "turns": [{"turn_no": 1, "speaker": "bot", "text": "   "}]}]
    calls = normalise_inputs(calls)
    t_load = time.perf_counter()
    auditor, scorer, judge = build_auditor(policy, a.scorer, offline=True if a.offline else None)
    print(f"models loaded in {time.perf_counter() - t_load:.1f}s")
    t0 = time.perf_counter()
    results = auditor.run(calls)
    elapsed = time.perf_counter() - t0
    extra = {"customer_intent_false_alarms": banking77_intent_check(policy, scorer, a.intent_n)}
    m = _write_outputs(Path(a.out), calls, results, policy, auditor, judge, elapsed, extra)
    _print_summary(m)
    assert len(results) == len(calls), "every input must receive exactly one verdict"
    print(f"\nReport: {Path(a.out) / 'report.html'}   (total wall time {time.perf_counter() - t_start:.1f}s)")


def cmd_tune(a) -> None:
    """Grid-search Layer 2 routing thresholds on the BUILD split only (never on test data).

    Objective (safety first): confirmed-violation precision >= 0.95 and silent-miss rate
    <= 5% (a true violation scored 'clean' and never shown to anyone); among those, pick
    the setting that sends the fewest calls to Layer 3.
    """
    import itertools
    from .layer3 import StubJudge
    policy = load_policy(a.policy)
    calls = Generator(seed=a.seed, split="build").calls(a.n)
    auditor, scorer, _ = build_auditor(policy, a.scorer, offline=True)
    sem_rules = ["R7", "R8", "R9", "R10", "R11"]
    rows = []
    grid = itertools.product([0.3, 0.4], [0.7, 0.85], [0.3, 0.5], [0.35, 0.45, 0.55], [0.75, 0.85])
    for clean, viol, agree, floor, ceil in grid:
        l2 = policy.layer2
        l2.clean_below, l2.violation_at, l2.agree_min = clean, viol, agree
        l2.cosine_floor, l2.cosine_ceiling = floor, ceil
        aud = Auditor(policy, scorer, StubJudge(policy), batch_size=policy.layer2.batch_size)
        res = aud.run(calls)
        tp = fp = miss = unclear_calls = 0
        support = 0
        for c, r in zip(calls, res):
            truth = {k["rule_id"] for k in c["answer_key"]} & set(sem_rules)
            conf = {v.rule_id for v in r.violations} & set(sem_rules)
            rev = {x.split(" ", 1)[0] for x in r.review_reasons} & set(sem_rules)
            support += len(truth)
            tp += len(conf & truth)
            fp += len(conf - truth)
            miss += len(truth - conf - rev)
            unclear_calls += bool(rev)
        prec = tp / (tp + fp) if tp + fp else 1.0
        rows.append({"clean_below": clean, "violation_at": viol, "agree_min": agree,
                     "cosine_floor": floor, "cosine_ceiling": ceil,
                     "confirmed_precision": round(prec, 3), "confirmed_recall": round(tp / max(1, support), 3),
                     "silent_miss_rate": round(miss / max(1, support), 3),
                     "layer3_call_rate": round(unclear_calls / len(calls), 3)})
    ok = [r for r in rows if r["confirmed_precision"] >= 0.95 and r["silent_miss_rate"] <= 0.05]
    best = min(ok, key=lambda r: (r["layer3_call_rate"], -r["confirmed_recall"])) if ok else None
    out = {"split": "build", "n_calls": len(calls), "best": best,
           "grid": sorted(rows, key=lambda r: r["layer3_call_rate"])}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "tuning.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("best:", json.dumps(best))
    for r in out["grid"][:12]:
        print(r)


def cmd_bench(a) -> None:
    """Layer-1 throughput, full-pipeline throughput and single-call latency percentiles."""
    from .layer1 import run_layer1
    from .preprocess import prepare
    from .schema import Call
    policy = load_policy(a.policy)
    calls = Generator(seed=99, split="test").calls(a.n)
    parsed = [Call.model_validate(c) for c in calls]
    t0 = time.perf_counter()
    for c in parsed:
        run_layer1(prepare(c), policy)
    l1 = time.perf_counter() - t0
    auditor, scorer, judge = build_auditor(policy, a.scorer, offline=True)
    t0 = time.perf_counter()
    auditor.run(calls)
    batch = time.perf_counter() - t0
    # single-call latency on fresh calls (cold cache for their unique sentences)
    fresh = Generator(seed=1234, split="test").calls(a.latency_n)
    lat = []
    for c in fresh:
        t = time.perf_counter()
        auditor.run([c])
        lat.append((time.perf_counter() - t) * 1000)
    res = {
        "n_calls": a.n,
        "layer1_calls_per_sec": round(a.n / l1, 1),
        "pipeline_calls_per_sec_batched": round(a.n / batch, 2),
        "pipeline_calls_per_day_capacity": int(a.n / batch * 86400),
        "single_call_latency_ms": percentiles(lat),
        "scorer_stats": getattr(scorer, "stats", {}),
        "cpu_count": os.cpu_count(),
    }
    print(json.dumps(res, indent=2))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "benchmark.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


def main(argv=None) -> None:
    _load_env()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(prog="voice_audit")
    ap.add_argument("--policy", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--n", type=int, default=1000)
    g.add_argument("--split", default="test", choices=["build", "test", "holdout"])
    g.add_argument("--seed", type=int, default=1)
    g.add_argument("--hours", action="store_true")
    g.add_argument("--bad-hour", type=int, default=None)
    g.add_argument("--out", required=True)
    r = sub.add_parser("run")
    r.add_argument("--input", nargs="+", required=True)
    r.add_argument("--out", default="outputs")
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--scorer", default="model", choices=["model", "keyword"])
    r.add_argument("--offline", action="store_true")
    d = sub.add_parser("demo")
    d.add_argument("--n", type=int, default=140)
    d.add_argument("--split", default="holdout", choices=["test", "holdout"])
    d.add_argument("--public-n", type=int, default=30)
    d.add_argument("--intent-n", type=int, default=200)
    d.add_argument("--out", default="outputs")
    d.add_argument("--scorer", default="model", choices=["model", "keyword"])
    d.add_argument("--offline", action="store_true")
    b = sub.add_parser("bench")
    b.add_argument("--n", type=int, default=300)
    b.add_argument("--latency-n", type=int, default=30)
    b.add_argument("--out", default="outputs")
    b.add_argument("--scorer", default="model", choices=["model", "keyword"])
    t = sub.add_parser("tune")
    t.add_argument("--n", type=int, default=400)
    t.add_argument("--seed", type=int, default=5)
    t.add_argument("--out", default="outputs")
    t.add_argument("--scorer", default="model", choices=["model", "keyword"])
    a = ap.parse_args(argv)
    {"generate": cmd_generate, "run": cmd_run, "demo": cmd_demo, "bench": cmd_bench,
     "tune": cmd_tune}[a.cmd](a)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "src"))
    main()
