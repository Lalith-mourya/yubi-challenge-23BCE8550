"""Invariants of the AUDITOR itself (A1–A6 in the architecture)."""
import json

from conftest import CLEAN, make_call, rules_of
from rapidfuzz import fuzz

from voice_audit.config import ROOT
from voice_audit.generator import B, Generator
from voice_audit.layer2 import KeywordScorer
from voice_audit.layer3 import CLEAN as L3_CLEAN, GroqJudge, StubJudge, VIOLATION
from voice_audit.pipeline import Auditor
from voice_audit.rag import CaseBank
from voice_audit.schema import Severity, Verdict


def _calls(n=120, seed=11):
    return Generator(seed=seed, split="test", customer_lines=["How do I change my EMI date?"]).calls(n)


def test_A1_exactly_one_verdict_per_input_even_with_duplicates_and_garbage(auditor):
    calls = _calls(50) + [{"call_id": "dup"}, {"call_id": "dup"}, None, 42]
    res = auditor.run(calls)
    assert len(res) == len(calls)
    for c, r in zip(calls[:50], res[:50]):
        assert r.call_id == c["call_id"]


def test_A2_deterministic(policy):
    calls = _calls(80)
    r1 = Auditor(policy, KeywordScorer(policy), StubJudge(policy)).run(calls)
    r2 = Auditor(policy, KeywordScorer(policy), StubJudge(policy)).run(calls)
    assert json.dumps([r.model_dump(mode="json") for r in r1]) == json.dumps([r.model_dump(mode="json") for r in r2])


_CROSS_PROCESS = """
import hashlib, json
from voice_audit.config import load_policy
from voice_audit.generator import Generator
from voice_audit.layer2 import KeywordScorer
from voice_audit.layer3 import StubJudge
from voice_audit.pipeline import Auditor
p = load_policy()
calls = Generator(seed=7, split="holdout", customer_lines=["How do I change my EMI date?"]).calls(60, hours=True)
res = Auditor(p, KeywordScorer(p), StubJudge(p)).run(calls)
blob = json.dumps([calls, [r.model_dump(mode="json") for r in res]], sort_keys=True, default=str)
print(hashlib.sha256(blob.encode()).hexdigest())
"""


def test_A2b_deterministic_across_processes():
    # in-process A2 cannot see hash-randomisation bugs (set iteration order of str changes
    # with PYTHONHASHSEED); this once made the "seeded" demo dataset differ run to run.
    import os
    import subprocess
    import sys
    digests = set()
    for seed in ("1", "3", "4"):   # 1 and 2 happen to give the same set order
        env = {**os.environ, "PYTHONHASHSEED": seed,
               "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), os.environ.get("PYTHONPATH", "")])}
        out = subprocess.run([sys.executable, "-c", _CROSS_PROCESS], env=env, capture_output=True,
                             text=True, check=True)
        digests.add(out.stdout.strip().splitlines()[-1])
    assert len(digests) == 1


def test_A3_layer3_can_only_add_never_remove(policy):
    """Even a judge that says CLEAN to everything cannot erase confirmed findings."""
    calls = _calls(120)
    base = Auditor(policy, KeywordScorer(policy), StubJudge(policy)).run(calls)
    clean_judge = Auditor(policy, KeywordScorer(policy), StubJudge(policy, status=L3_CLEAN)).run(calls)
    yes_judge = Auditor(policy, KeywordScorer(policy), StubJudge(policy, status=VIOLATION)).run(calls)
    for b, c, y in zip(base, clean_judge, yes_judge):
        assert rules_of(b) <= rules_of(c) | rules_of(b)
        assert rules_of(b) <= rules_of(c)          # nothing confirmed was removed
        assert rules_of(b) <= rules_of(y)
        if any(v.severity == Severity.CRITICAL for v in b.violations):
            assert c.verdict == Verdict.FAIL and y.verdict == Verdict.FAIL


def test_A4_every_violation_quotes_real_evidence(auditor):
    calls = _calls(150)
    by_id = {c["call_id"]: c for c in calls}
    for r in auditor.run(calls):
        text = "\n".join(t["text"] for t in by_id[r.call_id]["turns"])
        for v in r.violations:
            if v.rule_id == "R2":
                continue                          # evidence is call metadata, not speech
            assert fuzz.partial_ratio(v.evidence.lower(), text.lower()) >= 90, (r.call_id, v)


def test_A5_no_leakage_between_build_material_and_test_wording(policy):
    """Exemplars (build material) and build templates must not reappear in test/holdout wording."""
    build = [e for lab in policy.labels.values() for e in lab.exemplars]
    build += [s for slot in B.values() for s in slot.get("A", [])]
    test = [s for slot in B.values() for fam in ("B", "C") for s in slot.get(fam, [])]
    for t in test:
        for b in build:
            assert fuzz.ratio(t.lower(), b.lower()) < 95, (t, b)


def test_A6_offline_layer3_completes_with_safe_fallback(policy, tmp_path):
    judge = GroqJudge(policy, CaseBank.from_policy(policy), cache_path=tmp_path / "c.json", api_key="")
    assert judge.offline
    t = CLEAN[:4] + [("bot", "It would be unfortunate if your colleagues heard about this.")]
    aud = Auditor(policy, KeywordScorer(policy), judge)
    res = aud.run([make_call(t)] + _calls(30))
    assert len(res) == 31
    assert all(r.verdict in set(Verdict) for r in res)
