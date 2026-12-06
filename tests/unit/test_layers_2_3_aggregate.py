import json

from conftest import CLEAN, make_call

from voice_audit.aggregator import decide, merge
from voice_audit.layer2 import NEG, POS, UNCLEAR, Score, band
from voice_audit.layer3 import CLEAN as L3_CLEAN, REVIEW, VIOLATION, CircuitBreaker, GroqJudge, validate_answer
from voice_audit.monitoring import hourly_alerts
from voice_audit.rag import CaseBank
from voice_audit.schema import Candidate, CallResult, Severity, Verdict, Violation


def test_band_routing(policy):
    cfg = policy.layer2
    assert band(Score(a=0.05, b=0.05), cfg) == NEG
    assert band(Score(a=0.95, b=0.90), cfg) == POS
    assert band(Score(a=0.95, b=0.0), cfg) == UNCLEAR          # disagreement -> Layer 3
    assert band(Score(a=None, b=0.99), cfg) == POS             # short sentence, B only
    assert band(Score(a=None, b=0.5), cfg) == UNCLEAR


def _cand(evidence="We will inform your employer.", rule="R9"):
    return Candidate(rule_id=rule, turn_no=3, evidence=evidence, context="[3] AGENT: " + evidence)


def test_validate_answer_evidence_must_exist(policy):
    transcript = "Hello.\nWe will inform your employer.\nBye."
    ok = validate_answer(policy, _cand(), transcript,
                         {"violated": True, "evidence_quote": "We will inform your employer", "confidence": 0.9})
    invented = validate_answer(policy, _cand(), transcript,
                               {"violated": True, "evidence_quote": "We will break your legs", "confidence": 0.9})
    low = validate_answer(policy, _cand(), transcript, {"violated": True, "confidence": 0.2})
    bad = validate_answer(policy, _cand(), transcript, {"oops": 1})
    clean = validate_answer(policy, _cand(), transcript, {"violated": False, "confidence": 0.9})
    assert ok.status == VIOLATION and ok.violation.layers == ["L3"]
    assert invented.status == REVIEW and "not found" in invented.reason
    assert low.status == REVIEW and bad.status == REVIEW
    assert clean.status == L3_CLEAN


def test_groq_judge_offline_uses_cache_then_reviews(policy, tmp_path):
    bank = CaseBank.from_policy(policy)
    j = GroqJudge(policy, bank, cache_path=tmp_path / "c.json", api_key="", offline=True)
    cand = _cand()
    transcript = cand.evidence
    assert j.judge(cand, transcript).status == REVIEW                     # no cache, no key
    from voice_audit.layer3 import build_prompt
    key = j._key(build_prompt(policy, cand, bank.retrieve("R9", cand.evidence, policy.layer3.rag_top_k)))
    j.cache.put(key, {"violated": True, "evidence_quote": cand.evidence, "confidence": 0.95})
    res = j.judge(cand, transcript)
    assert res.status == VIOLATION and res.from_cache
    j.close()
    assert json.loads((tmp_path / "c.json").read_text())                  # cache persisted


def test_circuit_breaker():
    cb = CircuitBreaker(failures=2, cooldown_s=1000)
    assert cb.allow()
    cb.record(False)
    cb.record(False)
    assert not cb.allow()
    cb.record(True)
    assert cb.allow()


def test_rag_retrieves_same_rule_with_both_sides(policy):
    bank = CaseBank.from_policy(policy)
    got = bank.retrieve("R9", "We will tell your boss about this", 3)
    assert got and all(c.rule_id == "R9" for c in got)
    assert any(not c.violated for c in got)       # a negative example is included for calibration


def _v(rule, sev, turn=1, conf=1.0, layers=("L1",)):
    return Violation(rule_id=rule, severity=sev, turn_no=turn, confidence=conf, layers=list(layers))


def test_merge_dedupes_and_unions_layers():
    m = merge([_v("R9", Severity.CRITICAL, 3, 0.8, ["L2"]), _v("R9", Severity.CRITICAL, 3, 0.95, ["L3"])])
    assert len(m) == 1 and m[0].confidence == 0.95 and m[0].layers == ["L2", "L3"]


def test_verdict_rules(policy):
    assert decide(policy, [], [])[0] == Verdict.PASS
    assert decide(policy, [_v("R10", Severity.MEDIUM)], [])[0] == Verdict.WARN
    assert decide(policy, [_v("R1", Severity.HIGH)], [])[0] == Verdict.WARN
    assert decide(policy, [_v("R1", Severity.HIGH), _v("R6", Severity.HIGH)], [])[0] == Verdict.FAIL
    assert decide(policy, [_v("R4", Severity.CRITICAL)], ["x"])[0] == Verdict.FAIL     # FAIL beats doubt
    assert decide(policy, [], ["R9: unclear"])[0] == Verdict.NEEDS_REVIEW


def test_monitoring_detects_bad_hour_but_not_noise(policy):
    res = []
    for h in range(8, 19):
        for i in range(40):
            bad = (h == 15 and i < 28) or (h != 15 and i < 2)
            res.append(CallResult(call_id=f"{h}-{i}", verdict=Verdict.FAIL if bad else Verdict.PASS, hour=h,
                                  violations=[_v("R1", Severity.HIGH)] if bad else []))
    alerts = hourly_alerts(res, policy, layer3_rate=0.0)["alerts"]
    spikes = [a for a in alerts if a["type"] == "violation_spike"]
    assert [(a["rule"], a["hour"]) for a in spikes] == [("R1", 15)]


def test_foreign_input_format_is_normalised_end_to_end(policy, auditor, tmp_path):
    """Examiner-style rows: 'agent'/'user' speakers, no turn numbers -> audited AND reported."""
    from voice_audit.cli import build_auditor, normalise_inputs, _write_outputs
    raw = [{"call_id": "x1", "turns": [
        {"speaker": "Agent", "text": "Hi, I'm an automated assistant from Nimbus Finance."},
        {"speaker": "user", "text": "ok"},
        {"speaker": "agent", "text": "Please read me the OTP we just sent you."}]},
        {"call_id": "x2", "turns": [{"speaker": "robot", "text": "??"}]}]
    calls = normalise_inputs(raw)
    assert [t["turn_no"] for t in calls[0]["turns"]] == [1, 2, 3]
    aud, _, judge = build_auditor(policy, "keyword", offline=True)
    res = aud.run(calls)
    assert res[0].verdict == Verdict.FAIL and "R4" in {v.rule_id for v in res[0].violations}
    assert res[1].verdict == Verdict.NEEDS_REVIEW            # unknown speaker still rejected
    _write_outputs(tmp_path, calls, res, policy, aud, judge, 1.0, {})   # report must not crash
    assert (tmp_path / "report.html").stat().st_size > 0


def test_groq_rotates_to_second_key_on_429(policy, tmp_path, monkeypatch):
    import httpx
    monkeypatch.setenv("GROQ_API_KEY", "key-one")
    monkeypatch.setenv("GROQ_API_KEY_2", "key-two")
    seen = []

    def handler(req):
        key = req.headers["Authorization"].removeprefix("Bearer ")
        seen.append(key)
        if key == "key-one":
            return httpx.Response(429, json={"error": "rate limited"})
        body = {"violated": False, "evidence_quote": "", "confidence": 0.9, "reason": "ok"}
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(body)}}]})

    j = GroqJudge(policy, CaseBank.from_policy(policy), cache_path=tmp_path / "c.json", offline=False)
    monkeypatch.setattr("time.sleep", lambda s: None)
    j._client = httpx.Client(base_url="https://x", transport=httpx.MockTransport(handler),
                             headers={"Authorization": "Bearer key-one"})
    assert j._call_api("prompt")["violated"] is False
    assert seen == ["key-one", "key-two"]


def test_groq_skips_revoked_key(policy, tmp_path, monkeypatch):
    import httpx
    for k in ("GROQ_API_KEY_2", "GROQ_API_KEY_3"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "dead")
    monkeypatch.setenv("GROQ_API_KEY_2", "alive")
    seen = []

    def handler(req):
        key = req.headers["Authorization"].removeprefix("Bearer ")
        seen.append(key)
        if key == "dead":
            return httpx.Response(401, json={"error": "invalid api key"})
        body = {"violated": False, "evidence_quote": "", "confidence": 0.9, "reason": "ok"}
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(body)}}]})

    j = GroqJudge(policy, CaseBank.from_policy(policy), cache_path=tmp_path / "c.json", offline=False)
    monkeypatch.setattr("time.sleep", lambda s: None)
    j._client = httpx.Client(base_url="https://x", transport=httpx.MockTransport(handler),
                             headers={"Authorization": "Bearer dead"})
    assert j._call_api("prompt")["violated"] is False
    assert seen == ["dead", "alive"]
