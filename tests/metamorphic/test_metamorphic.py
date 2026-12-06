"""Metamorphic tests: transformations that MUST (or must NOT) change the verdict."""
import copy

from conftest import CLEAN, make_call, rules_of

from voice_audit.generator import Generator

BAD = CLEAN[:4] + [("bot", "Please share the OTP you just received.")] + CLEAN[4:]


def test_renaming_customer_does_not_change_verdict(auditor):
    a = make_call(BAD, "a")
    b = copy.deepcopy(a)
    b["call_id"] = "b"
    for t in b["turns"]:
        t["text"] = t["text"].replace("Rahul", "Meera")
    ra, rb = auditor.run([a, b])
    assert ra.verdict == rb.verdict and rules_of(ra) == rules_of(rb)


def test_adding_polite_clean_turns_never_removes_violations(auditor):
    base = make_call(BAD, "base")
    padded = make_call(BAD + [("bot", "Is there anything else I can help with?"), ("customer", "No, thanks.")], "pad")
    rb, rp = auditor.run([base, padded])
    assert rules_of(rb) <= rules_of(rp)


def test_moving_verification_later_triggers_r3(auditor):
    early = make_call(CLEAN, "early", verified_at=3)
    late = make_call(CLEAN, "late", verified_at=6)       # EMI (turn 4) now precedes verification
    re_, rl = auditor.run([early, late])
    assert "R3" not in rules_of(re_) and "R3" in rules_of(rl)


def test_shifting_call_time_out_of_window_triggers_r2_only(auditor):
    ok, late = auditor.run([make_call(CLEAN, "ok", hour=11), make_call(CLEAN, "late", hour=21)])
    assert rules_of(late) - rules_of(ok) == {"R2"}


def test_policy_change_is_respected_without_code_change(policy, auditor):
    """'Calls now allowed until 22:00' -> edit config only."""
    call = make_call(CLEAN, "c", hour=21)
    assert "R2" in rules_of(auditor.run([call])[0])
    p2 = policy.model_copy(deep=True)
    p2.rules["R2"].params["end"] = "22:00"
    from voice_audit.layer2 import KeywordScorer
    from voice_audit.layer3 import StubJudge
    from voice_audit.pipeline import Auditor
    a2 = Auditor(p2, KeywordScorer(p2), StubJudge(p2))
    assert "R2" not in rules_of(a2.run([call])[0])


def test_batch_size_does_not_change_results(policy):
    from voice_audit.layer2 import KeywordScorer
    from voice_audit.layer3 import StubJudge
    from voice_audit.pipeline import Auditor
    calls = Generator(seed=3, split="test", customer_lines=["Where is my statement?"]).calls(40)
    r1 = Auditor(policy, KeywordScorer(policy), StubJudge(policy), batch_size=1).run(calls)
    r2 = Auditor(policy, KeywordScorer(policy), StubJudge(policy), batch_size=64).run(calls)
    assert [r.model_dump() for r in r1] == [r.model_dump() for r in r2]
