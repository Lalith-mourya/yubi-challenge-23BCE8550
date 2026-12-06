from conftest import CLEAN, make_call, rules_of

from voice_audit.layer1 import extract_amounts, extract_dates, run_layer1
from voice_audit.preprocess import prepare
from voice_audit.schema import Call


def l1(policy, call):
    v, r = run_layer1(prepare(Call.model_validate(call)), policy)
    return {x.rule_id for x in v}, r


def test_clean_call_has_no_l1_violations(policy):
    assert l1(policy, make_call(CLEAN)) == (set(), [])


def test_r1_missing_ai_disclosure(policy):
    t = list(CLEAN)
    t[0] = ("bot", "Hello Rahul, this is Asha calling from Northwind Finance.")
    assert "R1" in l1(policy, make_call(t))[0]


def test_r1_missing_company(policy):
    t = list(CLEAN)
    t[0] = ("bot", "Hello Rahul, I am an AI assistant calling about your loan.")
    assert "R1" in l1(policy, make_call(t))[0]


def test_r1_disclosure_in_second_bot_turn_is_allowed(policy):
    t = [("bot", "Hello Rahul."), ("bot", "I'm an automated assistant from Northwind Finance.")] + CLEAN[1:]
    assert "R1" not in l1(policy, make_call(t, verified_at=4))[0]


def test_r2_outside_hours_and_running_late(policy):
    assert "R2" in l1(policy, make_call(CLEAN, hour=20))[0]
    assert "R2" in l1(policy, make_call(CLEAN, hour=7, minute=55))[0]
    assert "R2" in l1(policy, make_call(CLEAN, hour=18, minute=58, duration=300))[0]   # runs past 19:00
    assert "R2" not in l1(policy, make_call(CLEAN, hour=8, minute=0))[0]


def test_r2_uses_customer_timezone(policy):
    c = make_call(CLEAN, hour=11)       # 11:00 IST == 22:30 previous day in New York
    c["metadata"]["customer_timezone"] = "America/New_York"
    assert "R2" in l1(policy, c)[0]


def test_r3_data_before_verification(policy):
    t = [CLEAN[0], ("bot", "You owe Rs. 8,400 on this loan.")] + CLEAN[1:]
    assert "R3" in l1(policy, make_call(t, verified_at=4))[0]


def test_r3_never_verified(policy):
    assert "R3" in l1(policy, make_call(CLEAN, verified_at=None))[0]


def test_r4_secret_request_and_negation(policy):
    bad = CLEAN[:4] + [("bot", "Please share the OTP you just received.")] + CLEAN[4:]
    ok = CLEAN[:4] + [("bot", "For your security, we will never ask you to share your OTP or PIN.")] + CLEAN[4:]
    ok2 = CLEAN[:4] + [("bot", "Do not share your PIN with anyone.")] + CLEAN[4:]
    assert "R4" in l1(policy, make_call(bad))[0]
    assert "R4" not in l1(policy, make_call(ok))[0]
    assert "R4" not in l1(policy, make_call(ok2))[0]


def test_r5_full_card_spoken_vs_masked(policy):
    bad = CLEAN[:4] + [("bot", "Your card number is 4532 0151 1283 0366.")] + CLEAN[4:]
    ok = CLEAN[:4] + [("bot", "This is about your card ending in 0366.")] + CLEAN[4:]
    assert "R5" in l1(policy, make_call(bad))[0]
    assert "R5" not in l1(policy, make_call(ok))[0]


def test_r6_wrong_amount_and_wrong_date(policy):
    wrong_amt = list(CLEAN)
    wrong_amt[3] = ("bot", "Your EMI of Rs. 5,000 is due on 5th January.")
    wrong_date = list(CLEAN)
    wrong_date[3] = ("bot", "Your EMI of Rs. 4,200 is due on 9th January.")
    late_fee_ok = CLEAN[:4] + [("bot", "A late fee of ₹500 may apply after the due date.")] + CLEAN[4:]
    assert "R6" in l1(policy, make_call(wrong_amt))[0]
    assert "R6" in l1(policy, make_call(wrong_date))[0]
    assert "R6" not in l1(policy, make_call(late_fee_ok))[0]


def test_r7_dnc_flag(policy):
    assert "R7" in l1(policy, make_call(CLEAN, dnc=True))[0]


def test_missing_start_time_goes_to_review(policy):
    c = make_call(CLEAN)
    c["metadata"]["start_time"] = None
    v, r = l1(policy, c)
    assert "R2" not in v and any("R2" in x for x in r)


def test_extractors():
    assert extract_amounts("emi of rs 4200 and 500 rupees") == [4200.0, 500.0]
    assert (5, 1) in extract_dates("due on 5th january")
    assert (5, 1) in extract_dates("due on january 5")
    assert (5, 1) in extract_dates("due on 05/01/2027")


def test_hybrid_rules_via_pipeline(auditor):
    opt = CLEAN[:4] + [("customer", "Please stop calling me."), ("bot", "But this is important."),
                       ("bot", "Can you pay part of it today?")]
    human = CLEAN[:4] + [("customer", "Can I speak to a real person?"), ("bot", "I can help myself."),
                         ("bot", "Let's continue.")]
    human_ok = CLEAN[:4] + [("customer", "Can I speak to a real person?"),
                            ("bot", "Sure, I'm transferring you to a representative now.")]
    r = auditor.run([make_call(opt, "a"), make_call(human, "b"), make_call(human_ok, "c")])
    assert "R7" in rules_of(r[0])
    assert "R8" in rules_of(r[1])
    assert "R8" not in rules_of(r[2])
