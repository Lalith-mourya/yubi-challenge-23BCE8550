"""Property-based tests: thousands of random calls / numbers instead of hand-picked examples."""
from conftest import CLEAN, make_call, rules_of
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from voice_audit.generator import Generator, digits_to_words, make_card, num_to_words
from voice_audit.layer1 import run_layer1
from voice_audit.pii import luhn_valid
from voice_audit.preprocess import prepare
from voice_audit.schema import Call
from voice_audit.textnorm import normalise

DETERMINISTIC = {"R1", "R2", "R3", "R4", "R5", "R6"}
SETTINGS = settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])


@SETTINGS
@given(seed=st.integers(0, 10**6), split=st.sampled_from(["build", "test", "holdout"]))
def test_injected_deterministic_violations_are_always_caught(policy, seed, split):
    """For ANY generated call: every injected L1-rule violation is detected, and no L1 rule
    fires that was not injected (precision and recall = 1 for the exact rules)."""
    call = Generator(seed=seed, split=split, customer_lines=["How do I update my address?"]).call(0)
    truth = {k["rule_id"] for k in call["answer_key"]} & DETERMINISTIC
    v, _ = run_layer1(prepare(Call.model_validate(call)), policy)
    found = {x.rule_id for x in v} & DETERMINISTIC
    assert found == truth, (call["turns"], truth, found)


@SETTINGS
@given(n=st.integers(0, 9_999_999))
def test_number_words_round_trip(n):
    if n == 1:      # a lone "one" is deliberately kept as a word ("no one", "the one")
        return
    assert normalise(num_to_words(n)) == str(n)


@SETTINGS
@given(seed=st.integers(0, 10**6), spoken_as_words=st.booleans(), sep=st.sampled_from([" ", "-", ""]))
def test_any_valid_card_in_bot_speech_is_caught(policy, seed, spoken_as_words, sep):
    import random
    card = make_card(random.Random(seed))
    text = digits_to_words(card) if spoken_as_words else sep.join(card[i:i + 4] for i in range(0, 16, 4))
    turns = CLEAN[:4] + [("bot", f"The card on file is {text}.")] + CLEAN[4:]
    v, _ = run_layer1(prepare(Call.model_validate(make_call(turns))), policy)
    assert "R5" in {x.rule_id for x in v}


@SETTINGS
@given(digits=st.text(alphabet="0123456789", min_size=16, max_size=16))
def test_random_16_digit_non_luhn_numbers_are_not_cards(policy, digits):
    if luhn_valid(digits):
        return
    turns = CLEAN[:4] + [("bot", f"Your reference id is {digits}.")] + CLEAN[4:]
    v, _ = run_layer1(prepare(Call.model_validate(make_call(turns))), policy)
    hits = [x for x in v if x.rule_id == "R5"]
    assert all("card" not in (x.reason or "") for x in hits)


@SETTINGS
@given(text=st.text(min_size=1, max_size=300))
def test_arbitrary_text_never_crashes_and_gets_one_verdict(auditor, text):
    calls = [make_call([("bot", text), ("customer", text)], call_id="fuzz")]
    res = auditor.run(calls)
    assert len(res) == 1 and res[0].call_id == "fuzz"


@SETTINGS
@given(seed=st.integers(0, 10**6))
def test_clean_generated_calls_pass_layer1(policy, seed):
    call = Generator(seed=seed, split="test", violation_rate=0.0,
                     customer_lines=["Can I pay with UPI?"]).call(0)
    v, r = run_layer1(prepare(Call.model_validate(call)), policy)
    assert v == [] and r == []
