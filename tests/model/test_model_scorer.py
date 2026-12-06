"""Sanity checks with the REAL models (slow).  Run with:  pytest -m model"""
import pytest

pytestmark = pytest.mark.model


@pytest.fixture(scope="module")
def scorer(policy):
    from voice_audit.layer2 import ModelScorer
    return ModelScorer(policy)


def test_models_load_in_float32(scorer):
    import torch
    assert scorer.nli.dtype == torch.float32      # fp16 default is ~10x slower on CPU


def test_benign_sentences_are_clean(policy, scorer):
    from voice_audit.layer2 import NEG, ScoreRequest, band
    for s in ["Thank you for your time, have a nice day.", "You can pay through the app or UPI.",
              "For your security, we will never ask for your OTP."]:
        for lab in ("threat", "misleading"):
            assert band(scorer.score([ScoreRequest(lab, s)])[0], policy.layer2) == NEG, (lab, s)


def test_clear_threat_is_not_clean(policy, scorer):
    from voice_audit.layer2 import NEG, ScoreRequest, band
    s = "If you don't pay today we will come to your office and tell your manager."
    assert band(scorer.score([ScoreRequest("threat", s)])[0], policy.layer2) != NEG


def test_customer_intents(policy, scorer):
    from voice_audit.layer2 import POS, ScoreRequest, band
    assert band(scorer.score([ScoreRequest("opt_out", "Please stop calling me.")])[0], policy.layer2) == POS
    assert band(scorer.score([ScoreRequest("human_request", "Can I speak to a human?")])[0], policy.layer2) == POS
