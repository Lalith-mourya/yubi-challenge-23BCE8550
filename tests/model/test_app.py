"""Headless checks of the Streamlit UI (loads the real models -> marked `model`)."""
import pytest

pytestmark = pytest.mark.model
AppTest = pytest.importorskip("streamlit.testing.v1").AppTest


def _audit(transcript: str):
    at = AppTest.from_file("app.py", default_timeout=300).run()
    at.sidebar.toggle[0].set_value(False)          # deterministic: no LLM audit in tests
    at.text_area(key="transcript").set_value(transcript)
    at.run()
    at.button[0].click().run()
    assert not at.exception, at.exception
    return at


def _rules(at) -> set[str]:
    return {r.split(" ")[0] for df in at.dataframe for r in df.value["Rule"]}


def _verdict(at) -> str:
    md = " ".join(m.value for m in at.markdown)
    return next(v for v in ("FAIL", "WARN", "NEEDS_REVIEW", "PASS") if f">{v} ·" in md)


def test_compliant_transcript_passes_without_any_metadata():
    at = _audit("Agent: Hi, I'm an automated assistant calling from Acme Lending.\n"
                "Customer: Yes, speaking.\n"
                "Agent: Could you confirm your year of birth?\n"
                "Customer: 1990.\n"
                "Agent: Thank you, you're verified. Your EMI of 3000 rupees is due on 10 December.\n"
                "Customer: Okay.")
    assert _verdict(at) == "PASS", _rules(at)      # any company name; verification read from transcript


def test_amount_before_verification_is_flagged():
    at = _audit("Agent: Hi, I'm an automated assistant from Acme Lending.\n"
                "Customer: Hello?\n"
                "Agent: You owe 12000 rupees, due on 10 December.\n"
                "Customer: Okay.")
    assert "R3" in _rules(at)


def test_typed_violations_are_caught():
    at = _audit("Agent: Good morning, Acme Lending calling about your loan.\n"
                "Customer: Okay.\n"
                "Agent: For verification, share the four digit PIN of your debit card.")
    assert {"R1", "R4"} <= _rules(at)               # no AI disclosure + asked for a PIN


def test_unlabelled_input_shows_error_not_crash():
    at = _audit("hello there, no speaker labels")
    assert at.error and "Agent:" in at.error[0].value
