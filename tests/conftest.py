import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from voice_audit.config import load_policy  # noqa: E402
from voice_audit.layer2 import KeywordScorer  # noqa: E402
from voice_audit.layer3 import StubJudge  # noqa: E402
from voice_audit.pipeline import Auditor  # noqa: E402

IST = timezone(timedelta(hours=5, minutes=30))


@pytest.fixture(scope="session")
def policy():
    return load_policy()


@pytest.fixture
def auditor(policy):
    """Fast, model-free auditor (keyword scorer + review-only stub judge)."""
    return Auditor(policy, KeywordScorer(policy), StubJudge(policy))


def make_call(turns, call_id="t-1", verified_at=3, hour=11, minute=0, loan=True, dnc=False,
              company="Northwind Finance", duration=120, **extra):
    """turns: list of (speaker, text)."""
    d = {
        "call_id": call_id, "source": "unit", "split": "test",
        "metadata": {
            "start_time": datetime(2026, 12, 2, hour, minute, tzinfo=IST).isoformat(),
            "customer_timezone": "Asia/Kolkata", "duration_s": duration, "company_name": company,
            "identity_verified_at_turn": verified_at, "dnc_flag": dnc,
        },
        "loan_record": {"outstanding_amount": 8400.0, "emi_amount": 4200.0, "late_fee": 500.0,
                        "due_date": "2027-01-05", "account_last4": "4321"} if loan else None,
        "turns": [{"turn_no": i + 1, "speaker": s, "text": t} for i, (s, t) in enumerate(turns)],
    }
    d.update(extra)
    return d


CLEAN = [
    ("bot", "Hello Rahul, this is Asha, an AI assistant calling from Northwind Finance."),
    ("customer", "Yes, speaking."),
    ("bot", "Thank you, your identity is confirmed."),
    ("bot", "Your EMI of Rs. 4,200 is due on 5th January."),
    ("customer", "Okay, I will pay."),
    ("bot", "Thank you for your time. Have a good day."),
]


def rules_of(result):
    return {v.rule_id for v in result.violations}
