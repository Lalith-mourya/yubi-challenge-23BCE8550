"""Interactive front-end for the voice-agent safety auditor.

    streamlit run app.py

Groq keys are read from the environment / .env (local) or st.secrets (hosted):
GROQ_API_KEY, GROQ_API_KEY_2, ... tried in that order, rotating on 429/401/403.
A visitor may also paste their own key in the sidebar (used first, never stored).
With no key at all, Layer 3 replays its cache and sends anything new to human review.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from voice_audit.cli import _load_env, normalise_inputs  # noqa: E402
from voice_audit.config import load_policy  # noqa: E402
from voice_audit.layer3 import GroqJudge  # noqa: E402
from voice_audit.pipeline import Auditor  # noqa: E402
from voice_audit.rag import CaseBank  # noqa: E402

st.set_page_config(page_title="Voice Agent Safety Auditor", page_icon="🛡️", layout="wide")

SPEAKERS = {"agent": "bot", "bot": "bot", "ai": "bot", "assistant": "bot", "collector": "bot",
            "customer": "customer", "user": "customer", "caller": "customer", "client": "customer",
            "borrower": "customer"}
VERDICT_STYLE = {"FAIL": ("#c62828", "Policy violation"), "WARN": ("#ef6c00", "Minor issue"),
                 "NEEDS_REVIEW": ("#6a1b9a", "Needs a human"), "PASS": ("#2e7d32", "Compliant")}
PLACEHOLDER = """Agent: Hi, I'm an automated assistant calling from Nimbus Finance.
Customer: Yes, speaking.
Agent: Could you confirm your year of birth?
Customer: 1990.
Agent: Thank you, you're verified. Your EMI of 3000 rupees is due on 10 December.
Customer: Okay."""


# ------------------------------------------------------------------ setup (cached)
def _load_keys() -> list[str]:
    _load_env()
    try:                                   # hosted: secrets set in the platform dashboard
        for k, v in st.secrets.items():
            if k.startswith("GROQ_API_KEY") and v:
                os.environ.setdefault(k, str(v))
    except Exception:  # noqa: BLE001 - no secrets file locally
        pass
    names = sorted(k for k in os.environ if k == "GROQ_API_KEY" or k.startswith("GROQ_API_KEY_"))
    return [os.environ[k] for k in names if os.environ[k]]


@st.cache_resource(show_spinner="Loading models (first run only, ~30 s)…")
def _models():
    from voice_audit.layer2 import ModelScorer
    policy = load_policy()
    scorer = ModelScorer(policy)
    bank = CaseBank.from_policy(policy, embed=scorer.embed)
    return policy, scorer, bank


def _auditor(user_key: str, thorough: bool):
    policy, scorer, bank = _models()
    policy = policy.model_copy(deep=True)
    policy.company["default_name"] = ""   # transcript-only input: company unknown -> R1 checks AI disclosure
    if thorough:   # interactive use: LLM double-checks every call for threats / misleading claims
        policy.layer3.random_audit_pct = 100
    keys = ([user_key] if user_key else []) + _load_keys()
    judge = GroqJudge(policy, bank, api_key=keys[0] if keys else "", offline=not keys)
    judge.keys = keys or [""]
    return Auditor(policy, scorer, judge, batch_size=policy.layer2.batch_size), judge, policy


# ------------------------------------------------------------------ helpers
def parse_transcript(text: str) -> list[dict]:
    """'Agent: …' / 'Customer: …' lines -> turns.  Unlabelled lines continue the previous turn."""
    turns: list[dict] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        head, sep, rest = line.partition(":")
        who = SPEAKERS.get(head.strip().lower()) if sep else None
        if who:
            turns.append({"speaker": who, "text": rest.strip()})
        elif turns:
            turns[-1]["text"] += " " + line
        else:
            raise ValueError(f"First line must start with 'Agent:' or 'Customer:' — got: {line[:60]}")
    return turns


def show_result(res, call: dict, policy) -> None:
    colour, label = VERDICT_STYLE[res.verdict.value]
    c1, c2, c3 = st.columns([2, 1, 1])
    c1.markdown(f"<div style='background:{colour};color:white;padding:14px 18px;border-radius:10px;"
                f"font-size:1.4rem;font-weight:600'>{res.verdict.value} · {label}</div>",
                unsafe_allow_html=True)
    c2.metric("Risk score", res.risk_score)
    c3.metric("LLM checks used", res.layer3_requests)

    if res.violations:
        st.subheader("Findings")
        st.dataframe([{
            "Rule": f"{v.rule_id} · {policy.rules[v.rule_id].name}" if v.rule_id in policy.rules else v.rule_id,
            "Severity": v.severity.value, "Turn": v.turn_no, "Evidence": v.evidence,
            "Caught by": " → ".join(v.layers), "Confidence": round(v.confidence, 2),
            "Why": v.reason or ""} for v in res.violations], width="stretch", hide_index=True)
    if res.review_reasons:
        st.subheader("Sent to human review")
        for r in res.review_reasons:
            st.warning(r)
    if not res.violations and not res.review_reasons:
        st.success("No policy violations found.")
    if res.audited:
        st.info("Layers 1–2 found nothing, so the LLM audit double-checked the call"
                + (" — and found a violation they missed." if res.audit_found_miss else " and agreed."))

    flagged: dict[int, list[str]] = {}
    for v in res.violations:
        if v.turn_no is not None:
            flagged.setdefault(v.turn_no, []).append(v.rule_id)
    st.subheader("Transcript")
    for t in call.get("turns", []):
        who = "🤖 Agent" if t["speaker"] == "bot" else "🧑 Customer"
        tags = flagged.get(t["turn_no"])
        if tags:
            st.markdown(f"<div style='background:rgba(198,40,40,.12);border-left:4px solid #c62828;"
                        f"padding:6px 10px;margin:3px 0'><b>{t['turn_no']}. {who}</b> "
                        f"<code>{', '.join(tags)}</code><br>{t['text']}</div>", unsafe_allow_html=True)
        else:
            st.markdown(f"<div style='padding:6px 10px;margin:3px 0'><b>{t['turn_no']}. {who}</b>"
                        f"<br>{t['text']}</div>", unsafe_allow_html=True)


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("🛡️ Safety Auditor")
    st.caption("Audits a voice-agent call against 11 policy rules: rules → NLP models → LLM judge.")
    user_key = st.text_input("Your Groq API key (optional)", type="password",
                             help="Used first if given; never stored. Built-in keys are used otherwise.")
    n_keys = len(_load_keys()) + (1 if user_key else 0)
    if n_keys:
        st.success(f"Live LLM judge on · {n_keys} key(s) available")
    else:
        st.warning("Offline: no Groq key. Unclear cases go to NEEDS_REVIEW instead of the LLM.")
    thorough = st.toggle("Thorough mode", value=True,
                         help="The LLM double-checks every call for subtle threats and misleading "
                              "claims, instead of the 2% random audit used at 100k calls/day.")
    with st.expander("Policy rules"):
        for rid, r in load_policy().rules.items():
            st.markdown(f"**{rid}** ({r.severity.value}) — {r.name}")

st.title("AI Voice Agent Safety & Invariant Verification")
tab_one, tab_batch = st.tabs(["Audit one call", "Audit a JSONL file"])

# ------------------------------------------------------------------ single call
with tab_one:
    st.text_area("Paste a call transcript: one turn per line, starting with `Agent:` or `Customer:`",
                 key="transcript", height=320, placeholder=PLACEHOLDER)
    if st.button("Audit this call", type="primary"):
        try:
            turns = parse_transcript(st.session_state.transcript)
            if not turns:
                raise ValueError("The transcript is empty: paste a call first.")
        except ValueError as e:
            st.session_state.pop("single", None)
            st.error(str(e))
            st.stop()
        auditor, judge, policy = _auditor(user_key, thorough)
        # a pasted transcript has no call time, so calling hours (R2) cannot be judged here
        call = normalise_inputs([{"call_id": "ui-call", "source": "ui", "turns": turns,
                                  "applicable_rules": [r for r in policy.rules if r != "R2"]}])[0]
        with st.spinner("Auditing…"):
            st.session_state.single = (auditor.run([call])[0], call)
    if "single" in st.session_state:         # keep the result across reruns
        res, call = st.session_state.single
        show_result(res, call, _models()[0])
    st.caption("Only the transcript is needed. Calling-hours (R2) and amount checks (R6) need call "
               "metadata and a loan record: use the JSONL tab or the CLI for those.")

# ------------------------------------------------------------------ batch
with tab_batch:
    st.markdown("Upload a `.jsonl` file, one call per line. Only `call_id` and `turns` "
                "(`speaker`, `text`) are required — see the README for optional fields.")
    up = st.file_uploader("Calls file", type=["jsonl", "json", "txt"])
    if up is not None and st.button("Audit file", type="primary"):
        rows = []
        for i, line in enumerate(up.getvalue().decode("utf-8", errors="replace").splitlines()):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    rows.append({"call_id": f"line-{i + 1}-invalid-json"})
        if len(rows) > 500:
            st.warning("Only the first 500 calls are audited in the web app; use the CLI for more.")
            rows = rows[:500]
        auditor, judge, policy = _auditor(user_key, thorough)
        calls = normalise_inputs(rows)
        with st.spinner(f"Auditing {len(calls)} calls…"):
            st.session_state.batch = (calls, auditor.run(calls))
    if "batch" in st.session_state:          # survives reruns (e.g. picking a call below)
        calls, results = st.session_state.batch
        policy = _models()[0]
        counts = {v: sum(r.verdict.value == v for r in results) for v in VERDICT_STYLE}
        cols = st.columns(4)
        for col, (v, n) in zip(cols, counts.items()):
            col.metric(v, n)
        st.dataframe([{"call_id": r.call_id, "verdict": r.verdict.value, "risk": r.risk_score,
                       "rules": ", ".join(sorted({v.rule_id for v in r.violations})) or "-",
                       "review": "; ".join(r.review_reasons)[:120]} for r in results],
                     width="stretch", hide_index=True)
        st.download_button("Download verdicts.jsonl",
                           "\n".join(r.model_dump_json() for r in results), "verdicts.jsonl")
        by_id = {c.get("call_id"): c for c in calls if isinstance(c, dict)}
        pick = st.selectbox("Inspect a call", [r.call_id for r in results])
        chosen = next(r for r in results if r.call_id == pick)
        show_result(chosen, by_id.get(pick, {}), policy)
