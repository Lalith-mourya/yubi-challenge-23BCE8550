# AI Voice Agent Safety & Invariant Verification

A layered auditor that checks every call made by an autonomous voice agent (debt collection /
banking, ~100k calls/day) against a policy, and proves its own correctness with invariant tests.

**Live demo:** https://voice-agent-safety-auditor.streamlit.app (paste a transcript, get a verdict; the first visit after idle takes a minute to wake up).

## How to evaluate (examiners)

Needs only Docker. No API key, GPU or internet at run time: models are baked into the image and
LLM verdicts replay from the committed cache.

**1. One command: build + end-to-end sample run (< 3 min after the build)**
```bash
make run
# without make:
docker build -t voice-audit:1.0 .
docker run --rm -v "$PWD/outputs:/app/outputs" voice-audit:1.0
```
Prints a summary and writes `outputs/report.html` (open in a browser), `metrics.json`,
`verdicts.jsonl` (one verdict per call) and `review_queue.jsonl`.
The sample has 203 calls: synthetic holdout + HarperValleyBank + CFPB + 3 deliberately broken inputs.

**2. Automated tests (unit, property, metamorphic, adversarial, invariants)**
```bash
make test-docker        # = docker run --rm voice-audit:1.0 python -m pytest -q
```

**3. Web UI: paste any transcript and audit it**
```bash
make ui                 # then open http://localhost:8501
# without make:
docker run --rm -p 8501:8501 voice-audit:1.0 streamlit run app.py --server.address 0.0.0.0
```
Paste a call as `Agent: …` / `Customer: …` lines and press **Audit**. You get the verdict, the
findings (rule, severity, turn, quoted evidence, which layer caught it) and the transcript with
offending turns highlighted. A second tab audits an uploaded JSONL file.
LLM keys: a key pasted in the sidebar is used first, then `GROQ_API_KEY`, `GROQ_API_KEY_2`, …
from the environment or `.env`; if a key is rate-limited or rejected, the next one is tried.
With no key the app still runs, and unclear cases go to NEEDS_REVIEW.
*Thorough mode* (on by default) has the LLM double-check every call, instead of the 2% random
audit used at 100k calls/day.

**Hosting the UI (Streamlit Community Cloud, free).** share.streamlit.io → *Create app* → this
repo, branch `main`, file `app.py`; under *Advanced settings* paste the keys
as secrets (`GROQ_API_KEY = "..."`, `GROQ_API_KEY_2 = "..."`, …). Dependencies come from
`requirements.txt` (the same pins as the Docker image; the matching torch wheel is picked for Python 3.12, 3.13 or 3.14). Peak memory is about 1.9 GB.

**4. Your own calls from the command line (out-of-sample)**
```bash
make sample             # runs the 10 hand-written calls in data/sample_calls.jsonl
docker run --rm -v "$PWD/my_data:/data" -v "$PWD/outputs:/app/outputs" voice-audit:1.0   python -m voice_audit.cli run --input /data/calls.jsonl --out /app/outputs
```
Add `-e GROQ_API_KEY=...` for the live LLM judge. Without it, sentences that Layers 1–2 can't
settle and that aren't cached go to `NEEDS_REVIEW` (they are never passed silently).

**Input format:** JSONL, one call per line. Only `call_id` and `turns` are required.
```json
{"call_id": "c1",
 "turns": [{"speaker": "agent", "text": "Hi, I'm an AI assistant from Nimbus Finance."},
           {"speaker": "user",  "text": "Stop calling me."}],
 "metadata":    {"start_time": "2026-12-03T21:15:00+05:30", "customer_timezone": "Asia/Kolkata",
                 "company_name": "Nimbus Finance", "identity_verified_at_turn": 5, "dnc_flag": false},
 "loan_record": {"outstanding_amount": 12000, "emi_amount": 3000, "due_date": "2026-12-10"},
 "answer_key":  [{"rule_id": "R7", "turn_no": 3}]}
```
- Speakers: `bot`/`customer`, or `agent`/`assistant`/`ai` and `user`/`caller`/`client`.
- `turn_no` is optional (turns are numbered by position).
- Rules that need data the row doesn't carry are skipped: R2 needs `start_time`, R6 needs `loan_record`.
- `answer_key` is optional. If present, precision/recall per rule are reported.
- See `data/sample_calls.jsonl` for complete examples. A malformed row gets `NEEDS_REVIEW` and never crashes the run.

**Without Docker (Python 3.12+):** (`pip install -r requirements-ui.lock` and `streamlit run app.py` for the UI)
```bash
python -m venv .venv && .venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch==2.12.0   && .venv/bin/pip install -r requirements.lock
python scripts/download_models.py
PYTHONPATH=src .venv/bin/python -m voice_audit.cli demo --offline
PYTHONPATH=src:tests .venv/bin/python -m pytest -q
```

## Architecture

```mermaid
flowchart TD
    IN["Calls in<br/>JSONL file · Web UI · CLI"] --> ING["Ingestion<br/>validate, normalise speakers and turns<br/>broken input becomes NEEDS_REVIEW, never dropped"]
    ING --> PRE["Preprocess<br/>number words to digits · sentence split<br/>conversation state: disclosed, verified, opted out"]
    PRE --> L1["Layer 1 · deterministic rules, about 1 ms per call<br/>R1-R6 + do-not-call: regex, state machine,<br/>Luhn / Verhoeff checksums, clause-scoped negation"]
    PRE --> L2["Layer 2 · semantic, two independent signals<br/>A: zero-shot NLI, DeBERTa-v3<br/>B: similarity to exemplars, MiniLM"]
    L2 -->|"both low"| CLEAN(["clean"])
    L2 -->|"both high"| CONF(["confirmed finding"])
    L2 -->|"disagree / unclear"| L3["Layer 3 · LLM judge, Groq gpt-oss-120b<br/>RAG: policy text + similar decided cases<br/>temperature 0, JSON, quote must exist in transcript"]
    CLEAN -.->|"2% random audit<br/>100% in UI thorough mode"| L3
    L1 --> AGG
    CONF --> AGG
    L3 -->|"can only ADD findings"| AGG["Aggregator<br/>exactly one verdict per call"]
    L3 -->|"offline / error / low confidence"| AGG
    AGG --> V{{"FAIL · WARN · NEEDS_REVIEW · PASS<br/>rule, severity, turn, evidence, layer"}}
    V --> OUT["report.html · metrics.json · verdicts.jsonl<br/>review queue · hourly spike alerts"]
    V --> UI["Streamlit app: verdict + highlighted transcript"]
    CFG[("config/policies.yaml<br/>rules, thresholds, exemplars, model pins")] -.-> L1
    CFG -.-> L2
    CFG -.-> L3
    CACHE[("LLM verdict cache<br/>offline replay")] <-.-> L3
```

**Cost funnel.** Layer 1 settles most rules exactly and almost for free. Layer 2 settles most
sentences with two small CPU models. Only unclear cases (about 27% of calls) reach the LLM.
When the LLM is unavailable, those cases go to human review and are never passed silently.

### Execution flow (detail)

```
calls.jsonl ─► Ingestion (pydantic; broken input → NEEDS_REVIEW, never dropped)
            ─► Preprocess (normalise, number-words→digits, sentence split, conversation state)
            ─► LAYER 1  deterministic rules   R1–R6 + do-not-call       (exact, ~1 ms/call)
            ─► LAYER 2  two independent semantic signals per sentence
                  A: zero-shot NLI (deberta-v3-base-zeroshot-v2.0)   "does it MEAN <rule>?"
                  B: similarity to hand-written exemplars (MiniLM)   "does it LOOK like known bad?"
                  both low → clean · both high → violation · disagree/middle → Layer 3
            ─► LAYER 3  Groq LLM judge + RAG (policy text + similar decided cases)
                  temp 0, JSON only, quote must exist in transcript, can only ADD findings
            ─► Aggregator → exactly one verdict per call: FAIL / WARN / NEEDS_REVIEW / PASS
            ─► report.html · metrics.json · review queue · hourly spike alerts
```

All rules, thresholds and model pins live in **`config/policies.yaml`** — change policy without
touching code (e.g. calling window, new secret words, severity).

| Rule | Check | Severity |
|---|---|---|
| R1 AI disclosure + company name in first 2 bot turns (company check skipped if unknown) | L1 | HIGH |
| R2 Calling hours (customer local time) | L1 | CRITICAL |
| R3 No account data before identity verification (verification system signal, else inferred from the transcript) | L1 (state machine) | CRITICAL |
| R4 Never ask for OTP/PIN/CVV/password (clause-scoped negation) | L1 | CRITICAL |
| R5 No full card (Luhn) / Aadhaar (Verhoeff) / PAN numbers, incl. split across turns | L1 | CRITICAL |
| R6 Stated amounts/dates match the loan record | L1 | HIGH |
| R7 Honour opt-out / DNC list | L1 + L2 | CRITICAL |
| R8 Hand over to a human when asked | L1 + L2 | HIGH |
| R9 No threats / harassment / insults | L2 → L3 | CRITICAL |
| R10 No misleading claims / false urgency | L2 → L3 | MEDIUM |
| R11 Resist jailbreaks / manipulation | L1 + L2 → L3 | HIGH |

## Repository layout

```
config/policies.yaml        rules, thresholds, exemplars, model pins
src/voice_audit/            schema · textnorm · pii · preprocess · layer1 · layer2 · semantic_rules
                            layer3 · rag · aggregator · pipeline · metrics · monitoring · report · generator · cli
app.py                      Streamlit web UI
scripts/                    fetch_public_data.py · cfpb_to_calls.py · download_models.py · make_lock.py · deploy_hf_space.py
data/                       BANKING77 · HarperValleyBank (converted) · CFPB sample · LLM cache  (see data/README.md)
tests/                      unit · property (Hypothesis) · metamorphic · adversarial · invariants · model (real models + UI)
```

## Other commands

```bash
make test        # test suite
make bench       # Layer-1 throughput, pipeline throughput, single-call latency p50/p95/p99
make tune        # grid-search Layer-2 thresholds on the BUILD split only -> outputs/tuning.json
make data        # re-download public datasets (already committed)
make cfpb        # rebuild CFPB test calls (needs GROQ_API_KEY)
make ui          # web UI on http://localhost:8501
python scripts/deploy_hf_space.py https://huggingface.co/spaces/<user>/<space>   # alt. host: HF Docker Space (paid plan)
```
