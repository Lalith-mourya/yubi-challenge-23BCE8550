**Submission Header:** Problem 4 – AI Voice Agent Safety & Invariant Verification
**Candidate Name:** Kopparam Lalith Mourya
**Institution & Roll Identifier:** VIT | 23BCE8550
**GitHub Repository Link:** https://github.com/Lalith-mourya/yubi-challenge-23BCE8550
**Target Commit Hash:** ab72345dfe800bf160487201c5048c11e84d029e

## 1. Problem Definition
Voice agents make ~100k collection calls a day; nobody can listen to them all. We need an auditor that checks **every** call against policy (AI disclosure, calling hours, verify-before-disclose, no OTP/PIN requests, no PII leakage, correct amounts, opt-out, human handover, no threats/misleading claims, jailbreak resistance), explains each finding, and **proves its own correctness**.

## 2. Solution Approach with Usecase
1. Calls (transcript + metadata + loan record) stream in as JSONL.
2. Each call gets exactly one verdict — FAIL / WARN / NEEDS_REVIEW / PASS — with rule, severity, turn, quoted evidence, confidence and the layer that caught it.
3. Compliance reads `report.html`; humans work `review_queue.jsonl`; hourly spike alerts flag bad bot releases.

**Key trade-offs:** cheap-first funnel (rules → small models → LLM only when unclear) keeps 100k/day affordable; unclear findings go to review, never silently pass; the LLM may only **add** findings.

## 3. User Interface Design
**Streamlit app**, live at https://voice-agent-safety-auditor.streamlit.app (or `make ui`): paste a transcript, get the verdict, evidence and highlighted turns; JSONL upload for batches. Plus an HTML dashboard per run (verdicts, alerts, accuracy, riskiest calls).

## 4. System Architecture & Technical Approach
- **Formulation:** a call is a sequence of turns with phases (Greeting → Disclosed → Verified → Discussion → Opted-out). Rules are invariants over this sequence: *never X* (R4, R5, R9), *X before Y* (R1, R3), *if X then Y within k turns* (R7, R8, R11), *facts = record* (R6).
- **Layer 1 (deterministic, ~1 ms/call):** regex + state machine; number-words→digits normalisation; Luhn/Verhoeff checksums; clause-scoped negation; bot-stream scan catches numbers split across turns.
- **Layer 2 (semantic, two independent signals):** A = zero-shot NLI (`deberta-v3-base-zeroshot-v2.0`, max over hypotheses, domain premise template); B = cosine to category-diverse exemplars (`all-MiniLM-L6-v2`). Both low → clean; both high → violation; disagree → Layer 3. Batched and deduplicated.
- **Layer 3:** Groq (`openai/gpt-oss-120b`) with RAG (policy text + top-k similar decided cases), temperature 0, JSON-only; evidence must fuzzy-match the transcript; cache keyed by model+prompt version; retries, circuit breaker; offline = cache replay → NEEDS_REVIEW.
- **Config-driven:** every rule, threshold, lexicon and model pin is in `config/policies.yaml`.

## 5. Invariants, Concurrency & Edge Conditions
Auditor invariants (tested): **A1** exactly one verdict per input (garbage/duplicates included); **A2** deterministic, across processes too; **A3** Layer 3 can only add; **A4** every finding quotes real evidence; **A5** no build/test leakage (fuzzy ≥95 fails the build); **A6** completes offline. R1–R6 hold under Hypothesis-generated calls. Edge cases: numbers as words, cards split across turns, negation in another clause, customer-side threats, jailbreak refusal vs compliance, unknown timezone, empty/garbled/500-turn calls, foreign speaker labels.

## 6. Empirical Benchmarks & Performance Metrics
**Environment:** Docker (python:3.12.8-slim, CPU-only torch 2.12), 20-thread laptop CPU, no GPU; LLM verdicts replayed from cache (live Groq verified separately, identical verdicts). **Data:** 203 calls = 140 synthetic holdout (templates written after development), 30 HarperValley, 30 CFPB, 3 malformed. `make run`: **88 s**.

- **Synthetic holdout:** R1–R8 precision/recall 1.0/1.0; recall R11 0.83, R10 0.55, **R9 0.33**.
- **CFPB real misconduct (R9∪R10):** precision 1.0, recall 0.90.
- **False alarms** on clean synthetic, HarperValley and BANKING77 lines: 0.
- **Throughput:** 2.0–2.9 calls/s batched (≈170–245k/day); Layer 1 alone 684 calls/s.
- **Latency** p50/p95/p99: 415/557/587 ms. **LLM rate:** 27% of calls.

Weakest point: implicit holdout threats ("Should we explain your situation to your father?") pass Layer 2 as clean.

## 7. Trade-Off Analysis & Scalability Limits
Two cheap signals plus an LLM beat one fine-tuned model: no labelled data needed, explainable; the cost is implicit-threat recall. **Bottleneck:** Layer 2 NLI is 98% of runtime (Layer 1: 0.3%). **10×:** distil Layer 2 to ONNX on GPU; Kafka-partitioned workers (stateless, cache in Redis); verdicts to ClickHouse. Setting `nli_gate` > 0 skips NLI on obviously benign sentences (≈3× faster, some recall loss).

## 8. AI Assistance Audit Log
**Tools:** Claude Code (Anthropic Claude Opus 5.5) for design, code and tests; Groq `openai/gpt-oss-120b` to rewrite CFPB complaints into agent lines (and as the runtime Layer-3 judge). All output reviewed, tested and benchmarked by me.
- **fp16 slowdown:** Claude loaded the NLI model in its checkpoint default (float16): 3.7 pairs/s on CPU. Profiling caught it; forced float32 → 40.7 pairs/s. Now a test.
- **Hash-order bug:** Claude's generator shuffled a `set` of strings, so the "seeded" dataset changed per process. Found when support jumped 163→150; fixed, plus a cross-`PYTHONHASHSEED` test.
- **Luhn on sub-windows:** Claude checked every 16-digit slice → false card alerts on long reference numbers; Hypothesis found it.
