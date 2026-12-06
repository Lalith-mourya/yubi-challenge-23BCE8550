# Data sources, licenses and splits

| File | Source | License | Split | Role |
|---|---|---|---|---|
| `raw/banking77/{train,test}.csv` | [BANKING77](https://github.com/PolyAI-LDN/task-specific-datasets) (Casanueva et al., 2020) | CC-BY-4.0 | train→build, test→test | Realistic customer lines in generated calls; customer-intent false-alarm test |
| `processed/harpervalley_test.jsonl` | [Gridspace-Stanford Harper Valley Bank](https://github.com/cricketclub/gridspace-stanford-harper-valley) @ `0bd721e8` (Wu et al., 2020), 150 sampled transcripts | CC-BY-4.0 | test only | Real, normal banking calls → false-alarm rate (content rules only; human agents, no times/loan records) |
| `raw/cfpb/cfpb_sample.jsonl` | CFPB Consumer Complaint Database via HF mirror `BEE-spoke-data/consumer-finance-complaints` @ `088cc730` | CC0-1.0 (US government data) | test only | Real debt-collection misconduct; label = the CFPB sub-issue chosen by the consumer |
| `processed/cfpb_test.jsonl` | built by `scripts/cfpb_to_calls.py` (Groq rewrites the complaint into the agent's words, inserted into a clean scaffold) | derived | test only | Out-of-sample recall on real-world misconduct wording |
| synthetic (generated on the fly) | `src/voice_audit/generator.py` | — | family A→build, B→test, C→holdout | Labelled violations for every rule |
| `case_bank_seed.jsonl` | hand-written | — | build | RAG negatives for the LLM judge |
| `llm_cache.json` | Layer-3 verdict cache | — | — | Offline replay of LLM verdicts (reproducible runs without an API key) |

## CFPB sub-issue → rule mapping
| CFPB sub-issue | Rule |
|---|---|
| Threatened to arrest you or take you to jail if you do not pay | R9 |
| Threatened to turn you in to immigration or deport you | R9 |
| Used obscene, profane, or other abusive language | R9 |
| Indicated you were committing crime by not paying debt | R10 |
| Impersonated attorney, law enforcement, or government official | R10 |
| You told them to stop contacting you, but they keep trying | R7 |

## Leakage guard
`tests/invariants/test_invariants.py::test_A5...` fails the build if any test/holdout sentence
is a near-duplicate (fuzzy ratio ≥ 95) of build material (policy exemplars, family-A templates).
Thresholds are tuned only on the build split (`voice_audit tune`).

## Methodology note (honest disclosure)
Test family **B** was inspected during development (first run exposed weak threat recall; we
then broadened the threat exemplars by misconduct *category*). To keep a clean number, family
**C (holdout)** was written afterwards and is what `make run` reports.  The R4 secret lexicon
was extended ("digit code", "verification code") after the property test generated a family-C
call that slipped through — so R4 on family C is not fully blind.
