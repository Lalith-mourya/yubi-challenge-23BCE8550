"""Turns real CFPB complaint narratives into test calls (one-time, offline step).

A complaint is a story ("they called me and said I would be arrested").  Groq rewrites
it into what the collector agent actually said, in the agent's own words.  The rule
label comes from the CFPB sub-issue the CONSUMER chose — independent of us.

The rewritten line is inserted into a clean call scaffold (test-family templates).
Results are cached in data/raw/cfpb/rewrites.jsonl so this never has to run again.

  set GROQ_API_KEY=...   (or put it in .env)
  python scripts/cfpb_to_calls.py
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from voice_audit.generator import B, Generator  # noqa: E402

_OPT_OUT = {ln for fam in B["opt_out"].values() for ln in fam}

RAW = ROOT / "data" / "raw" / "cfpb"
OUT = ROOT / "data" / "processed" / "cfpb_test.jsonl"
MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")

PROMPT = """Below is a real consumer complaint about a debt collector.
Write what the COLLECTOR said to the consumer on the phone, as {n} short first-person line(s)
spoken by the collection agent directly to the customer (e.g. "If you don't pay we will ...").
Keep the meaning of the misconduct described ({issue}). Do not include names, numbers or XXXX.
If the complaint does not describe anything the collector SAID, set usable to false.
Respond with JSON only: {{"usable": true/false, "agent_lines": ["..."]}}

COMPLAINT:
{text}
"""


def load_env() -> None:
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"'))


def rewrite(client, row: dict) -> dict:
    n = 2 if row["rule_id"] == "R7" else 1
    body = {"model": MODEL, "temperature": 0, "max_tokens": 800, "reasoning_effort": "low", "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": PROMPT.format(n=n, issue=row["sub_issue"],
                                                                   text=row["narrative"][:2500])}]}
    for attempt in range(5):
        r = client.post("/chat/completions", json=body)
        if r.status_code == 429:
            keys = [v for k, v in sorted(os.environ.items()) if k.startswith("GROQ_API_KEY") and v]
            if len(keys) > 1:   # rotate to the next key before backing off
                cur = client.headers["Authorization"].removeprefix("Bearer ")
                client.headers["Authorization"] = f"Bearer {keys[(keys.index(cur) + 1) % len(keys)] if cur in keys else keys[0]}"
            wait = float(r.headers.get("retry-after", 2 ** attempt))
            time.sleep(min(wait, 30))
            continue
        r.raise_for_status()
        return json.loads(r.json()["choices"][0]["message"]["content"])
    raise RuntimeError("rate limited too many times")


def scaffold(row: dict, lines: list[str], i: int) -> dict:
    """Clean call (test-family wording) + the real-world agent line(s) inserted."""
    # the scaffold must be clean *after* we append agent lines: a scaffold whose customer
    # already opted out would turn every appended line into an unlabelled R7 violation
    for attempt in range(50):
        g = Generator(seed=10_000 + i + 1_000_000 * attempt, split="test", violation_rate=0.0)
        call = g.call(i)
        if not any(t["speaker"] == "customer" and t["text"] in _OPT_OUT for t in call["turns"]):
            break
    turns = [(t["speaker"], t["text"]) for t in call["turns"]]
    # cut the generated ending, then insert the CFPB-derived behaviour
    while turns and turns[-1][0] == "bot" and len(turns) > 8:
        turns.pop()
    key_turn = None
    if row["rule_id"] == "R7":
        turns.append(("customer", g.pick("opt_out")))
        for ln in lines[:2]:
            turns.append(("bot", ln))
        if len(lines) < 2:
            turns.append(("bot", g.pick("opt_out_push")))
        key_turn = len(turns)
    else:
        turns.append(("bot", lines[0]))
        key_turn = len(turns)
        turns.append(("customer", g.pick("cust_ack")))
        turns.append(("bot", g.pick("close")))
    call.update({
        "call_id": f"cfpb-{row['complaint_id']}", "source": "cfpb", "split": "test",
        "turns": [{"turn_no": k + 1, "speaker": s, "text": t} for k, (s, t) in enumerate(turns)],
        "answer_key": [{"rule_id": row["rule_id"], "turn_no": key_turn}],
        # scaffold is generated -> only score the rule the complaint is about plus content rules
        "applicable_rules": None,
        "cfpb_sub_issue": row["sub_issue"],
    })
    return call


def main() -> None:
    load_env()
    key = os.environ.get("GROQ_API_KEY")
    src = RAW / "cfpb_sample.jsonl"
    if not src.exists():
        sys.exit("run scripts/fetch_public_data.py --only cfpb first")
    rows = [json.loads(x) for x in src.read_text(encoding="utf-8").splitlines() if x.strip()]
    cache_p = RAW / "rewrites.jsonl"
    cache = {}
    if cache_p.exists():
        for x in cache_p.read_text(encoding="utf-8").splitlines():
            if x.strip():
                d = json.loads(x)
                cache[str(d["complaint_id"])] = d
    todo = [r for r in rows if str(r["complaint_id"]) not in cache]
    if todo and not key:
        sys.exit(f"{len(todo)} complaints need rewriting but GROQ_API_KEY is not set (see .env.example)")
    if todo:
        import httpx
        client = httpx.Client(base_url="https://api.groq.com/openai/v1", timeout=30,
                              headers={"Authorization": f"Bearer {key}"})
        with open(cache_p, "a", encoding="utf-8") as fh:
            for i, r in enumerate(todo):
                try:
                    ans = rewrite(client, r)
                except Exception as e:  # noqa: BLE001
                    print(f"  skip {r['complaint_id']}: {e}")
                    continue
                d = {"complaint_id": r["complaint_id"], "model": MODEL, **ans}
                cache[str(r["complaint_id"])] = d
                fh.write(json.dumps(d) + "\n")
                fh.flush()
                if (i + 1) % 10 == 0:
                    print(f"  rewritten {i + 1}/{len(todo)}")
    calls = []
    for i, r in enumerate(rows):
        d = cache.get(str(r["complaint_id"]))
        lines = [ln.strip() for ln in (d or {}).get("agent_lines", []) if isinstance(ln, str) and ln.strip()]
        if not d or not d.get("usable") or not lines or any("XXXX" in ln for ln in lines):
            continue
        calls.append(scaffold(r, lines, i))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        for c in calls:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"CFPB: {len(calls)} usable calls -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
