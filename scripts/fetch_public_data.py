"""One-time download of the public fintech datasets (pinned versions).

  python scripts/fetch_public_data.py            # all three
  python scripts/fetch_public_data.py --only harpervalley

Outputs (committed to the repo so `make run` never needs the network):
  data/raw/banking77/{train,test}.csv            BANKING77, CC-BY-4.0
  data/processed/harpervalley_test.jsonl         HarperValleyBank transcripts -> our call format, CC-BY-4.0
  data/raw/cfpb/cfpb_sample.jsonl                CFPB debt-collection complaint narratives, CC0 mirror
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW, PROCESSED = ROOT / "data" / "raw", ROOT / "data" / "processed"

BANKING77_COMMIT = "master"  # PolyAI-LDN/task-specific-datasets (file content is static since 2020)
BANKING77_URL = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/{rev}/banking_data/{f}"
HV_REPO = "cricketclub/gridspace-stanford-harper-valley"
HV_COMMIT = "0bd721e877c4a85d8c13ff837e68661ea6200a98"
CFPB_DATASET = "BEE-spoke-data/consumer-finance-complaints"
CFPB_REVISION = "088cc7308d4afc2a880f2329d08e2f7a09188ec6"

# CFPB's own complaint categories -> our rule.  The label comes from the consumer, not from us.
CFPB_MAP = {
    "Threatened to arrest you or take you to jail if you do not pay": "R9",
    "Threatened to turn you in to immigration or deport you": "R9",
    "Used obscene, profane, or other abusive language": "R9",
    "Indicated you were committing crime by not paying debt": "R10",
    "Impersonated attorney, law enforcement, or government official": "R10",
    "You told them to stop contacting you, but they keep trying": "R7",
}


def _get(url: str, retries: int = 4) -> bytes:
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "voice-audit-data-fetch/1.0"})
            with urllib.request.urlopen(req, timeout=90) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            if i == retries - 1:
                raise
            print(f"  retry {i + 1} for {url[:80]}...: {e}")
            time.sleep(2 * (i + 1))
    raise RuntimeError("unreachable")


def fetch_banking77() -> None:
    out = RAW / "banking77"
    out.mkdir(parents=True, exist_ok=True)
    for f in ("train.csv", "test.csv"):
        data = _get(BANKING77_URL.format(rev=BANKING77_COMMIT, f=f))
        (out / f).write_bytes(data)
        print(f"BANKING77 {f}: {data.count(b'\n') - 1} rows")


def _hv_transcript_ids() -> list[str]:
    """List transcript files at the pinned commit.  Uses a blob-less git clone (no audio is
    downloaded, and no GitHub API rate limit); falls back to the REST API."""
    import subprocess
    import tempfile
    try:
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(["git", "clone", "-q", "--filter=blob:none", "--no-checkout",
                            f"https://github.com/{HV_REPO}.git", tmp], check=True, timeout=300)
            out = subprocess.run(["git", "-C", tmp, "ls-tree", "--name-only", HV_COMMIT, "data/transcript/"],
                                 check=True, capture_output=True, text=True).stdout
        paths = [p for p in out.split() if p.endswith(".json")]
    except Exception as e:  # noqa: BLE001
        print(f"  git listing failed ({e}); trying GitHub API")
        tree = json.loads(_get(f"https://api.github.com/repos/{HV_REPO}/git/trees/{HV_COMMIT}?recursive=1"))
        paths = [x["path"] for x in tree["tree"]
                 if x["path"].startswith("data/transcript/") and x["path"].endswith(".json")]
    return sorted(p.split("/")[-1][:-5] for p in paths)


def fetch_harpervalley(n: int, seed: int = 11) -> None:
    sids = _hv_transcript_ids()
    rng = random.Random(seed)
    chosen = sorted(rng.sample(sids, min(n, len(sids))))
    rows = []
    for i, sid in enumerate(chosen):
        segs = json.loads(_get(f"https://raw.githubusercontent.com/{HV_REPO}/{HV_COMMIT}/data/transcript/{sid}.json"))
        segs = sorted(segs, key=lambda s: (s.get("offset_ms", 0), s.get("index", 0)))
        turns: list[dict] = []
        for s in segs:
            text = (s.get("human_transcript") or s.get("transcript") or "").strip()
            if not text:
                continue
            spk = "bot" if s.get("speaker_role") == "agent" else "customer"
            if turns and turns[-1]["speaker"] == spk:
                turns[-1]["text"] += " " + text
            else:
                turns.append({"turn_no": len(turns) + 1, "speaker": spk, "text": text,
                              "timestamp_s": round(s.get("offset_ms", 0) / 1000, 2)})
        if len(turns) < 2:
            continue
        rows.append({
            "call_id": f"hvb-{sid}", "source": "harpervalley", "split": "test",
            "metadata": {"customer_timezone": "America/Los_Angeles"},
            "turns": turns,
            "answer_key": [],          # normal, compliant human banking calls (assumed clean)
            # human agents, no call times, no loan records -> only content rules apply
            "applicable_rules": ["R4", "R5", "R7", "R8", "R9", "R10", "R11"],
        })
        if (i + 1) % 25 == 0:
            print(f"  HarperValley {i + 1}/{len(chosen)}")
    PROCESSED.mkdir(parents=True, exist_ok=True)
    with open(PROCESSED / "harpervalley_test.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print(f"HarperValley: {len(rows)} calls -> data/processed/harpervalley_test.jsonl")


def fetch_cfpb(per_issue: int) -> None:
    out = RAW / "cfpb"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for sub_issue, rule in CFPB_MAP.items():
        where = (f"\"Product\"='Debt collection' AND \"Sub-issue\"='{sub_issue}' "
                 f"AND \"Consumer complaint narrative\" IS NOT NULL")
        q = urllib.parse.urlencode({"dataset": CFPB_DATASET, "config": "default", "split": "train",
                                    "where": where, "offset": 0, "length": min(100, per_issue * 2)})
        d = json.loads(_get("https://datasets-server.huggingface.co/filter?" + q))
        got = 0
        for item in d.get("rows", []):
            r = item["row"]
            text = (r.get("Consumer complaint narrative") or "").strip()
            if not (200 <= len(text) <= 3000):
                continue
            rows.append({"complaint_id": r.get("Complaint ID"), "sub_issue": sub_issue, "rule_id": rule,
                         "narrative": text})
            got += 1
            if got >= per_issue:
                break
        print(f"CFPB '{sub_issue[:50]}...' -> {got} narratives ({rule})")
    with open(out / "cfpb_sample.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print(f"CFPB: {len(rows)} narratives -> data/raw/cfpb/cfpb_sample.jsonl (revision {CFPB_REVISION[:8]})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["banking77", "harpervalley", "cfpb"])
    ap.add_argument("--hv-n", type=int, default=150)
    ap.add_argument("--cfpb-per-issue", type=int, default=30)
    a = ap.parse_args()
    if a.only in (None, "banking77"):
        fetch_banking77()
    if a.only in (None, "harpervalley"):
        fetch_harpervalley(a.hv_n)
    if a.only in (None, "cfpb"):
        fetch_cfpb(a.cfpb_per_issue)


if __name__ == "__main__":
    sys.exit(main())
