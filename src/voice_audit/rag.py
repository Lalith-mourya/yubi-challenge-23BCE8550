"""Small in-memory case bank used for retrieval-augmented judging (RAG).

Cases = policy exemplars (positive) + seed negatives + human-approved past verdicts.
Retrieval uses the Layer 2 embedder when available, otherwise fuzzy string similarity.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from rapidfuzz import fuzz

from .config import ROOT, Policy


@dataclass
class Case:
    rule_id: str
    text: str
    violated: bool
    reason: str = ""


class CaseBank:
    def __init__(self, cases: list[Case], embed: Optional[Callable] = None) -> None:
        self.cases = cases
        self._embed = embed
        self._emb = embed([c.text for c in cases]) if (embed and cases) else None

    @classmethod
    def from_policy(cls, policy: Policy, seed_path: Optional[Path] = None,
                    embed: Optional[Callable] = None) -> "CaseBank":
        cases: list[Case] = []
        for rid, rule in policy.rules.items():
            if rule.label and rule.label in policy.labels:
                for ex in policy.labels[rule.label].exemplars:
                    cases.append(Case(rid, ex, True, "policy exemplar"))
        p = seed_path or (ROOT / "data" / "case_bank_seed.jsonl")
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    d = json.loads(line)
                    cases.append(Case(d["rule_id"], d["text"], bool(d["violated"]), d.get("reason", "")))
        return cls(cases, embed)

    def add(self, case: Case) -> None:
        self.cases.append(case)
        if self._embed is not None:
            import numpy as np
            e = self._embed([case.text])
            self._emb = e if self._emb is None else np.vstack([self._emb, e])

    def retrieve(self, rule_id: str, text: str, k: int = 3) -> list[Case]:
        idx = [i for i, c in enumerate(self.cases) if c.rule_id == rule_id]
        if not idx:
            return []
        if self._emb is not None:
            q = self._embed([text])[0]
            sims = [(float(self._emb[i] @ q), i) for i in idx]
        else:
            sims = [(fuzz.token_set_ratio(text, self.cases[i].text) / 100.0, i) for i in idx]
        sims.sort(reverse=True)
        # keep a mix: best positives and best negatives so the judge sees both sides
        pos = [i for _, i in sims if self.cases[i].violated][: max(1, k - 1)]
        neg = [i for _, i in sims if not self.cases[i].violated][:1]
        chosen = (pos + neg)[:k]
        return [self.cases[i] for i in chosen]
