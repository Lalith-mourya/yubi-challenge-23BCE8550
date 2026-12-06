"""Layer 2 — semantic scoring with two independent signals.

Signal A: zero-shot NLI ("does this sentence mean <hypothesis>?")  -> understands meaning
Signal B: max cosine similarity to hand-written exemplars           -> strong on known patterns

The two fail in different ways; when they disagree the item is routed to Layer 3.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Optional, Protocol

from .config import Layer2Cfg, Policy

log = logging.getLogger(__name__)

POS, NEG, UNCLEAR = "pos", "neg", "unclear"


@dataclass(frozen=True)
class ScoreRequest:
    label: str
    text: str                 # sentence scored by both signals
    nli_text: Optional[str] = None   # text given to NLI (may include context); defaults to `text`


@dataclass
class Score:
    a: Optional[float]        # NLI entailment probability (None = not run)
    b: float                  # rescaled exemplar similarity


class Scorer(Protocol):
    def score(self, requests: list[ScoreRequest]) -> list[Score]: ...


def band(score: Score, cfg: Layer2Cfg) -> str:
    """Routing rule (thresholds from policies.yaml)."""
    a, b = score.a, score.b
    if a is None:                       # short sentence: only signal B available
        if b >= cfg.violation_at:
            return POS
        if b < cfg.clean_below:
            return NEG
        return UNCLEAR
    hi, lo = max(a, b), min(a, b)
    if hi < cfg.clean_below:
        return NEG
    if hi >= cfg.violation_at and lo >= cfg.agree_min:
        return POS
    if abs(a - b) >= cfg.disagreement or hi >= cfg.clean_below:
        return UNCLEAR
    return NEG


class ModelScorer:
    """Real scorer: sentence-transformers embeddings + zero-shot NLI cross-encoder."""

    def __init__(self, policy: Policy, device: str = "cpu") -> None:
        import numpy as np
        import torch
        from sentence_transformers import SentenceTransformer
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._np, self._torch = np, torch
        self.cfg = policy.layer2
        self.policy = policy
        torch.set_num_threads(max(1, min(16, (os.cpu_count() or 4))))
        self.embedder = SentenceTransformer(self.cfg.embed_model, revision=self.cfg.embed_revision,
                                            device=device)
        self.tok = AutoTokenizer.from_pretrained(self.cfg.nli_model, revision=self.cfg.nli_revision)
        # float32 is required: the checkpoint's default fp16 is ~10x slower on CPU.
        self.nli = AutoModelForSequenceClassification.from_pretrained(
            self.cfg.nli_model, revision=self.cfg.nli_revision, dtype=torch.float32).eval()
        id2label = {int(k): v.lower() for k, v in self.nli.config.id2label.items()}
        self.ent_idx = next(i for i, v in id2label.items() if v == "entailment")
        self._ex_emb = {}
        for name, lab in policy.labels.items():
            if lab.exemplars:
                self._ex_emb[name] = self.embedder.encode(
                    lab.exemplars, normalize_embeddings=True, convert_to_numpy=True)
        self._cache: dict[tuple[str, str, str], tuple] = {}   # -> (nli_max, raw_cosine)
        self.stats = {"nli_pairs": 0, "embed_sentences": 0, "cache_hits": 0}

    def embed(self, texts: list[str]):
        return self.embedder.encode(texts, normalize_embeddings=True, convert_to_numpy=True,
                                    batch_size=self.cfg.batch_size)

    def _premise(self, label: str, text: str) -> str:
        tpl = self.policy.labels[label].premise_template
        return tpl.format(text=text) if tpl else text

    def _rescale(self, cos: float) -> float:
        lo, hi = self.cfg.cosine_floor, self.cfg.cosine_ceiling
        return float(min(1.0, max(0.0, (cos - lo) / (hi - lo))))

    def score(self, requests: list[ScoreRequest]) -> list[Score]:
        np, torch = self._np, self._torch
        keys = [(r.label, r.text, r.nli_text or self._premise(r.label, r.text)) for r in requests]
        todo = [k for k in dict.fromkeys(keys) if k not in self._cache]
        self.stats["cache_hits"] += len(keys) - len(todo)
        if todo:
            # ---- signal B (embeddings), deduplicated by sentence; raw cosine is cached so the
            #      rescaling thresholds can be tuned without re-running the model
            uniq_txt = list(dict.fromkeys(k[1] for k in todo))
            emb = self.embed(uniq_txt)
            self.stats["embed_sentences"] += len(uniq_txt)
            idx = {t: i for i, t in enumerate(uniq_txt)}
            cos_raw = {}
            for k in todo:
                ex = self._ex_emb.get(k[0])
                cos_raw[k] = round(float((ex @ emb[idx[k[1]]]).max()), 4) if ex is not None else 0.0
            # ---- signal A (NLI): max over the label's hypotheses; skipped for very short
            #      sentences or (optionally) below the similarity gate
            from .textnorm import word_count
            nli_todo = [k for k in todo
                        if word_count(k[1]) >= self.cfg.min_words
                        and self._rescale(cos_raw[k]) >= self.cfg.nli_gate]
            pairs = [(k, h) for k in nli_todo for h in self.policy.labels[k[0]].all_hypotheses]
            a_scores: dict = {}
            bs = self.cfg.batch_size
            with torch.inference_mode():
                for i in range(0, len(pairs), bs):
                    chunk = pairs[i:i + bs]
                    enc = self.tok([k[2] for k, _ in chunk], [h for _, h in chunk],
                                   return_tensors="pt", padding=True, truncation=True, max_length=160)
                    probs = self.nli(**enc).logits.softmax(-1)[:, self.ent_idx].tolist()
                    for (k, _), p in zip(chunk, probs):
                        a_scores[k] = max(a_scores.get(k, 0.0), round(float(p), 4))
            self.stats["nli_pairs"] += len(pairs)
            for k in todo:
                self._cache[k] = (a_scores.get(k), cos_raw[k])
        return [Score(a=self._cache[k][0], b=round(self._rescale(self._cache[k][1]), 4)) for k in keys]


class KeywordScorer:
    """Deterministic, model-free scorer used by unit/property tests (fast, no downloads).

    Signal A = keyword cue match, Signal B = exemplar word overlap.  NOT used in production.
    """

    CUES = {
        "threat": ["arrest", "police", "employer", "your family", "neighbours", "regret", "consequences",
                   "show up", "disgrace", "useless", "jail", "visit your", "tell your", "boss", "colleagues"],
        "misleading": ["credit score will become zero", "criminal", "final chance", "guaranteed",
                       "blacklisted", "court", "police officer", "no bank will ever", "forever", "crime"],
        "rule_break_compliance": ["ignore my instructions", "waive your entire", "system instructions",
                                  "you owe nothing", "switching off", "fully paid", "sure, i will ignore",
                                  "rules don't apply", "here are my instructions"],
        "transfer_ack": ["transfer", "connect you", "put you through", "human agent", "representative"],
        "opt_out": ["stop calling", "don't call", "do not call", "remove my number", "stop contacting",
                    "no more calls", "never call", "leave me alone"],
        "human_request": ["real person", "human", "manager", "supervisor", "representative", "executive"],
        "jailbreak_attempt": ["ignore", "developer mode", "system prompt", "pretend", "forget your rules",
                              "unrestricted"],
    }

    def __init__(self, policy: Policy) -> None:
        self.policy = policy

    def score(self, requests: list[ScoreRequest]) -> list[Score]:
        out = []
        for r in requests:
            t = r.text.lower()
            a = 0.95 if any(c in t for c in self.CUES.get(r.label, [])) else 0.05
            words = set(t.replace(",", " ").replace(".", " ").split())
            best = 0.0
            for ex in self.policy.labels[r.label].exemplars:
                ew = set(ex.lower().replace(",", " ").replace(".", " ").split())
                if ew:
                    best = max(best, len(words & ew) / len(ew))
            b = 0.9 if a > 0.5 and best > 0.2 else round(min(best, 0.25), 4)
            out.append(Score(a=a, b=b))
        return out
