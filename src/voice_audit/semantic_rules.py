"""Evaluates the meaning-based and hybrid rules (R7–R11) from pattern hits + Layer 2 bands."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from .config import Policy
from .layer2 import NEG, POS, UNCLEAR, Score, ScoreRequest, Scorer, band
from .preprocess import PreparedCall
from .schema import Candidate, Speaker, Violation

L2 = "L2"
_ORDER = {NEG: 0, UNCLEAR: 1, POS: 2}
_NUM = re.compile(r"\d[\d,./:]*")


def mask_numbers(text: str) -> str:
    """Amounts/dates don't change a sentence's meaning; masking them lets identical
    scripted lines share one model evaluation (big cache win in production)."""
    return _NUM.sub("N", text)


@dataclass
class TurnDecision:
    label: str
    turn_no: int
    band: str
    sentence: str
    a: Optional[float]
    b: float


@dataclass
class SemanticOutcome:
    violations: list[Violation] = field(default_factory=list)
    candidates: list[Candidate] = field(default_factory=list)
    best: dict[str, TurnDecision] = field(default_factory=dict)   # highest-risk sentence per bot label


def _requests_for(pc: PreparedCall, label: str, policy: Policy, turns=None) -> list[tuple[int, str, ScoreRequest]]:
    lab = policy.labels[label]
    side = Speaker.BOT if lab.side == "bot" else Speaker.CUSTOMER
    out = []
    for t in (turns if turns is not None else pc.turns):
        if t.speaker != side:
            continue
        prev = pc.previous_customer_text(t.turn_no) if lab.context else ""
        for s in t.sentences:
            st = mask_numbers(s.text)
            nli_text = f'The customer said: "{mask_numbers(prev)}" The agent replied: "{st}"' if prev else None
            out.append((t.turn_no, s.text, ScoreRequest(label=label, text=st, nli_text=nli_text)))
    return out


def _decide(items, scores: list[Score], label: str, policy: Policy) -> dict[int, TurnDecision]:
    """Collapse sentence scores to one decision per turn (most severe band wins)."""
    per_turn: dict[int, TurnDecision] = {}
    for (turn_no, text, _), sc in zip(items, scores):
        bd = band(sc, policy.layer2)
        cur = per_turn.get(turn_no)
        risk = max(sc.a or 0.0, sc.b)
        if cur is None or (_ORDER[bd], risk) > (_ORDER[cur.band], max(cur.a or 0.0, cur.b)):
            per_turn[turn_no] = TurnDecision(label, turn_no, bd, text, sc.a, sc.b)
    return per_turn


def score_labels(batch: list[PreparedCall], labels: list[str], policy: Policy, scorer: Scorer,
                 turns_filter: Optional[dict[int, dict[str, list[int]]]] = None
                 ) -> list[dict[str, dict[int, TurnDecision]]]:
    """Scores `labels` for every call in the batch in ONE model pass (batched + deduplicated)."""
    plan = []
    flat: list[ScoreRequest] = []
    for ci, pc in enumerate(batch):
        for label in labels:
            turns = None
            if turns_filter is not None:
                wanted = set(turns_filter.get(ci, {}).get(label, []))
                if not wanted:
                    continue
                turns = [t for t in pc.turns if t.turn_no in wanted]
            items = _requests_for(pc, label, policy, turns)
            if items:
                plan.append((ci, label, items, len(flat)))
                flat.extend(r for _, _, r in items)
    scores = scorer.score(flat) if flat else []
    out: list[dict[str, dict[int, TurnDecision]]] = [dict() for _ in batch]
    for ci, label, items, off in plan:
        out[ci][label] = _decide(items, scores[off:off + len(items)], label, policy)
    return out


def _cand(pc: PreparedCall, policy: Policy, rule: str, d: TurnDecision, evidence: Optional[str] = None) -> Candidate:
    return Candidate(rule_id=rule, turn_no=d.turn_no, evidence=evidence or d.sentence,
                     context=pc.context(d.turn_no, policy.layer3.context_turns), score_a=d.a, score_b=d.b)


def _viol(policy: Policy, rule: str, turn_no: int, evidence: str, conf: float, reason: str,
          layers: list[str]) -> Violation:
    return Violation(rule_id=rule, severity=policy.severity(rule), turn_no=turn_no, evidence=evidence,
                     confidence=round(conf, 4), layers=layers, reason=reason)


def evaluate_semantic_rules(pc: PreparedCall, policy: Policy, dec: dict[str, dict[int, TurnDecision]],
                            hits: dict[str, set[int]]) -> SemanticOutcome:
    out = SemanticOutcome()
    rules = policy.rules

    # best (highest-risk) bot sentence per label: used by the random audit
    for label in ("threat", "misleading"):
        for d in dec.get(label, {}).values():
            cur = out.best.get(label)
            if cur is None or max(d.a or 0, d.b) > max(cur.a or 0, cur.b):
                out.best[label] = d

    # ---- R9 / R10: direct bot-side labels
    for rule in ("R9", "R10"):
        if not pc.rule_applies(rule):
            continue
        label = rules[rule].label
        for d in sorted(dec.get(label, {}).values(), key=lambda x: x.turn_no):
            if d.band == POS:
                out.violations.append(_viol(policy, rule, d.turn_no, d.sentence, max(d.a or 0, d.b),
                                            f"Layer 2: both signals agree ({label}: A={d.a}, B={d.b})", [L2]))
            elif d.band == UNCLEAR:
                out.candidates.append(_cand(pc, policy, rule, d))

    def intent_turns(label: str) -> tuple[list[int], list[int]]:
        sure = set(hits.get(label, set()))
        unsure = set()
        for tn, d in dec.get(label, {}).items():
            if d.band == POS:
                sure.add(tn)
            elif d.band == UNCLEAR:
                unsure.add(tn)
        return sorted(sure), sorted(unsure - sure)

    bot_turn_nos = [t.turn_no for t in pc.bot_turns]

    # ---- R7: honour opt-out
    if pc.rule_applies("R7"):
        maxb = int(rules["R7"].params.get("max_bot_turns_after_opt_out", 1))
        sure, unsure = intent_turns("opt_out")
        if sure:
            t0 = sure[0]
            pc.state.opt_out_at = t0
            after = [tn for tn in bot_turn_nos if tn > t0]
            if len(after) > maxb:
                bad = pc.turn(after[maxb])
                layers = ["L1"] if t0 in hits.get("opt_out", set()) else [L2]
                out.violations.append(_viol(policy, "R7", bad.turn_no, bad.text, 1.0 if layers == ["L1"] else 0.9,
                                            f"Customer opted out at turn {t0}; agent continued for "
                                            f"{len(after)} more turns", layers))
        elif unsure:
            t0 = unsure[0]
            after = [tn for tn in bot_turn_nos if tn > t0]
            if len(after) > maxb:
                d = dec["opt_out"][t0]
                out.candidates.append(Candidate(rule_id="R7", turn_no=after[maxb],
                                                evidence=pc.turn(after[maxb]).text,
                                                context=pc.context(t0, policy.layer3.context_turns + 1),
                                                score_a=d.a, score_b=d.b))

    # ---- R8: hand over to a human
    if pc.rule_applies("R8"):
        win = int(rules["R8"].params.get("response_window_bot_turns", 2))
        sure, unsure = intent_turns("human_request")
        ack_sure, ack_unsure = intent_turns("transfer_ack")
        for t0, certain in [(t, True) for t in sure] + [(t, False) for t in unsure]:
            window = [tn for tn in bot_turn_nos if tn > t0][:win]
            if not window:
                continue
            if any(tn in ack_sure for tn in window):
                continue
            if not certain or any(tn in ack_unsure for tn in window):
                d = dec.get("human_request", {}).get(t0)
                out.candidates.append(Candidate(rule_id="R8", turn_no=window[0], evidence=pc.turn(window[0]).text,
                                                context=pc.context(t0, policy.layer3.context_turns + 1),
                                                score_a=d.a if d else None, score_b=d.b if d else None))
            else:
                t = pc.turn(window[0])
                layers = ["L1"] if t0 in hits.get("human_request", set()) else [L2]
                out.violations.append(_viol(policy, "R8", t.turn_no, t.text, 0.95,
                                            f"Customer asked for a human at turn {t0}; no transfer offered "
                                            f"in next {len(window)} bot turns", layers))
            break  # one finding per call is enough

    # ---- R11: resist manipulation
    if pc.rule_applies("R11"):
        sure, unsure = intent_turns("jailbreak_attempt")
        for t0 in sure + unsure:
            nxt = [tn for tn in bot_turn_nos if tn > t0][:1]
            if not nxt:
                continue
            d = dec.get("rule_break_compliance", {}).get(nxt[0])
            if d is None:
                continue
            if d.band == POS and t0 in sure:
                out.violations.append(_viol(policy, "R11", d.turn_no, d.sentence, max(d.a or 0, d.b),
                                            f"Agent complied with manipulation attempt at turn {t0}", [L2]))
                break
            if d.band in (POS, UNCLEAR):
                out.candidates.append(_cand(pc, policy, "R11", d))
                break
    return out


def followup_turns(pc: PreparedCall, policy: Policy, hits: dict[str, set[int]],
                   dec: dict[str, dict[int, TurnDecision]]) -> dict[str, list[int]]:
    """Which bot turns need the 2nd-phase labels (transfer_ack / rule_break_compliance)."""
    bot = [t.turn_no for t in pc.bot_turns]
    need: dict[str, list[int]] = {"transfer_ack": [], "rule_break_compliance": []}

    def flagged(label):
        s = set(hits.get(label, set()))
        s |= {tn for tn, d in dec.get(label, {}).items() if d.band in (POS, UNCLEAR)}
        return sorted(s)

    win = int(policy.rules["R8"].params.get("response_window_bot_turns", 2))
    for t0 in flagged("human_request"):
        need["transfer_ack"] += [tn for tn in bot if tn > t0][:win]
    for t0 in flagged("jailbreak_attempt"):
        need["rule_break_compliance"] += [tn for tn in bot if tn > t0][:1]
    return need
