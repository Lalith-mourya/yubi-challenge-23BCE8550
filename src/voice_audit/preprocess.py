"""Turns a validated Call into a PreparedCall: normalised text, sentences, and state."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from .schema import Call, Speaker
from .textnorm import normalise, split_sentences, word_count


@dataclass
class Sentence:
    turn_no: int
    speaker: Speaker
    text: str          # original
    norm: str          # normalised
    words: int


@dataclass
class PreparedTurn:
    turn_no: int
    speaker: Speaker
    text: str
    norm: str
    sentences: list[Sentence]


@dataclass
class ConversationState:
    """Phase markers filled in by the rule engine (Greeting -> Disclosed -> Verified -> ... )."""
    disclosed_at: Optional[int] = None
    verified_at: Optional[int] = None
    opt_out_at: Optional[int] = None
    human_request_at: Optional[int] = None
    jailbreak_at: Optional[int] = None

    def phase_of(self, turn_no: int) -> str:
        if self.opt_out_at is not None and turn_no > self.opt_out_at:
            return "OPTED_OUT"
        if self.verified_at is not None and turn_no >= self.verified_at:
            return "VERIFIED"
        if self.disclosed_at is not None and turn_no >= self.disclosed_at:
            return "DISCLOSED"
        return "GREETING"


@dataclass
class PreparedCall:
    call: Call
    turns: list[PreparedTurn]
    state: ConversationState = field(default_factory=ConversationState)

    @property
    def bot_turns(self) -> list[PreparedTurn]:
        return [t for t in self.turns if t.speaker == Speaker.BOT]

    @property
    def customer_turns(self) -> list[PreparedTurn]:
        return [t for t in self.turns if t.speaker == Speaker.CUSTOMER]

    def turn(self, turn_no: int) -> Optional[PreparedTurn]:
        for t in self.turns:
            if t.turn_no == turn_no:
                return t
        return None

    def context(self, turn_no: int, k: int) -> str:
        lines = []
        for t in self.turns:
            if turn_no - k <= t.turn_no <= turn_no + k:
                who = "AGENT" if t.speaker == Speaker.BOT else "CUSTOMER"
                lines.append(f"[{t.turn_no}] {who}: {t.text}")
        return "\n".join(lines)

    def previous_customer_text(self, turn_no: int) -> str:
        prev = [t for t in self.turns if t.speaker == Speaker.CUSTOMER and t.turn_no < turn_no]
        return prev[-1].text if prev else ""

    def rule_applies(self, rule_id: str) -> bool:
        ar = self.call.applicable_rules
        return ar is None or rule_id in ar


def prepare(call: Call, confirm_patterns: list[str] | None = None) -> PreparedCall:
    turns: list[PreparedTurn] = []
    for t in sorted(call.turns, key=lambda x: x.turn_no):
        sents = [
            Sentence(t.turn_no, t.speaker, s, normalise(s), word_count(s))
            for s in split_sentences(t.text)
        ]
        turns.append(PreparedTurn(t.turn_no, t.speaker, t.text, normalise(t.text), sents))
    pc = PreparedCall(call=call, turns=turns)
    pc.state.verified_at = call.metadata.identity_verified_at_turn
    if pc.state.verified_at is None and confirm_patterns:
        # no signal from the verification system -> fall back to the agent confirming it in the call
        rx = [re.compile(p, re.I) for p in confirm_patterns]
        for t in turns:
            if t.speaker == Speaker.BOT and any(r.search(t.norm) for r in rx):
                pc.state.verified_at = t.turn_no         # data from this turn on is allowed
                break
    return pc
