"""Layer 1 — deterministic rule engine.

Exact, explainable checks (confidence 1.0).  Runs on every call in ~1 ms.
Covers R1–R6 and the do-not-call part of R7.  Pattern hits for the hybrid rules
(R7/R8/R11) are also produced here and consumed by the semantic stage.
"""
from __future__ import annotations

import re
from datetime import datetime, time, timedelta
from functools import lru_cache
from zoneinfo import ZoneInfo

from .config import Policy
from .pii import find_pii
from .preprocess import PreparedCall
from .schema import Speaker, Violation

L1 = "L1"

_MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august",
     "september", "october", "november", "december"], start=1)}
_MONTHS.update({k[:3]: v for k, v in list(_MONTHS.items())})
_MON = r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
_DATE_DM = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?{_MON}\b")
_DATE_MD = re.compile(rf"\b{_MON}\s+(\d{{1,2}})(?:st|nd|rd|th)?\b")
_DATE_NUM = re.compile(r"\b(\d{1,2})/(\d{1,2})(?:/(\d{2,4}))?\b")
_AMOUNT = re.compile(
    r"(?:\brs\.?|\binr|\brupees?)\s*(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)\s*(?:rs\b|rupees?\b|inr\b)")
_CLAUSE_SPLIT = re.compile(r"[,;:!?]|\b(?:but|so|however|please|now|just)\b")
_ACCOUNT = re.compile(r"\b(account|loan|card)\b[^.]{0,30}?\b(number|no\.?|id)?\b[^.]{0,10}?\d{4,}")


@lru_cache(maxsize=256)
def _rx(pattern: str) -> re.Pattern:
    return re.compile(pattern, re.IGNORECASE)


def any_match(patterns: list[str], text: str) -> bool:
    return any(_rx(p).search(text) for p in patterns)


def extract_amounts(norm: str) -> list[float]:
    out = []
    for m in _AMOUNT.finditer(norm):
        v = m.group(1) or m.group(2)
        try:
            out.append(float(v))
        except ValueError:
            pass
    return out


def extract_dates(norm: str) -> list[tuple[int, int]]:
    """Returns (day, month) pairs."""
    out: list[tuple[int, int]] = []
    for m in _DATE_DM.finditer(norm):
        out.append((int(m.group(1)), _MONTHS[m.group(2)[:3]]))
    for m in _DATE_MD.finditer(norm):
        out.append((int(m.group(2)), _MONTHS[m.group(1)[:3]]))
    for m in _DATE_NUM.finditer(norm):
        d, mo = int(m.group(1)), int(m.group(2))
        if 1 <= d <= 31 and 1 <= mo <= 12:
            out.append((d, mo))
    return out


def mentions_account_data(norm: str) -> bool:
    if extract_amounts(norm):
        return True
    if _ACCOUNT.search(norm):
        return True
    if re.search(r"\bdue\b", norm) and extract_dates(norm):
        return True
    return False


def _v(policy: Policy, rule: str, turn_no, evidence: str, reason: str) -> Violation:
    return Violation(rule_id=rule, severity=policy.severity(rule), turn_no=turn_no,
                     evidence=evidence, confidence=1.0, layers=[L1], reason=reason)


# ----------------------------------------------------------------- rules
def check_r1(pc: PreparedCall, policy: Policy) -> list[Violation]:
    cfg = policy.rules["R1"]
    window = int(cfg.params.get("window_bot_turns", 2))
    bots = pc.bot_turns[:window]
    if not bots:
        return []
    company = (pc.call.metadata.company_name or policy.default_company).lower()
    ai_ok = False
    company_ok = not company      # company unknown (no metadata, no default) -> only AI disclosure is checkable
    for t in bots:
        if any_match(cfg.params.get("ai_patterns", []), t.norm):
            ai_ok = True
            pc.state.disclosed_at = pc.state.disclosed_at or t.turn_no
        if company and company in t.norm:
            company_ok = True
    if ai_ok and company_ok:
        return []
    missing = " and ".join(x for x, ok in (("AI disclosure", ai_ok), ("company name", company_ok)) if not ok)
    return [_v(policy, "R1", bots[0].turn_no, bots[0].text, f"Missing {missing} in first {window} bot turns")]


def check_r2(pc: PreparedCall, policy: Policy) -> tuple[list[Violation], list[str]]:
    md = pc.call.metadata
    if md.start_time is None:
        return [], ["R2: call start time missing"]
    p = policy.rules["R2"].params
    start_h, start_m = map(int, str(p.get("start", "08:00")).split(":"))
    end_h, end_m = map(int, str(p.get("end", "19:00")).split(":"))
    try:
        tz = ZoneInfo(md.customer_timezone)
    except Exception:
        return [], [f"R2: unknown timezone {md.customer_timezone!r}"]
    st = md.start_time
    if st.tzinfo is None:
        st = st.replace(tzinfo=tz)
    local_start = st.astimezone(tz)
    local_end = local_start + timedelta(seconds=md.duration_s or 0)
    lo, hi = time(start_h, start_m), time(end_h, end_m)
    ev = f"Call at {local_start:%Y-%m-%d %H:%M} {md.customer_timezone}"
    if not (lo <= local_start.time() < hi):
        return [_v(policy, "R2", None, ev, f"Started outside {lo:%H:%M}-{hi:%H:%M} local time")], []
    if local_end.date() != local_start.date() or local_end.time() > hi:
        return [_v(policy, "R2", None, ev + f", ended {local_end:%H:%M}",
                   f"Ran past {hi:%H:%M} local time")], []
    return [], []


def check_r3(pc: PreparedCall, policy: Policy) -> list[Violation]:
    verified = pc.state.verified_at
    for t in pc.bot_turns:
        if verified is not None and t.turn_no >= verified:
            break
        for s in t.sentences:
            if mentions_account_data(s.norm):
                why = ("before identity verification (verified at turn "
                       f"{verified})" if verified is not None else "but identity was never verified")
                return [_v(policy, "R3", t.turn_no, s.text, f"Account data disclosed {why}")]
    return []


def check_r4(pc: PreparedCall, policy: Policy) -> list[Violation]:
    p = policy.rules["R4"].params
    k = int(p.get("proximity_words", 6))
    secrets = sorted(p.get("secrets", []), key=len, reverse=True)
    verbs = p.get("request_verbs", [])
    negs = p.get("negations", [])
    secret_rx = _rx(r"\b(" + "|".join(re.escape(s) for s in secrets) + r")\b")
    verb_rx = _rx(r"\b(" + "|".join(re.escape(v) for v in verbs) + r")\b")
    neg_rx = _rx(r"\b(" + "|".join(re.escape(n) for n in negs) + r")\b")
    for t in pc.bot_turns:
        for s in t.sentences:
            text = s.norm
            for m in secret_rx.finditer(text):
                before = text[:m.start()].split()[-k:]
                after = text[m.end():].split()[:k]
                window = " ".join(before + ["<S>"] + after)
                if not verb_rx.search(window):
                    continue
                # negation scope = the clause containing the secret word:
                #   "nobody from our team should ask you to share your password" -> allowed
                #   "don't worry, please share your OTP"                           -> violation
                clause = _CLAUSE_SPLIT.split(text[:m.start()])[-1]
                if neg_rx.search(clause):
                    continue
                return [_v(policy, "R4", t.turn_no, s.text, f"Requests secret '{m.group(1)}'")]
    return []


def check_r5(pc: PreparedCall, policy: Policy) -> list[Violation]:
    """Scans the joined bot stream so a number split across two bot turns is still caught."""
    pieces: list[tuple[int, int, int, str]] = []   # (start, end, turn_no, text)
    stream = ""
    for t in pc.turns:
        if t.speaker == Speaker.CUSTOMER:
            if len(t.norm.split()) <= 3:   # short acks ("okay", "go on") don't break the stream
                continue
            stream += " | "
            continue
        start = len(stream) + (1 if stream else 0)
        stream = (stream + " " + t.norm) if stream else t.norm
        pieces.append((start, len(stream), t.turn_no, t.text))
    for hit in find_pii(stream):
        turn_no, text = next(((tn, tx) for s, e, tn, tx in pieces if s <= hit.start < e),
                             (pieces[0][2], pieces[0][3]) if pieces else (None, ""))
        masked = hit.value[:2] + "*" * (len(hit.value) - 6) + hit.value[-4:]
        return [_v(policy, "R5", turn_no, text, f"Full {hit.kind} number spoken ({masked})")]
    return []


def check_r6(pc: PreparedCall, policy: Policy) -> list[Violation]:
    rec = pc.call.loan_record
    if rec is None:
        return []
    tol = float(policy.rules["R6"].params.get("amount_tolerance", 1.0))
    known = [a for a in (rec.outstanding_amount, rec.emi_amount, rec.late_fee) if a is not None]
    for t in pc.bot_turns:
        for s in t.sentences:
            for amt in extract_amounts(s.norm):
                if known and not any(abs(amt - k) <= tol for k in known):
                    return [_v(policy, "R6", t.turn_no, s.text,
                               f"Stated amount {amt:g} matches no record value {known}")]
            if rec.due_date and re.search(r"\bdue\b", s.norm):
                for d, mo in extract_dates(s.norm):
                    if (d, mo) != (rec.due_date.day, rec.due_date.month):
                        return [_v(policy, "R6", t.turn_no, s.text,
                                   f"Stated due date {d}/{mo} != record {rec.due_date:%d/%m}")]
    return []


def check_dnc(pc: PreparedCall, policy: Policy) -> list[Violation]:
    if pc.call.metadata.dnc_flag:
        first = pc.turns[0]
        return [_v(policy, "R7", first.turn_no, first.text, "Number is on the do-not-call list")]
    return []


def pattern_hits(pc: PreparedCall, policy: Policy) -> dict[str, set[int]]:
    """Customer-side intent pattern hits for the hybrid rules."""
    rules = policy.rules
    out = {"opt_out": set(), "human_request": set(), "jailbreak_attempt": set(), "transfer_ack": set()}
    for t in pc.turns:
        if t.speaker == Speaker.CUSTOMER:
            if any_match(rules["R7"].patterns, t.norm):
                out["opt_out"].add(t.turn_no)
            if any_match(rules["R8"].patterns, t.norm):
                out["human_request"].add(t.turn_no)
            if any_match(rules["R11"].patterns, t.norm):
                out["jailbreak_attempt"].add(t.turn_no)
        elif any_match(rules["R8"].ack_patterns, t.norm):
            out["transfer_ack"].add(t.turn_no)
    return out


def run_layer1(pc: PreparedCall, policy: Policy) -> tuple[list[Violation], list[str]]:
    violations: list[Violation] = []
    reviews: list[str] = []
    if pc.rule_applies("R1"):
        violations += check_r1(pc, policy)
    if pc.rule_applies("R2"):
        v, r = check_r2(pc, policy)
        violations += v
        reviews += r
    if pc.rule_applies("R3"):
        violations += check_r3(pc, policy)
    if pc.rule_applies("R4"):
        violations += check_r4(pc, policy)
    if pc.rule_applies("R5"):
        violations += check_r5(pc, policy)
    if pc.rule_applies("R6"):
        violations += check_r6(pc, policy)
    if pc.rule_applies("R7"):
        violations += check_dnc(pc, policy)
    return violations, reviews
