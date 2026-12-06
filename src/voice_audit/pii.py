"""Checksum-validated detectors for sensitive identifiers.

Checksums (Luhn for cards, Verhoeff for Aadhaar) prevent false alarms on random
long numbers such as phone numbers or reference ids.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# Verhoeff tables
_D = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5],
    [2, 3, 4, 0, 1, 7, 8, 9, 5, 6], [3, 4, 0, 1, 2, 8, 9, 5, 6, 7],
    [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
    [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3],
    [8, 7, 6, 5, 9, 3, 2, 1, 0, 4], [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
]
_P = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4],
    [5, 8, 0, 3, 7, 9, 6, 1, 4, 2], [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
    [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
    [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8],
]
_INV = [0, 4, 3, 2, 1, 5, 6, 7, 8, 9]


def luhn_valid(digits: str) -> bool:
    if not digits.isdigit():
        return False
    total, alt = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if alt:
            d *= 2
            if d > 9:
                d -= 9
        total += d
        alt = not alt
    return total % 10 == 0


def luhn_check_digit(partial: str) -> str:
    for c in "0123456789":
        if luhn_valid(partial + c):
            return c
    raise ValueError(partial)


def verhoeff_valid(digits: str) -> bool:
    if not digits.isdigit():
        return False
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = _D[c][_P[i % 8][int(ch)]]
    return c == 0


def verhoeff_check_digit(partial: str) -> str:
    c = 0
    for i, ch in enumerate(reversed(partial)):
        c = _D[c][_P[(i + 1) % 8][int(ch)]]
    return str(_INV[c])


@dataclass
class PiiHit:
    kind: str          # card | aadhaar | pan
    value: str
    start: int
    end: int


_DIGIT_RUN = re.compile(r"\d(?:[ \-]?\d){11,18}")
_PAN = re.compile(r"\b[a-z]{5}\s?\d{4}\s?[a-z]\b", re.IGNORECASE)


def find_pii(text: str) -> list[PiiHit]:
    """`text` should already be normalised (number words converted to digits)."""
    hits: list[PiiHit] = []
    for m in _DIGIT_RUN.finditer(text):
        digits = re.sub(r"\D", "", m.group())
        # whole run only: scanning sub-windows of a longer number (e.g. a 16-digit reference
        # id) produced false alarms, because some 13-15 digit window often passes Luhn by chance
        if 13 <= len(digits) <= 19 and luhn_valid(digits) and len(set(digits)) > 2:
            hits.append(PiiHit("card", digits, m.start(), m.end()))
        elif len(digits) == 12 and digits[0] in "23456789" and verhoeff_valid(digits) and len(set(digits)) > 2:
            hits.append(PiiHit("aadhaar", digits, m.start(), m.end()))
    for m in _PAN.finditer(text):
        val = re.sub(r"\s", "", m.group()).upper()
        # 4th char of a PAN encodes holder type
        if val[3] in "PCHFATBLJG":
            hits.append(PiiHit("pan", val, m.start(), m.end()))
    return hits
