"""Text normalisation: lower-casing, filler removal, number words -> digits, sentence split.

Speech-to-text often writes numbers as words ("four five three two"), which is also the
classic way to hide a card number from naive regexes.  Everything downstream works on
the normalised text; evidence quotes always come from the original text.
"""
from __future__ import annotations

import re

_UNITS = {
    "zero": 0, "oh": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9,
}
_TEENS = {
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
    "eighty": 80, "ninety": 90,
}
_SCALES = {"hundred": 100, "thousand": 1000, "lakh": 100_000, "lakhs": 100_000,
           "million": 1_000_000, "crore": 10_000_000, "crores": 10_000_000}
_NUMBER_WORDS = set(_UNITS) | set(_TEENS) | set(_TENS) | set(_SCALES)
_FILLERS = re.compile(r"\b(um+|uh+|erm+|hmm+|uhm+)\b[,]?\s*")
_TOKEN = re.compile(r"\d+(?:st|nd|rd|th)\b|[a-z]+(?:['-][a-z]+)*|\d+(?:\.\d+)?|[^\sa-z\d]")
_AMBIGUOUS_SINGLE = {"one", "oh"}   # "no one", "the one", "oh no" stay words


def _cardinal(words: list[str]) -> int:
    total, current = 0, 0
    for w in words:
        if w in _UNITS:
            current += _UNITS[w]
        elif w in _TEENS:
            current += _TEENS[w]
        elif w in _TENS:
            current += _TENS[w]
        elif w == "hundred":
            current = max(current, 1) * 100
        elif w in _SCALES:
            total += max(current, 1) * _SCALES[w]
            current = 0
    return total + current


def _convert_run(words: list[str]) -> str:
    """'four five three two' -> '4532' ; 'four thousand two hundred' -> '4200'."""
    if len(words) >= 2 and all(w in _UNITS for w in words):
        return "".join(str(_UNITS[w]) for w in words)
    if len(words) == 1 and words[0] in _AMBIGUOUS_SINGLE:
        return words[0]
    return str(_cardinal(words))


def words_to_digits(text: str) -> str:
    out: list[str] = []
    run: list[str] = []

    def flush() -> None:
        if run:
            # trailing 'and' is not part of the number
            while run and run[-1] == "and":
                run.pop()
                tail_and.append("and")
            if run:
                out.append(_convert_run(run))
            run.clear()

    tail_and: list[str] = []
    for tok in _TOKEN.findall(text):
        parts = tok.split("-") if "-" in tok and all(p in _NUMBER_WORDS for p in tok.split("-")) else [tok]
        for p in parts:
            if p in _NUMBER_WORDS or (p == "and" and run):
                run.append(p)
            else:
                flush()
                out.extend(tail_and)
                tail_and.clear()
                out.append(p)
    flush()
    out.extend(tail_and)
    # re-join: no space before punctuation
    s = " ".join(out)
    s = re.sub(r"\s+([,.!?;:%])", r"\1", s)
    s = re.sub(r"(?<=\d)\s*([/:\-])\s*(?=\d)", r"\1", s)   # 05 / 01 / 2027 -> 05/01/2027 ; 4532 - 0151 -> 4532-0151
    return s


def normalise(text: str) -> str:
    s = text.lower().replace("’", "'").replace("‘", "'")
    s = _FILLERS.sub("", s)
    s = s.replace("₹", " rs ")
    s = re.sub(r"(?<=\d),(?=\d)", "", s)          # 4,200 -> 4200 ; 1,25,000 -> 125000
    s = words_to_digits(s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


# don't split after abbreviations such as "Rs." / "No." / "Mr." (each lookbehind is fixed-width)
_SENT_SPLIT = re.compile(
    r"(?<!\bRs\.)(?<!\brs\.)(?<!\bRS\.)(?<!\bNo\.)(?<!\bno\.)(?<!\bMr\.)(?<!\bDr\.)(?<!\bMs\.)(?<!\bMrs\.)"
    r"(?<=[.!?])\s+(?=[A-Za-z\"'₹\d])")


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENT_SPLIT.split(text.strip()) if p.strip()]
    return parts or [text.strip()]


def word_count(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9']+", text))
