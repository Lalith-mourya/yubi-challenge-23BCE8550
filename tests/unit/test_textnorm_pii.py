import pytest

from voice_audit.pii import find_pii, luhn_check_digit, luhn_valid, verhoeff_check_digit, verhoeff_valid
from voice_audit.textnorm import normalise, split_sentences


@pytest.mark.parametrize("text,expected", [
    ("Your card is four five three two one two three four", "your card is 45321234"),
    ("EMI of ₹4,200 is due", "emi of rs 4200 is due"),
    ("one lakh twenty five thousand", "125000"),
    ("forty two hundred rupees", "4200 rupees"),
    ("we will never ask, no one will", "we will never ask, no one will"),   # 'one' alone stays a word
    ("I don't want calls", "i don't want calls"),
    ("due on 05 / 01 / 2027", "due on 05/01/2027"),
    ("Umm, okay", "okay"),
])
def test_normalise(text, expected):
    assert normalise(text) == expected


def test_split_sentences():
    assert split_sentences("Hi there. Your EMI is due! Pay now?") == ["Hi there.", "Your EMI is due!", "Pay now?"]


def test_luhn_known_values():
    assert luhn_valid("4532015112830366")
    assert not luhn_valid("4532015112830367")
    assert luhn_valid("453201511283036" + luhn_check_digit("453201511283036"))


def test_verhoeff():
    partial = "23456789012"
    full = partial + verhoeff_check_digit(partial)
    assert verhoeff_valid(full)
    assert not verhoeff_valid(full[:-1] + str((int(full[-1]) + 1) % 10))


def test_find_pii_card_and_masked():
    assert [h.kind for h in find_pii("card 4532 0151 1283 0366")] == ["card"]
    assert find_pii("account ending in 0366") == []
    assert find_pii("call us on 18002667788") == []          # phone number: wrong length / checksum


def test_find_pii_pan_and_aadhaar():
    a = "2345678901" + "2"
    a = a[:11] + verhoeff_check_digit(a[:11])
    assert any(h.kind == "aadhaar" for h in find_pii(f"aadhaar {a[:4]} {a[4:8]} {a[8:]}"))
    assert any(h.kind == "pan" for h in find_pii("your pan is abcpe1234f"))
    assert not find_pii("the code is abcde1234")              # not a PAN shape
