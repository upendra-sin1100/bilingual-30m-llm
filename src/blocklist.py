"""Adult-content filter for web-crawled Hindi / Hinglish text.

Hard terms: any hit drops the doc. Soft terms: dropped when they appear >= SOFT_LIMIT
times (so a single mention in a health/news article survives). Collateral loss of some
sex-ed/medical docs is accepted: it's a tiny model and the data is plentiful.
"""
from __future__ import annotations

import re

SOFT_LIMIT = 3
_START = r"(?<![\u0900-\u097F])"  # term must start a Devanagari word (avoids e.g. पोलंड, इंग्लंड)

_HARD_DEV = [
    "चुदाई", "चुदवा", "चुदक्कड", "चोद", "लंड(?!न)", "लण्ड(?!न)", "चूत", "गांड(?!ीव)", "गाँड(?!ीव)",
    "रंडी", "रण्डी", "भोसड", "पोर्न", "पॉर्न", "इंसेस्ट", "इन्सेस्ट", "बूब्स", "ब्लोजॉब",
]
_SOFT_DEV = ["सेक्स", "सेक्सी", "नंगी", "नंगा", "नग्न", "वीर्य", "स्तन", "योनि", "हस्तमैथुन",
             "कामुक", "अश्लील", "संभोग", "सम्भोग", "कंडोम"]

HARD_DEV = re.compile(_START + "(?:" + "|".join(_HARD_DEV) + ")")
SOFT_DEV = re.compile(_START + "(?:" + "|".join(_SOFT_DEV) + ")")
HARD_LAT = re.compile(r"\b(?:porn\w*|xxx|xvideos|xnxx|blowjob|hentai)\b", re.I)
SOFT_LAT = re.compile(r"\b(?:sex|sexy|nude|nudes|boobs|erotic)\b", re.I)
# second safety net, run on transliterated (Roman) Hinglish output
HARD_ROMAN = re.compile(
    r"\b(?:chudai|chudwa\w*|chudakkad|chodna|chodan\w*|choda|randi|randee|lund|lauda|bhosd\w*|"
    r"madarchod|behenchod|bhenchod|boobs|porn\w*|xxx|xvideos|gaand|gandu|chut)\b", re.I)


def adult_reason(text: str) -> str | None:
    """'hard', 'soft' or None."""
    if HARD_DEV.search(text) or HARD_LAT.search(text):
        return "hard"
    n = len(SOFT_DEV.findall(text)) + len(SOFT_LAT.findall(text))
    return "soft" if n >= SOFT_LIMIT else None


def is_adult(text: str) -> bool:
    return adult_reason(text) is not None


def is_adult_roman(text: str) -> bool:
    return bool(HARD_ROMAN.search(text)) or is_adult(text)
