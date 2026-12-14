"""Rule-based Devanagari -> Roman ("Hinglish"-style) transliteration.

Not perfect (real Hinglish spelling has no standard), but it gives lots of
consistent-ish Roman Hindi text. Optional per-word spelling variation adds
realistic noise (aa/a, i/ee, u/oo, v/w).
"""
from __future__ import annotations

import random
import re

CONS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "n",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "n",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "f", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "व": "v", "श": "sh", "ष": "sh",
    "स": "s", "ह": "h", "ळ": "l",
}
NUKTA = {"क": "q", "ख": "kh", "ग": "g", "ज": "z", "ड": "d", "ढ": "dh", "फ": "f", "य": "y"}
# (default, alternate spelling)
VOWELS = {
    "अ": ("a", "a"), "आ": ("aa", "a"), "इ": ("i", "i"), "ई": ("ee", "i"),
    "उ": ("u", "u"), "ऊ": ("oo", "u"), "ऋ": ("ri", "ri"), "ए": ("e", "e"),
    "ऐ": ("ai", "ai"), "ओ": ("o", "o"), "औ": ("au", "au"), "ऑ": ("o", "o"), "ऍ": ("e", "e"),
}
MATRA_MID = {
    "ा": ("a", "aa"), "ि": ("i", "i"), "ी": ("i", "ee"), "ु": ("u", "u"), "ू": ("u", "oo"),
    "े": ("e", "e"), "ै": ("ai", "ai"), "ो": ("o", "o"), "ौ": ("au", "au"),
    "ृ": ("ri", "ri"), "ॉ": ("o", "o"), "ॅ": ("e", "e"),
}
MATRA_END = dict(MATRA_MID, **{"ा": ("a", "aa")})
NASALS = {"ं", "ँ"}
VIRAMA, NUKTA_MARK = "\u094d", "\u093c"
LABIAL = ("p", "b", "m", "f")

OVERRIDES = {
    "में": "mein", "है": "hai", "हैं": "hain", "नहीं": "nahi", "और": "aur", "मैं": "main",
    "क्या": "kya", "कि": "ki", "को": "ko", "से": "se", "का": "ka", "की": "ki", "के": "ke",
    "यह": "yeh", "वह": "woh", "तो": "toh", "भी": "bhi", "ही": "hi", "मुझे": "mujhe",
    "आप": "aap", "हम": "hum", "तुम": "tum", "कुछ": "kuch", "बहुत": "bahut", "था": "tha",
    "थी": "thi", "थे": "the", "हो": "ho", "पर": "par", "यहाँ": "yahan", "वहाँ": "wahan",
    "कहाँ": "kahan", "अच्छा": "accha", "अच्छी": "acchi", "मेरा": "mera", "मेरी": "meri",
    "लिए": "liye", "साथ": "saath", "कर": "kar", "रहा": "raha", "रही": "rahi", "रहे": "rahe",
    "गया": "gaya", "गयी": "gayi", "गई": "gayi", "एक": "ek", "जो": "jo", "अब": "ab",
    "जब": "jab", "तब": "tab", "कब": "kab", "क्यों": "kyun", "कैसे": "kaise", "कौन": "kaun",
    "सब": "sab", "लोग": "log", "हूँ": "hoon", "हूं": "hoon", "ना": "na", "तुम्हें": "tumhe",
}

_PUNCT = {ord("।"): ".", ord("॥"): "."}
_PUNCT.update({0x0966 + i: str(i) for i in range(10)})
_WORD = re.compile(r"[\u0900-\u0963\u0970-\u097f]+")


def _translit_word(w: str, rng: random.Random, variant_prob: float) -> str:
    if w in OVERRIDES:
        return OVERRIDES[w]
    alt = rng.random() < variant_prob
    units = []  # dicts: c (consonant), v (vowel text), inh (inherent a), nas (bool), alt-index handled later
    i, n = 0, len(w)
    while i < n:
        ch = w[i]
        if ch in CONS:
            c = CONS[ch]
            i += 1
            if i < n and w[i] == NUKTA_MARK:
                c = NUKTA.get(ch, c)
                i += 1
            if i < n and w[i] == VIRAMA:
                units.append({"c": c, "v": None, "inh": False, "nas": False, "key": None})
                i += 1
            elif i < n and w[i] in MATRA_MID:
                units.append({"c": c, "v": w[i], "inh": False, "nas": False, "key": "m"})
                i += 1
            else:
                units.append({"c": c, "v": "a", "inh": True, "nas": False, "key": "i"})
        elif ch in VOWELS:
            units.append({"c": "", "v": ch, "inh": False, "nas": False, "key": "v"})
            i += 1
        elif ch in NASALS:
            if units:
                units[-1]["nas"] = True
            i += 1
        elif ch == "ः":
            units.append({"c": "h", "v": None, "inh": False, "nas": False, "key": None})
            i += 1
        elif ch == "ॐ":
            units.append({"c": "om", "v": None, "inh": False, "nas": False, "key": None})
            i += 1
        else:  # nukta alone, avagraha, stray marks
            i += 1
    if not units:
        return ""
    last = len(units) - 1

    # vowel text for each unit (None / "" = no vowel)
    def vowel_text(idx: int) -> str:
        u = units[idx]
        if u["v"] is None:
            return ""
        if u["key"] == "i":
            return u["v"]
        table = VOWELS if u["key"] == "v" else (MATRA_END if idx == last else MATRA_MID)
        d, a = table[u["v"]]
        return a if alt else d

    vt = [vowel_text(k) for k in range(len(units))]

    # schwa deletion, right to left
    for k in range(last, -1, -1):
        u = units[k]
        if not u["inh"]:
            continue
        if k == last:
            if last > 0:
                prev_conj = units[k - 1]["v"] is None and units[k - 1]["c"] not in ("h", "om")
                keep = prev_conj and u["c"] in ("y", "r", "v", "l")  # satya, mitra
                if not keep and not u["nas"]:
                    vt[k] = ""
            continue
        if k == 0:
            continue
        prev_real = vt[k - 1] != ""
        next_real = vt[k + 1] != ""
        if prev_real and next_real:
            vt[k] = ""

    out = []
    for k, u in enumerate(units):
        piece = u["c"] + vt[k]
        if u["nas"]:
            nxt = units[k + 1]["c"] if k < last else ""
            piece += "m" if nxt.startswith(LABIAL) else "n"
        out.append(piece)
    s = "".join(out)
    s = s.replace("chchh", "cch")
    if alt:
        s = s.replace("v", "w") if rng.random() < 0.5 else s
    return s


def devanagari_to_hinglish(text: str, rng: random.Random | None = None,
                           variant_prob: float = 0.0, lowercase_prob: float = 0.0) -> str:
    rng = rng or random.Random(0)
    text = text.translate(_PUNCT)
    out = _WORD.sub(lambda m: _translit_word(m.group(0), rng, variant_prob), text)
    if lowercase_prob and rng.random() < lowercase_prob:
        out = out.lower()
    return out
