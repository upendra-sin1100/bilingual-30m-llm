"""Helpers for stage 3 (SFT data): schema normalisation, language tagging, chat rendering."""
from __future__ import annotations

import re

from src.common import devanagari_ratio

ROLE_MAP = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant", "bot": "assistant",
            "model": "assistant", "system": "system"}
HINGLISH_WORDS = set("""hai hain kya nahi nahin mein main mujhe tum aap hum kaise kaisa kaisi kyun kyunki aur ko ka ki ke se
par yeh woh toh bhi lekin agar bahut accha acha thoda abhi kuch koi karo karna kar raha rahi rahe hota hoti hote ho
batao bataiye chahiye chahta chahte jaise liye hoon kahan kab kaun kitna kitni sakta sakte sakti apna apni mera meri
tera teri uska unka isse usse isliye phir lagta lagti dekho bolo samajh""".split())


def detect_lang(text: str) -> str:
    """hi (Devanagari) / hinglish (Roman Hindi) / en. Heuristic, used for balancing and stats."""
    if devanagari_ratio(text) >= 0.5:
        return "hi"
    words = re.findall(r"[a-z]+", text.lower())
    if len(words) >= 3:
        hits = sum(w in HINGLISH_WORDS for w in words)
        if hits >= 2 and hits / len(words) >= 0.10:
            return "hinglish"
    return "en"


def _str(x) -> str:
    return x.strip() if isinstance(x, str) else ""


def to_messages(row: dict) -> list[dict] | None:
    """Turn many common dataset layouts into [{'role','content'}, ...] or None if unrecognised."""
    # flat user/assistant columns (Hindi-Instruct-HQ); the system column is ignored
    if _str(row.get("user")) and _str(row.get("assistant")):
        return [{"role": "user", "content": _str(row["user"])},
                {"role": "assistant", "content": _str(row["assistant"])}]
    # Hinglish codemix columns (dolly-Hinglish)
    if "codemix_instruction" in row:
        inst, extra, out = (_str(row.get(k)) for k in ("codemix_instruction", "codemix_input", "codemix_output"))
        if not (inst and out):
            return None
        return [{"role": "user", "content": inst + (("\n\n" + extra) if extra else "")},
                {"role": "assistant", "content": out}]
    for key in ("messages", "conversations", "conversation"):
        conv = row.get(key)
        if isinstance(conv, list) and conv and isinstance(conv[0], dict):
            msgs = []
            for m in conv:
                role = ROLE_MAP.get(str(m.get("role", m.get("from", ""))).lower())
                content = _str(m.get("content", m.get("value", m.get("text"))))
                if role and content:
                    msgs.append({"role": role, "content": content})
            return msgs or None
    lower = {k.lower(): v for k, v in row.items()}
    inst = next((_str(lower[k]) for k in ("instruction", "prompt", "question", "query", "input_text") if _str(lower.get(k))), "")
    if not inst:
        return None
    extra = next((_str(lower[k]) for k in ("input", "context") if _str(lower.get(k)) and k != "input_text"), "")
    out = next((_str(lower[k]) for k in ("output", "response", "answer", "completion", "output_text") if _str(lower.get(k))), "")
    if not out:
        return None
    user = inst + (("\n\n" + extra) if extra and extra not in inst else "")
    return [{"role": "user", "content": user}, {"role": "assistant", "content": out}]


def clean_conversation(msgs: list[dict], max_turns: int) -> list[dict] | None:
    """Drop system turns, enforce user/assistant alternation starting with user, keep first max_turns exchanges."""
    msgs = [m for m in msgs if m["role"] != "system"]
    while msgs and msgs[0]["role"] != "user":
        msgs = msgs[1:]
    out, expect = [], "user"
    for m in msgs:
        if m["role"] != expect:
            break
        out.append(m)
        expect = "assistant" if expect == "user" else "user"
    if len(out) % 2:
        out = out[:-1]
    out = out[: 2 * max_turns]
    return out or None


def render(msgs: list[dict]) -> str:
    return "".join(f"<|{m['role']}|>{m['content']}<|end|>" for m in msgs)
