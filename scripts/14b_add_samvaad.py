#!/usr/bin/env python
"""Add short (trimmed) Samvaad rows to data/sft_v2/train.jsonl so Hindi/Hinglish are not starved."""
import json, random, re
from collections import Counter
from pathlib import Path
from tokenizers import Tokenizer

random.seed(11)
ROOT = Path(__file__).resolve().parents[1]
tok = Tokenizer.from_file(str(ROOT / "tokenizer" / "tokenizer.json"))
REFUSAL = re.compile(r"i'm sorry|i am sorry|as an ai|i cannot|i can't", re.I)
CAPS = {"hi": 7000, "hinglish": 2500, "en": 1500}

train_path = ROOT / "data" / "sft_v2" / "train.jsonl"
train = [json.loads(l) for l in open(train_path, encoding="utf-8")]
if any(r["source"] == "samvaad_trim" for r in train):
    raise SystemExit("already added")
seen = {r["messages"][0]["content"] for r in train}


def trim(a):
    sents = re.split(r"(?<=[।.!?])\s+", a.strip())
    out = ""
    for i, s in enumerate(sents):
        if i >= 3 or (out and len(out) + len(s) > 420):
            break
        out += (" " if out else "") + s
    return out if out and out[-1] in "।.!?" else ""


src = [json.loads(l) for l in open(ROOT / "data" / "sft" / "train.jsonl", encoding="utf-8")]
cand = []
for r in src:
    if r["source"] != "samvaad" or r["lang"] not in CAPS:
        continue
    q, a = r["messages"][0]["content"], r["messages"][1]["content"]
    if q in seen or REFUSAL.search(a):
        continue
    a = trim(a)
    if len(a) < 30:
        continue
    n = len(tok.encode(f"<|user|>{q}<|end|><|assistant|>{a}<|end|>").ids)
    if n > 220:
        continue
    cand.append({"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}], "lang": r["lang"], "source": "samvaad_trim", "tokens": n})

random.shuffle(cand)
count, added = Counter(), []
for r in cand:
    if count[r["lang"]] < CAPS[r["lang"]]:
        added.append(r)
        count[r["lang"]] += 1
train += added
random.shuffle(train)
with open(train_path, "w", encoding="utf-8", newline="\n") as f:
    for r in train:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("candidates:", len(cand), "| added:", dict(count))
print("train now:", len(train), "| by language:", dict(Counter(r["lang"] for r in train)))