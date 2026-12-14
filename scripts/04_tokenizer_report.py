#!/usr/bin/env python
"""Check tokenizer quality BEFORE tokenizing the full dataset.

Prints tokens-per-word per domain, round-trip exactness, special-token handling,
and how a Hindi sentence is split (should be whole-word-ish pieces, not single matras).
"""
import argparse, itertools, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tokenizers import Tokenizer
from src.common import (available_sources, domains, iter_jsonl_dir, load_cfg, resolve, source_dir)

LIMITS = {"en": 1.6, "hi": 2.6, "hinglish": 2.2}   # tokens/word warning thresholds (code: no limit)
SAMPLE_DOCS = 1500

PY = "def add(a, b):\n    \"\"\"Add two numbers.\"\"\"\n    if a < 0:\n        return b\n\n    return a + b\n\nprint(add(2, 3))\n"
HI = "भारत एक विशाल देश है और यहाँ बहुत सारी भाषाएँ बोली जाती हैं।"
HG = "yaar mujhe python seekhni hai, kaise start karun?"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    tok = Tokenizer.from_file(str(resolve(cfg["paths"]["tokenizer"]) / "tokenizer.json"))
    print(f"vocab size: {tok.get_vocab_size()}\n")

    print(f"{'domain':10} {'docs':>5} {'tok/word':>9} {'chars/tok':>10} {'roundtrip':>10}")
    bad = False
    for d in domains(cfg):
        srcs = available_sources(cfg, d)
        if not srcs:
            print(f"{d:10} (no data)")
            continue
        texts = list(itertools.islice(
            itertools.chain.from_iterable(iter_jsonl_dir(source_dir(cfg, s["name"])) for s in srcs),
            SAMPLE_DOCS))
        texts = [t[:3000] for t in texts]
        encs = tok.encode_batch(texts)
        ntok = sum(len(e.ids) for e in encs)
        nword = sum(len(t.split()) for t in texts)
        nchar = sum(len(t) for t in texts)
        ok = sum(tok.decode(e.ids, skip_special_tokens=False) == t for e, t in zip(encs, texts))
        tpw = ntok / max(1, nword)
        flag = ""
        if d in LIMITS and tpw > LIMITS[d]:
            flag, bad = f"  <-- high (>{LIMITS[d]})", True
        tpw_s = f"{tpw:9.2f}" if d != "code" else "        -"   # whitespace 'words' mean nothing for code
        print(f"{d:10} {len(texts):5} {tpw_s} {nchar / ntok:10.2f} {ok:>5}/{len(texts):<4}{flag}")

    def pieces(text):  # readable pieces (a piece may show as ? if it is half a character)
        return [tok.decode([i]) for i in tok.encode(text).ids]
    print("\nHindi split:", pieces(HI))
    print("Hinglish split:", pieces(HG))
    e = tok.encode(PY)
    print("\nPython round-trip exact:", tok.decode(e.ids) == PY, f"({len(e.ids)} tokens for {len(PY)} chars)")
    chat = "<|user|>नमस्ते<|end|><|assistant|>Hello!<|end|>"
    ids = tok.encode(chat).ids
    print("chat tokens:", [tok.decode([i], skip_special_tokens=False) for i in ids], "\nspecial ids ok:",
          tok.token_to_id("<|user|>") in ids and tok.token_to_id("<|end|>") in ids)
    if bad:
        print("\nSome domains are above the tokens/word limit. Fix: give that language more tokenizer_train "
              "share (or more data) in configs/data.yaml and re-run 03_train_tokenizer.py.")


if __name__ == "__main__":
    main()
