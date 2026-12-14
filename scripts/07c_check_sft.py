#!/usr/bin/env python
"""Sanity-check the SFT dataset (data/sft/train.jsonl + val.jsonl): stats, problems, random samples.

  python scripts/07c_check_sft.py
  python scripts/07c_check_sft.py --samples 5 --dir data/sft
"""
import argparse, json, random, re, sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.blocklist import is_adult
from src.common import resolve, valid_python
from src.sft_data import detect_lang

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")] if Path(p).exists() else []


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else 0


def looping(text):
    w = text.split()
    sh = Counter(tuple(w[i:i + 3]) for i in range(len(w) - 2))
    return bool(sh) and max(sh.values()) >= 5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/sft")
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    d = resolve(a.dir)
    train, val = load(d / "train.jsonl"), load(d / "val.jsonl")
    if not train:
        sys.exit(f"no data in {d}: run scripts/07_prepare_sft.py first")
    print(f"train {len(train):,} | val {len(val):,}\n")

    print("== language x source (train)")
    by = defaultdict(Counter)
    for e in train:
        by[e["lang"]][e["source"]] += 1
    for lang, c in sorted(by.items()):
        print(f"{lang:9} {sum(c.values()):7,}  " + ", ".join(f"{s}:{n}" for s, n in c.most_common()))
    toks = [e["tokens"] for e in train]
    print(f"\n== tokens per example: mean {sum(toks) / len(toks):.0f} | median {pct(toks, .5)} | p95 {pct(toks, .95)} | max {max(toks)} | total {sum(toks) / 1e6:.1f}M")
    print("== turns: " + ", ".join(f"{k // 2} exchange(s): {v}" for k, v in sorted(Counter(len(e['messages']) for e in train).items())))

    bad, warn = Counter(), Counter()
    first_users = Counter()
    for e in train + val:
        m = e["messages"]
        if not m or m[0]["role"] != "user" or m[-1]["role"] != "assistant" or len(m) % 2:
            bad["bad_structure"] += 1
        if any(not x["content"].strip() for x in m):
            bad["empty_message"] += 1
        text = " ".join(x["content"] for x in m)
        if is_adult(text):
            bad["adult"] += 1
        if "<|" in text and "|>" in text:
            bad["special_token_text_inside_content"] += 1
        ans = m[-1]["content"]
        if len(ans) < 5:
            warn["very_short_answer(<5 chars)"] += 1
        if looping(ans):
            warn["repetition_loop_in_answer"] += 1
        if ans.strip() == m[0]["content"].strip():
            warn["answer_equals_question"] += 1
        if e["source"] != "seed" and detect_lang(text) != e["lang"] and e["lang"] != "code":
            warn["language_tag_differs_from_detector"] += 1
        if ans.startswith("```python"):
            code = re.sub(r"^```python\n|\n```$", "", ans)
            if not valid_python(code):
                bad["python_block_does_not_parse"] += 1
        first_users[m[0]["content"].strip().lower()] += 1
    dup = sum(v - 1 for k, v in first_users.items() if v > 1 and True)
    seed_n = sum(e["source"] == "seed" for e in train)
    if dup > 0.02 * len(train) + seed_n:
        warn["many_duplicate_questions"] = dup
    vq = {e["messages"][0]["content"].strip().lower() for e in val}
    leak = sum(1 for e in train if e["messages"][0]["content"].strip().lower() in vq and e["source"] != "seed")
    if leak:
        warn["train_val_question_overlap"] = leak
    for lang in ("en", "hi", "hinglish", "code"):
        if not by.get(lang):
            warn[f"no_examples_for_{lang}"] = 1
    if not seed_n:
        warn["no_seed_examples (run 07b_make_seed_data.py)"] = 1

    print("\n== problems (must be 0): " + (", ".join(f"{k}={v}" for k, v in bad.items()) or "none"))
    print("== warnings: " + (", ".join(f"{k}={v}" for k, v in warn.items()) or "none"))

    rng = random.Random(a.seed)
    for lang in ("en", "hi", "hinglish", "code"):
        rows = [e for e in train if e["lang"] == lang]
        print(f"\n===== {lang}: {a.samples} random samples =====")
        for e in rng.sample(rows, min(a.samples, len(rows))):
            print(f"[{e['source']}, {e['tokens']} tokens]")
            for m in e["messages"]:
                print(f"  {m['role']:9}: {m['content'][:300].replace(chr(10), ' / ')}")
    print("\nRESULT:", "FAIL (fix the problems above)" if bad else ("OK with warnings" if warn else "OK"))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
