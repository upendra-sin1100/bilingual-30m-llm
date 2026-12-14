#!/usr/bin/env python
"""Collect + clean + balance SFT data -> data/sft/train.jsonl, val.jsonl (chat 'messages' format).

  python scripts/07_prepare_sft.py --peek            # show columns + 1 example of each dataset (do this first)
  python scripts/07_prepare_sft.py                   # build everything
  python scripts/07_prepare_sft.py --only samvaad,python_code
CPU + network only: you can run this on your own PC while the GPU is busy training.
"""
import argparse, glob, json, random, sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tokenizers import Tokenizer
from tqdm import tqdm
from src.blocklist import is_adult
from src.common import load_cfg, resolve, text_hash, valid_python
from src.sft_data import clean_conversation, detect_lang, render, to_messages

SPLIT_FALLBACKS = ["train", "train_sft", "validation", "test"]


def open_rows(src, seed):
    if "local" in src:
        def gen():
            for f in sorted(glob.glob(str(resolve(src["local"])))):
                with open(f, encoding="utf-8") as fh:
                    for line in fh:
                        yield json.loads(line)
        return gen()
    from datasets import load_dataset
    hf = src["hf"]
    last = None
    for split in [hf.get("split", "train")] + [s for s in SPLIT_FALLBACKS if s != hf.get("split", "train")]:
        try:
            ds = load_dataset(hf["path"], name=hf.get("name"), data_dir=hf.get("data_dir"), split=split, streaming=True)
            return ds.shuffle(seed=seed, buffer_size=10000)
        except Exception as e:  # wrong split name -> try the next
            last = e
    raise last


def peek(cfg):
    for src in cfg["sources"]:
        if "local" in src:
            continue
        print(f"\n=== {src['name']}  ({src['hf']['path']})")
        try:
            row = next(iter(open_rows(src, cfg["seed"])))
            print("columns:", list(row.keys()))
            msgs = to_messages(row)
            print("recognised:", bool(msgs))
            print(json.dumps(msgs[:2] if msgs else row, ensure_ascii=False)[:500])
        except Exception as e:
            print("FAILED:", type(e).__name__, str(e)[:200])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/sft_data.yaml")
    ap.add_argument("--only", default="")
    ap.add_argument("--peek", action="store_true")
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    if a.peek:
        return peek(cfg)
    dcfg = load_cfg(cfg["data_config"])
    tok = Tokenizer.from_file(str(resolve(dcfg["paths"]["tokenizer"]) / "tokenizer.json"))
    rng = random.Random(cfg["seed"])
    only = {x for x in a.only.split(",") if x}
    pool, seen = [], set()
    report = {}

    for src in cfg["sources"]:
        if only and src["name"] not in only:
            continue
        name, drops = src["name"], Counter()
        max_ex = src.get("max_examples", 10**9)
        max_turns = src.get("max_turns", 1)
        max_ans = src.get("max_answer_chars", cfg["max_answer_chars"])
        kept = []
        try:
            rows = open_rows(src, cfg["seed"])
            for row in tqdm(rows, desc=name):
                if len(kept) >= max_ex:
                    break
                msgs = to_messages(row)
                if not msgs:
                    drops["unrecognised_schema"] += 1
                    continue
                if src.get("wrap_code"):
                    msgs[-1]["content"] = "```python\n" + msgs[-1]["content"].strip("\n") + "\n```"
                    if src.get("python_syntax") and not valid_python(msgs[-1]["content"][10:-4]):
                        drops["bad_python"] += 1
                        continue
                msgs = clean_conversation(msgs, max_turns)
                if not msgs:
                    drops["bad_structure"] += 1
                    continue
                ans = msgs[1]["content"]
                if not (cfg["min_answer_chars"] <= len(ans) <= max_ans):
                    drops["answer_length"] += 1
                    continue
                full = " ".join(m["content"] for m in msgs)
                if cfg.get("adult_filter") and is_adult(full):
                    drops["adult"] += 1
                    continue
                while len(msgs) > 2 and len(tok.encode(render(msgs)).ids) > cfg["max_len"]:
                    msgs = msgs[:-2]                      # drop trailing exchanges until it fits
                n_tok = len(tok.encode(render(msgs)).ids)
                if n_tok > cfg["max_len"]:
                    drops["too_long"] += 1
                    continue
                h = text_hash(msgs[0]["content"] + ("|" + msgs[1]["content"] if src.get("dedupe_pair") else ""))
                if h in seen and not src.get("keep_all"):
                    drops["duplicate"] += 1
                    continue
                seen.add(h)
                lang = src.get("force_lang") or detect_lang(" ".join(m["content"] for m in msgs))
                kept.append({"messages": msgs, "lang": lang, "source": name, "tokens": n_tok})
        except Exception as e:
            print(f"[{name}] FAILED: {type(e).__name__}: {str(e)[:200]}")
            report[name] = {"failed": True}
            continue
        for ex in kept:
            pool.extend([ex] * src.get("repeat", 1))
        report[name] = {"kept": len(kept), "drops": dict(drops)}
        print(f"[{name}] kept {len(kept)} | dropped {dict(drops)}")
        if drops["unrecognised_schema"] > max(20, 0.5 * (len(kept) + sum(drops.values()))):
            print(f"  WARNING: most rows of {name} were not recognised; run --peek and tell me the columns.")

    # ---- balance by language
    rng.shuffle(pool)
    caps, count, final = cfg["lang_caps"], Counter(), []
    for ex in pool:
        if ex["source"] == "seed" or count[ex["lang"]] < caps.get(ex["lang"], 10**9):
            final.append(ex)
            count[ex["lang"]] += 1
    rng.shuffle(final)
    val, train = [], []
    for ex in final:
        is_val = int.from_bytes(text_hash(ex["messages"][0]["content"]).to_bytes(8, "little")[:4], "little") % 10000 < cfg["val_fraction"] * 10000
        (val if is_val and ex["source"] != "seed" else train).append(ex)
    out = resolve(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    for name, data in (("train", train), ("val", val)):
        with open(out / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for ex in data:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    print("\n=== final dataset ===")
    by = defaultdict(Counter)
    for ex in train:
        by[ex["lang"]][ex["source"]] += 1
    for lang, c in by.items():
        print(f"{lang:9} {sum(c.values()):7}  " + ", ".join(f"{s}:{n}" for s, n in c.most_common()))
    toks = sum(ex["tokens"] for ex in train)
    print(f"train {len(train):,} examples ({toks / 1e6:.1f}M tokens) | val {len(val):,} | saved to {out}")
    (out / "stats.json").write_text(json.dumps({"sources": report, "train": len(train), "val": len(val), "tokens": toks}, indent=1))


if __name__ == "__main__":
    main()
