#!/usr/bin/env python
"""Tokenize all finished sources into uint16 .bin files, one train + one val file per domain.

  data/bin/train_<domain>.bin, val_<domain>.bin, meta.json
Every document ends with <|endoftext|>. Stage 2 samples domains by target_mix.
"""
import argparse, hashlib, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tokenizers import Tokenizer
from tqdm import tqdm
from src.common import EOS, available_sources, domains, iter_jsonl_dir, load_cfg, resolve, source_dir

BATCH = 2000


def is_val(text: str, frac: float) -> bool:
    return int.from_bytes(hashlib.md5(text.encode("utf-8")).digest()[8:12], "little") % 100000 < frac * 100000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    tok = Tokenizer.from_file(str(resolve(cfg["paths"]["tokenizer"]) / "tokenizer.json"))
    assert tok.get_vocab_size() < 65536, "uint16 storage needs vocab < 65536"
    eos = tok.token_to_id(EOS)
    out = resolve(cfg["paths"]["bin"])
    out.mkdir(parents=True, exist_ok=True)
    frac = cfg["val_fraction"]
    meta = {"vocab_size": tok.get_vocab_size(), "dtype": "uint16", "eos_id": eos, "domains": {}}

    for d in domains(cfg):
        srcs = available_sources(cfg, d)
        if not srcs:
            print(f"[{d}] no data, skipping")
            continue
        counts = {"train": 0, "val": 0}
        fh = {k: open(out / f"{k}_{d}.bin", "wb") for k in counts}
        buf = []

        def flush():
            if not buf:
                return
            for text, enc in zip(buf, tok.encode_batch(buf, add_special_tokens=False)):
                split = "val" if is_val(text, frac) else "train"
                arr = np.array(enc.ids + [eos], dtype=np.uint16)
                fh[split].write(arr.tobytes())
                counts[split] += len(arr)
            buf.clear()

        for s in srcs:
            for text in tqdm(iter_jsonl_dir(source_dir(cfg, s["name"])), desc=f"{d}/{s['name']}"):
                buf.append(text)
                if len(buf) >= BATCH:
                    flush()
        flush()
        for f in fh.values():
            f.close()
        meta["domains"][d] = {"train_tokens": counts["train"], "val_tokens": counts["val"]}
        if counts["val"] < 200_000:
            print(f"  note: [{d}] only {counts['val']:,} val tokens (raise val_fraction for a steadier val loss)")

    total = sum(v["train_tokens"] for v in meta["domains"].values())
    print("\ndomain      train tokens   actual share   target share")
    for d, v in meta["domains"].items():
        print(f"{d:10} {v['train_tokens']:>13,} {v['train_tokens'] / max(1, total):>12.1%} {cfg['target_mix'][d]:>13.0%}")
    print(f"total train tokens: {total:,}")
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("wrote", out / "meta.json", "\nStage 1 done. Share the tokenizer report + this table before stage 2.")


if __name__ == "__main__":
    main()
