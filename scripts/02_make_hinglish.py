#!/usr/bin/env python
"""Create Roman-script Hindi (Hinglish-style) text by transliterating cleaned Hindi docs.

Run after the Hindi sources are downloaded. Output: data/raw/hinglish_translit/
"""
import argparse, json, random, shutil, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tqdm import tqdm
from src.common import ShardWriter, iter_jsonl_dir, load_cfg, source_dir
from src.blocklist import is_adult_roman
from src.hinglish import devanagari_to_hinglish


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    h = cfg["hinglish"]
    rng = random.Random(cfg["seed"])
    out_dir = source_dir(cfg, h["name"])
    if out_dir.exists():
        shutil.rmtree(out_dir)
    srcs = [s for s in h["from"] if (source_dir(cfg, s) / "_DONE").exists()]
    if not srcs:
        sys.exit("No finished Hindi sources found. Run 01_download_data.py first.")
    per_src = h["max_chars"] // len(srcs)
    writer = ShardWriter(out_dir)
    dropped = 0
    for s in srcs:
        got = 0
        for text in tqdm(iter_jsonl_dir(source_dir(cfg, s)), desc=s):
            text = text[: h.get("truncate_chars", 4000)]
            if len(text) == h.get("truncate_chars", 4000) and "\n" in text[len(text) // 2:]:
                text = text[: text.rfind("\n")]   # cut at a paragraph boundary
            out = devanagari_to_hinglish(text, rng, h["variant_prob"], h["lowercase_prob"])
            if not out.strip():
                continue
            if is_adult_roman(out):   # safety net on the Roman output
                dropped += 1
                continue
            writer.write(out)
            got += len(out)
            if got >= per_src:
                break
        print(f"[{s}] -> {got:,} chars")
    writer.close()
    stats = {"docs_kept": writer.docs, "chars": writer.total_chars, "from": srcs}
    (out_dir / "_DONE").write_text(json.dumps(stats), encoding="utf-8")
    print(f"[{h['name']}] {stats} | dropped by Roman safety net: {dropped}")
    docs = list(__import__("itertools").islice(iter_jsonl_dir(out_dir), 2000))
    for d in rng.sample(docs, min(3, len(docs))):
        print("--- sample ---\n", d[:300])


if __name__ == "__main__":
    main()
