#!/usr/bin/env python
"""Stream each source from Hugging Face, clean + filter + dedupe, write jsonl shards.

  python scripts/01_download_data.py                      # all sources
  python scripts/01_download_data.py --only tinystories,hi_wiki
  python scripts/01_download_data.py --force              # redo finished sources

Each finished source gets a _DONE marker, so re-running skips it. If a source was
interrupted, it is restarted from scratch (partial files are removed).
Gated datasets: run `huggingface-cli login` first.
"""
import argparse, glob, json, shutil, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tqdm import tqdm
from src.common import (ShardWriter, clean_text, load_cfg, make_filter, resolve,
                        source_dir, text_hash)


def open_stream(src, seed):
    if "local" in src:  # local jsonl files (used by the smoke test or your own data)
        def gen():
            for f in sorted(glob.glob(str(resolve(src["local"])))):
                with open(f, encoding="utf-8") as fh:
                    for line in fh:
                        yield json.loads(line)
        return gen()
    from datasets import load_dataset
    hf = src["hf"]
    ds = load_dataset(hf["path"], name=hf.get("name"), data_dir=hf.get("data_dir"),
                      split=hf.get("split", "train"), streaming=True)
    buf = src.get("shuffle_buffer", 10000)
    if buf:
        ds = ds.shuffle(seed=seed, buffer_size=buf)
    return ds


def run_source(src, cfg):
    out_dir = source_dir(cfg, src["name"])
    if out_dir.exists():
        shutil.rmtree(out_dir)
    flt = make_filter(src.get("filters"))
    field = src.get("text_field", "text")
    writer = ShardWriter(out_dir)
    seen, docs_seen, t0 = set(), 0, time.time()
    pbar = tqdm(total=src["max_chars"], unit="ch", unit_scale=True, desc=src["name"])
    for ex in open_stream(src, cfg["seed"]):
        docs_seen += 1
        t = ex.get(field)
        if not isinstance(t, str):
            continue
        t = clean_text(t)
        if not flt(t):
            continue
        h = text_hash(t)
        if h in seen:
            continue
        seen.add(h)
        writer.write(t)
        pbar.update(len(t))
        if writer.total_chars >= src["max_chars"]:
            break
    pbar.close()
    writer.close()
    stats = {"docs_seen": docs_seen, "docs_kept": writer.docs, "chars": writer.total_chars,
             "seconds": round(time.time() - t0)}
    (out_dir / "_DONE").write_text(json.dumps(stats), encoding="utf-8")
    print(f"[{src['name']}] {stats}")
    if writer.total_chars < 0.5 * src["max_chars"]:
        print(f"  WARNING: only got {writer.total_chars:,} of {src['max_chars']:,} chars "
              f"(source ran out or filters are strict).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--only", default="", help="comma-separated source names")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    only = {x for x in a.only.split(",") if x}
    failed = []
    for src in cfg["sources"]:
        if src.get("generated") or (only and src["name"] not in only):
            continue
        if (source_dir(cfg, src["name"]) / "_DONE").exists() and not a.force:
            print(f"[{src['name']}] already done, skipping (use --force to redo)")
            continue
        try:
            run_source(src, cfg)
        except KeyboardInterrupt:
            raise
        except Exception as e:  # keep going so one bad dataset name doesn't kill the run
            print(f"[{src['name']}] FAILED: {type(e).__name__}: {e}")
            failed.append(src["name"])
    if failed:
        print("\nFailed sources:", ", ".join(failed))
        print("Check the dataset name/config in configs/data.yaml, or run `huggingface-cli login` for gated sets.")
        sys.exit(1)


if __name__ == "__main__":
    main()
