#!/usr/bin/env python
"""How much adult content is in the ALREADY downloaded raw data? Prints counts only.

  python scripts/audit_blocklist.py
  python scripts/audit_blocklist.py --sources hi_fineweb2,fineweb_edu --max-docs 100000
"""
import argparse, itertools, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.blocklist import adult_reason, is_adult_roman
from src.common import iter_jsonl_dir, load_cfg, source_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--sources", default="hi_fineweb2,hi_sangraha,hi_wiki,hinglish_translit,fineweb_edu")
    ap.add_argument("--max-docs", type=int, default=50000)
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    print(f"{'source':20} {'docs':>8} {'hard':>8} {'soft':>8} {'flagged %':>10}")
    for name in a.sources.split(","):
        d = source_dir(cfg, name)
        if not (d / "_DONE").exists():
            print(f"{name:20} (not downloaded)")
            continue
        n = hard = soft = 0
        for t in itertools.islice(iter_jsonl_dir(d), a.max_docs):
            n += 1
            r = adult_reason(t)
            if r is None and name == "hinglish_translit" and is_adult_roman(t):
                r = "hard"
            hard += r == "hard"
            soft += r == "soft"
        print(f"{name:20} {n:8} {hard:8} {soft:8} {100 * (hard + soft) / max(1, n):9.1f}%")


if __name__ == "__main__":
    main()
