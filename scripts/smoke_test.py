#!/usr/bin/env python
"""End-to-end test of stage 1 on tiny fake local data (no internet needed, ~1 min).

  python scripts/smoke_test.py
"""
import json, random, subprocess, sys, tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
rng = random.Random(0)

EN = "the cat dog boy girl sun moon ran jumped played happy small big green river tree house and but then was very".split()
HI = ("मुझे भारत बहुत अच्छा लगता है हम सब मिलकर काम करते हैं आज मौसम सुहावना है किताब पढ़ना ज़रूरी है "
      "बच्चे स्कूल जा रहे हैं वह घर पर नहीं था पानी पीना सेहत के लिए अच्छा होता है कमज़ोर लड़का समझदार बन गया").split()


def sent(words, lo, hi, end):
    return " ".join(rng.choice(words) for _ in range(rng.randint(lo, hi))) + end


def en_doc():
    return " ".join(sent(EN, 6, 12, ".").capitalize() for _ in range(rng.randint(5, 9)))


def hi_doc():
    return " ".join(sent(HI, 6, 12, "।") for _ in range(rng.randint(5, 9)))


def py_doc():
    n = rng.randint(1, 99)
    k = rng.randint(1, 10**9)  # keeps docs unique so dedupe doesn't drop them
    return (f"# id {k}\ndef f{n}(x, y):\n    total = 0\n    for i in range(x):\n        if i % {n % 7 + 2} == 0:\n"
            f"            total += i * y\n    return total\n\nprint(f{n}({n}, 3))\n")


def write(path, docs):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for d in docs:
            f.write(json.dumps({"text": d}, ensure_ascii=False) + "\n")


def main():
    tmp = Path(tempfile.mkdtemp(prefix="smoke_"))
    fx = tmp / "fixtures"
    write(fx / "en.jsonl", [en_doc() for _ in range(1500)] + ["Short."])
    write(fx / "hi.jsonl", [hi_doc() for _ in range(1500)] + [hi_doc() + " यह पोर्न साइट है।" for _ in range(10)])
    write(fx / "py.jsonl", [py_doc() for _ in range(800)] + ["print 'python2 syntax'  # should be filtered\n" * 5])
    cfg = {
        "seed": 1,
        "paths": {"raw": str(tmp / "raw"), "bin": str(tmp / "bin"), "tokenizer": str(tmp / "tok")},
        "vocab_size": 600, "seq_len": 128,
        "target_mix": {"en": 0.4, "hi": 0.3, "hinglish": 0.1, "code": 0.2},
        "tokenizer_train": {"total_chars": 400000, "mix": {"en": 0.3, "hi": 0.35, "hinglish": 0.1, "code": 0.25},
                            "max_doc_chars": 2000},
        "val_fraction": 0.02,
        "hinglish": {"name": "hinglish_translit", "from": ["hi_local"], "max_chars": 200000, "truncate_chars": 1000,
                     "variant_prob": 0.35, "lowercase_prob": 0.5},
        "sources": [
            {"name": "en_local", "domain": "en", "local": str(fx / "en.jsonl"), "max_chars": 10**8,
             "filters": {"min_chars": 50, "latin_min_ratio": 0.95}},
            {"name": "hi_local", "domain": "hi", "local": str(fx / "hi.jsonl"), "max_chars": 10**8,
             "filters": {"min_chars": 50, "devanagari_min_ratio": 0.7, "adult_filter": True}},
            {"name": "py_local", "domain": "code", "local": str(fx / "py.jsonl"), "max_chars": 10**8,
             "filters": {"min_chars": 50, "python_syntax": True}},
            {"name": "hinglish_translit", "domain": "hinglish", "generated": True},
        ],
    }
    cfg_path = tmp / "smoke.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    for s in ["01_download_data", "02_make_hinglish", "03_train_tokenizer", "04_tokenizer_report", "05_tokenize_to_bin"]:
        print(f"\n=== {s} ===", flush=True)
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / f"{s}.py"), "--config", str(cfg_path)])
        if r.returncode:
            sys.exit(f"SMOKE TEST FAILED at {s}")
    # checks
    import numpy as np
    meta = json.loads((tmp / "bin" / "meta.json").read_text())
    for d, v in meta["domains"].items():
        assert v["train_tokens"] > 0, d
    arr = np.fromfile(tmp / "bin" / "train_code.bin", dtype=np.uint16)
    assert arr.max() < meta["vocab_size"]
    kept = sum(1 for _ in open(next((tmp / "raw" / "py_local").glob("part-*.jsonl"), None), encoding="utf-8"))
    assert kept == 800, f"python2 snippet should have been filtered, kept={kept}"
    kept_hi = sum(1 for p in (tmp / "raw" / "hi_local").glob("part-*.jsonl") for _ in open(p, encoding="utf-8"))
    assert kept_hi == 1500, f"adult docs should be filtered, kept={kept_hi}"
    print("\nSMOKE TEST PASSED  (temp dir:", tmp, ")")
    return tmp


if __name__ == "__main__":
    main()
