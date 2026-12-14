#!/usr/bin/env python
"""End-to-end test of stage 2 on tiny fake data + a tiny model (CPU, ~1-2 min).
Checks: training runs, loss goes down, checkpoint resume works, benchmark mode works,
HF export matches our model exactly, text generation works.

  python scripts/smoke_test_train.py
"""
import csv, subprocess, sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import smoke_test  # stage-1 smoke test: builds fake data + tokenizer + bins


def run(*args):
    r = subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True)
    print(r.stdout[-1500:])
    if r.returncode:
        print(r.stderr[-3000:])
        sys.exit(f"FAILED: {' '.join(map(str, args))}")
    return r.stdout


def main():
    tmp = smoke_test.main()
    data_cfg = tmp / "smoke.yaml"
    tcfg = {
        "run_name": "smoke", "data_config": str(data_cfg), "out_dir": str(tmp / "runs"),
        "model": {"dim": 64, "n_layers": 2, "n_heads": 4, "hidden_dim": 128, "max_seq_len": 64, "norm_eps": 1e-5},
        "train": {"max_tokens": 40960, "tokens_per_step": 2048, "micro_batch": 8, "lr": 3e-3, "min_lr": 3e-4,
                  "warmup_steps": 3, "weight_decay": 0.1, "betas": [0.9, 0.95], "grad_clip": 1.0,
                  "dtype": "float32", "compile": False, "seed": 1, "eval_interval": 5, "eval_batches": 3,
                  "log_interval": 1},
        "sample_prompts": ["Once upon a time", "भारत एक", "def f(x):\n", "<|user|>hi<|end|><|assistant|>"],
    }
    tpath = tmp / "train_smoke.yaml"
    tpath.write_text(yaml.safe_dump(tcfg, allow_unicode=True), encoding="utf-8")
    S = ROOT / "scripts"
    print("\n=== 06_train: first 10 steps ===")
    run(S / "06_train.py", "--config", tpath, "--device", "cpu", "--max-steps", 10)
    print("\n=== 06_train: resume to step 20 ===")
    out = run(S / "06_train.py", "--config", tpath, "--device", "cpu", "--max-steps", 20)
    assert "resumed from step 10" in out, "resume did not work"
    rows = list(csv.DictReader(open(tmp / "runs" / "smoke" / "train_log.csv", encoding="utf-8")))
    first, last = float(rows[0]["loss"]), float(rows[-1]["loss"])
    print(f"loss first={first:.3f} last={last:.3f}")
    assert last < first - 0.3, "loss did not go down"
    assert [r["step"] for r in rows] == [str(i) for i in range(1, 21)], "steps not contiguous across resume"
    print("\n=== benchmark mode ===")
    out = run(S / "06_train.py", "--config", tpath, "--device", "cpu", "--benchmark")
    assert "BENCHMARK" in out
    print("\n=== export_hf ===")
    out = run(S / "export_hf.py", "--run", tmp / "runs" / "smoke", "--config", data_cfg)
    assert "exported to" in out
    assert (tmp / "runs" / "smoke" / "hf_best" / "model.safetensors").exists()
    print("\n=== generate ===")
    run(S / "generate.py", "--ckpt", tmp / "runs" / "smoke" / "ckpt_best.pt", "--config", data_cfg,
        "--prompt", "भारत एक", "--max-new", 10)
    print("\nSTAGE 2 SMOKE TEST PASSED  (temp dir:", tmp, ")")


if __name__ == "__main__":
    main()
