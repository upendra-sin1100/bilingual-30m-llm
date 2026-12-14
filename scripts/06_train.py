#!/usr/bin/env python
"""Pretrain the ~30M model on the tokenized mix.

  python scripts/06_train.py --benchmark          # 1-2 min: speed, GPU memory, estimated total time
  python scripts/06_train.py                      # train (auto-resumes from runs/<name>/ckpt_last.pt)
  python scripts/06_train.py --fresh              # ignore existing checkpoint, start over
Ctrl+C is safe: a checkpoint is written before exiting.
"""
import argparse, csv, math, os, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from src.common import END, EOS, load_cfg, resolve
from src.data import MixBatcher
from src.model import LlamaLM, ModelConfig, generate


def get_lr(step, tc, max_steps):
    if step < tc["warmup_steps"]:
        return tc["lr"] * (step + 1) / tc["warmup_steps"]
    prog = min(1.0, (step - tc["warmup_steps"]) / max(1, max_steps - tc["warmup_steps"]))
    return tc["min_lr"] + 0.5 * (1 + math.cos(math.pi * prog)) * (tc["lr"] - tc["min_lr"])


def save_atomic(obj, path):
    tmp = str(path) + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def append_csv(path, header, row):
    new = not Path(path).exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(header)
        w.writerow(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train.yaml")
    ap.add_argument("--benchmark", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--max-steps", type=int, default=None, help="override (for tests)")
    a = ap.parse_args()

    cfg = load_cfg(a.config)
    dcfg = load_cfg(cfg["data_config"])
    tc, seq = cfg["train"], cfg["model"]["max_seq_len"]
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = dev == "cuda" and tc["dtype"] == "bfloat16"
    amp = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if use_amp else (lambda: torch.autocast("cpu", enabled=False))
    torch.manual_seed(tc["seed"])
    if dev == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    tok = Tokenizer.from_file(str(resolve(dcfg["paths"]["tokenizer"]) / "tokenizer.json"))
    V = tok.get_vocab_size()
    eos_id, end_id = tok.token_to_id(EOS), tok.token_to_id(END)
    mc = ModelConfig(vocab_size=V, **cfg["model"])
    raw = LlamaLM(mc).to(dev)
    print(f"device={dev} amp_bf16={use_amp} | params={raw.num_params() / 1e6:.2f}M | vocab={V}")
    model = torch.compile(raw) if (tc["compile"] and dev == "cuda") else raw

    decay = [p for p in raw.parameters() if p.dim() >= 2]
    nodecay = [p for p in raw.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": tc["weight_decay"]}, {"params": nodecay, "weight_decay": 0.0}],
        lr=tc["lr"], betas=tuple(tc["betas"]), fused=(dev == "cuda"))

    run_dir = resolve(cfg["out_dir"]) / cfg["run_name"]
    ck_last, ck_best = run_dir / "ckpt_last.pt", run_dir / "ckpt_best.pt"
    step, tokens_seen, best_val = 0, 0, float("inf")
    if not a.benchmark:
        run_dir.mkdir(parents=True, exist_ok=True)
        if ck_last.exists() and not a.fresh:
            ck = torch.load(ck_last, map_location=dev, weights_only=False)
            assert ck["model_cfg"] == mc.to_dict(), "model config changed since checkpoint; use --fresh"
            raw.load_state_dict(ck["model"])
            opt.load_state_dict(ck["opt"])
            step, tokens_seen, best_val = ck["step"], ck["tokens_seen"], ck["best_val"]
            print(f"resumed from step {step} ({tokens_seen / 1e6:.0f}M tokens)")

    mix = dcfg["target_mix"]
    train_b = MixBatcher(resolve(dcfg["paths"]["bin"]), mix, seq, "train")
    val_b = MixBatcher(resolve(dcfg["paths"]["bin"]), mix, seq, "val")

    # ---- pick a micro-batch that fits in GPU memory
    mb = tc["micro_batch"]
    if dev == "cuda":
        while True:
            try:
                x = torch.randint(0, V, (mb, seq), device=dev)
                with amp():
                    loss = F.cross_entropy(model(x).float().view(-1, V), x.view(-1))
                loss.backward()
                opt.zero_grad(set_to_none=True)
                break
            except torch.cuda.OutOfMemoryError:
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                mb //= 2
                print(f"out of memory -> micro_batch={mb}")
                assert mb >= 1, "even micro_batch=1 does not fit"
    accum = tc["tokens_per_step"] // (mb * seq)
    assert accum * mb * seq == tc["tokens_per_step"], "tokens_per_step must be divisible by micro_batch*seq_len"
    max_steps = a.max_steps or math.ceil(tc["max_tokens"] / tc["tokens_per_step"])
    print(f"micro_batch={mb} x accum={accum} -> {tc['tokens_per_step']:,} tokens/step | max_steps={max_steps}")

    @torch.no_grad()
    def evaluate():
        raw.eval()
        out = {}
        for d in val_b.domains:
            rng = np.random.default_rng(1234)
            tot = 0.0
            for _ in range(tc["eval_batches"]):
                x, y = val_b.batch(16, rng, domain=d)
                x, y = x.to(dev), y.to(dev)
                with amp():
                    tot += F.cross_entropy(model(x).float().view(-1, V), y.view(-1)).item()
            out[d] = tot / tc["eval_batches"]
        w = {d: mix[d] for d in out}
        out["avg"] = sum(out[d] * w[d] for d in w) / sum(w.values())
        raw.train()
        return out

    def write_samples():
        raw.eval()
        lines = [f"\n===== step {step} ({tokens_seen / 1e6:.0f}M tokens) ====="]
        for p in cfg["sample_prompts"]:
            with amp():
                ids = generate(raw, tok.encode(p).ids, max_new=80, stop_ids=(eos_id, end_id), device=dev)
            lines.append(f"--- {p!r}\n{tok.decode(ids, skip_special_tokens=False)}")
        raw.train()
        txt = "\n".join(lines)
        with open(run_dir / "samples.txt", "a", encoding="utf-8") as f:
            f.write(txt + "\n")
        print(txt)

    def checkpoint():
        save_atomic({"model": raw.state_dict(), "opt": opt.state_dict(), "step": step, "tokens_seen": tokens_seen,
                     "best_val": best_val, "model_cfg": mc.to_dict()}, ck_last)

    raw.train()
    step_times, t_win, win_steps = [], time.time(), 0
    if a.benchmark:
        max_steps = step + 12
    try:
        while step < max_steps:
            t_step = time.time()
            lr = get_lr(step, tc, max_steps if not a.benchmark else 10**6)
            for g in opt.param_groups:
                g["lr"] = lr
            rng = np.random.default_rng([tc["seed"], step])   # resume-safe, reproducible data order
            opt.zero_grad(set_to_none=True)
            loss_sum = torch.zeros((), device=dev)
            for _ in range(accum):
                x, y = train_b.batch(mb, rng)
                x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
                with amp():
                    logits = model(x)
                loss = F.cross_entropy(logits.float().view(-1, V), y.view(-1))
                (loss / accum).backward()
                loss_sum += loss.detach() / accum
            gnorm = torch.nn.utils.clip_grad_norm_(raw.parameters(), tc["grad_clip"])
            if not torch.isfinite(gnorm):
                print(f"step {step}: non-finite grad norm, skipping update")
                opt.zero_grad(set_to_none=True)
            else:
                opt.step()
            step += 1
            tokens_seen += tc["tokens_per_step"]
            win_steps += 1
            if dev == "cuda":
                torch.cuda.synchronize()
            step_times.append(time.time() - t_step)

            if step % tc["log_interval"] == 0 or a.benchmark:
                dt = time.time() - t_win
                tps = win_steps * tc["tokens_per_step"] / dt
                eta_h = (max_steps - step) * tc["tokens_per_step"] / tps / 3600
                print(f"step {step}/{max_steps} | loss {loss_sum.item():.4f} | lr {lr:.2e} | gnorm {float(gnorm):.2f} "
                      f"| {tps / 1000:.1f}k tok/s | eta {eta_h:.2f} h", flush=True)
                if not a.benchmark:
                    append_csv(run_dir / "train_log.csv", ["step", "tokens", "loss", "lr", "gnorm", "tok_s"],
                               [step, tokens_seen, f"{loss_sum.item():.5f}", f"{lr:.3e}", f"{float(gnorm):.3f}", f"{tps:.0f}"])
                t_win, win_steps = time.time(), 0

            if not a.benchmark and (step % tc["eval_interval"] == 0 or step == max_steps):
                ev = evaluate()
                print("VAL " + " | ".join(f"{k} {v:.4f}" for k, v in ev.items()), flush=True)
                append_csv(run_dir / "eval_log.csv", ["step", "tokens"] + list(ev), [step, tokens_seen] + [f"{v:.5f}" for v in ev.values()])
                if ev["avg"] < best_val:
                    best_val = ev["avg"]
                    save_atomic({"model": raw.state_dict(), "model_cfg": mc.to_dict(), "step": step, "val": ev}, ck_best)
                checkpoint()
                write_samples()
    except KeyboardInterrupt:
        print("\nInterrupted.")
        if not a.benchmark:
            checkpoint()
            print(f"checkpoint saved at step {step}; re-run the same command to resume.")
        return

    if a.benchmark:
        t = step_times[4:] or step_times
        tps = tc["tokens_per_step"] / (sum(t) / len(t))
        hours = tc["max_tokens"] / tps / 3600
        print(f"\nBENCHMARK: {tps / 1000:.1f}k tokens/s | micro_batch={mb}"
              + (f" | peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB" if dev == "cuda" else ""))
        print(f"Estimated time for max_tokens={tc['max_tokens']:,}: {hours:.1f} hours "
              f"(change train.max_tokens in configs/train.yaml to shorten/lengthen)")
        return
    checkpoint()
    print(f"\nDone. best val avg {best_val:.4f}. Next: python scripts/export_hf.py --run {run_dir}")


if __name__ == "__main__":
    main()
