#!/usr/bin/env python
"""SFT: full fine-tune of the pretrained model on data/sft/train.jsonl, loss on assistant tokens only.

  python scripts/08_sft.py --max-steps 20      # quick test
  python scripts/08_sft.py                     # full run
"""
import argparse, json, math, random, time
from pathlib import Path

import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="runs/bilingual-30m-v1/hf_best")
ap.add_argument("--data", default="data/sft")
ap.add_argument("--out", default="runs/sft-v1")
ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--micro-batch", type=int, default=16)
ap.add_argument("--accum", type=int, default=2)
ap.add_argument("--max-len", type=int, default=512)
ap.add_argument("--max-steps", type=int, default=0)
ap.add_argument("--eval-every", type=int, default=500)
a = ap.parse_args()

random.seed(0)
torch.manual_seed(0)
dev = "cuda" if torch.cuda.is_available() else "cpu"
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)

tok = Tokenizer.from_file(str(Path(a.base) / "tokenizer.json"))
ids = {t: tok.token_to_id(t) for t in ("<|user|>", "<|assistant|>", "<|end|>")}
assert all(v is not None for v in ids.values()), f"missing special tokens: {ids}"
END = ids["<|end|>"]


def encode(msgs):
    x, y = [], []
    for m in msgs:
        if m["role"] == "user":
            t = tok.encode("<|user|>" + m["content"] + "<|end|>").ids
            x += t; y += [-100] * len(t)
        else:
            head = tok.encode("<|assistant|>").ids
            body = tok.encode(m["content"] + "<|end|>").ids
            x += head + body; y += [-100] * len(head) + body
    return x[: a.max_len], y[: a.max_len]


def load(path):
    rows = []
    for line in open(path, encoding="utf-8"):
        x, y = encode(json.loads(line)["messages"])
        if any(v != -100 for v in y):
            rows.append((x, y))
    return rows


train, val = load(Path(a.data) / "train.jsonl"), load(Path(a.data) / "val.jsonl")
print(f"train {len(train):,} | val {len(val):,} | device {dev}")


def collate(batch):
    n = max(len(x) for x, _ in batch)
    X = torch.full((len(batch), n), END, dtype=torch.long)
    Y = torch.full((len(batch), n), -100, dtype=torch.long)
    M = torch.zeros((len(batch), n), dtype=torch.long)
    for i, (x, y) in enumerate(batch):
        X[i, : len(x)] = torch.tensor(x); Y[i, : len(y)] = torch.tensor(y); M[i, : len(x)] = 1
    return X.to(dev), Y.to(dev), M.to(dev)


model = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.float32, attn_implementation="sdpa").to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
eff = a.micro_batch * a.accum
steps_per_epoch = len(train) // eff
total = a.max_steps or steps_per_epoch * a.epochs
warm = min(100, total // 10)


def lr_at(s):
    if s < warm:
        return a.lr * (s + 1) / warm
    p = (s - warm) / max(1, total - warm)
    return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))


@torch.no_grad()
def val_loss():
    model.eval()
    tot, n = 0.0, 0
    for i in range(0, len(val), 32):
        X, Y, M = collate(val[i:i + 32])
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            logits = model(input_ids=X, attention_mask=M).logits
        l = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)).float(), Y[:, 1:].reshape(-1), ignore_index=-100, reduction="sum")
        tot += l.item(); n += (Y[:, 1:] != -100).sum().item()
    model.train()
    return tot / max(1, n)


PROMPTS = ["नमस्ते, आप कैसे हैं?", "Who are you?", "Upendra Singh Tomar kaun hai?", "Tum kaun ho?",
           "Write a Python function to check if a number is prime.", "What is the capital of India?",
           "भारत की राजधानी क्या है?", "Mujhe ek chhoti si kahani sunao."]


@torch.no_grad()
def samples(step):
    model.eval()
    lines = [f"===== step {step} ====="]
    for p in PROMPTS:
        ids_ = torch.tensor([tok.encode(f"<|user|>{p}<|end|><|assistant|>").ids], device=dev)
        o = model.generate(ids_, max_new_tokens=150, do_sample=True, temperature=0.7, top_k=40, repetition_penalty=1.1,
                           eos_token_id=END, pad_token_id=END)
        lines += [f"--- {p}", tok.decode(o[0, ids_.size(1):].tolist(), skip_special_tokens=False)]
    model.train()
    text = "\n".join(lines)
    print(text)
    with open(out / "samples.txt", "a", encoding="utf-8") as f:
        f.write(text + "\n\n")


best, step, t0 = float("inf"), 0, time.time()
log = open(out / "sft_log.csv", "a", encoding="utf-8")
model.train()
done = False
for ep in range(a.epochs):
    order = list(range(len(train)))
    random.shuffle(order)
    for b in range(steps_per_epoch):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        loss_sum = 0.0
        for k in range(a.accum):
            idx = order[(b * a.accum + k) * a.micro_batch:(b * a.accum + k + 1) * a.micro_batch]
            X, Y, M = collate([train[i] for i in idx])
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                logits = model(input_ids=X, attention_mask=M).logits
            loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)).float(), Y[:, 1:].reshape(-1), ignore_index=-100)
            (loss / a.accum).backward()
            loss_sum += loss.item() / a.accum
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        step += 1
        if step % 20 == 0:
            el = time.time() - t0
            print(f"ep {ep + 1} step {step}/{total} | loss {loss_sum:.4f} | lr {lr_at(step):.2e} | gnorm {gn:.2f} | eta {el / step * (total - step) / 3600:.2f} h")
        if step % a.eval_every == 0 or step == total:
            vl = val_loss()
            print(f"VAL loss {vl:.4f} (best {min(best, vl):.4f})")
            log.write(f"{step},{loss_sum:.4f},{vl:.4f}\n"); log.flush()
            samples(step)
            if vl < best:
                best = vl
                model.save_pretrained(out / "hf_sft_best")
                print("saved hf_sft_best")
        if step >= total:
            done = True
            break
    if done:
        break

model.save_pretrained(out / "hf_sft_last")
Path(a.base, "tokenizer.json")
import shutil
for d in ("hf_sft_best", "hf_sft_last"):
    if (out / d).exists():
        for f in ("tokenizer.json", "tokenizer_config.json"):
            shutil.copy(Path(a.base) / f, out / d / f)
print(f"Done. best val loss {best:.4f}. Models in {out}")