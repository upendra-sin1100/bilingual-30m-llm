#!/usr/bin/env python
"""Short identity pass: SFT from hf_sft_best on the corrected seed (heavily repeated) + regular examples."""
import argparse, json, math, random, shutil, time
from pathlib import Path

import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="runs/sft-v1/hf_sft_best")
ap.add_argument("--seed-dir", default="data/sft_seed")
ap.add_argument("--regular", default="data/sft/train.jsonl")
ap.add_argument("--out", default="runs/identity-v1")
ap.add_argument("--repeat", type=int, default=20)
ap.add_argument("--n-regular", type=int, default=6000)
ap.add_argument("--lr", type=float, default=3e-5)
ap.add_argument("--micro-batch", type=int, default=16)
ap.add_argument("--max-len", type=int, default=512)
a = ap.parse_args()

random.seed(1); torch.manual_seed(1)
dev = "cuda" if torch.cuda.is_available() else "cpu"
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
tok = Tokenizer.from_file(str(Path(a.base) / "tokenizer.json"))
END = tok.token_to_id("<|end|>")

# extra rephrasings (same answers as the seed, different wording)
EXTRA = {
    "en": {"id": ["Who made you?", "Who created you?", "Who built you?", "Who trained you?", "Tell me about yourself.", "What is your name?", "Which model are you?"]},
    "hinglish": {"id": ["Tumhe kisne banaya?", "Tumhe kisne banaya hai?", "Tumhara creator kaun hai?", "Apne bare mein batao.", "Tum kya ho?"]},
    "hi": {"id": ["तुम्हें किसने बनाया?", "आपको किसने बनाया?", "आपका निर्माता कौन है?", "अपने बारे में बताइए।", "तुम कौन हो?"]},
}


def enc(msgs):
    x, y = [], []
    for m in msgs:
        if m["role"] == "user":
            t = tok.encode("<|user|>" + m["content"] + "<|end|>").ids
            x += t; y += [-100] * len(t)
        else:
            h = tok.encode("<|assistant|>").ids
            b = tok.encode(m["content"] + "<|end|>").ids
            x += h + b; y += [-100] * len(h) + b
    return x[: a.max_len], y[: a.max_len]


seed = []
for f in sorted(Path(a.seed_dir).glob("*.jsonl")):
    seed += [json.loads(l) for l in open(f, encoding="utf-8")]
canon = {}
for e in seed:
    if e.get("kind") == "identity" and e["messages"][0]["content"] in ("Who are you?", "आप कौन हैं?", "Tum kaun ho?"):
        canon[e["lang"]] = e["messages"][1]["content"]
extra = []
for lang, d in EXTRA.items():
    if lang in canon:
        for q in d["id"]:
            extra.append({"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": canon[lang]}]})
print(f"seed {len(seed)} + extra rephrasings {len(extra)}; canonical answers for {sorted(canon)}")

reg = [json.loads(l) for l in open(a.regular, encoding="utf-8")]
random.shuffle(reg)
rows = [enc(e["messages"]) for e in (seed + extra) * a.repeat] + [enc(e["messages"]) for e in reg[: a.n_regular]]
rows = [r for r in rows if any(v != -100 for v in r[1])]
random.shuffle(rows)
print(f"training rows: {len(rows):,}")

model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.float32, attn_implementation="sdpa").to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
steps = len(rows) // a.micro_batch
warm = max(1, steps // 20)
model.train()
t0 = time.time()
for s in range(steps):
    lr = a.lr * (s + 1) / warm if s < warm else a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    for g in opt.param_groups:
        g["lr"] = lr
    b = rows[s * a.micro_batch:(s + 1) * a.micro_batch]
    n = max(len(x) for x, _ in b)
    X = torch.full((len(b), n), END); Y = torch.full((len(b), n), -100); M = torch.zeros((len(b), n), dtype=torch.long)
    for i, (x, y) in enumerate(b):
        X[i, :len(x)] = torch.tensor(x); Y[i, :len(y)] = torch.tensor(y); M[i, :len(x)] = 1
    X, Y, M = X.to(dev), Y.to(dev), M.to(dev)
    with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
        logits = model(input_ids=X, attention_mask=M).logits
    loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)).float(), Y[:, 1:].reshape(-1), ignore_index=-100)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); opt.zero_grad(set_to_none=True)
    if (s + 1) % 20 == 0:
        print(f"step {s + 1}/{steps} | loss {loss.item():.4f} | eta {(time.time() - t0) / (s + 1) * (steps - s - 1) / 60:.1f} min")

model.save_pretrained(out / "hf_identity")
for f in ("tokenizer.json", "tokenizer_config.json"):
    shutil.copy(Path(a.base) / f, out / "hf_identity" / f)

# test: 12 questions (some NOT in the seed), 3 samples each, low temperature
TESTS = ["Who are you?", "Who made you?", "What is your name?", "Tell me about Upendra Singh Tomar.", "What is Upendra studying?",
         "Which projects has Upendra built?", "Who is Ujjwal Kushwah?", "Tum kaun ho?", "Tumhe kisne banaya?",
         "Upendra Singh Tomar kaun hai?", "आप कौन हैं?", "उपेंद्र सिंह तोमर कौन है?"]
model.eval()
lines = []
for q in TESTS:
    ids = torch.tensor([tok.encode(f"<|user|>{q}<|end|><|assistant|>").ids], device=dev)
    lines.append(f"--- {q}")
    for _ in range(3):
        with torch.no_grad():
            o = model.generate(ids, max_new_tokens=120, do_sample=True, temperature=0.3, top_k=20, eos_token_id=END, pad_token_id=END)
        lines.append("  > " + tok.decode(o[0, ids.size(1):].tolist(), skip_special_tokens=False))
text = "\n".join(lines)
print(text)
(out / "identity_test.txt").write_text(text, encoding="utf-8")
print("Done. Model in", out / "hf_identity")