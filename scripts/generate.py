#!/usr/bin/env python
"""Quick text completion from a checkpoint (works on CPU, e.g. your own laptop).

  python scripts/generate.py --ckpt runs/bilingual-30m-v1/ckpt_best.pt --prompt "भारत एक"
  python scripts/generate.py --ckpt runs/bilingual-30m-v1/ckpt_best.pt        # interactive
"""
import argparse, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from tokenizers import Tokenizer
from src.common import END, EOS, load_cfg, resolve
from src.model import LlamaLM, ModelConfig, generate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--max-new", type=int, default=100)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--config", default="configs/data.yaml")
    a = ap.parse_args()
    ck = torch.load(resolve(a.ckpt), map_location="cpu", weights_only=False)
    m = LlamaLM(ModelConfig(**ck["model_cfg"]))
    m.load_state_dict(ck["model"])
    m.eval()
    tok = Tokenizer.from_file(str(resolve(load_cfg(a.config)["paths"]["tokenizer"]) / "tokenizer.json"))
    stop = (tok.token_to_id(EOS), tok.token_to_id(END))

    def run(p):
        ids = generate(m, tok.encode(p).ids, a.max_new, a.temperature, a.top_k, stop)
        print(tok.decode(ids, skip_special_tokens=False), "\n")

    if a.prompt is not None:
        run(a.prompt)
    else:
        print("Type a prompt (empty line to quit). Use \\n for newlines.")
        while True:
            p = input("> ").replace("\\n", "\n")
            if not p:
                break
            run(p)


if __name__ == "__main__":
    main()
