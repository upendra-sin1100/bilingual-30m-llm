#!/usr/bin/env python
"""Convert a checkpoint to a Hugging Face LlamaForCausalLM folder (weights + tokenizer),
and verify the logits match our own model.

  python scripts/export_hf.py --run runs/bilingual-30m-v1            # uses ckpt_best.pt
  python scripts/export_hf.py --run runs/bilingual-30m-v1 --which last
"""
import argparse, shutil, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from tokenizers import Tokenizer
from src.common import END, EOS, PAD, load_cfg, resolve
from src.model import LlamaLM, ModelConfig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--which", default="best", choices=["best", "last"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--config", default="configs/data.yaml")
    a = ap.parse_args()
    run = resolve(a.run)
    ck = torch.load(run / f"ckpt_{a.which}.pt", map_location="cpu", weights_only=False)
    mc = ModelConfig(**ck["model_cfg"])
    mine = LlamaLM(mc)
    mine.load_state_dict(ck["model"])
    mine.eval()

    from transformers import LlamaConfig, LlamaForCausalLM
    tok_dir = resolve(load_cfg(a.config)["paths"]["tokenizer"])
    tok = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))
    eos, end, pad = tok.token_to_id(EOS), tok.token_to_id(END), tok.token_to_id(PAD)
    hc = LlamaConfig(vocab_size=mc.vocab_size, hidden_size=mc.dim, intermediate_size=mc.hidden_dim,
                     num_hidden_layers=mc.n_layers, num_attention_heads=mc.n_heads, num_key_value_heads=mc.n_heads,
                     max_position_embeddings=mc.max_seq_len, rms_norm_eps=mc.norm_eps, tie_word_embeddings=True,
                     bos_token_id=eos, eos_token_id=eos, pad_token_id=pad)
    hf = LlamaForCausalLM(hc)
    res = hf.load_state_dict(ck["model"], strict=False)
    bad = [k for k in list(res.unexpected_keys) + list(res.missing_keys) if "rotary" not in k and "inv_freq" not in k]
    assert not bad, f"state dict mismatch: {bad}"
    hf.tie_weights()
    hf.eval()

    ids = torch.randint(0, mc.vocab_size, (2, 64))
    with torch.no_grad():
        diff = (mine(ids) - hf(ids).logits).abs().max().item()
    print(f"max |logit difference| mine vs HF: {diff:.2e}")
    assert diff < 1e-3, "HF model does not match - do not publish this export"

    hf.generation_config.eos_token_id = [eos, end]
    hf.generation_config.pad_token_id = pad
    out = resolve(a.out) if a.out else run / f"hf_{a.which}"
    hf.save_pretrained(str(out), safe_serialization=True)
    for f in tok_dir.iterdir():
        if f.is_file():
            shutil.copy(f, out / f.name)
    print("exported to", out, "\nLoad with: AutoModelForCausalLM.from_pretrained(path); AutoTokenizer.from_pretrained(path)")


if __name__ == "__main__":
    main()
