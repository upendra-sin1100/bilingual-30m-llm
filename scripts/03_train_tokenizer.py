#!/usr/bin/env python
"""Train the byte-level BPE tokenizer (Devanagari-aware) on a mix of all domains.

Why not the GPT-2 regex: it only treats \\p{L} as "word" chars, but Devanagari vowel
signs are \\p{M}, so Hindi words get chopped at every matra. We use [\\p{L}\\p{M}]+.
Byte-level => no <unk>, exact round-trip for newlines/indentation (Python code).
"""
import argparse, itertools, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
from src.common import (CHAT_TEMPLATE, EOS, PAD, SPECIAL_TOKENS, available_sources, domains,
                        iter_jsonl_dir, load_cfg, resolve, source_dir)

SPLIT_PATTERN = r" ?[\p{L}\p{M}]+| ?\p{N}| ?[^\s\p{L}\p{M}\p{N}]+|\s+(?!\S)|\s+"


def build_tokenizer() -> Tokenizer:
    tok = Tokenizer(models.BPE(unk_token=None))
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(SPLIT_PATTERN), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    return tok


def interleave(gens):
    gens = list(gens)
    while gens:
        for g in list(gens):
            try:
                yield next(g)
            except StopIteration:
                gens.remove(g)


def sample_texts(cfg):
    tcfg = cfg["tokenizer_train"]
    max_doc = tcfg["max_doc_chars"]
    budget = {d: tcfg["mix"].get(d, 0) * tcfg["total_chars"] for d in domains(cfg)}
    gens, used = {}, {d: 0 for d in budget}
    for d in budget:
        srcs = available_sources(cfg, d)
        if not srcs:
            print(f"WARNING: no finished sources for domain '{d}' -> tokenizer will not see it")
            continue
        gens[d] = interleave(iter_jsonl_dir(source_dir(cfg, s["name"])) for s in srcs)
    active = set(gens)
    while active:
        for d in sorted(active):
            try:
                t = next(gens[d])[:max_doc]
            except StopIteration:
                active.discard(d)
                continue
            used[d] += len(t)
            yield t
            if used[d] >= budget[d]:
                active.discard(d)
    print("chars used per domain:", {d: f"{v:,}" for d, v in used.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    out = resolve(cfg["paths"]["tokenizer"])
    out.mkdir(parents=True, exist_ok=True)

    tok = build_tokenizer()
    trainer = trainers.BpeTrainer(
        vocab_size=cfg["vocab_size"], special_tokens=SPECIAL_TOKENS, min_frequency=2,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=True)
    tok.train_from_iterator(sample_texts(cfg), trainer=trainer)
    tok.save(str(out / "tokenizer.json"))
    print("vocab size:", tok.get_vocab_size(), "| pad id:", tok.token_to_id(PAD), "| eos id:", tok.token_to_id(EOS))

    try:  # also save in Hugging Face format (needed for SFT / push_to_hub later)
        from transformers import PreTrainedTokenizerFast
        hf = PreTrainedTokenizerFast(
            tokenizer_object=tok, bos_token=EOS, eos_token=EOS, pad_token=PAD,
            additional_special_tokens=[t for t in SPECIAL_TOKENS if t not in (EOS, PAD)])
        hf.chat_template = CHAT_TEMPLATE
        hf.save_pretrained(str(out))
        print("saved HF tokenizer files to", out)
    except ImportError:
        print("transformers not installed: saved tokenizer.json only")
    print("Next: python scripts/04_tokenizer_report.py")


if __name__ == "__main__":
    main()
