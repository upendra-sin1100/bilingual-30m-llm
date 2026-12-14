"""Shared helpers for stage 1 (data + tokenizer)."""
from __future__ import annotations

import ast
import hashlib
import json
import re
import unicodedata
import warnings
from pathlib import Path
from typing import Iterator

import yaml

from src.blocklist import is_adult

ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------- special tokens
# Order matters: the id of each token is its position here (pad = 0).
EOS = "<|endoftext|>"      # separates documents in pretraining; also used as BOS
PAD = "<|pad|>"
SYSTEM = "<|system|>"
USER = "<|user|>"
ASSISTANT = "<|assistant|>"
END = "<|end|>"            # end of a chat turn
RESERVED = [f"<|reserved_{i}|>" for i in range(8)]
SPECIAL_TOKENS = [PAD, EOS, SYSTEM, USER, ASSISTANT, END] + RESERVED

CHAT_TEMPLATE = (
    "{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}<|end|>{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>{% endif %}"
)

# ---------------------------------------------------------------- config / paths
def resolve(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def load_cfg(path) -> dict:
    p = Path(path)
    if not p.exists():
        p = ROOT / path
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f)


def source_dir(cfg: dict, name: str) -> Path:
    return resolve(cfg["paths"]["raw"]) / name


def available_sources(cfg: dict, domain: str | None = None) -> list[dict]:
    """Sources (optionally of one domain) whose download finished (_DONE marker exists)."""
    out = []
    for s in cfg["sources"]:
        if domain and s["domain"] != domain:
            continue
        if (source_dir(cfg, s["name"]) / "_DONE").exists():
            out.append(s)
    return out


def domains(cfg: dict) -> list[str]:
    return list(cfg["target_mix"].keys())


# ---------------------------------------------------------------- text cleaning
_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_BLANKS = re.compile(r"\n{3,}")


def clean_text(t: str) -> str:
    t = unicodedata.normalize("NFC", t)
    t = t.replace("\r\n", "\n").replace("\r", "\n")
    t = _CTRL.sub("", t)
    t = _BLANKS.sub("\n\n", t)
    return t.strip()


def devanagari_ratio(t: str) -> float:
    """Share of Devanagari chars among (Devanagari + ASCII letters)."""
    dev = sum(1 for c in t if "\u0900" <= c <= "\u097f")
    lat = sum(1 for c in t if c.isascii() and c.isalpha())
    return dev / max(1, dev + lat)


def latin_ratio(t: str) -> float:
    """Share of ASCII letters among all letters (incl. other scripts)."""
    lat = sum(1 for c in t if c.isascii() and c.isalpha())
    other = sum(1 for c in t if (not c.isascii()) and c.isalpha())
    return lat / max(1, lat + other)


def valid_python(t: str) -> bool:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ast.parse(t)
        return True
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return False


def make_filter(spec: dict | None):
    spec = spec or {}

    def ok(t: str) -> bool:
        n = len(t)
        if n < spec.get("min_chars", 1) or n > spec.get("max_doc_chars", 10**9):
            return False
        if "devanagari_min_ratio" in spec and devanagari_ratio(t) < spec["devanagari_min_ratio"]:
            return False
        if "latin_min_ratio" in spec and latin_ratio(t) < spec["latin_min_ratio"]:
            return False
        if "max_line_len" in spec and max(len(l) for l in t.split("\n")) > spec["max_line_len"]:
            return False
        if spec.get("adult_filter") and is_adult(t):
            return False
        if spec.get("python_syntax") and not valid_python(t):
            return False
        return True

    return ok


def text_hash(t: str) -> int:
    return int.from_bytes(hashlib.md5(t.encode("utf-8")).digest()[:8], "little")


# ---------------------------------------------------------------- jsonl shards
class ShardWriter:
    """Writes {"text": ...} lines into part-00000.jsonl, part-00001.jsonl, ..."""

    def __init__(self, out_dir, shard_chars: int = 100_000_000):
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.shard_chars = shard_chars
        self.idx = 0
        self.cur = 0
        self.fh = None
        self.total_chars = 0
        self.docs = 0

    def write(self, text: str):
        if self.fh is None or self.cur >= self.shard_chars:
            if self.fh:
                self.fh.close()
            self.fh = open(self.dir / f"part-{self.idx:05d}.jsonl", "w", encoding="utf-8", newline="\n")
            self.idx += 1
            self.cur = 0
        self.fh.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
        self.cur += len(text)
        self.total_chars += len(text)
        self.docs += 1

    def close(self):
        if self.fh:
            self.fh.close()
            self.fh = None


def iter_jsonl_dir(d) -> Iterator[str]:
    for f in sorted(Path(d).glob("part-*.jsonl")):
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                yield json.loads(line)["text"]
