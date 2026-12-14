from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def patch(rel, old, new):
    p = ROOT / rel
    s = p.read_text(encoding="utf-8")
    if new in s:
        print("already patched:", rel)
        return
    if s.count(old) != 1:
        raise SystemExit(f"FAILED: expected 1 match in {rel}, found {s.count(old)}")
    p.write_text(s.replace(old, new), encoding="utf-8", newline="\n")
    print("patched:", rel)


# 1) recognise Hindi-Instruct-HQ (user/assistant) and Hinglish dolly (codemix_*) schemas
patch(
    "src/sft_data.py",
    '    for key in ("messages", "conversations", "conversation"):',
    '''    # flat user/assistant columns (Hindi-Instruct-HQ); the system column is ignored
    if _str(row.get("user")) and _str(row.get("assistant")):
        return [{"role": "user", "content": _str(row["user"])},
                {"role": "assistant", "content": _str(row["assistant"])}]
    # Hinglish codemix columns (dolly-Hinglish)
    if "codemix_instruction" in row:
        inst, extra, out = (_str(row.get(k)) for k in ("codemix_instruction", "codemix_input", "codemix_output"))
        if not (inst and out):
            return None
        return [{"role": "user", "content": inst + (("\\n\\n" + extra) if extra else "")},
                {"role": "assistant", "content": out}]
    for key in ("messages", "conversations", "conversation"):''',
)

# 2) dedupe everyday_en on question + answer
patch(
    "scripts/07_prepare_sft.py",
    'h = text_hash(msgs[0]["content"])',
    'h = text_hash(msgs[0]["content"] + ("|" + msgs[1]["content"] if src.get("dedupe_pair") else ""))',
)
patch(
    "configs/sft_data.yaml",
    "- {name: everyday_en, ",
    "- {name: everyday_en, dedupe_pair: true, ",
)