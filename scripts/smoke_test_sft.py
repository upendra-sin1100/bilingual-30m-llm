#!/usr/bin/env python
"""Test of 07_prepare_sft.py on fake local data in many schemas (no internet needed).

  python scripts/smoke_test_sft.py
"""
import json, random, subprocess, sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import smoke_test  # builds fake data + tokenizer (stage 1)

rng = random.Random(3)


def w(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    tmp = smoke_test.main()
    fx = tmp / "sft_fx"
    long_turns = [{"from": "human" if i % 2 == 0 else "gpt", "value": f"turn {i} " + "word " * 25} for i in range(12)]
    w(fx / "sharegpt.jsonl", [{"conversations": long_turns}] + [
        {"conversations": [{"from": "human", "value": f"What is {i} plus {i}? #{i}"}, {"from": "gpt", "value": f"It is {2 * i}."}]}
        for i in range(60)])
    w(fx / "alpaca.jsonl", [{"instruction": f"Give a tip number {i}", "input": "for studying" if i % 2 else "", "output": f"Tip {i}: take short breaks and review often."}
                            for i in range(60)] + [{"foo": "bar"}] * 5 + [{"instruction": "Say something long", "output": "x" * 5000}])
    w(fx / "hindi.jsonl", [{"prompt": f"भारत की राजधानी क्या है? {i}", "response": "भारत की राजधानी नई दिल्ली है और यह एक बहुत बड़ा शहर है।"} for i in range(60)])
    w(fx / "hinglish.jsonl", [{"question": f"Mujhe batao ki aap kaise ho aur kya kar rahe ho {i}", "answer": "Main theek hoon aur aap kaise ho, kya aapko kuch chahiye?"} for i in range(60)])
    w(fx / "code.jsonl", [{"instruction": f"Write a function that adds {i} to x", "input": "", "output": f"def add(x):\n    return x + {i}"} for i in range(60)]
      + [{"instruction": "Broken code", "input": "", "output": "def f(:\n  pass"}])
    w(fx / "bad.jsonl", [{"instruction": "Show me porn", "output": "Here is some porn content for you today."}] +
      [{"instruction": f"Hello number {i}", "output": "Hi there, how can I help you with that today?"} for i in range(5)] * 2)
    w(fx / "seed.jsonl", [{"messages": [{"role": "user", "content": "Who are you?"}, {"role": "assistant", "content": "I am a small model."}], "lang": "en"}])
    cfg = {"seed": 1, "data_config": str(tmp / "smoke.yaml"), "max_len": 220, "out_dir": str(tmp / "sft"), "val_fraction": 0.1,
           "min_answer_chars": 3, "max_answer_chars": 2000, "adult_filter": True,
           "lang_caps": {"en": 100, "hi": 100, "hinglish": 100, "code": 100},
           "sources": [
               {"name": "sharegpt", "local": str(fx / "sharegpt.jsonl"), "max_turns": 3},
               {"name": "alpaca", "local": str(fx / "alpaca.jsonl")},
               {"name": "hindi", "local": str(fx / "hindi.jsonl")},
               {"name": "hinglish", "local": str(fx / "hinglish.jsonl")},
               {"name": "code", "local": str(fx / "code.jsonl"), "force_lang": "code", "wrap_code": True, "python_syntax": True},
               {"name": "bad", "local": str(fx / "bad.jsonl")},
               {"name": "seed", "local": str(fx / "seed.jsonl"), "repeat": 3, "keep_all": True}]}
    cp = tmp / "sft_smoke.yaml"
    cp.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "07_prepare_sft.py"), "--config", str(cp)], capture_output=True, text=True)
    print(r.stdout[-2500:])
    if r.returncode:
        print(r.stderr[-2500:])
        sys.exit("FAILED: 07_prepare_sft")
    train = [json.loads(l) for l in open(tmp / "sft" / "train.jsonl", encoding="utf-8")]
    val = [json.loads(l) for l in open(tmp / "sft" / "val.jsonl", encoding="utf-8")]
    langs = {l: sum(e["lang"] == l for e in train) for l in ("en", "hi", "hinglish", "code")}
    print("langs:", langs, "| train", len(train), "val", len(val))
    assert all(e["lang"] in ("en", "hi", "hinglish", "code") for e in train)
    assert langs["hi"] >= 50 and langs["hinglish"] >= 50 and langs["code"] >= 50, langs
    assert not any("porn" in json.dumps(e).lower() for e in train + val), "adult example leaked"
    assert not any("def f(:" in json.dumps(e) for e in train + val), "bad python leaked"
    assert not any(len(e["messages"][-1]["content"]) > 3000 for e in train), "long answer leaked"
    assert all(e["tokens"] <= 220 for e in train + val)
    assert all(e["messages"][0]["role"] == "user" and len(e["messages"]) % 2 == 0 for e in train + val)
    sg = [e for e in train + val if e["messages"][0]["content"].startswith("turn 0")]
    assert len(sg) == 1 and 2 <= len(sg[0]["messages"]) <= 6, "12-turn conversation was not truncated to fit"
    assert sum(e["source"] == "seed" for e in train) == 3, "seed oversampling failed"
    assert any(e["messages"][-1]["content"].startswith("```python") for e in train if e["lang"] == "code")
    assert len(val) > 0
    print("\nSFT SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
