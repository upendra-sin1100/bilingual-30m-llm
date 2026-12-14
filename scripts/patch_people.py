from pathlib import Path

p = Path(__file__).resolve().parents[1] / "scripts" / "07b_make_seed_data.py"
s = p.read_text(encoding="utf-8")
old = '    for name, rows in (("identity", identity), ("about_me", about)):'
if "PQ = {" in s:
    raise SystemExit("already patched")
if s.count(old) != 1:
    raise SystemExit(f"FAILED: expected 1 match, found {s.count(old)}")
new = '''    PQ = {"en": ["Who is {n}?", "Tell me about {n}.", "Who helped Upendra train this model?"],
          "hi": ["{n} कौन है?", "{n} के बारे में बताइए।", "इस मॉडल को ट्रेन करने में उपेंद्र की मदद किसने की?"],
          "hinglish": ["{n} kaun hai?", "{n} ke bare mein batao.", "Is model ko train karne mein Upendra ki madad kisne ki?"]}
    for person in cfg.get("people", []):
        for lang, qs in PQ.items():
            for q in qs:
                about.append(ex(q.format(n=person["name"]), person[lang], lang, "about"))
''' + old
p.write_text(s.replace(old, new), encoding="utf-8", newline="\n")
print("patched")