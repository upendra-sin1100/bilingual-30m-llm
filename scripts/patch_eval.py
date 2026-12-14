from pathlib import Path

p = Path(__file__).resolve().parents[1] / "scripts" / "12_eval.py"
s = p.read_text(encoding="utf-8")
old = "            ok = run_code(code, tests)\n"
new = ("            d = re.search(r\"^def\\s+(\\w+)\", code, re.M)\n"
       "            if d and d.group(1) != name:\n"
       "                code += f\"\\n\\n{name} = {d.group(1)}\\n\"\n"
       "            ok = run_code(code, tests)\n")
if "code += f" in s:
    raise SystemExit("already patched")
if s.count(old) != 1:
    raise SystemExit(f"FAILED: found {s.count(old)} matches")
p.write_text(s.replace(old, new), encoding="utf-8", newline="\n")
print("patched")