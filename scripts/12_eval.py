#!/usr/bin/env python
"""Evaluate base / SFT / identity-v4 on 50 chat prompts + 30 Python unit-test tasks (CPU).
  python scripts/12_eval.py --limit 3     # quick test
  python scripts/12_eval.py               # full run
"""
import argparse, csv, re, subprocess, sys, tempfile, time
from collections import Counter
from pathlib import Path

import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

MODELS = {"sft_v1": r"D:\LLM\hf_sft_best", "identity_v4": r"D:\LLM\hf_identity_v4", "sft_v2": r"D:\LLM\hf_sft_v2", "identity_v5": r"D:\LLM\hf_identity_v5"}

PROMPTS = (
    [("en", q) for q in [
        "What is photosynthesis?", "Give me three tips for a job interview.", "Explain what a computer is to a child.",
        "Write a short story about a cat and a dog.", "What are the benefits of exercise?", "How do I make a cup of tea?",
        "Write a two-line thank-you note to a teacher.", "Describe a rainy day.", "Why is sleep important?",
        "Suggest a name for a pet parrot.", "What is the water cycle?", "How can I save money every month?",
        "Write a short email asking for a day off.", "Tell me a fun fact about the moon.", "Give me three tips for studying."]]
    + [("hi", q) for q in [
        "भारत की राजधानी क्या है?", "मुझे स्वस्थ रहने के तीन तरीके बताइए।", "एक छोटी कहानी सुनाइए।", "पेड़ लगाना क्यों ज़रूरी है?",
        "चाय कैसे बनाते हैं?", "छुट्टी के लिए एक छोटा पत्र लिखिए।", "कंप्यूटर क्या होता है?", "मुझे पढ़ाई के लिए कुछ सुझाव दीजिए।",
        "दिवाली का त्योहार कैसे मनाया जाता है?", "पानी बचाने के तरीके बताइए।", "गाय के बारे में पाँच वाक्य लिखिए।",
        "योग के फायदे क्या हैं?", "बारिश के मौसम का वर्णन कीजिए।", "इंटरनेट क्या है?", "अच्छा दोस्त कैसा होना चाहिए?"]]
    + [("hinglish", q) for q in [
        "Mujhe chai banana sikhao.", "Ek chhota sa email likho chutti ke liye.", "Mujhe ek chhoti si kahani sunao.",
        "Dal kaise banate hain?", "Mujhe padhai ke liye tips do.", "Ghar ki safai kaise karein?", "Mujhe ek joke sunao.",
        "Computer kya hota hai?", "Paise bachane ke 3 tarike batao.", "Diwali kaise manate hain?",
        "Achha dost kaisa hona chahiye?", "Subah jaldi uthne ke fayde batao.", "Mujhe apne boss ko ek message likhna hai.",
        "Barish ke mausam ke bare mein batao.", "Python seekhne ke liye kya karein?"]]
    + [("py_explain", q) for q in [
        "What does a for loop do in Python?", "Explain what a function is in programming.", "What is a variable?",
        "How do I print text in Python?", "What is a list in Python?"]]
)


def T(name, desc, tests):
    return (name, f"Write a Python function named {name} that {desc}.", tests)


TASKS = [
    T("add", "takes two numbers a and b and returns their sum", "assert add(2,3)==5\nassert add(-1,1)==0"),
    T("is_even", "takes an integer n and returns True if it is even, otherwise False", "assert is_even(4) is True\nassert is_even(7) is False"),
    T("reverse_string", "takes a string s and returns it reversed", "assert reverse_string('abc')=='cba'\nassert reverse_string('')==''"),
    T("max_of_two", "takes two numbers a and b and returns the larger one", "assert max_of_two(3,9)==9\nassert max_of_two(5,-2)==5"),
    T("square", "takes a number n and returns its square", "assert square(4)==16\nassert square(-3)==9"),
    T("factorial", "takes a non-negative integer n and returns n factorial", "assert factorial(5)==120\nassert factorial(0)==1"),
    T("is_palindrome", "takes a string s and returns True if it reads the same backwards", "assert is_palindrome('level') is True\nassert is_palindrome('hello') is False"),
    T("count_vowels", "takes a string s and returns the number of vowels (a, e, i, o, u) in it", "assert count_vowels('hello')==2\nassert count_vowels('xyz')==0"),
    T("sum_list", "takes a list of numbers and returns their sum", "assert sum_list([1,2,3])==6\nassert sum_list([])==0"),
    T("find_max", "takes a non-empty list of numbers and returns the largest one", "assert find_max([3,9,2])==9\nassert find_max([-5,-1,-8])==-1"),
    T("fibonacci", "takes an integer n and returns the nth Fibonacci number, where fibonacci(0)=0 and fibonacci(1)=1", "assert fibonacci(0)==0\nassert fibonacci(1)==1\nassert fibonacci(7)==13"),
    T("is_prime", "takes an integer n and returns True if n is a prime number, otherwise False", "assert is_prime(7) is True\nassert is_prime(8) is False\nassert is_prime(1) is False"),
    T("celsius_to_fahrenheit", "converts a temperature c from Celsius to Fahrenheit", "assert celsius_to_fahrenheit(100)==212\nassert celsius_to_fahrenheit(0)==32"),
    T("to_upper", "takes a string s and returns it in uppercase", "assert to_upper('abc')=='ABC'\nassert to_upper('Hi 1')=='HI 1'"),
    T("remove_duplicates", "takes a list and returns a new list with duplicates removed, keeping the original order", "assert remove_duplicates([1,2,2,3,1])==[1,2,3]\nassert remove_duplicates([])==[]"),
    T("count_words", "takes a string s and returns the number of words in it", "assert count_words('hello big world')==3\nassert count_words('one')==1"),
    T("list_squares", "takes a list of numbers and returns a list of their squares", "assert list_squares([1,2,3])==[1,4,9]\nassert list_squares([])==[]"),
    T("filter_even", "takes a list of integers and returns only the even numbers", "assert filter_even([1,2,3,4])==[2,4]\nassert filter_even([1,3])==[]"),
    T("rectangle_area", "takes width w and height h and returns the area of the rectangle", "assert rectangle_area(3,4)==12\nassert rectangle_area(5,0)==0"),
    T("gcd", "takes two positive integers a and b and returns their greatest common divisor", "assert gcd(12,18)==6\nassert gcd(7,5)==1"),
    T("sort_descending", "takes a list of numbers and returns a new list sorted from largest to smallest", "assert sort_descending([3,1,2])==[3,2,1]\nassert sort_descending([])==[]"),
    T("contains", "takes a list lst and a value x and returns True if x is in lst", "assert contains([1,2,3],2) is True\nassert contains([1,2,3],5) is False"),
    T("abs_value", "takes a number n and returns its absolute value", "assert abs_value(-5)==5\nassert abs_value(3)==3"),
    T("multiply_list", "takes a list of numbers and returns the product of all of them", "assert multiply_list([2,3,4])==24\nassert multiply_list([5])==5"),
    T("swap_pair", "takes two values a and b and returns them swapped as a tuple (b, a)", "assert swap_pair(1,2)==(2,1)\nassert swap_pair('x','y')==('y','x')"),
    T("min_of_list", "takes a non-empty list of numbers and returns the smallest one", "assert min_of_list([3,9,2])==2\nassert min_of_list([-5,-1])==-5"),
    T("repeat_string", "takes a string s and an integer n and returns s repeated n times", "assert repeat_string('ab',3)=='ababab'\nassert repeat_string('x',0)==''"),
    T("count_char", "takes a string s and a character c and returns how many times c appears in s", "assert count_char('banana','a')==3\nassert count_char('hello','z')==0"),
    T("average", "takes a non-empty list of numbers and returns their average", "assert average([1,2,3])==2\nassert average([10])==10"),
]


def dev_ratio(t):
    letters = [c for c in t if c.isalpha()]
    return sum("\u0900" <= c <= "\u097f" for c in letters) / max(1, len(letters))


def repeats(t):
    w = t.split()
    c = Counter(tuple(w[i:i + 3]) for i in range(len(w) - 2))
    return bool(c) and max(c.values()) >= 4


def run_code(code, tests):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "t.py"
        p.write_text(code + "\n\n" + tests + "\n", encoding="utf-8")
        try:
            return subprocess.run([sys.executable, str(p)], capture_output=True, timeout=5).returncode == 0
        except subprocess.TimeoutExpired:
            return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="eval_out")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(exist_ok=True)
    prompts = PROMPTS[::max(1, len(PROMPTS) // a.limit)][: a.limit] if a.limit else PROMPTS
    tasks = TASKS[: a.limit] if a.limit else TASKS
    rows, t0 = [], time.time()

    for mname, path in MODELS.items():
        tok = Tokenizer.from_file(str(Path(path) / "tokenizer.json"))
        END = tok.token_to_id("<|end|>")
        model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()

        def gen(q, max_new, rp):
            ids = torch.tensor([tok.encode(f"<|user|>{q}<|end|><|assistant|>").ids])
            with torch.no_grad():
                o = model.generate(ids, max_new_tokens=max_new, do_sample=False, repetition_penalty=rp, eos_token_id=END, pad_token_id=END)
            new = o[0, ids.size(1):].tolist()
            return tok.decode(new, skip_special_tokens=False).replace("<|end|>", "").strip(), END in new

        for i, (lang, q) in enumerate(prompts):
            text, ended = gen(q, 150, 1.1)
            ok = dev_ratio(text) >= 0.5 if lang == "hi" else dev_ratio(text) <= 0.1
            rows.append(dict(model=mname, kind="prompt", lang=lang, prompt=q, output=text, ended=ended, lang_ok=ok, rep=repeats(text), passed="", score=""))
            print(f"[{mname}] prompt {i + 1}/{len(prompts)}  ({time.time() - t0:.0f}s)", flush=True)
        for i, (name, q, tests) in enumerate(tasks):
            text, ended = gen(q, 200, 1.0)
            m = re.search(r"```python\s*\n(.*?)(?:```|$)", text, re.S)
            code = m.group(1) if m else text
            d = re.search(r"^def\s+(\w+)", code, re.M)
            if d and d.group(1) != name:
                code += f"\n\n{name} = {d.group(1)}\n"
            ok = run_code(code, tests)
            rows.append(dict(model=mname, kind="task", lang="code", prompt=q, output=text, ended=ended, lang_ok="", rep=repeats(text), passed=ok, score=""))
            print(f"[{mname}] task {i + 1}/{len(tasks)} {name}: {'PASS' if ok else 'fail'}", flush=True)
        del model

    with open(out / "outputs.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    lines = ["| model | code pass@1 | ended (en) | ended (hi) | ended (hinglish) | right lang (hi) | right lang (hinglish) | repetition loops |", "|---|---|---|---|---|---|---|---|"]
    for mname in MODELS:
        R = [r for r in rows if r["model"] == mname]
        tk = [r for r in R if r["kind"] == "task"]
        pr = lambda lg: [r for r in R if r["kind"] == "prompt" and r["lang"] == lg]
        pct = lambda xs, k: f"{sum(bool(r[k]) for r in xs)}/{len(xs)}"
        lines.append(f"| {mname} | {pct(tk, 'passed')} | {pct(pr('en'), 'ended')} | {pct(pr('hi'), 'ended')} | {pct(pr('hinglish'), 'ended')} | "
                     f"{pct(pr('hi'), 'lang_ok')} | {pct(pr('hinglish'), 'lang_ok')} | {sum(bool(r['rep']) for r in R if r['kind'] == 'prompt')}/{len(prompts)} |")
    text = "\n".join(lines)
    print("\n" + text)
    (out / "summary.md").write_text(text, encoding="utf-8")
    print(f"\nSaved {out / 'outputs.csv'} and {out / 'summary.md'}  (total {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()