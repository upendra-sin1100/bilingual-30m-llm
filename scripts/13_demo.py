#!/usr/bin/env python
"""Gradio demo: identity lookup (exact answers) + bilingual 30M model for everything else.
  python scripts/13_demo.py --test     # check the routing only (no model, no UI)
  python scripts/13_demo.py            # launch the demo
"""
import difflib, json, re, sys
from pathlib import Path

MODEL = r"D:\LLM\hf_identity_v5"
SEED = Path(__file__).resolve().parents[1] / "data" / "sft_seed"
CUTOFF = 0.82


def norm(t):
    t = re.sub(r"[?!.,।;:'\"()]", " ", t.lower())
    return re.sub(r"\s+", " ", t).strip()


LOOKUP = {}   # normalised question -> answer
for f in ("identity.jsonl", "about_me.jsonl"):
    for line in open(SEED / f, encoding="utf-8"):
        m = json.loads(line)["messages"]
        LOOKUP[norm(m[0]["content"])] = m[1]["content"]

# rephrasings that map to a canonical seed question
ALIASES = {
    "en": ("who are you?", ["who made you", "who created you", "who built you", "who trained you", "what is your name",
                            "tell me about yourself", "what are you", "who is your creator", "introduce yourself"]),
    "hinglish": ("tum kaun ho?", ["tumhe kisne banaya", "tumhe kisne banaya hai", "tumhara creator kaun hai", "apne bare mein batao",
                                  "tum kya ho", "aap kaun ho", "tumhara naam kya hai"]),
    "hi": ("आप कौन हैं?", ["तुम्हें किसने बनाया", "आपको किसने बनाया", "आपका निर्माता कौन है", "अपने बारे में बताइए", "तुम कौन हो", "आपका नाम क्या है"]),
}
for _, (canon, alts) in ALIASES.items():
    for a in alts:
        if norm(canon) in LOOKUP:
            LOOKUP[norm(a)] = LOOKUP[norm(canon)]

UJJWAL_Q = {"en": "Who is Ujjwal Kushwah?", "hi": "उज्ज्वल कुशवाह कौन है?", "hinglish": "Ujjwal Kushwah kaun hai?"}
BIO_Q = {"en": "Tell me about Upendra Singh Tomar.", "hi": "उपेंद्र सिंह तोमर के बारे में बताइए।",
         "hinglish": "Upendra Singh Tomar ke bare mein batao."}
OTHER_UPENDRA = r"actor|actress|film|movie|cricket|politician|singer|director|minister|neta|अभिनेता|अभिनेत्री|फिल्म|फ़िल्म|क्रिकेटर|नेता|गायक|निर्देशक|मंत्री"
DISAMBIG = {"en": "I only know about Upendra Singh Tomar, who built me. ",
            "hi": "मैं सिर्फ़ उपेंद्र सिंह तोमर के बारे में जानता हूँ, जिन्होंने मुझे बनाया है। ",
            "hinglish": "Main sirf Upendra Singh Tomar ke bare mein jaanta hoon, jinhone mujhe banaya hai. "}
DISAMBIG_OTHER = {"en": "I only know about Upendra Singh Tomar, who built me, so I can't tell you about other people with that name.",
                  "hi": "मैं सिर्फ़ उपेंद्र सिंह तोमर के बारे में जानता हूँ, जिन्होंने मुझे बनाया है, इसलिए इस नाम के किसी और व्यक्ति के बारे में नहीं बता सकता।",
                  "hinglish": "Main sirf Upendra Singh Tomar ke bare mein jaanta hoon, jinhone mujhe banaya hai, isliye is naam ke kisi aur insaan ke bare mein nahi bata sakta."}
TOPIC_Q = [  # (regex on the normalised question, canonical seed question per language)
    (r"project|प्रोजेक्ट", {"en": "What projects has Upendra Singh Tomar built?", "hi": "उपेंद्र सिंह तोमर ने कौन से प्रोजेक्ट बनाए हैं?",
                            "hinglish": "Upendra Singh Tomar ne kaun se projects banaye hain?"}),
    (r"skill|technolog|स्किल|तकनीक", {"en": "What are Upendra Singh Tomar's skills?", "hi": "उपेंद्र सिंह तोमर के पास कौन से स्किल्स हैं?",
                                      "hinglish": "Upendra Singh Tomar ko kaun si skills aati hain?"}),
]


def lang_of(t):
    letters = [c for c in t if c.isalpha()]
    if letters and sum("\u0900" <= c <= "\u097f" for c in letters) / len(letters) > 0.4:
        return "hi"
    words = set(re.findall(r"[a-z]+", t.lower()))
    return "hinglish" if words & {"kaun", "kya", "hai", "ho", "mujhe", "tum", "aap", "ke", "ki", "batao", "kisne"} else "en"


def route(q):
    n = norm(q)
    if n in LOOKUP:
        return LOOKUP[n]
    lang = lang_of(q)
    if re.search(r"ujjwal|ujjwa|उज्ज्वल|उज्जवल", n):
        k = norm(UJJWAL_Q[lang])
        if k in LOOKUP:
            return LOOKUP[k]
    if re.search(r"upendra|tomar|उपेंद्र|तोमर", n):
        for pat, qs in TOPIC_Q:
            if re.search(pat, n):
                k = norm(qs[lang])
                if k in LOOKUP:
                    return LOOKUP[k]
        k = norm(BIO_Q[lang])
        if k in LOOKUP:
            if re.search(r"tomar|तोमर", n):                  # full name given: exact bio
                return LOOKUP[k]
            if re.search(OTHER_UPENDRA, n):                  # e.g. "upendra the actor": do not claim it is the same person
                return DISAMBIG_OTHER[lang]
            return DISAMBIG[lang] + LOOKUP[k]                # bare "upendra": say which Upendra we know
    hit = difflib.get_close_matches(n, LOOKUP.keys(), n=1, cutoff=CUTOFF)
    return LOOKUP[hit[0]] if hit else None


TESTS = ["Who are you?", "who made you", "Tum kaun ho?", "Tumhe kisne banaya?", "Who is Ujjwal Kushwah?",
         "Tell me about Upendra Singh Tomar.", "Which projects has Upendra built?", "उपेंद्र सिंह तोमर कौन है?",
         "upendra tomar education", "tomar kaun hai", "who is upendra the actor", "what upendra do",
         "What projects should I build?", "Mujhe chai banana sikhao.", "Write a Python function to add two numbers.",
         "What is photosynthesis?", "भारत की राजधानी क्या है?"]
if "--test" in sys.argv:
    for q in TESTS:
        a = route(q)
        print(("LOOKUP " if a else "MODEL  ") + q + ("\n    -> " + a[:100] if a else ""))
    sys.exit()

import gradio as gr
import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

tok = Tokenizer.from_file(str(Path(MODEL) / "tokenizer.json"))
END = tok.token_to_id("<|end|>")
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()


def reply(message, history):
    a = route(message)
    if a:
        return a + "\n\n🔎 *answered from a stored lookup, not generated by the model*"
    temp = 0.2 if re.search(r"python|code|function|def ", message.lower()) else 0.5
    ids = torch.tensor([tok.encode(f"<|user|>{message}<|end|><|assistant|>").ids[-400:]])
    with torch.no_grad():
        o = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=200, do_sample=True, temperature=temp, top_k=30,
                           repetition_penalty=1.15, eos_token_id=END, pad_token_id=END)
    return tok.decode(o[0, ids.size(1):].tolist(), skip_special_tokens=False).replace("<|end|>", "").strip() or "..."


gr.ChatInterface(
    reply,
    title="Bilingual 30M LLM",
    description="A 30M-parameter model trained from scratch on English, Hindi, Hinglish and Python by Upendra Singh Tomar. "
                "Very small: it writes simple Python when you name the function, but it often gets facts wrong and rephrased "
                "questions often fail. Identity questions are answered from a lookup (marked with 🔎).",
    examples=["Write a Python function named is_prime that takes an integer n and returns True if n is prime.",
              "Write a Python function named reverse_string that takes a string s and returns it reversed.",
              "Tell me a short story.", "Chai kaise banate hain?", "एक छोटी कहानी सुनाइए।",
              "Who are you?", "Tell me about Upendra Singh Tomar."],
).launch()