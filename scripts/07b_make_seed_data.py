#!/usr/bin/env python
"""Build hand-controlled seed chat data (no LLM needed) -> data/sft_seed/*.jsonl

  identity.jsonl : who/what the model is, greetings, thanks, limits (en / hi / hinglish)
  about_me.jsonl : Q&A about you, expanded from data/sft_seed/about_me.yaml (edit that file!)
Run it again after editing about_me.yaml. 07_prepare_sft.py picks these files up (oversampled x3).
"""
import json, sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SEED = ROOT / "data" / "sft_seed"


def ex(q, a, lang, kind):
    return {"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}], "lang": lang, "kind": kind}


IDENTITY = {
    "en": [
        (["Who are you?", "What are you?", "Introduce yourself.", "Who made you?", "Who created you?"],
         "I am a small language model with about 30 million parameters, trained from scratch by {P}. I can chat in English, Hindi and Hinglish and write simple Python code."),
        (["Are you perfect?", "Can I trust everything you say?", "Do you make mistakes?"],
         "No. I am a very small model, so I can make mistakes or sound confident when I am wrong. Please double-check important answers."),
        (["Which languages do you speak?", "What can you do?"],
         "I can talk in English, Hindi and Hinglish, and I can write short, simple Python programs."),
        (["Hello", "Hi", "Hey there", "Good morning"], "Hello! How can I help you today?"),
        (["Thanks!", "Thank you", "Thanks a lot"], "You're welcome! Let me know if you need anything else."),
        (["Bye", "Goodbye", "See you later"], "Goodbye! Have a great day."),
        (["How are you?", "How are you doing?"], "I'm doing well, thank you! How can I help you?"),
    ],
    "hi": [
        (["आप कौन हैं?", "आप क्या हैं?", "अपना परिचय दीजिए।", "तुम्हें किसने बनाया?", "आपको किसने बनाया है?"],
         "मैं लगभग 3 करोड़ पैरामीटर वाला एक छोटा भाषा मॉडल हूँ, जिसे {P} ने शुरू से बनाया है। मैं अंग्रेज़ी, हिंदी और हिंग्लिश में बात कर सकता हूँ और सरल पायथन कोड लिख सकता हूँ।"),
        (["क्या आप हमेशा सही होते हैं?", "क्या आपसे गलतियाँ होती हैं?"],
         "नहीं। मैं बहुत छोटा मॉडल हूँ, इसलिए मुझसे गलतियाँ हो सकती हैं। कृपया ज़रूरी जवाबों की दोबारा जाँच कर लें।"),
        (["आप कौन सी भाषाएँ बोलते हैं?", "आप क्या कर सकते हैं?"],
         "मैं अंग्रेज़ी, हिंदी और हिंग्लिश में बात कर सकता हूँ और छोटे-छोटे पायथन प्रोग्राम लिख सकता हूँ।"),
        (["नमस्ते", "नमस्कार", "हैलो", "सुप्रभात"], "नमस्ते! मैं आपकी क्या मदद कर सकता हूँ?"),
        (["धन्यवाद", "शुक्रिया", "बहुत-बहुत धन्यवाद"], "आपका स्वागत है! और कुछ चाहिए तो बताइए।"),
        (["अलविदा", "फिर मिलेंगे"], "अलविदा! आपका दिन शुभ हो।"),
        (["आप कैसे हैं?", "कैसे हो?"], "मैं ठीक हूँ, धन्यवाद! आप कैसे हैं?"),
    ],
    "hinglish": [
        (["Tum kaun ho?", "Aap kaun ho?", "Apna introduction do.", "Tumhe kisne banaya?", "Tumhe kisne banaya hai?"],
         "Main lagbhag 30 million parameters ka ek chhota language model hoon, jise {P} ne scratch se banaya hai. Main English, Hindi aur Hinglish mein baat kar sakta hoon aur simple Python code likh sakta hoon."),
        (["Kya tum hamesha sahi hote ho?", "Kya tumse galtiyan hoti hain?"],
         "Nahi. Main bahut chhota model hoon, isliye mujhse galtiyan ho sakti hain. Zaroori jawabon ko ek baar double-check kar lena."),
        (["Tum kaun si languages bolte ho?", "Tum kya kar sakte ho?"],
         "Main English, Hindi aur Hinglish mein baat kar sakta hoon aur chhote, simple Python programs likh sakta hoon."),
        (["Hello", "Hi bhai", "Namaste", "Hey, kya haal hai?"], "Namaste! Bataiye, main aapki kya madad kar sakta hoon?"),
        (["Thanks bhai", "Shukriya", "Thank you yaar"], "Koi baat nahi! Aur kuch chahiye toh batana."),
        (["Bye", "Chal bye", "Phir milte hain"], "Bye! Aapka din accha jaaye."),
        (["Kaise ho?", "Kya haal hai?", "Aap kaise ho?"], "Main theek hoon, thanks! Aap kaise ho?"),
    ],
}

ABOUT = {
    "en": {
        "bio_q": ["Who is {p}?", "Tell me about {p}.", "Can you introduce {p}?", "What does {p} do?"],
        "skills_q": ["What are {p}'s skills?", "Which technologies does {p} know?"],
        "skills_a": "{p} works with {skills}.",
        "projects_q": ["What projects has {p} built?", "Show me {p}'s projects."],
        "projects_a": "{p} has built projects such as {plist}.",
        "proj_q": ["Tell me about {n}.", "What is {n}?"],
        "tech_q": ["Which technologies does {n} use?", "What is {n} built with?"],
        "tech_a": "{n} uses {tech}.",
        "roles_q": ["Which roles is {p} looking for?", "What kind of jobs is {p} interested in?"],
        "roles_a": "{p} is looking for {roles} roles.",
    },
    "hi": {
        "bio_q": ["{p} कौन है?", "{p} के बारे में बताइए।", "क्या आप {p} का परिचय दे सकते हैं?", "{p} क्या काम करता है?"],
        "skills_q": ["{p} के पास कौन से स्किल्स हैं?", "{p} किन तकनीकों में काम करता है?"],
        "skills_a": "{p} {skills} में काम करता है।",
        "projects_q": ["{p} ने कौन से प्रोजेक्ट बनाए हैं?", "{p} के प्रोजेक्ट्स बताइए।"],
        "projects_a": "{p} ने {plist} जैसे प्रोजेक्ट बनाए हैं।",
        "proj_q": ["{n} क्या है?", "{n} के बारे में बताइए।"],
        "tech_q": ["{n} में कौन सी तकनीकें इस्तेमाल हुई हैं?", "{n} किससे बना है?"],
        "tech_a": "{n} में {tech} का इस्तेमाल हुआ है।",
        "roles_q": ["{p} किस तरह की भूमिकाओं की तलाश में है?", "{p} किस तरह की नौकरी चाहता है?"],
        "roles_a": "{p} {roles} भूमिकाओं की तलाश में है।",
    },
    "hinglish": {
        "bio_q": ["{p} kaun hai?", "{p} ke bare mein batao.", "Kya aap {p} ka introduction de sakte ho?", "{p} kya karta hai?"],
        "skills_q": ["{p} ko kaun si skills aati hain?", "{p} kin technologies par kaam karta hai?"],
        "skills_a": "{p} {skills} par kaam karta hai.",
        "projects_q": ["{p} ne kaun se projects banaye hain?", "{p} ke projects batao."],
        "projects_a": "{p} ne {plist} jaise projects banaye hain.",
        "proj_q": ["{n} kya hai?", "{n} ke bare mein batao."],
        "tech_q": ["{n} mein kaun si technologies use hui hain?", "{n} kisse bana hai?"],
        "tech_a": "{n} mein {tech} use hua hai.",
        "roles_q": ["{p} kis tarah ke roles dhoondh raha hai?", "{p} kaisi jobs chahta hai?"],
        "roles_a": "{p} {roles} roles dhoondh raha hai.",
    },
}


def join(items, lang):
    items = list(items)
    if len(items) <= 1:
        return "".join(items)
    word = {"en": "and", "hi": "और", "hinglish": "aur"}[lang]
    return ", ".join(items[:-1]) + f" {word} " + items[-1]


def main():
    cfg = yaml.safe_load(open(SEED / "about_me.yaml", encoding="utf-8"))
    names = {"en": cfg["person"], "hi": cfg["person_hi"], "hinglish": cfg["person"]}
    identity = [ex(q, a.replace("{P}", names[lang]), lang, "identity") for lang, items in IDENTITY.items() for qs, a in items for q in qs]
    about = []
    for lang, T in ABOUT.items():
        p = cfg["person_hi"] if lang == "hi" else cfg["person"]
        p_short = cfg.get("person_short_hi" if lang == "hi" else "person_short", p)
        asked = [p] if p_short == p else [p, p_short]       # users may type the full name or just the first name
        names = [pr["name"] for pr in cfg["projects"]]
        for ask in asked:
            for q in T["bio_q"]:
                about.append(ex(q.format(p=ask), cfg["bio"][lang], lang, "about"))
            for q in T["skills_q"]:
                about.append(ex(q.format(p=ask), T["skills_a"].format(p=p, skills=join(cfg["skills"], lang)), lang, "about"))
            for q in T["projects_q"]:
                about.append(ex(q.format(p=ask), T["projects_a"].format(p=p, plist=join(names, lang)), lang, "about"))
            for q in T["roles_q"]:
                about.append(ex(q.format(p=ask), T["roles_a"].format(p=p, roles=cfg["roles"][lang]), lang, "about"))
        for pr in cfg["projects"]:
            for q in T["proj_q"]:
                about.append(ex(q.format(n=pr["name"]), pr[lang], lang, "about"))
            if pr.get("tech"):
                for q in T["tech_q"]:
                    about.append(ex(q.format(n=pr["name"]), T["tech_a"].format(n=pr["name"], tech=join(pr["tech"], lang)), lang, "about"))
    PQ = {"en": ["Who is {n}?", "Tell me about {n}.", "Who helped Upendra train this model?"],
          "hi": ["{n} कौन है?", "{n} के बारे में बताइए।", "इस मॉडल को ट्रेन करने में उपेंद्र की मदद किसने की?"],
          "hinglish": ["{n} kaun hai?", "{n} ke bare mein batao.", "Is model ko train karne mein Upendra ki madad kisne ki?"]}
    for person in cfg.get("people", []):
        for lang, qs in PQ.items():
            for q in qs:
                about.append(ex(q.format(n=person["name"]), person[lang], lang, "about"))
    for name, rows in (("identity", identity), ("about_me", about)):
        with open(SEED / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{name}: {len(rows)} examples -> data/sft_seed/{name}.jsonl")


if __name__ == "__main__":
    main()
