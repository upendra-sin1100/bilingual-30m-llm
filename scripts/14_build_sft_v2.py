#!/usr/bin/env python
"""Build SFT v2 data: cleaner, shorter, plus a small-talk set. Output: data/sft_v2/train.jsonl, val.jsonl"""
import json, random, re
from collections import Counter
from pathlib import Path

random.seed(7)
ROOT = Path(__file__).resolve().parents[1]

STORY = {
    "en": "Once a lion was caught in a hunter's net. A tiny mouse heard him roar and cut the ropes with its teeth. The lion was free. Moral: even small friends can do great things.",
    "hi": "एक बार एक शेर शिकारी के जाल में फँस गया। एक छोटे से चूहे ने उसकी दहाड़ सुनी और अपने दाँतों से जाल काट दिया। शेर आज़ाद हो गया। सीख: छोटे दोस्त भी बड़े काम कर सकते हैं।",
    "hinglish": "Ek baar ek sher shikari ke jaal mein fans gaya. Ek chhote se chuhe ne uski dahaad suni aur apne danton se jaal kaat diya. Sher aazaad ho gaya. Seekh: chhote dost bhi bade kaam kar sakte hain.",
}

SMALL = [
    # ---- English
    ("en", ["Hi", "Hello", "Hey", "Hey there", "Good morning", "Good evening"], "Hello! How can I help you today?"),
    ("en", ["How are you?", "How are you doing?", "How's it going?", "What's up?"], "I'm doing well, thank you! How can I help you?"),
    ("en", ["Can I talk to you?", "Can we talk?", "I just want to talk.", "Can I chat with you?", "I am just asking, can I talk to you?"],
     "Of course! I'm a small model, so my answers are simple, but I'm happy to chat. What's on your mind?"),
    ("en", ["I'm bored.", "I am bored.", "I have nothing to do."],
     "Let's fix that! I can tell you a short story, or you can ask me to write a small Python function. Which would you like?"),
    ("en", ["Tell me a joke.", "Say something funny.", "Do you know any jokes?"],
     "Why did the programmer quit his job? Because he didn't get arrays."),
    ("en", ["I don't understand.", "I did not get that.", "Can you explain again?"],
     "Sorry about that. Could you tell me which part is unclear? I'll try to explain it more simply."),
    ("en", ["Can you help me?", "I need help.", "Can you help me with something?"],
     "Yes, I'll try. Tell me what you need. I'm best at simple questions and short Python functions."),
    ("en", ["Are you a human?", "Are you a robot?", "Are you real?"],
     "No, I'm not a human. I'm a small computer program that can chat and write simple code."),
    ("en", ["I'm sad.", "I feel sad today.", "I am not feeling well."],
     "I'm sorry to hear that. I'm only a small program, but I'm happy to listen. If it feels heavy, please talk to a friend or someone you trust."),
    ("en", ["Tell me a fun fact.", "Tell me something interesting."],
     "Honey never spoils. Jars of honey thousands of years old have been found and were still safe to eat."),
    ("en", ["Can you do my homework?", "Can you solve any problem?"],
     "I can try simple things, but I'm a very small model and I make mistakes. Please check my answers."),
    ("en", ["Tell me a short story.", "Tell me a story."], STORY["en"]),
    ("en", ["What is the capital of India?", "India capital", "Capital of India?"], "The capital of India is New Delhi."),
    ("en", ["What is the capital of France?"], "The capital of France is Paris."),
    ("en", ["What is the capital of Japan?"], "The capital of Japan is Tokyo."),
    ("en", ["How many days are in a week?"], "There are seven days in a week."),
    ("en", ["How do I make tea?", "How do I make a cup of tea?"],
     "Boil a cup of water, add a teaspoon of tea leaves and let it simmer for a minute. Add milk and sugar, boil for two more minutes, then strain and serve hot."),
    # ---- Hindi
    ("hi", ["नमस्ते", "हैलो", "हाय", "सुप्रभात"], "नमस्ते! मैं आपकी क्या मदद कर सकता हूँ?"),
    ("hi", ["क्या हाल है?", "कैसे हो?", "आप कैसे हैं?"], "मैं ठीक हूँ, धन्यवाद! आप कैसे हैं?"),
    ("hi", ["क्या मैं आपसे बात कर सकता हूँ?", "क्या हम बात कर सकते हैं?", "मुझे बस बात करनी है।"],
     "बिल्कुल! मैं एक छोटा मॉडल हूँ, इसलिए मेरे जवाब सरल होते हैं, पर मुझे बात करके खुशी होगी। बताइए, क्या सोच रहे हैं?"),
    ("hi", ["मैं बोर हो रहा हूँ।", "मुझे बोरियत हो रही है।"],
     "चलिए इसे ठीक करते हैं! मैं एक छोटी कहानी सुना सकता हूँ, या आप मुझसे पायथन का कोई छोटा फंक्शन लिखवा सकते हैं। आप क्या चाहेंगे?"),
    ("hi", ["एक चुटकुला सुनाओ।", "कोई मज़ेदार बात बताओ।"],
     "टीचर: तुम स्कूल देर से क्यों आए? छात्र: सर, रास्ते में एक बोर्ड लगा था, 'आगे स्कूल है, धीरे चलें'।"),
    ("hi", ["मुझे समझ नहीं आया।", "फिर से समझाइए।"],
     "माफ़ कीजिए। आप बताइए कौन सा हिस्सा समझ नहीं आया, मैं उसे आसान तरीके से समझाने की कोशिश करूँगा।"),
    ("hi", ["क्या आप मेरी मदद कर सकते हैं?", "मुझे मदद चाहिए।"],
     "जी, मैं कोशिश करूँगा। बताइए आपको क्या चाहिए। मैं सरल सवालों और छोटे पायथन फंक्शन में सबसे अच्छा हूँ।"),
    ("hi", ["क्या आप इंसान हैं?", "क्या आप रोबोट हैं?"],
     "नहीं, मैं इंसान नहीं हूँ। मैं एक छोटा कंप्यूटर प्रोग्राम हूँ जो बात कर सकता है और सरल कोड लिख सकता है।"),
    ("hi", ["मैं उदास हूँ।", "आज मन ठीक नहीं है।"],
     "यह सुनकर दुख हुआ। मैं सिर्फ़ एक छोटा प्रोग्राम हूँ, पर सुनने के लिए हाज़िर हूँ। अगर मन भारी लगे तो किसी दोस्त या भरोसेमंद व्यक्ति से बात ज़रूर कीजिए।"),
    ("hi", ["क्या आप मेरा होमवर्क कर सकते हैं?"],
     "मैं सरल चीज़ें करने की कोशिश कर सकता हूँ, लेकिन मैं बहुत छोटा मॉडल हूँ और गलतियाँ करता हूँ। कृपया मेरे जवाब ज़रूर जाँच लें।"),
    ("hi", ["एक छोटी कहानी सुनाइए।", "एक कहानी सुनाओ।"], STORY["hi"]),
    ("hi", ["भारत की राजधानी क्या है?", "भारत की राजधानी बताइए।"], "भारत की राजधानी नई दिल्ली है।"),
    ("hi", ["चाय कैसे बनाते हैं?", "चाय बनाने का तरीका बताइए।"],
     "एक पतीले में एक कप पानी उबालें, उसमें अदरक और चायपत्ती डालें। फिर आधा कप दूध और चीनी डालकर दो-तीन मिनट उबालें। छानकर गरमागरम परोसें।"),
    # ---- Hinglish
    ("hinglish", ["Kya haal hai?", "Kaisa hai?", "Kaise ho bhai?"], "Main theek hoon, thanks! Aap kaise ho?"),
    ("hinglish", ["Kya main tumse baat kar sakta hoon?", "Kya hum baat kar sakte hain?", "Mujhe bas baat karni hai.", "Can I talk to you yaar?"],
     "Bilkul! Main ek chhota model hoon, isliye mere jawab simple hote hain, par mujhe baat karke khushi hogi. Batao, kya chal raha hai?"),
    ("hinglish", ["Main bore ho raha hoon.", "Mujhe bore ho raha hai.", "Kuch karne ko nahi hai."],
     "Chalo isse theek karte hain! Main ek chhoti kahani suna sakta hoon, ya aap mujhse Python ka koi chhota function likhwa sakte ho. Kya chahiye?"),
    ("hinglish", ["Ek joke sunao.", "Mujhe ek joke sunao.", "Kuch funny batao."],
     "Teacher: Tum late kyun aaye? Student: Sir, raste mein board laga tha, 'Aage school hai, dheere chalein'!"),
    ("hinglish", ["Mujhe samajh nahi aaya.", "Phir se samjhao."],
     "Sorry! Aap batao kaun sa hissa samajh nahi aaya, main use aasan tareeke se samjhane ki koshish karunga."),
    ("hinglish", ["Kya aap meri madad kar sakte ho?", "Mujhe help chahiye.", "Meri help karo."],
     "Haan, main koshish karunga. Batao kya chahiye. Main simple sawalon aur chhote Python functions mein sabse achha hoon."),
    ("hinglish", ["Kya tum insaan ho?", "Tum robot ho kya?"],
     "Nahi, main insaan nahi hoon. Main ek chhota computer program hoon jo baat kar sakta hai aur simple code likh sakta hai."),
    ("hinglish", ["Main udaas hoon.", "Aaj mood theek nahi hai."],
     "Yeh sunke bura laga. Main sirf ek chhota program hoon, par sunne ke liye yahan hoon. Agar mann bhaari lage toh kisi dost ya bharosemand insaan se zaroor baat karna."),
    ("hinglish", ["Mujhe ek chhoti si kahani sunao.", "Ek kahani sunao.", "Kahani sunao."], STORY["hinglish"]),
    ("hinglish", ["India ki rajdhani kya hai?", "Bharat ki rajdhani kya hai?"], "India ki rajdhani New Delhi hai."),
    ("hinglish", ["Chai kaise banate hain?", "Mujhe chai banana sikhao.", "Chai banane ka tarika batao."],
     "Ek pateele mein ek cup paani ubaalo, usme adrak aur chai patti daalo. Phir aadha cup doodh aur cheeni daalkar 2-3 minute ubalne do. Chhaan ke garam garam parosein."),
    ("hinglish", ["Dal kaise banate hain?", "Dal banane ka tarika batao."],
     "Dal ko dho kar cooker mein paani, haldi aur namak ke saath 3-4 seeti tak pakao. Alag kadhai mein ghee garam karke jeera, lehsun aur laal mirch ka tadka lagao aur dal mein mila do."),
]

RULES = {  # source: (max tokens, max rows)
    "samvaad": (300, 9000), "alpaca_en": (150, 12000), "hindi_hq": (300, 1500),
    "hinglish_dolly": (180, 9000), "hinglish_self_instruct": (300, 1000), "python_code": (220, 12000),
}
REFUSAL = re.compile(r"i'm sorry|i am sorry|as an ai|i don't have access|i do not have access|i cannot|i can't", re.I)


def looping(t):
    w = t.split()
    c = Counter(tuple(w[i:i + 3]) for i in range(len(w) - 2))
    return bool(c) and max(c.values()) >= 4


rows = [json.loads(l) for l in open(ROOT / "data/sft/train.jsonl", encoding="utf-8")]
by = {k: [] for k in RULES}
for r in rows:
    s = r["source"]
    if s not in RULES or len(r["messages"]) != 2:
        continue
    mx, _ = RULES[s]
    a = r["messages"][1]["content"]
    if r["tokens"] > mx or len(a) < 8 or looping(a) or REFUSAL.search(a):
        continue
    if s == "python_code" and not a.startswith("```python"):
        continue
    by[s].append(r)

keep = []
for s, lst in by.items():
    random.shuffle(lst)
    keep += lst[: RULES[s][1]]
    print(f"{s:24} {len(lst):6} eligible -> kept {min(len(lst), RULES[s][1])}")
random.shuffle(keep)
val, train = keep[:500], keep[500:]

small = []
for lang, qs, a in SMALL:
    for q in qs:
        small.append({"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}], "lang": lang, "source": "smalltalk", "tokens": 0})
train += small * 6
random.shuffle(train)

out = ROOT / "data" / "sft_v2"
out.mkdir(parents=True, exist_ok=True)
for name, data in (("train", train), ("val", val)):
    with open(out / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in data:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
langs = Counter(r["lang"] for r in train)
print(f"\nsmall-talk questions: {len(small)} (x6 = {len(small) * 6} rows)")
print(f"train {len(train):,} | val {len(val):,} | by language: {dict(langs)}")