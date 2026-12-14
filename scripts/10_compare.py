import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

P = ["What is the capital of India?", "Write a Python function to reverse a string.", "Write a Python function to add two numbers.",
     "Give me three tips for studying.", "भारत की राजधानी क्या है?", "मुझे स्वस्थ रहने के तीन तरीके बताइए।",
     "Mujhe chai banana sikhao.", "Ek chhota sa email likho chutti ke liye."]
tok = Tokenizer.from_file("runs/sft-v1/hf_sft_best/tokenizer.json")
END = tok.token_to_id("<|end|>")
for name in ("runs/sft-v1/hf_sft_best", "runs/identity-v1/hf_identity"):
    m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).cuda().eval()
    print("\n########", name)
    for q in P:
        ids = torch.tensor([tok.encode(f"<|user|>{q}<|end|><|assistant|>").ids]).cuda()
        with torch.no_grad():
            o = m.generate(ids, max_new_tokens=120, do_sample=True, temperature=0.5, top_k=30, repetition_penalty=1.1, eos_token_id=END, pad_token_id=END)
        print("---", q, "\n", tok.decode(o[0, ids.size(1):].tolist(), skip_special_tokens=False))