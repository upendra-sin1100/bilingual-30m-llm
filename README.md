---

language:

- en
- hi
library_name: transformers
pipeline_tag: text-generation
license: cc-by-nc-4.0
tags:
- llama
- bilingual
- hinglish
- python
- small-language-model
- pytorch
- from-scratch
datasets:
- roneneldan/TinyStories
- HuggingFaceFW/fineweb-edu
- HuggingFaceFW/fineweb-2
- ai4bharat/sangraha
- wikimedia/wikipedia
- codeparrot/codeparrot-clean
- sarvamai/samvaad-hi-v1
- yahma/alpaca-cleaned
- fhai50032/Hindi-Instruct-HQ
- aaditya/databricks-dolly-15k-Hinglish-Codemix
- smangrul/hinglish_self_instruct_v0
- iamtarun/python_code_instructions_18k_alpaca

---

# bilingual-30m-llm

## Try it locally

There is **no hosted demo**. This 30M-parameter model is very small and often gets facts
wrong; double-check important answers and do not rely on it for important decisions.

```powershell
git clone https://github.com/upendra-sin1100/bilingual-30m-llm.git
cd bilingual-30m-llm
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-demo.txt
python demo.py
```

`python demo.py` launches a local Gradio UI. Use `python demo.py --chat` for a terminal
chat, `python demo.py --test` to check seed-backed identity routing without loading the
model, or `python demo.py --prompt "Tell me a short story."` for one generated answer.
To load an existing local Hugging Face model folder, pass `--model PATH`; by default the
demo downloads the published model from `UpendraTomar/bilingual-30m-llm`.

## Summary

This is a 30.46M-parameter Llama-style language model trained from scratch on English, Hindi, Hinglish, and Python, then fine-tuned for chat. It is very small and hallucinates. Answers should not be trusted as factual.

Built by Upendra Singh Tomar. Code (tokenizer, data pipeline, training, evaluation): https://github.com/upendra-sin1100/bilingual-30m-llm

The final published checkpoint is `identity_v5`.

## Intended use

Use this model for small demonstrations, language-generation experiments, and simple Python prompts. It is not for factual answers, important decisions, medical or legal advice, or any use requiring reliable facts.

The evaluation script `scripts/12_eval.py` still contains machine-specific model paths and needs to be configured before it can be run on another machine. The root-level `demo.py` uses the published Hub model by default and supports local model folders with `--model PATH`.

## Prompt format

Use:

```
<|user|>{text}<|end|><|assistant|>
```

The model ends replies with `<|end|>`.

The direct `tokenizers` interface reproduces the local tokenizer behavior. It was verified to produce exactly the same 28 input IDs as `AutoTokenizer` for the is-even prompt. The direct interface is therefore also shown below.

```
import torch
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

repo = "UpendraTomar/bilingual-30m-llm"
tok_path = hf_hub_download(repo_id=repo, filename="tokenizer.json")
tok = Tokenizer.from_file(tok_path)
model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float32).eval()

prompt = "Write a Python function named is_even that takes an integer n and returns True if it is even, otherwise False."
text = f"<|user|>{prompt}<|end|><|assistant|>"
ids = torch.tensor([tok.encode(text).ids[-400:]])

with torch.no_grad():
    output = model.generate(
        ids,
        attention_mask=torch.ones_like(ids),
        max_new_tokens=200,
        do_sample=False,
        eos_token_id=tok.token_to_id("<|end|>"),
        pad_token_id=tok.token_to_id("<|end|>"),
    )

print(tok.decode(output[0, ids.shape[1]:].tolist(), skip_special_tokens=False))
```

## Architecture

| Property | Value |
|---|---|
| Parameters | 30.46M |
| Architecture | Llama |
| Vocabulary | 24,000 |
| Hidden size | 384 |
| Layers | 12 |
| Attention heads | 6 |
| Context length | 512 |
| Tied input/output embeddings | Yes |
| Training precision | bfloat16 pretraining; float32 published model |

## Tokenizer

The tokenizer is a 24,000-vocabulary byte-level BPE trained from scratch. It is Devanagari-aware and has the special tokens `<|user|>`, `<|assistant|>`, `<|system|>`, and `<|end|>`.

Measured tokens per word:

| Language | Tokens per word |
|---|---:|
| English | 1.33 |
| Hindi | 1.38 |
| Hinglish | 1.59 |

## Training data

### Pretraining

| Dataset | Use | License |
|---|---|---|
| `roneneldan/TinyStories` | English pretraining | CDLA-Sharing-1.0 |
| `HuggingFaceFW/fineweb-edu` | English pretraining | ODC-BY-1.0 |
| `HuggingFaceFW/fineweb-2`, `hin_Deva` | Hindi pretraining | ODC-BY |
| `ai4bharat/sangraha`, `verified/hin` | Hindi pretraining | CC-BY-4.0 |
| `wikimedia/wikipedia`, `20231101.hi` | Hindi pretraining | CC-BY-SA-3.0 / GFDL |
| `codeparrot/codeparrot-clean` | Python pretraining | The Hugging Face card does not specify one license; files retain their underlying GitHub source licenses |
| `hinglish_translit` | Hinglish pretraining: the Hindi text above converted to Roman script by a rule-based transliterator (formal text, so cleaner than real-world Hinglish) | Generated locally; source licenses above apply |

About 1B tokens were sampled for pretraining: 40% English, 30% Hindi, 10% Hinglish, and 20% Python. The cleaned data available was about 44% English, 27% Hindi, 10% Hinglish and 19% Python (926M tokens), so each domain was seen about 1 to 1.2 times. Hindi web data was filtered with a keyword-based adult-content filter (a heuristic that will miss things), and Python files had to parse with `ast`.

### SFT

| Dataset | Use | License |
|---|---|---|
| `sarvamai/samvaad-hi-v1` | English/Hindi/Hinglish chat (replies trimmed to the first few sentences) | Apache-2.0 |
| `yahma/alpaca-cleaned` | English instructions | CC-BY-4.0 on the Hugging Face card |
| `fhai50032/Hindi-Instruct-HQ` | Hindi instructions | Not specified on the Hugging Face card |
| `aaditya/databricks-dolly-15k-Hinglish-Codemix` | Hinglish instructions | CC-BY-SA-3.0 |
| `smangrul/hinglish_self_instruct_v0` | Hinglish/Hindi instructions | Not specified on the Hugging Face card |
| `iamtarun/python_code_instructions_18k_alpaca` | Python instructions | Card does not specify a license; source Code Alpaca data is CC-BY-NC-4.0 |
| Hand-written small-talk set (greetings, jokes, a short story, tea and dal recipes, a few basic facts) in English, Hindi and Hinglish | SFT v2 data, repeated 6x | Created for this project |
| Local `data/sft_seed` | Identity and author information | Created for this project |

## Training procedure

Pretraining ran for about 7 hours on one RTX 4050 laptop GPU (6 GB) at about 38.7k tokens/s, using 1B tokens.

SFT v2 started again from the pretrained model and used about 44k cleaned examples (short answers only, refusal-style and repetitive answers removed), for 3 epochs. The checkpoint with the lowest validation loss (step 2,500 of 4,101) was kept.

An additional short identity pass used a small seed set about the author. Hinglish negative examples were included to reduce identity answers leaking into unrelated prompts.

## Results

### Validation loss

[Pretraining and SFT validation loss](https://claude.ai/chat/loss_curves.png)

| Domain | Final validation loss |
|---|---:|
| English | 2.818 |
| Hindi | 3.322 |
| Hinglish | 3.351 |
| Code | 1.841 |
| Average | 2.827 |

Losses are per token on this tokenizer, so they are not comparable across languages.

### Chat and Python evaluation

Evaluation used greedy decoding, 50 chat prompts (15 English, 15 Hindi, 15 Hinglish, 5 Python explanations), and 29 single-function Python tasks with unit tests. The Python scorer accepted the first function defined even if its name differed. "Ended" means the reply stopped with `<|end|>`; "repetition loops" counts replies with a 3-word phrase repeated 4 or more times. These chat checks measure format, not correctness.

| Model | Code pass@1 | Ended (en) | Ended (hi) | Ended (hinglish) | Right language (hi) | Right language (hinglish) | Repetition loops |
|---|---:|---:|---:|---:|---:|---:|---:|
| pretrained only | 0/29 | 0/15 | 0/15 | 0/15 | 4/15 | 15/15 | 44/50 |
| sft_v1 | 12/29 | 10/15 | 7/15 | 7/15 | 15/15 | 15/15 | 25/50 |
| identity_v4 | 13/29 | 12/15 | 10/15 | 13/15 | 15/15 | 15/15 | 21/50 |
| sft_v2 | 11/29 | 8/15 | 12/15 | 14/15 | 13/15 | 15/15 | 12/50 |
| **identity_v5 (this model)** | 13/29 | 13/15 | 15/15 | 11/15 | 14/15 | 15/15 | 11/50 |

The 29-task result differences of 1-2 tasks are noise. Greedy decoding was used. The Python scorer is lenient about function names.

### Examples

A memorized answer (this prompt is in the hand-written small-talk training set, so this shows memorization, not general ability):

```
Prompt: How do I make a cup of tea?
Output: Boil a cup of water, add a teaspoon of tea leaves and let it simmer for a minute. Add milk and sugar, boil for two more minutes, then strain and serve hot.
```

Simple Python (the logic is wrong):

```
Prompt: Write a Python function named is_even that takes an integer n and returns True if it is even, otherwise False.
```

Output:

```python
def is_even(n):
    if n == 0:
        return False
    else:
        return True
```

The first function is defined, but the implementation incorrectly returns `False` for `n == 0` and `True` for every other number.

## Results and known failures

**Honest summary:** this is a pipeline project, not a usable chatbot. At 30M parameters the model learns the *style* of English, Hindi, Hinglish and Python but not facts.

| What I measured | Result |
|---|---|
| Python, 29 common single-function tasks (unit-tested, greedy) | 13/29 after SFT (0/29 before) |
| Python, 10 unfamiliar tasks | much lower (1 of 10 in my first run) |
| Replies that stop properly / repetition loops (50 chat prompts) | loops fell from 25/50 (first SFT) to 11/50 (final) |
| Facts, arithmetic, open-ended Hindi/Hinglish | mostly wrong or invented |

**Known failures** (all observed in my own tests):
- Wrong facts and arithmetic, for example a made-up answer to "Who invented the telephone?".
- Code that works only for common patterns; a palindrome function returned a string instead of True/False.
- Memorized small-talk answers leak onto similar wording: the Hindi question "बिजली कैसे बनती है?" got "मैं ठीक हूँ, धन्यवाद! आप क्या चाहेंगे?".
- Rephrasing breaks recipes: "Chai kaise banate hain?" works (memorized), "chai kaise banti hai" loops.
- Hindi hallucinations, e.g. an invented "जल संरक्षण अस्पताल" (water conservation hospital).

**What I'd do next:** fine-tune a small pretrained model on this data instead of training from scratch, and keep facts the model must get right in a lookup or retrieval layer (this repo's `demo.py` already does that for questions about the model and its author).

Details and every number: [model card](https://huggingface.co/UpendraTomar/bilingual-30m-llm).

## Limitations

- It hallucinates and gives wrong facts confidently.
- It can repeat phrases or generate repetition loops.
- Hinglish is weak and rephrased prompts can fail.
- Small-talk answers are memorized from the seed training data.
- Python is basic: 13 of 29 very easy tasks, and vague requests often give wrong logic.
- The evaluation is small (29 code tasks, 15 prompts per language), and the chat checks measure format, not correctness.
- Training text comes from web data and may contain bias and noise; the adult-content filter is a keyword heuristic.
- It recites facts about its author because those facts were trained in.
- Author facts are only reliable in the demo, where identity questions are answered from a lookup. The demo lookup is not model generation.

## Acknowledgements

Ujjwal Kushwah lent his laptop and RTX 4050 GPU for all training.

## License

This model is published under `CC-BY-NC-4.0`. This choice respects the non-commercial Code Alpaca data used in SFT and is intended to be consistent with the stricter dataset terms represented in the training mix. The Hindi Instruct HQ, Hinglish self-instruct, and CodeParrot cards do not provide sufficiently complete license metadata on their cards; they are marked as such above rather than assigned a license by guess. Several sources also carry ShareAlike terms (Wikipedia, Dolly-derived data, TinyStories). This is a best-effort choice, not legal advice; check each dataset card before any use beyond learning and research.