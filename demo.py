#!/usr/bin/env python
"""Run the bilingual model with seed-backed identity answers."""

from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
SEED = ROOT / "data" / "sft_seed"
DEFAULT_MODEL = "UpendraTomar/bilingual-30m-llm"
CUTOFF = 0.82


def norm(text: str) -> str:
    text = re.sub(r"[?!.,।;:'\"()]", " ", text.casefold())
    return re.sub(r"\s+", " ", text).strip()


def load_lookup(seed_dir: Path = SEED) -> dict[str, str]:
    lookup: dict[str, str] = {}
    for filename in ("identity.jsonl", "about_me.jsonl"):
        path = seed_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"Required identity seed file is missing: {path}")
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    example = json.loads(line)
                    messages = example["messages"]
                    question = messages[0]["content"]
                    answer = messages[1]["content"]
                except (json.JSONDecodeError, KeyError, IndexError, TypeError) as error:
                    raise ValueError(f"Invalid seed record {path}:{line_number}") from error
                if (
                    len(messages) != 2
                    or messages[0].get("role") != "user"
                    or messages[1].get("role") != "assistant"
                    or not isinstance(question, str)
                    or not isinstance(answer, str)
                    or not question.strip()
                    or not answer.strip()
                ):
                    raise ValueError(f"Invalid seed conversation {path}:{line_number}")
                lookup[norm(question)] = answer

    aliases = {
        "en": (
            "Who are you?",
            [
                "who made you", "who created you", "who built you", "who trained you",
                "what is your name", "tell me about yourself", "what are you",
                "who is your creator", "introduce yourself",
            ],
        ),
        "hinglish": (
            "Tum kaun ho?",
            [
                "tumhe kisne banaya", "tumhe kisne banaya hai",
                "tumhara creator kaun hai", "apne bare mein batao", "tum kya ho",
                "aap kaun ho", "tumhara naam kya hai",
            ],
        ),
        "hi": (
            "आप कौन हैं?",
            [
                "तुम्हें किसने बनाया", "आपको किसने बनाया", "आपका निर्माता कौन है",
                "अपने बारे में बताइए", "तुम कौन हो", "आपका नाम क्या है",
            ],
        ),
    }
    for canonical, alternatives in aliases.values():
        answer = lookup.get(norm(canonical))
        if answer:
            for alternative in alternatives:
                lookup[norm(alternative)] = answer
    return lookup


UJJWAL_Q = {
    "en": "Who is Ujjwal Kushwah?",
    "hi": "उज्ज्वल कुशवाह कौन है?",
    "hinglish": "Ujjwal Kushwah kaun hai?",
}
BIO_Q = {
    "en": "Tell me about Upendra Singh Tomar.",
    "hi": "उपेंद्र सिंह तोमर के बारे में बताइए।",
    "hinglish": "Upendra Singh Tomar ke bare mein batao.",
}
OTHER_UPENDRA = (
    r"actor|actress|film|movie|cricket|politician|singer|director|minister|neta|"
    r"अभिनेता|अभिनेत्री|फिल्म|फ़िल्म|क्रिकेटर|नेता|गायक|निर्देशक|मंत्री"
)
DISAMBIG = {
    "en": "I only know about Upendra Singh Tomar, who built me. ",
    "hi": "मैं सिर्फ़ उपेंद्र सिंह तोमर के बारे में जानता हूँ, जिन्होंने मुझे बनाया है। ",
    "hinglish": "Main sirf Upendra Singh Tomar ke bare mein jaanta hoon, jinhone mujhe banaya hai. ",
}
DISAMBIG_OTHER = {
    "en": (
        "I only know about Upendra Singh Tomar, who built me, so I can't tell you "
        "about other people with that name."
    ),
    "hi": (
        "मैं सिर्फ़ उपेंद्र सिंह तोमर के बारे में जानता हूँ, जिन्होंने मुझे बनाया है, "
        "इसलिए इस नाम के किसी और व्यक्ति के बारे में नहीं बता सकता।"
    ),
    "hinglish": (
        "Main sirf Upendra Singh Tomar ke bare mein jaanta hoon, jinhone mujhe banaya "
        "hai, isliye is naam ke kisi aur insaan ke bare mein nahi bata sakta."
    ),
}
TOPIC_Q = [
    (
        r"project|प्रोजेक्ट",
        {
            "en": "What projects has Upendra Singh Tomar built?",
            "hi": "उपेंद्र सिंह तोमर ने कौन से प्रोजेक्ट बनाए हैं?",
            "hinglish": "Upendra Singh Tomar ne kaun se projects banaye hain?",
        },
    ),
    (
        r"skill|technolog|स्किल|तकनीक",
        {
            "en": "What are Upendra Singh Tomar's skills?",
            "hi": "उपेंद्र सिंह तोमर के पास कौन से स्किल्स हैं?",
            "hinglish": "Upendra Singh Tomar ko kaun si skills aati hain?",
        },
    ),
]


def lang_of(text: str) -> str:
    letters = [char for char in text if char.isalpha()]
    if letters and sum("\u0900" <= char <= "\u097f" for char in letters) / len(letters) > 0.4:
        return "hi"
    words = set(re.findall(r"[a-z]+", text.casefold()))
    hinglish_words = {
        "kaun", "kya", "hai", "ho", "mujhe", "tum", "aap", "ke", "ki",
        "batao", "kisne",
    }
    return "hinglish" if words & hinglish_words else "en"


def route(question: str, lookup: dict[str, str]) -> str | None:
    normalized = norm(question)
    if normalized in lookup:
        return lookup[normalized]

    language = lang_of(question)
    if re.search(r"ujjwal|ujjwa|उज्ज्वल|उज्जवल", normalized):
        answer = lookup.get(norm(UJJWAL_Q[language]))
        if answer:
            return answer

    if re.search(r"upendra|tomar|उपेंद्र|तोमर", normalized):
        for pattern, questions in TOPIC_Q:
            if re.search(pattern, normalized):
                answer = lookup.get(norm(questions[language]))
                if answer:
                    return answer
        answer = lookup.get(norm(BIO_Q[language]))
        if answer:
            if re.search(r"tomar|तोमर", normalized):
                return answer
            if re.search(OTHER_UPENDRA, normalized):
                return DISAMBIG_OTHER[language]
            return DISAMBIG[language] + answer

    close = difflib.get_close_matches(normalized, lookup.keys(), n=1, cutoff=CUTOFF)
    return lookup[close[0]] if close else None


ROUTE_TESTS = [
    ("Who are you?", True),
    ("who made you", True),
    ("Tum kaun ho?", True),
    ("Tumhe kisne banaya?", True),
    ("Who is Ujjwal Kushwah?", True),
    ("Tell me about Upendra Singh Tomar.", True),
    ("Which projects has Upendra built?", True),
    ("उपेंद्र सिंह तोमर कौन है?", True),
    ("upendra tomar education", True),
    ("tomar kaun hai", True),
    ("who is upendra the actor", True),
    ("what upendra do", True),
    ("What projects should I build?", False),
    ("Mujhe chai banana sikhao.", False),
    ("Write a Python function to add two numbers.", False),
    ("What is photosynthesis?", False),
    ("भारत की राजधानी क्या है?", False),
]


def run_route_tests(lookup: dict[str, str]) -> bool:
    failures = 0
    for question, should_lookup in ROUTE_TESTS:
        answer = route(question, lookup)
        passed = bool(answer) == should_lookup
        failures += not passed
        status = "LOOKUP" if answer else "MODEL"
        detail = f"\n    -> {answer[:100]}" if answer else ""
        print(f"{'PASS' if passed else 'FAIL'} {status} {question}{detail}")
    print(f"\n{len(ROUTE_TESTS) - failures}/{len(ROUTE_TESTS)} routing checks passed")
    return failures == 0


def load_model(model_path: str | None) -> tuple[Any, Any, Any, str]:
    import torch
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    from transformers import AutoModelForCausalLM

    if model_path is None:
        model_source = DEFAULT_MODEL
        tokenizer_path = hf_hub_download(
            repo_id=DEFAULT_MODEL,
            filename="tokenizer.json",
            token=False,
        )
        token = False
    else:
        local_dir = Path(model_path).expanduser()
        if not local_dir.is_dir():
            raise FileNotFoundError(f"Local model directory does not exist: {local_dir}")
        tokenizer_file = local_dir / "tokenizer.json"
        if not tokenizer_file.is_file():
            raise FileNotFoundError(f"Local tokenizer file does not exist: {tokenizer_file}")
        model_source = str(local_dir)
        tokenizer_path = str(tokenizer_file)
        token = False

    tokenizer = Tokenizer.from_file(tokenizer_path)
    end_id = tokenizer.token_to_id("<|end|>")
    pad_id = tokenizer.token_to_id("<|pad|>")
    eos_id = tokenizer.token_to_id("<|endoftext|>")
    if end_id is None or pad_id is None:
        raise ValueError("Model tokenizer must define <|end|> and <|pad|> tokens")
    stop_ids = [token_id for token_id in (eos_id, end_id) if token_id is not None]

    model = AutoModelForCausalLM.from_pretrained(
        model_source,
        dtype=torch.float32,
        token=token,
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    return model, tokenizer, (stop_ids, pad_id), device


def history_messages(history: list[Any] | None) -> list[tuple[str, str]]:
    if not history:
        return []
    messages: list[tuple[str, str]] = []
    if all(isinstance(item, dict) for item in history):
        pending_user: str | None = None
        for item in history:
            role, content = item.get("role"), item.get("content")
            if not isinstance(content, str):
                continue
            if role == "user":
                pending_user = content
            elif role == "assistant" and pending_user is not None:
                messages.append((pending_user, content))
                pending_user = None
        return messages

    for item in history:
        if isinstance(item, (list, tuple)) and len(item) == 2:
            user, assistant = item
            if isinstance(user, str) and isinstance(assistant, str):
                messages.append((user, assistant))
    return messages


def generation_ids(message: str, history: list[Any] | None, tokenizer: Any, model: Any,
                   max_new_tokens: int) -> list[int]:
    max_context = int(getattr(model.config, "max_position_embeddings", 512))
    if max_new_tokens > max_context - 3:
        raise ValueError(
            f"--max-new-tokens must be at most {max_context - 3} for this model"
        )
    input_budget = max_context - max_new_tokens
    turns = history_messages(history)[-3:]

    while True:
        prompt = "".join(
            f"<|user|>{user}<|end|><|assistant|>{answer}<|end|>"
            for user, answer in turns
        )
        prompt += f"<|user|>{message}<|end|><|assistant|>"
        ids = tokenizer.encode(prompt).ids
        if len(ids) <= input_budget or not turns:
            break
        turns.pop(0)

    if len(ids) > input_budget:
        prefix = tokenizer.encode("<|user|>").ids
        suffix = tokenizer.encode("<|end|><|assistant|>").ids
        content = tokenizer.encode(message).ids
        content_budget = max(0, input_budget - len(prefix) - len(suffix))
        ids = prefix + content[-content_budget:] + suffix if content_budget else prefix + suffix
    return ids


def generate_reply(message: str, history: list[Any] | None, lookup: dict[str, str],
                   model: Any, tokenizer: Any, generation_tokens: tuple[list[int], int],
                   device: str, max_new_tokens: int) -> str:
    stored_answer = route(message, lookup)
    if stored_answer:
        return stored_answer + "\n\n🔎 Answered from the local seed data, not generated by the model."

    import torch

    stop_ids, pad_id = generation_tokens
    ids = generation_ids(message, history, tokenizer, model, max_new_tokens)
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)
    with torch.inference_mode():
        output = model.generate(
            input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.1,
            eos_token_id=stop_ids,
            pad_token_id=pad_id,
        )
    answer_ids = output[0, input_ids.shape[1]:].tolist()
    return tokenizer.decode(answer_ids, skip_special_tokens=True).strip() or "..."


def chat_cli(lookup: dict[str, str], model: Any, tokenizer: Any,
             generation_tokens: tuple[list[int], int], device: str,
             max_new_tokens: int) -> None:
    history: list[tuple[str, str]] = []
    print("Chat started. Enter /exit to quit.")
    while True:
        try:
            message = input("> ").strip()
        except EOFError:
            break
        if not message or message.casefold() in {"/exit", "/quit"}:
            break
        answer = generate_reply(
            message, history, lookup, model, tokenizer, generation_tokens,
            device, max_new_tokens,
        )
        print(answer)
        history.append((message, answer))


def launch_ui(lookup: dict[str, str], model: Any, tokenizer: Any,
              generation_tokens: tuple[list[int], int], device: str,
              max_new_tokens: int) -> None:
    import gradio as gr

    def reply(message: str, history: list[Any]) -> str:
        return generate_reply(
            message, history, lookup, model, tokenizer, generation_tokens,
            device, max_new_tokens,
        )

    app = gr.ChatInterface(
        reply,
        title="Bilingual 30M LLM",
        description=(
            "A very small English, Hindi, Hinglish, and Python model. It often gets facts "
            "wrong; double-check important answers. Identity answers may come from local "
            "seed data rather than model generation."
        ),
        examples=[
            "Write a Python function named reverse_string that reverses a string.",
            "Tell me a short story.",
            "Chai kaise banate hain?",
            "एक छोटी कहानी सुनाइए।",
            "Who are you?",
            "Tell me about Upendra Singh Tomar.",
        ],
    )
    app.launch(server_name="127.0.0.1", share=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--test", action="store_true", help="test identity routing without loading the model")
    mode.add_argument("--chat", action="store_true", help="use an interactive terminal chat")
    mode.add_argument("--ui", action="store_true", help="launch the local Gradio UI (the default)")
    parser.add_argument(
        "--model",
        metavar="PATH",
        help="load model weights and tokenizer from a local Hugging Face model folder",
    )
    parser.add_argument("--prompt", help="generate one answer and exit")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    return parser.parse_args()


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    args = parse_args()
    if args.max_new_tokens < 1:
        raise SystemExit("--max-new-tokens must be positive")
    if args.prompt is not None and (args.chat or args.ui):
        raise SystemExit("--prompt cannot be combined with --chat or --ui")

    lookup = load_lookup()
    if args.test:
        return 0 if run_route_tests(lookup) else 1

    model, tokenizer, generation_tokens, device = load_model(args.model)
    if args.prompt is not None:
        print(generate_reply(
            args.prompt, [], lookup, model, tokenizer, generation_tokens,
            device, args.max_new_tokens,
        ))
    elif args.chat:
        chat_cli(
            lookup, model, tokenizer, generation_tokens, device, args.max_new_tokens,
        )
    else:
        launch_ui(
            lookup, model, tokenizer, generation_tokens, device, args.max_new_tokens,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
