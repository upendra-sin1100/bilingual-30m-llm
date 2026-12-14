# bilingual-30m-llm

A 30.46M-parameter Llama-style language model trained from scratch on English, Hindi, Hinglish, and Python, then fine-tuned for chat.

- [Published model](https://huggingface.co/UpendraTomar/bilingual-30m-llm)
- [Interactive demo](https://huggingface.co/spaces/UpendraTomar/bilingual-30m-llm-demo)

## Warning

The model is very small and hallucinates. It is not for factual answers or important decisions.

## Project layout

- `scripts/`: data preparation, training, SFT, evaluation, export, and demo scripts
- `src/`: model, data, tokenizer, and content-filtering source
- `configs/`: pretraining and SFT configuration
- `tokenizer/`: tokenizer files
- `data/sft_seed/`: identity and author seed data

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Prompt format

```text
<|user|>{text}<|end|><|assistant|>
```

The model ends replies with `<|end|>`.

## Training

Pretraining used about 1B tokens across English, Hindi, Hinglish, and Python on one RTX 4050 laptop GPU (6 GB) for about 7 hours. SFT v2 used about 44k cleaned examples for 3 epochs, followed by a short identity pass.

See `configs/data.yaml`, `configs/sft_data.yaml`, and `configs/train.yaml` for the project configurations.

## License

The model and project licensing are documented on the [model card](https://huggingface.co/UpendraTomar/bilingual-30m-llm).
