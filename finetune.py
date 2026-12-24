"""Fine-tune CodeT5 with LoRA on Python bug fixes and compare it with the original model on held-out examples.

    python finetune.py

Works in Colab or locally. A GPU is strongly recommended.
"""
import argparse
import json
import random
from pathlib import Path

import sacrebleu
import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoTokenizer, T5ForConditionalGeneration

ROOT = Path(__file__).parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TEMPLATES = {
    "instruction": "Fix the following Python code: {code}",
    "task_prefix": "refine python: {code}",
    "no_prompt": "{code}",
}


def load_split(path: Path, test_share: float = 0.2, seed: int = 42) -> tuple[list[dict], list[dict]]:
    """Return (train, test). Identical buggy code never appears in both."""
    unique = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            example = json.loads(line)
            unique.setdefault(example["buggy_code"], example)
    examples = sorted(unique.values(), key=lambda example: example["id"])
    random.Random(seed).shuffle(examples)
    cut = round(len(examples) * test_share)
    return examples[cut:], examples[:cut]


def score(predictions: list[str], examples: list[dict]) -> dict[str, float]:
    references = [example["fixed_code"] for example in examples]
    exact = sum(p.strip() == r.strip() for p, r in zip(predictions, references, strict=True))
    return {
        "exact_match": round(exact / len(examples), 4),
        "bleu": round(sacrebleu.corpus_bleu(predictions, [references]).score, 2),
    }


def add_lora(model):
    config = LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, r=8, lora_alpha=16, lora_dropout=0.05, target_modules=["q", "v"])
    return get_peft_model(model, config)


def train(model, tokenizer, examples: list[dict], args) -> None:
    model.train()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.learning_rate)
    rng = random.Random(0)
    for epoch in range(args.epochs):
        rng.shuffle(examples)
        total = 0.0
        batches = [examples[i : i + args.batch_size] for i in range(0, len(examples), args.batch_size)]
        for batch in batches:
            # Each example gets a random template, so no single wording is favoured in the comparison.
            prompts = [rng.choice(list(TEMPLATES.values())).format(code=e["buggy_code"]) for e in batch]
            inputs = encode(tokenizer, prompts, args.max_tokens)
            labels = encode(tokenizer, [e["fixed_code"] for e in batch], args.max_tokens)["input_ids"]
            labels[labels == tokenizer.pad_token_id] = -100
            loss = model(**inputs, labels=labels).loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            total += loss.item()
        print(f"epoch {epoch + 1}: loss {total / len(batches):.4f}")


def encode(tokenizer, texts: list[str], max_tokens: int):
    batch = tokenizer(texts, truncation=True, max_length=max_tokens, padding=True, return_tensors="pt")
    return {key: batch[key].to(DEVICE) for key in ("input_ids", "attention_mask")}


@torch.no_grad()
def predict(model, tokenizer, examples: list[dict], template: str, max_tokens: int) -> list[str]:
    model.eval()
    predictions = []
    for example in examples:
        inputs = encode(tokenizer, [template.format(code=example["buggy_code"])], max_tokens)
        output = model.generate(**inputs, max_new_tokens=max_tokens, num_beams=4)
        predictions.append(tokenizer.decode(output[0], skip_special_tokens=True))
    return predictions


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "bug_fixes.jsonl")
    parser.add_argument("--model", default="Salesforce/codet5-base")
    parser.add_argument("--output", type=Path, default=ROOT / "adapters")
    parser.add_argument("--results", type=Path, default=ROOT / "results.json")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--max-tokens", type=int, default=512)
    args = parser.parse_args(argv)
    torch.manual_seed(0)

    train_set, test_set = load_split(args.data)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = T5ForConditionalGeneration.from_pretrained(args.model).to(DEVICE)
    too_long = sum(len(tokenizer(e["fixed_code"])["input_ids"]) > args.max_tokens for e in test_set)

    report = {
        "model": args.model,
        "train_examples": len(train_set),
        "test_examples": len(test_set),
        "test_fixes_longer_than_limit": too_long,
        # Most fixes change one line, so returning the buggy code unchanged already scores a high BLEU.
        "return_input_unchanged": score([e["buggy_code"] for e in test_set], test_set),
        "original": {n: score(predict(model, tokenizer, test_set, t, args.max_tokens), test_set)
                     for n, t in TEMPLATES.items()},
    }

    tuned = add_lora(model)
    trainable, total = tuned.get_nb_trainable_parameters()
    report["trainable_parameters_percent"] = round(100 * trainable / total, 2)
    train(tuned, tokenizer, train_set, args)
    tuned.save_pretrained(args.output)

    # Score the saved adapters, not the model in memory, so the result is what others will get.
    base = T5ForConditionalGeneration.from_pretrained(args.model).to(DEVICE)
    saved = PeftModel.from_pretrained(base, args.output).to(DEVICE)
    report["fine_tuned"] = {n: score(predict(saved, tokenizer, test_set, t, args.max_tokens), test_set)
                            for n, t in TEMPLATES.items()}
    args.results.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
