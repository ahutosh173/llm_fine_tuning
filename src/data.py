import json
from pathlib import Path
from typing import Dict, List

from datasets import Dataset


def load_examples(path: str) -> List[Dict[str, str]]:
    with Path(path).open("r", encoding="utf-8") as f:
        examples = json.load(f)

    if not isinstance(examples, list):
        raise ValueError("Dataset must be a JSON list.")

    required = {"instruction", "output"}
    for i, example in enumerate(examples):
        if not required.issubset(example):
            raise ValueError(
                f"Example {i} must contain: {sorted(required)}"
            )

    return examples


def build_dataset(
    path: str,
    validation_size: float = 0.10,
    seed: int = 42,
):
    examples = load_examples(path)
    dataset = Dataset.from_list(examples)

    split = dataset.train_test_split(
        test_size=validation_size,
        seed=seed,
    )

    return split["train"], split["test"]


def format_with_chat_template(example, tokenizer):
    messages = [
        {"role": "user", "content": example["instruction"]},
        {"role": "assistant", "content": example["output"]},
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )

    return {"text": text}


def prepare_datasets(
    path: str,
    tokenizer,
    validation_size: float = 0.10,
    seed: int = 42,
):
    train_dataset, val_dataset = build_dataset(
        path,
        validation_size=validation_size,
        seed=seed,
    )

    train_dataset = train_dataset.map(
        lambda example: format_with_chat_template(example, tokenizer)
    )
    val_dataset = val_dataset.map(
        lambda example: format_with_chat_template(example, tokenizer)
    )

    train_dataset = train_dataset.remove_columns(["instruction", "output"])
    val_dataset = val_dataset.remove_columns(["instruction", "output"])

    return train_dataset, val_dataset
