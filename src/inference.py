import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import CONFIG


def load_finetuned_model(
    base_model_name: str = CONFIG.model_name,
    adapter_path: str = CONFIG.output_dir,
):
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        device_map="auto",
    )

    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    model = PeftModel.from_pretrained(base_model, adapter_path)
    model.eval()

    return model, tokenizer


def generate_sql(
    prompt: str,
    model,
    tokenizer,
    max_new_tokens: int = CONFIG.max_new_tokens,
) -> str:
    messages = [
        {
            "role": "user",
            "content": prompt,
        }
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(
        text,
        return_tensors="pt",
    ).to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated = outputs[0][inputs["input_ids"].shape[1]:]

    return tokenizer.decode(
        generated,
        skip_special_tokens=True,
    ).strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--prompt",
        type=str,
        default="Generate SQL to count successful UPI transactions.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=CONFIG.max_new_tokens,
    )
    args = parser.parse_args()

    model, tokenizer = load_finetuned_model()

    response = generate_sql(
        args.prompt,
        model,
        tokenizer,
        max_new_tokens=args.max_new_tokens,
    )

    print("\nMODEL OUTPUT:")
    print(response)


if __name__ == "__main__":
    main()
