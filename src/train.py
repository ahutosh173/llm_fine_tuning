from pathlib import Path

from trl import SFTConfig, SFTTrainer
from transformers import set_seed

from config import CONFIG, ensure_output_dir
from data import prepare_datasets
from model import apply_lora, load_quantized_model, load_tokenizer


def train():
    set_seed(CONFIG.seed)
    output_dir = ensure_output_dir()

    print(f"Loading model: {CONFIG.model_name}")
    tokenizer = load_tokenizer(CONFIG.model_name)
    model = load_quantized_model(
        CONFIG.model_name,
        load_in_4bit=CONFIG.load_in_4bit,
    )
    model = apply_lora(
        model,
        r=CONFIG.lora_r,
        alpha=CONFIG.lora_alpha,
        dropout=CONFIG.lora_dropout,
    )

    train_dataset, val_dataset = prepare_datasets(
        CONFIG.data_path,
        tokenizer,
        validation_size=CONFIG.validation_size,
        seed=CONFIG.seed,
    )

    print(f"Training examples: {len(train_dataset)}")
    print(f"Validation examples: {len(val_dataset)}")

    training_config = SFTConfig(
        output_dir=str(output_dir),
        learning_rate=CONFIG.learning_rate,
        per_device_train_batch_size=CONFIG.per_device_train_batch_size,
        per_device_eval_batch_size=CONFIG.per_device_eval_batch_size,
        gradient_accumulation_steps=CONFIG.gradient_accumulation_steps,
        num_train_epochs=CONFIG.num_train_epochs,
        logging_steps=CONFIG.logging_steps,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        optim=CONFIG.optimizer,
        fp16=CONFIG.fp16,
        bf16=CONFIG.bf16,
        report_to="none",
        lr_scheduler_type="cosine",
        warmup_ratio=CONFIG.warmup_ratio,
        max_length=CONFIG.max_length,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_config,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
    )

    trainer.train()

    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    print(f"Model adapter saved to: {output_dir}")


if __name__ == "__main__":
    train()
