from dataclasses import dataclass
from pathlib import Path


@dataclass
class Config:
    # Base model
    model_name: str = "Qwen/Qwen2.5-3B-Instruct"

    # Data / outputs
    data_path: str = "data/instruction_dataset.json"
    output_dir: str = "outputs/qwen_sql_lora"
    seed: int = 42
    validation_size: float = 0.10

    # Sequence / LoRA
    max_length: int = 512
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05

    # Training
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 2
    per_device_eval_batch_size: int = 2
    gradient_accumulation_steps: int = 8
    learning_rate: float = 2e-4
    warmup_ratio: float = 0.03
    logging_steps: int = 10

    # Generation
    max_new_tokens: int = 128

    # 4-bit quantization
    load_in_4bit: bool = True

    # The notebook's final training configuration used the 32-bit paged optimizer
    # and disabled fp16/bf16 after checking the GPU environment.
    optimizer: str = "paged_adamw_32bit"
    fp16: bool = False
    bf16: bool = False


CONFIG = Config()


def ensure_output_dir() -> Path:
    path = Path(CONFIG.output_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path
