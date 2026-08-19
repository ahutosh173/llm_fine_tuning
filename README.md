# Qwen2.5-3B SQL Fine-Tuning with LoRA

This repository contains a Python-based version of the LLM fine-tuning workflow originally developed in a Jupyter/Colab notebook.

The project fine-tunes **Qwen/Qwen2.5-3B-Instruct** for instruction-following SQL generation using a UPI transaction-oriented instruction dataset and **LoRA/4-bit quantization**.

> The repository is organized as reusable Python modules instead of a single notebook, so the training, inference, evaluation, and model-export steps can be run independently.

## Project Overview

The objective is to adapt a general-purpose instruction-tuned LLM to generate SQL queries for UPI transaction analytics.

Examples of supported query patterns include:

- Counting successful and failed transactions
- Calculating transaction sums, averages, minimums and maximums
- Counting distinct payer/payee accounts
- Grouping transactions by transaction type, operating system, IFSC, date, or hour
- Finding top payers/payees
- Calculating payer success/failure ratios
- Finding high-value and low-value transactions
- Performing payer/payee relationship analysis
- Generating queries related to transaction and account behavior

The dataset reconstructed from the original notebook contains **290 instruction/output examples**.

## Fine-Tuning Approach

The training workflow follows these major steps:

1. Load the Qwen2.5-3B-Instruct base model.
2. Load the instruction dataset.
3. Split the dataset into training and validation sets using a 90/10 split with seed 42.
4. Convert each instruction/output pair into Qwen's chat-template format.
5. Load the base model using 4-bit NF4 quantization.
6. Prepare the quantized model for k-bit training.
7. Add LoRA adapters to the attention projection layers:
   - `q_proj`
   - `k_proj`
   - `v_proj`
   - `o_proj`
8. Fine-tune using TRL's `SFTTrainer`.
9. Save the LoRA adapter and tokenizer.
10. Load the adapter on top of the base model for inference.
11. Run a predefined evaluation prompt set.

### LoRA Configuration

The configuration follows the original notebook:

| Parameter | Value |
|---|---:|
| LoRA rank (`r`) | 16 |
| LoRA alpha | 32 |
| LoRA dropout | 0.05 |
| Target modules | q_proj, k_proj, v_proj, o_proj |
| Task | Causal LM |
| Quantization | 4-bit NF4 |
| Double quantization | Enabled |

### Training Configuration

| Parameter | Value |
|---|---:|
| Epochs | 3 |
| Train batch size | 2 |
| Evaluation batch size | 2 |
| Gradient accumulation | 8 |
| Learning rate | 2e-4 |
| Warmup ratio | 0.03 |
| Scheduler | Cosine |
| Logging steps | 10 |
| Optimizer | paged_adamw_32bit |
| FP16 | Disabled |
| BF16 | Disabled |
| Validation split | 10% |
| Maximum sequence length | 512 |

The final notebook configuration used the 32-bit paged optimizer and disabled FP16/BF16 after checking the available GPU environment.

## Repository Structure

```text
qwen-sql-lora-finetuning/
│
├── data/
│   └── instruction_dataset.json
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data.py
│   ├── model.py
│   ├── train.py
│   ├── inference.py
│   ├── evaluate.py
│   ├── export_adapter.py
│   └── check_environment.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it.

### Linux/macOS

```bash
source .venv/bin/activate
```

### Windows

```powershell
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

For GPU training, make sure the installed PyTorch build is compatible with your CUDA environment.

Check the environment with:

```bash
python src/check_environment.py
```

## Dataset

The dataset is stored in:

```text
data/instruction_dataset.json
```

Each record has two fields:

```json
{
  "instruction": "Generate SQL to count successful payer transactions",
  "output": "SELECT COUNT(*) FROM transactions WHERE UPPER(txn_status)='SUCCESS';"
}
```

The dataset contains multiple natural-language paraphrases for SQL tasks so that the model is exposed to different ways of asking for similar queries.

## Training

Run:

```bash
python src/train.py
```

The trained LoRA adapter is saved under:

```text
outputs/qwen_sql_lora/
```

The base Qwen model is **not copied into the repository**. Only the fine-tuned adapter and tokenizer artifacts are saved by the training script.

## Inference

After training, generate SQL for a single prompt:

```bash
python src/inference.py --prompt "Generate SQL to count successful UPI transactions."
```

Another example:

```bash
python src/inference.py --prompt "Find the average amount of successful transactions."
```

The inference code:

1. Loads the original Qwen2.5-3B-Instruct base model.
2. Loads the saved LoRA adapter.
3. Applies the Qwen chat template.
4. Generates the SQL deterministically with sampling disabled.
5. Returns only the generated response tokens.

## Evaluation

A set of predefined prompts is included in `src/evaluate.py`.

Run:

```bash
python src/evaluate.py
```

The evaluation prompts cover:

- Aggregations
- Group-by queries
- Ordering and top-N queries
- Date-based queries
- Amount filters
- PAY/COLLECT transaction filters
- Payer/payee behavior
- Fraud-oriented analytical queries

This evaluation script prints the generated SQL for qualitative inspection.

**No quantitative accuracy/F1/exact-match score is claimed here because the original notebook did not include a formal automated evaluation metric.**

## Exporting the LoRA Adapter

To create a ZIP archive of the trained adapter:

```bash
python src/export_adapter.py
```

By default this creates:

```text
qwen_sql_lora.zip
```

You can specify custom paths:

```bash
python src/export_adapter.py \
    --source outputs/qwen_sql_lora \
    --zip-name qwen_sql_lora.zip
```

## Important Notes

### 1. Base model

The project uses:

```text
Qwen/Qwen2.5-3B-Instruct
```

You need access to the base model before training or inference.

### 2. GPU requirement

The notebook workflow was designed around GPU-based fine-tuning with `bitsandbytes` 4-bit quantization. CPU-only training is not the intended setup.

### 3. LoRA vs. full fine-tuning

The complete 3B model is not updated directly. LoRA adapters are trained on selected attention projection layers.

This reduces the number of trainable parameters and makes fine-tuning substantially lighter than full-model fine-tuning.

### 4. Data privacy

The repository should contain only data that is safe to make public. Do not commit real transaction records, account numbers, personally identifiable information, authentication tokens, Hugging Face tokens, or other confidential organizational data.

### 5. Hugging Face authentication

The original notebook contained an interactive Hugging Face login step. That interactive login is intentionally not hard-coded into the Python scripts.

If authentication is required in your environment, authenticate using your normal Hugging Face CLI/environment setup rather than putting a token inside the repository.

## Why the Notebook Was Converted

The original workflow was developed interactively in a notebook. That is useful during experimentation, but a GitHub repository benefits from separating responsibilities:

- `config.py` → central configuration
- `data.py` → dataset loading, splitting and chat formatting
- `model.py` → tokenizer, quantization and LoRA setup
- `train.py` → training pipeline
- `inference.py` → single-prompt SQL generation
- `evaluate.py` → batch qualitative evaluation
- `export_adapter.py` → packaging the trained adapter
- `check_environment.py` → GPU/library diagnostics

This structure makes the project easier to understand, reproduce, debug, and extend.

## End-to-End Flow

```text
instruction_dataset.json
        |
        v
   Dataset Split
    /        \
 train        validation
    |              |
    +------+- -----+
           |
           v
 Qwen2.5-3B-Instruct
           |
     4-bit NF4
           |
   k-bit preparation
           |
        LoRA
           |
      SFTTrainer
           |
           v
  qwen_sql_lora adapter
           |
           v
   Base Model + LoRA
           |
           v
      SQL Generation
```

## Example

Input:

```text
Generate SQL to count successful UPI transactions.
```

Expected task behavior:

```sql
SELECT COUNT(*) FROM transactions WHERE UPPER(txn_status)='SUCCESS';
```

The fine-tuned model is intended to learn the mapping between natural-language analytical requests and the SQL patterns represented in the training dataset.

## Future Improvements

Potential next steps include:

- Add an automated exact-match SQL evaluation set.
- Add more diverse and complex SQL instructions.
- Add schema-aware prompting.
- Add JOIN, CTE, window-function and subquery examples.
- Add held-out test data separate from the validation set.
- Add experiment tracking.
- Compare LoRA configurations and learning rates.
- Add inference serving through FastAPI.
- Add SQL validation before returning generated queries.
