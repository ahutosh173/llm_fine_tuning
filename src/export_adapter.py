import argparse
import shutil
from pathlib import Path

from transformers import AutoTokenizer


def export_adapter(source_dir: str, zip_name: str):
    source = Path(source_dir)
    if not source.exists():
        raise FileNotFoundError(f"Adapter directory not found: {source}")

    tokenizer = AutoTokenizer.from_pretrained(source)
    tokenizer.save_pretrained(source)

    archive_base = Path(zip_name).with_suffix("")
    archive_path = shutil.make_archive(
        str(archive_base),
        "zip",
        root_dir=source,
    )

    print(f"Created: {archive_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        default="outputs/qwen_sql_lora",
    )
    parser.add_argument(
        "--zip-name",
        default="qwen_sql_lora.zip",
    )
    args = parser.parse_args()

    export_adapter(args.source, args.zip_name)
