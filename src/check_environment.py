import torch
import transformers
import trl
import peft
import bitsandbytes as bnb


def main():
    print("Torch:", torch.__version__)
    print("Transformers:", transformers.__version__)
    print("TRL:", trl.__version__)
    print("PEFT:", peft.__version__)
    print("BitsAndBytes:", bnb.__version__)
    print("CUDA:", torch.version.cuda)
    print("CUDA available:", torch.cuda.is_available())

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
        print("BF16 supported:", torch.cuda.is_bf16_supported())
    else:
        print("GPU: No CUDA GPU detected.")


if __name__ == "__main__":
    main()
