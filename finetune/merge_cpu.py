"""Merge the LoRA adapter into the 16-bit base model on CPU, no GPU needed.

Use this instead of train.py's built-in merge when the server runs out of memory.
It works on Windows, macOS or Linux, but needs about 20 GB of free RAM (or swap /
a big Windows page file) and ~32 GB of disk.

    pip install torch transformers peft accelerate safetensors
    python finetune/merge_cpu.py --adapter finetune/out/lora --out finetune/out/merged
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", type=Path, default=Path("finetune/out/lora"))
    ap.add_argument("--base", default="unsloth/Meta-Llama-3.1-8B-Instruct",
                    help="The 16-bit version of the model you trained on (not the bnb-4bit one).")
    ap.add_argument("--out", type=Path, default=Path("finetune/out/merged"))
    args = ap.parse_args(argv)

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Loading {args.base} in bf16 on CPU (slow, ~16 GB)...")
    base = AutoModelForCausalLM.from_pretrained(
        args.base, dtype=torch.bfloat16, device_map="cpu", low_cpu_mem_usage=True
    )
    model = PeftModel.from_pretrained(base, str(args.adapter))
    model = model.merge_and_unload()
    model.save_pretrained(str(args.out), safe_serialization=True, max_shard_size="2GB")
    AutoTokenizer.from_pretrained(str(args.adapter)).save_pretrained(str(args.out))
    print(f"Saved merged model to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
