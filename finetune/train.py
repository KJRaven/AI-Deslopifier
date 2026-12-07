"""QLoRA fine-tune of a Llama 3.x 8B instruct model on your voice, with Unsloth.

Run on the GPU server, inside the venv from the guide, after stopping Ollama:

    python finetune/train.py                       # train, save adapter, merge to 16-bit
    python finetune/train.py --no-merge            # adapter only (merge later / elsewhere)
    python finetune/train.py --epochs 2 --rank 32  # tweak
    python finetune/train.py --merge-only          # merge an adapter you already trained

Reads finetune/data/train.jsonl and test.jsonl (from make_pairs.py). Writes:
  finetune/out/lora/     the LoRA adapter (~170 MB), always
  finetune/out/merged/   full 16-bit model (~16 GB) for GGUF conversion, unless --no-merge

Trains on ONE GPU (12 GB is enough for an 8B model in 4-bit). Pick it with --gpu.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from voice_prompt import SYSTEM  # noqa: E402

# The Llama 3 chat format, written out by hand so the Ollama Modelfile can use the
# exact same text (Hugging Face's own Llama 3.1 template adds date lines Ollama's
# doesn't). The tokenizer adds <|begin_of_text|> itself.
PROMPT_FORMAT = (
    "<|start_header_id|>system<|end_header_id|>\n\n{system}<|eot_id|>"
    "<|start_header_id|>user<|end_header_id|>\n\n{draft}<|eot_id|>"
    "<|start_header_id|>assistant<|end_header_id|>\n\n"
)
EOT = "<|eot_id|>"


def load_pairs(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        ex = json.loads(line)
        draft = next(m["content"] for m in ex["prompt"] if m["role"] == "user")
        target = ex["completion"][0]["content"]
        rows.append({
            "prompt": PROMPT_FORMAT.format(system=SYSTEM, draft=draft),
            "completion": target + EOT,
        })
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("finetune/data"))
    ap.add_argument("--out", type=Path, default=Path("finetune/out"))
    ap.add_argument("--base", default="unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit",
                    help="A Llama 3.x instruct checkpoint, ideally Unsloth's pre-quantized bnb-4bit one.")
    ap.add_argument("--gpu", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--no-merge", action="store_true")
    ap.add_argument("--merge-only", action="store_true",
                    help="Skip training; merge finetune/out/lora into a 16-bit model.")
    args = ap.parse_args(argv)

    # Must be set before torch/unsloth are imported.
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    from unsloth import FastLanguageModel  # noqa: E402  (import first: it patches trl)
    from datasets import Dataset  # noqa: E402
    from trl import SFTConfig, SFTTrainer  # noqa: E402

    if args.merge_only:
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=str(args.out / "lora"), max_seq_length=args.max_len, load_in_4bit=True
        )
        merge(model, tokenizer, args.out / "merged")
        return 0

    train_rows = load_pairs(args.data / "train.jsonl")
    test_path = args.data / "test.jsonl"
    test_rows = load_pairs(test_path) if test_path.exists() else []
    print(f"{len(train_rows)} training pairs, {len(test_rows)} test pairs")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.base,
        max_seq_length=args.max_len,
        load_in_4bit=True,
        dtype=None,  # bf16 on RTX 30xx
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=args.rank,
        lora_alpha=args.rank,
        lora_dropout=0,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth",  # lowest VRAM
        random_state=3407,
    )

    cfg = dict(
        output_dir=str(args.out / "checkpoints"),
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        warmup_steps=5,
        lr_scheduler_type="linear",
        weight_decay=0.01,
        optim="adamw_8bit",
        logging_steps=5,
        save_strategy="epoch",
        save_total_limit=2,
        seed=3407,
        report_to="none",
        completion_only_loss=True,  # learn only your wording, not the drafts
    )
    # TRL renamed max_seq_length to max_length; support both.
    params = inspect.signature(SFTConfig.__init__).parameters
    cfg["max_length" if "max_length" in params else "max_seq_length"] = args.max_len
    if test_rows:
        cfg["eval_strategy" if "eval_strategy" in params else "evaluation_strategy"] = "epoch"
        cfg["per_device_eval_batch_size"] = args.batch

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=Dataset.from_list(train_rows),
        eval_dataset=Dataset.from_list(test_rows) if test_rows else None,
        args=SFTConfig(**cfg),
    )
    trainer.train()

    lora_dir = args.out / "lora"
    model.save_pretrained(str(lora_dir))
    tokenizer.save_pretrained(str(lora_dir))
    print(f"Saved adapter to {lora_dir}")

    # Quick look at one held-out draft, so you can eyeball the voice right away.
    if test_rows:
        FastLanguageModel.for_inference(model)
        prompt = test_rows[0]["prompt"]
        ids = tokenizer(prompt, return_tensors="pt").to(model.device)
        out = model.generate(**ids, max_new_tokens=400, temperature=0.8, do_sample=True)
        reply = tokenizer.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        print("\n--- sample draft ---\n" + prompt.split("<|end_header_id|>\n\n")[2].split(EOT)[0])
        print("\n--- model, in your voice ---\n" + reply.strip())
        print("\n--- what you actually wrote ---\n" + test_rows[0]["completion"].removesuffix(EOT))

    if not args.no_merge:
        merge(model, tokenizer, args.out / "merged")
    return 0


def merge(model, tokenizer, merged: Path) -> None:
    # Unsloth downloads the 16-bit base weights and merges shard by shard.
    # Needs swap on a 14 GB RAM box; see the guide.
    model.save_pretrained_merged(str(merged), tokenizer, save_method="merged_16bit")
    print(f"Saved merged 16-bit model to {merged}")


if __name__ == "__main__":
    sys.exit(main())
