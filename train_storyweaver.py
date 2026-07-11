#!/usr/bin/env python3
"""
train_moodweaver.py — Fine-tune Qwen2.5-1.5B-Instruct on your 121-example
MoodWeaver dataset using QLoRA (Unsloth). This is Stage A (SFT warm-start).

Install (one time):
    pip install "unsloth[cu121-torch230] @ git+https://github.com/unslothai/unsloth.git" \
                trl datasets transformers accelerate bitsandbytes

If the unsloth install line above fails for your CUDA/torch combo, just run:
    pip install unsloth trl datasets transformers accelerate bitsandbytes

Run:
    python train_moodweaver.py \
        --data moodweaver_stage2_train_v2.jsonl \
        --out moodweaver_stage2_finetuned \
        --epochs 6

Then merge to a standalone model (no adapter needed at inference):
    python train_moodweaver.py --merge_only --out moodweaver_stage2_finetuned \
        --merged_out moodweaver_stage2_merged
"""

import argparse
import json
import os

BASE_MODEL = "unsloth/qwen2.5-1.5b-instruct-unsloth-bnb-4bit"


def load_and_split(data_path: str, val_frac: float = 0.1, seed: int = 42):
    from datasets import load_dataset
    ds = load_dataset("json", data_files=data_path, split="train")
    ds = ds.shuffle(seed=seed)
    n_val = max(1, int(len(ds) * val_frac))
    val_ds = ds.select(range(n_val))
    train_ds = ds.select(range(n_val, len(ds)))
    print(f"[data] {len(train_ds)} train / {len(val_ds)} val examples")
    return train_ds, val_ds


def train(args):
    from unsloth import FastLanguageModel
    from trl import SFTTrainer, SFTConfig
    import torch

    print(f"[load] base model: {BASE_MODEL}")
    # model, tokenizer = FastLanguageModel.from_pretrained(
    #     model_name=BASE_MODEL,
    #     max_seq_length=args.max_seq_len,
    #     dtype=None,          # auto (bf16 if supported, else fp16)
    #     load_in_4bit=False,
    # )

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=BASE_MODEL,
        max_seq_length=args.max_seq_len,
        dtype=None,
        load_in_4bit=True,
        use_exact_model_name=True,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_r,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                         "gate_proj", "up_proj", "down_proj"],
        lora_alpha=args.lora_alpha,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    train_ds, val_ds = load_and_split(args.data, val_frac=args.val_frac)

    def render(ex):
        return {"text": tokenizer.apply_chat_template(
            ex["messages"], tokenize=False, add_generation_prompt=False
        )}

    train_ds = train_ds.map(render)
    val_ds = val_ds.map(render)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        dataset_text_field="text",
        max_seq_length=args.max_seq_len,
        dataset_num_proc=1,
        args=SFTConfig(
            output_dir=args.out,
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            gradient_accumulation_steps=4,
            warmup_steps=20,
            learning_rate=args.lr,
            fp16=False,
            bf16=True,
            logging_steps=1,
            eval_strategy="no",
            save_strategy="epoch",
            save_total_limit=2,
            load_best_model_at_end=False,
            metric_for_best_model="eval_loss",
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="cosine",
            seed=42,
        ),
    )

    print("[train] starting SFT ...")
    trainer.train()

    print(f"[save] adapter -> {args.out}")
    trainer.save_model(args.out)
    tokenizer.save_pretrained(args.out)

    if args.merged_out:
        merge(args.out, args.merged_out, base_model=BASE_MODEL)


def merge(adapter_dir: str, merged_out: str, base_model: str = BASE_MODEL):
    from unsloth import FastLanguageModel

    print(f"[merge] loading adapter from {adapter_dir} ...")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=adapter_dir,
        max_seq_length=2048,
        dtype=None,
        load_in_4bit=False,
        use_exact_model_name=True,
    )

    print(f"[merge] saving merged fp16 model -> {merged_out}")

    model.save_pretrained_merged(
        merged_out,
        tokenizer,
        save_method="merged_16bit",
    )

    print("[merge] done.")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="moodweaver_stage2_train_v2.jsonl")
    ap.add_argument("--out", default="moodweaver_stage2_finetuned")
    ap.add_argument("--merged_out", default="moodweaver_stage2_merged",
                     help="set to '' to skip auto-merge after training")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--max_seq_len", type=int, default=1024)
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--merge_only", action="store_true",
                     help="skip training, just merge an existing adapter dir (--out) into --merged_out")
    args = ap.parse_args()

    if args.merge_only:
        merge(args.out, args.merged_out)
        return

    if not os.path.exists(args.data):
        raise FileNotFoundError(f"training data not found: {args.data}")

    train(args)


if __name__ == "__main__":
    main()