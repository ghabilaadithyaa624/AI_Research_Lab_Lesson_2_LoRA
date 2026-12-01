"""Small-GPU LoRA exercise. Educational experiment; do not use private data."""
import argparse
import csv
import json
import random
from pathlib import Path

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]
    if not items or any(not row.get("instruction") or not row.get("response") for row in items):
        raise ValueError(f"Missing or invalid examples in {path}")
    return items


def encode_example(row, tokenizer, max_length, device):
    user = [{"role": "user", "content": row["instruction"]}]
    prefix = tokenizer.apply_chat_template(user, tokenize=False, add_generation_prompt=True)
    prompt_ids = tokenizer(prefix, add_special_tokens=False).input_ids
    answer_ids = tokenizer(row["response"] + tokenizer.eos_token, add_special_tokens=False).input_ids
    if len(prompt_ids) >= max_length:
        return None
    input_ids = (prompt_ids + answer_ids)[:max_length]
    labels = ([-100] * len(prompt_ids) + answer_ids)[:max_length]
    if not any(token != -100 for token in labels):
        return None
    return {
        "input_ids": torch.tensor([input_ids], dtype=torch.long, device=device),
        "attention_mask": torch.ones((1, len(input_ids)), dtype=torch.long, device=device),
        "labels": torch.tensor([labels], dtype=torch.long, device=device),
    }


@torch.no_grad()
def evaluate(model, examples):
    model.eval()
    values = []
    for batch in examples:
        with torch.autocast("cuda", dtype=torch.float16):
            values.append(model(**batch).loss.item())
    model.train()
    return sum(values) / len(values)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--max-length", type=int, default=128)
    p.add_argument("--accumulation", type=int, default=4)
    p.add_argument("--learning-rate", type=float, default=2e-4)
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available. Fix CUDA PyTorch first. See README.md.")
    if args.steps < 1 or args.accumulation < 1 or args.max_length < 32:
        raise SystemExit("Invalid steps, accumulation, or max-length.")
    torch.manual_seed(42)
    random.seed(42)
    device = "cuda"
    print("GPU:", torch.cuda.get_device_name(0))
    print("Base model:", args.model)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16).to(device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"],
        bias="none",
    )
    model = get_peft_model(model, config)
    model.print_trainable_parameters()

    train = [encode_example(x, tokenizer, args.max_length, device)
             for x in read_jsonl(ROOT / "data" / "train.jsonl")]
    val = [encode_example(x, tokenizer, args.max_length, device)
           for x in read_jsonl(ROOT / "data" / "validation.jsonl")]
    train = [x for x in train if x is not None]
    val = [x for x in val if x is not None]
    if not train or not val:
        raise SystemExit("No valid examples. Increase --max-length.")
    print(f"Training samples: {len(train)} | Validation samples: {len(val)}")

    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.learning_rate)
    scaler = torch.amp.GradScaler("cuda")
    model.train()
    logs = []
    optimizer.zero_grad(set_to_none=True)
    for step in range(1, args.steps + 1):
        batch_losses = []
        for microstep in range(args.accumulation):
            batch = random.choice(train)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(**batch).loss
            batch_losses.append(loss.detach().item())
            scaler.scale(loss / args.accumulation).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        if step == 1 or step % 5 == 0 or step == args.steps:
            val_loss = evaluate(model, val)
            train_loss = sum(batch_losses) / len(batch_losses)
            logs.append((step, train_loss, val_loss))
            print(f"Step {step:>3} | batch train loss {train_loss:.3f} | held-out loss {val_loss:.3f}")

    output = ROOT / "results"
    output.mkdir(exist_ok=True)
    model.save_pretrained(output / "lora_adapter")
    tokenizer.save_pretrained(output / "lora_adapter")
    with (output / "loss.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "training_batch_loss", "validation_loss"])
        writer.writerows(logs)
    print("Saved LoRA adapter:", output / "lora_adapter")
    print("Saved metrics:", output / "loss.csv")
    print("This toy dataset is not sufficient to claim general performance gains.")


if __name__ == "__main__":
    main()
