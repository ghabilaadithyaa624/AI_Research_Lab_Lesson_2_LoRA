"""Evaluate the Lesson 2 frozen base model and LoRA on held-out Q&A targets."""
import argparse, csv, json, math, gc
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoTokenizer, AutoModelForCausalLM

ROOT = Path(__file__).resolve().parent

def batches_from_jsonl(tokenizer, path, max_length):
    batches = []
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for row in rows:
        prefix = tokenizer.apply_chat_template(
            [{"role":"user", "content": row["instruction"]}],
            tokenize=False, add_generation_prompt=True)
        prompt_ids = tokenizer(prefix, add_special_tokens=False).input_ids
        answer_ids = tokenizer(row["response"] + tokenizer.eos_token, add_special_tokens=False).input_ids
        if len(prompt_ids) >= max_length:
            raise ValueError("Prompt too long: increase --max-length")
        tokens = (prompt_ids + answer_ids)[:max_length]
        labels = ([-100]*len(prompt_ids) + answer_ids)[:max_length]
        num_targets = sum(v != -100 for v in labels[1:])
        if not num_targets:
            raise ValueError("No answer tokens: increase --max-length")
        batches.append((row["instruction"],
                        torch.tensor([tokens], device="cuda"),
                        torch.tensor([labels], device="cuda"),
                        num_targets))
    return batches

@torch.inference_mode()
def score(model, batches):
    model.eval()
    individual = []
    for instruction, ids, labels, n in batches:
        with torch.autocast("cuda", dtype=torch.float16):
            value = model(input_ids=ids, labels=labels).loss.item()
        individual.append((instruction, n, value))
    return individual

def summarize(entries):
    tokens = sum(n for _, n, _ in entries)
    return sum(n * loss for _, n, loss in entries) / tokens

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--validation", default="data/validation.jsonl")
    ap.add_argument("--max-length", type=int, default=128)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Use the Lesson 2 .venv with GPU-enabled PyTorch.")
    adapter = ROOT / "results/lora_adapter"
    dataset = ROOT / args.validation
    if not adapter.is_dir() or not dataset.is_file():
        raise SystemExit("Place script beside train_lora.py, with data and results/lora_adapter present.")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    batches = batches_from_jsonl(tokenizer, dataset, args.max_length)
    if not batches:
        raise SystemExit("Validation dataset empty.")
    print("GPU:", torch.cuda.get_device_name(0))
    print("Held-out examples:", len(batches))
    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16).to("cuda")
    base_entries = score(base, batches)
    del base
    gc.collect()
    torch.cuda.empty_cache()
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16).to("cuda")
    model = PeftModel.from_pretrained(model, str(adapter))
    tuned_entries = score(model, batches)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    base_loss, tuned_loss = summarize(base_entries), summarize(tuned_entries)
    dest = ROOT / "results"
    dest.mkdir(exist_ok=True)
    with (dest / "evaluation_comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["instruction", "answer_tokens", "base_loss", "lora_loss", "delta_lora_minus_base"])
        for (prompt, n, x), (_, _, y) in zip(base_entries, tuned_entries):
            writer.writerow([prompt, n, round(x, 5), round(y, 5), round(y-x, 5)])
    report = {
        "model": args.model, "examples": len(batches),
        "answer_tokens": sum(n for _, n, _ in base_entries),
        "base_loss": round(base_loss, 5), "lora_loss": round(tuned_loss, 5),
        "delta_lora_minus_base": round(tuned_loss-base_loss, 5),
        "base_perplexity": round(math.exp(min(base_loss, 60)), 3),
        "lora_perplexity": round(math.exp(min(tuned_loss, 60)), 3),
        "caution": "Very small held-out set; results do not establish general improvement."
    }
    (dest / "evaluation_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nBASE average token loss: ", f"{base_loss:.4f}")
    print("LORA average token loss: ", f"{tuned_loss:.4f}")
    print("LORA - BASE delta:       ", f"{tuned_loss-base_loss:+.4f}")
    print("Detailed metrics: results/evaluation_comparison.csv")
    print("Summary:          results/evaluation_summary.json")
    print("These six examples are too few for a generalization claim.")

if __name__ == "__main__":
    main()
