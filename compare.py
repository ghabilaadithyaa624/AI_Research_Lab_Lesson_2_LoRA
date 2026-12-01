"""Compare the frozen base model and the locally trained LoRA adapter."""
import argparse
from pathlib import Path
import gc

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent


def generate(model, tokenizer, prompt, max_new_tokens):
    model.eval()
    messages = [{"role": "user", "content": prompt}]
    prefix = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    batch = tokenizer(prefix, return_tensors="pt").to("cuda")
    with torch.inference_mode():
        tokens = model.generate(
            **batch, max_new_tokens=max_new_tokens, do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(tokens[0][batch.input_ids.shape[1]:], skip_special_tokens=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--prompt", default="Why can validation loss rise while training loss falls?")
    p.add_argument("--max-new-tokens", type=int, default=96)
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("Requires CUDA PyTorch. See README.md.")
    adapter = ROOT / "results" / "lora_adapter"
    if not adapter.exists():
        raise SystemExit("Run train_lora.py first.")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("\nBASELINE:")
    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16).to("cuda")
    print(generate(base, tokenizer, args.prompt, args.max_new_tokens))
    del base
    gc.collect()
    torch.cuda.empty_cache()

    print("\nWITH LORA ADAPTER:")
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16).to("cuda")
    model = PeftModel.from_pretrained(model, adapter)
    print(generate(model, tokenizer, args.prompt, args.max_new_tokens))
    print("\nOutputs are qualitative examples, not proof that fine-tuning improved the model.")


if __name__ == "__main__":
    main()
