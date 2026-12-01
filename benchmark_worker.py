"""One-process/one-precision LLM generation benchmark; use benchmark_inference.py.

End-to-end completion timing includes prompt prefill + decoding; NOT TTFT.
The same LoRA adapter is loaded in every precision for fair comparisons.
"""
import argparse
import json
import math
import platform
import statistics
import time
import traceback
from pathlib import Path


def summarize_runs(seconds, tokens):
    """Report an aggregate new-token throughput, not an average of ratios."""
    if not seconds or len(seconds) != len(tokens):
        raise ValueError("Need corresponding nonempty run lengths")
    if any(s <= 0 or not math.isfinite(s) for s in seconds) or any(t <= 0 for t in tokens):
        raise ValueError("Invalid durations/token counts")
    return {
        "runs": len(seconds),
        "mean_seconds": statistics.mean(seconds),
        "median_seconds": statistics.median(seconds),
        "new_tokens_total": sum(tokens),
        "new_tokens_per_second": sum(tokens) / sum(seconds),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", required=True, choices=["fp32", "fp16", "int8", "nf4"])
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--adapter", default="results/rl_adapter", help="LoRA adapter folder or 'none'")
    p.add_argument("--output", required=True)
    p.add_argument("--warmups", type=int, default=1)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--max-new-tokens", type=int, default=48)
    args = p.parse_args()
    if args.repeats < 1 or args.warmups < 0 or args.max_new_tokens < 1:
        p.error("repeats/max-new-tokens must be >0; warmups must be >=0")

    # Lazy imports let arithmetic/summary unit tests run without PyTorch installed.
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel

    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Reuse the GPU-enabled Lesson 2 virtual environment.")
    adapter_path = Path(args.adapter)
    if args.adapter.lower() != "none" and not (adapter_path / "adapter_config.json").is_file():
        raise SystemExit(f"Adapter not found: {adapter_path.resolve()}")

    start_load = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    kwargs = {}
    if args.mode in ("fp16", "fp32"):
        kwargs["dtype"] = torch.float16 if args.mode == "fp16" else torch.float32
    elif args.mode == "int8":
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        kwargs["device_map"] = {"": 0}
        kwargs["dtype"] = torch.float16
    elif args.mode == "nf4":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=False,
        )
        kwargs["device_map"] = {"": 0}
        kwargs["dtype"] = torch.float16

    model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs)
    if args.mode in ("fp16", "fp32"):
        model = model.to("cuda:0")
    if args.adapter.lower() != "none":
        model = PeftModel.from_pretrained(model, str(adapter_path), is_trainable=False)
    model.eval()
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - start_load
    torch.cuda.reset_peak_memory_stats(0)

    question = "Explain in three sentences why a training dataset can overfit a model."
    chat_text = tokenizer.apply_chat_template(
        [{"role": "user", "content": question}],
        tokenize=False, add_generation_prompt=True,
    )
    encoded = tokenizer(chat_text, return_tensors="pt", add_special_tokens=False)
    encoded = {k: v.to("cuda:0") for k, v in encoded.items()}
    input_length = int(encoded["input_ids"].shape[-1])

    def do_generate():
        # Min length forces fixed-length generation for comparable work.
        # This can produce unnatural EOS behavior; it is for PERFORMANCE ONLY.
        with torch.inference_mode():
            return model.generate(
                **encoded, do_sample=False, max_new_tokens=args.max_new_tokens,
                min_new_tokens=args.max_new_tokens,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

    for _ in range(args.warmups):
        do_generate()
    torch.cuda.synchronize()

    seconds, lengths = [], []
    last_generated = None
    for i in range(args.repeats):
        torch.cuda.synchronize()
        tic = time.perf_counter()
        out = do_generate()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - tic
        generated_ids = out[0, input_length:]
        lengths.append(int(generated_ids.shape[-1]))
        seconds.append(elapsed)
        last_generated = generated_ids
        print(f"  {args.mode} run {i+1}: {elapsed:.3f}s, {lengths[-1]} new tokens", flush=True)

    result = {
        "status": "ok",
        "mode": args.mode,
        "model": args.model,
        "adapter": args.adapter,
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "torch_cuda_runtime": torch.version.cuda,
        "python": platform.python_version(),
        "load_seconds": load_seconds,
        "prompt_tokens": input_length,
        "max_new_tokens": args.max_new_tokens,
        "warmups": args.warmups,
        "summary": summarize_runs(seconds, lengths),
        "peak_pytorch_allocated_gib": torch.cuda.max_memory_allocated(0) / (1024**3),
        "pytorch_allocated_gib": torch.cuda.memory_allocated(0) / (1024**3),
        "sample_prompt": question,
        "sample_output": tokenizer.decode(last_generated, skip_special_tokens=True),
        "limitations": [
            "Latency includes prompt prefill and decoding; not time to first token.",
            "GPU peak is PyTorch allocator memory, not system-wide VRAM use.",
            "Forced new-token count is appropriate for speed, not output-quality evaluation.",
            "Single-prompt microbenchmark is not a comprehensive deployment benchmark.",
        ],
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved: {output}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
