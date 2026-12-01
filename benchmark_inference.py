"""Lesson 7: benchmark the SAME base + LoRA adapter in different GPU precisions.

Each configuration runs in a fresh subprocess to release GPU memory between modes.
"""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--modes", nargs="+", choices=["fp32", "fp16", "int8", "nf4"], default=["fp16", "fp32"])
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--adapter", default="results/rl_adapter", help="LoRA path or 'none'")
    p.add_argument("--warmups", type=int, default=1)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--max-new-tokens", type=int, default=48)
    p.add_argument("--output-dir", default="results/lesson7_inference")
    args = p.parse_args()
    outdir = ROOT / args.output_dir
    outdir.mkdir(parents=True, exist_ok=True)
    results = []
    seen = set()
    for mode in args.modes:
        if mode in seen:
            continue
        seen.add(mode)
        filename = outdir / f"{mode}.json"
        filename.unlink(missing_ok=True)  # A failure must never reuse stale results.
        cmd = [sys.executable, str(ROOT / "benchmark_worker.py"), "--mode", mode,
               "--model", args.model, "--adapter", args.adapter, "--output", str(filename),
               "--warmups", str(args.warmups), "--repeats", str(args.repeats),
               "--max-new-tokens", str(args.max_new_tokens)]
        print(f"\n=== {mode.upper()} (fresh Python process) ===", flush=True)
        proc = subprocess.run(cmd, cwd=str(ROOT), check=False)
        if proc.returncode == 0 and filename.is_file():
            results.append(json.loads(filename.read_text(encoding="utf-8")))
        else:
            print(f"Mode {mode} FAILED with exit code {proc.returncode}; continuing.", flush=True)
            results.append({"mode": mode, "status": "failed", "return_code": proc.returncode})

    with (outdir / "comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["mode", "status", "median_seconds",
                                                 "new_tokens_per_second", "peak_pytorch_allocated_gib",
                                                 "load_seconds"])
        writer.writeheader()
        for row in results:
            summary = row.get("summary", {})
            writer.writerow({
                "mode": row["mode"], "status": row["status"],
                "median_seconds": summary.get("median_seconds", ""),
                "new_tokens_per_second": summary.get("new_tokens_per_second", ""),
                "peak_pytorch_allocated_gib": row.get("peak_pytorch_allocated_gib", ""),
                "load_seconds": row.get("load_seconds", ""),
            })
    (outdir / "comparison.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\nPrecision | Status  | new tok/s | Peak PyTorch GiB | Median s")
    for row in results:
        if row["status"] == "ok":
            x = row["summary"]
            print(f"{row['mode']:9} | ok      | {x['new_tokens_per_second']:9.2f} | "
                  f"{row['peak_pytorch_allocated_gib']:16.3f} | {x['median_seconds']:8.3f}")
        else:
            print(f"{row['mode']:9} | failed  | See terminal error above")
    print(f"\nSaved: {outdir / 'comparison.csv'}")
    print("Quantization may reduce memory WITHOUT speeding up this small model.")
    if not any(r["status"] == "ok" for r in results):
        raise SystemExit("All precision modes failed; review terminal errors.")


if __name__ == "__main__":
    main()
