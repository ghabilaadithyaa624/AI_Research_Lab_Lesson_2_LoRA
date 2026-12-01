# AI Research Lab — Lesson 7: Low-Precision Inference and Benchmarking

**Purpose:** Compare FP32, FP16, optional 8-bit, and optional NF4 4-bit inference for the **same Qwen2.5-0.5B-Instruct model and the same Lesson 6 LoRA adapter**, on your Windows laptop with NVIDIA RTX 3050 6GB.

**Do not copy or overwrite your SFT/DPO/RL adapter folders.** This is inference only: no gradients or optimizer steps. Results are saved to `results/lesson7_inference/`.

## Add these files to your EXISTING Lesson 2 project

Copy `benchmark_worker.py`, `benchmark_inference.py`, and `test_lesson7.py` to the project root containing `.venv` and `results/rl_adapter/`. The default adapter path is `results/rl_adapter`; change `--adapter` to `results/dpo_adapter` or `none` to study a different model. Always use the **same** adapter for every mode in a given comparison.

## Step 1 — Verify your environment (no new venv needed)

```powershell
.\.venv\Scripts\python.exe -c "import torch,transformers,peft; print('GPU:',torch.cuda.get_device_name(0)); print('PyTorch CUDA:',torch.version.cuda); print('Transformers:',transformers.__version__)"
.\.venv\Scripts\python.exe test_lesson7.py
```

The already-installed Torch, Transformers, PEFT and Accelerate should suffice for FP16/FP32.

## Step 2 — Benchmark FP16 vs FP32 (no extra library)

```powershell
.\.venv\Scripts\python.exe benchmark_inference.py --modes fp16 fp32
```

The benchmark measures full-prompt-plus-generation latency with greedy decoding, 48 **forced** generated tokens, 1 warmup, 3 timed repeats, and sequential fresh processes for each mode. It reports aggregate generated tokens per second, median latency, model loading time, and the peak memory tracked by PyTorch's CUDA allocator. **Do not interpret these as time-to-first-token or system-wide VRAM consumption.**

## Step 3 — Optional: NF4/INT8 experiments (additional installation)

bitsandbytes supports compatible NVIDIA/CUDA Windows configurations. The CUDA library and your installed CUDA-enabled PyTorch version must be compatible. Check its current installation requirements before installing: <https://huggingface.co/docs/bitsandbytes/installation>

```powershell
.\.venv\Scripts\python.exe -m pip install -U bitsandbytes
.\.venv\Scripts\python.exe benchmark_inference.py --modes fp16 int8 nf4
```

The script records failures and continues other modes: if one of the optional modes errors on Windows, **don't uninstall the working CUDA PyTorch build**. Send the exact error for troubleshooting.

The quantization uses `BitsAndBytesConfig`, `load_in_8bit` for INT8 and `load_in_4bit=True` with `bnb_4bit_quant_type='nf4'` and FP16 compute for NF4. See official docs: <https://huggingface.co/docs/transformers/quantization/bitsandbytes>.

## Expected outputs

```text
results/lesson7_inference/
├── fp16.json
├── fp32.json
├── int8.json       (if requested/succeeded)
├── nf4.json        (if requested/succeeded)
├── comparison.csv
└── comparison.json
```

The files contain the exact measurements on YOUR GPU. No hypothetical benchmark numbers are presented as measured results.

## Critical interpretation

- Lower precision often reduces model-weight memory, but may not speed up a small model such as 0.5B.
- FP32 and FP16 can yield different outputs because of floating point effects; INT8/NF4 can also change outputs due to quantization. The sample output is **not** a quality benchmark.
- Generated tokens per second includes prefill overhead. A larger prompt or batch size can change rankings.
- Peak PyTorch-allocated GPU memory excludes some CUDA runtime/driver allocations. Use `nvidia-smi` separately for a broader view.
- All modes run with the same model and adapter. If mode fails, no made-up measurements are used.
- You have already saturated the small Lesson 6 arithmetic evaluation (100% for both DPO and RL). Do **not** tune RL parameters using that locked evaluation set. Future claims require a new, harder, truly independent benchmark.

## Reading your lesson 6 results

- 20 rollout groups, **5 optimizer updates**, **15 skipped** for identical reward groups.
- PyTorch peak allocated memory during Lesson 6 training: 1.03 GB.
- DPO and RL both scored 1.000 on all three reported metrics (18 held-out arithmetic items). **Measured improvement: zero.**
- `results/rl_adapter` already exists. The earlier training script correctly refused to overwrite it when you tried a second run. To deliberately create another run, use the separate output path documented in Lesson 6 README; don't rerun simply to raise a perfect validation score.

## Your deliverable

Send the printed precision table and whether `nf4`/`int8` succeeded. We'll analyze memory-vs-speed trade-offs and choose an appropriate deployment configuration. You can later add a separate independent task-quality assessment of quantized models.
