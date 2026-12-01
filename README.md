# AI Research Lab — Lesson 2: LoRA Fine-Tuning of Qwen2.5-0.5B-Instruct

An educational Parameter-Efficient Fine-Tuning (PEFT) lab demonstrating **Low-Rank Adaptation (LoRA)** on `Qwen/Qwen2.5-0.5B-Instruct` using CUDA-enabled PyTorch, Hugging Face `transformers`, and `peft` within a 6 GB VRAM budget (NVIDIA RTX 3050).

> **Note:** This repository reflects the cumulative Lesson 2 working directory and also includes add-on evaluation, dataset engineering, DPO, GRPO-lite, and inference benchmarking scripts from Lessons 3–7 (`README_LESSON_3.md`–`README_LESSON_7.md`).

## Key Capabilities

- **LoRA Fine-Tuning (`train_lora.py`)**: Freezes the pretrained `Qwen/Qwen2.5-0.5B-Instruct` backbone, trains low-rank adapter matrices on `data/train.jsonl`, evaluates on `data/validation.jsonl`, and saves adapters to `results/lora_adapter/`.
- **Side-by-Side Comparison (`compare.py`)**: Compares generations from the base model vs. the trained LoRA adapter on custom prompts.
- **Included Follow-On Lab Modules**:
  - **Lesson 3 (`evaluate_models.py`)**: Answer-only token-masked evaluation of Base vs. LoRA (`README_LESSON_3.md`).
  - **Lesson 4 (`audit_dataset.py`, `evaluate_test.py`)**: Dataset collision/PII audit and locked test evaluation (`README_LESSON_4.md`).
  - **Lesson 5 (`train_dpo.py`, `evaluate_dpo.py`, `compare_dpo.py`)**: Educational DPO training from `preference_data/` (`README_LESSON_5.md`).
  - **Lesson 6 (`train_rl.py`, `evaluate_rl.py`, `rl_utils.py`)**: GRPO-lite single-update policy-gradient RL on `rl_data/` (`README_LESSON_6.md`).
  - **Lesson 7 (`benchmark_inference.py`, `benchmark_worker.py`)**: FP32, FP16, INT8, and NF4 inference benchmarking (`README_LESSON_7.md`).

## Project Structure

```text
.
├── train_lora.py              # LoRA fine-tuning script (Lesson 2)
├── compare.py                 # Compare base vs. LoRA adapter outputs
├── data/
│   ├── train.jsonl            # 24 synthetic Q&A training examples
│   ├── validation.jsonl       # 6 held-out development examples
│   └── test.jsonl             # 45 independent test examples (Lesson 4)
├── evaluate_models.py         # Base vs. LoRA evaluation (Lesson 3)
├── audit_dataset.py           # Dataset quality & leakage audit (Lesson 4)
├── evaluate_test.py           # Locked test evaluation (Lesson 4)
├── train_dpo.py               # Educational DPO trainer & helpers (Lesson 5)
├── train_rl.py                # GRPO-lite arithmetic RL trainer & helpers (Lesson 6)
├── benchmark_inference.py     # Multi-precision inference benchmark (Lesson 7)
├── requirements.txt           # numpy, transformers, peft, accelerate, safetensors
└── README_LESSON_*.md         # Detailed lesson guides (Lessons 3–7)
```

## Setup (Windows PowerShell + CUDA)

CUDA-enabled PyTorch is required for this exercise.

1. Verify NVIDIA driver:

```powershell
nvidia-smi
```

2. Create a virtual environment and install CUDA-enabled PyTorch from <https://pytorch.org/get-started/locally/>:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip numpy
# Install the CUDA wheel matching your driver from https://pytorch.org/get-started/locally/
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

3. Install project dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Usage

### Train the LoRA Adapter

```powershell
.\.venv\Scripts\python.exe train_lora.py --steps 30
```

If VRAM is tight, reduce sequence length and gradient accumulation:

```powershell
.\.venv\Scripts\python.exe train_lora.py --steps 30 --max-length 96 --accumulation 1
```

### Compare Base Model vs. LoRA Adapter

```powershell
.\.venv\Scripts\python.exe compare.py --prompt "Why might a small dataset overfit?"
```

## Notes & Limitations

- Model weights (`Qwen/Qwen2.5-0.5B-Instruct`) are downloaded from Hugging Face on first run; adapter checkpoints are written to `results/` (ignored by Git).
- The toy 24-example dataset teaches adapter mechanics only and does **not** grant general knowledge or persistent memory.
- Never place sensitive personal data, Aadhaar numbers, or credentials in training files.

## References

- [Qwen2.5-0.5B-Instruct on Hugging Face](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
- [Hugging Face PEFT Quicktour](https://huggingface.co/docs/peft/quicktour)
- [PyTorch Installation Guide](https://pytorch.org/get-started/locally/)
