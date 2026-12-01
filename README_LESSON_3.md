# AI Research Lab — Lesson 3: Evaluate the base model vs LoRA

This is an add-on to your existing Lesson 2 project. It uses the **same six held-out validation examples** and the **same answer-only token masking** for both models. It loads the two models one at a time to reduce VRAM usage.

## Installation
1. Open `AI_Research_Lab_Lesson_2_LoRA` in Antigravity IDE.
2. Copy `evaluate_models.py` into that directory **beside** `train_lora.py` and `compare.py`. Leave the existing `data/`, `results/`, and `.venv/` in place.
3. In the existing PowerShell terminal, run:

```powershell
.\.venv\Scripts\python.exe evaluate_models.py
```

## Outputs
- `results/evaluation_comparison.csv` — per-question loss for the base model and LoRA adapter.
- `results/evaluation_summary.json` — token-weighted losses, difference, and perplexities.

A **negative** `LORA - BASE` loss difference means the adapter predicts these six reference answers better on this dataset; a positive difference favors the base model. **Neither establishes broader improvement.** This toy training set had 24 examples; the validation set contains only 6 and was consulted multiple times during training.

## Proper next experiment
Create a new `data/test.jsonl` of 30–50 genuinely unseen, non-sensitive instruction/response records. Keep them out of training and hyperparameter tuning. Then run:

```powershell
.\.venv\Scripts\python.exe evaluate_models.py --validation data/test.jsonl
```

The reference text should be realistic, well-formed, and checked for quality. Human review of output correctness is still necessary alongside token loss. Do not use Aadhaar numbers, passwords, or private documents.

For background: https://huggingface.co/docs/peft/quicktour
