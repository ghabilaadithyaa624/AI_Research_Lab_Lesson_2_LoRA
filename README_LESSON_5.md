# AI Research Lab — Lesson 5: Direct Preference Optimization (DPO)

## What you've already demonstrated

- Lesson 2: CUDA-accelerated LoRA training of Qwen2.5-0.5B-Instruct.
- Lesson 3: 6 held-out examples; baseline average loss 3.7421, LoRA loss 2.7721.
- Lesson 4: dataset audit PASSED. On 45 synthetic examples, base answer-token loss 4.4734, LoRA loss 3.8292 (approximately 14.4% lower). This is **not** proof of general quality and does not constitute an independent human-preference benchmark.

## Learning objective

Learn how DPO trains from preference pairs with three fields:

- `prompt`: question or instruction
- `chosen`: preferred completion
- `rejected`: less-preferred completion

Starting from your **Lesson 2 trained SFT/LoRA adapter**, DPO updates it so its *relative* preference for chosen vs rejected responses changes relative to a **fixed reference** (the original SFT adapter).

For one preference pair, standard DPO minimizes:

`softplus(-beta * [(log p_policy(chosen) - log p_policy(rejected)) - (log p_ref(chosen) - log p_ref(rejected))])`

All sequence log probabilities are the **sum over answer tokens only**. Prompt tokens are masked. `beta` is the preference strength hyperparameter. The implementation intentionally has no separate reward model.

## Why this implementation instead of installing a bigger trainer stack?

It teaches the DPO equation explicitly and is designed for an NVIDIA RTX 3050 **6GB VRAM**. The initial SFT reference probabilities are **cached once before training** using the same loaded model, then the policy updates. This saves memory versus maintaining two full models concurrently. It works because these training and validation preference pairs do not change during training. The cached reference probabilities are frozen.

This is an **educational** DPO implementation, not a large-scale training or production recipe. It doesn't implement advanced TRL features, packed batching, distributed training, or automatic model selection.

## A. Copy these files into your EXISTING Lesson 2 project

**Important:** Do not make a fresh project that loses the adapter and `.venv`. Keep existing `results/lora_adapter/`, `train_lora.py`, `data/test.jsonl`, and Lesson 4 artifacts unchanged.

Copy into the **same folder** as `train_lora.py`:

```text
AI_Research_Lab_Lesson_2_LoRA/
├── .venv/                       <- your CUDA Python environment
├── data/                        <- existing train/val/test data (unchanged)
├── results/
│   └── lora_adapter/            <- existing SFT adapter (unchanged)
├── preference_data/             <- NEW: two JSONL datasets
│   ├── train.jsonl
│   └── validation.jsonl
├── train_lora.py                <- unchanged
├── validate_preferences.py     <- NEW
├── dpo_utils.py                <- NEW
├── train_dpo.py                <- NEW
├── evaluate_dpo.py             <- NEW
└── compare_dpo.py              <- NEW
```

## B. Validate synthetic preference pairs

In the existing Antigravity terminal (PowerShell):

```powershell
.\.venv\Scripts\python.exe validate_preferences.py
```

Expected:

```text
Preference dataset audit: PASS
Train pairs: 36 | Validation pairs: 12
No exact prompt overlap across splits.
```

Open both JSONL files and review the chosen/rejected labels. These 48 examples are **synthetic for demonstration** and not proof of genuine human preferences.

## C. Train your DPO adapter

```powershell
.\.venv\Scripts\python.exe train_dpo.py --steps 20
```

This uses your already working CUDA PyTorch, `transformers`, and `peft` libraries. **No `trl` installation is required** because the training loop is written directly in PyTorch.

What it does:

1. Loads Qwen2.5-0.5B-Instruct once onto the GPU.
2. Loads your already-trained `results/lora_adapter` as an initially trainable policy.
3. Caches the **frozen SFT reference** log probabilities on chosen/rejected examples.
4. Optimizes the DPO objective for 20 randomly sampled steps.
5. Evaluates the *held-out preference validation set* periodically.
6. Saves a **separate new adapter** at `results/dpo_adapter/` and two log files.

Output files:

```text
results/
├── lora_adapter/                <- Lesson 2 original (untouched)
├── dpo_adapter/                 <- NEW
├── lesson5_history.csv         <- NEW
└── lesson5_summary.json        <- NEW
```

**Do not overwrite `results/lora_adapter/`**. If rerunning, first move or rename `results/dpo_adapter/`—the script refuses to overwrite a populated DPO directory.

## D. Evaluate independently of training pairs

```powershell
.\.venv\Scripts\python.exe evaluate_dpo.py
```

This evaluates on the **12 preference validation pairs** held out from DPO updates. It loads the SFT and DPO adapters sequentially to conserve GPU VRAM. It reports:

- Mean DPO loss (lower is preferred on these labels)
- Mean implicit reward gap (positive indicates preference shift beyond reference)
- Implicit reward pair accuracy: fraction of pairs where DPO-implied chosen reward exceeds rejected reward

At the *initial*, unchanged reference, the implicit reward gap is exactly zero; this is a reference comparison, **not** a conventional accuracy benchmark. These metrics do **not** measure factual correctness or broad user satisfaction.

It saves `results/lesson5_evaluation.json`.

## E. Optional: compare generated answers

```powershell
.\.venv\Scripts\python.exe compare_dpo.py --prompt "Explain in one sentence why data leakage invalidates a benchmark."
```

This generates a deterministic sample from the SFT and DPO adapters, one at a time. A pair of generations is anecdotal, not statistical evaluation.

## Small-GPU troubleshooting

- GPU out of memory: close GPU-heavy apps and try `--max-length 128`. The script checks for oversize examples and stops, rather than truncating silently; if any examples exceed 128, use 160 or shorten those examples. GPU usage may still vary.
- CUDA unavailable: run `check_gpu.py` or the CUDA verification command from Lesson 2. Do not reinstall CPU-only PyTorch.
- `results/lora_adapter` missing: copy the files into your **existing Lesson 2 folder**, not a new empty project.
- `dpo_adapter` already exists: rename/move it before rerunning so you can preserve results from previous experiments.
- If validation DPO loss rises: the model may be overfitting preferences; **do not** tune with the locked Lesson 4 `data/test.jsonl` set.

## Research questions

1. Why can we cache reference log probabilities if the preference dataset is fixed?
2. Why doesn't DPO require a separately trained reward model?
3. Why is an SFT checkpoint the reference rather than an unrelated base model here?
4. How could biased chosen/rejected labels make a DPO model less helpful?
5. What is the difference between preference-pair accuracy and factual answer correctness?

## Official references

- DPO implementation and objective: https://huggingface.co/docs/trl/dpo_trainer
- PEFT adapters: https://huggingface.co/docs/peft/package_reference/peft_model
- Qwen model card: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct

**After you run it, paste the output from `train_dpo.py` and `evaluate_dpo.py`.** We will decide whether Lesson 6 (reinforcement learning) is justified or whether we need stronger preference data first.
