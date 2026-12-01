# AI Research Lab — Lesson 6: Reinforcement Learning with Group-Relative Rewards

**Goal:** Learn the core mechanism behind GRPO using **verifiable arithmetic rewards** and a **single on-policy update per sampled group**. Start from the DPO adapter you already trained on your RTX 3050 6GB laptop.

## Important scope distinction

This is an **educational GRPO-inspired single-update policy-gradient implementation**, not a drop-in implementation of the entire GRPO algorithm or an alternative to `trl.GRPOTrainer` for research claims. We sample four responses for the same prompt, score them using a deterministic rule, calculate normalized group-relative advantages, and update the LoRA parameters once. 

- Included: online generation, group-relative advantages, completion-only log probabilities, one on-policy update, mixed precision, gradient clipping, training logs, and an untouched validation dataset.
- **Not included:** PPO-style clipped importance ratios over stale rollouts, repeated policy updates on one batch, or a frozen reference-model KL regularizer. Here, KL beta is effectively **0**.
- Because there is **one fresh sample followed immediately by one update**, this uses the same first-step policy-gradient direction as the unclipped single-update GRPO surrogate, assuming identical sampling and scoring distributions. It should **not** be described as a complete GRPO implementation.

For the complete, actively maintained trainer see <https://huggingface.co/docs/trl/grpo_trainer>. Original paper: <https://arxiv.org/abs/2402.03300>.

## Use your existing project — don't create another `.venv`

Copy the following files/folder from this ZIP into the **root of your existing Lesson 2 project**, which already contains `.venv`, `train_lora.py`, and `results/dpo_adapter/`:

```text
AI_Research_Lab_Lesson_2_LoRA/
├── .venv/
├── results/
│   ├── lora_adapter/             (keep this unchanged)
│   └── dpo_adapter/              (keep this unchanged)
├── rl_data/
│   ├── train.jsonl              (42 problems)
│   └── validation.jsonl         (18 new problems)
├── rl_utils.py
├── rl_model_utils.py
├── validate_rl_tasks.py
├── test_lesson6.py
├── train_rl.py
└── evaluate_rl.py
```

**Do not copy `rl_data/validation.jsonl` into `rl_data/train.jsonl`.** Don't run gradient updates on validation data.

## Step 1. Audit the arithmetic dataset

PowerShell:

```powershell
.\.venv\Scripts\python.exe validate_rl_tasks.py
.\.venv\Scripts\python.exe test_lesson6.py
```

Expected output includes:

```text
Lesson 6 dataset audit: PASS
  train: 42
  validation: 18
Lesson 6 offline unit tests: PASS
```

The 42 training examples and 18 validation examples are mechanically generated and contain small addition, subtraction, and multiplication questions. They are not real-world reasoning benchmarks.

## Step 2. Train with fresh on-policy generations

```powershell
.\.venv\Scripts\python.exe train_rl.py --steps 20 --group-size 4
```

Expected log format (**numbers vary**):

```text
GPU: NVIDIA GeForce RTX 3050 6GB Laptop GPU
Starting adapter: ...\results\dpo_adapter
Objective: one fresh rollout group / step, group-relative REINFORCE; KL beta=0
Step   1 | reward ... | range ... | UPDATED
Step   2 | reward ... | range ... | SKIPPED (equal rewards)
...
Optimizer updates: .../20
Saved new adapter: ...\results\rl_adapter
```

### How one training step works

1. Randomly choose one arithmetic prompt from training only.
2. Sample **four** completions from the current adapter with temperature 1 and without top-k/top-p truncation.
3. Score each text response against a numerical answer. `FINAL: <correct integer>` earns 1.0; exact format with wrong answer earns 0.20; a bare correct integer earns 0.80; an otherwise wordy output with exactly one correct number earns 0.55; all others score 0.
4. Normalize rewards **within that group**. Higher-than-average samples get positive advantages and lower-than-average samples get negative advantages.
5. Backpropagate the negative advantage-weighted mean completion log probability and perform one optimizer update.
6. If all four scores are identical, **skip** the update (no useful relative reward signal).

**Do not interpret loss decreasing or reward increasing on sampled training completions as evidence of broadly improved reasoning.** Reward-hacking and regressions are possible.

## Step 3. Evaluate against the unchanged DPO adapter

```powershell
.\.venv\Scripts\python.exe evaluate_rl.py
```

The script loads **one model at a time** to fit within your GPU memory, greedily decodes the same 18 held-out arithmetic problems, and compares:

- Mean verifiable rule reward (0–1).
- Exact `FINAL: <integer>` format correctness.
- Presence of exactly one correct integer (format-independent).

It stores examples of both sets of outputs so you can inspect errors and side effects. **The correct outcome is whatever the benchmark shows, even if the RL adapter regresses or is unchanged.**

## Output files

```text
results/
├── lora_adapter/                    (Lesson 2, unchanged)
├── dpo_adapter/                     (Lesson 5, unchanged)
├── rl_adapter/                      (new Lesson 6 adapter)
├── lesson6_history.csv              (per-step rewards/updates)
├── lesson6_rollouts.jsonl           (sampled answers and rewards)
├── lesson6_summary.json            (training configuration and memory use)
├── lesson6_evaluation.json         (fixed validation metrics)
└── lesson6_comparison.jsonl        (before/after responses)
```

## If VRAM is exhausted

Close GPU-heavy applications and use smaller settings:

```powershell
.\.venv\Scripts\python.exe train_rl.py --steps 10 --group-size 2 --max-new-tokens 12
```

To retry after an interrupted or completed run **without overwriting the existing output**, choose a separate adapter path:

```powershell
.\.venv\Scripts\python.exe train_rl.py --steps 10 --output-adapter results/rl_adapter_trial2
.\.venv\Scripts\python.exe evaluate_rl.py --rl-adapter results/rl_adapter_trial2
```

If all rollout groups show `SKIPPED (equal rewards)`, **there was no policy-gradient learning signal**. Inspect `lesson6_rollouts.jsonl` to understand whether every answer was right, wrong, or equally formatted. Try a *new training-only task set with greater diversity*, not more tuning against the validation split.

## What you should report

Please share: `Optimizer updates: N/20`, `Peak allocated VRAM`, and the three rows produced by `evaluate_rl.py`. Share an example from `lesson6_comparison.jsonl` only if needed; **never send private identity documents, login credentials, or API keys.**

## Cautions

- **No assurance of improved model quality** after 20 steps or on 18 synthetic questions.
- The `FINAL` reward is easily gamed; it is intentionally simplified for a learning experiment.
- Repeated evaluation on the same held-out set while adjusting settings invalidates its independence. Freeze training settings in advance, or collect a new test set.
- Model inference and training run on your own machine. The Hugging Face model may download if it is not cached.
- Generated adapter folders are small relative to the original model and require the original Qwen weights to run.
- These scripts have been **syntax-checked and the reward/dataset unit tests were run on CPU**. Full GPU execution has **not** been verified on your specific Windows setup.
