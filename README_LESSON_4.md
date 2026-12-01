# AI Research Lab — Lesson 4: Dataset engineering & independent testing

**Status coming in:** Lesson 3 finished on RTX 3050. Base loss: 3.7421, LoRA loss: 2.7721 on the same 6 development examples. Delta: -0.9700. That is encouraging **only on those six examples**; the development set was repeatedly consulted during training.

## Research goal

Learn to separate **training** (updates weights), **validation/development** (selects steps and hyperparameters), and **locked test** (final evaluation after choices are fixed). Check formatting, exact collisions, approximate prompt overlap, potential sensitive data, and group-level performance. See the [Hugging Face evaluation considerations](https://huggingface.co/docs/evaluate/considerations) and [Hugging Face split guidance](https://huggingface.co/docs/course/chapter5/3).

### What is included

- `data/test.jsonl`: 45 *newly authored educational examples*, not part of the Lesson 2 train or validation files. They are grouped as `training`, `evaluation`, and `transfer`.
- `audit_dataset.py`: Python-standard-library checks for schema, suspicious private data, exact duplicate instructions, fuzzy near-duplicates, counts, and SHA-256 fingerprints.
- `evaluate_test.py`: GPU comparison of **the same base and Lesson 2 LoRA adapter**, using answer-only token loss without silent truncation. Saves separate Lesson 4 result files.

> The 45 questions are a **synthetic exercise**, not an externally validated benchmark. Review them for factual accuracy and task relevance BEFORE running the final evaluation. They are fresh relative to Lesson 2's local fine-tuning files; we cannot verify whether the base model ever encountered similar material during pretraining.

## Where to copy the files

Open your **existing** `AI_Research_Lab_Lesson_2_LoRA` directory in Antigravity IDE. Copy:

```
audit_dataset.py           -> <LESSON_2_ROOT>/audit_dataset.py
evaluate_test.py           -> <LESSON_2_ROOT>/evaluate_test.py
data/test.jsonl            -> <LESSON_2_ROOT>/data/test.jsonl
```

Do **not** overwrite `train_lora.py`, `compare.py`, `evaluate_models.py`, `.venv`, `data/train.jsonl`, `data/validation.jsonl`, or `results/lora_adapter`.

## 1 — Audit without loading a model (CPU only)

```powershell
.\.venv\Scripts\python.exe audit_dataset.py
```

Expected: `train: 24`, `validation: 6`, `test: 45`, and `PASS` unless warnings/errors are identified. The audit saves `results/lesson4_dataset_audit.json`. Warnings require human review; exact duplicate instructions are errors. The scanner cannot detect all semantic leakage or all private information.

## 2 — Human review and freeze the test set

Read every row of `data/test.jsonl`, verify that answers are correct and unambiguous, remove any unsafe/private content, and ensure the test matches what you mean to measure. Review audit warnings. **Before evaluation**, record the test-set SHA-256 from the audit file and commit the dataset to Git if appropriate (but do not commit model weights or secrets). Once frozen, do not change the test set or the already-trained LoRA adapter based on outcomes.

## 3 — Run one locked test comparison (GPU)

```powershell
.\.venv\Scripts\python.exe evaluate_test.py
```

Optional: `--max-length 256` if you extend the examples. Unlike the Lesson 3 script, this script **refuses** any example that would be truncated. It scores answer tokens only, using the same Qwen chat template and comparing both models on identical references.

Outputs (does not overwrite Lesson 3 files):

```
results/lesson4_dataset_audit.json
results/lesson4_test_summary.json
results/lesson4_test_comparison.csv
```

Read the category breakdown in `lesson4_test_summary.json`. Improvement on the `training` and `evaluation` question groups alongside degradation on `transfer` can be a sign of narrower adaptation. The categories are approximate teaching groupings, not a scientific domain classification.

## 4 — Research write-up

Record:

1. Test-set SHA-256 and number of examples.
2. Overall base loss, LoRA loss, and delta.
3. Category-specific differences (training/evaluation/transfer).
4. Five questions where LoRA improved the most and five where it regressed.
5. Limitations: synthetic data, 45 examples, reference-only likelihood, potential base pretraining overlap.

> Do not interpret a lower reference-token loss as proof of more correct or useful natural-language answers. For that claim, you also need response-level, task-specific grading, and ideally independent human evaluation on broader examples.

## Next lab

Lesson 5: **preference datasets and DPO**, with a sanity-check on whether DPO is the right method for a low-memory GPU. Start by building *good* chosen/rejected pairs from human judgments, not auto-generated labels you assume are correct.
