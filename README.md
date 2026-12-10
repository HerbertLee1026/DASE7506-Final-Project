# Does On-Policy Distillation Improve Mathematical Reasoning or Fit Answer Format?

**DASE7506 Final Project Repository** · [Paper LaTeX Source](paper/main.tex) · [Step-125 LoRA Checkpoints](adapters/) · [Model Index & SHA-256](models.csv)

This repository contains the complete source code, configurations, LoRA checkpoints, frozen evaluation datasets, archived model completions, and manual audit records for our DASE7506 final project studying reverse-KL on-policy distillation (`Qwen2.5-0.5B-Instruct` student from a frozen `Qwen2.5-1.5B-Instruct` teacher on GSM8K).

---

## 1. Quick Start: Reproduce All 7 Paper Tables on CPU (< 5 Seconds)

An evaluation agent can reproduce and verify **every table and confidence interval in the paper** directly from the stored model completions on any CPU machine without GPUs/NPUs or external downloads.

### Dependencies & Versions (CPU Replay & Verification)

- **Python**: `3.11` or `3.12`
- **NumPy**: `2.2.6` (statistical reference environment; `>=2.0` supported)

```bash
pip install numpy==2.2.6
```

### Exact Commands to Reproduce the Main Results

Run the following four commands from the repository root:

```bash
# 1. Verify SHA-256 digests of all archived Phase 1-5 files
python3 -B verify_package.py

# 2. Re-score all 10,400 archived GSM8K dev & SVAMP completions and recompute bootstrap CIs
python3 -B replay.py --out recomputed
python3 -B verify_package.py --compare recomputed

# 3. Reproduce and verify all 7 tables (Tables I-VII) and headline numbers in paper/main.tex
python3 -B reproduce_paper_tables.py
```

`reproduce_paper_tables.py` recomputes and asserts exact agreement for:
- **Table I (`tab:counts`)**: Correct final answers out of 200 on `GSM8K dev`, `SVAMP seen`, and `SVAMP new` across all four student conditions (`Untouched`, `On-policy distillation`, `Fixed trajectory`, `Gold-answer SFT`) under both frozen scorers (`Orig.` and `Expl.`).
- **Table II (`tab:deltas`)**: Paired percentage-point differences and 4,000-resample question-paired 95% bootstrap intervals (`default_rng(731908)`).
- **Table III (`tab:split`)**: 2x2 agreement and split between the original `####` string extractor and the explicit numeric rule.
- **Table IV (`tab:types`)**: Explicit-rule accuracy on locked `SVAMP new` broken down by arithmetic operation (`Subtraction`, `Addition`, `Common-Division`, `Multiplication`).
- **Table V (`tab:math`)**: Paired differences and 95% intervals on the locked 200-item `MATH` subset (`opd_fill/math_lock.json` and `opd_fill/out/math_*.jsonl`).
- **Tables VI & VII (`tab:audit`, `tab:hand`)**: Blind manual step-validity audit (40 items, 120 traces) and 100-item committed final-number audit (`opd_fill/audit/`).

---

## 2. Repository Structure & Checkpoints

| Path | Description |
|---|---|
| [`reproduce_paper_tables.py`](reproduce_paper_tables.py) | One-command CPU script that reproduces and asserts all 7 tables in the paper. |
| [`paper/main.tex`](paper/main.tex), [`paper/references.bib`](paper/references.bib) | IEEE conference paper LaTeX source and bibliography. |
| [`paper/audit_sample.json`](paper/audit_sample.json) | Pre-specified 20 GSM8K + 20 SVAMP item IDs locked before manual step auditing. |
| [`adapters/`](adapters/) | All 21 step-125 LoRA checkpoints (`adapter_config.json` and `adapter_model.safetensors`), including `E6-384-{42,123,2026}` (on-policy), `E5-384-{42,123,2026}` (fixed trajectory), and `E2-0-{42,123,2026}` (gold-answer SFT). |
| [`models.csv`](models.csv) | Full checkpoint registry with base model revisions and SHA-256 digests. |
| [`scorers/gsm_original_core.py`](scorers/gsm_original_core.py), [`scorers/scoring.py`](scorers/scoring.py) | Frozen implementations of the original `####` string scorer and the format-tolerant explicit numeric scorer. |
| [`inputs/order.json`](inputs/order.json), [`inputs/SVAMP.json`](inputs/SVAMP.json) | Frozen evaluation item orders and local SVAMP dataset copy. |
| [`predictions/gsm8k_dev.jsonl.gz`](predictions/gsm8k_dev.jsonl.gz), [`predictions/svamp.jsonl.gz`](predictions/svamp.jsonl.gz) | Archived completions, token IDs, and per-item scores on GSM8K dev (4,600 rows) and SVAMP (5,800 rows). |
| [`opd_fill/math_lock.json`](opd_fill/math_lock.json) | Frozen 200-problem MATH test subset (`default_rng(42).choice(5000, size=200, replace=False)`). |
| [`opd_fill/out/`](opd_fill/out/) | Greedy 512-token completions and scores on the locked 200 MATH items (`E0-0-42`, `E1-0-42`, `E6-384-{42,123,2026}`, `E2-0-{42,123,2026}`) and teacher SVAMP runs. |
| [`opd_fill/audit/`](opd_fill/audit/) | Blind A/B/C audit sheets (`blind.md`, `wave2/part*.md`), randomization keys, labels, and unblinding scripts for Tables VI and VII. |
| [`project_sources/`](project_sources/) | Full training and evaluation source code (`opd/`, `phase2/`, `phase2_length384/`, `phase3a/`, `phase4_generalization/`) and frozen YAML/JSON configs. |
| [`evidence/`](evidence/) | Training logs (`formal_training.zip`), exact training commands (`commands.csv`), and hardware environment manifests. |

---

## 3. Verifying Checkpoints & Rerunning Model Inference (GPU / NPU)

### Base Models & Data

- **Student Base Model**: `Qwen/Qwen2.5-0.5B-Instruct` (revision `7ae557604adf67be50417f59c2c2f167def9a775`, `model.safetensors` SHA-256: `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`)
- **Teacher Base Model**: `Qwen/Qwen2.5-1.5B-Instruct` (revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, `model.safetensors` SHA-256: `dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee`)
- **MATH Benchmark**: `EleutherAI/hendrycks_math` (test split; locked 200 items in `opd_fill/math_lock.json`)

### Checkpoint Integrity Verification

```bash
# Verify all 21 LoRA adapter SHA-256 digests (requires only Python standard library)
python3 -B check_adapter.py

# Optional: verify loading an adapter onto the local student base model
python3 -B check_adapter.py --instance E6-384-42 --base "$QWEN_STUDENT"
```

### Rerunning Locked MATH Evaluation on a CUDA GPU

Dependencies for GPU decoding (`opd_fill/run_fill.py`):
- `torch==2.7.0+cu128`
- `transformers==4.57.6`
- `peft==0.15.2`
- `numpy==2.2.6`
- `pyarrow` / `huggingface_hub` (only if downloading models/data from Hugging Face)

```bash
cd opd_fill
# 1. Download exact student/teacher revisions into opd_fill/models/
python3 -B download_models.py

# 2. Run greedy 512-token evaluation on the locked 200 MATH items (links adapters from ../adapters)
ln -sfn ../adapters adapters
python3 -B run_fill.py --gpu 0 --instances E0-0-42,E1-0-42,E6-384-42,E6-384-123,E6-384-2026,E2-0-42,E2-0-123,E2-0-2026 --tasks math --batch 8

# 3. Recompute paired bootstrap intervals on MATH
python3 -B summarize_fill.py
```

### Rerunning GSM8K Dev / SVAMP Inference & Training

The archived GSM8K and SVAMP student runs were executed on Ascend 910B2 NPUs (`torch==2.5.1`, `torch_npu==2.5.1.post1.dev20250528`, `transformers==4.51.3`, `peft==0.15.2`, `numpy==2.2.6`; full manifest in [`project_sources/phase2_length384/20261209T091620Z-gsm8k/environment.json`](project_sources/phase2_length384/20261209T091620Z-gsm8k/environment.json)).

```bash
# Portable single-accelerator evaluation entry point for GSM8K dev or SVAMP seen
python3 -B review_inference.py --dataset gsm8k-dev --instance E6-384-42 --base "$QWEN_STUDENT" --out my_dev_run.jsonl
```

Full step-by-step provenance for the original Ascend training runs (`project_sources/phase2_length384/20261209T091620Z-gsm8k/train384.py`) and exact command lines are archived in [`REPRODUCE_PHASE5.md`](REPRODUCE_PHASE5.md) and [`evidence/commands.csv`](evidence/commands.csv).
