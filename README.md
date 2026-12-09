# 3D 2D-Layout Cayley-STRING for ModernBERT on FUNSD+ NER

A reproducible PyTorch benchmark comparing standard **ModernBERT-base** (`baseline`), **ModernBERT-base + 2D Spatial** (`baseline_2d`), **3D RoPE ModernBERT** (`rope_3d`), and **3D Cayley-STRING ModernBERT-base** (`string`) on the FUNSD+ document layout Named Entity Recognition (NER) task.

---

## 1. Overview

Standard ModernBERT uses 1D Rotary Position Embeddings (RoPE) indexed solely by sequential token position (`pos_linear`), alternating local sliding-window rotary frequencies (`theta = 10,000`) and global attention rotary frequencies (`theta = 160,000`).

**3D 2D-Layout Cayley-STRING** generalizes 1D RoPE to a 3D coordinate space combining sequential token position with 2D document bounding-box centers scaled from `[0, 1000]` to `[0, 100]`:

$$r_i = \begin{bmatrix} \text{pos}_{\text{linear}} \\ x_{\text{center}} \\ y_{\text{center}} \end{bmatrix} \in \mathbb{R}^3$$

1. `pos_linear`: 1-indexed sequential subword position (`0.0` for `[CLS]`, `float(linear_idx)` for `[SEP]`, `0.0` for padding).
2. `x_center`: Horizontal bounding-box center scaled to `[0, 100]` (`0.0` for special/pad tokens).
3. `y_center`: Vertical bounding-box center scaled to `[0, 100]` (`0.0` for special/pad tokens).

Each encoder layer's `ModernBertCayleySTRING` module replaces `layer.attn.rotary_emb` with:
- A learnable layer-specific orthogonal change-of-basis matrix $P = (I - S)(I + S)^{-1}$ via the Cayley transform of a skew-symmetric matrix $S = A - A^\top$ ($A \in \mathbb{R}^{d_{\text{head}} \times d_{\text{head}}}$), applied to queries and keys ($q \leftarrow q P$, $k \leftarrow k P$) right before rotary phase application:
  $$R(r_i) = \text{RoPE}_{\text{3D}}(r_i) P$$
- A learnable multi-dimensional frequency matrix $\Theta \in \mathbb{R}^{3 \times (d_{\text{head}}/2)}$ producing rotary phases $\text{coords} \cdot \Theta$.

### Identity-Preserving Initialization
At initialization ($t = 0$):
- $A = \mathbf{0} \implies S = \mathbf{0} \implies P = I_{d_{\text{head}}}$.
- $\Theta[0]$ (`pos_linear`) is initialized with each layer's pretrained ModernBERT inverse frequencies (`10,000` local / `160,000` global).
- $\Theta[1:]$ (`x_center` and `y_center`) are initialized to `0.0`.

Because $P = I$ and the two spatial frequency channels start at zero, the 3D Cayley-STRING model is **mathematically identical** to pretrained `ModernBERT-base` at training step 0, preventing catastrophic disruption of pretrained representations while allowing gradient descent to smoothly open spatial attention channels.

---

## 2. Environment Setup

### Option A: Using `devenv` (Nix / NixOS)
From the repository root, enter the declarative `devenv` shell (which provisions Python 3.12, CUDA-enabled PyTorch, and all dependencies from `requirements.txt`):

```bash
devenv shell
```

### Option B: Standard Virtual Environment (`pip` or `uv`)
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 3. Repository Structure

- [`requirements.txt`](requirements.txt) — Python package dependencies (`torch`, `transformers`, `datasets`, `seqeval`, `numpy`, `scipy`, `tqdm`).
- [`dataset.py`](dataset.py) — Loads `konfuzio/funsd_plus`, computes 3D layout coordinates `[pos_linear, x_center, y_center]` aligned with BPE subwords and IOB2 labels, and caches processed splits to `./cache/`.
- [`string_modernbert.py`](string_modernbert.py) — Implements `ModernBertCayleySTRING`, `ModernBert2DSpatialEmbedding`, SDPA-based attention patching, and the unified `build_model(model_type, model_name, num_labels)` builder.
- [`train.py`](train.py) — Multi-seed training and validation pipeline with decoupled AdamW learning rates (`backbone_lr` with weight decay vs. `head_lr` without decay for classifier head and STRING rotary parameters), linear warmup + cosine decay, AMP, gradient clipping, checkpointing, and `metrics.json` logging.
- [`evaluate.py`](evaluate.py) — Evaluates saved checkpoints on `validation` or `test` splits with full `seqeval` classification reports.
- [`compare.py`](compare.py) — Aggregates multi-seed runs into `mean ± std` tables, paired two-tailed $t$-test significance, parameter counts, throughput, and $\Delta\text{F1}$, saving `comparison_report.md`.
- [`run_funsd_plus_ablation.py`](run_funsd_plus_ablation.py) — Automated multi-seed ablation runner and consolidated summary generator.

---

## 4. Training Commands

The first run downloads and caches splits under `./cache/`, which subsequent runs reuse automatically:

### Train Baseline ModernBERT on FUNSD+ (Seeds 42, 43, 44)
```bash
python train.py \
  --dataset funsd_plus \
  --model_type baseline \
  --model_name answerdotai/ModernBERT-base \
  --seeds 42 43 44 \
  --epochs 10 \
  --batch_size 4 \
  --max_len 1024 \
  --backbone_lr 3e-5 \
  --head_lr 5e-4 \
  --weight_decay 0.01 \
  --warmup_ratio 0.1 \
  --output_dir ./runs_funsd_plus
```

### Train 3D Cayley-STRING ModernBERT on FUNSD+ (Seeds 42, 43, 44)
```bash
python train.py \
  --dataset funsd_plus \
  --model_type string \
  --model_name answerdotai/ModernBERT-base \
  --seeds 42 43 44 \
  --epochs 10 \
  --batch_size 4 \
  --max_len 1024 \
  --backbone_lr 3e-5 \
  --head_lr 5e-4 \
  --weight_decay 0.01 \
  --warmup_ratio 0.1 \
  --output_dir ./runs_funsd_plus
```

Checkpoints (`best_model.pt`) and run logs (`metrics.json`) are saved under `<output_dir>/<model_type>/seed_<seed>/`.

---

## 5. Testing & Evaluation Commands

Evaluate any saved checkpoint on the `validation` or `test` split:

```bash
# Evaluate Baseline ModernBERT (seed 42) on test split
python evaluate.py --checkpoint_dir ./runs_funsd_plus/baseline/seed_42 --split test

# Evaluate 3D Cayley-STRING ModernBERT (seed 42) on test split
python evaluate.py --checkpoint_dir ./runs_funsd_plus/string/seed_42 --split test
```

This prints Precision, Recall, Overall Micro-F1, throughput, and the full per-entity (`HEADER`, `QUESTION`, `ANSWER`) `seqeval` classification report, and writes `eval_<split>.json` inside the checkpoint directory.

---

## 6. Benchmark Comparison

After completing multi-seed training for both `baseline` and `string`, aggregate all runs and generate the statistical comparison report:

```bash
python compare.py --runs_dir ./runs_funsd_plus --output comparison_report_funsd_plus.md
```

This prints the comparison tables to the terminal and writes the markdown report containing:
- Multi-seed `mean ± std` for Validation Micro-F1, Test Precision, Test Recall, Test Micro-F1, and per-entity F1.
- Net $\Delta\text{F1}$ improvement (`STRING − Baseline` in percentage points) and paired two-tailed $t$-test significance.
- Total parameters, extra Cayley-STRING parameters, and training/evaluation throughput.
- Per-seed breakdown across all completed runs.
