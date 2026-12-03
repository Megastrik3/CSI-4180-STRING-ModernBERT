# FUNSD+ Layout NER Benchmark: Baseline ModernBERT + 2D Spatial vs. Per-Head 3D RoPE ModernBERT (P=I)

## Run Summary
- **Dataset**: `funsd_plus`
- **Baseline ModernBERT + 2D Spatial seeds (5)**: [42, 43, 44, 45, 46]
- **Per-Head 3D RoPE ModernBERT (P=I) seeds (5)**: [42, 43, 44, 45, 46]
- *Metrics reported as percentage (`0–100`) `mean ± std` (sample std, `ddof=1` when `n > 1`).*

## Test Set Performance Comparison

| Metric | Baseline ModernBERT + 2D Spatial | Per-Head 3D RoPE ModernBERT (P=I) | Δ (rope_3d_per_head − baseline_2d) |
| :--- | :---: | :---: | :---: |
| Validation Micro-F1 (best) | 65.58 ± 0.66 | 68.99 ± 0.68 | +3.41 pp |
| Test Precision | 61.40 ± 1.41 | 65.58 ± 1.72 | +4.18 pp |
| Test Recall | 63.05 ± 1.55 | 67.80 ± 1.30 | +4.75 pp |
| **Test Micro-F1** | 62.20 ± 1.01 | 66.66 ± 1.14 | **+4.46 pp** |
| Test `HEADER` F1 | 40.64 ± 1.47 | 43.66 ± 2.76 | +3.02 pp |
| Test `QUESTION` F1 | 67.49 ± 0.88 | 71.56 ± 1.38 | +4.07 pp |
| Test `ANSWER` F1 | 58.79 ± 2.19 | 63.66 ± 1.02 | +4.86 pp |

## Statistical Significance (Test Micro-F1)

- **Paired two-tailed $t$-test** (matched seeds [42, 43, 44, 45, 46], $df=4$): $\Delta = +4.46$ pp, 95% CI $[+3.25,\ +5.67]$ pp, $t = +10.222$, $p = 0.0005$ (significant at $\alpha=0.05$: **Yes**)
- **Welch's two-sample $t$-test** ($df=7.88$): $t = +6.525$, $p = 0.0002$

## Parameters & Throughput

| Measurement | Baseline ModernBERT + 2D Spatial | Per-Head 3D RoPE ModernBERT (P=I) | Difference |
| :--- | :---: | :---: | :---: |
| Total Parameters | 149,766,919 | 149,635,591 | -131,328 (-0.0877%) |
| STRING Rotary Parameters | 0 | 25,344 | +25,344 |
| Train Throughput (samples/s) | 26.2 ± 0.1 | 24.0 ± 0.1 | -2.1 |
| Train Throughput (tokens/s) | 8152 ± 20 | 7483 ± 20 | -669 |
| Eval Throughput (samples/s) | 97.5 ± 0.8 | 90.6 ± 0.4 | -6.9 |

## Per-Seed Breakdown

| Model | Seed | Best Val F1 | Test Precision | Test Recall | Test Micro-F1 | HEADER F1 | QUESTION F1 | ANSWER F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_2d` | 42 | 65.62 | 62.73 | 63.32 | 63.03 | 42.44 | 67.80 | 60.00 |
| `baseline_2d` | 43 | 65.02 | 59.33 | 63.57 | 61.38 | 41.82 | 68.12 | 56.18 |
| `baseline_2d` | 44 | 65.61 | 62.68 | 62.35 | 62.51 | 39.16 | 66.44 | 60.84 |
| `baseline_2d` | 45 | 66.63 | 61.38 | 65.10 | 63.18 | 39.31 | 68.42 | 60.27 |
| `baseline_2d` | 46 | 65.01 | 60.90 | 60.92 | 60.91 | 40.50 | 66.67 | 56.68 |
| `rope_3d_per_head` | 42 | 68.84 | 65.85 | 68.16 | 66.99 | 44.37 | 71.49 | 64.36 |
| `rope_3d_per_head` | 43 | 68.42 | 62.65 | 67.08 | 64.79 | 39.49 | 69.82 | 62.01 |
| `rope_3d_per_head` | 44 | 69.18 | 66.47 | 69.31 | 67.86 | 44.07 | 73.69 | 63.71 |
| `rope_3d_per_head` | 45 | 70.08 | 65.80 | 68.48 | 67.11 | 47.17 | 71.28 | 64.63 |
| `rope_3d_per_head` | 46 | 68.43 | 67.14 | 65.97 | 66.55 | 43.21 | 71.54 | 63.58 |
