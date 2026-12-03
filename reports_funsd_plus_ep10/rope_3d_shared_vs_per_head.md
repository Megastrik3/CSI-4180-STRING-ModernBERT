# FUNSD+ Layout NER Benchmark: 3D RoPE ModernBERT (P=I) vs. Per-Head 3D RoPE ModernBERT (P=I)

## Run Summary
- **Dataset**: `funsd_plus`
- **3D RoPE ModernBERT (P=I) seeds (5)**: [42, 43, 44, 45, 46]
- **Per-Head 3D RoPE ModernBERT (P=I) seeds (5)**: [42, 43, 44, 45, 46]
- *Metrics reported as percentage (`0–100`) `mean ± std` (sample std, `ddof=1` when `n > 1`).*

## Test Set Performance Comparison

| Metric | 3D RoPE ModernBERT (P=I) | Per-Head 3D RoPE ModernBERT (P=I) | Δ (rope_3d_per_head − rope_3d) |
| :--- | :---: | :---: | :---: |
| Validation Micro-F1 (best) | 69.08 ± 0.92 | 68.99 ± 0.68 | -0.09 pp |
| Test Precision | 65.84 ± 2.59 | 65.58 ± 1.72 | -0.25 pp |
| Test Recall | 67.80 ± 1.62 | 67.80 ± 1.30 | +0.00 pp |
| **Test Micro-F1** | 66.77 ± 1.32 | 66.66 ± 1.14 | **-0.11 pp** |
| Test `HEADER` F1 | 43.10 ± 4.38 | 43.66 ± 2.76 | +0.56 pp |
| Test `QUESTION` F1 | 71.22 ± 1.18 | 71.56 ± 1.38 | +0.35 pp |
| Test `ANSWER` F1 | 64.42 ± 1.36 | 63.66 ± 1.02 | -0.76 pp |

## Statistical Significance (Test Micro-F1)

- **Paired two-tailed $t$-test** (matched seeds [42, 43, 44, 45, 46], $df=4$): $\Delta = -0.11$ pp, 95% CI $[-0.92,\ +0.71]$ pp, $t = -0.365$, $p = 0.7335$ (significant at $\alpha=0.05$: **No**)
- **Welch's two-sample $t$-test** ($df=7.85$): $t = -0.138$, $p = 0.8940$

## Parameters & Throughput

| Measurement | 3D RoPE ModernBERT (P=I) | Per-Head 3D RoPE ModernBERT (P=I) | Difference |
| :--- | :---: | :---: | :---: |
| Total Parameters | 149,612,359 | 149,635,591 | +23,232 (+0.0155%) |
| STRING Rotary Parameters | 2,112 | 25,344 | +23,232 |
| Train Throughput (samples/s) | 25.1 ± 0.1 | 24.0 ± 0.1 | -1.0 |
| Train Throughput (tokens/s) | 7809 ± 23 | 7483 ± 20 | -326 |
| Eval Throughput (samples/s) | 97.1 ± 0.3 | 90.6 ± 0.4 | -6.5 |

## Per-Seed Breakdown

| Model | Seed | Best Val F1 | Test Precision | Test Recall | Test Micro-F1 | HEADER F1 | QUESTION F1 | ANSWER F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `rope_3d` | 42 | 69.35 | 65.95 | 67.61 | 66.77 | 48.28 | 70.27 | 64.78 |
| `rope_3d` | 43 | 67.60 | 61.92 | 67.50 | 64.59 | 36.31 | 69.85 | 62.06 |
| `rope_3d` | 44 | 69.31 | 65.31 | 69.31 | 67.25 | 42.94 | 71.83 | 64.95 |
| `rope_3d` | 45 | 70.12 | 67.03 | 69.24 | 68.12 | 42.95 | 72.78 | 65.57 |
| `rope_3d` | 46 | 69.02 | 68.97 | 65.34 | 67.11 | 45.03 | 71.36 | 64.74 |
| `rope_3d_per_head` | 42 | 68.84 | 65.85 | 68.16 | 66.99 | 44.37 | 71.49 | 64.36 |
| `rope_3d_per_head` | 43 | 68.42 | 62.65 | 67.08 | 64.79 | 39.49 | 69.82 | 62.01 |
| `rope_3d_per_head` | 44 | 69.18 | 66.47 | 69.31 | 67.86 | 44.07 | 73.69 | 63.71 |
| `rope_3d_per_head` | 45 | 70.08 | 65.80 | 68.48 | 67.11 | 47.17 | 71.28 | 64.63 |
| `rope_3d_per_head` | 46 | 68.43 | 67.14 | 65.97 | 66.55 | 43.21 | 71.54 | 63.58 |
