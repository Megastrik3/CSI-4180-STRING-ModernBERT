# FUNSD+ Layout NER Benchmark: Baseline ModernBERT + 2D Spatial vs. 3D RoPE ModernBERT (P=I)

## Run Summary
- **Dataset**: `funsd_plus`
- **Baseline ModernBERT + 2D Spatial seeds (5)**: [42, 43, 44, 45, 46]
- **3D RoPE ModernBERT (P=I) seeds (5)**: [42, 43, 44, 45, 46]
- *Metrics reported as percentage (`0–100`) `mean ± std` (sample std, `ddof=1` when `n > 1`).*

## Test Set Performance Comparison

| Metric | Baseline ModernBERT + 2D Spatial | 3D RoPE ModernBERT (P=I) | Δ (rope_3d − baseline_2d) |
| :--- | :---: | :---: | :---: |
| Validation Micro-F1 (best) | 65.58 ± 0.66 | 69.08 ± 0.92 | +3.50 pp |
| Test Precision | 61.40 ± 1.41 | 65.84 ± 2.59 | +4.43 pp |
| Test Recall | 63.05 ± 1.55 | 67.80 ± 1.62 | +4.75 pp |
| **Test Micro-F1** | 62.20 ± 1.01 | 66.77 ± 1.32 | **+4.57 pp** |
| Test `HEADER` F1 | 40.64 ± 1.47 | 43.10 ± 4.38 | +2.46 pp |
| Test `QUESTION` F1 | 67.49 ± 0.88 | 71.22 ± 1.18 | +3.73 pp |
| Test `ANSWER` F1 | 58.79 ± 2.19 | 64.42 ± 1.36 | +5.63 pp |

## Statistical Significance (Test Micro-F1)

- **Paired two-tailed $t$-test** (matched seeds [42, 43, 44, 45, 46], $df=4$): $\Delta = +4.57$ pp, 95% CI $[+3.13,\ +6.00]$ pp, $t = +8.839$, $p = 0.0009$ (significant at $\alpha=0.05$: **Yes**)
- **Welch's two-sample $t$-test** ($df=7.51$): $t = +6.153$, $p = 0.0004$

## Parameters & Throughput

| Measurement | Baseline ModernBERT + 2D Spatial | 3D RoPE ModernBERT (P=I) | Difference |
| :--- | :---: | :---: | :---: |
| Total Parameters | 149,766,919 | 149,612,359 | -154,560 (-0.1032%) |
| STRING Rotary Parameters | 0 | 2,112 | +2,112 |
| Train Throughput (samples/s) | 26.2 ± 0.1 | 25.1 ± 0.1 | -1.1 |
| Train Throughput (tokens/s) | 8152 ± 20 | 7809 ± 23 | -344 |
| Eval Throughput (samples/s) | 97.5 ± 0.8 | 97.1 ± 0.3 | -0.4 |

## Per-Seed Breakdown

| Model | Seed | Best Val F1 | Test Precision | Test Recall | Test Micro-F1 | HEADER F1 | QUESTION F1 | ANSWER F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_2d` | 42 | 65.62 | 62.73 | 63.32 | 63.03 | 42.44 | 67.80 | 60.00 |
| `baseline_2d` | 43 | 65.02 | 59.33 | 63.57 | 61.38 | 41.82 | 68.12 | 56.18 |
| `baseline_2d` | 44 | 65.61 | 62.68 | 62.35 | 62.51 | 39.16 | 66.44 | 60.84 |
| `baseline_2d` | 45 | 66.63 | 61.38 | 65.10 | 63.18 | 39.31 | 68.42 | 60.27 |
| `baseline_2d` | 46 | 65.01 | 60.90 | 60.92 | 60.91 | 40.50 | 66.67 | 56.68 |
| `rope_3d` | 42 | 69.35 | 65.95 | 67.61 | 66.77 | 48.28 | 70.27 | 64.78 |
| `rope_3d` | 43 | 67.60 | 61.92 | 67.50 | 64.59 | 36.31 | 69.85 | 62.06 |
| `rope_3d` | 44 | 69.31 | 65.31 | 69.31 | 67.25 | 42.94 | 71.83 | 64.95 |
| `rope_3d` | 45 | 70.12 | 67.03 | 69.24 | 68.12 | 42.95 | 72.78 | 65.57 |
| `rope_3d` | 46 | 69.02 | 68.97 | 65.34 | 67.11 | 45.03 | 71.36 | 64.74 |
