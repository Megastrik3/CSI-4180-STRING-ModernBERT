# FUNSD+ Layout NER Benchmark: Baseline ModernBERT vs. Baseline ModernBERT + 2D Spatial

## Run Summary
- **Dataset**: `funsd_plus`
- **Baseline ModernBERT seeds (5)**: [42, 43, 44, 45, 46]
- **Baseline ModernBERT + 2D Spatial seeds (5)**: [42, 43, 44, 45, 46]
- *Metrics reported as percentage (`0–100`) `mean ± std` (sample std, `ddof=1` when `n > 1`).*

## Test Set Performance Comparison

| Metric | Baseline ModernBERT | Baseline ModernBERT + 2D Spatial | Δ (baseline_2d − baseline) |
| :--- | :---: | :---: | :---: |
| Validation Micro-F1 (best) | 65.25 ± 0.79 | 65.58 ± 0.66 | +0.32 pp |
| Test Precision | 61.47 ± 2.46 | 61.40 ± 1.41 | -0.07 pp |
| Test Recall | 63.15 ± 0.36 | 63.05 ± 1.55 | -0.10 pp |
| **Test Micro-F1** | 62.28 ± 1.21 | 62.20 ± 1.01 | **-0.08 pp** |
| Test `HEADER` F1 | 40.73 ± 3.79 | 40.64 ± 1.47 | -0.08 pp |
| Test `QUESTION` F1 | 66.82 ± 1.19 | 67.49 ± 0.88 | +0.67 pp |
| Test `ANSWER` F1 | 59.65 ± 1.49 | 58.79 ± 2.19 | -0.86 pp |

## Statistical Significance (Test Micro-F1)

- **Paired two-tailed $t$-test** (matched seeds [42, 43, 44, 45, 46], $df=4$): $\Delta = -0.08$ pp, 95% CI $[-1.78,\ +1.62]$ pp, $t = -0.124$, $p = 0.9074$ (significant at $\alpha=0.05$: **No**)
- **Welch's two-sample $t$-test** ($df=7.76$): $t = -0.108$, $p = 0.9171$

## Parameters & Throughput

| Measurement | Baseline ModernBERT | Baseline ModernBERT + 2D Spatial | Difference |
| :--- | :---: | :---: | :---: |
| Total Parameters | 149,610,247 | 149,766,919 | +156,672 (+0.1047%) |
| STRING Rotary Parameters | 0 | 0 | +0 |
| Train Throughput (samples/s) | 26.4 ± 0.1 | 26.2 ± 0.1 | -0.2 |
| Train Throughput (tokens/s) | 8226 ± 20 | 8152 ± 20 | -74 |
| Eval Throughput (samples/s) | 97.1 ± 2.0 | 97.5 ± 0.8 | +0.4 |

## Per-Seed Breakdown

| Model | Seed | Best Val F1 | Test Precision | Test Recall | Test Micro-F1 | HEADER F1 | QUESTION F1 | ANSWER F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` | 42 | 64.32 | 61.35 | 63.46 | 62.39 | 40.53 | 66.76 | 59.79 |
| `baseline` | 43 | 64.71 | 58.59 | 63.46 | 60.93 | 44.77 | 65.93 | 57.39 |
| `baseline` | 44 | 66.37 | 65.24 | 63.15 | 64.18 | 42.71 | 68.68 | 61.38 |
| `baseline` | 45 | 65.53 | 60.29 | 63.08 | 61.65 | 34.63 | 65.66 | 60.42 |
| `baseline` | 46 | 65.33 | 61.90 | 62.59 | 62.24 | 41.01 | 67.07 | 59.28 |
| `baseline_2d` | 42 | 65.62 | 62.73 | 63.32 | 63.03 | 42.44 | 67.80 | 60.00 |
| `baseline_2d` | 43 | 65.02 | 59.33 | 63.57 | 61.38 | 41.82 | 68.12 | 56.18 |
| `baseline_2d` | 44 | 65.61 | 62.68 | 62.35 | 62.51 | 39.16 | 66.44 | 60.84 |
| `baseline_2d` | 45 | 66.63 | 61.38 | 65.10 | 63.18 | 39.31 | 68.42 | 60.27 |
| `baseline_2d` | 46 | 65.01 | 60.90 | 60.92 | 60.91 | 40.50 | 66.67 | 56.68 |
