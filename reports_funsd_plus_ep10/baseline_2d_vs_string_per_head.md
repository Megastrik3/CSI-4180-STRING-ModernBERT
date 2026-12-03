# FUNSD+ Layout NER Benchmark: Baseline ModernBERT + 2D Spatial vs. Per-Head 3D Cayley-STRING ModernBERT

## Run Summary
- **Dataset**: `funsd_plus`
- **Baseline ModernBERT + 2D Spatial seeds (5)**: [42, 43, 44, 45, 46]
- **Per-Head 3D Cayley-STRING ModernBERT seeds (5)**: [42, 43, 44, 45, 46]
- *Metrics reported as percentage (`0–100`) `mean ± std` (sample std, `ddof=1` when `n > 1`).*

## Test Set Performance Comparison

| Metric | Baseline ModernBERT + 2D Spatial | Per-Head 3D Cayley-STRING ModernBERT | Δ (string_per_head − baseline_2d) |
| :--- | :---: | :---: | :---: |
| Validation Micro-F1 (best) | 65.58 ± 0.66 | 69.30 ± 0.98 | +3.72 pp |
| Test Precision | 61.40 ± 1.41 | 66.34 ± 0.79 | +4.94 pp |
| Test Recall | 63.05 ± 1.55 | 68.24 ± 0.78 | +5.19 pp |
| **Test Micro-F1** | 62.20 ± 1.01 | 67.28 ± 0.60 | **+5.07 pp** |
| Test `HEADER` F1 | 40.64 ± 1.47 | 43.62 ± 1.66 | +2.97 pp |
| Test `QUESTION` F1 | 67.49 ± 0.88 | 72.33 ± 0.41 | +4.84 pp |
| Test `ANSWER` F1 | 58.79 ± 2.19 | 64.22 ± 1.00 | +5.43 pp |

## Statistical Significance (Test Micro-F1)

- **Paired two-tailed $t$-test** (matched seeds [42, 43, 44, 45, 46], $df=4$): $\Delta = +5.07$ pp, 95% CI $[+3.77,\ +6.38]$ pp, $t = +10.827$, $p = 0.0004$ (significant at $\alpha=0.05$: **Yes**)
- **Welch's two-sample $t$-test** ($df=6.49$): $t = +9.653$, $p = 0.0000$

## Parameters & Throughput

| Measurement | Baseline ModernBERT + 2D Spatial | Per-Head 3D Cayley-STRING ModernBERT | Difference |
| :--- | :---: | :---: | :---: |
| Total Parameters | 149,766,919 | 150,716,935 | +950,016 (+0.6343%) |
| STRING Rotary Parameters | 0 | 1,106,688 | +1,106,688 |
| Train Throughput (samples/s) | 26.2 ± 0.1 | 22.0 ± 0.0 | -4.2 |
| Train Throughput (tokens/s) | 8152 ± 20 | 6854 ± 9 | -1298 |
| Eval Throughput (samples/s) | 97.5 ± 0.8 | 77.2 ± 1.3 | -20.3 |

## Per-Seed Breakdown

| Model | Seed | Best Val F1 | Test Precision | Test Recall | Test Micro-F1 | HEADER F1 | QUESTION F1 | ANSWER F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_2d` | 42 | 65.62 | 62.73 | 63.32 | 63.03 | 42.44 | 67.80 | 60.00 |
| `baseline_2d` | 43 | 65.02 | 59.33 | 63.57 | 61.38 | 41.82 | 68.12 | 56.18 |
| `baseline_2d` | 44 | 65.61 | 62.68 | 62.35 | 62.51 | 39.16 | 66.44 | 60.84 |
| `baseline_2d` | 45 | 66.63 | 61.38 | 65.10 | 63.18 | 39.31 | 68.42 | 60.27 |
| `baseline_2d` | 46 | 65.01 | 60.90 | 60.92 | 60.91 | 40.50 | 66.67 | 56.68 |
| `string_per_head` | 42 | 69.54 | 66.76 | 67.64 | 67.20 | 43.37 | 72.42 | 63.99 |
| `string_per_head` | 43 | 68.09 | 65.39 | 67.26 | 66.31 | 44.38 | 71.94 | 62.59 |
| `string_per_head` | 44 | 69.19 | 67.17 | 68.62 | 67.88 | 46.06 | 72.56 | 65.00 |
| `string_per_head` | 45 | 70.77 | 65.62 | 69.21 | 67.37 | 41.94 | 71.90 | 64.97 |
| `string_per_head` | 46 | 68.91 | 66.78 | 68.48 | 67.62 | 42.35 | 72.84 | 64.53 |
