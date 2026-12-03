# FUNSD+ Layout NER Benchmark: 3D Cayley-STRING ModernBERT vs. Per-Head 3D Cayley-STRING ModernBERT

## Run Summary
- **Dataset**: `funsd_plus`
- **3D Cayley-STRING ModernBERT seeds (5)**: [42, 43, 44, 45, 46]
- **Per-Head 3D Cayley-STRING ModernBERT seeds (5)**: [42, 43, 44, 45, 46]
- *Metrics reported as percentage (`0–100`) `mean ± std` (sample std, `ddof=1` when `n > 1`).*

## Test Set Performance Comparison

| Metric | 3D Cayley-STRING ModernBERT | Per-Head 3D Cayley-STRING ModernBERT | Δ (string_per_head − string) |
| :--- | :---: | :---: | :---: |
| Validation Micro-F1 (best) | 68.96 ± 0.88 | 69.30 ± 0.98 | +0.34 pp |
| Test Precision | 65.89 ± 1.29 | 66.34 ± 0.79 | +0.46 pp |
| Test Recall | 69.22 ± 0.69 | 68.24 ± 0.78 | -0.98 pp |
| **Test Micro-F1** | 67.51 ± 0.74 | 67.28 ± 0.60 | **-0.23 pp** |
| Test `HEADER` F1 | 43.91 ± 3.02 | 43.62 ± 1.66 | -0.29 pp |
| Test `QUESTION` F1 | 73.30 ± 0.53 | 72.33 ± 0.41 | -0.97 pp |
| Test `ANSWER` F1 | 63.73 ± 1.52 | 64.22 ± 1.00 | +0.49 pp |

## Statistical Significance (Test Micro-F1)

- **Paired two-tailed $t$-test** (matched seeds [42, 43, 44, 45, 46], $df=4$): $\Delta = -0.23$ pp, 95% CI $[-0.61,\ +0.15]$ pp, $t = -1.674$, $p = 0.1695$ (significant at $\alpha=0.05$: **No**)
- **Welch's two-sample $t$-test** ($df=7.67$): $t = -0.543$, $p = 0.6025$

## Parameters & Throughput

| Measurement | 3D Cayley-STRING ModernBERT | Per-Head 3D Cayley-STRING ModernBERT | Difference |
| :--- | :---: | :---: | :---: |
| Total Parameters | 149,702,471 | 150,716,935 | +1,014,464 (+0.6777%) |
| STRING Rotary Parameters | 92,224 | 1,106,688 | +1,014,464 |
| Train Throughput (samples/s) | 23.4 ± 0.0 | 22.0 ± 0.0 | -1.4 |
| Train Throughput (tokens/s) | 7275 ± 15 | 6854 ± 9 | -421 |
| Eval Throughput (samples/s) | 84.4 ± 0.7 | 77.2 ± 1.3 | -7.3 |

## Per-Seed Breakdown

| Model | Seed | Best Val F1 | Test Precision | Test Recall | Test Micro-F1 | HEADER F1 | QUESTION F1 | ANSWER F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `string` | 42 | 69.02 | 66.26 | 68.83 | 67.52 | 40.24 | 73.14 | 64.33 |
| `string` | 43 | 67.63 | 63.61 | 69.17 | 66.28 | 42.41 | 73.30 | 61.06 |
| `string` | 44 | 68.68 | 66.70 | 68.86 | 67.76 | 45.32 | 72.63 | 64.88 |
| `string` | 45 | 69.55 | 66.64 | 68.83 | 67.72 | 43.35 | 73.34 | 64.38 |
| `string` | 46 | 69.90 | 66.21 | 70.43 | 68.25 | 48.21 | 74.10 | 63.99 |
| `string_per_head` | 42 | 69.54 | 66.76 | 67.64 | 67.20 | 43.37 | 72.42 | 63.99 |
| `string_per_head` | 43 | 68.09 | 65.39 | 67.26 | 66.31 | 44.38 | 71.94 | 62.59 |
| `string_per_head` | 44 | 69.19 | 67.17 | 68.62 | 67.88 | 46.06 | 72.56 | 65.00 |
| `string_per_head` | 45 | 70.77 | 65.62 | 69.21 | 67.37 | 41.94 | 71.90 | 64.97 |
| `string_per_head` | 46 | 68.91 | 66.78 | 68.48 | 67.62 | 42.35 | 72.84 | 64.53 |
