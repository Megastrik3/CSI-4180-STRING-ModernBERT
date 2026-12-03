# FUNSD+ Layout NER Benchmark: Baseline ModernBERT vs. Per-Head 3D Cayley-STRING ModernBERT

## Run Summary
- **Dataset**: `funsd_plus`
- **Baseline ModernBERT seeds (5)**: [42, 43, 44, 45, 46]
- **Per-Head 3D Cayley-STRING ModernBERT seeds (5)**: [42, 43, 44, 45, 46]
- *Metrics reported as percentage (`0–100`) `mean ± std` (sample std, `ddof=1` when `n > 1`).*

## Test Set Performance Comparison

| Metric | Baseline ModernBERT | Per-Head 3D Cayley-STRING ModernBERT | Δ (string_per_head − baseline) |
| :--- | :---: | :---: | :---: |
| Validation Micro-F1 (best) | 65.25 ± 0.79 | 69.30 ± 0.98 | +4.05 pp |
| Test Precision | 61.47 ± 2.46 | 66.34 ± 0.79 | +4.87 pp |
| Test Recall | 63.15 ± 0.36 | 68.24 ± 0.78 | +5.09 pp |
| **Test Micro-F1** | 62.28 ± 1.21 | 67.28 ± 0.60 | **+5.00 pp** |
| Test `HEADER` F1 | 40.73 ± 3.79 | 43.62 ± 1.66 | +2.89 pp |
| Test `QUESTION` F1 | 66.82 ± 1.19 | 72.33 ± 0.41 | +5.51 pp |
| Test `ANSWER` F1 | 59.65 ± 1.49 | 64.22 ± 1.00 | +4.57 pp |

## Statistical Significance (Test Micro-F1)

- **Paired two-tailed $t$-test** (matched seeds [42, 43, 44, 45, 46], $df=4$): $\Delta = +5.00$ pp, 95% CI $[+4.02,\ +5.98]$ pp, $t = +14.115$, $p = 0.0001$ (significant at $\alpha=0.05$: **Yes**)
- **Welch's two-sample $t$-test** ($df=5.85$): $t = +8.291$, $p = 0.0002$

## Parameters & Throughput

| Measurement | Baseline ModernBERT | Per-Head 3D Cayley-STRING ModernBERT | Difference |
| :--- | :---: | :---: | :---: |
| Total Parameters | 149,610,247 | 150,716,935 | +1,106,688 (+0.7397%) |
| STRING Rotary Parameters | 0 | 1,106,688 | +1,106,688 |
| Train Throughput (samples/s) | 26.4 ± 0.1 | 22.0 ± 0.0 | -4.4 |
| Train Throughput (tokens/s) | 8226 ± 20 | 6854 ± 9 | -1372 |
| Eval Throughput (samples/s) | 97.1 ± 2.0 | 77.2 ± 1.3 | -19.9 |

## Per-Seed Breakdown

| Model | Seed | Best Val F1 | Test Precision | Test Recall | Test Micro-F1 | HEADER F1 | QUESTION F1 | ANSWER F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` | 42 | 64.32 | 61.35 | 63.46 | 62.39 | 40.53 | 66.76 | 59.79 |
| `baseline` | 43 | 64.71 | 58.59 | 63.46 | 60.93 | 44.77 | 65.93 | 57.39 |
| `baseline` | 44 | 66.37 | 65.24 | 63.15 | 64.18 | 42.71 | 68.68 | 61.38 |
| `baseline` | 45 | 65.53 | 60.29 | 63.08 | 61.65 | 34.63 | 65.66 | 60.42 |
| `baseline` | 46 | 65.33 | 61.90 | 62.59 | 62.24 | 41.01 | 67.07 | 59.28 |
| `string_per_head` | 42 | 69.54 | 66.76 | 67.64 | 67.20 | 43.37 | 72.42 | 63.99 |
| `string_per_head` | 43 | 68.09 | 65.39 | 67.26 | 66.31 | 44.38 | 71.94 | 62.59 |
| `string_per_head` | 44 | 69.19 | 67.17 | 68.62 | 67.88 | 46.06 | 72.56 | 65.00 |
| `string_per_head` | 45 | 70.77 | 65.62 | 69.21 | 67.37 | 41.94 | 71.90 | 64.97 |
| `string_per_head` | 46 | 68.91 | 66.78 | 68.48 | 67.62 | 42.35 | 72.84 | 64.53 |
