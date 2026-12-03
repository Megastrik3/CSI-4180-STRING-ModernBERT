# FUNSD+ Layout NER Benchmark: Baseline ModernBERT vs. 3D 2D-Layout Cayley-STRING ModernBERT

## Run Summary
- **Dataset**: `funsd_plus`
- **Baseline ModernBERT seeds (5)**: [42, 43, 44, 45, 46]
- **3D Cayley-STRING ModernBERT seeds (5)**: [42, 43, 44, 45, 46]
- *Metrics reported as percentage (`0–100`) `mean ± std` (sample std, `ddof=1` when `n > 1`).*

## Test Set Performance Comparison

| Metric | Baseline ModernBERT | 3D Cayley-STRING ModernBERT | Δ (STRING − Baseline) |
| :--- | :---: | :---: | :---: |
| Validation Micro-F1 (best) | 65.25 ± 0.79 | 68.96 ± 0.88 | +3.71 pp |
| Test Precision | 61.47 ± 2.46 | 65.89 ± 1.29 | +4.41 pp |
| Test Recall | 63.15 ± 0.36 | 69.22 ± 0.69 | +6.07 pp |
| **Test Micro-F1** | 62.28 ± 1.21 | 67.51 ± 0.74 | **+5.23 pp** |
| Test `HEADER` F1 | 40.73 ± 3.79 | 43.91 ± 3.02 | +3.18 pp |
| Test `QUESTION` F1 | 66.82 ± 1.19 | 73.30 ± 0.53 | +6.48 pp |
| Test `ANSWER` F1 | 59.65 ± 1.49 | 63.73 ± 1.52 | +4.08 pp |

## Statistical Significance (Test Micro-F1)

- **Paired two-tailed $t$-test** (matched seeds [42, 43, 44, 45, 46], $df=4$): $\Delta = +5.23$ pp, 95% CI $[+3.98,\ +6.48]$ pp, $t = +11.648$, $p = 0.0003$ (significant at $\alpha=0.05$: **Yes**)
- **Welch's two-sample $t$-test** ($df=6.62$): $t = +8.259$, $p = 0.0001$

## Parameters & Throughput

| Measurement | Baseline ModernBERT | 3D Cayley-STRING ModernBERT | Difference |
| :--- | :---: | :---: | :---: |
| Total Parameters | 149,610,247 | 149,702,471 | +92,224 (+0.0616%) |
| STRING Rotary Parameters | 0 | 92,224 | +92,224 |
| Train Throughput (samples/s) | 26.4 ± 0.1 | 23.4 ± 0.0 | -3.1 |
| Train Throughput (tokens/s) | 8226 ± 20 | 7275 ± 15 | -951 |
| Eval Throughput (samples/s) | 97.1 ± 2.0 | 84.4 ± 0.7 | -12.7 |

## Per-Seed Breakdown

| Model | Seed | Best Val F1 | Test Precision | Test Recall | Test Micro-F1 | HEADER F1 | QUESTION F1 | ANSWER F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` | 42 | 64.32 | 61.35 | 63.46 | 62.39 | 40.53 | 66.76 | 59.79 |
| `baseline` | 43 | 64.71 | 58.59 | 63.46 | 60.93 | 44.77 | 65.93 | 57.39 |
| `baseline` | 44 | 66.37 | 65.24 | 63.15 | 64.18 | 42.71 | 68.68 | 61.38 |
| `baseline` | 45 | 65.53 | 60.29 | 63.08 | 61.65 | 34.63 | 65.66 | 60.42 |
| `baseline` | 46 | 65.33 | 61.90 | 62.59 | 62.24 | 41.01 | 67.07 | 59.28 |
| `string` | 42 | 69.02 | 66.26 | 68.83 | 67.52 | 40.24 | 73.14 | 64.33 |
| `string` | 43 | 67.63 | 63.61 | 69.17 | 66.28 | 42.41 | 73.30 | 61.06 |
| `string` | 44 | 68.68 | 66.70 | 68.86 | 67.76 | 45.32 | 72.63 | 64.88 |
| `string` | 45 | 69.55 | 66.64 | 68.83 | 67.72 | 43.35 | 73.34 | 64.38 |
| `string` | 46 | 69.90 | 66.21 | 70.43 | 68.25 | 48.21 | 74.10 | 63.99 |
