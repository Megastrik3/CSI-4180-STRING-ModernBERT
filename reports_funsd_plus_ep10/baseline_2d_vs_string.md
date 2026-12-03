# FUNSD+ Layout NER Benchmark: Baseline ModernBERT + 2D Spatial vs. 3D Cayley-STRING ModernBERT

## Run Summary
- **Dataset**: `funsd_plus`
- **Baseline ModernBERT + 2D Spatial seeds (5)**: [42, 43, 44, 45, 46]
- **3D Cayley-STRING ModernBERT seeds (5)**: [42, 43, 44, 45, 46]
- *Metrics reported as percentage (`0–100`) `mean ± std` (sample std, `ddof=1` when `n > 1`).*

## Test Set Performance Comparison

| Metric | Baseline ModernBERT + 2D Spatial | 3D Cayley-STRING ModernBERT | Δ (string − baseline_2d) |
| :--- | :---: | :---: | :---: |
| Validation Micro-F1 (best) | 65.58 ± 0.66 | 68.96 ± 0.88 | +3.38 pp |
| Test Precision | 61.40 ± 1.41 | 65.89 ± 1.29 | +4.48 pp |
| Test Recall | 63.05 ± 1.55 | 69.22 ± 0.69 | +6.17 pp |
| **Test Micro-F1** | 62.20 ± 1.01 | 67.51 ± 0.74 | **+5.31 pp** |
| Test `HEADER` F1 | 40.64 ± 1.47 | 43.91 ± 3.02 | +3.26 pp |
| Test `QUESTION` F1 | 67.49 ± 0.88 | 73.30 ± 0.53 | +5.81 pp |
| Test `ANSWER` F1 | 58.79 ± 2.19 | 63.73 ± 1.52 | +4.93 pp |

## Statistical Significance (Test Micro-F1)

- **Paired two-tailed $t$-test** (matched seeds [42, 43, 44, 45, 46], $df=4$): $\Delta = +5.31$ pp, 95% CI $[+3.84,\ +6.77]$ pp, $t = +10.047$, $p = 0.0006$ (significant at $\alpha=0.05$: **Yes**)
- **Welch's two-sample $t$-test** ($df=7.32$): $t = +9.471$, $p = 0.0000$

## Parameters & Throughput

| Measurement | Baseline ModernBERT + 2D Spatial | 3D Cayley-STRING ModernBERT | Difference |
| :--- | :---: | :---: | :---: |
| Total Parameters | 149,766,919 | 149,702,471 | -64,448 (-0.0430%) |
| STRING Rotary Parameters | 0 | 92,224 | +92,224 |
| Train Throughput (samples/s) | 26.2 ± 0.1 | 23.4 ± 0.0 | -2.8 |
| Train Throughput (tokens/s) | 8152 ± 20 | 7275 ± 15 | -877 |
| Eval Throughput (samples/s) | 97.5 ± 0.8 | 84.4 ± 0.7 | -13.1 |

## Per-Seed Breakdown

| Model | Seed | Best Val F1 | Test Precision | Test Recall | Test Micro-F1 | HEADER F1 | QUESTION F1 | ANSWER F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_2d` | 42 | 65.62 | 62.73 | 63.32 | 63.03 | 42.44 | 67.80 | 60.00 |
| `baseline_2d` | 43 | 65.02 | 59.33 | 63.57 | 61.38 | 41.82 | 68.12 | 56.18 |
| `baseline_2d` | 44 | 65.61 | 62.68 | 62.35 | 62.51 | 39.16 | 66.44 | 60.84 |
| `baseline_2d` | 45 | 66.63 | 61.38 | 65.10 | 63.18 | 39.31 | 68.42 | 60.27 |
| `baseline_2d` | 46 | 65.01 | 60.90 | 60.92 | 60.91 | 40.50 | 66.67 | 56.68 |
| `string` | 42 | 69.02 | 66.26 | 68.83 | 67.52 | 40.24 | 73.14 | 64.33 |
| `string` | 43 | 67.63 | 63.61 | 69.17 | 66.28 | 42.41 | 73.30 | 61.06 |
| `string` | 44 | 68.68 | 66.70 | 68.86 | 67.76 | 45.32 | 72.63 | 64.88 |
| `string` | 45 | 69.55 | 66.64 | 68.83 | 67.72 | 43.35 | 73.34 | 64.38 |
| `string` | 46 | 69.90 | 66.21 | 70.43 | 68.25 | 48.21 | 74.10 | 63.99 |
