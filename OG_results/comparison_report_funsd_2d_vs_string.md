# FUNSD Layout NER Benchmark: Baseline ModernBERT + 2D Spatial vs. 3D Cayley-STRING ModernBERT

## Run Summary
- **Dataset**: `funsd`
- **Baseline ModernBERT + 2D Spatial seeds (3)**: [42, 43, 44]
- **3D Cayley-STRING ModernBERT seeds (3)**: [42, 43, 44]
- *Metrics reported as percentage (`0–100`) `mean ± std` (sample std, `ddof=1` when `n > 1`).*

## Test Set Performance Comparison

| Metric | Baseline ModernBERT + 2D Spatial | 3D Cayley-STRING ModernBERT | Δ (string − baseline_2d) |
| :--- | :---: | :---: | :---: |
| Validation Micro-F1 (best) | 51.73 ± 0.81 | 59.21 ± 0.15 | +7.48 pp |
| Test Precision | 43.89 ± 1.93 | 54.16 ± 1.88 | +10.27 pp |
| Test Recall | 53.74 ± 0.50 | 65.23 ± 1.06 | +11.49 pp |
| **Test Micro-F1** | 48.31 ± 1.36 | 59.18 ± 1.43 | **+10.87 pp** |
| Test `HEADER` F1 | 20.43 ± 1.35 | 28.92 ± 3.24 | +8.49 pp |
| Test `QUESTION` F1 | 57.56 ± 1.46 | 66.57 ± 1.66 | +9.01 pp |
| Test `ANSWER` F1 | 41.36 ± 1.52 | 54.66 ± 1.72 | +13.29 pp |

## Statistical Significance (Test Micro-F1)

- **Paired two-tailed $t$-test** (matched seeds [42, 43, 44], $df=2$): $\Delta = +10.87$ pp, 95% CI $[+10.32,\ +11.42]$ pp, $t = +85.195$, $p = 0.0001$ (significant at $\alpha=0.05$: **Yes**)
- **Welch's two-sample $t$-test** ($df=3.99$): $t = +9.524$, $p = 0.0007$

## Parameters & Throughput

| Measurement | Baseline ModernBERT + 2D Spatial | 3D Cayley-STRING ModernBERT | Difference |
| :--- | :---: | :---: | :---: |
| Total Parameters | 149,766,919 | 149,702,471 | -64,448 (-0.0430%) |
| STRING Rotary Parameters | 0 | 92,224 | +92,224 |
| Train Throughput (samples/s) | 30.2 ± 0.0 | 26.3 ± 0.2 | -3.9 |
| Train Throughput (tokens/s) | 8549 ± 14 | 7448 ± 68 | -1101 |
| Eval Throughput (samples/s) | 103.7 ± 0.9 | 85.4 ± 2.5 | -18.4 |

## Per-Seed Breakdown

| Model | Seed | Best Val F1 | Test Precision | Test Recall | Test Micro-F1 | HEADER F1 | QUESTION F1 | ANSWER F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_2d` | 42 | 50.95 | 42.61 | 53.35 | 47.38 | 19.08 | 56.19 | 41.16 |
| `baseline_2d` | 43 | 51.69 | 42.95 | 53.55 | 47.67 | 20.42 | 57.40 | 39.96 |
| `baseline_2d` | 44 | 52.55 | 46.11 | 54.30 | 49.87 | 21.79 | 59.09 | 42.98 |
| `string` | 42 | 59.09 | 53.64 | 64.11 | 58.41 | 32.53 | 66.14 | 52.95 |
| `string` | 43 | 59.38 | 52.60 | 65.37 | 58.29 | 27.97 | 65.18 | 54.62 |
| `string` | 44 | 59.16 | 56.25 | 66.22 | 60.83 | 26.25 | 68.41 | 56.40 |
