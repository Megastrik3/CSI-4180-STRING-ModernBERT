# FUNSD Layout NER Benchmark: Baseline ModernBERT + 2D Spatial vs. Per-Head 3D Cayley-STRING ModernBERT

## Run Summary
- **Dataset**: `funsd`
- **Baseline ModernBERT + 2D Spatial seeds (3)**: [42, 43, 44]
- **Per-Head 3D Cayley-STRING ModernBERT seeds (3)**: [42, 43, 44]
- *Metrics reported as percentage (`0–100`) `mean ± std` (sample std, `ddof=1` when `n > 1`).*

## Test Set Performance Comparison

| Metric | Baseline ModernBERT + 2D Spatial | Per-Head 3D Cayley-STRING ModernBERT | Δ (string_per_head − baseline_2d) |
| :--- | :---: | :---: | :---: |
| Validation Micro-F1 (best) | 51.73 ± 0.81 | 61.12 ± 0.92 | +9.39 pp |
| Test Precision | 43.89 ± 1.93 | 56.85 ± 2.90 | +12.96 pp |
| Test Recall | 53.74 ± 0.50 | 66.67 ± 2.39 | +12.93 pp |
| **Test Micro-F1** | 48.31 ± 1.36 | 61.36 ± 2.65 | **+13.06 pp** |
| Test `HEADER` F1 | 20.43 ± 1.35 | 30.05 ± 4.54 | +9.62 pp |
| Test `QUESTION` F1 | 57.56 ± 1.46 | 68.51 ± 2.60 | +10.95 pp |
| Test `ANSWER` F1 | 41.36 ± 1.52 | 57.14 ± 2.48 | +15.78 pp |

## Statistical Significance (Test Micro-F1)

- **Paired two-tailed $t$-test** (matched seeds [42, 43, 44], $df=2$): $\Delta = +13.06$ pp, 95% CI $[+9.14,\ +16.97]$ pp, $t = +14.358$, $p = 0.0048$ (significant at $\alpha=0.05$: **Yes**)
- **Welch's two-sample $t$-test** ($df=2.99$): $t = +7.588$, $p = 0.0048$

## Parameters & Throughput

| Measurement | Baseline ModernBERT + 2D Spatial | Per-Head 3D Cayley-STRING ModernBERT | Difference |
| :--- | :---: | :---: | :---: |
| Total Parameters | 149,766,919 | 150,716,935 | +950,016 (+0.6343%) |
| STRING Rotary Parameters | 0 | 1,106,688 | +1,106,688 |
| Train Throughput (samples/s) | 30.2 ± 0.0 | 25.1 ± 0.1 | -5.1 |
| Train Throughput (tokens/s) | 8549 ± 14 | 7103 ± 30 | -1446 |
| Eval Throughput (samples/s) | 103.7 ± 0.9 | 79.9 ± 0.9 | -23.9 |

## Per-Seed Breakdown

| Model | Seed | Best Val F1 | Test Precision | Test Recall | Test Micro-F1 | HEADER F1 | QUESTION F1 | ANSWER F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_2d` | 42 | 50.95 | 42.61 | 53.35 | 47.38 | 19.08 | 56.19 | 41.16 |
| `baseline_2d` | 43 | 51.69 | 42.95 | 53.55 | 47.67 | 20.42 | 57.40 | 39.96 |
| `baseline_2d` | 44 | 52.55 | 46.11 | 54.30 | 49.87 | 21.79 | 59.09 | 42.98 |
| `string_per_head` | 42 | 61.87 | 55.89 | 66.92 | 60.91 | 29.80 | 68.49 | 55.93 |
| `string_per_head` | 43 | 60.10 | 54.55 | 64.16 | 58.97 | 25.64 | 65.92 | 55.50 |
| `string_per_head` | 44 | 61.41 | 60.10 | 68.92 | 64.21 | 34.72 | 71.13 | 59.99 |
