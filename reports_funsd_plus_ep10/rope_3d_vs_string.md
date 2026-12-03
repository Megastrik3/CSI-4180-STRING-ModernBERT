# FUNSD+ Layout NER Benchmark: 3D RoPE ModernBERT (P=I) vs. 3D Cayley-STRING ModernBERT

## Run Summary
- **Dataset**: `funsd_plus`
- **3D RoPE ModernBERT (P=I) seeds (5)**: [42, 43, 44, 45, 46]
- **3D Cayley-STRING ModernBERT seeds (5)**: [42, 43, 44, 45, 46]
- *Metrics reported as percentage (`0–100`) `mean ± std` (sample std, `ddof=1` when `n > 1`).*

## Test Set Performance Comparison

| Metric | 3D RoPE ModernBERT (P=I) | 3D Cayley-STRING ModernBERT | Δ (string − rope_3d) |
| :--- | :---: | :---: | :---: |
| Validation Micro-F1 (best) | 69.08 ± 0.92 | 68.96 ± 0.88 | -0.12 pp |
| Test Precision | 65.84 ± 2.59 | 65.89 ± 1.29 | +0.05 pp |
| Test Recall | 67.80 ± 1.62 | 69.22 ± 0.69 | +1.42 pp |
| **Test Micro-F1** | 66.77 ± 1.32 | 67.51 ± 0.74 | **+0.74 pp** |
| Test `HEADER` F1 | 43.10 ± 4.38 | 43.91 ± 3.02 | +0.80 pp |
| Test `QUESTION` F1 | 71.22 ± 1.18 | 73.30 ± 0.53 | +2.09 pp |
| Test `ANSWER` F1 | 64.42 ± 1.36 | 63.73 ± 1.52 | -0.69 pp |

## Statistical Significance (Test Micro-F1)

- **Paired two-tailed $t$-test** (matched seeds [42, 43, 44, 45, 46], $df=4$): $\Delta = +0.74$ pp, 95% CI $[-0.23,\ +1.70]$ pp, $t = +2.128$, $p = 0.1005$ (significant at $\alpha=0.05$: **No**)
- **Welch's two-sample $t$-test** ($df=6.29$): $t = +1.096$, $p = 0.3132$

## Parameters & Throughput

| Measurement | 3D RoPE ModernBERT (P=I) | 3D Cayley-STRING ModernBERT | Difference |
| :--- | :---: | :---: | :---: |
| Total Parameters | 149,612,359 | 149,702,471 | +90,112 (+0.0602%) |
| STRING Rotary Parameters | 2,112 | 92,224 | +90,112 |
| Train Throughput (samples/s) | 25.1 ± 0.1 | 23.4 ± 0.0 | -1.7 |
| Train Throughput (tokens/s) | 7809 ± 23 | 7275 ± 15 | -534 |
| Eval Throughput (samples/s) | 97.1 ± 0.3 | 84.4 ± 0.7 | -12.7 |

## Per-Seed Breakdown

| Model | Seed | Best Val F1 | Test Precision | Test Recall | Test Micro-F1 | HEADER F1 | QUESTION F1 | ANSWER F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `rope_3d` | 42 | 69.35 | 65.95 | 67.61 | 66.77 | 48.28 | 70.27 | 64.78 |
| `rope_3d` | 43 | 67.60 | 61.92 | 67.50 | 64.59 | 36.31 | 69.85 | 62.06 |
| `rope_3d` | 44 | 69.31 | 65.31 | 69.31 | 67.25 | 42.94 | 71.83 | 64.95 |
| `rope_3d` | 45 | 70.12 | 67.03 | 69.24 | 68.12 | 42.95 | 72.78 | 65.57 |
| `rope_3d` | 46 | 69.02 | 68.97 | 65.34 | 67.11 | 45.03 | 71.36 | 64.74 |
| `string` | 42 | 69.02 | 66.26 | 68.83 | 67.52 | 40.24 | 73.14 | 64.33 |
| `string` | 43 | 67.63 | 63.61 | 69.17 | 66.28 | 42.41 | 73.30 | 61.06 |
| `string` | 44 | 68.68 | 66.70 | 68.86 | 67.76 | 45.32 | 72.63 | 64.88 |
| `string` | 45 | 69.55 | 66.64 | 68.83 | 67.72 | 43.35 | 73.34 | 64.38 |
| `string` | 46 | 69.90 | 66.21 | 70.43 | 68.25 | 48.21 | 74.10 | 63.99 |
