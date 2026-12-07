# FUNSD Layout NER Benchmark: 3D RoPE ModernBERT (P=I) vs. 3D Cayley-STRING ModernBERT

## Run Summary
- **Dataset**: `funsd`
- **3D RoPE ModernBERT (P=I) seeds (3)**: [42, 43, 44]
- **3D Cayley-STRING ModernBERT seeds (3)**: [42, 43, 44]
- *Metrics reported as percentage (`0–100`) `mean ± std` (sample std, `ddof=1` when `n > 1`).*

## Test Set Performance Comparison

| Metric | 3D RoPE ModernBERT (P=I) | 3D Cayley-STRING ModernBERT | Δ (string − rope_3d) |
| :--- | :---: | :---: | :---: |
| Validation Micro-F1 (best) | 57.27 ± 2.14 | 59.21 ± 0.15 | +1.94 pp |
| Test Precision | 52.01 ± 2.40 | 54.16 ± 1.88 | +2.16 pp |
| Test Recall | 62.20 ± 1.82 | 65.23 ± 1.06 | +3.04 pp |
| **Test Micro-F1** | 56.64 ± 2.17 | 59.18 ± 1.43 | **+2.53 pp** |
| Test `HEADER` F1 | 25.79 ± 5.78 | 28.92 ± 3.24 | +3.12 pp |
| Test `QUESTION` F1 | 65.34 ± 1.85 | 66.57 ± 1.66 | +1.23 pp |
| Test `ANSWER` F1 | 50.45 ± 2.80 | 54.66 ± 1.72 | +4.20 pp |

## Statistical Significance (Test Micro-F1)

- **Paired two-tailed $t$-test** (matched seeds [42, 43, 44], $df=2$): $\Delta = +2.53$ pp, 95% CI $[+0.39,\ +4.67]$ pp, $t = +5.091$, $p = 0.0365$ (significant at $\alpha=0.05$: **Yes**)
- **Welch's two-sample $t$-test** ($df=3.46$): $t = +1.686$, $p = 0.1782$

## Parameters & Throughput

| Measurement | 3D RoPE ModernBERT (P=I) | 3D Cayley-STRING ModernBERT | Difference |
| :--- | :---: | :---: | :---: |
| Total Parameters | 149,612,359 | 149,702,471 | +90,112 (+0.0602%) |
| STRING Rotary Parameters | 2,112 | 92,224 | +90,112 |
| Train Throughput (samples/s) | 24.6 ± 7.1 | 26.3 ± 0.2 | +1.7 |
| Train Throughput (tokens/s) | 6954 ± 2011 | 7448 ± 68 | +494 |
| Eval Throughput (samples/s) | 102.9 ± 0.5 | 85.4 ± 2.5 | -17.5 |

## Per-Seed Breakdown

| Model | Seed | Best Val F1 | Test Precision | Test Recall | Test Micro-F1 | HEADER F1 | QUESTION F1 | ANSWER F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `rope_3d` | 42 | 56.45 | 50.12 | 60.86 | 54.97 | 25.69 | 64.52 | 47.28 |
| `rope_3d` | 43 | 55.67 | 51.19 | 61.46 | 55.86 | 20.07 | 64.04 | 51.48 |
| `rope_3d` | 44 | 59.70 | 54.71 | 64.26 | 59.10 | 31.62 | 67.46 | 52.59 |
| `string` | 42 | 59.09 | 53.64 | 64.11 | 58.41 | 32.53 | 66.14 | 52.95 |
| `string` | 43 | 59.38 | 52.60 | 65.37 | 58.29 | 27.97 | 65.18 | 54.62 |
| `string` | 44 | 59.16 | 56.25 | 66.22 | 60.83 | 26.25 | 68.41 | 56.40 |
