# FUNSD Layout NER Benchmark: Baseline ModernBERT vs. 3D 2D-Layout Cayley-STRING ModernBERT

## Run Summary
- **Dataset**: `funsd`
- **Baseline ModernBERT seeds (3)**: [42, 43, 44]
- **3D Cayley-STRING ModernBERT seeds (3)**: [42, 43, 44]
- *Metrics reported as percentage (`0–100`) `mean ± std` (sample std, `ddof=1` when `n > 1`).*

## Test Set Performance Comparison

| Metric | Baseline ModernBERT | 3D Cayley-STRING ModernBERT | Δ (STRING − Baseline) |
| :--- | :---: | :---: | :---: |
| Validation Micro-F1 (best) | 51.37 ± 0.85 | 59.21 ± 0.15 | +7.85 pp |
| Test Precision | 45.56 ± 2.82 | 54.16 ± 1.88 | +8.61 pp |
| Test Recall | 55.97 ± 1.89 | 65.23 ± 1.06 | +9.26 pp |
| **Test Micro-F1** | 50.22 ± 2.45 | 59.18 ± 1.43 | **+8.96 pp** |
| Test `HEADER` F1 | 21.69 ± 2.91 | 28.92 ± 3.24 | +7.23 pp |
| Test `QUESTION` F1 | 59.13 ± 1.58 | 66.57 ± 1.66 | +7.44 pp |
| Test `ANSWER` F1 | 43.54 ± 3.75 | 54.66 ± 1.72 | +11.12 pp |

## Parameters & Throughput

| Measurement | Baseline ModernBERT | 3D Cayley-STRING ModernBERT | Difference |
| :--- | :---: | :---: | :---: |
| Total Parameters | 149,610,247 | 149,702,471 | +92,224 (+0.0616%) |
| STRING Rotary Parameters | 0 | 92,224 | +92,224 |
| Train Throughput (samples/s) | 30.2 ± 0.1 | 26.3 ± 0.2 | -3.9 |
| Train Throughput (tokens/s) | 8539 ± 37 | 7448 ± 68 | -1091 |
| Eval Throughput (samples/s) | 104.0 ± 0.2 | 85.4 ± 2.5 | -18.6 |

## Per-Seed Breakdown

| Model | Seed | Best Val F1 | Test Precision | Test Recall | Test Micro-F1 | HEADER F1 | QUESTION F1 | ANSWER F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` | 42 | 50.55 | 46.26 | 55.76 | 50.57 | 19.08 | 59.62 | 43.79 |
| `baseline` | 43 | 51.29 | 42.45 | 54.20 | 47.61 | 21.16 | 57.36 | 39.66 |
| `baseline` | 44 | 52.25 | 47.95 | 57.96 | 52.48 | 24.82 | 60.41 | 47.16 |
| `string` | 42 | 59.09 | 53.64 | 64.11 | 58.41 | 32.53 | 66.14 | 52.95 |
| `string` | 43 | 59.38 | 52.60 | 65.37 | 58.29 | 27.97 | 65.18 | 54.62 |
| `string` | 44 | 59.16 | 56.25 | 66.22 | 60.83 | 26.25 | 68.41 | 56.40 |
