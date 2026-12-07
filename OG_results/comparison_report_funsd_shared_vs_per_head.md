# FUNSD Layout NER Benchmark: 3D Cayley-STRING ModernBERT vs. Per-Head 3D Cayley-STRING ModernBERT

## Run Summary
- **Dataset**: `funsd`
- **3D Cayley-STRING ModernBERT seeds (3)**: [42, 43, 44]
- **Per-Head 3D Cayley-STRING ModernBERT seeds (3)**: [42, 43, 44]
- *Metrics reported as percentage (`0–100`) `mean ± std` (sample std, `ddof=1` when `n > 1`).*

## Test Set Performance Comparison

| Metric | 3D Cayley-STRING ModernBERT | Per-Head 3D Cayley-STRING ModernBERT | Δ (string_per_head − string) |
| :--- | :---: | :---: | :---: |
| Validation Micro-F1 (best) | 59.21 ± 0.15 | 61.12 ± 0.92 | +1.91 pp |
| Test Precision | 54.16 ± 1.88 | 56.85 ± 2.90 | +2.69 pp |
| Test Recall | 65.23 ± 1.06 | 66.67 ± 2.39 | +1.43 pp |
| **Test Micro-F1** | 59.18 ± 1.43 | 61.36 ± 2.65 | **+2.19 pp** |
| Test `HEADER` F1 | 28.92 ± 3.24 | 30.05 ± 4.54 | +1.14 pp |
| Test `QUESTION` F1 | 66.57 ± 1.66 | 68.51 ± 2.60 | +1.94 pp |
| Test `ANSWER` F1 | 54.66 ± 1.72 | 57.14 ± 2.48 | +2.49 pp |

## Parameters & Throughput

| Measurement | 3D Cayley-STRING ModernBERT | Per-Head 3D Cayley-STRING ModernBERT | Difference |
| :--- | :---: | :---: | :---: |
| Total Parameters | 149,702,471 | 150,716,935 | +1,014,464 (+0.6777%) |
| STRING Rotary Parameters | 92,224 | 1,106,688 | +1,014,464 |
| Train Throughput (samples/s) | 26.3 ± 0.2 | 25.1 ± 0.1 | -1.2 |
| Train Throughput (tokens/s) | 7448 ± 68 | 7103 ± 30 | -345 |
| Eval Throughput (samples/s) | 85.4 ± 2.5 | 79.9 ± 0.9 | -5.5 |

## Per-Seed Breakdown

| Model | Seed | Best Val F1 | Test Precision | Test Recall | Test Micro-F1 | HEADER F1 | QUESTION F1 | ANSWER F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `string` | 42 | 59.09 | 53.64 | 64.11 | 58.41 | 32.53 | 66.14 | 52.95 |
| `string` | 43 | 59.38 | 52.60 | 65.37 | 58.29 | 27.97 | 65.18 | 54.62 |
| `string` | 44 | 59.16 | 56.25 | 66.22 | 60.83 | 26.25 | 68.41 | 56.40 |
| `string_per_head` | 42 | 61.87 | 55.89 | 66.92 | 60.91 | 29.80 | 68.49 | 55.93 |
| `string_per_head` | 43 | 60.10 | 54.55 | 64.16 | 58.97 | 25.64 | 65.92 | 55.50 |
| `string_per_head` | 44 | 61.41 | 60.10 | 68.92 | 64.21 | 34.72 | 71.13 | 59.99 |
