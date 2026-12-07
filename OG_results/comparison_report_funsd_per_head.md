# FUNSD Layout NER Benchmark: Baseline ModernBERT vs. Per-Head 3D Cayley-STRING ModernBERT

## Run Summary
- **Dataset**: `funsd`
- **Baseline ModernBERT seeds (3)**: [42, 43, 44]
- **Per-Head 3D Cayley-STRING ModernBERT seeds (3)**: [42, 43, 44]
- *Metrics reported as percentage (`0–100`) `mean ± std` (sample std, `ddof=1` when `n > 1`).*

## Test Set Performance Comparison

| Metric | Baseline ModernBERT | Per-Head 3D Cayley-STRING ModernBERT | Δ (string_per_head − baseline) |
| :--- | :---: | :---: | :---: |
| Validation Micro-F1 (best) | 51.37 ± 0.85 | 61.12 ± 0.92 | +9.76 pp |
| Test Precision | 45.56 ± 2.82 | 56.85 ± 2.90 | +11.30 pp |
| Test Recall | 55.97 ± 1.89 | 66.67 ± 2.39 | +10.69 pp |
| **Test Micro-F1** | 50.22 ± 2.45 | 61.36 ± 2.65 | **+11.14 pp** |
| Test `HEADER` F1 | 21.69 ± 2.91 | 30.05 ± 4.54 | +8.37 pp |
| Test `QUESTION` F1 | 59.13 ± 1.58 | 68.51 ± 2.60 | +9.38 pp |
| Test `ANSWER` F1 | 43.54 ± 3.75 | 57.14 ± 2.48 | +13.60 pp |

## Parameters & Throughput

| Measurement | Baseline ModernBERT | Per-Head 3D Cayley-STRING ModernBERT | Difference |
| :--- | :---: | :---: | :---: |
| Total Parameters | 149,610,247 | 150,716,935 | +1,106,688 (+0.7397%) |
| STRING Rotary Parameters | 0 | 1,106,688 | +1,106,688 |
| Train Throughput (samples/s) | 30.2 ± 0.1 | 25.1 ± 0.1 | -5.1 |
| Train Throughput (tokens/s) | 8539 ± 37 | 7103 ± 30 | -1437 |
| Eval Throughput (samples/s) | 104.0 ± 0.2 | 79.9 ± 0.9 | -24.1 |

## Per-Seed Breakdown

| Model | Seed | Best Val F1 | Test Precision | Test Recall | Test Micro-F1 | HEADER F1 | QUESTION F1 | ANSWER F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` | 42 | 50.55 | 46.26 | 55.76 | 50.57 | 19.08 | 59.62 | 43.79 |
| `baseline` | 43 | 51.29 | 42.45 | 54.20 | 47.61 | 21.16 | 57.36 | 39.66 |
| `baseline` | 44 | 52.25 | 47.95 | 57.96 | 52.48 | 24.82 | 60.41 | 47.16 |
| `string_per_head` | 42 | 61.87 | 55.89 | 66.92 | 60.91 | 29.80 | 68.49 | 55.93 |
| `string_per_head` | 43 | 60.10 | 54.55 | 64.16 | 58.97 | 25.64 | 65.92 | 55.50 |
| `string_per_head` | 44 | 61.41 | 60.10 | 68.92 | 64.21 | 34.72 | 71.13 | 59.99 |
