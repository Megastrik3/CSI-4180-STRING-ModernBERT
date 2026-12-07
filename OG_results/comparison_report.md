# CoNLL-2003 NER Benchmark: Baseline ModernBERT vs. 3D Syntactic Cayley-STRING ModernBERT

## Run Summary
- **Baseline ModernBERT seeds (3)**: [42, 43, 44]
- **3D Cayley-STRING ModernBERT seeds (3)**: [42, 43, 44]
- *Metrics reported as percentage (`0–100`) `mean ± std` (sample std, `ddof=1` when `n > 1`).*

## Test Set Performance Comparison

| Metric | Baseline ModernBERT | 3D Cayley-STRING ModernBERT | Δ (STRING − Baseline) |
| :--- | :---: | :---: | :---: |
| Validation Micro-F1 (best) | 94.38 ± 0.14 | 94.51 ± 0.31 | +0.13 pp |
| Test Precision | 88.31 ± 0.35 | 87.95 ± 0.30 | -0.36 pp |
| Test Recall | 90.45 ± 0.36 | 90.00 ± 0.28 | -0.45 pp |
| **Test Micro-F1** | 89.37 ± 0.35 | 88.96 ± 0.27 | **-0.40 pp** |
| Test `PER` F1 | 95.67 ± 0.07 | 95.23 ± 0.32 | -0.44 pp |
| Test `ORG` F1 | 86.20 ± 0.46 | 85.59 ± 0.51 | -0.61 pp |
| Test `LOC` F1 | 91.48 ± 0.33 | 91.17 ± 0.32 | -0.31 pp |
| Test `MISC` F1 | 78.09 ± 1.06 | 77.91 ± 0.76 | -0.17 pp |

## Parameters & Throughput

| Measurement | Baseline ModernBERT | 3D Cayley-STRING ModernBERT | Difference |
| :--- | :---: | :---: | :---: |
| Total Parameters | 149,611,785 | 149,704,009 | +92,224 (+0.0616%) |
| STRING Rotary Parameters | 0 | 92,224 | +92,224 |
| Train Throughput (samples/s) | 227.2 ± 0.6 | 200.2 ± 0.6 | -27.1 |
| Train Throughput (tokens/s) | 5327 ± 14 | 4692 ± 14 | -635 |
| Eval Throughput (samples/s) | 951.6 ± 12.8 | 792.4 ± 0.3 | -159.2 |

## Per-Seed Breakdown

| Model | Seed | Best Val F1 | Test Precision | Test Recall | Test Micro-F1 | PER F1 | ORG F1 | LOC F1 | MISC F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` | 42 | 94.43 | 88.26 | 90.53 | 89.38 | 95.72 | 86.05 | 91.34 | 78.78 |
| `baseline` | 43 | 94.22 | 87.99 | 90.05 | 89.01 | 95.58 | 85.83 | 91.24 | 76.87 |
| `baseline` | 44 | 94.50 | 88.68 | 90.76 | 89.71 | 95.69 | 86.71 | 91.86 | 78.61 |
| `string` | 42 | 94.80 | 88.22 | 90.32 | 89.26 | 95.57 | 86.10 | 90.95 | 78.70 |
| `string` | 43 | 94.55 | 88.01 | 89.80 | 88.90 | 94.92 | 85.58 | 91.54 | 77.18 |
| `string` | 44 | 94.19 | 87.62 | 89.87 | 88.73 | 95.20 | 85.08 | 91.03 | 77.86 |
