# FUNSD+ Layout NER Benchmark: Per-Head 3D RoPE ModernBERT (P=I) vs. Per-Head 3D Cayley-STRING ModernBERT

## Run Summary
- **Dataset**: `funsd_plus`
- **Per-Head 3D RoPE ModernBERT (P=I) seeds (5)**: [42, 43, 44, 45, 46]
- **Per-Head 3D Cayley-STRING ModernBERT seeds (5)**: [42, 43, 44, 45, 46]
- *Metrics reported as percentage (`0–100`) `mean ± std` (sample std, `ddof=1` when `n > 1`).*

## Test Set Performance Comparison

| Metric | Per-Head 3D RoPE ModernBERT (P=I) | Per-Head 3D Cayley-STRING ModernBERT | Δ (string_per_head − rope_3d_per_head) |
| :--- | :---: | :---: | :---: |
| Validation Micro-F1 (best) | 68.99 ± 0.68 | 69.30 ± 0.98 | +0.31 pp |
| Test Precision | 65.58 ± 1.72 | 66.34 ± 0.79 | +0.76 pp |
| Test Recall | 67.80 ± 1.30 | 68.24 ± 0.78 | +0.44 pp |
| **Test Micro-F1** | 66.66 ± 1.14 | 67.28 ± 0.60 | **+0.62 pp** |
| Test `HEADER` F1 | 43.66 ± 2.76 | 43.62 ± 1.66 | -0.05 pp |
| Test `QUESTION` F1 | 71.56 ± 1.38 | 72.33 ± 0.41 | +0.77 pp |
| Test `ANSWER` F1 | 63.66 ± 1.02 | 64.22 ± 1.00 | +0.56 pp |

## Statistical Significance (Test Micro-F1)

- **Paired two-tailed $t$-test** (matched seeds [42, 43, 44, 45, 46], $df=4$): $\Delta = +0.62$ pp, 95% CI $[-0.18,\ +1.42]$ pp, $t = +2.136$, $p = 0.0995$ (significant at $\alpha=0.05$: **No**)
- **Welch's two-sample $t$-test** ($df=6.03$): $t = +1.066$, $p = 0.3273$

## Parameters & Throughput

| Measurement | Per-Head 3D RoPE ModernBERT (P=I) | Per-Head 3D Cayley-STRING ModernBERT | Difference |
| :--- | :---: | :---: | :---: |
| Total Parameters | 149,635,591 | 150,716,935 | +1,081,344 (+0.7227%) |
| STRING Rotary Parameters | 25,344 | 1,106,688 | +1,081,344 |
| Train Throughput (samples/s) | 24.0 ± 0.1 | 22.0 ± 0.0 | -2.0 |
| Train Throughput (tokens/s) | 7483 ± 20 | 6854 ± 9 | -629 |
| Eval Throughput (samples/s) | 90.6 ± 0.4 | 77.2 ± 1.3 | -13.4 |

## Per-Seed Breakdown

| Model | Seed | Best Val F1 | Test Precision | Test Recall | Test Micro-F1 | HEADER F1 | QUESTION F1 | ANSWER F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `rope_3d_per_head` | 42 | 68.84 | 65.85 | 68.16 | 66.99 | 44.37 | 71.49 | 64.36 |
| `rope_3d_per_head` | 43 | 68.42 | 62.65 | 67.08 | 64.79 | 39.49 | 69.82 | 62.01 |
| `rope_3d_per_head` | 44 | 69.18 | 66.47 | 69.31 | 67.86 | 44.07 | 73.69 | 63.71 |
| `rope_3d_per_head` | 45 | 70.08 | 65.80 | 68.48 | 67.11 | 47.17 | 71.28 | 64.63 |
| `rope_3d_per_head` | 46 | 68.43 | 67.14 | 65.97 | 66.55 | 43.21 | 71.54 | 63.58 |
| `string_per_head` | 42 | 69.54 | 66.76 | 67.64 | 67.20 | 43.37 | 72.42 | 63.99 |
| `string_per_head` | 43 | 68.09 | 65.39 | 67.26 | 66.31 | 44.38 | 71.94 | 62.59 |
| `string_per_head` | 44 | 69.19 | 67.17 | 68.62 | 67.88 | 46.06 | 72.56 | 65.00 |
| `string_per_head` | 45 | 70.77 | 65.62 | 69.21 | 67.37 | 41.94 | 71.90 | 64.97 |
| `string_per_head` | 46 | 68.91 | 66.78 | 68.48 | 67.62 | 42.35 | 72.84 | 64.53 |
