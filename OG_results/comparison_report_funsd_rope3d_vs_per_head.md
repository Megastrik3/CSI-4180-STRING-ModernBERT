# FUNSD Layout NER Benchmark: Per-Head 3D RoPE ModernBERT (P=I) vs. Per-Head 3D Cayley-STRING ModernBERT

## Run Summary
- **Dataset**: `funsd`
- **Per-Head 3D RoPE ModernBERT (P=I) seeds (3)**: [42, 43, 44]
- **Per-Head 3D Cayley-STRING ModernBERT seeds (3)**: [42, 43, 44]
- *Metrics reported as percentage (`0–100`) `mean ± std` (sample std, `ddof=1` when `n > 1`).*

## Test Set Performance Comparison

| Metric | Per-Head 3D RoPE ModernBERT (P=I) | Per-Head 3D Cayley-STRING ModernBERT | Δ (string_per_head − rope_3d_per_head) |
| :--- | :---: | :---: | :---: |
| Validation Micro-F1 (best) | 59.37 ± 2.39 | 61.12 ± 0.92 | +1.75 pp |
| Test Precision | 54.01 ± 2.15 | 56.85 ± 2.90 | +2.84 pp |
| Test Recall | 64.45 ± 1.19 | 66.67 ± 2.39 | +2.22 pp |
| **Test Micro-F1** | 58.76 ± 1.73 | 61.36 ± 2.65 | **+2.60 pp** |
| Test `HEADER` F1 | 25.57 ± 4.48 | 30.05 ± 4.54 | +4.49 pp |
| Test `QUESTION` F1 | 66.47 ± 1.57 | 68.51 ± 2.60 | +2.04 pp |
| Test `ANSWER` F1 | 54.26 ± 1.68 | 57.14 ± 2.48 | +2.88 pp |

## Statistical Significance (Test Micro-F1)

- **Paired two-tailed $t$-test** (matched seeds [42, 43, 44], $df=2$): $\Delta = +2.60$ pp, 95% CI $[-1.27,\ +6.48]$ pp, $t = +2.889$, $p = 0.1019$ (significant at $\alpha=0.05$: **No**)
- **Welch's two-sample $t$-test** ($df=3.44$): $t = +1.424$, $p = 0.2384$

## Parameters & Throughput

| Measurement | Per-Head 3D RoPE ModernBERT (P=I) | Per-Head 3D Cayley-STRING ModernBERT | Difference |
| :--- | :---: | :---: | :---: |
| Total Parameters | 149,635,591 | 150,716,935 | +1,081,344 (+0.7227%) |
| STRING Rotary Parameters | 25,344 | 1,106,688 | +1,081,344 |
| Train Throughput (samples/s) | 27.6 ± 0.0 | 25.1 ± 0.1 | -2.5 |
| Train Throughput (tokens/s) | 7820 ± 11 | 7103 ± 30 | -717 |
| Eval Throughput (samples/s) | 96.1 ± 0.6 | 79.9 ± 0.9 | -16.2 |

## Per-Seed Breakdown

| Model | Seed | Best Val F1 | Test Precision | Test Recall | Test Micro-F1 | HEADER F1 | QUESTION F1 | ANSWER F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `rope_3d_per_head` | 42 | 59.32 | 52.10 | 63.91 | 57.41 | 22.22 | 65.76 | 52.51 |
| `rope_3d_per_head` | 43 | 57.01 | 53.58 | 63.61 | 58.17 | 23.83 | 65.37 | 54.42 |
| `rope_3d_per_head` | 44 | 61.79 | 56.34 | 65.82 | 60.71 | 30.66 | 68.27 | 55.86 |
| `string_per_head` | 42 | 61.87 | 55.89 | 66.92 | 60.91 | 29.80 | 68.49 | 55.93 |
| `string_per_head` | 43 | 60.10 | 54.55 | 64.16 | 58.97 | 25.64 | 65.92 | 55.50 |
| `string_per_head` | 44 | 61.41 | 60.10 | 68.92 | 64.21 | 34.72 | 71.13 | 59.99 |
