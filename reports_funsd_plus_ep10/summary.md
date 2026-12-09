# funsd_plus Consolidated Ablation Summary

## Model Performance (mean ± std across seeds)

| Model | Seeds | Extra Params | Val F1 | Test P | Test R | **Test Micro-F1** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` | [42, 43, 44, 45, 46] | +0 | 65.25 ± 0.79 | 61.47 ± 2.46 | 63.15 ± 0.36 | **62.28 ± 1.21** |
| `baseline_2d` | [42, 43, 44, 45, 46] | +156,672 | 65.58 ± 0.66 | 61.40 ± 1.41 | 63.05 ± 1.55 | **62.20 ± 1.01** |
| `rope_3d` | [42, 43, 44, 45, 46] | +2,112 | 69.08 ± 0.92 | 65.84 ± 2.59 | 67.80 ± 1.62 | **66.77 ± 1.32** |
| `string` | [42, 43, 44, 45, 46] | +92,224 | 68.96 ± 0.88 | 65.89 ± 1.29 | 69.22 ± 0.69 | **67.51 ± 0.74** |

## Pairwise Statistical Significance (Test Micro-F1)

| Comparison | Δ (pp) | 95% Paired CI (pp) | Paired t | p (paired) |
| :--- | :---: | :---: | :---: | :---: |
| `baseline_2d` − `baseline` | -0.08 | [-1.78, +1.62] | -0.124 | 0.9074 |
| `string` − `baseline` | +5.23 | [+3.98, +6.48] | +11.648 | 0.0003 |
| `rope_3d` − `baseline_2d` | +4.57 | [+3.13, +6.00] | +8.839 | 0.0009 |
| `string` − `baseline_2d` | +5.31 | [+3.84, +6.77] | +10.047 | 0.0006 |
| `string` − `rope_3d` | +0.74 | [-0.23, +1.70] | +2.128 | 0.1005 |
