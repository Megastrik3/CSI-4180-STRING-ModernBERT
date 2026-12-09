# funsd_plus Consolidated Ablation Summary

## Model Performance (mean ± std across seeds)

| Model | Seeds | Extra Params | Val F1 | Test P | Test R | **Test Micro-F1** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` | [42, 43, 44, 45, 46] | +0 | 65.44 ± 0.71 | 61.81 ± 1.01 | 62.88 ± 0.87 | **62.34 ± 0.85** |
| `baseline_2d` | [42, 43, 44, 45, 46] | +156,672 | 65.45 ± 0.93 | 61.53 ± 2.53 | 63.58 ± 0.70 | **62.52 ± 1.38** |
| `rope_3d` | [42, 43, 44, 45, 46] | +2,112 | 68.10 ± 0.79 | 64.97 ± 1.42 | 67.31 ± 0.77 | **66.11 ± 0.71** |
| `string` | [42, 43, 44, 45, 46] | +92,224 | 69.51 ± 1.19 | 66.79 ± 2.01 | 69.15 ± 1.67 | **67.94 ± 1.74** |

## Pairwise Statistical Significance (Test Micro-F1)

| Comparison | Δ (pp) | 95% Paired CI (pp) | Paired t | p (paired) |
| :--- | :---: | :---: | :---: | :---: |
| `baseline_2d` − `baseline` | +0.18 | [-1.30, +1.66] | +0.335 | 0.7544 |
| `string` − `baseline` | +5.60 | [+4.10, +7.10] | +10.375 | 0.0005 |
| `rope_3d` − `baseline_2d` | +3.59 | [+1.89, +5.28] | +5.872 | 0.0042 |
| `string` − `baseline_2d` | +5.43 | [+3.46, +7.39] | +7.668 | 0.0016 |
| `string` − `rope_3d` | +1.84 | [+0.36, +3.31] | +3.459 | 0.0258 |
