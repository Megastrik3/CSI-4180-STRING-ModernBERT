# Codebase Audit: `compare.py`

**File:** `compare.py` (482 lines)  
**Role in Pipeline:** Aggregates multi-seed `metrics.json` runs for any two model variants, computes descriptive statistics (`mean ± std`), performs paired and Welch two-sample $t$-tests on Test Micro-F1, checks run consistency, and generates formatted Markdown comparison reports.

---

## 1. Run Discovery, Aggregation, & Consistency Checks (Lines 1–157, 228–247)

- **`load_runs(runs_dir, model_types)`:** Recursively scans `runs_dir.rglob("metrics.json")`, groups by `model_type`, and sorts runs by ascending `seed`.
- **`infer_entity_types()` / `infer_dataset_name()`:** Dynamically adapts report titles and entity columns to `conll2003`, `funsd`, or `funsd_plus`.
- **`mean_std(values)`:** Computes sample mean and sample standard deviation (`ddof=1`), matching the $s = \sqrt{s^2}$ used in Student's $t$-tests. *(Note: `ddof=1` gives unbiased sample variance $s^2$; $s$ itself is slightly downward-biased by Jensen's inequality, but is the standard ML/IEEE convention and mathematically required for the $t$-statistic.)*
- **`extract_metric_series()`:** Extracts per-seed lists for `val_f1`, `precision`, `recall`, `f1`, per-entity `f1_<ent>`, throughput, and parameter counts.
- **`check_run_consistency()`:** Emits explicit warnings in the report if the compared models have mismatched seed lists or differing hyperparameter dictionaries.

---

## 2. Statistical Significance & Markdown Report Generation (Lines 159–226, 250–482)

### `compute_significance_tests()` (Lines 159–225)
Operates on **Test Micro-F1** in percentage points (`f1 * 100.0`):

1. **Paired two-tailed $t$-test (`stats.ttest_rel`, Lines 182–203):**
   - Computed over matched seeds ($n \ge 2$) using per-seed differences $d_k = \text{F1}_{\text{str}}(s_k) - \text{F1}_{\text{base}}(s_k)$:
     $$\text{SE}_d = \frac{s_d}{\sqrt{n}}, \qquad df = n - 1, \qquad \text{CI}_{95\%} = \bar{d} \pm t_{0.975,\, n-1} \cdot \text{SE}_d$$
   - **Primary test:** Because matched seeds share identical minibatch order and classifier initialization, seed-to-seed variance cancels out in $d_k$, increasing statistical power.

2. **Welch's two-sample $t$-test (`stats.ttest_ind(..., equal_var=False)`, Lines 205–223):**
   - Treats the two groups as independent samples with unequal variances, using the Welch–Satterthwaite degrees-of-freedom approximation:
     $$df_{\text{Welch}} = \frac{(v_a + v_b)^2}{\frac{v_a^2}{n_a - 1} + \frac{v_b^2}{n_b - 1}}, \qquad v_a = \frac{s_a^2}{n_a},\; v_b = \frac{s_b^2}{n_b}$$
   - Serves as a conservative secondary check that does not assume pairing or equal variance.

### `build_markdown_report()` & CLI (Lines 250–482)
Generates a 5-section Markdown report (Run Summary, Test Performance Comparison with $\Delta$ in percentage points, Statistical Significance, Parameters & Throughput, and Per-Seed Breakdown), prints it to stdout, and writes it to `--output`.
