"""Aggregate multi-seed CoNLL-2003 NER runs and generate a Markdown comparison report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from string_modernbert import MODEL_TYPES


DEFAULT_ENTITY_TYPES = ("PER", "ORG", "LOC", "MISC")


def infer_entity_types(runs: list[dict[str, Any]]) -> tuple[str, ...]:
    """Infer ordered entity class names from loaded run test_metrics.per_entity dicts."""
    seen: list[str] = []
    for run in runs:
        per_ent = run.get("test_metrics", {}).get("per_entity", {})
        for ent in per_ent.keys():
            if ent not in seen:
                seen.append(ent)
    return tuple(seen) if seen else DEFAULT_ENTITY_TYPES


def infer_dataset_name(runs: list[dict[str, Any]]) -> str:
    """Infer dataset name from run metadata (defaulting to 'conll2003' for legacy runs)."""
    for run in runs:
        if "dataset_name" in run:
            return str(run["dataset_name"])
    return "conll2003"


def load_runs(
    runs_dir: Path,
    model_types: tuple[str, str] = ("baseline", "string"),
) -> dict[str, list[dict[str, Any]]]:
    """Recursively load metrics.json files grouped by requested model_type keys."""
    grouped: dict[str, dict[int, dict[str, Any]]] = {m: {} for m in model_types}

    for metrics_path in sorted(runs_dir.rglob("metrics.json")):
        with metrics_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        model_type = data.get("model_type")
        if model_type not in grouped:
            continue
        seed = int(data.get("seed", -1))
        data["_source_path"] = str(metrics_path)
        grouped[model_type][seed] = data

    return {
        model_type: [runs[s] for s in sorted(runs.keys())]
        for model_type, runs in grouped.items()
    }


def mean_std(values: list[float]) -> tuple[float, float]:
    """Compute (mean, sample_std) across a list of floats."""
    if not values:
        return float("nan"), float("nan")
    arr = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    return mean, std


def fmt_pct(mean: float, std: float) -> str:
    """Format a [0, 1] metric as percentage mean ± std."""
    if np.isnan(mean):
        return "N/A"
    return f"{mean * 100:.2f} ± {std * 100:.2f}"


def fmt_delta_pct(delta: float) -> str:
    """Format a [0, 1] delta as signed percentage points."""
    if np.isnan(delta):
        return "N/A"
    pts = delta * 100.0
    sign = "+" if pts >= 0 else ""
    return f"{sign}{pts:.2f}"


def fmt_num(mean: float, std: float, decimals: int = 1) -> str:
    """Format a non-percentage scalar as mean ± std."""
    if np.isnan(mean):
        return "N/A"
    return f"{mean:.{decimals}f} ± {std:.{decimals}f}"


def extract_metric_series(
    runs: list[dict[str, Any]],
    entity_types: tuple[str, ...],
) -> dict[str, list[float]]:
    """Extract per-seed metric lists from a list of run metric dicts."""
    series: dict[str, list[float]] = {
        "val_f1": [],
        "precision": [],
        "recall": [],
        "f1": [],
        "train_samples_per_sec": [],
        "train_tokens_per_sec": [],
        "eval_samples_per_sec": [],
        "total_params": [],
        "string_params": [],
    }
    for ent in entity_types:
        series[f"f1_{ent}"] = []

    for run in runs:
        test = run.get("test_metrics", {})
        per_ent = test.get("per_entity", {})
        tp = run.get("throughput", {})
        params = run.get("parameters", {})

        if "best_val_f1" in run:
            series["val_f1"].append(float(run["best_val_f1"]))
        if "precision" in test:
            series["precision"].append(float(test["precision"]))
        if "recall" in test:
            series["recall"].append(float(test["recall"]))
        if "f1" in test:
            series["f1"].append(float(test["f1"]))

        for ent in entity_types:
            if ent in per_ent and "f1" in per_ent[ent]:
                series[f"f1_{ent}"].append(float(per_ent[ent]["f1"]))

        if "train_samples_per_sec" in tp:
            series["train_samples_per_sec"].append(float(tp["train_samples_per_sec"]))
        if "train_tokens_per_sec" in tp:
            series["train_tokens_per_sec"].append(float(tp["train_tokens_per_sec"]))
        eval_sps = test.get("eval_samples_per_sec", tp.get("eval_samples_per_sec"))
        if eval_sps is not None:
            series["eval_samples_per_sec"].append(float(eval_sps))

        if "total" in params:
            series["total_params"].append(float(params["total"]))
        if "string_rotary" in params:
            series["string_params"].append(float(params["string_rotary"]))

    return series


def _display_name(model_type: str) -> str:
    return {
        "baseline": "Baseline ModernBERT",
        "baseline_2d": "Baseline ModernBERT + 2D Spatial",
        "rope_3d": "3D RoPE ModernBERT (P=I)",
        "rope_3d_per_head": "Per-Head 3D RoPE ModernBERT (P=I)",
        "string": "3D Cayley-STRING ModernBERT",
        "string_per_head": "Per-Head 3D Cayley-STRING ModernBERT",
    }.get(model_type, model_type)


def compute_significance_tests(
    base_runs: list[dict[str, Any]],
    str_runs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute paired and Welch two-sample t-tests on Test Micro-F1 (percentage points)."""
    base_by_seed = {
        int(r["seed"]): float(r["test_metrics"]["f1"]) * 100.0
        for r in base_runs
        if "seed" in r and "f1" in r.get("test_metrics", {})
    }
    str_by_seed = {
        int(r["seed"]): float(r["test_metrics"]["f1"]) * 100.0
        for r in str_runs
        if "seed" in r and "f1" in r.get("test_metrics", {})
    }
    matched_seeds = sorted(set(base_by_seed) & set(str_by_seed))

    result: dict[str, Any] = {
        "matched_seeds": matched_seeds,
        "paired": None,
        "welch": None,
    }

    if len(matched_seeds) >= 2:
        b_arr = np.asarray([base_by_seed[s] for s in matched_seeds], dtype=np.float64)
        s_arr = np.asarray([str_by_seed[s] for s in matched_seeds], dtype=np.float64)
        diffs = s_arr - b_arr
        mean_diff = float(np.mean(diffs))
        sd_diff = float(np.std(diffs, ddof=1))
        se_diff = sd_diff / float(np.sqrt(len(diffs)))
        df_paired = len(matched_seeds) - 1
        t_paired, p_paired = stats.ttest_rel(s_arr, b_arr)
        t_crit = float(stats.t.ppf(0.975, df=df_paired))
        ci_low = mean_diff - t_crit * se_diff
        ci_high = mean_diff + t_crit * se_diff
        result["paired"] = {
            "n": len(matched_seeds),
            "df": df_paired,
            "mean_diff": mean_diff,
            "sd_diff": sd_diff,
            "ci_low": float(ci_low),
            "ci_high": float(ci_high),
            "t_stat": float(t_paired),
            "p_value": float(p_paired),
        }

    b_all = np.asarray(
        [float(r["test_metrics"]["f1"]) * 100.0 for r in base_runs if "f1" in r.get("test_metrics", {})],
        dtype=np.float64,
    )
    s_all = np.asarray(
        [float(r["test_metrics"]["f1"]) * 100.0 for r in str_runs if "f1" in r.get("test_metrics", {})],
        dtype=np.float64,
    )
    if len(b_all) >= 2 and len(s_all) >= 2:
        t_welch, p_welch = stats.ttest_ind(s_all, b_all, equal_var=False)
        va = float(np.var(b_all, ddof=1)) / len(b_all)
        vb = float(np.var(s_all, ddof=1)) / len(s_all)
        denom = (va ** 2) / (len(b_all) - 1) + (vb ** 2) / (len(s_all) - 1)
        df_welch = ((va + vb) ** 2 / denom) if denom > 0 else float("nan")
        result["welch"] = {
            "df": float(df_welch),
            "t_stat": float(t_welch),
            "p_value": float(p_welch),
        }

    return result


def check_run_consistency(
    base_runs: list[dict[str, Any]],
    str_runs: list[dict[str, Any]],
) -> list[str]:
    """Check for mismatched seeds or hyperparameters across compared runs."""
    warnings: list[str] = []
    base_seeds = [int(r.get("seed", -1)) for r in base_runs]
    str_seeds = [int(r.get("seed", -1)) for r in str_runs]
    if base_seeds != str_seeds:
        warnings.append(
            f"Seed mismatch between compared models: {base_seeds} vs. {str_seeds}."
        )

    all_runs = base_runs + str_runs
    hps = [r.get("hyperparameters") for r in all_runs if r.get("hyperparameters")]
    if hps and any(hp != hps[0] for hp in hps[1:]):
        warnings.append(
            "Hyperparameters differ across runs; verify `metrics.json` before drawing conclusions."
        )
    return warnings


def build_markdown_report(
    grouped_runs: dict[str, list[dict[str, Any]]],
    baseline_type: str = "baseline",
    string_type: str = "string",
) -> str:
    """Build a formatted Markdown comparison report."""
    base_runs = grouped_runs.get(baseline_type, [])
    str_runs = grouped_runs.get(string_type, [])
    all_runs = base_runs + str_runs

    base_label = _display_name(baseline_type)
    str_label = _display_name(string_type)
    delta_col = (
        "Δ (STRING − Baseline)"
        if (baseline_type == "baseline" and string_type == "string")
        else f"Δ ({string_type} − {baseline_type})"
    )

    entity_types = infer_entity_types(all_runs)
    dataset_name = infer_dataset_name(all_runs)
    if dataset_name == "funsd_plus":
        dataset_title = "FUNSD+ Layout NER Benchmark"
    elif dataset_name == "funsd":
        dataset_title = "FUNSD Layout NER Benchmark"
    else:
        dataset_title = "CoNLL-2003 NER Benchmark"

    if baseline_type == "baseline" and string_type == "string":
        if dataset_name in ("funsd", "funsd_plus"):
            title = f"# {dataset_title}: Baseline ModernBERT vs. 3D 2D-Layout Cayley-STRING ModernBERT"
        else:
            title = f"# {dataset_title}: Baseline ModernBERT vs. 3D Syntactic Cayley-STRING ModernBERT"
    else:
        title = f"# {dataset_title}: {base_label} vs. {str_label}"

    base_series = extract_metric_series(base_runs, entity_types)
    str_series = extract_metric_series(str_runs, entity_types)

    base_seeds = [int(r.get("seed", -1)) for r in base_runs]
    str_seeds = [int(r.get("seed", -1)) for r in str_runs]

    lines: list[str] = [
        title,
        "",
        "## Run Summary",
        f"- **Dataset**: `{dataset_name}`",
        f"- **{base_label} seeds ({len(base_runs)})**: {base_seeds if base_seeds else 'None found'}",
        f"- **{str_label} seeds ({len(str_runs)})**: {str_seeds if str_seeds else 'None found'}",
        "- *Metrics reported as percentage (`0–100`) `mean ± std` (sample std, `ddof=1` when `n > 1`).*",
        "",
        "## Test Set Performance Comparison",
        "",
        f"| Metric | {base_label} | {str_label} | {delta_col} |",
        "| :--- | :---: | :---: | :---: |",
    ]

    metric_rows = [
        ("Validation Micro-F1 (best)", "val_f1"),
        ("Test Precision", "precision"),
        ("Test Recall", "recall"),
        ("**Test Micro-F1**", "f1"),
        *((f"Test `{ent}` F1", f"f1_{ent}") for ent in entity_types),
    ]

    for label, key in metric_rows:
        b_mean, b_std = mean_std(base_series[key])
        s_mean, s_std = mean_std(str_series[key])
        delta = s_mean - b_mean if not (np.isnan(b_mean) or np.isnan(s_mean)) else float("nan")
        delta_str = fmt_delta_pct(delta)
        if key == "f1" and delta_str != "N/A":
            delta_str = f"**{delta_str} pp**"
        elif delta_str != "N/A":
            delta_str = f"{delta_str} pp"
        lines.append(
            f"| {label} | {fmt_pct(b_mean, b_std)} | {fmt_pct(s_mean, s_std)} | {delta_str} |"
        )

    # Model size & throughput table
    b_params = int(base_series["total_params"][0]) if base_series["total_params"] else 0
    s_params = int(str_series["total_params"][0]) if str_series["total_params"] else 0
    b_rot_params = int(base_series["string_params"][0]) if base_series["string_params"] else 0
    s_rot_params = int(str_series["string_params"][0]) if str_series["string_params"] else 0
    param_delta = s_params - b_params if (b_params and s_params) else 0
    rot_delta = s_rot_params - b_rot_params
    param_pct = (param_delta / b_params * 100.0) if b_params else 0.0

    b_tps_m, b_tps_s = mean_std(base_series["train_samples_per_sec"])
    s_tps_m, s_tps_s = mean_std(str_series["train_samples_per_sec"])
    b_tok_m, b_tok_s = mean_std(base_series["train_tokens_per_sec"])
    s_tok_m, s_tok_s = mean_std(str_series["train_tokens_per_sec"])
    b_ev_m, b_ev_s = mean_std(base_series["eval_samples_per_sec"])
    s_ev_m, s_ev_s = mean_std(str_series["eval_samples_per_sec"])

    lines.extend(
        [
            "",
            "## Statistical Significance (Test Micro-F1)",
            "",
        ]
    )
    sig = compute_significance_tests(base_runs, str_runs)
    if sig["paired"] is not None:
        p_res = sig["paired"]
        sig_flag = "Yes" if p_res["p_value"] < 0.05 else "No"
        lines.append(
            f"- **Paired two-tailed $t$-test** (matched seeds {sig['matched_seeds']}, $df={p_res['df']}$): "
            f"$\\Delta = {p_res['mean_diff']:+.2f}$ pp, "
            f"95% CI $[{p_res['ci_low']:+.2f},\\ {p_res['ci_high']:+.2f}]$ pp, "
            f"$t = {p_res['t_stat']:+.3f}$, $p = {p_res['p_value']:.4f}$ (significant at $\\alpha=0.05$: **{sig_flag}**)"
        )
    else:
        lines.append("- **Paired two-tailed $t$-test**: N/A (fewer than 2 matched seeds).")

    if sig["welch"] is not None:
        w_res = sig["welch"]
        lines.append(
            f"- **Welch's two-sample $t$-test** ($df={w_res['df']:.2f}$): "
            f"$t = {w_res['t_stat']:+.3f}$, $p = {w_res['p_value']:.4f}$"
        )
    else:
        lines.append("- **Welch's two-sample $t$-test**: N/A (fewer than 2 runs per group).")

    for warn in check_run_consistency(base_runs, str_runs):
        lines.append(f"- **Warning**: {warn}")

    lines.extend(
        [
            "",
            "## Parameters & Throughput",
            "",
            f"| Measurement | {base_label} | {str_label} | Difference |",
            "| :--- | :---: | :---: | :---: |",
            f"| Total Parameters | {b_params:,} | {s_params:,} | {param_delta:+,} ({param_pct:+.4f}%) |",
            f"| STRING Rotary Parameters | {b_rot_params:,} | {s_rot_params:,} | {rot_delta:+,} |",
            f"| Train Throughput (samples/s) | {fmt_num(b_tps_m, b_tps_s)} | {fmt_num(s_tps_m, s_tps_s)} | {s_tps_m - b_tps_m:+.1f} |"
            if not (np.isnan(b_tps_m) or np.isnan(s_tps_m))
            else f"| Train Throughput (samples/s) | {fmt_num(b_tps_m, b_tps_s)} | {fmt_num(s_tps_m, s_tps_s)} | N/A |",
            f"| Train Throughput (tokens/s) | {fmt_num(b_tok_m, b_tok_s, 0)} | {fmt_num(s_tok_m, s_tok_s, 0)} | {s_tok_m - b_tok_m:+.0f} |"
            if not (np.isnan(b_tok_m) or np.isnan(s_tok_m))
            else f"| Train Throughput (tokens/s) | {fmt_num(b_tok_m, b_tok_s, 0)} | {fmt_num(s_tok_m, s_tok_s, 0)} | N/A |",
            f"| Eval Throughput (samples/s) | {fmt_num(b_ev_m, b_ev_s)} | {fmt_num(s_ev_m, s_ev_s)} | {s_ev_m - b_ev_m:+.1f} |"
            if not (np.isnan(b_ev_m) or np.isnan(s_ev_m))
            else f"| Eval Throughput (samples/s) | {fmt_num(b_ev_m, b_ev_s)} | {fmt_num(s_ev_m, s_ev_s)} | N/A |",
            "",
            "## Per-Seed Breakdown",
            "",
            "| Model | Seed | Best Val F1 | Test Precision | Test Recall | Test Micro-F1 | "
            + " | ".join(f"{ent} F1" for ent in entity_types)
            + " |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | "
            + " | ".join(":---:" for _ in entity_types)
            + " |",
        ]
    )

    for model_type in (baseline_type, string_type):
        for run in grouped_runs.get(model_type, []):
            test = run.get("test_metrics", {})
            per_ent = test.get("per_entity", {})
            seed = run.get("seed", "?")
            val_f1 = run.get("best_val_f1", float("nan")) * 100.0
            p = test.get("precision", float("nan")) * 100.0
            r = test.get("recall", float("nan")) * 100.0
            f1 = test.get("f1", float("nan")) * 100.0
            ent_vals = [per_ent.get(e, {}).get("f1", float("nan")) * 100.0 for e in entity_types]
            lines.append(
                f"| `{model_type}` | {seed} | {val_f1:.2f} | {p:.2f} | {r:.2f} | {f1:.2f} | "
                + " | ".join(f"{v:.2f}" for v in ent_vals)
                + " |"
            )

    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate multi-seed ModernBERT NER comparison results."
    )
    parser.add_argument(
        "--runs_dir",
        type=str,
        default="./runs",
        help="Root directory containing run subdirectories.",
    )
    parser.add_argument(
        "--baseline_type",
        type=str,
        choices=list(MODEL_TYPES),
        default="baseline",
        help="Model type to use as the reference column.",
    )
    parser.add_argument(
        "--string_type",
        type=str,
        choices=list(MODEL_TYPES),
        default="string",
        help="Model type to compare against the reference column.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="comparison_report.md",
        help="Path to write the Markdown comparison report.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    runs_dir = Path(args.runs_dir)
    if not runs_dir.exists():
        raise FileNotFoundError(f"Runs directory not found: {runs_dir}")

    grouped_runs = load_runs(runs_dir, model_types=(args.baseline_type, args.string_type))
    if not grouped_runs[args.baseline_type] and not grouped_runs[args.string_type]:
        raise RuntimeError(f"No completed metrics.json files found under {runs_dir}")

    report = build_markdown_report(
        grouped_runs,
        baseline_type=args.baseline_type,
        string_type=args.string_type,
    )
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report, encoding="utf-8")

    print(report)
    print(f"Saved comparison report to: {output_path}")


if __name__ == "__main__":
    main()
