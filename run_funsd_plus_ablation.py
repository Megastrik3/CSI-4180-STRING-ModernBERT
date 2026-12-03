"""Automated multi-seed training, test evaluation, and statistical comparison runner for FUNSD+ ablations."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from compare import compute_significance_tests, load_runs, mean_std
from dataset import SUPPORTED_DATASETS
from string_modernbert import MODEL_TYPES


COMPARISON_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("baseline", "baseline_2d", "baseline_vs_baseline_2d.md"),
    ("baseline", "string", "baseline_vs_string.md"),
    ("baseline", "string_per_head", "baseline_vs_string_per_head.md"),
    ("baseline_2d", "rope_3d", "baseline_2d_vs_rope_3d.md"),
    ("baseline_2d", "rope_3d_per_head", "baseline_2d_vs_rope_3d_per_head.md"),
    ("baseline_2d", "string", "baseline_2d_vs_string.md"),
    ("baseline_2d", "string_per_head", "baseline_2d_vs_string_per_head.md"),
    ("rope_3d", "string", "rope_3d_vs_string.md"),
    ("rope_3d_per_head", "string_per_head", "rope_3d_per_head_vs_string_per_head.md"),
    ("rope_3d", "rope_3d_per_head", "rope_3d_shared_vs_per_head.md"),
    ("string", "string_per_head", "string_shared_vs_per_head.md"),
)


def _run_cmd(cmd: list[str], cwd: Path) -> None:
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def _is_matching_run_complete(
    run_dir: Path,
    model_type: str,
    seed: int,
    args: argparse.Namespace,
) -> bool:
    """Return True only if best_model.pt and metrics.json exist and match requested settings."""
    ckpt_path = run_dir / "best_model.pt"
    metrics_path = run_dir / "metrics.json"
    if not ckpt_path.is_file() or not metrics_path.is_file():
        return False

    try:
        data = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False

    hp = data.get("hyperparameters", {})
    return (
        data.get("model_type") == model_type
        and int(data.get("seed", -1)) == seed
        and data.get("dataset_name") == args.dataset
        and data.get("model_name") == args.model_name
        and int(hp.get("epochs", -1)) == args.epochs
        and int(hp.get("batch_size", -1)) == args.batch_size
        and int(hp.get("max_len", -1)) == args.max_len
    )


def _build_consolidated_summary(
    output_dir: Path,
    models: list[str],
    dataset_name: str,
) -> str:
    """Generate a single side-by-side summary table + pairwise significance table across all models."""
    grouped = load_runs(output_dir, model_types=tuple(models))

    lines = [
        f"# {dataset_name} Consolidated Ablation Summary",
        "",
        "## Model Performance (mean ± std across seeds)",
        "",
        "| Model | Seeds | Extra Params | Val F1 | Test P | Test R | **Test Micro-F1** |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for mt in models:
        runs = grouped.get(mt, [])
        if not runs:
            continue
        seeds = [int(r.get("seed", -1)) for r in runs]
        params = runs[0].get("parameters", {})
        extra = int(params.get("string_rotary", 0)) + int(params.get("spatial_emb", 0))

        def _fmt(vals: list[float]) -> str:
            m, s = mean_std(vals)
            return f"{m * 100:.2f} ± {s * 100:.2f}"

        vf1 = [float(r["best_val_f1"]) for r in runs]
        tp = [float(r["test_metrics"]["precision"]) for r in runs]
        tr = [float(r["test_metrics"]["recall"]) for r in runs]
        tf1 = [float(r["test_metrics"]["f1"]) for r in runs]
        lines.append(
            f"| `{mt}` | {seeds} | +{extra:,} | {_fmt(vf1)} | {_fmt(tp)} | {_fmt(tr)} | **{_fmt(tf1)}** |"
        )

    lines.extend(
        [
            "",
            "## Pairwise Statistical Significance (Test Micro-F1)",
            "",
            "| Comparison | Δ (pp) | 95% Paired CI (pp) | Paired t | p (paired) | p (Welch) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )

    for base_t, str_t, _ in COMPARISON_PAIRS:
        b_runs = grouped.get(base_t, [])
        s_runs = grouped.get(str_t, [])
        if not b_runs or not s_runs:
            continue
        sig = compute_significance_tests(b_runs, s_runs)
        pr = sig.get("paired")
        wl = sig.get("welch")
        if pr is not None:
            ci = f"[{pr['ci_low']:+.2f}, {pr['ci_high']:+.2f}]"
            t_str = f"{pr['t_stat']:+.3f}"
            p_pair_str = f"{pr['p_value']:.4f}"
            delta_str = f"{pr['mean_diff']:+.2f}"
        else:
            ci, t_str, p_pair_str, delta_str = "N/A", "N/A", "N/A", "N/A"
        p_welch_str = f"{wl['p_value']:.4f}" if wl is not None else "N/A"
        lines.append(
            f"| `{str_t}` − `{base_t}` | {delta_str} | {ci} | {t_str} | {p_pair_str} | {p_welch_str} |"
        )

    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run multi-seed training, test evaluation, and statistical comparisons."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        choices=list(SUPPORTED_DATASETS),
        default="funsd_plus",
        help="Dataset to train and evaluate on.",
    )
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        choices=list(MODEL_TYPES),
        default=list(MODEL_TYPES),
        help="Model variants to train and compare.",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="answerdotai/ModernBERT-base",
        help="Hugging Face pretrained model identifier.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42, 43, 44, 45, 46],
        help="Random seeds for multi-seed training.",
    )
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_len", type=int, default=1024)
    parser.add_argument("--backbone_lr", type=float, default=3e-5)
    parser.add_argument("--head_lr", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--output_dir", type=str, default="./runs_funsd_plus")
    parser.add_argument("--cache_dir", type=str, default="./cache")
    parser.add_argument("--reports_dir", type=str, default="./reports_funsd_plus")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--no_amp", action="store_true", help="Disable automatic mixed precision.")
    parser.add_argument(
        "--skip_completed",
        action="store_true",
        help="Skip training seeds whose checkpoint and metrics.json already match these settings.",
    )
    parser.add_argument(
        "--skip_eval",
        action="store_true",
        help="Skip standalone evaluate.py pass (train.py already writes test metrics to metrics.json).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parent
    output_dir = Path(args.output_dir)
    reports_dir = Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    py = sys.executable

    # 1. Training
    for model_type in args.models:
        seeds_to_run: list[int] = []
        for seed in args.seeds:
            run_dir = output_dir / model_type / f"seed_{seed}"
            if args.skip_completed and _is_matching_run_complete(run_dir, model_type, seed, args):
                print(f"[Skip train] {model_type} seed={seed} already matches settings.")
            else:
                seeds_to_run.append(seed)

        if not seeds_to_run:
            continue

        cmd = [
            py,
            "train.py",
            "--dataset",
            args.dataset,
            "--model_type",
            model_type,
            "--model_name",
            args.model_name,
            "--seeds",
            *[str(s) for s in seeds_to_run],
            "--epochs",
            str(args.epochs),
            "--batch_size",
            str(args.batch_size),
            "--max_len",
            str(args.max_len),
            "--backbone_lr",
            str(args.backbone_lr),
            "--head_lr",
            str(args.head_lr),
            "--weight_decay",
            str(args.weight_decay),
            "--warmup_ratio",
            str(args.warmup_ratio),
            "--output_dir",
            str(output_dir),
            "--cache_dir",
            args.cache_dir,
            "--num_workers",
            str(args.num_workers),
        ]
        if args.no_amp:
            cmd.append("--no_amp")
        _run_cmd(cmd, cwd=repo_root)

    # 2. Standalone test evaluation (writes eval_test.json + full classification report)
    if not args.skip_eval:
        for model_type in args.models:
            for seed in args.seeds:
                run_dir = output_dir / model_type / f"seed_{seed}"
                cmd = [
                    py,
                    "evaluate.py",
                    "--checkpoint_dir",
                    str(run_dir),
                    "--split",
                    "test",
                    "--dataset",
                    args.dataset,
                    "--batch_size",
                    str(args.batch_size),
                    "--cache_dir",
                    args.cache_dir,
                ]
                if args.no_amp:
                    cmd.append("--no_amp")
                _run_cmd(cmd, cwd=repo_root)

    # 3. Pairwise statistical comparison reports
    selected = set(args.models)
    for base_t, str_t, filename in COMPARISON_PAIRS:
        if base_t in selected and str_t in selected:
            cmd = [
                py,
                "compare.py",
                "--runs_dir",
                str(output_dir),
                "--baseline_type",
                base_t,
                "--string_type",
                str_t,
                "--output",
                str(reports_dir / filename),
            ]
            _run_cmd(cmd, cwd=repo_root)

    # 4. Consolidated summary across all models
    summary_md = _build_consolidated_summary(output_dir, args.models, args.dataset)
    summary_path = reports_dir / "summary.md"
    summary_path.write_text(summary_md, encoding="utf-8")
    print("\n" + summary_md)
    print(f"Saved consolidated summary to: {summary_path}")


if __name__ == "__main__":
    main()
