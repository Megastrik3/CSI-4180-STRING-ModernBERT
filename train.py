"""Multi-seed training and validation script for baseline and 3D Cayley-STRING ModernBERT."""

from __future__ import annotations

import argparse
import gc
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm
from transformers import get_cosine_schedule_with_warmup

from dataset import SUPPORTED_DATASETS, create_dataloader, load_all_splits, make_collate_fn
from evaluate import evaluate_model, forward_batch, get_amp_dtype
from string_modernbert import MODEL_TYPES, build_model


def set_seed(seed: int) -> None:
    """Set Python, NumPy, and PyTorch RNG seeds for reproducible initialization and batching."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_optimizer_and_counts(
    model: torch.nn.Module,
    model_type: str,
    backbone_lr: float,
    head_lr: float,
    weight_decay: float,
) -> tuple[torch.optim.Optimizer, dict[str, int]]:
    """
    Create decoupled AdamW parameter groups:
      - Pretrained ModernBERT encoder 2D+ weights: lr=backbone_lr, weight_decay=weight_decay
      - Pretrained ModernBERT encoder 1D weights (bias/LayerNorm): lr=backbone_lr, weight_decay=0.0
      - Classifier head + rotary_emb / spatial_emb params: lr=head_lr, weight_decay=0.0
    """
    backbone_decay_params: list[torch.nn.Parameter] = []
    backbone_no_decay_params: list[torch.nn.Parameter] = []
    head_string_params: list[torch.nn.Parameter] = []
    string_rotary_count = 0
    spatial_emb_count = 0
    classifier_count = 0
    backbone_count = 0

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_classifier = name.startswith("classifier.")
        is_string_rotary = (
            model_type in ("rope_3d", "rope_3d_per_head", "string", "string_per_head")
            and ".rotary_emb." in name
        )
        is_spatial_emb = model_type == "baseline_2d" and name.startswith("spatial_emb.")

        if is_classifier or is_string_rotary or is_spatial_emb:
            head_string_params.append(param)
            if is_string_rotary:
                string_rotary_count += param.numel()
            if is_spatial_emb:
                spatial_emb_count += param.numel()
            if is_classifier:
                classifier_count += param.numel()
        else:
            if param.ndim >= 2:
                backbone_decay_params.append(param)
            else:
                backbone_no_decay_params.append(param)
            backbone_count += param.numel()

    param_groups = [
        {"params": backbone_decay_params, "lr": backbone_lr, "weight_decay": weight_decay},
        {"params": backbone_no_decay_params, "lr": backbone_lr, "weight_decay": 0.0},
        {"params": head_string_params, "lr": head_lr, "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(param_groups)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    param_stats = {
        "total": total_params,
        "trainable": trainable_params,
        "backbone": backbone_count,
        "head": classifier_count,
        "string_rotary": string_rotary_count,
        "spatial_emb": spatial_emb_count,
    }
    return optimizer, param_stats


def train_single_seed(
    seed: int,
    args: argparse.Namespace,
    datasets_by_split: dict[str, Any],
    pad_token_id: int,
    device: torch.device,
) -> dict[str, Any]:
    """Train and evaluate one seed, saving best_model.pt and metrics.json."""
    set_seed(seed)

    label_names = datasets_by_split["train"].label_names
    num_labels = len(label_names)
    id2label = {i: lbl for i, lbl in enumerate(label_names)}
    label2id = {lbl: i for i, lbl in enumerate(label_names)}

    run_dir = Path(args.output_dir) / args.model_type / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = run_dir / "best_model.pt"

    # Reproducible DataLoader shuffling per seed
    dl_generator = torch.Generator()
    dl_generator.manual_seed(seed)
    train_loader = torch.utils.data.DataLoader(
        datasets_by_split["train"],
        batch_size=args.batch_size,
        shuffle=True,
        generator=dl_generator,
        num_workers=args.num_workers,
        collate_fn=make_collate_fn(pad_token_id),
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = create_dataloader(
        datasets_by_split["validation"],
        pad_token_id=pad_token_id,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )
    test_loader = create_dataloader(
        datasets_by_split["test"],
        pad_token_id=pad_token_id,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    model = build_model(
        model_type=args.model_type,
        model_name=args.model_name,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
    )
    model.to(device)

    optimizer, param_stats = build_optimizer_and_counts(
        model=model,
        model_type=args.model_type,
        backbone_lr=args.backbone_lr,
        head_lr=args.head_lr,
        weight_decay=args.weight_decay,
    )

    total_steps = len(train_loader) * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    amp_dtype = None if args.no_amp else get_amp_dtype(device)
    amp_enabled = amp_dtype is not None
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    print(
        f"\n--- Training {args.model_type} | seed={seed} | device={device} "
        f"| amp={amp_dtype} | total_params={param_stats['total']:,} "
        f"| string_params={param_stats['string_rotary']:,} ---"
    )

    best_val_f1 = -1.0
    best_epoch = 0
    history: list[dict[str, Any]] = []
    total_train_time = 0.0
    total_train_samples = 0
    total_train_tokens = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        epoch_samples = 0
        epoch_tokens = 0

        if device.type == "cuda":
            torch.cuda.synchronize()
        epoch_start = time.perf_counter()

        progress = tqdm(
            train_loader,
            desc=f"[{args.model_type} seed={seed}] Epoch {epoch}/{args.epochs}",
            leave=False,
        )
        for batch in progress:
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                outputs = forward_batch(model, batch, model_type=args.model_type, device=device)
                loss = outputs.loss

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= scale_before:
                scheduler.step()

            batch_size_cur = batch["input_ids"].size(0)
            epoch_loss += float(loss.item()) * batch_size_cur
            epoch_samples += batch_size_cur
            epoch_tokens += int(batch["attention_mask"].sum().item())
            progress.set_postfix(loss=f"{loss.item():.4f}")

        if device.type == "cuda":
            torch.cuda.synchronize()
        epoch_elapsed = max(time.perf_counter() - epoch_start, 1e-9)

        total_train_time += epoch_elapsed
        total_train_samples += epoch_samples
        total_train_tokens += epoch_tokens

        train_loss = epoch_loss / max(epoch_samples, 1)
        val_metrics = evaluate_model(
            model=model,
            dataloader=val_loader,
            label_names=label_names,
            device=device,
            model_type=args.model_type,
            use_amp=not args.no_amp,
            desc=f"Val Epoch {epoch}",
        )

        epoch_record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "val_f1": val_metrics["f1"],
            "epoch_time_sec": epoch_elapsed,
            "train_samples_per_sec": epoch_samples / epoch_elapsed,
            "train_tokens_per_sec": epoch_tokens / epoch_elapsed,
        }
        history.append(epoch_record)

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train_loss={train_loss:.4f} | val_loss={val_metrics['loss']:.4f} | "
            f"val_P={val_metrics['precision']*100:.2f} | val_R={val_metrics['recall']*100:.2f} | "
            f"val_F1={val_metrics['f1']*100:.2f} | "
            f"{epoch_samples / epoch_elapsed:.1f} samples/s"
        )

        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]
            best_epoch = epoch
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_type": args.model_type,
                    "model_name": args.model_name,
                    "dataset_name": args.dataset,
                    "num_labels": num_labels,
                    "id2label": id2label,
                    "label2id": label2id,
                    "max_len": args.max_len,
                    "seed": seed,
                    "best_val_f1": best_val_f1,
                    "epoch": epoch,
                },
                best_ckpt_path,
            )

    # Reload best checkpoint and evaluate on test split
    best_ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    model.to(device)

    test_metrics = evaluate_model(
        model=model,
        dataloader=test_loader,
        label_names=label_names,
        device=device,
        model_type=args.model_type,
        use_amp=not args.no_amp,
        desc=f"Test ({args.model_type} seed={seed})",
    )

    print(
        f"\n[Best Epoch {best_epoch}] Test Results ({args.model_type} seed={seed}): "
        f"P={test_metrics['precision']*100:.2f} | R={test_metrics['recall']*100:.2f} | "
        f"Micro-F1={test_metrics['f1']*100:.2f}"
    )
    print(test_metrics["report_text"])

    metrics_payload = {
        "model_type": args.model_type,
        "model_name": args.model_name,
        "dataset_name": args.dataset,
        "seed": seed,
        "hyperparameters": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "max_len": args.max_len,
            "backbone_lr": args.backbone_lr,
            "head_lr": args.head_lr,
            "weight_decay": args.weight_decay,
            "warmup_ratio": args.warmup_ratio,
            "amp": not args.no_amp,
            "amp_dtype": str(amp_dtype) if amp_dtype is not None else "fp32",
        },
        "parameters": param_stats,
        "throughput": {
            "train_samples_per_sec": total_train_samples / max(total_train_time, 1e-9),
            "train_tokens_per_sec": total_train_tokens / max(total_train_time, 1e-9),
            "eval_samples_per_sec": test_metrics["eval_samples_per_sec"],
            "total_train_time_sec": total_train_time,
        },
        "best_epoch": best_epoch,
        "best_val_f1": best_val_f1,
        "history": history,
        "test_metrics": {
            "loss": test_metrics["loss"],
            "precision": test_metrics["precision"],
            "recall": test_metrics["recall"],
            "f1": test_metrics["f1"],
            "per_entity": test_metrics["per_entity"],
            "eval_samples_per_sec": test_metrics["eval_samples_per_sec"],
        },
    }

    metrics_path = run_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)
    print(f"Saved checkpoint to {best_ckpt_path} and metrics to {metrics_path}")

    optimizer.zero_grad(set_to_none=True)
    del model, optimizer, scheduler, scaler, best_ckpt
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return metrics_payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train baseline or 3D Syntactic Cayley-STRING ModernBERT on CoNLL-2003."
    )
    parser.add_argument(
        "--model_type",
        type=str,
        choices=list(MODEL_TYPES),
        required=True,
        help="Model variant to train.",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="answerdotai/ModernBERT-base",
        help="Hugging Face pretrained model identifier.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        choices=list(SUPPORTED_DATASETS),
        default="conll2003",
        help="Dataset to train on ('conll2003' with 3D syntax, or 'funsd'/'funsd_plus' with 2D layout).",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42, 43, 44],
        help="Random seeds for multi-seed training.",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_len", type=int, default=128)
    parser.add_argument("--backbone_lr", type=float, default=3e-5)
    parser.add_argument("--head_lr", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--output_dir", type=str, default="./runs")
    parser.add_argument("--cache_dir", type=str, default="./cache")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--no_amp", action="store_true", help="Disable automatic mixed precision.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    datasets_by_split, tokenizer = load_all_splits(
        model_name=args.model_name,
        max_len=args.max_len,
        cache_dir=args.cache_dir,
        dataset_name=args.dataset,
    )

    for seed in args.seeds:
        try:
            train_single_seed(
                seed=seed,
                args=args,
                datasets_by_split=datasets_by_split,
                pad_token_id=tokenizer.pad_token_id,
                device=device,
            )
        finally:
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
