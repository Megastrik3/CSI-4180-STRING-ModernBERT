"""Standalone evaluation script and shared seqeval evaluation utilities."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
from seqeval.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from tqdm import tqdm

from dataset import SUPPORTED_DATASETS, create_dataloader, load_or_build_split
from string_modernbert import COORDS_MODEL_TYPES, build_model


DEFAULT_ENTITY_TYPES = ("HEADER", "QUESTION", "ANSWER")


def extract_entity_types(label_names: list[str]) -> tuple[str, ...]:
    """Infer ordered entity class names from IOB2 label names."""
    seen: list[str] = []
    for lbl in label_names:
        if "-" in lbl:
            ent = lbl.split("-", 1)[1]
            if ent not in seen:
                seen.append(ent)
    return tuple(seen) if seen else DEFAULT_ENTITY_TYPES


def get_amp_dtype(device: torch.device) -> torch.dtype | None:
    """Select the optimal AMP dtype for the active device."""
    if device.type != "cuda":
        return None
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def forward_batch(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    model_type: str,
    device: torch.device,
):
    """Run a single forward pass for either baseline or 3D Cayley-STRING ModernBERT."""
    input_ids = batch["input_ids"].to(device, non_blocking=True)
    attention_mask = batch["attention_mask"].to(device, non_blocking=True)
    labels = batch["labels"].to(device, non_blocking=True)

    kwargs: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }
    if model_type in COORDS_MODEL_TYPES:
        kwargs["coords"] = batch["coords"].to(device, non_blocking=True)

    return model(**kwargs)


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    label_names: list[str],
    device: torch.device,
    model_type: str,
    use_amp: bool = True,
    desc: str = "Evaluating",
) -> dict[str, Any]:
    """Evaluate a token classification model and return loss, seqeval metrics, and throughput."""
    model.eval()
    amp_dtype = get_amp_dtype(device) if use_amp else None
    amp_enabled = amp_dtype is not None

    total_loss = 0.0
    num_samples = 0

    all_true_tags: list[list[str]] = []
    all_pred_tags: list[list[str]] = []

    if device.type == "cuda":
        torch.cuda.synchronize()
    start_time = time.perf_counter()

    for batch in tqdm(dataloader, desc=desc, leave=False):
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            outputs = forward_batch(model, batch, model_type=model_type, device=device)

        batch_size_cur = batch["input_ids"].size(0)
        total_loss += float(outputs.loss.item()) * batch_size_cur
        num_samples += batch_size_cur

        preds = outputs.logits.argmax(dim=-1).cpu().tolist()
        golds = batch["labels"].cpu().tolist()

        for pred_seq, gold_seq in zip(preds, golds):
            sent_true: list[str] = []
            sent_pred: list[str] = []
            for p_id, g_id in zip(pred_seq, gold_seq):
                if g_id == -100:
                    continue
                sent_true.append(label_names[g_id])
                sent_pred.append(label_names[p_id])
            all_true_tags.append(sent_true)
            all_pred_tags.append(sent_pred)

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = max(time.perf_counter() - start_time, 1e-9)

    precision = float(precision_score(all_true_tags, all_pred_tags, zero_division=0))
    recall = float(recall_score(all_true_tags, all_pred_tags, zero_division=0))
    micro_f1 = float(f1_score(all_true_tags, all_pred_tags, zero_division=0))

    report_dict = classification_report(
        all_true_tags, all_pred_tags, output_dict=True, zero_division=0
    )
    report_text = classification_report(
        all_true_tags, all_pred_tags, digits=4, zero_division=0
    )

    per_entity: dict[str, dict[str, float | int]] = {}
    for ent in extract_entity_types(label_names):
        ent_stats = report_dict.get(ent, {})
        per_entity[ent] = {
            "precision": float(ent_stats.get("precision", 0.0)),
            "recall": float(ent_stats.get("recall", 0.0)),
            "f1": float(ent_stats.get("f1-score", 0.0)),
            "support": int(ent_stats.get("support", 0)),
        }

    return {
        "loss": total_loss / max(num_samples, 1),
        "precision": precision,
        "recall": recall,
        "f1": micro_f1,
        "per_entity": per_entity,
        "report_text": report_text,
        "eval_samples_per_sec": num_samples / elapsed,
        "eval_time_sec": elapsed,
    }


def resolve_checkpoint_path(checkpoint_dir: str | Path) -> Path:
    """Resolve either a run directory containing best_model.pt or a direct .pt path."""
    path = Path(checkpoint_dir)
    if path.is_file():
        return path
    candidate = path / "best_model.pt"
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(f"Could not find checkpoint file at {path} or {candidate}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a saved ModernBERT NER checkpoint.")
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        required=True,
        help="Path to checkpoint directory (containing best_model.pt) or .pt file.",
    )
    parser.add_argument(
        "--split",
        type=str,
        choices=["validation", "test"],
        default="test",
        help="Dataset split to evaluate.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        choices=list(SUPPORTED_DATASETS),
        default=None,
        help="Dataset override (defaults to dataset stored in checkpoint, or 'funsd_plus').",
    )
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--cache_dir", type=str, default="./cache")
    parser.add_argument(
        "--output_json",
        type=str,
        default=None,
        help="Optional path to save evaluation JSON. Defaults to <checkpoint_dir>/eval_<split>.json.",
    )
    parser.add_argument("--no_amp", action="store_true", help="Disable AMP during evaluation.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ckpt_path = resolve_checkpoint_path(args.checkpoint_dir)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    model_type = ckpt["model_type"]
    model_name = ckpt["model_name"]
    dataset_name = args.dataset or ckpt.get("dataset_name", "funsd_plus")
    num_labels = int(ckpt["num_labels"])
    max_len = int(ckpt.get("max_len", 128))
    id2label = ckpt.get("id2label")
    label2id = ckpt.get("label2id")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(
        model_type=model_type,
        model_name=model_name,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)

    dataset, tokenizer = load_or_build_split(
        split=args.split,
        model_name=model_name,
        max_len=max_len,
        cache_dir=args.cache_dir,
        dataset_name=dataset_name,
    )
    dataloader = create_dataloader(
        dataset,
        pad_token_id=tokenizer.pad_token_id,
        batch_size=args.batch_size,
        shuffle=False,
    )

    metrics = evaluate_model(
        model=model,
        dataloader=dataloader,
        label_names=dataset.label_names,
        device=device,
        model_type=model_type,
        use_amp=not args.no_amp,
        desc=f"Evaluating ({args.split})",
    )

    print(f"\n=== Evaluation Results ({model_type} | split={args.split} | ckpt={ckpt_path}) ===")
    print(f"Loss:      {metrics['loss']:.4f}")
    print(f"Precision: {metrics['precision'] * 100:.2f}%")
    print(f"Recall:    {metrics['recall'] * 100:.2f}%")
    print(f"Micro-F1:  {metrics['f1'] * 100:.2f}%")
    print(f"Speed:     {metrics['eval_samples_per_sec']:.1f} samples/s")
    print("\nseqeval Classification Report:")
    print(metrics["report_text"])

    out_path = (
        Path(args.output_json)
        if args.output_json
        else ckpt_path.parent / f"eval_{args.split}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    serializable = {k: v for k, v in metrics.items()}
    serializable["checkpoint"] = str(ckpt_path)
    serializable["split"] = args.split
    serializable["model_type"] = model_type
    serializable["dataset_name"] = dataset_name
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2)
    print(f"Saved evaluation report to: {out_path}")


if __name__ == "__main__":
    main()
