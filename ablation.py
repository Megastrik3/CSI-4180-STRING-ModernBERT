from __future__ import annotations

import argparse
from pathlib import Path
import torch

from dataset import create_dataloader, load_all_splits
from evaluate import evaluate_model, forward_batch, get_amp_dtype
from string_modernbert import build_model
from train import build_optimizer_and_counts, set_seed


def apply_coords_ablation(coords: torch.Tensor, mode: str) -> torch.Tensor:
    """Mask coordinate channels [B, N, 3] to isolate positional vs. syntax/layout signals."""
    out = coords.clone()
    if mode == "none":
        return out
    if mode == "pos_only":
        # Keep channel 0 (pos_linear), zero out channels 1 & 2 (syntax or 2D layout)
        out[:, :, 1:] = 0.0
    elif mode == "no_pos":
        # Zero out channel 0 (pos_linear), keep channels 1 & 2
        out[:, :, 0] = 0.0
    elif mode == "coord1_only":
        out[:, :, 0] = 0.0
        out[:, :, 2] = 0.0
    elif mode == "coord2_only":
        out[:, :, 0] = 0.0
        out[:, :, 1] = 0.0
    else:
        raise ValueError(f"Unknown coord ablation mode: {mode}")
    return out


def set_cayley_freeze(model: torch.nn.Module, freeze_a: bool) -> None:
    """Optionally freeze skew-symmetric generator A so P remains identity during training."""
    if not freeze_a:
        return
    for name, param in model.named_parameters():
        if name.endswith(".A"):
            param.requires_grad = False


def main() -> None:
    parser = argparse.ArgumentParser(description="Controlled ablations for Cayley-STRING ModernBERT.")
    parser.add_argument("--model_type", choices=["string", "string_per_head"], default="string")
    parser.add_argument("--dataset", choices=["conll2003", "funsd"], default="conll2003")
    parser.add_argument(
        "--coord_ablation",
        choices=["none", "pos_only", "no_pos", "coord1_only", "coord2_only"],
        default="none",
    )
    parser.add_argument("--freeze_cayley_a", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_len", type=int, default=128)
    parser.add_argument("--backbone_lr", type=float, default=3e-5)
    parser.add_argument("--head_lr", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--output_dir", type=str, default="./runs_ablation")
    parser.add_argument("--cache_dir", type=str, default="./cache")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    datasets_by_split, tokenizer = load_all_splits(
        max_len=args.max_len,
        cache_dir=args.cache_dir,
        dataset_name=args.dataset,
    )
    label_names = datasets_by_split["train"].label_names
    num_labels = len(label_names)
    id2label = {i: lbl for i, lbl in enumerate(label_names)}
    label2id = {lbl: i for i, lbl in enumerate(label_names)}

    train_loader = create_dataloader(
        datasets_by_split["train"],
        pad_token_id=tokenizer.pad_token_id,
        batch_size=args.batch_size,
        shuffle=True,
    )
    val_loader = create_dataloader(
        datasets_by_split["validation"],
        pad_token_id=tokenizer.pad_token_id,
        batch_size=args.batch_size,
        shuffle=False,
    )

    model = build_model(
        model_type=args.model_type,
        model_name="answerdotai/ModernBERT-base",
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
    )
    set_cayley_freeze(model, freeze_a=args.freeze_cayley_a)
    model.to(device)

    optimizer, stats = build_optimizer_and_counts(
        model=model,
        model_type=args.model_type,
        backbone_lr=args.backbone_lr,
        head_lr=args.head_lr,
        weight_decay=args.weight_decay,
    )

    amp_dtype = get_amp_dtype(device)
    amp_enabled = amp_dtype is not None
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    print(f"Running ablation={args.coord_ablation} | freeze_A={args.freeze_cayley_a} | params={stats}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            batch = dict(batch)
            batch["coords"] = apply_coords_ablation(batch["coords"], args.coord_ablation)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                outputs = forward_batch(model, batch, model_type=args.model_type, device=device)
                loss = outputs.loss
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.item())

        val_metrics = evaluate_model(
            model=model,
            dataloader=val_loader,
            label_names=label_names,
            device=device,
            model_type=args.model_type,
            use_amp=amp_enabled,
            desc=f"Val Epoch {epoch}",
        )
        print(
            f"Epoch {epoch}/{args.epochs} | train_loss={total_loss/len(train_loader):.4f} "
            f"| val_F1={val_metrics['f1']*100:.2f}"
        )

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    main()