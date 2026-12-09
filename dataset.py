"""NER dataset loading (FUNSD+ with 2D layout), 3D coordinates, and caching."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Literal

import torch
from datasets import ClassLabel, Features, Sequence, Value, load_dataset
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoTokenizer, PreTrainedTokenizerBase


DEFAULT_MODEL_NAME = "answerdotai/ModernBERT-base"
SUPPORTED_DATASETS = ("funsd_plus",)
FUNSD_LABELS = [
    "O",
    "B-HEADER",
    "I-HEADER",
    "B-QUESTION",
    "I-QUESTION",
    "B-ANSWER",
    "I-ANSWER",
]
FUNSD_VAL_RATIO = 0.15
FUNSD_SPLIT_SEED = 42


def _convert_funsd_plus_example(example: dict[str, Any]) -> dict[str, Any]:
    """Normalize FUNSD+ pixel bboxes to [0..1000] and convert entity labels to IOB2 ner_tags."""
    image = example["image"]
    width, height = image.size
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions for FUNSD+ example: {(width, height)}")

    scale_x = 1000.0 / float(width)
    scale_y = 1000.0 / float(height)
    norm_bboxes = [
        [
            float(x0) * scale_x,
            float(y0) * scale_y,
            float(x1) * scale_x,
            float(y1) * scale_y,
        ]
        for x0, y0, x1, y1 in example["bboxes"]
    ]

    raw_labels = example["labels"]
    ner_tags = [0] * len(raw_labels)
    grouped_words = example.get("grouped_words") or [[i] for i in range(len(raw_labels))]
    covered: set[int] = set()
    for group in grouped_words:
        prev_lbl = 0
        for idx in group:
            if idx < 0 or idx >= len(raw_labels):
                continue
            covered.add(idx)
            lbl = int(raw_labels[idx])
            if lbl <= 0:
                ner_tags[idx] = 0
                prev_lbl = 0
            elif lbl != prev_lbl:
                ner_tags[idx] = 2 * lbl - 1
                prev_lbl = lbl
            else:
                ner_tags[idx] = 2 * lbl
    for idx, raw_lbl in enumerate(raw_labels):
        if idx not in covered:
            lbl = int(raw_lbl)
            ner_tags[idx] = (2 * lbl - 1) if lbl > 0 else 0

    return {
        "words": example["words"],
        "bboxes": norm_bboxes,
        "ner_tags": ner_tags,
    }


def load_funsd_plus_dataset():
    """Load konfuzio/funsd_plus, normalize pixel boxes & IOB2 tags, and carve a deterministic val split."""
    raw = load_dataset("konfuzio/funsd_plus")
    funsd_plus_features = Features(
        {
            "words": Sequence(Value("string")),
            "bboxes": Sequence(Sequence(Value("float64"))),
            "ner_tags": Sequence(ClassLabel(names=FUNSD_LABELS)),
        }
    )
    for split_name in list(raw.keys()):
        remove_cols = [
            col
            for col in raw[split_name].column_names
            if col not in ("words", "bboxes", "ner_tags")
        ]
        raw[split_name] = raw[split_name].map(
            _convert_funsd_plus_example,
            remove_columns=remove_cols,
            features=funsd_plus_features,
            desc=f"Preparing funsd_plus/{split_name}",
        )

    if "validation" in raw:
        return {
            "train": raw["train"],
            "validation": raw["validation"],
            "test": raw["test"],
        }
    train_val = raw["train"].train_test_split(test_size=FUNSD_VAL_RATIO, seed=FUNSD_SPLIT_SEED)
    return {
        "train": train_val["train"],
        "validation": train_val["test"],
        "test": raw["test"],
    }


def _compute_funsd_coords(bboxes: list[list[float | int]]) -> tuple[list[float], list[float]]:
    """Convert FUNSD [x0, y0, x1, y1] (0..1000) boxes to scaled [0..100] center coordinates."""
    x_centers: list[float] = []
    y_centers: list[float] = []
    for x0, y0, x1, y1 in bboxes:
        x_centers.append(((float(x0) + float(x1)) * 0.5) / 10.0)
        y_centers.append(((float(y0) + float(y1)) * 0.5) / 10.0)
    return x_centers, y_centers


def build_subword_example(
    words: list[str],
    ner_tags: list[int],
    word_x_coords: list[float],
    word_y_coords: list[float],
    tokenizer: PreTrainedTokenizerBase,
    max_len: int,
) -> dict[str, torch.Tensor]:
    """Tokenize words into subwords and align 3D layout coordinates and NER labels."""
    encoding = tokenizer(
        words,
        is_split_into_words=True,
        truncation=True,
        max_length=max_len,
    )
    input_ids: list[int] = encoding["input_ids"]
    attention_mask: list[int] = encoding["attention_mask"]
    word_ids = encoding.word_ids(batch_index=0)

    coords: list[list[float]] = []
    labels: list[int] = []
    prev_word_idx: int | None = None

    for subword_idx, word_idx in enumerate(word_ids):
        if word_idx is None:
            # <s> at index 0 -> pos_linear = 0.0; </s> at end -> pos_linear = float(subword_idx)
            pos_linear = 0.0 if subword_idx == 0 else float(subword_idx)
            coords.append([pos_linear, 0.0, 0.0])
            labels.append(-100)
        else:
            coords.append(
                [
                    float(subword_idx),  # 1-indexed subword position
                    word_x_coords[word_idx],
                    word_y_coords[word_idx],
                ]
            )
            if word_idx != prev_word_idx:
                labels.append(int(ner_tags[word_idx]))
            else:
                labels.append(-100)
            prev_word_idx = word_idx

    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "coords": torch.tensor(coords, dtype=torch.float32),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


class NERLayoutDataset(Dataset):
    """PyTorch Dataset holding subword tokens, labels, and 3D layout coordinates."""

    def __init__(self, examples: list[dict[str, torch.Tensor]], label_names: list[str]):
        self.examples = examples
        self.label_names = label_names

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return self.examples[idx]


def make_collate_fn(pad_token_id: int):
    """Create a dynamic-padding collate_fn preserving [0.0, 0.0, 0.0] coords and -100 labels on pad."""

    def collate_fn(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        max_seq_len = max(item["input_ids"].size(0) for item in batch)
        batch_size = len(batch)

        input_ids = torch.full((batch_size, max_seq_len), pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((batch_size, max_seq_len), dtype=torch.long)
        coords = torch.zeros((batch_size, max_seq_len, 3), dtype=torch.float32)
        labels = torch.full((batch_size, max_seq_len), -100, dtype=torch.long)

        for i, item in enumerate(batch):
            seq_len = item["input_ids"].size(0)
            input_ids[i, :seq_len] = item["input_ids"]
            attention_mask[i, :seq_len] = item["attention_mask"]
            coords[i, :seq_len] = item["coords"]
            labels[i, :seq_len] = item["labels"]

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "coords": coords,
            "labels": labels,
        }

    return collate_fn


def _cache_file_path(
    cache_dir: Path,
    model_name: str,
    max_len: int,
    split: str,
    dataset_name: str = "funsd_plus",
) -> Path:
    model_hash = hashlib.md5(model_name.encode("utf-8")).hexdigest()[:8]
    safe_name = model_name.replace("/", "_")
    variant = f"val{FUNSD_VAL_RATIO}_seed{FUNSD_SPLIT_SEED}"
    return cache_dir / f"{dataset_name}_{safe_name}_{model_hash}_{variant}_len{max_len}_{split}.pt"


def _load_raw_dataset(dataset_name: str):
    if dataset_name == "funsd_plus":
        return load_funsd_plus_dataset()
    raise ValueError(f"Unsupported dataset '{dataset_name}'. Expected one of {SUPPORTED_DATASETS}.")


def load_or_build_split(
    split: str,
    model_name: str = DEFAULT_MODEL_NAME,
    max_len: int = 128,
    cache_dir: str | Path = "./cache",
    raw_dataset: Any | None = None,
    tokenizer: PreTrainedTokenizerBase | None = None,
    dataset_name: Literal["funsd_plus"] = "funsd_plus",
) -> tuple[NERLayoutDataset, PreTrainedTokenizerBase]:
    """Load a cached dataset split or extract 3D coordinates, tokenize, align, and cache it."""
    if dataset_name not in SUPPORTED_DATASETS:
        raise ValueError(f"Unsupported dataset '{dataset_name}'. Expected one of {SUPPORTED_DATASETS}.")

    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    split_cache = _cache_file_path(
        cache_path,
        model_name,
        max_len,
        split,
        dataset_name=dataset_name,
    )

    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(model_name)

    if split_cache.exists():
        payload = torch.load(split_cache, map_location="cpu", weights_only=False)
        return NERLayoutDataset(payload["examples"], payload["label_names"]), tokenizer

    if raw_dataset is None:
        raw_dataset = _load_raw_dataset(dataset_name)

    split_data = raw_dataset[split]
    ner_feature = split_data.features.get("ner_tags")
    if ner_feature is not None and hasattr(ner_feature, "feature") and hasattr(ner_feature.feature, "names"):
        label_names = list(ner_feature.feature.names)
    else:
        label_names = list(FUNSD_LABELS)

    sentences = list(split_data["words"])
    ner_tags_list = list(split_data["ner_tags"])
    coord1_list: list[list[float]] = []
    coord2_list: list[list[float]] = []
    for bboxes in split_data["bboxes"]:
        xc, yc = _compute_funsd_coords(bboxes)
        coord1_list.append(xc)
        coord2_list.append(yc)

    examples: list[dict[str, torch.Tensor]] = []
    for words, ner_tags, c1, c2 in tqdm(
        zip(sentences, ner_tags_list, coord1_list, coord2_list),
        total=len(sentences),
        desc=f"Tokenizing & aligning {dataset_name}/{split}",
        leave=False,
    ):
        examples.append(
            build_subword_example(
                words=words,
                ner_tags=ner_tags,
                word_x_coords=c1,
                word_y_coords=c2,
                tokenizer=tokenizer,
                max_len=max_len,
            )
        )

    torch.save({"examples": examples, "label_names": label_names}, split_cache)
    return NERLayoutDataset(examples, label_names), tokenizer


def load_all_splits(
    model_name: str = DEFAULT_MODEL_NAME,
    max_len: int = 128,
    cache_dir: str | Path = "./cache",
    dataset_name: Literal["funsd_plus"] = "funsd_plus",
) -> tuple[dict[str, NERLayoutDataset], PreTrainedTokenizerBase]:
    """Load train, validation, and test splits with disk caching."""
    if dataset_name not in SUPPORTED_DATASETS:
        raise ValueError(f"Unsupported dataset '{dataset_name}'. Expected one of {SUPPORTED_DATASETS}.")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    cache_path = Path(cache_dir)
    splits = ("train", "validation", "test")

    # Only load raw HF dataset if at least one split is not yet cached
    missing = [
        s
        for s in splits
        if not _cache_file_path(
            cache_path,
            model_name,
            max_len,
            s,
            dataset_name=dataset_name,
        ).exists()
    ]
    raw_dataset = _load_raw_dataset(dataset_name) if missing else None

    datasets_by_split: dict[str, NERLayoutDataset] = {}
    for split in splits:
        ds, tokenizer = load_or_build_split(
            split=split,
            model_name=model_name,
            max_len=max_len,
            cache_dir=cache_dir,
            raw_dataset=raw_dataset,
            tokenizer=tokenizer,
            dataset_name=dataset_name,
        )
        datasets_by_split[split] = ds

    return datasets_by_split, tokenizer


def create_dataloader(
    dataset: NERLayoutDataset,
    pad_token_id: int,
    batch_size: int = 32,
    shuffle: bool = False,
    num_workers: int = 0,
) -> DataLoader:
    """Create a DataLoader with dynamic batch padding for 3D layout NER examples."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=make_collate_fn(pad_token_id),
        pin_memory=torch.cuda.is_available(),
    )
