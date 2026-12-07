"""NER dataset loading (CoNLL-2003 with spaCy syntax, FUNSD/FUNSD+ with 2D layout), 3D coordinates, and caching."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Literal

import spacy
import torch
from datasets import ClassLabel, Features, Sequence, Value, load_dataset
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoTokenizer, PreTrainedTokenizerBase

# Defines datasets and modernBERT model source.
DEFAULT_MODEL_NAME = "answerdotai/ModernBERT-base"
SUPPORTED_DATASETS = ("conll2003", "funsd", "funsd_plus")
# Set labels for CoNLL-2003 dataset
CONLL_LABELS = [
    "O",
    "B-PER",
    "I-PER",
    "B-ORG",
    "I-ORG",
    "B-LOC",
    "I-LOC",
    "B-MISC",
    "I-MISC",
]
# Set labels for FUNSD and FUNSD+ dataset
FUNSD_LABELS = [
    "O",
    "B-HEADER",
    "I-HEADER",
    "B-QUESTION",
    "I-QUESTION",
    "B-ANSWER",
    "I-ANSWER",
]
# Add ratio for FUNSD validation set since a validation set is not included by default
FUNSD_VAL_RATIO = 0.15
FUNSD_SPLIT_SEED = 42


# Does the CoNLL-2003 dataset fomr Hugging face with a fall back script if needed.
# TODO: Remove this dataset since we're not using it in our report.
def load_conll2003_dataset():
    """Load eriktks/conll2003 across both legacy script-based and Parquet-backed datasets."""
    try:
        return load_dataset("eriktks/conll2003")
    except RuntimeError:
        return load_dataset("eriktks/conll2003", revision="refs/convert/parquet")

# Load the FUNSD dataset and drop the image column. This column is not needed since we are only processing text.
# This step also creates the validation set from the training set.
def load_funsd_dataset():
    """Load nielsr/funsd without image decoding and carve a deterministic validation split from train."""
    raw = load_dataset("nielsr/funsd")
    raw = raw.remove_columns([col for col in raw["train"].column_names if col == "image"])
    train_val = raw["train"].train_test_split(test_size=FUNSD_VAL_RATIO, seed=FUNSD_SPLIT_SEED)
    return {
        "train": train_val["train"],
        "validation": train_val["test"],
        "test": raw["test"],
    }

# This function is used to convert the FUNSD+ dataset bounding boxes to standard coordinates as well as
# converts the 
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


# Load the FUNSD+ dataset, normalize the boudning boxes, construct the IOB2 tags, and create the validation split.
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

# Scales FUNSD box coordinates to be in a range of values which is closer to those of the 1D linear token positions.
def _compute_funsd_coords(bboxes: list[list[float | int]]) -> tuple[list[float], list[float]]:
    """Convert FUNSD [x0, y0, x1, y1] (0..1000) boxes to scaled [0..100] center coordinates."""
    x_centers: list[float] = []
    y_centers: list[float] = []
    for x0, y0, x1, y1 in bboxes:
        x_centers.append(((float(x0) + float(x1)) * 0.5) / 10.0)
        y_centers.append(((float(y0) + float(y1)) * 0.5) / 10.0)
    return x_centers, y_centers

    """START OF CoNLL-2003 DATALOADER | NOT USED IN THE FINAL PROJECT
    """


def _compute_doc_syntax(doc: spacy.tokens.Doc) -> tuple[list[float], list[float]]:
    """Compute dependency tree depth and signed head distance for each word in a spaCy Doc."""
    depths: list[float] = []
    head_dists: list[float] = []

    for token in doc:
        depth = 0
        curr = token
        visited: set[int] = set()
        while curr.head != curr and curr.i not in visited:
            visited.add(curr.i)
            depth += 1
            curr = curr.head
        depths.append(float(depth))
        head_dists.append(float(token.head.i - token.i))

    return depths, head_dists


def parse_sentences_with_spacy(
    sentences: list[list[str]],
    nlp: spacy.language.Language,
    batch_size: int = 256,
    desc: str = "Parsing syntax",
) -> tuple[list[list[float]], list[list[float]]]:
    """Parse pre-tokenized word lists via Doc(nlp.vocab, words=words) and nlp.pipeline."""
    all_depths: list[list[float]] = []
    all_head_dists: list[list[float]] = []

    for start in tqdm(range(0, len(sentences), batch_size), desc=desc, leave=False):
        batch_words = sentences[start : start + batch_size]
        docs = [spacy.tokens.Doc(nlp.vocab, words=words) for words in batch_words]
        for _name, proc in nlp.pipeline:
            if hasattr(proc, "pipe"):
                docs = list(proc.pipe(docs, batch_size=batch_size))
            else:
                docs = [proc(doc) for doc in docs]

        for doc in docs:
            depths, head_dists = _compute_doc_syntax(doc)
            all_depths.append(depths)
            all_head_dists.append(head_dists)

    return all_depths, all_head_dists

# Implements the standard BERT protocol of aligning tags (and in this case bbox coords) to the word_idx instead of 
# subword_idx. This is because a complete word can be split into multiple tokens under BPE. So, instead of breaking NER tagging
# we simply track subword and word allignment and use the subword for linear positions, and word_idx for tags and 2D coords.
def build_subword_example(
    words: list[str],
    ner_tags: list[int],
    word_depths: list[float],
    word_head_dists: list[float],
    tokenizer: PreTrainedTokenizerBase,
    max_len: int,
) -> dict[str, torch.Tensor]:
    """Tokenize words into subwords and align 3D syntactic coordinates and NER labels."""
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
                    word_depths[word_idx],
                    word_head_dists[word_idx],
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

# Not used
class CoNLL3DSyntaxDataset(Dataset):
    """PyTorch Dataset holding CoNLL-2003 subword tokens, labels, and 3D syntactic coordinates."""

    def __init__(self, examples: list[dict[str, torch.Tensor]], label_names: list[str]):
        self.examples = examples
        self.label_names = label_names

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return self.examples[idx]

# Pad each batch to the same size. Standard Practice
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

        """The following functions are used for saving the dataset. These are not part of the final project results.
        """

def _cache_file_path(
    cache_dir: Path,
    model_name: str,
    max_len: int,
    split: str,
    dataset_name: str = "conll2003",
    spacy_model: str = "en_core_web_sm",
) -> Path:
    model_hash = hashlib.md5(model_name.encode("utf-8")).hexdigest()[:8]
    safe_name = model_name.replace("/", "_")
    if dataset_name in ("funsd", "funsd_plus"):
        variant = f"val{FUNSD_VAL_RATIO}_seed{FUNSD_SPLIT_SEED}"
    else:
        variant = spacy_model.replace("/", "_")
    return cache_dir / f"{dataset_name}_{safe_name}_{model_hash}_{variant}_len{max_len}_{split}.pt"


def _load_raw_dataset(dataset_name: str):
    if dataset_name == "conll2003":
        return load_conll2003_dataset()
    if dataset_name == "funsd":
        return load_funsd_dataset()
    if dataset_name == "funsd_plus":
        return load_funsd_plus_dataset()
    raise ValueError(f"Unsupported dataset '{dataset_name}'. Expected one of {SUPPORTED_DATASETS}.")


def _load_spacy_if_needed(spacy_model: str, nlp: spacy.language.Language | None):
    if nlp is not None:
        return nlp
    try:
        return spacy.load(spacy_model)
    except OSError as exc:
        raise RuntimeError(
            f"spaCy model '{spacy_model}' is not installed. "
            f"Install it with: python -m spacy download {spacy_model}"
        ) from exc


def load_or_build_split(
    split: str,
    model_name: str = DEFAULT_MODEL_NAME,
    max_len: int = 128,
    cache_dir: str | Path = "./cache",
    spacy_model: str = "en_core_web_sm",
    raw_dataset: Any | None = None,
    tokenizer: PreTrainedTokenizerBase | None = None,
    nlp: spacy.language.Language | None = None,
    dataset_name: Literal["conll2003", "funsd", "funsd_plus"] = "conll2003",
) -> tuple[CoNLL3DSyntaxDataset, PreTrainedTokenizerBase]:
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
        spacy_model=spacy_model,
    )

    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(model_name)

    if split_cache.exists():
        payload = torch.load(split_cache, map_location="cpu", weights_only=False)
        return CoNLL3DSyntaxDataset(payload["examples"], payload["label_names"]), tokenizer

    if raw_dataset is None:
        raw_dataset = _load_raw_dataset(dataset_name)

    split_data = raw_dataset[split]
    default_labels = FUNSD_LABELS if dataset_name in ("funsd", "funsd_plus") else CONLL_LABELS
    ner_feature = split_data.features.get("ner_tags")
    if ner_feature is not None and hasattr(ner_feature, "feature") and hasattr(ner_feature.feature, "names"):
        label_names = list(ner_feature.feature.names)
    else:
        label_names = list(default_labels)

    if dataset_name == "conll2003":
        nlp = _load_spacy_if_needed(spacy_model, nlp)
        sentences = list(split_data["tokens"])
        ner_tags_list = list(split_data["ner_tags"])
        coord1_list, coord2_list = parse_sentences_with_spacy(
            sentences, nlp, desc=f"Parsing {split} with {spacy_model}"
        )
    else:
        sentences = list(split_data["words"])
        ner_tags_list = list(split_data["ner_tags"])
        coord1_list = []
        coord2_list = []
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
                word_depths=c1,
                word_head_dists=c2,
                tokenizer=tokenizer,
                max_len=max_len,
            )
        )

    torch.save({"examples": examples, "label_names": label_names}, split_cache)
    return CoNLL3DSyntaxDataset(examples, label_names), tokenizer


def load_all_splits(
    model_name: str = DEFAULT_MODEL_NAME,
    max_len: int = 128,
    cache_dir: str | Path = "./cache",
    spacy_model: str = "en_core_web_sm",
    dataset_name: Literal["conll2003", "funsd", "funsd_plus"] = "conll2003",
) -> tuple[dict[str, CoNLL3DSyntaxDataset], PreTrainedTokenizerBase]:
    """Load train, validation, and test splits with disk caching."""
    if dataset_name not in SUPPORTED_DATASETS:
        raise ValueError(f"Unsupported dataset '{dataset_name}'. Expected one of {SUPPORTED_DATASETS}.")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    cache_path = Path(cache_dir)
    splits = ("train", "validation", "test")

    # Only load raw HF dataset (and spaCy for CoNLL) if at least one split is not yet cached
    missing = [
        s
        for s in splits
        if not _cache_file_path(
            cache_path,
            model_name,
            max_len,
            s,
            dataset_name=dataset_name,
            spacy_model=spacy_model,
        ).exists()
    ]
    raw_dataset = _load_raw_dataset(dataset_name) if missing else None
    nlp = _load_spacy_if_needed(spacy_model, None) if (missing and dataset_name == "conll2003") else None

    datasets_by_split: dict[str, CoNLL3DSyntaxDataset] = {}
    for split in splits:
        ds, tokenizer = load_or_build_split(
            split=split,
            model_name=model_name,
            max_len=max_len,
            cache_dir=cache_dir,
            spacy_model=spacy_model,
            raw_dataset=raw_dataset,
            tokenizer=tokenizer,
            nlp=nlp,
            dataset_name=dataset_name,
        )
        datasets_by_split[split] = ds

    return datasets_by_split, tokenizer

# Use GPU for loading dataset.
def create_dataloader(
    dataset: CoNLL3DSyntaxDataset,
    pad_token_id: int,
    batch_size: int = 32,
    shuffle: bool = False,
    num_workers: int = 0,
) -> DataLoader:
    """Create a DataLoader with dynamic batch padding for 3D syntactic CoNLL-2003 examples."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=make_collate_fn(pad_token_id),
        pin_memory=torch.cuda.is_available(),
    )
