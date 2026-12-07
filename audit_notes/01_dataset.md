# Codebase Audit: `dataset.py`

**File:** `dataset.py` (486 lines)  
**Role in Pipeline:** Data ingestion, 3D coordinate extraction (syntactic or 2D spatial), BPE subword & IOB2 label alignment, dynamic batch padding, and deterministic disk caching.

---

## 1. Constants & Raw Dataset Ingestion (Lines 1–148)

### Supported Datasets & Label Schemas (Lines 17–40)
- `SUPPORTED_DATASETS = ("conll2003", "funsd", "funsd_plus")`
- **`CONLL_LABELS` (9 classes):** `O`, `B/I-PER`, `B/I-ORG`, `B/I-LOC`, `B/I-MISC`.
- **`FUNSD_LABELS` (7 classes):** `O`, `B/I-HEADER`, `B/I-QUESTION`, `B/I-ANSWER`.
- **Deterministic Validation Split:** `FUNSD_VAL_RATIO = 0.15`, `FUNSD_SPLIT_SEED = 42`. Because neither `nielsr/funsd` nor `konfuzio/funsd_plus` provides a validation split, a fixed 85/15 split is carved from `train` so every model variant and training seed is validated on the exact same examples.

### Dataset Loaders (Lines 43–147)
- **`load_conll2003_dataset()`:** Loads `eriktks/conll2003`, falling back to `revision="refs/convert/parquet"` for compatibility with newer Hugging Face `datasets` versions that deprecated loading scripts.
- **`load_funsd_dataset()`:** Loads `nielsr/funsd`, drops the `image` column immediately (ModernBERT is text+coordinate only, and boxes are already normalized to `[0, 1000]`), and performs the deterministic 85/15 `train`/`validation` split.
- **`_convert_funsd_plus_example()` & `load_funsd_plus_dataset()`:** Standardizes `konfuzio/funsd_plus` to match `nielsr/funsd`:
  1. **Resolution-Invariant Box Normalization:** Reads raw image `(width, height)` and rescales pixel bounding boxes `[x0, y0, x1, y1]` to `[0, 1000]`:
     $$x' = x \cdot \frac{1000}{W}, \qquad y' = y \cdot \frac{1000}{H}$$
     Images are dropped afterward via `remove_columns`.
  2. **IOB2 Conversion from `grouped_words`:** Maps integer entity labels (`0=O, 1=HEADER, 2=QUESTION, 3=ANSWER`) to `FUNSD_LABELS` indices using:
     - First word of an entity span (`lbl != prev_lbl`): `2 * lbl - 1` (`B-`)
     - Continuation word in the same group (`lbl == prev_lbl`): `2 * lbl` (`I-`)
     - Resetting `prev_lbl = 0` at each group boundary prevents adjacent same-type form fields from merging into a single span. Any word not listed in `grouped_words` falls back to a single-word `B-` tag (or `O`).

---

## 2. 3D Coordinate Extraction (Lines 150–204)

Every token is embedded in $\mathbb{R}^3$:
- **FUNSD / FUNSD+:** $r_i = [\text{pos}_{\text{linear}},\, x_{\text{center}},\, y_{\text{center}}]^\top$
- **CoNLL-2003:** $r_i = [\text{pos}_{\text{linear}},\, \text{depth}_{\text{tree}},\, \text{head}_{\text{dist}}]^\top$

### 2D Spatial Layout Coordinates (`_compute_funsd_coords`, Lines 150–157)
Computes box centers from `[0, 1000]` boxes and divides by 10 to yield `[0, 100]`:
$$x_c = \frac{x_0 + x_1}{20}, \qquad y_c = \frac{y_0 + y_1}{20}$$
- **Why box centers?** RoPE/STRING attention depends only on relative coordinate differences $r_i - r_j$, so box centers encode translation-invariant 2D relative displacement $(\Delta x, \Delta y)$ between words.
- **Why scale to `[0, 100]`?** Prevents phase aliasing / rapid wrapping in $\phi_i = r_i^\top \Theta$, keeps spatial gradients on the same order of magnitude as `pos_linear`, and matches the `101` discrete bins (`0..100`) used by `baseline_2d`.

### Syntactic Dependency Coordinates (`_compute_doc_syntax` & `parse_sentences_with_spacy`, Lines 160–203)
- **`depth_tree`:** Hop count from `token` to syntactic root (`curr.head == curr`), with a `visited` set guarding against parser cycles.
- **`head_dist`:** Signed word-index offset `float(token.head.i - token.i)` (`0.0` for root, positive for right-attaching modifiers, negative for left-attaching dependents).
- **Word-Boundary Preservation:** Constructs `spacy.tokens.Doc(nlp.vocab, words=words)` directly and invokes `nlp.pipeline` components in batches of 256 (`proc.pipe(...)`), bypassing spaCy's tokenizer. This guarantees `len(doc) == len(words)` so syntactic coordinates remain strictly aligned with gold CoNLL-2003 `ner_tags`.

---

## 3. Subword Alignment, Dynamic Padding, & Caching (Lines 206–486)

### Subword & Label Alignment (`build_subword_example`, Lines 206–254)
- Tokenizes pre-split words via `tokenizer(words, is_split_into_words=True, truncation=True, max_length=max_len)` and inspects `encoding.word_ids(batch_index=0)`.
- **Coordinates (`coords`, `float32`, shape `[N, 3]`):**
  - `[CLS]` (index `0`, `word_idx is None`): `[0.0, 0.0, 0.0]`.
  - `[SEP]` (end, `word_idx is None`): `[float(subword_idx), 0.0, 0.0]`.
  - Content subwords: `[float(subword_idx), c1[word_idx], c2[word_idx]]`. All subwords of a word inherit the same auxiliary coordinates `(c1, c2)`, while `pos_linear` equals the exact subword index `0, 1, ..., N-1`.
  - **Mathematical motivation:** Keeping `pos_linear = float(subword_idx)` ensures that at step 0—when auxiliary frequencies $\Theta[1:] = \mathbf{0}$ and $P = I$—the 3D rotary phases match pretrained ModernBERT's 1D RoPE **identically**.
- **Labels (`labels`, `long`, shape `[N]`):**
  - First subword of each word (`word_idx != prev_word_idx`) receives `ner_tags[word_idx]`.
  - Special tokens and continuation subwords receive `-100` (ignored by PyTorch's `CrossEntropyLoss` and filtered out by `evaluate.py` prior to `seqeval`).

### Dataset Wrapper & Dynamic Padding (`CoNLL3DSyntaxDataset` & `make_collate_fn`, Lines 257–297)
- `CoNLL3DSyntaxDataset` is a simple in-memory `Dataset` holding `examples` and `label_names` (reused across all three datasets).
- `make_collate_fn(pad_token_id)` pads each batch dynamically to `max_seq_len` of that batch (rather than global `max_len`), saving significant compute on variable-length documents.
  - Pad values: `input_ids = pad_token_id`, `attention_mask = 0`, `coords = [0.0, 0.0, 0.0]`, `labels = -100`.

### Deterministic Disk Caching & DataLoader (Lines 300–486)
- **`_cache_file_path()`** encodes `dataset_name`, sanitized `model_name` + 8-char MD5 hash, split/spacy variant (`val0.15_seed42` or `en_core_web_sm`), `max_len`, and `split` into the `.pt` filename under `./cache/`.
- **`load_all_splits()` / `load_or_build_split()`** lazily load raw HF datasets (and `spaCy`) only if at least one split cache file is missing, reusing a single loaded dataset/tokenizer/parser across splits.
- **`create_dataloader()`** attaches `make_collate_fn(pad_token_id)` and enables `pin_memory=torch.cuda.is_available()`.
