# Codebase Audit: `evaluate.py`

**File:** `evaluate.py` (270 lines)  
**Role in Pipeline:** Shared inference and `seqeval` entity-level scoring utilities (imported by `train.py`), plus a standalone CLI to re-evaluate any saved `best_model.pt` checkpoint on `validation` or `test` splits.

---

## 1. Shared Inference & `seqeval` Entity-Level Scoring (Lines 1–148)

### Device & Forward Utilities (Lines 27–64)
- **`extract_entity_types(label_names)`:** Dynamically strips `B-`/`I-` prefixes from IOB2 tags so scoring works automatically across `conll2003` (`PER, ORG, LOC, MISC`) and `funsd`/`funsd_plus` (`HEADER, QUESTION, ANSWER`).
- **`get_amp_dtype(device)`:** Selects `torch.bfloat16` if supported on CUDA, else `torch.float16` on CUDA, else `None` (`fp32`) on CPU.
- **`forward_batch(model, batch, model_type, device)`:** Moves `input_ids`, `attention_mask`, and `labels` to `device` with `non_blocking=True` (pairing with `pin_memory=True`), and passes `coords` **only** when `model_type in COORDS_MODEL_TYPES` (all variants except 1D `baseline`).

### `evaluate_model()` (Lines 67–148)
Decorated with `@torch.no_grad()` and sets `model.eval()`:
1. **Loss & Throughput:** Computes sample-weighted average cross-entropy loss across batches and synchronized GPU throughput (`eval_samples_per_sec` via `torch.cuda.synchronize()` + `time.perf_counter()`).
2. **Word-Level IOB2 Reconstruction (Lines 100–112):** Takes `outputs.logits.argmax(dim=-1)` and skips every token whose gold label is `-100` (`[CLS]`, `[SEP]`, `<pad>`, and non-initial BPE subwords), converting remaining IDs back to IOB2 tag strings.
3. **Strict Span-Level NER Metrics via `seqeval` (Lines 118–137):**
   - Computes Precision, Recall, overall **Micro-F1**, and per-entity F1/precision/recall/support (`zero_division=0`).
   - **Why `seqeval` Micro-F1?** Unlike token accuracy (dominated by `"O"` tags), `seqeval` decodes full multi-word spans and requires **exact span boundaries AND exact entity type** to count a True Positive:
     $$P = \frac{\text{TP}}{\text{TP} + \text{FP}}, \qquad R = \frac{\text{TP}}{\text{TP} + \text{FN}}, \qquad \text{Micro-F1} = \frac{2PR}{P + R}$$

---

## 2. Standalone Checkpoint Evaluation CLI (Lines 151–270)

- **`resolve_checkpoint_path()`:** Accepts either a `.pt` file path or a run directory containing `best_model.pt`.
- **Self-Contained Reconstruction (`main`, Lines 196–267):** Reads `model_type`, `model_name`, `dataset_name`, `num_labels`, `max_len`, `id2label`, and `label2id` from `best_model.pt`, rebuilds the exact patched architecture via `build_model(...)`, loads `model_state_dict`, reuses the cached split via `load_or_build_split(...)`, runs `evaluate_model(...)`, prints the full `seqeval` report, and saves `eval_<split>.json`.
