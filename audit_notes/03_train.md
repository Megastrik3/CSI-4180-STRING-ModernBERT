# Codebase Audit: `train.py`

**File:** `train.py` (425 lines)  
**Role in Pipeline:** Multi-seed fine-tuning loop with reproducible seeding, decoupled AdamW parameter groups, cosine LR schedule with warmup, mixed precision (BF16/FP16 AMP), validation-F1 checkpointing, final test evaluation, and structured `metrics.json` logging.

---

## 1. Reproducibility & Decoupled AdamW Optimization (Lines 1–96)

### Seeding (`set_seed`, Lines 23–29 & DataLoader Generator, Lines 118–124)
- Seeds `random`, `numpy`, `torch`, and `torch.cuda.manual_seed_all(seed)`.
- Passes a dedicated `torch.Generator().manual_seed(seed)` to `train_loader`.
- **Why it matters:** Ensures every model variant on the same seed (e.g., `seed=42`) shares identical classifier-head initialization and identical minibatch ordering, making multi-model comparisons on matched seeds valid **paired** observations for paired $t$-tests.

### Decoupled AdamW Parameter Groups (`build_optimizer_and_counts`, Lines 32–95)
Splits trainable parameters into three groups:
1. **Backbone 2D+ weights** (`param.ndim >= 2`): `lr = backbone_lr` (`3e-5`), `weight_decay = 0.01` (prevents catastrophic forgetting while regularizing projection matrices).
2. **Backbone 1D weights** (`param.ndim < 2`, biases & LayerNorm scales): `lr = backbone_lr` (`3e-5`), `weight_decay = 0.0`.
3. **Newly added / task parameters** (`classifier.*`, `*.rotary_emb.*`, `spatial_emb.*`): `lr = head_lr` (`5e-4`), `weight_decay = 0.0`.
   - Higher LR (~16.7×) allows zero-initialized parameters (`A`, `frequencies[1:]`, `spatial_emb`) and the random NER head to move meaningfully during fine-tuning.
   - Zero weight decay prevents L2 shrinkage from pulling newly opened STRING frequencies/rotations back toward zero or shrinking pretrained `frequencies[0]`.

Also computes exact parameter counts (`total`, `trainable`, `backbone`, `head`, `string_rotary`, `spatial_emb`) stored in `metrics.json`.

---

## 2. Training Loop, AMP, Checkpointing, & Memory Management (Lines 98–425)

### Learning Rate Schedule & Mixed Precision (Lines 161–169)
- **Schedule:** `get_cosine_schedule_with_warmup` with linear warmup over the first `warmup_ratio` (default `10%`) of `total_steps = len(train_loader) * epochs`, followed by cosine decay to `0`.
- **AMP & `GradScaler`:** Uses `bfloat16` on Ampere+ GPUs (or `float16` on older GPUs). `GradScaler` is enabled **only** for `float16` because `bfloat16` shares `float32`'s exponent range and does not suffer gradient underflow.

### Inner Optimization Step (Lines 199–214)
1. `optimizer.zero_grad(set_to_none=True)`
2. Forward pass under `torch.amp.autocast(...)` via `forward_batch(...)`.
3. `scaler.scale(loss).backward()` → `scaler.unscale_(optimizer)` → `clip_grad_norm_(model.parameters(), max_norm=1.0)` (unscaling first ensures the clipping norm is measured on true gradient magnitudes).
4. Overflow-safe scheduler step:
   ```python
   scale_before = scaler.get_scale()
   scaler.step(optimizer)
   scaler.update()
   if scaler.get_scale() >= scale_before:
       scheduler.step()
   ```
   Prevents advancing the LR schedule if `fp16` overflowed and `scaler.step()` skipped the weight update.

### Timing, Validation Checkpointing, & Test Evaluation (Lines 190–350)
- **GPU Timing:** Calls `torch.cuda.synchronize()` before and after each epoch so `time.perf_counter()` captures true asynchronous CUDA kernel time for `train_samples_per_sec` and `train_tokens_per_sec` (real non-pad tokens via `attention_mask.sum()`).
- **Model Selection:** Evaluates on `val_loader` after each epoch; saves `best_model.pt` (weights + full reconstruction metadata) whenever `val_metrics["f1"] > best_val_f1`.
- **Test Isolation:** After training finishes, reloads `best_model.pt` and evaluates once on `test_loader`—so the test set never leaks into model selection.
- **Logging & Cleanup:** Writes `metrics.json` (hyperparameters, parameter counts, throughput, full epoch `history`, and `test_metrics`), then explicitly deletes GPU objects and calls `gc.collect()` + `torch.cuda.empty_cache()` between seeds.
