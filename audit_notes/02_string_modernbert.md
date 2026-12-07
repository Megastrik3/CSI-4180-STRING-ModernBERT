# Codebase Audit: `string_modernbert.py`

**File:** `string_modernbert.py` (422 lines)  
**Role in Pipeline:** Implements the 6-model ablation suite, `ModernBert2DSpatialEmbedding` (`baseline_2d`), `ModernBertCayleySTRING` (3D RoPE + Cayley orthogonal basis transform), custom SDPA attention forward, cycle-free model patching, and the unified `build_model()` factory.

---

## 1. The 6-Model Ablation Ladder & Helpers (Lines 1–85)

### Ablation Matrix (`MODEL_TYPES`, Lines 20–34)
| `model_type` | Coordinates | Position Mechanism | Learnable $P$? | Sharing | Scientific Control |
| :--- | :---: | :--- | :---: | :---: | :--- |
| `baseline` | 1D (`pos_linear`) | Standard 1D RoPE | No | Pretrained | Pure text ModernBERT-base |
| `baseline_2d` | 1D + 2D (`x, y`) | 1D RoPE + additive 2D embeddings | No | Input layer | LayoutLM-v1-style additive 2D baseline |
| `rope_3d` | 3D (`coords`) | 3D RoPE ($\Theta$ learned) | No ($P=I$) | Per-layer | Rotary 3D geometry vs. additive 2D |
| `rope_3d_per_head` | 3D (`coords`) | 3D RoPE ($\Theta_h$ learned) | No ($P=I$) | Per-head | Head-specific 3D frequency specialization |
| `string` | 3D (`coords`) | 3D Cayley-STRING ($P, \Theta$) | Yes | Per-layer | Isolates effect of Cayley orthogonal basis $P$ |
| `string_per_head` | 3D (`coords`) | 3D Cayley-STRING ($P_h, \Theta_h$) | Yes | Per-head | Per-head orthogonal basis $P_h$ + frequencies $\Theta_h$ |

### Key Helpers
- **`_NoOpRotaryEmbedding` (Lines 37–43):** Replaces top-level `model.model.rotary_emb` in 3D variants so `ModernBertModel.forward` skips unused 1D RoPE trig computations.
- **`ModernBert2DSpatialEmbedding` (Lines 46–69):** Discretizes scaled $(x_c, y_c) \in [0, 100]$ to integer bins `0..100` (`num_bins=101`) with a frozen zero pad bin at `101` (`padding_idx=101`, hence `num_bins + 1 = 102` rows) for `[CLS]`, `[SEP]`, and `<pad>`. Both `x_emb` and `y_emb` are **zero-initialized** so `baseline_2d` is identical to pretrained ModernBERT at step 0.
- **`_apply_per_head_rotary_pos_emb` (Lines 72–84):** Applies `[B, H, N, D]` per-head `(cos, sin)` to `q, k` in `fp32` via `(q * cos) + (rotate_half(q) * sin)`, implementing exact 2D planar rotations on dimension pairs $(k, k + D/2)$.

---

## 2. `ModernBertCayleySTRING` — Mathematics of 3D RoPE & Cayley Transform (Lines 87–163)

In ModernBERT-base: `hidden_size = 768`, `num_heads = 12`, `head_dim` $d = 64$, $d/2 = 32$ rotation planes.

### Parameters & Identity-Preserving Initialization (Lines 97–135)
- **`self.frequencies` ($\Theta$, `fp32` `nn.Parameter`):**
  - Layer-shared: `[3, 32]` (96 params/layer). Per-head: `[12, 3, 32]` (1,152 params/layer).
  - Row `0` (`pos_linear`) copies the layer's pretrained `inv_freq` ($\theta = 10{,}000$ local / $\theta = 160{,}000$ global). Rows `1:3` are initialized to `0.0`.
- **`self.A` (`fp32` `nn.Parameter`, only if `use_cayley=True`):**
  - Layer-shared: `[64, 64]` (4,096 params/layer). Per-head: `[12, 64, 64]` (49,152 params/layer).
  - Initialized to **all zeros** ($A = \mathbf{0}$).
- **Identity property at $t = 0$:** $A = \mathbf{0} \implies S = \mathbf{0} \implies P = I_d$, and $\Theta[1:] = \mathbf{0} \implies \text{coords} \cdot \Theta = \text{pos}_{\text{linear}} \cdot \text{inv\_freq}_{\text{pretrained}}$. Thus, step 0 is mathematically identical to pretrained ModernBERT-base.

### Cayley Transform (`compute_orthogonal_matrix`, Lines 136–141)
$$S = A - A^\top \quad (S^\top = -S), \qquad P = (I + S)^{-1}(I - S) = (I - S)(I + S)^{-1}$$
- **Guaranteed invertibility:** Real skew-symmetric $S$ has purely imaginary eigenvalues $i\omega$, so $I + S$ has eigenvalues $1 + i\omega \neq 0$ and is always nonsingular.
- **Guaranteed orthogonality ($P \in SO(d)$):** $P^\top P = (I - S)^{-1}(I + S)(I + S)^{-1}(I - S) = I$.
- Computed in `fp32` via `torch.linalg.solve(eye + S, eye - S)` for numerical stability under AMP.

### 3D Rotary Phases (`forward`, Lines 143–162)
Computes $\phi_{i, p} = r_i^\top \Theta_{:, p}$ via `einsum("bnc,cp->bnp", ...)` (or `"bnc,hcp->bhnp"` for per-head) in `fp32`, duplicates via `torch.cat((angles, angles), dim=-1)` to match `rotate_half`, and returns `(cos, sin)`.

Because $r_j^\top \Theta_{:, p} - r_i^\top \Theta_{:, p} = (r_j - r_i)^\top \Theta_{:, p}$ and both $R_{\text{3D}}$ and $P$ are orthogonal, attention scores preserve **exact 3D translation invariance**:
$$\big(R_{\text{3D}}(r_i)(q_i P)\big)^\top \big(R_{\text{3D}}(r_j)(k_j P)\big) = (q_i P)^\top R_{\text{3D}}(r_j - r_i)(k_j P)$$
capturing relative differences $(\Delta\text{pos}, \Delta x, \Delta y)$ (or syntactic differences) across all 32 planes in $O(Nd)$ time, with full SDPA/FlashAttention compatibility.

---

## 3. Custom SDPA Attention Forward, Cycle-Free Patching, & `build_model` (Lines 165–422)

### `_cayley_string_attention_forward` (Lines 165–230)
1. Reads `coords` from `kwargs` or `self._current_coords`.
2. Projects `hidden_states` through `self.Wqkv`, unbinds into `Q, K, V` of shape `[B, H, N, head_dim]`.
3. If `use_cayley=True`: computes $P$ in `fp32`, casts to `query_states.dtype`, and transforms $Q \leftarrow Q P$, $K \leftarrow K P$ (`V` is untouched).
4. Computes `(cos, sin) = self.rotary_emb(qkv, coords)` and applies 3D RoPE to `Q, K`.
5. Calls `ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, ...)` (PyTorch **SDPA**), preserving ModernBERT's `sliding_window` local/global attention pattern, `attention_dropout`, and $d^{-1/2}$ scaling, followed by `self.out_drop(self.Wo(attn_output))`.

### Cycle-Free Dynamic Class Patching (Lines 233–328)
Uses `@lru_cache(maxsize=None)` subclass factories (`_patched_attention_class`, `_patched_coords_model_class`, `_patched_2d_spatial_model_class`) and swaps `obj.__class__` instead of binding methods via `types.MethodType`:
- **Why?** Instance-bound methods create Python reference cycles (`obj -> method -> obj`) that delay garbage collection and leak GPU VRAM across multi-seed runs.
- **`_patched_coords_model_class`:** Sets `layer.attn._current_coords = coords` on all layers before `super().forward(...)` and clears them to `None` inside a `finally:` block so tensors are never pinned in memory.
- **`_patched_2d_spatial_model_class`:** Computes `combined_embeds = tok_embeddings(input_ids) + self.spatial_emb(coords, attention_mask)` and passes `input_ids=None, inputs_embeds=combined_embeds` into `super().forward(...)`.

### Patching & Factory Functions (Lines 331–422)
- **`_patch_modernbert_with_cayley_string`:** Extracts each layer's exact pretrained `inv_freq` (supporting both per-layer `attn.rotary_emb.inv_freq` and top-level `local_inv_freq`/`global_inv_freq` keyed by `layer.attention_type`), installs `ModernBertCayleySTRING`, replaces `model.model.rotary_emb` with `_NoOpRotaryEmbedding()`, and patches classes.
- **`_patch_modernbert_with_2d_spatial`:** Attaches `ModernBert2DSpatialEmbedding` and patches model `forward`.
- **`build_model`:** Loads `ModernBertForTokenClassification.from_pretrained(..., attn_implementation="sdpa")` and dispatches the appropriate patch for all 6 `MODEL_TYPES`.
