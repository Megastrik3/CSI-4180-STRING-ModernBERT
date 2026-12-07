"""3D Syntactic Cayley-STRING integration for ModernBERT."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

import torch
import torch.nn as nn
from transformers import ModernBertForTokenClassification
from transformers.models.modernbert.modeling_modernbert import (
    ALL_ATTENTION_FUNCTIONS,
    ModernBertAttention,
    apply_rotary_pos_emb,
    eager_attention_forward,
    rotate_half,
)

## Of the following model types, we're only going to use:
# 1. baseline 
# 2. baseline_2d
# 3. rope_3d
# 4. string


# Define model ablation types
MODEL_TYPES = (
    "baseline",
    "baseline_2d",
    "rope_3d",
    "rope_3d_per_head",
    "string",
    "string_per_head",
)
# models which require changes to the coordinates.
COORDS_MODEL_TYPES = (
    "baseline_2d",
    "rope_3d",
    "rope_3d_per_head",
    "string",
    "string_per_head",
)

# Tell ModernBERT to skip 1D rotary calculation when we're doing 2D/3D modifications.
# Only used to save compute time, otherwise, produces no change.
class _NoOpRotaryEmbedding(nn.Module):
    """Lightweight stub replacing 1D ModernBertRotaryEmbedding when 3D RoPE is active."""

    def forward(
        self, x: torch.Tensor, position_ids: torch.Tensor, layer_type: str
    ) -> tuple[None, None]:
        return None, None

""" Baseline 2D Control Model Definition """

# Here we define the Baseline 2D modernBERT model. This follows a similar process to the original LayoutLM
# model by discretizing the bbox center coords and converting them to a lookup embedding which will later be
# added to the token embedding matrix.
class ModernBert2DSpatialEmbedding(nn.Module):
    """Zero-initialized 2D spatial coordinate embeddings (x, y in [0, 100]) for baseline_2d."""

    def __init__(self, hidden_size: int, num_bins: int = 101):
        super().__init__()
        self.max_bin = num_bins - 1 # number of interger bins the x/y bbox center coords should be rounded to
        self.pad_bin = num_bins
        self.x_emb = nn.Embedding(num_bins + 1, hidden_size, padding_idx=self.pad_bin)
        self.y_emb = nn.Embedding(num_bins + 1, hidden_size, padding_idx=self.pad_bin)
        with torch.no_grad():
            self.x_emb.weight.zero_()
            self.y_emb.weight.zero_()

    def forward(
        self, coords: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        x_ids = coords[..., 1].round().clamp(0, self.max_bin).long()
        y_ids = coords[..., 2].round().clamp(0, self.max_bin).long()
        is_special = (coords[..., 1] == 0.0) & (coords[..., 2] == 0.0)
        if attention_mask is not None:
            is_special = is_special | (attention_mask == 0)
        x_ids = x_ids.masked_fill(is_special, self.pad_bin)
        y_ids = y_ids.masked_fill(is_special, self.pad_bin)
        return self.x_emb(x_ids) + self.y_emb(y_ids)

# This is for the per-head implementation. We are not using that in our final report.
def _apply_per_head_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply [B, H, N, D] per-head rotary embeddings to [B, H, N, D] query/key tensors."""
    orig_dtype = q.dtype
    cos_f = cos.float()
    sin_f = sin.float()
    q_embed = (q.float() * cos_f) + (rotate_half(q.float()) * sin_f)
    k_embed = (k.float() * cos_f) + (rotate_half(k.float()) * sin_f)
    return q_embed.to(orig_dtype), k_embed.to(orig_dtype)


"""This is the core of our implementation and is the code responsible for implementing the STRING algorithm"""



class ModernBertCayleySTRING(nn.Module):
    """
    Drop-in 3D Cayley-STRING rotary module for ModernBERT attention layers.

    Supports both layer-shared parameters (num_heads=None):
      - A in R^{head_dim x head_dim}, frequencies in R^{3 x (head_dim // 2)}
    and per-head parameters (num_heads=H):
      - A in R^{H x head_dim x head_dim}, frequencies in R^{H x 3 x (head_dim // 2)}
    """

    def __init__(
        self,
        head_dim: int,
        inv_freq: torch.Tensor,
        num_heads: int | None = None,
        use_cayley: bool = True,
    ):
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
        self.head_dim = head_dim
        self.num_heads = num_heads
        self.per_head = num_heads is not None
        self.use_cayley = use_cayley

        if self.per_head:
            if self.use_cayley:
                # Per-head skew-symmetric generator A -> P_h = I at step 0
                self.A = nn.Parameter(
                    torch.zeros(num_heads, head_dim, head_dim, dtype=torch.float32)
                )
            self.frequencies = nn.Parameter(
                torch.zeros(num_heads, 3, head_dim // 2, dtype=torch.float32)
            )
            with torch.no_grad():
                self.frequencies[:, 0, :].copy_(
                    inv_freq.detach().to(dtype=torch.float32).unsqueeze(0)
                )
        else:
            if self.use_cayley:
                # Layer-shared matrix A initialized to 0 -> S = 0 -> P = I at step 0
                self.A = nn.Parameter(torch.zeros(head_dim, head_dim, dtype=torch.float32))
            self.frequencies = nn.Parameter(torch.zeros(3, head_dim // 2, dtype=torch.float32))
            with torch.no_grad():
                self.frequencies[0].copy_(inv_freq.detach().to(dtype=torch.float32))

        if self.use_cayley:
            self.register_buffer("eye", torch.eye(head_dim, dtype=torch.float32), persistent=False)

    def compute_orthogonal_matrix(self) -> torch.Tensor:
        """Compute orthogonal matrix P = (I - S)(I + S)^(-1) via torch.linalg.solve in fp32."""
        A = self.A.float()
        S = A - A.transpose(-1, -2)
        eye = self.eye.to(device=A.device, dtype=torch.float32)
        return torch.linalg.solve(eye + S, eye - S)

    def forward(
        self,
        qkv: torch.Tensor,
        coords: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute rotary (cos, sin) tensors from 3D coordinates [B, N, 3].

        Returns:
            Tuple of (cos, sin), shape [B, N, head_dim] if layer-shared or
            [B, num_heads, N, head_dim] if per-head, cast to qkv.dtype.
        """
        if self.per_head:
            angles = torch.einsum("bnc,hcp->bhnp", coords.float(), self.frequencies.float())
        else:
            angles = torch.einsum("bnc,cp->bnp", coords.float(), self.frequencies.float())
        emb = torch.cat((angles, angles), dim=-1)
        cos = emb.cos().to(dtype=qkv.dtype)
        sin = emb.sin().to(dtype=qkv.dtype)
        return cos, sin


def _cayley_string_attention_forward(
    self: ModernBertAttention,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    attention_mask: torch.Tensor | None = None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Custom ModernBertAttention forward applying layer-specific Cayley P and 3D RoPE."""
    coords = kwargs.pop("coords", None)
    if coords is None:
        coords = getattr(self, "_current_coords", None)
    if coords is None:
        raise ValueError(
            "3D coordinates `coords` of shape [B, N, 3] must be passed to the STRING model."
        )

    input_shape = hidden_states.shape[:-1]

    qkv = self.Wqkv(hidden_states)
    qkv = qkv.view(*input_shape, 3, -1, self.head_dim)
    query_states, key_states, value_states = qkv.unbind(dim=-3)

    query_states = query_states.transpose(1, 2)
    key_states = key_states.transpose(1, 2)
    value_states = value_states.transpose(1, 2)

    # Apply orthogonal basis transformation P before rotary phases (shared or per-head)
    if self.rotary_emb.use_cayley:
        P = self.rotary_emb.compute_orthogonal_matrix().to(dtype=query_states.dtype)
        if P.ndim == 3:
            query_states = torch.einsum("bhnd,hde->bhne", query_states, P)
            key_states = torch.einsum("bhnd,hde->bhne", key_states, P)
        else:
            query_states = torch.einsum("bhnd,de->bhne", query_states, P)
            key_states = torch.einsum("bhnd,de->bhne", key_states, P)

    cos, sin = self.rotary_emb(qkv, coords)
    if cos.ndim == 4:
        query_states, key_states = _apply_per_head_rotary_pos_emb(
            query_states, key_states, cos, sin
        )
    else:
        query_states, key_states = apply_rotary_pos_emb(
            query_states, key_states, cos, sin, unsqueeze_dim=1
        )

    attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, eager_attention_forward
    )

    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=self.attention_dropout if self.training else 0.0,
        scaling=self.head_dim**-0.5,
        sliding_window=self.sliding_window,
        deterministic=self.deterministic_flash_attn,
        **kwargs,
    )

    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = self.out_drop(self.Wo(attn_output))
    return attn_output, attn_weights


@lru_cache(maxsize=None)
def _patched_attention_class(base_cls: type[nn.Module]) -> type[nn.Module]:
    """Return a cached attention subclass overriding `forward` without instance reference cycles."""

    class _PatchedAttention(base_cls):
        forward = _cayley_string_attention_forward

    _PatchedAttention.__name__ = base_cls.__name__
    _PatchedAttention.__qualname__ = base_cls.__qualname__
    return _PatchedAttention


@lru_cache(maxsize=None)
def _patched_coords_model_class(base_cls: type[nn.Module]) -> type[nn.Module]:
    """Return a cached model subclass injecting 3D `coords` without instance reference cycles."""

    class _PatchedCoordsModel(base_cls):
        def forward(
            self,
            input_ids: torch.LongTensor | None = None,
            attention_mask: torch.Tensor | None = None,
            coords: torch.Tensor | None = None,
            position_ids: torch.Tensor | None = None,
            inputs_embeds: torch.Tensor | None = None,
            labels: torch.Tensor | None = None,
            **kwargs,
        ):
            if coords is None:
                coords = kwargs.pop("coords_3d", None)
            if coords is None:
                raise ValueError(
                    "`coords` tensor of shape [B, N, 3] is required for STRING/3D-RoPE model."
                )

            for layer in self.model.layers:
                layer.attn._current_coords = coords
            try:
                return super().forward(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    inputs_embeds=inputs_embeds,
                    labels=labels,
                    **kwargs,
                )
            finally:
                for layer in self.model.layers:
                    layer.attn._current_coords = None

    _PatchedCoordsModel.__name__ = base_cls.__name__
    _PatchedCoordsModel.__qualname__ = base_cls.__qualname__
    return _PatchedCoordsModel


@lru_cache(maxsize=None)
def _patched_2d_spatial_model_class(base_cls: type[nn.Module]) -> type[nn.Module]:
    """Return a cached model subclass adding 2D spatial embeddings without instance reference cycles."""

    class _Patched2DSpatialModel(base_cls):
        def forward(
            self,
            input_ids: torch.LongTensor | None = None,
            attention_mask: torch.Tensor | None = None,
            coords: torch.Tensor | None = None,
            position_ids: torch.Tensor | None = None,
            inputs_embeds: torch.Tensor | None = None,
            labels: torch.Tensor | None = None,
            **kwargs,
        ):
            if coords is None:
                coords = kwargs.pop("coords_3d", None)
            if coords is None:
                raise ValueError(
                    "`coords` tensor of shape [B, N, 3] is required for baseline_2d model."
                )

            base_embeds = (
                inputs_embeds
                if inputs_embeds is not None
                else self.model.embeddings.tok_embeddings(input_ids)
            )
            combined_embeds = base_embeds + self.spatial_emb(coords, attention_mask).to(
                dtype=base_embeds.dtype
            )
            return super().forward(
                input_ids=None,
                attention_mask=attention_mask,
                position_ids=position_ids,
                inputs_embeds=combined_embeds,
                labels=labels,
                **kwargs,
            )

    _Patched2DSpatialModel.__name__ = base_cls.__name__
    _Patched2DSpatialModel.__qualname__ = base_cls.__qualname__
    return _Patched2DSpatialModel


def _patch_modernbert_with_cayley_string(
    model: ModernBertForTokenClassification,
    per_head: bool = False,
    use_cayley: bool = True,
) -> ModernBertForTokenClassification:
    """Replace rotary_emb and attention forward in every ModernBERT encoder layer."""
    num_heads = model.config.num_attention_heads
    head_dim = model.config.hidden_size // num_heads

    for layer in model.model.layers:
        attn = layer.attn
        if hasattr(attn, "rotary_emb") and hasattr(attn.rotary_emb, "inv_freq"):
            layer_inv_freq = attn.rotary_emb.inv_freq
        else:
            layer_inv_freq = getattr(model.model.rotary_emb, f"{layer.attention_type}_inv_freq")

        attn.rotary_emb = ModernBertCayleySTRING(
            head_dim=head_dim,
            inv_freq=layer_inv_freq,
            num_heads=num_heads if per_head else None,
            use_cayley=use_cayley,
        )
        attn._current_coords = None
        attn.__class__ = _patched_attention_class(type(attn))

    # Skip unused 1D RoPE trig computation in ModernBertModel.forward
    model.model.rotary_emb = _NoOpRotaryEmbedding()
    model.__class__ = _patched_coords_model_class(type(model))
    return model


def _patch_modernbert_with_2d_spatial(
    model: ModernBertForTokenClassification,
) -> ModernBertForTokenClassification:
    """Attach zero-initialized additive 2D spatial embeddings for baseline_2d."""
    model.spatial_emb = ModernBert2DSpatialEmbedding(model.config.hidden_size)
    model.__class__ = _patched_2d_spatial_model_class(type(model))
    return model


def build_model(
    model_type: Literal[
        "baseline",
        "baseline_2d",
        "rope_3d",
        "rope_3d_per_head",
        "string",
        "string_per_head",
    ],
    model_name: str,
    num_labels: int,
    id2label: dict[int, str] | None = None,
    label2id: dict[str, int] | None = None,
) -> ModernBertForTokenClassification:
    """
    Build a ModernBertForTokenClassification model with SDPA attention.

    - 'baseline': standard pretrained ModernBERT-base (1D RoPE)
    - 'baseline_2d': standard 1D-RoPE ModernBERT + additive 2D spatial embeddings
    - 'rope_3d': layer-shared 3D RoPE without Cayley transform (P = I fixed)
    - 'rope_3d_per_head': per-head 3D RoPE without Cayley transform (P = I fixed)
    - 'string': layer-shared 3D Cayley-STRING initialized to identity at step 0
    - 'string_per_head': per-head 3D Cayley-STRING initialized to identity at step 0
    """
    if model_type not in MODEL_TYPES:
        raise ValueError(
            f"Unsupported model_type '{model_type}'. Expected one of {MODEL_TYPES}."
        )

    extra_kwargs: dict = {}
    if id2label is not None:
        extra_kwargs["id2label"] = id2label
    if label2id is not None:
        extra_kwargs["label2id"] = label2id

    model = ModernBertForTokenClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        attn_implementation="sdpa",
        **extra_kwargs,
    )

    if model_type == "baseline_2d":
        model = _patch_modernbert_with_2d_spatial(model)
    elif model_type in ("rope_3d", "rope_3d_per_head", "string", "string_per_head"):
        model = _patch_modernbert_with_cayley_string(
            model,
            per_head=model_type in ("rope_3d_per_head", "string_per_head"),
            use_cayley=model_type in ("string", "string_per_head"),
        )

    return model
