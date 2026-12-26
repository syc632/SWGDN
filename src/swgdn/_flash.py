"""G1 mixing through FlashAttention 2, reusing its sliding-window attention."""

import torch
from flash_attn import flash_attn_func
from torch import Tensor
from torch.nn.functional import pad, silu

from ._fla import absolute_qk


def _align_flash_rows(x: Tensor) -> Tensor:
    # FA2 uses 16-byte vector loads, or eight FP16/BF16 elements.
    if (x.stride(-1) != 1 or x.storage_offset() % 8
            or any(stride % 8 for stride in x.stride()[:-1])):
        # Even a contiguous view can start at an unaligned storage offset.
        return x.clone(memory_format=torch.contiguous_format)
    return x


def _attend(q: Tensor, k: Tensor, values: Tensor, window: int) -> Tensor:
    d_k, d_v = q.shape[-1], values.shape[-1]
    if d_k < d_v:
        q, k = pad(q, (0, d_v - d_k)), pad(k, (0, d_v - d_k))
    elif d_v < d_k:
        values = pad(values, (0, d_k - d_v))
    mixed = flash_attn_func(
        q, k, _align_flash_rows(values), softmax_scale=d_k ** -0.5, causal=True,
        window_size=(min(window, q.shape[1]) - 1, 0),
    )
    return mixed[..., :d_v].contiguous() if d_v < d_k else mixed.contiguous()


def mix_flash(normalized_keys: Tensor, values: Tensor, queries: Tensor, window: int, eps: float) -> Tensor:
    q, k = absolute_qk(normalized_keys, queries, values.dtype, eps)
    d_v = values.shape[-1]
    if d_v <= 256:
        mixed = _attend(q, k, values, window)
        # A width slice in _attend or FA2's head padding already materializes
        # the gradient. Otherwise, the caller's layout can go straight to FA2.
        if mixed.requires_grad and d_v >= q.shape[-1] and d_v % 8 == 0:
            mixed.register_hook(_align_flash_rows)
        return mixed

    # The attention weights are shared across every payload channel in G1.
    parts = [_attend(q, k, part, window) for part in values.split(256, dim=-1)]
    # Keep a real slice even when d_v is a multiple of eight. Slice backward
    # creates an aligned gradient for cat, whose backward returns channel views
    # with the original row strides and offsets advanced by whole 256-wide blocks.
    parts[-1] = pad(parts[-1], (0, 8 - d_v % 8))
    return torch.cat(parts, dim=-1)[..., :d_v].contiguous()


def mix_qkv_flash(
    q: Tensor, k: Tensor, v: Tensor, normalized_keys: Tensor, queries: Tensor, window: int, eps: float
) -> tuple[Tensor, Tensor, Tensor]:
    # absolute_qk packs the three banks like groups within each head. All
    # branches can then use the same rotated keys without copying them.
    banks = queries.squeeze(-2).transpose(0, 1)
    rotated_queries, rotated_keys = absolute_qk(normalized_keys, banks, q.dtype, eps)
    q_query, k_query, v_query = rotated_queries.unflatten(2, (k.shape[2], 3)).unbind(dim=3)
    return (
        silu(_attend(q_query, rotated_keys, q, window)),
        silu(_attend(k_query, rotated_keys, k, window)),
        silu(_attend(v_query, rotated_keys, v, window)),
    )
