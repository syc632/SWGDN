"""General single-branch mixing backed by FLA's parallel attention.

FLA's backward kernel cannot tile the value dimension, so wide keys or packed
payloads can exceed a block's shared memory on some GPUs. On OutOfResources the
same math runs through PyTorch's scaled_dot_product_attention with an explicit
window mask, which works on any device. CUDA caps grid y/z at 65535, so calls
whose B*H*G exceeds it are split along batch and head axes.
"""

import torch
from fla.modules.norm.layernorm import rms_norm
from fla.modules.rotary import rotary_embedding
from torch import Tensor
from torch.nn import functional as F
from triton.runtime.errors import OutOfResources

_GRID_LIMIT = 65535
# FLA's backward materializes the whole packed payload width per block; keep
# chunks at a width whose tiles fit common 100 KB shared-memory budgets.
_MAX_PAYLOAD_WIDTH = 128


def _rope_table(positions: Tensor, d_k: int) -> tuple[Tensor, Tensor]:
    frequency = 10000.0 ** (-torch.arange(0, d_k, 2, device=positions.device, dtype=torch.float32) / d_k)
    angles = positions[:, None] * frequency
    return angles.cos(), angles.sin()


def normalize_and_rotate_queries(queries: Tensor, window: int, eps: float) -> Tensor:
    if queries.ndim == 2:
        queries = queries.unsqueeze(0)
    heads, groups, d_k = queries.shape
    delta = torch.arange(window - 1, -1, -1, device=queries.device)
    cos, sin = _rope_table(delta, d_k)
    normalized_queries = rms_norm(queries.float(), weight=None, bias=None, eps=eps)
    # FLA uses [B, position, head, d_k], with a prepared cos/sin row per position.
    tokens = normalized_queries.flatten(0, 1)[None, None].expand(1, window, -1, -1)
    rotated = rotary_embedding(tokens, cos, sin, interleaved=False)
    return rotated.reshape(window, heads, groups, d_k).permute(1, 2, 0, 3)


def absolute_qk(
    normalized_keys: Tensor, queries: Tensor, dtype: torch.dtype, eps: float
) -> tuple[Tensor, Tensor]:
    batch, length, heads, d_k = normalized_keys.shape
    groups = queries.shape[-2]
    cos, sin = _rope_table(torch.arange(length, device=normalized_keys.device), d_k)
    normalized_queries = rms_norm(queries.float(), weight=None, bias=None, eps=eps)
    query_tokens = normalized_queries.reshape(1, 1, -1, d_k).expand(1, length, -1, -1)
    # (R_t p)^T (R_s k) = (R_(t-s) p)^T k.
    rotated_q = rotary_embedding(query_tokens, cos, sin, interleaved=False).to(dtype)
    rotated_k = rotary_embedding(normalized_keys.float(), cos, sin, interleaved=False).to(dtype)
    rotated_q = rotated_q.reshape(1, length, -1, groups, d_k).expand(batch, length, heads, groups, d_k)
    return rotated_q.reshape(batch, length, heads * groups, d_k), rotated_k


def _sdpa_window_attn(q: Tensor, k: Tensor, v: Tensor, window: int) -> Tensor:
    """Shared-memory fallback with FLA's window semantics: keys in [i-W+1, i].

    Materializes a [T,T] mask, so it is reserved for shapes FLA cannot run.
    """
    length = q.shape[1]
    position = torch.arange(length, device=q.device)
    distance = position[:, None] - position[None, :]
    invalid = (distance < 0) | (distance >= window)
    mask = torch.zeros(length, length, dtype=q.dtype, device=q.device)
    mask.masked_fill_(invalid, float("-inf"))
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
        attn_mask=mask, scale=q.shape[-1] ** -0.5,
    )
    return out.transpose(1, 2)


class _FlaWindowAttn(torch.autograd.Function):
    """parallel_attn with an SDPA fallback in both forward and backward.

    The inner graph is kept on ctx so backward can replay it; if FLA's backward
    runs out of shared memory, the same inputs are recomputed through SDPA.
    """

    @staticmethod
    def forward(ctx, q, k, v, window):
        from fla.ops.attn import parallel_attn

        ctx.window = window
        with torch.enable_grad():
            try:
                out = parallel_attn(q, k, v, window_size=window)
            except OutOfResources:
                out = _sdpa_window_attn(q, k, v, window)
        ctx.save_for_backward(q, k, v)
        ctx._out = out
        # Return a zero-copy alias: autograd grafts the outer node onto the
        # alias while ctx._out keeps the inner graph for backward replay.
        return out.view_as(out)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dout):
        q, k, v = ctx.saved_tensors
        try:
            grads = torch.autograd.grad(ctx._out, (q, k, v), dout, allow_unused=True)
        except OutOfResources:
            with torch.enable_grad():
                qd, kd, vd = (x.detach().requires_grad_() for x in (q, k, v))
                out = _sdpa_window_attn(qd, kd, vd, ctx.window)
            grads = torch.autograd.grad(out, (qd, kd, vd), dout, allow_unused=True)
        return (*grads, None)


def _window_attn(q: Tensor, k: Tensor, v: Tensor, window: int) -> Tensor:
    """parallel_attn with batch/head chunking to respect the CUDA grid limit."""
    batch, _, heads, _ = q.shape
    if batch * heads <= _GRID_LIMIT:
        return _FlaWindowAttn.apply(q, k, v, window)
    b_step = max(1, _GRID_LIMIT // heads)
    h_step = max(1, _GRID_LIMIT // batch)
    chunks = []
    for b0 in range(0, batch, b_step):
        row = [
            _FlaWindowAttn.apply(
                q[b0:b0 + b_step, :, h0:h0 + h_step],
                k[b0:b0 + b_step, :, h0:h0 + h_step],
                v[b0:b0 + b_step, :, h0:h0 + h_step],
                window,
            )
            for h0 in range(0, heads, h_step)
        ]
        chunks.append(torch.cat(row, dim=2) if len(row) > 1 else row[0])
    return torch.cat(chunks, dim=0) if len(chunks) > 1 else chunks[0]


def mix_fla(normalized_keys: Tensor, values: Tensor, queries: Tensor, window: int, eps: float) -> Tensor:
    q, k = absolute_qk(normalized_keys, queries, values.dtype, eps)
    groups, d_v = queries.shape[-2], values.shape[-1]
    if groups == 1:
        return _window_attn(q, k, values, window)

    # Each FLA attention head mixes the payload channels assigned to one query.
    # The keys are shared across these heads; the payload channels are packed per group.
    repeats = torch.arange(groups, device=values.device)
    k = k.repeat_interleave(groups, dim=2)
    if groups > d_v:
        channels = repeats * d_v // groups
        payload = values.index_select(-1, channels).flatten(2).unsqueeze(-1)
        mixed = _window_attn(q, k, payload, window).reshape(*values.shape[:-1], groups)
        bounds = (torch.arange(d_v + 1, device=values.device) * groups + d_v - 1) // d_v
        return (torch.zeros_like(values, dtype=torch.float32).index_add(-1, channels, mixed.float())
                / bounds.diff()).to(values.dtype)

    width = (d_v + groups - 1) // groups
    starts = (repeats * d_v + groups - 1) // groups
    channels = torch.arange(d_v, device=values.device)
    group = channels * groups // d_v
    local = channels - starts[group]
    if width <= _MAX_PAYLOAD_WIDTH:
        packed = (starts[:, None] + torch.arange(width, device=values.device))
        payload = values.index_select(-1, packed.clamp_max(d_v - 1).flatten())
        payload = payload.reshape(*values.shape[:2], -1, width)
        mixed = _window_attn(q, k, payload, window).reshape(*values.shape[:-1], groups * width)
        return mixed.index_select(-1, group * width + local)

    # Scores do not depend on the payload, so splitting each group's channels
    # into width chunks preserves the channel mapping exactly while keeping
    # FLA's backward tiles within shared-memory budgets.
    pieces, order = [], []
    for offset in range(0, width, _MAX_PAYLOAD_WIDTH):
        chunk = min(_MAX_PAYLOAD_WIDTH, width - offset)
        packed = (starts[:, None] + offset + torch.arange(chunk, device=values.device))
        payload = values.index_select(-1, packed.clamp_max(d_v - 1).flatten())
        payload = payload.reshape(*values.shape[:2], -1, chunk)
        mixed = _window_attn(q, k, payload, window).reshape(*values.shape[:-1], groups * chunk)
        selected = (local >= offset) & (local < offset + chunk)
        indices = group[selected] * chunk + (local[selected] - offset)
        pieces.append(mixed.index_select(-1, indices))
        order.append(channels[selected])
    return torch.cat(pieces, dim=-1).index_select(-1, torch.cat(order).argsort())