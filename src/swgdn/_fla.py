import torch
from fla.modules.norm.layernorm import rms_norm
from fla.modules.rotary import rotary_embedding
from torch import Tensor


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


def mix_fla(normalized_keys: Tensor, values: Tensor, queries: Tensor, window: int, eps: float) -> Tensor:
    from fla.ops.attn import parallel_attn

    q, k = absolute_qk(normalized_keys, queries, values.dtype, eps)
    groups, d_v = queries.shape[-2], values.shape[-1]
    if groups == 1:
        return parallel_attn(q, k, values, window_size=window)

    # Each FLA attention head mixes the payload channels assigned to one query.
    # The keys are shared across these heads; the payload channels are packed per group.
    repeats = torch.arange(groups, device=values.device)
    k = k.repeat_interleave(groups, dim=2)
    if groups > d_v:
        channels = repeats * d_v // groups
        payload = values.index_select(-1, channels).flatten(2).unsqueeze(-1)
        mixed = parallel_attn(q, k, payload, window_size=window).reshape(*values.shape[:-1], groups)
        bounds = (torch.arange(d_v + 1, device=values.device) * groups + d_v - 1) // d_v
        return (torch.zeros_like(values, dtype=torch.float32).index_add(-1, channels, mixed.float())
                / bounds.diff()).to(values.dtype)

    width = (d_v + groups - 1) // groups
    starts = (repeats * d_v + groups - 1) // groups
    channels = starts[:, None] + torch.arange(width, device=values.device)
    payload = values.index_select(-1, channels.clamp_max(d_v - 1).flatten())
    payload = payload.reshape(*values.shape[:2], -1, width)
    mixed = parallel_attn(q, k, payload, window_size=window).reshape(*values.shape[:-1], groups * width)
    channels = torch.arange(d_v, device=values.device)
    group = channels * groups // d_v
    return mixed.index_select(-1, group * width + channels - starts[group])
