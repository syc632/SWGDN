"""Teaching reference for SWGDN's causal mixing and channel mapping."""

import math

import torch
from torch import Tensor
from torch.nn import functional as F


def _window_view(tensor: Tensor, window: int) -> Tensor:
    # Window slots run from the oldest position to the current position.
    return F.pad(tensor, (0, 0, 0, 0, window - 1, 0)).unfold(1, window, 1)


def _rope_cos_sin(positions: Tensor, d_k: int, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
    frequency = 10000.0 ** (-torch.arange(0, d_k, 2, device=positions.device, dtype=dtype) / d_k)
    angles = positions[:, None] * frequency
    return angles.cos(), angles.sin()


def _apply_rope(tensor: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    left, right = tensor.chunk(2, dim=-1)
    return torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1)


def _window_logits(
    keys: Tensor,
    pseudo_query: Tensor,
    window: int,
    eps: float,
) -> Tensor:
    _, length, _, d_k = keys.shape
    dtype = torch.float64 if keys.dtype == torch.float64 else torch.float32
    keys, queries = keys.to(dtype), pseudo_query.to(dtype)
    if queries.ndim == 2:
        queries = queries.unsqueeze(0)

    delta = torch.arange(window - 1, -1, -1, device=keys.device)
    cos, sin = _rope_cos_sin(delta, d_k, dtype)
    keys = F.rms_norm(keys, (d_k,), eps=eps)
    queries = F.rms_norm(queries, (d_k,), eps=eps)
    rotated = _apply_rope(queries.unsqueeze(-2), cos, sin)

    logits = torch.einsum("bthdw,hgwd->bthgw", _window_view(keys, window), rotated) / math.sqrt(d_k)
    invalid = torch.arange(length, device=keys.device)[:, None] < delta
    return logits.masked_fill(invalid[None, :, None, None, :], -torch.inf)


def _mix_torch(logits: Tensor, values: Tensor) -> Tensor:
    groups, window = logits.shape[-2:]
    d_v = values.shape[-1]
    weights = logits.softmax(dim=-1)
    payload = _window_view(values, window)

    if d_v % groups == 0:
        payload = payload.unflatten(-2, (groups, d_v // groups))
        return torch.einsum("bthgw,bthgcw->bthgc", weights.to(values.dtype), payload).flatten(-2)

    if groups < d_v:
        channels = torch.arange(d_v, device=values.device)
        weights = weights.index_select(-2, channels * groups // d_v)
    else:
        destinations = torch.arange(groups, device=values.device) * d_v // groups
        sums = weights.new_zeros((*weights.shape[:-2], d_v, window)).index_add(-2, destinations, weights)
        # Channel c receives the integer query IDs in [ceil(c*G/d_v), ceil((c+1)*G/d_v)).
        bounds = (torch.arange(d_v + 1, device=values.device) * groups + d_v - 1) // d_v
        weights = sums / bounds.diff()[:, None]
    return torch.einsum("bthcw,bthcw->bthc", weights.to(values.dtype), payload)


def pseudo_query_mix_reference(
    keys: Tensor,
    values: Tensor,
    pseudo_query: Tensor,
    window_size: int,
    *,
    eps: float = 1e-5,
) -> Tensor:
    """Explain the operator with PyTorch window views, logits, and softmax."""
    if window_size < 1:
        raise ValueError("window_size must be positive")
    if keys.shape[0] == 0 or keys.shape[1] == 0:
        return values + keys[..., :0].sum(dtype=values.dtype) + pseudo_query[..., :0].sum(dtype=values.dtype)

    with torch.autocast(device_type=keys.device.type, enabled=False):
        window = min(window_size, keys.shape[1])
        return _mix_torch(_window_logits(keys, pseudo_query, window, eps), values)


if __name__ == "__main__":
    keys = torch.tensor([[[[1., 0.]], [[0., 1.]], [[1., 1.]]]])
    values = torch.arange(1, 10, dtype=torch.float32).reshape(1, 3, 1, 3)
    queries = torch.eye(2)
    eps = 1e-5
    window_size = 2
    scores = _window_logits(keys, queries, window_size, eps)[0, -1, 0]
    print("At t=2 the causal window contains positions 1 and 2.")
    print("Scores (query x position):", scores)
    print("Softmax over positions:", scores.softmax(dim=-1))
    print("Channels 0, 1, 2 use queries 0, 0, 1.")
    print("Mixed values at each time:", pseudo_query_mix_reference(keys, values, queries, window_size)[0, :, 0])
