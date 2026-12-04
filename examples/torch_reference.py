"""A small, differentiable PyTorch reference for causal pseudo-query mixing."""

import math

import torch
from torch.nn.functional import rms_norm


def _window_weights(keys, queries, channels):
    """Score one window of normalized keys [B,W,H,D], oldest first."""
    width, dim = keys.shape[1], keys.shape[-1]
    groups = queries.shape[-2]
    # R(t)q dotted with R(s)k equals R(t-s)q dotted with k.
    lag = torch.arange(width - 1, -1, -1, device=keys.device)
    frequency = 10000.0 ** (-torch.arange(0, dim, 2, device=keys.device, dtype=keys.dtype) / dim)
    angle = (lag[:, None] * frequency)[:, None, None, :]
    first, second = queries.chunk(2, dim=-1)
    cos, sin = angle.cos(), angle.sin()
    rotated = torch.cat((first * cos - second * sin, first * sin + second * cos), dim=-1)
    scores = torch.einsum("bwhd,whgd->bhgw", keys, rotated) / math.sqrt(dim)
    probabilities = scores.softmax(dim=-1)

    if groups <= channels:
        group_for_channel = torch.arange(channels, device=keys.device) * groups // channels
        weights = probabilities.index_select(-2, group_for_channel)
    else:
        # Groups mapped to the same channel contribute equally after softmax.
        channel_for_group = torch.arange(groups, device=keys.device) * channels // groups
        weights = torch.stack([
            probabilities[..., channel_for_group == c, :].mean(dim=-2)
            for c in range(channels)
        ], dim=-2)
    return scores, probabilities, weights


def pseudo_query_mix_reference(keys, values, pseudo_query, window_size, *, eps=1e-5):
    """Mix raw keys [B,T,H,D] and values [B,T,H,C] using [G,D] or [H,G,D] queries."""
    if window_size < 1:
        raise ValueError("window_size must be positive")
    if keys.shape[0] == 0 or keys.shape[1] == 0:
        # Empty slices keep zero gradients even for a query bank containing NaNs.
        return values + keys[..., :0].sum(dtype=values.dtype) + pseudo_query[..., :0].sum(dtype=values.dtype)

    with torch.autocast(device_type=keys.device.type, enabled=False):
        dtype = torch.float64 if keys.dtype == torch.float64 else torch.float32
        dim = keys.shape[-1]
        keys = rms_norm(keys.to(dtype), (dim,), eps=eps)
        queries = rms_norm(pseudo_query.to(dtype), (dim,), eps=eps)
        outputs = []
        for t in range(keys.shape[1]):
            history = slice(max(0, t - window_size + 1), t + 1)
            _, _, weights = _window_weights(keys[:, history], queries, values.shape[-1])
            payload = values[:, history].permute(0, 2, 3, 1)
            mixed = torch.einsum("bhcw,bhcw->bhc", weights.to(values.dtype), payload)
            outputs.append(mixed)
        return torch.stack(outputs, dim=1)


if __name__ == "__main__":
    keys = torch.tensor([[[[1., 0.]], [[0., 1.]], [[1., 1.]]]])
    values = torch.arange(1, 10, dtype=torch.float32).reshape(1, 3, 1, 3)
    queries = torch.eye(2)
    eps = 1e-5
    window_size = 2
    scores, probabilities, _ = _window_weights(
        rms_norm(keys[:, -window_size:], (2,), eps=eps),
        rms_norm(queries, (2,), eps=eps),
        channels=3,
    )
    print("At t=2 the causal window contains positions 1 and 2.")
    print("Scores (query x position):", scores[0, 0])
    print("Softmax over positions:", probabilities[0, 0])
    print("Channels 0, 1, 2 use queries 0, 0, 1.")
    print("Mixed values at each time:", pseudo_query_mix_reference(keys, values, queries, window_size)[0, :, 0])
