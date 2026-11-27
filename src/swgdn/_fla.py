"""Adapt SWGDN's relative positions and query layout to FLA's CUDA ops."""

from fla.modules.layernorm import rms_norm
from fla.modules.rotary import rotary_embedding
from torch import Tensor


def normalize_and_rotate(
    keys: Tensor, queries: Tensor, cos: Tensor, sin: Tensor, eps: float
) -> tuple[Tensor, Tensor]:
    heads, groups, d_k = queries.shape
    window = cos.shape[0]
    normalized_keys = rms_norm(keys, weight=None, bias=None, eps=eps)
    normalized_queries = rms_norm(queries, weight=None, bias=None, eps=eps)
    # FLA uses [B, position, head, d_k], with a prepared cos/sin row per position.
    tokens = normalized_queries.flatten(0, 1)[None, None].expand(1, window, -1, -1)
    rotated = rotary_embedding(tokens, cos, sin, interleaved=False)
    return normalized_keys, rotated.reshape(window, heads, groups, d_k).permute(1, 2, 0, 3)
