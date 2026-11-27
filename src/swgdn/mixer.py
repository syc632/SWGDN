"""Public API and PyTorch implementation of pseudo-query window mixing."""

import math
import sys
from collections.abc import Callable
from numbers import Integral, Real

import torch
from torch import Tensor, nn
from torch.nn import functional as F


_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def _positive_integer(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _validate_options(window_size: int, backend: str, eps: float) -> None:
    _positive_integer("window_size", window_size)
    if backend not in ("auto", "torch", "triton"):
        raise ValueError('backend must be "auto", "torch", or "triton"')
    if isinstance(eps, bool) or not isinstance(eps, Real) or not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be a positive finite number")


def _validate_tensors(keys: Tensor, values: Tensor, pseudo_query: Tensor) -> None:
    if not all(isinstance(tensor, Tensor) for tensor in (keys, values, pseudo_query)):
        raise TypeError("keys, values, and pseudo_query must be PyTorch tensors")
    if keys.ndim != 4 or values.ndim != 4 or keys.shape[:3] != values.shape[:3]:
        raise ValueError("keys and values must have shapes [B,T,H,d_k] and [B,T,H,d_v] with matching B,T,H")
    _, _, heads, d_k = keys.shape
    if heads < 1 or d_k < 2 or d_k % 2 or values.shape[-1] < 1:
        raise ValueError("H and d_v must be positive and d_k must be a positive even integer")
    if (pseudo_query.ndim not in (2, 3) or pseudo_query.shape[-1] != d_k
            or pseudo_query.shape[-2] < 1 or (pseudo_query.ndim == 3 and pseudo_query.shape[0] != heads)):
        raise ValueError("pseudo_query must have shape [G,d_k] or [H,G,d_k] with positive G and matching H,d_k")
    if keys.device != values.device or keys.device != pseudo_query.device:
        raise ValueError("keys, values, and pseudo_query must be on the same device")
    if any(tensor.dtype not in _DTYPES for tensor in (keys, values, pseudo_query)):
        raise TypeError("keys, values, and pseudo_query must have FP16, BF16, FP32, or FP64 dtype")


def _window_view(tensor: Tensor, window: int) -> Tensor:
    # Window slots run from the oldest position to the current position.
    return F.pad(tensor, (0, 0, 0, 0, window - 1, 0)).unfold(1, window, 1)


def _window_logits(
    keys: Tensor,
    pseudo_query: Tensor,
    window: int,
    eps: float,
    normalize_and_rotate: Callable[[Tensor, Tensor, Tensor, Tensor, float], tuple[Tensor, Tensor]] | None,
) -> Tensor:
    _, length, _, d_k = keys.shape
    dtype = torch.float64 if keys.dtype == torch.float64 else torch.float32
    keys, queries = keys.to(dtype), pseudo_query.to(dtype)
    if queries.ndim == 2:
        queries = queries.unsqueeze(0)

    delta = torch.arange(window - 1, -1, -1, device=keys.device)
    frequency = 10000.0 ** (-torch.arange(0, d_k, 2, device=keys.device, dtype=dtype) / d_k)
    angles = delta[:, None] * frequency
    cos, sin = angles.cos(), angles.sin()
    if normalize_and_rotate is None:
        keys = F.rms_norm(keys, (d_k,), eps=eps)
        queries = F.rms_norm(queries, (d_k,), eps=eps)
        left, right = queries.unsqueeze(-2).chunk(2, dim=-1)
        rotated = torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1)
    else:
        keys, rotated = normalize_and_rotate(keys, queries, cos, sin, eps)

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


def _triton_unsupported(keys: Tensor, values: Tensor, pseudo_query: Tensor, window_size: int) -> str | None:
    if keys.device.type != "cuda" or torch.version.cuda is None or sys.platform != "linux":
        return "requires Linux or WSL with NVIDIA CUDA tensors"
    if (keys.shape[-1], values.shape[-1], pseudo_query.shape[-2], window_size) != (64, 64, 16, 4):
        return "requires d_k=d_v=64, group_size=16, and window_size=4"
    if keys.shape[0] == 0 or keys.shape[1] < 4:
        return "requires a nonempty batch and at least 4 tokens"
    if (keys.dtype not in (torch.float32, torch.bfloat16) or values.dtype != keys.dtype
            or pseudo_query.dtype not in (torch.float32, keys.dtype)):
        return "requires matching FP32/BF16 keys and values, and FP32 or matching pseudo_query"
    if torch.cuda.get_device_capability(keys.device)[0] < 8:
        return "requires NVIDIA compute capability 8.0 or newer"
    return None


def pseudo_query_mix(
    keys: Tensor,
    values: Tensor,
    pseudo_query: Tensor,
    window_size: int,
    *,
    backend: str = "auto",
    eps: float = 1e-5,
) -> Tensor:
    """Mix causal windows of ``values`` using scores from ``keys`` and learned queries.

    ``keys`` is [B,T,H,d_k] with positive even d_k, and ``values`` is
    [B,T,H,d_v] with positive d_v. ``pseudo_query`` is either [G,d_k]
    shared across heads or [H,G,d_k] for independent heads. G is the
    number of pseudo-queries per head (``group_size`` on the module).
    Output has the shape, dtype, and device of ``values``.

    Scores use RMS normalization (``eps``), relative full-width RoPE,
    and 1/sqrt(d_k) scaling. Softmax spans the valid positions of each
    causal window. For G <= d_v, channel c uses query floor(c*G/d_v).
    For G > d_v, channels average the softmax weights of queries assigned
    by floor(g*d_v/G). The output is the weighted sum before activation.

    ``backend`` selects automatic dispatch, the PyTorch reference, or
    the optional Triton specialization. The Triton path reuses FLA's RMSNorm
    and RoPE when FLA is available. The PyTorch path supports higher-order
    derivatives, and the Triton path supports first-order gradients.
    """
    _validate_options(window_size, backend, eps)
    _validate_tensors(keys, values, pseudo_query)
    triton_mix = fla_normalize_and_rotate = None
    if backend != "torch":
        unsupported = _triton_unsupported(keys, values, pseudo_query, window_size)
        if unsupported is None:
            try:
                from ._triton import fla_normalize_and_rotate, mix_windows as triton_mix
            except (ImportError, OSError) as error:
                if backend == "triton":
                    raise RuntimeError("Triton backend requires an importable Triton installation") from error
        elif backend == "triton":
            raise ValueError(f"Triton backend {unsupported}")

    if keys.shape[0] == 0 or keys.shape[1] == 0:
        return values + keys.sum(dtype=values.dtype) + pseudo_query[..., :0].sum(dtype=values.dtype)

    with torch.autocast(device_type=keys.device.type, enabled=False):
        logits = _window_logits(
            keys, pseudo_query, min(int(window_size), keys.shape[1]), float(eps), fla_normalize_and_rotate
        )
        if triton_mix is not None:
            return triton_mix(logits, values)
        return _mix_torch(logits, values)


class PseudoQueryMixer(nn.Module):
    """Causal sliding-window mixer with ``group_size`` pseudo-queries per head.

    ``pseudo_query`` is initialized once with normal standard deviation
    ``d_k**-0.5``. Its shape is [G,d_k] with shared heads, or [H,G,d_k]
    when the keyword-only ``num_heads=H`` is supplied. It can be reinitialized
    in place after construction. ``d_k``, ``d_v``, ``group_size``, and
    ``window_size`` are independent, with ``d_k`` positive and even.

    Forward maps [B,T,H,d_k] keys and [B,T,H,d_v] values to mixed values
    of shape [B,T,H,d_v]. See :func:`pseudo_query_mix` for the mapping.
    """

    def __init__(
        self,
        d_k: int,
        d_v: int,
        group_size: int,
        window_size: int,
        *,
        num_heads: int | None = None,
        backend: str = "auto",
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        _positive_integer("d_k", d_k)
        if d_k % 2:
            raise ValueError("d_k must be even for full-width RoPE")
        _positive_integer("d_v", d_v)
        _positive_integer("group_size", group_size)
        _validate_options(window_size, backend, eps)
        if num_heads is not None:
            _positive_integer("num_heads", num_heads)
        self.d_k = d_k
        self.d_v = d_v
        self.group_size = group_size
        self.window_size = window_size
        self.num_heads = num_heads
        self.backend = backend
        self.eps = eps

        shape = (group_size, d_k) if num_heads is None else (num_heads, group_size, d_k)
        self.pseudo_query = nn.Parameter(torch.empty(shape))
        nn.init.normal_(self.pseudo_query, mean=0.0, std=d_k ** -0.5)

    def forward(self, keys: Tensor, values: Tensor) -> Tensor:
        if isinstance(values, Tensor) and values.ndim == 4 and values.shape[-1] != self.d_v:
            raise ValueError(f"values must have d_v={self.d_v}")
        return pseudo_query_mix(keys, values, self.pseudo_query, self.window_size, backend=self.backend, eps=self.eps)
