"""Public API for accelerated pseudo-query window mixing."""

import math
import sys
from numbers import Integral, Real

import torch
from torch import Tensor, nn
from torch.nn.functional import silu


_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
_CAPABILITIES: dict[int, tuple[int, int]] = {}


def _device_capability(device: torch.device) -> tuple[int, int]:
    """Cache compute capability per device index; queries are hot-path overhead."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    capability = _CAPABILITIES.get(index)
    if capability is None:
        capability = torch.cuda.get_device_capability(index)
        _CAPABILITIES[index] = capability
    return capability


def _wide_index_required(b: int, t: int, h: int, d: int, g: int, w: int) -> bool:
    """Whether any fused-QKV buffer offset can reach the signed int32 limit.

    Covers the merged [B,3,T,H,D] output/gradient family, the score, weight,
    and ds buffers, the chunked parameter reduction, rotations, and the query
    bank. Time is padded to the largest backward tile and extended by the
    window so masked lookahead lanes cannot overflow either.
    """
    padded = ((t + 63) // 64) * 64 + w
    parts = b * ((t + 63) // 64)
    largest = max(
        3 * b * padded * h * d,
        3 * b * padded * h * g * w,
        b * h * padded * 3 * w * g,
        h * parts * 3 * w * g * d,
        h * 3 * w * g * d,
        3 * h * g * d,
    )
    return largest > 2**31 - 1


def _positive_integer(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _validate_window_eps(window_size: int, eps: float) -> None:
    _positive_integer("window_size", window_size)
    if isinstance(eps, bool) or not isinstance(eps, Real) or not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be a positive finite number")


def _validate_options(window_size: int, backend: str, eps: float) -> None:
    _validate_window_eps(window_size, eps)
    if backend not in ("auto", "triton"):
        raise ValueError('backend must be "auto" (default) or "triton"')


def _validate_tensors(normalized_keys: Tensor, values: Tensor, pseudo_query: Tensor) -> None:
    if not all(isinstance(tensor, Tensor) for tensor in (normalized_keys, values, pseudo_query)):
        raise TypeError("normalized_keys, values, and pseudo_query must be PyTorch tensors")
    if normalized_keys.ndim != 4 or values.ndim != 4 or normalized_keys.shape[:3] != values.shape[:3]:
        raise ValueError("normalized_keys and values must have shapes [B,T,H,d_k] and [B,T,H,d_v] with matching B,T,H")
    _, _, heads, d_k = normalized_keys.shape
    if heads < 1 or d_k < 2 or d_k % 2 or values.shape[-1] < 1:
        raise ValueError("H and d_v must be positive and d_k must be a positive even integer")
    if (pseudo_query.ndim not in (2, 3) or pseudo_query.shape[-1] != d_k
            or pseudo_query.shape[-2] < 1 or (pseudo_query.ndim == 3 and pseudo_query.shape[0] != heads)):
        raise ValueError("pseudo_query must have shape [G,d_k] or [H,G,d_k] with positive G and matching H,d_k")
    if normalized_keys.device != values.device or normalized_keys.device != pseudo_query.device:
        raise ValueError("normalized_keys, values, and pseudo_query must be on the same device")
    if any(tensor.dtype not in _DTYPES for tensor in (normalized_keys, values, pseudo_query)):
        raise TypeError("normalized_keys, values, and pseudo_query must have FP16, BF16, FP32, or FP64 dtype")


def _activation_dtype(*inputs: Tensor, flash: bool = False) -> torch.dtype:
    dtype = inputs[0].dtype
    for tensor in inputs[1:]:
        dtype = torch.promote_types(dtype, tensor.dtype)
    if dtype in (torch.float32, torch.float64):
        return torch.bfloat16 if flash else torch.float32
    return dtype


def _require_cuda(keys: Tensor) -> None:
    if keys.device.type != "cuda" or torch.version.cuda is None or sys.platform != "linux":
        raise ValueError("SWGDN requires Linux or WSL with NVIDIA CUDA tensors")
    if _device_capability(keys.device)[0] < 8:
        raise ValueError("SWGDN requires NVIDIA compute capability 8.0 or newer")


def pseudo_query_mix(
    normalized_keys: Tensor,
    values: Tensor,
    pseudo_query: Tensor,
    window_size: int,
    *,
    backend: str = "auto",
    eps: float = 1e-5,
) -> Tensor:
    """Mix causal windows of ``values`` using pre-normalized keys and learned queries.

    ``normalized_keys`` is [B,T,H,d_k] with positive even d_k, and ``values`` is
    [B,T,H,d_v] with positive d_v. ``pseudo_query`` is either [G,d_k]
    shared across heads or [H,G,d_k] for independent heads. G is the
    number of pseudo-queries per head (``group_size`` on the module).
    Output has the shape, dtype, and device of ``values``.

    Apply RMS normalization to the keys before calling. ``eps`` controls
    pseudo-query normalization. Scores use relative full-width RoPE
    and 1/sqrt(d_k) scaling. Softmax spans the valid positions of each
    causal window. For G <= d_v, channel c uses query floor(c*G/d_v).
    For G > d_v, channels average the softmax weights of queries assigned
    by floor(g*d_v/G). The output is the weighted sum before activation.

    ``backend="auto"`` selects FlashAttention 2 for G1 and Triton for G>1.
    ``backend="triton"`` explicitly selects Triton. FlashAttention 2 runs
    FP32/FP64 payloads in BF16. Triton runs FP64 payloads in FP32. The output
    retains the original values dtype. Supports first-order gradients.
    ``T=1`` or ``window_size=1`` returns ``values`` exactly, with zero
    gradients on the keys and pseudo-queries.
    """
    _validate_options(window_size, backend, eps)
    _validate_tensors(normalized_keys, values, pseudo_query)
    if normalized_keys.shape[-1] > 256:
        raise ValueError("single-branch mixing requires d_k<=256")
    _require_cuda(normalized_keys)

    if normalized_keys.shape[0] == 0 or normalized_keys.shape[1] == 0:
        return values + normalized_keys.sum(dtype=values.dtype) + pseudo_query[..., :0].sum(dtype=values.dtype)

    if normalized_keys.shape[1] == 1 or window_size == 1:
        # A single valid source makes the softmax weight exactly one: out = V.
        # The zero-valued sum keeps K and P in the graph with zero gradients.
        zero = (normalized_keys.sum() + pseudo_query.sum()) * 0.0
        return values + zero.to(values.dtype)

    use_flash = backend == "auto" and pseudo_query.shape[-2] == 1
    try:
        if use_flash:
            from ._flash import mix_flash as mix
        else:
            from ._triton import mix_triton as mix
    except (ImportError, OSError) as error:
        dependencies = "FlashAttention 2 (flash-attn) and fla-core" if use_flash else "Triton and fla-core"
        raise RuntimeError(f"single-branch mixing requires importable {dependencies} installations") from error

    with torch.cuda.device(normalized_keys.device), torch.autocast(device_type="cuda", enabled=False):
        dtype = _activation_dtype(values, flash=use_flash)
        mixed = mix(normalized_keys, values.to(dtype), pseudo_query, int(window_size), float(eps))
        return mixed.to(values.dtype)


def pseudo_query_mix_qkv(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    pseudo_query: Tensor,
    window_size: int,
    *,
    normalized_keys: Tensor,
    eps: float = 1e-5,
) -> tuple[Tensor, Tensor, Tensor]:
    """Mix Q, K, and V with pre-normalized keys and apply SiLU.

    Q, K, V, and normalized_keys have the same nonempty [B,T,H,D] shape.
    Pass the original K as ``k`` for mixing and its RMS-normalized tensor
    as ``normalized_keys`` for scoring. ``eps`` controls pseudo-query normalization.
    The pseudo-query banks have shape [3,H,G,D] or [3,G,D] when shared across
    heads. The first axis orders the banks by Q, K, V. D must be even, a
    multiple of G, and at most 128. The supported group counts are 1 and 16,
    and the window has at most 16 positions. G1 uses FlashAttention 2 with
    shared rotated keys. G16 uses fused Triton. Activations are promoted to
    a common dtype, with FP32/FP64 run in BF16 on FlashAttention 2 and FP64 in
    FP32 on Triton. Each output matches its input's shape, dtype, and device.
    Supports first-order gradients.
    """
    _validate_window_eps(window_size, eps)
    if window_size > 16:
        raise ValueError("fused Q/K/V requires window_size<=16")
    inputs = (q, k, v, normalized_keys, pseudo_query)
    if not all(isinstance(tensor, Tensor) for tensor in inputs):
        raise TypeError("q, k, v, normalized_keys, and pseudo_query must be PyTorch tensors")
    if k.ndim != 4 or any(size == 0 for size in k.shape) or q.shape != k.shape or v.shape != k.shape:
        raise ValueError("q, k, and v must have matching nonempty [B,T,H,D] shapes")
    if normalized_keys.shape != k.shape:
        raise ValueError("normalized_keys must have the same shape as k")

    _, _, heads, dim = k.shape
    if (pseudo_query.ndim not in (3, 4) or pseudo_query.shape[0] != 3
            or pseudo_query.shape[-1] != dim or (pseudo_query.ndim == 4 and pseudo_query.shape[1] != heads)):
        raise ValueError("pseudo_query must have shape [3,G,D] or [3,H,G,D] with matching H,D")
    groups = pseudo_query.shape[-2]
    if groups not in (1, 16) or dim > 128 or dim % 2 or dim % groups:
        raise ValueError("fused Q/K/V requires G in {1, 16} and even D<=128 divisible by G")
    if any(tensor.device != k.device for tensor in inputs):
        raise ValueError("q, k, v, normalized_keys, and pseudo_query must be on the same device")
    if any(tensor.dtype not in _DTYPES for tensor in inputs):
        raise TypeError("q, k, v, normalized_keys, and pseudo_query must have FP16, BF16, FP32, or FP64 dtype")
    _require_cuda(k)

    if k.shape[1] == 1 or window_size == 1:
        # Single valid source: each branch reduces to SiLU of its own payload.
        # Match the kernels' dtype semantics (FP32/FP64 activations run in BF16
        # on FlashAttention 2 and FP32 on Triton) and keep zero-grad links to
        # normalized_keys and the banks.
        dtype = _activation_dtype(q, k, v, flash=groups == 1)
        zero = (normalized_keys.sum() + pseudo_query.sum()) * 0.0
        return tuple(silu(x.to(dtype).float()).to(x.dtype) + zero.to(x.dtype) for x in (q, k, v))

    use_flash = groups == 1
    try:
        if use_flash:
            from ._flash import mix_qkv_flash as mix_qkv
        else:
            from ._fused_qkv import mix_qkv
    except (ImportError, OSError) as error:
        dependencies = "FlashAttention 2 (flash-attn) and fla-core" if use_flash else "Triton and fla-core"
        raise RuntimeError(f"Q/K/V mixing requires importable {dependencies} installations") from error

    if pseudo_query.ndim == 3:
        pseudo_query = pseudo_query.unsqueeze(1).expand(-1, heads, -1, -1)
    with torch.cuda.device(k.device), torch.autocast(device_type="cuda", enabled=False):
        dtype = _activation_dtype(q, k, v, flash=use_flash)
        mixed_q, mixed_k, mixed_v = mix_qkv(
            q.to(dtype), k.to(dtype), v.to(dtype), normalized_keys, pseudo_query, int(window_size), float(eps)
        )
        return mixed_q.to(q.dtype), mixed_k.to(k.dtype), mixed_v.to(v.dtype)


class PseudoQueryMixer(nn.Module):
    """Causal sliding-window mixer with ``group_size`` pseudo-queries per head.

    ``pseudo_query`` is initialized once with normal standard deviation
    ``d_k**-0.5``. Its shape is [G,d_k] with shared heads, or [H,G,d_k]
    when the keyword-only ``num_heads=H`` is supplied. It can be reinitialized
    in place after construction. ``d_k``, ``d_v``, ``group_size``, and
    ``window_size`` are independent, with ``d_k`` positive, even, and at
    most 256.

    Forward maps [B,T,H,d_k] pre-normalized keys and [B,T,H,d_v] values to mixed values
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
        if d_k > 256:
            raise ValueError("single-branch mixing requires d_k<=256")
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

    def extra_repr(self) -> str:
        return (
            f"d_k={self.d_k}, d_v={self.d_v}, group_size={self.group_size}, "
            f"window_size={self.window_size}, num_heads={self.num_heads}, "
            f"backend={self.backend!r}, eps={self.eps}"
        )

    def forward(self, normalized_keys: Tensor, values: Tensor) -> Tensor:
        if isinstance(values, Tensor) and values.ndim == 4 and values.shape[-1] != self.d_v:
            raise ValueError(f"values must have d_v={self.d_v}")
        return pseudo_query_mix(
            normalized_keys, values, self.pseudo_query, self.window_size, backend=self.backend, eps=self.eps
        )
