import sys

import pytest
import torch

from examples.torch_reference import pseudo_query_mix_reference
from swgdn import PseudoQueryMixer, pseudo_query_mix


def _normalize_keys(keys, eps=1e-5):
    return torch.nn.functional.rms_norm(keys.float(), (keys.shape[-1],), eps=eps)


@pytest.fixture(scope="module")
def cuda_triton():
    if sys.platform != "linux" or torch.version.cuda is None or not torch.cuda.is_available():
        pytest.skip("requires Linux or WSL with NVIDIA CUDA")
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires NVIDIA compute capability >= 8.0")
    pytest.importorskip("triton")
    pytest.importorskip("fla")


def _assert_close(actual, reference, dtype):
    if dtype in (torch.float16, torch.bfloat16):
        atol, rtol = (0.02, 0.03) if dtype == torch.bfloat16 else (0.003, 0.008)
        torch.testing.assert_close(actual, reference, atol=atol, rtol=rtol)
        difference = (actual.float() - reference.float()).norm()
        assert difference <= 0.015 * reference.float().norm() + 1e-6
    else:
        torch.testing.assert_close(actual, reference, atol=1e-5, rtol=2e-5)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("shared,length", [(True, 4), (False, 37)])
def test_explicit_triton_forward_backward_and_causality(cuda_triton, dtype, shared, length):
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("requires CUDA BF16")
    torch.manual_seed(414)
    batch, heads = 2, 3
    keys, values = [torch.randn(batch, length, 64, heads, device="cuda", dtype=dtype)
                    .transpose(-1, -2).requires_grad_() for _ in range(2)]
    # Shared BF16 queries test matching storage, while per-head BF16 inputs test FP32 parameters.
    query_dtype = dtype if shared else torch.float32
    query_shape = (64, 16) if shared else (heads, 64, 16)
    queries = (torch.randn(query_shape, device="cuda", dtype=query_dtype) / 8).transpose(-1, -2).requires_grad_()
    inputs = (keys, values, queries)
    actual = pseudo_query_mix(_normalize_keys(keys), values, queries, 4, backend="triton")
    reference = pseudo_query_mix_reference(*inputs, 4)
    _assert_close(actual, reference, dtype)
    torch.testing.assert_close(actual[:, 0], values[:, 0], atol=0, rtol=0)

    upstream = torch.randn_like(actual)
    actual_grads = torch.autograd.grad(actual, inputs, upstream)
    reference_grads = torch.autograd.grad(reference, inputs, upstream)
    for actual_grad, reference_grad in zip(actual_grads, reference_grads):
        _assert_close(actual_grad, reference_grad, dtype)

    with torch.no_grad():
        modified_keys, modified_values = keys.clone(), values.clone()
        modified_keys[:, length // 2:] *= -9
        modified_values[:, length // 2:] += 8
        changed = pseudo_query_mix(_normalize_keys(modified_keys), modified_values, queries, 4, backend="triton")
        torch.testing.assert_close(changed[:, :length // 2], actual[:, :length // 2], atol=0, rtol=0)


@pytest.mark.parametrize("with_values_grad", [False, True])
def test_triton_backward_with_frozen_inputs(cuda_triton, with_values_grad):
    torch.manual_seed(512)
    keys = torch.randn(1, 5, 1, 64, device="cuda")
    values = torch.randn_like(keys).requires_grad_(with_values_grad)
    queries = torch.randn(16, 64, device="cuda").requires_grad_(not with_values_grad)
    target = values if with_values_grad else queries
    actual = pseudo_query_mix(_normalize_keys(keys), values, queries, 4, backend="triton").sum()
    expected = pseudo_query_mix_reference(keys, values, queries, 4).sum()
    _assert_close(torch.autograd.grad(actual, target)[0], torch.autograd.grad(expected, target)[0], torch.float32)


def test_triton_rejects_higher_order_gradients(cuda_triton):
    keys = torch.randn(1, 4, 1, 64, device="cuda", requires_grad=True)
    values = torch.randn_like(keys)
    queries = torch.randn(16, 64, device="cuda")
    output = pseudo_query_mix(_normalize_keys(keys), values, queries, 4, backend="triton")
    with pytest.raises(RuntimeError, match="first-order gradients"):
        torch.autograd.grad(output.sum(), keys, create_graph=True)


def test_triton_reuses_pre_normalized_keys_and_fla_query_ops(cuda_triton, monkeypatch):
    from swgdn import _fla

    norm, rotate = _fla.rms_norm, _fla.rotary_embedding
    calls = []

    def tracked_norm(x, weight, bias, eps):
        calls.append(("norm", x.dtype, tuple(x.shape), weight, bias, eps))
        return norm(x, weight=weight, bias=bias, eps=eps)

    def tracked_rotate(x, cos, sin, interleaved):
        calls.append(("rotary", x.dtype, x.shape[1], interleaved))
        return rotate(x, cos, sin, interleaved=interleaved)

    monkeypatch.setattr(_fla, "rms_norm", tracked_norm)
    monkeypatch.setattr(_fla, "rotary_embedding", tracked_rotate)
    torch.manual_seed(634)
    keys, values, queries = tuple(torch.randn(shape, device="cuda", requires_grad=True)
                                  for shape in ((1, 7, 2, 64), (1, 7, 2, 64), (16, 64)))
    inputs = keys, values, queries
    normalized_keys = _normalize_keys(keys, eps=0.01)
    actual = (
        pseudo_query_mix(normalized_keys, values, queries, 4, backend="triton", eps=0.01),
        pseudo_query_mix(normalized_keys, keys, queries, 4, backend="triton", eps=0.01),
    )
    assert calls == 2 * [
        ("norm", torch.float32, (1, 16, 64), None, None, 0.01),
        ("rotary", torch.float32, 4, False),
    ]

    reference = (
        pseudo_query_mix_reference(*inputs, 4, eps=0.01),
        pseudo_query_mix_reference(keys, keys, queries, 4, eps=0.01),
    )
    upstream = tuple(torch.randn_like(output) for output in actual)
    for output, expected in zip(actual, reference):
        _assert_close(output, expected, torch.float32)
    for a, b in zip(torch.autograd.grad(actual, inputs, upstream), torch.autograd.grad(reference, inputs, upstream)):
        _assert_close(a, b, torch.float32)
    assert len(calls) == 4


def test_triton_dispatches_by_shape(cuda_triton, monkeypatch):
    from swgdn import _triton

    monkeypatch.setitem(sys.modules, "swgdn._flash", None)
    actual_mix = _triton.mix_fla
    general_calls = []

    def tracked_mix(keys, values, pseudo_query, window, eps):
        general_calls.append(window)
        return actual_mix(keys, values, pseudo_query, window, eps)

    monkeypatch.setattr(_triton, "mix_fla", tracked_mix)
    mixer = PseudoQueryMixer(64, 64, 16, 4, num_heads=2).cuda()
    keys, values = [torch.randn(1, 5, 2, 64, device="cuda") for _ in range(2)]
    normalized_keys = _normalize_keys(keys)
    assert mixer(normalized_keys, values).shape == values.shape
    assert general_calls == []

    actual = pseudo_query_mix(normalized_keys[:, :3], values[:, :3], mixer.pseudo_query, 4)
    expected = pseudo_query_mix_reference(keys[:, :3], values[:, :3], mixer.pseudo_query, 4)
    _assert_close(actual, expected, torch.float32)
    assert general_calls == []

    for output_size, window in [(63, 4), (64, 3)]:
        inputs = normalized_keys, values[..., :output_size], mixer.pseudo_query
        expected = actual_mix(*inputs, window, mixer.eps)
        torch.testing.assert_close(pseudo_query_mix(*inputs, window, backend="triton"), expected)
    assert general_calls == [4, 3]

    with pytest.raises(RuntimeError, match="requires importable FlashAttention 2"):
        pseudo_query_mix(keys, values, mixer.pseudo_query[:, :1], 4)

    monkeypatch.setitem(sys.modules, "swgdn._triton", None)
    with pytest.raises(RuntimeError, match="requires importable Triton and fla-core"):
        mixer(normalized_keys, values)


@pytest.mark.parametrize("d_k,d_v,groups,window,dtype", [
    (128, 64, 1, 7, torch.float32),
    (6, 5, 3, 3, torch.float16),
    (4, 3, 7, 9, torch.bfloat16),
])
def test_fla_forward_backward(cuda_triton, d_k, d_v, groups, window, dtype):
    torch.manual_seed(516)
    keys = torch.randn(2, 13, 3, d_k, device="cuda", dtype=dtype, requires_grad=True)
    values = torch.randn(2, 13, 3, d_v, device="cuda", dtype=dtype, requires_grad=True)
    queries = torch.randn(3, groups, d_k, device="cuda", requires_grad=True)
    inputs = keys, values, queries
    actual = pseudo_query_mix(_normalize_keys(keys), values, queries, window, backend="triton")
    expected = pseudo_query_mix_reference(*inputs, window)
    tolerance = dict(atol=0.02, rtol=0.03) if dtype == torch.bfloat16 else dict(atol=0.005, rtol=0.015)
    torch.testing.assert_close(actual, expected, **tolerance)
    upstream = torch.randn_like(actual)
    for a, b in zip(torch.autograd.grad(actual, inputs, upstream), torch.autograd.grad(expected, inputs, upstream)):
        torch.testing.assert_close(a, b, **tolerance)


@pytest.mark.parametrize("groups", [1, 16])
def test_single_branch_adapts_mixed_dtypes(cuda_triton, groups):
    if groups == 1:
        pytest.importorskip("flash_attn")
    torch.manual_seed(314)
    keys = torch.randn(1, 13, 2, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    values = torch.randn_like(keys, dtype=torch.float16, requires_grad=True)
    queries = torch.randn(groups, 64, device="cuda", dtype=torch.float64, requires_grad=True)
    inputs = keys, values, queries
    actual = pseudo_query_mix(_normalize_keys(keys), values, queries, 4)
    expected = pseudo_query_mix_reference(keys, values, queries.float(), 4)
    _assert_close(actual, expected, torch.float16)
    upstream = torch.randn_like(actual)
    grads = torch.autograd.grad(actual, inputs, upstream)
    reference_grads = torch.autograd.grad(expected, inputs, upstream)
    for grad, reference in zip(grads, reference_grads):
        _assert_close(grad, reference, torch.float16)


@pytest.mark.parametrize("d_k,d_v,window", [(6, 6, 4), (128, 64, 7), (64, 80, 1), (64, 257, 4)])
def test_flash_single_branch_restores_dtype_and_payload_width(cuda_triton, monkeypatch, d_k, d_v, window):
    pytest.importorskip("flash_attn")
    from swgdn import _flash

    flash_attention = _flash.flash_attn_func
    calls = []

    def tracked_flash(q, k, v, **kwargs):
        assert q.shape == k.shape == v.shape
        assert q.dtype == k.dtype == v.dtype == torch.bfloat16
        assert kwargs == {"causal": True, "softmax_scale": d_k ** -0.5, "window_size": (window - 1, 0)}
        calls.append(v.shape[-1])
        return flash_attention(q, k, v, **kwargs)

    monkeypatch.setattr(_flash, "flash_attn_func", tracked_flash)
    torch.manual_seed(516)
    keys = torch.randn(2, 13, 2, d_k, device="cuda", requires_grad=True)
    values = torch.randn(2, 13, 2, d_v, device="cuda", requires_grad=True)
    queries = torch.randn(1, d_k, device="cuda", requires_grad=True)
    inputs = keys, values, queries
    actual = pseudo_query_mix(_normalize_keys(keys), values, queries, window)
    expected = pseudo_query_mix_reference(keys, values.bfloat16(), queries, window).float()
    assert len(calls) == (d_v + 255) // 256
    torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.03)
    upstream = torch.randn_like(actual)
    actual_grads = torch.autograd.grad(actual, inputs, upstream)
    expected_grads = torch.autograd.grad(expected, inputs, upstream)
    for grad, reference in zip(actual_grads[:2], expected_grads[:2]):
        torch.testing.assert_close(grad, reference, atol=0.02, rtol=0.03)
    assert (actual_grads[2] - expected_grads[2]).norm() <= 0.02 * expected_grads[2].norm() + 1e-5


@pytest.mark.parametrize("d_v,layout", [
    (64, "channel_slice"),
    (64, "offset_only"),
    (64, "row_stride_only"),
    (64, "nonunit_last_stride"),
    (257, "channel_slice"),
    (264, "channel_slice"),
    (512, "channel_slice"),
])
def test_flash_single_branch_accepts_unaligned_upstream(cuda_triton, d_v, layout):
    pytest.importorskip("flash_attn")
    torch.manual_seed(516)
    keys = torch.randn(2, 13, 2, 64, device="cuda", requires_grad=True)
    values = torch.randn(2, 13, 2, d_v, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    queries = torch.randn(1, 64, device="cuda", requires_grad=True)
    inputs = keys, values, queries
    output = pseudo_query_mix(_normalize_keys(keys), values, queries, 4)

    if layout == "offset_only":
        upstream = torch.randn(output.numel() + 1, device="cuda", dtype=values.dtype)[1:].view_as(output)
        assert upstream.is_contiguous() and upstream.storage_offset() == 1
    elif layout == "nonunit_last_stride":
        upstream = torch.randn(2, 13, 2, 2 * d_v, device="cuda", dtype=values.dtype)[..., ::2]
    else:
        padded = torch.randn(2, 13, 2, d_v + 1, device="cuda", dtype=values.dtype)
        upstream = padded[..., 1:] if layout == "channel_slice" else padded[..., :-1]
    if d_v % 8:
        aligned = torch.nn.functional.pad(upstream, (0, 8 - d_v % 8))[..., :d_v]
    else:
        aligned = upstream.clone(memory_format=torch.contiguous_format)
    assert aligned.storage_offset() == 0 and aligned.stride(-1) == 1
    assert all(stride % 8 == 0 for stride in aligned.stride()[:-1])

    aligned_grads = torch.autograd.grad(output, inputs, aligned, retain_graph=True)
    actual_grads = torch.autograd.grad(output, inputs, upstream)
    for name, grad, reference in zip(("keys", "values", "pseudo_query"), actual_grads, aligned_grads):
        torch.testing.assert_close(grad, reference, atol=0, rtol=0, msg=lambda msg: f"{name}: {msg}")
