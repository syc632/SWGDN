import sys

import pytest
import torch

from swgdn import PseudoQueryMixer, pseudo_query_mix


@pytest.fixture(scope="module")
def cuda_triton():
    if sys.platform != "linux" or torch.version.cuda is None or not torch.cuda.is_available():
        pytest.skip("requires Linux or WSL with NVIDIA CUDA")
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires NVIDIA compute capability >= 8.0")
    pytest.importorskip("triton")


def _assert_close(actual, reference, dtype):
    if dtype == torch.bfloat16:
        torch.testing.assert_close(actual, reference, atol=0.02, rtol=0.03)
        difference = (actual.float() - reference.float()).norm()
        assert difference <= 0.015 * reference.float().norm() + 1e-6
    else:
        torch.testing.assert_close(actual, reference, atol=3e-6, rtol=2e-5)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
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
    actual = pseudo_query_mix(*inputs, 4, backend="triton")
    reference = pseudo_query_mix(*inputs, 4, backend="torch")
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
        changed = pseudo_query_mix(modified_keys, modified_values, queries, 4, backend="triton")
        torch.testing.assert_close(changed[:, :length // 2], actual[:, :length // 2], atol=0, rtol=0)


@pytest.mark.parametrize("with_values_grad", [False, True])
def test_triton_backward_with_frozen_inputs(cuda_triton, with_values_grad):
    torch.manual_seed(512)
    keys = torch.randn(1, 5, 1, 64, device="cuda")
    values = torch.randn_like(keys).requires_grad_(with_values_grad)
    queries = torch.randn(16, 64, device="cuda").requires_grad_(not with_values_grad)
    target = values if with_values_grad else queries
    actual = pseudo_query_mix(keys, values, queries, 4, backend="triton").sum()
    expected = pseudo_query_mix(keys, values, queries, 4, backend="torch").sum()
    _assert_close(torch.autograd.grad(actual, target)[0], torch.autograd.grad(expected, target)[0], torch.float32)


def test_triton_rejects_higher_order_gradients(cuda_triton):
    keys = torch.randn(1, 4, 1, 64, device="cuda", requires_grad=True)
    values = torch.randn_like(keys)
    queries = torch.randn(16, 64, device="cuda")
    output = pseudo_query_mix(keys, values, queries, 4, backend="triton")
    with pytest.raises(RuntimeError, match='Use backend="torch"'):
        torch.autograd.grad(output.sum(), keys, create_graph=True)


def test_triton_reuses_fla_rmsnorm_and_rotary(cuda_triton, monkeypatch):
    pytest.importorskip("fla")
    from swgdn import _fla, _triton

    norm, rotate = _fla.rms_norm, _fla.rotary_embedding
    calls = []

    def tracked_norm(x, weight, bias, eps):
        calls.append(("norm", x.dtype, x.shape[-1], weight, bias, eps))
        return norm(x, weight=weight, bias=bias, eps=eps)

    def tracked_rotate(x, cos, sin, interleaved):
        calls.append(("rotary", x.dtype, x.shape[1], interleaved))
        return rotate(x, cos, sin, interleaved=interleaved)

    monkeypatch.setattr(_fla, "rms_norm", tracked_norm)
    monkeypatch.setattr(_fla, "rotary_embedding", tracked_rotate)
    torch.manual_seed(634)
    inputs = tuple(torch.randn(shape, device="cuda", dtype=torch.float32, requires_grad=True)
                   for shape in ((1, 7, 2, 64), (1, 7, 2, 64), (16, 64)))
    actual = pseudo_query_mix(*inputs, 4, backend="triton", eps=0.01)
    assert calls == [
        ("norm", torch.float32, 64, None, None, 0.01),
        ("norm", torch.float32, 64, None, None, 0.01),
        ("rotary", torch.float32, 4, False),
    ]

    monkeypatch.setattr(_triton, "fla_normalize_and_rotate", None)
    reference = pseudo_query_mix(*inputs, 4, backend="triton", eps=0.01)
    upstream = torch.randn_like(actual)
    _assert_close(actual, reference, torch.float32)
    for a, b in zip(torch.autograd.grad(actual, inputs, upstream), torch.autograd.grad(reference, inputs, upstream)):
        _assert_close(a, b, torch.float32)
    assert len(calls) == 3


def test_auto_dispatch_from_module_and_fallbacks(cuda_triton, monkeypatch):
    from swgdn import _triton

    actual_mix = _triton.mix_windows
    calls = []

    def tracked_mix(logits, values):
        calls.append(logits.shape)
        return actual_mix(logits, values)

    monkeypatch.setattr(_triton, "mix_windows", tracked_mix)
    mixer = PseudoQueryMixer(64, 64, 16, 4, num_heads=2).cuda()
    keys, values = [torch.randn(1, 5, 2, 64, device="cuda") for _ in range(2)]
    assert mixer(keys, values).shape == values.shape
    assert calls == [(1, 5, 2, 16, 4)]

    for output_size, window, length, dtype, error in [
        (63, 4, 5, torch.float32, "requires d_k=d_v=64"),
        (64, 3, 5, torch.float32, "requires d_k=d_v=64"),
        (64, 4, 3, torch.float32, "at least 4 tokens"),
        (64, 4, 5, torch.float64, "matching FP32/BF16"),
    ]:
        inputs = keys[:, :length].to(dtype), values[:, :length, :, :output_size].to(dtype), mixer.pseudo_query
        torch.testing.assert_close(pseudo_query_mix(*inputs, window, backend="auto"),
                                   pseudo_query_mix(*inputs, window, backend="torch"))
        with pytest.raises(ValueError, match=error):
            pseudo_query_mix(*inputs, window, backend="triton")
    assert len(calls) == 1

    monkeypatch.setitem(sys.modules, "swgdn._triton", None)
    expected = pseudo_query_mix(keys, values, mixer.pseudo_query, 4, backend="torch")
    torch.testing.assert_close(mixer(keys, values), expected)
    with pytest.raises(RuntimeError, match="importable Triton"):
        pseudo_query_mix(keys, values, mixer.pseudo_query, 4, backend="triton")
