import sys

import pytest
import torch
from torch.nn.functional import rms_norm, silu

from examples.torch_reference import pseudo_query_mix_reference
from swgdn import pseudo_query_mix_qkv


def test_qkv_rejects_unsupported_inputs():
    keys = torch.zeros(1, 4, 2, 64)
    banks = torch.zeros(3, 2, 1, 64)
    with pytest.raises(TypeError, match="normalized_keys"):
        pseudo_query_mix_qkv(keys, keys, keys, banks, 4)
    with pytest.raises(ValueError, match="matching nonempty"):
        pseudo_query_mix_qkv(keys, keys, keys[..., :32], banks, 4, normalized_keys=keys)
    with pytest.raises(ValueError, match="G in"):
        pseudo_query_mix_qkv(keys, keys, keys, torch.zeros(3, 2, 64), 4, normalized_keys=keys)
    with pytest.raises(ValueError, match="window_size<=16"):
        pseudo_query_mix_qkv(keys, keys, keys, banks, 17, normalized_keys=keys)
    with pytest.raises(ValueError, match="normalized_keys must have the same shape"):
        pseudo_query_mix_qkv(keys, keys, keys, banks, 4, normalized_keys=keys[..., :32])
    with pytest.raises(ValueError, match="NVIDIA CUDA tensors"):
        pseudo_query_mix_qkv(keys, keys, keys, banks, 4, normalized_keys=keys)


@pytest.mark.parametrize("groups,length,dim,dtype,shared", [
    (1, 13, 6, torch.bfloat16, False),
    (1, 33, 64, torch.bfloat16, False),
    (1, 3, 128, torch.float32, True),
    (16, 35, 64, torch.float16, True),
    (16, 1025, 64, torch.bfloat16, False),
    (1, 17, 64, (torch.float16, torch.bfloat16, torch.float64), True),
])
def test_qkv_matches_three_reference_branches(groups, length, dim, dtype, shared, monkeypatch):
    if sys.platform != "linux" or torch.version.cuda is None or not torch.cuda.is_available():
        pytest.skip("requires Linux or WSL with NVIDIA CUDA")
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires NVIDIA compute capability >= 8.0")
    pytest.importorskip("triton")
    pytest.importorskip("fla")
    if groups == 1:
        pytest.importorskip("flash_attn")
        from swgdn import _flash

        flash_attention = _flash.flash_attn_func
        flash_keys = []

        def tracked_flash(q, k, v, **kwargs):
            assert q.dtype == k.dtype == v.dtype == torch.bfloat16
            flash_keys.append(k)
            return flash_attention(q, k, v, **kwargs)

        monkeypatch.setattr(_flash, "flash_attn_func", tracked_flash)

    torch.manual_seed(236)
    heads, window, eps = 2, 4, 0.003
    input_dtypes = dtype if isinstance(dtype, tuple) else (dtype,) * 3
    compute_dtype = torch.float32 if isinstance(dtype, tuple) else dtype
    if groups == 1:
        compute_dtype = torch.bfloat16
    q, k, v = [torch.randn(2, length, dim, heads, device="cuda", dtype=input_dtype)
               .transpose(-1, -2).requires_grad_() for input_dtype in input_dtypes]
    shape = (3, groups, dim) if shared else (3, heads, groups, dim)
    banks = (torch.randn(shape, device="cuda") * dim**-0.5).requires_grad_()
    inputs = (q, k, v, banks)
    normalized_keys = rms_norm(k.float(), (dim,), eps=eps)
    actual = pseudo_query_mix_qkv(*inputs, window, normalized_keys=normalized_keys, eps=eps)
    if groups == 1:
        assert len(flash_keys) == 3
        assert all(key is flash_keys[0] for key in flash_keys)
    expected = tuple(
        silu(pseudo_query_mix_reference(k.float(), x.to(compute_dtype), p, window, eps=eps)).to(x.dtype)
        for x, p in zip((q, k, v), banks)
    )
    tolerances = {
        torch.float32: (2e-5, 3e-5),
        torch.float16: (0.004, 0.008),
        torch.bfloat16: (0.02, 0.03),
    }
    atol, rtol = tolerances[compute_dtype]
    for output, reference in zip(actual, expected):
        torch.testing.assert_close(output, reference, atol=atol, rtol=rtol)

    upstream = tuple(torch.randn_like(output) for output in actual)
    actual_grads = torch.autograd.grad(actual, inputs, upstream)
    expected_grads = torch.autograd.grad(expected, inputs, upstream)
    for grad, reference in zip(actual_grads[:3], expected_grads[:3]):
        torch.testing.assert_close(grad, reference, atol=atol, rtol=rtol)

    # Query gradients sum across positions, so use a per-bank relative norm.
    relative_tolerance = {torch.float32: 2e-5, torch.float16: 0.003, torch.bfloat16: 0.018}[compute_dtype]
    for grad, reference in zip(actual_grads[3], expected_grads[3]):
        assert (grad - reference).norm() <= relative_tolerance * reference.norm() + 1e-5


@pytest.mark.parametrize("length", [17, 1025])
def test_fused_qkv_routes_key_gradients_to_their_inputs(length):
    if sys.platform != "linux" or torch.version.cuda is None or not torch.cuda.is_available():
        pytest.skip("requires Linux or WSL with NVIDIA CUDA")
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires NVIDIA compute capability >= 8.0")
    pytest.importorskip("triton")
    pytest.importorskip("fla")

    torch.manual_seed(299)
    q, k, v, score_keys = [torch.randn(1, length, 1, 64, device="cuda") for _ in range(4)]
    k.requires_grad_()
    score_keys.requires_grad_()
    banks = torch.randn(3, 16, 64, device="cuda")
    normalized_keys = rms_norm(score_keys, (64,), eps=1e-5)
    actual = pseudo_query_mix_qkv(q, k, v, banks, 4, normalized_keys=normalized_keys)
    expected = tuple(silu(pseudo_query_mix_reference(score_keys, x, p, 4)) for x, p in zip((q, k, v), banks))
    upstream = tuple(torch.randn_like(output) for output in actual)
    actual_grads = torch.autograd.grad(actual, (k, score_keys), upstream)
    expected_grads = torch.autograd.grad(expected, (k, score_keys), upstream)
    for actual_tensor, expected_tensor in zip(actual + actual_grads, expected + expected_grads):
        torch.testing.assert_close(actual_tensor, expected_tensor, atol=2e-5, rtol=3e-5)
