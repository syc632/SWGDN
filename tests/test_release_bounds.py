"""Release boundary tests: index width, single-position windows, grid and
shared-memory limits, validation consistency, and gradient-need combinations.

Host-side decisions are checked on CPU; GPU checks skip without Linux CUDA,
matching the rest of the suite. No test allocates a >2**31-element buffer.
"""
import sys

import pytest
import torch
from torch.nn.functional import rms_norm, silu

from examples.torch_reference import pseudo_query_mix_reference
from swgdn import PseudoQueryMixer, pseudo_query_mix, pseudo_query_mix_qkv
from swgdn.mixer import _wide_index_required


@pytest.fixture(scope="module")
def cuda():
    if sys.platform != "linux" or torch.version.cuda is None or not torch.cuda.is_available():
        pytest.skip("requires Linux or WSL with NVIDIA CUDA")
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires NVIDIA compute capability >= 8.0")
    pytest.importorskip("triton")
    pytest.importorskip("fla")


@pytest.mark.parametrize("shape,expected", [
    ((1, 2048, 16, 64, 16, 4), False),
    ((2, 2048, 16, 64, 16, 4), False),
    ((1, 699000, 16, 64, 16, 4), False),
    ((1, 699050, 16, 64, 16, 4), True),
    ((8, 49152, 32, 64, 16, 4), True),
])
def test_wide_index_decision(shape, expected):
    assert _wide_index_required(*shape) is expected


def test_wide_index_covers_merged_output():
    b, t, h, d, g, w = 8, 49152, 32, 64, 16, 4
    assert b * t * h * d < 2**31
    assert 3 * b * t * h * d > 2**31
    assert _wide_index_required(b, t, h, d, g, w)


def test_constructor_matches_forward_limit():
    with pytest.raises(ValueError, match="256"):
        PseudoQueryMixer(258, 64, 16, 4)
    PseudoQueryMixer(256, 64, 16, 4)


def test_backend_error_names_auto_default():
    with pytest.raises(ValueError, match='backend must be "auto"'):
        pseudo_query_mix(torch.zeros(1, 2, 2, 4), torch.zeros(1, 2, 2, 3), torch.zeros(2, 4), 2, backend="fla")


@pytest.mark.parametrize("length,window", [(1, 4), (13, 1)])
@pytest.mark.parametrize("groups", [1, 2, 16])
def test_single_position_is_identity(cuda, length, window, groups):
    if groups == 1:
        pytest.importorskip("flash_attn")
    torch.manual_seed(340)
    key, value = [torch.randn(2, length, 2, 64, device="cuda", requires_grad=True) for _ in range(2)]
    bank = (torch.randn(groups, 64, device="cuda") / 8).requires_grad_()
    out = pseudo_query_mix(rms_norm(key, (64,), eps=1e-5), value, bank, window)
    upstream = torch.randn_like(out)
    dk, dv, dp = torch.autograd.grad(out, (key, value, bank), upstream)
    torch.testing.assert_close(out, value, rtol=0, atol=0)
    torch.testing.assert_close(dk, torch.zeros_like(key), rtol=0, atol=0)
    torch.testing.assert_close(dv, upstream, rtol=0, atol=0)
    torch.testing.assert_close(dp, torch.zeros_like(bank), rtol=0, atol=0)


@pytest.mark.parametrize("length,window", [(1, 4), (13, 1)])
@pytest.mark.parametrize("groups,dtype", [(16, torch.float32), (1, torch.bfloat16)])
def test_qkv_single_position_is_silu(cuda, length, window, groups, dtype):
    if groups == 1:
        pytest.importorskip("flash_attn")
    torch.manual_seed(340)
    q, k, v, score_keys = [torch.randn(2, length, 2, 64, device="cuda", dtype=dtype, requires_grad=True)
                           for _ in range(4)]
    banks = (torch.randn(3, groups, 64, device="cuda") / 8).to(dtype).requires_grad_()
    kn = rms_norm(score_keys.float(), (64,), eps=1e-5)
    actual = pseudo_query_mix_qkv(q, k, v, banks, window, normalized_keys=kn)
    expected = tuple(silu(x) for x in (q, k, v))
    upstream = tuple(torch.randn_like(x) for x in actual)
    ag = torch.autograd.grad(actual, (q, k, v, score_keys, banks), upstream)
    eg = torch.autograd.grad(expected, (q, k, v), upstream)
    for a, e in zip(actual, expected):
        torch.testing.assert_close(a, e, rtol=0, atol=0)
    for a, e in zip(ag[:3], eg):
        torch.testing.assert_close(a, e, rtol=0, atol=0)
    torch.testing.assert_close(ag[3], torch.zeros_like(score_keys), rtol=0, atol=0)
    torch.testing.assert_close(ag[4], torch.zeros_like(banks), rtol=0, atol=0)


@pytest.mark.parametrize("batch", [4095, 4096])
def test_fused_grid_boundary(cuda, batch):
    torch.manual_seed(123)
    q, k, v, score_keys = [torch.randn(batch, 2, 16, 16, device="cuda", requires_grad=True) for _ in range(4)]
    banks = (torch.randn(3, 16, 16, device="cuda") / 4).requires_grad_()
    kn = rms_norm(score_keys, (16,), eps=1e-5)
    actual = pseudo_query_mix_qkv(q, k, v, banks, 2, normalized_keys=kn)
    expected = tuple(silu(pseudo_query_mix_reference(score_keys, x, p, 2))
                     for x, p in zip((q, k, v), banks))
    for a, e in zip(actual, expected):
        torch.testing.assert_close(a, e, atol=2e-5, rtol=3e-5)
    upstream = tuple(torch.randn_like(a) for a in actual)
    ag = torch.autograd.grad(actual, (q, k, v, score_keys, banks), upstream)
    eg = torch.autograd.grad(expected, (q, k, v, score_keys, banks), upstream)
    for a, e in zip(ag[:4], eg[:4]):
        torch.testing.assert_close(a, e, atol=2e-5, rtol=3e-5)
    for a, e in zip(ag[4], eg[4]):
        assert (a - e).norm() <= 2e-5 * e.norm() + 1e-5


@pytest.mark.parametrize("batch", [127, 128])
def test_fla_grid_boundary(cuda, batch):
    torch.manual_seed(123)
    k = torch.randn(batch, 4, 32, 64, device="cuda", requires_grad=True)
    v = torch.randn_like(k, requires_grad=True)
    p = (torch.randn(16, 64, device="cuda") / 8).requires_grad_()
    actual = pseudo_query_mix(rms_norm(k, (64,), eps=1e-5), v, p, 3, backend="triton")
    expected = pseudo_query_mix_reference(k, v, p, 3)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=3e-5)
    upstream = torch.randn_like(actual)
    ag = torch.autograd.grad(actual, (k, v, p), upstream)
    eg = torch.autograd.grad(expected, (k, v, p), upstream)
    torch.testing.assert_close(ag[0], eg[0], atol=2e-5, rtol=3e-5)
    torch.testing.assert_close(ag[1], eg[1], atol=2e-5, rtol=3e-5)
    assert (ag[2] - eg[2]).norm() <= 2e-5 * eg[2].norm() + 1e-5


def test_specialized_grid_boundary(cuda):
    torch.manual_seed(5)
    k = torch.randn(65536, 4, 1, 64, device="cuda")
    v = torch.randn_like(k)
    p = torch.randn(16, 64, device="cuda") / 8
    out = pseudo_query_mix(rms_norm(k, (64,), eps=1e-5), v, p, 4, backend="triton")
    assert out.shape == v.shape and torch.isfinite(out).all()


@pytest.mark.parametrize("dk,dv", [(64, 64), (128, 64), (256, 64), (64, 514)])
def test_advertised_widths_train(cuda, dk, dv):
    torch.manual_seed(340)
    k = torch.randn(2, 5, 2, dk, device="cuda", requires_grad=True)
    v = torch.randn(2, 5, 2, dv, device="cuda", requires_grad=True)
    p = (torch.randn(2, dk, device="cuda") / dk**0.5).requires_grad_()
    actual = pseudo_query_mix(rms_norm(k, (dk,), eps=1e-5), v, p, 4)
    expected = pseudo_query_mix_reference(k, v, p, 4)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=3e-5)
    upstream = torch.randn_like(actual)
    ag = torch.autograd.grad(actual, (k, v, p), upstream)
    eg = torch.autograd.grad(expected, (k, v, p), upstream)
    torch.testing.assert_close(ag[0], eg[0], atol=2e-5, rtol=3e-5)
    torch.testing.assert_close(ag[1], eg[1], atol=2e-5, rtol=3e-5)
    assert (ag[2] - eg[2]).norm() <= 2e-5 * eg[2].norm() + 1e-5
    assert all(torch.isfinite(x).all() for x in (actual, *ag))


@pytest.mark.parametrize("length", [37, 1025])
@pytest.mark.parametrize("pattern", ["all", "no_kn", "pn_only", "q_only", "none"])
def test_fused_grad_needs(cuda, length, pattern):
    torch.manual_seed(299)
    flags = {"all": (1, 1, 1, 1, 1), "no_kn": (1, 1, 1, 0, 1), "pn_only": (0, 0, 0, 0, 1),
             "q_only": (1, 0, 0, 0, 0), "none": (0, 0, 0, 0, 0)}[pattern]
    inputs = [torch.randn(1, length, 2, 64, device="cuda") for _ in range(4)]
    inputs.append(torch.randn(3, 16, 64, device="cuda") / 8)
    for x, f in zip(inputs, flags):
        x.requires_grad_(bool(f))
    kn = rms_norm(inputs[3], (64,), eps=1e-5)
    actual = pseudo_query_mix_qkv(*inputs[:3], inputs[4], 4, normalized_keys=kn)
    if pattern == "none":
        assert not actual[0].requires_grad
        return
    upstream = tuple(torch.randn_like(a) for a in actual)
    needed = [x for x, f in zip(inputs, flags) if f]
    ag = torch.autograd.grad(actual, needed, upstream)
    ref = [x.detach().clone().requires_grad_() for x in inputs]
    expected = tuple(silu(pseudo_query_mix_reference(ref[3], x, p, 4))
                     for x, p in zip(ref[:3], ref[4]))
    eg = torch.autograd.grad(expected, ref, upstream)
    eg_needed = [g for g, f in zip(eg, flags) if f]
    for a, e, x in zip(ag, eg_needed, needed):
        if x is inputs[4]:
            assert (a - e).norm() <= 2e-5 * e.norm() + 1e-5
        else:
            torch.testing.assert_close(a, e, atol=2e-5, rtol=3e-5)


def test_wide_index_path_matches_narrow(cuda, monkeypatch):
    import swgdn._fused_qkv as fused

    def run():
        torch.manual_seed(7)
        q, k, v, sk = [torch.randn(1, 1025, 2, 64, device="cuda", requires_grad=True) for _ in range(4)]
        banks = (torch.randn(3, 16, 64, device="cuda") / 8).requires_grad_()
        kn = rms_norm(sk, (64,), eps=1e-5)
        out = pseudo_query_mix_qkv(q, k, v, banks, 4, normalized_keys=kn)
        up = tuple(torch.randn_like(o) for o in out)
        grads = torch.autograd.grad(out, (q, k, v, sk, banks), up)
        return out, grads

    narrow_out, narrow_grads = run()
    monkeypatch.setattr(fused, "_wide_index_required", lambda *args: True)
    wide_out, wide_grads = run()
    for a, b in zip(narrow_out, wide_out):
        torch.testing.assert_close(a, b, atol=2e-5, rtol=3e-5)
    for a, b in zip(narrow_grads[:4], wide_grads[:4]):
        torch.testing.assert_close(a, b, atol=2e-5, rtol=3e-5)
    assert (narrow_grads[4] - wide_grads[4]).norm() <= 2e-5 * wide_grads[4].norm() + 1e-5