import math
import sys

import pytest
import torch

from examples.torch_reference import pseudo_query_mix_reference
from swgdn import PseudoQueryMixer, pseudo_query_mix


def _absolute_rotation(vector, position):
    """Construct the oracle rotation component by component using scalar angles."""
    half = vector.numel() // 2
    first, second = [], []
    for index in range(half):
        angle = position * 10000.0 ** (-index / half)
        a, b = vector[index], vector[index + half]
        first.append(a * math.cos(angle) - b * math.sin(angle))
        second.append(b * math.cos(angle) + a * math.sin(angle))
    return torch.stack(first + second)


def _oracle(keys, values, queries, window_size, eps):
    batch, length, heads, d_k = keys.shape
    d_v = values.shape[-1]
    groups = queries.shape[-2]

    def normalize(vector):
        return vector / (vector.square().mean() + eps).sqrt()

    batches = []
    for b in range(batch):
        steps = []
        for t in range(length):
            positions = list(range(max(0, t - window_size + 1), t + 1))
            head_outputs = []
            for h in range(heads):
                head_queries = queries if queries.ndim == 2 else queries[h]
                history = [_absolute_rotation(normalize(keys[b, j, h]), j) for j in positions]
                weights = []
                for query in head_queries:
                    rotated = _absolute_rotation(normalize(query), t)
                    scores = torch.stack([rotated.dot(key) / math.sqrt(d_k) for key in history])
                    weights.append(scores.softmax(dim=0))
                channels = []
                for c in range(d_v):
                    if groups <= d_v:
                        weight = weights[c * groups // d_v]
                    else:
                        assigned = [weights[g] for g in range(groups) if g * d_v // groups == c]
                        weight = torch.stack(assigned).mean(dim=0)
                    payload = torch.stack([values[b, j, h, c] for j in positions])
                    channels.append(weight.to(values.dtype).dot(payload))
                head_outputs.append(torch.stack(channels))
            steps.append(torch.stack(head_outputs))
        batches.append(torch.stack(steps))
    return torch.stack(batches)


@pytest.mark.parametrize(
    "d_k,d_v,groups,window,shared",
    [(6, 5, 3, 3, True), (4, 3, 7, 9, False), (2, 5, 1, 2, True),
     (4, 5, 5, 3, False), (4, 6, 3, 3, True), (2, 3, 7, 1, True)],
)
def test_oracle_output_and_all_gradients(d_k, d_v, groups, window, shared):
    generator = torch.Generator().manual_seed(340)
    batch, heads, length, eps = 2, 2, 4, 0.003
    shapes = [(batch, length, heads, d_k), (batch, length, heads, d_v),
              (groups, d_k) if shared else (heads, groups, d_k)]
    inputs = [torch.randn(shape, generator=generator, dtype=torch.float64, requires_grad=True) for shape in shapes]
    actual = pseudo_query_mix_reference(*inputs, window, eps=eps)
    expected = _oracle(*inputs, window, eps)
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-11)
    upstream = torch.randn(expected.shape, generator=generator, dtype=expected.dtype)
    for actual_grad, expected_grad in zip(
        torch.autograd.grad(actual, inputs, upstream), torch.autograd.grad(expected, inputs, upstream)
    ):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("d_v", [2, 5])
def test_hand_calculated_channel_mapping(d_v):
    dtype = torch.float64
    keys = torch.tensor([[[[1.0, 0.0]], [[0.0, 0.0]]]], dtype=dtype)
    cos, sin = math.cos(1), math.sin(1)
    queries = torch.tensor([[cos, -sin], [sin, cos], [-cos, sin]], dtype=dtype)
    previous = torch.arange(1, d_v + 1, dtype=dtype)
    values = torch.stack((previous, torch.zeros_like(previous))).reshape(1, 2, 1, d_v)
    # eps=1/2 makes the RMS divisor one for the unit vectors in two dimensions.
    # At t=1, the earlier key's scores are +1/sqrt(2), 0, and -1/sqrt(2).
    high = 1 / (1 + math.exp(-1 / math.sqrt(2)))
    low = 1 - high
    if d_v == 2:
        earlier_weights = [(high + 0.5) / 2, low]
    else:
        earlier_weights = [high, high, 0.5, 0.5, low]
    result = pseudo_query_mix_reference(keys, values, queries, 2, eps=0.5)
    torch.testing.assert_close(result[0, 0, 0], previous)
    torch.testing.assert_close(result[0, 1, 0], previous * torch.tensor(earlier_weights, dtype=dtype))


def test_shared_gradient_equals_sum_of_independent_head_gradients():
    torch.manual_seed(9)
    keys = torch.randn(2, 6, 3, 8, dtype=torch.float64)
    values = torch.randn(2, 6, 3, 7, dtype=torch.float64)
    shared = torch.randn(4, 8, dtype=torch.float64, requires_grad=True)
    per_head = shared.detach().repeat(3, 1, 1).requires_grad_()
    out_shared = pseudo_query_mix_reference(keys, values, shared, 5)
    out_per_head = pseudo_query_mix_reference(keys, values, per_head, 5)
    torch.testing.assert_close(out_shared, out_per_head)
    upstream = torch.randn_like(out_shared)
    shared_grad, = torch.autograd.grad(out_shared, shared, upstream)
    per_head_grad, = torch.autograd.grad(out_per_head, per_head, upstream)
    torch.testing.assert_close(shared_grad, per_head_grad.sum(dim=0))


@pytest.mark.parametrize("heads", [None, 3])
def test_module_initializes_once_and_accepts_reinitialization(heads):
    shape = (7, 80) if heads is None else (heads, 7, 80)
    torch.manual_seed(14)
    expected = torch.empty(shape).normal_(mean=0, std=80**-0.5)
    torch.manual_seed(14)
    mixer = PseudoQueryMixer(80, 64, 7, 5, num_heads=heads)
    parameter = mixer.pseudo_query
    assert list(mixer.state_dict()) == ["pseudo_query"]
    torch.testing.assert_close(parameter, expected, rtol=0, atol=0)
    keys, values = torch.randn(1, 4, 3, 80), torch.randn(1, 4, 3, 64)
    torch.nn.init.zeros_(parameter)
    output = pseudo_query_mix_reference(keys, values, parameter, 5)
    assert mixer.pseudo_query is parameter
    torch.testing.assert_close(output[:, -1], values.mean(dim=1))
    output.sum().backward()
    assert parameter.grad is not None


def test_torch_causality_noncontiguous_mixed_dtypes_and_autocast():
    torch.manual_seed(20)
    keys = torch.randn(2, 6, 4, 3).transpose(-2, -1)
    values = torch.randn(2, 6, 7, 3, dtype=torch.bfloat16).transpose(-2, -1)
    queries = torch.randn(3, 4, 5, dtype=torch.float64).transpose(-2, -1)
    actual = pseudo_query_mix_reference(keys, values, queries, 4)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        torch.testing.assert_close(pseudo_query_mix_reference(keys, values, queries, 4), actual, rtol=0, atol=0)
    assert actual.dtype == values.dtype
    expected = pseudo_query_mix_reference(keys.contiguous(), values.contiguous(), queries.float().contiguous(), 4)
    torch.testing.assert_close(actual, expected)
    changed_keys, changed_values = keys.clone(), values.clone()
    changed_keys[:, 3:] += 10
    changed_values[:, 3:] -= 20
    changed = pseudo_query_mix_reference(changed_keys, changed_values, queries, 4)
    torch.testing.assert_close(actual[:, :3], changed[:, :3], rtol=0, atol=0)
    torch.testing.assert_close(actual[:, 0], values[:, 0], rtol=0, atol=0)


@pytest.mark.parametrize("batch,length", [(0, 5), (2, 0)])
def test_empty_inputs_keep_gradients(batch, length):
    keys = torch.empty(batch, length, 2, 4, requires_grad=True)
    values = torch.empty(batch, length, 2, 5, requires_grad=True)
    queries = torch.full((3, 4), torch.nan, requires_grad=True)
    output = pseudo_query_mix_reference(keys, values, queries, 4)
    assert output.shape == values.shape
    for gradient in torch.autograd.grad(output.sum(), (keys, values, queries)):
        torch.testing.assert_close(gradient, torch.zeros_like(gradient))


def test_torch_higher_order_gradients():
    shapes = [(1, 2, 1, 2), (1, 2, 1, 1), (2, 2)]
    inputs = [torch.randn(shape, dtype=torch.float64, requires_grad=True) for shape in shapes]
    output = pseudo_query_mix_reference(*inputs, 2)
    first = torch.autograd.grad(output.sum(), inputs, create_graph=True)
    second = torch.autograd.grad(sum(g.square().sum() for g in first), inputs)
    assert all(torch.isfinite(g).all() for g in second)


@pytest.mark.parametrize("option,value,match", [
    ("window_size", 0, "positive integer"), ("window_size", True, "positive integer"),
    ("backend", "unknown", "backend must"), ("eps", 0, "positive finite"),
    ("eps", float("inf"), "positive finite"),
])
def test_invalid_options(option, value, match):
    kwargs = {"window_size": 2, option: value}
    with pytest.raises(ValueError, match=match):
        pseudo_query_mix(torch.zeros(1, 2, 2, 4), torch.zeros(1, 2, 2, 3), torch.zeros(2, 4), **kwargs)


@pytest.mark.parametrize("shapes,error,match", [
    (((1, 2, 2, 3), (1, 2, 2, 3), (1, 3)), ValueError, "positive even"),
    (((1, 2, 2, 4), (1, 3, 2, 3), (1, 4)), ValueError, "matching B,T,H"),
    (((1, 2, 2, 4), (1, 2, 2, 3), (1, 4, 4)), ValueError, "pseudo_query must have shape"),
    (((1, 2, 2, 4), (1, 2, 2, 3), (0, 4)), ValueError, "positive G"),
])
def test_invalid_shapes(shapes, error, match):
    with pytest.raises(error, match=match):
        pseudo_query_mix(*(torch.zeros(shape) for shape in shapes), 2)


def test_invalid_dtype_and_module_dimensions():
    keys, values, queries = torch.zeros(1, 3, 2, 4), torch.zeros(1, 3, 2, 5), torch.zeros(2, 4)
    with pytest.raises(TypeError, match="dtype"):
        pseudo_query_mix(keys, values.long(), queries, 2)
    with pytest.raises(ValueError, match="same device"):
        pseudo_query_mix(keys, values, queries.to("meta"), 2)
    with pytest.raises(ValueError, match="d_v=7"):
        PseudoQueryMixer(4, 7, 2, 2)(keys, values)
    with pytest.raises(ValueError, match="matching H,d_k"):
        PseudoQueryMixer(4, 5, 2, 2, num_heads=1)(keys, values)


@pytest.mark.parametrize("backend", ["auto", "triton"])
def test_cpu_inputs_do_not_load_cuda_backends(monkeypatch, backend):
    monkeypatch.setitem(sys.modules, "swgdn._triton", None)
    monkeypatch.setitem(sys.modules, "swgdn._fla", None)
    keys = torch.randn(1, 5, 2, 64)
    queries = torch.randn(16, 64)
    with pytest.raises(ValueError, match="requires Linux or WSL with NVIDIA CUDA tensors"):
        pseudo_query_mix(keys, keys, queries, 4, backend=backend)


@pytest.mark.parametrize("backend", ["torch", "fla", "flash_attn"])
def test_rejects_unsupported_backends(backend):
    keys = torch.zeros(1, 2, 2, 4)
    with pytest.raises(ValueError, match="backend must"):
        pseudo_query_mix(keys, keys, torch.zeros(1, 4), 4, backend=backend)
    with pytest.raises(ValueError, match="backend must"):
        PseudoQueryMixer(4, 4, 1, 4, backend=backend)
