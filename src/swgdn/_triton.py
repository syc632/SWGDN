"""Single-branch Triton mixing with a specialized four-position kernel."""

import torch
import triton
import triton.language as tl
from torch import Tensor

from ._fla import mix_fla, normalize_and_rotate_queries


@triton.jit(do_not_specialize=["T", "H", "NT"])
def _score_forward(Keys, Queries, Scores, T, H, NT, SHARED: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    tile, bh = pid % NT, pid // NT
    time = tile * BLOCK + tl.arange(0, BLOCK)
    batch = (bh // H).to(tl.int64)
    head = bh % H
    query_head = 0 if SHARED else head
    group, dim = tl.arange(0, 16), tl.arange(0, 64)
    query_offset = (query_head * 16 + group[None, :]) * 256 + dim[:, None]
    row = (batch * T + time) * H + head
    for slot in tl.static_range(4):
        delta = 3 - slot
        key = tl.load(Keys + (row[:, None] - delta * H) * 64 + dim[None, :],
                      (time[:, None] < T) & (time[:, None] >= delta), 0)
        query = tl.load(Queries + query_offset + slot * 64)
        score = tl.dot(key, query, input_precision="tf32x3") * 0.125
        tl.store(Scores + row[:, None] * 64 + group[None, :] * 4 + slot, score, time[:, None] < T)


@triton.jit(do_not_specialize=["T", "H", "NT"])
def _score_backward(Keys, Queries, DScores, DKeys, DQueries, T, H, NT,
                    SHARED: tl.constexpr, NEED_KEYS: tl.constexpr, NEED_QUERIES: tl.constexpr,
                    BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    tile, bh = pid % NT, pid // NT
    time = tile * BLOCK + tl.arange(0, BLOCK)
    batch = (bh // H).to(tl.int64)
    head = bh % H
    query_head = 0 if SHARED else head
    group, dim = tl.arange(0, 16), tl.arange(0, 64)
    query_offset = (query_head * 16 + group[:, None]) * 256 + dim[None, :]
    row = (batch * T + time) * H + head
    gradient = tl.full((BLOCK, 64), 0, tl.float32)
    if NEED_QUERIES:
        key = tl.load(Keys + row[:, None] * 64 + dim[None, :], time[:, None] < T, 0)
    for slot in tl.static_range(4):
        delta = 3 - slot
        future = (row[:, None] + delta * H) * 64 + group[None, :] * 4 + slot
        ds = tl.load(DScores + future, time[:, None] + delta < T, 0) * 0.125
        if NEED_KEYS:
            query = tl.load(Queries + query_offset + slot * 64)
            gradient = tl.dot(ds, query, gradient, input_precision="tf32x3")
        if NEED_QUERIES:
            dquery = tl.dot(tl.trans(ds), key, input_precision="tf32x3")
            tl.atomic_add(DQueries + query_offset + slot * 64, dquery, sem="relaxed")
    if NEED_KEYS:
        tl.store(DKeys + row[:, None] * 64 + dim[None, :], gradient, time[:, None] < T)


class _WindowScores(torch.autograd.Function):
    @staticmethod
    def forward(ctx, keys, queries):
        batch, length, heads, _ = keys.shape
        scores = keys.new_empty((batch, length, heads, 16, 4))
        nt = triton.cdiv(length, 16)
        _score_forward[(nt * batch * heads,)](keys, queries, scores, length, heads, nt, queries.shape[0] == 1, 16)
        ctx.save_for_backward(keys, queries)
        return scores

    @staticmethod
    def backward(ctx, grad_scores):
        keys, queries = ctx.saved_tensors
        batch, length, heads, _ = keys.shape
        need_keys, need_queries = ctx.needs_input_grad
        grad_keys = torch.empty_like(keys) if need_keys else None
        grad_queries = torch.zeros_like(queries) if need_queries else None
        nt = triton.cdiv(length, 16)
        with torch.cuda.device(keys.device):
            _score_backward[(nt * batch * heads,)](
                keys, queries, grad_scores.contiguous(), grad_keys, grad_queries,
                length, heads, nt, queries.shape[0] == 1, need_keys, need_queries, 16,
            )
        return grad_keys, grad_queries


@triton.jit
def _mix_forward(Logits, Values, Output, Probabilities, ROWS, LENGTH, HEADS, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    slot = tl.arange(0, 4)
    delta = 3 - slot
    time_stride = HEADS * 16
    time = row // time_stride % LENGTH
    valid = (row[:, None] < ROWS) & (time[:, None] >= delta[None, :])
    scores = tl.load(Logits + row[:, None] * 4 + slot[None, :], valid, -float("inf"))
    # Give padded program rows a finite maximum for the softmax reduction.
    scores = tl.where(row[:, None] < ROWS, scores, 0.0)
    exp_scores = tl.exp(scores - tl.max(scores, axis=1)[:, None])
    probabilities = exp_scores / tl.sum(exp_scores, axis=1)[:, None]
    tl.store(Probabilities + row[:, None] * 4 + slot[None, :], probabilities, row[:, None] < ROWS)

    weights = probabilities.to(Values.dtype.element_ty).to(tl.float32)
    source = (row[:, None] - delta[None, :] * time_stride) * 4
    for channel in tl.static_range(4):
        samples = tl.load(Values + source + channel, valid, 0).to(tl.float32)
        mixed = tl.sum(samples * weights, axis=1)
        tl.store(Output + row * 4 + channel, mixed, row < ROWS)


@triton.jit
def _logit_gradient(Values, Probabilities, DOutput, DLogits, ROWS, LENGTH, HEADS, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    slot = tl.arange(0, 4)
    delta = 3 - slot
    time_stride = HEADS * 16
    time = row // time_stride % LENGTH
    valid = (row[:, None] < ROWS) & (time[:, None] >= delta[None, :])
    source = (row[:, None] - delta[None, :] * time_stride) * 4
    dweights = tl.full((BLOCK, 4), 0, tl.float32)
    for channel in tl.static_range(4):
        samples = tl.load(Values + source + channel, valid, 0).to(tl.float32)
        upstream = tl.load(DOutput + row * 4 + channel, row < ROWS, 0).to(tl.float32)
        dweights += samples * upstream[:, None]

    # The gradient first passes through the cast from FP32 to the payload dtype.
    dprobabilities = dweights.to(Values.dtype.element_ty).to(tl.float32)
    offsets = row[:, None] * 4 + slot[None, :]
    probabilities = tl.load(Probabilities + offsets, row[:, None] < ROWS, 0)
    correction = tl.sum(probabilities * dprobabilities, axis=1)
    dlogits = probabilities * (dprobabilities - correction[:, None])
    tl.store(DLogits + offsets, tl.where(valid, dlogits, 0.0), row[:, None] < ROWS)


@triton.jit
def _value_gradient(Probabilities, DOutput, DValues, ELEMENTS, LENGTH, HEADS, BLOCK: tl.constexpr):
    channel = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    time_stride = HEADS * 64
    time = channel // time_stride % LENGTH
    gradient = tl.full((BLOCK,), 0, tl.float32)
    for delta in tl.static_range(4):
        valid = (channel < ELEMENTS) & (time + delta < LENGTH)
        destination = channel + delta * time_stride
        upstream = tl.load(DOutput + destination, valid, 0).to(tl.float32)
        probability = tl.load(Probabilities + (destination // 4) * 4 + (3 - delta), valid, 0)
        weight = probability.to(DValues.dtype.element_ty).to(tl.float32)
        contribution = (upstream * weight).to(DValues.dtype.element_ty).to(tl.float32)
        gradient += contribution
    tl.store(DValues + channel, gradient, channel < ELEMENTS)


class _TritonMix(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, values):
        _, length, heads, _ = values.shape
        rows = values.numel() // 4
        output = torch.empty_like(values)
        probabilities = torch.empty_like(logits)
        with torch.cuda.device(values.device):
            _mix_forward[(triton.cdiv(rows, 64),)](logits, values, output, probabilities, rows, length, heads, 64)
        ctx.save_for_backward(values, probabilities)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        if torch.is_grad_enabled():
            raise RuntimeError("Triton supports first-order gradients only.")
        values, probabilities = ctx.saved_tensors
        _, length, heads, _ = values.shape
        elements = values.numel()
        rows = elements // 4
        grad_output = grad_output.contiguous()
        grad_logits = grad_values = None
        with torch.cuda.device(values.device):
            if ctx.needs_input_grad[0]:
                grad_logits = torch.empty_like(probabilities)
                _logit_gradient[(triton.cdiv(rows, 64),)](
                    values, probabilities, grad_output, grad_logits, rows, length, heads, 64
                )
            if ctx.needs_input_grad[1]:
                grad_values = torch.empty_like(values)
                _value_gradient[(triton.cdiv(elements, 256),)](
                    probabilities, grad_output, grad_values, elements, length, heads, 256
                )
        return grad_logits, grad_values


def mix_triton(normalized_keys: Tensor, values: Tensor, pseudo_query: Tensor, window: int, eps: float) -> Tensor:
    d_k, d_v, groups = normalized_keys.shape[-1], values.shape[-1], pseudo_query.shape[-2]
    if (d_k, d_v, groups, window) != (64, 64, 16, 4):
        return mix_fla(normalized_keys, values, pseudo_query, min(window, normalized_keys.shape[1]), eps)

    # Invalid older slots are masked inside the kernels when T < 4.
    rotated_queries = normalize_and_rotate_queries(pseudo_query, 4, eps)
    logits = _WindowScores.apply(normalized_keys.float().contiguous(), rotated_queries.contiguous())
    return _TritonMix.apply(logits, values.contiguous())
