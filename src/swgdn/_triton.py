"""Fused four-position softmax and mixing for 16 groups of four channels."""

import torch
import triton
import triton.language as tl

try:
    from ._fla import normalize_and_rotate as fla_normalize_and_rotate
except (ImportError, OSError):
    fla_normalize_and_rotate = None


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
            raise RuntimeError('Triton supports first-order gradients only. Use backend="torch" for higher-order gradients.')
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


def mix_windows(logits, values):
    return _TritonMix.apply(logits.contiguous(), values.contiguous())
