"""Fused Triton Q/K/V mixing for the G16 configuration.

Only G=16 reaches this module; G1 dispatches to FlashAttention 2 in mixer.py.
Sequence length, batch size, head count, and tile counts are runtime arguments
so variable-length training reuses one compiled binary per structural config.
``WIDE`` selects 64-bit address arithmetic for shapes whose flat buffer offsets
can reach 2**31; smaller shapes keep the faster 32-bit path. Grids are flattened
into the x dimension because CUDA caps grid y/z at 65535.
"""

import torch
import triton
import triton.language as tl
from fla.modules.norm.layernorm import rms_norm
from torch import Tensor
from torch.autograd.function import once_differentiable

from .mixer import _device_capability, _wide_index_required


def _sink_like(tensor: Tensor) -> Tensor:
    """One-element stand-in for a gradient buffer that is not needed.

    Keeps kernel pointer signatures stable across needs_input_grad patterns;
    every access to a sink is guarded by a runtime flag.
    """
    return torch.empty(1, device=tensor.device, dtype=tensor.dtype)


@triton.jit
def _rotated(P, ah, delta, D: tl.constexpr, G: tl.constexpr,
             BD: tl.constexpr, BG: tl.constexpr):
    """Produce the relative RoPE tile consumed by the dot product in this program."""
    d = tl.arange(0, BD)
    g = tl.arange(0, BG)
    pair = (d + D // 2) % D
    x = tl.load(P + (ah * G + g[None, :]) * D + d[:, None],
                (d[:, None] < D) & (g[None, :] < G), 0)
    y = tl.load(P + (ah * G + g[None, :]) * D + pair[:, None],
                (d[:, None] < D) & (g[None, :] < G), 0)
    theta = delta * tl.exp((-2.0 * (d % (D // 2)) / D) * 9.210340371976184)
    sign = tl.where(d < D // 2, -1.0, 1.0)
    return x * tl.cos(theta)[:, None] + y * (sign * tl.sin(theta))[:, None]


@triton.jit
def _weights(K, P, b, h, ah, t, T, H,
             D: tl.constexpr, G: tl.constexpr, W: tl.constexpr, BT: tl.constexpr, BD: tl.constexpr,
             BG: tl.constexpr, BW: tl.constexpr):
    d = tl.arange(0, BD)
    w = tl.arange(0, BW)
    scores = tl.full((BT, BG, BW), 0, tl.float32)
    for delta in tl.static_range(W):
        key = tl.load(K + ((b * T + t[:, None] - delta) * H + h) * D + d[None, :],
                      (t[:, None] >= delta) & (t[:, None] < T) & (d[None, :] < D), 0)
        p = _rotated(P, ah, delta, D, G, BD, BG)
        s = tl.dot(key, p, input_precision="tf32x3") * (D ** -0.5)
        scores += tl.where(w[None, None, :] == delta, s[:, :, None], 0)
    valid = (t[:, None, None] >= w[None, None, :]) & (w[None, None, :] < W)
    scores = tl.where(valid, scores, -float("inf"))
    weights = tl.exp(scores - tl.max(scores, 2)[:, :, None])
    weights = weights / tl.sum(weights, 2)[:, :, None]
    return weights


@triton.jit
def _payload_sum(X, weights, b, h, t, T, H,
                 D: tl.constexpr, G: tl.constexpr, W: tl.constexpr,
                 BT: tl.constexpr, BG: tl.constexpr, BC: tl.constexpr, BW: tl.constexpr):
    g = tl.arange(0, BG)
    c = tl.arange(0, BC)
    w = tl.arange(0, BW)
    channel = g[:, None] * (D // G) + c[None, :]
    out = tl.full((BT, BG, BC), 0, tl.float32)
    for delta in tl.static_range(W):
        weight = tl.sum(tl.where(w[None, None, :] == delta, weights, 0), 2)
        weight = weight.to(X.dtype.element_ty).to(tl.float32)
        value = tl.load(X + ((b * T + t[:, None, None] - delta) * H + h) * D + channel[None, :, :],
                        (t[:, None, None] >= delta) & (t[:, None, None] < T)
                        & (g[None, :, None] < G) & (c[None, None, :] < D // G), 0).to(tl.float32)
        out += weight[:, :, None] * value
    return out.to(X.dtype.element_ty).to(tl.float32)


@triton.jit(do_not_specialize=["T", "H", "NT"])
def _forward(Q, K, V, KN, PN, O, T, H, NT,
             D: tl.constexpr, G: tl.constexpr, W: tl.constexpr,
             BT: tl.constexpr, BD: tl.constexpr, BG: tl.constexpr,
             BC: tl.constexpr, BW: tl.constexpr, WIDE: tl.constexpr):
    pid, a = tl.program_id(0), tl.program_id(1)
    tile, bh = pid % NT, pid // NT
    b, h = bh // H, bh % H
    if WIDE:
        b = b.to(tl.int64)
        h = h.to(tl.int64)
    ah = a * H + h
    t = tile * BT + tl.arange(0, BT)
    x = Q if a == 0 else (K if a == 1 else V)
    weights = _weights(KN, PN, b, h, ah, t, T, H, D, G, W, BT, BD, BG, BW)
    pre = _payload_sum(x, weights, b, h, t, T, H, D, G, W, BT, BG, BC, BW)
    out = pre * tl.sigmoid(pre)
    g, c = tl.arange(0, BG), tl.arange(0, BC)
    offsets = (((b * 3 + a) * T + t[:, None, None]) * H + h) * D + g[None, :, None] * (D // G) + c[None, None, :]
    tl.store(O + offsets, out, (t[:, None, None] < T) & (g[None, :, None] < G) & (c[None, None, :] < D // G))


@triton.jit(do_not_specialize=["T", "H", "NT", "need_q", "need_k", "need_v", "need_kn", "need_pn"])
def _backward(Q, K, V, KN, PN, DO, DQ, DK, DV, DKN, DPN,
              T, H, NT, need_q, need_k, need_v, need_kn, need_pn,
              D: tl.constexpr, G: tl.constexpr, W: tl.constexpr, BT: tl.constexpr,
              BD: tl.constexpr, BG: tl.constexpr, BC: tl.constexpr, BW: tl.constexpr,
              WIDE: tl.constexpr, NEED_SCORES: tl.constexpr):
    pid, a = tl.program_id(0), tl.program_id(1)
    tile, bh = pid % NT, pid // NT
    b, h = bh // H, bh % H
    if WIDE:
        b = b.to(tl.int64)
        h = h.to(tl.int64)
    ah = a * H + h
    t = tile * BT + tl.arange(0, BT)
    g, c, d, w = tl.arange(0, BG), tl.arange(0, BC), tl.arange(0, BD), tl.arange(0, BW)
    x = Q if a == 0 else (K if a == 1 else V)
    dx = DQ if a == 0 else (DK if a == 1 else DV)
    need_dx = need_q if a == 0 else (need_k if a == 1 else need_v)
    weights = _weights(KN, PN, b, h, ah, t, T, H, D, G, W, BT, BD, BG, BW)
    pre = _payload_sum(x, weights, b, h, t, T, H, D, G, W, BT, BG, BC, BW)
    channel = g[:, None] * (D // G) + c[None, :]
    valid = (t[:, None, None] < T) & (g[None, :, None] < G) & (c[None, None, :] < D // G)
    dout = tl.load(DO + (((b * 3 + a) * T + t[:, None, None]) * H + h) * D + channel[None, :, :], valid, 0).to(tl.float32)
    sig = tl.sigmoid(pre)
    dp = (dout * sig * (1 + pre * (1 - sig))).to(x.dtype.element_ty).to(tl.float32)
    dw = tl.full((BT, BG, BW), 0, tl.float32)
    for delta in tl.static_range(W):
        offsets = ((b * T + t[:, None, None] - delta) * H + h) * D + channel[None, :, :]
        mask = valid & (t[:, None, None] >= delta)
        value = tl.load(x + offsets, mask, 0).to(tl.float32)
        grad = tl.sum(dp * value, 2).to(x.dtype.element_ty).to(tl.float32)
        dw += tl.where(w[None, None, :] == delta, grad[:, :, None], 0)
        weight = tl.sum(tl.where(w[None, None, :] == delta, weights, 0), 2).to(x.dtype.element_ty).to(tl.float32)
        if need_dx:
            tl.atomic_add(dx + offsets, dp * weight[:, :, None], mask, sem="relaxed")
    if NEED_SCORES:
        ds = weights * (dw - tl.sum(dw * weights, 2)[:, :, None])
        ds = ds * (D ** -0.5)
        if need_kn:
            for delta in tl.static_range(W):
                s_kn = tl.sum(tl.where(w[None, None, :] == delta, ds, 0), 2)
                s_kn = tl.where((t[:, None] >= delta) & (t[:, None] < T) & (g[None, :] < G), s_kn, 0)
                rot_kn = _rotated(PN, ah, delta, D, G, BD, BG)
                dkn_tile = tl.dot(s_kn, tl.trans(rot_kn), input_precision="tf32x3")
                off_kn = ((b * T + t[:, None] - delta) * H + h) * D + d[None, :]
                msk_kn = (t[:, None] >= delta) & (t[:, None] < T) & (d[None, :] < D)
                tl.atomic_add(DKN + off_kn, dkn_tile, msk_kn, sem="relaxed")
        if need_pn:
            dparam = tl.full((BD, BG), 0, tl.float32)
            for delta in tl.static_range(W):
                s_pn = tl.sum(tl.where(w[None, None, :] == delta, ds, 0), 2)
                s_pn = tl.where((t[:, None] >= delta) & (t[:, None] < T) & (g[None, :] < G), s_pn, 0)
                off_pn = ((b * T + t[:, None] - delta) * H + h) * D + d[None, :]
                msk_pn = (t[:, None] >= delta) & (t[:, None] < T) & (d[None, :] < D)
                key_pn = tl.load(KN + off_pn, msk_pn, 0)
                dr_pn = tl.dot(tl.trans(key_pn), s_pn, input_precision="tf32x3")
                pair_pn = (d + D // 2) % D
                paired_pn = tl.gather(dr_pn, tl.broadcast_to(pair_pn[:, None], (BD, BG)), axis=0)
                theta_pn = delta * tl.exp((-2.0 * (d % (D // 2)) / D) * 9.210340371976184)
                sign_pn = tl.where(d < D // 2, 1.0, -1.0)
                dparam += dr_pn * tl.cos(theta_pn)[:, None] + paired_pn * (sign_pn * tl.sin(theta_pn))[:, None]
            tl.atomic_add(DPN + (ah * G + g[None, :]) * D + d[:, None], dparam,
                          (d[:, None] < D) & (g[None, :] < G), sem="relaxed")


@triton.jit(do_not_specialize=["H"])
def _backward_rotations(PN, R, H, D: tl.constexpr,
                        G: tl.constexpr, W: tl.constexpr, BR: tl.constexpr,
                        WIDE: tl.constexpr):
    h = tl.program_id(0)
    if WIDE:
        h = h.to(tl.int64)
    route, d = tl.arange(0, BR), tl.arange(0, D)
    a, delta, g = route // (W * G), (route // G) % W, route % G
    routes: tl.constexpr = 3 * W * G
    pair = (d + D // 2) % D
    x = tl.load(PN + ((a[:, None] * H + h) * G + g[:, None]) * D + d[None, :], a[:, None] < 3, 0)
    y = tl.load(PN + ((a[:, None] * H + h) * G + g[:, None]) * D + pair[None, :], a[:, None] < 3, 0)
    theta = delta[:, None] * tl.exp((-2.0 * (d[None, :] % (D // 2)) / D) * 9.210340371976184)
    sign = tl.where(d < D // 2, -1.0, 1.0)
    rotated = x * tl.cos(theta) + y * (sign[None, :] * tl.sin(theta))
    tl.store(R + (h * routes + route[:, None]) * D + d[None, :], rotated, route[:, None] < routes)


@triton.jit(do_not_specialize=["T", "H", "NT", "need_scores"])
def _backward_local(Q, K, V, SCORES, DO, DP, WEIGHTS, DS,
                    T, H, NT, need_scores,
                    D: tl.constexpr, G: tl.constexpr, W: tl.constexpr, BT: tl.constexpr,
                    BG: tl.constexpr, BC: tl.constexpr, BW: tl.constexpr,
                    WIDE: tl.constexpr):
    pid, a = tl.program_id(0), tl.program_id(1)
    tile, bh = pid % NT, pid // NT
    b, h = bh // H, bh % H
    if WIDE:
        b = b.to(tl.int64)
        h = h.to(tl.int64)
    ah = a * H + h
    t = tile * BT + tl.arange(0, BT)
    g, c, w = tl.arange(0, BG), tl.arange(0, BC), tl.arange(0, BW)
    x = Q if a == 0 else (K if a == 1 else V)
    score = tl.full((BT, BG, BW), 0, tl.float32)
    for delta in tl.static_range(W):
        route = (a * W + delta) * G + g
        offsets = ((b * H + h) * T + t[:, None] - delta) * (3 * W * G) + route[None, :]
        value = tl.load(SCORES + offsets, (t[:, None] >= delta) & (t[:, None] < T) & (g[None, :] < G), 0)
        score += tl.where(w[None, None, :] == delta, value[:, :, None], 0)
    causal = (t[:, None, None] >= w[None, None, :]) & (w[None, None, :] < W)
    score = tl.where(causal, score, -float("inf"))
    weights = tl.exp(score - tl.max(score, 2)[:, :, None])
    weights = weights / tl.sum(weights, 2)[:, :, None]
    pre = _payload_sum(x, weights, b, h, t, T, H, D, G, W, BT, BG, BC, BW)
    channel = g[:, None] * (D // G) + c[None, :]
    valid = (t[:, None, None] < T) & (g[None, :, None] < G) & (c[None, None, :] < D // G)
    dout = tl.load(DO + (((b * 3 + a) * T + t[:, None, None]) * H + h) * D + channel[None, :, :], valid, 0).to(tl.float32)
    sig = tl.sigmoid(pre)
    dp = (dout * sig * (1 + pre * (1 - sig))).to(x.dtype.element_ty).to(tl.float32)
    tl.store(DP + (((b * 3 + a) * T + t[:, None, None]) * H + h) * D + channel[None, :, :], dp, valid)
    weight_offsets = ((((b * 3 + a) * T + t[:, None, None]) * H + h) * G + g[None, :, None]) * W + w[None, None, :]
    tl.store(WEIGHTS + weight_offsets, weights, (t[:, None, None] < T) & (g[None, :, None] < G) & (w[None, None, :] < W))
    dw = tl.full((BT, BG, BW), 0, tl.float32)
    for delta in tl.static_range(W):
        offsets = ((b * T + t[:, None, None] - delta) * H + h) * D + channel[None, :, :]
        mask = valid & (t[:, None, None] >= delta)
        value = tl.load(x + offsets, mask, 0).to(tl.float32)
        grad = tl.sum(dp * value, 2).to(x.dtype.element_ty).to(tl.float32)
        dw += tl.where(w[None, None, :] == delta, grad[:, :, None], 0)
    if need_scores:
        ds = weights * (dw - tl.sum(dw * weights, 2)[:, :, None])
        ds = ds * (D ** -0.5)
        ds_offsets = (((b * H + h) * T + t[:, None, None]) * 3 + a) * W * G + w[None, None, :] * G + g[None, :, None]
        tl.store(DS + ds_offsets, ds, (t[:, None, None] < T) & (g[None, :, None] < G) & (w[None, None, :] < W))


@triton.jit(do_not_specialize=["T", "H", "NT"])
def _backward_scores(KN, R, OUT, T, H, NT, D: tl.constexpr,
                     G: tl.constexpr, W: tl.constexpr, BT: tl.constexpr,
                     WIDE: tl.constexpr):
    pid = tl.program_id(0)
    tile, bh = pid % NT, pid // NT
    b, h = bh // H, bh % H
    if WIDE:
        b = b.to(tl.int64)
        h = h.to(tl.int64)
    t, d = tile * BT + tl.arange(0, BT), tl.arange(0, D)
    wg = tl.arange(0, W * G)
    routes: tl.constexpr = 3 * W * G
    key = tl.load(KN + ((b * T + t[:, None]) * H + h) * D + d[None, :], t[:, None] < T, 0)
    # Three branch-local dots avoid padding the route axis to a power of two:
    # [BT, D] x [D, W*G] each, instead of one [BT, D] x [D, 256] with 25% dead lanes.
    for a in tl.static_range(3):
        rotated = tl.load(R + (h * routes + a * W * G + wg[None, :]) * D + d[:, None])
        score = tl.dot(key, rotated, input_precision="tf32x3") * (D ** -.5)
        tl.store(OUT + ((b * H + h) * T + t[:, None]) * routes + a * W * G + wg[None, :],
                 score, t[:, None] < T)


@triton.jit(do_not_specialize=["T", "B", "H"])
def _backward_param_reduce(PARTIAL, DPN, T, B, H,
                           D: tl.constexpr, G: tl.constexpr, W: tl.constexpr,
                           BT: tl.constexpr, BP: tl.constexpr, WIDE: tl.constexpr):
    ah, group = tl.program_id(0), tl.program_id(1)
    a, h = ah // H, ah % H
    if WIDE:
        ah = ah.to(tl.int64)
        h = h.to(tl.int64)
    d = tl.arange(0, D)
    parts = B * tl.cdiv(T, BT)
    routes: tl.constexpr = 3 * W * G
    dn = tl.full((D,), 0, tl.float32)
    for delta in tl.static_range(W):
        route = (a * W + delta) * G + group
        dr = tl.full((D,), 0, tl.float32)
        # Chunked reduction: a fixed BP tile keeps register pressure bounded
        # for any batch size, unlike a single next_power_of_2(parts) tile.
        for chunk in range(0, parts, BP):
            part = chunk + tl.arange(0, BP)
            offset = ((h * parts + part[:, None]) * routes + route) * D + d[None, :]
            value = tl.load(PARTIAL + offset, part[:, None] < parts, 0)
            dr += tl.sum(value, 0)
        pair = (d + D // 2) % D
        paired = tl.gather(dr, pair, 0)
        theta = delta * tl.exp((-2.0 * (d % (D // 2)) / D) * 9.210340371976184)
        sign = tl.where(d < D // 2, 1.0, -1.0)
        dn += dr * tl.cos(theta) + paired * (sign * tl.sin(theta))
    tl.store(DPN + (ah * G + group) * D + d, dn)


@triton.jit(do_not_specialize=["T", "H", "NT", "need_q", "need_k", "need_v", "need_kn"])
def _backward_inputs(DS, ROTATED, DP, WEIGHTS, DQ, DK, DV, DKN,
                     T, H, NT, need_q, need_k, need_v, need_kn,
                     D: tl.constexpr, G: tl.constexpr, W: tl.constexpr,
                     BT: tl.constexpr, WIDE: tl.constexpr):
    pid = tl.program_id(0)
    tile, bh = pid % NT, pid // NT
    b, h = bh // H, bh % H
    if WIDE:
        b = b.to(tl.int64)
        h = h.to(tl.int64)
    t, r, d = tile * BT + tl.arange(0, BT), tl.arange(0, W * G), tl.arange(0, D)
    delta = r // G
    routes: tl.constexpr = 3 * W * G
    xoff = ((b * T + t[:, None]) * H + h) * D + d[None, :]
    if need_kn:
        dn = tl.full((BT, D), 0, tl.float32)
        for branch in range(3):
            future = t[:, None] + delta[None, :]
            offset = ((b * H + h) * T + future) * routes + branch * W * G + r[None, :]
            s = tl.load(DS + offset, future < T, 0)
            p = tl.load(ROTATED + (h * routes + branch * W * G + r[:, None]) * D + d[None, :])
            dn += tl.dot(s, p, input_precision="tf32x3")
        tl.store(DKN + xoff, dn, t[:, None] < T)
    for branch in tl.static_range(3):
        need = need_q if branch == 0 else (need_k if branch == 1 else need_v)
        if need:
            direct = tl.full((BT, D), 0, tl.float32)
            for offset in tl.static_range(W):
                source = t + offset
                dp = tl.load(DP + (((b * 3 + branch) * T + source[:, None]) * H + h) * D + d[None, :], source[:, None] < T, 0).to(tl.float32)
                wg = d // (D // G)
                weight = tl.load(WEIGHTS + ((((b * 3 + branch) * T + source[:, None]) * H + h) * G + wg[None, :]) * W + offset, source[:, None] < T, 0).to(tl.float32)
                direct += dp * weight
            if branch == 0:
                tl.store(DQ + xoff, direct, t[:, None] < T)
            elif branch == 1:
                tl.store(DK + xoff, direct, t[:, None] < T)
            else:
                tl.store(DV + xoff, direct, t[:, None] < T)


@triton.jit(do_not_specialize=["T", "H", "NT", "B"])
def _backward_param_partials(KN, DS, PARTIAL, T, H, NT, B,
                             D: tl.constexpr, G: tl.constexpr, W: tl.constexpr,
                             BT: tl.constexpr, WIDE: tl.constexpr):
    pid, branch = tl.program_id(0), tl.program_id(1)
    tile, bh = pid % NT, pid // NT
    b, h = bh // H, bh % H
    if WIDE:
        b = b.to(tl.int64)
        h = h.to(tl.int64)
    t, r, d = tile * BT + tl.arange(0, BT), tl.arange(0, W * G), tl.arange(0, D)
    routes: tl.constexpr = 3 * W * G
    future = t[:, None] + r[None, :] // G
    s = tl.load(DS + ((b * H + h) * T + future) * routes + branch * W * G + r[None, :], future < T, 0)
    key = tl.load(KN + ((b * T + t[:, None]) * H + h) * D + d[None, :], t[:, None] < T, 0)
    dr = tl.dot(tl.trans(s), key, input_precision="tf32x3")
    part = b * tl.cdiv(T, BT) + tile
    parts = B * tl.cdiv(T, BT)
    tl.store(PARTIAL + ((h * parts + part) * routes + branch * W * G + r[:, None]) * D + d[None, :], dr)


class _FusedQKV(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, kn, pn, window):
        b, t, h, d = k.shape
        groups = pn.shape[-2]
        w = min(window, t)
        out = torch.empty((b, 3, t, h * d), device=k.device, dtype=q.dtype)
        constants = dict(D=d, G=groups, W=w,
                         BT=32, BD=max(16, triton.next_power_of_2(d)),
                         BG=max(16, triton.next_power_of_2(groups)),
                         BC=triton.next_power_of_2(d // groups), BW=triton.next_power_of_2(w),
                         WIDE=_wide_index_required(b, t, h, d, groups, w))
        nt = triton.cdiv(t, 32)
        long_g16 = (d, groups, w) == (64, 16, 4) and t >= 1024
        tuned_sm120 = long_g16 and q.dtype == torch.bfloat16 and _device_capability(k.device) == (12, 0)
        _forward[(nt * b * h, 3)](q, k, v, kn, pn, out, t, h, nt, **constants,
                                 num_warps=2 if tuned_sm120 else 4)
        ctx.save_for_backward(q, k, v, kn, pn)
        # The local backward has reductions within each token, independent of the time tile.
        backward_tile = 8 if tuned_sm120 else (64 if long_g16 else 32)
        ctx.constants = constants | {"BT": backward_tile}
        ctx.shape = (b, t, h)
        ctx.nt_backward = triton.cdiv(t, backward_tile)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, do):
        need_q, need_k, need_v, need_kn, need_pn = ctx.needs_input_grad[:5]
        if not (need_q or need_k or need_v or need_kn or need_pn):
            return None, None, None, None, None, None
        q, k, v, kn, pn = ctx.saved_tensors
        b, t, h = ctx.shape
        d, g, w = ctx.constants["D"], ctx.constants["G"], ctx.constants["W"]
        wide = ctx.constants["WIDE"]
        # Score gradients feed both DKN and DPN; a frozen KN still needs the
        # full score path whenever PN requires a gradient.
        need_scores = need_kn or need_pn
        do = do.contiguous()
        # Long D64/G16/W4 runs use input tiles with exclusive gradient writes.
        if d == 64 and t >= 1024 and g == 16 and w == 4 and q.dtype in (torch.float32, torch.bfloat16):
            routes = 3 * w * g
            br = triton.next_power_of_2(routes)
            dq = torch.empty_like(q) if need_q else _sink_like(q)
            dk = torch.empty_like(k) if need_k else _sink_like(k)
            dv = torch.empty_like(v) if need_v else _sink_like(v)
            dkn = torch.empty_like(kn) if need_kn else _sink_like(kn)
            dpn = torch.empty_like(pn) if need_pn else _sink_like(pn)
            dp = torch.empty((b, 3, t, h, d), device=k.device, dtype=q.dtype)
            weights = torch.empty((b, 3, t, h, g, w), device=k.device, dtype=q.dtype)
            ds = (torch.empty((b, h, t, 3, w, g), device=k.device, dtype=torch.float32)
                  if need_scores else _sink_like(kn))
            rotations = torch.empty((h, routes, d), device=k.device, dtype=torch.float32)
            scores = torch.empty((b, h, t, 3, w, g), device=k.device, dtype=torch.float32)
            nt32 = triton.cdiv(t, 32)
            _backward_rotations[(h,)](pn, rotations, h, d, g, w, br, wide)
            _backward_scores[(nt32 * b * h,)](kn, rotations, scores, t, h, nt32, d, g, w, 32, wide)
            _backward_local[(ctx.nt_backward * b * h, 3)](
                q, k, v, scores, do, dp, weights, ds, t, h, ctx.nt_backward, int(need_scores),
                D=d, G=g, W=w, BT=ctx.constants["BT"], BG=ctx.constants["BG"],
                BC=ctx.constants["BC"], BW=ctx.constants["BW"], WIDE=wide)
            if need_kn or need_q or need_k or need_v:
                _backward_inputs[(nt32 * b * h,)](
                    ds, rotations, dp, weights, dq, dk, dv, dkn,
                    t, h, nt32, int(need_q), int(need_k), int(need_v), int(need_kn), d, g, w, 32, wide)
            if need_pn:
                nt64 = triton.cdiv(t, 64)
                partial = torch.empty((h, b * nt64, routes, d), device=k.device, dtype=torch.float32)
                _backward_param_partials[(nt64 * b * h, 3)](kn, ds, partial, t, h, nt64, b, d, g, w, 64, wide)
                _backward_param_reduce[(3 * h, g)](partial, dpn, t, b, h, d, g, w, 64, 64, wide)
            return (dq if need_q else None, dk if need_k else None, dv if need_v else None,
                    dkn if need_kn else None, dpn if need_pn else None, None)

        dq = torch.zeros_like(q, dtype=torch.float32) if need_q else _sink_like(kn)
        dk = torch.zeros_like(k, dtype=torch.float32) if need_k else _sink_like(kn)
        dv = torch.zeros_like(v, dtype=torch.float32) if need_v else _sink_like(kn)
        dkn = torch.zeros_like(kn) if need_kn else _sink_like(kn)
        dpn = torch.zeros_like(pn) if need_pn else _sink_like(pn)
        nt = ctx.nt_backward
        _backward[(nt * b * h, 3)](q, k, v, kn, pn, do, dq, dk, dv, dkn, dpn,
                                  t, h, nt, int(need_q), int(need_k), int(need_v), int(need_kn), int(need_pn),
                                  **ctx.constants, NEED_SCORES=need_scores)
        return (dq.to(q.dtype) if need_q else None, dk.to(k.dtype) if need_k else None,
                dv.to(v.dtype) if need_v else None, dkn if need_kn else None,
                dpn if need_pn else None, None)


def mix_qkv(q: Tensor, k: Tensor, v: Tensor, normalized_keys: Tensor,
            pseudo_query: Tensor, window: int, eps: float) -> tuple[Tensor, Tensor, Tensor]:
    """Fuse Q/K/V mixing for G=16; the public dispatcher routes G1 to FlashAttention."""
    assert pseudo_query.shape[-2] == 16, "the fused Triton path serves G=16 only"
    q, k, v = (x.contiguous() for x in (q, k, v))
    normalized_queries = rms_norm(pseudo_query.float().contiguous(), weight=None, bias=None, eps=eps)
    mixed = _FusedQKV.apply(q, k, v, normalized_keys.float().contiguous(), normalized_queries, window)
    return mixed.unflatten(-1, (k.shape[2], k.shape[3])).unbind(dim=1)