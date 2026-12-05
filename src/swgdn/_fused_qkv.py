"""Triton Q/K/V fusion adapted from the SWGDN research mixer."""

import torch
import triton
import triton.language as tl
from fla.modules.norm.layernorm import rms_norm
from torch.autograd.function import once_differentiable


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
def _weights(K, P, b, h, ah, t, T: tl.constexpr, H: tl.constexpr,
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
def _payload_sum(X, weights, b, h, t, T: tl.constexpr, H: tl.constexpr,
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


@triton.jit
def _forward(Q, K, V, KN, PN, O, T: tl.constexpr, H: tl.constexpr,
             D: tl.constexpr, G: tl.constexpr, W: tl.constexpr,
             BT: tl.constexpr, BD: tl.constexpr, BG: tl.constexpr,
             BC: tl.constexpr, BW: tl.constexpr):
    tile, bh, a = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    b, h = bh // H, bh % H
    t = tile * BT + tl.arange(0, BT)
    x = Q if a == 0 else (K if a == 1 else V)
    weights = _weights(KN, PN, b, h, a * H + h, t, T, H, D, G, W, BT, BD, BG, BW)
    pre = _payload_sum(x, weights, b, h, t, T, H, D, G, W, BT, BG, BC, BW)
    out = pre * tl.sigmoid(pre)
    g, c = tl.arange(0, BG), tl.arange(0, BC)
    offsets = (((b * 3 + a) * T + t[:, None, None]) * H + h) * D + g[None, :, None] * (D // G) + c[None, None, :]
    tl.store(O + offsets, out, (t[:, None, None] < T) & (g[None, :, None] < G) & (c[None, None, :] < D // G))


@triton.jit
def _backward(Q, K, V, KN, PN, DO, DQ, DK, DV, DKN, DPN,
              T: tl.constexpr, H: tl.constexpr, D: tl.constexpr, G: tl.constexpr,
              W: tl.constexpr, BT: tl.constexpr,
              BD: tl.constexpr, BG: tl.constexpr, BC: tl.constexpr, BW: tl.constexpr):
    tile, bh, a = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    b, h = bh // H, bh % H
    ah = a * H + h
    t = tile * BT + tl.arange(0, BT)
    g, c, d, w = tl.arange(0, BG), tl.arange(0, BC), tl.arange(0, BD), tl.arange(0, BW)
    x = Q if a == 0 else (K if a == 1 else V)
    dx = DQ if a == 0 else (DK if a == 1 else DV)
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
        tl.atomic_add(dx + offsets, dp * weight[:, :, None], mask, sem="relaxed")
    ds = weights * (dw - tl.sum(dw * weights, 2)[:, :, None])
    ds = ds * (D ** -0.5)
    dparam = tl.full((BD, BG), 0, tl.float32)
    for delta in tl.static_range(W):
        s = tl.sum(tl.where(w[None, None, :] == delta, ds, 0), 2)
        s = tl.where((t[:, None] >= delta) & (t[:, None] < T) & (g[None, :] < G), s, 0)
        rotated = _rotated(PN, ah, delta, D, G, BD, BG)
        dk = tl.dot(s, tl.trans(rotated), input_precision="tf32x3")
        offsets = ((b * T + t[:, None] - delta) * H + h) * D + d[None, :]
        mask = (t[:, None] >= delta) & (t[:, None] < T) & (d[None, :] < D)
        tl.atomic_add(DKN + offsets, dk, mask, sem="relaxed")
        key = tl.load(KN + offsets, mask, 0)
        dr = tl.dot(tl.trans(key), s, input_precision="tf32x3")
        pair = (d + D // 2) % D
        paired = tl.gather(dr, tl.broadcast_to(pair[:, None], (BD, BG)), axis=0)
        theta = delta * tl.exp((-2.0 * (d % (D // 2)) / D) * 9.210340371976184)
        sign = tl.where(d < D // 2, 1.0, -1.0)
        dparam += dr * tl.cos(theta)[:, None] + paired * (sign * tl.sin(theta))[:, None]
    tl.atomic_add(DPN + (ah * G + g[None, :]) * D + d[:, None], dparam,
                  (d[:, None] < D) & (g[None, :] < G), sem="relaxed")


@triton.jit
def _backward_rotations(PN, R, H: tl.constexpr, D: tl.constexpr,
                       G: tl.constexpr, W: tl.constexpr, BR: tl.constexpr):
    h = tl.program_id(0)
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


@triton.jit
def _backward_local(Q, K, V, SCORES, DO, DP, WEIGHTS, DS,
              T: tl.constexpr, H: tl.constexpr, D: tl.constexpr, G: tl.constexpr,
              W: tl.constexpr, BT: tl.constexpr,
              BG: tl.constexpr, BC: tl.constexpr, BW: tl.constexpr):
    tile, bh, a = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    b, h = bh // H, bh % H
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
    ds = weights * (dw - tl.sum(dw * weights, 2)[:, :, None])
    ds = ds * (D ** -0.5)
    ds_offsets = (((b * H + h) * T + t[:, None, None]) * 3 + a) * W * G + w[None, None, :] * G + g[None, :, None]
    tl.store(DS + ds_offsets, ds, (t[:, None, None] < T) & (g[None, :, None] < G) & (w[None, None, :] < W))


@triton.jit
def _backward_scores(KN, R, OUT, T: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
                  G: tl.constexpr, W: tl.constexpr, BT: tl.constexpr):
    tile, bh = tl.program_id(0), tl.program_id(1)
    b, h = bh // H, bh % H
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


@triton.jit
def _backward_param_reduce(PARTIAL, DPN, T: tl.constexpr, B: tl.constexpr,
                          H: tl.constexpr, D: tl.constexpr, G: tl.constexpr, W: tl.constexpr,
                          BT: tl.constexpr, BP: tl.constexpr):
    ah, group = tl.program_id(0), tl.program_id(1)
    a, h = ah // H, ah % H
    d = tl.arange(0, D)
    parts: tl.constexpr = B * tl.cdiv(T, BT)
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


@triton.jit
def _backward_inputs(DS, ROTATED, DP, WEIGHTS, DQ, DK, DV, DKN,
                    T: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
                    G: tl.constexpr, W: tl.constexpr,
                    BT: tl.constexpr):
    tile, bh = tl.program_id(0), tl.program_id(1)
    b, h = bh // H, bh % H
    t, r, d = tile * BT + tl.arange(0, BT), tl.arange(0, W * G), tl.arange(0, D)
    delta = r // G
    routes: tl.constexpr = 3 * W * G
    dn = tl.full((BT, D), 0, tl.float32)
    for branch in range(3):
        future = t[:, None] + delta[None, :]
        offset = ((b * H + h) * T + future) * routes + branch * W * G + r[None, :]
        s = tl.load(DS + offset, future < T, 0)
        p = tl.load(ROTATED + (h * routes + branch * W * G + r[:, None]) * D + d[None, :])
        dn += tl.dot(s, p, input_precision="tf32x3")
    xoff = ((b * T + t[:, None]) * H + h) * D + d[None, :]
    tl.store(DKN + xoff, dn, t[:, None] < T)
    for branch in tl.static_range(3):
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


@triton.jit
def _backward_param_partials(KN, DS, PARTIAL, T: tl.constexpr, H: tl.constexpr,
                   D: tl.constexpr, G: tl.constexpr, W: tl.constexpr,
                   BT: tl.constexpr, B: tl.constexpr):
    tile, bh, branch = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    b, h = bh // H, bh % H
    t, r, d = tile * BT + tl.arange(0, BT), tl.arange(0, W * G), tl.arange(0, D)
    routes: tl.constexpr = 3 * W * G
    future = t[:, None] + r[None, :] // G
    s = tl.load(DS + ((b * H + h) * T + future) * routes + branch * W * G + r[None, :], future < T, 0)
    key = tl.load(KN + ((b * T + t[:, None]) * H + h) * D + d[None, :], t[:, None] < T, 0)
    dr = tl.dot(tl.trans(s), key, input_precision="tf32x3")
    part = b * tl.cdiv(T, BT) + tile
    parts: tl.constexpr = B * tl.cdiv(T, BT)
    tl.store(PARTIAL + ((h * parts + part) * routes + branch * W * G + r[:, None]) * D + d[None, :], dr)



class _FusedQKV(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, kn, pn, window):
        b, t, h, d = k.shape
        groups = pn.shape[-2]
        w = min(window, t)
        out = torch.empty((b, 3, t, h * d), device=k.device, dtype=q.dtype)
        constants = dict(T=t, H=h, D=d, G=groups, W=w,
                         BT=32, BD=max(16, triton.next_power_of_2(d)),
                         BG=max(16, triton.next_power_of_2(groups)),
                         BC=triton.next_power_of_2(d // groups), BW=triton.next_power_of_2(w))
        grid = (triton.cdiv(t, constants["BT"]), b * h, 3)
        long_g16 = (d, groups, w) == (64, 16, 4) and t >= 1024
        tuned_sm120 = long_g16 and q.dtype == torch.bfloat16 and torch.cuda.get_device_capability(k.device) == (12, 0)
        _forward[grid](q, k, v, kn, pn, out, **constants, num_warps=2 if tuned_sm120 else 4)
        ctx.save_for_backward(q, k, v, kn, pn)
        # The local backward has reductions within each token, independent of the time tile.
        backward_tile = 64 if long_g16 else 32
        if tuned_sm120:
            backward_tile = 8
        ctx.constants = constants | {"BT": backward_tile}
        ctx.grid = (triton.cdiv(t, backward_tile), b * h, 3)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, do):
        q, k, v, kn, pn = ctx.saved_tensors
        # Long D64/G16/W4 runs use input tiles with exclusive gradient writes.
        if (k.shape[3] == 64 and k.shape[1] >= 1024
                and ctx.constants["G"] == 16 and ctx.constants["W"] == 4
                and q.dtype in (torch.float32, torch.bfloat16)):
            b, t, h, d = k.shape
            g, w = ctx.constants["G"], ctx.constants["W"]
            routes = 3 * w * g
            br = triton.next_power_of_2(routes)
            dq, dk, dv, dkn = [torch.empty_like(x) for x in (q, k, v, kn)]
            dpn = torch.empty_like(pn)
            dp = torch.empty((b, 3, t, h, d), device=k.device, dtype=q.dtype)
            weights = torch.empty((b, 3, t, h, g, w), device=k.device, dtype=q.dtype)
            ds = torch.empty((b, h, t, 3, w, g), device=k.device, dtype=torch.float32)
            rotations = torch.empty((h, routes, d), device=k.device, dtype=torch.float32)
            scores = torch.empty_like(ds)
            parts = b * triton.cdiv(t, 64)
            partial = torch.empty((h, parts, routes, d), device=k.device, dtype=torch.float32)
            _backward_rotations[(h,)](pn, rotations, h, d, g, w, br)
            _backward_scores[(triton.cdiv(t, 32), b * h)](kn, rotations, scores, t, h, d, g, w, 32)
            _backward_local[ctx.grid](q, k, v, scores, do.contiguous(), dp, weights, ds,
                                      T=t, H=h, D=d, G=g, W=w, BT=ctx.constants["BT"],
                                      BG=ctx.constants["BG"], BC=ctx.constants["BC"], BW=ctx.constants["BW"])
            _backward_inputs[(triton.cdiv(t, 32), b * h)](
                ds, rotations, dp, weights, dq, dk, dv, dkn, t, h, d, g, w, 32
            )
            _backward_param_partials[(triton.cdiv(t, 64), b * h, 3)](kn, ds, partial, t, h, d, g, w, 64, b)
            _backward_param_reduce[(3 * h, g)](partial, dpn, t, b, h, d, g, w, 64, 64)
        else:
            dq, dk, dv = [torch.zeros_like(x, dtype=torch.float32) for x in (q, k, v)]
            dkn, dpn = torch.zeros_like(kn), torch.zeros_like(pn)
            _backward[ctx.grid](q, k, v, kn, pn, do.contiguous(), dq, dk, dv, dkn, dpn, **ctx.constants)
        return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype), dkn, dpn, None


def mix_qkv(q, k, v, normalized_keys, pseudo_query, window, eps):
    q, k, v = (x.contiguous() for x in (q, k, v))
    normalized_queries = rms_norm(pseudo_query.float().contiguous(), weight=None, bias=None, eps=eps)
    mixed = _FusedQKV.apply(q, k, v, normalized_keys.float().contiguous(), normalized_queries, window)
    return mixed.unflatten(-1, (k.shape[2], k.shape[3])).unbind(dim=1)
