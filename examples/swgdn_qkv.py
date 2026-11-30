"""Fuse Q/K/V mixing and SiLU using three independent pseudo-query banks."""

import torch
from torch import nn
from torch.nn.functional import rms_norm

from swgdn import pseudo_query_mix_qkv


def main() -> None:
    torch.manual_seed(0)
    batch, length, heads, dim, groups = 2, 8, 3, 64, 16
    q, k, v = [
        torch.randn(batch, length, heads, dim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        for _ in range(3)
    ]
    banks = nn.Parameter(torch.empty(3, heads, groups, dim, device="cuda"))
    nn.init.normal_(banks, mean=0.0, std=dim**-0.5)

    normalized_keys = rms_norm(k.float(), (dim,), eps=1e-5)
    q_mixed, k_mixed, v_mixed = pseudo_query_mix_qkv(q, k, v, banks, window_size=4, normalized_keys=normalized_keys)
    sum(branch.square().mean() for branch in (q_mixed, k_mixed, v_mixed)).backward()
    assert all(tensor.grad is not None for tensor in (q, k, v, banks))
    print(f"Q/K/V output shapes {tuple(q_mixed.shape)}, {tuple(k_mixed.shape)}, {tuple(v_mixed.shape)}")


if __name__ == "__main__":
    main()
