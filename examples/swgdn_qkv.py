"""Mix Q/K/V with three independent pseudo-query banks and original K scores."""

import torch
from torch import nn
from torch.nn import functional as F

from swgdn import pseudo_query_mix


def main() -> None:
    torch.manual_seed(0)
    batch, length, heads, d_k, d_v, groups = 2, 8, 3, 64, 32, 16
    q, k, v = [torch.randn(batch, length, heads, dim, requires_grad=True) for dim in (d_k, d_k, d_v)]
    banks = nn.ParameterList([nn.Parameter(torch.empty(heads, groups, d_k)) for _ in range(3)])
    for bank in banks:
        nn.init.normal_(bank, mean=0.0, std=d_k**-0.5)

    q_mixed, k_mixed, v_mixed = [
        F.silu(pseudo_query_mix(k, payload, bank, window_size=4))
        for payload, bank in zip((q, k, v), banks)
    ]
    sum(branch.square().mean() for branch in (q_mixed, k_mixed, v_mixed)).backward()
    assert all(tensor.grad is not None for tensor in (q, k, v, *banks))
    print(f"Q/K/V output shapes {tuple(q_mixed.shape)}, {tuple(k_mixed.shape)}, {tuple(v_mixed.shape)}")


if __name__ == "__main__":
    main()
