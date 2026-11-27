"""Train with an internal or externally supplied pseudo-query parameter."""

import torch

from swgdn import PseudoQueryMixer, pseudo_query_mix


def main() -> None:
    torch.manual_seed(0)
    keys = torch.randn(2, 16, 12, 80)
    values = torch.randn(2, 16, 12, 64)

    mixer = PseudoQueryMixer(d_k=80, d_v=64, group_size=7, window_size=5, num_heads=12)
    mixed = mixer(keys, values)
    mixed.square().mean().backward()
    assert mixer.pseudo_query.grad is not None

    shared = torch.nn.Parameter(torch.randn(7, 80) * 80**-0.5)
    mixed_shared = pseudo_query_mix(keys, values, shared, window_size=5)
    mixed_shared.square().mean().backward()
    assert shared.grad is not None
    print(f"Per-head output {tuple(mixed.shape)}, shared output {tuple(mixed_shared.shape)}")


if __name__ == "__main__":
    main()
