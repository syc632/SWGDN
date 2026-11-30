"""Train with an internal or externally supplied pseudo-query parameter."""

import torch
from torch.nn.functional import rms_norm

from swgdn import PseudoQueryMixer, pseudo_query_mix


def main() -> None:
    torch.manual_seed(0)
    keys = torch.randn(2, 16, 12, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    values = torch.randn_like(keys)
    normalized_keys = rms_norm(keys.float(), (keys.shape[-1],), eps=1e-5)

    mixer = PseudoQueryMixer(d_k=64, d_v=64, group_size=16, window_size=4, num_heads=12).cuda()
    mixed = mixer(normalized_keys, values)

    shared = torch.nn.Parameter(torch.randn(16, 64, device="cuda") * 64**-0.5)
    mixed_shared = pseudo_query_mix(normalized_keys, values, shared, window_size=4)
    (mixed.square().mean() + mixed_shared.square().mean()).backward()
    assert all(tensor.grad is not None for tensor in (keys, mixer.pseudo_query, shared))
    print(f"Per-head output {tuple(mixed.shape)}, shared output {tuple(mixed_shared.shape)}")


if __name__ == "__main__":
    main()
