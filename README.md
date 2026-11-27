# SWGDN pseudo-query mixer

`swgdn` is a standalone PyTorch operator for causal sliding-window mixing. Learned pseudo-queries score the original keys, and the resulting window weights mix any per-token payload with matching batch, sequence, and head axes.

## Install

Use Python 3.10+ and PyTorch 2.7+. To control whether PyTorch is a CPU or CUDA build, install the appropriate [PyTorch wheel](https://pytorch.org/get-started/locally/) first. Then run these commands from the repository root.

```sh
python -m pip install .
python examples/basic.py
python examples/swgdn_qkv.py
```

To run the tests, use `python -m pip install ".[test]"` followed by `python -m pytest -q`. A standard CPU installation can run the full PyTorch path, with CUDA-specific tests skipped.

## Module with its own parameter

```python
import torch
from swgdn import PseudoQueryMixer

keys = torch.randn(2, 16, 12, 80)    # [B, T, H, d_k]
values = torch.randn(2, 16, 12, 64)  # [B, T, H, d_v]
mixer = PseudoQueryMixer(d_k=80, d_v=64, group_size=7, window_size=5, num_heads=12)
out = mixer(keys, values)            # [B, T, H, d_v]
```

`group_size` is the number of pseudo-queries **per head**, denoted by `G`. The module creates and reuses an `nn.Parameter` named `pseudo_query`, with normal initialization of mean `0` and standard deviation `d_k**-0.5`. With `num_heads=H` its shape is `[H,G,d_k]`. Omit `num_heads` to share one `[G,d_k]` parameter across heads. You can reinitialize it in place, for example with `torch.nn.init.normal_(mixer.pseudo_query, std=0.02)`.

## Function with an external parameter

```python
import torch
from swgdn import pseudo_query_mix

keys = torch.randn(1, 8, 2, 6)
values = torch.randn(1, 8, 2, 5)
pseudo_query = torch.nn.Parameter(torch.randn(7, 6) * 6**-0.5)
out = pseudo_query_mix(keys, values, pseudo_query, window_size=5)
out.square().mean().backward()
```

The function infers `d_k`, `d_v`, and `G` from the input shapes. Pass `[G,d_k]` to share the queries and accumulate their gradients across heads, or `[H,G,d_k]` for independent per-head queries. The inputs live on one device. `d_k` must be positive and even, and `d_v`, `G`, and `window_size` may be any positive integers. `G` can be chosen independently of either feature dimension.

## Scoring and channel mapping

For output position `t` and source position `t - δ`, the score is the dot product of the RMS-normalized key and the RMS-normalized pseudo-query rotated by relative RoPE at `+δ`, divided by `sqrt(d_k)`. RoPE uses base `10000` and pairs the two halves of the feature vector. The default RMSNorm epsilon is `1e-5`. Each pseudo-query takes a softmax over its own valid causal positions, including the current position. The first `window_size - 1` positions use their available history.

- For `G <= d_v`, channel `c` uses pseudo-query `floor(c * G / d_v)`. For `d_v=64, G=3` the three queries serve `22`, `21`, and `21` consecutive channels. When `G` divides `d_v`, this is the original equal-width grouping.
- For `G > d_v`, query `g` is assigned to channel `floor(g * d_v / G)`. Each channel averages its assigned queries' **post-softmax** weights. For `G=3, d_v=2`, suppose the three queries have window weights `(0.8, 0.2)`, `(0.6, 0.4)`, and `(0.1, 0.9)`. Channel 0 uses `(0.7, 0.3)` and channel 1 uses `(0.1, 0.9)` to mix its values. This extends equal-width grouping to allow multiple queries per channel.

Scores and the mapping use FP64 for FP64 keys and FP32 otherwise. The mapped weights are cast to the payload dtype before mixing. Inside the operator, autocast is disabled. The output is the weighted sum, with the same shape, device, and dtype as `values`.

## SWGDN Q/K/V usage

Three independent pseudo-query banks score the same original `k`. Then the caller applies SiLU once per mixed branch. The banks can also be parameters of three `PseudoQueryMixer` modules.

```python
import torch.nn.functional as F

# p_q, p_k, and p_v are independently learned; each ends in [G, k.shape[-1]].
q_mixed = F.silu(pseudo_query_mix(k, q, p_q, window_size=4))
k_mixed = F.silu(pseudo_query_mix(k, k, p_k, window_size=4))
v_mixed = F.silu(pseudo_query_mix(k, v, p_v, window_size=4))
```

## Backends

| `backend` | Coverage |
| --- | --- |
| `"torch"` | All supported shapes and head layouts, including non-contiguous tensors and independently chosen FP16, BF16, FP32, or FP64 inputs. Uses PyTorch autograd and supports higher-order derivatives. |
| `"triton"` | Linux and WSL with NVIDIA CUDA compute capability 8.0+, `d_k=d_v=64`, `G=16`, `window_size=4`, `T>=4`, and a nonempty batch. Keys and values must both be FP32 or both BF16. Queries may be FP32 or match the keys. Supports both head layouts and first-order gradients for all three inputs. |
| `"auto"` | Uses Triton when available for a supported input. Uses PyTorch otherwise. |

The Triton specialization fuses softmax with value mixing and computes logits and value gradients in the same backend. Dot products use PyTorch. To reuse FLA's affine-free RMSNorm and split-half RoPE for the Triton path, install the optional extra on Linux or WSL.

```sh
python -m pip install ".[fla]"
```

The Triton path calls [FLA](https://github.com/fla-org/flash-linear-attention) for these two scoring primitives if `fla-core` is importable. PyTorch supplies RMSNorm and RoPE when FLA is unavailable. `backend="torch"` uses PyTorch throughout. Use `backend="triton"` to require the fused window path. Unsupported configurations produce an error, and kernel compilation or launch errors propagate to the caller.

For the CUDA test configuration, install the matching PyTorch/Triton distribution, for example with `python -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cu128` on Linux x86-64. Install the package and test extra afterward. The package itself requires only PyTorch.

## Verified environments

| Environment | `python -m pytest -q -rs` |
| --- | --- |
| Windows, Python 3.13, PyTorch 2.9.0 CPU, no Triton | 26 passed, 9 CUDA tests skipped |
| WSL Ubuntu, Python 3.12, PyTorch 2.9.0 CUDA 12.8, Triton 3.5.0, RTX 5060 Laptop GPU, no FLA | 34 passed, 1 FLA test skipped |
| Same WSL CUDA configuration with `fla-core` 0.6.0 | 35 passed, including verification of the FLA calls and Triton forward and backward in FP32 and BF16 |

For the original equal-width Q/K/V configuration at `d_k=d_v=64`, `G=16`, and `window_size=4`, a one-time BF16 comparison on the WSL GPU with FLA enabled found identical three-branch outputs after SiLU. Across the compared input and parameter gradients, the Triton path's largest relative L2 error against the original reference was 0.47%. The regular test suite stands on its own.

## License status

The license for this local implementation is pending selection before public distribution.
