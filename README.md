# SWGDN

A PyTorch operator for causal sliding-window mixing with learned pseudo-queries.

## Install

Requires Python 3.10+ and [PyTorch 2.7+](https://pytorch.org/get-started/locally/). Run from the repository root.

```sh
python -m pip install .
```

## Use

```python
import torch
from swgdn import PseudoQueryMixer, pseudo_query_mix

keys = torch.randn(2, 16, 12, 80)    # [B, T, H, d_k]
values = torch.randn(2, 16, 12, 64)  # [B, T, H, d_v]

# Let the module create one query bank per head.
mixer = PseudoQueryMixer(d_k=80, d_v=64, group_size=7, window_size=5, num_heads=12)
out = mixer(keys, values)

# Or pass in your own parameter, shared across heads here.
queries = torch.nn.Parameter(torch.randn(7, 80) * 80**-0.5)
out = pseudo_query_mix(keys, values, queries, window_size=5)
```

`group_size` is the number of pseudo-queries per head (`G`). Omit `num_heads` to share the module's parameter across heads. External queries may have shape `[G,d_k]` or `[H,G,d_k]`. Choose an even `d_k`. The output has the shape and dtype of `values`.

### Mix Q, K, and V

Use the same original `k` to score three independent pseudo-query banks, then apply SiLU to each result. [Runnable example](examples/swgdn_qkv.py)

```python
from torch.nn.functional import silu

q_mixed = silu(pseudo_query_mix(k, q, p_q, window_size=4))
k_mixed = silu(pseudo_query_mix(k, k, p_k, window_size=4))
v_mixed = silu(pseudo_query_mix(k, v, p_v, window_size=4))
```

### Optional CUDA backend

`backend="auto"` selects a supported backend. Pass `backend="torch"` for PyTorch or `backend="triton"` to require the CUDA specialization. Triton supports Linux and WSL with NVIDIA compute capability 8.0+, `d_k=d_v=64`, `G=16`, `window_size=4`, `T>=4`, and matching FP32 or BF16 keys and values. Pseudo-queries may be FP32 or match the keys.

To use FLA's RMSNorm and RoPE on this path, run `python -m pip install ".[fla]"`.
