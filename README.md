# SWGDN

This repository implements the local mixer from **SWGDN: Improving Gated Delta Networks with Sliding-Window Attention**. It includes CUDA backends with a PyTorch API, a CPU reference, examples, and tests. Full model training scripts and checkpoints are outside the scope of this package.

## Known limits

- The fused G16 kernel uses 32-bit offsets. Avoid shapes where the combined output (`3 * B * T * H * D` elements) or any intermediate buffer reaches `2**31` elements. Larger offsets can overflow. The kernel does not check these limits.
- Keep `B * H <= 65535` for fused G16 and `B * H * G <= 65535` for the general FLA path. Wide keys or values can exceed the GPU's shared memory per block.
- For a single valid source (`T=1` or `window_size=1`), the general FLA path can produce nonzero score gradients. In this case the single-branch mixture is exactly the input values, so use them directly.

## Install

Requires Python 3.10+, [PyTorch 2.7+ with CUDA](https://pytorch.org/get-started/locally/), and an NVIDIA GPU with compute capability 8.0+ on Linux or WSL. Run from the repository root.

```sh
python -m pip install ".[fla]"
```

For G1, also install a [FlashAttention 2](https://github.com/Dao-AILab/flash-attention#installation-and-features) build compatible with your PyTorch and CUDA versions.

## Use

```python
import torch
from torch.nn.functional import rms_norm
from swgdn import PseudoQueryMixer, pseudo_query_mix

keys = torch.randn(2, 16, 12, 64, device="cuda", dtype=torch.bfloat16)
values = torch.randn_like(keys)
normalized_keys = rms_norm(keys.float(), (keys.shape[-1],), eps=1e-5)

# Let the module create one query bank per head.
mixer = PseudoQueryMixer(d_k=64, d_v=64, group_size=16, window_size=4, num_heads=12).cuda()
out = mixer(normalized_keys, values)

# Or pass in your own parameter, shared across heads here.
queries = torch.nn.Parameter(torch.randn(16, 64, device="cuda") * 64**-0.5)
out = pseudo_query_mix(normalized_keys, values, queries, window_size=4)
```

`group_size` is the number of pseudo-queries per head (`G`). Omit `num_heads` to share the module's parameter across heads. External queries may have shape `[G,d_k]` or `[H,G,d_k]`. Choose an even `d_k`. The output has the shape and dtype of `values`.

Both APIs require RMS-normalized keys. Compute them once per forward pass and reuse the tensor across branches. During training, keep the normalization in the autograd graph so gradients from all branches reach the original keys. The mixers apply `eps` to pseudo-query normalization.

### Mix Q, K, and V

Use `pseudo_query_mix_qkv` to mix Q, K, and V and apply SiLU. Pass Q, K, V, and `normalized_keys` with matching `[B,T,H,D]` shapes. The mixer uses the original K as the K branch's payload and `normalized_keys` to score all three branches. Stack the three pseudo-query banks in Q, K, V order. [Runnable example](examples/swgdn_qkv.py)

```python
from swgdn import pseudo_query_mix_qkv

banks = torch.stack((p_q, p_k, p_v))  # [3,H,G,D] or [3,G,D] for shared heads
normalized_keys = rms_norm(k.float(), (k.shape[-1],), eps=1e-5)
q_mixed, k_mixed, v_mixed = pseudo_query_mix_qkv(q, k, v, banks, window_size=4, normalized_keys=normalized_keys)
```

This entry point supports G1 and G16, even `D<=128` divisible by `G`, and `window_size<=16`. G1 shares rotated K across three FlashAttention 2 calls. G16 applies relative RoPE and SiLU within the fused Triton kernel. Q/K/V are promoted to a common activation dtype before kernel adaptation, and each result is cast back to its branch's input dtype. For different payload dimensions, call `pseudo_query_mix` separately and apply SiLU to each output.

### Backend selection

The default selects FlashAttention 2 for G1 and Triton for G>1. For single-branch Triton mixing, the specialized kernel handles `d_k=d_v=64`, `G=16`, and `window_size=4`. The general path reuses FLA's Triton attention kernel and supports even `d_k<=256` with independent `d_v`, group count, and window size. The single-branch API also accepts `backend="triton"` as an explicit override.

The public APIs accept FP16, BF16, FP32, and FP64 tensors. FlashAttention 2 runs FP32 and FP64 activations in BF16. Triton runs FP64 activations in FP32. The single-branch result retains the original `values` dtype. Normalized keys and pseudo-queries may stay in FP32, and conversions preserve first-order gradients.

### Teaching reference

Run `python examples/torch_reference.py` on CPU to see how the causal scores, softmax, and channel mapping work. This example lives outside the installed package.

## License

[MIT](LICENSE)
