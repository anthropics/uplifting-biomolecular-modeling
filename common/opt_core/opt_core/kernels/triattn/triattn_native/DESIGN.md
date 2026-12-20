# FlashPairformer's triangle attention

This package picks a kernel by GPU and input shape. The sources are in `pkg/v11/triattn_pkg/`.

| Folder | What it contains |
|---|---|
| `cuda_b` | The main H100 kernel and its PyTorch binding, in CUDA C++ on CUTLASS/CuTe, with parts of FlashAttention-3 |
| `cuda` | An unused H100 kernel, built on the same libraries |
| `cuda_c` | An unused H100 kernel, in plain CUDA C++ |
| `cuda_80` | The A100 kernel, in plain CUDA C++, with its launch template and PyTorch binding |
| `dispatch`, `triton` | Triton kernels for other shapes and GPUs |

The CUDA kernels share each tile of the pair bias among several rows. In `cuda_b`, `cuda_c` and `cuda_80`, the softmax keeps no running maximum, and a second pass recomputes any tile whose values go out of range.

See how to [rebuild the kernels](build_prebuilt.py).

## Origins

With bf16 inputs, a pair row with no attendable key yields the uniform mean of `v` (the convention of cuequivariance_ops_torch's op).

Error class: that of cuequivariance_ops_torch 0.11.1 `triangle_attention` (bf16 output; not bitwise equal to it).
