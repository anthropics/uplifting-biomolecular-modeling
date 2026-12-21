// Float32 arithmetic helpers for the edm kernels, mostly single PTX instructions.
//
// Inline asm keeps the compiler from fusing operations into fma or changing rounding. Keep the
// explicit .rn modifier, since without it ptxas may fuse instructions into fma. The .ftz suffix
// flushes subnormals to zero.
//
// TensorFlow 2.17.1's GPU float32 kernels run in that flush mode: its hand-written CUDA kernels are
// compiled with -fcuda-flush-denormals-to-zero (tensorflow/tensorflow.bzl:1906-1909) and its
// MLIR-generated elementwise kernels with enable_ftz for f32
// (tensorflow/core/kernels/mlir_generated/build_defs.bzl:164,396 ->
// xla/service/gpu/llvm_gpu_backend/gpu_backend_lib.cc:313-319).
//
// exp: TensorFlow's kernels call libdevice's __nv_expf (CUDA 12.3) — the MLIR kernels through the
// libdevice found at run time, the CUDA kernels through the one linked at build time.
// `expf_libdevice` below is the same routine as this toolkit links it (nvcc --ftz=true selects its
// flush-to-zero path, the path TensorFlow's kernels take).
#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

namespace edm {
namespace f32 {

__device__ __forceinline__ float mul(float a, float b) { float r; asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float add(float a, float b) { float r; asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float sub(float a, float b) { float r; asm("sub.rn.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float div(float a, float b) { float r; asm("div.rn.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
// Correctly rounded IEEE reciprocal: LLVM's 1/x under -nvptx-prec-divf32=1 and =2.
__device__ __forceinline__ float rcp(float a) { float r; asm("rcp.rn.ftz.f32 %0, %1;" : "=f"(r) : "f"(a)); return r; }
__device__ __forceinline__ float add_nonflushing(float a, float b) { float r; asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }     // subnormals kept: CUB's warp-sum step (cub/warp/specializations/warp_reduce_shfl.cuh:188-210, "add.f32")
__device__ __forceinline__ float neg(float a) { return __int_as_float(__float_as_int(a) ^ 0x80000000); }

// `div_softmax` returns `div(e, s)` bit for bit, avoiding slow division on tiny `e`.
//
// Assumes `e = expf(logit - max)` and `s >= 1`.
__device__ __forceinline__ float div_issued(float a, float b) { float r; asm volatile("div.rn.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float div_softmax(float e, float s) {
  const bool s_num = (s == s);
  const bool e_zero = ((__float_as_uint(e) & 0x7f800000u) == 0u) & s_num;
  const bool e_tiny = (e > 0.0f) & (e < 0x1p-64f) & !e_zero & s_num;
  const float q = div(e_tiny ? mul(e, 0x1p64f) : (e_zero ? 1.0f : e), s);
  float w = q;
  if (e_tiny) w = (q <= 0x1p-62f) ? div_issued(e, s) : mul(q, 0x1p-64f);
  return e_zero ? __uint_as_float(__float_as_uint(e) & 0x80000000u) : w;
}

// libdevice __nv_expf as this toolkit links it (CUDA's expf; --ftz=true selects the flush-to-zero path).
__device__ __forceinline__ float expf_libdevice(float a) { return ::expf(a); }

}  // namespace f32
}  // namespace edm
