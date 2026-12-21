// CUDA kernels and launchers for the fused Enformer ops.
//
// Each device function below is TensorFlow 2.17.1's own GPU float32 arithmetic for one Enformer
// subgraph, operation by operation and in the same order.
#include <cuda_runtime.h>
#include <stdint.h>

#include "edm_f32.cuh"
#include "edm_ops.h"

namespace edm {
namespace {

using namespace ::edm::f32;

// Compute 1 / (1 + exp(-x)) as TensorFlow's GPU float32 Sigmoid kernel does.
//
// tf.nn.sigmoid for float32 on GPU runs TensorFlow's MLIR-generated kernel, registered in
// tensorflow/core/kernels/mlir_generated/gpu_op_sigmoid.cc:22. The Eigen registration for float is
// compiled out in tensorflow/core/kernels/cwise_op_sigmoid.cc:22-28. The kernel lowers
// mhlo.logistic from op_definitions/sigmoid.mlir.tmpl:6 as negate, exponential, add 1.0, and divide
// 1.0 by the sum, following xla/mlir_hlo/mhlo/transforms/map_mhlo_to_scalar_op.h:1079-1101. It is
// compiled with flush-to-zero and fma contraction allowed, as
// in kernel_gen/transforms/gpu_kernel_to_blob_pass.cc:159-168, and with -nvptx-prec-divf32=1, as in
// xla/service/gpu/llvm_gpu_backend/gpu_backend_lib.cc:540. That flag is the setting under which
// LLVM's NVPTX backend emits a general a / b as the approximate div.full.ftz.f32 but the reciprocal
// 1.0f / d as rcp.rn.ftz.f32 — the correctly rounded reciprocal.
//
//     e = expf(-x); d = e + 1; y = rcp.rn(d)
__device__ __forceinline__ float edm_sigmoid(float x) {
  float e = expf_libdevice(neg(x));
  float d = add(e, 1.0f);
  return rcp(d);
}

// Compute Enformer's GELU, sigmoid(1.702 * v) * v, as in enformer.py:310 gelu.
// 0x3FD9DB23 is 1.702 rounded to float32.
__device__ __forceinline__ float gelu(float v) {
  float a = mul(__int_as_float(0x3FD9DB23), v);
  float s = edm_sigmoid(a);
  return mul(s, v);
}

// Compute gelu(x * scale[c] + shift[c]), an inference BatchNorm then GELU.
//
// The scale follows tf.nn.batch_normalization, tensorflow/python/ops/nn_impl.py:1487. The shift
// follows nn_impl.py:1487-1488 and the Sonnet BatchNorm eval path, batch_norm.py:186-192.
__device__ __forceinline__ float scale_shift_gelu(float x, float scale, float shift) {
  return gelu(add(mul(x, scale), shift));
}

__global__ void __launch_bounds__(256) ScaleShiftGeluKernel(const float* x, const float* __restrict__ scale,
                                                            const float* __restrict__ shift, float* y, int64_t rows, int C) {
  for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const float* xr = x + row * C;
    float* yr = y + row * C;
    for (int c = threadIdx.x; c < C; c += blockDim.x) yr[c] = scale_shift_gelu(xr[c], scale[c], shift[c]);
  }
}

// Compute softmax pooling with pool size 2, as in enformer.py SoftmaxPooling1D (:276-284).
//
// The softmax follows nn_ops.py _wrap_2d_function, the Softmax kernel in
// tensorflow/core/kernels/softmax_op_gpu.cu.cc, and the reductions in
// reduction_gpu_kernels.cu.h:203-239, :719-731.
//
//     m  = row max by cub::Max: CUB_MAX(own, peer) = (l1 > l0) ? l1 : l0        (cub/util_macro.cuh:77; warp_reduce_shfl.cuh:346-361)
//     e_i = exp(l_i - m)                                                       (SubtractAndExpFunctor, softmax_op_gpu.cu.cc:150-155)
//     s  = row sum by cub::Sum, whose float warp step is `add.f32 peer, own`    (warp_reduce_shfl.cuh:188-210; no flush modifier)
//     w_i = exp(l_i - m) / s, IEEE division                                    (GenerateNormalizedProb, softmax_op_gpu.cu.cc:82)
//     then  p_i = x_i * w_i
//     and   y = p_0 + p_1       Sum over the pool axis: op(in[row 0], in[row 1]) (ColumnReduceSimpleKernel, reduction_gpu_kernels.cu.h:447-448, :1089-1097)
//   exp = libdevice expf, division = div.rn.
__device__ __forceinline__ float softmax_pool2(float x0, float x1, float l0, float l1) {
  float m = (l1 > l0) ? l1 : l0;
  float e0 = expf_libdevice(sub(l0, m));
  float e1 = expf_libdevice(sub(l1, m));
  float s = add_nonflushing(e1, e0);
  float w0 = div_softmax(e0, s);
  float w1 = div_softmax(e1, s);
  float p0 = mul(x0, w0);
  float p1 = mul(x1, w1);
  return add(p0, p1);
}

__global__ void __launch_bounds__(256) SoftmaxPool2Kernel(const float* __restrict__ x, const float* __restrict__ logits,
                                                          float* __restrict__ y, int64_t P, int C) {
  for (int64_t p = blockIdx.x; p < P; p += gridDim.x) {
    const float* x0 = x + 2 * p * C;
    const float* l0 = logits + 2 * p * C;
    float* yp = y + p * C;
    for (int c = threadIdx.x; c < C; c += blockDim.x) yp[c] = softmax_pool2(x0[c], x0[C + c], l0[c], l0[C + c]);
  }
}

constexpr int kThreads = 256;
inline unsigned grid_for(int64_t units) { return (unsigned)(units < 1 ? 1 : (units > 2147483647LL ? 2147483647LL : units)); }


// ASSOC selects upstream's addition order.
// 0: res + (y + bias), e.g. for a BiasAdd.
// 1: (res + y) + bias, for an Add that TensorFlow's graph optimizer regroups.
template <int ASSOC>
__device__ __forceinline__ float bias_residual(float y, float b, float res) { return ASSOC == 0 ? f32::add(res, f32::add(y, b)) : f32::add(f32::add(res, y), b); }
template <int ASSOC>
__global__ void __launch_bounds__(256) BiasResidualKernel(const float* __restrict__ y, const float* __restrict__ bias, const float* __restrict__ res,
                                                          float* __restrict__ out, long long rows, int C) {
  for (long long row = blockIdx.x; row < rows; row += gridDim.x) {
    const float* yr = y + row * C; const float* rr = res + row * C; float* orow = out + row * C;
    for (int c = threadIdx.x; c < C; c += blockDim.x) orow[c] = bias_residual<ASSOC>(yr[c], bias[c], rr[c]);
  }
}

// Track a thread's float4 channel group across grid-stride steps without division.
struct Channel4 { int c4, step, C4; __device__ __forceinline__ void next() { c4 += step; if (c4 >= C4) c4 -= C4; } };
__device__ __forceinline__ Channel4 channel4(int64_t i, int64_t stride, int C4) { return Channel4{(int)(i % C4), (int)(stride % C4), C4}; }
__device__ __forceinline__ float4 ld4(const float* __restrict__ v, int c4) { return reinterpret_cast<const float4*>(v)[c4]; }

// Fuse a convolution's BiasAdd with BatchNorm and GELU.
//
// The BiasAdd follows bias_op_gpu.cu.cc BiasNHWCKernel.
__device__ __forceinline__ float bias_scale_shift_gelu(float x, float b, float scale, float shift) { return scale_shift_gelu(add(x, b), scale, shift); }
__global__ void __launch_bounds__(256) BiasScaleShiftGeluKernel(const float* x, const float* __restrict__ bias, const float* __restrict__ scale,
                                                                const float* __restrict__ shift, float* y, int64_t rows, int C) {
  for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const float* xr = x + row * C;
    float* yr = y + row * C;
    for (int c = threadIdx.x; c < C; c += blockDim.x) yr[c] = bias_scale_shift_gelu(xr[c], bias[c], scale[c], shift[c]);
  }
}
__global__ void __launch_bounds__(256) BiasScaleShiftGelu4Kernel(const float4* x, const float* __restrict__ bias, const float* __restrict__ scale,
                                                                 const float* __restrict__ shift, float4* y, int64_t n4, int C4) {
  const int64_t stride = (int64_t)gridDim.x * blockDim.x;
  int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  for (Channel4 ch = channel4(i, stride, C4); i < n4; i += stride, ch.next()) {
    const float4 v = x[i], b = ld4(bias, ch.c4), sc = ld4(scale, ch.c4), sh = ld4(shift, ch.c4);
    float4 o;
    o.x = bias_scale_shift_gelu(v.x, b.x, sc.x, sh.x); o.y = bias_scale_shift_gelu(v.y, b.y, sc.y, sh.y);
    o.z = bias_scale_shift_gelu(v.z, b.z, sc.z, sh.z); o.w = bias_scale_shift_gelu(v.w, b.w, sc.w, sh.w);
    y[i] = o;
  }
}
__global__ void __launch_bounds__(256) BiasGeluKernel(const float* x, const float* __restrict__ bias, float* y, int64_t rows, int C) {
  for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const float* xr = x + row * C;
    float* yr = y + row * C;
    for (int c = threadIdx.x; c < C; c += blockDim.x) yr[c] = gelu(add(xr[c], bias[c]));
  }
}
// Fuse softmax pooling with the next block's BatchNorm and GELU.
// Output (p, c) reads input rows 2p and 2p+1 at channel c.
__device__ __forceinline__ float softmax_pool2_gelu(float x0, float x1, float l0, float l1, float scale, float shift) {
  return scale_shift_gelu(softmax_pool2(x0, x1, l0, l1), scale, shift);
}
__global__ void __launch_bounds__(256) SoftmaxPool2GeluKernel(const float* __restrict__ x, const float* __restrict__ logits, const float* __restrict__ scale,
                                                              const float* __restrict__ shift, float* __restrict__ y, int64_t P, int C) {
  for (int64_t p = blockIdx.x; p < P; p += gridDim.x) {
    const float* x0 = x + 2 * p * C;
    const float* l0 = logits + 2 * p * C;
    float* yp = y + p * C;
    for (int c = threadIdx.x; c < C; c += blockDim.x) yp[c] = softmax_pool2_gelu(x0[c], x0[(int64_t)C + c], l0[c], l0[(int64_t)C + c], scale[c], shift[c]);
  }
}
__global__ void __launch_bounds__(256) SoftmaxPool2Gelu4Kernel(const float4* __restrict__ x, const float4* __restrict__ logits, const float* __restrict__ scale,
                                                               const float* __restrict__ shift, float4* __restrict__ y, int64_t n4, int C4) {
  const int64_t stride = (int64_t)gridDim.x * blockDim.x;
  int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  for (Channel4 ch = channel4(i, stride, C4); i < n4; i += stride, ch.next()) {
    const int64_t j = 2 * i - ch.c4;
    const float4 x0 = x[j], x1 = x[j + C4], l0 = logits[j], l1 = logits[j + C4], sc = ld4(scale, ch.c4), sh = ld4(shift, ch.c4);
    float4 o;
    o.x = softmax_pool2_gelu(x0.x, x1.x, l0.x, l1.x, sc.x, sh.x); o.y = softmax_pool2_gelu(x0.y, x1.y, l0.y, l1.y, sc.y, sh.y);
    o.z = softmax_pool2_gelu(x0.z, x1.z, l0.z, l1.z, sc.z, sh.z); o.w = softmax_pool2_gelu(x0.w, x1.w, l0.w, l1.w, sc.w, sh.w);
    y[i] = o;
  }
}
// Fuse the residual add with the BiasAdd of each input.
__device__ __forceinline__ float bias2_residual(float y, float b, float res, float rb) { return f32::add(f32::add(res, rb), f32::add(y, b)); }
__global__ void __launch_bounds__(256) Bias2ResidualKernel(const float* y, const float* __restrict__ bias, const float* res,
                                                           const float* __restrict__ res_bias, float* out, int64_t rows, int C) {   // out may alias y or res
  for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const float* yr = y + row * C; const float* rr = res + row * C; float* orow = out + row * C;
    for (int c = threadIdx.x; c < C; c += blockDim.x) orow[c] = bias2_residual(yr[c], bias[c], rr[c], res_bias[c]);
  }
}
__global__ void __launch_bounds__(256) Bias2Residual4Kernel(const float4* y, const float* __restrict__ bias, const float4* res, const float* __restrict__ res_bias,
                                                            float4* out, int64_t n4, int C4) {                                        // out may alias y or res
  const int64_t stride = (int64_t)gridDim.x * blockDim.x;
  int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  for (Channel4 ch = channel4(i, stride, C4); i < n4; i += stride, ch.next()) {
    const float4 v = y[i], r = res[i], b = ld4(bias, ch.c4), rb = ld4(res_bias, ch.c4);
    float4 o;
    o.x = bias2_residual(v.x, b.x, r.x, rb.x); o.y = bias2_residual(v.y, b.y, r.y, rb.y);
    o.z = bias2_residual(v.z, b.z, r.z, rb.z); o.w = bias2_residual(v.w, b.w, r.w, rb.w);
    out[i] = o;
  }
}
template <int ASSOC>
__global__ void __launch_bounds__(256) BiasResidual4Kernel(const float4* __restrict__ y, const float* __restrict__ bias, const float4* __restrict__ res,
                                                           float4* __restrict__ out, int64_t n4, int C4) {
  const int64_t stride = (int64_t)gridDim.x * blockDim.x;
  int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  for (Channel4 ch = channel4(i, stride, C4); i < n4; i += stride, ch.next()) {
    const float4 v = y[i], r = res[i], b = ld4(bias, ch.c4);
    float4 o;
    o.x = bias_residual<ASSOC>(v.x, b.x, r.x); o.y = bias_residual<ASSOC>(v.y, b.y, r.y);
    o.z = bias_residual<ASSOC>(v.z, b.z, r.z); o.w = bias_residual<ASSOC>(v.w, b.w, r.w);
    out[i] = o;
  }
}

// Float4 kernels need C % 4 == 0 and 16-byte aligned pointers, which sliced inputs may lack.
template <typename... P>
inline bool by4(int C, P... ptrs) { return C % 4 == 0 && (((reinterpret_cast<uintptr_t>(ptrs) & 15) == 0) && ...); }
inline unsigned grid_for4(int64_t n4) { return grid_for((n4 + kThreads - 1) / kThreads); }
inline const float4* f4(const float* p) { return reinterpret_cast<const float4*>(p); }
inline float4* f4(float* p) { return reinterpret_cast<float4*>(p); }

}  // namespace

cudaError_t LaunchScaleShiftGelu(cudaStream_t stream, const float* x, const float* scale, const float* shift, float* y,
                                 int64_t rows, int C) {
  if (rows <= 0 || C <= 0) return cudaSuccess;
  dim3 grid(grid_for(rows)), block(kThreads);
  ScaleShiftGeluKernel<<<grid, block, 0, stream>>>(x, scale, shift, y, rows, C);
  return cudaGetLastError();
}

cudaError_t LaunchSoftmaxPool2(cudaStream_t stream, const float* x, const float* logits, float* y, int64_t P, int C) {
  if (P <= 0 || C <= 0) return cudaSuccess;
  dim3 grid(grid_for(P)), block(kThreads);
  SoftmaxPool2Kernel<<<grid, block, 0, stream>>>(x, logits, y, P, C);
  return cudaGetLastError();
}

cudaError_t LaunchBiasScaleShiftGelu(cudaStream_t stream, const float* x, const float* bias, const float* scale, const float* shift, float* y,
                                     int64_t rows, int C) {
  if (rows <= 0 || C <= 0) return cudaSuccess;
  if (by4(C, x, bias, scale, shift, y)) {
    const int64_t n4 = rows * (C / 4);
    BiasScaleShiftGelu4Kernel<<<dim3(grid_for4(n4)), dim3(kThreads), 0, stream>>>(f4(x), bias, scale, shift, f4(y), n4, C / 4);
  } else {
    BiasScaleShiftGeluKernel<<<dim3(grid_for(rows)), dim3(kThreads), 0, stream>>>(x, bias, scale, shift, y, rows, C);
  }
  return cudaGetLastError();
}

cudaError_t LaunchBiasGelu(cudaStream_t stream, const float* x, const float* bias, float* y, int64_t rows, int C) {
  if (rows <= 0 || C <= 0) return cudaSuccess;
  BiasGeluKernel<<<dim3(grid_for(rows)), dim3(kThreads), 0, stream>>>(x, bias, y, rows, C);
  return cudaGetLastError();
}

cudaError_t LaunchSoftmaxPool2Gelu(cudaStream_t stream, const float* x, const float* logits, const float* scale, const float* shift, float* y,
                                   int64_t P, int C) {
  if (P <= 0 || C <= 0) return cudaSuccess;
  if (by4(C, x, logits, scale, shift, y)) {
    const int64_t n4 = P * (C / 4);
    SoftmaxPool2Gelu4Kernel<<<dim3(grid_for4(n4)), dim3(kThreads), 0, stream>>>(f4(x), f4(logits), scale, shift, f4(y), n4, C / 4);
  } else {
    SoftmaxPool2GeluKernel<<<dim3(grid_for(P)), dim3(kThreads), 0, stream>>>(x, logits, scale, shift, y, P, C);
  }
  return cudaGetLastError();
}

cudaError_t LaunchBias2Residual(cudaStream_t stream, const float* y, const float* bias, const float* res, const float* res_bias, float* out, int64_t rows, int C) {
  if (rows <= 0 || C <= 0) return cudaSuccess;
  if (by4(C, y, bias, res, res_bias, out)) {
    const int64_t n4 = rows * (C / 4);
    Bias2Residual4Kernel<<<dim3(grid_for4(n4)), dim3(kThreads), 0, stream>>>(f4(y), bias, f4(res), res_bias, f4(out), n4, C / 4);
  } else {
    Bias2ResidualKernel<<<dim3(grid_for(rows)), dim3(kThreads), 0, stream>>>(y, bias, res, res_bias, out, rows, C);
  }
  return cudaGetLastError();
}

cudaError_t LaunchBiasResidual(cudaStream_t stream, const float* y, const float* bias, const float* res, float* out, int64_t rows, int C, int assoc) {
  if (rows <= 0 || C <= 0) return cudaSuccess;
  if (assoc != 0 && assoc != 1) return cudaErrorInvalidValue;
  if (by4(C, y, bias, res, out)) {
    const int64_t n4 = rows * (C / 4);
    dim3 grid(grid_for4(n4)), block(kThreads);
    if (assoc == 0) BiasResidual4Kernel<0><<<grid, block, 0, stream>>>(f4(y), bias, f4(res), f4(out), n4, C / 4);
    else BiasResidual4Kernel<1><<<grid, block, 0, stream>>>(f4(y), bias, f4(res), f4(out), n4, C / 4);
  } else {
    dim3 grid(grid_for(rows)), block(kThreads);
    if (assoc == 0) BiasResidualKernel<0><<<grid, block, 0, stream>>>(y, bias, res, out, rows, C);
    else BiasResidualKernel<1><<<grid, block, 0, stream>>>(y, bias, res, out, rows, C);
  }
  return cudaGetLastError();
}

}  // namespace edm
