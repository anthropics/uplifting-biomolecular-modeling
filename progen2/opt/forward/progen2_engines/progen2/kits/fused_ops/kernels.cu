// Exact fused elementwise kernels for the ProGen2 block.
//
// They follow salesforce/progen models/progen/modeling_progen.py, transformers 4.16.2
// activations.gelu_new and torch 2.8.0+cu128 ATen CUDA kernels. Strides are in elements. Launchers
// return cudaGetLastError(), or a negative code for unsupported arguments.
//
// Every upstream arithmetic op is reproduced with an explicit round-to-nearest intrinsic at the
// point where upstream rounds. Values are rounded with cvt.rn.f16.f32 exactly where upstream
// materializes an fp16 tensor. tanhf comes from the CUDA math library, compiled with
// nvcc's defaults (no fast-math, fmad on). fmad affects only the library code, since our arithmetic
// has no expression that can be contracted.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float h2f(__half h) { return __half2float(h); }
__device__ __forceinline__ __half f2h(float f) { return __float2half_rn(f); }
template <typename T> __device__ __forceinline__ float tof(T v);
template <> __device__ __forceinline__ float tof<float>(float v) { return v; }
template <> __device__ __forceinline__ float tof<__half>(__half v) { return h2f(v); }
template <typename T> __device__ __forceinline__ T fromf(float v);
template <> __device__ __forceinline__ float fromf<float>(float v) { return v; }
template <> __device__ __forceinline__ __half fromf<__half>(float v) { return f2h(v); }
// Round to T and back, as upstream does when it stores a T tensor.
template <typename T> __device__ __forceinline__ float rt(float v) { return tof<T>(fromf<T>(v)); }

// Compute GELU as in transformers 4.16.2 activations.py gelu_new, rounding to T per op.
//
// For fp16, torch.pow(x, 3.0) also rounds x * x to fp16 before the second multiply. Like torch, use
// each of 0.044715 and sqrt(2/pi) as the kernel's opmath scalar, and compute tanh in opmath fp32.
// The ops follow torch's PowKernel (d_exp == 3 fast path), tanh_kernel_cuda, AUnaryFunctor and
// BinaryFunctor mul, CUDAFunctor_add and CUDAFunctorOnSelf_add.
template <typename T>
__global__ void gelu_new_kernel(const T* __restrict__ x, T* __restrict__ y, int64_t n, float c0, float c1) {
  int64_t stride = (int64_t)gridDim.x * blockDim.x;
  for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < n; i += stride) {
    float xf = tof<T>(x[i]);
    float t1 = rt<T>(__fmul_rn(0.5f, xf));
    float p1 = rt<T>(__fmul_rn(xf, xf));
    float p  = rt<T>(__fmul_rn(p1, xf));
    float t3 = rt<T>(__fmul_rn(c0, p));
    float t4 = rt<T>(__fadd_rn(xf, t3));
    float t5 = rt<T>(__fmul_rn(c1, t4));
    float t6 = rt<T>(tanhf(t5));
    float t7 = rt<T>(__fadd_rn(t6, 1.0f));
    y[i] = fromf<T>(__fmul_rn(t1, t7));
  }
}

// Match gelu_new under autocast, where only 0.5 * x rounds to fp16.
//
// OUT_HALF folds in the fp16 cast that fc_out applies.
template <int OUT_HALF>
__global__ void gelu_new_autocast_kernel(const __half* __restrict__ x, void* __restrict__ y, int64_t n, float c0, float c1) {
  int64_t stride = (int64_t)gridDim.x * blockDim.x;
  for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < n; i += stride) {
    float xf = h2f(x[i]);
    float t1 = h2f(f2h(__fmul_rn(0.5f, xf)));
    float p1 = __fmul_rn(xf, xf);
    float p  = __fmul_rn(p1, xf);
    float t3 = __fmul_rn(c0, p);
    float t4 = __fadd_rn(xf, t3);
    float t5 = __fmul_rn(c1, t4);
    float t6 = tanhf(t5);
    float t7 = __fadd_rn(t6, 1.0f);
    float r = __fmul_rn(t1, t7);
    if (OUT_HALF) ((__half*)y)[i] = f2h(r); else ((float*)y)[i] = r;
  }
}

// Split qkv into q, k and v heads and apply rotary embeddings, as in ProGenAttention.forward
// lines 157-197.
//
// Upstream orders the columns of each model-parallel group as query, value, key.
template <typename T>
__global__ void rotary_split_qkv_kernel(const T* __restrict__ qkv, int64_t qkv_sb, int64_t qkv_sl,
                                        int B, int L, int H, int hd, int rd, int E, int offset,
                                        const float* __restrict__ costab, const float* __restrict__ sintab,
                                        float* __restrict__ q_out, int64_t q_sb, int64_t q_sl, int64_t q_sh,
                                        float* __restrict__ k_out, int64_t k_sb, int64_t k_sl, int64_t k_sh,
                                        T* __restrict__ v_out, int64_t v_sb, int64_t v_sl, int64_t v_sh) {
  const int hp = hd >> 1;                       // pairs per head
  const int Hg = H >> 3;  // Heads per model-parallel group, with upstream's mp_num = 8.
  const int Eg = E >> 3;                        // local_dim = E / 8
  const int64_t total = (int64_t)B * L * H * hp;
  const int64_t stride = (int64_t)gridDim.x * blockDim.x;
  for (int64_t idx = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; idx < total; idx += stride) {
    int j = (int)(idx % hp);
    int64_t r = idx / hp;
    int h = (int)(r % H); r /= H;
    int l = (int)(r % L);
    int b = (int)(r / L);
    int m = h / Hg, g = h - m * Hg;
    int64_t base = (int64_t)b * qkv_sb + (int64_t)l * qkv_sl + (int64_t)m * (3 * Eg) + (int64_t)g * hd + 2 * j;
    T q0 = qkv[base], q1 = qkv[base + 1];
    T v0 = qkv[base + Eg], v1 = qkv[base + Eg + 1];
    T k0 = qkv[base + 2 * Eg], k1 = qkv[base + 2 * Eg + 1];
    float xq0 = tof<T>(q0), xq1 = tof<T>(q1), xk0 = tof<T>(k0), xk1 = tof<T>(k1);
    float qo0, qo1, ko0, ko1;
    if (2 * j < rd) {
      int64_t t = (int64_t)(offset + l) * (rd >> 1) + j;
      float c = costab[t], s = sintab[t];
      qo0 = __fadd_rn(__fmul_rn(xq0, c), __fmul_rn(-xq1, s));
      qo1 = __fadd_rn(__fmul_rn(xq1, c), __fmul_rn(xq0, s));
      ko0 = __fadd_rn(__fmul_rn(xk0, c), __fmul_rn(-xk1, s));
      ko1 = __fadd_rn(__fmul_rn(xk1, c), __fmul_rn(xk0, s));
    } else {
      qo0 = xq0; qo1 = xq1; ko0 = xk0; ko1 = xk1;
    }
    int64_t qo = (int64_t)b * q_sb + (int64_t)l * q_sl + (int64_t)h * q_sh + 2 * j;
    int64_t ko = (int64_t)b * k_sb + (int64_t)l * k_sl + (int64_t)h * k_sh + 2 * j;
    int64_t vo = (int64_t)b * v_sb + (int64_t)l * v_sl + (int64_t)h * v_sh + 2 * j;
    q_out[qo] = qo0; q_out[qo + 1] = qo1;
    k_out[ko] = ko0; k_out[ko + 1] = ko1;
    v_out[vo] = v0;  v_out[vo + 1] = v1;
  }
}

// Compute (a + f) + r with upstream's roundings, as in ProGenBlock.forward line 275.
template <typename Tab, typename Tr, typename Tout>
__global__ void residual_add2_kernel(const Tab* __restrict__ a, const Tab* __restrict__ f, const Tr* __restrict__ r,
                                     Tout* __restrict__ out, int64_t n) {
  int64_t stride = (int64_t)gridDim.x * blockDim.x;
  for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < n; i += stride) {
    float s = rt<Tab>(__fadd_rn(tof<Tab>(a[i]), tof<Tab>(f[i])));
    out[i] = fromf<Tout>(__fadd_rn(s, tof<Tr>(r[i])));
  }
}

// Apply scaling, causal mask and attention mask, as in ProGenAttention._attn lines 128-133.
//
// `inv_scale` must be 1 / scale rounded to fp32, to match torch's division by a CPU scalar.
template <typename T, typename TM>
__global__ void attn_glue_kernel(const T* __restrict__ w, T* __restrict__ out, int B, int H, int Lq, int Lk, int key_length,
                                 float inv_scale, float masked_value, const TM* __restrict__ amask, int64_t am_sb, int64_t am_sk) {
  const int64_t total = (int64_t)B * H * Lq * Lk;
  const int64_t stride = (int64_t)gridDim.x * blockDim.x;
  for (int64_t idx = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; idx < total; idx += stride) {
    int jj = (int)(idx % Lk);
    int64_t r = idx / Lk;
    int i = (int)(r % Lq); r /= Lq;
    int b = (int)(r / H);
    bool causal = jj <= (key_length - Lq + i);
    float v = causal ? rt<T>(__fmul_rn(tof<T>(w[idx]), inv_scale)) : masked_value;
    if (amask != nullptr) v = __fadd_rn(v, tof<TM>(amask[(int64_t)b * am_sb + (int64_t)jj * am_sk]));
    out[idx] = fromf<T>(v);
  }
}

inline int grid_for(int64_t n, int block) {
  int64_t g = (n + block - 1) / block;
  if (g > 65535) g = 65535;
  if (g < 1) g = 1;
  return (int)g;
}

}  // namespace

extern "C" {

int ew_gelu_new(const void* x, void* y, int64_t n, int is_half, float c0, float c1, cudaStream_t stream) {
  const int block = 256;
  if (is_half) gelu_new_kernel<__half><<<grid_for(n, block), block, 0, stream>>>((const __half*)x, (__half*)y, n, c0, c1);
  else         gelu_new_kernel<float><<<grid_for(n, block), block, 0, stream>>>((const float*)x, (float*)y, n, c0, c1);
  return (int)cudaGetLastError();
}

int ew_gelu_new_autocast(const void* x, void* y, int64_t n, int out_half, float c0, float c1, cudaStream_t stream) {
  const int block = 256;
  if (out_half) gelu_new_autocast_kernel<1><<<grid_for(n, block), block, 0, stream>>>((const __half*)x, y, n, c0, c1);
  else          gelu_new_autocast_kernel<0><<<grid_for(n, block), block, 0, stream>>>((const __half*)x, y, n, c0, c1);
  return (int)cudaGetLastError();
}

int ew_rotary_split_qkv(const void* qkv, int64_t qkv_sb, int64_t qkv_sl, int is_half, int B, int L, int H, int hd, int rd, int E, int offset,
                        const float* costab, const float* sintab,
                        float* q_out, int64_t q_sb, int64_t q_sl, int64_t q_sh,
                        float* k_out, int64_t k_sb, int64_t k_sl, int64_t k_sh,
                        void* v_out, int64_t v_sb, int64_t v_sl, int64_t v_sh, cudaStream_t stream) {
  const int block = 256;
  int64_t total = (int64_t)B * L * H * (hd / 2);
  if (is_half)
    rotary_split_qkv_kernel<__half><<<grid_for(total, block), block, 0, stream>>>((const __half*)qkv, qkv_sb, qkv_sl, B, L, H, hd, rd, E, offset,
        costab, sintab, q_out, q_sb, q_sl, q_sh, k_out, k_sb, k_sl, k_sh, (__half*)v_out, v_sb, v_sl, v_sh);
  else
    rotary_split_qkv_kernel<float><<<grid_for(total, block), block, 0, stream>>>((const float*)qkv, qkv_sb, qkv_sl, B, L, H, hd, rd, E, offset,
        costab, sintab, q_out, q_sb, q_sl, q_sh, k_out, k_sb, k_sl, k_sh, (float*)v_out, v_sb, v_sl, v_sh);
  return (int)cudaGetLastError();
}

// Supported (ab_half, r_half, out_half): (0, 0, 0), (1, 1, 1), (1, 0, 0).
int ew_residual_add2(const void* a, const void* f, const void* r, void* out, int64_t n, int ab_half, int r_half, int out_half, cudaStream_t stream) {
  const int block = 256;
  int g = grid_for(n, block);
  if (!ab_half && !r_half && !out_half)
    residual_add2_kernel<float, float, float><<<g, block, 0, stream>>>((const float*)a, (const float*)f, (const float*)r, (float*)out, n);
  else if (ab_half && r_half && out_half)
    residual_add2_kernel<__half, __half, __half><<<g, block, 0, stream>>>((const __half*)a, (const __half*)f, (const __half*)r, (__half*)out, n);
  else if (ab_half && !r_half && !out_half)
    residual_add2_kernel<__half, float, float><<<g, block, 0, stream>>>((const __half*)a, (const __half*)f, (const float*)r, (float*)out, n);
  else
    return -1;
  return (int)cudaGetLastError();
}

int ew_attn_glue(const void* w, void* out, int is_half, int B, int H, int Lq, int Lk, int key_length, float inv_scale, float masked_value,
                 const void* amask, int amask_half, int64_t am_sb, int64_t am_sk, cudaStream_t stream) {
  const int block = 256;
  int64_t total = (int64_t)B * H * Lq * Lk;
  int g = grid_for(total, block);
  if (is_half) {
    if (amask_half) attn_glue_kernel<__half, __half><<<g, block, 0, stream>>>((const __half*)w, (__half*)out, B, H, Lq, Lk, key_length, inv_scale, masked_value, (const __half*)amask, am_sb, am_sk);
    else            attn_glue_kernel<__half, float><<<g, block, 0, stream>>>((const __half*)w, (__half*)out, B, H, Lq, Lk, key_length, inv_scale, masked_value, (const float*)amask, am_sb, am_sk);
  } else {
    if (amask_half) attn_glue_kernel<float, __half><<<g, block, 0, stream>>>((const float*)w, (float*)out, B, H, Lq, Lk, key_length, inv_scale, masked_value, (const __half*)amask, am_sb, am_sk);
    else            attn_glue_kernel<float, float><<<g, block, 0, stream>>>((const float*)w, (float*)out, B, H, Lq, Lk, key_length, inv_scale, masked_value, (const float*)amask, am_sb, am_sk);
  }
  return (int)cudaGetLastError();
}

int ew_version(void) { return 1; }

}  // extern "C"
