// exactln_fwd.cu — a bit-for-bit replica of ATen's CUDA layer_norm forward for fp32 (and bf16) rows of width C (C % 4 == 0, C <= 1024),
// scheduled one WARP per row (two rows per warp at C <= 64), many rows per CTA, rows read through arbitrary leading strides.
//
// layer_norm_row and its helpers are from PyTorch 2.12's aten/src/ATen/native/cuda/layer_norm_kernel.cu (BSD-3-Clause, see NOTICE).
// Modified by Anthropic PBC (last changed 2026-12-12): each row is computed within one warp instead of by a thread block.
//
// Layout served: row r of `rows`; the row's first element is X + (r / inner) * stride_outer + (r % inner) * stride_inner (element strides, 64-bit
// products), its C elements contiguous; Y is written contiguous (row r at Y + r*C) — exactly what layer_norm_cuda produces (it copies a
// non-contiguous input to a contiguous buffer first and allocates Y LEGACY_CONTIGUOUS).  TIN/TOUT: float or __nv_bfloat16 storage; the arithmetic
// is fp32 either way (acc_type<T> = float; bf16 -> float is exact; the bf16 store is ATen's round-to-nearest-even `static_cast<T>`).

namespace exactln {

// This file follows PyTorch 2.12.1's aten/src/ATen/native/cuda/layer_norm_kernel.cu.

// A set of values: their mean, the sum of their squared distances from it, and how many there are.
struct Welford {
  float mean, sigma2, count;
};

// Add one value to a set. Follows cuWelfordOnlineSum.
__device__ __forceinline__ Welford welford_add(Welford set, float value) {
  const float delta = __fsub_rn(value, set.mean);
  const float count = set.count + 1.f;
  const float mean = __fmaf_rn(delta, __frcp_rn(count), set.mean);
  const float sigma2 = __fmaf_rn(delta, __fsub_rn(value, mean), set.sigma2);
  return {mean, sigma2, count};
}

// Merge two sets. Follows cuWelfordCombine. Swapping them, or skipping an empty one, can change the result.
__device__ __forceinline__ Welford welford_combine(Welford b, Welford a) {
  const float delta = __fsub_rn(b.mean, a.mean);
  const float count = a.count + b.count;
  const float coef = count > 0.f ? __frcp_rn(count) : 0.f;
  const float share_a = __fmul_rn(a.count, coef);
  const float share_b = __fmul_rn(b.count, coef);
  const float mean = __fmaf_rn(share_a, a.mean, __fmul_rn(share_b, b.mean));
  const float spread = __fmul_rn(__fmul_rn(delta, delta), a.count);
  const float sigma2 = __fmaf_rn(spread, share_b, __fadd_rn(a.sigma2, b.sigma2));
  return {mean, sigma2, count};
}

// Apply LayerNorm in place to a row of C values, with the same bits as PyTorch's CUDA layer_norm.
//
// C is a multiple of 4, up to 1024. LANES neighboring lanes of a warp hold the row, and `lane` counts
// them from 0. LANES is 32, or 16 if C <= 64, in which case each half of the warp has its own row.
// x[k][j] is column 4 * (LANES * k + lane) + j, and likewise for weight and bias. Entries past the
// end of the row are padding. HAS_BIAS requires HAS_WEIGHT. All 32 lanes call this together.
template <int C, int LANES, bool HAS_WEIGHT, bool HAS_BIAS, int K>
__device__ __forceinline__ void layer_norm_row(float (&x)[K][4], const float (&weight)[K][4], const float (&bias)[K][4],
                                               int lane, float eps) {
  constexpr unsigned ALL_LANES = 0xffffffff;

  // Find the mean and variance. Follows compute_stats, which splits the row among four warps.
  // Here each lane keeps one set for each of those warps.
  Welford sets[4] = {};
  for (int k = 0; k < K; ++k) {
    if (4 * (LANES * k + lane) < C) {
      for (int j = 0; j < 4; ++j) sets[k % 4] = welford_add(sets[k % 4], x[k][j]);
    }
  }

  // Merge each warp's 32 lanes into lane 0, then merge the warps. If LANES is 16, the other 16 count as empty.
  for (int w = 0; w < 4 && w < K; ++w) {
    for (int offset = 16; offset > 0; offset /= 2) {
      Welford other = {};
      if (offset < LANES) {
        other.mean = __shfl_down_sync(ALL_LANES, sets[w].mean, offset, LANES);
        other.sigma2 = __shfl_down_sync(ALL_LANES, sets[w].sigma2, offset, LANES);
        other.count = __shfl_down_sync(ALL_LANES, sets[w].count, offset, LANES);
      }
      sets[w] = welford_combine(sets[w], other);
    }
  }
  const Welford row = welford_combine(welford_combine(sets[0], sets[2]), welford_combine(sets[1], sets[3]));
  const float mean = __shfl_sync(ALL_LANES, row.mean, 0, LANES);
  const float variance = __fdiv_rn(__shfl_sync(ALL_LANES, row.sigma2, 0, LANES), C);

  // Normalize, then apply the weight and bias. Follows vectorized_layer_norm_kernel_impl.
  const float rstd = rsqrtf(__fadd_rn(variance, eps));
  for (int k = 0; k < K; ++k) {
    for (int j = 0; j < 4; ++j) {
      const float y = __fmul_rn(rstd, __fsub_rn(x[k][j], mean));
      if (HAS_BIAS) x[k][j] = __fmaf_rn(weight[k][j], y, bias[k][j]);
      else if (HAS_WEIGHT) x[k][j] = __fmul_rn(weight[k][j], y);
      else x[k][j] = y;
    }
  }
}

// Raw bf16 bits, since cuda_bf16.h is not on NVRTC's include path here.
struct bf16_t { unsigned short u; };
template <typename T> struct Vec4;
template <> struct alignas(16) Vec4<float> { float v[4]; };
template <> struct alignas(8) Vec4<bf16_t> { bf16_t v[4]; };

__device__ __forceinline__ float to_f32(float x) { return x; }
__device__ __forceinline__ float to_f32(bf16_t x) { return __uint_as_float(((unsigned int)x.u) << 16); }
template <typename T> __device__ __forceinline__ T from_f32(float x);
template <> __device__ __forceinline__ float from_f32<float>(float x) { return x; }
template <> __device__ __forceinline__ bf16_t from_f32<bf16_t>(float x) {
  // round-to-nearest-even fp32 -> bf16, NaN kept quiet (c10::BFloat16(float) / __float2bfloat16_rn semantics)
  unsigned int u = __float_as_uint(x);
  bf16_t r;
  if ((u & 0x7fffffffu) > 0x7f800000u) { r.u = (unsigned short)((u >> 16) | 0x0040u); return r; }
  const unsigned int lsb = (u >> 16) & 1u;
  u += 0x7fffu + lsb;
  r.u = (unsigned short)(u >> 16);
  return r;
}

// AFFINE: 0 = none, 1 = gamma only, 3 = gamma and beta.
// C: row width, a multiple of 4 up to 1024.
// ROWS_PER_WARP: 1, or 2 for C <= 64 with lanes 0-15 and 16-31 each holding one row.
template <int C, int ROWS_PER_WARP>
struct Geo {
  static_assert(C % 4 == 0 && C >= 4 && C <= 1024, "C must be a multiple of 4 in [4, 1024]");
  static_assert(ROWS_PER_WARP == 1 || (ROWS_PER_WARP == 2 && C <= 64), "two rows per warp only for C <= 64");
  static constexpr int NVEC = C / 4;
  static constexpr int LANES = 32 / ROWS_PER_WARP;
  static constexpr int KMAX = (NVEC + LANES - 1) / LANES;  // Vectors read per lane.
  __device__ static __forceinline__ bool has(int k, int vl) { return LANES * k + vl < NVEC; }
};

template <typename TPAR, int C, int AFFINE, int RPW>
__device__ __forceinline__ void load_params(const TPAR* __restrict__ G, const TPAR* __restrict__ Bt, int vl,
                                            float (&g)[Geo<C, RPW>::KMAX][4], float (&bt)[Geo<C, RPW>::KMAX][4]) {
  using GE = Geo<C, RPW>;
#pragma unroll
  for (int k = 0; k < GE::KMAX; ++k) {
    const int v = GE::LANES * k + vl;
#pragma unroll
    for (int j = 0; j < 4; ++j) { g[k][j] = 1.f; bt[k][j] = 0.f; }
    if (GE::has(k, vl)) {
      if (AFFINE & 1) { Vec4<TPAR> gv = reinterpret_cast<const Vec4<TPAR>*>(G)[v];
#pragma unroll
        for (int j = 0; j < 4; ++j) g[k][j] = to_f32(gv.v[j]); }
      if (AFFINE & 2) { Vec4<TPAR> bv = reinterpret_cast<const Vec4<TPAR>*>(Bt)[v];
#pragma unroll
        for (int j = 0; j < 4; ++j) bt[k][j] = to_f32(bv.v[j]); }
    }
  }
}

// Load this lane's part of a row as fp32, padded with zeros.
template <typename TIN, int C, int RPW>
__device__ __forceinline__ void load_row(const TIN* __restrict__ xrow, int vl, float (&x)[Geo<C, RPW>::KMAX][4]) {
  using GE = Geo<C, RPW>;
  const Vec4<TIN>* xv = reinterpret_cast<const Vec4<TIN>*>(xrow);
#pragma unroll
  for (int k = 0; k < GE::KMAX; ++k) {
    const int v = GE::LANES * k + vl;
    if (GE::has(k, vl)) {
      Vec4<TIN> d = xv[v];
#pragma unroll
      for (int j = 0; j < 4; ++j) x[k][j] = to_f32(d.v[j]);
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) x[k][j] = 0.f;
    }
  }
}

// Normalize one register-held row in place, and store it when `live`.
//
// All 32 lanes of the warp must call this.
template <typename TOUT, int C, int AFFINE, int RPW>
__device__ __forceinline__ void ln_row(float (&x)[Geo<C, RPW>::KMAX][4], const float (&g)[Geo<C, RPW>::KMAX][4],
                                       const float (&bt)[Geo<C, RPW>::KMAX][4], int vl, float eps, bool live, TOUT* __restrict__ yrow) {
  using GE = Geo<C, RPW>;
  static_assert(AFFINE != 2, "beta needs gamma");
  layer_norm_row<C, GE::LANES, (AFFINE & 1) != 0, (AFFINE & 2) != 0>(x, g, bt, vl, eps);
  if (!live) return;
#pragma unroll
  for (int k = 0; k < GE::KMAX; ++k) {
    const int v = GE::LANES * k + vl;
    if (GE::has(k, vl)) {
      Vec4<TOUT> out;
#pragma unroll
      for (int j = 0; j < 4; ++j) out.v[j] = from_f32<TOUT>(x[k][j]);
      *reinterpret_cast<Vec4<TOUT>*>(yrow + 4 * v) = out;
    }
  }
}

// Return the element offset of row r from its (outer, inner) strides.
__device__ __forceinline__ long long row_off(long long r, int inner, long long stride_outer, long long stride_inner) {
  const long long o = r / inner, i = r - o * inner;
  return o * stride_outer + i * stride_inner;
}

// Replicate ATen's LayerNorm forward on strided rows, writing Y contiguously.
template <typename TIN, typename TPAR, typename TOUT, int C, int AFFINE, int ROWS_PER_WARP>
__global__ void __launch_bounds__(256) exactln_fwd(const TIN* __restrict__ X, const TPAR* __restrict__ G, const TPAR* __restrict__ Bt,
                                                   TOUT* __restrict__ Y, int rows, int inner, long long stride_outer, long long stride_inner,
                                                   double eps_d, int row_step) {
  using GE = Geo<C, ROWS_PER_WARP>;
  const float eps = static_cast<float>(eps_d);
  const int lane = threadIdx.x & 31;
  const int vl = (ROWS_PER_WARP == 1) ? lane : (lane & (GE::LANES - 1));
  const int sub = (ROWS_PER_WARP == 1) ? 0 : (lane / GE::LANES);
  const int warp_in_block = threadIdx.x >> 5;
  const int warps_per_block = blockDim.x >> 5;
  const long long first = ((long long)blockIdx.x * warps_per_block + warp_in_block) * ROWS_PER_WARP + sub;

  float g[GE::KMAX][4], bt[GE::KMAX][4];
  load_params<TPAR, C, AFFINE, ROWS_PER_WARP>(G, Bt, vl, g, bt);

  // Out-of-range lanes still join the full-mask shuffles on a clamped row and skip the store.
  const long long warp_first = first - sub;
  for (long long rw = warp_first; rw < rows; rw += row_step) {
    const long long r_raw = rw + sub;
    const bool live = r_raw < rows;
    const long long r = live ? r_raw : (rows - 1);
    float x[GE::KMAX][4];
    load_row<TIN, C, ROWS_PER_WARP>(X + row_off(r, inner, stride_outer, stride_inner), vl, x);
    ln_row<TOUT, C, AFFINE, ROWS_PER_WARP>(x, g, bt, vl, eps, live, Y + r * (long long)C);
  }
}

// Fuse the pair residual add with the next block's LayerNorm.
//
// For each row r of the fp32 pair tensor z:
//     z_new[r] = z[r] + float(u[urow(r)])
//     ln[lrow(r)] = LayerNorm(z_new[r])
// The add matches torch's promote-add of the bf16 update: one fp32 addition per element (ATen's add:
// `a + alpha*b`, alpha = 1).
// The LayerNorm runs the replica above on the fp32 sum held in registers, giving the bits that the
// next block's own LayerNorm call would produce from z_new. Its output is stored as fp32 or cast to
// bf16. Rows of u and of the LayerNorm output are addressed by (outer, inner) strides, so
// transposed layouts need no copy. z and z_new are contiguous [rows, C] fp32.
template <typename TU, typename TLN, int C, int AFFINE, int ROWS_PER_WARP>
__global__ void __launch_bounds__(256) exactln_resid_fwd(const float* __restrict__ Z, const TU* __restrict__ U, const float* __restrict__ G,
                                                         const float* __restrict__ Bt, float* __restrict__ Znew, TLN* __restrict__ L, int rows,
                                                         int u_inner, long long u_so, long long u_si, int l_inner, long long l_so, long long l_si,
                                                         double eps_d, int row_step) {
  using GE = Geo<C, ROWS_PER_WARP>;
  const float eps = static_cast<float>(eps_d);
  const int lane = threadIdx.x & 31;
  const int vl = (ROWS_PER_WARP == 1) ? lane : (lane & (GE::LANES - 1));
  const int sub = (ROWS_PER_WARP == 1) ? 0 : (lane / GE::LANES);
  const int warp_in_block = threadIdx.x >> 5;
  const int warps_per_block = blockDim.x >> 5;
  const long long first = ((long long)blockIdx.x * warps_per_block + warp_in_block) * ROWS_PER_WARP + sub;

  float g[GE::KMAX][4], bt[GE::KMAX][4];
  load_params<float, C, AFFINE, ROWS_PER_WARP>(G, Bt, vl, g, bt);

  const long long warp_first = first - sub;
  for (long long rw = warp_first; rw < rows; rw += row_step) {
    const long long r_raw = rw + sub;
    const bool live = r_raw < rows;
    const long long r = live ? r_raw : (rows - 1);
    float x[GE::KMAX][4], uu[GE::KMAX][4];
    load_row<float, C, ROWS_PER_WARP>(Z + r * (long long)C, vl, x);
    load_row<TU, C, ROWS_PER_WARP>(U + row_off(r, u_inner, u_so, u_si), vl, uu);
    Vec4<float>* zv = reinterpret_cast<Vec4<float>*>(Znew + r * (long long)C);
#pragma unroll
    for (int k = 0; k < GE::KMAX; ++k) {
      if (GE::has(k, vl)) {
        Vec4<float> out;
#pragma unroll
        for (int j = 0; j < 4; ++j) { x[k][j] = __fadd_rn(x[k][j], uu[k][j]); out.v[j] = x[k][j]; }
        if (live) zv[GE::LANES * k + vl] = out;
      }
    }
    ln_row<TLN, C, AFFINE, ROWS_PER_WARP>(x, g, bt, vl, eps, live, L + row_off(r, l_inner, l_so, l_si));
  }
}

}  // namespace exactln
