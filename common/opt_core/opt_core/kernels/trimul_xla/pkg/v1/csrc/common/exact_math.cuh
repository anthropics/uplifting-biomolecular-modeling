// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0
// The triangle multiplication's two LayerNorms and its sigmoid, written to give cuEquivariance's output bits.
// CASE is 0 if the sequence length is a multiple of 4, and 1 otherwise. It affects only NORM_OUT.
#pragma once
#include <cstdint>

namespace exact_math {

// The gates' sigmoid, as 1 / (1 + 2^(-g log2(e))). A subnormal result becomes zero.
__device__ __forceinline__ float sigmoid(float g) {
  float power, result;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(power) : "f"(__fmul_rn(g, -1.44269504f)));
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(result) : "f"(__fadd_rn(1.f, power)));
  return result;
}

enum Norm { NORM_IN, NORM_OUT };

// The steps that divide by C or use eps.
template <int C>
struct Steps {
  static constexpr float INV_C = 1.f / C;

  static __device__ __forceinline__ float mean(float sum) { return __fmul_rn(sum, INV_C); }

  // 1 / sqrt(variance + eps), from the sum of (x - mean)^2.
  static __device__ __forceinline__ float rstd(float sum, float eps) {
    float result;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(result) : "f"(__fmaf_rn(sum, INV_C, eps)));
    return result;
  }
};

// Value i of an array of words that hold two bf16 values each.
__device__ __forceinline__ float unpack(const uint32_t* w, int i) {
  return __uint_as_float(i % 2 ? w[i / 2] & 0xffff0000u : w[i / 2] << 16);
}

// v[0] + v[1] + ... + v[N - 1], from left to right.
template <int N>
__device__ __forceinline__ float add_run(const float* v) {
  float sum = v[0];
#pragma unroll
  for (int i = 1; i < N; ++i) sum = __fadd_rn(sum, v[i]);
  return sum;
}

// This lane's x plus that of lane q ^ bit.
__device__ __forceinline__ float add_lanes(float x, int bit) { return __fadd_rn(x, __shfl_xor_sync(~0u, x, bit)); }

// Trades values with lane q ^ lane_bit, so that this bit of the lane and index_bit of the index change places.
__device__ __forceinline__ void transpose(float (&v)[16], int q, int lane_bit, int index_bit) {
  const bool upper = q & lane_bit;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    if (i & index_bit) continue;
    const float low = v[i], high = v[i + index_bit];
    const float other = __shfl_xor_sync(~0u, upper ? low : high, lane_bit);
    v[i] = upper ? other : low;
    v[i + index_bit] = upper ? high : other;
  }
}

// Adds a row's 64 partial sums p, and gives the total to all four lanes. Lane q has v[2k + j] = p[8k + 2q + j] if
// FRAGMENT, and v[8k + j] = p[32k + 8q + j] if not. To fold by s is to add p[i + s] to p[i].
template <Norm NORM, int CASE, bool FRAGMENT>
__device__ __forceinline__ float total(float (&v)[16], int q) {
  if constexpr (NORM == NORM_IN) {
    // Add each run of 8 from left to right, then fold by 32, 16 and 8.
    if constexpr (FRAGMENT) {
      transpose(v, q, 1, 2);
      transpose(v, q, 2, 4);
    }
    return add_lanes(add_lanes(__fadd_rn(add_run<8>(v), add_run<8>(v + 8)), 2), 1);
  } else if constexpr (CASE == 0) {
    // Fold by 32, 2, 1, 16, 8 and 4.
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = add_lanes(__fadd_rn(v[i], v[i + 8]), 1);
#pragma unroll
    for (int i = 0; i < 8; i += 2) v[i] = __fadd_rn(v[i], v[i + 1]);
    return add_lanes(__fadd_rn(__fadd_rn(v[0], v[4]), __fadd_rn(v[2], v[6])), 2);
  } else {
    // Add p[i], p[i + 4], ..., p[i + 60] from left to right, then fold by 2 and 1.
    transpose(v, q, 2, 1);
    return add_lanes(add_lanes(add_run<16>(v), 1), 2);
  }
}

// The statistics of one row of C bf16 values. Four neighboring lanes (q = lane % 4) share a row,
// and a warp's 32 lanes make each call together. A word holds two neighboring channels, the first
// in its low half.
template <Norm NORM, int C, int CASE, class S = Steps<C>>
struct Row {
  float mean, rstd;

  // Two rows: f[k][r + 2 * h] starts at channel 16k + 8h + 2q of row a (r = 0) or b (r = 1).
  // The values in f are left as they are.
  static __device__ __forceinline__ void from_fragment(uint32_t (&f)[C / 16][4], int lane, float eps, Row& a, Row& b) {
    uint32_t w[2][C / 8];
#pragma unroll
    for (int i = 0; i < C / 4; ++i) w[i % 2][i / 2] = f[i / 4][i % 4];
    a = compute<true>(w[0], lane % 4, eps);
    b = compute<true>(w[1], lane % 4, eps);
  }

  // One row, for NORM_IN only: w[4 * k + j] starts at channel 32k + 8q + 2j.
  static __device__ __forceinline__ Row from_words(const uint32_t (&w)[C / 8], int q, float eps) {
    static_assert(NORM == NORM_IN);
    return compute<false>(w, q, eps);
  }

  // The output for one of the row's values, before it is rounded to bf16.
  __device__ __forceinline__ float apply(float x, float gamma, float beta) const {
    return __fmaf_rn(__fmul_rn(__fsub_rn(x, mean), rstd), gamma, beta);
  }

 private:
  // In both passes, the partial sum p[i] takes channels i, i + 64, i + 128, ... in that order.
  template <bool FRAGMENT>
  static __device__ __forceinline__ Row compute(const uint32_t (&w)[C / 8], int q, float eps) {
    float sums[16] = {}, squares[16] = {};
#pragma unroll
    for (int i = 0; i < C / 4; ++i) sums[i % 16] = i < 16 ? unpack(w, i) : __fadd_rn(sums[i % 16], unpack(w, i));
    const float mean = S::mean(total<NORM, CASE, FRAGMENT>(sums, q));
#pragma unroll
    for (int i = 0; i < C / 4; ++i) {
      const float d = __fsub_rn(unpack(w, i), mean);
      squares[i % 16] = __fmaf_rn(d, d, squares[i % 16]);
    }
    return {mean, S::rstd(total<NORM, CASE, FRAGMENT>(squares, q), eps)};
  }
};

}  // namespace exact_math
