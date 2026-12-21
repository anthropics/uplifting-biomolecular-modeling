// SPDX-License-Identifier: Apache-2.0
// tmn_math.cuh — the NUMERICS STATEMENT of the triangle-multiplication kernels, shared by every architecture member (sm_90a: tmn_kernels.cuh;
// sm_80: csrc/sm80).  Per-element and per-row-statistic helpers only: nothing here depends on a fragment layout, an instruction set beyond
// sm_80, or a tile shape.  Every floating-point operation that is part of the statement is an explicit round-to-nearest fp32 instruction
// (__fadd_rn / __fsub_rn / __fmul_rn / __fmaf_rn) or a named approximate instruction, so the compiler can neither contract nor reorder it.
//
// The statement (class REF = the rounding sequence of cuequivariance_torch 0.11.1 triangle_multiplicative_update, which fpf_trimul_v4 shares
// up to reduction order):
//   LN(x)     fp32 statistics per row: mean = sum(x) * (1/C); var = sum((x - mean)^2) * (1/C) (centred, biased); rstd = rsqrt.approx.ftz(var + eps);
//             y = fma((x - mean) * rstd, gamma, beta) in fp32, rounded ONCE to bf16 (RN-even).  A bf16 input enters exactly (bf16 -> fp32 is exact),
//             an fp32 input enters natively (never pre-rounded).  Reductions: sums of small groups of neighbouring elements, a balanced pairwise
//             tree over the groups a thread holds (tree_sum), then a butterfly across the lanes sharing the row.  (The bitwise variant's
//             LayerNorm is in exact_math.cuh.)
//   GEMMs     bf16 x bf16 -> fp32 accumulate; accumulators are never rounded before the gate.
//   gate      o = sigmoid(g) * p (* mask) on the fp32 accumulators, with exact_math.cuh's sigmoid, then ONE bf16
//             rounding (the a / b planes; the K3 update).
//   residual  bf16 z: out = bf16(z + o) (the framework's bf16 add: exact fp32 sum of two bf16 values, rounded once); fp32 z: out = z + o in fp32.
// Class TX (kept for comparison with trimul_tx 1.2, whose bytes it reproduces at c_z = c_hidden = 256): the same statistics with rsqrtf, and the
// affine refactored as y = fma(x, rstd * gamma, fma(-mean * rstd, gamma, beta)) — one more rounding and a cancellation-prone constant term; it is
// measurably looser on rows whose mean is large against their spread and is never the default.
#pragma once
#include <cuda_bf16.h>
#include <cstdint>
#include "exact_math.cuh"

#ifndef TMN_MATH_DEVI
#define TMN_MATH_DEVI __device__ __forceinline__
#endif

namespace tmn {
namespace math {

enum Cls : int { REF = 0, TX = 1 };

TMN_MATH_DEVI uint32_t pack_bf16_rn(float lo, float hi) { uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
TMN_MATH_DEVI float bf16_lo(uint32_t v) { return __uint_as_float(v << 16); }
TMN_MATH_DEVI float bf16_hi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }
TMN_MATH_DEVI float round_bf16(float v) { return bf16_lo(pack_bf16_rn(v, 0.f)); }

TMN_MATH_DEVI float rsqrt_approx_ftz(float x) { float y; asm("rsqrt.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }
TMN_MATH_DEVI float div_full(float a, float b) { float y; asm("div.full.f32 %0, %1, %2;\n" : "=f"(y) : "f"(a), "f"(b)); return y; }

template <int LO, int LEN> struct TreeSum {
  template <int N_> static TMN_MATH_DEVI float run(const float (&v)[N_]) { return __fadd_rn(TreeSum<LO, LEN / 2>::run(v), TreeSum<LO + LEN / 2, LEN - LEN / 2>::run(v)); }
};
template <int LO> struct TreeSum<LO, 1> {
  template <int N_> static TMN_MATH_DEVI float run(const float (&v)[N_]) { return v[LO]; }
};
template <int N_>
TMN_MATH_DEVI float tree_sum(const float (&v)[N_]) { return TreeSum<0, N_>::run(v); }

TMN_MATH_DEVI float ln_mean(float row_sum, float inv_c) { return __fmul_rn(row_sum, inv_c); }
template <int CLS = REF>
TMN_MATH_DEVI float ln_rstd(float centred_sq_sum, float inv_c, float eps) {
  const float v = __fadd_rn(__fmul_rn(centred_sq_sum, inv_c), eps);
  return CLS == TX ? rsqrtf(v) : rsqrt_approx_ftz(v);
}
// Split 1 / C into two floats so the mean of a constant row is exact.
template <int C> TMN_MATH_DEVI float row_mean(float sum) {
  constexpr float head = float(((1 << 30) / C) / 1073741824.0);
  constexpr float tail = float(((1 << 30) % C) / (C * 1073741824.0));
  float mean;
  asm("{ .reg .f32 t; mul.rn.f32 t, %1, %3; fma.rn.f32 %0, %1, %2, t; }"
      : "=f"(mean) : "f"(sum), "f"(head), "f"(tail));
  return mean;
}
template <int C> TMN_MATH_DEVI float row_scale(float squares, float eps) {
  constexpr float head = float(((1 << 30) / C) / 1073741824.0);
  constexpr float tail = float(((1 << 30) % C) / (C * 1073741824.0));
  float scale;
  asm("{ .reg .f32 t; fma.rn.f32 t, %1, %3, %4; fma.rn.f32 t, %1, %2, t; rsqrt.approx.ftz.f32 %0, t; }"
      : "=f"(scale) : "f"(squares), "f"(head), "f"(tail), "f"(eps));
  return scale;
}
// The fast variant's K1 uses these in place of exact_math::Steps at width 384.
template <int C> struct SplitSteps {
  static TMN_MATH_DEVI float mean(float sum) { return row_mean<C>(sum); }
  static TMN_MATH_DEVI float rstd(float squares, float eps) { return row_scale<C>(squares, eps); }
};
TMN_MATH_DEVI float ln_sq(float x, float mean) { const float d = __fsub_rn(x, mean); return __fmul_rn(d, d); }
TMN_MATH_DEVI float ln_sq_acc(float acc, float x, float mean) { const float d = __fsub_rn(x, mean); return __fmaf_rn(d, d, acc); }
TMN_MATH_DEVI float ln_affine(float x, float mean, float rstd, float gamma, float beta) {
  return __fmaf_rn(__fmul_rn(__fsub_rn(x, mean), rstd), gamma, beta);
}
TMN_MATH_DEVI float ln_affine_tx(float x, float rstd, float mean_rstd, float gamma, float beta) {
  return fmaf(x, rstd * gamma, fmaf(-mean_rstd, gamma, beta));
}

using exact_math::sigmoid;
TMN_MATH_DEVI float gate(float g, float p) { return __fmul_rn(sigmoid(g), p); }
TMN_MATH_DEVI float gate(float g, float p, float m) { return __fmul_rn(__fmul_rn(sigmoid(g), p), m); }

TMN_MATH_DEVI uint32_t residual_bf16x2(uint32_t z2, uint32_t o2) {
  return pack_bf16_rn(__fadd_rn(bf16_lo(z2), bf16_lo(o2)), __fadd_rn(bf16_hi(z2), bf16_hi(o2)));
}
TMN_MATH_DEVI float residual_f32(float z, float o_rounded) { return __fadd_rn(z, o_rounded); }

}  // namespace math
}  // namespace tmn
