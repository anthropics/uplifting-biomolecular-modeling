// Triangle-attention forward for sm_80 using mma.sync and a multistage cp.async pipeline.
//
//     logits[k] = scale * q[b,i,h,q,:] . k[b,i,h,k,:] + bias[b,h,q,k], or -inf where mask[b,i,k] == 0
//     out[b,i,h,q,:] = softmax(logits) @ v[b,i,h,:,:]
//
// The main pass keeps no running max and renormalizes by powers of two. Tiles that end non-finite
// or with a zero sum are recomputed with an exact running max.
#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <type_traits>

#ifndef TS_DEVI
#define TS_DEVI __device__ __forceinline__
#endif

namespace triattn_sm80 {

namespace ptx {
TS_DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
TS_DEVI void ldsm_x4(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
TS_DEVI void ldsm_x2(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
}
TS_DEVI void ldsm_x4_t(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
TS_DEVI float4 lds128f(uint32_t addr) {
  float4 v; asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr)); return v;
}
TS_DEVI void mma16816(float* c, const uint32_t* a, const uint32_t* b) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// d = a * b + c, with c in separate registers.
TS_DEVI void mma16816c(float* d, const uint32_t* a, const uint32_t* b, const float* c) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}
TS_DEVI float ex2f(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }
TS_DEVI uint32_t pack_bf16(float lo, float hi) { uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
// Hide x from the compiler so that it is not rematerialized.
template <typename U> TS_DEVI U opaque(U x) { asm volatile("" : "+r"(x)); return x; }
// 16-byte async copy to shared memory. Zero-fills without reading when `full` is false.
TS_DEVI void cp_async16(uint32_t dst, const void* src, bool full) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(full ? 16 : 0) : "memory");
}
TS_DEVI void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
// Barrier without the .aligned assumption: warps may reach it from different code locations.
TS_DEVI void cta_sync_any() { asm volatile("barrier.sync 0;\n" ::: "memory"); }
template <int N> TS_DEVI void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
}  // namespace ptx
using namespace ptx;

constexpr int BN = 64;
constexpr int BH = 32;  // Keys per half tile (one pipeline stage).
// Scaled row sums stay near 2^-SHIFT and are renormalized when they leave [2^-(SHIFT+20), 2^-(SHIFT-20)].
constexpr int SHIFT = 64;
constexpr uint32_t RN_LO = (uint32_t)(127 - SHIFT - 20) << 23, RN_WIDTH = 40u << 23;
enum : int { CLS_SKIP = 0, CLS_MIXED = 1, CLS_FULL = 2 };
enum : int { ROW_INTERVAL = 0, ROW_RAGGED = 1, ROW_UNIFORM = 2 };
enum : int { FIX_TILES = 0, FIX_RESERVED = 1, FIX_COUNT = 2, FIX_LIST = 3 };

// Strides are in elements, and q, k, v and out must have unit stride along the head dimension.
struct Args {
  const __nv_bfloat16* q; long long q_sB, q_sN, q_sH, q_sS;
  const __nv_bfloat16* k; long long k_sB, k_sN, k_sH, k_sS;
  const __nv_bfloat16* v; long long v_sB, v_sN, v_sH, v_sS;
  __nv_bfloat16* out;     long long o_sB, o_sN, o_sH, o_sS;
  const float* bias;  // Staged bias, written by `stage_bias_kernel`.
  const int4* rows;  // [B*N] {key begin, key end, kind, 0} per pair row, or nullptr without a mask.
  const uint32_t* maskw;
  float* lse;  // [B,N,H,S_q] per-row log2-sum-exp, or nullptr.
  int* fix;
  int B, N, H, S_q, S_kv;
  int n_ktiles, S128, S64;
  int qb;
  float c1;  // scale * log2(e)
  int dbg;  // Debug bits. Some of them make the results invalid.
};

// Compile-time tile geometry and kernel variant.
template <int kHeadDim, int kWR, int kRW, int kQG, int kStages, bool kSafe, bool kGeneral, bool kLse, int kMinBlocks = 1>
struct Traits {
  static constexpr int D = kHeadDim, WR = kWR, RW = kRW, R = kWR * kRW, QG = kQG, STAGES = kStages, MINB = kMinBlocks;
  static constexpr bool SAFE = kSafe, GENERAL = kGeneral, LSE = kLse;
  static constexpr int WARPS = WR * QG, THREADS = 32 * WARPS, BM = 32 * QG;
  static constexpr int KK = D / 16;
  static constexpr int DN = D / 8;
  static constexpr int CPR = D / 8;
  static constexpr int RP = 64 / D;
  static constexpr int ROWB = 2 * D;
  static constexpr int KV_HALF = BH * ROWB;
  static constexpr int BIAS_BOX = BM * BH * 4;
  static constexpr int KOFF = BIAS_BOX, VOFF = KOFF + R * KV_HALF, SLOT_BYTES = VOFF + R * KV_HALF;
  static constexpr int LEAD = STAGES - 2;
  static constexpr int SMEM_BYTES = STAGES * SLOT_BYTES + 384;
  static_assert(D == 16 || D == 32 || D == 64, "head dim");
  static_assert(RW == 1 || RW == 2, "rows per warp");
  static_assert(STAGES >= 3 && STAGES <= 8, "ring slots (>= 3: one landing while one is consumed and one computed ahead)");
  static_assert(SMEM_BYTES <= 163 * 1024, "shared memory per block (sm_80 opt-in max 163 KB)");
  static_assert(QG >= 1 && QG <= 4 && WR >= 1 && R <= 8, "geometry");
  static_assert(BH * CPR <= THREADS || (BH * CPR) % THREADS == 0, "K/V chunk mapping (a thread owns whole chunks of a half)");
};

template <class T>
struct __align__(128) SmemT {
  uint8_t slot[T::STAGES][T::SLOT_BYTES];
  int4 rowtab[8];
  int flagged;
  int kt_lo, kt_hi;
};
template <class T> constexpr bool smem_fits() { return sizeof(SmemT<T>) + 127 <= (size_t)T::SMEM_BYTES; }

typedef float CFrag[2][4][4];
// Per-thread output, row sums, softmax offsets and Q fragments for one pair row.
template <class T>
struct FragT { float o[2][T::DN][4]; float l4[2][4]; float m[2][2]; uint32_t qa[2][T::KK][4]; uint32_t seeded; };
struct Lanes { uint32_t bA, bB, kLane[2], vLane[4]; };

template <class T>
TS_DEVI void load_kb(uint32_t* kb, uint32_t rowb, const Lanes& L, int w) {
  if constexpr (T::D == 16) { ldsm_x2(kb, rowb + L.kLane[0] + w * T::KV_HALF); }
  else {
#pragma unroll
    for (int gq = 0; gq < T::CPR / 4; ++gq) ldsm_x4(kb + 4 * gq, rowb + L.kLane[gq] + w * T::KV_HALF);
  }
}

// Compute Q K^T plus the staged bias for the jj-th group of 8 keys.
template <class T, bool MASK>
TS_DEVI void s_column(CFrag* c, const FragT<T>* f, const Lanes& L, uint32_t sS, int jj, unsigned act, const uint32_t* mw, int t) {
  const uint32_t a = sS + ((jj & 1) ? L.bB : L.bA) + jj * 64;
  const float4 v0 = lds128f(a), v1 = lds128f(a + 2048);
  const float cb0[4] = {v0.x, v0.y, v0.z, v0.w}, cb1[4] = {v1.x, v1.y, v1.z, v1.w};
  const uint32_t rowb = sS + T::KOFF + jj * 8 * T::ROWB;
#pragma unroll
  for (int w = 0; w < T::RW; ++w) {
    if (T::RW == 1 || (act & (1u << w))) {
      uint32_t kb[2 * T::KK];
      load_kb<T>(kb, rowb, L, w);
      mma16816c(c[w][0][jj], f[w].qa[0][0], kb, cb0); mma16816c(c[w][1][jj], f[w].qa[1][0], kb, cb1);
#pragma unroll
      for (int kk = 1; kk < T::KK; ++kk) { mma16816(c[w][0][jj], f[w].qa[0][kk], kb + 2 * kk); mma16816(c[w][1][jj], f[w].qa[1][kk], kb + 2 * kk); }
      if (MASK && mw[w] != ~0u) {
        const int bit = 8 * jj + 2 * t;
        const bool k0 = (mw[w] >> bit) & 1, k1 = (mw[w] >> (bit + 1)) & 1;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          if (!k0) { c[w][mt][jj][0] = -INFINITY; c[w][mt][jj][2] = -INFINITY; }
          if (!k1) { c[w][mt][jj][1] = -INFINITY; c[w][mt][jj][3] = -INFINITY; }
        }
      }
    }
  }
}

template <class T>
TS_DEVI void front(CFrag* c, const FragT<T>* f, const Lanes& L, uint32_t sS, unsigned act, const uint32_t* mw, int t) {
#pragma unroll
  for (int jj = 0; jj < 4; ++jj) s_column<T, false>(c, f, L, sS, jj, act, mw, t);
}

TS_DEVI void apply_mask(CFrag& c, uint32_t mw, int t) {
#pragma unroll
  for (int jl = 0; jl < 4; ++jl) {
    const int bit = 8 * jl + 2 * t;
    const bool k0 = (mw >> bit) & 1, k1 = (mw >> (bit + 1)) & 1;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      if (!k0) { c[mt][jl][0] = -INFINITY; c[mt][jl][2] = -INFINITY; }
      if (!k1) { c[mt][jl][1] = -INFINITY; c[mt][jl][3] = -INFINITY; }
    }
  }
}

template <class T>
TS_DEVI void exp_column(CFrag& c, const FragT<T>& f, int j, float c1) {
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    c[mt][j][0] = ex2f(fmaf(c[mt][j][0], c1, -f.m[mt][0])); c[mt][j][1] = ex2f(fmaf(c[mt][j][1], c1, -f.m[mt][0]));
    c[mt][j][2] = ex2f(fmaf(c[mt][j][2], c1, -f.m[mt][1])); c[mt][j][3] = ex2f(fmaf(c[mt][j][3], c1, -f.m[mt][1]));
  }
}

// Convert the softmax weights P to bf16 and add the rounded values to the row sums.
template <class T>
TS_DEVI void pack_slice(uint32_t (&pa)[2][4], const CFrag& c, FragT<T>& f, int kl, const uint32_t* ones) {
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    pa[mt][0] = pack_bf16(c[mt][2 * kl][0], c[mt][2 * kl][1]);         pa[mt][1] = pack_bf16(c[mt][2 * kl][2], c[mt][2 * kl][3]);
    pa[mt][2] = pack_bf16(c[mt][2 * kl + 1][0], c[mt][2 * kl + 1][1]); pa[mt][3] = pack_bf16(c[mt][2 * kl + 1][2], c[mt][2 * kl + 1][3]);
    mma16816(f.l4[mt], pa[mt], ones);
  }
}

template <class T>
TS_DEVI void pv_slice(FragT<T>& f, const Lanes& L, uint32_t sS, int kl, const uint32_t (&pa)[2][4], int w) {
  const uint32_t sV = sS + T::VOFF + w * T::KV_HALF + kl * 16 * T::ROWB;
#pragma unroll
  for (int pp = 0; pp < T::DN / 2; ++pp) {
    uint32_t vb[4]; ldsm_x4_t(vb, sV + L.vLane[pp]);
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) { mma16816(f.o[mt][2 * pp], pa[mt], vb); mma16816(f.o[mt][2 * pp + 1], pa[mt], vb + 2); }
  }
}

// Process one half tile for one pair row without pipelining: exponentials, row sums and O += P V.
template <class T>
TS_DEVI void expoback(CFrag& c, FragT<T>& f, const Lanes& L, uint32_t sS, float c1, const uint32_t* ones, int w) {
  if (T::SAFE) {
    float mx[2][2];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      mx[mt][0] = fmaxf(fmaxf(fmaxf(c[mt][0][0], c[mt][0][1]), fmaxf(c[mt][1][0], c[mt][1][1])), fmaxf(fmaxf(c[mt][2][0], c[mt][2][1]), fmaxf(c[mt][3][0], c[mt][3][1])));
      mx[mt][1] = fmaxf(fmaxf(fmaxf(c[mt][0][2], c[mt][0][3]), fmaxf(c[mt][1][2], c[mt][1][3])), fmaxf(fmaxf(c[mt][2][2], c[mt][2][3]), fmaxf(c[mt][3][2], c[mt][3][3])));
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        mx[mt][hh] = fmaxf(mx[mt][hh], __shfl_xor_sync(~0u, mx[mt][hh], 1));
        mx[mt][hh] = fmaxf(mx[mt][hh], __shfl_xor_sync(~0u, mx[mt][hh], 2));
        mx[mt][hh] = fmaxf(f.m[mt][hh], mx[mt][hh] * c1);
      }
    }
    bool up = false;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) { up |= mx[mt][0] > f.m[mt][0]; up |= mx[mt][1] > f.m[mt][1]; }
    if (__any_sync(~0u, up)) {
#pragma unroll
      for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const float corr = ex2f(fmaxf(f.m[mt][hh] - mx[mt][hh], -130.f));
          f.m[mt][hh] = mx[mt][hh];
          f.l4[mt][2 * hh] *= corr; f.l4[mt][2 * hh + 1] *= corr;
#pragma unroll
          for (int dn = 0; dn < T::DN; ++dn) { f.o[mt][dn][2 * hh] *= corr; f.o[mt][dn][2 * hh + 1] *= corr; }
        }
    }
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) exp_column<T>(c, f, j, c1);
#pragma unroll
  for (int kl = 0; kl < 2; ++kl) {
    uint32_t pa[2][4];
    pack_slice<T>(pa, c, f, kl, ones);
    pv_slice<T>(f, L, sS, kl, pa, w);
  }
}

// Software-pipelined phases that interleave exponentials with independent tensor-core MMAs across half tiles.
template <class T, bool DEF>
TS_DEVI void phaseA(CFrag* c, FragT<T>* f, const Lanes& L, uint32_t sP, uint32_t sS, float c1, const uint32_t* ones, int t) {
  constexpr unsigned ALL = (1u << T::RW) - 1u;
  uint32_t pa[T::RW][2][4];
  if (DEF) {
#pragma unroll
    for (int w = 0; w < T::RW; ++w) pack_slice<T>(pa[w], c[w], f[w], 1, ones);
  }
#pragma unroll
  for (int w = 0; w < T::RW; ++w) {
    exp_column<T>(c[w], f[w], 0, c1);
    if (DEF) pv_slice<T>(f[w], L, sP, 1, pa[w], w);
  }
#pragma unroll
  for (int w = 0; w < T::RW; ++w) {
    exp_column<T>(c[w], f[w], 1, c1);
    if (DEF) s_column<T, false>(c, f, L, sS, T::RW == 1 ? 2 : 2 + w, ALL, nullptr, t);
  }
  if (DEF && T::RW == 1) s_column<T, false>(c, f, L, sS, 3, ALL, nullptr, t);
}
template <class T, bool NEXT>
TS_DEVI void phaseB(CFrag* c, FragT<T>* f, const Lanes& L, uint32_t sS, uint32_t sN, float c1, const uint32_t* ones, int t) {
  constexpr unsigned ALL = (1u << T::RW) - 1u;
  uint32_t pa[T::RW][2][4];
#pragma unroll
  for (int w = 0; w < T::RW; ++w) pack_slice<T>(pa[w], c[w], f[w], 0, ones);
#pragma unroll
  for (int w = 0; w < T::RW; ++w) {
    exp_column<T>(c[w], f[w], 2, c1);
    if (NEXT) s_column<T, false>(c, f, L, sN, T::RW == 1 ? 0 : w, ALL, nullptr, t);
  }
  if (NEXT && T::RW == 1) s_column<T, false>(c, f, L, sN, 1, ALL, nullptr, t);
#pragma unroll
  for (int w = 0; w < T::RW; ++w) {
    exp_column<T>(c[w], f[w], 3, c1);
    pv_slice<T>(f[w], L, sS, 0, pa[w], w);
  }
}
template <class T, bool NEXT>
TS_DEVI void flush(CFrag* c, FragT<T>* f, const Lanes& L, uint32_t sS, uint32_t sN, const uint32_t* ones, int t) {
  constexpr unsigned ALL = (1u << T::RW) - 1u;
  uint32_t pa[T::RW][2][4];
#pragma unroll
  for (int w = 0; w < T::RW; ++w) pack_slice<T>(pa[w], c[w], f[w], 1, ones);
#pragma unroll
  for (int w = 0; w < T::RW; ++w) {
    pv_slice<T>(f[w], L, sS, 1, pa[w], w);
    if (NEXT) s_column<T, false>(c, f, L, sN, T::RW == 1 ? 2 : 2 + w, ALL, nullptr, t);
  }
  if (NEXT && T::RW == 1) s_column<T, false>(c, f, L, sN, 3, ALL, nullptr, t);
}

// Initialize each row's softmax offset from the first half tile with a finite logit.
template <class T>
TS_DEVI void rebase(const CFrag& c, FragT<T>& f, float c1) {
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    float mx[2];
    mx[0] = fmaxf(fmaxf(fmaxf(c[mt][0][0], c[mt][0][1]), fmaxf(c[mt][1][0], c[mt][1][1])), fmaxf(fmaxf(c[mt][2][0], c[mt][2][1]), fmaxf(c[mt][3][0], c[mt][3][1])));
    mx[1] = fmaxf(fmaxf(fmaxf(c[mt][0][2], c[mt][0][3]), fmaxf(c[mt][1][2], c[mt][1][3])), fmaxf(fmaxf(c[mt][2][2], c[mt][2][3]), fmaxf(c[mt][3][2], c[mt][3][3])));
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(~0u, mx[hh], 1));
      mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(~0u, mx[hh], 2));
      const uint32_t bit = 1u << (2 * mt + hh);
      if (!(f.seeded & bit) && mx[hh] > -INFINITY && mx[hh] < INFINITY) { f.m[mt][hh] = mx[hh] * c1 + (float)SHIFT; f.seeded |= bit; }
    }
  }
}

// For rows whose running sum is out of range, rescale by an exact power of two.
template <class T>
TS_DEVI void renormalise(FragT<T>& f, CFrag& c, bool pend) {
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const float l = f.l4[mt][2 * hh];
      if (l > 0.f && (__float_as_uint(l) - RN_LO) > RN_WIDTH) {
        const int k = min(max((int)((__float_as_uint(l) >> 23) & 0xff) - 127 + SHIFT, -126), 126);
        const float corr = __uint_as_float((uint32_t)(127 - k) << 23);
        f.m[mt][hh] += (float)k;
        f.l4[mt][2 * hh] *= corr; f.l4[mt][2 * hh + 1] *= corr;
#pragma unroll
        for (int dn = 0; dn < T::DN; ++dn) { f.o[mt][dn][2 * hh] *= corr; f.o[mt][dn][2 * hh + 1] *= corr; }
        if (pend) { c[mt][2][2 * hh] *= corr; c[mt][2][2 * hh + 1] *= corr; c[mt][3][2 * hh] *= corr; c[mt][3][2 * hh + 1] *= corr; }
      }
    }
}

// Write the mean of v over keys for fully masked pair rows.
//
// Keep this summation order, since it determines the output bits.
template <class T>
TS_DEVI void uniform_rows_out(const Args& p, int b, int i, int h, int qt, int wq, int wr, int lane) {
  constexpr int D2 = T::D / 2, LP = 32 / D2;
  constexpr int WPR = T::QG / T::RW;
  static_assert(T::QG % T::RW == 0, "uniform rows: the q-group warps of a row set split evenly over the warp's rows");
  if (qt != 0 || (wq % T::RW) != wr) return;
  const int dp = lane % D2, part = lane / D2;
  const __nv_bfloat16* vb = p.v + (long long)b * p.v_sB + (long long)i * p.v_sN + (long long)h * p.v_sH + 2 * dp;
  float a0 = 0.f, a1 = 0.f;
#pragma unroll 8
  for (int k = part; k < p.S_kv; k += LP) {
    const uint32_t u = __ldg(reinterpret_cast<const uint32_t*>(vb + (long long)k * p.v_sS));
    a0 += __uint_as_float(u << 16); a1 += __uint_as_float(u & 0xffff0000u);
  }
#pragma unroll
  for (int o = D2; o < 32; o <<= 1) { a0 += __shfl_xor_sync(~0u, a0, o); a1 += __shfl_xor_sync(~0u, a1, o); }
  const float inv = 1.f / (float)p.S_kv;
  const uint32_t w = pack_bf16(a0 * inv, a1 * inv);
  __nv_bfloat16* ob = p.out + (long long)b * p.o_sB + (long long)i * p.o_sN + (long long)h * p.o_sH + 2 * dp;
  for (int q0 = (wq / T::RW) * 32; q0 < p.S_q; q0 += WPR * 32) {
#pragma unroll
    for (int r = part; r < 32; r += LP) {
      const int q = q0 + r;
      if (q < p.S_q) *reinterpret_cast<uint32_t*>(ob + (long long)q * p.o_sS) = w;
    }
    if (T::LSE) { const int q = q0 + lane; if (p.lse != nullptr && q < p.S_q) p.lse[(((long long)b * p.N + i) * p.H + h) * (long long)p.S_q + q] = log2f((float)p.S_kv); }
  }
}

TS_DEVI uint32_t interval_word(int a, int e, int kbase) {
  const int lo = min(max(a - kbase, 0), 32), hi = min(max(e - kbase, 0), 32);
  const uint32_t mhi = hi >= 32 ? ~0u : ((1u << hi) - 1u), mlo = lo >= 32 ? ~0u : ((1u << lo) - 1u);
  return hi > lo ? (mhi & ~mlo) : 0u;
}

// Helpers that load 32 keys of bias, K and V into one pipeline stage with cp.async.
template <class T>
TS_DEVI uint32_t kv_swz(int n) { return (uint32_t)((n / T::RP) & (T::CPR - 1)); }

template <class T>
struct Loader {
  static constexpr int RSTEP = T::THREADS / 8;
  static constexpr int NBI = (T::BM + RSTEP - 1) / RSTEP;
  static constexpr int CH = BH * T::CPR;
  static constexpr int CPT = (CH + T::THREADS - 1) / T::THREADS;
  static constexpr int RPI = CPT > 1 ? 1 : T::THREADS / CH;
  static constexpr int NKI = (T::R + RPI - 1) / RPI;
  static constexpr int KSTEP = T::THREADS / T::CPR;
  // Whether the bias and K/V tiles split evenly across threads. If not, `load` skips chunks that
  // would overwrite adjacent shared memory.
  static constexpr bool BALL = (T::BM % RSTEP == 0), KALL = (T::R % RPI == 0);
  static_assert(NBI <= 8 && NKI <= 8, "chunk predicate bits");
  static_assert(CPT == 1 || (CH % T::THREADS == 0 && KSTEP % (T::RP * T::CPR) == 0 && CPT * KSTEP == BH), "multi-chunk K/V mapping (same swizzle phase, whole half)");
  const char* bsrc; const char* ksrc; const char* vsrc;
  uint32_t bdst, kdst;
  // Per-chunk flags. Bits 0-7: bias row in range, 8-15: K/V row in range, 16-23: bias chunk exists,
  // 24-31: K/V chunk exists.
  uint32_t okbits;
  int key;

  TS_DEVI void init(const Args& p, int b, int h, int i0, int q_base, int u0, int tid) {
    const int br = tid >> 3, bc = tid & 7;
    const int rows_ok = min(T::BM, p.S128 - q_base);
    okbits = 0u;
#pragma unroll
    for (int it = 0; it < NBI; ++it) okbits |= ((uint32_t)(br + RSTEP * it < rows_ok) << it) | ((uint32_t)(br + RSTEP * it < T::BM) << (16 + it));
    bsrc = reinterpret_cast<const char*>(p.bias + (((long long)b * p.H + h) * p.S128 + q_base + br) * (long long)p.S64 + (long long)u0 * BH + bc * 4);
    bdst = (uint32_t)(br * 128 + bc * 16);
    const int r0 = tid / CH, rem = tid % CH, n0 = rem / T::CPR, kc = rem % T::CPR, nrows = min(T::R, p.N - i0);
#pragma unroll
    for (int it = 0; it < NKI; ++it) okbits |= ((uint32_t)(r0 + it * RPI < nrows) << (8 + it)) | ((uint32_t)(r0 + it * RPI < T::R) << (24 + it));
    key = u0 * BH + n0;
    kdst = (uint32_t)(r0 * T::KV_HALF + n0 * T::ROWB) + ((((uint32_t)kc) ^ kv_swz<T>(n0)) << 4);
    ksrc = reinterpret_cast<const char*>(p.k + (long long)b * p.k_sB + (long long)(i0 + r0) * p.k_sN + (long long)h * p.k_sH + (long long)key * p.k_sS + 8 * kc);
    vsrc = reinterpret_cast<const char*>(p.v + (long long)b * p.v_sB + (long long)(i0 + r0) * p.v_sN + (long long)h * p.v_sH + (long long)key * p.v_sS + 8 * kc);
  }
  // Issue this thread's chunks of the next half tile into slot s0, then advance.
  TS_DEVI void load(const Args& p, uint32_t s0) {
    const long long brow = (long long)RSTEP * p.S64 * 4;
#pragma unroll
    for (int it = 0; it < NBI; ++it)
      if (BALL || ((okbits >> (16 + it)) & 1u)) cp_async16(s0 + bdst + it * (RSTEP * 128), bsrc + it * brow, (okbits >> it) & 1u);
    const long long krow = (long long)RPI * p.k_sN * 2, vrow = (long long)RPI * p.v_sN * 2;
    if constexpr (CPT == 1) {
      const bool kok = key < p.S_kv;
#pragma unroll
      for (int it = 0; it < NKI; ++it) {
        if (!KALL && !((okbits >> (24 + it)) & 1u)) continue;
        const bool ok = kok && ((okbits >> (8 + it)) & 1u);
        const uint32_t so = s0 + kdst + it * RPI * T::KV_HALF;
        cp_async16(so + T::KOFF, ksrc + it * krow, ok);
        cp_async16(so + T::VOFF, vsrc + it * vrow, ok);
      }
    } else {
      const long long kkey = (long long)KSTEP * p.k_sS * 2, vkey = (long long)KSTEP * p.v_sS * 2;
#pragma unroll
      for (int it = 0; it < NKI; ++it) {
        if (!KALL && !((okbits >> (24 + it)) & 1u)) continue;
        const bool rok = (okbits >> (8 + it)) & 1u;
#pragma unroll
        for (int j = 0; j < CPT; ++j) {
          const bool ok = rok && (key + j * KSTEP < p.S_kv);
          const uint32_t so = s0 + kdst + it * RPI * T::KV_HALF + j * (KSTEP * T::ROWB);
          cp_async16(so + T::KOFF, ksrc + it * krow + j * kkey, ok);
          cp_async16(so + T::VOFF, vsrc + it * vrow + j * vkey, ok);
        }
      }
    }
    bsrc += BH * 4; ksrc += (long long)BH * p.k_sS * 2; vsrc += (long long)BH * p.v_sS * 2; key += BH;
  }
};

// Compute one CTA tile of R pair rows x BM queries.
//
// Return whether this thread's rows are finite with positive sums. All threads must call it.
template <class T>
TS_DEVI bool cta_tile(const Args& p, SmemT<T>& sm, int qt, int yg, int bz) {
  constexpr int R = T::R, RW = T::RW, QG = T::QG, ST = T::STAGES;
  static_assert(smem_fits<T>(), "SmemT must fit the dynamic shared memory the launch asks for");
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int rs = warp / QG, wq = warp % QG, rr0 = rs * RW;
  const int i0 = yg * R, b = bz / p.H, h = bz % p.H;
  const int q_base = qt * T::BM, S = p.S_kv, nh = (S + BH - 1) / BH, nkt = p.n_ktiles;
  const bool renorm_on = !(p.dbg & 32);

  int ra[RW], re[RW], ta[RW], te[RW]; bool present[RW];
#pragma unroll
  for (int w = 0; w < RW; ++w) {
    const int i = i0 + rr0 + w;
    present[w] = i < p.N;
    ra[w] = 0; re[w] = S;
    // This branch assumes that the caller has checked `rows_plain`.
    if (!T::GENERAL && p.rows != nullptr && present[w]) {
      const int4 ri = p.rows[(long long)b * p.N + i]; ra[w] = ri.x; re[w] = min(ri.y, S);
    }
    const bool streams = present[w] && re[w] > ra[w];
    ta[w] = streams ? (ra[w] / BH) : 0; te[w] = streams ? ((re[w] + BH - 1) / BH) : 0;
  }
  __syncthreads();  // In `fix_kernel`, the previous tile may still be using shared memory.
  if (tid == 0) { sm.flagged = 0; sm.kt_lo = nh; sm.kt_hi = 0; }
  __syncthreads();
  if constexpr (T::GENERAL) {
    if (tid < R) {
      const int i = i0 + tid;
      int4 ri = make_int4(0, S, i < p.N ? ROW_INTERVAL : -1, 0);
      if (p.rows != nullptr && i < p.N) { const int4 g4 = p.rows[(long long)b * p.N + i]; ri.x = g4.x; ri.y = min(g4.y, S); ri.z = g4.z; }
      sm.rowtab[tid] = ri;
      if (ri.z >= 0 && ri.z != ROW_UNIFORM && ri.y > ri.x) { atomicMin(&sm.kt_lo, ri.x / BH); atomicMax(&sm.kt_hi, (ri.y + BH - 1) / BH); }
    }
  } else if (lane == 0) {
#pragma unroll
    for (int w = 0; w < RW; ++w) if (te[w] > ta[w]) { atomicMin(&sm.kt_lo, ta[w]); atomicMax(&sm.kt_hi, te[w]); }
  }
  __syncthreads();
  const int U0 = sm.kt_lo, U1 = sm.kt_hi;
  const uint32_t s00 = smem_u32(sm.slot[0]);
  // Return row w's class and 32-bit key mask for half tile v. Set `next` to the next half tile where these may change.
  auto classify = [&](int w, int v, uint32_t& word, int& next) -> int {
    next = 0x7fffffff;
    if constexpr (!T::GENERAL) {
      word = 0u;
      if (v < ta[w] || v >= te[w]) return CLS_SKIP;
      word = ~0u;
      return CLS_FULL;
    } else {
      const int4 ri = sm.rowtab[rr0 + w];
      word = 0u;
      if (ri.z < 0 || ri.z == ROW_UNIFORM || ri.y <= ri.x) return CLS_SKIP;
      const int tlo = ri.x / BH, thi = (ri.y + BH - 1) / BH;
      if (v < tlo) { next = tlo; return CLS_SKIP; }
      if (v >= thi) return CLS_SKIP;
      if (ri.z == ROW_RAGGED) {
        next = v + 1;
        word = __ldg(p.maskw + ((long long)b * p.N + i0 + rr0 + w) * (2ll * nkt) + v);
        return word == 0u ? CLS_SKIP : (word == ~0u ? CLS_FULL : CLS_MIXED);
      }
      const bool bs = (ri.x & (BH - 1)) != 0, be = (ri.y & (BH - 1)) != 0 && ri.y < S;
      next = (be && v < thi - 1) ? thi - 1 : thi;
      if (bs && v == tlo) next = min(next, tlo + 1);
      word = ~0u;
      if (!((bs && v == tlo) || (be && v == thi - 1))) return CLS_FULL;
      word = interval_word(ri.x, ri.y, v * BH);
      return CLS_MIXED;
    }
  };

  Loader<T> ld;
  ld.init(p, b, h, i0, q_base, U0, tid);
  const bool exp_nofill = p.dbg & 64, exp_nobar = p.dbg & 1024;
  auto slot = [&](int u) { return s00 + (uint32_t)(((u - U0) % ST) * T::SLOT_BYTES); };
  // Commit one group per call, even when nothing is loaded.
  auto issue = [&](int u) { if (u < U1 && !(exp_nofill && u >= U0 + ST)) ld.load(p, slot(u)); cp_commit(); };

  Lanes L;
  {
    const int l7 = lane & 7, mi = lane >> 3;
    const uint32_t swz = kv_swz<T>(l7);
#pragma unroll
    for (int gq = 0; gq < 2; ++gq) L.kLane[gq] = rr0 * T::KV_HALF + l7 * T::ROWB + ((((uint32_t)(T::D == 16 ? (mi & 1) : (4 * gq + mi))) ^ swz) << 4);
#pragma unroll
    for (int pp = 0; pp < 4; ++pp) L.vLane[pp] = rr0 * T::KV_HALF + ((mi & 1) * 8 + l7) * T::ROWB + ((((uint32_t)(2 * pp + (mi >> 1))) ^ swz) << 4);
    L.bA = wq * 4096 + g * 256 + t * 16 + (g & 1) * 64; L.bB = L.bA - (g & 1) * 128;
    L.bA = opaque(L.bA); L.bB = opaque(L.bB); L.kLane[0] = opaque(L.kLane[0]); L.kLane[1] = opaque(L.kLane[1]);
#pragma unroll
    for (int pp = 0; pp < 4; ++pp) L.vLane[pp] = opaque(L.vLane[pp]);
  }
  const float c1 = p.c1;
  const uint32_t ones[2] = {0x3f803f80u, 0x3f803f80u};
  FragT<T> f[RW]; CFrag cb[RW];
#pragma unroll
  for (int w = 0; w < RW; ++w) {
    f[w].seeded = 0u;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      f[w].m[mt][0] = f[w].m[mt][1] = T::SAFE ? -1e30f : 0.f;
      f[w].l4[mt][0] = f[w].l4[mt][1] = f[w].l4[mt][2] = f[w].l4[mt][3] = 0.f;
#pragma unroll
      for (int dn = 0; dn < T::DN; ++dn) f[w].o[mt][dn][0] = f[w].o[mt][dn][1] = f[w].o[mt][dn][2] = f[w].o[mt][dn][3] = 0.f;
#pragma unroll
      for (int jl = 0; jl < 4; ++jl) cb[w][mt][jl][0] = cb[w][mt][jl][1] = cb[w][mt][jl][2] = cb[w][mt][jl][3] = -INFINITY;
    }
    const bool deadw = T::GENERAL && sm.rowtab[rr0 + w].z == ROW_UNIFORM;
    const __nv_bfloat16* qbp = p.q + (long long)b * p.q_sB + (long long)(present[w] ? i0 + rr0 + w : 0) * p.q_sN + (long long)h * p.q_sH;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int qrow = q_base + wq * 32 + mt * 16 + hh * 8 + g;
        const bool okq = present[w] && !deadw && qrow < p.S_q;
        const uint32_t* src = reinterpret_cast<const uint32_t*>(qbp + (long long)(okq ? qrow : 0) * p.q_sS + 2 * t);
#pragma unroll
        for (int kk = 0; kk < T::KK; ++kk) { f[w].qa[mt][kk][hh] = okq ? __ldg(src + 8 * kk) : 0u; f[w].qa[mt][kk][2 + hh] = okq ? __ldg(src + 8 * kk + 4) : 0u; }
      }
  }

  if (U1 > U0) {
  for (int st = 0; st <= T::LEAD; ++st) issue(U0 + st);
  cp_wait<T::LEAD>();
  __syncthreads();
  int clsC[RW]; uint32_t mwC[RW]; unsigned actC = 0; bool allC = true; int nc = 0x7fffffff;
#pragma unroll
  for (int w = 0; w < RW; ++w) { int nx; clsC[w] = classify(w, U0, mwC[w], nx); nc = min(nc, nx); actC |= (unsigned)(clsC[w] != CLS_SKIP) << w; allC &= clsC[w] == CLS_FULL; }
  front<T>(cb, f, L, slot(U0), actC, mwC, t);
#pragma unroll
  for (int w = 0; w < RW; ++w) if (clsC[w] == CLS_MIXED) apply_mask(cb[w], mwC[w], t);
  bool unseeded = !T::SAFE;
  bool pipe = false;

  constexpr bool SEG = T::GENERAL && T::THREADS >= 256;
  auto body = [&](int u, auto kind_tag) {
    constexpr int KIND = decltype(kind_tag)::value;
    constexpr bool LAST = KIND == 2, EVENT = KIND == 1;
    const uint32_t sP = slot(u - 1), sS = slot(u), sN = slot(u + 1);
    if (!pipe && unseeded) {
      unsigned un = 0;
#pragma unroll
      for (int w = 0; w < RW; ++w) { if (clsC[w] != CLS_SKIP) rebase<T>(cb[w], f[w], c1); un |= f[w].seeded != 15u; }
      unseeded = __any_sync(~0u, un != 0);
    }
    if (!T::SAFE) {
      bool rn = false;
#pragma unroll
      for (int w = 0; w < RW; ++w)
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) rn |= (__float_as_uint(f[w].l4[mt][2 * hh]) - RN_LO) > RN_WIDTH;
      if (__any_sync(~0u, rn) && renorm_on) {
#pragma unroll
        for (int w = 0; w < RW; ++w) renormalise<T>(f[w], cb[w], pipe);
      }
    }
    const bool fast = !T::SAFE && !unseeded && allC;
    // `phaseA` may read V from slot u-1, so it must run before the barrier frees that slot.
    if (pipe) phaseA<T, true>(cb, f, L, sP, sS, c1, ones, t);
    else if (fast) phaseA<T, false>(cb, f, L, sP, sS, c1, ones, t);
    else {
#pragma unroll
      for (int w = 0; w < RW; ++w) if (clsC[w] != CLS_SKIP) expoback<T>(cb[w], f[w], L, sS, c1, ones, w);
    }
    // Wait for half tile u+1. Refill slot u-1 only after the barrier frees it.
    if (!LAST) cp_wait<T::LEAD - 1>();
    // If `SEG` is set, warps can arrive here from different instantiations of `body`.
    if (!exp_nobar) { if constexpr (SEG) cta_sync_any(); else __syncthreads(); }
    issue(u + T::LEAD + 1);
    int clsN[RW]; uint32_t mwN[RW]; unsigned actN = actC; bool allN = allC;
    if (LAST) {
#pragma unroll
      for (int w = 0; w < RW; ++w) { clsN[w] = CLS_SKIP; mwN[w] = 0u; }
      actN = 0; allN = false;
    } else if constexpr (!T::GENERAL) {
      actN = 0; allN = true;
#pragma unroll
      for (int w = 0; w < RW; ++w) { int nx; clsN[w] = classify(w, u + 1, mwN[w], nx); actN |= (unsigned)(clsN[w] != CLS_SKIP) << w; allN &= clsN[w] == CLS_FULL; }
    } else {
#pragma unroll
      for (int w = 0; w < RW; ++w) { const bool on = (actC >> w) & 1u; clsN[w] = on ? CLS_FULL : CLS_SKIP; mwN[w] = on ? ~0u : 0u; }
      if (EVENT || (!SEG && u + 1 >= nc)) {
        int ncn = 0x7fffffff; actN = 0; allN = true;
#pragma unroll
        for (int w = 0; w < RW; ++w) { int nx; clsN[w] = classify(w, u + 1, mwN[w], nx); ncn = min(ncn, nx); actN |= (unsigned)(clsN[w] != CLS_SKIP) << w; allN &= clsN[w] == CLS_FULL; }
        nc = ncn;
      }
    }
    const bool fastN = !T::SAFE && !unseeded && allN;
    if (pipe || fast) {
      phaseB<T, !LAST>(cb, f, L, sS, sN, c1, ones, t);
      if (fastN) pipe = true;
      else {
        flush<T, !LAST>(cb, f, L, sS, sN, ones, t); pipe = false;
#pragma unroll
        for (int w = 0; w < RW; ++w) if (clsN[w] == CLS_MIXED) apply_mask(cb[w], mwN[w], t);
      }
    } else {
      if (!LAST) {
        front<T>(cb, f, L, sN, actN, mwN, t);
#pragma unroll
        for (int w = 0; w < RW; ++w) if (clsN[w] == CLS_MIXED) apply_mask(cb[w], mwN[w], t);
      }
      pipe = false;
    }
#pragma unroll
    for (int w = 0; w < RW; ++w) { clsC[w] = clsN[w]; mwC[w] = mwN[w]; }
    actC = actN; allC = allN;
  };
  if constexpr (SEG) {
    int u = U0;
    for (;;) {
      const int ulim = min(nc, U1) - 1;
      for (; u < ulim; ++u) body(u, std::integral_constant<int, 0>{});
      if (u >= U1 - 1) break;
      body(u, std::integral_constant<int, 1>{}); ++u;
    }
  } else {
    for (int u = U0; u < U1 - 1; ++u) body(u, std::integral_constant<int, 0>{});
  }
  body(U1 - 1, std::integral_constant<int, 2>{});
  }

  bool ok = true;
#pragma unroll
  for (int w = 0; w < RW; ++w) {
    const int i = i0 + rr0 + w;
    if (T::GENERAL && sm.rowtab[rr0 + w].z == ROW_UNIFORM) { uniform_rows_out<T>(p, b, i, h, qt, wq, w, lane); continue; }
    __nv_bfloat16* ob = p.out + (long long)b * p.o_sB + (long long)(present[w] ? i : 0) * p.o_sN + (long long)h * p.o_sH;
    bool okw = true;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const float l = f[w].l4[mt][2 * hh];
        const float inv = l > 0.f ? 1.f / l : 0.f;
        const int qrow = q_base + wq * 32 + mt * 16 + hh * 8 + g;
        float chk = l;
        uint32_t ow[T::DN];
#pragma unroll
        for (int dn = 0; dn < T::DN; ++dn) {
          chk += (f[w].o[mt][dn][2 * hh] + f[w].o[mt][dn][2 * hh + 1]) * 0.f;
          ow[dn] = pack_bf16(f[w].o[mt][dn][2 * hh] * inv, f[w].o[mt][dn][2 * hh + 1] * inv);
        }
        okw &= (chk > 0.f) && (chk < INFINITY);  // Check for a positive, finite row sum and finite outputs.
        if (present[w] && qrow < p.S_q) {
          uint32_t* dst = reinterpret_cast<uint32_t*>(ob + (long long)qrow * p.o_sS + 2 * t);
#pragma unroll
          for (int dn = 0; dn < T::DN; ++dn) dst[4 * dn] = ow[dn];
          if (T::LSE) {
            if (p.lse != nullptr && t == 0) p.lse[(((long long)b * p.N + i) * p.H + h) * (long long)p.S_q + qrow] = l > 0.f ? f[w].m[mt][hh] + log2f(l) : -INFINITY;
          }
        }
      }
    ok &= okw || !present[w];
  }
  return ok;
}

// Return whether all rows in the group are `ROW_INTERVAL` rows with the same 64-aligned key range.
template <class T>
TS_DEVI bool rows_plain(const Args& p, int yg, int bz) {
  if (p.rows == nullptr) return true;
  const int b = bz / p.H, i0 = yg * T::R;
  bool ok = true; int x0 = -1, y0 = -1;
#pragma unroll
  for (int r = 0; r < T::R; ++r) {
    const int i = i0 + r;
    if (i < p.N) {
      const int4 ri = p.rows[(long long)b * p.N + i];
      const bool span_ok = ri.z == ROW_INTERVAL && (ri.x & (BN - 1)) == 0 && ((ri.y & (BN - 1)) == 0 || ri.y >= p.S_kv) && ri.y > ri.x;
      if (x0 < 0) { x0 = ri.x; y0 = ri.y; }
      ok = ok && span_ok && ri.x == x0 && ri.y == y0;
    }
  }
  return ok;
}

template <class T>
__global__ void __launch_bounds__(T::THREADS, T::MINB) fwd_kernel(const Args p) {
  extern __shared__ uint8_t smem_raw[];
  SmemT<T>& sm = *reinterpret_cast<SmemT<T>*>((reinterpret_cast<uintptr_t>(smem_raw) + 127) & ~uintptr_t(127));
  const int QT = gridDim.x, YG = gridDim.y;
  const int lin = blockIdx.x + QT * blockIdx.y, bz = blockIdx.z;
  const int blk = lin / (p.qb * YG), r2 = lin - blk * (p.qb * YG);
  const int qbn = min(p.qb, QT - blk * p.qb);
  const int yg = r2 / qbn, qt = blk * p.qb + (r2 - yg * qbn);
  bool ok;
  if constexpr (T::GENERAL) {
    using PT = Traits<T::D, T::WR, T::RW, T::QG, T::STAGES, T::SAFE, false, T::LSE, T::MINB>;
    static_assert(sizeof(SmemT<PT>) == sizeof(SmemT<T>), "smem layout");
    if (rows_plain<T>(p, yg, bz) && !(p.dbg & 8)) ok = cta_tile<PT>(p, *reinterpret_cast<SmemT<PT>*>(&sm), qt, yg, bz);
    else ok = cta_tile<T>(p, sm, qt, yg, bz);
  } else {
    ok = cta_tile<T>(p, sm, qt, yg, bz);
  }
  ok = ok && !(p.dbg & 256);
  if (!__all_sync(~0u, ok)) {  // Some row is non-finite or has a zero sum, so queue the tile for `fix_kernel`.
    if ((threadIdx.x & 31) == 0 && atomicExch(&sm.flagged, 1) == 0) {
      const int idx = atomicAdd(p.fix + FIX_COUNT, 1);
      p.fix[FIX_LIST + 3 * idx] = qt; p.fix[FIX_LIST + 3 * idx + 1] = yg; p.fix[FIX_LIST + 3 * idx + 2] = bz;
    }
  }
}

// Recompute the tiles flagged by `fwd_kernel` with an exact running max.
template <class T>
__global__ void __launch_bounds__(T::THREADS, 1) fix_kernel(const Args p) {
  extern __shared__ uint8_t smem_raw[];
  SmemT<T>& sm = *reinterpret_cast<SmemT<T>*>((reinterpret_cast<uintptr_t>(smem_raw) + 127) & ~uintptr_t(127));
  const int n = p.fix[FIX_COUNT];
  for (int w = blockIdx.x; w < n; w += gridDim.x) {
    const int x = p.fix[FIX_LIST + 3 * w], y = p.fix[FIX_LIST + 3 * w + 1], z = p.fix[FIX_LIST + 3 * w + 2];
    cta_tile<T>(p, sm, x, y, z);
    if (threadIdx.x == 0) atomicAdd(p.fix + FIX_TILES, 1);
  }
}

// Set keyany[b][k] to the OR of mask[b, i, k] over rows i.
//
// The unused template parameter lets several translation units include this header.
template <int kUnused = 0>
__global__ void mask_or_kernel(const uint8_t* __restrict__ mask, long long sB, long long sN, uint8_t* __restrict__ keyany, int N, int S, int S64) {
  __shared__ uint8_t acc[8][128];
  const int b = blockIdx.y, k = blockIdx.x * 128 + (threadIdx.x & 127), part = threadIdx.x >> 7;  // Requires 1024 threads per block.
  uint8_t any = 0;
  if (k < S) for (int i = part; i < N; i += 8) any |= mask[(long long)b * sB + (long long)i * sN + k];
  acc[part][threadIdx.x & 127] = any != 0;
  __syncthreads();
  if (part == 0 && k < S64) {
    uint8_t a = 0;
    for (int pp = 0; pp < 8; ++pp) a |= acc[pp][threadIdx.x & 127];
    keyany[(long long)b * S64 + k] = a;
  }
}
// Classify each pair row's key mask and store it as 32-key bitmasks.
template <int kUnused = 0>
__global__ void mask_rows_kernel(const uint8_t* __restrict__ mask, long long sB, long long sN, const uint8_t* __restrict__ keyany,
                                 int4* __restrict__ rows, uint32_t* __restrict__ maskw, int* __restrict__ census, int* __restrict__ rgflag,
                                 int B, int N, int S, int S64, int nkt, int R) {
  const int lane = threadIdx.x & 31;
  const long long row = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (row >= (long long)B * N) return;
  const int b = (int)(row / N), i = (int)(row - (long long)b * N);
  const uint8_t* m = mask + (long long)b * sB + (long long)i * sN;
  const uint8_t* ka = keyany + (long long)b * S64;
  int first = 0x7fffffff, last = -1, cnt = 0, afirst = 0x7fffffff, alast = -1; bool diff = false;
  for (int w = 0; w < 2 * nkt; ++w) {
    const int k = 32 * w + lane;
    const bool keep = k < S && m[k] != 0, anyk = k < S && ka[k] != 0;
    const uint32_t word = __ballot_sync(~0u, keep), aword = __ballot_sync(~0u, anyk);
    if (lane == 0) maskw[row * (2ll * nkt) + w] = word;
    if (word) { first = min(first, 32 * w + __ffs(word) - 1); last = max(last, 32 * w + 31 - __clz(word)); cnt += __popc(word); }
    if (aword) { afirst = min(afirst, 32 * w + __ffs(aword) - 1); alast = max(alast, 32 * w + 31 - __clz(aword)); }
    diff |= (word != aword);
  }
  if (lane == 0) {
    int4 r;
    if (cnt == 0) { r = make_int4(0, S, ROW_UNIFORM, 0); atomicAdd(census + 2, 1); }
    else if (!diff) { r = make_int4((afirst / BN) * BN, (alast / BN + 1) * BN, ROW_INTERVAL, 0); }
    else if (cnt == last - first + 1) { r = make_int4(first, (last + 1 == S) ? (last / BN + 1) * BN : last + 1, ROW_INTERVAL, 0); }
    else { r = make_int4((first / BN) * BN, (last / BN + 1) * BN, ROW_RAGGED, 0); atomicAdd(census + 1, 1); rgflag[(long long)b * ((N + R - 1) / R) + i / R] = 1; }
    rows[row] = r;
  }
}
template <int kUnused = 0>
__global__ void count_flags_kernel(const int* __restrict__ rgflag, int n, int* __restrict__ census) {
  int c = 0;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) c += rgflag[i] != 0;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) c += __shfl_xor_sync(~0u, c, o);
  if ((threadIdx.x & 31) == 0 && c) atomicAdd(census + 3, c);
}

TS_DEVI float to_f32(float x) { return x; }
TS_DEVI float to_f32(__nv_bfloat16 x) { return __bfloat162float(x); }
TS_DEVI float to_f32(__half x) { return __half2float(x); }

// Write `bias / scale` as fp32 [B,H,S128,S64] in mma C-fragment order.
//
// Padding keys are -inf, as are keys with `keyany` 0 in unpadded query rows.
template <typename U>
__global__ void stage_bias_kernel(const U* __restrict__ bias, long long sB, long long sH, long long sQ, long long sK,
                                  const uint8_t* __restrict__ keyany, float* __restrict__ out, int B, int H, int S, int S128, int S64, float inv_scale) {
  const long long n = (long long)B * H * S128 * S64;
  for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += (long long)gridDim.x * blockDim.x) {
    const int cc = (int)(idx % S64); long long rest = idx / S64;
    const int rr = (int)(rest % S128); rest /= S128; const int hh = (int)(rest % H); const int bb = (int)(rest / H);
    const int qt = rr >> 7, r = rr & 127, kb32 = cc >> 5, c = cc & 31;
    const int m8 = r >> 4, gi = (r >> 1) & 7, pk = ((r & 1) << 3) + (c >> 2), e = c & 3;
    const int kp = pk ^ ((gi & 1) << 2);
    const int q = (qt << 7) + 16 * m8 + gi + 8 * (e >> 1), k = (kb32 << 5) + 2 * kp + (e & 1);
    float v = 0.f;
    const bool keyok = k < S && (!keyany || keyany[(long long)bb * S64 + k] != 0);
    if (q < S) v = keyok ? to_f32(bias[bb * sB + hh * sH + (long long)q * sQ + (long long)k * sK]) * inv_scale : -INFINITY;
    else if (k >= S) v = -INFINITY;
    out[idx] = v;
  }
}

}  // namespace triattn_sm80
