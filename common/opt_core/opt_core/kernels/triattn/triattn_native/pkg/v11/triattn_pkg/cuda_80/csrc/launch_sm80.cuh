// Host-side launcher for the sm_80 triangle-attention forward pass and its fix-up pass.
//
// Callers must prepare the bias and any mask tables before calling `launch`.
#pragma once
#include "triattn_sm80.cuh"
#include <algorithm>

namespace triattn_sm80 {

// Default large-S tile geometry per head dim, overridable with -DTS_* for tuning.
#ifndef TS_WR32
#define TS_WR32 2
#endif
#ifndef TS_RW32
#define TS_RW32 2
#endif
#ifndef TS_QG32
#define TS_QG32 4
#endif
#ifndef TS_ST32
#define TS_ST32 3
#endif
#ifndef TS_MINB32
#define TS_MINB32 1
#endif
#ifndef TS_WR16
#define TS_WR16 2
#endif
#ifndef TS_RW16
#define TS_RW16 1
#endif
#ifndef TS_QG16
#define TS_QG16 4
#endif
#ifndef TS_ST16
#define TS_ST16 4
#endif
#ifndef TS_MINB16
#define TS_MINB16 2
#endif
#ifndef TS_WR64
#define TS_WR64 1
#endif
#ifndef TS_RW64
#define TS_RW64 1
#endif
#ifndef TS_QG64
#define TS_QG64 4
#endif
#ifndef TS_ST64
#define TS_ST64 3
#endif
#ifndef TS_MINB64
#define TS_MINB64 2
#endif

template <int D> struct Geo;
template <> struct Geo<32> { static constexpr int WR = TS_WR32, RW = TS_RW32, QG = TS_QG32, ST = TS_ST32, MINB = TS_MINB32; };
template <> struct Geo<16> { static constexpr int WR = TS_WR16, RW = TS_RW16, QG = TS_QG16, ST = TS_ST16, MINB = TS_MINB16; };
template <> struct Geo<64> { static constexpr int WR = TS_WR64, RW = TS_RW64, QG = TS_QG64, ST = TS_ST64, MINB = TS_MINB64; };

// Sequence-length limits for the small-S geometry (64 queries per tile).
#ifndef TS_SMAX32
#define TS_SMAX32 832
#endif
#ifndef TS_SMAXROWS32
#define TS_SMAXROWS32 1280
#endif
#ifndef TS_SMAX16
#define TS_SMAX16 1664
#endif
#ifndef TS_SMAXROWS16
#define TS_SMAXROWS16 (1 << 30)
#endif
#ifndef TS_SMAX64
#define TS_SMAX64 1408
#endif
#ifndef TS_SMAXROWS64
#define TS_SMAXROWS64 (1 << 30)
#endif
template <int D> struct GeoS;
template <> struct GeoS<32> { static constexpr int WR = 2, RW = 2, QG = 2, ST = 3, MINB = 2, SMAX = TS_SMAX32, SMAX_ROWS = TS_SMAXROWS32; };
template <> struct GeoS<16> { static constexpr int WR = 2, RW = 2, QG = 2, ST = 4, MINB = 2, SMAX = TS_SMAX16, SMAX_ROWS = TS_SMAXROWS16; };
#ifndef TS_S_WR64
#define TS_S_WR64 2
#endif
#ifndef TS_S_QG64
#define TS_S_QG64 2
#endif
#ifndef TS_S_ST64
#define TS_S_ST64 3
#endif
#ifndef TS_S_MINB64
#define TS_S_MINB64 2
#endif
template <> struct GeoS<64> { static constexpr int WR = TS_S_WR64, RW = 1, QG = TS_S_QG64, ST = TS_S_ST64, MINB = TS_S_MINB64, SMAX = TS_SMAX64, SMAX_ROWS = TS_SMAXROWS64; };

// Traits for the main pass (`Hot`, `HotS`) and the fix-up pass (`Safe`, `SafeOf`).
template <int D, bool GENERAL, bool LSE> using Hot   = Traits<D, Geo<D>::WR, Geo<D>::RW, Geo<D>::QG, Geo<D>::ST, false, GENERAL, LSE, Geo<D>::MINB>;
template <int D, bool GENERAL, bool LSE> using HotS  = Traits<D, GeoS<D>::WR, GeoS<D>::RW, GeoS<D>::QG, GeoS<D>::ST, false, GENERAL, LSE, GeoS<D>::MINB>;
template <int D, bool LSE>               using Safe  = Traits<D, Geo<D>::WR, Geo<D>::RW, Geo<D>::QG, Geo<D>::ST, true, true, LSE, 1>;
template <class T> using SafeOf = Traits<T::D, T::WR, T::RW, T::QG, T::STAGES, true, true, T::LSE, 1>;

template <class T> inline int q_tiles(const Args& a) { return (a.S_q + T::BM - 1) / T::BM; }
template <class T> inline int row_groups(const Args& a) { return (a.N + T::R - 1) / T::R; }
template <class T> inline long long n_cta_tiles(const Args& a) { return (long long)q_tiles<T>(a) * row_groups<T>(a) * a.B * a.H; }
// Return the number of int32 entries needed in `a.fix`.
template <class T> inline long long fix_elems(const Args& a) { return FIX_LIST + 3 * n_cta_tiles<T>(a); }
template <class T> constexpr int smem_bytes() { return T::SMEM_BYTES; }

// Schedule query tiles in groups whose bias rows fit in about 16 MB of L2.
#ifndef TS_QB_MB
#define TS_QB_MB 16
#endif
template <class T> inline int qtile_block(const Args& a) {
  const long long per_qtile = (long long)T::BM * a.S64 * 4;
  return (int)std::max<long long>(1, std::min<long long>(q_tiles<T>(a), ((long long)TS_QB_MB << 20) / per_qtile));
}

namespace detail {
// Opt in to over 48 KB of dynamic shared memory, once per kernel and device.
template <class T, bool kFix> inline cudaError_t opt_in_smem() {
  static bool done[64] = {};
  int dev = 0; cudaError_t e = cudaGetDevice(&dev); if (e != cudaSuccess) return e;
  if (dev >= 0 && dev < 64 && done[dev]) return cudaSuccess;
  const void* fn;
  if constexpr (kFix) fn = reinterpret_cast<const void*>(&fix_kernel<T>); else fn = reinterpret_cast<const void*>(&fwd_kernel<T>);
  e = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, T::SMEM_BYTES);
  if (e == cudaSuccess && dev >= 0 && dev < 64) done[dev] = true;
  return e;
}
inline int num_sms() {
  static int n[64] = {};
  int dev = 0; if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return 108;
  if (n[dev] == 0 && cudaDeviceGetAttribute(&n[dev], cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) n[dev] = 108;
  return n[dev];
}
}  // namespace detail

// Run the main pass, then the fix-up pass over the tiles it flagged.
//
// The fix-up pass is always launched so that the call stays CUDA graph-capturable.
template <class T>
inline cudaError_t launch(const Args& a_in, cudaStream_t st, const char** stage = nullptr) {
  static_assert(!T::SAFE, "launch<> takes the hot instantiation; its SAFE partner is derived");
  using S = SafeOf<T>;
  Args a = a_in;
  a.n_ktiles = (a.S_kv + BN - 1) / BN;
  a.S64 = (a.S_kv + 63) / 64 * 64; a.S128 = (a.S_q + 127) / 128 * 128;
  if (a.qb <= 0) a.qb = qtile_block<T>(a);
  cudaError_t e;
  auto fail = [&](const char* w, cudaError_t err) { if (stage) *stage = w; return err; };
  if ((e = detail::opt_in_smem<T, false>()) != cudaSuccess) return fail("cudaFuncSetAttribute(hot)", e);
  if ((e = detail::opt_in_smem<S, true>()) != cudaSuccess) return fail("cudaFuncSetAttribute(safe)", e);
  // Reset the count of flagged tiles, but not the running total in fix[FIX_TILES].
  if ((e = cudaMemsetAsync(a.fix + FIX_COUNT, 0, sizeof(int), st)) != cudaSuccess) return fail("memset(fix count)", e);
  const dim3 grid(q_tiles<T>(a), row_groups<T>(a), a.B * a.H), block(T::THREADS);
  fwd_kernel<T><<<grid, block, T::SMEM_BYTES, st>>>(a);
  if ((e = cudaGetLastError()) != cudaSuccess) return fail("hot pass launch", e);
  const long long nct = n_cta_tiles<T>(a);
  const int npers = (int)std::min<long long>(nct, detail::num_sms());
  fix_kernel<S><<<npers, dim3(S::THREADS), S::SMEM_BYTES, st>>>(a);
  if ((e = cudaGetLastError()) != cudaSuccess) return fail("safe pass launch", e);
  return cudaSuccess;
}

}  // namespace triattn_sm80
