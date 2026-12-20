// SPDX-License-Identifier: Apache-2.0
// build: archs=sm_90a
// build: flags=-Xptxas --warn-on-spills
// build: variant=tmn90w_z384_h384 defines=TMN_CZ=384,TMN_CH=384
// build: variant=tmn90w_z256_h256 defines=TMN_CZ=256,TMN_CH=256
// build: variant=tmn90w_z128_h384 defines=TMN_CZ=128,TMN_CH=384
// build: variant=tmn90w_z384_h128 defines=TMN_CZ=384,TMN_CH=128
// build: variant=tmn90w_z256_h384 defines=TMN_CZ=256,TMN_CH=384
// build: variant=tmn90w_z384_h256 defines=TMN_CZ=384,TMN_CH=256
// build: variant=tmn90w_z64_h384 defines=TMN_CZ=64,TMN_CH=384
// build: variant=tmn90w_z384_h64 defines=TMN_CZ=384,TMN_CH=64
// Triangle multiplication prologue (K1) and wide epilogue (K3) kernels for sm_90a, one cubin per
// (C_Z, C_H) pair.
//
// Wide K3 kernel names end with the LayerNorm summation mode:
// tmn_k3w_z<C_Z>_h<C_H>_<b|f>_t<BI>x<BJ>_s<NSLOT>a<NACC>_l<LNM> (LNM 1 own order | 2, 3
// reference-library trees).
#include "tmn_k3_wide.cuh"

#define TMN_K1(CZ, CH, ZF, ZC, BI, BJ, NS, SK, M, L)                                                                                 \
  extern "C" __global__ void __launch_bounds__(tmn::NTHREADS, 1)                                                                 \
  tmn_k1_z##CZ##_h##CH##_##ZC##_t##BI##x##BJ##_s##NS##k##SK##_m##M##_l##L##_v0(const __grid_constant__ tmn::K1Params p) {       \
    tmn::sm90::k1_body<tmn::K1Cfg<CZ, CH, ZF, BI, BJ, NS, SK>, (M) != 0, L>(p);                                                  \
  }
#define TMN_K3W(CZ, CH, ZF, ZC, BI, BJ, NS, NA, L)                                                                                   \
  extern "C" __global__ void __launch_bounds__(tmn::NTHREADS, 1)                                                                 \
  tmn_k3w_z##CZ##_h##CH##_##ZC##_t##BI##x##BJ##_s##NS##a##NA##_l##L(const __grid_constant__ tmn::K3Params p) {                   \
    tmn::sm90::k3w_body<tmn::K3WCfg<CZ, CH, ZF, BI, BJ, NS, NA>, L>(p);                                                            \
  }
#define TMN_K1_PAIR(CZ, CH, BI, BJ, NS, SK)  TMN_K1(CZ, CH, false, b, BI, BJ, NS, SK, 0, 1) TMN_K1(CZ, CH, false, b, BI, BJ, NS, SK, 1, 1)
#define TMN_K1_PAIR_L2(CZ, CH, BI, BJ, NS, SK)  TMN_K1(CZ, CH, false, b, BI, BJ, NS, SK, 0, 2) TMN_K1(CZ, CH, false, b, BI, BJ, NS, SK, 1, 2)
#define TMN_K3W_BF16(CZ, CH, BI, BJ, NS, NA)  TMN_K3W(CZ, CH, false, b, BI, BJ, NS, NA, 1)
#define TMN_K3W_EXACT(CZ, CH, BI, BJ, NS, NA)  TMN_K3W(CZ, CH, false, b, BI, BJ, NS, NA, 2) TMN_K3W(CZ, CH, false, b, BI, BJ, NS, NA, 3)
#define TMN_K3W_F32(CZ, CH, BI, BJ, NS, NA)  TMN_K3W(CZ, CH, true, f, BI, BJ, NS, NA, 1)

#if TMN_CZ == 384 && TMN_CH == 384
TMN_K1_PAIR(384, 384, 2, 64, 6, 2)
TMN_K1_PAIR_L2(384, 384, 2, 64, 6, 2)           // reference-order LN_in
TMN_K1(384, 384, false, b, 1, 128, 6, 2, 1, 1)
TMN_K1(384, 384, false, b, 2, 64, 4, 3, 1, 1)
TMN_K3W_BF16(384, 384, 1, 64, 4, 1)
#elif TMN_CZ == 256 && TMN_CH == 256
TMN_K3W_BF16(256, 256, 2, 64, 4, 1)
TMN_K3W_BF16(256, 256, 2, 64, 4, 2)
TMN_K3W_BF16(256, 256, 1, 128, 4, 1)
TMN_K3W_EXACT(256, 256, 2, 64, 4, 1)
TMN_K3W_F32(256, 256, 1, 64, 4, 1)  // Variant that keeps z in fp32.
#elif TMN_CZ == 128 && TMN_CH == 384
TMN_K1_PAIR(128, 384, 2, 64, 8, 2)
TMN_K1_PAIR_L2(128, 384, 2, 64, 8, 2)
TMN_K3W_BF16(128, 384, 2, 64, 4, 1)
TMN_K3W_BF16(128, 384, 2, 64, 4, 2)
#elif TMN_CZ == 384 && TMN_CH == 128
TMN_K1_PAIR(384, 128, 2, 64, 6, 2)
TMN_K1_PAIR_L2(384, 128, 2, 64, 6, 2)
TMN_K3W_BF16(384, 128, 2, 64, 4, 1)
TMN_K3W_BF16(384, 128, 2, 64, 4, 2)
#elif TMN_CZ == 256 && TMN_CH == 384
TMN_K1_PAIR(256, 384, 2, 64, 8, 2)
TMN_K1_PAIR_L2(256, 384, 2, 64, 8, 2)
TMN_K3W_BF16(256, 384, 1, 64, 4, 1)
#elif TMN_CZ == 384 && TMN_CH == 256
TMN_K1_PAIR(384, 256, 2, 64, 6, 2)
TMN_K1_PAIR_L2(384, 256, 2, 64, 6, 2)
TMN_K3W_BF16(384, 256, 1, 64, 4, 1)
#elif TMN_CZ == 64 && TMN_CH == 384
TMN_K1_PAIR(64, 384, 2, 64, 8, 1)
TMN_K1_PAIR_L2(64, 384, 2, 64, 8, 1)
TMN_K3W_BF16(64, 384, 2, 64, 4, 1)
TMN_K3W_BF16(64, 384, 2, 64, 4, 2)
#elif TMN_CZ == 384 && TMN_CH == 64
TMN_K1_PAIR(384, 64, 2, 64, 6, 2)
TMN_K1_PAIR_L2(384, 64, 2, 64, 6, 2)
TMN_K3W_BF16(384, 64, 2, 64, 4, 1)
TMN_K3W_BF16(384, 64, 2, 64, 4, 2)
#else
#error "no instantiation list for this (TMN_CZ, TMN_CH)"
#endif

// Report parameter struct sizes and offsets.
extern "C" __global__ void tmn_info(int* out) {
  if (threadIdx.x != 0) return;
  out[0] = (int)sizeof(tmn::K1Params); out[1] = (int)offsetof(tmn::K1Params, tm_w); out[2] = (int)offsetof(tmn::K1Params, mask); out[3] = (int)offsetof(tmn::K1Params, N); out[4] = (int)offsetof(tmn::K1Params, eps);
  out[5] = (int)sizeof(tmn::K3Params); out[6] = (int)offsetof(tmn::K3Params, zres); out[7] = (int)offsetof(tmn::K3Params, gamma_in); out[8] = (int)offsetof(tmn::K3Params, N); out[9] = (int)offsetof(tmn::K3Params, eps);
}
