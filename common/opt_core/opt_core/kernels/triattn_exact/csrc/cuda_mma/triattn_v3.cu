// Triangle attention forward for sm_80 and sm_90.
//
// Each CTA handles 16 * NWR query rows of one (b, h) for G consecutive pair rows and reuses each
// bias tile for all G. `Rows` does the arithmetic, and the rest of the file moves data.
//
// The arithmetic is fixed (bit-identical output contract); only the schedule differs between
// builds/variants.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <type_traits>

namespace {

struct PV3 {
    const __nv_bfloat16* q; const __nv_bfloat16* k; const __nv_bfloat16* v;
    const void* bias; const uint8_t* mask; __nv_bfloat16* out;
    int B, N, H, S, n_groups, bias_fast;
    int q0, q_rows;  // Query rows [q0, q0 + q_rows) handled by this launch.
    const uint8_t* vbad;  // Optional vscan_kernel output, 1 = all-masked tile with NaN/Inf in V.
    long long sqB, sqN, sqH, sqS, skB, skN, skH, skS, svB, svN, svH, svS, sbB, sbH, sbQ, sbK, smB, smN;
    float scale;
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async_16(void* dst, const void* src, int src_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_u32(dst)), "l"(src), "r"(src_bytes) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N_> __device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N_) : "memory"); }
// Byte offset in a shared-memory tile with 64-byte rows, XOR-swizzled in 16-byte chunks.
__device__ __forceinline__ int swz_off(int row, int chunk) { return row * 64 + ((chunk ^ ((row >> 1) & 3)) << 4); }

// Keys staged in shared memory at a time, a power of two and at least 32.
constexpr int KT = 64;
// Which tile is staged at each step from 0 to ntiles - 1. Tile i starts at key i * KT.
__device__ __forceinline__ int tile_at(int step, int ntiles) { return step; }

constexpr int MW = KT / 32;  // Mask words per tile.
constexpr int BSTR = KT + 8;  // Elements per row of a staged bias tile.

// One staged tile, as a warp sees it for one pair row. The pointers are into shared memory, which
// holds zeros for keys and query rows that don't exist.
struct Tile {
    const uint8_t* k;  // Values 8c to 8c + 7 of the tile's key j are at byte swz_off(j, c).
    const uint8_t* v;  // Laid out like k.
    const uint8_t* bias;  // The warp's query row r and key j are at element r * BSTR + j.
    uint32_t mask[MW];  // Only with HAS_MASK. Bit j % 32 of word j / 32: key j exists and is unmasked.
    int nkeys;  // S minus the tile's first key, which may exceed KT.
    bool allvalid;  // All KT keys exist and are unmasked, which is the common case.
};

constexpr float LOG2E = 1.4426950408889634f;
constexpr float MASKED = -1e9f * LOG2E;  // Base-2 score of a key that is masked or past the end.
constexpr float LOWEST = -0x1.fffffep127f;  // The lowest finite float.

// These four flush subnormal inputs and results to zero.
__device__ __forceinline__ float fma_ftz(float a, float b, float c) {
    float r;
    asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
    return r;
}
__device__ __forceinline__ float mul_ftz(float a, float b) {
    float r;
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
__device__ __forceinline__ float exp2_approx(float a) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
    return r;
}
__device__ __forceinline__ float reciprocal_approx(float a) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
    return r;
}

__device__ __forceinline__ float2 mul_pair(float2 a, float b) { return make_float2(mul_ftz(a.x, b), mul_ftz(a.y, b)); }
// Rounds two floats to bf16 and packs them into one word, with x in the low half.
__device__ __forceinline__ uint32_t round_pair(float2 a) {
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(a.y), "f"(a.x));
    return r;
}
// Elements i and i + 1 of a staged bias tile, for even i.
template <bool BF16> __device__ __forceinline__ float2 bias_pair(const uint8_t* bias, int i) {
    if constexpr (BF16) {
        const uint32_t w = *reinterpret_cast<const uint32_t*>(bias + 2 * i);
        return make_float2(__uint_as_float(w << 16), __uint_as_float(w & 0xffff0000u));
    } else {
        return *reinterpret_cast<const float2*>(bias + 4 * i);
    }
}
// Loads four 8x8 bf16 blocks. Lane i points to row i % 8 of block i / 8.
__device__ __forceinline__ void load_blocks(uint32_t (&r)[4], const uint8_t* row) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(row)) : "memory");
}
__device__ __forceinline__ void load_blocks_transposed(uint32_t (&r)[4], const uint8_t* row) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(row)) : "memory");
}
// c (16x8) += a (16x16) * b (16x8). A lane's c[r] is row lane / 4 + 8r, at column 2 * (lane % 4) and the next.
__device__ __forceinline__ void mma(float2 (&c)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(c[0].x), "+f"(c[0].y), "+f"(c[1].x), "+f"(c[1].y)
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// A warp's 16 query rows of one pair row. Each lane holds its own part, and all 32 lanes call each
// function together. Only rows below `nrows` exist, and `nrows` may be negative or exceed 16.
struct Rows {
    // Online softmax in base 2. A lane works on two rows, and four neighboring lanes share each row.
    uint32_t query[2][4];  // Q, as two 16x16 blocks.
    float top[2] = {LOWEST, LOWEST};  // Highest score so far. A finite start gives scores of -Inf a weight of 0.
    float sum[2] = {};  // Sum of this lane's weights.
    float2 acc[4][2] = {};  // Weighted sum of V, as four 16x8 blocks.

    // Called first. Row r of Q is the 32 values at q + r * p.sqS, which is 16-byte aligned.
    __device__ __forceinline__ void begin(const PV3& p, const __nv_bfloat16* q, int nrows, int lane) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = lane / 4 + 8 * (i % 2), col = 2 * (lane % 4) + 8 * (i / 2);
            query[i / 4][i % 4] = row < nrows ? *reinterpret_cast<const uint32_t*>(q + row * p.sqS + col) : 0u;
        }
    }

    // Called for each tile that is not skipped. The bias is bf16 with BIAS_BF16, else float.
    template <bool HAS_MASK, bool BIAS_BF16>
    __device__ __forceinline__ void take_tile(const PV3& p, const Tile& t, int lane) {
        const int row = lane / 4, col = 2 * (lane % 4);
        const int offset = swz_off(lane % 8, lane / 8);  // Within any 8 keys of K or V, at 64 bytes a key.

        // Scores, 8 keys at a time: (q . k * scale + bias) * log2(e).
        float2 s[KT / 8][2] = {};
#pragma unroll
        for (int j = 0; j < KT / 8; ++j) {
            uint32_t k[4];
            load_blocks(k, t.k + 8 * j * 64 + offset);
            mma(s[j], query[0], k[0], k[1]);
            mma(s[j], query[1], k[2], k[3]);
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const float2 bias = bias_pair<BIAS_BF16>(t.bias, (row + 8 * r) * BSTR + 8 * j + col);
                s[j][r].x = mul_ftz(fma_ftz(s[j][r].x, p.scale, bias.x), LOG2E);
                s[j][r].y = mul_ftz(fma_ftz(s[j][r].y, p.scale, bias.y), LOG2E);
            }
        }
        if (!t.allvalid) {
#pragma unroll
            for (int j = 0; j < KT / 8; ++j) {
                const uint32_t bits = t.mask[j / 4] >> col >> (8 * (j % 4));
                if (HAS_MASK ? !(bits & 1u) : 8 * j >= t.nkeys - col) s[j][0].x = s[j][1].x = MASKED;
                if (HAS_MASK ? !(bits & 2u) : 8 * j + 1 >= t.nkeys - col) s[j][0].y = s[j][1].y = MASKED;
            }
        }

        // Turn the scores into weights 2^(score - top), and shrink the earlier sums to match the new top.
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float new_top = top[r];
#pragma unroll
            for (int j = 0; j < KT / 8; ++j) new_top = fmaxf(new_top, fmaxf(s[j][r].x, s[j][r].y));
            new_top = fmaxf(new_top, __shfl_xor_sync(0xffffffffu, new_top, 1));
            new_top = fmaxf(new_top, __shfl_xor_sync(0xffffffffu, new_top, 2));
            const float shrink = exp2_approx(top[r] - new_top);
            top[r] = new_top;

            float tile_sum = 0.f;
#pragma unroll
            for (int j = 0; j < KT / 8; ++j) {
                s[j][r] = make_float2(exp2_approx(s[j][r].x - new_top), exp2_approx(s[j][r].y - new_top));
                tile_sum = (j == 0 ? s[j][r].x : tile_sum + s[j][r].x) + s[j][r].y;
            }
            sum[r] = fma_ftz(sum[r], shrink, tile_sum);
#pragma unroll
            for (int d = 0; d < 4; ++d) acc[d][r] = mul_pair(acc[d][r], shrink);
        }

        // Add weights * V, 16 keys at a time, with the weights rounded to bf16.
        uint32_t weights[KT / 16][4];
#pragma unroll
        for (int i = 0; i < KT / 4; ++i) weights[i / 4][i % 4] = round_pair(s[i / 2][i % 2]);
#pragma unroll
        for (int j = 0; j < KT / 16; ++j) {
            uint32_t v0[4], v1[4];
            load_blocks_transposed(v0, t.v + 16 * j * 64 + offset);
            load_blocks_transposed(v1, t.v + (16 * j + 8) * 64 + offset);
#pragma unroll
            for (int d = 0; d < 4; ++d) mma(acc[d], weights[j], v0[d], v1[d]);
        }
    }

    // Once this is true on all 32 lanes, every later tile that has no unmasked key and only finite V
    // goes to skip_tile instead of take_tile.
    __device__ __forceinline__ bool can_skip(const PV3& p) const {
        // Floats near MASKED are 128 apart, so under any higher top a masked key's weight is flushed to 0.
        return top[0] > MASKED && top[1] > MASKED;
    }

    // Must lead to the same output as take_tile would have.
    __device__ __forceinline__ void skip_tile(const PV3& p) {
        // With a shrink of 1 and weights of 0, take_tile would only turn subnormals and -0 in acc into +0.
#pragma unroll
        for (int d = 0; d < 4; ++d) {
#pragma unroll
            for (int r = 0; r < 2; ++r) acc[d][r] = make_float2(fma_ftz(acc[d][r].x, 1.f, 0.f), fma_ftz(acc[d][r].y, 1.f, 0.f));
        }
    }

    // Called last. Writes row r of the output at out + r * 32.
    __device__ __forceinline__ void finish(const PV3& p, __nv_bfloat16* out, int nrows, int lane) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float total = sum[r];
            total += __shfl_xor_sync(0xffffffffu, total, 1);
            total += __shfl_xor_sync(0xffffffffu, total, 2);
            const float factor = total == 0.f ? 0.f : reciprocal_approx(total);
            const int row = lane / 4 + 8 * r, col = 2 * (lane % 4);
            if (row < nrows) {
#pragma unroll
                for (int d = 0; d < 4; ++d) *reinterpret_cast<uint32_t*>(out + row * 32 + 8 * d + col) = round_pair(mul_pair(acc[d][r], factor));
            }
        }
    }
};

// Flag key tiles that are fully masked and whose V holds NaN or Inf. They are never skipped.
__global__ void __launch_bounds__(128) vscan_kernel(const __nv_bfloat16* __restrict__ v, long long svB, long long svN, long long svH, long long svS,
                                                    const uint8_t* __restrict__ mask, long long smB, long long smN, int N, int H, int S,
                                                    uint8_t* __restrict__ out) {
    const int bn = blockIdx.x, b = bn / N, n = bn % N, h = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int ntiles = (S + KT - 1) / KT;
    const uint8_t* mr = mask + b * smB + (long long)n * smN;
    const __nv_bfloat16* vt = v + b * svB + (long long)n * svN + h * svH;
    for (int tile = warp; tile < ntiles; tile += 4) {
        const int lane_key = tile * KT + lane;
        bool val = false;
#pragma unroll
        for (int part = 0; part < MW; ++part) {
            const int key = lane_key + 32 * part;
            val = val || ((key < S) && mr[key < S ? key : 0] != 0);
        }
        uint8_t res = 0;
        if (__any_sync(0xffffffffu, val) == 0) {
            uint32_t acc = 0u;
#pragma unroll
            for (int part = 0; part < MW; ++part) {
                const int key = lane_key + 32 * part;
                if (key < S) {
                    const uint4* src = reinterpret_cast<const uint4*>(vt + (long long)key * svS);
#pragma unroll
                    for (int c4 = 0; c4 < 4; ++c4) {
                        const uint4 w = __ldg(src + c4);
                        acc |= ((w.x & 0x7F807F80u) + 0x00800080u) & 0x80008000u;
                        acc |= ((w.y & 0x7F807F80u) + 0x00800080u) & 0x80008000u;
                        acc |= ((w.z & 0x7F807F80u) + 0x00800080u) & 0x80008000u;
                        acc |= ((w.w & 0x7F807F80u) + 0x00800080u) & 0x80008000u;
                    }
                }
            }
            res = __any_sync(0xffffffffu, acc != 0u) ? 1 : 0;
        }
        if (lane == 0) out[((long long)bn * H + h) * ntiles + tile] = res;
    }
}

#ifndef TRIATTN_MINB
#define TRIATTN_MINB(NW) (((NW) >= 16) ? 1 : (((NW) >= 8) ? 2 : 3))
#endif
#ifndef TRIATTN_SKIP
#define TRIATTN_SKIP 1  // 1: skip fully masked key tiles where Rows allows it.
#endif
#ifndef TRIATTN_LOADSKIP
#define TRIATTN_LOADSKIP 1  // 1: also skip K/V loads of fully masked key tiles.
#endif
template <int NWR, int NSPLIT, int GW, int NST, bool HAS_MASK, bool BIAS_BF16>
__global__ void __launch_bounds__(NWR * NSPLIT * 32, TRIATTN_MINB(NWR * NSPLIT)) triattn_v3_kernel(const PV3 p) {
    constexpr int G = NSPLIT * GW;
    constexpr int NT = NWR * NSPLIT * 32;
    constexpr int BM = NWR * 16;
    constexpr int BES = BIAS_BF16 ? 2 : 4;
    constexpr int KVB = KT * 64;
    constexpr int STAGE = G * 2 * KVB + BM * BSTR * BES;
    extern __shared__ __align__(128) uint8_t smem[];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wrow = warp % NWR, wn = warp / NWR;  // Warp indices along query rows and pair rows.
    const int qblk = blockIdx.x, h = blockIdx.y;
    const int b = blockIdx.z / p.n_groups, ng = blockIdx.z % p.n_groups;
    const int n0 = ng * G;
    const int Gact = min(G, p.N - n0);
    const int S = p.S;
    const int qb0 = p.q0 + qblk * BM;
    const int qw0 = qb0 + wrow * 16;  // This warp's first query row.

    Rows rows[GW];
#pragma unroll
    for (int i = 0; i < GW; ++i) {
        const int nn = wn * GW + i;
        const bool act = nn < Gact;
        const __nv_bfloat16* qb = p.q + b * p.sqB + (long long)(n0 + (act ? nn : 0)) * p.sqN + h * p.sqH;
        rows[i].begin(p, qb + (long long)qw0 * p.sqS, act ? S - qw0 : 0, lane);
    }
    const long long bias_bh = b * p.sbB + h * p.sbH;
    const int ntiles = (S + KT - 1) / KT;

    constexpr int KVC = (G * KT * 8) / NT;  // 16-byte K/V chunks per thread per tile.
    static_assert((G * KT * 8) % NT == 0, "chunk mapping");
    const __nv_bfloat16* kthr = p.k + b * p.skB + h * p.skH;
    const __nv_bfloat16* vthr = p.v + b * p.svB + h * p.svH;
    constexpr int EPC = 16 / BES, CPR = KT / EPC;
    constexpr int BCH = (BM * CPR + NT - 1) / NT;
    const uint8_t* bthr = reinterpret_cast<const uint8_t*>(p.bias) + bias_bh * BES;

    // `nskip` is a bitmask of pair rows whose K/V loads are skipped.
    auto load_stage = [&](int tile, int s, uint32_t nskip) {
        uint8_t* base = smem + s * STAGE;
        const int key0 = tile * KT;
#pragma unroll
        for (int i = 0; i < KVC; ++i) {
            const int c = tid + i * NT;
            const int nn = (unsigned)c / (KT * 8), which = ((unsigned)c / (KT * 4)) & 1, row = (c & (KT * 4 - 1)) >> 2, ch = c & 3;
            const int key = key0 + row;
            const bool want = !((nskip >> nn) & 1u);
            const bool valid = want && (key < S);  // Inactive pair-rows (nn >= Gact) are always set in nskip.
            const int keyc = valid ? key : 0;
            const __nv_bfloat16* src = (which == 0) ? (kthr + (long long)(n0 + nn) * p.skN + (long long)keyc * p.skS + ch * 8)
                                                    : (vthr + (long long)(n0 + nn) * p.svN + (long long)keyc * p.svS + ch * 8);
            if (want) cp_async_16(base + nn * 2 * KVB + which * KVB + swz_off(row, ch), (nn < Gact) ? (const void*)src : (const void*)p.k, valid ? 16 : 0);
        }
        uint8_t* bsm = base + G * 2 * KVB;
        if (nskip == (1u << G) - 1u) return;
        if (p.bias_fast) {
#pragma unroll
            for (int i = 0; i < BCH; ++i) {
                const int c = tid + i * NT;
                if ((BM * CPR) % NT != 0 && c >= BM * CPR) break;
                const int row = c / CPR, ch = c % CPR;
                const int qrow = qb0 + row, key = key0 + ch * EPC;
                int nbytes = 0;
                if (qrow < S && key < S) { int rem_el = S - key; nbytes = rem_el >= EPC ? 16 : rem_el * BES; }
                const uint8_t* src = bthr + ((long long)(qrow < S ? qrow : 0) * p.sbQ + (key < S ? key : 0)) * BES;
                cp_async_16(bsm + (row * BSTR + ch * EPC) * BES, src, nbytes);
            }
        } else {
            // Generic bias path for rows that are not 16-byte aligned or keys that are strided.
            constexpr int RUN = (BM * KT) / NT;
            static_assert(RUN >= 2 && (KT % RUN) == 0, "run mapping");
            const int row = tid / (KT / RUN), kseg = tid % (KT / RUN);
            const int qrow = qb0 + row, kfirst = key0 + kseg * RUN;
            int nval = S - kfirst; nval = nval < 0 ? 0 : (nval > RUN ? RUN : nval);
            if (qrow >= S) nval = 0;
            const long long sbK = p.sbK;
            const uint8_t* sp = bthr + ((long long)(qrow < S ? qrow : 0) * p.sbQ + (long long)(nval > 0 ? kfirst : 0) * sbK) * BES;
            uint8_t* dp = bsm + (row * BSTR + kseg * RUN) * BES;
            if (BIAS_BF16) {
                const unsigned short* s16 = reinterpret_cast<const unsigned short*>(sp);
                uint32_t w[RUN / 2];
                if (sbK == 1) {
#pragma unroll
                    for (int i = 0; i < RUN; i += 2) {
                        uint32_t lo = (i < nval) ? (uint32_t)s16[i] : 0u, hi = (i + 1 < nval) ? (uint32_t)s16[i + 1] : 0u;
                        w[i / 2] = lo | (hi << 16);
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < RUN; i += 2) {
                        uint32_t lo = (i < nval) ? (uint32_t)s16[(long long)i * sbK] : 0u, hi = (i + 1 < nval) ? (uint32_t)s16[(long long)(i + 1) * sbK] : 0u;
                        w[i / 2] = lo | (hi << 16);
                    }
                }
#pragma unroll
                for (int i = 0; i < RUN / 2; i += 2) *reinterpret_cast<uint2*>(dp + i * 4) = make_uint2(w[i], w[i + 1]);
            } else {
                const float* s32 = reinterpret_cast<const float*>(sp);
                float w[RUN];
                if (sbK == 1) {
#pragma unroll
                    for (int i = 0; i < RUN; ++i) w[i] = (i < nval) ? s32[i] : 0.f;
                } else {
#pragma unroll
                    for (int i = 0; i < RUN; ++i) w[i] = (i < nval) ? s32[(long long)i * sbK] : 0.f;
                }
#pragma unroll
                for (int i = 0; i < RUN; i += 2) *reinterpret_cast<float2*>(dp + i * 4) = make_float2(w[i], w[i + 1]);
            }
        }
    };

    // Each warp sets its bit in okw[nn] once it can skip tiles for pair row nn.
    // When every bit is set, fully masked tiles with finite V need no K/V loads.
    __shared__ uint32_t okw[G];
    if (HAS_MASK) { if (tid < G) okw[tid] = 0u; }
    uint32_t okall = 0u;
    uint32_t okmine = 0u;
    auto n_all_ok = [&](int nn) -> bool {
        if ((okall >> nn) & 1u) return true;
        const bool ok = okw[nn] == ((1u << NWR) - 1u);
        if (ok) okall |= 1u << nn;
        return ok;
    };
    // [G][ntiles][MW] uint32, one key mask per tile.
    uint32_t* mw = reinterpret_cast<uint32_t*>(smem + NST * STAGE);
    uint32_t* amt = mw + G * ntiles * MW;  // Per-tile bitmask of fully masked pair rows that may be skipped.
    uint32_t* vbd = amt + ntiles;  // Per-tile bitmask of fully masked pair rows whose V holds NaN/Inf, never skipped.
    if (HAS_MASK) {
        for (int t_ = tid; t_ < ntiles; t_ += NT) { amt[t_] = 0u; vbd[t_] = 0u; }
        __syncthreads();
        for (int pi = warp; pi < Gact * ntiles; pi += NWR * NSPLIT) {
            const int nn = pi / ntiles, tile = pi % ntiles;
            const uint8_t* mr = p.mask + b * p.smB + (long long)(n0 + nn) * p.smN;
            const int lane_key = tile * KT + lane;
            bool val[MW];
            uint32_t words[MW], any = 0u;
#pragma unroll
            for (int part = 0; part < MW; ++part) {
                const int key = lane_key + 32 * part;
                val[part] = (key < S) && (mr[key < S ? key : 0] != 0);
            }
#pragma unroll
            for (int part = 0; part < MW; ++part) { words[part] = __ballot_sync(0xffffffffu, val[part]); any |= words[part]; }
            bool vbad = false;
            if (TRIATTN_SKIP && any == 0u && p.vbad != nullptr) {
                vbad = p.vbad[(((long long)b * p.N + (n0 + nn)) * p.H + h) * ntiles + tile] != 0;
            } else if (TRIATTN_SKIP && any == 0u) {
                // Scan this tile's V rows for NaN or Inf.
                const __nv_bfloat16* vt = p.v + b * p.svB + (long long)(n0 + nn) * p.svN + h * p.svH;
                uint32_t acc_and = 0u;
#pragma unroll
                for (int part = 0; part < MW; ++part) {
                    const int key = lane_key + 32 * part;
                    if (key < S) {
                        const uint4* src = reinterpret_cast<const uint4*>(vt + (long long)key * p.svS);
#pragma unroll
                        for (int c4 = 0; c4 < 4; ++c4) {
                            const uint4 w = __ldg(src + c4);
                            // A bf16 is NaN or Inf iff its exponent bits are all set.
                            acc_and |= ((w.x & 0x7F807F80u) + 0x00800080u) & 0x80008000u;
                            acc_and |= ((w.y & 0x7F807F80u) + 0x00800080u) & 0x80008000u;
                            acc_and |= ((w.z & 0x7F807F80u) + 0x00800080u) & 0x80008000u;
                            acc_and |= ((w.w & 0x7F807F80u) + 0x00800080u) & 0x80008000u;
                        }
                    }
                }
                vbad = __any_sync(0xffffffffu, acc_and != 0u) != 0;
            }
            if (lane == 0) {
#pragma unroll
                for (int part = 0; part < MW; ++part) mw[(nn * ntiles + tile) * MW + part] = words[part];
                if (any == 0u) { if (vbad) atomicOr(&vbd[tile], 1u << nn); else atomicOr(&amt[tile], 1u << nn); }
            }
        }
    }
    const uint32_t gact_skip = (G == 32) ? 0u : (~0u << Gact) & ((1u << G) - 1u);  // Bits of inactive pair-rows.
    auto skipmask_for = [&](int tile) -> uint32_t {  // Pair-rows whose K/V need not be loaded for `tile`.
        uint32_t m_ = gact_skip;
        if (HAS_MASK && TRIATTN_SKIP && TRIATTN_LOADSKIP) {
            uint32_t am = amt[tile] & ~m_;
            while (am) {
                const int nn = __ffs(am) - 1; am &= am - 1;
                if (n_all_ok(nn)) m_ |= 1u << nn;
            }
        }
        return m_;
    };
    auto load_step = [&](int step) { const int tile = tile_at(step, ntiles); load_stage(tile, step % NST, skipmask_for(tile)); };
    __syncthreads();  // Make the shared-memory setup above visible to all threads.
#pragma unroll
    for (int st = 0; st < NST - 1; ++st) { if (st < ntiles) load_step(st); cp_async_commit(); }

#pragma unroll 1
    for (int it = 0; it < ntiles; ++it) {
        const int s = it % NST;
        cp_async_wait<NST - 2>();
        __syncthreads();  // This step's tile has landed and all warps are done with the one before.
        if (it + NST - 1 < ntiles) load_step(it + NST - 1);
        cp_async_commit();
        const uint8_t* base = smem + s * STAGE;
        const uint8_t* bsm = base + G * 2 * KVB;
        const int tile = tile_at(it, ntiles);

#pragma unroll
        for (int i = 0; i < GW; ++i) {
            const int nn = wn * GW + i;
            if (nn < Gact) {
                Tile t;
                uint32_t any = 0u, all = 0xffffffffu;
#pragma unroll
                for (int part = 0; part < MW; ++part) {
                    t.mask[part] = HAS_MASK ? mw[(nn * ntiles + tile) * MW + part] : 0xffffffffu;
                    any |= t.mask[part]; all &= t.mask[part];
                }
                bool skip = false;
                if (HAS_MASK && TRIATTN_SKIP) {
                    if (any == 0u && !((vbd[tile] >> nn) & 1u)) {
                        if ((okmine >> nn) & 1u) skip = true;
                        else skip = __all_sync(0xffffffffu, rows[i].can_skip(p));
                    }
                }
                if (skip) {
                    rows[i].skip_tile(p);
                } else {
                    t.k = base + nn * 2 * KVB; t.v = t.k + KVB; t.bias = bsm + wrow * 16 * BSTR * BES;
                    t.nkeys = S - tile * KT;
                    t.allvalid = HAS_MASK ? (all == 0xffffffffu) : (t.nkeys >= KT);
                    rows[i].template take_tile<HAS_MASK, BIAS_BF16>(p, t, lane);
                    if (HAS_MASK && TRIATTN_SKIP && !((okmine >> nn) & 1u)) {
                        const bool ok = __all_sync(0xffffffffu, rows[i].can_skip(p));
                        if (ok) { okmine |= 1u << nn; if (lane == 0) atomicOr(&okw[nn], 1u << wrow); }
                    }
                }
            }
        }
    }

#pragma unroll
    for (int i = 0; i < GW; ++i) {
        const int nn = wn * GW + i;
        if (nn < Gact) {
            __nv_bfloat16* ob = p.out + ((((long long)b * p.N + (n0 + nn)) * p.H + h) * (long long)S) * 32;
            rows[i].finish(p, ob + (long long)qw0 * 32, S - qw0, lane);
        }
    }
}

template <int NWR, int NSPLIT, int GW, int NST, bool MASK, bool BB>
int launch_inst(const PV3& p, cudaStream_t st) {
    constexpr int BM = NWR * 16; constexpr int G = NSPLIT * GW;
    constexpr int STAGE = G * 2 * KT * 64 + BM * BSTR * (BB ? 2 : 4);
    const int ntiles = (p.S + KT - 1) / KT;
    const size_t smem = (size_t)NST * STAGE + (MASK ? (size_t)G * ntiles * MW * 4 + (size_t)ntiles * 8 : 0);
    static int attr_smem = 0;
    if ((int)smem > attr_smem) {
        cudaError_t e = cudaFuncSetAttribute(triattn_v3_kernel<NWR, NSPLIT, GW, NST, MASK, BB>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        if (e != cudaSuccess) return (int)e;
        attr_smem = (int)smem;
    }
    dim3 grid((p.q_rows + BM - 1) / BM, p.H, p.B * p.n_groups);
    triattn_v3_kernel<NWR, NSPLIT, GW, NST, MASK, BB><<<grid, NWR * NSPLIT * 32, smem, st>>>(p);
    return (int)cudaGetLastError();
}
template <int NWR, int NSPLIT, int GW, int NST>
int launch_cfg(const PV3& p, bool mask, bool bb, cudaStream_t st) {
    if (mask) return bb ? launch_inst<NWR, NSPLIT, GW, NST, true, true>(p, st) : launch_inst<NWR, NSPLIT, GW, NST, true, false>(p, st);
    return bb ? launch_inst<NWR, NSPLIT, GW, NST, false, true>(p, st) : launch_inst<NWR, NSPLIT, GW, NST, false, false>(p, st);
}

}  // namespace

extern "C" {
struct LaunchArgsV3 {
    const void *q, *k, *v, *bias; int bias_bf16; const void* mask; void* out;
    int B, N, H, S;
    long long sqB, sqN, sqH, sqS, skB, skN, skH, skS, svB, svN, svH, svS, sbB, sbH, sbQ, sbK, smB, smN;
    float scale;
    int G, nwarps, bias_fast;
    void* stream;
    int cfg, pad_;
    void* vbad;  // Optional vscan_kernel output. If null, the kernel scans V itself.
};
static void fill_params(PV3& p, const LaunchArgsV3* a, int G) {
    p.vbad = (const uint8_t*)a->vbad;
    p.q = (const __nv_bfloat16*)a->q; p.k = (const __nv_bfloat16*)a->k; p.v = (const __nv_bfloat16*)a->v;
    p.bias = a->bias; p.mask = (const uint8_t*)a->mask; p.out = (__nv_bfloat16*)a->out;
    p.B = a->B; p.N = a->N; p.H = a->H; p.S = a->S; p.bias_fast = a->bias_fast;
    p.sqB = a->sqB; p.sqN = a->sqN; p.sqH = a->sqH; p.sqS = a->sqS; p.skB = a->skB; p.skN = a->skN; p.skH = a->skH; p.skS = a->skS;
    p.svB = a->svB; p.svN = a->svN; p.svH = a->svH; p.svS = a->svS; p.sbB = a->sbB; p.sbH = a->sbH; p.sbQ = a->sbQ; p.sbK = a->sbK;
    p.smB = a->smB; p.smN = a->smN; p.scale = a->scale;
    p.n_groups = (p.N + G - 1) / G;
    // `pad_` selects query rows: 0 for all, >0 for [0, S - pad_), <0 for [S + pad_, S).
    if (a->pad_ > 0) { p.q0 = 0; p.q_rows = p.S - a->pad_; }
    else if (a->pad_ < 0) { p.q0 = p.S + a->pad_; p.q_rows = -a->pad_; }
    else { p.q0 = 0; p.q_rows = p.S; }
}
#ifdef TRIATTN_VARIANT
int triattn_v3var_vscan(const LaunchArgsV3* a, void* out) {
    if (a->mask == nullptr || out == nullptr) return -2;
    dim3 grid(a->B * a->N, a->H);
    vscan_kernel<<<grid, 128, 0, (cudaStream_t)a->stream>>>((const __nv_bfloat16*)a->v, a->svB, a->svN, a->svH, a->svS,
                                                             (const uint8_t*)a->mask, a->smB, a->smN, a->N, a->H, a->S, (uint8_t*)out);
    return (int)cudaGetLastError();
}
// Single-configuration build, selected with -DTRIATTN_VARIANT and VAR_NWR, VAR_NSPLIT, VAR_GW, VAR_NST.
int triattn_v3var_launch(const LaunchArgsV3* a) {
    PV3 p; fill_params(p, a, VAR_NSPLIT * VAR_GW);
    return launch_cfg<VAR_NWR, VAR_NSPLIT, VAR_GW, VAR_NST>(p, a->mask != nullptr, a->bias_bf16 != 0, (cudaStream_t)a->stream);
}
int triattn_v3var_G() { return VAR_NSPLIT * VAR_GW; }
int triattn_v3var_BM() { return VAR_NWR * 16; }
int triattn_v3var_threads() { return VAR_NWR * VAR_NSPLIT * 32; }
int triattn_v3var_sizeof_launchargs() { return (int)sizeof(LaunchArgsV3); }
#else
// G = NSPLIT * GW and BM = 16 * NWR, matching the switch in triattn_v3_launch.
static const int kCfgG[11] = {4, 2, 2, 1, 2, 2, 4, 4, 4, 4, 4};
static const int kCfgBM[11] = {64, 64, 64, 64, 128, 128, 128, 128, 64, 16, 32};
int triattn_v3_vscan(const LaunchArgsV3* a, void* out) {  // Fill out[B*N*H*ntiles] with vscan flags. Requires a mask.
    if (a->mask == nullptr || out == nullptr) return -2;
    dim3 grid(a->B * a->N, a->H);
    vscan_kernel<<<grid, 128, 0, (cudaStream_t)a->stream>>>((const __nv_bfloat16*)a->v, a->svB, a->svN, a->svH, a->svS,
                                                             (const uint8_t*)a->mask, a->smB, a->smN, a->N, a->H, a->S, (uint8_t*)out);
    return (int)cudaGetLastError();
}
int triattn_v3_launch(const LaunchArgsV3* a) {
    const int cfg = a->cfg;
    if (cfg < 0 || cfg > 10) return -1;
    PV3 p; fill_params(p, a, kCfgG[cfg]);
    cudaStream_t st = (cudaStream_t)a->stream;
    const bool mask = a->mask != nullptr, bb = a->bias_bf16 != 0;
    switch (cfg) {
        case 0: return launch_cfg<4, 2, 2, 2>(p, mask, bb, st);
        case 1: return launch_cfg<4, 2, 1, 2>(p, mask, bb, st);
        case 2: return launch_cfg<4, 1, 2, 2>(p, mask, bb, st);
        case 3: return launch_cfg<4, 1, 1, 2>(p, mask, bb, st);
        case 4: return launch_cfg<8, 1, 2, 2>(p, mask, bb, st);
        case 5: return launch_cfg<8, 1, 2, 3>(p, mask, bb, st);
        case 6: return launch_cfg<8, 2, 2, 2>(p, mask, bb, st);
        case 7: return launch_cfg<8, 2, 2, 3>(p, mask, bb, st);
        case 8: return launch_cfg<4, 2, 2, 3>(p, mask, bb, st);
        case 9: return launch_cfg<1, 4, 1, 2>(p, mask, bb, st);  // BM=16, G=4, for tail rows.
        case 10: return launch_cfg<2, 4, 1, 2>(p, mask, bb, st);  // BM=32, G=4, for tail rows.
    }
    return -1;
}
int triattn_v3_cfg_G(int cfg) { return (cfg >= 0 && cfg <= 10) ? kCfgG[cfg] : -1; }
int triattn_v3_cfg_BM(int cfg) { return (cfg >= 0 && cfg <= 10) ? kCfgBM[cfg] : -1; }
int triattn_v3_sizeof_launchargs() { return (int)sizeof(LaunchArgsV3); }
#endif
}
