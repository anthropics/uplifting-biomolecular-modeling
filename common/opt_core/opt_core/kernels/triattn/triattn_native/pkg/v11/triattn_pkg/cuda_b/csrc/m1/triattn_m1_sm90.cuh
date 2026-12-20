// Triangle attention forward kernel for Hopper (sm_90a).
//
// Each CTA computes a 128-query tile of 3 consecutive pair rows for one (batch, head), with one
// consumer warpgroup per row. The main pass computes softmax without a running max, and the `kSafe`
// instantiation recomputes flagged tiles with a running max.
#pragma once

#include <cute/tensor.hpp>
#include <cutlass/cutlass.h>
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>
#include <cutlass/pipeline/pipeline.hpp>
#include <cutlass/gemm/collective/builders/sm90_common.inl>
#include <cutlass/numeric_conversion.h>
#include <cutlass/numeric_types.h>

#include <cuda_bf16.h>
#include <climits>

#include "../fa3_utils.h"

namespace triattn_m1 {

using namespace cute;

// Smem stage ring filled by TMA and drained by consumer warps.
template <int Stages>
struct Pipe {
    struct SharedStorage {
        cutlass::arch::ClusterTransactionBarrier full[Stages];
        cutlass::arch::ClusterBarrier empty[Stages];
    };
    SharedStorage& st;
    CUTLASS_DEVICE Pipe(SharedStorage& s) : st(s) {}
    CUTLASS_DEVICE static void init(SharedStorage& s, int empty_arrivals, int full_arrivals = 1) {
        for (int i = 0; i < Stages; ++i) { s.full[i].init(full_arrivals); s.empty[i].init(empty_arrivals); }
    }
    // Each wait adds a compiler barrier so that smem loads are not hoisted above it.
    CUTLASS_DEVICE void producer_wait_empty(int stage, uint32_t phase) { st.empty[stage].wait(phase ^ 1); asm volatile("" ::: "memory"); }
    CUTLASS_DEVICE void producer_expect(int stage, uint32_t bytes) { st.full[stage].arrive_and_expect_tx(bytes); }
    CUTLASS_DEVICE uint64_t* full_barrier(int stage) { return reinterpret_cast<uint64_t*>(&st.full[stage]); }
    CUTLASS_DEVICE void wait_full(int stage, uint32_t phase) { st.full[stage].wait(phase); asm volatile("" ::: "memory"); }
    CUTLASS_DEVICE bool test_full(int stage, uint32_t phase) { return st.full[stage].test_wait(phase); }
    CUTLASS_DEVICE void release(int stage, bool elected) { if (elected) { st.empty[stage].arrive(); } }
    // Release a stage only after the loads that produced `dep` have finished.
    // rt_zero is a kernel parameter that is always 0.
    // It must stay a runtime value so the compiler keeps the arrive dependent on the loads.
    CUTLASS_DEVICE void release_dep(int stage, bool elected, uint32_t dep, int rt_zero) {
        uint32_t const addr = cute::cast_smem_ptr_to_uint(&st.empty[stage]) + dep * uint32_t(rt_zero);
        if (elected) { asm volatile("{\n\t.reg .b64 state;\n\tmbarrier.arrive.shared::cta.b64 state, [%0];\n\t}" :: "r"(addr) : "memory"); }
    }
    CUTLASS_DEVICE void release2(int stage, bool elected, uint32_t peer) { if (elected) { st.empty[stage].arrive(); st.empty[stage].arrive(peer, 1u); } }
};

template <int kFlags_ = 0>
struct Traits {
    // Some flags, including 1 (`kNoBias`), 2 (`kReplay`) and 128 (`kReplayOps`), are for timing
    // only and give wrong outputs.
    static constexpr int kFlags = kFlags_;
    // Running-max instantiation that recomputes the tiles on the fix list.
    static constexpr bool kSafe = (kFlags_ & 1024) != 0;
    static constexpr bool kList = kSafe;
    static constexpr int CR = (kFlags_ & 256) ? 2 : 1;
    using ClusterShape = Shape<_1, Int<CR>, _1>;
    using Element = cutlass::bfloat16_t;
    static constexpr int kHeadDim = 32, kBlockM = 128, kBlockN = 128, CW = 32, R = 3, kRingKV = 2, kSlotsB = kBlockN / CW;
    static constexpr int kStagesKV = kRingKV * R;
    static constexpr int kNumMmaWG = R;
    static constexpr int kNumMmaThreads = kNumMmaWG * 128;
    static constexpr int kNumThreads = kNumMmaThreads + 128;
    static constexpr int kChunksPerTile = 2 * (kBlockN / CW);
    static_assert(kChunksPerTile == 8 && kSlotsB == 4);

    using AtomLayout = Layout<Shape<_1, _1, _1>>;
    using TiledMmaQK = decltype(make_tiled_mma(GMMA::ss_op_selector<Element, Element, float, Shape<_64, Int<CW>, Int<kHeadDim>>>(), AtomLayout{}));
    static constexpr bool kQinRegs = (kFlags_ & 1048576) != 0;
    static constexpr bool kW = (kFlags_ & 4194304) != 0;
    using TiledMmaQKr = decltype(make_tiled_mma(GMMA::rs_op_selector<Element, Element, float, Shape<_64, Int<CW>, Int<kHeadDim>>>(), AtomLayout{}));
    using TiledMmaPV = decltype(make_tiled_mma(SM90_64x32x16_F32BF16BF16_RS<GMMA::Major::K, GMMA::Major::MN>{}, AtomLayout{}));
    using TiledMmaL  = decltype(make_tiled_mma(SM90_64x8x16_F32BF16BF16_RS<GMMA::Major::K, GMMA::Major::K>{}, AtomLayout{}));

    using SmemLayoutAtomQ = decltype(cutlass::gemm::collective::detail::ss_smem_selector<GMMA::Major::K, Element, Int<kBlockM>, Int<kHeadDim>>());
    using SmemLayoutQ = decltype(tile_to_shape(SmemLayoutAtomQ{}, make_shape(Int<kBlockM>{}, Int<kHeadDim>{}, Int<R>{})));
    using SmemLayoutAtomK = decltype(cutlass::gemm::collective::detail::ss_smem_selector<GMMA::Major::K, Element, Int<kBlockN>, Int<kHeadDim>>());
    using SmemLayoutK = decltype(tile_to_shape(SmemLayoutAtomK{}, make_shape(Int<kBlockN>{}, Int<kHeadDim>{}, Int<kStagesKV>{})));
    static constexpr int kStageElemsK = kBlockN * kHeadDim;
    static_assert(cosize(SmemLayoutK{}) == kStageElemsK * kStagesKV);
    // The PV wgmma reads V through a transposed MN-major view, as FlashAttention-3 does.
    using SmemLayoutV = SmemLayoutK;
    using SmemLayoutVt = decltype(cute::composition(SmemLayoutV{}, make_ordered_layout(make_shape(Int<kHeadDim>{}, Int<kBlockN>{}, Int<kStagesKV>{}), Step<_2, _1, _3>{})));
    static constexpr int kStageElemsV = kStageElemsK;
    using SmemLayoutOnes = decltype(tile_to_shape(GMMA::Layout_K_INTER_Atom<Element>{}, make_shape(_8{}, Int<CW>{})));
    // A bias slot holds `bias / scale` for 32 keys and two 64-query halves, in MMA fragment order.
    static constexpr int kSlotElems = 2 * 4 * 128 * 4, kHalfElems = kSlotElems / 2, kHalves = 2 * kSlotsB;
    using SmemLayoutBiasHalf = Layout<Shape<_256, _8>, Stride<_1, _256>>;
    using ShapeB  = Shape<int32_t, int32_t, int32_t, int32_t, int32_t>;
    using StrideB = Stride<_1, _256, int64_t, int64_t, int64_t>;
    using StrideQK = Stride<int64_t, _1, int64_t, int64_t, int64_t>;      // (S, D, H, N, B)
    using StrideV  = Stride<_1, int64_t, int64_t, int64_t, int64_t>;      // (D, S, H, N, B)
    using ShapeQK  = Shape<int32_t, int32_t, int32_t, int32_t, int32_t>;

    using TMA_Q = decltype(make_tma_copy(SM90_TMA_LOAD{}, make_tensor(make_gmem_ptr(static_cast<Element const*>(nullptr)), ShapeQK{}, StrideQK{}),
                                        take<0, 2>(SmemLayoutQ{}), make_shape(Int<kBlockM>{}, Int<kHeadDim>{}), _1{}));
    using TMA_K = decltype(make_tma_copy(SM90_TMA_LOAD{}, make_tensor(make_gmem_ptr(static_cast<Element const*>(nullptr)), ShapeQK{}, StrideQK{}),
                                        take<0, 2>(SmemLayoutK{}), make_shape(Int<kBlockN>{}, Int<kHeadDim>{}), _1{}));
    using TMA_V = TMA_K;
    using GmemTiledCopyB = std::conditional_t<(CR > 1), SM90_TMA_LOAD_MULTICAST, SM90_TMA_LOAD>;
    using TMA_B = decltype(make_tma_copy(GmemTiledCopyB{}, make_tensor(make_gmem_ptr(static_cast<float const*>(nullptr)), ShapeB{}, StrideB{}),
                                        SmemLayoutBiasHalf{}, make_shape(_256{}, _8{}), Int<CR>{}));
    // Timing-only ablation: load just 1 KB of each bias slot's second half, giving wrong outputs.
    static constexpr bool kThinH1 = (kFlags_ & 512) != 0;
    using SmemLayoutBiasThin = Layout<Shape<_256, _1>, Stride<_1, _256>>;
    using TMA_BT = decltype(make_tma_copy(SM90_TMA_LOAD{}, make_tensor(make_gmem_ptr(static_cast<float const*>(nullptr)), ShapeB{}, StrideB{}),
                                        SmemLayoutBiasThin{}, make_shape(_256{}, _1{}), _1{}));

    static constexpr uint32_t kBytesQ = kBlockM * kHeadDim * sizeof(Element);
    static constexpr uint32_t kBytesK = kBlockN * kHeadDim * sizeof(Element), kBytesV = kBytesK;
    static constexpr uint32_t kBytesHalf = kHalfElems * sizeof(float);

    using PipeKV = Pipe<kStagesKV>;
    using PipeK = Pipe<kStagesKV>;
    using PipeB = Pipe<kHalves>;
    static constexpr int kArrivalsKV = 4;  // One arrival per warp, since wgmma completion is tracked per warp.
    static constexpr int kArrivalsB = kNumMmaWG * 4 * CR;

    struct SharedStorage {
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutQ>, 1024> smem_q;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutK>, 1024> smem_k;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutV>, 1024> smem_v;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutOnes>, 128> smem_ones;
        cute::array_aligned<float, kSlotElems * kSlotsB, 1024> smem_bias;
        typename PipeKV::SharedStorage pipe_kv;
        typename PipeK::SharedStorage pipe_k;
        typename PipeB::SharedStorage pipe_b;
        int bad;
        cutlass::arch::ClusterTransactionBarrier barrier_q;
    };

    struct Params {
        TMA_Q tma_q; TMA_K tma_k; TMA_V tma_v; TMA_B tma_b; TMA_BT tma_bt;
        ShapeQK shape_qk; ShapeB shape_b;
        Element* out; int64_t so_b, so_n, so_h, so_s;
        int S, N, H, n_qtiles, n_ktiles;
        float scale;
        unsigned long long* trace;
        int zero;  // Always 0, but opaque to the compiler.
        int* fix;  // fix[0] = count, then (qtile, rowgroup, bh) triples of tiles to recompute.
        int* fix_total;
        int force_fix;
        uint32_t const* maskw;
        // [B, N] mask kind: 0 regular (mask equals the union over all rows), 1 or 3 irregular, 2 fully masked.
        uint8_t const* rowkind;
        int const* kcend;
        int const* kcstart;
        int wpr;
        int const* rowkc0;
        int const* rowkc1;
    };
};

__device__ __forceinline__ float ex2_approx(float x) { float y; asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }

template <class T>
__global__ void __launch_bounds__(T::kNumThreads, 1) triattn_m1_kernel(CUTE_GRID_CONSTANT typename T::Params const params) {
    using Element = typename T::Element;
    constexpr int R = T::R, kBlockM = T::kBlockM, kBlockN = T::kBlockN, kHeadDim = T::kHeadDim, CW = T::CW;
    constexpr bool kCheckB = (T::kFlags & 65536) != 0;
    constexpr int kStagger = (T::kFlags & 8388608) ? 200 : ((T::kFlags & 16777216) ? 400 : 0);
    constexpr bool kQK1 = (T::kFlags & 2097152) != 0;
    constexpr bool kNoProbe = (T::kFlags & 524288) == 0;
    constexpr bool kRelAlways = (T::kFlags & 262144) == 0;
    constexpr bool kReplayOps = (T::kFlags & 128) != 0;
    constexpr bool kSafe = T::kSafe;
    constexpr bool kList = T::kList;
    constexpr bool kTrace = (T::kFlags & 16) != 0, kNoBias = (T::kFlags & 1) != 0, kReplay = (T::kFlags & 2) != 0 || kReplayOps;
    // Timing-only ablation: consumers skip full-barrier waits in the loop, which races with TMA loads.
    constexpr bool kNoWait = (T::kFlags & 4) != 0;
    constexpr bool kPrmtPack = (T::kFlags & 8) != 0;
    constexpr bool kSyncPeriod = (T::kFlags & 64) != 0;
    constexpr bool kRing = (T::kFlags & 32) != 0;
    using SharedStorage = typename T::SharedStorage;
    extern __shared__ char smem_buf[];
    SharedStorage& shared = *reinterpret_cast<SharedStorage*>(smem_buf);

    int const warp_idx = cutlass::canonical_warp_idx_sync();
    int const lane_predicate = cute::elect_one_sync();
    int const wg_idx = cutlass::canonical_warp_group_idx();
    int const tid = threadIdx.x;
    int const lane = tid % 32;

    constexpr int CR = T::CR;
    uint32_t const self_rank = (CR > 1) ? cute::block_rank_in_cluster() : 0u;
    uint32_t const peer_rank = self_rank ^ 1u;
    uint16_t const b_mask = (CR > 1) ? uint16_t(3) : uint16_t(1);
    int const S = params.S;
    int const g_qtile = int(blockIdx.x), g_rg = int(blockIdx.y), g_bh = int(blockIdx.z);
    int const g_b = g_bh / params.H, g_h = g_bh % params.H;

    auto init_barriers = [&]() {  // Initialize the barriers for a new CTA tile. Call from one thread.
        shared.barrier_q.init(1);
        T::PipeKV::init(shared.pipe_kv, T::kArrivalsKV, 2);
        T::PipeK::init(shared.pipe_k, T::kArrivalsKV);
        T::PipeB::init(shared.pipe_b, T::kArrivalsB, 2);
        shared.bad = 0;
        cutlass::arch::fence_barrier_init();
    };
    if (warp_idx == 0 && lane_predicate) {
        cute::prefetch_tma_descriptor(params.tma_q.get_tma_descriptor());
        cute::prefetch_tma_descriptor(params.tma_k.get_tma_descriptor());
        cute::prefetch_tma_descriptor(params.tma_v.get_tma_descriptor());
        cute::prefetch_tma_descriptor(params.tma_b.get_tma_descriptor());
        if constexpr (T::kThinH1) { cute::prefetch_tma_descriptor(params.tma_bt.get_tma_descriptor()); }
        init_barriers();
    }
    typename T::PipeKV pipe_kv(shared.pipe_kv);
    typename T::PipeK pipe_k(shared.pipe_k);
    typename T::PipeB pipe_b(shared.pipe_b);

    if (wg_idx != 0) {
        // All-ones B operand for the row-sum MMA.
        for (int idx = tid - 128; idx < int(cute::cosize_v<typename T::SmemLayoutOnes>); idx += T::kNumMmaThreads) { shared.smem_ones[idx] = Element(1.f); }
        cutlass::arch::fence_view_async_shared();  // Make the generic-proxy smem writes visible to wgmma.
    }
    // Make barrier inits visible cluster-wide before any multicast or remote arrive.
    if constexpr (CR > 1) { cute::cluster_arrive(); cute::cluster_wait(); } else { __syncthreads(); }

    // Between fix-list entries, all threads sync while one thread resets the barriers.
    constexpr uint32_t kBarReinit = uint32_t(cutlass::arch::ReservedNamedBarriers::FirstUserBarrier) + 4;
    int const* const list = params.fix;
    int const idx0 = kList ? int(blockIdx.x) : 0;
    auto decode = [&](int idx, int& qtile, int& rg, int& bh, int& b, int& h) __attribute__((always_inline)) -> bool {
        if constexpr (kList) {
            int const count = *reinterpret_cast<int const volatile*>(list);
            if (idx >= count) { return false; }
            qtile = list[1 + 3 * idx]; rg = list[2 + 3 * idx]; bh = list[3 + 3 * idx];
            b = bh / params.H; h = bh % params.H;
            if (idx != idx0) {
                cutlass::arch::NamedBarrier::sync(T::kNumThreads, kBarReinit);
                if (warp_idx == 0 && lane_predicate) { init_barriers(); }
                cutlass::arch::NamedBarrier::sync(T::kNumThreads, kBarReinit);
            }
            return true;
        } else {
            qtile = g_qtile; rg = g_rg; bh = g_bh; b = g_b; h = g_h;
            return idx == 0;
        }
    };
    // `kRing`, `kSyncPeriod` and `kW` need all rows to cover the same key tiles.
    constexpr bool kLockstep = (T::kFlags & (32 | 64)) != 0 || T::kW;
    // Compute each row's mask kind and tile range, and the CTA's key range.
    //
    // `dead` means all rows here and in any cluster peer are fully masked.
    auto derive = [&](int rg, int b, int& i0, int& kind3, int& kc0, int& n_tiles, int (&jb)[R], int (&je)[R], int (&f)[R], bool& dead) __attribute__((always_inline)) {
        i0 = rg * R;  // Rows >= N are clamped on load and never stored.
        kind3 = 0;
        dead = false;
        int const kcmax = 4 * params.n_ktiles - 1;
        kc0 = 0; int kc1 = kcmax + 1;
        bool anyirr = false;
        int e[R];
        if (params.rowkind != nullptr) {
            constexpr int RR = R * CR;
            int kd[RR], r0[RR], r1[RR];
            #pragma unroll
            for (int r = 0; r < RR; ++r) {
                int const i = (r < R) ? i0 + r : (rg ^ 1) * R + (r - R);
                int64_t const row = (int64_t)b * params.N + min(i, params.N - 1);
                kd[r] = int(params.rowkind[row]); r0[r] = params.rowkc0[row]; r1[r] = params.rowkc1[row];
            }
            kc0 = min(params.kcstart[b], kcmax); kc1 = max(params.kcend[b], kc0 + 1);
            int kinds = 0;
            #pragma unroll
            for (int r = 0; r < RR; ++r) { kinds |= kd[r] << (2 * r); }
            kind3 = kinds & ((1 << (2 * R)) - 1);
            dead = kinds == (0xAAA & ((1 << (2 * RR)) - 1));
            anyirr = (kinds & 0x555) != 0 && !kLockstep;
            if (anyirr) {
                int const bk0 = kc0, bk1 = kc1;
                kc0 = INT_MAX; kc1 = 0;
                #pragma unroll
                for (int r = 0; r < RR; ++r) {
                    bool const own = (kd[r] & 1) != 0;
                    int const fr = own ? min(r0[r], kcmax) : bk0, er = own ? max(r1[r], fr + 1) : bk1;
                    kc0 = min(kc0, fr); kc1 = max(kc1, er);
                    if (r < R) { f[r] = fr; e[r] = er; }
                }
            }
        }
        n_tiles = (kc1 - kc0 + 3) / 4;
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            if (anyirr) { jb[r] = ((f[r] - kc0) / 4) & ~1; je[r] = min(max((e[r] - kc0 + 3) / 4, jb[r] + 1), n_tiles); }
            else { f[r] = kc0; jb[r] = 0; je[r] = n_tiles; }
        }
    };
    // Outside `kSafe`, flag 4096 sends tiles with irregular rows to the fix list instead of masking them.
    constexpr bool kMaskInKernelC = kSafe || (T::kFlags & 4096) == 0;

    if (wg_idx == 0) {
        cutlass::arch::warpgroup_reg_dealloc<32>();              // 128*32 + 384*160 = 65536
        for (int idx = idx0; ; idx += int(gridDim.x)) {
        int qtile, rg, bh, b, h, i0, kind3, kc0, n_tiles; int jb[R], je[R], fr[R]; bool dead;
        if (!decode(idx, qtile, rg, bh, b, h)) { break; }
        int const warp_idx_in_wg = __shfl_sync(0xffffffff, (threadIdx.x / 32) % 4, 0);
        auto issue_q = [&]() __attribute__((always_inline)) {
            if (warp_idx_in_wg == 1 && lane_predicate) {
                Tensor sQ = make_tensor(make_smem_ptr(shared.smem_q.data()), typename T::SmemLayoutQ{});
                Tensor mQ = params.tma_q.get_tma_tensor(params.shape_qk)(_, _, h, _, b);
                Tensor gQ = local_tile(mQ, make_shape(Int<kBlockM>{}, Int<kHeadDim>{}), make_coord(qtile, _0{}, _));
                auto block_tma_q = params.tma_q.get_slice(_0{});
                Tensor tQgQ = group_modes<0, 3>(block_tma_q.partition_S(gQ));
                Tensor tQsQ = group_modes<0, 3>(block_tma_q.partition_D(sQ));
                shared.barrier_q.arrive_and_expect_tx(T::kBytesQ * R);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int const i = min(rg * R + r, params.N - 1);
                    copy(params.tma_q.with(reinterpret_cast<uint64_t&>(shared.barrier_q), 0), tQgQ(_, i), tQsQ(_, r));
                }
            }
        };
        if constexpr (kMaskInKernelC) { issue_q(); }
        derive(rg, b, i0, kind3, kc0, n_tiles, jb, je, fr, dead); (void)fr;
        if constexpr (kSafe) { if (idx == idx0 && idx == 0 && tid == 0 && params.fix_total != nullptr) { atomicAdd(params.fix_total, *reinterpret_cast<int const volatile*>(list)); } }
        if (dead) {  // The caller must run `uniform_rows_kernel` to fill in fully masked rows.
            if constexpr (!kSafe && (T::kFlags & 2048) == 0) {
                if (params.force_fix != 0 && tid == 0) { int const slot = atomicAdd(params.fix, 1); params.fix[1 + 3 * slot] = qtile; params.fix[2 + 3 * slot] = rg; params.fix[3 + 3 * slot] = bh; }
            }
            if constexpr (!kList) { break; } else { continue; }
        }
        if constexpr (!kMaskInKernelC) {
            if ((kind3 & 0x15) != 0) {
                if (tid == 0) { int const slot = atomicAdd(params.fix, 1); params.fix[1 + 3 * slot] = qtile; params.fix[2 + 3 * slot] = rg; params.fix[3 + 3 * slot] = bh; }
                break;
            }
        }
        int const key0 = 32 * kc0;
        if constexpr (!kMaskInKernelC) { issue_q(); }
        if (warp_idx_in_wg == 1 && lane_predicate) {
            Tensor sK = make_tensor(make_smem_ptr(shared.smem_k.data()), typename T::SmemLayoutK{});
            Tensor sV = make_tensor(make_smem_ptr(shared.smem_v.data()), typename T::SmemLayoutV{});
            Tensor mK = params.tma_k.get_tma_tensor(params.shape_qk)(_, _, h, _, b);
            Tensor mV = params.tma_v.get_tma_tensor(params.shape_qk)(_, _, h, _, b);
            // Tile j starts at key key0 + 128 * j. TMA zero-fills keys >= S.
            Tensor gK = local_tile(domain_offset(make_coord(key0, _0{}, _0{}), mK), make_shape(Int<kBlockN>{}, Int<kHeadDim>{}), make_coord(_, _0{}, _));
            Tensor gV = local_tile(domain_offset(make_coord(key0, _0{}, _0{}), mV), make_shape(Int<kBlockN>{}, Int<kHeadDim>{}), make_coord(_, _0{}, _));
            auto block_tma_k = params.tma_k.get_slice(_0{});
            Tensor tKgK = group_modes<0, 3>(block_tma_k.partition_S(gK));
            Tensor tKsK = group_modes<0, 3>(block_tma_k.partition_D(sK));
            auto block_tma_v = params.tma_v.get_slice(_0{});
            Tensor tVgV = group_modes<0, 3>(block_tma_v.partition_S(gV));
            Tensor tVsV = group_modes<0, 3>(block_tma_v.partition_D(sV));

            for (int j = 0; j < n_tiles; ++j) {
                if (kReplay && j >= 2) { break; }
                int const set = (j & 1) * R;
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (j < jb[r] || j >= je[r]) { continue; }
                    uint32_t const kph = ((j - jb[r]) >> 1) & 1;
                    int const i = min(i0 + r, params.N - 1);
                    int const st = set + r;
                    pipe_k.producer_wait_empty(st, kph);
                    pipe_kv.producer_expect(st, T::kBytesK);
                    copy(params.tma_k.with(*pipe_kv.full_barrier(st), 0), tKgK(_, j, i), tKsK(_, st));
                }
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (j < jb[r] || j >= je[r]) { continue; }
                    uint32_t const kph = ((j - jb[r]) >> 1) & 1;
                    int const i = min(i0 + r, params.N - 1);
                    int const st = set + r;
                    pipe_kv.producer_wait_empty(st, kph);
                    pipe_kv.producer_expect(st, T::kBytesV);
                    copy(params.tma_v.with(*pipe_kv.full_barrier(st), 0), tVgV(_, j, i), tVsV(_, st));
                }
            }
        } else if (warp_idx_in_wg == 0 && lane_predicate) {
            int const blk0 = 2 * kc0;
            auto sB_half = [&](int mm) { return make_tensor(make_smem_ptr(shared.smem_bias.data() + mm * T::kHalfElems), typename T::SmemLayoutBiasHalf{}); };
            Tensor gB = params.tma_b.get_tma_tensor(params.shape_b)(_, _, _, qtile, bh);
            auto block_tma_b = params.tma_b.get_slice(int(self_rank));
            Tensor tBgB = group_modes<0, 3>(block_tma_b.partition_S(gB));
            auto tBsB = [&](int mm) { return group_modes<0, 3>(block_tma_b.partition_D(sB_half(mm))); };
            Tensor gBt = params.tma_bt.get_tma_tensor(params.shape_b)(_, _, _, qtile, bh);
            auto block_tma_bt = params.tma_bt.get_slice(_0{});
            Tensor tBgBt = group_modes<0, 3>(block_tma_bt.partition_S(gBt));
            auto tBsBt = [&](int mm) { return group_modes<0, 3>(block_tma_bt.partition_D(make_tensor(make_smem_ptr(shared.smem_bias.data() + mm * T::kHalfElems), typename T::SmemLayoutBiasThin{}))); };
            for (int j = 0; j < n_tiles; ++j) {
                if (kReplay && j >= 1) { break; }
                uint32_t const bph = j & 1;
                #pragma unroll
                for (int mm = 0; mm < T::kHalves; ++mm) {
                    pipe_b.producer_wait_empty(mm, bph);
                    cutlass::arch::fence_view_async_shared();  // Order the consumers' reads of this slot before the TMA refill.
                    if (T::kThinH1 && (mm & 1)) {
                        pipe_b.producer_expect(mm >> 1, 1024u);
                        copy(params.tma_bt.with(*pipe_b.full_barrier(mm >> 1), 0), tBgBt(_, blk0 + 8 * j + mm), tBsBt(mm));
                    } else {
                        pipe_b.producer_expect(mm >> 1, T::kBytesHalf);
                        copy(params.tma_b.with(*pipe_b.full_barrier(mm >> 1), b_mask), tBgB(_, blk0 + 8 * j + mm), tBsB(mm));
                    }
                }
            }
        }
        if constexpr (!kList) { break; }
        }
        // Keep smem alive until the peer CTA's traffic is done.
        if constexpr (CR > 1) { cute::cluster_arrive(); cute::cluster_wait(); }
        return;
    }
    {
    cutlass::arch::warpgroup_reg_alloc<160>();
    for (int idx = idx0; ; idx += int(gridDim.x)) {
    int qtile, rg, bh, b, h, i0, kind3, kc0, n_tiles; int jb_[R], je_[R], fr_[R]; bool dead;
    if (!decode(idx, qtile, rg, bh, b, h)) { break; }
    derive(rg, b, i0, kind3, kc0, n_tiles, jb_, je_, fr_, dead);
    if (dead) {  // All rows are fully masked, so nothing is computed.
        // The Q load must land before the CTA exits or the barriers are reset.
        if constexpr (kMaskInKernelC) { shared.barrier_q.wait(0); asm volatile("" ::: "memory"); }
        if constexpr (!kList) { break; } else { continue; }
    }
    if constexpr (!kMaskInKernelC) { if ((kind3 & 0x15) != 0) { break; } }
    int const thread_idx = tid - 128;
    int const cwg = int(__reduce_max_sync(0xffffffffu, unsigned(thread_idx) / 128u));
    int const t128 = thread_idx % 128;
    bool const wg_leader = t128 == 0;
    bool const warp_leader = lane == 0;
    int const jb_w = (cwg == 0) ? jb_[0] : ((cwg == 1) ? jb_[1] : jb_[2]);
    int const n_w = ((cwg == 0) ? je_[0] : ((cwg == 1) ? je_[1] : je_[2])) - jb_w;
    int const n_trail = n_tiles - jb_w - n_w;
    int const f_w = (cwg == 0) ? fr_[0] : ((cwg == 1) ? fr_[1] : fr_[2]);
    bool const tracer = kTrace && wg_leader && params.trace != nullptr && qtile == 1 && rg == 1 && bh == 0;
    auto stamp = [&](int it, int k) __attribute__((always_inline)) {
        if constexpr (kTrace) { if (tracer && it >= 0 && it < 32) { params.trace[(cwg * 32 + it) * 8 + k] = clock64(); } }
    };
    float const scale = params.scale;
    constexpr float kLog2e = 1.4426950408889634f;
    float const c_l2 = scale * kLog2e;

    typename T::TiledMmaQK tiled_mma_qk;
    typename T::TiledMmaQKr tiled_mma_qkr;
    constexpr bool kQinRegs = T::kQinRegs;
    typename T::TiledMmaPV tiled_mma_pv;
    typename T::TiledMmaL tiled_mma_l;
    auto wg_mma_qk = tiled_mma_qk.get_slice(0);
    auto wg_mma_pv = tiled_mma_pv.get_slice(0);
    auto wg_mma_l = tiled_mma_l.get_slice(0);
    auto thr_mma_pv = tiled_mma_pv.get_thread_slice(t128);
    auto thr_mma_l = tiled_mma_l.get_thread_slice(t128);
    Tensor sOnes = make_tensor(make_smem_ptr(shared.smem_ones.data()), typename T::SmemLayoutOnes{});
    Tensor tOnes = wg_mma_l.partition_fragment_B(sOnes);
    int const kv0 = cwg;

    Tensor sQ = make_tensor(make_smem_ptr(shared.smem_q.data()), typename T::SmemLayoutQ{});
    Tensor tQ = wg_mma_qk.partition_fragment_A(local_tile(sQ, make_shape(_64{}, Int<kHeadDim>{}), make_coord(_, _0{}, _)));
    static_assert(decltype(size<2>(tQ))::value == 2 && decltype(size<3>(tQ))::value == 2 && decltype(size<4>(tQ))::value == R);
    auto thr_mma_qkr = tiled_mma_qkr.get_thread_slice(t128);
    Tensor tQr0 = thr_mma_qkr.partition_fragment_A(local_tile(sQ(_, _, 0), make_shape(_64{}, Int<kHeadDim>{}), make_coord(0, 0)));
    Tensor tQr1 = make_fragment_like(tQr0);
    auto load_q_regs = [&]() __attribute__((always_inline)) {
        if constexpr (kQinRegs) {
            auto smem_tiled_copy_q = make_tiled_copy_A(Copy_Atom<SM75_U32x4_LDSM_N, Element>{}, tiled_mma_qkr);
            auto smem_thr_copy_q = smem_tiled_copy_q.get_thread_slice(t128);
            #pragma unroll
            for (int hq = 0; hq < 2; ++hq) {
                Tensor sQh = local_tile(sQ(_, _, cwg), make_shape(_64{}, Int<kHeadDim>{}), make_coord(hq, 0));
                Tensor tQsQ = smem_thr_copy_q.partition_S(sQh);
                Tensor tQrQ = smem_thr_copy_q.retile_D(hq == 0 ? tQr0 : tQr1);
                cute::copy(smem_tiled_copy_q, tQsQ, tQrQ);
            }
        }
    };
    // K and V descriptors. Loops offset them by `params.zero * p`, which is always 0, to prevent hoisting.
    auto mk_K = [&](int zoff) {
        Tensor sKz = make_tensor(make_smem_ptr(shared.smem_k.data() + cwg * T::kStageElemsK + zoff), typename T::SmemLayoutK{});
        if constexpr (kQinRegs) { return tiled_mma_qkr.get_slice(0).partition_fragment_B(local_tile(sKz, make_shape(Int<CW>{}, Int<kHeadDim>{}), make_coord(_, _0{}))); }
        else { return wg_mma_qk.partition_fragment_B(local_tile(sKz, make_shape(Int<CW>{}, Int<kHeadDim>{}), make_coord(_, _0{}))); }
    };
    auto mk_V = [&](int zoff) {
        Tensor sVz = make_tensor(make_smem_ptr(shared.smem_v.data() + cwg * T::kStageElemsV + zoff), typename T::SmemLayoutVt{});
        return wg_mma_pv.partition_fragment_B(local_tile(sVz, make_shape(Int<kHeadDim>{}, Int<CW>{}), make_coord(_0{}, _)));
    };
    using OpK = decltype(mk_K(0)); using OpV = decltype(mk_V(0));

    Tensor cO = make_identity_tensor(make_shape(_64{}, Int<kHeadDim>{}));
    Tensor tOcO = thr_mma_pv.partition_C(cO);
    Tensor tOcO_rc = make_tensor(tOcO.data(), flash::convert_layout_acc_rowcol(tOcO.layout()));
    using AccC = decltype(partition_fragment_C(tiled_mma_qk, make_shape(_64{}, Int<CW>{})));
    using AccO = decltype(partition_fragment_C(tiled_mma_pv, make_shape(_64{}, Int<kHeadDim>{})));
    using AccL = decltype(partition_fragment_C(tiled_mma_l, make_shape(_64{}, _8{})));
    static_assert(decltype(size(AccC{}))::value == 16 && decltype(size(AccO{}))::value == 16 && decltype(size(AccL{}))::value == 4);
    constexpr int kNRows = 2, kNC = CW / 4, kNKB = CW / 16;
    constexpr int kNColsO = kHeadDim / 4;
    AccO acc_o[2];  // Output per 64-query half.
    AccL acc_l[2];  // Row sums per q half.
    AccC accC[4];  // Score accumulators for the key chunks in flight.
    auto p_proto = make_tensor_like<Element>(make_tensor(accC[0].data(), flash::convert_layout_acc_Aregs<typename T::TiledMmaPV>(accC[0].layout())));
    decltype(p_proto) PCb[2];  // Double-buffered attention weights (P) in bf16.
    static_assert(decltype(size<2>(p_proto))::value == kNKB);
    float nm[2][kNRows];  // Exponent offset per (half, accumulator row), in log2 units.
    int const kind = (kind3 >> (2 * cwg)) & 3;
    constexpr bool kMaskInKernel = kMaskInKernelC;
    bool const irregular = ((kind & 1) != 0) && kMaskInKernel, ragged = (kind == 3) || kLockstep, uniform = kind == 2;
    // If true, this tile goes on the fix list.
    bool bad = (((kind & 1) != 0) && !kMaskInKernel) || (!kSafe && params.force_fix != 0);
    // maskrow[x] is the 32-bit mask of keys 32x to 32x + 31, counted from this row's first tile.
    uint32_t const* maskrow = irregular ? params.maskw + ((int64_t)b * params.N + min(i0 + cwg, params.N - 1)) * params.wpr + kc0 + 4 * jb_w : nullptr;
    int const jf01 = ragged ? (1 << 28) : (f_w - kc0) / 4 - jb_w;
    auto word_tiles = [&](int p2) __attribute__((always_inline)) -> uint32_t {
        return uint32_t(p2 <= jf01 || p2 == n_w - 1) | (uint32_t(p2 + 1 <= jf01 || p2 + 1 == n_w - 1) << 1) | (uint32_t(p2 + 2 <= jf01 || p2 + 2 == n_w - 1) << 2);
    };
    uint32_t wt = word_tiles(0);
    bool const lead0 = warp_leader; bool lead1 = warp_leader, lead2 = warp_leader;
    int const g_from = (kSafe || ragged) ? 0 : max((n_w - 2) >> 1, 0);
    clear(acc_o[0]); clear(acc_o[1]); clear(acc_l[0]); clear(acc_l[1]);
    warpgroup_fence_operand(acc_o[0]); warpgroup_fence_operand(acc_o[1]); warpgroup_fence_operand(acc_l[0]); warpgroup_fence_operand(acc_l[1]);

    float const* bias_thread = shared.smem_bias.data() + t128 * 4;
    auto check_chunk = [&](AccC const& acc, int c, int hh) __attribute__((always_inline)) {
        int bad_ = 0;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            float const volatile* pv_ = reinterpret_cast<float const volatile*>(bias_thread + c * T::kSlotElems + (hh * 4 + u) * 512);
            #pragma unroll
            for (int x = 0; x < 4; ++x) { bad_ |= (__float_as_uint(pv_[x]) != __float_as_uint(acc(4 * u + x))); }
        }
        if (bad_) { atomicAdd(params.fix_total + 1, 1); }
    };
    auto init_chunk = [&](AccC& acc, auto cc, auto hc) __attribute__((always_inline)) {
        constexpr int c = decltype(cc)::value, hh = decltype(hc)::value;
        if constexpr (kNoBias) {
            #pragma unroll
            for (int v = 0; v < 16; ++v) { acc(v) = 0.f; }
        } else {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                float4 const f4 = *reinterpret_cast<float4 const*>(bias_thread + c * T::kSlotElems + (hh * 4 + u) * 512);
                acc(4 * u + 0) = f4.x; acc(4 * u + 1) = f4.y; acc(4 * u + 2) = f4.z; acc(4 * u + 3) = f4.w;
            }
        }
    };
    auto issue_qk = [&](AccC& acc, OpK const& tK, auto hc, auto cc, auto stc) __attribute__((always_inline)) {
        constexpr int hh = decltype(hc)::value, c = decltype(cc)::value, st = decltype(stc)::value;
        warpgroup_fence_operand(acc);
        warpgroup_arrive();
        if constexpr (kQinRegs) {
            tiled_mma_qkr.accumulate_ = GMMA::ScaleOut::One;
            auto& tQr = *((hh == 0) ? &tQr0 : &tQr1);
            #pragma unroll
            for (int kb = 0; kb < 2; ++kb) { cute::gemm(tiled_mma_qkr, tQr(_, _, kb), tK(_, _, kb, c, st), acc); }
        } else {
            tiled_mma_qk.accumulate_ = GMMA::ScaleOut::One;
            #pragma unroll
            for (int kb = 0; kb < 2; ++kb) { cute::gemm(tiled_mma_qk, tQ(_, _, kb, hh, cwg), tK(_, _, kb, c, st), acc); }
        }
        warpgroup_commit_batch();
    };
    auto issue_pv = [&](decltype(p_proto)& tP, OpV const& tV, auto hc, auto cc, auto stc) __attribute__((always_inline)) {
        constexpr int hh = decltype(hc)::value, c = decltype(cc)::value, st = decltype(stc)::value;
        warpgroup_fence_operand(tP);
        warpgroup_arrive();
        tiled_mma_pv.accumulate_ = GMMA::ScaleOut::One; tiled_mma_l.accumulate_ = GMMA::ScaleOut::One;
        #pragma unroll
        for (int kb = 0; kb < kNKB; ++kb) { cute::gemm(tiled_mma_pv, tP(_, _, kb), tV(_, _, kb, c, st), acc_o[hh]); }
        #pragma unroll
        for (int kb = 0; kb < kNKB; ++kb) { cute::gemm(tiled_mma_l, tP(_, _, kb), tOnes(_, _, kb), acc_l[hh]); }
        warpgroup_commit_batch();
    };
    auto pack_chunk = [&](AccC& acc, decltype(p_proto)& tP) __attribute__((always_inline)) {
        auto dst32 = recast<uint32_t>(tP);
        #pragma unroll
        for (int pr = 0; pr < CW / 4; ++pr) {
            if constexpr (kPrmtPack) {
                uint32_t u; asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(u) : "r"(__float_as_uint(acc(2 * pr))), "r"(__float_as_uint(acc(2 * pr + 1))));
                dst32(pr) = u;
            } else {
                __nv_bfloat162 const h2 = __floats2bfloat162_rn(acc(2 * pr), acc(2 * pr + 1));
                dst32(pr) = reinterpret_cast<uint32_t const&>(h2);
            }
        }
    };
    auto chunk_rowmax = [&](AccC& a, int mi) __attribute__((always_inline)) {
        Tensor s0 = make_tensor(a.data(), flash::convert_layout_acc_rowcol(a.layout()));
        float mx = s0(mi, 0);
        #pragma unroll
        for (int ni = 1; ni < kNC; ++ni) { mx = max(mx, s0(mi, ni)); }
        mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        return max(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    };
    // Without a running max, leave headroom for logits above the first chunk's max.
    constexpr float kShift = kSafe ? 0.f : 64.f;
    uint32_t seeded = 0;
    bool need_seed = true;
    #pragma unroll
    for (int hh = 0; hh < 2; ++hh) { nm[hh][0] = 0.f; nm[hh][1] = 0.f; }
    auto prep_chunk = [&](AccC& acc, int hh, int kc, bool words, auto seedc) __attribute__((always_inline)) {
        constexpr bool kSeedHere = decltype(seedc)::value;
        Tensor s_rc = make_tensor(acc.data(), flash::convert_layout_acc_rowcol(acc.layout()));
        if (words) {
            uint32_t const word = maskrow[kc] >> (2 * (t128 % 4));
            #pragma unroll
            for (int ni = 0; ni < kNC; ++ni) {
                bool const keep = (word >> (8 * (ni >> 1) + (ni & 1))) & 1u;
                #pragma unroll
                for (int mi = 0; mi < kNRows; ++mi) { s_rc(mi, ni) = keep ? s_rc(mi, ni) : -INFINITY; }
            }
        }
        if constexpr (kSeedHere) {
        if (need_seed) {
            #pragma unroll
            for (int mi = 0; mi < kNRows; ++mi) {
                float const mx = chunk_rowmax(acc, mi);
                uint32_t const bit = 1u << (2 * hh + mi);
                if (!(seeded & bit) && mx > -INFINITY) { nm[hh][mi] = -(mx * c_l2) - kShift; seeded |= bit; }
            }
            need_seed = __any_sync(0xffffffffu, seeded != 0xfu);
        }
        }
    };
    // Compute 2^(acc * c_l2 + nm) in place.
    auto exp_chunk = [&](AccC& acc, int hh, int kc, bool words, auto seedc) __attribute__((always_inline)) {
        Tensor s_rc = make_tensor(acc.data(), flash::convert_layout_acc_rowcol(acc.layout()));
        prep_chunk(acc, hh, kc, words, seedc);
        if constexpr (kSafe) {
            // All wgmmas that write this half's O and l must finish before rescaling.
            Tensor o_rc = make_tensor(acc_o[hh].data(), flash::convert_layout_acc_rowcol(acc_o[hh].layout()));
            Tensor l_rc = make_tensor(acc_l[hh].data(), flash::convert_layout_acc_rowcol(acc_l[hh].layout()));
            #pragma unroll
            for (int mi = 0; mi < kNRows; ++mi) {
                float const cand = -(chunk_rowmax(acc, mi) * c_l2);
                if (cand < nm[hh][mi]) {  // Max grew: rescale O and l.
                    float const f = ex2_approx(cand - nm[hh][mi]);
                    #pragma unroll
                    for (int ni = 0; ni < kNColsO; ++ni) { o_rc(mi, ni) *= f; }
                    l_rc(mi, 0) *= f; l_rc(mi, 1) *= f;
                    nm[hh][mi] = cand;
                }
            }
        }
        #pragma unroll
        for (int mi = 0; mi < kNRows; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < kNC; ++ni) { s_rc(mi, ni) = ex2_approx(fmaf(s_rc(mi, ni), c_l2, nm[hh][mi])); }
        }
        warpgroup_fence_operand(acc);
    };
    constexpr uint32_t kRingBar0 = uint32_t(cutlass::arch::ReservedNamedBarriers::FirstUserBarrier);
    auto ring_wait = [&]() __attribute__((always_inline)) { if constexpr (kRing) { cutlass::arch::NamedBarrier::sync(256, kRingBar0 + cwg); } };
    auto ring_pass = [&]() __attribute__((always_inline)) { if constexpr (kRing) { cutlass::arch::NamedBarrier::arrive(256, kRingBar0 + (cwg == R - 1 ? 0 : cwg + 1)); } };
    if constexpr (kRing) { if (cwg == R - 1) { cutlass::arch::NamedBarrier::arrive(256, kRingBar0); } }
    // Rescale the accumulators by a power of two when a row sum leaves [2^-84, 2^-44].
    auto l_check = [&](AccC& pend, int h_pend) __attribute__((always_inline)) {
        if constexpr (!kSafe) {
        constexpr uint32_t kLo = uint32_t(127 - 84) << 23, kWidth = (uint32_t(127 - 44) << 23) - kLo;
        #pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            warpgroup_fence_operand(acc_o[hh]); warpgroup_fence_operand(acc_l[hh]);
            Tensor o_rc = make_tensor(acc_o[hh].data(), flash::convert_layout_acc_rowcol(acc_o[hh].layout()));
            Tensor l_rc = make_tensor(acc_l[hh].data(), flash::convert_layout_acc_rowcol(acc_l[hh].layout()));
            bool out = false;
            #pragma unroll
            for (int mi = 0; mi < kNRows; ++mi) { out |= (__float_as_uint(l_rc(mi, 0)) - kLo) > kWidth; }
            if (__any_sync(0xffffffffu, out)) {
                Tensor p_rc = make_tensor(pend.data(), flash::convert_layout_acc_rowcol(pend.layout()));
                #pragma unroll
                for (int mi = 0; mi < kNRows; ++mi) {
                    uint32_t const lb = __float_as_uint(l_rc(mi, 0));
                    bool const o_ = (lb - kLo) > kWidth;
                    int k = int((lb >> 23) & 0xffu) - 127 + 64;
                    k = o_ ? min(max(k, -126), 126) : 0;
                    float const f = __uint_as_float(uint32_t(127 - k) << 23);
                    nm[hh][mi] -= float(k);
                    #pragma unroll
                    for (int ni = 0; ni < kNColsO; ++ni) { o_rc(mi, ni) *= f; }
                    l_rc(mi, 0) *= f; l_rc(mi, 1) *= f;
                    if (hh == h_pend) {
                        #pragma unroll
                        for (int ni = 0; ni < kNC; ++ni) { p_rc(mi, ni) *= f; }
                    }
                }
            }
            warpgroup_fence_operand(acc_o[hh]); warpgroup_fence_operand(acc_l[hh]);
        }
        }
    };
    // An mbarrier arrive does not wait for pending ld.shared, so the producer fences before it refills a bias slot.
    // By default, release with a plain arrive after issuing the QK wgmma, which waits for the bias loads.
    constexpr bool kLateRel = (T::kFlags & 8192) == 0;
    auto bias_release_by = [&](int c, bool leader, uint32_t dep) __attribute__((always_inline)) {
        asm volatile("" ::: "memory"); __syncwarp();
        if constexpr (CR > 1) { pipe_b.release2(c, leader, peer_rank); (void)dep; }
        else if constexpr (kLateRel) { pipe_b.release(c, leader); (void)dep; }
        else { pipe_b.release_dep(c, leader, dep, params.zero); }
    };
    auto bias_release = [&](int c, uint32_t dep) __attribute__((always_inline)) { bias_release_by(c, warp_leader, dep); };
    auto dep_of = [&](AccC const& a) __attribute__((always_inline)) {
        return __float_as_uint(a(0)) | __float_as_uint(a(4)) | __float_as_uint(a(8)) | __float_as_uint(a(12));
    };

    // `body` advances the pipeline by one chunk (64 queries by 32 keys). `kGen` enables per-row masks.
    bool kv_tok = true;  // Whether the next K/V stage is known to be ready.
    auto body = [&](auto ddc, auto genc, int p, uint32_t pp, OpK const& tK, OpV const& tV) __attribute__((always_inline)) {
        constexpr bool kGen = decltype(genc)::value;
        constexpr int dd = decltype(ddc)::value, e = dd + 2;
        constexpr int hh = e & 1;
        constexpr int e2 = e + (kQK1 ? 1 : 2), h2 = e2 & 1, c2 = (e2 >> 1) & 3, t2 = e2 >> 3;
        constexpr int e3 = e + 3, h3 = e3 & 1, c3 = (e3 >> 1) & 3, t3 = e3 >> 3;
        constexpr int ep = e - 1, hp = ep & 1, cp = (ep >> 1) & 3, tp = ep >> 3;
        constexpr int bq = e & 3, bn = e2 & 3, bp = (e - 1) & 3, pb = (e - 1) & 1;
        int const k = 16 * p + e;
        stamp(k, 0);
        if constexpr (kSafe) { warpgroup_wait<0>(); warpgroup_fence_operand(acc_o[0]); warpgroup_fence_operand(acc_o[1]); warpgroup_fence_operand(acc_l[0]); warpgroup_fence_operand(acc_l[1]); }
        else if constexpr (dd != 0) { warpgroup_wait<kQK1 ? 1 : 2>(); }
        constexpr bool kEarlyRel = (T::kFlags & 8192) != 0;
        warpgroup_fence_operand(accC[bq]); warpgroup_fence_operand(PCb[pb]);
        if constexpr (kEarlyRel) { warpgroup_fence_operand(accC[bn]); }
        int const j2 = 2 * p + t2, j3 = 2 * p + t3;
        bool const rel2 = j2 < n_w && (kRelAlways || !kReplay || kReplayOps || j2 < 1);
        bool const leadk2 = (t2 == 0) ? lead0 : ((t2 == 1) ? lead1 : lead2);
        auto release2 = [&](uint32_t dep) __attribute__((always_inline)) {
            if constexpr (kRelAlways) { bias_release_by(e2 & 7, leadk2, dep); } else { if (rel2) { bias_release(e2 & 7, dep); } }
        };
        uint32_t const dep2 = dep_of(accC[bn]);
        if constexpr (kCheckB) { if (rel2) { check_chunk(accC[bn], c2, h2); } }
        if constexpr (kEarlyRel) { release2(dep2); }
        bool const need_b3 = (h3 == 0) && !kNoWait && j3 < n_w && (!kReplay || kReplayOps || j3 < 1);
        bool const need_kv3 = ((e3 & 7) == 0) && !kNoWait && j3 < n_w && (!kReplay || kReplayOps || j3 < 2);
        uint32_t const bph3 = kReplayOps ? 0u : uint32_t(t3 & 1);
        uint32_t const kvph3 = kReplayOps ? 0u : ((t3 == 2) ? (pp ^ 1u) : pp);
        bool b3_ready = !kNoProbe, kv3_ready = !kNoProbe;
        if constexpr (h3 == 0 && !kNoProbe) { if (need_b3) { b3_ready = pipe_b.test_full(c3, bph3); } }
        if constexpr ((e3 & 7) == 0 && !kNoProbe) { if (need_kv3) { kv3_ready = pipe_kv.test_full(kv0 + (t3 & 1) * R, kvph3); } }
        stamp(k, 1);
        if (!kReplay || kReplayOps) {
            // Release each V tile only after its last PV has finished.
            if constexpr (dd == 0) { if (p > 0) { pipe_kv.release(kv0 + R, warp_leader); } }
            if constexpr (dd == 8) { pipe_kv.release(kv0, warp_leader); }
            // Release each K tile only after its last QK has finished.
            if constexpr (dd == 5) { pipe_k.release(kv0, warp_leader); }
            if constexpr (dd == 13) { pipe_k.release(kv0 + R, warp_leader); }
        }
        if constexpr ((e2 & 7) == 0) { if (!kv_tok && !kNoWait && j2 < n_w && (!kReplay || kReplayOps || j2 < 2)) { pipe_kv.wait_full(kv0 + (t2 & 1) * R, kReplayOps ? 0u : ((t2 == 2) ? (pp ^ 1u) : pp)); } }
        stamp(k, 2);
        // Issue QK for an upcoming chunk. Results past the last tile are unused.
        issue_qk(accC[bn], tK, Int<h2>{}, Int<c2>{}, Int<(t2 & 1) * R>{});
        // Release the bias half-slot of the chunk whose QK was just issued.
        if constexpr (!kEarlyRel) { release2(dep2); }
        ring_wait();
        stamp(k, 3);
        exp_chunk(accC[bq], hh, 4 * (2 * p + (e >> 3)) + ((e >> 1) & 3), kGen && irregular && (kSafe || ((wt >> (e >> 3)) & 1u)), cute::bool_constant<kSafe>{});
        ring_pass();
        stamp(k, 4);
        pack_chunk(accC[bp], PCb[pb]);
        issue_pv(PCb[pb], tV, Int<hp>{}, Int<cp>{}, Int<(tp & 1) * R>{});
        stamp(k, 5);
        if constexpr (h3 == 0) { if (need_b3 && !b3_ready) { pipe_b.wait_full(c3, bph3); } }
        init_chunk(accC[bp], Int<c3>{}, Int<h3>{});
        if constexpr ((e3 & 7) == 0 && !kNoProbe) { if (need_kv3 && !kv3_ready) { kv3_ready = pipe_kv.test_full(kv0 + (t3 & 1) * R, kvph3); } }
        if constexpr (!kNoProbe) { kv_tok = kv3_ready; }
        stamp(k, 6);
    };
    // Wait for all pending wgmmas. accC[bufc] holds the chunk that still needs PV.
    auto drain = [&](auto bufc) __attribute__((always_inline)) {
        warpgroup_wait<0>();
        warpgroup_fence_operand(acc_o[0]); warpgroup_fence_operand(acc_o[1]); warpgroup_fence_operand(acc_l[0]); warpgroup_fence_operand(acc_l[1]);
        warpgroup_fence_operand(accC[0]); warpgroup_fence_operand(accC[1]); warpgroup_fence_operand(accC[2]); warpgroup_fence_operand(accC[3]);
        warpgroup_fence_operand(PCb[0]); warpgroup_fence_operand(PCb[1]);
        l_check(accC[decltype(bufc)::value], 1);
        if constexpr (kSyncPeriod) { cutlass::arch::NamedBarrier::sync(T::kNumMmaThreads, kRingBar0 + 3); }
    };

    if constexpr (T::kW) {
    OpK const tK0 = mk_K(0); OpV const tV0 = mk_V(0);
    // Issue the next chunk's QK and, optionally, the previous chunk's PV as one wgmma group.
    auto issue_group = [&](auto with_pv, AccC& accq, OpK const& tK, auto h1c, auto c1c, auto st1c, decltype(p_proto)& tP, OpV const& tV, auto hpc, auto cpc, auto stpc) __attribute__((always_inline)) {
        constexpr bool kPV = decltype(with_pv)::value;
        constexpr int h1 = decltype(h1c)::value, c1 = decltype(c1c)::value, st1 = decltype(st1c)::value;
        constexpr int hp = decltype(hpc)::value, cp = decltype(cpc)::value, stp = decltype(stpc)::value;
        warpgroup_fence_operand(accq);
        if constexpr (kPV) { warpgroup_fence_operand(tP); }
        warpgroup_arrive();
        if constexpr (kQinRegs) {
            tiled_mma_qkr.accumulate_ = GMMA::ScaleOut::One;
            auto& tQr = *((h1 == 0) ? &tQr0 : &tQr1);
            #pragma unroll
            for (int kb = 0; kb < 2; ++kb) { cute::gemm(tiled_mma_qkr, tQr(_, _, kb), tK(_, _, kb, c1, st1), accq); }
        } else {
            tiled_mma_qk.accumulate_ = GMMA::ScaleOut::One;
            #pragma unroll
            for (int kb = 0; kb < 2; ++kb) { cute::gemm(tiled_mma_qk, tQ(_, _, kb, h1, cwg), tK(_, _, kb, c1, st1), accq); }
        }
        if constexpr (kPV) {
            tiled_mma_pv.accumulate_ = GMMA::ScaleOut::One; tiled_mma_l.accumulate_ = GMMA::ScaleOut::One;
            #pragma unroll
            for (int kb = 0; kb < kNKB; ++kb) { cute::gemm(tiled_mma_pv, tP(_, _, kb), tV(_, _, kb, cp, stp), acc_o[hp]); }
            #pragma unroll
            for (int kb = 0; kb < kNKB; ++kb) { cute::gemm(tiled_mma_l, tP(_, _, kb), tOnes(_, _, kb), acc_l[hp]); }
        }
        warpgroup_commit_batch();
    };
    // The `kW` variant of `body`, with two score buffers instead of four.
    auto bodyW = [&](auto ddc, int p, uint32_t pp, OpK const& tK, OpV const& tV) __attribute__((always_inline)) {
        constexpr int dd = decltype(ddc)::value, e = dd + 2, hh = e & 1, c = (e >> 1) & 3, t = e >> 3;
        constexpr int e1 = e + 1, h1 = e1 & 1, c1 = (e1 >> 1) & 3, t1 = e1 >> 3;
        constexpr int e2 = e + 2, h2 = e2 & 1, c2 = (e2 >> 1) & 3, t2 = e2 >> 3;
        constexpr int ep = e - 1, hp = ep & 1, cp = (ep >> 1) & 3, tp = ep >> 3;
        constexpr int bq = e & 1, bn = e1 & 1;
        int const k = 16 * p + e;
        stamp(k, 0);
        if constexpr (dd != 0) { warpgroup_wait<0>(); }
        warpgroup_fence_operand(acc_o[0]); warpgroup_fence_operand(acc_o[1]); warpgroup_fence_operand(acc_l[0]); warpgroup_fence_operand(acc_l[1]);
        warpgroup_fence_operand(accC[bq]); warpgroup_fence_operand(accC[bn]); warpgroup_fence_operand(PCb[0]); warpgroup_fence_operand(PCb[1]);
        if (!kReplay || kReplayOps) {
            if constexpr (e == 9) { pipe_kv.release(kv0, warp_leader); }
            if constexpr (e == 17) { pipe_kv.release(kv0 + R, warp_leader); }
            if constexpr (e == 7) { pipe_k.release(kv0, warp_leader); }
            if constexpr (e == 15) { pipe_k.release(kv0 + R, warp_leader); }
        }
        int const j1 = 2 * p + t1, j2 = 2 * p + t2;
        if constexpr ((e1 & 7) == 0) { if (!kNoWait && j1 < n_w && (!kReplay || kReplayOps || j1 < 2)) { pipe_kv.wait_full(kv0 + (t1 & 1) * R, kReplayOps ? 0u : ((t1 == 2) ? (pp ^ 1u) : pp)); } }
        stamp(k, 1);
        uint32_t const dep1 = dep_of(accC[bn]);
        issue_group(cute::bool_constant<dd != 0>{}, accC[bn], tK, Int<h1>{}, Int<c1>{}, Int<(t1 & 1) * R>{}, PCb[hp], tV, Int<hp>{}, Int<cp>{}, Int<(tp & 1) * R>{});
        if constexpr (kRelAlways) { bias_release_by(e1 & 7, warp_leader && j1 < n_w, dep1); } else { if (j1 < n_w) { bias_release(e1 & 7, dep1); } }
        warpgroup_fence_operand(accC[bq]);
        stamp(k, 2);
        ring_wait();
        exp_chunk(accC[bq], hh, 4 * (2 * p + t) + c, irregular, cute::bool_constant<kSafe>{});
        ring_pass();
        stamp(k, 3);
        pack_chunk(accC[bq], PCb[bq]);
        stamp(k, 4);
        if constexpr (h2 == 0) { if (!kNoWait && j2 < n_w && (!kReplay || kReplayOps || j2 < 1)) { pipe_b.wait_full(c2, kReplayOps ? 0u : uint32_t(j2 & 1)); } }
        init_chunk(accC[bq], Int<c2>{}, Int<h2>{});
        stamp(k, 5);
    };
    // Issue PV for the last exponentiated chunk and retire all pending wgmma.
    auto drainW = [&](auto cc, auto stc) __attribute__((always_inline)) {
        constexpr int cl = decltype(cc)::value, stl = decltype(stc)::value;
        warpgroup_fence_operand(PCb[1]);
        warpgroup_arrive();
        tiled_mma_pv.accumulate_ = GMMA::ScaleOut::One; tiled_mma_l.accumulate_ = GMMA::ScaleOut::One;
        #pragma unroll
        for (int kb = 0; kb < kNKB; ++kb) { cute::gemm(tiled_mma_pv, PCb[1](_, _, kb), tV0(_, _, kb, cl, stl), acc_o[1]); }
        #pragma unroll
        for (int kb = 0; kb < kNKB; ++kb) { cute::gemm(tiled_mma_l, PCb[1](_, _, kb), tOnes(_, _, kb), acc_l[1]); }
        warpgroup_commit_batch();
        warpgroup_wait<0>();
        warpgroup_fence_operand(acc_o[0]); warpgroup_fence_operand(acc_o[1]); warpgroup_fence_operand(acc_l[0]); warpgroup_fence_operand(acc_l[1]);
        warpgroup_fence_operand(accC[0]); warpgroup_fence_operand(accC[1]); warpgroup_fence_operand(PCb[0]); warpgroup_fence_operand(PCb[1]);
        l_check(accC[0], -1);  // Pass -1 because no chunk still needs PV.
        if constexpr (kSyncPeriod) { cutlass::arch::NamedBarrier::sync(T::kNumMmaThreads, kRingBar0 + 3); }
    };
    shared.barrier_q.wait(0); asm volatile("" ::: "memory");
    load_q_regs();
    if constexpr (kQinRegs) { warpgroup_fence_operand(tQr0); warpgroup_fence_operand(tQr1); }
    pipe_kv.wait_full(kv0, 0);
    pipe_b.wait_full(0, 0);
    init_chunk(accC[0], _0{}, _0{}); init_chunk(accC[1], _0{}, _1{});
    uint32_t const dep0 = dep_of(accC[0]), dep1p = dep_of(accC[1]);
    issue_qk(accC[0], tK0, _0{}, _0{}, _0{}); issue_qk(accC[1], tK0, _1{}, _0{}, _0{});
    bias_release(0, dep0); bias_release(1, dep1p);
    warpgroup_wait<0>();
    warpgroup_fence_operand(accC[0]); warpgroup_fence_operand(accC[1]);
    stamp(0, 2);
    ring_wait(); exp_chunk(accC[0], 0, 0, irregular, cute::true_type{}); ring_pass();
    pack_chunk(accC[0], PCb[0]);
    issue_pv(PCb[0], tV0, _0{}, _0{}, _0{});
    pipe_b.wait_full(1, 0);
    init_chunk(accC[0], _1{}, _0{});
    ring_wait(); exp_chunk(accC[1], 1, 0, irregular, cute::true_type{}); ring_pass();
    pack_chunk(accC[1], PCb[1]);
    issue_pv(PCb[1], tV0, _1{}, _0{}, _0{});
    uint32_t const dep2p = dep_of(accC[0]);
    issue_qk(accC[0], tK0, _0{}, _1{}, _0{});
    bias_release(2, dep2p);
    init_chunk(accC[1], _1{}, _1{});
    stamp(0, 3);
    warpgroup_wait<0>();
    // Send the tile to the fix list if a row has no finite logit in its first key chunk.
    if constexpr (!kSafe) { bad |= need_seed && (seeded != 0xfu); }
    cutlass::arch::NamedBarrier::sync(T::kNumMmaThreads, kRingBar0 + 3);
    if constexpr (kStagger > 0) { long long const t0_ = clock64(); while (clock64() - t0_ < (long long)cwg * kStagger) { } }
    warpgroup_fence_operand(accC[0]); warpgroup_fence_operand(accC[1]); warpgroup_fence_operand(PCb[0]); warpgroup_fence_operand(PCb[1]);
    warpgroup_fence_operand(acc_o[0]); warpgroup_fence_operand(acc_o[1]); warpgroup_fence_operand(acc_l[0]); warpgroup_fence_operand(acc_l[1]);

    // Main loop, up to 16 chunks per iteration.
    int p = 0; uint32_t pp = 0;
    #pragma unroll 1
    for (;; ++p, pp ^= 1u) {
        int const zo = params.zero * p;
        OpK const tK = mk_K(zo); OpV const tV = mk_V(zo);
        bodyW(Int<0>{}, p, pp, tK, tV);  bodyW(Int<1>{}, p, pp, tK, tV);  bodyW(Int<2>{}, p, pp, tK, tV);
        bodyW(Int<3>{}, p, pp, tK, tV);  bodyW(Int<4>{}, p, pp, tK, tV);  bodyW(Int<5>{}, p, pp, tK, tV);
        if (2 * p + 1 == n_w) { drainW(_3{}, _0{}); break; }
        bodyW(Int<6>{}, p, pp, tK, tV);  bodyW(Int<7>{}, p, pp, tK, tV);  bodyW(Int<8>{}, p, pp, tK, tV);  bodyW(Int<9>{}, p, pp, tK, tV);
        bodyW(Int<10>{}, p, pp, tK, tV); bodyW(Int<11>{}, p, pp, tK, tV); bodyW(Int<12>{}, p, pp, tK, tV); bodyW(Int<13>{}, p, pp, tK, tV);
        if (2 * p + 2 == n_w) { drainW(_3{}, Int<R>{}); break; }
        bodyW(Int<14>{}, p, pp, tK, tV); bodyW(Int<15>{}, p, pp, tK, tV);
        drainW(_0{}, _0{});
    }
    if (!kReplay) { pipe_kv.release(kv0 + ((n_w - 1) & 1) * R, warp_leader); }
    } else {
    OpK const tK0 = mk_K(0); OpV const tV0 = mk_V(0);
    shared.barrier_q.wait(0); asm volatile("" ::: "memory");
    load_q_regs();
    if constexpr (kQinRegs) { warpgroup_fence_operand(tQr0); warpgroup_fence_operand(tQr1); }
    // Release the bias slots of a tile this row skips. Wait for each fill first so the arrivals
    // count toward the right phase.
    auto follow_tile = [&](uint32_t ph) __attribute__((always_inline)) {
        #pragma unroll 1
        for (int c = 0; c < T::kSlotsB; ++c) {
            pipe_b.wait_full(c, ph); asm volatile("" ::: "memory");
            bias_release(2 * c, 0u); bias_release(2 * c + 1, 0u);
        }
    };
    bool const lead_follow = (jb_[0] | jb_[1] | jb_[2]) != 0;
    // If any row skips leading tiles, sync here instead of just before the main loop, since that
    // row depends on the other rows' progress.
    if (lead_follow) {
        cutlass::arch::NamedBarrier::sync(T::kNumMmaThreads, kRingBar0 + 3);
        #pragma unroll 1
        for (int j = 0; j < jb_w; ++j) { follow_tile(uint32_t(j & 1)); }
    }
    pipe_kv.wait_full(kv0, 0);
    pipe_b.wait_full(0, 0);
    init_chunk(accC[0], _0{}, _0{}); init_chunk(accC[1], _0{}, _1{});
    uint32_t const dep0 = dep_of(accC[0]), dep1 = dep_of(accC[1]);
    issue_qk(accC[0], tK0, _0{}, _0{}, _0{}); issue_qk(accC[1], tK0, _1{}, _0{}, _0{});
    bias_release(0, dep0); bias_release(1, dep1);
    warpgroup_wait<0>();
    warpgroup_fence_operand(accC[0]); warpgroup_fence_operand(accC[1]);
    pipe_b.wait_full(1, 0);
    init_chunk(accC[2], _1{}, _0{}); init_chunk(accC[3], _1{}, _1{});
    uint32_t const dep2p = dep_of(accC[2]), dep3p = dep_of(accC[3]);
    issue_qk(accC[2], tK0, _0{}, _1{}, _0{});
    if constexpr (!kQK1) { issue_qk(accC[3], tK0, _1{}, _1{}, _0{}); bias_release(2, dep2p); bias_release(3, dep3p); }
    else { bias_release(2, dep2p); (void)dep3p; }
    stamp(0, 2);
    ring_wait(); exp_chunk(accC[0], 0, 0, irregular, cute::true_type{}); ring_pass();
    pack_chunk(accC[0], PCb[0]);
    issue_pv(PCb[0], tV0, _0{}, _0{}, _0{});
    ring_wait(); exp_chunk(accC[1], 1, 0, irregular, cute::true_type{}); ring_pass();
    pipe_b.wait_full(2, 0);
    init_chunk(accC[0], _2{}, _0{});
    kv_tok = false;
    stamp(0, 3);
    warpgroup_wait<0>();
    // Recompute the tile if a row's first key chunk is fully masked.
    if constexpr (!kSafe) { bad |= need_seed && (seeded != 0xfu); }
    if (!lead_follow) { cutlass::arch::NamedBarrier::sync(T::kNumMmaThreads, kRingBar0 + 3); }
    if constexpr (kStagger > 0) { long long const t0_ = clock64(); while (clock64() - t0_ < (long long)cwg * kStagger) { } }
    warpgroup_fence_operand(accC[0]); warpgroup_fence_operand(accC[1]); warpgroup_fence_operand(accC[2]); warpgroup_fence_operand(accC[3]);
    warpgroup_fence_operand(PCb[0]); warpgroup_fence_operand(PCb[1]); warpgroup_fence_operand(acc_o[0]); warpgroup_fence_operand(acc_o[1]); warpgroup_fence_operand(acc_l[0]); warpgroup_fence_operand(acc_l[1]);

    auto period = [&](auto genc, int p, uint32_t pp) __attribute__((always_inline)) -> bool {
        constexpr bool kGen = decltype(genc)::value;
        int const zo = params.zero * p;
        OpK const tK = mk_K(zo); OpV const tV = mk_V(zo);
        // Chunks past this row's last tile must not release bias slots that other rows still use.
        lead1 = warp_leader && (2 * p + 1 < n_w); lead2 = warp_leader && (2 * p + 2 < n_w);
        if constexpr (kGen && !kSafe) { wt = word_tiles(2 * p); }
        body(Int<0>{}, genc, p, pp, tK, tV);  body(Int<1>{}, genc, p, pp, tK, tV);  body(Int<2>{}, genc, p, pp, tK, tV);
        body(Int<3>{}, genc, p, pp, tK, tV);  body(Int<4>{}, genc, p, pp, tK, tV);  body(Int<5>{}, genc, p, pp, tK, tV);
        if (2 * p + 1 == n_w) { drain(_3{}); return true; }
        body(Int<6>{}, genc, p, pp, tK, tV);  body(Int<7>{}, genc, p, pp, tK, tV);  body(Int<8>{}, genc, p, pp, tK, tV);  body(Int<9>{}, genc, p, pp, tK, tV);
        body(Int<10>{}, genc, p, pp, tK, tV); body(Int<11>{}, genc, p, pp, tK, tV); body(Int<12>{}, genc, p, pp, tK, tV); body(Int<13>{}, genc, p, pp, tK, tV);
        if (2 * p + 2 == n_w) { drain(_3{}); return true; }
        body(Int<14>{}, genc, p, pp, tK, tV); body(Int<15>{}, genc, p, pp, tK, tV);
        drain(_1{});
        return false;
    };
    constexpr bool kHasSteady = !kSafe, kHasGeneral = kMaskInKernel;
    int p = 0; uint32_t pp = 0;  // `pp` is the K/V barrier phase.
    #pragma unroll 1
    for (;; ++p, pp ^= 1u) {
        bool ended;
        if constexpr (kHasSteady && kHasGeneral) {
            if (irregular && (p == 0 || p >= g_from)) { ended = period(cute::true_type{}, p, pp); } else { ended = period(cute::false_type{}, p, pp); }
        } else if constexpr (kHasGeneral) { ended = period(cute::true_type{}, p, pp); }
        else { ended = period(cute::false_type{}, p, pp); }
        if (ended) { break; }
    }
    {
        auto finish = [&](auto setc) __attribute__((always_inline)) {
            constexpr int set = decltype(setc)::value;
            pack_chunk(accC[3], PCb[1]);
            issue_pv(PCb[1], tV0, _1{}, _3{}, Int<set * R>{});
            warpgroup_wait<0>();
            warpgroup_fence_operand(acc_o[0]); warpgroup_fence_operand(acc_o[1]); warpgroup_fence_operand(acc_l[0]); warpgroup_fence_operand(acc_l[1]);
            if (!kReplay) { pipe_kv.release(kv0 + set * R, warp_leader); }
        };
        if ((n_w - 1) & 1) { finish(_1{}); } else { finish(_0{}); }
    }
    // Keep releasing bias slots so rows that end later do not stall.
    #pragma unroll 1
    for (int t = 0; t < n_trail; ++t) { follow_tile(uint32_t((n_w + t) & 1)); }
    }

    // Epilogue: store O / l as bf16 and flag failed tiles.
    int const i = i0 + cwg;
    if (i < params.N) {
        Element* obase = params.out + (int64_t)b * params.so_b + (int64_t)i * params.so_n + (int64_t)h * params.so_h;
        #pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            Tensor o_rc = make_tensor(acc_o[hh].data(), flash::convert_layout_acc_rowcol(acc_o[hh].layout()));
            Tensor l_rc = make_tensor(acc_l[hh].data(), flash::convert_layout_acc_rowcol(acc_l[hh].layout()));
            #pragma unroll
            for (int mi = 0; mi < kNRows; ++mi) {
                float const l = l_rc(mi, 0);
                if constexpr (!kSafe && (T::kFlags & 2048) == 0) {
                    float chk = 0.f;
                    #pragma unroll
                    for (int ni = 0; ni < kNColsO; ++ni) { chk += o_rc(mi, ni); }
                    chk = l + chk * 0.f;  // NaN if any O value is inf or NaN.
                    int const qv = qtile * kBlockM + 64 * hh + get<0>(tOcO_rc(mi, _0{}));
                    if (qv < S && !uniform && !(chk > 7.888609e-31f && chk < 1.2676506e30f)) { bad = true; }   // Flag l outside (2^-100, 2^100), since fast math may flush 1 / l to zero.
                }
                float const inv = l > 0.f ? 1.f / l : 0.f;
                int const q = qtile * kBlockM + 64 * hh + get<0>(tOcO_rc(mi, _0{}));
                if (q < S) {
                    Element* orow = obase + (int64_t)q * params.so_s;
                    #pragma unroll
                    for (int ni = 0; ni < kNColsO; ni += 2) {
                        int const d = get<1>(tOcO_rc(mi, ni));
                        __nv_bfloat162 v2 = __floats2bfloat162_rn(o_rc(mi, ni) * inv, o_rc(mi, ni + 1) * inv);
                        *reinterpret_cast<__nv_bfloat162*>(orow + d) = v2;
                    }
                }
            }
        }
    }
    if constexpr (!kSafe && (T::kFlags & 2048) == 0) {
        if (__any_sync(0xffffffffu, bad)) { if (lane == 0) { atomicOr(&shared.bad, 1); } }
        cutlass::arch::NamedBarrier::sync(T::kNumMmaThreads, kRingBar0 + 3);
        if (thread_idx == 0 && shared.bad) {
            int const slot = atomicAdd(params.fix, 1);
            params.fix[1 + 3 * slot] = qtile; params.fix[2 + 3 * slot] = rg; params.fix[3 + 3 * slot] = bh;
        }
    }
    if constexpr (!kList) { break; }
    }  // End of consumer tile loop.
    }
    if constexpr (CR > 1) { cute::cluster_arrive(); cute::cluster_wait(); }
}

}  // namespace triattn_m1
