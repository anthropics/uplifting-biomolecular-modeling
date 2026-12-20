// Triangle attention forward kernel for sm_90a (inference).
//
// A producer warp issues TMA loads for the consumer warpgroups. Each CTA handles R rows (index i
// below) and reuses each bias tile across them.
//
//     out[b,i,h,q,:] = softmax(scale * q[b,i,h,q,:] . k[b,i,h,k,:] + bias[b,h,q,k], dim=k) @ v[b,i,h,k,:]
//
// Masked keys are excluded. Grid is (q-tiles, row groups, B*H).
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

#include "fa3_utils.h"

namespace triattn {

using namespace cute;

enum TileClass : uint8_t { kClean = 0, kMixed = 1, kSkip = 2 };

// TMA pipeline whose barriers are local to the CTA.
template <int Stages, int NumConsumerWG>
struct LocalPipe {
    using State = cutlass::PipelineState<Stages>;
    struct SharedStorage {
        cutlass::arch::ClusterTransactionBarrier full[Stages];
        cutlass::arch::ClusterBarrier empty[Stages];
    };
    SharedStorage& st;
    uint32_t tx_bytes;
    CUTLASS_DEVICE LocalPipe(SharedStorage& s, uint32_t tx) : st(s), tx_bytes(tx) {}
    CUTLASS_DEVICE static void init(SharedStorage& s, int extra_release = 0) {
        for (int i = 0; i < Stages; ++i) { s.full[i].init(1); s.empty[i].init(NumConsumerWG + extra_release); }
    }
    CUTLASS_DEVICE void producer_acquire(State const& state) {
        st.empty[state.index()].wait(state.phase());
        st.full[state.index()].arrive_and_expect_tx(tx_bytes);
    }
    CUTLASS_DEVICE uint64_t* producer_get_barrier(State const& state) { return reinterpret_cast<uint64_t*>(&st.full[state.index()]); }
    CUTLASS_DEVICE void producer_tail(State state) {
        for (int i = 0; i < Stages; ++i) { st.empty[state.index()].wait(state.phase()); ++state; }
    }
    CUTLASS_DEVICE void consumer_wait(State const& state) { st.full[state.index()].wait(state.phase()); }
    CUTLASS_DEVICE void consumer_release(State const& state, bool elected) { if (elected) { st.empty[state.index()].arrive(); } }
    CUTLASS_DEVICE static State producer_start() { return State{0, 1, 0}; }
    // Callers pass phase = u & 1 for the u-th use of a stage.
    CUTLASS_DEVICE void producer_wait_empty(int stage, uint32_t phase) { st.empty[stage].wait(phase ^ 1); }
    CUTLASS_DEVICE void producer_expect(int stage) { st.full[stage].arrive_and_expect_tx(tx_bytes); }
    CUTLASS_DEVICE void producer_skip(int stage) { st.full[stage].arrive(); }
    CUTLASS_DEVICE uint64_t* full_barrier(int stage) { return reinterpret_cast<uint64_t*>(&st.full[stage]); }
    CUTLASS_DEVICE void wait_full(int stage, uint32_t phase) { st.full[stage].wait(phase); }
    CUTLASS_DEVICE void spin_full(int stage, uint32_t phase) {
        uint32_t const addr = cute::cast_smem_ptr_to_uint(reinterpret_cast<uint64_t const*>(&st.full[stage]));
        uint32_t done = 0;
        do {
            asm volatile("{\n .reg .pred P1;\n mbarrier.test_wait.parity.shared::cta.b64 P1, [%1], %2;\n selp.u32 %0, 1, 0, P1;\n}" : "=r"(done) : "r"(addr), "r"(phase) : "memory");
        } while (!done);
    }
    CUTLASS_DEVICE void release(int stage, bool elected) { if (elected) { st.empty[stage].arrive(); } }
};

template <int Stages, int NumConsumerWG, int ClusterQ>
struct ClusterPipe {
    using Impl = cutlass::PipelineTmaAsync<Stages>;
    using State = cutlass::PipelineState<Stages>;
    using SharedStorage = typename Impl::SharedStorage;
    Impl impl;
    CUTLASS_DEVICE static typename Impl::Params make_params(uint32_t tx, bool producer_wg, bool leader) {
        typename Impl::Params p;
        p.transaction_bytes = tx;
        p.role = producer_wg ? Impl::ThreadCategory::Producer : Impl::ThreadCategory::Consumer;
        p.is_leader = leader;
        p.num_consumers = NumConsumerWG * cutlass::NumThreadsPerWarpGroup;
        p.num_producers = 1;
        return p;
    }
    CUTLASS_DEVICE ClusterPipe(SharedStorage& s, uint32_t tx, bool producer_wg, bool leader)
        : impl(s, make_params(tx, producer_wg, leader), Shape<Int<ClusterQ>, _1, _1>{}) {}
    CUTLASS_DEVICE void producer_acquire(State const& state) { impl.producer_acquire(state); }
    CUTLASS_DEVICE uint64_t* producer_get_barrier(State const& state) { return reinterpret_cast<uint64_t*>(impl.producer_get_barrier(state)); }
    CUTLASS_DEVICE void producer_tail(State state) { impl.producer_tail(state); }
    CUTLASS_DEVICE void consumer_wait(State const& state) { impl.consumer_wait(state); }
    CUTLASS_DEVICE void consumer_release(State const& state, bool) { impl.consumer_release(state); }
    CUTLASS_DEVICE static State producer_start() { return State{0, 1, 0}; }
};

template <int kHeadDim_, int kBlockN_, int kRows_, int kClusterQ_, int kStages_, typename Element_, bool kPingPong_ = false, int kPolyEvery_ = 0, int kDebug_ = 0, int kNumMmaWG_ = 2, int kRowsPerStep_ = (kNumMmaWG_ == 3 ? 1 : 2)>
struct Traits {
    using Element = Element_;
    // Debug flags. Values 2 and 32 skip masking or rescaling and give wrong results.
    static constexpr int kDebug = kDebug_;
    static constexpr bool kPingPong = kPingPong_;
    static constexpr int kPolyEvery = kPolyEvery_;
    static constexpr int kHeadDim = kHeadDim_, kBlockN = kBlockN_, R = kRows_, ClusterQ = kClusterQ_, kStages = kStages_;
    static constexpr int kNumMmaWG = kNumMmaWG_;
    static_assert(kNumMmaWG == 2 || kNumMmaWG == 3);
    static constexpr bool kSingleRow = kRowsPerStep_ == 1;
    static_assert(kRowsPerStep_ == 1 || kRowsPerStep_ == 2);
    static_assert(!(kNumMmaWG == 3 && kRowsPerStep_ == 2), "pair steps do not fit the 160-register budget of 3 consumer warpgroups");
    static constexpr int kBlockMwg = 64;
    static constexpr int kBlockM = kBlockMwg * kNumMmaWG;
    static constexpr int kNumMmaThreads = kNumMmaWG * 128;
    static constexpr int kNumThreads = kNumMmaThreads + 128;
    // setmaxnreg only redistributes registers allocated at launch. A larger kRegsProducer would
    // hang the consumers' setmaxnreg increase.
    static constexpr int kRegsProducer = kNumMmaWG == 2 ? 24 : 32;
    static constexpr int kRegsConsumer = kNumMmaWG == 2 ? 240 : 160;
    // With `kMaxFree`, the softmax row max is frozen after the first k-tile unless a bound check
    // finds that a later tile's exponentials could exceed 2^100.
    static constexpr bool kMaxFree = (kDebug_ & 0x30000) != 0;
    // Debugging only. Skipping the bound check is unsafe for large logit ranges.
    static constexpr bool kMaxFreeNoBound = (kDebug_ & 0x20000) != 0;
    static constexpr int kHelperWarps = (kMaxFree && !kMaxFreeNoBound) ? 3 : 0;
    static_assert(128 * kRegsProducer + kNumMmaThreads * kRegsConsumer <= 65536);
    static constexpr int kStagesBias = (kStages_ / kRows_) > 3 ? 3 : (kStages_ / kRows_);
    static constexpr int kMaxS = 4096;  // Capacity of the smem mask bit table. Requires S <= kMaxS.
    static_assert((kBlockN == 32 || kBlockN == 64) && kBlockN % ClusterQ == 0 && (kBlockN / ClusterQ) % 8 == 0);
    static_assert(kStages % R == 0 && kStages / R >= 2, "k-tile j uses KV stages [R*(j%ring), +R) and bias stage j%ring, ring = kStages/R tiles in flight");
    static constexpr int kRing = kStages / R;
    static constexpr int kRingB = kStagesBias;

    using ClusterShape = Shape<Int<ClusterQ>, _1, _1>;
    // Pad V with 8 columns of ones so the PV GEMM also computes row sums.
    static constexpr int kHeadDimV = kHeadDim + 8;
    using TileShapeQK = Shape<Int<kBlockM>, Int<kBlockN>, Int<kHeadDim>>;
    using TileShapePV = Shape<Int<kBlockM>, Int<kHeadDimV>, Int<kBlockN>>;
    using AtomLayout = Layout<Shape<Int<kNumMmaWG>, _1, _1>>;
    using TiledMmaQK = decltype(make_tiled_mma(GMMA::ss_op_selector<Element, Element, float, TileShapeQK>(), AtomLayout{}));
    static constexpr bool kStream = (kDebug_ & 0x1000000) != 0;
    static constexpr bool kStream64 = (kDebug_ & 0x8000000) != 0;
    static constexpr bool kBiasReload = (kDebug_ & 0x20000000) != 0;
    static constexpr bool kBiasF32 = (kDebug_ & 0x10000000) != 0;
    static constexpr bool kInitAcc = kBiasF32 || (kDebug_ & 0x4000000) != 0;
    static constexpr int kChunkW = 32;
    using TileShapeQKC = Shape<Int<kBlockM>, Int<kChunkW>, Int<kHeadDim>>;
    using TiledMmaQK64 = decltype(make_tiled_mma(GMMA::ss_op_selector<Element, Element, float, Shape<Int<kBlockM>, Int<64>, Int<kHeadDim>>>(), AtomLayout{}));
    using TiledMmaQKC = decltype(make_tiled_mma(GMMA::ss_op_selector<Element, Element, float, TileShapeQKC>(), AtomLayout{}));
    static_assert(kHeadDim == 32 && std::is_same_v<Element, cutlass::bfloat16_t>, "PV atom picked by hand for D=32 bf16");
    using TiledMmaPV = decltype(make_tiled_mma(SM90_64x40x16_F32BF16BF16_RS<GMMA::Major::K, GMMA::Major::MN>{}, AtomLayout{}));
    static constexpr bool kPss = (kDebug_ & 0x100000) != 0;
    using TiledMmaPVss = decltype(make_tiled_mma(SM90_64x40x16_F32BF16BF16_SS<GMMA::Major::K, GMMA::Major::MN>{}, AtomLayout{}));
    using TiledMmaPV32 = decltype(make_tiled_mma(GMMA::rs_op_selector<Element, Element, float, Shape<Int<kBlockM>, Int<kHeadDim>, Int<kBlockN>>, GMMA::Major::K, GMMA::Major::MN>(), AtomLayout{}));

    using SmemLayoutAtomQ = decltype(cutlass::gemm::collective::detail::ss_smem_selector<GMMA::Major::K, Element, Int<kBlockM>, Int<kHeadDim>>());
    using SmemLayoutQ = decltype(tile_to_shape(SmemLayoutAtomQ{}, make_shape(Int<kBlockM>{}, Int<kHeadDim>{}, Int<R>{})));
    using SmemLayoutAtomK = decltype(cutlass::gemm::collective::detail::ss_smem_selector<GMMA::Major::K, Element, Int<kBlockN>, Int<kHeadDim>>());
    using SmemLayoutK = decltype(tile_to_shape(SmemLayoutAtomK{}, make_shape(Int<kBlockN>{}, Int<kHeadDim>{}, Int<kStages>{})));
    // V^T stage is (D+8, BN). TMA fills rows 0..D-1, and rows D..D+7 hold 1.0.
    using SmemLayoutAtomVt = GMMA::Layout_MN_INTER_Atom<Element>;
    using SmemLayoutVt = decltype(tile_to_shape(SmemLayoutAtomVt{}, make_shape(Int<kHeadDimV>{}, Int<kBlockN>{}, Int<kStages>{}), Step<_2, _1, _3>{}));
    using SmemLayoutVload1 = decltype(tile_to_shape(SmemLayoutAtomVt{}, make_shape(Int<kHeadDim>{}, Int<kBlockN>{}), Step<_2, _1>{}));
    static constexpr int kStageElemsV = kHeadDimV * kBlockN;
    static_assert(size(SmemLayoutVload1{}) == kHeadDim * kBlockN && cosize(SmemLayoutVload1{}) == kHeadDim * kBlockN && cosize(SmemLayoutVt{}) == kStageElemsV * kStages);
    using SmemLayoutP = decltype(tile_to_shape(GMMA::Layout_K_SW128_Atom<Element>{}, make_shape(Int<kBlockM>{}, Int<kBlockN>{}, Int<(kRowsPerStep_ == 1 ? 1 : 2)>{})));
    using SmemLayoutAtomB = decltype(cutlass::gemm::collective::detail::ss_smem_selector<GMMA::Major::K, Element, Int<kBlockM>, Int<kBlockN>>());
    using SmemLayoutBias = decltype(tile_to_shape(SmemLayoutAtomB{}, make_shape(Int<kBlockM>{}, Int<kBlockN>{}, Int<kStagesBias>{})));

    using GmemTiledCopyKV = std::conditional_t<(ClusterQ > 1), SM90_TMA_LOAD_MULTICAST, SM90_TMA_LOAD>;
    using StrideQK = Stride<int64_t, _1, int64_t, int64_t, int64_t>;
    using StrideV  = Stride<_1, int64_t, int64_t, int64_t, int64_t>;
    using StrideB  = Stride<int64_t, _1, int64_t, int64_t>;
    using ShapeQK  = Shape<int32_t, int32_t, int32_t, int32_t, int32_t>;
    using ShapeB   = Shape<int32_t, int32_t, int32_t, int32_t>;

    using TMA_Q = decltype(make_tma_copy(SM90_TMA_LOAD{}, make_tensor(make_gmem_ptr(static_cast<Element const*>(nullptr)), ShapeQK{}, StrideQK{}),
                                        take<0, 2>(SmemLayoutQ{}), make_shape(Int<kBlockM>{}, Int<kHeadDim>{}), _1{}));
    using TMA_K = decltype(make_tma_copy(GmemTiledCopyKV{}, make_tensor(make_gmem_ptr(static_cast<Element const*>(nullptr)), ShapeQK{}, StrideQK{}),
                                        take<0, 2>(SmemLayoutK{}), make_shape(Int<kBlockN>{}, Int<kHeadDim>{}), Int<ClusterQ>{}));
    using TMA_V = decltype(make_tma_copy(GmemTiledCopyKV{}, make_tensor(make_gmem_ptr(static_cast<Element const*>(nullptr)), ShapeQK{}, StrideV{}),
                                        SmemLayoutVload1{}, make_shape(Int<kHeadDim>{}, Int<kBlockN>{}), Int<ClusterQ>{}));
    using TMA_B = decltype(make_tma_copy(SM90_TMA_LOAD{}, make_tensor(make_gmem_ptr(static_cast<Element const*>(nullptr)), ShapeB{}, StrideB{}),
                                        take<0, 2>(SmemLayoutBias{}), make_shape(Int<kBlockM>{}, Int<kBlockN>{}), _1{}));

    static constexpr uint32_t kBytesQ = kBlockM * kHeadDim * sizeof(Element);
    static constexpr uint32_t kBytesKV = 2u * kBlockN * kHeadDim * sizeof(Element);
    static constexpr uint32_t kBytesBias = kBlockM * kBlockN * (kBiasF32 ? 4 : sizeof(Element));

    using PipeKV = std::conditional_t<(ClusterQ > 1), ClusterPipe<kStages, kNumMmaWG, ClusterQ>, LocalPipe<kStages, kNumMmaWG>>;
    // Each consumer warp releases bias stages, so this expects four arrivals per warpgroup.
    using PipeBias = LocalPipe<kStagesBias, kNumMmaWG * 4>;

    struct SharedStorage {
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutQ>, 1024> smem_q;
        cute::array_aligned<Element, kPss ? cute::cosize_v<SmemLayoutP> : 64, 1024> smem_p;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutK>, 1024> smem_k;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutVt>, 1024> smem_v;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutBias> * (kBiasF32 ? 2 : 1), 1024> smem_bias;
        uint32_t mask_bits[R][kMaxS / 32];
        uint8_t tile_class[R][kMaxS / kBlockN];
        uint16_t live[kMaxS / kBlockN];  // Indices of the k-tiles to compute, in ascending order.
        int n_live;
        int uniform[R];                                        // 1 = row r has no attendable key
        float kmax_part[kMaxFree ? kStages : 1][3];
        float bmax_part[kMaxFree ? kStagesBias : 1][3];
        // Signals that the helper warps have written a stage's kmax_part and bmax_part.
        cutlass::arch::ClusterBarrier bar_bound[kMaxFree ? kStages : 1];
        typename PipeKV::SharedStorage pipe_kv;
        typename PipeBias::SharedStorage pipe_bias;
        cutlass::arch::ClusterTransactionBarrier barrier_q;
    };

    struct Params {
        TMA_Q tma_q; TMA_K tma_k; TMA_V tma_v; TMA_B tma_b;
        ShapeQK shape_qk; ShapeB shape_b;
        Element* out; int64_t so_b, so_n, so_h, so_s;
        uint8_t const* mask; int64_t sm_b, sm_n, sm_s;  // Mask [B, N, S] of bytes, nonzero = keep. nullptr = no mask.
        int S, N, H;
        int n_qtiles, n_ktiles;
        float scale_log2e;
        unsigned long long* trace;
        unsigned long long* counters;
        char const* bias_frag;
        int zero;
    };
};


template <class F, int... Is>
CUTLASS_DEVICE void static_for_impl(F&& f, std::integer_sequence<int, Is...>) { (f(cute::Int<Is>{}), ...); }
template <int N, class F>
CUTLASS_DEVICE void static_for(F&& f) { static_for_impl(static_cast<F&&>(f), std::make_integer_sequence<int, N>{}); }

CUTLASS_DEVICE int warp_group_idx_nosync() { return threadIdx.x / cutlass::NumThreadsPerWarpGroup; }

// Named barriers that make the consumer warpgroups take turns computing exponentials.
template <class T>
CUTLASS_DEVICE void warp_scheduler_barrier_sync() {
    int const cur = warp_group_idx_nosync() - 1;
    cutlass::arch::NamedBarrier::sync(2 * cutlass::NumThreadsPerWarpGroup, uint32_t(cur) + static_cast<uint32_t>(cutlass::arch::ReservedNamedBarriers::FirstUserBarrier));
}
template <class T>
CUTLASS_DEVICE void warp_scheduler_barrier_arrive() {
    int const cur = warp_group_idx_nosync() - 1;
    int const nxt = cur + 1 == T::kNumMmaWG ? 0 : cur + 1;
    cutlass::arch::NamedBarrier::arrive(2 * cutlass::NumThreadsPerWarpGroup, uint32_t(nxt) + static_cast<uint32_t>(cutlass::arch::ReservedNamedBarriers::FirstUserBarrier));
}

__device__ __forceinline__ float ex2_approx(float x) { float y; asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ void bulk_g2s(uint32_t dst_smem, void const* src, uint32_t bytes, uint32_t mbar_smem) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(dst_smem), "l"(src), "r"(bytes), "r"(mbar_smem) : "memory");
}

// Compute 2^x for x <= 0 with a Cody-Waite split and a degree-3 polynomial on the FMA pipe.
__device__ __forceinline__ float ex2_poly3(float x) {
    x = fmaxf(x, -126.f);
    float const t = x + 12582912.f;
    float const f = x - (t - 12582912.f);
    float p = fmaf(0.0555054f, f, 0.2402265f);
    p = fmaf(p, f, 0.6931472f);
    p = fmaf(p, f, 1.0f);
    return __int_as_float(__float_as_int(p) + (__float_as_int(t) << 23));
}

template <class T>
__global__ void __launch_bounds__(T::kNumThreads, 1) triattn_fwd_kernel(CUTE_GRID_CONSTANT typename T::Params const params) {
    using Element = typename T::Element;
    constexpr int R = T::R, kBlockM = T::kBlockM, kBlockN = T::kBlockN, kHeadDim = T::kHeadDim, ClusterQ = T::ClusterQ;
    using SharedStorage = typename T::SharedStorage;
    extern __shared__ char smem_buf[];
    SharedStorage& shared = *reinterpret_cast<SharedStorage*>(smem_buf);

    int const warp_idx = cutlass::canonical_warp_idx_sync();
    int const lane_predicate = cute::elect_one_sync();
    int const wg_idx = cutlass::canonical_warp_group_idx();
    int const tid = threadIdx.x;

    int const qtile = blockIdx.x;
    int const rgroup = blockIdx.y;
    int const bh = blockIdx.z;
    int const b = bh / params.H, h = bh % params.H;
    int const i0 = rgroup * R;
    int const S = params.S;
    int const n_ktiles = params.n_ktiles;

    if (warp_idx == 0 && lane_predicate) {
        cute::prefetch_tma_descriptor(params.tma_q.get_tma_descriptor());
        cute::prefetch_tma_descriptor(params.tma_k.get_tma_descriptor());
        cute::prefetch_tma_descriptor(params.tma_v.get_tma_descriptor());
        cute::prefetch_tma_descriptor(params.tma_b.get_tma_descriptor());
        shared.barrier_q.init(1);
        T::PipeBias::init(shared.pipe_bias, T::kHelperWarps);  // Helper warps also release the stages they scan.
        if constexpr (ClusterQ == 1) { T::PipeKV::init(shared.pipe_kv, T::kHelperWarps); }
        if constexpr (T::kMaxFree && !T::kMaxFreeNoBound) { for (int i = 0; i < T::kStages; ++i) { shared.bar_bound[i].init(T::kHelperWarps); } }
    }
    // All threads must construct this. The cluster pipeline initializes its barriers in the constructor.
    typename T::PipeKV pipe_kv = [&] {
        if constexpr (ClusterQ > 1) {
            return typename T::PipeKV(shared.pipe_kv, T::kBytesKV, wg_idx == 0, (tid % 128) == 0);
        } else {
            return typename T::PipeKV(shared.pipe_kv, T::kBytesKV);
        }
    }();
    typename T::PipeBias pipe_bias(shared.pipe_bias, T::kBytesBias);

    // Consumer setup: pad V with ones, pack the mask into bits, classify k-tiles and list those to compute.
    // These barrier IDs start above those used by `warp_scheduler_barrier_sync`.
    constexpr uint32_t kBarMask = static_cast<uint32_t>(cutlass::arch::ReservedNamedBarriers::FirstUserBarrier) + 4;
    constexpr uint32_t kBarLive = kBarMask + 1;
    auto consumer_prologue = [&]() {
        int const ctid = tid - 128;
        int const lane = tid % 32;
        constexpr int NT = T::kNumMmaThreads;
        {
            static_assert(sizeof(Element) == 2);
            constexpr int kBandBytes = 8 * kBlockN * 2, kVecPerStage = kBandBytes / 16, kStageBytes = T::kStageElemsV * 2;
            uint32_t const one2 = (uint32_t(0x3f80) << 16) | 0x3f80u;  // Two bf16 1.0 values.
            uint4 const ones4 = make_uint4(one2, one2, one2, one2);
            char* vbase = reinterpret_cast<char*>(shared.smem_v.data());
            for (int idx = ctid; idx < kVecPerStage * T::kStages; idx += NT) {
                int const st = idx / kVecPerStage, c = idx % kVecPerStage;
                *reinterpret_cast<uint4*>(vbase + st * kStageBytes + T::kHeadDim * kBlockN * 2 + 16 * c) = ones4;
            }
            {
                Tensor sVt = make_tensor(make_smem_ptr(shared.smem_v.data()), typename T::SmemLayoutVt{});
                constexpr int kD = T::kHeadDim;
                if (ctid == 0 && reinterpret_cast<char*>(&sVt(kD + 0, 0, 0)) != vbase + kD * kBlockN * 2) { asm volatile("trap;"); }
                if (ctid == 0 && reinterpret_cast<char*>(&sVt(kD + 7, kBlockN - 1, 1)) != vbase + kStageBytes + kD * kBlockN * 2 + kBandBytes - 2) { asm volatile("trap;"); }
            }
            cutlass::arch::fence_view_async_shared();  // Make the 1.0 values visible to the tensor cores (async proxy).
        }
        int const n_words = (n_ktiles * kBlockN) / 32;
        if (ctid < R) { shared.uniform[ctid] = 0; }
        int cnt[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) { cnt[r] = 0; }
        bool const vec16 = params.mask != nullptr && params.sm_s == 1 && (S % 16) == 0 && (params.sm_n % 16) == 0 && (params.sm_b % 16) == 0
                           && (reinterpret_cast<uintptr_t>(params.mask) % 16) == 0;
        if (params.mask == nullptr) {
            // No mask: only the partial last tile needs mask bits.
            int const tail_words = n_words - (S / kBlockN) * (kBlockN / 32);
            for (int w = ctid; w < R * tail_words; w += NT) {
                int const r = w / tail_words, wi = (S / kBlockN) * (kBlockN / 32) + w % tail_words, k0 = wi * 32;
                shared.mask_bits[r][wi] = k0 + 32 <= S ? 0xffffffffu : (k0 >= S ? 0u : ((1u << (S - k0)) - 1u));
            }
            #pragma unroll
            for (int r = 0; r < R; ++r) { cnt[r] = (ctid == 0) ? S : 0; }
            // Make the `uniform` zeroing visible before the atomics below.
            cutlass::arch::NamedBarrier::sync(NT, kBarMask);
        } else if (vec16) {
            for (int w = ctid; w < R * n_words; w += NT) { int const wi = w % n_words; if (wi * 32 + 32 > S) { shared.mask_bits[w / n_words][wi] = 0u; } }
            cutlass::arch::NamedBarrier::sync(NT, kBarMask);
            int const n16 = S / 16, total = R * n16;
            constexpr int kUnroll = 4;
            for (int base = ctid; base < total; base += NT * kUnroll) {
                uint4 v[kUnroll];
                #pragma unroll
                for (int u = 0; u < kUnroll; ++u) {
                    int const idx = base + u * NT;
                    if (idx < total) {
                        int const r = idx / n16, c = idx % n16;
                        int const i = min(i0 + r, params.N - 1);
                        v[u] = *reinterpret_cast<uint4 const*>(params.mask + (int64_t)b * params.sm_b + (int64_t)i * params.sm_n + 16 * c);
                    }
                }
                #pragma unroll
                for (int u = 0; u < kUnroll; ++u) {
                    int const idx = base + u * NT;
                    if (idx < total) {
                        int const r = idx / n16, c = idx % n16;
                        uint32_t bits = 0;
                        uint32_t const wv[4] = {v[u].x, v[u].y, v[u].z, v[u].w};
                        #pragma unroll
                        for (int q4 = 0; q4 < 4; ++q4) {
                            #pragma unroll
                            for (int by = 0; by < 4; ++by) { bits |= (((wv[q4] >> (8 * by)) & 0xffu) != 0u ? 1u : 0u) << (4 * q4 + by); }
                        }
                        reinterpret_cast<uint16_t*>(&shared.mask_bits[r][0])[c] = uint16_t(bits);
                        #pragma unroll
                        for (int rr = 0; rr < R; ++rr) { if (rr == r) cnt[rr] += __popc(bits); }
                    }
                }
            }
        } else {
            // Generic path: one key per thread, one ballot per 32 keys.
            cutlass::arch::NamedBarrier::sync(NT, kBarMask);
            int const cw = ctid / 32, n_cwarps = NT / 32;
            for (int r = 0; r < R; ++r) {
                int const i = min(i0 + r, params.N - 1);
                uint8_t const* mrow = params.mask + (int64_t)b * params.sm_b + (int64_t)i * params.sm_n;
                for (int w = cw; w < n_words; w += n_cwarps) {
                    int const k = w * 32 + lane;
                    bool const keep = k < S && mrow[(int64_t)min(k, S - 1) * params.sm_s] != 0;
                    uint32_t const word = __ballot_sync(0xffffffffu, keep);
                    if (lane == 0) { shared.mask_bits[r][w] = word; }
                    #pragma unroll
                    for (int rr = 0; rr < R; ++rr) { if (rr == r && lane == 0) cnt[rr] += __popc(word); }
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            int const c32 = __reduce_add_sync(0xffffffffu, cnt[r]);
            if (lane == 0 && c32) { atomicAdd(&shared.uniform[r], c32); }
        }
        cutlass::arch::NamedBarrier::sync(NT, kBarMask);
        // A row with no attendable key: masked keys carry the additive -1e9 of cuEquivariance's semantics, so such a row attends
        // (uniformly) to all its S keys -> none of its tiles may be skipped and all are 'mixed'.
        constexpr int kWordsPerTile = kBlockN / 32;
        for (int idx = ctid; idx < R * n_ktiles; idx += NT) {
            int const r = idx / n_ktiles, j = idx % n_ktiles;
            uint8_t cls;
            if (params.mask == nullptr) { cls = (j + 1) * kBlockN <= S ? kClean : kMixed; }
            else {
                bool const uniform_row = shared.uniform[r] == 0;
                bool all1 = true, all0 = true;
                #pragma unroll
                for (int w = 0; w < kWordsPerTile; ++w) {
                    uint32_t const word = shared.mask_bits[r][j * kWordsPerTile + w];
                    all1 &= (word == 0xffffffffu); all0 &= (word == 0u);
                }
                cls = all1 ? kClean : ((all0 && !uniform_row) ? kSkip : kMixed);
            }
            shared.tile_class[r][j] = cls;
        }
        cutlass::arch::NamedBarrier::sync(NT, kBarMask);
        // Set `uniform[r]` to 1 if row r has no attendable key.
        if (ctid < R) { shared.uniform[ctid] = shared.uniform[ctid] == 0 ? 1 : 0; }
        if (ctid < 32) {
            int n = 0;
            for (int j0 = 0; j0 < n_ktiles; j0 += 32) {
                int const j = j0 + lane;
                bool live = false;
                if (j < n_ktiles) {
                    bool all_skip = true;
                    #pragma unroll
                    for (int r = 0; r < R; ++r) { all_skip &= (shared.tile_class[r][j] == kSkip); }
                    // Always compute tile 0, which the producer loads before the list exists.
                    live = (j == 0) || !all_skip;
                }
                uint32_t const bal = __ballot_sync(0xffffffffu, live);
                if (live) { shared.live[n + __popc(bal & ((1u << lane) - 1u))] = uint16_t(j); }
                n += __popc(bal);
            }
            if (lane == 0) { shared.n_live = n; }
        }
    };

    if constexpr (ClusterQ > 1) { cute::cluster_arrive_relaxed(); cute::cluster_wait(); } else { __syncthreads(); }

    if (wg_idx == 0) {
        cutlass::arch::warpgroup_reg_dealloc<T::kRegsProducer>();
        int const warp_idx_in_wg = __shfl_sync(0xffffffff, (threadIdx.x / 32) % 4, 0);
        if (warp_idx_in_wg != 0) {
            if constexpr (T::kHelperWarps == 0) { return; }
            else {
                // Helper warps publish per-stage max|bias| and max|k|, and also release those stages.
                int const lane = tid % 32, hw = warp_idx_in_wg - 1, ht = hw * 32 + lane;
                cutlass::arch::NamedBarrier::sync(T::kNumThreads, kBarLive);
                int const n_live = shared.n_live;
                uint32_t const kbase = cute::cast_smem_ptr_to_uint(shared.smem_k.data());
                uint32_t const bbase = cute::cast_smem_ptr_to_uint(shared.smem_bias.data());
                constexpr int kKStageBytes = kBlockN * T::kHeadDim * 2, kBStageBytes = int(T::kBytesBias);
                auto absmax_words = [&](uint32_t base, int nbytes) {
                    uint32_t m2 = 0;
                    for (int off = ht * 16; off < nbytes; off += 96 * 16) {
                        uint32_t w0, w1, w2, w3;
                        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w0), "=r"(w1), "=r"(w2), "=r"(w3) : "r"(base + off));
                        m2 = __vmaxu2(m2, __vmaxu2(__vmaxu2(w0 & 0x7fff7fffu, w1 & 0x7fff7fffu), __vmaxu2(w2 & 0x7fff7fffu, w3 & 0x7fff7fffu)));
                    }
                    uint32_t m1 = max(m2 & 0xffffu, m2 >> 16);
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1) { m1 = max(m1, __shfl_xor_sync(0xffffffffu, m1, o)); }
                    return __uint_as_float(m1 << 16);
                };
                for (int jl = 0; jl < n_live; ++jl) {
                    int const slot = jl % T::kRing; uint32_t const ph = (jl / T::kRing) & 1;
                    int const bslot = jl % T::kRingB; uint32_t const bph = (jl / T::kRingB) & 1;
                    pipe_bias.wait_full(bslot, bph);
                    float const bm = absmax_words(bbase + bslot * kBStageBytes, kBStageBytes);
                    if (lane == 0) { shared.bmax_part[bslot][hw] = bm; }
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        int const st = R * slot + r;
                        pipe_kv.wait_full(st, ph);
                        float const km = absmax_words(kbase + st * kKStageBytes, kKStageBytes);
                        if (lane == 0) { shared.kmax_part[st][hw] = km; }
                        __syncwarp(); __threadfence_block();
                        if (lane == 0) { shared.bar_bound[st].arrive(); pipe_kv.release(st, true); }
                    }
                    if (lane == 0) { pipe_bias.release(bslot, true); }
                }
                return;
            }
        }

        uint32_t block_rank_in_cluster = ClusterQ > 1 ? cute::block_rank_in_cluster() : 0;
        uint16_t mcast_mask = 0;
        if constexpr (ClusterQ > 1) { for (int c = 0; c < ClusterQ; ++c) { mcast_mask |= (uint16_t(1) << c); } }

        Tensor sQ = make_tensor(make_smem_ptr(shared.smem_q.data()), typename T::SmemLayoutQ{});
        Tensor sK = make_tensor(make_smem_ptr(shared.smem_k.data()), typename T::SmemLayoutK{});
        auto sV_stage = [&](int st) { return make_tensor(make_smem_ptr(shared.smem_v.data() + st * T::kStageElemsV), typename T::SmemLayoutVload1{}); };
        Tensor sB = make_tensor(make_smem_ptr(shared.smem_bias.data()), typename T::SmemLayoutBias{});

        Tensor mQ = params.tma_q.get_tma_tensor(params.shape_qk)(_, _, h, _, b);
        Tensor mK = params.tma_k.get_tma_tensor(params.shape_qk)(_, _, h, _, b);
        auto shape_v = make_shape(get<1>(params.shape_qk), get<0>(params.shape_qk), get<2>(params.shape_qk), get<3>(params.shape_qk), get<4>(params.shape_qk));
        Tensor mVt = params.tma_v.get_tma_tensor(shape_v)(_, _, h, _, b);
        Tensor mB = params.tma_b.get_tma_tensor(params.shape_b)(_, _, h, b);

        Tensor gQ = local_tile(mQ, make_shape(Int<kBlockM>{}, Int<kHeadDim>{}), make_coord(qtile, _0{}, _));
        Tensor gK = local_tile(mK, make_shape(Int<kBlockN>{}, Int<kHeadDim>{}), make_coord(_, _0{}, _));
        Tensor gVt = local_tile(mVt, make_shape(Int<kHeadDim>{}, Int<kBlockN>{}), make_coord(_0{}, _, _));
        Tensor gB = local_tile(mB, make_shape(Int<kBlockM>{}, Int<kBlockN>{}), make_coord(qtile, _));

        auto block_tma_q = params.tma_q.get_slice(_0{});
        Tensor tQgQ = group_modes<0, 3>(block_tma_q.partition_S(gQ));
        Tensor tQsQ = group_modes<0, 3>(block_tma_q.partition_D(sQ));
        auto block_tma_k = params.tma_k.get_slice(block_rank_in_cluster);
        Tensor tKgK = group_modes<0, 3>(block_tma_k.partition_S(gK));
        Tensor tKsK = group_modes<0, 3>(block_tma_k.partition_D(sK));
        auto block_tma_v = params.tma_v.get_slice(block_rank_in_cluster);
        Tensor tVgV = group_modes<0, 3>(block_tma_v.partition_S(gVt));
        auto tVsV = [&](int st) { return group_modes<0, 3>(block_tma_v.partition_D(sV_stage(st))); };
        auto block_tma_b = params.tma_b.get_slice(_0{});
        Tensor tBgB = group_modes<0, 3>(block_tma_b.partition_S(gB));
        Tensor tBsB = group_modes<0, 3>(block_tma_b.partition_D(sB));

        unsigned long long* ptrace = (params.trace != nullptr && blockIdx.x == 1 && blockIdx.y == 37 && blockIdx.z == 1) ? params.trace + 3 * 4096 : nullptr;
        int ptrace_n = 0;
        auto pstamp = [&](int tag) { if constexpr ((T::kDebug & 8) != 0) { if (ptrace != nullptr && ptrace_n < 4090) { ptrace[ptrace_n++] = (clock64() << 8) | tag; } } };
        auto load_tile = [&](int jl, int j) {
            pstamp(13);
            int const slot = jl % T::kRing; uint32_t const ph = (jl / T::kRing) & 1;
            int const bslot = jl % T::kRingB; uint32_t const bph = (jl / T::kRingB) & 1;
            pipe_bias.producer_wait_empty(bslot, bph);
            pipe_bias.producer_expect(bslot);
            if constexpr (T::kStream || T::kStream64) {
                // Debug flag 4096 always reads tile 0 and gives wrong results.
                char const* src = params.bias_frag + (((int64_t)(b * params.H + h) * params.n_qtiles + qtile) * params.n_ktiles + ((T::kDebug & 4096) ? 0 : j)) * (int64_t)T::kBytesBias;
                bulk_g2s(cute::cast_smem_ptr_to_uint(shared.smem_bias.data()) + uint32_t(bslot) * T::kBytesBias, src, T::kBytesBias, cute::cast_smem_ptr_to_uint(pipe_bias.full_barrier(bslot)));
            } else {
                copy(params.tma_b.with(*pipe_bias.full_barrier(bslot), 0), tBgB(_, (T::kDebug & 4096) ? 0 : j), tBsB(_, bslot));
            }
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                int const i = min(i0 + r, params.N - 1);
                int const st = R * slot + r;
                pipe_kv.producer_wait_empty(st, ph);
                pipe_kv.producer_expect(st);
                copy(params.tma_k.with(*pipe_kv.full_barrier(st), mcast_mask), tKgK(_, (T::kDebug & 4096) ? 0 : j, i), tKsK(_, st));
                copy(params.tma_v.with(*pipe_kv.full_barrier(st), mcast_mask), tVgV(_, (T::kDebug & 4096) ? 0 : j, i), tVsV(st));
            }
            pstamp(14);
        };
        static_assert(ClusterQ == 1, "static-schedule producer implemented for the CTA-local pipeline");
        if (lane_predicate) {
            shared.barrier_q.arrive_and_expect_tx(T::kBytesQ * R);
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                int const i = min(i0 + r, params.N - 1);
                copy(params.tma_q.with(reinterpret_cast<uint64_t&>(shared.barrier_q), 0 /*mcast*/), tQgQ(_, i), tQsQ(_, r));
            }
            if constexpr ((T::kDebug & 32768) == 0) { load_tile(0, 0); }
        }
        __syncwarp();
        cutlass::arch::NamedBarrier::sync(T::kHelperWarps ? T::kNumThreads : T::kNumThreads - 96, kBarLive);
        if (lane_predicate) {
            int const n_live = shared.n_live;
            if constexpr ((T::kDebug & 32768) != 0) { load_tile(0, 0); }
            for (int jl = 1; jl < n_live; ++jl) { load_tile(jl, shared.live[jl]); }
        }
        return;
    }

    cutlass::arch::warpgroup_reg_alloc<T::kRegsConsumer>();
    int const thread_idx = tid - 128;
    // Consumer warpgroup c owns q rows [c*64, c*64 + 64) of the tile.
    int const cwg = int(__reduce_max_sync(0xffffffffu, unsigned(thread_idx / 128)));
    consumer_prologue();
    cutlass::arch::NamedBarrier::sync(T::kHelperWarps ? T::kNumThreads : T::kNumThreads - 96, kBarLive);
    int const n_live = int(__reduce_max_sync(0xffffffffu, unsigned(shared.n_live)));
    bool const wg_leader = (thread_idx % 128) == 0;
    // Debug timestamps. Every lane writes them because a divergent branch would serialize the wgmmas.
    unsigned long long* trace = (params.trace != nullptr && blockIdx.x == 1 && blockIdx.y == 37 && blockIdx.z == 1)
                                ? params.trace + (thread_idx / 32) * 4096 : nullptr;
    int trace_n = 0;
    auto stamp = [&](int tag) __attribute__((always_inline)) { if constexpr ((T::kDebug & 8) != 0) { if (trace != nullptr && trace_n < 4090) { trace[trace_n++] = (clock64() << 8) | tag; } } };

    typename T::TiledMmaQK tiled_mma_qk;
    typename T::TiledMmaPV tiled_mma_pv;
    auto wg_layout = make_layout(make_shape(Int<T::kNumMmaWG>{}), make_stride(Int<128>{}));
    auto wg_mma_qk = tiled_mma_qk.get_slice(wg_layout(cwg));
    auto wg_mma_pv = tiled_mma_pv.get_slice(wg_layout(cwg));
    auto thr_mma_qk = tiled_mma_qk.get_thread_slice(thread_idx);
    auto thr_mma_pv = tiled_mma_pv.get_thread_slice(thread_idx);

    Tensor sQ = make_tensor(make_smem_ptr(shared.smem_q.data()), typename T::SmemLayoutQ{});
    Tensor sK = make_tensor(make_smem_ptr(shared.smem_k.data()), typename T::SmemLayoutK{});
    Tensor sVt = make_tensor(make_smem_ptr(shared.smem_v.data()), typename T::SmemLayoutVt{});
    Tensor sB = make_tensor(make_smem_ptr(shared.smem_bias.data()), typename T::SmemLayoutBias{});

    Tensor tSrQ = wg_mma_qk.partition_fragment_A(sQ);
    Tensor tSrK = wg_mma_qk.partition_fragment_B(sK);
    Tensor tOrV = wg_mma_pv.partition_fragment_B(sVt);
    typename T::TiledMmaPVss tiled_mma_pvss;
    auto wg_mma_pvss = tiled_mma_pvss.get_slice(wg_layout(cwg));
    Tensor sP = make_tensor(make_smem_ptr(shared.smem_p.data()), typename T::SmemLayoutP{});
    Tensor tOsP = wg_mma_pvss.partition_fragment_A(sP);
    Tensor tOrVss = wg_mma_pvss.partition_fragment_B(sVt);
    auto r2s_p = make_tiled_copy_C(Copy_Atom<SM90_U32x4_STSM_N, Element>{}, tiled_mma_qk);
    auto thr_r2s_p = r2s_p.get_thread_slice(thread_idx);
    Tensor tPsP = thr_r2s_p.partition_D(sP);

    Tensor cS = make_identity_tensor(make_shape(Int<kBlockM>{}, Int<kBlockN>{}));
    Tensor tScS = thr_mma_qk.partition_C(cS);
    Tensor tScS_rc = make_tensor(tScS.data(), flash::convert_layout_acc_rowcol(tScS.layout()));
    Tensor cO = make_identity_tensor(make_shape(Int<kBlockM>{}, Int<T::kHeadDimV>{}));
    Tensor tOcO = thr_mma_pv.partition_C(cO);
    Tensor tOcO_rc = make_tensor(tOcO.data(), flash::convert_layout_acc_rowcol(tOcO.layout()));

    using AccS = decltype(partition_fragment_C(tiled_mma_qk, make_shape(Int<kBlockM>{}, Int<kBlockN>{})));
    using AccO = decltype(partition_fragment_C(tiled_mma_pv, make_shape(Int<kBlockM>{}, Int<T::kHeadDimV>{})));
    AccO acc_o[R];
    constexpr int kNRows = 2;
    constexpr int kNColsO = decltype(size<1>(make_tensor(acc_o[0].data(), flash::convert_layout_acc_rowcol(acc_o[0].layout()))))::value;
    constexpr int kColL = kNColsO - 2;
    static_assert(kNColsO == (T::kHeadDimV) / 4);
    float row_m[R][kNRows];
    #pragma unroll
    for (int r = 0; r < R; ++r) { clear(acc_o[r]); row_m[r][0] = -INFINITY; row_m[r][1] = -INFINITY; }
    // Fence the zeroed accumulators here so ptxas does not serialize the wgmmas.
    #pragma unroll
    for (int r = 0; r < R; ++r) { warpgroup_fence_operand(acc_o[r]); }

    AccS bias_f_unused;
    Tensor bias_rc_layout = make_tensor(bias_f_unused.data(), flash::convert_layout_acc_rowcol(bias_f_unused.layout()));
    constexpr int kNCols = decltype(size<1>(bias_rc_layout))::value;
    // Packed bf16x2 bias of this thread's accumulator elements for the current k-tile.
    uint32_t bias_w[2][kNCols / 2];
    static_assert(decltype(size<0>(bias_rc_layout))::value == kNRows);
    constexpr float kLog2e = 1.4426950408889634f;
constexpr float kMaskedLogit = -1.0e30f;  // Logit for masked keys, kept finite to avoid NaN from `inf - inf`.
    constexpr float kLazy = 5.5f;  // Running max may lag the true max by up to 5.5, in natural-log units.
    float const scale = params.scale_log2e / kLog2e;

    // 128B-swizzled bias stage: byte(row, col) = row*128 + ((col*2) ^ ((row%8)*16)).
    static_assert(kBlockN * sizeof(Element) == 128, "bias smem rows are one 128-byte swizzle line (kBlockN = 64 for bf16)");
    constexpr uint32_t kRow8Bytes = 8 * kBlockN * sizeof(Element);
    constexpr uint32_t kBiasStageBytes = T::kBytesBias;
    int const lane = tid % 32;
    int const acc_row0 = cwg * 64 + ((thread_idx % 128) / 32) * 16 + lane / 4;
    int const acc_col0 = 2 * (lane % 4);
    if (acc_row0 != get<0>(tScS_rc(0, 0)) || acc_col0 + 9 != get<1>(tScS_rc(1, 3)) || acc_row0 + 8 != get<0>(tOcO_rc(1, 0)) || acc_col0 + 8 != get<1>(tOcO_rc(0, 2))) { asm volatile("trap;"); }
    uint32_t const bias_r0 = uint32_t(acc_row0);
    uint32_t const bias_rowbase = cute::cast_smem_ptr_to_uint(shared.smem_bias.data()) + bias_r0 * 128u + uint32_t(lane % 4) * 4u;
    uint32_t const bias_x16 = (bias_r0 & 7u) << 4;
    {  // Trap if the bias addressing disagrees with CuTe's swizzled layout.
        Tensor sB0 = sB(_, _, 0);
        uint32_t const ref = uint32_t(reinterpret_cast<char const*>(&sB0(get<0>(tScS_rc(0, 2)), get<1>(tScS_rc(0, 2)))) - reinterpret_cast<char const*>(&sB0(_0{}, _0{})));
        uint32_t const mine = bias_r0 * 128u + uint32_t(lane % 4) * 4u + (16u ^ bias_x16);
        if (ref != mine) { asm volatile("trap;"); }
    }

    static_assert(R % 2 == 0, "rows are processed in pairs");
    AccS acc_s[2];
    auto tOrP_a = make_tensor_like<Element>(make_tensor(acc_s[0].data(), flash::convert_layout_acc_Aregs<typename T::TiledMmaPV>(acc_s[0].layout())));
    auto tOrP_b = make_tensor_like<Element>(tOrP_a);

    stamp(11);
    shared.barrier_q.wait(0);
    stamp(12);
    float qn[R][kNRows];
    if constexpr (T::kMaxFree) {
        uint32_t const qbase = cute::cast_smem_ptr_to_uint(shared.smem_q.data());
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            #pragma unroll
            for (int mi = 0; mi < kNRows; ++mi) {
                // Q stage r is [kBlockM, D] with 64-byte rows, swizzled within each row.
                uint32_t const a = qbase + uint32_t(r) * T::kBytesQ + uint32_t(acc_row0 + 8 * mi) * (T::kHeadDim * 2) + uint32_t(lane % 4) * 16;
                uint32_t w0, w1, w2, w3;
                asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w0), "=r"(w1), "=r"(w2), "=r"(w3) : "r"(a));
                float ss = 0.f;
                #pragma unroll
                for (uint32_t w : {w0, w1, w2, w3}) { float const lo = __uint_as_float(w << 16), hi = __uint_as_float(w & 0xffff0000u); ss = fmaf(lo, lo, fmaf(hi, hi, ss)); }
                ss += __shfl_xor_sync(0xffffffffu, ss, 1); ss += __shfl_xor_sync(0xffffffffu, ss, 2);
                qn[r][mi] = sqrtf(ss) * params.scale_log2e * sqrtf(float(T::kHeadDim));
            }
        }
    } else {
        #pragma unroll
        for (int r = 0; r < R; ++r) { qn[r][0] = 0.f; qn[r][1] = 0.f; }
    }
    unsigned n_exact_steps = 0;  // Number of steps that failed the `kMaxFree` bound check.
    if constexpr (T::kPingPong) {  // Prime the scheduler barrier so consumer warpgroup 0 goes first.
        if (cwg == T::kNumMmaWG - 1) {
            cutlass::arch::NamedBarrier::arrive(2 * cutlass::NumThreadsPerWarpGroup, static_cast<uint32_t>(cutlass::arch::ReservedNamedBarriers::FirstUserBarrier));
        }
    }

    auto mma_kloop = [&](auto& mma, auto const& tA, auto const& tB, auto& tC, bool zero) __attribute__((always_inline)) {
        mma.accumulate_ = zero ? GMMA::ScaleOut::Zero : GMMA::ScaleOut::One;
        #pragma unroll
        for (int kb = 0; kb < size<2>(tA); ++kb) { cute::gemm(mma, tA(_, _, kb), tB(_, _, kb), tC); mma.accumulate_ = GMMA::ScaleOut::One; }
    };
    auto load_bias = [&](int slot, uint32_t ph) __attribute__((always_inline)) {
        if constexpr (T::kDebug & 2048) { pipe_bias.spin_full(slot, ph); } else { pipe_bias.wait_full(slot, ph); }
        #pragma unroll
        for (int mi = 0; mi < kNRows; ++mi) {
            #pragma unroll
            for (int c = 0; c < kNCols / 2; ++c) {
                uint32_t const a = bias_rowbase + ((uint32_t(16 * c) ^ bias_x16) + uint32_t(slot * kBiasStageBytes + mi * kRow8Bytes));
                asm volatile("ld.shared.b32 %0, [%1];" : "=r"(bias_w[mi][c]) : "r"(a));
            }
        }
        __syncwarp();
        pipe_bias.release(slot, lane == 0);
    };
    // softmax part 1 on one S fragment of row r: u = scale*s + bias (+ mask), thread-local row
    // maxes. kMasked: per-element select from the row's key bits (masked key: emulates u - 1e9,
    // cuEquivariance's additive mask; key >= S: excluded); instantiated only for tiles where some
    // row's tile is not all-keep.
    auto part1 = [&](AccS& acc, int r, int j, float (&mx)[kNRows], auto masked_c, auto tree_c) __attribute__((always_inline)) {
        constexpr bool kMasked = decltype(masked_c)::value, kTree = decltype(tree_c)::value;
        Tensor s_rc = make_tensor(acc.data(), flash::convert_layout_acc_rowcol(acc.layout()));
        #pragma unroll
        for (int mi = 0; mi < kNRows; ++mi) {
            #pragma unroll
            for (int c = 0; c < kNCols / 2; ++c) {
                s_rc(mi, 2 * c) = fmaf(s_rc(mi, 2 * c), scale, __uint_as_float(bias_w[mi][c] << 16));
                s_rc(mi, 2 * c + 1) = fmaf(s_rc(mi, 2 * c + 1), scale, __uint_as_float(bias_w[mi][c] & 0xffff0000u));
            }
        }
        if constexpr (kMasked) {
            uint32_t const w0 = shared.mask_bits[r][j * (kBlockN / 32)], w1 = kBlockN > 32 ? shared.mask_bits[r][j * (kBlockN / 32) + 1] : 0u;
            uint64_t const bits = (uint64_t(w1) << 32) | w0;
            if (((bits + 1) & bits) == 0 && !shared.uniform[r]) {
                // The unmasked keys form a prefix of the tile.
                int const thr = __popcll(bits) - acc_col0;
                #pragma unroll
                for (int mi = 0; mi < kNRows; ++mi) {
                    #pragma unroll
                    for (int ni = 0; ni < kNCols; ++ni) { s_rc(mi, ni) = (8 * (ni / 2) + (ni % 2)) < thr ? s_rc(mi, ni) : kMaskedLogit; }
                }
            } else {
                // general pattern (interior zeros): dropped keys get the finite sentinel (exp -> 0 exactly). A row with NO attendable
                // key attends uniformly to its S keys (= cuEquivariance's additive-mask result): every in-range logit is
                // replaced by the constant 0, so P = 1 exactly and O = mean(V) at any logit magnitude; keys >= S stay excluded.
                int const n_inrange = S - j * kBlockN;
                bool const urow = shared.uniform[r] != 0;
                #pragma unroll
                for (int mi = 0; mi < kNRows; ++mi) {
                    #pragma unroll
                    for (int ni = 0; ni < kNCols; ++ni) {
                        int const n = acc_col0 + 8 * (ni / 2) + (ni % 2);
                        bool const keep = (bits >> n) & 1u;
                        float const fill = (urow && n < n_inrange) ? 0.f : kMaskedLogit;
                        s_rc(mi, ni) = keep ? s_rc(mi, ni) : fill;
                    }
                }
            }
        }
        if constexpr (kTree) {
            #pragma unroll
            for (int mi = 0; mi < kNRows; ++mi) {
                float a0 = max(s_rc(mi, 0), s_rc(mi, 1)), a1 = max(s_rc(mi, 2), s_rc(mi, 3));
                #pragma unroll
                for (int ni = 4; ni < kNCols; ni += 4) { a0 = max(a0, max(s_rc(mi, ni), s_rc(mi, ni + 1))); a1 = max(a1, max(s_rc(mi, ni + 2), s_rc(mi, ni + 3))); }
                mx[mi] = max(a0, a1);
            }
        } else { (void)mx; }
    };
    auto update_max = [&](int r, float (&mx)[kNRows], float (&alpha)[kNRows]) __attribute__((always_inline)) {
        #pragma unroll
        for (int mi = 0; mi < kNRows; ++mi) {
            flash::MaxOp<float> op;
            float const gmx = flash::Allreduce<4>::run(mx[mi], op);
            // Never use kMaskedLogit as the running max, since subtracting it causes huge rounding errors.
            float const m_new = (gmx > row_m[r][mi] + kLazy && gmx > 0.5f * kMaskedLogit) ? gmx : row_m[r][mi];
            alpha[mi] = m_new == row_m[r][mi] ? 1.f : ex2_approx((row_m[r][mi] - m_new) * kLog2e);  // Avoid NaN from -inf minus -inf.
            row_m[r][mi] = m_new;
        }
    };
    // Compute exponent arguments in place, before the scheduler barrier.
    auto exp_args = [&](AccS& acc, float const (&neg_mL)[kNRows]) __attribute__((always_inline)) {
        Tensor s_rc = make_tensor(acc.data(), flash::convert_layout_acc_rowcol(acc.layout()));
        #pragma unroll
        for (int mi = 0; mi < kNRows; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < kNCols; ++ni) { s_rc(mi, ni) = fmaf(s_rc(mi, ni), kLog2e, neg_mL[mi]); }
        }
        warpgroup_fence_operand(acc);  // Keep the FFMAs before the scheduler barrier.
    };
    // Compute p = 2^x in place, after the scheduler barrier.
    auto exp_run = [&](AccS& acc) __attribute__((always_inline)) {
        Tensor s_rc = make_tensor(acc.data(), flash::convert_layout_acc_rowcol(acc.layout()));
        #pragma unroll
        for (int mi = 0; mi < kNRows; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < kNCols; ++ni) { s_rc(mi, ni) = ex2_approx(s_rc(mi, ni)); }
        }
    };
    auto exponentiate = [&](AccS& acc, int r, float const (&neg_mL)[kNRows]) __attribute__((always_inline)) {
        (void)r;
        Tensor s_rc = make_tensor(acc.data(), flash::convert_layout_acc_rowcol(acc.layout()));
        #pragma unroll
        for (int mi = 0; mi < kNRows; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < kNCols; ++ni) { s_rc(mi, ni) = fmaf(s_rc(mi, ni), kLog2e, neg_mL[mi]); }
        }
        if constexpr (T::kDebug & 16384) { warpgroup_fence_operand(acc); }
        #pragma unroll
        for (int mi = 0; mi < kNRows; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < kNCols; ++ni) {
                float const x = s_rc(mi, ni);
                if constexpr (T::kPolyEvery > 0) { s_rc(mi, ni) = ((ni + mi) % T::kPolyEvery == T::kPolyEvery - 1) ? ex2_poly3(x) : ex2_approx(x); }
                else { s_rc(mi, ni) = ex2_approx(x); }
            }
        }
    };
    auto rescale_acc = [&](int r, float const (&alpha)[kNRows]) __attribute__((always_inline)) {
        Tensor o_rc = make_tensor(acc_o[r].data(), flash::convert_layout_acc_rowcol(acc_o[r].layout()));
        #pragma unroll
        for (int mi = 0; mi < kNRows; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < kNColsO; ++ni) { o_rc(mi, ni) *= alpha[mi]; }
        }
    };
    auto pack_p = [&](AccS& acc, auto& tOrP) __attribute__((always_inline)) {
        Tensor p_acc = make_tensor(acc.data(), flash::convert_layout_acc_Aregs<typename T::TiledMmaPV>(acc.layout()));
        flash::convert_type_out(p_acc, tOrP);
    };
    // Write bf16 P to sP[buf] and make it visible to the async proxy.
    auto store_p = [&](AccS& acc, int buf) __attribute__((always_inline)) {
        Tensor rP = make_tensor_like<Element>(acc);
        flash::convert_type_out(acc, rP);
        Tensor taccrP = thr_r2s_p.retile_S(rP);
        cute::copy(r2s_p, taccrP, tPsP(_, _, _, buf));
        cutlass::arch::fence_view_async_shared();
    };

    // Issue the S = QK^T GEMMs for one pair of rows.
    auto issue_s = [&](int slot, uint32_t ph, auto rp_c, bool wait) __attribute__((always_inline)) {
        constexpr int ra = 2 * decltype(rp_c)::value, rb = ra + 1;
        int const sta = R * slot + ra, stb = sta + 1;
        if (wait) { pipe_kv.wait_full(sta, ph); pipe_kv.wait_full(stb, ph); }
        stamp(3);
        warpgroup_fence_operand(acc_s[0]); warpgroup_fence_operand(acc_s[1]);
        warpgroup_arrive();
        { auto tQ = tSrQ(_, _, _, Int<ra>{}); auto tK = tSrK(_, _, _, sta); mma_kloop(tiled_mma_qk, tQ, tK, acc_s[0], true); }
        { auto tQ = tSrQ(_, _, _, Int<rb>{}); auto tK = tSrK(_, _, _, stb); mma_kloop(tiled_mma_qk, tQ, tK, acc_s[1], true); }
        warpgroup_commit_batch();
        warpgroup_fence_operand(acc_s[0]); warpgroup_fence_operand(acc_s[1]);
    };
    // Process rows 2*rp and 2*rp + 1 of k-tile j, then issue the next step's S GEMMs.
    auto pair_step = [&](int j, uint32_t ph, int slot, auto rp_c, bool pending, auto masked_c, int nslot, uint32_t nph, auto nrp_c, bool nwait, bool seed, int bslot) __attribute__((always_inline)) {
        constexpr int rp = decltype(rp_c)::value;
        constexpr int ra = 2 * rp, rb = ra + 1;
        int const sta = R * slot + ra, stb = sta + 1;
        int const psta = sta >= 2 ? sta - 2 : sta - 2 + T::kStages, pstb = psta + 1;
        constexpr int pra = (ra + R - 2) % R, prb = pra + 1;
        stamp(1);
        if constexpr (T::kDebug & 8192) { issue_s(slot, ph, rp_c, true); }
        warpgroup_wait<0>();  // Wait for S and the pending PV GEMMs.
        warpgroup_fence_operand(acc_s[0]); warpgroup_fence_operand(acc_s[1]);
        warpgroup_fence_operand(acc_o[pra]); warpgroup_fence_operand(acc_o[prb]);
        warpgroup_fence_operand(tOrP_a); warpgroup_fence_operand(tOrP_b);
        if (pending) { pipe_kv.release(psta, wg_leader); pipe_kv.release(pstb, wg_leader); }
        stamp(4);
        float mx_a[kNRows], mx_b[kNRows], al_a[kNRows], al_b[kNRows], nm_a[kNRows], nm_b[kNRows];
        bool exact = true;
        if constexpr (T::kMaxFreeNoBound) {
            if (!seed) {
                bool risky = false;
                #pragma unroll
                for (int mi = 0; mi < kNRows; ++mi) { risky |= (row_m[ra][mi] == -INFINITY) | (row_m[rb][mi] == -INFINITY); }
                exact = __any_sync(0xffffffffu, risky);
            }
        } else if constexpr (T::kMaxFree) {
            if (!seed) {
                shared.bar_bound[sta].wait(ph); shared.bar_bound[stb].wait(ph);
                float const kma = max(max(shared.kmax_part[sta][0], shared.kmax_part[sta][1]), shared.kmax_part[sta][2]);
                float const kmb = max(max(shared.kmax_part[stb][0], shared.kmax_part[stb][1]), shared.kmax_part[stb][2]);
                float const bmL = max(max(shared.bmax_part[bslot][0], shared.bmax_part[bslot][1]), shared.bmax_part[bslot][2]) * kLog2e;
                bool risky = false;
                #pragma unroll
                for (int mi = 0; mi < kNRows; ++mi) {
                    // Also true if row_m is -inf or NaN.
                    risky |= !(fmaf(qn[ra][mi], kma, bmL - row_m[ra][mi] * kLog2e) < 100.f);
                    risky |= !(fmaf(qn[rb][mi], kmb, bmL - row_m[rb][mi] * kLog2e) < 100.f);
                }
                exact = __any_sync(0xffffffffu, risky);
                n_exact_steps += (exact && lane == 0) ? 1u : 0u;
            }
        } else { (void)seed; }
        if (exact) {
            part1(acc_s[0], ra, j, mx_a, masked_c, cute::true_type{});
            part1(acc_s[1], rb, j, mx_b, masked_c, cute::true_type{});
            bool any_up = false;
            #pragma unroll
            for (int mi = 0; mi < kNRows; ++mi) { any_up |= ((mx_a[mi] > row_m[ra][mi] + kLazy) & (mx_a[mi] > 0.5f * kMaskedLogit)) | ((mx_b[mi] > row_m[rb][mi] + kLazy) & (mx_b[mi] > 0.5f * kMaskedLogit)); }
            bool const resc = __any_sync(0xffffffffu, any_up);
            if constexpr (T::kDebug & 32) { (void)resc; }
            else if constexpr (T::kDebug & 1) { update_max(ra, mx_a, al_a); update_max(rb, mx_b, al_b); rescale_acc(ra, al_a); rescale_acc(rb, al_b); (void)resc; }
            else { if (resc) { update_max(ra, mx_a, al_a); update_max(rb, mx_b, al_b); rescale_acc(ra, al_a); rescale_acc(rb, al_b); } }
        } else {
            part1(acc_s[0], ra, j, mx_a, masked_c, cute::false_type{});
            part1(acc_s[1], rb, j, mx_b, masked_c, cute::false_type{});
        }
        #pragma unroll
        for (int mi = 0; mi < kNRows; ++mi) {
            nm_a[mi] = row_m[ra][mi] == -INFINITY ? 0.f : -row_m[ra][mi] * kLog2e;
            nm_b[mi] = row_m[rb][mi] == -INFINITY ? 0.f : -row_m[rb][mi] * kLog2e;
        }
        // The kernel is MUFU-bound, so ping-pong warpgroups take turns on the exponentials, not on
        // the GEMMs as in FlashAttention-3.
        if constexpr (T::kPss) {
            exp_args(acc_s[0], nm_a);
            exp_args(acc_s[1], nm_b);
            if constexpr (T::kPingPong) { warp_scheduler_barrier_sync<T>(); }
            stamp(5);
            exp_run(acc_s[0]);
            store_p(acc_s[0], 0);
            warpgroup_fence_operand(acc_o[ra]);
            warpgroup_arrive();
            { auto tA = tOsP(_, _, _, 0); auto tV = tOrVss(_, _, _, sta); mma_kloop(tiled_mma_pvss, tA, tV, acc_o[ra], false); }
            warpgroup_commit_batch();
            warpgroup_fence_operand(acc_o[ra]);
            stamp(6);
            exp_run(acc_s[1]);
            store_p(acc_s[1], 1);
            if constexpr (T::kPingPong) { warp_scheduler_barrier_arrive<T>(); }
            warpgroup_fence_operand(acc_o[rb]);
            warpgroup_arrive();
            { auto tA = tOsP(_, _, _, 1); auto tV = tOrVss(_, _, _, stb); mma_kloop(tiled_mma_pvss, tA, tV, acc_o[rb], false); }
            warpgroup_commit_batch();
            warpgroup_fence_operand(acc_o[rb]);
            stamp(7);
            if constexpr ((T::kDebug & 8192) == 0) { issue_s(nslot, nph, nrp_c, nwait); }
            stamp(2);
            return;
        }
        if constexpr (T::kDebug & 0x40000) {
            exp_args(acc_s[0], nm_a);
            exp_args(acc_s[1], nm_b);
            if constexpr (T::kPingPong) { warp_scheduler_barrier_sync<T>(); }
            stamp(5);
            // Debug variant that packs P before the exponentials, so results are wrong.
            if constexpr (T::kDebug & 0x80000) {
                pack_p(acc_s[0], tOrP_a); exp_run(acc_s[0]); warpgroup_fence_operand(acc_s[0]);
                Tensor s_rc0 = make_tensor(acc_s[0].data(), flash::convert_layout_acc_rowcol(acc_s[0].layout()));
                float sink = 0.f;
                #pragma unroll
                for (int ni = 0; ni < kNCols; ni += 4) { sink += s_rc0(0, ni) + s_rc0(1, ni + 1); }
                if (sink == 12345.f) { tOrP_a(0) = Element(sink); }  // Keep the MUFU ops from being optimized away.
            } else {
            exp_run(acc_s[0]);
            pack_p(acc_s[0], tOrP_a);
            }
            warpgroup_fence_operand(tOrP_a); warpgroup_fence_operand(acc_o[ra]);
            warpgroup_arrive();
            { auto tV = tOrV(_, _, _, sta); mma_kloop(tiled_mma_pv, tOrP_a, tV, acc_o[ra], false); }
            warpgroup_commit_batch();
            warpgroup_fence_operand(tOrP_a); warpgroup_fence_operand(acc_o[ra]);
            stamp(6);
            if constexpr (T::kDebug & 0x80000) {
                pack_p(acc_s[1], tOrP_b); exp_run(acc_s[1]); warpgroup_fence_operand(acc_s[1]);
                Tensor s_rc1 = make_tensor(acc_s[1].data(), flash::convert_layout_acc_rowcol(acc_s[1].layout()));
                float sink = 0.f;
                #pragma unroll
                for (int ni = 0; ni < kNCols; ni += 4) { sink += s_rc1(0, ni) + s_rc1(1, ni + 1); }
                if (sink == 12345.f) { tOrP_b(0) = Element(sink); }
            } else {
            exp_run(acc_s[1]);
            pack_p(acc_s[1], tOrP_b);
            }
            warpgroup_fence_operand(tOrP_b); warpgroup_fence_operand(acc_o[rb]);
            warpgroup_arrive();
            { auto tV = tOrV(_, _, _, stb); mma_kloop(tiled_mma_pv, tOrP_b, tV, acc_o[rb], false); }
            warpgroup_commit_batch();
            if constexpr (T::kPingPong) { warp_scheduler_barrier_arrive<T>(); }
            warpgroup_fence_operand(tOrP_b); warpgroup_fence_operand(acc_o[rb]);
            stamp(7);
            if constexpr ((T::kDebug & 8192) == 0) { issue_s(nslot, nph, nrp_c, nwait); }
            stamp(2);
            return;
        }
        if constexpr (T::kPingPong) { warp_scheduler_barrier_sync<T>(); }
        stamp(5);
        if constexpr (T::kDebug & 128) {
            exponentiate(acc_s[0], ra, nm_a);
            exponentiate(acc_s[1], rb, nm_b);
            pack_p(acc_s[0], tOrP_a);
            pack_p(acc_s[1], tOrP_b);
            if constexpr (T::kPingPong) { warp_scheduler_barrier_arrive<T>(); }
            stamp(6);
            warpgroup_fence_operand(tOrP_a); warpgroup_fence_operand(acc_o[ra]);
            warpgroup_arrive();
            { auto tV = tOrV(_, _, _, sta); mma_kloop(tiled_mma_pv, tOrP_a, tV, acc_o[ra], false); }
            warpgroup_commit_batch();
            warpgroup_fence_operand(tOrP_a); warpgroup_fence_operand(acc_o[ra]);
            warpgroup_fence_operand(tOrP_b); warpgroup_fence_operand(acc_o[rb]);
            warpgroup_arrive();
            { auto tV = tOrV(_, _, _, stb); mma_kloop(tiled_mma_pv, tOrP_b, tV, acc_o[rb], false); }
            warpgroup_commit_batch();
            warpgroup_fence_operand(tOrP_b); warpgroup_fence_operand(acc_o[rb]);
            stamp(7);
            if constexpr ((T::kDebug & 8192) == 0) { issue_s(nslot, nph, nrp_c, nwait); }
            stamp(2);
            return;
        }
        if constexpr (T::kDebug & 64) {
            exponentiate(acc_s[0], ra, nm_a);
            exponentiate(acc_s[1], rb, nm_b);
            asm volatile("" ::: "memory");
            pack_p(acc_s[0], tOrP_a);
        } else {
            exponentiate(acc_s[0], ra, nm_a);
            if constexpr (T::kDebug & 0x200000) { warpgroup_fence_operand(acc_s[0]); stamp(15); }
            pack_p(acc_s[0], tOrP_a);
        }
        warpgroup_fence_operand(tOrP_a); warpgroup_fence_operand(acc_o[ra]);
        if constexpr (T::kDebug & 0x200000) { stamp(16); }
        warpgroup_arrive();
        { auto tV = tOrV(_, _, _, sta); mma_kloop(tiled_mma_pv, tOrP_a, tV, acc_o[ra], false); }
        warpgroup_commit_batch();  // Row ra's PV GEMM overlaps row rb's exponentials.
        warpgroup_fence_operand(tOrP_a); warpgroup_fence_operand(acc_o[ra]);
        stamp(6);
        if constexpr ((T::kDebug & 64) == 0) { exponentiate(acc_s[1], rb, nm_b); }
        if constexpr (T::kDebug & 0x200000) { warpgroup_fence_operand(acc_s[1]); stamp(17); }
        pack_p(acc_s[1], tOrP_b);
        warpgroup_fence_operand(tOrP_b); warpgroup_fence_operand(acc_o[rb]);
        if constexpr (T::kDebug & 0x200000) { stamp(18); }
        warpgroup_arrive();
        { auto tV = tOrV(_, _, _, stb); mma_kloop(tiled_mma_pv, tOrP_b, tV, acc_o[rb], false); }
        warpgroup_commit_batch();
        if constexpr (T::kPingPong) { warp_scheduler_barrier_arrive<T>(); }
        warpgroup_fence_operand(tOrP_b); warpgroup_fence_operand(acc_o[rb]);
        stamp(7);
        if constexpr ((T::kDebug & 8192) == 0) { issue_s(nslot, nph, nrp_c, nwait); }
        else { (void)nslot; (void)nph; (void)nwait; }
        stamp(2);
    };
    // Single-row steps, the default for three consumer warpgroups.
    auto issue_s1 = [&](int slot, uint32_t ph, auto r_c, bool wait) __attribute__((always_inline)) {
        constexpr int r = decltype(r_c)::value;
        int const st = R * slot + r;
        if (wait) { pipe_kv.wait_full(st, ph); }
        stamp(3);
        warpgroup_fence_operand(acc_s[0]);
        warpgroup_arrive();
        { auto tQ = tSrQ(_, _, _, Int<r>{}); auto tK = tSrK(_, _, _, st); mma_kloop(tiled_mma_qk, tQ, tK, acc_s[0], true); }
        warpgroup_commit_batch();
        warpgroup_fence_operand(acc_s[0]);
    };
    // Process row r of k-tile j, then issue the next step's S GEMM.
    auto row_step = [&](int j, uint32_t ph, int slot, auto r_c, int npend, auto masked_c, int nslot, uint32_t nph, auto nr_c, bool nwait) __attribute__((always_inline)) {
        constexpr int r = decltype(r_c)::value;
        constexpr int pr = (r + R - 1) % R;
        int const st = R * slot + r;
        int const pst = st >= 1 ? st - 1 : T::kStages - 1;
        stamp(1);
        warpgroup_wait<0>();
        warpgroup_fence_operand(acc_s[0]); warpgroup_fence_operand(acc_o[pr]); warpgroup_fence_operand(tOrP_a);
        if (npend >= 1) { pipe_kv.release(pst, wg_leader); }
        stamp(4);
        float mx[kNRows], al[kNRows], nm[kNRows];
        part1(acc_s[0], r, j, mx, masked_c, cute::true_type{});
        bool any_up = false;
        #pragma unroll
        for (int mi = 0; mi < kNRows; ++mi) { any_up |= mx[mi] > row_m[r][mi] + kLazy && mx[mi] > 0.5f * kMaskedLogit; }
        bool const resc = __any_sync(0xffffffffu, any_up);
        if constexpr (T::kDebug & 1) { update_max(r, mx, al); rescale_acc(r, al); (void)resc; }
        else { if (resc) { update_max(r, mx, al); rescale_acc(r, al); } }
        #pragma unroll
        for (int mi = 0; mi < kNRows; ++mi) { nm[mi] = row_m[r][mi] == -INFINITY ? 0.f : -row_m[r][mi] * kLog2e; }
        if constexpr (T::kPss) {
            exp_args(acc_s[0], nm);
            if constexpr (T::kPingPong) { warp_scheduler_barrier_sync<T>(); }
            stamp(5);
            exp_run(acc_s[0]);
            store_p(acc_s[0], 0);  // The wait above retired the previous PV GEMM, so sP can be overwritten.
            if constexpr (T::kPingPong) { warp_scheduler_barrier_arrive<T>(); }
            warpgroup_fence_operand(acc_o[r]);
            warpgroup_arrive();
            { auto tA = tOsP(_, _, _, 0); auto tV = tOrVss(_, _, _, st); mma_kloop(tiled_mma_pvss, tA, tV, acc_o[r], false); }
            warpgroup_commit_batch();
            warpgroup_fence_operand(acc_o[r]);
        } else {
        if constexpr (T::kPingPong) { warp_scheduler_barrier_sync<T>(); }
        stamp(5);
        exponentiate(acc_s[0], r, nm);
        stamp(13);
        pack_p(acc_s[0], tOrP_a);
        stamp(16);
        if constexpr (T::kPingPong) { warp_scheduler_barrier_arrive<T>(); }
        warpgroup_fence_operand(tOrP_a); warpgroup_fence_operand(acc_o[r]);
        warpgroup_arrive();
        { auto tV = tOrV(_, _, _, st); mma_kloop(tiled_mma_pv, tOrP_a, tV, acc_o[r], false); }
        warpgroup_commit_batch();
        warpgroup_fence_operand(tOrP_a); warpgroup_fence_operand(acc_o[r]);
        }
        stamp(7);
        issue_s1(nslot, nph, nr_c, nwait);
        stamp(2);
    };
    // Wait for pending GEMMs and release their K/V stages.
    auto drain = [&](int pslot, int npend) __attribute__((always_inline)) {
        int const plast = R * pslot + R - 1;
        warpgroup_wait<0>();
        #pragma unroll
        for (int r = 0; r < R; ++r) { warpgroup_fence_operand(acc_o[r]); }
        warpgroup_fence_operand(tOrP_a); warpgroup_fence_operand(tOrP_b); warpgroup_fence_operand(acc_s[0]);
        if constexpr (!T::kSingleRow) { if (npend >= 1) { pipe_kv.release(plast - 1, wg_leader); } }
        if (npend >= 1) { pipe_kv.release(plast, wg_leader); }
    };
    // Process live k-tile jl. `npend` counts steps with unretired PV GEMMs.
    auto tile = [&](int jl, int& npend) __attribute__((always_inline, flatten)) {
        int const j = shared.live[jl];
        int const slot = jl % T::kRing; uint32_t const ph = (jl / T::kRing) & 1;
        int const nslot = slot + 1 == T::kRing ? 0 : slot + 1;
        int const bslot = T::kRingB == T::kRing ? slot : jl % T::kRingB; uint32_t const bph = T::kRingB == T::kRing ? ph : (jl / T::kRingB) & 1;
        stamp(8);
        if (jl == 0) {
            if constexpr (T::kSingleRow) { issue_s1(slot, ph, Int<0>{}, true); } else if constexpr ((T::kDebug & 8192) == 0) { issue_s(slot, ph, Int<0>{}, true); }
        }
        load_bias(bslot, bph);
        stamp(9);
        // On the last live tile, skip waiting for the next stage since it is never refilled. The
        // unused S GEMM then reads stale smem.
        bool const nwait = jl + 1 < n_live;
        uint32_t const nph = nslot == 0 ? ph ^ 1 : ph;
        bool all_clean = true;
        if constexpr ((T::kDebug & 2) == 0) {
            #pragma unroll
            for (int r = 0; r < R; ++r) { all_clean &= shared.tile_class[r][j] == kClean; }
        }
        static_assert(R == 2 || R == 4 || (T::kSingleRow && R % 2 == 0));
        auto steps = [&](auto masked_c) __attribute__((always_inline)) {
            if constexpr (T::kSingleRow) {
                row_step(j, ph, slot, Int<0>{}, npend, masked_c, slot, ph, Int<1>{}, true);
                static_for<R - 2>([&](auto q_c) { row_step(j, ph, slot, Int<decltype(q_c)::value + 1>{}, 1, masked_c, slot, ph, Int<decltype(q_c)::value + 2>{}, true); });
                row_step(j, ph, slot, Int<R - 1>{}, 1, masked_c, nslot, nph, Int<0>{}, nwait);
            } else if constexpr (R == 2) {
                pair_step(j, ph, slot, Int<0>{}, npend > 0, masked_c, nslot, nph, Int<0>{}, nwait, jl == 0, bslot);
            } else {
                pair_step(j, ph, slot, Int<0>{}, npend > 0, masked_c, slot, ph, Int<1>{}, true, jl == 0, bslot);
                pair_step(j, ph, slot, Int<1>{}, true, masked_c, nslot, nph, Int<0>{}, nwait, jl == 0, bslot);
            }
            npend = 1;
        };
        if (all_clean) { steps(cute::false_type{}); } else { steps(cute::true_type{}); }
    };

    if constexpr (T::kStream64) {
    // Streaming consumer that processes 64-key chunks without a running max. Key masks are not supported.
        static_assert(R == 2 && T::kRing == 3 && T::kRingB == 3 && kBlockN == 64 && T::kNumMmaWG == 2, "stream64 loop geometry");
        constexpr int CW = 64, kNC = CW / 4, kNKBc = CW / 16;
        typename T::TiledMmaQK64 tiled_mma_qkc;
        auto wg_mma_qkc = tiled_mma_qkc.get_slice(wg_layout(cwg));
        using AccC = decltype(partition_fragment_C(tiled_mma_qkc, make_shape(Int<kBlockM>{}, Int<CW>{})));
        Tensor tSrQc = wg_mma_qkc.partition_fragment_A(sQ);                                             // (frag, 1, 2, R)
        auto mk_K = [&](int zoff) {
            Tensor sKz = make_tensor(make_smem_ptr(shared.smem_k.data() + zoff), typename T::SmemLayoutK{});
            return wg_mma_qkc.partition_fragment_B(sKz);
        };
        auto mk_V = [&](int zoff) {
            Tensor sVz = make_tensor(make_smem_ptr(shared.smem_v.data() + zoff), typename T::SmemLayoutVt{});
            return wg_mma_pv.partition_fragment_B(sVz);
        };
        using OpK = decltype(mk_K(0)); using OpV = decltype(mk_V(0));
        AccC accC[3];
        auto pc_proto = make_tensor_like<Element>(make_tensor(accC[0].data(), flash::convert_layout_acc_Aregs<typename T::TiledMmaPV>(accC[0].layout())));
        decltype(pc_proto) PCb[2];
        static_assert(decltype(size<2>(pc_proto))::value == kNKBc);
        float nm[R][kNRows];
        float const c_l2 = params.scale_log2e;
        int const K_total = 2 * n_live;
        constexpr uint32_t kFragHalf = T::kBytesBias / 2;
        uint32_t const frag_base = cute::cast_smem_ptr_to_uint(shared.smem_bias.data()) + uint32_t((cwg * 4 + (thread_idx % 128) / 32) * 2 * 32 + lane) * 16u;
        uint32_t bw[2][kNRows][4];  // Bias fragment of the current tile: [key half][row mi][4 bf16x2].
        auto load_bias_tile = [&](int bslot) __attribute__((always_inline)) {
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                #pragma unroll
                for (int mi = 0; mi < kNRows; ++mi) {
                    uint32_t const a = frag_base + uint32_t(bslot) * T::kBytesBias + uint32_t(c) * kFragHalf + uint32_t(mi) * 512u;
                    asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(bw[c][mi][0]), "=r"(bw[c][mi][1]), "=r"(bw[c][mi][2]), "=r"(bw[c][mi][3]) : "r"(a));
                }
            }
        };
        auto bias_f = [&](int mi, int ni) __attribute__((always_inline)) {
            uint32_t const w = bw[ni / 8][mi][(ni % 8) / 2];
            return __uint_as_float((ni % 2) ? (w & 0xffff0000u) : (w << 16));
        };
        auto issue_qk = [&](AccC& acc, OpK const& tK, auto rc, auto stc) __attribute__((always_inline)) {
            constexpr int r = decltype(rc)::value, st = decltype(stc)::value;
            warpgroup_fence_operand(acc);
            warpgroup_arrive();
            tiled_mma_qkc.accumulate_ = GMMA::ScaleOut::Zero;
            #pragma unroll
            for (int kb = 0; kb < 2; ++kb) { cute::gemm(tiled_mma_qkc, tSrQc(_, _, kb, Int<r>{}), tK(_, _, kb, Int<st>{}), acc); tiled_mma_qkc.accumulate_ = GMMA::ScaleOut::One; }
            warpgroup_commit_batch();
        };
        auto issue_pvc = [&](decltype(pc_proto)& tP, OpV const& tV, auto rc, auto stc) __attribute__((always_inline)) {
            constexpr int r = decltype(rc)::value, st = decltype(stc)::value;
            warpgroup_fence_operand(tP);
            warpgroup_arrive();
            tiled_mma_pv.accumulate_ = GMMA::ScaleOut::One;
            #pragma unroll
            for (int kb = 0; kb < kNKBc; ++kb) { cute::gemm(tiled_mma_pv, tP(_, _, kb), tV(_, _, kb, Int<st>{}), acc_o[r]); }
            warpgroup_commit_batch();
        };
        auto pack_chunk = [&](AccC& acc, decltype(pc_proto)& tP) __attribute__((always_inline)) {
            auto dst32 = recast<uint32_t>(tP);
            #pragma unroll
            for (int pr = 0; pr < CW / 4; ++pr) {
                __nv_bfloat162 const h2 = __floats2bfloat162_rn(acc(2 * pr), acc(2 * pr + 1));
                dst32(pr) = reinterpret_cast<uint32_t const&>(h2);
            }
        };
        auto pp_sync = [&]() __attribute__((always_inline)) { if constexpr (T::kPingPong) { warp_scheduler_barrier_sync<T>(); } };
        auto pp_arrive = [&]() __attribute__((always_inline)) { if constexpr (T::kPingPong) { warp_scheduler_barrier_arrive<T>(); } };
        auto exp_core = [&](AccC& acc, auto rc) __attribute__((always_inline)) {
            constexpr int r = decltype(rc)::value;
            Tensor s_rc = make_tensor(acc.data(), flash::convert_layout_acc_rowcol(acc.layout()));
            #pragma unroll
            for (int mi = 0; mi < kNRows; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < kNC; ++ni) { s_rc(mi, ni) = fmaf(s_rc(mi, ni), c_l2, fmaf(bias_f(mi, ni), kLog2e, nm[r][mi])); }
            }
            if constexpr (T::kDebug & 0x4000000) { warpgroup_fence_operand(acc); pp_sync(); }
            #pragma unroll
            for (int mi = 0; mi < kNRows; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < kNC; ++ni) { s_rc(mi, ni) = ex2_approx(s_rc(mi, ni)); }
            }
            warpgroup_fence_operand(acc);
            if constexpr (T::kDebug & 0x4000000) { pp_arrive(); }
        };
        auto affine = [&](AccC& acc) __attribute__((always_inline)) {
            Tensor s_rc = make_tensor(acc.data(), flash::convert_layout_acc_rowcol(acc.layout()));
            #pragma unroll
            for (int mi = 0; mi < kNRows; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < kNC; ++ni) { s_rc(mi, ni) = fmaf(s_rc(mi, ni), c_l2, bias_f(mi, ni) * kLog2e); }
            }
        };
        // Set nm[r] to the negated row max of tile 0.
        auto seed_row = [&](AccC& a0, int r) __attribute__((always_inline)) {
            Tensor s0 = make_tensor(a0.data(), flash::convert_layout_acc_rowcol(a0.layout()));
            #pragma unroll
            for (int mi = 0; mi < kNRows; ++mi) {
                float mx = -INFINITY;
                #pragma unroll
                for (int ni = 0; ni < kNC; ++ni) { mx = max(mx, s0(mi, ni)); }
                mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                nm[r][mi] = (mx == -INFINITY) ? 0.f : -mx;
            }
        };
        auto exp_seeded = [&](AccC& acc, int r) __attribute__((always_inline)) {
            Tensor s_rc = make_tensor(acc.data(), flash::convert_layout_acc_rowcol(acc.layout()));
            pp_sync();
            #pragma unroll
            for (int mi = 0; mi < kNRows; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < kNC; ++ni) { s_rc(mi, ni) = ex2_approx(s_rc(mi, ni) + nm[r][mi]); }
            }
            warpgroup_fence_operand(acc);
            pp_arrive();
        };
        auto l_check = [&](AccC& pend, int r_pend) __attribute__((always_inline)) {
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                warpgroup_fence_operand(acc_o[r]);
                Tensor o_rc = make_tensor(acc_o[r].data(), flash::convert_layout_acc_rowcol(acc_o[r].layout()));
                bool big = false;
                #pragma unroll
                for (int mi = 0; mi < kNRows; ++mi) { big |= (o_rc(mi, kColL) > 0x1p+60f); }
                if (__any_sync(0xffffffffu, big)) {
                    Tensor p_rc = make_tensor(pend.data(), flash::convert_layout_acc_rowcol(pend.layout()));
                    #pragma unroll
                    for (int mi = 0; mi < kNRows; ++mi) {
                        bool const b_ = o_rc(mi, kColL) > 0x1p+60f;
                        float const f = b_ ? 0x1p-64f : 1.f;
                        nm[r][mi] += b_ ? -64.f : 0.f;
                        #pragma unroll
                        for (int ni = 0; ni < kNColsO; ++ni) { o_rc(mi, ni) *= f; }
                        if (r == r_pend) {
                            #pragma unroll
                            for (int ni = 0; ni < kNC; ++ni) { p_rc(mi, ni) *= f; }
                        }
                    }
                }
                warpgroup_fence_operand(acc_o[r]);
            }
        };
        auto st_of = [](auto tc, auto rc) { return Int<2 * ((1 + decltype(tc)::value) % 3) + decltype(rc)::value>{}; };

        // Handle chunk k = k0 + dd: issue QK for chunk k + 1, exponentiate chunk k, and issue PV for chunk k - 1.
        auto body = [&](auto ddc, int jbase, OpK const& tK, OpV const& tV) __attribute__((always_inline)) {
            constexpr int dd = decltype(ddc)::value;
            constexpr int bq = (dd + 2) % 3, bn = (dd + 3) % 3, bp = (dd + 1) % 3;
            constexpr int pb = (dd + 1) & 1;
            constexpr int t = dd / 2, r = dd & 1;
            constexpr int dd1 = dd + 1, t1 = dd1 / 2, r1 = dd1 & 1;
            constexpr int ddp = (dd + 5) % 6, tp = ddp / 2, rp = ddp & 1;
            constexpr int ddo = (dd + 3) % 6, to = ddo / 2, ro = ddo & 1;
            stamp(1);
            if constexpr (r == 0) { load_bias_tile((1 + t) % 3); }
            if constexpr (dd != 0) { warpgroup_wait<1>(); }
            warpgroup_fence_operand(accC[bq]);
            warpgroup_fence_operand(PCb[pb]);
            if constexpr (dd == 0) {  // The first call has no K/V stage to release.
                if (jbase != 1) { pipe_kv.release(decltype(st_of(Int<to>{}, Int<ro>{}))::value, wg_leader); }
            } else { pipe_kv.release(decltype(st_of(Int<to>{}, Int<ro>{}))::value, wg_leader); }  // Release chunk k-3's stage only after the wait above, which retires its PV GEMM.
            if constexpr (r == 0) { __syncwarp(); pipe_bias.release(t % 3, lane == 0); }
            int const j1 = jbase + t1;
            if (j1 < n_live) {
                if constexpr (r1 == 0) { pipe_bias.wait_full((1 + t1) % 3, uint32_t((j1 / 3) & 1)); }
                pipe_kv.wait_full(decltype(st_of(Int<t1 % 3>{}, Int<r1>{}))::value, uint32_t((j1 / 3) & 1));
            }
            issue_qk(accC[bn], tK, Int<r1>{}, st_of(Int<t1 % 3>{}, Int<r1>{}));
            stamp(5);
            if constexpr (!(T::kDebug & 0x4000000)) { pp_sync(); }
            stamp(7);
            exp_core(accC[bq], Int<r>{});
            if constexpr (!(T::kDebug & 0x4000000)) { pp_arrive(); }
            stamp(6);
            pack_chunk(accC[bp], PCb[pb]);
            issue_pvc(PCb[pb], tV, Int<rp>{}, st_of(Int<tp>{}, Int<rp>{}));
            stamp(2);
        };
        auto drain = [&](auto ddlast) __attribute__((always_inline)) {
            constexpr int bq_last = (decltype(ddlast)::value + 2) % 3;
            warpgroup_wait<0>();
            warpgroup_fence_operand(acc_o[0]); warpgroup_fence_operand(acc_o[1]);
            warpgroup_fence_operand(accC[0]); warpgroup_fence_operand(accC[1]); warpgroup_fence_operand(accC[2]);
            warpgroup_fence_operand(PCb[0]); warpgroup_fence_operand(PCb[1]);
            l_check(accC[bq_last], 1);
        };

        // Prologue: process tile 0, using its exact row max as the exponent shift.
        OpK const tK0 = mk_K(params.zero); OpV const tV0 = mk_V(params.zero);
        pipe_bias.wait_full(0, 0); pipe_kv.wait_full(0, 0);
        load_bias_tile(0);
        issue_qk(accC[0], tK0, _0{}, _0{});
        pipe_kv.wait_full(1, 0);
        issue_qk(accC[1], tK0, _1{}, _1{});
        warpgroup_wait<0>();
        warpgroup_fence_operand(accC[0]); warpgroup_fence_operand(accC[1]);
        affine(accC[0]); seed_row(accC[0], 0);
        affine(accC[1]); seed_row(accC[1], 1);
        if (n_live > 1) { pipe_bias.wait_full(1, 0); pipe_kv.wait_full(2, 0); }
        issue_qk(accC[2], tK0, _0{}, _2{});
        exp_seeded(accC[0], 0); pack_chunk(accC[0], PCb[0]); issue_pvc(PCb[0], tV0, _0{}, _0{});
        exp_seeded(accC[1], 1);
        warpgroup_wait<0>();
        warpgroup_fence_operand(accC[0]); warpgroup_fence_operand(accC[1]); warpgroup_fence_operand(accC[2]);
        warpgroup_fence_operand(PCb[0]); warpgroup_fence_operand(PCb[1]); warpgroup_fence_operand(acc_o[0]); warpgroup_fence_operand(acc_o[1]);

        #pragma unroll 1
        for (int k0 = 2, jbase = 1; k0 < K_total; k0 += 6, jbase += 3) {
            int const left = K_total - k0;
            int const zoff = params.zero * k0;
            OpK const tK = mk_K(zoff); OpV const tV = mk_V(zoff);
            body(Int<0>{}, jbase, tK, tV); body(Int<1>{}, jbase, tK, tV);
            if (left == 2) { drain(Int<1>{}); break; }
            body(Int<2>{}, jbase, tK, tV); body(Int<3>{}, jbase, tK, tV);
            if (left == 4) { drain(Int<3>{}); break; }
            body(Int<4>{}, jbase, tK, tV); body(Int<5>{}, jbase, tK, tV);
            drain(Int<5>{});
        }
        {
            int const m3 = (n_live - 1) % 3;
            auto finish = [&](auto m3c, AccC& last) __attribute__((always_inline)) {
                constexpr int st0 = 2 * decltype(m3c)::value;
                pack_chunk(last, PCb[1]);
                issue_pvc(PCb[1], tV0, _1{}, Int<st0 + 1>{});
                warpgroup_wait<0>();
                warpgroup_fence_operand(acc_o[0]); warpgroup_fence_operand(acc_o[1]);
                pipe_kv.release(st0 + 1, wg_leader);  // Release the last chunk's K/V stage.
                if (n_live == 1) { pipe_kv.release(st0, wg_leader); }
                __syncwarp(); pipe_bias.release(decltype(m3c)::value, lane == 0);
            };
            // The last chunk is in accC[(K_total - 1) % 3].
            if (m3 == 0) { finish(_0{}, accC[1]); } else if (m3 == 1) { finish(_1{}, accC[0]); } else { finish(_2{}, accC[2]); }
        }
    } else if constexpr (T::kStream) {
    // Streaming consumer that processes 32-key chunks without a running max. Key masks are not supported.
        static_assert(R == 2 && T::kRing == 3 && T::kRingB == 3 && kBlockN == 64 && (T::kNumMmaWG == 2 || T::kNumMmaWG == 3), "stream loop geometry");
        constexpr int CW = T::kChunkW, kNC = CW / 4, kNKBc = CW / 16;
        typename T::TiledMmaQKC tiled_mma_qkc;
        auto wg_mma_qkc = tiled_mma_qkc.get_slice(wg_layout(cwg));
        using AccC = decltype(partition_fragment_C(tiled_mma_qkc, make_shape(Int<kBlockM>{}, Int<CW>{})));
        Tensor tSrQc = wg_mma_qkc.partition_fragment_A(sQ);  // (frag, 1, 2, R)
        // `zoff` is always 0, but it keeps the compiler from hoisting the wgmma descriptors.
        auto mk_K = [&](int zoff) {
            Tensor sKz = make_tensor(make_smem_ptr(shared.smem_k.data() + zoff), typename T::SmemLayoutK{});
            return wg_mma_qkc.partition_fragment_B(local_tile(sKz, make_shape(Int<CW>{}, Int<kHeadDim>{}), make_coord(_, _0{})));
        };
        auto mk_V = [&](int zoff) {
            Tensor sVz = make_tensor(make_smem_ptr(shared.smem_v.data() + zoff), typename T::SmemLayoutVt{});
            return wg_mma_pv.partition_fragment_B(local_tile(sVz, make_shape(Int<T::kHeadDimV>{}, Int<CW>{}), make_coord(_0{}, _)));
        };
        using OpK = decltype(mk_K(0)); using OpV = decltype(mk_V(0));
        AccC accC[4];  // S of chunk k is in accC[k % 4].
        auto pc_proto = make_tensor_like<Element>(make_tensor(accC[0].data(), flash::convert_layout_acc_Aregs<typename T::TiledMmaPV>(accC[0].layout())));
        decltype(pc_proto) PCb[2];  // bf16 P of chunk k is in PCb[k % 2].
        static_assert(decltype(size<2>(pc_proto))::value == kNKBc);
        float nm[R][kNRows];  // Per-row exponent shift in log2 units, set from the row max of tile 0.
        float const c_l2 = params.scale_log2e;
        int const K_total = 4 * n_live;
        constexpr uint32_t kFragHalf = T::kBytesBias / 2;
        uint32_t const frag_base = cute::cast_smem_ptr_to_uint(shared.smem_bias.data()) + uint32_t((cwg * 4 + (thread_idx % 128) / 32) * 2 * 32 + lane) * 16u;
        uint32_t bw[2][kNRows][4];
        auto load_bias_half = [&](auto cc, int bslot) __attribute__((always_inline)) {
            constexpr int c = decltype(cc)::value;
            #pragma unroll
            for (int mi = 0; mi < kNRows; ++mi) {
                uint32_t const a = frag_base + uint32_t(bslot) * T::kBytesBias + uint32_t(c) * kFragHalf + uint32_t(mi) * 512u;
                asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(bw[c][mi][0]), "=r"(bw[c][mi][1]), "=r"(bw[c][mi][2]), "=r"(bw[c][mi][3]) : "r"(a));
            }
        };
        auto bias_f = [&](int c, int mi, int ni) __attribute__((always_inline)) {
            uint32_t const w = bw[c][mi][ni / 2];
            return __uint_as_float((ni % 2) ? (w & 0xffff0000u) : (w << 16));
        };
        float const inv_scale = kLog2e / c_l2;
        // Initialize a chunk's S accumulator to bias/scale before its QK.
        auto init_acc = [&](AccC& acc, auto cc, int bslot) __attribute__((always_inline)) {
            constexpr int c = decltype(cc)::value;
            Tensor s_rc = make_tensor(acc.data(), flash::convert_layout_acc_rowcol(acc.layout()));
            #pragma unroll
            for (int mi = 0; mi < kNRows; ++mi) {
                uint32_t w4[4];
                uint32_t const a = frag_base + uint32_t(bslot) * T::kBytesBias + uint32_t(c) * kFragHalf + uint32_t(mi) * 512u;
                asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(w4[0]), "=r"(w4[1]), "=r"(w4[2]), "=r"(w4[3]) : "r"(a));
                #pragma unroll
                for (int ni = 0; ni < kNC; ++ni) { s_rc(mi, ni) = __uint_as_float((ni % 2) ? (w4[ni / 2] & 0xffff0000u) : (w4[ni / 2] << 16)) * inv_scale; }
            }
        };
        uint32_t const frag_base32 = cute::cast_smem_ptr_to_uint(shared.smem_bias.data()) + uint32_t((cwg * 4 + (thread_idx % 128) / 32) * 32 + lane) * 64u;
        auto init_acc_f32 = [&](AccC& acc, auto cc, int bslot) __attribute__((always_inline)) {
            constexpr int c = decltype(cc)::value;
            static_assert(decltype(size(acc))::value == 16);
            uint32_t const a = frag_base32 + uint32_t(bslot) * T::kBytesBias + uint32_t(c) * kFragHalf;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(acc(4 * i)), "=f"(acc(4 * i + 1)), "=f"(acc(4 * i + 2)), "=f"(acc(4 * i + 3)) : "r"(a + 16u * i) : "memory");
            }
        };
        auto issue_qk = [&](AccC& acc, OpK const& tK, auto rc, auto cc, auto stc) __attribute__((always_inline)) {
            constexpr int r = decltype(rc)::value, c = decltype(cc)::value, st = decltype(stc)::value;
            warpgroup_fence_operand(acc);
            warpgroup_arrive();
            tiled_mma_qkc.accumulate_ = T::kInitAcc ? GMMA::ScaleOut::One : GMMA::ScaleOut::Zero;
            #pragma unroll
            for (int kb = 0; kb < 2; ++kb) { cute::gemm(tiled_mma_qkc, tSrQc(_, _, kb, Int<r>{}), tK(_, _, kb, Int<c>{}, Int<st>{}), acc); tiled_mma_qkc.accumulate_ = GMMA::ScaleOut::One; }
            warpgroup_commit_batch();  // No fence: the accumulator is in flight until a later wait.
        };
        // acc_o needs no fence between consecutive PV GEMMs.
        auto issue_pvc = [&](decltype(pc_proto)& tP, OpV const& tV, auto rc, auto cc, auto stc) __attribute__((always_inline)) {
            constexpr int r = decltype(rc)::value, c = decltype(cc)::value, st = decltype(stc)::value;
            warpgroup_fence_operand(tP);
            warpgroup_arrive();
            tiled_mma_pv.accumulate_ = GMMA::ScaleOut::One;
            #pragma unroll
            for (int kb = 0; kb < kNKBc; ++kb) { cute::gemm(tiled_mma_pv, tP(_, _, kb), tV(_, _, kb, Int<c>{}, Int<st>{}), acc_o[r]); }
            warpgroup_commit_batch();
        };
        auto pack_chunk = [&](AccC& acc, decltype(pc_proto)& tP) __attribute__((always_inline)) {
            auto dst32 = recast<uint32_t>(tP);
            #pragma unroll
            for (int pr = 0; pr < CW / 4; ++pr) {
                __nv_bfloat162 const h2 = __floats2bfloat162_rn(acc(2 * pr), acc(2 * pr + 1));
                dst32(pr) = reinterpret_cast<uint32_t const&>(h2);
            }
        };
        auto pp_sync = [&]() __attribute__((always_inline)) { if constexpr (T::kPingPong) { warp_scheduler_barrier_sync<T>(); } };
        auto pp_arrive = [&]() __attribute__((always_inline)) { if constexpr (T::kPingPong) { warp_scheduler_barrier_arrive<T>(); } };
        // Compute p = 2^(S*c_l2 + bias*log2e + nm[r]) in place.
        auto exp_core = [&](AccC& acc, auto rc, auto cc) __attribute__((always_inline)) {
            constexpr int r = decltype(rc)::value, c = decltype(cc)::value;
            Tensor s_rc = make_tensor(acc.data(), flash::convert_layout_acc_rowcol(acc.layout()));
            #pragma unroll
            for (int mi = 0; mi < kNRows; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < kNC; ++ni) {
                    if constexpr (T::kInitAcc || (T::kDebug & 0x2000000)) { s_rc(mi, ni) = fmaf(s_rc(mi, ni), c_l2, nm[r][mi]); }
                    else { s_rc(mi, ni) = fmaf(s_rc(mi, ni), c_l2, fmaf(bias_f(c, mi, ni), kLog2e, nm[r][mi])); }
                }
            }
            if constexpr (T::kInitAcc) { warpgroup_fence_operand(acc); pp_sync(); }
            #pragma unroll
            for (int mi = 0; mi < kNRows; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < kNC; ++ni) { s_rc(mi, ni) = ex2_approx(s_rc(mi, ni)); }
            }
            warpgroup_fence_operand(acc);  // Order the exponentials before the next wgmma wait.
            if constexpr (T::kInitAcc) { pp_arrive(); }
        };
        auto affine = [&](AccC& acc, auto cc) __attribute__((always_inline)) {
            constexpr int c = decltype(cc)::value;
            Tensor s_rc = make_tensor(acc.data(), flash::convert_layout_acc_rowcol(acc.layout()));
            #pragma unroll
            for (int mi = 0; mi < kNRows; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < kNC; ++ni) {
                    if constexpr (T::kInitAcc) { s_rc(mi, ni) = s_rc(mi, ni) * c_l2; }
                    else { s_rc(mi, ni) = fmaf(s_rc(mi, ni), c_l2, bias_f(c, mi, ni) * kLog2e); }
                }
            }
        };
        // Set nm[r] to the negated row max of tile 0.
        auto seed_row = [&](AccC& a0, AccC& a1, int r) __attribute__((always_inline)) {
            Tensor s0 = make_tensor(a0.data(), flash::convert_layout_acc_rowcol(a0.layout()));
            Tensor s1 = make_tensor(a1.data(), flash::convert_layout_acc_rowcol(a1.layout()));
            #pragma unroll
            for (int mi = 0; mi < kNRows; ++mi) {
                float mx = -INFINITY;
                #pragma unroll
                for (int ni = 0; ni < kNC; ++ni) { mx = max(mx, max(s0(mi, ni), s1(mi, ni))); }
                mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                nm[r][mi] = (mx == -INFINITY) ? 0.f : -mx;
            }
        };
        auto exp_seeded = [&](AccC& acc, int r) __attribute__((always_inline)) {
            Tensor s_rc = make_tensor(acc.data(), flash::convert_layout_acc_rowcol(acc.layout()));
            pp_sync();
            #pragma unroll
            for (int mi = 0; mi < kNRows; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < kNC; ++ni) { s_rc(mi, ni) = ex2_approx(s_rc(mi, ni) + nm[r][mi]); }
            }
            warpgroup_fence_operand(acc);
            pp_arrive();
        };
        // Rescale rows whose softmax sum exceeds 2^60.
        auto l_check = [&](AccC& pend, int r_pend) __attribute__((always_inline)) {
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                warpgroup_fence_operand(acc_o[r]);
                Tensor o_rc = make_tensor(acc_o[r].data(), flash::convert_layout_acc_rowcol(acc_o[r].layout()));
                bool big = false;
                #pragma unroll
                for (int mi = 0; mi < kNRows; ++mi) { big |= (o_rc(mi, kColL) > 0x1p+60f); }
                if (__any_sync(0xffffffffu, big)) {
                    Tensor p_rc = make_tensor(pend.data(), flash::convert_layout_acc_rowcol(pend.layout()));
                    #pragma unroll
                    for (int mi = 0; mi < kNRows; ++mi) {
                        bool const b_ = o_rc(mi, kColL) > 0x1p+60f;
                        float const f = b_ ? 0x1p-64f : 1.f;
                        nm[r][mi] += b_ ? -64.f : 0.f;
                        #pragma unroll
                        for (int ni = 0; ni < kNColsO; ++ni) { o_rc(mi, ni) *= f; }
                        if (r == r_pend) {
                            #pragma unroll
                            for (int ni = 0; ni < kNC; ++ni) { p_rc(mi, ni) *= f; }
                        }
                    }
                }
                warpgroup_fence_operand(acc_o[r]);
            }
        };
        auto st_of = [](auto tc, auto rc) { return Int<2 * ((1 + decltype(tc)::value) % 3) + decltype(rc)::value>{}; };

        // Handle chunk k = k0 + dd: issue QK for chunk k + 2, exponentiate chunk k, and issue PV for chunk k - 1.
        auto body = [&](auto ddc, int jbase, OpK const& tK, OpV const& tV) __attribute__((always_inline)) {
            constexpr int dd = decltype(ddc)::value;
            constexpr int bq = dd & 3, bn = (dd + 2) & 3, bp = (dd + 3) & 3;
            constexpr int pb = (dd + 1) & 1;
            constexpr int t = dd / 4, r = (dd >> 1) & 1, c = dd & 1;
            constexpr int dd2 = dd + 2, t2 = dd2 / 4, r2 = (dd2 >> 1) & 1, c2 = dd2 & 1;
            constexpr int ddp = (dd + 11) % 12, tp = ddp / 4, rp = (ddp >> 1) & 1, cpv = ddp & 1;
            constexpr int ddo = (dd + 9) % 12, to = ddo / 4, ro = (ddo >> 1) & 1, co = ddo & 1;
            stamp(1);
            if constexpr (!T::kInitAcc && (r == 0 || T::kBiasReload)) { load_bias_half(Int<c>{}, (1 + t) % 3); }
            int const j2 = jbase + t2;
            if constexpr (T::kBiasF32) {
                if constexpr ((dd2 & 3) == 0) { if (j2 < n_live) { pipe_bias.wait_full((1 + t2) % 3, uint32_t((j2 / 3) & 1)); } }
                init_acc_f32(accC[bn], Int<c2>{}, (1 + t2) % 3);
            }
            if constexpr (dd != 0) { warpgroup_wait<1>(); }
            warpgroup_fence_operand(accC[bq]);
            // Chunk k-3's PV GEMM must finish reading this buffer before it is overwritten.
            warpgroup_fence_operand(PCb[pb]);
            // Release a K/V stage once both of its chunks are done.
            if constexpr (co == 1) { pipe_kv.release(decltype(st_of(Int<to>{}, Int<ro>{}))::value, wg_leader); }
            // Release the previous tile's bias stage.
            if constexpr ((dd & 3) == 0) { __syncwarp(); pipe_bias.release(t % 3, lane == 0); }
            if (j2 < n_live) {
                if constexpr ((dd2 & 3) == 0 && !T::kBiasF32) { pipe_bias.wait_full((1 + t2) % 3, uint32_t((j2 / 3) & 1)); }
                if constexpr (c2 == 0) { pipe_kv.wait_full(decltype(st_of(Int<t2 % 3>{}, Int<r2>{}))::value, uint32_t((j2 / 3) & 1)); }
            }
            if constexpr (T::kInitAcc && !T::kBiasF32) { init_acc(accC[bn], Int<c2>{}, (1 + t2) % 3); }
            // Past the last tile, this reads stale shared memory and is unused.
            issue_qk(accC[bn], tK, Int<r2>{}, Int<c2>{}, st_of(Int<t2 % 3>{}, Int<r2>{}));
            stamp(5);
            if constexpr (!T::kInitAcc) { pp_sync(); }
            stamp(7);
            exp_core(accC[bq], Int<r>{}, Int<c>{});
            if constexpr (!T::kInitAcc) { pp_arrive(); }
            stamp(6);
            pack_chunk(accC[bp], PCb[pb]);
            issue_pvc(PCb[pb], tV, Int<rp>{}, Int<cpv>{}, st_of(Int<tp>{}, Int<rp>{}));
            stamp(2);
        };
        auto drain = [&]() __attribute__((always_inline)) {
            warpgroup_wait<0>();
            warpgroup_fence_operand(acc_o[0]); warpgroup_fence_operand(acc_o[1]); warpgroup_fence_operand(accC[3]);
            warpgroup_fence_operand(PCb[0]); warpgroup_fence_operand(PCb[1]);
            l_check(accC[3], 1);
        };

        // Prologue: process tile 0, using its exact row max as the exponent shift.
        OpK const tK0 = mk_K(params.zero); OpV const tV0 = mk_V(params.zero);
        pipe_bias.wait_full(0, 0); pipe_kv.wait_full(0, 0);
        if constexpr (T::kBiasF32) { init_acc_f32(accC[0], _0{}, 0); init_acc_f32(accC[1], _1{}, 0); } else if constexpr (T::kInitAcc) { init_acc(accC[0], _0{}, 0); init_acc(accC[1], _1{}, 0); } else { load_bias_half(_0{}, 0); load_bias_half(_1{}, 0); }
        issue_qk(accC[0], tK0, _0{}, _0{}, _0{}); issue_qk(accC[1], tK0, _0{}, _1{}, _0{});
        warpgroup_wait<0>();
        warpgroup_fence_operand(accC[0]); warpgroup_fence_operand(accC[1]);
        affine(accC[0], _0{}); affine(accC[1], _1{});
        seed_row(accC[0], accC[1], 0);
        pipe_kv.wait_full(1, 0);
        if constexpr (T::kBiasF32) { init_acc_f32(accC[2], _0{}, 0); init_acc_f32(accC[3], _1{}, 0); } else if constexpr (T::kInitAcc) { init_acc(accC[2], _0{}, 0); init_acc(accC[3], _1{}, 0); }
        issue_qk(accC[2], tK0, _1{}, _0{}, _1{}); issue_qk(accC[3], tK0, _1{}, _1{}, _1{});
        exp_seeded(accC[0], 0); pack_chunk(accC[0], PCb[0]); issue_pvc(PCb[0], tV0, _0{}, _0{}, _0{});
        exp_seeded(accC[1], 0); pack_chunk(accC[1], PCb[1]); issue_pvc(PCb[1], tV0, _0{}, _1{}, _0{});
        warpgroup_wait<0>();
        warpgroup_fence_operand(accC[2]); warpgroup_fence_operand(accC[3]); warpgroup_fence_operand(PCb[0]); warpgroup_fence_operand(PCb[1]); warpgroup_fence_operand(acc_o[0]);
        affine(accC[2], _0{}); affine(accC[3], _1{});
        seed_row(accC[2], accC[3], 1);
        if (n_live > 1) { pipe_bias.wait_full(1, 0); pipe_kv.wait_full(2, 0); }
        if constexpr (T::kBiasF32) { init_acc_f32(accC[0], _0{}, 1); init_acc_f32(accC[1], _1{}, 1); } else if constexpr (T::kInitAcc) { init_acc(accC[0], _0{}, 1); init_acc(accC[1], _1{}, 1); }
        issue_qk(accC[0], tK0, _0{}, _0{}, _2{}); issue_qk(accC[1], tK0, _0{}, _1{}, _2{});
        exp_seeded(accC[2], 1); pack_chunk(accC[2], PCb[0]); issue_pvc(PCb[0], tV0, _1{}, _0{}, _1{});
        exp_seeded(accC[3], 1);
        warpgroup_wait<0>();
        warpgroup_fence_operand(accC[0]); warpgroup_fence_operand(accC[1]); warpgroup_fence_operand(accC[2]); warpgroup_fence_operand(accC[3]);
        warpgroup_fence_operand(PCb[0]); warpgroup_fence_operand(PCb[1]); warpgroup_fence_operand(acc_o[0]); warpgroup_fence_operand(acc_o[1]);

        // Each iteration handles up to 12 chunks (3 tiles).
        #pragma unroll 1
        for (int k0 = 4, jbase = 1; k0 < K_total; k0 += 12, jbase += 3) {
            int const left = K_total - k0;  // Always a multiple of 4.
            int const zoff = params.zero * k0;  // Always 0, but opaque to the compiler.
            OpK const tK = mk_K(zoff); OpV const tV = mk_V(zoff);
            body(Int<0>{}, jbase, tK, tV); body(Int<1>{}, jbase, tK, tV); body(Int<2>{}, jbase, tK, tV);  body(Int<3>{}, jbase, tK, tV);
            if (left == 4) { drain(); break; }
            body(Int<4>{}, jbase, tK, tV); body(Int<5>{}, jbase, tK, tV); body(Int<6>{}, jbase, tK, tV);  body(Int<7>{}, jbase, tK, tV);
            if (left == 8) { drain(); break; }
            body(Int<8>{}, jbase, tK, tV); body(Int<9>{}, jbase, tK, tV); body(Int<10>{}, jbase, tK, tV); body(Int<11>{}, jbase, tK, tV);
            drain();
        }
        {  // The last chunk is exponentiated in accC[3] but not yet packed.
            int const m3 = (n_live - 1) % 3;
            auto finish = [&](auto m3c) __attribute__((always_inline)) {
                constexpr int st0 = 2 * decltype(m3c)::value;
                pack_chunk(accC[3], PCb[1]);
                issue_pvc(PCb[1], tV0, _1{}, _1{}, Int<st0 + 1>{});
                warpgroup_wait<0>();
                warpgroup_fence_operand(acc_o[0]); warpgroup_fence_operand(acc_o[1]);
                // Release the last tile's K/V stages and bias slot, which the loop did not release.
                pipe_kv.release(st0, wg_leader); pipe_kv.release(st0 + 1, wg_leader);
                __syncwarp(); pipe_bias.release(decltype(m3c)::value, lane == 0);
            };
            if (m3 == 0) { finish(_0{}); } else if (m3 == 1) { finish(_1{}); } else { finish(_2{}); }
        }
    } else {
    int npend = 0;
    for (int jl = 0; jl < n_live; ++jl) { tile(jl, npend); }
    drain((n_live - 1) % T::kRing, npend);
    }

    // Epilogue: normalize the output and store it as bf16.
    stamp(19);
    if constexpr (T::kMaxFree) {
        if (params.counters != nullptr && lane == 0 && n_exact_steps != 0) { atomicAdd(params.counters, (unsigned long long)n_exact_steps); }
    }
    int const e_bh = blockIdx.z, e_b = e_bh / params.H, e_h = e_bh % params.H, e_qtile = blockIdx.x, e_i0 = blockIdx.y * R;
    int const e_lane = threadIdx.x % 32, e_tidx = threadIdx.x - 128;
    int const e_row0 = (e_tidx / 128) * 64 + ((e_tidx % 128) / 32) * 16 + e_lane / 4, e_col0 = 2 * (e_lane % 4);
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        int const i = e_i0 + r;
        if (i >= params.N || e_qtile >= params.n_qtiles) { continue; }
        Tensor o_rc = make_tensor(acc_o[r].data(), flash::convert_layout_acc_rowcol(acc_o[r].layout()));
        Element* obase = params.out + (int64_t)e_b * params.so_b + (int64_t)i * params.so_n + (int64_t)e_h * params.so_h;
        #pragma unroll
        for (int mi = 0; mi < kNRows; ++mi) {
            float const l = o_rc(mi, kColL);
            float const inv = l > 0.f ? 1.f / l : 0.f;
            int const q = e_qtile * kBlockM + e_row0 + 8 * mi;
            if (q < params.S) {
                Element* orow = obase + (int64_t)q * params.so_s;
                #pragma unroll
                for (int ni = 0; ni < kColL; ni += 2) {
                    int const d = e_col0 + 8 * (ni / 2);
                    __nv_bfloat162 v2 = __floats2bfloat162_rn(o_rc(mi, ni) * inv, o_rc(mi, ni + 1) * inv);
                    *reinterpret_cast<__nv_bfloat162*>(orow + d) = v2;
                }
            }
        }
    }
    stamp(20);
}


#ifdef TRIATTN_MICROBENCH
// Measure wgmma throughput for this kernel's GEMM shapes.
// kKind selects QK, PV, both, or the N = 32 PV GEMM. Each warpgroup writes its clock count to out.
template <class T, int kKind, int kPipe>
__global__ void __launch_bounds__(256, 1) wgmma_bench_kernel(int iters, unsigned long long* out) {
    using namespace cute;
    using Element = typename T::Element;
    extern __shared__ char smem_raw[];
    typename T::SharedStorage& shared = *reinterpret_cast<typename T::SharedStorage*>(smem_raw);
    int const tid = threadIdx.x, cwg = tid / 128, thread_idx = tid;
    for (int i = tid; i < (int)sizeof(typename T::SharedStorage) / 4; i += 256) { reinterpret_cast<uint32_t*>(smem_raw)[i] = 0x3c003c00u; }
    __syncthreads();
    typename T::TiledMmaQK tiled_mma_qk;
    typename T::TiledMmaPV tiled_mma_pv;
    auto wg_layout = make_layout(make_shape(Int<T::kNumMmaWG>{}), make_stride(Int<128>{}));
    auto wg_mma_qk = tiled_mma_qk.get_slice(wg_layout(cwg));
    auto wg_mma_pv = tiled_mma_pv.get_slice(wg_layout(cwg));
    Tensor sQ = make_tensor(make_smem_ptr(shared.smem_q.data()), typename T::SmemLayoutQ{});
    Tensor sK = make_tensor(make_smem_ptr(shared.smem_k.data()), typename T::SmemLayoutK{});
    Tensor sVt = make_tensor(make_smem_ptr(shared.smem_v.data()), typename T::SmemLayoutVt{});
    Tensor tSrQ = wg_mma_qk.partition_fragment_A(sQ);
    Tensor tSrK = wg_mma_qk.partition_fragment_B(sK);
    Tensor tOrV = wg_mma_pv.partition_fragment_B(sVt);
    using AccS = decltype(partition_fragment_C(tiled_mma_qk, make_shape(Int<T::kBlockM>{}, Int<T::kBlockN>{})));
    using AccO = decltype(partition_fragment_C(tiled_mma_pv, make_shape(Int<T::kBlockM>{}, Int<T::kHeadDimV>{})));
    using TiledMma32 = typename T::TiledMmaPV32;
    TiledMma32 tiled_mma_32; auto wg_mma_32 = tiled_mma_32.get_slice(wg_layout(cwg));
    Tensor sV32 = make_tensor(make_smem_ptr(shared.smem_v.data()), typename T::SmemLayoutVload1{});
    Tensor tOrV32 = wg_mma_32.partition_fragment_B(sV32);
    using AccO32 = decltype(partition_fragment_C(tiled_mma_32, make_shape(Int<T::kBlockM>{}, Int<T::kHeadDim>{})));
    AccS acc_s[2]; AccO acc_o[2]; AccO32 acc_32[2];
    auto tOrP_a = make_tensor_like<Element>(make_tensor(acc_s[0].data(), flash::convert_layout_acc_Aregs<typename T::TiledMmaPV>(acc_s[0].layout())));
    auto tOrP_b = make_tensor_like<Element>(tOrP_a);
    clear(acc_o[0]); clear(acc_o[1]); clear(acc_32[0]); clear(acc_32[1]); clear(tOrP_a); clear(tOrP_b);
    warpgroup_fence_operand(acc_o[0]); warpgroup_fence_operand(acc_o[1]); warpgroup_fence_operand(acc_32[0]); warpgroup_fence_operand(acc_32[1]);
    auto kloop = [&](auto& mma, auto const& tA, auto const& tB, auto& tC, bool zero) {
        mma.accumulate_ = zero ? GMMA::ScaleOut::Zero : GMMA::ScaleOut::One;
        CUTE_UNROLL
        for (int kb = 0; kb < size<2>(tA); ++kb) { cute::gemm(mma, tA(_, _, kb), tB(_, _, kb), tC); mma.accumulate_ = GMMA::ScaleOut::One; }
    };
    auto group = [&](int it) {
        warpgroup_fence_operand(acc_s[0]); warpgroup_fence_operand(acc_s[1]);
        warpgroup_arrive();
        if constexpr (kKind == 0 || kKind == 2) {
            { auto tQ = tSrQ(_, _, _, _0{}); auto tK = tSrK(_, _, _, 0); kloop(tiled_mma_qk, tQ, tK, acc_s[0], true); }
            { auto tQ = tSrQ(_, _, _, _1{}); auto tK = tSrK(_, _, _, 1); kloop(tiled_mma_qk, tQ, tK, acc_s[1], true); }
        }
        if constexpr (kKind == 1 || kKind == 2) {
            { auto tV = tOrV(_, _, _, 0); kloop(tiled_mma_pv, tOrP_a, tV, acc_o[0], false); }
            { auto tV = tOrV(_, _, _, 1); kloop(tiled_mma_pv, tOrP_b, tV, acc_o[1], false); }
        }
        if constexpr (kKind == 3) {
            kloop(tiled_mma_32, tOrP_a, tOrV32, acc_32[0], false);
            kloop(tiled_mma_32, tOrP_b, tOrV32, acc_32[1], false);
        }
        warpgroup_commit_batch();
        warpgroup_fence_operand(acc_s[0]); warpgroup_fence_operand(acc_s[1]);
        warpgroup_fence_operand(acc_o[0]); warpgroup_fence_operand(acc_o[1]); warpgroup_fence_operand(acc_32[0]); warpgroup_fence_operand(acc_32[1]);
    };
    __syncthreads();
    unsigned long long t0 = clock64();
    for (int g = 0; g < kPipe; ++g) { group(g); }
    for (int it = kPipe; it < iters; ++it) { warpgroup_wait<kPipe - 1>(); group(it); }
    warpgroup_wait<0>();
    unsigned long long t1 = clock64();
    if (tid % 128 == 0) { out[blockIdx.x * 2 + cwg] = t1 - t0; }
    if (iters < 0) {  // Keep the results from being optimized away.
        float acc = 0.f;
        for (int i = 0; i < size(acc_o[0]); ++i) acc += acc_o[0](i) + acc_o[1](i);
        for (int i = 0; i < size(acc_s[0]); ++i) acc += acc_s[0](i) + acc_s[1](i);
        for (int i = 0; i < size(acc_32[0]); ++i) acc += acc_32[0](i) + acc_32[1](i);
        out[0] = (unsigned long long)acc;
    }
}

#endif  // TRIATTN_MICROBENCH

}  // namespace triattn
