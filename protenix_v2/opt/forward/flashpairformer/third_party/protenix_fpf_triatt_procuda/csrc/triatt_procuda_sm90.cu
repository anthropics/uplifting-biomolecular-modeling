// SM90 triangle-attention prologue: LayerNorm of z [NI, NJ, 256] bf16, then the q, k, v, g and pair
// bias projections.
//
// For the ending node, z is a transposed view. LayerNorm follows upstream's fast_layernorm.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace f1v2 {


constexpr int BI = 8, BJ = 16, BM = BI * BJ;  // Tile shape. Each (i, j) pair is one row.
constexpr int C = 256, H = 8, D = 32, HD = H * D, HB = 16;
constexpr int NCH_QKVG = 16;  // 16 chunks of 64 columns for q, k, v, g, plus one bias chunk.
constexpr int NCH = NCH_QKVG + 1;
constexpr int THREADS = 416;  // Two consumer warpgroups, one producer warpgroup and one weight loader warp.
constexpr int WSLOTS = 3;
constexpr int NSTG = 2;
constexpr int CP_ROWS = 16;
constexpr int A_BYTES = BM * C * 2;  // Normalized z tile, with 128-byte swizzle.
constexpr int WSLOT_BYTES = 64 * C * 2;
constexpr int STG_BYTES = 8192;
constexpr int CP_BYTES = CP_ROWS * C * 2;
constexpr int OFF_A = 0, OFF_W = A_BYTES, OFF_STG = OFF_W + WSLOTS * WSLOT_BYTES, OFF_CP = OFF_STG + 2 * NSTG * STG_BYTES, OFF_BAR = OFF_CP + 4 * CP_BYTES;
constexpr int BAR_AFULL = 0, BAR_AEMPTY = 8, BAR_WFULL = 16, BAR_WEMPTY = 16 + 8 * WSLOTS;
constexpr int SMEM_BYTES = OFF_BAR + 16 + 16 * WSLOTS + 64;

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count)); }
__device__ __forceinline__ void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
__device__ __forceinline__ void mbar_arrive_expect_tx(uint32_t bar, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
    asm volatile("{\n .reg .pred P1;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, %2;\n @P1 bra.uni DONE_%=;\n bra.uni WAIT_%=;\n DONE_%=:\n}"
                 :: "r"(bar), "r"(parity), "r"(0x989680) : "memory");
}
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void fence_barrier_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
__device__ __forceinline__ void named_bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }

__device__ __forceinline__ void tma_load_2d(uint32_t dst, const CUtensorMap* tm, int c0, int c1, uint32_t bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :: "r"(dst), "l"(reinterpret_cast<uint64_t>(tm)), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
__device__ __forceinline__ void cp_async_16(uint32_t dst, const void* src, uint32_t src_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void tma_load_3d(uint32_t dst, const CUtensorMap* tm, int c0, int c1, int c2, uint32_t bar) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
                 :: "r"(dst), "l"(reinterpret_cast<uint64_t>(tm)), "r"(c0), "r"(c1), "r"(c2), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma_store_4d(const CUtensorMap* tm, uint32_t src, int c0, int c1, int c2, int c3) {
    asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.bulk_group [%0, {%2, %3, %4, %5}], [%1];"
                 :: "l"(reinterpret_cast<uint64_t>(tm)), "r"(src), "r"(c0), "r"(c1), "r"(c2), "r"(c3) : "memory");
}
__device__ __forceinline__ void tma_store_3d(const CUtensorMap* tm, uint32_t src, int c0, int c1, int c2) {
    asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];"
                 :: "l"(reinterpret_cast<uint64_t>(tm)), "r"(src), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__device__ __forceinline__ void bulk_commit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void bulk_wait_read() { asm volatile("cp.async.bulk.wait_group.read %0;" :: "n"(N) : "memory"); }
template <int N> __device__ __forceinline__ void bulk_wait() { asm volatile("cp.async.bulk.wait_group %0;" :: "n"(N) : "memory"); }

__device__ __forceinline__ uint64_t make_desc(uint32_t saddr) {
    // K-major, 128-byte swizzle, 1024 B between 8-row groups.
    return static_cast<uint64_t>((saddr & 0x3FFFF) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
template <int N> __device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
// Keep accumulator registers from moving across wgmma completion, as in CUTLASS warpgroup_fence_operand.
__device__ __forceinline__ void fence_acc(float (&d)[32]) {
    #pragma unroll
    for (int i = 0; i < 32; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}
__device__ __forceinline__ void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};" :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
    __nv_bfloat162 p2 = __floats2bfloat162_rn(lo, hi); return *reinterpret_cast<uint32_t*>(&p2);
}
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}

// Compute one 64-column chunk over K=256 with A in registers.
//
// The first wgmma overwrites the accumulator, and K steps run in ascending order.
__device__ __forceinline__ void mma_chunk_n64(float (&d)[32], const uint32_t (&a)[16][4], uint64_t dB) {
    asm volatile(
        "{\n .reg .pred pf, pt;\n"
        " setp.ne.b32 pf, %112, 0;\n setp.eq.b32 pt, %112, 0;\n"
        " wgmma.fence.sync.aligned;\n"
        " wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %96, pf, 1, 1, 0;\n"
        " wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%36,%37,%38,%39}, %97, pt, 1, 1, 0;\n"
        " wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%40,%41,%42,%43}, %98, pt, 1, 1, 0;\n"
        " wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%44,%45,%46,%47}, %99, pt, 1, 1, 0;\n"
        " wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%48,%49,%50,%51}, %100, pt, 1, 1, 0;\n"
        " wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%52,%53,%54,%55}, %101, pt, 1, 1, 0;\n"
        " wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%56,%57,%58,%59}, %102, pt, 1, 1, 0;\n"
        " wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%60,%61,%62,%63}, %103, pt, 1, 1, 0;\n"
        " wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%64,%65,%66,%67}, %104, pt, 1, 1, 0;\n"
        " wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%68,%69,%70,%71}, %105, pt, 1, 1, 0;\n"
        " wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%72,%73,%74,%75}, %106, pt, 1, 1, 0;\n"
        " wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%76,%77,%78,%79}, %107, pt, 1, 1, 0;\n"
        " wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%80,%81,%82,%83}, %108, pt, 1, 1, 0;\n"
        " wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%84,%85,%86,%87}, %109, pt, 1, 1, 0;\n"
        " wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%88,%89,%90,%91}, %110, pt, 1, 1, 0;\n"
        " wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%92,%93,%94,%95}, %111, pt, 1, 1, 0;\n"
        " wgmma.commit_group.sync.aligned;\n}"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "r"(a[0][0]), "r"(a[0][1]), "r"(a[0][2]), "r"(a[0][3]), "r"(a[1][0]), "r"(a[1][1]), "r"(a[1][2]), "r"(a[1][3]), "r"(a[2][0]), "r"(a[2][1]), "r"(a[2][2]), "r"(a[2][3]), "r"(a[3][0]), "r"(a[3][1]), "r"(a[3][2]), "r"(a[3][3]), "r"(a[4][0]), "r"(a[4][1]), "r"(a[4][2]), "r"(a[4][3]), "r"(a[5][0]), "r"(a[5][1]), "r"(a[5][2]), "r"(a[5][3]), "r"(a[6][0]), "r"(a[6][1]), "r"(a[6][2]), "r"(a[6][3]), "r"(a[7][0]), "r"(a[7][1]), "r"(a[7][2]), "r"(a[7][3]), "r"(a[8][0]), "r"(a[8][1]), "r"(a[8][2]), "r"(a[8][3]), "r"(a[9][0]), "r"(a[9][1]), "r"(a[9][2]), "r"(a[9][3]), "r"(a[10][0]), "r"(a[10][1]), "r"(a[10][2]), "r"(a[10][3]), "r"(a[11][0]), "r"(a[11][1]), "r"(a[11][2]), "r"(a[11][3]), "r"(a[12][0]), "r"(a[12][1]), "r"(a[12][2]), "r"(a[12][3]), "r"(a[13][0]), "r"(a[13][1]), "r"(a[13][2]), "r"(a[13][3]), "r"(a[14][0]), "r"(a[14][1]), "r"(a[14][2]), "r"(a[14][3]), "r"(a[15][0]), "r"(a[15][1]), "r"(a[15][2]), "r"(a[15][3]),
          "l"(dB + (uint64_t)0), "l"(dB + (uint64_t)2), "l"(dB + (uint64_t)4), "l"(dB + (uint64_t)6), "l"(dB + (uint64_t)512), "l"(dB + (uint64_t)514), "l"(dB + (uint64_t)516), "l"(dB + (uint64_t)518), "l"(dB + (uint64_t)1024), "l"(dB + (uint64_t)1026), "l"(dB + (uint64_t)1028), "l"(dB + (uint64_t)1030), "l"(dB + (uint64_t)1536), "l"(dB + (uint64_t)1538), "l"(dB + (uint64_t)1540), "l"(dB + (uint64_t)1542), "r"(0));
}
// Compute the 16-column bias chunk over K=256 with A in registers.
__device__ __forceinline__ void mma_chunk_n16(float (&d)[32], const uint32_t (&a)[16][4], uint64_t dB) {
    asm volatile(
        "{\n .reg .pred pf, pt;\n"
        " setp.ne.b32 pf, %88, 0;\n setp.eq.b32 pt, %88, 0;\n"
        " wgmma.fence.sync.aligned;\n"
        " wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %72, pf, 1, 1, 0;\n"
        " wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%12,%13,%14,%15}, %73, pt, 1, 1, 0;\n"
        " wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17,%18,%19}, %74, pt, 1, 1, 0;\n"
        " wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%20,%21,%22,%23}, %75, pt, 1, 1, 0;\n"
        " wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%24,%25,%26,%27}, %76, pt, 1, 1, 0;\n"
        " wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%28,%29,%30,%31}, %77, pt, 1, 1, 0;\n"
        " wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%32,%33,%34,%35}, %78, pt, 1, 1, 0;\n"
        " wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%36,%37,%38,%39}, %79, pt, 1, 1, 0;\n"
        " wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%40,%41,%42,%43}, %80, pt, 1, 1, 0;\n"
        " wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%44,%45,%46,%47}, %81, pt, 1, 1, 0;\n"
        " wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%48,%49,%50,%51}, %82, pt, 1, 1, 0;\n"
        " wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%52,%53,%54,%55}, %83, pt, 1, 1, 0;\n"
        " wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%56,%57,%58,%59}, %84, pt, 1, 1, 0;\n"
        " wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%60,%61,%62,%63}, %85, pt, 1, 1, 0;\n"
        " wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%64,%65,%66,%67}, %86, pt, 1, 1, 0;\n"
        " wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%68,%69,%70,%71}, %87, pt, 1, 1, 0;\n"
        " wgmma.commit_group.sync.aligned;\n}"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a[0][0]), "r"(a[0][1]), "r"(a[0][2]), "r"(a[0][3]), "r"(a[1][0]), "r"(a[1][1]), "r"(a[1][2]), "r"(a[1][3]), "r"(a[2][0]), "r"(a[2][1]), "r"(a[2][2]), "r"(a[2][3]), "r"(a[3][0]), "r"(a[3][1]), "r"(a[3][2]), "r"(a[3][3]), "r"(a[4][0]), "r"(a[4][1]), "r"(a[4][2]), "r"(a[4][3]), "r"(a[5][0]), "r"(a[5][1]), "r"(a[5][2]), "r"(a[5][3]), "r"(a[6][0]), "r"(a[6][1]), "r"(a[6][2]), "r"(a[6][3]), "r"(a[7][0]), "r"(a[7][1]), "r"(a[7][2]), "r"(a[7][3]), "r"(a[8][0]), "r"(a[8][1]), "r"(a[8][2]), "r"(a[8][3]), "r"(a[9][0]), "r"(a[9][1]), "r"(a[9][2]), "r"(a[9][3]), "r"(a[10][0]), "r"(a[10][1]), "r"(a[10][2]), "r"(a[10][3]), "r"(a[11][0]), "r"(a[11][1]), "r"(a[11][2]), "r"(a[11][3]), "r"(a[12][0]), "r"(a[12][1]), "r"(a[12][2]), "r"(a[12][3]), "r"(a[13][0]), "r"(a[13][1]), "r"(a[13][2]), "r"(a[13][3]), "r"(a[14][0]), "r"(a[14][1]), "r"(a[14][2]), "r"(a[14][3]), "r"(a[15][0]), "r"(a[15][1]), "r"(a[15][2]), "r"(a[15][3]),
          "l"(dB + (uint64_t)0), "l"(dB + (uint64_t)2), "l"(dB + (uint64_t)4), "l"(dB + (uint64_t)6), "l"(dB + (uint64_t)128), "l"(dB + (uint64_t)130), "l"(dB + (uint64_t)132), "l"(dB + (uint64_t)134), "l"(dB + (uint64_t)256), "l"(dB + (uint64_t)258), "l"(dB + (uint64_t)260), "l"(dB + (uint64_t)262), "l"(dB + (uint64_t)384), "l"(dB + (uint64_t)386), "l"(dB + (uint64_t)388), "l"(dB + (uint64_t)390), "r"(0));
}

// Namespace protenix_ln is from Protenix's protenix/model/layer_norm/kernel/layer_norm_cuda_kernel.cu
// (Apache-2.0).
// Copyright 2024 ByteDance and/or its affiliates.
// Copyright 2020 The OneFlow Authors.
// Copyright 2021- HPC-AI Technology Inc.
// Modified by Anthropic PBC (last changed 2026-12-12): normalizes rows of 256 values held in registers.
namespace protenix_ln {

// Arithmetic that rounds once per call and treats subnormal numbers as zero.
__device__ __forceinline__ float add(float a, float b) {
  float y;
  asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));
  return y;
}

__device__ __forceinline__ float sub(float a, float b) {
  float y;
  asm("sub.rn.ftz.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));
  return y;
}

__device__ __forceinline__ float mul(float a, float b) {
  float y;
  asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));
  return y;
}

__device__ __forceinline__ float mul_add(float a, float b, float c) {
  float y;
  asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(y) : "f"(a), "f"(b), "f"(c));
  return y;
}

// The GPU's approximation of 1 / sqrt(a).
__device__ __forceinline__ float fast_rsqrt(float a) {
  float y;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(a));
  return y;
}

// Apply Protenix's LayerNorm to R rows of 256 values, in place.
//
// The whole warp must call this. Lane l holds columns 8l to 8l + 7 of each row x, of the weight w and
// of the bias b, all converted from bf16. The caller converts the results to bf16.
//
// Follows LayerNormForwardV2 in Protenix 2.0.0's layer_norm_cuda_kernel.cu.
template <int R>
__device__ __forceinline__ void layer_norm_rows(float (&x)[R][8], const float (&w)[8], const float (&b)[8], float eps) {
  // Find the mean of this lane's values and their sum of squared deviations, as in WelfordOnline.
  float mean[R] = {}, m2[R] = {};
  for (int r = 0; r < R; ++r) {
    for (int i = 0; i < 8; ++i) {
      const float delta = sub(x[r][i], mean[r]);
      mean[r] = mul_add(delta, 1.f / (i + 1), mean[r]);
      m2[r] = mul_add(delta, sub(x[r][i], mean[r]), m2[r]);
    }
  }

  // Combine the lanes, as in WelfordWarpAllReduce. Each step merges two groups of `count` values.
  for (int mask = 16, count = 8; mask >= 1; mask /= 2, count *= 2) {
    for (int r = 0; r < R; ++r) {
      const float other_mean = __shfl_xor_sync(0xffffffff, mean[r], mask);
      const float other_m2 = __shfl_xor_sync(0xffffffff, m2[r], mask);
      const float delta = sub(other_mean, mean[r]);
      mean[r] = mul_add(delta, 0.5f, mean[r]);
      m2[r] = add(m2[r], mul_add(mul(mul(delta, delta), count), 0.5f, other_m2));
    }
  }

  // Normalize, then apply the weight and the bias.
  for (int r = 0; r < R; ++r) {
    const float variance = fmaxf(mul(m2[r], 1.f / 256), 0.f);
    const float inv_std = fast_rsqrt(add(variance, eps));
    for (int i = 0; i < 8; ++i) x[r][i] = mul_add(mul(sub(x[r][i], mean[r]), inv_std), w[i], b[i]);
  }
}

}  // namespace protenix_ln

struct Params {
    const __nv_bfloat16* Z; long long s_zi, s_zj;  // Element strides along i and j. Channels are contiguous.
    int NI, NJ;
    const __nv_bfloat16* lnw; const __nv_bfloat16* lnb; float eps;
    float* bias; long long NIP, NJP;
    int n_tiles, n_tj;
};

// Write chunk c: q, k, v, g by TMA store, bias by direct stores.
__device__ __forceinline__ void epilogue_chunk(float (&a)[32], int c, int wg, int w4, int frow, int fcol2, bool elected, uint32_t stg_base,
                                               const CUtensorMap* tmQ, const CUtensorMap* tmK, const CUtensorMap* tmV, const CUtensorMap* tmG,
                                               int i0, int j0, const Params& P) {
    fence_acc(a);
    const int lane = frow * 4 + fcol2;
    if (c < NCH_QKVG) {
        // This buffer is free, since chunk c-2's store has finished reading it.
        const uint32_t stg = stg_base + (c % NSTG) * STG_BYTES;
        // Write the accumulators to the swizzled staging buffer as bf16.
        const int mrow = lane & 7, msel = lane >> 3;
        const int jr = (msel & 1) * 8 + mrow;
        #pragma unroll
        for (int gq = 0; gq < 4; ++gq) {
            const int cb = 2 * gq + (msel >> 1);
            uint32_t addr;
            if (c < 12) { const int R = ((cb >> 2) * 4 + w4) * 16 + jr; addr = stg + R * 64 + (((cb & 3) ^ ((R >> 1) & 3)) << 4); }
            else        { const int R = w4 * 16 + jr;                    addr = stg + R * 128 + ((cb ^ (R & 7)) << 4); }
            stsm_x4(addr, pack_bf16(a[8 * gq + 0], a[8 * gq + 1]), pack_bf16(a[8 * gq + 2], a[8 * gq + 3]),
                          pack_bf16(a[8 * gq + 4], a[8 * gq + 5]), pack_bf16(a[8 * gq + 6], a[8 * gq + 7]));
        }
        fence_proxy_async();  // Make staging writes visible to the TMA store.
        // Earlier TMA stores must finish reading the staging buffer before it is reused.
        if (elected) bulk_wait_read<0>();
        named_bar_sync(1 + wg, 128);
        if (elected) {
            if (c < 12) {
                const int which = c >> 2, h0 = (c & 3) * 2;
                const CUtensorMap* tm = which == 0 ? tmQ : (which == 1 ? tmK : tmV);
                tma_store_4d(tm, stg, 0, j0, i0, h0);
            } else {
                tma_store_3d(tmG, stg, (c - 12) * 64, j0, i0);
            }
            bulk_commit();
        }
    } else {
        // Bias is rounded to bf16, stored as fp32 at bias[(h*NIP + i)*NJP + j].
        const int i = i0 + w4;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int j = j0 + frow + 8 * half;
            if (i < P.NI && j < P.NJ) {
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int h = 2 * fcol2 + e;
                    const float v = __bfloat162float(__float2bfloat16_rn(a[2 * half + e]));
                    P.bias[((long long)h * P.NIP + i) * P.NJP + j] = v;
                }
            }
        }
    }
}

__global__ void __launch_bounds__(THREADS, 1)
f1v2_kernel(const __grid_constant__ CUtensorMap tmW, const __grid_constant__ CUtensorMap tmWB,
            const __grid_constant__ CUtensorMap tmQ, const __grid_constant__ CUtensorMap tmK, const __grid_constant__ CUtensorMap tmV,
            const __grid_constant__ CUtensorMap tmG, const __grid_constant__ Params P)
{
    extern __shared__ __align__(1024) uint8_t smem[];
    const uint32_t sbase = smem_u32(smem);
    const uint32_t sA = sbase + OFF_A, sW = sbase + OFF_W, sSTG = sbase + OFF_STG, sCP = sbase + OFF_CP, sBAR = sbase + OFF_BAR;
    const int tid = threadIdx.x, lane = tid & 31;
    const int warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
    const int wg = warp >> 2;
    const int my_tiles = ((int)blockIdx.x < P.n_tiles) ? (P.n_tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x : 0;

    if (tid == 0) {
        mbar_init(sBAR + BAR_AFULL, 4);
        // Each of the 8 consumer warps arrives after copying its rows of A into registers.
        mbar_init(sBAR + BAR_AEMPTY, 8);
        // BAR_WFULL waits for the TMA loads, and BAR_WEMPTY for both consumer warpgroups.
        #pragma unroll
        for (int s = 0; s < WSLOTS; ++s) { mbar_init(sBAR + BAR_WFULL + 8 * s, 1); mbar_init(sBAR + BAR_WEMPTY + 8 * s, 2); }
        fence_barrier_init();
    }
    __syncthreads();

    if (warp == 12) {
        // Weight loader warp: stream each chunk's weights through the TMA ring.
        if (lane == 0) {
            const uint32_t total_chunks = (uint32_t)my_tiles * NCH;
            for (uint32_t g = 0; g < total_chunks; ++g) {
                const uint32_t slot = g % WSLOTS, u = g / WSLOTS;
                // Wait until both consumer warpgroups have released this slot.
                mbar_wait(sBAR + BAR_WEMPTY + 8 * slot, (u & 1) ^ 1);
                const uint32_t dst = sW + slot * WSLOT_BYTES, fb = sBAR + BAR_WFULL + 8 * slot;
                const int cn = (int)(g % NCH);
                if (cn < NCH_QKVG) {
                    mbar_arrive_expect_tx(fb, 64 * C * 2);
                    #pragma unroll
                    for (int kc = 0; kc < 4; ++kc) tma_load_2d(dst + kc * 8192, &tmW, kc * 64, cn * 64, fb);
                } else {
                    mbar_arrive_expect_tx(fb, HB * C * 2);
                    #pragma unroll
                    for (int kc = 0; kc < 4; ++kc) tma_load_2d(dst + kc * 2048, &tmWB, kc * 64, 0, fb);
                }
            }
        }
        return;
    }
    if (wg == 2) {
        // Producers: load z rows, normalize them with LayerNormForwardV2 arithmetic, and write bf16
        // into the swizzled A tile.
        const int pw = warp - 8;
        float wv[8], bv[8];
        {
            uint4 wq = *reinterpret_cast<const uint4*>(P.lnw + 8 * lane), bq = *reinterpret_cast<const uint4*>(P.lnb + 8 * lane);
            const __nv_bfloat16* wp = reinterpret_cast<const __nv_bfloat16*>(&wq); const __nv_bfloat16* bp = reinterpret_cast<const __nv_bfloat16*>(&bq);
            #pragma unroll
            for (int e = 0; e < 8; ++e) { wv[e] = __bfloat162float(wp[e]); bv[e] = __bfloat162float(bp[e]); }
        }
        const int kc = lane >> 3, unit = lane & 7;
        const uint32_t abase = sA + kc * 16384;
        const uint32_t cpbase = sCP + pw * CP_BYTES + lane * 16;
        constexpr int PR = 2;
        static_assert(32 % PR == 0 && CP_ROWS % PR == 0 && CP_ROWS > PR, "ring/PR");
        const int nrows = my_tiles * 32;
        const long long sj2 = P.s_zj * 2;
        auto row_src = [&](int R, uint32_t& nbytes) -> const char* {
            const int lt = R >> 5, r = pw * 32 + (R & 31);
            const int tile = (int)blockIdx.x + lt * (int)gridDim.x;
            const int ti = tile / P.n_tj, tj = tile - ti * P.n_tj;
            const int i = ti * BI + (r >> 4), j = tj * BJ + (r & 15);
            const bool valid = (R < nrows) && (i < P.NI) && (j < P.NJ);
            nbytes = valid ? 16u : 0u;
            return valid ? (reinterpret_cast<const char*>(P.Z) + ((long long)i * P.s_zi) * 2 + (long long)j * sj2 + 16 * lane) : reinterpret_cast<const char*>(P.Z);
        };
        auto issue_rows = [&](int R0) {  // Rows past the end copy 0 bytes so commit-group counts stay uniform.
            #pragma unroll
            for (int u = 0; u < PR; ++u) {
                uint32_t nb; const char* src = row_src(R0 + u, nb);
                cp_async_16(cpbase + ((R0 + u) % CP_ROWS) * (C * 2), src, nb);
            }
            cp_async_commit();
        };
        constexpr int AHEAD = CP_ROWS / PR - 1;
        #pragma unroll
        for (int g = 0; g < AHEAD; ++g) issue_rows(g * PR);
        #pragma unroll 1
        for (int R0 = 0; R0 < nrows; R0 += PR) {
            const int lt = R0 >> 5, q0 = R0 & 31;
            issue_rows(R0 + AHEAD * PR);
 
            cp_async_wait<AHEAD>();
            uint4 cur[PR];
            #pragma unroll
            for (int u = 0; u < PR; ++u)
                asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(cur[u].x), "=r"(cur[u].y), "=r"(cur[u].z), "=r"(cur[u].w) : "r"(cpbase + ((R0 + u) % CP_ROWS) * (C * 2)) : "memory");
 
            // Wait until consumers have copied the previous tile out of A.
            if (q0 == 0) mbar_wait(sBAR + BAR_AEMPTY, (lt & 1) ^ 1);
 
            float x[PR][8];
            #pragma unroll
            for (int u = 0; u < PR; ++u) {
                const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(&cur[u]);
                #pragma unroll
                for (int e = 0; e < 8; ++e) x[u][e] = __bfloat162float(xp[e]);
            }
            protenix_ln::layer_norm_rows<PR>(x, wv, bv, P.eps);
            #pragma unroll
            for (int u = 0; u < PR; ++u) {
                const int r = pw * 32 + q0 + u;
                uint32_t packed[4];
                #pragma unroll
                for (int e = 0; e < 8; e += 2) packed[e >> 1] = pack_bf16(x[u][e], x[u][e + 1]);
                asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" :: "r"(abase + r * 128 + ((unit ^ (r & 7)) << 4)), "r"(packed[0]), "r"(packed[1]), "r"(packed[2]), "r"(packed[3]) : "memory");
            }
 
            // mbar_arrive makes the writes above visible to consumers.
            if (q0 + PR == 32) { __syncwarp(); if (lane == 0) mbar_arrive(sBAR + BAR_AFULL); }
        }
        cp_async_wait<0>();
        return;
    }

    const int wtid = tid & 127;
    const int w4 = warp & 3;
    const int frow = lane >> 2, fcol2 = lane & 3;
    const bool elected = (wtid == 0);
    const uint32_t stg_base = sSTG + wg * NSTG * STG_BYTES;
    const int arow = wg * 64 + w4 * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
    const uint32_t a_rowbase = sA + arow * 128;
    const int a_uhi = lane >> 4, a_sw = arow & 7;

    auto waitB = [&](uint32_t g) {
        const uint32_t slot = g % WSLOTS, u = g / WSLOTS;
        mbar_wait(sBAR + BAR_WFULL + 8 * slot, u & 1);
        return make_desc(sW + slot * WSLOT_BYTES);
    };
    auto retire = [&](uint32_t g) {
        if (elected) mbar_arrive(sBAR + BAR_WEMPTY + 8 * (g % WSLOTS));
    };
    uint32_t afr[16][4];  // A fragments: 16 k-steps x 4 registers.
    float acc0[32], accB[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) { acc0[i] = 0.f; accB[i] = 0.f; }
    uint32_t gc = 0;
    int lt = 0;
    for (int tile = blockIdx.x; tile < P.n_tiles; tile += gridDim.x, ++lt, gc += NCH) {
        const int ti = tile / P.n_tj, tj = tile - ti * P.n_tj;
        const int i0 = ti * BI + wg * 4, j0 = tj * BJ;
        mbar_wait(sBAR + BAR_AFULL, lt & 1);
 
        #pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            const int u = 2 * (ks & 3) + a_uhi;
            ldsm_x4(afr[ks], a_rowbase + (ks >> 2) * 16384 + ((u ^ a_sw) << 4));
        }
        __syncwarp();
        // This warp's rows are in registers, so producers may overwrite A.
        if (lane == 0) mbar_arrive(sBAR + BAR_AEMPTY);
 

        // The two consumer warpgroups alternate on the tensor cores.
        #pragma unroll 1
        for (int c = 0; c < NCH_QKVG; ++c) {
 const uint64_t dB = waitB(gc + c); 
 mma_chunk_n64(acc0, afr, dB); 
 wgmma_wait<0>(); fence_acc(acc0); retire(gc + c); 
 epilogue_chunk(acc0, c, wg, w4, frow, fcol2, elected, stg_base, &tmQ, &tmK, &tmV, &tmG, i0, j0, P); 
        }
        {   const uint64_t dB = waitB(gc + 16);
            mma_chunk_n16(accB, afr, dB);
            wgmma_wait<0>(); fence_acc(accB); retire(gc + 16);
            epilogue_chunk(accB, 16, wg, w4, frow, fcol2, elected, stg_base, &tmQ, &tmK, &tmV, &tmG, i0, j0, P);
        }
    }
    if (elected) bulk_wait<0>();  // Wait for all TMA stores before shared memory is released.
}

}  // namespace f1v2

typedef CUresult (*EncodeTiledFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*, const cuuint32_t*, const cuuint32_t*,
                                  CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static EncodeTiledFn g_encode = nullptr;
static int get_encode() {
    if (g_encode) return 0;
    cudaDriverEntryPointQueryResult qr;
    void* fn = nullptr;
    cudaError_t e = cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fn, cudaEnableDefault, &qr);
    if (e != cudaSuccess || fn == nullptr || qr != cudaDriverEntryPointSuccess) return -1;
    g_encode = reinterpret_cast<EncodeTiledFn>(fn);
    return 0;
}
static int encode(CUtensorMap* tm, CUtensorMapDataType dt, int rank, void* base, const cuuint64_t* dims, const cuuint64_t* strides_bytes,
                  const cuuint32_t* box, CUtensorMapSwizzle sw) {
    cuuint32_t estr[5] = {1, 1, 1, 1, 1};
    CUresult r = g_encode(tm, dt, rank, base, dims, strides_bytes, box, estr, CU_TENSOR_MAP_INTERLEAVE_NONE, sw,
                          CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    return r == CUDA_SUCCESS ? 0 : (int)r;
}

extern "C" {

// Launch the triangle-attention prologue kernel.
//
// Returns 0 on success, 1000*k + CUresult if tensor map k fails to encode, or a negative value on
// other errors.
int f1v2_launch(const void* Z, long long s_zi, long long s_zj, int NI, int NJ,
                const void* lnw, const void* lnb, float eps,
                const void* Wqkvg, const void* Wb,
                // Element strides of q, k, v along i and h. The j stride is D.
                void* Q, void* K, void* V, long long q_si, long long q_sh,
                void* G, long long g_si,  // g element (i, j, c) is at i*g_si + j*HD + c.
                float* bias, long long NIP, long long NJP,
                void* stream_ptr, int grid_ctas)
{
    using namespace f1v2;
    if (get_encode() != 0) return -1;
    static bool attr_done = false;
    if (!attr_done) {
        if (cudaFuncSetAttribute(f1v2_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES) != cudaSuccess) return -2;
        attr_done = true;
    }
    CUtensorMap tmW, tmWB, tmQ, tmK, tmV, tmG;
    {
        cuuint64_t dims[2] = {(cuuint64_t)C, (cuuint64_t)(4 * HD)}; cuuint64_t str[1] = {(cuuint64_t)C * 2}; cuuint32_t box[2] = {64, 64};
        int r = encode(&tmW, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(Wqkvg), dims, str, box, CU_TENSOR_MAP_SWIZZLE_128B); if (r) return 1000 + r;
    }
    {
        cuuint64_t dims[2] = {(cuuint64_t)C, (cuuint64_t)HB}; cuuint64_t str[1] = {(cuuint64_t)C * 2}; cuuint32_t box[2] = {64, (cuuint32_t)HB};
        int r = encode(&tmWB, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(Wb), dims, str, box, CU_TENSOR_MAP_SWIZZLE_128B); if (r) return 2000 + r;
    }
    {
        cuuint64_t dims[4] = {(cuuint64_t)D, (cuuint64_t)NJ, (cuuint64_t)NI, (cuuint64_t)H};
        cuuint64_t str[3] = {(cuuint64_t)D * 2, (cuuint64_t)q_si * 2, (cuuint64_t)q_sh * 2};
        cuuint32_t box[4] = {(cuuint32_t)D, (cuuint32_t)BJ, 4, 2};
        int r;
        r = encode(&tmQ, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 4, Q, dims, str, box, CU_TENSOR_MAP_SWIZZLE_64B); if (r) return 3000 + r;
        r = encode(&tmK, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 4, K, dims, str, box, CU_TENSOR_MAP_SWIZZLE_64B); if (r) return 4000 + r;
        r = encode(&tmV, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 4, V, dims, str, box, CU_TENSOR_MAP_SWIZZLE_64B); if (r) return 5000 + r;
    }
    {
        cuuint64_t dims[3] = {(cuuint64_t)HD, (cuuint64_t)NJ, (cuuint64_t)NI};
        cuuint64_t str[2] = {(cuuint64_t)HD * 2, (cuuint64_t)g_si * 2};
        cuuint32_t box[3] = {64, (cuuint32_t)BJ, 4};
        int r = encode(&tmG, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, G, dims, str, box, CU_TENSOR_MAP_SWIZZLE_128B); if (r) return 6000 + r;
    }
    Params P;
    P.Z = reinterpret_cast<const __nv_bfloat16*>(Z); P.s_zi = s_zi; P.s_zj = s_zj; P.NI = NI; P.NJ = NJ;
    P.lnw = reinterpret_cast<const __nv_bfloat16*>(lnw); P.lnb = reinterpret_cast<const __nv_bfloat16*>(lnb); P.eps = eps;
    P.bias = bias; P.NIP = NIP; P.NJP = NJP;    const int n_ti = (NI + BI - 1) / BI, n_tj = (NJ + BJ - 1) / BJ;
    P.n_tiles = n_ti * n_tj; P.n_tj = n_tj;
    int grid = grid_ctas < P.n_tiles ? grid_ctas : P.n_tiles;
    if (grid < 1) grid = 1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    f1v2_kernel<<<grid, THREADS, SMEM_BYTES, stream>>>(tmW, tmWB, tmQ, tmK, tmV, tmG, P);
    cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? 0 : -(int)e;
}

int f1v2_smem_bytes() { return f1v2::SMEM_BYTES; }

}  // extern "C"
