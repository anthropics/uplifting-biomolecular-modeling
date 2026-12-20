// C ABI between the XLA launcher and the sm_90a triangle-attention kernel.
//
// Pointers are device pointers and must be on the same GPU as `stream`.
#ifndef TRIATTN_M1_ABI_H_
#define TRIATTN_M1_ABI_H_
#include <stdint.h>
#define TRIATTN_M1_ABI_VERSION 1
#ifdef __cplusplus
extern "C" {
#endif
typedef struct TriattnM1Call {
  int32_t abi_version;
  int32_t B, N, H, S;
  int32_t bias_dtype;  // 0 = fp32, 1 = bf16. The bias [B, H, S, S] must be contiguous because no strides are passed.
  int32_t has_mask;  // The u8 mask [B, N, S] must be contiguous. Nonzero mask entries mean attend.
  float scale;
  // Element strides, not bytes, for dims (B, N, H, S). The head dim must have stride 1.
  int64_t sq[4], sk[4], sv[4], so[4];
  const void *q, *k, *v, *bias, *mask;
  void* out;
  void* bias_staged;  // Scratch, fp32 [B*H, nq, W4, 4096] with nq = ceil(S/128) and W4 = 4*(nq+1).
  void* fix;  // Scratch, int32 [1 + 3*n_ctas] with n_ctas = nq * ((N+2)/3 + 1) * B*H.
  void* fix_total;
  void* words;
  void* keyany;
  void* rowkind;
  void* kcend;
  void* kcstart;
  void* rowkc0;
  void* rowkc1;
  void* counts;
  void* stream;                    /* cudaStream_t */
  char err[512];
} TriattnM1Call;
// Return 0 on success, otherwise nonzero with `err` filled.
int triattn_m1_xla_fwd(TriattnM1Call* c);
typedef int (*triattn_m1_fwd_fn)(TriattnM1Call*);
const char* triattn_m1_xla_describe(void);
int64_t triattn_m1_xla_smem_bytes(int flags);
#ifdef __cplusplus
}
#endif
#endif
