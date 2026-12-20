// C ABI for the sm_80 triangle attention XLA FFI kernels.
#ifndef TRIATTN_SM80_ABI_H_
#define TRIATTN_SM80_ABI_H_
#include <stdint.h>
#define TRIATTN_SM80_ABI_VERSION 1
#ifdef __cplusplus
extern "C" {
#endif
typedef struct TriattnSm80Call {
  int32_t abi_version;
  int32_t B, N, H, S, D;  // Logical shape [B, N, H, S, D], D in {16, 32, 64}.
  int32_t bias_dtype;  // 0 = fp32, 1 = bf16. The bias [B, H, S, S] must be contiguous.
  int32_t has_mask;  // The optional u8 mask [B, N, S] must be contiguous, and nonzero means attend.
  int32_t want_lse;
  float scale;
  int64_t sq[4], sk[4], sv[4], so[4];  // Element strides for (B, N, H, S). D has stride 1.
  const void *q, *k, *v, *bias, *mask;
  void* out;
  void* lse;
  void* bias_staged;  // Scratch fp32 [B, H, S128, S64], with S rounded up to multiples of 128 and 64.
  void* fix;  // Scratch int32 buffer of at least triattn_sm80_xla_fix_elems(B, N, H, S, D) elements.
  int64_t fix_elems;
  void* census;
  void* keyany;
  void* rows;
  void* maskw;
  void* rgflag;  // Scratch int32 [B*N], used only when `has_mask` is set.
  void* stream;                    /* cudaStream_t */
  int32_t small_used;
  char err[512];
} TriattnSm80Call;
int triattn_sm80_xla_fwd(TriattnSm80Call* c);
typedef int (*triattn_sm80_fwd_fn)(TriattnSm80Call*);
int64_t triattn_sm80_xla_fix_elems(int B, int N, int H, int S, int D);
int triattn_sm80_xla_dims(int* out3);
int triattn_sm80_xla_geometry(int D, int small, int* out10);
const char* triattn_sm80_xla_describe(void);
#ifdef __cplusplus
}
#endif
#endif
