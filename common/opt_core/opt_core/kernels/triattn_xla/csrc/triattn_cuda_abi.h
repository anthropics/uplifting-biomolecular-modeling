// Plain C interface between the XLA FFI launcher and the CUDA library.
#ifndef TRIATTN_CUDA_ABI_H_
#define TRIATTN_CUDA_ABI_H_

#define TRIATTN_CUDA_ABI_VERSION 1
#define TRIATTN_CUDA_ABI_LSE_VERSION 2

#ifdef __cplusplus
extern "C" {
#endif

typedef struct TriattnCudaCall {
  int abi_version;
  void* stream;
  const void* q; const void* k; const void* v;  // bf16 [B,N,H,S,D] if layout 0, else [B,N,S,H,D].
  const void* bias;
  const void* mask;
  int bias_dtype; int layout;
  long long B, N, H, S, D, bias_B;
  void* out;
  void* bias_staged; void* keyany; void* rowkind; void* irr; void* rgflag; void* ktend; void* mtab; void* ctab; void* ktendr; void* fix;
  long long fix_elems;
  float scale;
  int dbg;
  char err[512];
  // ABI version 2 only: fp32 [B,N,H,S] base-2 log-sum-exp. Kept last so the version 1 struct layout is unchanged.
  void* lse;
} TriattnCudaCall;

typedef int (*triattn_cuda_fwd_fn)(TriattnCudaCall*);

int triattn_mw_cuda_fwd(TriattnCudaCall* c);
int triattn_mw_cuda_fwd_lse(TriattnCudaCall* c);
long long triattn_mw_cuda_fix_elems(long long B, long long N, long long H, long long S);
long long triattn_mw_cuda_smem_bytes(void);
const char* triattn_mw_cuda_describe(void);

#ifdef __cplusplus
}
#endif
#endif  /* TRIATTN_CUDA_ABI_H_ */
