// Launchers for the Enformer custom CUDA kernels behind the TensorFlow ops.
#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

namespace edm {

// Output `y` may alias input `x`.
cudaError_t LaunchScaleShiftGelu(cudaStream_t stream, const float* x, const float* scale, const float* shift, float* y,
                                 int64_t rows, int C);

cudaError_t LaunchSoftmaxPool2(cudaStream_t stream, const float* x, const float* logits, float* y, int64_t P, int C);

// Compute Y[m, n] = sum_k X[m, k] * W[k, n] for m < M - T (float32, the stock
// pooling-logits kernel's accumulation order: ops/README.md); rows M-T .. M-1 of Y are copied from tail (T*N
// floats). X is [M, K], W is [K, N] and Y is [M, N], all contiguous. Enformer uses K = N in {768 ..
// 1536}, multiples of 128.
cudaError_t LaunchPoolLogits(cudaStream_t stream, const float* X, const float* W, float* Y, int M, int K, int N, const float* tail, int T);

cudaError_t LaunchBiasResidual(cudaStream_t stream, const float* y, const float* bias, const float* res, float* out, int64_t rows, int C, int assoc);
// Requires 1024 <= N < 4096 columns.
// The LayerNorm follows TensorFlow's Mean / SquaredDifference / Mean / batch_normalization
// arithmetic in its GPU kernels' order.
cudaError_t LaunchLayerNorm(cudaStream_t stream, const float* x, const float* gamma, const float* beta, float* y, int64_t rows, int N, float epsilon);

// Row-wise softmax of `content + rel_shift(rel)` with TensorFlow's Softmax arithmetic. `out` may
// alias `content`. `L` must equal `kRelShiftSoftmaxCols`.
constexpr int kRelShiftSoftmaxCols = 1536;
cudaError_t LaunchRelShiftSoftmax(cudaStream_t stream, const float* content, const float* rel, float* out, int64_t rows, int L);

cudaError_t LaunchBiasScaleShiftGelu(cudaStream_t stream, const float* x, const float* bias, const float* scale, const float* shift, float* y,
                                     int64_t rows, int C);
cudaError_t LaunchBiasGelu(cudaStream_t stream, const float* x, const float* bias, float* y, int64_t rows, int C);
cudaError_t LaunchSoftmaxPool2Gelu(cudaStream_t stream, const float* x, const float* logits, const float* scale, const float* shift, float* y,
                                   int64_t P, int C);
cudaError_t LaunchBias2Residual(cudaStream_t stream, const float* y, const float* bias, const float* res, const float* res_bias, float* out, int64_t rows, int C);

enum Act : int { kActRelu = 0, kActSoftplus = 1 };
cudaError_t LaunchBiasAct(cudaStream_t stream, const float* x, const float* bias, float* y, int64_t rows, int C, int act);

// Requires T*K <= 2^31-1 and B*H <= 65535.
cudaError_t LaunchQScaleBias(cudaStream_t stream, const float* q, float scale, const float* bias_w, const float* bias_r, float* qw, float* qr,
                             int64_t B, int H, int64_t T, int K);

}  // namespace edm
