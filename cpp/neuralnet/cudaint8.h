// Optional INT8 tensor-core path for the transformer blocks of the CUDA backend (cudaUseInt8).
// Runs the attention QKV projection and both FFN projections as W8A8 INT8 GEMMs (CUTLASS,
// int8 x int8 -> int32, dequantized to FP16 in the epilogue) instead of FP16 GEMMs.
//
// Quantization is symmetric: weights per output channel, computed once at model load, and
// activations per token, computed on the fly by the kernel that produces the GEMM input (the
// pre-norm RMSNorm, or the SwiGLU). No calibration data is needed. Before quantizing, the
// reduction dimension is rotated in blocks of 128 by a normalized Walsh-Hadamard transform H,
// applied to both the weights (once, on the host) and the activations (in the quantize kernels).
// Since H is orthogonal, (X H)(W H)^T == X W^T, but the rotation spreads outlier channels across
// the block, which makes the 8-bit per-token and per-channel scales far less lossy.
//
// Implemented in cudaint8.cu, which is compiled only when the build finds the vendored CUTLASS
// (CMake defines USE_CUTLASS_FUSED_FFN), so call sites must be guarded on that define.

#ifndef NEURALNET_CUDAINT8_H_
#define NEURALNET_CUDAINT8_H_

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace CudaInt8 {
  // Size of the Hadamard rotation blocks. The reduction dimension of every INT8 GEMM must be a
  // multiple of it.
  constexpr int HADAMARD_BLOCK = 128;

  // A packed weight buffer holds int8 weights [N, K] row-major, then at the next 256-byte
  // boundary the float per-output-channel scales [N].
  inline size_t packedWeightBytes(int N, int K) {
    return (((size_t)N * (size_t)K + 255u) & ~size_t(255u)) + (size_t)N * sizeof(float);
  }
  inline const int8_t* packedWeightPtr(const void* buf) {
    return reinterpret_cast<const int8_t*>(buf);
  }
  inline const float* packedScalePtr(const void* buf, int N, int K) {
    return reinterpret_cast<const float*>(
      reinterpret_cast<const uint8_t*>(buf) + (((size_t)N * (size_t)K + 255u) & ~size_t(255u)));
  }

  // Whether the INT8 kernels actually work on the current device: runs tiny GEMMs with every
  // tile configuration and checks their output, guarding against the same hazard as
  // CudaFusedFFN::supportedOnCurrentDevice (pre-sm_80 PTX JIT-compiling to an empty stub).
  // Synchronous, so the result is cached per device and only the first call on a device probes.
  bool supportedOnCurrentDevice();

  // Whether a GEMM with weights [N, K] can run in INT8: K a multiple of HADAMARD_BLOCK, N a
  // multiple of 8, and supported by every tile configuration. Depends only on shape, so callers
  // decide at model load and commit to weight layouts accordingly.
  bool supportsShape(int N, int K);

  // Rotate and quantize row-major float weights W[N, K] on the host into a packed buffer of
  // packedWeightBytes(N, K) bytes. Requires supportsShape(N, K).
  void packWeightsHost(const float* wRowMajor, int N, int K, uint8_t* outPacked);

  // D[M, N] = half(float(A[M, K] @ W[N, K]^T) * rowScale[M] * wScale[N] (+ float(residual[M, N])))
  // with A and rowScale as produced by the quantize functions below and W, wScale from
  // packWeightsHost. residual may be nullptr, or may alias D. Pointers must be 16-byte aligned.
  // Throws std::runtime_error on failure.
  void runGemm(
    const int8_t* A, const float* rowScale,
    const void* packedW,
    const half* residual, half* D,
    int M, int N, int K,
    cudaStream_t stream
  );

  // Pre-norm RMSNorm (gain, no bias) of trunk [M, C] to rotated INT8 [M, C] + rowScale[M],
  // zeroing rows whose mask is 0. If residualDelta is non-null, first trunk += residualDelta * mask
  // in place, rounded to FP16 as by customCudaMaskedResidualAddRMSNormNHWC. mask may be nullptr.
  // Requires C % HADAMARD_BLOCK == 0.
  void rmsNormToInt8(
    half* trunk, const half* residualDelta,
    const half* gain, const half* mask,
    int8_t* out, float* rowScale,
    int M, int C, float epsilon,
    cudaStream_t stream
  );

  // SwiGLU of upGate [M, 2*C] (row m holds linear1's C outputs, then the gate's C outputs):
  // SiLU(linear1) * gate, to rotated INT8 [M, C] + rowScale[M]. Requires C % HADAMARD_BLOCK == 0.
  void swiGLUToInt8(
    const half* upGate,
    int8_t* out, float* rowScale,
    int M, int C,
    cudaStream_t stream
  );
}

#endif  // NEURALNET_CUDAINT8_H_
