// INT8 implementation of the transformer projections for the CUDA backend (see cudaint8.h).
//
// GEMMs: CUTLASS 2.x-style Sm80 tensor-op GEMMs, int8 x int8 -> int32, with an epilogue visitor
// tree that multiplies the int32 accumulator by the per-token activation scale and the per-channel
// weight scale, optionally adds an FP16 residual, and stores FP16. Three tile configurations are
// instantiated, chosen by problem size in runGemm.
//
// Quantize kernels: each fuses the op that produces the GEMM input (RMSNorm, or SwiGLU) with the
// block-128 Walsh-Hadamard rotation and the per-token absmax INT8 quantization, so the FP16 input
// is never written to global memory. A 128-element block is held by one warp, 4 consecutive
// elements per lane: two butterfly stages run within a lane and five across lanes via
// __shfl_xor_sync, with no shared memory. The trunk and FFN widths of the tf3-b11c768 nets (384
// and 1152) have specialized vectorized kernels, and other multiples of 128 use generic kernels.

#include "../neuralnet/cudaint8.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "cutlass/cutlass.h"
#include "cutlass/gemm/gemm.h"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/default_gemm_universal_with_visitor.h"
#include "cutlass/epilogue/threadblock/fusion/visitors.hpp"

namespace {

//------------------------------------------------------------------------------
// GEMM

template <int TB_M, int TB_N, int TB_K, int W_M, int W_N, int W_K, int STAGES, bool ADD_RESIDUAL>
struct Int8Gemm {
  using TBShape = cutlass::gemm::GemmShape<TB_M, TB_N, TB_K>;
  using WShape = cutlass::gemm::GemmShape<W_M, W_N, W_K>;
  using IShape = cutlass::gemm::GemmShape<16, 8, 32>;
  using Swizzle = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;

  using OutputTileThreadMap =
    cutlass::epilogue::threadblock::OutputTileThreadLayout<TBShape, WShape, cutlass::half_t, 8, 1>;
  using AccFetch = cutlass::epilogue::threadblock::VisitorAccFetch;
  // Per-token scale, broadcast along N.
  using RowScale = cutlass::epilogue::threadblock::
    VisitorColBroadcast<OutputTileThreadMap, float, cute::Stride<cute::_1, cute::_0, cute::_0>>;
  // Per-output-channel weight scale, broadcast along M.
  using WScale = cutlass::epilogue::threadblock::
    VisitorRowBroadcast<OutputTileThreadMap, float, cute::Stride<cute::_0, cute::_1, cute::_0>>;
  using MulScales = cutlass::epilogue::threadblock::Sm80EVT<
    cutlass::epilogue::threadblock::
      VisitorCompute<cutlass::multiplies, float, float, cutlass::FloatRoundStyle::round_to_nearest>,
    RowScale,
    WScale>;
  using Dequant = cutlass::epilogue::threadblock::Sm80EVT<
    cutlass::epilogue::threadblock::
      VisitorCompute<cutlass::multiplies, float, float, cutlass::FloatRoundStyle::round_to_nearest>,
    AccFetch,
    MulScales>;
  using LoadResidual = cutlass::epilogue::threadblock::
    VisitorAuxLoad<OutputTileThreadMap, cutlass::half_t, cute::Stride<int64_t, cute::_1, int64_t>>;
  using AddResidual = cutlass::epilogue::threadblock::Sm80EVT<
    cutlass::epilogue::threadblock::
      VisitorCompute<cutlass::plus, float, float, cutlass::FloatRoundStyle::round_to_nearest>,
    Dequant,
    LoadResidual>;
  using StoreD = cutlass::epilogue::threadblock::VisitorAuxStore<
    OutputTileThreadMap,
    cutlass::half_t,
    cutlass::FloatRoundStyle::round_to_nearest,
    cute::Stride<int64_t, cute::_1, int64_t>>;
  using EVT = std::conditional_t<
    ADD_RESIDUAL,
    cutlass::epilogue::threadblock::Sm80EVT<StoreD, AddResidual>,
    cutlass::epilogue::threadblock::Sm80EVT<StoreD, Dequant>>;

  using GemmKernel = typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
    int8_t, cutlass::layout::RowMajor, cutlass::ComplexTransform::kNone, 16,
    int8_t, cutlass::layout::ColumnMajor, cutlass::ComplexTransform::kNone, 16,
    cutlass::half_t, cutlass::layout::RowMajor, 8,
    int32_t, float,
    cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    TBShape, WShape, IShape, EVT, Swizzle, STAGES,
    cutlass::arch::OpMultiplyAddSaturate, 1>::GemmKernel;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

  static typename Gemm::Arguments makeArgs(
    const int8_t* A, const float* rowScale,
    const int8_t* W, const float* wScale,
    const half* residual, half* D,
    int M, int N, int K
  ) {
    typename RowScale::Arguments rowArgs{rowScale, 1.0f, {cute::_1{}, cute::_0{}, cute::_0{}}};
    typename WScale::Arguments wArgs{wScale, 1.0f, {cute::_0{}, cute::_1{}, cute::_0{}}};
    typename MulScales::Arguments mulArgs{rowArgs, wArgs, {}};
    typename Dequant::Arguments dequantArgs{{}, mulArgs, {}};
    typename StoreD::Arguments storeArgs{(cutlass::half_t*)D, {int64_t(N), cute::_1{}, int64_t(M) * N}};
    // A is [M, K] row-major and W is [N, K] row-major (= [K, N] column-major), so both leading
    // dimensions are K.
    if constexpr(ADD_RESIDUAL) {
      typename LoadResidual::Arguments residualArgs{
        (cutlass::half_t*)residual, cutlass::half_t(0), {int64_t(N), cute::_1{}, int64_t(M) * N}};
      typename AddResidual::Arguments addArgs{dequantArgs, residualArgs, {}};
      typename EVT::Arguments evtArgs{addArgs, storeArgs};
      return typename Gemm::Arguments(
        cutlass::gemm::GemmUniversalMode::kGemm, {M, N, K}, 1,
        evtArgs, A, W, nullptr, nullptr, 0, 0, 0, 0, K, K, 0, 0);
    }
    else {
      (void)residual;
      typename EVT::Arguments evtArgs{dequantArgs, storeArgs};
      return typename Gemm::Arguments(
        cutlass::gemm::GemmUniversalMode::kGemm, {M, N, K}, 1,
        evtArgs, A, W, nullptr, nullptr, 0, 0, 0, 0, K, K, 0, 0);
    }
  }

  // can_implement depends on the dimensions and on operand alignment. M does not affect it beyond
  // positivity, so a fixed representative M stands in for the runtime batch. The dummy pointers
  // carry the 16-byte alignment that the backend's device allocations guarantee. The GEMM is run
  // without a workspace, so shapes that would need one are rejected too.
  static bool supportsShape(int N, int K) {
    const int8_t* dummyInt8 = reinterpret_cast<const int8_t*>(uintptr_t(256));
    const float* dummyFloat = reinterpret_cast<const float*>(uintptr_t(256));
    half* dummyHalf = reinterpret_cast<half*>(uintptr_t(256));
    auto args = makeArgs(dummyInt8, dummyFloat, dummyInt8, dummyFloat, dummyHalf, dummyHalf, 128, N, K);
    return Gemm::can_implement(args) == cutlass::Status::kSuccess && Gemm::get_workspace_size(args) == 0;
  }

  static cutlass::Status run(
    const int8_t* A, const float* rowScale,
    const int8_t* W, const float* wScale,
    const half* residual, half* D,
    int M, int N, int K,
    cudaStream_t stream
  ) {
    auto args = makeArgs(A, rowScale, W, wScale, residual, D, M, N, K);
    Gemm op;
    cutlass::Status status = op.initialize(args, nullptr, stream);
    if(status == cutlass::Status::kSuccess)
      status = op.run(stream);
    return status;
  }
};

// Tile configurations: threadblock MxNxK, warp MxNxK, stages.
template <bool R> using Int8Gemm128x128 = Int8Gemm<128, 128, 64, 64, 64, 64, 3, R>;
template <bool R> using Int8Gemm128x64 = Int8Gemm<128, 64, 64, 64, 32, 64, 4, R>;
template <bool R> using Int8Gemm64x64 = Int8Gemm<64, 64, 64, 32, 32, 64, 5, R>;

template <bool R>
cutlass::Status runGemmTiled(
  const int8_t* A, const float* rowScale,
  const int8_t* W, const float* wScale,
  const half* residual, half* D,
  int M, int N, int K,
  cudaStream_t stream
) {
  // Smaller tiles keep the SMs busy at small M (fewer than two 19x19 boards per batch), larger
  // tiles amortize better at large M. Thresholds from benchmarks of the tf3-b11c768 shapes
  // (N in {384, 1152, 2304}, K in {384, 1152}) on L4, L40S and A100.
  if(M < 722)
    return Int8Gemm64x64<R>::run(A, rowScale, W, wScale, residual, D, M, N, K, stream);
  if(N < 768)
    return Int8Gemm128x64<R>::run(A, rowScale, W, wScale, residual, D, M, N, K, stream);
  return Int8Gemm128x128<R>::run(A, rowScale, W, wScale, residual, D, M, N, K, stream);
}

//------------------------------------------------------------------------------
// Device helpers

__device__ __forceinline__ float warpReduceSum(float v) {
#pragma unroll
  for(int offset = 16; offset > 0; offset >>= 1)
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  return v;
}

__device__ __forceinline__ float warpReduceMax(float v) {
#pragma unroll
  for(int offset = 16; offset > 0; offset >>= 1)
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
  return v;
}

constexpr float INV_SQRT_128 = 0.08838834764831845f;

// In-place normalized Walsh-Hadamard transform (Sylvester order, scaled by 1/sqrt(128)) of one
// 128-element block held by a full warp, lane L holding elements 4L..4L+3. Must be called by all
// 32 lanes. Bits 0-1 of the element index are within a lane, bits 2-6 are the lane index.
__device__ __forceinline__ void hadamard128Warp(float v[4]) {
  const float a0 = v[0] + v[1];
  const float b0 = v[0] - v[1];
  const float a1 = v[2] + v[3];
  const float b1 = v[2] - v[3];
  v[0] = a0 + a1;
  v[1] = b0 + b1;
  v[2] = a0 - a1;
  v[3] = b0 - b1;
  const int lane = threadIdx.x & 31;
#pragma unroll
  for(int mask = 1; mask <= 16; mask <<= 1) {
    const bool upper = (lane & mask) != 0;
#pragma unroll
    for(int i = 0; i < 4; i++) {
      const float other = __shfl_xor_sync(0xffffffffu, v[i], mask);
      v[i] = upper ? other - v[i] : v[i] + other;
    }
  }
#pragma unroll
  for(int i = 0; i < 4; i++)
    v[i] *= INV_SQRT_128;
}

// Host version for the weights, same ordering and scaling as hadamard128Warp.
void hadamard128Host(float* x) {
  for(int len = 1; len < 128; len <<= 1) {
    for(int i = 0; i < 128; i += 2 * len) {
      for(int j = i; j < i + len; j++) {
        const float u = x[j];
        const float v = x[j + len];
        x[j] = u + v;
        x[j + len] = u - v;
      }
    }
  }
  for(int i = 0; i < 128; i++)
    x[i] *= INV_SQRT_128;
}

__device__ __forceinline__ uint32_t quantizePack4(const float x[4], float invScale) {
  uint32_t packed = 0;
#pragma unroll
  for(int i = 0; i < 4; i++) {
    const int q = __float2int_rn(fminf(fmaxf(x[i] * invScale, -127.0f), 127.0f));
    packed |= (static_cast<uint32_t>(q) & 0xFFu) << (i * 8);
  }
  return packed;
}

// Absmax to (scale, 1/scale), with a floor so all-zero rows (masked positions) quantize to zero.
__device__ __forceinline__ void absmaxToScales(float absmax, float& scale, float& invScale) {
  const float clamped = fmaxf(absmax, 1e-6f);
  scale = clamped * (1.0f / 127.0f);
  invScale = 127.0f / clamped;
}

__device__ __forceinline__ float siluf(float x) {
  return x / (1.0f + expf(-x));
}

// Generic kernels run one block of GENERIC_WARPS warps per row, each warp looping over the
// row's 128-element blocks. Reduces v over the block. Must be called by every thread of the
// block. partial must hold GENERIC_WARPS floats and is reusable once this returns.
constexpr int GENERIC_WARPS = 4;

template <bool IS_MAX>
__device__ __forceinline__ float blockReduce(float v, float* partial) {
  v = IS_MAX ? warpReduceMax(v) : warpReduceSum(v);
  if(threadIdx.x == 0)
    partial[threadIdx.y] = v;
  __syncthreads();
  float result = partial[0];
#pragma unroll
  for(int w = 1; w < GENERIC_WARPS; w++)
    result = IS_MAX ? fmaxf(result, partial[w]) : result + partial[w];
  __syncthreads();
  return result;
}

//------------------------------------------------------------------------------
// RMSNorm -> rotated INT8

// C = 384 = 3 x 128: one warp per row, 4 rows per block, 8-byte vector loads.
template <bool HAS_DELTA, bool HAS_MASK>
__global__ void rmsNormToInt8C384Kernel(
  half* __restrict__ trunk,
  const half* __restrict__ delta,
  const half* __restrict__ gain,
  const half* __restrict__ mask,
  int8_t* __restrict__ out,
  float* __restrict__ rowScale,
  int M,
  float epsilon
) {
  const int row = blockIdx.x * blockDim.y + threadIdx.y;
  if(row >= M)
    return;
  const int lane = threadIdx.x;
  const float maskVal = HAS_MASK ? __half2float(mask[row]) : 1.0f;

  uint2* trunkRow = reinterpret_cast<uint2*>(trunk + (size_t)row * 384);
  const uint2* gain2 = reinterpret_cast<const uint2*>(gain);

  float x[3][4];
  float sumSq = 0.0f;
#pragma unroll
  for(int b = 0; b < 3; b++) {
    const int idx = b * 32 + lane;
    uint2 t = trunkRow[idx];
    __half2* th = reinterpret_cast<__half2*>(&t);
    if constexpr(HAS_DELTA) {
      const uint2 d = reinterpret_cast<const uint2*>(delta + (size_t)row * 384)[idx];
      const __half2* dh = reinterpret_cast<const __half2*>(&d);
#pragma unroll
      for(int i = 0; i < 2; i++) {
        const float2 tf = __half22float2(th[i]);
        const float2 df = __half22float2(dh[i]);
        th[i] = __floats2half2_rn(tf.x + df.x * maskVal, tf.y + df.y * maskVal);
      }
      trunkRow[idx] = t;
    }
#pragma unroll
    for(int i = 0; i < 2; i++) {
      const float2 tf = __half22float2(th[i]);
      x[b][2 * i] = tf.x;
      x[b][2 * i + 1] = tf.y;
      sumSq += tf.x * tf.x + tf.y * tf.y;
    }
  }

  sumSq = warpReduceSum(sumSq);
  const float invRms = rsqrtf(sumSq * (1.0f / 384.0f) + epsilon) * maskVal;

  float absmax = 0.0f;
#pragma unroll
  for(int b = 0; b < 3; b++) {
    const uint2 g = gain2[b * 32 + lane];
    const __half2* gh = reinterpret_cast<const __half2*>(&g);
#pragma unroll
    for(int i = 0; i < 2; i++) {
      const float2 gf = __half22float2(gh[i]);
      x[b][2 * i] *= invRms * gf.x;
      x[b][2 * i + 1] *= invRms * gf.y;
    }
    hadamard128Warp(x[b]);
#pragma unroll
    for(int i = 0; i < 4; i++)
      absmax = fmaxf(absmax, fabsf(x[b][i]));
  }

  absmax = warpReduceMax(absmax);
  float scale, invScale;
  absmaxToScales(absmax, scale, invScale);
  if(lane == 0)
    rowScale[row] = scale;

  uint32_t* outRow = reinterpret_cast<uint32_t*>(out + (size_t)row * 384);
#pragma unroll
  for(int b = 0; b < 3; b++)
    outRow[b * 32 + lane] = quantizePack4(x[b], invScale);
}

// Any C % 128 == 0: one block of GENERIC_WARPS warps per row. Recomputes the normalized and
// rotated values in its second pass instead of holding a whole row in registers.
__global__ void rmsNormToInt8GenericKernel(
  half* trunk,
  const half* delta,
  const half* __restrict__ gain,
  const half* __restrict__ mask,
  int8_t* __restrict__ out,
  float* __restrict__ rowScale,
  int C,
  float epsilon
) {
  __shared__ float partial[GENERIC_WARPS];
  const int row = blockIdx.x;
  const int lane = threadIdx.x;
  const int warp = threadIdx.y;
  const int tid = warp * 32 + lane;
  const int numBlocks128 = C / 128;
  const float maskVal = mask != nullptr ? __half2float(mask[row]) : 1.0f;
  half* trunkRow = trunk + (size_t)row * C;

  float sumSq = 0.0f;
  for(int c = tid; c < C; c += 32 * GENERIC_WARPS) {
    float v = __half2float(trunkRow[c]);
    if(delta != nullptr) {
      const half updated = __float2half_rn(v + __half2float(delta[(size_t)row * C + c]) * maskVal);
      trunkRow[c] = updated;
      v = __half2float(updated);
    }
    sumSq += v * v;
  }
  // Also makes the updated trunk visible to the whole block.
  sumSq = blockReduce<false>(sumSq, partial);
  const float invRms = rsqrtf(sumSq / (float)C + epsilon) * maskVal;

  auto loadRotated = [&](int b, float v[4]) {
    const int c0 = b * 128 + lane * 4;
#pragma unroll
    for(int i = 0; i < 4; i++)
      v[i] = __half2float(trunkRow[c0 + i]) * invRms * __half2float(gain[c0 + i]);
    hadamard128Warp(v);
  };

  float absmax = 0.0f;
  for(int b = warp; b < numBlocks128; b += GENERIC_WARPS) {
    float v[4];
    loadRotated(b, v);
#pragma unroll
    for(int i = 0; i < 4; i++)
      absmax = fmaxf(absmax, fabsf(v[i]));
  }
  absmax = blockReduce<true>(absmax, partial);
  float scale, invScale;
  absmaxToScales(absmax, scale, invScale);
  if(tid == 0)
    rowScale[row] = scale;

  uint32_t* outRow = reinterpret_cast<uint32_t*>(out + (size_t)row * C);
  for(int b = warp; b < numBlocks128; b += GENERIC_WARPS) {
    float v[4];
    loadRotated(b, v);
    outRow[b * 32 + lane] = quantizePack4(v, invScale);
  }
}

//------------------------------------------------------------------------------
// SwiGLU -> rotated INT8

// C = 1152 = 9 x 128: one block of 3 warps per row, each warp handling 3 of the 128-blocks.
// Measured 7% faster on L40S than one warp per 128-block.
__global__ void swiGLUToInt8C1152Kernel(
  const half* __restrict__ upGate,
  int8_t* __restrict__ out,
  float* __restrict__ rowScale
) {
  __shared__ float partial[3];
  const int row = blockIdx.x;
  const int lane = threadIdx.x;
  const int warp = threadIdx.y;

  const uint2* up2 = reinterpret_cast<const uint2*>(upGate + (size_t)row * 2304);
  const uint2* gate2 = reinterpret_cast<const uint2*>(upGate + (size_t)row * 2304 + 1152);

  float y[3][4];
  float absmax = 0.0f;
#pragma unroll
  for(int k = 0; k < 3; k++) {
    const int idx = (warp * 3 + k) * 32 + lane;
    const uint2 u = up2[idx];
    const uint2 g = gate2[idx];
    const __half2* uh = reinterpret_cast<const __half2*>(&u);
    const __half2* gh = reinterpret_cast<const __half2*>(&g);
#pragma unroll
    for(int i = 0; i < 2; i++) {
      const float2 uf = __half22float2(uh[i]);
      const float2 gf = __half22float2(gh[i]);
      y[k][2 * i] = siluf(uf.x) * gf.x;
      y[k][2 * i + 1] = siluf(uf.y) * gf.y;
    }
    hadamard128Warp(y[k]);
#pragma unroll
    for(int i = 0; i < 4; i++)
      absmax = fmaxf(absmax, fabsf(y[k][i]));
  }

  absmax = warpReduceMax(absmax);
  if(lane == 0)
    partial[warp] = absmax;
  __syncthreads();
  float scale, invScale;
  absmaxToScales(fmaxf(partial[0], fmaxf(partial[1], partial[2])), scale, invScale);
  if(warp == 0 && lane == 0)
    rowScale[row] = scale;

  uint32_t* outRow = reinterpret_cast<uint32_t*>(out + (size_t)row * 1152);
#pragma unroll
  for(int k = 0; k < 3; k++)
    outRow[(warp * 3 + k) * 32 + lane] = quantizePack4(y[k], invScale);
}

// Any C % 128 == 0: one block of GENERIC_WARPS warps per row, recomputing in the second pass.
__global__ void swiGLUToInt8GenericKernel(
  const half* __restrict__ upGate,
  int8_t* __restrict__ out,
  float* __restrict__ rowScale,
  int C
) {
  __shared__ float partial[GENERIC_WARPS];
  const int row = blockIdx.x;
  const int lane = threadIdx.x;
  const int warp = threadIdx.y;
  const int numBlocks128 = C / 128;
  const half* upRow = upGate + (size_t)row * 2 * C;
  const half* gateRow = upRow + C;

  auto loadRotated = [&](int b, float v[4]) {
    const int c0 = b * 128 + lane * 4;
#pragma unroll
    for(int i = 0; i < 4; i++)
      v[i] = siluf(__half2float(upRow[c0 + i])) * __half2float(gateRow[c0 + i]);
    hadamard128Warp(v);
  };

  float absmax = 0.0f;
  for(int b = warp; b < numBlocks128; b += GENERIC_WARPS) {
    float v[4];
    loadRotated(b, v);
#pragma unroll
    for(int i = 0; i < 4; i++)
      absmax = fmaxf(absmax, fabsf(v[i]));
  }
  absmax = blockReduce<true>(absmax, partial);
  float scale, invScale;
  absmaxToScales(absmax, scale, invScale);
  if(warp == 0 && lane == 0)
    rowScale[row] = scale;

  uint32_t* outRow = reinterpret_cast<uint32_t*>(out + (size_t)row * C);
  for(int b = warp; b < numBlocks128; b += GENERIC_WARPS) {
    float v[4];
    loadRotated(b, v);
    outRow[b * 32 + lane] = quantizePack4(v, invScale);
  }
}

bool isAligned16(const void* p) {
  return (reinterpret_cast<uintptr_t>(p) & 15) == 0;
}

}  // namespace

namespace CudaInt8 {

static bool probeCurrentDevice(int device) {
  int major = 0;
  if(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess)
    return false;
  // The Sm80 tensor-op kernels compile to empty stubs for older architectures.
  if(major < 8)
    return false;

  // Run every tile configuration on all-ones inputs with unit scales, so that each GEMM writes K
  // into every output, or adds K to it in the residual variants. An empty JIT stub would launch
  // fine but leave the output unchanged, so the output is checked after each step that changes it.
  constexpr int M = 16;
  constexpr int N = 64;
  constexpr int K = 64;
  constexpr size_t aBytes = (size_t)M * K;
  constexpr size_t wBytes = (size_t)N * K;
  constexpr size_t numOut = (size_t)M * N;
  constexpr size_t totalBytes = aBytes + wBytes + (M + N) * sizeof(float) + numOut * sizeof(half);
  uint8_t* buf = nullptr;
  if(cudaMalloc(&buf, totalBytes) != cudaSuccess)
    return false;
  int8_t* A = reinterpret_cast<int8_t*>(buf);
  int8_t* W = A + aBytes;
  float* scales = reinterpret_cast<float*>(buf + aBytes + wBytes);
  half* D = reinterpret_cast<half*>(buf + aBytes + wBytes + (M + N) * sizeof(float));

  std::vector<uint8_t> host(totalBytes, 0);
  std::fill(host.begin(), host.begin() + aBytes + wBytes, (uint8_t)1);
  for(int i = 0; i < M + N; i++) {
    const float one = 1.0f;
    std::memcpy(host.data() + aBytes + wBytes + i * sizeof(float), &one, sizeof(float));
  }
  bool ok = cudaMemcpy(buf, host.data(), totalBytes, cudaMemcpyHostToDevice) == cudaSuccess;
  const float* rowScale = scales;
  const float* wScale = scales + M;
  std::vector<half> hostOut(numOut);
  auto runAndCheck = [&](cutlass::Status status, float expected) {
    ok = ok && status == cutlass::Status::kSuccess;
    ok = ok && cudaMemcpy(hostOut.data(), D, numOut * sizeof(half), cudaMemcpyDeviceToHost) == cudaSuccess;
    for(size_t i = 0; ok && i < numOut; i++)
      ok = __half2float(hostOut[i]) == expected;
  };
  // D starts at 0.
  if(ok) runAndCheck(Int8Gemm64x64<false>::run(A, rowScale, W, wScale, nullptr, D, M, N, K, nullptr), K);
  if(ok) runAndCheck(Int8Gemm64x64<true>::run(A, rowScale, W, wScale, D, D, M, N, K, nullptr), 2 * K);
  if(ok) runAndCheck(Int8Gemm128x64<false>::run(A, rowScale, W, wScale, nullptr, D, M, N, K, nullptr), K);
  if(ok) runAndCheck(Int8Gemm128x64<true>::run(A, rowScale, W, wScale, D, D, M, N, K, nullptr), 2 * K);
  if(ok) runAndCheck(Int8Gemm128x128<false>::run(A, rowScale, W, wScale, nullptr, D, M, N, K, nullptr), K);
  if(ok) runAndCheck(Int8Gemm128x128<true>::run(A, rowScale, W, wScale, D, D, M, N, K, nullptr), 2 * K);

  // Clear any recoverable launch error so a failed probe cannot leak error state into later,
  // unrelated CUDA calls.
  (void)cudaGetLastError();
  (void)cudaFree(buf);
  return ok;
}

bool supportedOnCurrentDevice() {
  // Probed once per device and cached: handles are created per server thread, and the probe
  // synchronizes, so later handles on a GPU that is already serving queries skip it.
  static std::mutex cacheMutex;
  static std::map<int, bool> resultByDevice;
  int device = 0;
  if(cudaGetDevice(&device) != cudaSuccess)
    return false;
  std::lock_guard<std::mutex> lock(cacheMutex);
  auto it = resultByDevice.find(device);
  if(it != resultByDevice.end())
    return it->second;
  const bool ok = probeCurrentDevice(device);
  resultByDevice[device] = ok;
  return ok;
}

bool supportsShape(int N, int K) {
  if(N <= 0 || K <= 0 || K % HADAMARD_BLOCK != 0 || N % 8 != 0)
    return false;
  return
    Int8Gemm64x64<false>::supportsShape(N, K) && Int8Gemm64x64<true>::supportsShape(N, K) &&
    Int8Gemm128x64<false>::supportsShape(N, K) && Int8Gemm128x64<true>::supportsShape(N, K) &&
    Int8Gemm128x128<false>::supportsShape(N, K) && Int8Gemm128x128<true>::supportsShape(N, K);
}

void packWeightsHost(const float* wRowMajor, int N, int K, uint8_t* outPacked) {
  if(K % HADAMARD_BLOCK != 0)
    throw std::runtime_error("CudaInt8::packWeightsHost: K must be a multiple of 128, got " + std::to_string(K));
  int8_t* wInt8 = reinterpret_cast<int8_t*>(outPacked);
  float* wScale = const_cast<float*>(packedScalePtr(outPacked, N, K));
  std::vector<float> rowBuf(K);
  for(int n = 0; n < N; n++) {
    std::memcpy(rowBuf.data(), wRowMajor + (size_t)n * K, (size_t)K * sizeof(float));
    for(int k = 0; k < K; k += HADAMARD_BLOCK)
      hadamard128Host(rowBuf.data() + k);
    float absmax = 0.0f;
    for(int k = 0; k < K; k++)
      absmax = std::max(absmax, std::fabs(rowBuf[k]));
    const float clamped = std::max(absmax, 1e-8f * 127.0f);
    wScale[n] = clamped / 127.0f;
    const float invScale = 127.0f / clamped;
    for(int k = 0; k < K; k++) {
      const float q = std::min(std::max(std::nearbyint(rowBuf[k] * invScale), -127.0f), 127.0f);
      wInt8[(size_t)n * K + k] = static_cast<int8_t>(q);
    }
  }
}

void runGemm(
  const int8_t* A, const float* rowScale,
  const void* packedW,
  const half* residual, half* D,
  int M, int N, int K,
  cudaStream_t stream
) {
  // supportsShape probed can_implement with 16-byte-aligned dummy pointers, so enforce the same
  // alignment on the real operands.
  if(!isAligned16(A) || !isAligned16(packedW) || !isAligned16(D) || (residual != nullptr && !isAligned16(residual)))
    throw std::runtime_error("CudaInt8::runGemm: operand pointers must be 16-byte aligned");
  if(M <= 0)
    return;
  const int8_t* W = packedWeightPtr(packedW);
  const float* wScale = packedScalePtr(packedW, N, K);
  cutlass::Status status =
    residual != nullptr ?
    runGemmTiled<true>(A, rowScale, W, wScale, residual, D, M, N, K, stream) :
    runGemmTiled<false>(A, rowScale, W, wScale, nullptr, D, M, N, K, stream);
  if(status != cutlass::Status::kSuccess) {
    // The caller checked shape support at model load, so this is a genuine failure (a CUDA error
    // or an unexpected argument rejection), never a condition to silently fall back on.
    throw std::runtime_error(
      std::string("CUTLASS INT8 GEMM failed (or a prior CUDA error was pending): ") +
      cutlass::cutlassGetStatusString(status) +
      ", M=" + std::to_string(M) + " N=" + std::to_string(N) + " K=" + std::to_string(K));
  }
}

void rmsNormToInt8(
  half* trunk, const half* residualDelta,
  const half* gain, const half* mask,
  int8_t* out, float* rowScale,
  int M, int C, float epsilon,
  cudaStream_t stream
) {
  if(C % HADAMARD_BLOCK != 0)
    throw std::runtime_error("CudaInt8::rmsNormToInt8: C must be a multiple of 128, got " + std::to_string(C));
  if(M <= 0)
    return;
  const bool aligned =
    isAligned16(trunk) && isAligned16(gain) && isAligned16(out) &&
    (residualDelta == nullptr || isAligned16(residualDelta));
  if(C == 384 && aligned) {
    const dim3 block(32, 4);
    const dim3 grid((M + 3) / 4);
    if(residualDelta != nullptr && mask != nullptr)
      rmsNormToInt8C384Kernel<true, true><<<grid, block, 0, stream>>>(trunk, residualDelta, gain, mask, out, rowScale, M, epsilon);
    else if(residualDelta != nullptr)
      rmsNormToInt8C384Kernel<true, false><<<grid, block, 0, stream>>>(trunk, residualDelta, gain, mask, out, rowScale, M, epsilon);
    else if(mask != nullptr)
      rmsNormToInt8C384Kernel<false, true><<<grid, block, 0, stream>>>(trunk, residualDelta, gain, mask, out, rowScale, M, epsilon);
    else
      rmsNormToInt8C384Kernel<false, false><<<grid, block, 0, stream>>>(trunk, residualDelta, gain, mask, out, rowScale, M, epsilon);
  }
  else {
    rmsNormToInt8GenericKernel<<<M, dim3(32, GENERIC_WARPS), 0, stream>>>(
      trunk, residualDelta, gain, mask, out, rowScale, C, epsilon);
  }
}

void swiGLUToInt8(
  const half* upGate,
  int8_t* out, float* rowScale,
  int M, int C,
  cudaStream_t stream
) {
  if(C % HADAMARD_BLOCK != 0)
    throw std::runtime_error("CudaInt8::swiGLUToInt8: C must be a multiple of 128, got " + std::to_string(C));
  if(M <= 0)
    return;
  if(C == 1152 && isAligned16(upGate) && isAligned16(out))
    swiGLUToInt8C1152Kernel<<<M, dim3(32, 3), 0, stream>>>(upGate, out, rowScale);
  else
    swiGLUToInt8GenericKernel<<<M, dim3(32, GENERIC_WARPS), 0, stream>>>(upGate, out, rowScale, C);
}

}  // namespace CudaInt8
