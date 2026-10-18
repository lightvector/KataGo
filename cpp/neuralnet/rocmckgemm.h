// FP16 GEMM through Composable Kernel's DPP GEMM kernels (rocmckgemm.hip), which on RDNA2
// (gfx103x, no matrix cores) run many transformer projection shapes faster than the rocBLAS /
// Tensile kernels hipBLAS picks. Compiled only for the gfx103x archs of the build (see the CK GEMM
// section of CMakeLists.txt), so callers must check rocmCkGemmSupportsArch first.

#ifndef NEURALNET_ROCMCKGEMM_H_
#define NEURALNET_ROCMCKGEMM_H_

// Only the HIP runtime headers: rocmckgemm.hip is compiled as its own object that does not link
// hipBLAS or MIOpen, so their headers may not be on its include path.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

// Whether this build has CK GEMM kernels for the device architecture (hipDeviceProp_t::gcnArchName).
bool rocmCkGemmSupportsArch(const char* gcnArchName);

// The product p[t][o] = sum_i in[t][i] * w[o][i] for t < tokens, o < outChannels, i < inChannels,
// with in (NHWC activations), w (weights, out-major) and out (NHWC) row-major at row strides
// inStride, wStride, outStride (elements), and FP32 accumulation, goes to out as:
enum class RocmCkGemmOp {
  // out[t][o] = p[t][o].
  SET,
  // out[t][o] += p[t][o], with the product rounded to FP16 first and then added in FP16: the same
  // rounding as the transformer residual adds on masked boards, where the projection is written to
  // FP16 and added into the trunk by the next RMSNorm, but not hipBLAS's beta = 1, which adds in
  // FP32 and rounds once.
  ADD,
  // SwiGLU over interleaved weight rows, row 2c the linear1 weights and row 2c+1 the gate weights of
  // FFN channel c: out[t][c] = SiLU(p[t][2c]) * p[t][2c+1] for c < outChannels / 2, from the FP32
  // products, rounded once to FP16.
  SWIGLU,
  // The combined [q | k | v] projection of exact-board dot2 attention, written as
  // rocmDot2AttentionPrep (rocmkernels.h) would leave it with no mask, from the FP32 products
  // (rotated, scaled and rounded once): Q rotated into out, K rotated and pre-scaled into kc, V
  // pair-interleaved into vc, and the identity permutation into perm. See RocmCkAttnQKVOut.
  ATTN_QKV,
};

// The extra outputs and parameters of RocmCkGemmOp::ATTN_QKV. Product channel o is Q for
// o < numHeads * headDim, then K, then V, each numKVHeads * headDim wide; token t is position
// t % seqLen of batch element t / seqLen.
struct RocmCkAttnQKVOut {
  half* kc = nullptr;
  half* vc = nullptr;
  short* perm = nullptr;
  // RoPE cos and sin, [numKVHeads][seqLen][headDim / 2] FP32 with ropeHeadStride (0 when shared by
  // all heads, seqLen * headDim / 2 otherwise) between heads; null without RoPE.
  const float* ropeCos = nullptr;
  const float* ropeSin = nullptr;
  int ropeHeadStride = 0;
  int seqLen = 0;
  int numHeads = 0;
  int numKVHeads = 0;
  int headDim = 0;
  // Softmax scale times log2(e), as rocmDot2AttentionPrep folds into K.
  float kScale = 0.0f;
};

// The kernel instances, which perform differently per problem shape, so callers time them.
int rocmCkGemmNumInstances();
// Whether instance (in [0, rocmCkGemmNumInstances())) supports this problem.
bool rocmCkGemmSupports(
  int instance, RocmCkGemmOp op, int tokens, int outChannels, int inChannels, int inStride, int wStride, int outStride);
// Runs instance on the problem, which it must support. attn is for ATTN_QKV only, whose headDim must
// be a multiple of 8. Pointers must be 16-byte aligned.
void rocmCkGemmRun(
  int instance, RocmCkGemmOp op,
  const half* in, int inStride, const half* w, int wStride, half* out, int outStride,
  int tokens, int outChannels, int inChannels, hipStream_t stream, const RocmCkAttnQKVOut* attn = nullptr);

#endif  // NEURALNET_ROCMCKGEMM_H_
