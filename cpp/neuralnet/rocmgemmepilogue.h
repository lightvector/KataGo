// The ops of the fused FP16 token GEMMs on ROCm: the CK DPP kernels (rocmckgemm.h) and the matrix
// core kernels (rocmmmagemm.h) compute the same product and apply the same epilogues, defined for
// device code in rocmgemmepilogue_device.h.

#ifndef NEURALNET_ROCMGEMMEPILOGUE_H_
#define NEURALNET_ROCMGEMMEPILOGUE_H_

// Only the HIP runtime headers, so that the GEMM objects need not see hipBLAS or MIOpen.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

// The product p[t][o] = sum_i in[t][i] * w[o][i] for t < tokens, o < outChannels, i < inChannels,
// with in (NHWC activations), w (weights, out-major) and out (NHWC) row-major at row strides
// inStride, wStride, outStride (elements), and FP32 accumulation, goes to out as:
enum class RocmGemmOp {
  // out[t][o] = p[t][o].
  SET,
  // out[t][o] += p[t][o], with the product rounded to FP16 first and then added in FP16: the same
  // rounding as the transformer residual adds on masked boards, where the projection is written to
  // FP16 and added into the trunk by the next RMSNorm, but not hipBLAS's beta = 1, which adds in
  // FP32 and rounds once.
  ADD,
  // ADD, plus what the next RMSNorm of out needs: the sums of squares of the updated rows of out
  // over each 32 consecutive channels (outChannels % 32 == 0), into params->rowSumSqOut, laid out
  // [tokens][outChannels / 32] FP32 like rocmRowSumSq (rocmkernels.h) computes them from scratch.
  ADD_ROWSS,
  // ADD, plus act(out * scale + bias) * mask of the updated rows into params->normAct.out (see
  // RocmGemmNormActOut), in the FP16 arithmetic of customCudaApplyCScaleBiasNHWC.
  ADD_NORMACT,
  // SwiGLU over interleaved weight rows, row 2c the linear1 weights and row 2c+1 the gate weights of
  // FFN channel c: out[t][c] = SiLU(p[t][2c]) * p[t][2c+1] for c < outChannels / 2, from the FP32
  // products, rounded once to FP16.
  SWIGLU,
  // The combined [q | k | v] projection of exact-board dot2 attention, written as
  // rocmDot2AttentionPrep (rocmkernels.h) would leave it with no mask, from the FP32 products
  // (rotated, scaled and rounded once): Q rotated into out, K rotated and pre-scaled into kc, V
  // pair-interleaved into vc, and the identity permutation into perm. See RocmGemmAttnQKVOut.
  ATTN_QKV,
};

// The extra outputs and parameters of RocmGemmOp::ATTN_QKV. Product channel o is Q for
// o < numHeads * headDim, then K, then V, each numKVHeads * headDim wide; token t is position
// t % seqLen of batch element t / seqLen.
struct RocmGemmAttnQKVOut {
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

// The normalized output and parameters of RocmGemmOp::ADD_NORMACT. mask may be null.
struct RocmGemmNormActOut {
  half* out = nullptr;
  int outStride = 0;
  const half* scale = nullptr;
  const half* bias = nullptr;
  const half* mask = nullptr;
  int activation = 0;
};

// Options of the custom-epilogue ops (ADD_ROWSS, ADD_NORMACT, SWIGLU, ATTN_QKV).
struct RocmGemmEpilogueParams {
  // SWIGLU and ATTN_QKV, optional: the [tokens][inChannels / 32] sums of squares of the input rows
  // (see ADD_ROWSS). Then each input row is first normalized as an RMSNorm with no gain does,
  // in[t][i] * rsqrt(mean_i in[t][i]^2 + rmsEpsilon) (on the FP32 accumulators: the product is
  // linear in the row), so that with the RMSNorm's gain folded into w this replaces the RMSNorm.
  const float* rmsRowSumSq = nullptr;
  float rmsEpsilon = 0.0f;
  // ADD_ROWSS.
  float* rowSumSqOut = nullptr;
  // ATTN_QKV.
  RocmGemmAttnQKVOut attn;
  // ADD_NORMACT.
  RocmGemmNormActOut normAct;
};

#endif  // NEURALNET_ROCMGEMMEPILOGUE_H_
