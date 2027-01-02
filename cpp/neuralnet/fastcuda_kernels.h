#ifndef NEURALNET_FASTCUDA_KERNELS_H_
#define NEURALNET_FASTCUDA_KERNELS_H_

#include <cstddef>
#include <memory>
#include <vector>

struct CUstream_st;
typedef struct CUstream_st* cudaStream_t;

namespace fc {

// The RMSNorm in front of an attention or FFN block.
struct HostNorm {
  std::vector<float> gamma; // [C]
  float epsilon;

  HostNorm(const std::vector<float>& gamma_, float epsilon_) : gamma(gamma_), epsilon(epsilon_) {}
};

// An attention block and the FFN block after it, with C channels, heads of 32 channels, and F FFN channels.
// The matrices are row-major with one row per output channel, transposed from the layout of the model file.
struct HostPair {
  HostNorm norm1; // Attention
  HostNorm norm2; // FFN

  std::vector<float> wQkv;  // [3*C, C]
  std::vector<float> wOut;  // [C, C]
  std::vector<float> wUg;   // [2*F, C], linear1 followed by linearGate
  std::vector<float> wDown; // [C, F]

  std::vector<float> ropeCosSin; // [C/32 heads, area, 16, 2], for the input size of the stack

  HostPair(const HostNorm& norm1_, const HostNorm& norm2_) : norm1(norm1_), norm2(norm2_) {}
};

// Several consecutive pairs on one GPU.
struct Stack;

// Whether this executable contains the kernels in a form that runs on the current device.
bool currentDeviceHasKernels();

// Whether stacks of this width rotate the inputs of the Q, K and V projections and of all FFN projections, see
// rotateRows. Without the rotation, narrow nets were more accurate.
constexpr bool usesHadamard(int channels) { return channels >= 192; }

// The FFN width that a pair must be padded to with zeros, or 0 if there are no kernels for it.
int stackFfnWidth(int channels, int ffn);
// sm is 10 * the major compute capability + the minor one. area is the number of points of the input, at most 361.
std::shared_ptr<Stack> uploadStack(
  int sm, int channels, int ffn, int area, const std::vector<HostPair>& pairs, cudaStream_t stream);
size_t workspaceBytes(const Stack& stack, int batch);
// trunk is [batch, area, C] in FP16 and is updated in place. mask is [batch, area] in FP16, or null if every point is
// on the board.
void evaluateStack(
  const Stack& stack, cudaStream_t stream, int batch, void* trunk, const void* mask, void* workspace);

// FP16 attention with 32 Q and K channels and 16 V channels per head, after RoPE. The strides are the distances
// between consecutive points in FP16 values.
// TODO: This is only used with cudaUseInt8 = true and for 19x19 inputs. If any important nets start using this shape,
// extend customCudaFlashAttentionMma to support it, so that all FP16 inference is fast on them.
void evaluateV16(
  const void* q, const void* k, const void* v, const void* mask, void* out,
  int batch, int qHeads, int kvHeads, int qStride, int kStride, int vStride, cudaStream_t stream);

} // namespace fc

#endif
