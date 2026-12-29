#ifndef NEURALNET_FASTCUDA_DISPATCH_H_
#define NEURALNET_FASTCUDA_DISPATCH_H_

#include "../neuralnet/nninterface.h"
#include "../neuralnet/fastcuda_kernels.h"

#include <memory>
#include <string>
#include <utility>
#include <vector>

// FastCUDA is a set of INT8 kernels for transformer blocks, which the CUDA backend uses if the config sets cudaUseInt8.
// This header is the interface between the CUDA backend and those kernels. Blocks that they do not support run in FP16.
namespace fc {

enum class Mode {
  Off,        // No INT8.
  Generic,    // INT8 with every weight rounded to nearest.
  Calibrated  // INT8 with weights and output offsets found when the net is loaded, see fastcuda_calibrate.h.
};
// Reads cudaUseInt8 and cudaInt8Calibration.
Mode getMode(ConfigParser& cfg);
// Whether the current device can run the kernels, and this executable contains them for it.
bool supportsFastKernels(int majorComputeCapability);

// Whether the kernels can run this attention block and the FFN block after it.
bool matchesPair(const TransformerAttentionDesc& attn, const TransformerFFNDesc& ffn);
// The weights of the pair as the kernels expect them, with zeros for the padding of the FFN. Leaves ropeCosSin empty,
// since it depends on the size of the input.
HostPair packPair(const TransformerAttentionDesc& attn, const TransformerFFNDesc& ffn, int paddedFfn);
// Applies the rotations that the kernels expect to the weights from packPair, see rotateRows.
void rotatePair(HostPair& pair);
// Applies a fixed orthogonal rotation of the columns to each row of w. In stacks where usesHadamard is true, the
// inputs of the Q, K and V projections and of all FFN projections are rotated in the same way, which spreads outliers
// over several channels.
void rotateRows(std::vector<float>& w, int channels);
// Scales each V row and inversely the matching column of the output projection, so that the values of all channels
// have similar magnitudes. Returns the factor applied to each V row.
std::vector<float> balanceValues(HostPair& pair, int channels);

struct Calibration;
// Finds the longest run of supported pairs starting at blocks[start], uploads it, and sets consumed to its number of
// blocks. Returns null if there is none. calibration may be null, and must outlive the stack.
std::shared_ptr<Stack> makeStack(
  int sm, int channels, int nnXLen, int nnYLen, const std::vector<std::pair<int,unique_ptr_void>>& blocks,
  int start, int& consumed, cudaStream_t stream, const Calibration* calibration);

} // namespace fc

#endif
