#ifndef NEURALNET_FASTCUDA_CALIBRATE_H_
#define NEURALNET_FASTCUDA_CALIBRATE_H_

#include "../neuralnet/fastcuda_dispatch.h"

#include <map>
#include <memory>
#include <string>
#include <vector>

// Calibration of the INT8 kernels when a net is loaded (cudaInt8Calibration = true).
// This is more or less an implementation of the GPTQ method (https://arxiv.org/abs/2210.17323)
// Frantar et al., "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers".
// adapted for this INT8 in katago's cuda backend.
//
// The backend evaluates a fixed set of positions in FP16 and records the second moments of the
// inputs of every inner projection. solveRounding uses them to choose the INT8 weights so that the
// rounding errors of each weight row cancel on typical inputs (the GPTQ algorithm), instead of
// rounding each weight to nearest. The backend then evaluates the same positions with those weights,
// and fitOffsets finds the constant error that is left in each value and score output.
namespace fc {

// Sums of x x^T over all on-board points of the calibration positions, as full [dim][dim] matrices
// keyed by block name.
struct ProjectionMoments {
  std::map<std::string,std::vector<float>> in;  // x = the normalized input of the block's first projections
  std::map<std::string,std::vector<float>> out; // x = the input of the block's output projection
};

// The value and score outputs of the net for one position, before any postprocessing.
struct RawOutputs {
  float win, loss, noResult;
  float scoreMean, scoreStdev, lead, varTimeLeft;
  float shorttermWinlossError, shorttermScoreError;
};

// Constants to subtract from the raw outputs. winMinusLoss applies to the difference of the two logits.
struct OutputOffsets {
  float winMinusLoss = 0.0f;
  float scoreMean = 0.0f;
  float scoreStdev = 0.0f;
  float lead = 0.0f;
  float varTimeLeft = 0.0f;
  float shorttermWinlossError = 0.0f;
  float shorttermScoreError = 0.0f;
};

struct Calibration {
  // Weights that already lie on the INT8 grid, for every attention and FFN pair that the INT8 kernels can run, keyed by
  // its attention descriptor.
  std::map<const TransformerAttentionDesc*,HostPair> layers;
  OutputOffsets offsets;
};

// Whether the INT8 kernels can run any attention and FFN pair of the net.
bool canCalibrate(const ModelDesc& desc);
// Finds the weights but leaves the offsets at 0.
std::shared_ptr<Calibration> solveRounding(const ModelDesc& desc, const ProjectionMoments& moments, int numThreads);

// Finds the offsets that cancel the average error of the outputs in quantized compared to those in reference.
OutputOffsets fitOffsets(
  const ModelPostProcessParams& params, const std::vector<RawOutputs>& reference, const std::vector<RawOutputs>& quantized);
// These two functions are for use in the backend's getOutput and on its results, where the fields of NNOutput still hold
// the raw outputs for the player to move. NNEvaluator applies the softmax, softplus, and scaling afterwards, so that
// subtracting offsets here cannot produce an invalid probability or a negative stdev.
RawOutputs getRawOutputs(const NNOutput& output);
void subtractOffsets(const OutputOffsets& offsets, NNOutput& output);

} // namespace fc

#endif
