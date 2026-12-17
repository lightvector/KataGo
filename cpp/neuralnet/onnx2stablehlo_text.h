#ifndef NEURALNET_ONNX2STABLEHLO_TEXT_H_
#define NEURALNET_ONNX2STABLEHLO_TEXT_H_

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace onnx {
class ModelProto;
}

namespace NeuralNet {

enum class PjrtDType {
  F32 = 0,
  BF16 = 1,
};

struct StableHloTensorDesc {
  std::string name;
  std::vector<int64_t> dims;
  PjrtDType dtype = PjrtDType::F32;

  size_t numElements() const {
    size_t n = 1;
    for(int64_t d : dims) {
      n *= static_cast<size_t>(d);
    }
    return n;
  }

  size_t byteSize() const {
    return numElements() * (dtype == PjrtDType::BF16 ? sizeof(uint16_t) : sizeof(float));
  }
};

struct StableHloWeightParam {
  std::string name;
  std::vector<int64_t> dims;
  PjrtDType dtype = PjrtDType::F32;
  std::vector<float> f32Data;
  std::vector<uint16_t> bf16Data;

  const void* rawData() const {
    return dtype == PjrtDType::BF16
      ? static_cast<const void*>(bf16Data.data())
      : static_cast<const void*>(f32Data.data());
  }
};

struct StableHloConvertOptions {
  int64_t batchSize = 1;
  bool useFP16 = true;
  bool collapseMatMul2D = true;
  bool isTpuV6 = false;
};

struct StableHloConvertResult {
  std::string mlirText;
  std::vector<StableHloTensorDesc> graphInputs;
  std::vector<StableHloWeightParam> weightParams;
  std::vector<StableHloTensorDesc> graphOutputs;
  bool usesInputMask = false;
  int matchedAttnBlocks = 0;
  int minAttnChunkSize = 0;
};

// IEEE-754 float32 -> bfloat16 round-to-nearest-even (preserves qNaN & Inf, strict-aliasing safe)
uint16_t float32ToBf16RNE(float f);

// Convert an in-memory ONNX ModelProto (Opset 20) directly to StableHLO MLIR text
// with externalized >1-element float weight buffers.
StableHloConvertResult convertOnnxToStableHloText(
  const onnx::ModelProto& model,
  const StableHloConvertOptions& opts
);

}  // namespace NeuralNet

#endif  // NEURALNET_ONNX2STABLEHLO_TEXT_H_
