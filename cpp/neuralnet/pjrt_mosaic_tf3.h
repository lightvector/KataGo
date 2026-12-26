#ifndef NEURALNET_PJRT_MOSAIC_TF3_H_
#define NEURALNET_PJRT_MOSAIC_TF3_H_

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "../neuralnet/onnx2stablehlo_text.h"

struct ModelDesc;
class Logger;

namespace NeuralNet {

enum class PjrtMosaicMode {
  Off = 0,
  Auto = 1,    // Resolves to Bf16 (pure BF16, zero quantization) on eligible TPU v6 lite + tf3-b11c768
  Bf16 = 2,    // Pure BF16 Mosaic/Pallas (zero quantization, default tier)
  Mixed16 = 3, // 16/33 BF16 + 17/33 INT8 WOBF (high-accuracy mixed precision)
  Mixed6 = 4,  // 6/33 BF16 (0,13,14,20,21,30) + 27/33 INT8 WOBF (high-throughput analysis)
  Int8 = 5,    // All 33 layers INT8 WOBF (max throughput, all 11 blocks rotated)
};

// Parse pjrtMosaicMode config string ("auto", "off", "bf16", "mixed16", "mixed6", "int8").
// Throws StringError on invalid value.
PjrtMosaicMode parsePjrtMosaicMode(const std::string& raw);
PjrtMosaicMode resolvePjrtMosaicMode(PjrtMosaicMode mode);
const char* pjrtMosaicModeToString(PjrtMosaicMode mode);

// Strict architectural whitelist for TPU v6e Mosaic/Pallas tf3-b11c768 templates.
// Returns true ONLY if all hardcoded template invariants match the ModelDesc.
bool matchesMosaicTf3B11C768(const ModelDesc& md, std::string* failReason = nullptr);

// Single-slot full 33-layer quantization artifacts shared across Mixed16 / Mixed6 / Int8.
// Pure CPU memory (no PJRT handles), safe across PJRT client restarts.
struct MosaicQuantCache {
  static constexpr int kNumOuter = 11;
  static constexpr int kNumLayers = 33;
  static constexpr int kCIn = 384;
  static constexpr int kNQkv = 1152;
  static constexpr int kNWgu = 2304;

  // 11 2-stage butterfly FWHT-384 Stage-1 diagonal sign vectors (each 384 entries, strictly +1 or -1).
  // Stage-2 signs are deterministically derived from rotSigns[oi], representing
  // Q[oi] = H384 * diag(d2[oi]) * H384 * diag(d1[oi]) in 4.2 KB instead of 6.5 MB dense matrices.
  std::vector<int8_t> rotSigns;
  // Per-layer optimal activation clip thresholds (33 floats each)
  std::vector<float> cQkv;
  std::vector<float> cWgu;
  // Quantized INT8 weights: [33, 1152, 384] and [33, 2304, 384]
  std::vector<int8_t> wqkvI8;
  std::vector<int8_t> wguI8;
  // Per-output-channel weight scales: [33, 1152] and [33, 2304]
  std::vector<float> wsQkv;
  std::vector<float> wsGu;
  bool fromDisk = false;
};

// Generate deterministic 64-board CleanCalib64 calibration inputs (40x 19x19, 17x 13x13, 7x 19x13)
// using KataGo's Board / BoardHistory / NNInputs::fillRowV7 (NCHW [64, 22, 19, 19] and [64, 19]).
void generateMosaicCalibBoards64(
  std::vector<float>& outSpatialNchw,
  std::vector<float>& outGlobal
);

// Build standard-StableHLO BF16 activation collector graph for batchSize (e.g. 16).
// Outputs 2 stacked BF16 tensors: xq [33, batchSize * 91, 384] and xg [33, batchSize * 91, 384].
StableHloConvertResult buildMosaicCalibCollector(
  const ModelDesc& md,
  int batchSize
);

// Pure C++17 std::thread 2-stage BF2 FWHT-384 SpinQuant-lite + ActDenoise 2-pass TrajScale GPTQ quantizer (33 layers).
// Validates bit-level finiteness of inputs and outputs (immune to -ffast-math).
// Throws StringError on non-finite activations/weights or quantization failure.
MosaicQuantCache quantizeMosaicTf3Weights(
  const ModelDesc& md,
  const std::vector<uint16_t>& xqAllBf16,
  const std::vector<uint16_t>& xgAllBf16,
  int numTokensPerLayer
);

// On-disk atomic CRC32-verified .qbin v3 cache (keyed by ModelDesc::sha256, independent 8-entry LRU).
bool tryLoadMosaicQuantCache(
  const std::string& cacheDir,
  const std::string& modelSha256,
  MosaicQuantCache& outCache,
  Logger* logger
);
void trySaveMosaicQuantCache(
  const std::string& cacheDir,
  const std::string& modelSha256,
  const MosaicQuantCache& cache,
  Logger* logger
);

// Emit complete 5-output StableHLO MLIR + externalized weights for Mosaic tf3-b11c768.
// Supports all 4 tiers (Bf16, Mixed16, Mixed6, Int8), any runBatchSize = 4k <= 256,
// and any board geometry with nnXLen <= 19, nnYLen <= 19 (via in-graph 2D pad/slice).
// For Bf16 mode, qcache may be nullptr.
StableHloConvertResult buildMosaicTf3Program(
  const ModelDesc& md,
  const MosaicQuantCache* qcache,
  PjrtMosaicMode resolvedMode,
  int runBatchSize,
  int nnXLen,
  int nnYLen
);

// Self-contained zero-TPU unit tests for CI (mode parsing, template decompress + 8B grid patch,
// 2-stage BF2 FWHT-384 rotation equivalence, roundToEvenF32, .qbin v3 CRC32 & schema/corruption rejection,
// CleanCalib64 generator, ActDenoise + TrajScale GPTQ + NaN rejection, whitelist positive/negative checks,
// and 4-tier x multi-geometry MLIR emission on synthetic tf3-b11c768).
void runPjrtMosaicCpuUnitTests(const std::string& scratchDir);

} // namespace NeuralNet

#endif // NEURALNET_PJRT_MOSAIC_TF3_H_
