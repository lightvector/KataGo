// ONNX Runtime backend for KataGo.
//
// Loads standard .bin.gz KataGo model files, converts the ModelDesc to a serialized
// ONNX ModelProto via the same OnnxModelBuilder that the TensorRT backend uses, and
// hands the bytes to an Ort::Session. Inference is run through ONNX Runtime with a
// configurable execution provider, or EP (CPU, OpenVINO, CUDA, TensorRT, MIGraphX,
// CoreML, DirectML), selected at runtime via the onnxProvider config key. Not every
// provider is tested, and most need an ONNX Runtime package or build that includes
// them - see Compiling.md "Execution providers".
//
// The IO tensor protocol is identical to the TensorRT ONNX-emitter path (see
// onnxmodelbuilder.h): four NCHW float32 inputs declared in the order InputSpatial,
// InputGlobal, InputMeta, InputMask, and five NCHW float32 outputs OutputPolicyPass /
// OutputPolicy / OutputValue / OutputScoreValue / OutputOwnership, all raw logits.
// getOutput below reproduces the TensorRT backend's post-processing exactly (per-row
// optimism blend, inverse-symmetry, version-branched score-value decode) so that the
// same downstream decode path is shared.

#ifdef USE_ONNX_BACKEND

#include "../core/timer.h"
#include "../neuralnet/nninterface.h"
#include "../neuralnet/nneval.h"
#include "../neuralnet/nninputs.h"
#include "../neuralnet/modelversion.h"
#include "../neuralnet/onnxmodelbuilder.h"

#include <onnxruntime_cxx_api.h>
#ifdef __APPLE__
#include <coreml_provider_factory.h>
#endif
#ifdef _WIN32
// dml_provider_factory.h is only shipped by DirectML-enabled ONNX Runtime packages such as
// Microsoft.ML.OnnxRuntime.DirectML, not by the stock CPU prebuilt. Guard on availability so
// that building against an ORT without it still compiles, with the DirectML provider then
// failing at runtime with a clear error instead of at compile time.
#if __has_include(<dml_provider_factory.h>)
#include <dml_provider_factory.h>
#define KATAGO_ONNX_HAS_DML_PROVIDER_FACTORY 1
#endif
#endif

#include <cmath>
#include <unordered_map>
#include <fstream>
#include <cstdlib>
#include <mutex>
#include <set>

using namespace std;

//--------------------------------------------------------------

// ONNX execution providers this backend knows how to wire up. Being listed here means the
// wiring exists, not that the provider is tested - see Compiling.md "Execution providers".
// Exposing a new provider takes an entry here plus an AppendExecutionProvider_* branch in
// ComputeHandle.
static const char* const kKnownProviders[] = {
  "cpu", "openvino", "cuda", "tensorrt", "migraphx", "coreml", "directml",
};

//--------------------------------------------------------------

struct LoadedModel {
  ModelDesc modelDesc;
  string modelFileName;

  // True if the model came from a .onnx file rather than a .bin.gz. The graph is then taken verbatim
  // from externalOnnx.serializedModel instead of being emitted from weights.
  bool isExternalOnnx;
  OnnxModelBuilder::LoadResult externalOnnx;

  // One-time scale8 transform (see maybeApplyScale8), called from createComputeContext.
  //
  // It MUST run inside createComputeContext rather than lazily at compute-handle creation:
  // applyScale8ToReduceActivations() multiplies postProcessParams.outputScaleMultiplier by 8
  // to compensate for the 1/8-scaled graph outputs, and NNEvaluator snapshots
  // postProcessParams immediately after createComputeContext returns (nneval.cpp). A later
  // application would leave NNEvaluator decoding 1/8-scale outputs with the stale
  // multiplier. Running here also happens-before the server threads spawn and read
  // modelDesc in OnnxModelBuilder::build(). The mutex only keeps the transform idempotent
  // if multiple contexts are ever created on one model.
  mutable bool scale8Resolved;
  // Whether the transform took effect; it is skipped for models where the rescaling would be
  // unsound. Recorded in the emitted graph's metadata.
  mutable bool scale8Applied;
  mutable std::mutex scale8Mutex;

  LoadedModel(const string& fileName, const string& expectedSha256)
    : modelFileName(fileName), isExternalOnnx(false)
  {
    if(OnnxModelBuilder::isOnnxFileName(fileName)) {
      isExternalOnnx = true;
      // loadModelFile has no logger; createComputeHandle logs the graph's build settings instead.
      externalOnnx = OnnxModelBuilder::load(fileName, expectedSha256, modelDesc, NULL);
    }
    else {
      ModelDesc::loadFromFileMaybeGZipped(fileName, modelDesc, expectedSha256);
    }
    scale8Resolved = false;
    scale8Applied = isExternalOnnx && externalOnnx.buildParams.scale8Applied;
  }

  // Apply the scale8 FP16-range workaround exactly once per model, unless skipped via
  // onnxSkipScale8. See the comment on scale8Resolved for why this must run at
  // createComputeContext time.
  void maybeApplyScale8(bool skip, bool skipWasExplicit, Logger* logger) const {
    std::lock_guard<std::mutex> lock(scale8Mutex);
    if(scale8Resolved)
      return;
    scale8Resolved = true;
    // A loaded graph's weights are already whatever they are, and the postProcessParams read out of
    // the same file already match them. Applying the transform now would rescale
    // outputScaleMultiplier alone, decoding every output 8x too large.
    if(isExternalOnnx) {
      if(logger != NULL && skipWasExplicit && skip == externalOnnx.buildParams.scale8Applied)
        logger->write(
          string("ONNX backend: WARNING - config option onnxSkipScale8 = ") + Global::boolToString(skip) +
          " has no effect on a model loaded from a .onnx file. This graph was emitted with "
          "scale8Applied=" + Global::boolToString(externalOnnx.buildParams.scale8Applied)
        );
      return;
    }
    if(!skip)
      scale8Applied = const_cast<LoadedModel*>(this)->modelDesc.applyScale8ToReduceActivations();
  }

  LoadedModel() = delete;
  LoadedModel(const LoadedModel&) = delete;
  LoadedModel& operator=(const LoadedModel&) = delete;
};

LoadedModel* NeuralNet::loadModelFile(const string& file, const string& expectedSha256) {
  return new LoadedModel(file, expectedSha256);
}

void NeuralNet::freeLoadedModel(LoadedModel* loadedModel) {
  delete loadedModel;
}

const ModelDesc& NeuralNet::getModelDesc(const LoadedModel* loadedModel) {
  return loadedModel->modelDesc;
}

//--------------------------------------------------------------

// The provider choice is required rather than defaulted, since a cpu default silently runs
// many times slower than the user's hardware allows.
static string getRequiredProviderLowercase(ConfigParser& cfg) {
  if(!cfg.contains("onnxProvider"))
    throw StringError(
      "ONNX backend: onnxProvider is not set in the config. Set it to choose what hardware runs "
      "the neural net: openvino (Intel GPUs and NPUs), directml (DirectX 12 GPUs, Windows only), "
      "cuda or tensorrt (NVIDIA GPUs), migraphx (AMD GPUs, Linux only), or cpu (no GPU or NPU, "
      "slow).");
  return Global::toLower(cfg.getString("onnxProvider"));
}

//--------------------------------------------------------------

// One evaluation in the startup check (see "Startup check" below), reduced to the values it compares,
// decoded with the same output scaling as NNEvaluator.
struct StartupCheckOutput {
  bool allFinite = true;
  double winMinusLoss = 0.0;      // from the perspective of the player to move
  vector<double> policy;          // probabilities, over StartupCheckCase::legalPolicyIdxs
  vector<double> ownership;       // in [-1,1], over StartupCheckCase::boardPosIdxs
};

struct StartupCheckCase {
  std::unique_ptr<NNResultBuf> input;
  vector<int> legalPolicyIdxs;    // policy indices of the legal moves, including pass
  vector<int> boardPosIdxs;       // net positions of the board's points
  StartupCheckOutput reference;   // computed on ONNX Runtime's CPU provider
};

struct ComputeContext {
  Ort::Env env;
  int nnXLen;
  int nnYLen;
  string providerName;
  // onnxUseFP16 after applying the deprecated onnxOpenVINOPrecision. Auto is the provider default.
  enabled_t fp16Mode;
  string openvinoDeviceType;
  string openvinoCacheDir;
  // Optional OpenVINO provider options (empty = not passed to ORT)
  string openvinoNumStreams;  // 1-8
  bool transformerNHWC;         // run the trunk block stack channel-last (NHWC)
  bool transformerNHWCWasSet;   // onnxTransformerNHWC is in the config, rather than defaulted
  bool transformerOptimize;     // fuse transformer projections and drop redundant masks (onnxTransformerOptimize)
  bool skipScale8;              // skip the scale8 FP16-range workaround (see createComputeContext)
  // Pad every inference up to the max batch size so the graph only ever sees one input shape.
  // Auto resolves per handle in shouldPadBatch(), since it depends on the provider and, for
  // OpenVINO, on that thread's device.
  enabled_t padBatchMode;
  bool startupCheck;            // onnxStartupCheck, see createComputeHandle
  // Whether the loaded model has transformer blocks. OpenVINO on GPU miscomputes transformer
  // graphs with a dynamic batch dimension on some Intel GPUs, so those models are padded and
  // given a concrete input shape instead (see shouldPadBatch).
  bool modelHasTransformerBlocks;

  // Per-thread device type (index = serverThreadIdx). Filled with openvinoDeviceType
  // by default, and individual entries are replaced by onnxOpenVINODeviceTypeThread<N>.
  std::vector<std::string> perThreadDeviceType;

  // Startup check state shared by all handles, guarded by startupCheckMutex. The first handle to
  // run the check fills startupCheckCases, which are read-only from then on.
  std::mutex startupCheckMutex;
  bool startupCheckCasesComputed;
  vector<StartupCheckCase> startupCheckCases;  // stays empty if the CPU reference could not be computed
  // An NHWC handle failed the check, so later handles start out NCHW instead of failing it again.
  bool nhwcFailedStartupCheck;

  ComputeContext(int xLen, int yLen)
    : env(ORT_LOGGING_LEVEL_WARNING, "KataGoOnnx"),
      nnXLen(xLen),
      nnYLen(yLen),
      providerName("cpu"),
      fp16Mode(enabled_t::Auto),
      openvinoDeviceType("GPU"),
      openvinoCacheDir(""),
      openvinoNumStreams(""),
      transformerNHWC(true),
      transformerNHWCWasSet(false),
      transformerOptimize(true),
      skipScale8(false),
      padBatchMode(enabled_t::Auto),
      startupCheck(true),
      modelHasTransformerBlocks(false),
      startupCheckCasesComputed(false),
      nhwcFailedStartupCheck(false)
  {}
};

static std::vector<std::string> parseDeviceNames(const std::string& deviceType);
static bool deviceListIncludesNpu(const std::string& deviceType);

ComputeContext* NeuralNet::createComputeContext(
  const std::vector<int>& gpuIdxs,
  Logger* logger,
  int nnXLen,
  int nnYLen,
  const string& homeDataDirOverride,
  enabled_t useFP16Mode,
  const LoadedModel* loadedModel,
  ConfigParser& cfg
) {
  (void)gpuIdxs;
  (void)homeDataDirOverride;
  // Logged before any config check can throw, since provider behavior varies across ORT versions.
  if(logger != NULL)
    logger->write("ONNX backend: ONNX Runtime version " + Ort::GetVersionString());
  ComputeContext* ctx = new ComputeContext(nnXLen, nnYLen);
  ctx->modelHasTransformerBlocks = loadedModel->modelDesc.hasAnyTransformerBlocks();

  // Provider selection. OpenVINO is the EP used for Intel Arc GPUs.
  ctx->providerName = getRequiredProviderLowercase(cfg);

  {
    bool knownProvider = false;
    for(const char* p : kKnownProviders) {
      if(ctx->providerName == p) {
        knownProvider = true;
        break;
      }
    }
    if(!knownProvider)
      throw StringError(
        "ONNX backend: unknown onnxProvider '" + ctx->providerName +
        "'. Known providers: cpu, openvino, cuda, tensorrt, migraphx, coreml, directml.");
  }

  // OpenVINO EP options.
  ctx->openvinoDeviceType = cfg.contains("onnxOpenVINODeviceType") ? cfg.getString("onnxOpenVINODeviceType") : "GPU";
  ctx->openvinoCacheDir = cfg.contains("onnxOpenVINOCacheDir") ? cfg.getString("onnxOpenVINOCacheDir") : "";
  ctx->openvinoNumStreams = cfg.contains("onnxOpenVINONumStreams") ? cfg.getString("onnxOpenVINONumStreams") : "";
  ctx->padBatchMode = cfg.contains("onnxPadBatch") ? cfg.getEnabled("onnxPadBatch") : enabled_t::Auto;

  // Precision works as on other backends. Auto is the provider's default, which is FP16 for
  // OpenVINO and FP32 for every other provider. True is FP16, which only OpenVINO supports. False
  // is FP32, which on an NPU is done by running that thread on the CPU, see usesCpuFallback.
  ctx->fp16Mode = useFP16Mode;
  if(ctx->providerName == "openvino" && cfg.contains("onnxOpenVINOPrecision")) {
    // Deprecated in favor of onnxUseFP16. FP16 and FP32 are accepted since they mean exactly
    // onnxUseFP16 = true and false. The provider's ACCURACY value keeps whatever precision the
    // graph has. That is FP32 for the graph built from a .bin.gz model, so it is accepted there
    // as onnxUseFP16 = false, but not for a .onnx file, which may contain FP16 operations.
    const string precision = Global::toUpper(Global::trim(cfg.getString("onnxOpenVINOPrecision")));
    const bool accuracyAsFP32 = precision == "ACCURACY" && !loadedModel->isExternalOnnx;
    if(precision != "FP16" && precision != "FP32" && !accuracyAsFP32)
      throw StringError(
        "ONNX backend: onnxOpenVINOPrecision = " + cfg.getString("onnxOpenVINOPrecision") + " is not supported" +
        string(precision == "ACCURACY" ? " for .onnx model files" : "") + ". "
        "onnxOpenVINOPrecision is deprecated, use onnxUseFP16 = false for FP32 or onnxUseFP16 = true for FP16.");
    const enabled_t precisionMode = precision == "FP16" ? enabled_t::True : enabled_t::False;
    // onnxUseFP16 takes precedence. This is also how an FP32 reference evaluator, created with
    // useFP16 forced to false, overrides the config.
    if(ctx->fp16Mode == enabled_t::Auto)
      ctx->fp16Mode = precisionMode;
    if(logger != NULL) {
      if(ctx->fp16Mode == precisionMode)
        logger->write(
          "ONNX backend: WARNING - onnxOpenVINOPrecision is deprecated, use onnxUseFP16 = " +
          string(precisionMode == enabled_t::True ? "true" : "false") + " instead");
      else
        logger->write(
          "ONNX backend: WARNING - onnxOpenVINOPrecision is deprecated. Ignoring it, since precision is "
          "set by useFP16, or this is an FP32 evaluator created for testing.");
    }
  }
  if(ctx->fp16Mode == enabled_t::True && ctx->providerName != "openvino")
    throw StringError(
      "ONNX backend: FP16 (onnxUseFP16 or useFP16 = true) is not supported with onnxProvider = " + ctx->providerName +
      ", which runs the neural net in FP32. Only the openvino provider supports FP16.");

  // Trunk layout for transformer models. Default NHWC (channel-last), matching the TensorRT
  // backend's trtTransformerNHWC default. NHWC is markedly faster for transformer trunks on some
  // OpenVINO GPUs, but was measured 3x slower on an Intel NPU. It is ignored entirely for models
  // without transformer blocks. See createComputeHandle for when it switches to NCHW by itself.
  ctx->transformerNHWCWasSet = cfg.contains("onnxTransformerNHWC");
  ctx->transformerNHWC = ctx->transformerNHWCWasSet ? cfg.getBool("onnxTransformerNHWC") : true;
  // Transformer graph optimizations. On by default; disable to fall back to the plain emitted graph
  // (useful for A/B timing or to rule them out when investigating a numerical issue).
  ctx->transformerOptimize = cfg.contains("onnxTransformerOptimize") ? cfg.getBool("onnxTransformerOptimize") : true;
  if(loadedModel->isExternalOnnx && logger != NULL && cfg.contains("onnxTransformerNHWC") &&
     ctx->transformerNHWC != loadedModel->externalOnnx.buildParams.transformerNHWC &&
     loadedModel->modelDesc.hasAnyTransformerBlocks())
    logger->write(
      "ONNX backend: WARNING - onnxTransformerNHWC = " + Global::boolToString(ctx->transformerNHWC) +
      " has no effect on a model loaded from a .onnx file. The trunk layout is baked into the graph "
      "(transformerNHWC=" + Global::boolToString(loadedModel->externalOnnx.buildParams.transformerNHWC) + ").");

  // Skip the scale8 FP16-range workaround. Default false, meaning the workaround is applied.
  // See the onnxSkipScale8 documentation in configs/gtp_example.cfg for the tradeoff.
  ctx->skipScale8 = cfg.contains("onnxSkipScale8") ? cfg.getBool("onnxSkipScale8") : false;

  // Must happen here rather than at compute-handle creation. See LoadedModel::scale8Resolved.
  loadedModel->maybeApplyScale8(ctx->skipScale8, cfg.contains("onnxSkipScale8"), logger);

  ctx->startupCheck = cfg.contains("onnxStartupCheck") ? cfg.getBool("onnxStartupCheck") : true;

  // --- Per-thread device type assignment ---
  // Pre-parse onnxOpenVINODeviceTypeThread<N> keys so ComputeHandle can look up
  // the device type for each server thread without reaching back into ConfigParser.
  {
    int numThreads = 1;
    if(cfg.contains("numNNServerThreadsPerModel"))
      numThreads = cfg.getInt("numNNServerThreadsPerModel", 1, 1024);
    ctx->perThreadDeviceType.resize(numThreads, ctx->openvinoDeviceType);
    for(int t = 0; t < numThreads; t++) {
      string key = "onnxOpenVINODeviceTypeThread" + Global::intToString(t);
      if(cfg.contains(key))
        ctx->perThreadDeviceType[t] = cfg.getString(key);
    }
  }

  // The OpenVINO provider is only used for GPU/NPU acceleration here. For CPU inference the
  // plain cpu provider (or the Eigen backend) is the right tool, so reject any device string
  // that resolves to CPU alone (CPU, cpu, CPU.0, AUTO:CPU, ...). Composite strings that also
  // list a non-CPU device (e.g. AUTO:GPU,CPU) keep CPU only as an OpenVINO-internal fallback
  // and are allowed.
  if(ctx->providerName == "openvino") {
    for(int t = 0; t < (int)ctx->perThreadDeviceType.size(); t++) {
      // The provider still accepts an old device_type form with a precision suffix, such as
      // GPU_FP16, which would set precision in a second place. OpenVINO device names never
      // contain an underscore.
      if(ctx->perThreadDeviceType[t].find('_') != string::npos)
        throw StringError(
          "ONNX backend: OpenVINO device_type " + ctx->perThreadDeviceType[t] + " is not supported. "
          "Remove the precision suffix and set onnxUseFP16 instead.");
      std::vector<std::string> deviceNames = parseDeviceNames(ctx->perThreadDeviceType[t]);
      bool allCpu = !deviceNames.empty();
      for(const std::string& name : deviceNames) {
        if(name != "CPU")
          allCpu = false;
      }
      if(allCpu)
        throw StringError(
          "ONNX backend: OpenVINO provider with device_type = " + ctx->perThreadDeviceType[t] +
          " is not supported. For CPU inference use onnxProvider = cpu (or the Eigen backend); "
          "the OpenVINO provider is for GPU/NPU acceleration only.");
    }
  }

  if(logger != NULL)
    logger->write("ONNX backend: creating compute context for " +
                  Global::intToString(nnXLen) + "x" + Global::intToString(nnYLen) +
                  " with provider '" + ctx->providerName + "'");

  return ctx;
}

void NeuralNet::freeComputeContext(ComputeContext* computeContext) {
  delete computeContext;
}

//--------------------------------------------------------------
// Helper: list the short device names an OpenVINO device_type string can run on, dropping
// device index suffixes and the qualifier of a composite (AUTO/MULTI/HETERO) string.
//
//   "NPU"               -> {"NPU"}
//   "GPU" / "GPU.1"     -> {"GPU"}
//   "AUTO:GPU,CPU"      -> {"GPU","CPU"}
//   "MULTI:GPU.0,GPU.1" -> {"GPU","GPU"}
//--------------------------------------------------------------
static std::vector<std::string> parseDeviceNames(const std::string& deviceType) {
  std::string upper = Global::trim(Global::toUpper(deviceType));

  std::string devices = upper;
  size_t colonPos = upper.find(':');
  if(colonPos != std::string::npos) {
    std::string prefix = upper.substr(0, colonPos);
    if(prefix == "AUTO" || prefix == "MULTI" || prefix == "HETERO")
      devices = upper.substr(colonPos + 1);
  }

  std::vector<std::string> names;
  for(const std::string& piece : Global::split(devices, ',')) {
    std::string name = Global::trim(piece);
    size_t dotPos = name.find('.');
    if(dotPos != std::string::npos)
      name = name.substr(0, dotPos);
    if(!name.empty())
      names.push_back(name);
  }
  return names;
}

// True if an OpenVINO device_type string can select an NPU. Matches NPU anywhere in the string,
// so that composite prefixes parseDeviceNames does not know, such as BATCH:, still count.
static bool deviceListIncludesNpu(const std::string& deviceType) {
  return Global::toUpper(deviceType).find("NPU") != string::npos;
}

//--------------------------------------------------------------
// Helper: should this handle pad every inference up to the max batch size?
//
// Some execution providers compile the graph for one exact input shape and recompile whenever
// the shape changes, and KataGo's search varies the batch size from call to call, so on those
// providers nearly every inference pays a recompile, costing most of the potential throughput.
// The compiled graphs are not cached per shape, so the cost never amortizes and warming up over
// a ladder of batch sizes would not help. Padding trades some wasted arithmetic in short batches
// for holding the shape still, and Setup::MaxBatchSizeRequest keeps the batch small enough that
// the trade stays worth it.
//
// Auto turns this on only where that trade pays:
//   - directml: always.
//   - openvino: when this thread's device string can select an NPU, which has the same recompile
//     behavior, unlike OpenVINO's GPU path which handles varying shapes fine.
//     "Can select" is the strongest statement available: for an explicit "NPU"/"NPU.0" we know,
//     but for a composite like AUTO:GPU,NPU the choice is OpenVINO's at runtime and is not
//     reported back through ORT's API, so any string mentioning NPU is treated as maybe-NPU.
//   - openvino transformer models on a GPU: additionally, some Intel GPUs give wrong outputs from
//     an OpenVINO transformer graph whose batch dimension is dynamic (correct on the first
//     inference, wrong afterwards), while a concrete input shape is correct. Fixed-shape padding
//     lets the backend pass a concrete reshape_input to the EP; convnets measured fine dynamic.
//   - everything else: off, since those providers handle varying shapes without recompiling.
//--------------------------------------------------------------
static bool padsBatchForDevice(const string& providerName, enabled_t padBatchMode, const string& deviceType) {
  if(padBatchMode == enabled_t::True)
    return true;
  if(padBatchMode == enabled_t::False)
    return false;

  if(providerName == "directml")
    return true;
  if(providerName == "openvino") {
    if(deviceListIncludesNpu(deviceType))
      return true;
  }
  return false;
}

static string getThreadDeviceType(const ComputeContext* ctx, int serverThreadIdx) {
  if(serverThreadIdx >= 0 && serverThreadIdx < (int)ctx->perThreadDeviceType.size())
    return ctx->perThreadDeviceType[serverThreadIdx];
  return ctx->openvinoDeviceType;
}

// OpenVINO's device string for a thread's device type and device index, e.g. GPU and 1 -> GPU.1. A
// device type that already selects a device, such as GPU.1 or AUTO:GPU,CPU, is used as is.
static string openvinoDeviceWithIndex(const string& deviceType, int deviceIdx) {
  if(deviceIdx > 0 && deviceType.find('.') == string::npos && deviceType.find(':') == string::npos)
    return deviceType + "." + Global::intToString(deviceIdx);
  return deviceType;
}

// Whether this server thread runs on ONNX Runtime's CPU provider instead of OpenVINO. The NPU only
// runs FP16, so in FP32 mode a thread whose device string can select an NPU runs on the CPU, as the
// Metal backend does for the Neural Engine. The CPU provider ships in every ONNX package, unlike
// OpenVINO's own CPU plugin.
static bool usesCpuFallback(const ComputeContext* ctx, int serverThreadIdx) {
  return ctx->providerName == "openvino" && ctx->fp16Mode == enabled_t::False &&
    deviceListIncludesNpu(getThreadDeviceType(ctx, serverThreadIdx));
}

static string getThreadProvider(const ComputeContext* ctx, int serverThreadIdx) {
  return usesCpuFallback(ctx, serverThreadIdx) ? string("cpu") : ctx->providerName;
}

static bool shouldPadBatch(const ComputeContext* ctx, int serverThreadIdx) {
  const string provider = getThreadProvider(ctx, serverThreadIdx);
  const string deviceType = getThreadDeviceType(ctx, serverThreadIdx);
  if(padsBatchForDevice(provider, ctx->padBatchMode, deviceType))
    return true;
  // OpenVINO's GPU plugin miscomputes this transformer graph when the batch dimension is dynamic:
  // on some Intel integrated GPUs it is correct on the first inference after loading and wrong
  // from then on, while a graph with a concrete batch shape is correct. Running every inference
  // at a fixed batch and giving the EP a concrete reshape_input (below) makes the graph static.
  // Transformer nets get the padding; convnets measured fine with dynamic shapes.
  if(ctx->padBatchMode == enabled_t::Auto && provider == "openvino" &&
     ctx->modelHasTransformerBlocks && !deviceListIncludesNpu(deviceType))
    return true;
  return false;
}

// Write a message to the log, and also to stderr if the log does not already go to the terminal,
// as the Metal backend does, for messages the user should see even if they never read the log.
static void logAndShow(Logger* logger, const string& msg) {
  if(logger != NULL)
    logger->write(msg);
  if(logger == NULL || (!logger->isLoggingToStderr() && !logger->isLoggingToStdout()))
    cerr << msg << endl;
}

//--------------------------------------------------------------

struct ComputeHandle {
  ComputeContext* ctx;
  std::unique_ptr<Ort::Session> session;
  int modelVersion;
  int numInputChannels;
  int numInputGlobalChannels;
  int numInputMetaChannels;
  int numPolicyChannels;
  int numValueChannels;
  int numScoreValueChannels;
  int numOwnershipChannels;

  // Queried graph input/output names (and raw-char pointer views for Run).
  vector<string> inputNames;
  vector<string> outputNames;
  vector<const char*> inputNamePtrs;
  vector<const char*> outputNamePtrs;

  // Pad short batches out to a constant number of rows, see shouldPadBatch().
  bool padBatch;
  // Concrete batch size every inference runs at when padBatch is set. Zero otherwise.
  int fixedBatchSize;
  // Only the OpenVINO provider runs the fp32 graph at FP16, which it does unless in FP32 mode.
  bool usingFP16;

  // isCpuReference makes a handle on ONNX Runtime's CPU provider in FP32, whatever the config says,
  // to compute the reference outputs of the startup check.
  ComputeHandle(
    ComputeContext* context, const LoadedModel& loadedModel, Logger* logger, int deviceIdxForThread, int serverThreadIdx,
    bool requireExactNNLen, bool transformerNHWC, int maxBatchSizeForGraph, bool isCpuReference)
    : ctx(context),
      modelVersion(loadedModel.modelDesc.modelVersion),
      numInputChannels(loadedModel.modelDesc.numInputChannels),
      numInputGlobalChannels(loadedModel.modelDesc.numInputGlobalChannels),
      numInputMetaChannels(loadedModel.modelDesc.numInputMetaChannels),
      numPolicyChannels(loadedModel.modelDesc.numPolicyChannels),
      numValueChannels(loadedModel.modelDesc.numValueChannels),
      numScoreValueChannels(loadedModel.modelDesc.numScoreValueChannels),
      numOwnershipChannels(loadedModel.modelDesc.numOwnershipChannels),
      padBatch(!isCpuReference && shouldPadBatch(context, serverThreadIdx)),
      fixedBatchSize(padBatch ? maxBatchSizeForGraph : 0),
      usingFP16(!isCpuReference && getThreadProvider(context, serverThreadIdx) == "openvino" && context->fp16Mode != enabled_t::False)
  {
    testAssert(!padBatch || fixedBatchSize > 0);
    // The graph either comes verbatim from a .onnx file, or is emitted here from the .bin.gz weights
    // by the same emitter the TensorRT backend uses. Either way Ort::Session parses it directly. The
    // FP32 node-name lists are ignored, since ORT has no per-node precision API.
    OnnxModelBuilder::Result onnxResult;   // only filled on the emit path
    const string* onnxBytesPtr = NULL;
    if(loadedModel.isExternalOnnx) {
      OnnxModelBuilder::checkRuntimeParams(
        loadedModel.externalOnnx, loadedModel.modelFileName, ctx->nnXLen, ctx->nnYLen, requireExactNNLen);
      if(logger != NULL && serverThreadIdx <= 0) {
        const OnnxModelBuilder::BuildParams& params = loadedModel.externalOnnx.buildParams;
        logger->write(Global::strprintf(
          "ONNX backend: using the graph from %s as-is (emitted for %dx%d, requireExactNNLen=%s, "
          "transformerNHWC=%s, scale8Applied=%s)",
          loadedModel.modelFileName.c_str(), params.nnXLen, params.nnYLen,
          Global::boolToString(params.requireExactNNLen).c_str(),
          Global::boolToString(params.transformerNHWC).c_str(),
          Global::boolToString(params.scale8Applied).c_str()));
        // The OpenVINO EP mis-binds inputs declared after one that no node consumes (ORT >= 1.23).
        // It surfaces as a shape-mismatch crash on the first evaluation, which is hard to trace
        // back to the graph.
        if(loadedModel.externalOnnx.danglingInputNotDeclaredLast)
          logger->write(
            string("ONNX backend: ") + (ctx->providerName == "openvino" ? "WARNING" : "note") + " - " +
            loadedModel.modelFileName +
            " declares a graph input that no node consumes, ahead of inputs that are consumed. The "
            "OpenVINO execution provider binds the inputs after it to the wrong buffers and fails "
            "with a shape mismatch. Unconsumed inputs must be declared last.");
      }
      // Read straight out of the LoadedModel, which outlives every compute handle - no need for a
      // per-thread copy of what can be hundreds of MB.
      onnxBytesPtr = &loadedModel.externalOnnx.serializedModel;
    }
    else {
      if(logger != NULL)
        logger->write("ONNX backend: building ONNX graph from model weights...");
      // TODO: every server thread re-runs this build, transiently duplicating the fully
      // weight-baked serialized proto (hundreds of MB for large nets) across N spawning
      // threads. The bytes are identical per (nnXLen, nnYLen, requireExactNNLen,
      // transformerNHWC), so they could be built once in the ComputeContext and shared.
      OnnxModelBuilder::BuildParams buildParams;
      buildParams.nnXLen = ctx->nnXLen;
      buildParams.nnYLen = ctx->nnYLen;
      buildParams.requireExactNNLen = requireExactNNLen;
      buildParams.transformerNHWC = transformerNHWC;
      buildParams.transformerOptimize = ctx->transformerOptimize;
      buildParams.scale8Applied = loadedModel.scale8Applied;
      onnxResult = OnnxModelBuilder::build(loadedModel.modelDesc, buildParams, logger);
      onnxBytesPtr = &onnxResult.serializedModel;
    }
    const string& onnxBytes = *onnxBytesPtr;

    if(logger != NULL)
      logger->write("ONNX backend: ONNX graph ready (" + Global::uint64ToString(onnxBytes.size()) + " bytes)");

    // Dump the ONNX model to a file when KATAGO_DUMP_ONNX is set (debug aid).
    {
      const char* dumpPath = getenv("KATAGO_DUMP_ONNX");
      if(dumpPath != nullptr && dumpPath[0] != '\0') {
        ofstream dumpFile(dumpPath, ios::binary);
        if(dumpFile.is_open()) {
          dumpFile.write(onnxBytes.data(), (streamsize)onnxBytes.size());
          dumpFile.close();
          if(logger != NULL)
            logger->write(string("ONNX backend: dumped ONNX model to ") + dumpPath +
                          " (" + Global::uint64ToString(onnxBytes.size()) + " bytes)");
        } else if(logger != NULL) {
          logger->write(string("ONNX backend: WARNING - could not open dump path ") + dumpPath);
        }
      }
    }

    Ort::SessionOptions sessionOpts;

    const string provider = isCpuReference ? string("cpu") : getThreadProvider(ctx, serverThreadIdx);
    if(!isCpuReference && usesCpuFallback(ctx, serverThreadIdx)) {
      // A much slower engine with the explanation only in a log file would be confusing.
      logAndShow(
        logger,
        "ONNX backend thread " + Global::intToString(serverThreadIdx) + ": device_type " +
        getThreadDeviceType(ctx, serverThreadIdx) + " can use the NPU, which only runs FP16. FP16 is "
        "disabled, so this thread runs on the CPU in FP32 instead, which is much slower.");
    }
    if(provider == "coreml") {
#ifdef __APPLE__
      uint32_t coremlFlags = COREML_FLAG_CREATE_MLPROGRAM;
      Ort::ThrowOnError(OrtSessionOptionsAppendExecutionProvider_CoreML(sessionOpts, coremlFlags));
      if(logger != NULL)
        logger->write("ONNX backend: CoreML execution provider enabled (MLProgram mode)");
#else
      throw StringError("ONNX backend: CoreML is only available on Apple platforms");
#endif
    }
    else if(provider == "cuda") {
      OrtCUDAProviderOptions cudaOpts{};
      cudaOpts.device_id = (unsigned int)(deviceIdxForThread >= 0 ? deviceIdxForThread : 0);
      sessionOpts.AppendExecutionProvider_CUDA(cudaOpts);
      if(logger != NULL)
        logger->write("ONNX backend: CUDA execution provider enabled, device_id=" + Global::intToString((int)cudaOpts.device_id));
    }
    else if(provider == "tensorrt") {
      // The V2 options start from ORT's defaults. The legacy OrtTensorRTProviderOptions struct has no
      // constructor, so zero-filling it sets some options to invalid values that ORT warns about.
      const int deviceId = deviceIdxForThread >= 0 ? deviceIdxForThread : 0;
      Ort::TensorRTProviderOptions trtOpts;
      trtOpts.Update({{"device_id", Global::intToString(deviceId)}});
      sessionOpts.AppendExecutionProvider_TensorRT_V2(*trtOpts);
      if(logger != NULL)
        logger->write("ONNX backend: TensorRT execution provider enabled, device_id=" + Global::intToString(deviceId));
    }
    else if(provider == "migraphx") {
      OrtMIGraphXProviderOptions migraphxOpts{};
      migraphxOpts.device_id = (unsigned int)(deviceIdxForThread >= 0 ? deviceIdxForThread : 0);
      sessionOpts.AppendExecutionProvider_MIGraphX(migraphxOpts);
      if(logger != NULL)
        logger->write("ONNX backend: MIGraphX execution provider enabled, device_id=" + Global::intToString((int)migraphxOpts.device_id));
    }
    else if(provider == "openvino") {
      // The OpenVINO EP runs the graph nodes itself with its own internal threading, leaving
      // ORT's intra-op pool with only the few EP-external nodes. With one ORT session per
      // nn-server thread, leaving the default intra-op thread count would oversubscribe the
      // CPU with N x M worker pools. Pin it to 1 for this provider only.
      sessionOpts.SetIntraOpNumThreads(1);

      const string threadDeviceType = getThreadDeviceType(ctx, serverThreadIdx);

      // --- Build EP option map ---
      std::unordered_map<std::string, std::string> openvinoOpts;

      // Map the per-thread device index (from the gpuToUse*/deviceToUse* config keys) into OpenVINO's
      // device_type suffix, e.g. GPU -> GPU.1. The OpenVINO EP selects devices via device_type
      // ("GPU.0", "GPU.1", ...). The legacy device_id provider option is deprecated and only accepts
      // a bare device name, so passing a numeric index there would throw at session creation.
      const string deviceType = openvinoDeviceWithIndex(threadDeviceType, deviceIdxForThread);
      if(deviceIdxForThread > 0 && deviceType == threadDeviceType && logger != NULL)
        logger->write(
          "ONNX backend: device index " + Global::intToString(deviceIdxForThread) +
          " ignored for device_type '" + deviceType +
          "' because it already selects a specific device (\"GPU.1\"-style suffix) or is a "
          "composite/qualified device string (AUTO:/MULTI:/HETERO:). "
          "Select the device explicitly in onnxOpenVINODeviceType or the per-thread onnxOpenVINODeviceTypeThread<N> override.");
      openvinoOpts["device_type"] = deviceType;

      auto setIfNotEmpty = [&](const char* ortKey, const std::string& val) {
        if(!val.empty())
          openvinoOpts[ortKey] = val;
      };
      setIfNotEmpty("cache_dir",   ctx->openvinoCacheDir);
      setIfNotEmpty("precision",   ctx->fp16Mode == enabled_t::True ? "FP16" : ctx->fp16Mode == enabled_t::False ? "FP32" : "");
      setIfNotEmpty("num_streams", ctx->openvinoNumStreams);

      // When every inference runs at a fixed batch (padBatch), also tell the EP that fixed shape.
      // The graph's ONNX batch dimension is symbolic, so without this the EP compiles a dynamic
      // shape model. A concrete input shape is both faster to run and avoids an OpenVINO GPU
      // miscomputation of dynamic-batch transformer graphs (see shouldPadBatch).
      // Not on the NPU: its provider path already disables dynamic shapes internally, and adding
      // reshape_input there measured slower (the NPU compiles the symbolic-batch graph itself).
      if(padBatch && !deviceListIncludesNpu(deviceType)) {
        string reshape;
        auto addInputShape = [&](const string& name, const vector<int64_t>& dims) {
          if(!reshape.empty())
            reshape += ",";
          reshape += name + "[";
          for(size_t i = 0; i < dims.size(); i++) {
            if(i > 0)
              reshape += ",";
            reshape += Global::int64ToString(dims[i]);
          }
          reshape += "]";
        };
        addInputShape("InputSpatial", {fixedBatchSize, numInputChannels, ctx->nnYLen, ctx->nnXLen});
        addInputShape("InputGlobal", {fixedBatchSize, numInputGlobalChannels, 1, 1});
        if(numInputMetaChannels > 0)
          addInputShape("InputMeta", {fixedBatchSize, numInputMetaChannels, 1, 1});
        // With requireExactNNLen the graph never consumes InputMask, and the ONNX frontend drops
        // an unused input from the OpenVINO model. Naming it in reshape_input would then fail
        // with "Input for tensor name 'InputMask' is not found".
        if(!requireExactNNLen)
          addInputShape("InputMask", {fixedBatchSize, 1, ctx->nnYLen, ctx->nnXLen});
        openvinoOpts["reshape_input"] = reshape;
      }

      // Some ORT OpenVINO builds reject optional keys. cache_dir and num_streams are
      // tuning-only, so if the EP rejects the option set, retry without them and degrade
      // gracefully. precision is never dropped: silently discarding a precision request from
      // onnxUseFP16 could run the net at a different precision than the user demanded, so a
      // rejection with precision set stays fatal.
      static const char* droppableKeys[] = {
        "cache_dir", "num_streams"
      };
      // Wraps a final, non-retryable rejection. If a precision request is in play, explain why
      // it was deliberately not dropped, since the EP's own error may be opaque. Only valid to
      // call while handling an exception (the bare throw rethrows the current one).
      auto throwFinalError = [&openvinoOpts](const Ort::Exception& err) {
        if(openvinoOpts.count("precision") > 0)
          throw StringError(
            string("ONNX backend: OpenVINO provider rejected its options. The precision option "
            "was kept because it comes from the FP16 setting, and this "
            "EP or device may not support it. Error: ") + err.what());
        throw;
      };
      try {
        sessionOpts.AppendExecutionProvider_OpenVINO_V2(openvinoOpts);
      }
      catch(const Ort::Exception& e) {
        bool hadDroppableKeys = false;
        for(const char* k : droppableKeys) {
          if(openvinoOpts.count(k) > 0) {
            hadDroppableKeys = true;
            break;
          }
        }
        if(!hadDroppableKeys)
          throwFinalError(e);

        if(logger != NULL) {
          logger->write(
            string("ONNX backend: OpenVINO provider options rejected, retrying without cache_dir/num_streams. Error: ") +
            e.what()
          );
        }
        for(const char* k : droppableKeys)
          openvinoOpts.erase(k);
        try {
          sessionOpts.AppendExecutionProvider_OpenVINO_V2(openvinoOpts);
        }
        catch(const Ort::Exception& e2) {
          throwFinalError(e2);
        }
      }

      if(logger != NULL) {
        string extras;
        for(const char* k : {"cache_dir", "precision", "num_streams"}) {
          if(openvinoOpts.count(k) > 0)
            extras += string(", ") + k + "=" + openvinoOpts[k];
        }
        logger->write(
          "ONNX backend: OpenVINO execution provider enabled for thread " + Global::intToString(serverThreadIdx) +
          ", device_type=" + deviceType + extras
        );
      }
    }
    else if(provider == "directml") {
#ifdef _WIN32
#if defined(KATAGO_ONNX_HAS_DML_PROVIDER_FACTORY)
      // DirectML does not support memory-pattern optimization and requires sequential
      // execution mode (see the ORT DirectML EP docs). With one session per nn-server
      // thread the single-Run restriction of a DML session is satisfied naturally.
      sessionOpts.DisableMemPattern();
      sessionOpts.SetExecutionMode(ORT_SEQUENTIAL);

      // Prefer the OrtDmlApi route: the plain OrtSessionOptionsAppendExecutionProvider_DML
      // export in dml_provider_factory.h is deprecated. Check the status by hand rather
      // than via Ort::ThrowOnError so that a DML-less ORT build produces this friendly
      // error instead of a generic Ort::Exception.
      const OrtDmlApi* dmlApi = nullptr;
      {
        const OrtApi* ortApi = OrtGetApiBase()->GetApi(ORT_API_VERSION);
        OrtStatus* status = ortApi->GetExecutionProviderApi("DML", ORT_API_VERSION, (const void**)&dmlApi);
        if(status != nullptr || dmlApi == nullptr) {
          string detail = status != nullptr ? ortApi->GetErrorMessage(status) : "GetExecutionProviderApi returned null";
          if(status != nullptr)
            ortApi->ReleaseStatus(status);
          throw StringError(
            "ONNX backend: DirectML execution provider is not available in this ONNX Runtime build: " + detail);
        }
      }

      int dmlDeviceId = deviceIdxForThread >= 0 ? deviceIdxForThread : 0;
      try {
        Ort::ThrowOnError(dmlApi->SessionOptionsAppendExecutionProvider_DML(sessionOpts, dmlDeviceId));
      }
      catch(const std::exception& e) {
        // SessionOptionsAppendExecutionProvider_DML is where ORT creates the D3D12/DirectML
        // device. A failure here (too-old DirectML, missing device, driver issue) would otherwise
        // become a silent fastfail on Windows when it escapes the nn-server thread, so log the
        // cause and the fix before rethrowing. DMLCreateDevice1 reports an unsupported minimum
        // feature level as DXGI_ERROR_UNSUPPORTED (0x887A0004) - i.e. a DirectML runtime/driver
        // too old for feature level 5.0 - and anything else is a different setup problem.
        string what = string(e.what());
        string low = Global::toLower(what);
        bool versionTooOld = low.find("887a0004") != string::npos || low.find("dxgi_error_unsupported") != string::npos;
        string msg = string("ONNX backend: DirectML init failed: ") + what + ". ";
        if(versionTooOld) {
          msg += "DirectML feature level 5.0 (DirectML.dll >= 1.8.0) is unavailable - Windows 10's "
                 "inbox DirectML is only 1.1.0. Copy Microsoft.AI.DirectML's DirectML.dll "
                 "next to onnxruntime.dll. Update the GPU driver if it still fails. "
                 "See https://github.com/lightvector/KataGo/pull/1222#issuecomment-5278419866";
        }
        else {
          msg += "Check that DirectML.dll >= 1.8.0 sits next to onnxruntime.dll and that "
                 "onnxDeviceToUse selects a valid device, or update the GPU driver.";
        }
        if(logger != NULL)
          logger->write(msg);
        cerr << msg << endl;
        throw;
      }
      if(logger != NULL)
        logger->write("ONNX backend: DirectML execution provider enabled, device_id=" + Global::intToString(dmlDeviceId));
#else
      throw StringError(
        "ONNX backend: DirectML is not available in this ONNX Runtime build: the ORT install "
        "tree does not ship dml_provider_factory.h. Compile against the "
        "Microsoft.ML.OnnxRuntime.DirectML package to use the DirectML execution provider.");
#endif
#else
      throw StringError("ONNX backend: DirectML is only available on Windows");
#endif
    }
    else if(provider == "cpu" || provider.empty()) {
      if(logger != NULL)
        logger->write("ONNX backend: using CPU execution provider");
    }
    else {
      throw StringError("ONNX backend: unknown onnxProvider '" + provider + "'");
    }

    session = std::make_unique<Ort::Session>(ctx->env, onnxBytes.data(), onnxBytes.size(), sessionOpts);

    Ort::AllocatorWithDefaultOptions allocator;
    size_t numInputs = session->GetInputCount();
    for(size_t i = 0; i < numInputs; i++) {
      Ort::AllocatedStringPtr name = session->GetInputNameAllocated(i, allocator);
      inputNames.push_back(name.get());
    }
    for(auto& n : inputNames)
      inputNamePtrs.push_back(n.c_str());

    size_t numOutputs = session->GetOutputCount();
    for(size_t i = 0; i < numOutputs; i++) {
      Ort::AllocatedStringPtr name = session->GetOutputNameAllocated(i, allocator);
      outputNames.push_back(name.get());
    }
    for(auto& n : outputNames)
      outputNamePtrs.push_back(n.c_str());

    if(logger != NULL) {
      // The graph input/output orders are identical for every server thread, so log them once.
      if(serverThreadIdx <= 0) {
        string inList = "ONNX backend: graph input order:";
        for(size_t i = 0; i < inputNames.size(); i++)
          inList += " [" + Global::uint64ToString(i) + "]" + inputNames[i];
        logger->write(inList);
        string outList = "ONNX backend: graph output order:";
        for(size_t i = 0; i < outputNames.size(); i++)
          outList += " [" + Global::uint64ToString(i) + "]" + outputNames[i];
        logger->write(outList);
      }
      logger->write("ONNX backend: session created, inputs=" + Global::uint64ToString(numInputs) +
                     " outputs=" + Global::uint64ToString(numOutputs));
      if(padBatch)
        logger->write(
          "ONNX backend: padding every inference to the max batch size, so this provider never "
          "sees a changing input shape (onnxPadBatch)");
    }
  }

  ComputeHandle() = delete;
  ComputeHandle(const ComputeHandle&) = delete;
  ComputeHandle& operator=(const ComputeHandle&) = delete;
};

//--------------------------------------------------------------
// Startup check
//
// Execution providers and the drivers under them sometimes compute wrong results without any error,
// on particular hardware only. For example, OpenVINO on one Intel integrated GPU computed transformer
// nets in the NHWC layout correctly on the first evaluation after loading, and wrongly from then on.
// So before a handle on any provider other than the CPU serves queries, createComputeHandle evaluates
// a few positions on it through getOutput, the same as search does, and compares the results to the
// same graph run on ONNX Runtime's CPU provider in FP32.
//
// The handle evaluates each position alone, then the first one again, then all of them in batches,
// so that results that depend on earlier evaluations or on the batch size show up as errors too.
// The positions come from short random games. They only need to be valid inputs, since both sides
// evaluate exactly the same rows. The limits are many times larger than FP16 rounding error, so they
// only catch results that are plainly wrong.
//--------------------------------------------------------------

// Limits on the averages over all evaluations of the check.
static constexpr double STARTUP_CHECK_MAX_AVG_WINRATE_ERROR = 0.05;
static constexpr double STARTUP_CHECK_MAX_AVG_POLICY_KL = 0.2;
static constexpr double STARTUP_CHECK_MAX_AVG_OWNERSHIP_ERROR = 0.1;

struct StartupCheckErrors {
  int numEvals = 0;
  int numNonFinite = 0;
  double sumWinrateError = 0.0;
  double sumPolicyKL = 0.0;
  double sumOwnershipError = 0.0;

  void add(const StartupCheckOutput& reference, const StartupCheckOutput& output) {
    numEvals++;
    if(!output.allFinite) {
      numNonFinite++;
      return;
    }
    sumWinrateError += 0.5 * std::fabs(output.winMinusLoss - reference.winMinusLoss);
    assert(output.policy.size() == reference.policy.size());
    for(size_t i = 0; i < reference.policy.size(); i++) {
      if(reference.policy[i] > 0.0)
        sumPolicyKL += reference.policy[i] * std::log(reference.policy[i] / std::max(output.policy[i], 1e-30));
    }
    assert(output.ownership.size() == reference.ownership.size());
    double ownershipError = 0.0;
    for(size_t i = 0; i < reference.ownership.size(); i++)
      ownershipError += std::fabs(output.ownership[i] - reference.ownership[i]);
    sumOwnershipError += ownershipError / reference.ownership.size();
  }

  // Averages are over the evaluations with finite results.
  double avg(double sum) const {
    return numEvals > numNonFinite ? sum / (numEvals - numNonFinite) : 0.0;
  }
  bool passed() const {
    return numNonFinite == 0 &&
      avg(sumWinrateError) <= STARTUP_CHECK_MAX_AVG_WINRATE_ERROR &&
      avg(sumPolicyKL) <= STARTUP_CHECK_MAX_AVG_POLICY_KL &&
      avg(sumOwnershipError) <= STARTUP_CHECK_MAX_AVG_OWNERSHIP_ERROR;
  }
  string toString() const {
    if(numNonFinite == numEvals)
      return Global::strprintf("all %d evaluations had NaN or infinite values", numEvals);
    string s = Global::strprintf(
      "over %d evaluations, average winrate difference %.4f (limit %.2f), average policy KL divergence %.4f "
      "(limit %.2f), average ownership difference %.4f (limit %.2f)",
      numEvals,
      avg(sumWinrateError), STARTUP_CHECK_MAX_AVG_WINRATE_ERROR,
      avg(sumPolicyKL), STARTUP_CHECK_MAX_AVG_POLICY_KL,
      avg(sumOwnershipError), STARTUP_CHECK_MAX_AVG_OWNERSHIP_ERROR);
    if(numNonFinite > 0)
      s += Global::strprintf(", and %d evaluations with NaN or infinite values", numNonFinite);
    return s;
  }
};

static vector<StartupCheckCase> makeStartupCheckCases(const ModelDesc& desc, int nnXLen, int nnYLen, bool requireExactNNLen) {
  const int inputsVersion = NNModelVersion::getInputsVersion(desc.modelVersion);
  const int area = nnXLen * nnYLen;
  Rand rand("onnxStartupCheck");
  // Board sizes and numbers of moves as fractions of the board area, so that every board size gets
  // a similar range from nearly empty to fairly full. If boards smaller than the net are allowed,
  // one smaller rectangular board also checks the masking of off-board positions.
  struct BoardSpec { int xSize; int ySize; double moveFraction; };
  vector<BoardSpec> specs = {{nnXLen, nnYLen, 0.03}, {nnXLen, nnYLen, 0.1}, {nnXLen, nnYLen, 0.2}, {nnXLen, nnYLen, 0.3}};
  if(!requireExactNNLen && nnXLen >= 9 && nnYLen >= 9)
    specs.push_back({nnXLen * 2 / 3, nnYLen * 3 / 5, 0.2});

  vector<StartupCheckCase> cases;
  for(const BoardSpec& spec : specs) {
    Board board(spec.xSize, spec.ySize);
    Player pla = P_BLACK;
    BoardHistory hist(board, pla, Rules::getTrompTaylorish(), 0, BoardHistoryModes());
    const int numMoves = (int)(spec.moveFraction * spec.xSize * spec.ySize);
    for(int i = 0; i < numMoves; i++) {
      for(int attempt = 0; attempt < 20; attempt++) {
        Loc loc = Location::getLoc((int)rand.nextUInt(spec.xSize), (int)rand.nextUInt(spec.ySize), spec.xSize);
        if(hist.isLegal(board, loc, pla)) {
          hist.makeBoardMoveAssumeLegal(board, loc, pla, NULL);
          pla = getOpp(pla);
          break;
        }
      }
    }

    StartupCheckCase c;
    c.input = std::make_unique<NNResultBuf>();
    NNResultBuf& buf = *c.input;
    buf.rowSpatialBuf.resize((size_t)NNModelVersion::getNumSpatialFeatures(desc.modelVersion) * area);
    buf.rowGlobalBuf.resize(NNModelVersion::getNumGlobalFeatures(desc.modelVersion));
    NNInputs::fillRow(
      inputsVersion, board, hist, pla, MiscNNInputParams(), nnXLen, nnYLen, false,
      buf.rowSpatialBuf.data(), buf.rowGlobalBuf.data());
    if(desc.numInputMetaChannels > 0) {
      SGFMetadata sgfMeta = SGFMetadata::makeDummyWarmupProfile();
      buf.rowMetaBuf.resize(desc.numInputMetaChannels);
      SGFMetadata::fillMetadataRow(&sgfMeta, buf.rowMetaBuf.data(), pla, spec.xSize * spec.ySize);
      buf.hasRowMeta = true;
    }
    buf.symmetry = 0;
    buf.policyOptimism = 0.0;

    for(int y = 0; y < spec.ySize; y++) {
      for(int x = 0; x < spec.xSize; x++) {
        Loc loc = Location::getLoc(x, y, spec.xSize);
        if(hist.isLegal(board, loc, pla))
          c.legalPolicyIdxs.push_back(NNPos::locToPos(loc, spec.xSize, nnXLen, nnYLen));
        c.boardPosIdxs.push_back(NNPos::xyToPos(x, y, nnXLen));
      }
    }
    c.legalPolicyIdxs.push_back(NNPos::getPassPos(nnXLen, nnYLen));
    cases.push_back(std::move(c));
  }
  return cases;
}

struct InputBuffersDeleter {
  void operator()(InputBuffers* buffers) const { NeuralNet::freeInputBuffers(buffers); }
};

// Evaluate the cases as one batch on the handle.
static vector<StartupCheckOutput> evalStartupCheckCases(
  ComputeHandle* handle,
  InputBuffers* inputBuffers,
  const LoadedModel& loadedModel,
  const vector<StartupCheckCase*>& cases
) {
  const int nnXLen = handle->ctx->nnXLen;
  const int nnYLen = handle->ctx->nnYLen;
  const int area = nnXLen * nnYLen;
  // NNEvaluator scales every raw output by this before decoding it, see the scale8 workaround.
  const double scale = loadedModel.modelDesc.postProcessParams.outputScaleMultiplier;

  vector<NNResultBuf*> inputBufs;
  vector<std::unique_ptr<NNOutput>> ownedOutputs;
  vector<NNOutput*> outputs;
  for(StartupCheckCase* c : cases) {
    inputBufs.push_back(c->input.get());
    ownedOutputs.push_back(std::make_unique<NNOutput>());
    NNOutput* output = ownedOutputs.back().get();
    output->nnXLen = nnXLen;
    output->nnYLen = nnYLen;
    output->whiteOwnerMap = new float[area];
    outputs.push_back(output);
  }
  NeuralNet::getOutput(handle, inputBuffers, (int)cases.size(), inputBufs.data(), outputs);

  vector<StartupCheckOutput> results(cases.size());
  for(size_t row = 0; row < cases.size(); row++) {
    const NNOutput& output = *outputs[row];
    StartupCheckOutput& result = results[row];
    // A raw output scaled as NNEvaluator does, noting any NaN or infinity.
    auto scaled = [&](double x) {
      if(!std::isfinite(x))
        result.allFinite = false;
      return x * scale;
    };
    // The score outputs are not compared, only checked for NaN and infinity.
    for(double x : {
          output.whiteScoreMean, output.whiteScoreMeanSq, output.whiteLead, output.varTimeLeft,
          output.shorttermWinlossError, output.shorttermScoreError})
      scaled(x);

    const double valueLogits[3] = {
      scaled(output.whiteWinProb), scaled(output.whiteLossProb), scaled(output.whiteNoResultProb)};
    const double maxValueLogit = std::max(valueLogits[0], std::max(valueLogits[1], valueLogits[2]));
    double valueProbs[3];
    for(int i = 0; i < 3; i++)
      valueProbs[i] = std::exp(valueLogits[i] - maxValueLogit);
    result.winMinusLoss = (valueProbs[0] - valueProbs[1]) / (valueProbs[0] + valueProbs[1] + valueProbs[2]);

    const vector<int>& legalPolicyIdxs = cases[row]->legalPolicyIdxs;
    result.policy.resize(legalPolicyIdxs.size());
    double maxPolicyLogit = -1e30;
    for(size_t i = 0; i < legalPolicyIdxs.size(); i++) {
      result.policy[i] = scaled(output.policyProbs[legalPolicyIdxs[i]]);
      maxPolicyLogit = std::max(maxPolicyLogit, result.policy[i]);
    }
    double policySum = 0.0;
    for(double& p : result.policy) {
      p = std::exp(p - maxPolicyLogit);
      policySum += p;
    }
    for(double& p : result.policy)
      p /= policySum;

    const vector<int>& boardPosIdxs = cases[row]->boardPosIdxs;
    result.ownership.resize(boardPosIdxs.size());
    for(size_t i = 0; i < boardPosIdxs.size(); i++)
      result.ownership[i] = std::tanh(scaled(output.whiteOwnerMap[boardPosIdxs[i]]));
  }
  return results;
}

// Compute ctx->startupCheckCases and their reference outputs on the CPU provider. Must be called
// with ctx->startupCheckMutex held. If this fails, it leaves the cases empty, which skips the check.
static void computeStartupCheckReference(
  ComputeContext* ctx,
  const LoadedModel& loadedModel,
  Logger* logger,
  bool requireExactNNLen,
  bool transformerNHWC
) {
  ctx->startupCheckCasesComputed = true;
  ClockTimer timer;
  try {
    vector<StartupCheckCase> cases = makeStartupCheckCases(loadedModel.modelDesc, ctx->nnXLen, ctx->nnYLen, requireExactNNLen);
    vector<StartupCheckCase*> casePtrs;
    for(StartupCheckCase& c : cases)
      casePtrs.push_back(&c);
    // No logger, since the handle's messages about its provider and graph would read as if they
    // described the handles that serve queries.
    ComputeHandle reference(ctx, loadedModel, NULL, -1, -1, requireExactNNLen, transformerNHWC, 0, true);
    std::unique_ptr<InputBuffers, InputBuffersDeleter> inputBuffers(
      NeuralNet::createInputBuffers(&loadedModel, (int)cases.size(), ctx->nnXLen, ctx->nnYLen));
    vector<StartupCheckOutput> outputs = evalStartupCheckCases(&reference, inputBuffers.get(), loadedModel, casePtrs);
    for(size_t i = 0; i < cases.size(); i++) {
      if(!outputs[i].allFinite)
        throw StringError("the neural net gave NaN or infinite values on the CPU");
      cases[i].reference = std::move(outputs[i]);
    }
    ctx->startupCheckCases = std::move(cases);
  }
  catch(const std::exception& e) {
    logAndShow(
      logger,
      string("ONNX backend: WARNING - skipping the startup check (onnxStartupCheck), since computing its "
             "reference results on the CPU failed: ") + e.what());
    return;
  }
  if(logger != NULL)
    logger->write(Global::strprintf(
      "ONNX backend: computed reference results on the CPU for the startup check in %.1f seconds",
      timer.getSeconds()));
}

static StartupCheckErrors runStartupCheck(
  ComputeHandle* handle,
  const LoadedModel& loadedModel,
  int maxBatchSize,
  vector<StartupCheckCase>& cases
) {
  // Use the same input buffer size as NNEvaluator, since a handle that pads batches pads them to it.
  std::unique_ptr<InputBuffers, InputBuffersDeleter> inputBuffers(
    NeuralNet::createInputBuffers(&loadedModel, maxBatchSize, handle->ctx->nnXLen, handle->ctx->nnYLen));
  StartupCheckErrors errors;
  auto evalAndCompare = [&](const vector<StartupCheckCase*>& batch) {
    vector<StartupCheckOutput> outputs = evalStartupCheckCases(handle, inputBuffers.get(), loadedModel, batch);
    for(size_t i = 0; i < batch.size(); i++)
      errors.add(batch[i]->reference, outputs[i]);
  };

  for(StartupCheckCase& c : cases)
    evalAndCompare({&c});
  evalAndCompare({&cases[0]});
  // Reverse the order, so that each case also runs in a different batch row than before.
  vector<StartupCheckCase*> batch;
  for(int i = (int)cases.size() - 1; i >= 0; i--) {
    batch.push_back(&cases[i]);
    if((int)batch.size() == maxBatchSize || i == 0) {
      evalAndCompare(batch);
      batch.clear();
    }
  }
  return errors;
}

//--------------------------------------------------------------

ComputeHandle* NeuralNet::createComputeHandle(
  ComputeContext* context,
  const LoadedModel* loadedModel,
  Logger* logger,
  int maxBatchSize,
  bool requireExactNNLen,
  bool inputsUseNHWC,
  int gpuIdxForThisThread,
  int serverThreadIdx
) {
  if(inputsUseNHWC)
    throw StringError("ONNX backend: inputsUseNHWC = true not supported, must use NCHW");

  // Bound the largest tensors of the graph at nnMaxBatchSize. The graph materializes the attention
  // scores (batch * heads * positions^2), and the CUDA provider's Softmax fails past 2^31 elements.
  // OpenVINO and CoreML likely limit single buffers to about 4 GB, and DirectML possibly to 2 GB, hence
  // the smaller bounds for them. A model loaded from an .onnx file has no layer
  // descriptions here, so this check passes trivially for it.
  {
    const ModelDesc& desc = loadedModel->modelDesc;
    const string threadProvider = getThreadProvider(context, serverThreadIdx);
    const int64_t maxElements =
      threadProvider == "directml" ? TensorLimits::MAX_ELEMENTS_2GB_BUFFERS :
      (threadProvider == "openvino" || threadProvider == "coreml") ? TensorLimits::MAX_ELEMENTS_4GB_BUFFERS :
      TensorLimits::MAX_ELEMENTS_INT32_INDEXED;
    const int64_t numPositions = (int64_t)context->nnXLen * context->nnYLen;
    const int maxChannels = desc.maxChannelsPerPosition();
    const int maxHeads = desc.maxAttentionHeads();
    ModelDesc::checkMaxBatchSizeFits(
      "ONNX (" + threadProvider + ")",
      "its widest activation tensor, with " + Global::intToString(maxChannels) + " values per board position,",
      maxBatchSize, numPositions * maxChannels, maxElements);
    ModelDesc::checkMaxBatchSizeFits(
      "ONNX (" + threadProvider + ")",
      "its attention scores, with " + Global::intToString(maxHeads) + " heads over every pair of board positions,",
      maxBatchSize, (int64_t)maxHeads * numPositions * numPositions, maxElements);
  }

  if(logger != NULL) {
    logger->write("ONNX backend thread " + Global::intToString(serverThreadIdx) +
                  ": Model version " + Global::intToString(loadedModel->modelDesc.modelVersion));
    logger->write("ONNX backend thread " + Global::intToString(serverThreadIdx) +
                  ": Model name: " + loadedModel->modelDesc.name +
                  " (" + loadedModel->modelDesc.getShortInfoString() + ")");
    const string threadProvider = getThreadProvider(context, serverThreadIdx);
    string deviceInfo =
      threadProvider == "openvino" ? getThreadDeviceType(context, serverThreadIdx) : Global::intToString(gpuIdxForThisThread);
    logger->write("ONNX backend thread " + Global::intToString(serverThreadIdx) +
                  ": provider=" + threadProvider + " deviceIdx=" + deviceInfo);
  }

  // Build the handle and run the startup check on it, see "Startup check" above.
  const string threadLabel = "ONNX backend thread " + Global::intToString(serverThreadIdx);
  const string threadProvider = getThreadProvider(context, serverThreadIdx);
  const bool runCheck = context->startupCheck && threadProvider != "cpu";
  bool transformerNHWC;
  {
    std::lock_guard<std::mutex> lock(context->startupCheckMutex);
    transformerNHWC = context->transformerNHWC && !context->nhwcFailedStartupCheck;
    if(runCheck && !context->startupCheckCasesComputed)
      computeStartupCheckReference(context, *loadedModel, logger, requireExactNNLen, transformerNHWC);
  }
  auto makeHandle = [&](bool nhwc) {
    return std::unique_ptr<ComputeHandle>(new ComputeHandle(
      context, *loadedModel, logger, gpuIdxForThisThread, serverThreadIdx, requireExactNNLen, nhwc, maxBatchSize, false));
  };
  std::unique_ptr<ComputeHandle> handle = makeHandle(transformerNHWC);
  if(!runCheck || context->startupCheckCases.empty())
    return handle.release();

  StartupCheckErrors errors = runStartupCheck(handle.get(), *loadedModel, maxBatchSize, context->startupCheckCases);
  if(errors.passed()) {
    if(logger != NULL)
      logger->write(threadLabel + ": startup check passed, compared to the CPU " + errors.toString());
    return handle.release();
  }

  // The layout of a graph from a .onnx file is fixed, and nets without transformer blocks ignore it.
  const bool nhwcCouldBeTheCause =
    transformerNHWC && loadedModel->modelDesc.hasAnyTransformerBlocks() && !loadedModel->isExternalOnnx;
  if(nhwcCouldBeTheCause && !context->transformerNHWCWasSet) {
    logAndShow(
      logger,
      threadLabel + ": WARNING - the neural net gives wrong results on this device with onnxTransformerNHWC = true, "
      "the default. Compared to the CPU, " + errors.toString() + ". Retrying with onnxTransformerNHWC = false.");
    {
      std::lock_guard<std::mutex> lock(context->startupCheckMutex);
      context->nhwcFailedStartupCheck = true;
    }
    handle.reset();
    handle = makeHandle(false);
    errors = runStartupCheck(handle.get(), *loadedModel, maxBatchSize, context->startupCheckCases);
    if(errors.passed()) {
      logAndShow(
        logger,
        threadLabel + ": the neural net gives correct results with onnxTransformerNHWC = false, so KataGo will use "
        "that. Set onnxTransformerNHWC = false in the config to skip the first attempt at startup.");
      return handle.release();
    }
  }

  string deviceDescription = "onnxProvider = " + threadProvider;
  if(threadProvider == "openvino")
    deviceDescription += " on device " + openvinoDeviceWithIndex(getThreadDeviceType(context, serverThreadIdx), gpuIdxForThisThread);
  else if(threadProvider != "cpu")
    deviceDescription += " on device " + Global::intToString(std::max(gpuIdxForThisThread, 0));
  string hints;
  if(nhwcCouldBeTheCause && context->transformerNHWCWasSet)
    hints += " For this net, onnxTransformerNHWC = false may also help.";
  // NaN or infinity in FP16 can mean the activations overflowed, which the scale8 workaround prevents. But on
  // at least one Intel GPU the graph with the workaround gave NaN and the one without it did not, so suggest
  // switching it either way. It has no effect on a graph from a .onnx file or on a net it cannot apply to.
  if(errors.numNonFinite > 0 && handle->usingFP16) {
    string scale8Hint;
    if(!loadedModel->isExternalOnnx && loadedModel->scale8Applied)
      scale8Hint = "onnxSkipScale8 = true or ";
    else if(!loadedModel->isExternalOnnx && loadedModel->modelDesc.canApplyScale8ToReduceActivations())
      scale8Hint = "onnxSkipScale8 = false or ";
    hints += " Some results were NaN or infinite, so setting " + scale8Hint + "onnxUseFP16 = false may also help.";
  }
  throw StringError(
    threadLabel + ": the neural net gives wrong results with " + deviceDescription + ". Compared to the CPU, " +
    errors.toString() + ". This is most likely a bug in the execution provider or the GPU driver. Updating the "
    "GPU driver, or using a different onnxProvider or KataGo backend, may help." + hints +
    " If you are sure that the results are fine, set onnxStartupCheck = false to skip this check.");
}

void NeuralNet::freeComputeHandle(ComputeHandle* computeHandle) {
  delete computeHandle;
}

bool NeuralNet::isUsingFP16(const ComputeHandle* handle) {
  return handle->usingFP16;
}

bool NeuralNet::isUsingInt8(const ComputeHandle* handle) {
  (void)handle;
  return false;
}

bool NeuralNet::setIsWarmup(const ComputeHandle* handle, bool isWarmup) {
  (void)handle;
  (void)isWarmup;
  return false;
}

NeuralNet::WarmupConfig NeuralNet::getWarmupConfig(const ComputeHandle* handle) {
  (void)handle;
  return WarmupConfig();
}

//--------------------------------------------------------------

struct InputBuffers {
  int maxBatchSize;

  size_t singleMaskElts;
  size_t singleInputElts;
  size_t singleInputGlobalElts;
  size_t singleInputMetaElts;

  size_t singlePolicyPassResultElts;
  size_t singlePolicyResultElts;
  size_t singleValueResultElts;
  size_t singleScoreValueResultElts;
  size_t singleOwnershipResultElts;

  vector<float> maskInput;
  vector<float> spatialInput;
  vector<float> globalInput;
  vector<float> metaInput;

  InputBuffers(const LoadedModel* loadedModel, int maxBatchSz, int nnXLen, int nnYLen) {
    const ModelDesc& m = loadedModel->modelDesc;

    if(nnXLen > NNPos::MAX_BOARD_LEN)
      throw StringError(
        Global::strprintf("nnXLen (%d) is greater than NNPos::MAX_BOARD_LEN (%d)", nnXLen, NNPos::MAX_BOARD_LEN));
    if(nnYLen > NNPos::MAX_BOARD_LEN)
      throw StringError(
        Global::strprintf("nnYLen (%d) is greater than NNPos::MAX_BOARD_LEN (%d)", nnYLen, NNPos::MAX_BOARD_LEN));

    maxBatchSize = maxBatchSz;
    singleMaskElts = (size_t)nnXLen * nnYLen;
    singleInputElts = (size_t)m.numInputChannels * nnXLen * nnYLen;
    singleInputGlobalElts = (size_t)m.numInputGlobalChannels;
    singleInputMetaElts = (size_t)m.numInputMetaChannels;
    singlePolicyPassResultElts = (size_t)m.numPolicyChannels;
    singlePolicyResultElts = (size_t)m.numPolicyChannels * nnXLen * nnYLen;
    singleValueResultElts = (size_t)m.numValueChannels;
    singleScoreValueResultElts = (size_t)m.numScoreValueChannels;
    singleOwnershipResultElts = (size_t)m.numOwnershipChannels * nnXLen * nnYLen;

    testAssert(NNModelVersion::getNumSpatialFeatures(m.modelVersion) == m.numInputChannels);
    testAssert(NNModelVersion::getNumGlobalFeatures(m.modelVersion) == m.numInputGlobalChannels);
    if(m.numInputMetaChannels > 0)
      testAssert(SGFMetadata::METADATA_INPUT_NUM_CHANNELS == m.numInputMetaChannels);

    maskInput.assign(singleMaskElts * maxBatchSize, 0.0f);
    spatialInput.assign(singleInputElts * maxBatchSize, 0.0f);
    globalInput.assign(singleInputGlobalElts * maxBatchSize, 0.0f);
    if(singleInputMetaElts > 0)
      metaInput.assign(singleInputMetaElts * maxBatchSize, 0.0f);
  }

  InputBuffers() = delete;
  InputBuffers(const InputBuffers&) = delete;
  InputBuffers& operator=(const InputBuffers&) = delete;
};

InputBuffers* NeuralNet::createInputBuffers(const LoadedModel* loadedModel, int maxBatchSize, int nnXLen, int nnYLen) {
  return new InputBuffers(loadedModel, maxBatchSize, nnXLen, nnYLen);
}

void NeuralNet::freeInputBuffers(InputBuffers* inputBuffers) {
  delete inputBuffers;
}

//--------------------------------------------------------------

void NeuralNet::globalInitialize() {
}

void NeuralNet::globalCleanup() {
}

//--------------------------------------------------------------

// Find the index of a name in the graph's name list, matching any of the target alternatives.
static int findNameIndex(const vector<string>& names, std::initializer_list<const char*> targets) {
  for(size_t i = 0; i < names.size(); i++) {
    for(const char* t : targets) {
      if(names[i] == t)
        return (int)i;
    }
  }
  return -1;
}

bool NeuralNet::isLastOutputRepeatable(const ComputeHandle* handle) {
  (void)handle;
  // Not known to hold for every execution provider.
  return false;
}

void NeuralNet::getOutput(
  ComputeHandle* gpuHandle,
  InputBuffers* inputBuffers,
  int numBatchEltsFilled,
  NNResultBuf** inputBufs,
  vector<NNOutput*>& outputs
) {
  assert(numBatchEltsFilled <= inputBuffers->maxBatchSize);
  assert(numBatchEltsFilled > 0);

  const int batchSize = numBatchEltsFilled;
  // Run at a constant number of rows and throw the extra ones away, see shouldPadBatch().
  // On DirectML at least, a session is only ever fast at the first shape it runs and any other
  // shape stays slow on every call, so running a different batch size well requires recreating
  // the backend with a different maxBatchSize, as the benchmark does.
  const int runBatchSize = gpuHandle->padBatch ? inputBuffers->maxBatchSize : batchSize;
  if(gpuHandle->padBatch)
    testAssert(inputBuffers->maxBatchSize == gpuHandle->fixedBatchSize);
  const int nnXLen = gpuHandle->ctx->nnXLen;
  const int nnYLen = gpuHandle->ctx->nnYLen;
  const int modelVersion = gpuHandle->modelVersion;

  const int numSpatialFeatures = NNModelVersion::getNumSpatialFeatures(modelVersion);
  const int numGlobalFeatures = NNModelVersion::getNumGlobalFeatures(modelVersion);
  const int numMetaFeatures = (int)inputBuffers->singleInputMetaElts;
  assert(numSpatialFeatures * nnXLen * nnYLen == inputBuffers->singleInputElts);
  assert(numGlobalFeatures == inputBuffers->singleInputGlobalElts);

  // Fill host input buffers, mirroring the TensorRT backend exactly:
  //  - global / meta are straight copies (no symmetry)
  //  - spatial is symmetry-transformed (NCHW, useNHWC=false)
  //  - mask = channel 0 of the symmetry-transformed spatial input
  for(int nIdx = 0; nIdx < batchSize; nIdx++) {
    float* rowMaskInput = inputBuffers->maskInput.data() + inputBuffers->singleMaskElts * nIdx;
    float* rowSpatialInput = inputBuffers->spatialInput.data() + inputBuffers->singleInputElts * nIdx;
    float* rowGlobalInput = inputBuffers->globalInput.data() + inputBuffers->singleInputGlobalElts * nIdx;

    const float* rowGlobal = inputBufs[nIdx]->rowGlobalBuf.data();
    const float* rowSpatial = inputBufs[nIdx]->rowSpatialBuf.data();
    std::copy(rowGlobal, rowGlobal + numGlobalFeatures, rowGlobalInput);
    SymmetryHelpers::copyInputsWithSymmetry(
      rowSpatial, rowSpatialInput, 1, nnYLen, nnXLen, numSpatialFeatures, false, inputBufs[nIdx]->symmetry);
    std::copy(rowSpatialInput, rowSpatialInput + inputBuffers->singleMaskElts, rowMaskInput);

    if(numMetaFeatures > 0) {
      float* rowMetaInput = inputBuffers->metaInput.data() + inputBuffers->singleInputMetaElts * nIdx;
      const float* rowMeta = inputBufs[nIdx]->rowMetaBuf.data();
      testAssert(inputBufs[nIdx]->hasRowMeta);
      std::copy(rowMeta, rowMeta + numMetaFeatures, rowMetaInput);
    }
    else {
      testAssert(!inputBufs[nIdx]->hasRowMeta);
    }
  }

  // Fill the padding rows with a copy of row 0 rather than leaving whatever the last call put
  // there (or zeros on the first call). Their outputs are discarded, so any valid position would
  // do, but an all-zero row is not one: its mask is empty, and the mask-weighted pooling and
  // attention in the graph divide by the mask sum. Rows are independent, so a NaN in a padding
  // row should stay there. This just avoids relying on that for every op in every model version.
  for(int nIdx = batchSize; nIdx < runBatchSize; nIdx++) {
    std::copy(
      inputBuffers->maskInput.data(), inputBuffers->maskInput.data() + inputBuffers->singleMaskElts,
      inputBuffers->maskInput.data() + inputBuffers->singleMaskElts * nIdx);
    std::copy(
      inputBuffers->spatialInput.data(), inputBuffers->spatialInput.data() + inputBuffers->singleInputElts,
      inputBuffers->spatialInput.data() + inputBuffers->singleInputElts * nIdx);
    std::copy(
      inputBuffers->globalInput.data(), inputBuffers->globalInput.data() + inputBuffers->singleInputGlobalElts,
      inputBuffers->globalInput.data() + inputBuffers->singleInputGlobalElts * nIdx);
    if(numMetaFeatures > 0)
      std::copy(
        inputBuffers->metaInput.data(), inputBuffers->metaInput.data() + inputBuffers->singleInputMetaElts,
        inputBuffers->metaInput.data() + inputBuffers->singleInputMetaElts * nIdx);
  }

  // Build Ort::Value views over the host buffers. These stay in CPU memory - the execution
  // provider copies to device internally and returns outputs in CPU memory.
  Ort::MemoryInfo memInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

  std::array<int64_t, 4> maskShape = {runBatchSize, 1, nnYLen, nnXLen};
  Ort::Value maskTensor = Ort::Value::CreateTensor<float>(
    memInfo, inputBuffers->maskInput.data(), inputBuffers->singleMaskElts * runBatchSize,
    maskShape.data(), maskShape.size());

  std::array<int64_t, 4> spatialShape = {runBatchSize, numSpatialFeatures, nnYLen, nnXLen};
  Ort::Value spatialTensor = Ort::Value::CreateTensor<float>(
    memInfo, inputBuffers->spatialInput.data(), inputBuffers->singleInputElts * runBatchSize,
    spatialShape.data(), spatialShape.size());

  std::array<int64_t, 4> globalShape = {runBatchSize, numGlobalFeatures, 1, 1};
  Ort::Value globalTensor = Ort::Value::CreateTensor<float>(
    memInfo, inputBuffers->globalInput.data(), inputBuffers->singleInputGlobalElts * runBatchSize,
    globalShape.data(), globalShape.size());

  Ort::Value metaTensor(nullptr);
  std::array<int64_t, 4> metaShape;
  if(numMetaFeatures > 0) {
    metaShape = {runBatchSize, numMetaFeatures, 1, 1};
    metaTensor = Ort::Value::CreateTensor<float>(
      memInfo, inputBuffers->metaInput.data(), inputBuffers->singleInputMetaElts * runBatchSize,
      metaShape.data(), metaShape.size());
  }

  // Bind tensors in the graph's declared input order (ORT matches by pointer array + name array).
  int maskIdx = findNameIndex(gpuHandle->inputNames, {"InputMask"});
  int spatialIdx = findNameIndex(gpuHandle->inputNames, {"InputSpatial"});
  int globalIdx = findNameIndex(gpuHandle->inputNames, {"InputGlobal"});
  if(maskIdx < 0 || spatialIdx < 0 || globalIdx < 0)
    throw StringError("ONNX backend: graph is missing expected inputs InputMask/InputSpatial/InputGlobal");
  int metaIdx = -1;
  if(numMetaFeatures > 0) {
    metaIdx = findNameIndex(gpuHandle->inputNames, {"InputMeta"});
    if(metaIdx < 0)
      throw StringError("ONNX backend: model has metadata channels but the graph has no InputMeta input");
  }

  vector<Ort::Value> inputTensors;
  inputTensors.reserve(gpuHandle->inputNames.size());
  for(size_t i = 0; i < gpuHandle->inputNames.size(); i++) {
    if((int)i == maskIdx)
      inputTensors.push_back(std::move(maskTensor));
    else if((int)i == spatialIdx)
      inputTensors.push_back(std::move(spatialTensor));
    else if((int)i == globalIdx)
      inputTensors.push_back(std::move(globalTensor));
    else if((int)i == metaIdx)
      inputTensors.push_back(std::move(metaTensor));
    else
      throw StringError("ONNX backend: unexpected graph input '" + gpuHandle->inputNames[i] +
                        "' -- only InputMask/InputSpatial/InputGlobal/InputMeta are supported");
  }

  auto outputTensors = gpuHandle->session->Run(
    Ort::RunOptions{nullptr},
    gpuHandle->inputNamePtrs.data(),
    inputTensors.data(),
    inputTensors.size(),
    gpuHandle->outputNamePtrs.data(),
    gpuHandle->outputNamePtrs.size());

  int policyPassIdx = findNameIndex(gpuHandle->outputNames, {"OutputPolicyPass"});
  int policyIdx = findNameIndex(gpuHandle->outputNames, {"OutputPolicy"});
  int valueIdx = findNameIndex(gpuHandle->outputNames, {"OutputValue"});
  int scoreValueIdx = findNameIndex(gpuHandle->outputNames, {"OutputScoreValue"});
  int ownershipIdx = findNameIndex(gpuHandle->outputNames, {"OutputOwnership"});
  if(policyPassIdx < 0 || policyIdx < 0 || valueIdx < 0 || scoreValueIdx < 0 || ownershipIdx < 0)
    throw StringError(
      "ONNX backend: graph is missing expected outputs "
      "(OutputPolicyPass/OutputPolicy/OutputValue/OutputScoreValue/OutputOwnership)");

  // The graph's declared output shapes are checked at load, but ONNX Runtime does not enforce them, so
  // a .onnx file whose computed outputs differ from what it declares would otherwise be read out of
  // bounds below.
  auto checkOutputSize = [&](int idx, size_t singleElts) {
    const size_t expected = singleElts * (size_t)runBatchSize;
    const size_t actual = outputTensors[idx].GetTensorTypeAndShapeInfo().GetElementCount();
    if(actual != expected)
      throw StringError(
        "ONNX backend: output " + gpuHandle->outputNames[idx] + " has " + Global::uint64ToString(actual) +
        " elements, expected " + Global::uint64ToString(expected) + " for batch size " +
        Global::intToString(runBatchSize));
  };
  checkOutputSize(policyPassIdx, inputBuffers->singlePolicyPassResultElts);
  checkOutputSize(policyIdx, inputBuffers->singlePolicyResultElts);
  checkOutputSize(valueIdx, inputBuffers->singleValueResultElts);
  checkOutputSize(scoreValueIdx, inputBuffers->singleScoreValueResultElts);
  checkOutputSize(ownershipIdx, inputBuffers->singleOwnershipResultElts);

  const float* policyPassData = outputTensors[policyPassIdx].GetTensorData<float>();
  const float* policyData = outputTensors[policyIdx].GetTensorData<float>();
  const float* valueData = outputTensors[valueIdx].GetTensorData<float>();
  const float* scoreValueData = outputTensors[scoreValueIdx].GetTensorData<float>();
  const float* ownershipData = outputTensors[ownershipIdx].GetTensorData<float>();

  assert(policyPassData != nullptr);
  assert(policyData != nullptr);
  assert(valueData != nullptr);
  assert(scoreValueData != nullptr);
  assert(ownershipData != nullptr);
  assert((int)outputs.size() == batchSize);

  const int numPolicyChannels = (int)inputBuffers->singlePolicyPassResultElts;
  assert(inputBuffers->singlePolicyResultElts == (size_t)numPolicyChannels * nnXLen * nnYLen);
  const int numValueChannels = (int)inputBuffers->singleValueResultElts;
  const int numScoreValueChannels = (int)inputBuffers->singleScoreValueResultElts;

  // Per-row decode, reproducing the TensorRT backend's post-processing exactly.
  // Outputs are raw logits, so the client applies softmax / tanh / etc.
  float policyProbsTmp[NNPos::MAX_NN_POLICY_SIZE];

  for(int row = 0; row < batchSize; row++) {
    NNOutput* output = outputs[row];
    assert(output->nnXLen == nnXLen);
    assert(output->nnYLen == nnYLen);
    float policyOptimism = (float)inputBufs[row]->policyOptimism;

    // Policy: OutputPolicyPass is [N, numPolicyChannels, 1, 1] and OutputPolicy is [N, numPolicyChannels, H, W].
    {
      const float* policyPassSrcBuf = policyPassData + row * numPolicyChannels;
      const float* policySrcBuf = policyData + row * numPolicyChannels * nnXLen * nnYLen;
      float* policyProbs = output->policyProbs;

      if(numPolicyChannels == 2 || (numPolicyChannels == 4 && modelVersion >= 16)) {
        // NCHW: channel 0 = base logits, channel 1 = optimism logits.
        for(int i = 0; i < nnXLen * nnYLen; i++) {
          float p = policySrcBuf[i];
          float pOpt = policySrcBuf[i + nnXLen * nnYLen];
          policyProbsTmp[i] = p + (pOpt - p) * policyOptimism;
        }
        SymmetryHelpers::copyOutputsWithSymmetry(
          policyProbsTmp, policyProbs, 1, nnYLen, nnXLen, inputBufs[row]->symmetry);
        policyProbs[nnXLen * nnYLen] =
          policyPassSrcBuf[0] + (policyPassSrcBuf[1] - policyPassSrcBuf[0]) * policyOptimism;
      }
      else {
        assert(numPolicyChannels == 1);
        SymmetryHelpers::copyOutputsWithSymmetry(
          policySrcBuf, policyProbs, 1, nnYLen, nnXLen, inputBufs[row]->symmetry);
        policyProbs[nnXLen * nnYLen] = policyPassSrcBuf[0];
      }
    }

    // Value: [N, 3, 1, 1] raw categorical logits (win/loss/noresult).
    {
      assert(numValueChannels == 3);
      output->whiteWinProb = valueData[row * numValueChannels];
      output->whiteLossProb = valueData[row * numValueChannels + 1];
      output->whiteNoResultProb = valueData[row * numValueChannels + 2];
    }

    // Ownership: [N, 1, H, W] raw, inverse-symmetried back to canonical orientation.
    if(output->whiteOwnerMap != NULL) {
      assert(inputBuffers->singleOwnershipResultElts == (size_t)nnXLen * nnYLen);
      const float* ownershipSrcBuf = ownershipData + row * nnXLen * nnYLen;
      SymmetryHelpers::copyOutputsWithSymmetry(
        ownershipSrcBuf, output->whiteOwnerMap, 1, nnYLen, nnXLen, inputBufs[row]->symmetry);
    }

    // ScoreValue: [N, numScoreValueChannels, 1, 1] raw, version-dependent channel interpretation.
    {
      if(modelVersion >= 9) {
        assert(numScoreValueChannels == 6);
        output->whiteScoreMean = scoreValueData[row * numScoreValueChannels];
        output->whiteScoreMeanSq = scoreValueData[row * numScoreValueChannels + 1];
        output->whiteLead = scoreValueData[row * numScoreValueChannels + 2];
        output->varTimeLeft = scoreValueData[row * numScoreValueChannels + 3];
        output->shorttermWinlossError = scoreValueData[row * numScoreValueChannels + 4];
        output->shorttermScoreError = scoreValueData[row * numScoreValueChannels + 5];
      }
      else if(modelVersion >= 8) {
        assert(numScoreValueChannels == 4);
        output->whiteScoreMean = scoreValueData[row * numScoreValueChannels];
        output->whiteScoreMeanSq = scoreValueData[row * numScoreValueChannels + 1];
        output->whiteLead = scoreValueData[row * numScoreValueChannels + 2];
        output->varTimeLeft = scoreValueData[row * numScoreValueChannels + 3];
        output->shorttermWinlossError = 0;
        output->shorttermScoreError = 0;
      }
      else if(modelVersion >= 4) {
        assert(numScoreValueChannels == 2);
        output->whiteScoreMean = scoreValueData[row * numScoreValueChannels];
        output->whiteScoreMeanSq = scoreValueData[row * numScoreValueChannels + 1];
        output->whiteLead = output->whiteScoreMean;
        output->varTimeLeft = 0;
        output->shorttermWinlossError = 0;
        output->shorttermScoreError = 0;
      }
      else if(modelVersion >= 3) {
        assert(numScoreValueChannels == 1);
        output->whiteScoreMean = scoreValueData[row * numScoreValueChannels];
        output->whiteScoreMeanSq = output->whiteScoreMean * output->whiteScoreMean;
        output->whiteLead = output->whiteScoreMean;
        output->varTimeLeft = 0;
        output->shorttermWinlossError = 0;
        output->shorttermScoreError = 0;
      }
      else {
        ASSERT_UNREACHABLE;
      }
    }
  }
}

// Device class to report for an OpenVINO device name. Any name other than the three device
// classes that differ in numerics reports as "other": an OpenVINO device_type string can also
// name a virtual device ("AUTO", "BATCH:GPU"), carry a per-device suffix ("GPU(2)"), or simply be
// a typo, none of which are worth distinguishing.
static string reportedDeviceName(const string& name) {
  if(name == "CPU")
    return "cpu";
  if(name == "GPU")
    return "gpu";
  if(name == "NPU")
    return "npu";
  return "other";
}

std::string NeuralNet::getRuntimeBackendDetail(ConfigParser& cfg) {
  // Report which execution provider will run under this backend, and for OpenVINO also which
  // device classes it will run on, matching the parsing in createComputeContext and ComputeHandle.
  // Providers are effectively different backends with different numerics and maturity, as are CPU
  // versus GPU versus NPU under OpenVINO, so e.g. the distributed training server wants to be able
  // to tell them apart. Produces e.g. "openvino-gpu-npu", at most 26 characters.
  //
  // Every piece of the result is a fixed string rather than any of the config text it was derived
  // from, so that whoever aggregates these sees a small closed set of values and never something a
  // user typed.
  // A missing or unknown provider is a config error, but one that createComputeContext raises
  // later than this runs, so report nothing here.
  if(!cfg.contains("onnxProvider"))
    return string();
  string provider = Global::toLower(cfg.getString("onnxProvider"));

  string detail;
  for(const char* knownProvider : kKnownProviders) {
    if(provider == knownProvider) {
      detail = knownProvider;
      break;
    }
  }
  if(detail.empty())
    return detail;

  // OpenVINO is the only provider that can target device classes differing in numerics without a
  // change of provider name. The rest are single-class by construction: the CPU, or a GPU-like
  // accelerator picked by device index.
  if(detail == "openvino") {
    string defaultDeviceType =
      cfg.contains("onnxOpenVINODeviceType") ? cfg.getString("onnxOpenVINODeviceType") : "GPU";
    int numThreads =
      cfg.contains("numNNServerThreadsPerModel") ? cfg.getInt("numNNServerThreadsPerModel", 1, 1024) : 1;

    // Sorted and deduplicated, so that the result depends only on which device classes are in use
    // and not on how threads were assigned to them.
    std::set<string> deviceNames;
    for(int t = 0; t < numThreads; t++) {
      string key = "onnxOpenVINODeviceTypeThread" + Global::intToString(t);
      string threadDeviceType = cfg.contains(key) ? cfg.getString(key) : defaultDeviceType;
      // A composite device string contributes every device it lists, since any of them may end up
      // running the graph.
      for(const string& name : parseDeviceNames(threadDeviceType))
        deviceNames.insert(reportedDeviceName(name));
    }

    for(const string& name : deviceNames)
      detail += "-" + name;
  }
  return detail;
}

int NeuralNet::getNumEffectiveDevices(ConfigParser& cfg, const std::vector<int>& gpuIdxByServerThread) {
  // Tolerate a missing onnxProvider rather than requiring it like getBatchPolicy and
  // createComputeContext do: the NNEvaluator constructor calls this even for neural-net-less
  // test evaluators that never select a provider at all.
  string provider = Global::toLower(cfg.contains("onnxProvider") ? cfg.getString("onnxProvider") : "cpu");
  if(provider != "openvino") {
    // -1 (no device configured) selects device 0 in the ComputeHandle constructor.
    std::set<int> distinctDevices;
    for(int gpuIdx : gpuIdxByServerThread)
      distinctDevices.insert(gpuIdx == -1 ? 0 : gpuIdx);
    return std::max(1, (int)distinctDevices.size());
  }
  // OpenVINO selects devices by device-type string, with the thread's gpu index only refining it
  // to a "GPU.1"-style suffix, mirroring createComputeHandle.
  string defaultDeviceType =
    cfg.contains("onnxOpenVINODeviceType") ? cfg.getString("onnxOpenVINODeviceType") : "GPU";
  std::set<string> distinctDevices;
  for(int t = 0; t < (int)gpuIdxByServerThread.size(); t++) {
    string key = "onnxOpenVINODeviceTypeThread" + Global::intToString(t);
    const string deviceType = Global::toUpper(cfg.contains(key) ? cfg.getString(key) : defaultDeviceType);
    distinctDevices.insert(openvinoDeviceWithIndex(deviceType, gpuIdxByServerThread[t]));
  }
  return std::max(1, (int)distinctDevices.size());
}

NeuralNet::BatchPolicy NeuralNet::getBatchPolicy(ConfigParser& cfg) {
  // Unlike every other backend this is not a property of the compiled backend: whether the graph
  // gets recompiled per input shape depends on the execution provider, and for OpenVINO on the
  // device, so it has to be decided from the same config keys createComputeContext reads. A single
  // nnMaxBatchSize covers every server thread, so a thread that pads makes the whole evaluator
  // FixedShape: padding a batch that did not need it costs some wasted rows, while failing to pad
  // one that did costs a recompile per evaluation.
  string provider = getRequiredProviderLowercase(cfg);
  enabled_t padBatchMode = cfg.contains("onnxPadBatch") ? cfg.getEnabled("onnxPadBatch") : enabled_t::Auto;

  string defaultDeviceType =
    cfg.contains("onnxOpenVINODeviceType") ? cfg.getString("onnxOpenVINODeviceType") : "GPU";
  int numThreads =
    cfg.contains("numNNServerThreadsPerModel") ? cfg.getInt("numNNServerThreadsPerModel", 1, 1024) : 1;

  for(int t = 0; t < numThreads; t++) {
    string key = "onnxOpenVINODeviceTypeThread" + Global::intToString(t);
    string threadDeviceType = cfg.contains(key) ? cfg.getString(key) : defaultDeviceType;
    if(padsBatchForDevice(provider, padBatchMode, threadDeviceType))
      return NeuralNet::BatchPolicy::FixedShape;
  }
  return NeuralNet::BatchPolicy::Dynamic;
}

void NeuralNet::printDevices() {
  cout << "ONNX backend: device enumeration is execution-provider-specific." << endl;
  cout << "Providers other than cpu need an ONNX Runtime package or build that includes them," << endl;
  cout << "and not all of them are tested. For the status of each provider and what it needs, see:" << endl;
  cout << "https://github.com/lightvector/KataGo/blob/master/Compiling.md#execution-providers" << endl;
  cout << "Set onnxProvider (e.g. 'openvino') plus provider-specific options in the config." << endl;
  cout << endl;
  cout << "OpenVINO provider options:" << endl;
  cout << "  onnxOpenVINODeviceType = GPU            (default; GPU, NPU, GPU.0, GPU.1, etc.)" << endl;
  cout << "  Also supports OpenVINO multi-device strings:" << endl;
  cout << "    AUTO:GPU,CPU  MULTI:GPU,NPU  HETERO:GPU,CPU" << endl;
  cout << endl;
  cout << "  Multi-device per-thread assignment:" << endl;
  cout << "    onnxOpenVINODeviceTypeThread0 = NPU" << endl;
  cout << "    onnxOpenVINODeviceTypeThread1 = GPU" << endl;
  cout << endl;
  cout << "  Precision (all providers):" << endl;
  cout << "    onnxUseFP16 = auto                    (FP16 with openvino, FP32 otherwise; false forces FP32)" << endl;
  cout << endl;
  cout << "  Optional tuning:" << endl;
  cout << "    onnxOpenVINOCacheDir = katago_ov_cache" << endl;
  cout << "    onnxOpenVINONumStreams = 2" << endl;
}

//--------------------------------------------------------------
// The layer-level test entry points are not implemented for this backend. Returning
// false tells the test harness this configuration is unsupported rather than failing.
// The TensorRT backend does the same.

bool NeuralNet::testEvaluateConv(
  const ConvLayerDesc*, int, int, int, bool, bool,
  const std::vector<float>&, std::vector<float>&
) {
  return false;
}

bool NeuralNet::testEvaluateBatchNorm(
  const BatchNormLayerDesc*, int, int, int, bool, bool,
  const std::vector<float>&, const std::vector<float>&, std::vector<float>&
) {
  return false;
}

bool NeuralNet::testEvaluateResidualBlock(
  const ResidualBlockDesc*, int, int, int, bool, bool,
  const std::vector<float>&, const std::vector<float>&, std::vector<float>&
) {
  return false;
}

bool NeuralNet::testEvaluateGlobalPoolingResidualBlock(
  const GlobalPoolingResidualBlockDesc*, int, int, int, bool, bool,
  const std::vector<float>&, const std::vector<float>&, std::vector<float>&
) {
  return false;
}

#endif  // USE_ONNX_BACKEND
