#ifdef USE_METAL_BACKEND

#include "../neuralnet/modelversion.h"
#include "../neuralnet/nneval.h"
#include "../neuralnet/nninputs.h"
#include "../neuralnet/nninterface.h"
#include "../neuralnet/metalbackend.h"
#include "../core/test.h"

#include <katagocoreml/KataGoConverter.hpp>
#include <ghc/filesystem.hpp>
#include <mutex>
#include <chrono>
#include <cassert>
#include <unistd.h>  // For getpid()

using namespace std;

//------------------------------------------------------------------------------
// CoreML Model Conversion - Native C++ using katagocoreml library
//------------------------------------------------------------------------------

namespace gfs = ghc::filesystem;

namespace CoreMLConversion {

// Get temp directory for model conversion
static string getTempDirectory() {
  gfs::path tempDir = gfs::temp_directory_path() / "katago_coreml";
  std::error_code ec;
  gfs::create_directories(tempDir, ec);
  if(ec) {
    throw runtime_error("Failed to create temp directory: " + ec.message());
  }
  return tempDir.string();
}

// Generate unique temporary path for model conversion
static string generateTempPath(int serverThreadIdx) {
  auto now = chrono::steady_clock::now().time_since_epoch().count();
  return getTempDirectory() + "/model_" + to_string(getpid()) + "_" +
         to_string(serverThreadIdx) + "_" + to_string(now) + ".mlpackage";
}

// CoreML model metadata constants
static const string COREML_MODEL_AUTHOR = "KataGo";
static const string COREML_MODEL_LICENSE = "See original model file for license terms";

// Convert KataGo model to CoreML in temp directory, returns path to .mlpackage
// The caller (Swift side) is responsible for deleting the temp file after loading
static string convertModelToTemp(
  const string& modelPath,
  int boardX,
  int boardY,
  bool useFP16,
  bool optimizeMask,
  int serverThreadIdx
) {
  string tempPath = generateTempPath(serverThreadIdx);
  cerr << "Metal backend " << serverThreadIdx << ": Converting model to " << tempPath << endl;

  katagocoreml::ConversionOptions opts;
  opts.board_x_size = boardX;
  opts.board_y_size = boardY;
  opts.compute_precision = useFP16 ? "FLOAT16" : "FLOAT32";
  opts.optimize_identity_mask = optimizeMask;
  // CoreMLComputeHandle::apply dispatches every batch row as an independent batch-1
  // MLModel.prediction call (shape [1, ...]). Building with a fixed batch size of 1 avoids
  // emitting a dynamic [1, maxBatchSize] RangeDims spec, which otherwise causes Core ML's e5rt
  // compiler to compile and write an unused multi-batch CPU BNNS fallback plan (45-95 MB per
  // compile in com.apple.e5rt.e5bundlecache) alongside the batch-1 ANE program.
  opts.min_batch_size = 1;
  opts.max_batch_size = 1;
  opts.author = COREML_MODEL_AUTHOR;
  opts.license = COREML_MODEL_LICENSE;

  try {
    katagocoreml::KataGoConverter::convert(modelPath, tempPath, opts);
  } catch(const exception& e) {
    // Clean up partial conversion on failure
    std::error_code ec;
    gfs::remove_all(tempPath, ec);
    if(ec) {
      cerr << "Metal backend " << serverThreadIdx << ": Warning: Failed to clean up partial conversion at " << tempPath << ": " << ec.message() << endl;
    }
    throw runtime_error(string("Metal backend ") + to_string(serverThreadIdx) + ": Core ML model conversion failed: " + e.what());
  }

  cerr << "Metal backend " << serverThreadIdx << ": Conversion completed" << endl;
  return tempPath;
}

}  // namespace CoreMLConversion

//------------------------------------------------------------------------------
// Model Descriptor Conversion - C++ to Swift types for MPSGraph
//------------------------------------------------------------------------------

namespace MetalProcess {

/// Converts a ConvLayerDesc instance from C++ to Swift
SWConvLayerDesc convLayerDescToSwift(const ConvLayerDesc* desc) {
  // The MPSGraph convolution layer ignores dilation, so refuse it rather than compute a different conv.
  if(desc->dilationY != 1 || desc->dilationX != 1)
    throw StringError(desc->name + ": convolution dilation other than 1 is not supported by the Metal GPU (MPSGraph) path");
  return createSWConvLayerDesc(
    desc->convYSize,
    desc->convXSize,
    desc->inChannels,
    desc->outChannels,
    desc->dilationY,
    desc->dilationX,
    (float*)desc->weights.data());
}

/// Converts a BatchNormLayerDesc instance from C++ to Swift
SWBatchNormLayerDesc batchNormLayerDescToSwift(const BatchNormLayerDesc* desc) {
  int numChannels = desc->numChannels;
  testAssert(desc->mergedScale.size() == numChannels);
  testAssert(desc->mergedBias.size() == numChannels);
  // A default-constructed desc (e.g. the unused trunkTipBN of an RMSNorm-tip trunk) has empty
  // vectors, whose .data() may be null; null in a non-optional Swift pointer parameter is
  // undefined, so substitute a valid dummy pointer that is never dereferenced (numChannels == 0).
  static float dummy = 0.0f;
  float* mergedScale = desc->mergedScale.empty() ? &dummy : (float*)desc->mergedScale.data();
  float* mergedBias = desc->mergedBias.empty() ? &dummy : (float*)desc->mergedBias.data();
  return createSWBatchNormLayerDesc(
    numChannels,
    mergedScale,
    mergedBias);
}

/// Convert an activation layer description from C++ to Swift
ActivationKind activationLayerDescToSwift(const ActivationLayerDesc* desc) {
  switch(desc->activation) {
    case ACTIVATION_RELU:
      return ActivationKind::relu();
    case ACTIVATION_MISH:
      return ActivationKind::mish();
    case ACTIVATION_MISH_SCALE8:
      // Only created by applyScale8ToReduceActivations(), which the Metal backend never calls.
      // Throw rather than silently treating it as identity if that ever changes.
      throw StringError(desc->name + ": ACTIVATION_MISH_SCALE8 is not supported by the Metal backend");
    case ACTIVATION_SILU:
      return ActivationKind::silu();
    case ACTIVATION_IDENTITY:
      return ActivationKind::identity();
    default:
      throw StringError("Unhandled activation kind: " + std::to_string(desc->activation));
  }
}

/// Convert a matrix multiplication layer description from C++ to Swift
SWMatMulLayerDesc matMulLayerDescToSwift(const MatMulLayerDesc* desc) {
  return createSWMatMulLayerDesc(
    desc->inChannels,
    desc->outChannels,
    (float*)desc->weights.data());
}

/// Convert a matrix bias layer description from C++ to Swift
SWMatBiasLayerDesc matBiasLayerDescToSwift(const MatBiasLayerDesc* desc) {
  return createSWMatBiasLayerDesc(desc->numChannels, (float*)desc->weights.data());
}

/// Convert a residual block description from C++ to Swift
SWResidualBlockDesc residualBlockDescToSwift(const ResidualBlockDesc* desc) {
  SWBatchNormLayerDesc preBN = batchNormLayerDescToSwift(&desc->preBN);
  ActivationKind preActivationKind = activationLayerDescToSwift(&desc->preActivation);
  SWConvLayerDesc regularConv = convLayerDescToSwift(&desc->regularConv);
  SWBatchNormLayerDesc midBN = batchNormLayerDescToSwift(&desc->midBN);
  ActivationKind midActivationKind = activationLayerDescToSwift(&desc->midActivation);
  SWConvLayerDesc finalConv = convLayerDescToSwift(&desc->finalConv);

  return createSWResidualBlockDesc(
    preBN,
    preActivationKind,
    regularConv,
    midBN,
    midActivationKind,
    finalConv);
}

/// Convert a global pooling residual block description from C++ to Swift
SWGlobalPoolingResidualBlockDesc globalPoolingResidualBlockDescToSwift(const GlobalPoolingResidualBlockDesc* desc) {
  SWBatchNormLayerDesc preBN = batchNormLayerDescToSwift(&desc->preBN);
  ActivationKind preActivationKind = activationLayerDescToSwift(&desc->preActivation);
  SWConvLayerDesc regularConv = convLayerDescToSwift(&desc->regularConv);
  SWConvLayerDesc gpoolConv = convLayerDescToSwift(&desc->gpoolConv);
  SWBatchNormLayerDesc gpoolBN = batchNormLayerDescToSwift(&desc->gpoolBN);
  ActivationKind gpoolActivationKind = activationLayerDescToSwift(&desc->gpoolActivation);
  SWMatMulLayerDesc gpoolToBiasMul = matMulLayerDescToSwift(&desc->gpoolToBiasMul);
  SWBatchNormLayerDesc midBN = batchNormLayerDescToSwift(&desc->midBN);
  ActivationKind midActivationKind = activationLayerDescToSwift(&desc->midActivation);
  SWConvLayerDesc finalConv = convLayerDescToSwift(&desc->finalConv);

  return createSWGlobalPoolingResidualBlockDesc(
    preBN,
    preActivationKind,
    regularConv,
    gpoolConv,
    gpoolBN,
    gpoolActivationKind,
    gpoolToBiasMul,
    midBN,
    midActivationKind,
    finalConv);
}

// Forward declaration for mutual recursion
swift::Array<BlockDescriptor> residualBlocksToSwift(const vector<pair<int, unique_ptr_void>>& blocks);

/// Convert a nested bottleneck residual block description from C++ to Swift
SWNestedBottleneckResidualBlockDesc nestedBottleneckResidualBlockDescToSwift(const NestedBottleneckResidualBlockDesc* desc) {
  SWBatchNormLayerDesc preBN = batchNormLayerDescToSwift(&desc->preBN);
  ActivationKind preActivationKind = activationLayerDescToSwift(&desc->preActivation);
  SWConvLayerDesc preConv = convLayerDescToSwift(&desc->preConv);
  auto swBlocks = residualBlocksToSwift(desc->blocks);
  SWBatchNormLayerDesc postBN = batchNormLayerDescToSwift(&desc->postBN);
  ActivationKind postActivationKind = activationLayerDescToSwift(&desc->postActivation);
  SWConvLayerDesc postConv = convLayerDescToSwift(&desc->postConv);

  return createSWNestedBottleneckResidualBlockDesc(
    preBN,
    preActivationKind,
    preConv,
    swBlocks,
    postBN,
    postActivationKind,
    postConv);
}

/// Convert a transformer RMSNorm description from C++ to Swift
SWTransformerRMSNormDesc transformerRMSNormDescToSwift(const TransformerRMSNormDesc* desc) {
  return createSWTransformerRMSNormDesc(
    desc->numChannels,
    desc->epsilon,
    (float*)desc->weight.data());
}

/// Convert a transformer attention block description from C++ to Swift
SWTransformerAttentionBlockDesc transformerAttentionBlockDescToSwift(const TransformerAttentionDesc* desc) {
  SWTransformerRMSNormDesc preLN = transformerRMSNormDescToSwift(&desc->preLN);
  SWMatMulLayerDesc qProj = matMulLayerDescToSwift(&desc->qProj);
  SWMatMulLayerDesc kProj = matMulLayerDescToSwift(&desc->kProj);
  SWMatMulLayerDesc vProj = matMulLayerDescToSwift(&desc->vProj);
  SWMatMulLayerDesc outProj = matMulLayerDescToSwift(&desc->outProj);
  float* ropeFreqs = desc->ropeFreqs.empty() ? nullptr : (float*)desc->ropeFreqs.data();

  return createSWTransformerAttentionBlockDesc(
    desc->numHeads,
    desc->numKVHeads,
    desc->qHeadDim,
    desc->vHeadDim,
    desc->useRope,
    desc->learnableRope,
    preLN,
    qProj,
    kProj,
    vProj,
    outProj,
    desc->ropeNumKVHeads,
    desc->ropeNumPairs,
    ropeFreqs,
    desc->ropeTheta);
}

/// Convert a transformer FFN block description from C++ to Swift
SWTransformerFFNBlockDesc transformerFFNBlockDescToSwift(const TransformerFFNDesc* desc) {
  // The Metal forward pass (metallayers.swift TransformerFFNBlock) only implements the SwiGLU path
  // (SiLU(linear1) * gate); a non-SwiGLU model has no gate weights, so guard here as Eigen and CoreML
  // do (eigenbackend.cpp / katagocoreml MILBuilder) instead of crashing on the empty gate descriptor.
  if(!desc->useSwiGLU)
    throw StringError(desc->name + ": non-SwiGLU transformer FFN not supported in Metal backend");
  SWTransformerRMSNormDesc preLN = transformerRMSNormDescToSwift(&desc->preLN);
  SWMatMulLayerDesc linear1 = matMulLayerDescToSwift(&desc->linear1);
  SWMatMulLayerDesc linearGate = matMulLayerDescToSwift(&desc->linearGate);
  SWMatMulLayerDesc linear2 = matMulLayerDescToSwift(&desc->linear2);

  return createSWTransformerFFNBlockDesc(
    desc->numChannels,
    desc->ffnChannels,
    desc->useSwiGLU,
    preLN,
    linear1,
    linearGate,
    linear2);
}

/// Convert residual blocks from C++ to Swift
swift::Array<BlockDescriptor> residualBlocksToSwift(const vector<pair<int, unique_ptr_void>>& blocks) {
  auto builder = createBlockDescriptorBuilder();

  for(size_t i = 0; i < blocks.size(); i++) {
    void* blockDesc = blocks[i].second.get();

    if(blocks[i].first == GLOBAL_POOLING_BLOCK_KIND) {
      BlockDescriptor descriptor = globalPoolingResidualBlockDescToSwift((GlobalPoolingResidualBlockDesc*)blockDesc);
      builder.enque(descriptor);
    } else if(blocks[i].first == NESTED_BOTTLENECK_BLOCK_KIND) {
      BlockDescriptor descriptor = nestedBottleneckResidualBlockDescToSwift((NestedBottleneckResidualBlockDesc*)blockDesc);
      builder.enque(descriptor);
    } else if(blocks[i].first == TRANSFORMER_ATTENTION_BLOCK_KIND) {
      BlockDescriptor descriptor = transformerAttentionBlockDescToSwift((TransformerAttentionDesc*)blockDesc);
      builder.enque(descriptor);
    } else if(blocks[i].first == TRANSFORMER_FFN_BLOCK_KIND) {
      BlockDescriptor descriptor = transformerFFNBlockDescToSwift((TransformerFFNDesc*)blockDesc);
      builder.enque(descriptor);
    } else if(blocks[i].first == ORDINARY_BLOCK_KIND) {
      BlockDescriptor descriptor = residualBlockDescToSwift((ResidualBlockDesc*)blockDesc);
      builder.enque(descriptor);
    } else {
      throw StringError("Metal backend: unsupported block kind " + std::to_string(blocks[i].first));
    }
  }

  return builder.getBlockDescriptors();
}

/// Convert a SGF metadata encoder description from C++ to Swift
swift::Optional<SWSGFMetadataEncoderDesc> sGFMetadataEncoderDescToSwift(const SGFMetadataEncoderDesc* desc) {
  SWMatMulLayerDesc mul1 = matMulLayerDescToSwift(&desc->mul1);
  SWMatBiasLayerDesc bias1 = matBiasLayerDescToSwift(&desc->bias1);
  ActivationKind act1 = activationLayerDescToSwift(&desc->act1);
  SWMatMulLayerDesc mul2 = matMulLayerDescToSwift(&desc->mul2);
  SWMatBiasLayerDesc bias2 = matBiasLayerDescToSwift(&desc->bias2);
  ActivationKind act2 = activationLayerDescToSwift(&desc->act2);
  SWMatMulLayerDesc mul3 = matMulLayerDescToSwift(&desc->mul3);

  return createSWSGFMetadataEncoderDesc(
    desc->metaEncoderVersion,
    desc->numInputMetaChannels,
    mul1,
    bias1,
    act1,
    mul2,
    bias2,
    act2,
    mul3);
}

/// Convert a trunk description from C++ to Swift
SWRMSNormLayerDesc rmsNormLayerDescToSwift(const RMSNormLayerDesc* desc) {
  float* gamma = desc->gamma.empty() ? nullptr : (float*)desc->gamma.data();
  float* beta = desc->beta.empty() ? nullptr : (float*)desc->beta.data();
  return createSWRMSNormLayerDesc(
    desc->numChannels,
    desc->epsilon,
    desc->spatial,
    gamma,
    beta);
}

SWTrunkDesc trunkDescToSwift(const TrunkDesc* trunk) {
  SWConvLayerDesc initialConv = convLayerDescToSwift(&trunk->initialConv);
  SWMatMulLayerDesc initialMatMul = matMulLayerDescToSwift(&trunk->initialMatMul);
  auto sgfMetadataEncoder = sGFMetadataEncoderDescToSwift(&trunk->sgfMetadataEncoder);
  auto swBlocks = residualBlocksToSwift(trunk->blocks);
  SWBatchNormLayerDesc trunkTipBN = batchNormLayerDescToSwift(&trunk->trunkTipBN);
  SWRMSNormLayerDesc trunkTipRMSNorm = rmsNormLayerDescToSwift(&trunk->trunkTipRMSNorm);
  ActivationKind trunkTipActivation = activationLayerDescToSwift(&trunk->trunkTipActivation);

  return createSWTrunkDesc(
    trunk->modelVersion,
    trunk->trunkNumChannels,
    trunk->midNumChannels,
    trunk->regularNumChannels,
    trunk->gpoolNumChannels,
    initialConv,
    initialMatMul,
    sgfMetadataEncoder,
    swBlocks,
    trunk->trunkNormKind,
    trunkTipBN,
    trunkTipRMSNorm,
    trunkTipActivation);
}

/// Convert a policy head description from C++ to Swift
SWPolicyHeadDesc policyHeadDescToSwift(const PolicyHeadDesc* policyHead) {
  SWConvLayerDesc p1Conv = convLayerDescToSwift(&policyHead->p1Conv);
  SWConvLayerDesc g1Conv = convLayerDescToSwift(&policyHead->g1Conv);
  SWBatchNormLayerDesc g1BN = batchNormLayerDescToSwift(&policyHead->g1BN);
  ActivationKind g1Activation = activationLayerDescToSwift(&policyHead->g1Activation);
  SWMatMulLayerDesc gpoolToBiasMul = matMulLayerDescToSwift(&policyHead->gpoolToBiasMul);
  SWBatchNormLayerDesc p1BN = batchNormLayerDescToSwift(&policyHead->p1BN);
  ActivationKind p1Activation = activationLayerDescToSwift(&policyHead->p1Activation);
  SWConvLayerDesc p2Conv = convLayerDescToSwift(&policyHead->p2Conv);
  SWMatMulLayerDesc gpoolToPassMul = matMulLayerDescToSwift(&policyHead->gpoolToPassMul);
  SWMatBiasLayerDesc gpoolToPassBias = matBiasLayerDescToSwift(&policyHead->gpoolToPassBias);
  ActivationKind passActivation = activationLayerDescToSwift(&policyHead->passActivation);
  SWMatMulLayerDesc gpoolToPassMul2 = matMulLayerDescToSwift(&policyHead->gpoolToPassMul2);

  return createSWPolicyHeadDesc(
    policyHead->modelVersion,
    p1Conv,
    g1Conv,
    g1BN,
    g1Activation,
    gpoolToBiasMul,
    p1BN,
    p1Activation,
    p2Conv,
    gpoolToPassMul,
    gpoolToPassBias,
    passActivation,
    gpoolToPassMul2);
}

/// Convert a value head description from C++ to Swift
SWValueHeadDesc valueHeadDescToSwift(const ValueHeadDesc* valueHead) {
  SWConvLayerDesc v1Conv = convLayerDescToSwift(&valueHead->v1Conv);
  SWBatchNormLayerDesc v1BN = batchNormLayerDescToSwift(&valueHead->v1BN);
  ActivationKind v1Activation = activationLayerDescToSwift(&valueHead->v1Activation);
  SWMatMulLayerDesc v2Mul = matMulLayerDescToSwift(&valueHead->v2Mul);
  SWMatBiasLayerDesc v2Bias = matBiasLayerDescToSwift(&valueHead->v2Bias);
  ActivationKind v2Activation = activationLayerDescToSwift(&valueHead->v2Activation);
  SWMatMulLayerDesc v3Mul = matMulLayerDescToSwift(&valueHead->v3Mul);
  SWMatBiasLayerDesc v3Bias = matBiasLayerDescToSwift(&valueHead->v3Bias);
  SWMatMulLayerDesc sv3Mul = matMulLayerDescToSwift(&valueHead->sv3Mul);
  SWMatBiasLayerDesc sv3Bias = matBiasLayerDescToSwift(&valueHead->sv3Bias);
  SWConvLayerDesc vOwnershipConv = convLayerDescToSwift(&valueHead->vOwnershipConv);

  return createSWValueHeadDesc(
    valueHead->modelVersion,
    v1Conv,
    v1BN,
    v1Activation,
    v2Mul,
    v2Bias,
    v2Activation,
    v3Mul,
    v3Bias,
    sv3Mul,
    sv3Bias,
    vOwnershipConv);
}

/// Convert a model description from C++ to Swift
SWModelDesc modelDescToSwift(const ModelDesc* modelDesc) {
  return createSWModelDesc(
    modelDesc->modelVersion,
    swift::String(modelDesc->name),
    modelDesc->numInputChannels,
    modelDesc->numInputGlobalChannels,
    modelDesc->numInputMetaChannels,
    modelDesc->numValueChannels,
    modelDesc->numScoreValueChannels,
    modelDesc->numOwnershipChannels,
    modelDesc->numPolicyChannels,
    trunkDescToSwift(&modelDesc->trunk),
    policyHeadDescToSwift(&modelDesc->policyHead),
    valueHeadDescToSwift(&modelDesc->valueHead));
}

}  // namespace MetalProcess

//------------------------------------------------------------------------------
// LoadedModel implementation
//------------------------------------------------------------------------------

LoadedModel::LoadedModel(const string& fileName, const string& expectedSha256) {
  modelPath = fileName;
  ModelDesc::loadFromFileMaybeGZipped(fileName, modelDesc, expectedSha256);
}

//------------------------------------------------------------------------------
// NeuralNet namespace - Global functions
//------------------------------------------------------------------------------

void NeuralNet::globalInitialize() {
  // No global initialization needed for Metal backend
}

void NeuralNet::globalCleanup() {
  // No cleanup needed. The converted .mlpackage is deleted right after loading, and the compiled
  // .mlmodelc when its compute handle is freed.
}

LoadedModel* NeuralNet::loadModelFile(const string& file, const string& expectedSha256) {
  LoadedModel* loadedModel = new LoadedModel(file, expectedSha256);
  return loadedModel;
}

void NeuralNet::freeLoadedModel(LoadedModel* loadedModel) {
  delete loadedModel;
}

const ModelDesc& NeuralNet::getModelDesc(const LoadedModel* loadedModel) {
  return loadedModel->modelDesc;
}

//------------------------------------------------------------------------------
// ComputeContext implementation
//------------------------------------------------------------------------------

ComputeContext::ComputeContext(int nnX, int nnY, enabled_t useFP16Mode):
metalContext(createMetalComputeContext(nnX, nnY, useFP16Mode != enabled_t::False)) {
  this->useFP16Mode = useFP16Mode;
  this->nnXLen = nnX;
  this->nnYLen = nnY;
  this->padBatch = true;
}

ComputeContext::~ComputeContext() {
}

// metalPadBatch: whether GPU (MPSGraph) batches run padded up to nnMaxBatchSize, see getBatchPolicy.
static bool metalPadsBatch(ConfigParser& cfg) {
  enabled_t padBatchMode = cfg.contains("metalPadBatch") ? cfg.getEnabled("metalPadBatch") : enabled_t::Auto;
  if(padBatchMode == enabled_t::Auto)
    return !cfg.contains("nnMaxBatchSize");
  return padBatchMode == enabled_t::True;
}

ComputeContext* NeuralNet::createComputeContext(
  const vector<int>& gpuIdxs,
  Logger* logger,
  int nnXLen,
  int nnYLen,
  const string& homeDataDirOverride,
  enabled_t useFP16Mode,
  const LoadedModel* loadedModel,
  ConfigParser& cfg) {

  // Only ANE-only configurations may free the engine's in-memory weights: the
  // GPU/MPSGraph path reads them via modelDescToSwift, so freeing is unsafe
  // unless no GPU handle can ever be built from this model.
  // INVARIANT: gpuIdxs must be the complete (deduplicated) set of device indices
  // that will ever be passed as gpuIdxForThisThread to createComputeHandle for
  // this context. aneOnly==true frees the in-memory weights, so if any thread
  // later used a GPU (MPSGraph) index not represented here, it would read freed
  // weights. KataGo derives both from the same gpuIdxByServerThread list, so the
  // invariant holds today; preserve it if that wiring ever changes.
  bool aneOnly = !gpuIdxs.empty();
  for(int idx : gpuIdxs) {
    if(idx != METAL_MUX_ANE) { aneOnly = false; break; }
  }
  (void)logger;
  (void)homeDataDirOverride;
  (void)loadedModel;

  ComputeContext* context = new ComputeContext(nnXLen, nnYLen, useFP16Mode);
  context->aneOnly = aneOnly;
  context->padBatch = metalPadsBatch(cfg);
  return context;
}

void NeuralNet::freeComputeContext(ComputeContext* computeContext) {
  delete computeContext;
}

//------------------------------------------------------------------------------
// ComputeHandle implementation
//------------------------------------------------------------------------------

static mutex computeHandleMutex;

// Helper function to convert model and create CoreML-only compute handle (for mux ANE thread)
static swift::Optional<KataGoSwift::CoreMLComputeHandle> convertAndCreateCoreMLOnlyHandle(
  ComputeContext* context,
  const LoadedModel* loadedModel,
  bool requireExactNNLen,
  int maxBatchSize,
  int serverThreadIdx
) {
  assert(maxBatchSize >= 1);
  (void)maxBatchSize;
  auto metalContext = context->metalContext;
  int nnXLen = metalContext.getNnXLen();
  int nnYLen = metalContext.getNnYLen();
  bool useFP16 = (context->useFP16Mode != enabled_t::False);
  bool optimizeMask = requireExactNNLen;

  // On a confirmed ANE-only run, free the engine's in-memory ModelDesc weight
  // arrays. This function converts from loadedModel->modelPath (disk),
  // so the in-memory weights are not read here; the GPU/MPSGraph path (which
  // DOES read them via modelDescToSwift) is never built when aneOnly is true.
  // The whole ComputeHandle ctor runs under computeHandleMutex, so this is not
  // racy; releaseWeights() clears only weight vectors, leaving the scalar dims
  // read by the ComputeHandle ctor / InputBuffers valid.
  if(context->aneOnly) {
    const_cast<LoadedModel*>(loadedModel)->modelDesc.releaseWeights();
  }

  // If an earlier ANE server thread on this ComputeContext already converted and compiled
  // the same model with the same mask setting, reuse its compiled .mlmodelc directly so
  // additional ANE threads on the same evaluator (e.g. mux configs with multiple ANE threads)
  // skip redundant katagocoreml conversion, MLModel.compileModel, and ANE compilation.
  swift::String swModelPath(loadedModel->modelPath);
  if(hasSharedCoreMLBundle(metalContext, swModelPath, requireExactNNLen)) {
    auto reusedHandle = createCoreMLComputeHandleFromSharedBundle(
      swModelPath,
      serverThreadIdx,
      requireExactNNLen,
      loadedModel->modelDesc.numInputChannels,
      loadedModel->modelDesc.numInputGlobalChannels,
      loadedModel->modelDesc.numInputMetaChannels,
      loadedModel->modelDesc.numPolicyChannels,
      loadedModel->modelDesc.numValueChannels,
      loadedModel->modelDesc.numScoreValueChannels,
      loadedModel->modelDesc.numOwnershipChannels,
      metalContext
    );
    if(static_cast<bool>(reusedHandle)) {
      return reusedHandle;
    }
  }

  // Convert model to CoreML format in temp directory
  string coremlModelPath = CoreMLConversion::convertModelToTemp(
    loadedModel->modelPath,
    nnXLen,
    nnYLen,
    useFP16,
    optimizeMask,
    serverThreadIdx
  );

  // Create CoreML-only compute handle (CPU+ANE) and cache compiled bundle on metalContext
  return createCoreMLComputeHandle(
    swift::String(coremlModelPath),
    swModelPath,
    serverThreadIdx,
    requireExactNNLen,
    loadedModel->modelDesc.numInputChannels,
    loadedModel->modelDesc.numInputGlobalChannels,
    loadedModel->modelDesc.numInputMetaChannels,
    loadedModel->modelDesc.numPolicyChannels,
    loadedModel->modelDesc.numValueChannels,
    loadedModel->modelDesc.numScoreValueChannels,
    loadedModel->modelDesc.numOwnershipChannels,
    metalContext
  );
}

// Helper function to create CoreML-only handle when gpuIdx == METAL_MUX_ANE
static swift::Optional<KataGoSwift::CoreMLComputeHandle> createCoreMLOnlyHandleIfNeeded(
  ComputeContext* context,
  const LoadedModel* loadedModel,
  bool requireExactNNLen,
  int maxBatchSize,
  int gpuIdx,
  int serverThreadIdx
) {
  if(gpuIdx != METAL_MUX_ANE) {
    return swift::Optional<KataGoSwift::CoreMLComputeHandle>::none();
  }

  if(context->useFP16Mode == enabled_t::False) {
    // Honor the user's explicit FP32 request even on an ANE thread: ANE
    // hardware is FP16-only, so CoreML will fall back to CPU. The result is
    // correct (and deterministic) FP32 CoreML inference, just much slower
    // than the GPU path - which is generally what users disabling FP16 for
    // reference/debug comparison want.
    cerr << "Metal backend " << serverThreadIdx << ": Note: Neural Engine thread with metalUseFP16=false. "
         << "The Neural Engine only runs FP16, so Core ML will run this thread on the CPU in FP32, "
         << "which is much slower. To use the Neural Engine, remove metalUseFP16=false." << endl;
  }

  cerr << "Metal backend " << serverThreadIdx << ": Using the Apple Neural Engine (Core ML)" << endl;
  return convertAndCreateCoreMLOnlyHandle(context, loadedModel, requireExactNNLen, maxBatchSize, serverThreadIdx);
}

// True if any block (recursing into nested bottlenecks) is a transformer block. Used to
// predict the converter's narrow-transformer full-FP32 demotion for precision reporting.
static bool trunkHasTransformerBlocks(const vector<pair<int, unique_ptr_void>>& blocks) {
  for(const auto& block : blocks) {
    if(block.first == TRANSFORMER_ATTENTION_BLOCK_KIND || block.first == TRANSFORMER_FFN_BLOCK_KIND)
      return true;
    if(block.first == NESTED_BOTTLENECK_BLOCK_KIND) {
      const NestedBottleneckResidualBlockDesc* desc = (const NestedBottleneckResidualBlockDesc*)block.second.get();
      if(trunkHasTransformerBlocks(desc->blocks))
        return true;
    }
  }
  return false;
}

// Helper function to create MPSGraph-only handle for all non-ANE modes
static swift::Optional<KataGoSwift::MPSGraphModelHandle> createMPSGraphHandleIfNeeded(
  ComputeContext* context,
  const LoadedModel* loadedModel,
  bool requireExactNNLen,
  int maxBatchSize,
  int gpuIdx,
  int serverThreadIdx
) {
  (void)maxBatchSize; // MPSGraph handles dynamic batches internally

  // Skip if this is an ANE thread - CoreML-only handle will be created instead
  if(gpuIdx == METAL_MUX_ANE) {
    return swift::Optional<KataGoSwift::MPSGraphModelHandle>::none();
  }

  cerr << "Metal backend " << serverThreadIdx << ": Using the GPU (MPSGraph)" << endl;

  SWModelDesc swModelDesc = MetalProcess::modelDescToSwift(&loadedModel->modelDesc);
  return createMPSGraphOnlyHandle(
    swModelDesc,
    serverThreadIdx,
    requireExactNNLen,
    context->metalContext
  );
}

ComputeHandle::ComputeHandle(
  ComputeContext* context,
  const LoadedModel* loadedModel,
  bool inputsUseNHWC,
  int gpuIdx,
  int serverThreadIdx,
  bool requireExactNNLen,
  int maxBatchSize):
mpsGraphOnlyHandle(createMPSGraphHandleIfNeeded(context, loadedModel, requireExactNNLen, maxBatchSize, gpuIdx, serverThreadIdx)),
coremlOnlyHandle(createCoreMLOnlyHandleIfNeeded(context, loadedModel, requireExactNNLen, maxBatchSize, gpuIdx, serverThreadIdx)) {
  bool hasMPSGraph = static_cast<bool>(mpsGraphOnlyHandle);
  bool hasCoreML = static_cast<bool>(coremlOnlyHandle);
  padBatch = hasMPSGraph && context->padBatch;
  if(hasMPSGraph == hasCoreML) {
    throw runtime_error("Metal backend: Logic error - expected exactly one compute handle, got " + string(hasMPSGraph && hasCoreML ? "both" : "neither") + " (gpuIdx=" + to_string(gpuIdx) + ")");
  }

  const ModelDesc* modelDesc = &loadedModel->modelDesc;
  auto metalContext = context->metalContext;

  nnXLen = metalContext.getNnXLen();
  nnYLen = metalContext.getNnYLen();
  gpuIndex = gpuIdx;
  version = modelDesc->modelVersion;
  metaEncoderVersion = modelDesc->metaEncoderVersion;
  this->inputsUseNHWC = inputsUseNHWC;
  this->requireExactNNLen = requireExactNNLen;
  // Report what this handle actually computes with. The MPSGraph (GPU) path runs its trunk in
  // FP16 unless FP16 is disabled. The CoreML (ANE) path converts at FP16 EXCEPT that the
  // converter demotes narrow transformer trunks to full FP32 for accuracy - query the
  // converter's predicate so that case reports FP32 too.
  bool fp16Enabled = context->useFP16Mode != enabled_t::False;
  if(gpuIdx == METAL_MUX_ANE) {
    bool aneWouldDemoteToFP32 = katagocoreml::KataGoConverter::wouldBuildFullyFp32(
      modelDesc->trunk.trunkNumChannels, trunkHasTransformerBlocks(modelDesc->trunk.blocks));
    useFP16 = fp16Enabled && !aneWouldDemoteToFP32;
  }
  else {
    useFP16 = fp16Enabled;
  }
}

ComputeHandle::~ComputeHandle() {
}

ComputeHandle* NeuralNet::createComputeHandle(
  ComputeContext* context,
  const LoadedModel* loadedModel,
  Logger* logger,
  int maxBatchSize,
  bool requireExactNNLen,
  bool inputsUseNHWC,
  int gpuIdxForThisThread,
  int serverThreadIdx) {

  (void)logger;

  int gpuIdx = (gpuIdxForThisThread == -1) ? 0 : gpuIdxForThisThread;
  if(gpuIdx != METAL_MUX_GPU && gpuIdx != METAL_MUX_ANE) {
    throw StringError(
      "Metal backend: Invalid metalDeviceToUseThread value " + std::to_string(gpuIdx) +
      " for server thread " + std::to_string(serverThreadIdx) +
      ". The Metal backend only supports " + std::to_string(METAL_MUX_GPU) +
      " (the GPU) or " + std::to_string(METAL_MUX_ANE) +
      " (the Apple Neural Engine).");
  }
  // MPSGraph tensors are limited to about 4 GB each on some macOS versions, and some tensors are kept
  // in FP32 even in FP16 mode. The graph computes Q, K and V
  // with one matmul and the SwiGLU halves with another, and materializes the attention scores. Handles
  // on the Neural Engine run one batch row per prediction and need no check.
  if(gpuIdx == METAL_MUX_GPU) {
    const ModelDesc& desc = loadedModel->modelDesc;
    const int64_t maxElements = TensorLimits::MAX_ELEMENTS_4GB_BUFFERS;
    const int64_t numPositions = (int64_t)context->nnXLen * context->nnYLen;
    const int maxChannels = desc.maxChannelsPerPosition(true);
    const int maxHeads = desc.maxAttentionHeads();
    ModelDesc::checkMaxBatchSizeFits(
      "Metal", "its widest activation tensor, with " + std::to_string(maxChannels) + " values per board position,",
      maxBatchSize, numPositions * maxChannels, maxElements);
    ModelDesc::checkMaxBatchSizeFits(
      "Metal", "its attention scores, with " + std::to_string(maxHeads) + " heads over every pair of board positions,",
      maxBatchSize, (int64_t)maxHeads * numPositions * numPositions, maxElements);
  }
  // Mechanically enforce the aneOnly invariant documented in createComputeContext:
  // an aneOnly context may have freed the model's in-memory weights, so building a
  // GPU/MPSGraph handle (which reads them via modelDescToSwift) would read freed
  // data. This can only trip if a caller changes a thread's device after context
  // creation (violating the createComputeContext contract) - fail loudly here
  // rather than corrupt silently.
  if(context->aneOnly && gpuIdx != METAL_MUX_ANE) {
    throw StringError(
      "Metal backend: server thread " + std::to_string(serverThreadIdx) +
      " requested GPU device " + std::to_string(gpuIdx) +
      " on a context created as ANE-only. All thread device indices must be included"
      " in the gpuIdxs passed to createComputeContext.");
  }
  ComputeHandle* handle = nullptr;

  {
    lock_guard<mutex> lock(computeHandleMutex);
    handle = new ComputeHandle(context, loadedModel, inputsUseNHWC, gpuIdx, serverThreadIdx, requireExactNNLen, maxBatchSize);
  }

  return handle;
}

void NeuralNet::freeComputeHandle(ComputeHandle* handle) {
  delete handle;
}

bool NeuralNet::isUsingFP16(const ComputeHandle* handle) {
  return handle->useFP16;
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

//------------------------------------------------------------------------------
// Device information
//------------------------------------------------------------------------------

void NeuralNet::printDevices() {
  printMetalDevices();
}

std::string NeuralNet::getRuntimeBackendDetail(ConfigParser& cfg) {
  (void)cfg;
  return std::string();
}

NeuralNet::BatchPolicy NeuralNet::getBatchPolicy(ConfigParser& cfg) {
  // MPSGraph compiles a new executable the first time it runs at each batch size, which takes
  // seconds and stalls every search thread waiting on the GPU. So by default (metalPadBatch) the
  // GPU path holds the batch size fixed and pads short batches, and the batch is sized the
  // fixed-shape way (about half the concurrent evaluations) to keep the padding cheap. An
  // nnMaxBatchSize set in the config is normally sized for dynamic batching (analysis_example.cfg
  // asks for at least the total number of search threads), and padding every batch up to it would
  // multiply the GPU work, so by default such a config keeps dynamic batches.
  return metalPadsBatch(cfg) ? NeuralNet::BatchPolicy::FixedShape : NeuralNet::BatchPolicy::Dynamic;
}

int NeuralNet::getNumEffectiveDevices(ConfigParser& cfg, const std::vector<int>& gpuIdxByServerThread) {
  (void)cfg;
  // -1 (no device configured) selects the GPU, the same as METAL_MUX_GPU, in createComputeHandle.
  std::set<int> distinctDevices;
  for(int gpuIdx : gpuIdxByServerThread)
    distinctDevices.insert(gpuIdx == -1 ? METAL_MUX_GPU : gpuIdx);
  return std::max(1, (int)distinctDevices.size());
}

//------------------------------------------------------------------------------
// InputBuffers implementation
//------------------------------------------------------------------------------

InputBuffers::InputBuffers(const LoadedModel* loadedModel, int maxBatchSz, int nnXLen, int nnYLen) {
  const ModelDesc& m = loadedModel->modelDesc;

  maxBatchSize = maxBatchSz;
  policyResultChannels = m.policyHead.p2Conv.outChannels;

  if(m.modelVersion >= 17)
    testAssert(policyResultChannels == 2 || policyResultChannels == 4);
  else if(m.modelVersion >= 16)
    testAssert(policyResultChannels == 4);
  else if(m.modelVersion >= 12)
    testAssert(policyResultChannels == 2);
  else
    testAssert(policyResultChannels == 1);

  singleSpatialElts = (size_t)m.numInputChannels * nnXLen * nnYLen;
  singleInputElts = (size_t)m.numInputChannels * nnXLen * nnYLen;
  singleInputGlobalElts = (size_t)m.numInputGlobalChannels;
  singleInputMetaElts = (size_t)m.numInputMetaChannels;
  singlePolicyResultElts = (size_t)(nnXLen * nnYLen);
  singlePolicyPassResultElts = 1;
  singlePolicyProbsElts = (size_t)((nnXLen * nnYLen) + 1);
  singleValueResultElts = (size_t)m.numValueChannels;
  singleOwnershipResultElts = (size_t)m.numOwnershipChannels * nnXLen * nnYLen;
  singleOwnerMapElts = (size_t)m.numOwnershipChannels * nnXLen * nnYLen;
  singleScoreValuesResultElts = (size_t)m.numScoreValueChannels;
  singleMaskElts = (size_t)nnXLen * nnYLen;

  testAssert(NNModelVersion::getNumSpatialFeatures(m.modelVersion) == m.numInputChannels);
  testAssert(NNModelVersion::getNumGlobalFeatures(m.modelVersion) == m.numInputGlobalChannels);
  testAssert(singleValueResultElts == 3);

  rowSpatialBufferElts = (size_t)maxBatchSz * singleSpatialElts;
  userInputBufferElts = (size_t)maxBatchSize * singleInputElts;
  userInputGlobalBufferElts = (size_t)maxBatchSize * singleInputGlobalElts;
  userInputMetaBufferElts = (size_t)maxBatchSize * singleInputMetaElts;
  policyResultBufferElts = (size_t)maxBatchSize * singlePolicyResultElts * policyResultChannels;
  policyPassResultBufferElts = (size_t)maxBatchSize * singlePolicyPassResultElts * policyResultChannels;
  policyProbsBufferElts = (size_t)maxBatchSize * singlePolicyProbsElts * policyResultChannels;
  valueResultBufferElts = (size_t)maxBatchSize * singleValueResultElts;
  ownershipResultBufferElts = (size_t)maxBatchSize * singleOwnershipResultElts;
  ownerMapBufferElts = (size_t)maxBatchSz * singleOwnerMapElts;
  scoreValuesResultBufferElts = (size_t)maxBatchSize * singleScoreValuesResultElts;
  userInputMaskBufferElts = (size_t)maxBatchSize * singleMaskElts;

  rowSpatialBuffer = new float[rowSpatialBufferElts];
  userInputBuffer = new float[userInputBufferElts];
  memset(&userInputBuffer[0], 0, userInputBufferElts * sizeof(userInputBuffer[0]));

  userInputGlobalBuffer = new float[userInputGlobalBufferElts];
  userInputMetaBuffer = new float[userInputMetaBufferElts];
  policyResults = new float[policyResultBufferElts];
  policyPassResults = new float[policyPassResultBufferElts];
  policyProbsBuffer = new float[policyProbsBufferElts];
  valueResults = new float[valueResultBufferElts];
  ownershipResults = new float[ownershipResultBufferElts];
  ownerMapBuffer = new float[ownerMapBufferElts];
  scoreValuesResults = new float[scoreValuesResultBufferElts];
  userInputMaskBuffer = new float[userInputMaskBufferElts];
  memset(&userInputMaskBuffer[0], 0, userInputMaskBufferElts * sizeof(userInputMaskBuffer[0]));
}

InputBuffers::~InputBuffers() {
  delete[] rowSpatialBuffer;
  delete[] userInputBuffer;
  delete[] userInputGlobalBuffer;
  delete[] userInputMetaBuffer;
  delete[] policyResults;
  delete[] policyPassResults;
  delete[] policyProbsBuffer;
  delete[] valueResults;
  delete[] ownershipResults;
  delete[] ownerMapBuffer;
  delete[] scoreValuesResults;
  delete[] userInputMaskBuffer;
}

InputBuffers* NeuralNet::createInputBuffers(const LoadedModel* loadedModel, int maxBatchSize, int nnXLen, int nnYLen) {
  return new InputBuffers(loadedModel, maxBatchSize, nnXLen, nnYLen);
}

void NeuralNet::freeInputBuffers(InputBuffers* inputBuffers) {
  delete inputBuffers;
}

//------------------------------------------------------------------------------
// MetalProcess namespace - Helper functions
//------------------------------------------------------------------------------

void MetalProcess::copyRowData(float* dest, const float* src, size_t numElements) {
  copy(src, src + numElements, dest);
}

void MetalProcess::convertNCHW(
    float* rowSpatialInput,
    const int C,
    const int H,
    const int W,
    const bool inputsUseNHWC) {

  if ((!inputsUseNHWC) || (C <= 0) || (H <= 0) || (W <= 0)) {
    return;
  }

  const int totalSize = H * W * C;

  if (totalSize <= 1)
    return;

  const int HW = H * W;

  auto get_nchw_target_index = [C, W, HW](int nhwc_index) -> int {
    int c = nhwc_index % C;
    int temp = nhwc_index / C;
    int x = temp % W;
    int y = temp / W;
    return (c * HW) + (y * W) + x;
  };

  std::vector<bool> processed(totalSize, false);

  for (int i = 0; i < totalSize; ++i) {
    if (processed[i])
      continue;

    int target_i = get_nchw_target_index(i);

    if (target_i == i) {
      processed[i] = true;
      continue;
    }

    int current_idx = i;
    float value_in_hand = rowSpatialInput[i];

    while (true) {
      int target_idx = get_nchw_target_index(current_idx);
      float value_at_target = rowSpatialInput[target_idx];
      rowSpatialInput[target_idx] = value_in_hand;
      processed[target_idx] = true;
      value_in_hand = value_at_target;
      current_idx = target_idx;

      if (current_idx == i)
        break;
    }
  }
}

void MetalProcess::processRowData(size_t row, ComputeHandle* gpuHandle, InputBuffers* inputBuffers, NNResultBuf** inputBufs) {
  int nnXLen = gpuHandle->nnXLen;
  int nnYLen = gpuHandle->nnYLen;
  int numSpatialFeatures = NNModelVersion::getNumSpatialFeatures(gpuHandle->version);

  float* rowSpatialInput = &inputBuffers->userInputBuffer[inputBuffers->singleSpatialElts * row];
  float* rowGlobalInput = &inputBuffers->userInputGlobalBuffer[inputBuffers->singleInputGlobalElts * row];
  float* rowMetaInput = &inputBuffers->userInputMetaBuffer[inputBuffers->singleInputMetaElts * row];
  const float* rowGlobal = inputBufs[row]->rowGlobalBuf.data();
  const float* rowSpatial = inputBufs[row]->rowSpatialBuf.data();
  const float* rowMeta = inputBufs[row]->rowMetaBuf.data();

  MetalProcess::copyRowData(rowGlobalInput, rowGlobal, inputBuffers->singleInputGlobalElts);
  MetalProcess::copyRowData(rowMetaInput, rowMeta, inputBuffers->singleInputMetaElts);

  SymmetryHelpers::copyInputsWithSymmetry(
    rowSpatial,
    rowSpatialInput,
    1,
    nnYLen,
    nnXLen,
    numSpatialFeatures,
    gpuHandle->inputsUseNHWC,
    inputBufs[row]->symmetry);

  MetalProcess::convertNCHW(
    rowSpatialInput,
    numSpatialFeatures,
    nnYLen,
    nnXLen,
    gpuHandle->inputsUseNHWC);

  // Copy first channel of spatial input (mask) to dedicated mask buffer
  // After NCHW conversion, the first nnXLen*nnYLen elements are the mask channel
  float* rowMaskInput = &inputBuffers->userInputMaskBuffer[inputBuffers->singleMaskElts * row];
  copy(rowSpatialInput, rowSpatialInput + inputBuffers->singleMaskElts, rowMaskInput);
}

float MetalProcess::policyOptimismCalc(const double policyOptimism, const float p, const float pOpt) {
  return p + ((pOpt - p) * policyOptimism);
}

void MetalProcess::processOptimism(
  InputBuffers* inputBuffers,
  NNOutput* currentOutput,
  const double policyOptimism,
  size_t row) {
  auto& buffers = *inputBuffers;
  const auto singlePolicyResultElts = buffers.singlePolicyResultElts;
  float* targetBuffer = &buffers.policyProbsBuffer[row * singlePolicyResultElts];
  float* policyOutputBuf = &buffers.policyResults[row * singlePolicyResultElts * buffers.policyResultChannels];

  for(size_t i = 0; i < singlePolicyResultElts; ++i) {
    const float p = policyOutputBuf[i];
    const float pOpt = policyOutputBuf[i + singlePolicyResultElts];
    targetBuffer[i] = MetalProcess::policyOptimismCalc(policyOptimism, p, pOpt);
  }

  const auto p = buffers.policyPassResults[row * buffers.policyResultChannels];
  const auto pOpt = buffers.policyPassResults[row * buffers.policyResultChannels + 1];
  currentOutput->policyProbs[buffers.singlePolicyProbsElts - 1] = MetalProcess::policyOptimismCalc(policyOptimism, p, pOpt);
}

void MetalProcess::processPolicy(
  InputBuffers* inputBuffers,
  NNOutput* currentOutput,
  const ComputeHandle* gpuHandle,
  NNResultBuf* inputBuf,
  size_t row) {
  auto& buffers = *inputBuffers;
  float* targetBuffer = &buffers.policyResults[row * buffers.singlePolicyResultElts * buffers.policyResultChannels];
  const auto policyOptimism = inputBuf->policyOptimism;

  if(buffers.policyResultChannels == 1) {
    currentOutput->policyProbs[buffers.singlePolicyProbsElts - 1] =
      buffers.policyPassResults[row * buffers.policyResultChannels];
  } else {
    MetalProcess::processOptimism(inputBuffers, currentOutput, policyOptimism, row);
    targetBuffer = &buffers.policyProbsBuffer[row * buffers.singlePolicyResultElts];
  }

  SymmetryHelpers::copyOutputsWithSymmetry(
    targetBuffer, currentOutput->policyProbs, 1, gpuHandle->nnYLen, gpuHandle->nnXLen, inputBuf->symmetry);
}

void MetalProcess::processValue(
  const InputBuffers* inputBuffers,
  NNOutput* currentOutput,
  const size_t row) {
  const size_t singleValueResultElts = inputBuffers->singleValueResultElts;
  assert(singleValueResultElts == 3);
  const float* valueOutputBuf = &inputBuffers->valueResults[row * singleValueResultElts];
  currentOutput->whiteWinProb = valueOutputBuf[0];
  currentOutput->whiteLossProb = valueOutputBuf[1];
  currentOutput->whiteNoResultProb = valueOutputBuf[2];
}

void MetalProcess::processOwnership(
  const InputBuffers* inputBuffers,
  NNOutput* currentOutput,
  const ComputeHandle* gpuHandle,
  const int symmetry,
  const size_t row) {
  const int nnXLen = gpuHandle->nnXLen;
  const int nnYLen = gpuHandle->nnYLen;
  const size_t singleOwnershipResultElts = inputBuffers->singleOwnershipResultElts;
  const size_t ownershipOutputBufOffset = row * singleOwnershipResultElts;

  if(currentOutput->whiteOwnerMap != nullptr) {
    const float* ownershipOutputBuf = &inputBuffers->ownershipResults[ownershipOutputBufOffset];
    SymmetryHelpers::copyOutputsWithSymmetry(
      ownershipOutputBuf, currentOutput->whiteOwnerMap, 1, nnYLen, nnXLen, symmetry);
  }
}

void MetalProcess::processScoreValues(
  const InputBuffers* inputBuffers,
  NNOutput* currentOutput,
  const int modelVersion,
  const size_t row) {
  const size_t offset = row * inputBuffers->singleScoreValuesResultElts;
  const float* currentScoreValueData = &inputBuffers->scoreValuesResults[offset];

  if(modelVersion >= 9) {
    size_t numScoreValueChannels = inputBuffers->singleScoreValuesResultElts;
    assert(numScoreValueChannels == 6);
    currentOutput->whiteScoreMean = currentScoreValueData[0];
    currentOutput->whiteScoreMeanSq = currentScoreValueData[1];
    currentOutput->whiteLead = currentScoreValueData[2];
    currentOutput->varTimeLeft = currentScoreValueData[3];
    currentOutput->shorttermWinlossError = currentScoreValueData[4];
    currentOutput->shorttermScoreError = currentScoreValueData[5];
  }
  else if(modelVersion >= 8) {
    size_t numScoreValueChannels = inputBuffers->singleScoreValuesResultElts;
    assert(numScoreValueChannels == 4);
    currentOutput->whiteScoreMean = currentScoreValueData[0];
    currentOutput->whiteScoreMeanSq = currentScoreValueData[1];
    currentOutput->whiteLead = currentScoreValueData[2];
    currentOutput->varTimeLeft = currentScoreValueData[3];
    currentOutput->shorttermWinlossError = 0;
    currentOutput->shorttermScoreError = 0;
  }
  else if(modelVersion >= 4) {
    size_t numScoreValueChannels = inputBuffers->singleScoreValuesResultElts;
    assert(numScoreValueChannels == 2);
    currentOutput->whiteScoreMean = currentScoreValueData[0];
    currentOutput->whiteScoreMeanSq = currentScoreValueData[1];
    currentOutput->whiteLead = currentOutput->whiteScoreMean;
    currentOutput->varTimeLeft = 0;
    currentOutput->shorttermWinlossError = 0;
    currentOutput->shorttermScoreError = 0;
  }
  else {
    assert(modelVersion >= 3);
    size_t numScoreValueChannels = inputBuffers->singleScoreValuesResultElts;
    assert(numScoreValueChannels == 1);
    currentOutput->whiteScoreMean = currentScoreValueData[0];
    currentOutput->whiteScoreMeanSq = currentOutput->whiteScoreMean * currentOutput->whiteScoreMean;
    currentOutput->whiteLead = currentOutput->whiteScoreMean;
    currentOutput->varTimeLeft = 0;
    currentOutput->shorttermWinlossError = 0;
    currentOutput->shorttermScoreError = 0;
  }
}

void MetalProcess::processRow(
  size_t row,
  const ComputeHandle* gpuHandle,
  InputBuffers* inputBuffers,
  NNResultBuf** inputBufs,
  vector<NNOutput*>& outputs) {
  NNOutput* currentOutput = outputs[row];
  assert(currentOutput->nnXLen == gpuHandle->nnXLen);
  assert(currentOutput->nnYLen == gpuHandle->nnYLen);
  MetalProcess::processPolicy(inputBuffers, currentOutput, gpuHandle, inputBufs[row], row);
  MetalProcess::processValue(inputBuffers, currentOutput, row);
  MetalProcess::processOwnership(inputBuffers, currentOutput, gpuHandle, inputBufs[row]->symmetry, row);
  MetalProcess::processScoreValues(inputBuffers, currentOutput, gpuHandle->version, row);
}

void MetalProcess::getMetalOutput(
  ComputeHandle* gpuHandle,
  InputBuffers* inputBuffers,
  int numBatchEltsFilled,
  NNResultBuf** inputBufs,
  vector<NNOutput*>& outputs) {
  // Use testAssert (never compiled out) for these load-bearing checks: a
  // mismatch here would silently feed wrong-shaped input or overflow output
  // buffers, producing garbage inference results rather than failing.
  testAssert(numBatchEltsFilled > 0);

  int batchSize = numBatchEltsFilled;

  testAssert(batchSize <= inputBuffers->maxBatchSize);
  testAssert((NNModelVersion::getNumSpatialFeatures(gpuHandle->version) * gpuHandle->nnXLen * gpuHandle->nnYLen) <= (int)inputBuffers->singleInputElts);
  testAssert(NNModelVersion::getNumGlobalFeatures(gpuHandle->version) == (int)inputBuffers->singleInputGlobalElts);

  if(gpuHandle->metaEncoderVersion > 0) {
    testAssert(SGFMetadata::METADATA_INPUT_NUM_CHANNELS == (int)inputBuffers->singleInputMetaElts);
  }

  testAssert(inputBuffers->singleValueResultElts == 3);

  for(int row = 0; row < batchSize; row++) {
    MetalProcess::processRowData(row, gpuHandle, inputBuffers, inputBufs);
  }

  // One-shot defensive check on the mask-optimization invariant.
  // requireExactNNLen=true causes the MPSGraph build to drop mask multiplies
  // in BatchNormLayer (see metalbackend.swift optimizeIdentityMask path).
  // The contract is enforced upstream at nneval.cpp (board size must equal
  // nnXLen/nnYLen exactly), so the mask channel should be structurally all-1.
  // We verify this once per handle to fail loudly if a future change to input
  // encoding ever violates the invariant - silent violation would produce
  // subtly wrong policy/value with no error.
  if(gpuHandle->requireExactNNLen && !gpuHandle->maskIdentityChecked) {
    const size_t maskElts = inputBuffers->singleMaskElts;
    const float* maskRow = inputBuffers->userInputMaskBuffer;
    for(size_t i = 0; i < maskElts; i++) {
      if(maskRow[i] != 1.0f) {
        throw StringError(
          "Metal backend: requireExactNNLen=true but mask channel contains a "
          "non-1 value at index " + std::to_string(i) + " (value=" +
          std::to_string(maskRow[i]) + "). The mask-optimization fast path "
          "assumes all positions are valid; running with this mask would "
          "produce silently wrong inference results.");
      }
    }
    gpuHandle->maskIdentityChecked = true;
  }

  // Dispatch to appropriate handle based on mode
  if(gpuHandle->coremlOnlyHandle) {
    // ANE mode: Use CoreML (CPU+ANE)
    gpuHandle->coremlOnlyHandle.get().apply(
      inputBuffers->userInputBuffer,
      inputBuffers->userInputGlobalBuffer,
      inputBuffers->userInputMetaBuffer,
      inputBuffers->userInputMaskBuffer,
      inputBuffers->policyResults,
      inputBuffers->policyPassResults,
      inputBuffers->valueResults,
      inputBuffers->scoreValuesResults,
      inputBuffers->ownershipResults,
      batchSize);
  } else if(gpuHandle->mpsGraphOnlyHandle) {
    // GPU mode: Use MPSGraph (GPU)
    // Run at a constant number of rows and throw the extra ones away, see getBatchPolicy. The
    // padding rows copy row 0 rather than keeping whatever an earlier call left there (or zeros on
    // the first call): an all-zero row has an empty mask, which the mask-weighted pooling divides by.
    // The MPSGraph path reads its mask from the first spatial input channel, so the separate mask
    // buffer, which only the CoreML path reads, needs no padding.
    const int runBatchSize = gpuHandle->padBatch ? inputBuffers->maxBatchSize : batchSize;
    for(int row = batchSize; row < runBatchSize; row++) {
      copy(
        inputBuffers->userInputBuffer, inputBuffers->userInputBuffer + inputBuffers->singleSpatialElts,
        inputBuffers->userInputBuffer + inputBuffers->singleSpatialElts * row);
      copy(
        inputBuffers->userInputGlobalBuffer, inputBuffers->userInputGlobalBuffer + inputBuffers->singleInputGlobalElts,
        inputBuffers->userInputGlobalBuffer + inputBuffers->singleInputGlobalElts * row);
      copy(
        inputBuffers->userInputMetaBuffer, inputBuffers->userInputMetaBuffer + inputBuffers->singleInputMetaElts,
        inputBuffers->userInputMetaBuffer + inputBuffers->singleInputMetaElts * row);
    }
    gpuHandle->mpsGraphOnlyHandle.get().apply(
      inputBuffers->userInputBuffer,
      inputBuffers->userInputGlobalBuffer,
      inputBuffers->userInputMetaBuffer,
      inputBuffers->policyResults,
      inputBuffers->policyPassResults,
      inputBuffers->valueResults,
      inputBuffers->scoreValuesResults,
      inputBuffers->ownershipResults,
      runBatchSize);
  } else {
    throw runtime_error("Metal backend: No valid compute handle available");
  }

  for(int row = 0; row < batchSize; row++) {
    MetalProcess::processRow(row, gpuHandle, inputBuffers, inputBufs, outputs);
  }
}

bool NeuralNet::isLastOutputRepeatable(const ComputeHandle* handle) {
  (void)handle;
  return true;
}

void NeuralNet::getOutput(
  ComputeHandle* gpuHandle,
  InputBuffers* inputBuffers,
  int numBatchEltsFilled,
  NNResultBuf** inputBufs,
  vector<NNOutput*>& outputs) {

  MetalProcess::getMetalOutput(gpuHandle, inputBuffers, numBatchEltsFilled, inputBufs, outputs);
}

//------------------------------------------------------------------------------
// Test functions - Metal backend uses NCHW layout (not NHWC)
//------------------------------------------------------------------------------

namespace MetalProcess {

// Helper function to compute merged scale and bias from raw values
// This is needed because test descriptors are created manually without computing merged values
static void computeMergedBatchNormValues(
  const BatchNormLayerDesc* desc,
  vector<float>& mergedScale,
  vector<float>& mergedBias) {

  int numChannels = desc->numChannels;
  mergedScale.resize(numChannels);
  mergedBias.resize(numChannels);

  // If merged values are already computed, use them
  if(!desc->mergedScale.empty() && !desc->mergedBias.empty()) {
    mergedScale = desc->mergedScale;
    mergedBias = desc->mergedBias;
    return;
  }

  // Otherwise compute from raw values: mergedScale = scale / sqrt(variance + epsilon)
  // mergedBias = bias - mergedScale * mean
  // Note: Use scale/bias values from vectors if available, regardless of hasScale/hasBias flags
  // This matches how desc.cpp computes merged values during model loading
  for(int c = 0; c < numChannels; c++) {
    float scale = c < (int)desc->scale.size() ? desc->scale[c] : 1.0f;
    float bias = c < (int)desc->bias.size() ? desc->bias[c] : 0.0f;
    float mean = c < (int)desc->mean.size() ? desc->mean[c] : 0.0f;
    float variance = c < (int)desc->variance.size() ? desc->variance[c] : 1.0f;
    float epsilon = desc->epsilon;

    mergedScale[c] = scale / sqrt(variance + epsilon);
    mergedBias[c] = bias - mergedScale[c] * mean;
  }
}

// Helper to convert BatchNormLayerDesc to Swift with computed merged values
static SWBatchNormLayerDesc batchNormLayerDescToSwiftWithMerge(
  const BatchNormLayerDesc* desc,
  vector<float>& mergedScaleStorage,
  vector<float>& mergedBiasStorage) {

  computeMergedBatchNormValues(desc, mergedScaleStorage, mergedBiasStorage);

  return createSWBatchNormLayerDesc(
    desc->numChannels,
    mergedScaleStorage.data(),
    mergedBiasStorage.data());
}

// Helper to convert ResidualBlockDesc to Swift with computed merged values
static SWResidualBlockDesc residualBlockDescToSwiftWithMerge(
  const ResidualBlockDesc* desc,
  vector<float>& mergedScalePreBN,
  vector<float>& mergedBiasPreBN,
  vector<float>& mergedScaleMidBN,
  vector<float>& mergedBiasMidBN) {

  computeMergedBatchNormValues(&desc->preBN, mergedScalePreBN, mergedBiasPreBN);
  computeMergedBatchNormValues(&desc->midBN, mergedScaleMidBN, mergedBiasMidBN);

  SWBatchNormLayerDesc preBN = createSWBatchNormLayerDesc(
    desc->preBN.numChannels,
    mergedScalePreBN.data(),
    mergedBiasPreBN.data());

  ActivationKind preActivationKind = MetalProcess::activationLayerDescToSwift(&desc->preActivation);
  SWConvLayerDesc regularConv = MetalProcess::convLayerDescToSwift(&desc->regularConv);

  SWBatchNormLayerDesc midBN = createSWBatchNormLayerDesc(
    desc->midBN.numChannels,
    mergedScaleMidBN.data(),
    mergedBiasMidBN.data());

  ActivationKind midActivationKind = MetalProcess::activationLayerDescToSwift(&desc->midActivation);
  SWConvLayerDesc finalConv = MetalProcess::convLayerDescToSwift(&desc->finalConv);

  return createSWResidualBlockDesc(
    preBN,
    preActivationKind,
    regularConv,
    midBN,
    midActivationKind,
    finalConv);
}

// Helper to convert GlobalPoolingResidualBlockDesc to Swift with computed merged values
static SWGlobalPoolingResidualBlockDesc globalPoolingResidualBlockDescToSwiftWithMerge(
  const GlobalPoolingResidualBlockDesc* desc,
  vector<float>& mergedScalePreBN,
  vector<float>& mergedBiasPreBN,
  vector<float>& mergedScaleMidBN,
  vector<float>& mergedBiasMidBN,
  vector<float>& mergedScaleGpoolBN,
  vector<float>& mergedBiasGpoolBN) {

  computeMergedBatchNormValues(&desc->preBN, mergedScalePreBN, mergedBiasPreBN);
  computeMergedBatchNormValues(&desc->gpoolBN, mergedScaleGpoolBN, mergedBiasGpoolBN);
  computeMergedBatchNormValues(&desc->midBN, mergedScaleMidBN, mergedBiasMidBN);

  SWBatchNormLayerDesc preBN = createSWBatchNormLayerDesc(
    desc->preBN.numChannels,
    mergedScalePreBN.data(),
    mergedBiasPreBN.data());

  ActivationKind preActivationKind = MetalProcess::activationLayerDescToSwift(&desc->preActivation);
  SWConvLayerDesc regularConv = MetalProcess::convLayerDescToSwift(&desc->regularConv);
  SWConvLayerDesc gpoolConv = MetalProcess::convLayerDescToSwift(&desc->gpoolConv);

  SWBatchNormLayerDesc gpoolBN = createSWBatchNormLayerDesc(
    desc->gpoolBN.numChannels,
    mergedScaleGpoolBN.data(),
    mergedBiasGpoolBN.data());

  ActivationKind gpoolActivationKind = MetalProcess::activationLayerDescToSwift(&desc->gpoolActivation);
  SWMatMulLayerDesc gpoolToBiasMul = MetalProcess::matMulLayerDescToSwift(&desc->gpoolToBiasMul);

  SWBatchNormLayerDesc midBN = createSWBatchNormLayerDesc(
    desc->midBN.numChannels,
    mergedScaleMidBN.data(),
    mergedBiasMidBN.data());

  ActivationKind midActivationKind = MetalProcess::activationLayerDescToSwift(&desc->midActivation);
  SWConvLayerDesc finalConv = MetalProcess::convLayerDescToSwift(&desc->finalConv);

  return createSWGlobalPoolingResidualBlockDesc(
    preBN,
    preActivationKind,
    regularConv,
    gpoolConv,
    gpoolBN,
    gpoolActivationKind,
    gpoolToBiasMul,
    midBN,
    midActivationKind,
    finalConv);
}

bool testEvaluateConv(
  const ConvLayerDesc* desc,
  int batchSize,
  int nnXLen,
  int nnYLen,
  const vector<float>& inputBuffer,
  vector<float>& outputBuffer) {

  SWConvLayerDesc swDesc = MetalProcess::convLayerDescToSwift(desc);

  size_t numOutputFloats = (size_t)batchSize * nnXLen * nnYLen * desc->outChannels;
  outputBuffer.resize(numOutputFloats);

  return testConvLayer(
    swDesc,
    batchSize,
    nnXLen,
    nnYLen,
    (float*)inputBuffer.data(),
    outputBuffer.data());
}

bool testEvaluateBatchNorm(
  const BatchNormLayerDesc* desc,
  int batchSize,
  int nnXLen,
  int nnYLen,
  const vector<float>& inputBuffer,
  const vector<float>& maskBuffer,
  vector<float>& outputBuffer) {

  vector<float> mergedScaleStorage;
  vector<float> mergedBiasStorage;
  SWBatchNormLayerDesc swDesc = batchNormLayerDescToSwiftWithMerge(desc, mergedScaleStorage, mergedBiasStorage);

  size_t numOutputFloats = (size_t)batchSize * nnXLen * nnYLen * desc->numChannels;
  outputBuffer.resize(numOutputFloats);

  return testBatchNormLayer(
    swDesc,
    batchSize,
    nnXLen,
    nnYLen,
    (float*)inputBuffer.data(),
    (float*)maskBuffer.data(),
    outputBuffer.data());
}

bool testEvaluateResidualBlock(
  const ResidualBlockDesc* desc,
  int batchSize,
  int nnXLen,
  int nnYLen,
  const vector<float>& inputBuffer,
  const vector<float>& maskBuffer,
  vector<float>& outputBuffer) {

  vector<float> mergedScalePreBN, mergedBiasPreBN;
  vector<float> mergedScaleMidBN, mergedBiasMidBN;
  SWResidualBlockDesc swDesc = residualBlockDescToSwiftWithMerge(
    desc, mergedScalePreBN, mergedBiasPreBN, mergedScaleMidBN, mergedBiasMidBN);

  size_t numOutputFloats = (size_t)batchSize * nnXLen * nnYLen * desc->preBN.numChannels;
  outputBuffer.resize(numOutputFloats);

  return testResidualBlock(
    swDesc,
    batchSize,
    nnXLen,
    nnYLen,
    (float*)inputBuffer.data(),
    (float*)maskBuffer.data(),
    outputBuffer.data());
}

bool testEvaluateGlobalPoolingResidualBlock(
  const GlobalPoolingResidualBlockDesc* desc,
  int batchSize,
  int nnXLen,
  int nnYLen,
  const vector<float>& inputBuffer,
  const vector<float>& maskBuffer,
  vector<float>& outputBuffer) {

  vector<float> mergedScalePreBN, mergedBiasPreBN;
  vector<float> mergedScaleMidBN, mergedBiasMidBN;
  vector<float> mergedScaleGpoolBN, mergedBiasGpoolBN;
  SWGlobalPoolingResidualBlockDesc swDesc = globalPoolingResidualBlockDescToSwiftWithMerge(
    desc, mergedScalePreBN, mergedBiasPreBN, mergedScaleMidBN, mergedBiasMidBN,
    mergedScaleGpoolBN, mergedBiasGpoolBN);

  size_t numOutputFloats = (size_t)batchSize * nnXLen * nnYLen * desc->preBN.numChannels;
  outputBuffer.resize(numOutputFloats);

  return testGlobalPoolingResidualBlock(
    swDesc,
    batchSize,
    nnXLen,
    nnYLen,
    (float*)inputBuffer.data(),
    (float*)maskBuffer.data(),
    outputBuffer.data());
}

}  // namespace MetalProcess

bool NeuralNet::testEvaluateConv(
  const ConvLayerDesc* desc,
  int batchSize,
  int nnXLen,
  int nnYLen,
  bool useFP16,
  bool useNHWC,
  const vector<float>& inputBuffer,
  vector<float>& outputBuffer) {

  // Metal backend only supports NCHW layout
  if(useNHWC)
    return false;

  // useFP16 is ignored - MPSGraph tests use FP32
  (void)useFP16;

  return MetalProcess::testEvaluateConv(desc, batchSize, nnXLen, nnYLen, inputBuffer, outputBuffer);
}

bool NeuralNet::testEvaluateBatchNorm(
  const BatchNormLayerDesc* desc,
  int batchSize,
  int nnXLen,
  int nnYLen,
  bool useFP16,
  bool useNHWC,
  const vector<float>& inputBuffer,
  const vector<float>& maskBuffer,
  vector<float>& outputBuffer) {

  // Metal backend only supports NCHW layout
  if(useNHWC)
    return false;

  // useFP16 is ignored - MPSGraph tests use FP32
  (void)useFP16;

  return MetalProcess::testEvaluateBatchNorm(desc, batchSize, nnXLen, nnYLen, inputBuffer, maskBuffer, outputBuffer);
}

bool NeuralNet::testEvaluateResidualBlock(
  const ResidualBlockDesc* desc,
  int batchSize,
  int nnXLen,
  int nnYLen,
  bool useFP16,
  bool useNHWC,
  const vector<float>& inputBuffer,
  const vector<float>& maskBuffer,
  vector<float>& outputBuffer) {

  // Metal backend only supports NCHW layout
  if(useNHWC)
    return false;

  // useFP16 is ignored - MPSGraph tests use FP32
  (void)useFP16;

  return MetalProcess::testEvaluateResidualBlock(desc, batchSize, nnXLen, nnYLen, inputBuffer, maskBuffer, outputBuffer);
}

bool NeuralNet::testEvaluateGlobalPoolingResidualBlock(
  const GlobalPoolingResidualBlockDesc* desc,
  int batchSize,
  int nnXLen,
  int nnYLen,
  bool useFP16,
  bool useNHWC,
  const vector<float>& inputBuffer,
  const vector<float>& maskBuffer,
  vector<float>& outputBuffer) {

  // Metal backend only supports NCHW layout
  if(useNHWC)
    return false;

  // useFP16 is ignored - MPSGraph tests use FP32
  (void)useFP16;

  return MetalProcess::testEvaluateGlobalPoolingResidualBlock(desc, batchSize, nnXLen, nnYLen, inputBuffer, maskBuffer, outputBuffer);
}

#endif // USE_METAL_BACKEND
