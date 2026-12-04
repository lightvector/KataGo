#ifdef USE_VULKAN_BACKEND

// Vulkan backend. Works with every GPU that supports Vulkan 1.3, but is designed first and foremost for those with cooperative
// matrices, i.e. tensor cores, and for transformers.
//
// Everything in the trunk is a tensor of [board][y][x][channel], a sequence of tokens. Fully connected layers, 1x1 convolutions
// and larger convolutions are all the same big matrix multiplication, and whatever can be fused with one is, see GemmLayer.
// The whole net is recorded once per batch size as a list of dispatches with fixed buffers, see VulkanProgram, so there's nearly
// nothing left to do on the CPU per evaluation.

#include "../neuralnet/nninterface.h"

#include <algorithm>
#include <cstring>
#include <functional>
#include <iostream>
#include <set>

#include "../core/test.h"
#include "../neuralnet/activations.h"
#include "../neuralnet/modelversion.h"
#include "../neuralnet/nneval.h"
#include "../neuralnet/nninputs.h"
#include "../neuralnet/sgfmetadata.h"
#include "../neuralnet/vulkanhelpers.h"
#include "../neuralnet/vulkanshaders.h"

#include "../external/half-2.2.0/include/half.hpp"

using namespace std;

using half_t = half_float::half;

//======================================================================================================================

// Shared by everything in the process, created when first needed. Some drivers leak resources with every instance.
static std::mutex sharedInstanceMutex;
static std::unique_ptr<const VulkanInstance> sharedInstance;

static const VulkanInstance& getSharedInstance() {
  std::lock_guard<std::mutex> lock(sharedInstanceMutex);
  if(sharedInstance == nullptr)
    sharedInstance = std::make_unique<const VulkanInstance>();
  return *sharedInstance;
}

void NeuralNet::globalInitialize() {
}

void NeuralNet::globalCleanup() {
  std::lock_guard<std::mutex> lock(sharedInstanceMutex);
  sharedInstance.reset();
}

struct LoadedModel {
  ModelDesc modelDesc;

  LoadedModel(const string& fileName, const string& expectedSha256) {
    ModelDesc::loadFromFileMaybeGZipped(fileName,modelDesc,expectedSha256);
    modelDesc.applyScale8ToReduceActivations();
  }

  LoadedModel() = delete;
  LoadedModel(const LoadedModel&) = delete;
  LoadedModel& operator=(const LoadedModel&) = delete;
};

LoadedModel* NeuralNet::loadModelFile(const string& file, const string& expectedSha256) {
  LoadedModel* loadedModel = new LoadedModel(file,expectedSha256);
  return loadedModel;
}

void NeuralNet::freeLoadedModel(LoadedModel* loadedModel) {
  delete loadedModel;
}

const ModelDesc& NeuralNet::getModelDesc(const LoadedModel* loadedModel) {
  return loadedModel->modelDesc;
}

// Helpers --------------------------------------------------------------------------------------------------------------

static int roundUpToMultiple(int size, int ofThis) {
  return (size + ofThis - 1) / ofThis * ofThis;
}

// For the extents of dispatches
static VulkanProgram::Extent perBoard(size_t numInvocations, size_t invocationsPerGroup) {
  return VulkanProgram::Extent{numInvocations, invocationsPerGroup, true};
}
static VulkanProgram::Extent fixed(size_t numInvocations, size_t invocationsPerGroup) {
  return VulkanProgram::Extent{numInvocations, invocationsPerGroup, false};
}

static uint32_t floatBits(float x) {
  uint32_t bits;
  static_assert(sizeof(bits) == sizeof(x), "");
  memcpy(&bits, &x, sizeof(bits));
  return bits;
}

// Channels of spatial tensors are padded to a multiple of this, which is what gemm_coop.comp needs
static int padChannels(int numChannels) {
  return roundUpToMultiple(numChannels, 32);
}

// Cooperative matrices with more rows than this aren't used
static constexpr int MAX_COOPERATIVE_MATRIX_ROWS = 16;

// Reject activations that the shaders don't have, so that a future one fails loudly instead of acting as identity
static uint32_t checkActivation(const string& name, int activation) {
  if(
    activation != ACTIVATION_IDENTITY && activation != ACTIVATION_RELU && activation != ACTIVATION_MISH &&
    activation != ACTIVATION_SILU && activation != ACTIVATION_MISH_SCALE8
  )
    throw StringError("Vulkan backend: " + name + ": unsupported activation " + Global::intToString(activation));
  return (uint32_t)activation;
}

// Context --------------------------------------------------------------------------------------------------------------

struct Model;

// A device together with how we use it
struct DeviceContext {
  std::unique_ptr<VulkanDevice> device;
  bool useFP16;
  bool useCoopMat;
  bool useCoopMat2;

  // Weights are shared by all the handles for the same net
  std::mutex cachedModelsMutex;
  std::map<string, std::weak_ptr<const Model>> cachedModels;

  DeviceContext(const VulkanDeviceInfo& info, enabled_t useFP16Mode, bool allowCoopMat) {
    if(useFP16Mode == enabled_t::True && !info.supportsFP16)
      throw StringError("Vulkan backend: FP16 was requested but " + info.name + " doesn't support it");
    useFP16 = info.supportsFP16 && useFP16Mode != enabled_t::False;
    useCoopMat = useFP16 && allowCoopMat && info.supportsCoopMat;
    useCoopMat2 = useCoopMat && info.supportsCoopMat2;
    device = std::make_unique<VulkanDevice>(info);
  }
};

struct ComputeContext {
  const int nnXLen;
  const int nnYLen;

  const VulkanInstance& instance;
  // By actual index, i.e. not -1
  std::map<int, std::unique_ptr<DeviceContext>> devices;

  ComputeContext(const vector<int>& gpuIdxs, int nnX, int nnY, enabled_t useFP16Mode, bool allowCoopMat)
    : nnXLen(nnX),
      nnYLen(nnY),
      instance(getSharedInstance())
  {
    for(int gpuIdx: gpuIdxs) {
      const VulkanDeviceInfo& info = instance.getDeviceInfo(gpuIdx);
      if(devices.find(info.gpuIdx) == devices.end())
        devices[info.gpuIdx] = std::make_unique<DeviceContext>(info, useFP16Mode, allowCoopMat);
    }
  }

  DeviceContext* getDevice(int gpuIdx) const {
    auto iter = devices.find(instance.getDeviceInfo(gpuIdx).gpuIdx);
    testAssert(iter != devices.end());
    return iter->second.get();
  }

  ComputeContext() = delete;
  ComputeContext(const ComputeContext&) = delete;
  ComputeContext& operator=(const ComputeContext&) = delete;
};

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
  (void)homeDataDirOverride;
  (void)loadedModel;
  if(gpuIdxs.size() <= 0)
    throw StringError("NeuralNet::createComputeContext - specified no gpus to use");

  const bool allowCoopMat = cfg.contains("vulkanUseCooperativeMatrix") ? cfg.getBool("vulkanUseCooperativeMatrix") : true;
  ComputeContext* context = new ComputeContext(gpuIdxs, nnXLen, nnYLen, useFP16Mode, allowCoopMat);
  if(logger != NULL) {
    for(const VulkanDeviceInfo& info: context->instance.deviceInfos) {
      logger->write(
        "Found Vulkan Device " + Global::intToString(info.gpuIdx) + ": " + info.name + " (" + info.driverDesc + ")" +
        (info.unusableReason.empty() ? "" : " UNUSABLE, " + info.unusableReason)
      );
    }
    for(const auto& iter: context->devices)
      logger->write("Using Vulkan Device " + Global::intToString(iter.first) + ": " + iter.second->device->info.name);
  }
  return context;
}

void NeuralNet::freeComputeContext(ComputeContext* computeContext) {
  delete computeContext;
}

// Graph ----------------------------------------------------------------------------------------------------------------

// Values for the whole batch, either spatial or not
struct Tensor {
  const VulkanBuffer* buffer;
  int numChannels;
  // Number of elements per row, >= numChannels. Always the same as numChannels for nonspatial tensors.
  int stride;
};

// Everything that building the program of one ComputeHandle needs: The memory for tensors and the program itself.
struct Graph {
  const DeviceContext* const context;
  VulkanDevice* const device;
  const int nnXLen;
  const int nnYLen;
  const int xyLen;
  const int maxBatchSize;
  // False if all boards are known to be nnXLen x nnYLen
  const bool useMask;

  VulkanArena arena;
  VulkanArena hostArena;
  VulkanProgram program;

  // Bound wherever a shader doesn't actually use a binding
  const VulkanBuffer* unused;
  // FP32, [row]
  const VulkanBuffer* mask;
  // FP32, [board]
  const VulkanBuffer* maskSum;

  // Spatial tensors that aren't in use any more, by stride
  std::map<int, vector<const VulkanBuffer*>> freeSpatial;

  Graph(const DeviceContext* ctx, int nnX, int nnY, int maxBatch, bool mk)
    : context(ctx),
      device(ctx->device.get()),
      nnXLen(nnX),
      nnYLen(nnY),
      xyLen(nnX*nnY),
      maxBatchSize(maxBatch),
      useMask(mk),
      arena(device,false),
      hostArena(device,true),
      program(device,xyLen)
  {
    unused = arena.allocate(16);
    mask = allocateFloats(xyLen);
    maskSum = allocateFloats(1);
  }

  const VulkanBuffer* allocateFloats(int numPerBoard) {
    return arena.allocate((size_t)numPerBoard * maxBatchSize * sizeof(float));
  }
  // Spatial tensors and the like are REAL, see common.glsl. There are some extra rows because gemm_coop.comp reads and writes
  // whole cooperative matrices.
  const VulkanBuffer* allocateRows(int stride) {
    const size_t numRows = (size_t)maxBatchSize * xyLen + MAX_COOPERATIVE_MATRIX_ROWS;
    return arena.allocate(numRows * stride * (context->useFP16 ? sizeof(half_t) : sizeof(float)));
  }
  // See ROW_SCALE_STRIDE in common.glsl
  const VulkanBuffer* allocateRowScale() {
    return allocateRows(16);
  }
  Tensor allocateNonSpatial(int numChannels) {
    return Tensor{allocateFloats(numChannels), numChannels, numChannels};
  }

  Tensor allocateSpatial(int numChannels) {
    const int stride = padChannels(numChannels);
    vector<const VulkanBuffer*>& available = freeSpatial[stride];
    if(!available.empty()) {
      const VulkanBuffer* buffer = available.back();
      available.pop_back();
      return Tensor{buffer, numChannels, stride};
    }
    return Tensor{allocateRows(stride), numChannels, stride};
  }
  // Makes the memory of a tensor available for other tensors. This creates dependencies between dispatches that could otherwise
  // run concurrently, so it only makes sense within the trunk where that's never the case.
  void release(const Tensor& tensor) {
    freeSpatial[tensor.stride].push_back(tensor.buffer);
  }

  const VulkanPipeline* getPipeline(const VulkanShaders::ShaderPair& shader, const vector<uint32_t>& specialization) const {
    return device->getPipeline(shader.get(context->useFP16), specialization, 0);
  }
};

// What layers need to upload their weights when constructed
struct WeightUploader {
  const DeviceContext* const context;
  const int nnXLen;
  const int nnYLen;
  VulkanArena arena;

  WeightUploader(const DeviceContext* ctx, int nnX, int nnY)
    : context(ctx),
      nnXLen(nnX),
      nnYLen(nnY),
      arena(ctx->device.get(),false)
  {}

  const VulkanBuffer* uploadFloat(const vector<float>& data) {
    return arena.allocateFilled(data.data(), data.size() * sizeof(float));
  }
  // In the precision that spatial tensors have
  const VulkanBuffer* uploadReal(const vector<float>& data) {
    if(!context->useFP16)
      return uploadFloat(data);
    vector<half_t> dataHalf(data.size());
    for(size_t i = 0; i < data.size(); i++)
      dataHalf[i] = half_float::half_cast<half_t>(data[i]);
    return arena.allocateFilled(dataHalf.data(), dataHalf.size() * sizeof(half_t));
  }
};

// Layers ---------------------------------------------------------------------------------------------------------------

// Each layer uploads its weights when constructed, and adds its dispatches to the program of a graph when applied.

// Multiplies every row of a spatial tensor with a matrix, or a neighborhood of rows for convolutions. This is nearly all the work.
// Can optionally fuse things that come before or after, so that there are fewer dispatches and less goes through memory.
struct GemmLayer {
  struct Params {
    int convYSize = 1;
    int convXSize = 1;
    int dilationY = 1;
    int dilationX = 1;
    int inChannels = 0;
    int outChannels = 0;
    // D = silu(A * W[first outChannels columns]) * (A * W[last outChannels columns])
    bool swiGLU = false;
    // Apply the rotary embedding to the first this many heads of ropeHeadDim channels
    int numRopeHeads = 0;
    int ropeHeadDim = 0;
    int numRopeTableHeads = 0;
    const VulkanBuffer* ropeTable = NULL;
  };

  // How gemm_coop.comp divides the work, see there
  struct Tiling {
    int tm;
    int tn;
    int sm;
    int sn;
    int bk;
  };

  const string name;
  const Params params;
  const bool useCoopMat;
  Tiling tiling;
  // W is stored as [numTiles][inner dimension][tileCols]
  int tileRows;
  int tileCols;
  int numTiles;
  const VulkanBuffer* weights;

  GemmLayer() = delete;
  GemmLayer(const GemmLayer&) = delete;
  GemmLayer& operator=(const GemmLayer&) = delete;

  // The matrix is [convYSize][convXSize][inChannels][outChannels, or twice that for swiGLU]
  GemmLayer(WeightUploader& uploader, const string& nm, const Params& prms, const vector<float>& matrix)
    : name(nm),
      params(prms),
      useCoopMat(uploader.context->useCoopMat)
  {
    // The unit in which SwiGLU alternates between the columns of the two matrices
    int groupCols;
    if(useCoopMat) {
      const VulkanDeviceInfo& info = uploader.context->device->info;
      // Measured on an Ada GPU. Tiles with fewer columns balance better for matrices with few of them, but the steps
      // that get fused need the columns of a subgroup to be a multiple of something.
      const bool needsEvenTiles = params.swiGLU || params.numRopeHeads > 0 || padChannels(params.outChannels) % 96 != 0;
      tiling = {64 / (int)info.coopM, (needsEvenTiles ? 64 : 48) / (int)info.coopN, 2, 2, 32};
      tileRows = tiling.tm * tiling.sm * info.coopM;
      groupCols = tiling.tn * info.coopN;
      tileCols = tiling.sn * groupCols;
    }
    else {
      // ROWS in gemm.comp
      tileRows = 8;
      tileCols = 8;
      groupCols = 8;
    }

    const int inStride = padChannels(params.inChannels);
    const int innerDim = params.convYSize * params.convXSize * inStride;
    const int numCols = params.outChannels * (params.swiGLU ? 2 : 1);
    // Include all padding channels so that they are zero and not undefined
    const int numPaddedCols = padChannels(params.outChannels) * (params.swiGLU ? 2 : 1);
    numTiles = roundUpToMultiple(numPaddedCols, tileCols) / tileCols;

    testAssert(matrix.size() == (size_t)params.convYSize * params.convXSize * params.inChannels * numCols);

    vector<float> packed((size_t)numTiles * innerDim * tileCols, 0.0f);
    for(int col = 0; col < numTiles * tileCols; col++) {
      int srcCol = col;
      if(params.swiGLU) {
        const int posInGroup = col % groupCols;
        const bool isGate = posInGroup >= groupCols/2;
        const int outCol = col / groupCols * (groupCols/2) + posInGroup % (groupCols/2);
        srcCol = outCol >= params.outChannels ? numCols : isGate ? params.outChannels + outCol : outCol;
      }
      if(srcCol >= numCols)
        continue;
      for(int pos = 0; pos < params.convYSize * params.convXSize; pos++) {
        for(int c = 0; c < params.inChannels; c++) {
          packed[((size_t)(col / tileCols) * innerDim + pos * inStride + c) * tileCols + col % tileCols] =
            matrix[((size_t)pos * params.inChannels + c) * numCols + srcCol];
        }
      }
    }
    weights = uploader.uploadReal(packed);
  }

  // If accumulate, then adds to the output rather than overwriting it.
  // If rowScale is not NULL, then multiplies every row with its scale from there.
  void apply(Graph& graph, const Tensor& in, const Tensor& out, bool accumulate, const VulkanBuffer* rowScale) const {
    testAssert(in.numChannels == params.inChannels && out.numChannels == params.outChannels);
    testAssert(rowScale == NULL || (params.convYSize == 1 && params.convXSize == 1));
    const uint32_t flags = (rowScale != NULL ? 1 : 0) | (accumulate ? 2 : 0) | (params.swiGLU ? 4 : 0);
    vector<uint32_t> specialization = {
      0,
      (uint32_t)(params.convYSize * params.convXSize * in.stride),
      (uint32_t)in.stride,
      (uint32_t)out.stride,
      flags,
      (uint32_t)graph.nnXLen,
      (uint32_t)graph.nnYLen,
      (uint32_t)params.convXSize,
      (uint32_t)params.convYSize,
      (uint32_t)params.dilationX,
      (uint32_t)params.dilationY,
    };
    vector<const VulkanBuffer*> bindings = {in.buffer, weights, out.buffer, rowScale != NULL ? rowScale : graph.unused};

    const VulkanPipeline* pipeline;
    bool needsRope = params.numRopeHeads > 0;
    if(useCoopMat) {
      const VulkanDeviceInfo& info = graph.device->info;
      const int ropeHalfCols = params.ropeHeadDim / 2;
      const bool canFuseRope = needsRope && ropeHalfCols % info.coopN == 0 && (tiling.tn * info.coopN) % params.ropeHeadDim == 0;
      specialization[0] = tiling.sm * tiling.sn * info.coopSubgroupSize;
      for(uint32_t value: {
        info.coopM, info.coopN, info.coopK,
        (uint32_t)tiling.tm, (uint32_t)tiling.tn, (uint32_t)tiling.sm, (uint32_t)tiling.sn, (uint32_t)tiling.bk,
        canFuseRope ? (uint32_t)ropeHalfCols / info.coopN : 0,
        (uint32_t)params.numRopeHeads,
        (uint32_t)std::max(params.numRopeTableHeads, 1)
      })
        specialization.push_back(value);
      bindings.push_back(canFuseRope ? params.ropeTable : graph.unused);
      pipeline = graph.device->getPipeline(VulkanShaders::gemm_coop, specialization, info.coopSubgroupSize);
      needsRope = needsRope && !canFuseRope;
    }
    else {
      pipeline = graph.getPipeline(VulkanShaders::gemm, specialization);
    }

    if(useCoopMat)
      graph.program.addDispatch(name, pipeline, bindings, {out.buffer}, {perBoard(graph.xyLen,tileRows), fixed(numTiles,1), fixed(1,1)});
    else
      graph.program.addDispatch(name, pipeline, bindings, {out.buffer}, {perBoard(graph.xyLen,tileRows*8), fixed(numTiles,4), fixed(1,1)});

    if(needsRope) {
      graph.program.addDispatch(
        "rope",
        graph.getPipeline(VulkanShaders::rope, {
          (uint32_t)out.stride, (uint32_t)params.ropeHeadDim, (uint32_t)params.numRopeHeads, (uint32_t)params.numRopeTableHeads,
          (uint32_t)graph.xyLen, (uint32_t)(graph.xyLen + MAX_COOPERATIVE_MATRIX_ROWS)
        }),
        {out.buffer, params.ropeTable}, {out.buffer},
        {fixed(params.numRopeHeads * params.ropeHeadDim / 8, 8), perBoard(graph.xyLen,8), fixed(1,1)}
      );
    }
  }

};

static GemmLayer makeConvLayer(WeightUploader& uploader, const ConvLayerDesc& desc) {
  testAssert(desc.convXSize % 2 == 1 && desc.convYSize % 2 == 1);
  GemmLayer::Params params;
  params.convYSize = desc.convYSize;
  params.convXSize = desc.convXSize;
  params.dilationY = desc.dilationY;
  params.dilationX = desc.dilationX;
  params.inChannels = desc.inChannels;
  params.outChannels = desc.outChannels;
  // Transpose from [outChannels][inChannels][y][x]
  const int filterSize = desc.convYSize * desc.convXSize;
  vector<float> matrix(desc.weights.size());
  for(int oc = 0; oc < desc.outChannels; oc++)
    for(int ic = 0; ic < desc.inChannels; ic++)
      for(int pos = 0; pos < filterSize; pos++)
        matrix[((size_t)pos * desc.inChannels + ic) * desc.outChannels + oc] =
          desc.weights[((size_t)oc * desc.inChannels + ic) * filterSize + pos];
  const string name = "conv" + Global::intToString(desc.convYSize) + "x" + Global::intToString(desc.convXSize);
  return GemmLayer(uploader, name, params, matrix);
}

// Convolution with very few output channels and with FP32 output
struct OutputConvLayer {
  const int convYSize;
  const int convXSize;
  const int dilationY;
  const int dilationX;
  const int inChannels;
  const int outChannels;
  const VulkanBuffer* weights;

  OutputConvLayer() = delete;
  OutputConvLayer(const OutputConvLayer&) = delete;
  OutputConvLayer& operator=(const OutputConvLayer&) = delete;

  OutputConvLayer(WeightUploader& uploader, const ConvLayerDesc& desc)
    : convYSize(desc.convYSize),
      convXSize(desc.convXSize),
      dilationY(desc.dilationY),
      dilationX(desc.dilationX),
      inChannels(desc.inChannels),
      outChannels(desc.outChannels)
  {
    const int inStride = padChannels(inChannels);
    vector<float> packed((size_t)outChannels * convYSize * convXSize * inStride, 0.0f);
    for(int oc = 0; oc < outChannels; oc++)
      for(int y = 0; y < convYSize; y++)
        for(int x = 0; x < convXSize; x++)
          for(int ic = 0; ic < inChannels; ic++)
            packed[(((size_t)oc * convYSize + y) * convXSize + x) * inStride + ic] =
              desc.weights[(((size_t)oc * inChannels + ic) * convYSize + y) * convXSize + x];
    weights = uploader.uploadFloat(packed);
  }

  // out is [row][outChannels]
  void apply(Graph& graph, const Tensor& in, const VulkanBuffer* out) const {
    testAssert(in.numChannels == inChannels);
    const VulkanPipeline* pipeline = graph.getPipeline(VulkanShaders::outputconv, {
      (uint32_t)outChannels, (uint32_t)(convYSize * convXSize * in.stride), (uint32_t)in.stride, 0, 0,
      (uint32_t)graph.nnXLen, (uint32_t)graph.nnYLen, (uint32_t)convXSize, (uint32_t)convYSize, (uint32_t)dilationX, (uint32_t)dilationY
    });
    graph.program.addDispatch(
      "output conv", pipeline, {in.buffer, weights, out}, {out},
      {perBoard(graph.xyLen,64), fixed(outChannels,1), fixed(1,1)}
    );
  }
};

// Scale, bias and activation per channel. Also zeroes whatever is masked.
struct NormActLayer {
  const int numChannels;
  const uint32_t activation;
  const VulkanBuffer* scaleBias;

  NormActLayer() = delete;
  NormActLayer(const NormActLayer&) = delete;
  NormActLayer& operator=(const NormActLayer&) = delete;

  NormActLayer(WeightUploader& uploader, const string& name, const vector<float>& scale, const vector<float>& bias, int act)
    : numChannels((int)scale.size()),
      activation(checkActivation(name,act))
  {
    testAssert(bias.size() == scale.size());
    vector<float> packed(padChannels(numChannels) * 2, 0.0f);
    for(int c = 0; c < numChannels; c++) {
      packed[c/4*8 + c%4] = scale[c];
      packed[c/4*8 + c%4 + 4] = bias[c];
    }
    scaleBias = uploader.uploadFloat(packed);
  }

  NormActLayer(WeightUploader& uploader, const BatchNormLayerDesc& desc, const ActivationLayerDesc& actDesc)
    : NormActLayer(uploader, desc.name, desc.mergedScale, desc.mergedBias, actDesc.activation)
  {}

  // in and out may be the same. If rowScale is not NULL, then multiplies every row with its scale from there first.
  void apply(Graph& graph, const Tensor& in, const Tensor& out, const VulkanBuffer* rowScale = NULL) const {
    testAssert(in.numChannels == numChannels && out.numChannels == numChannels);
    const VulkanPipeline* pipeline = graph.getPipeline(VulkanShaders::norm, {
      (uint32_t)in.stride, activation, (uint32_t)graph.useMask, (uint32_t)(rowScale != NULL)
    });
    graph.program.addDispatch(
      "norm", pipeline, {in.buffer, out.buffer, scaleBias, graph.mask, rowScale != NULL ? rowScale : graph.unused}, {out.buffer},
      {fixed(in.stride,4*32), perBoard(graph.xyLen,4), fixed(1,1)}
    );
  }
};

// Computes what to multiply each row with for RMSNorm, excluding the scale per channel
struct RMSNormScaleLayer {
  const int numChannels;
  const float epsilon;
  const bool spatial;

  const VulkanBuffer* apply(Graph& graph, const Tensor& in) const {
    testAssert(in.numChannels == numChannels);
    const VulkanBuffer* rowScale = graph.allocateRowScale();
    const uint32_t groupSize = spatial ? 128 : 32;
    const VulkanPipeline* pipeline = graph.getPipeline(VulkanShaders::rowscale, {
      groupSize, (uint32_t)in.stride, (uint32_t)numChannels, floatBits(epsilon), (uint32_t)graph.xyLen, (uint32_t)graph.useMask, (uint32_t)spatial
    });
    graph.program.addDispatch(
      "rmsnorm scale", pipeline, {in.buffer, graph.mask, rowScale}, {rowScale},
      {spatial ? perBoard(1,1) : perBoard(graph.xyLen,groupSize), fixed(1,1), fixed(1,1)}
    );
    return rowScale;
  }
};

// Global pooling for the gpool blocks and the policy head, or for the value head
static Tensor applyGlobalPooling(Graph& graph, const Tensor& in, bool isValueHead) {
  Tensor out = graph.allocateNonSpatial(in.numChannels * 3);
  const VulkanPipeline* pipeline = graph.getPipeline(VulkanShaders::pool, {
    (uint32_t)in.stride, (uint32_t)in.numChannels, (uint32_t)graph.xyLen, (uint32_t)isValueHead, (uint32_t)graph.useMask
  });
  graph.program.addDispatch(
    "global pooling", pipeline, {in.buffer, graph.mask, graph.maskSum, out.buffer}, {out.buffer},
    {fixed(in.numChannels,4), perBoard(1,1), fixed(1,1)}
  );
  return out;
}

// Adds a nonspatial tensor to all positions of a spatial one
static void applyAddBias(Graph& graph, const Tensor& bias, const Tensor& inOut) {
  testAssert(bias.numChannels == inOut.numChannels);
  const VulkanPipeline* pipeline = graph.getPipeline(VulkanShaders::addbias, {
    (uint32_t)inOut.stride, (uint32_t)inOut.numChannels, (uint32_t)graph.xyLen
  });
  graph.program.addDispatch(
    "add bias", pipeline, {bias.buffer, inOut.buffer}, {inOut.buffer},
    {fixed(inOut.numChannels,4*32), perBoard(graph.xyLen,4), fixed(1,1)}
  );
}

// Fully connected layer with optional bias and activation for nonspatial tensors
struct MatMulLayer {
  const int inChannels;
  const int outChannels;
  const uint32_t activation;
  const VulkanBuffer* weights;
  const VulkanBuffer* bias;

  MatMulLayer() = delete;
  MatMulLayer(const MatMulLayer&) = delete;
  MatMulLayer& operator=(const MatMulLayer&) = delete;

  MatMulLayer(WeightUploader& uploader, const MatMulLayerDesc& desc, const MatBiasLayerDesc* biasDesc, const ActivationLayerDesc* actDesc)
    : inChannels(desc.inChannels),
      outChannels(desc.outChannels),
      activation(checkActivation(desc.name, actDesc != NULL ? actDesc->activation : ACTIVATION_IDENTITY))
  {
    vector<float> transposed(desc.weights.size());
    for(int ic = 0; ic < inChannels; ic++)
      for(int oc = 0; oc < outChannels; oc++)
        transposed[(size_t)oc * inChannels + ic] = desc.weights[(size_t)ic * outChannels + oc];
    weights = uploader.uploadFloat(transposed);
    testAssert(biasDesc == NULL || biasDesc->numChannels == outChannels);
    bias = uploader.uploadFloat(biasDesc != NULL ? biasDesc->weights : vector<float>(outChannels, 0.0f));
  }

  Tensor apply(Graph& graph, const Tensor& in) const {
    testAssert(in.numChannels == inChannels);
    Tensor out = graph.allocateNonSpatial(outChannels);
    const VulkanPipeline* pipeline = graph.device->getPipeline(
      VulkanShaders::matmul, {(uint32_t)inChannels, (uint32_t)outChannels, activation}, 0
    );
    graph.program.addDispatch(
      "nonspatial matmul", pipeline, {in.buffer, weights, bias, out.buffer}, {out.buffer},
      {fixed(outChannels,64), perBoard(1,1), fixed(1,1)}
    );
    return out;
  }
};

// Blocks ---------------------------------------------------------------------------------------------------------------

struct ResidualBlockIntf {
  virtual ~ResidualBlockIntf() {}
  // Modifies trunk in place
  virtual void apply(Graph& graph, const Tensor& trunk) const = 0;
};

struct NormActConv {
  const NormActLayer norm;
  const GemmLayer conv;

  NormActConv(
    WeightUploader& uploader, const BatchNormLayerDesc& normDesc, const ActivationLayerDesc& actDesc, const ConvLayerDesc& convDesc
  )
    : norm(uploader,normDesc,actDesc),
      conv(makeConvLayer(uploader,convDesc))
  {}

  void apply(Graph& graph, const Tensor& in, const Tensor& out, bool accumulate) const {
    Tensor normed = graph.allocateSpatial(in.numChannels);
    norm.apply(graph, in, normed);
    conv.apply(graph, normed, out, accumulate, NULL);
    graph.release(normed);
  }
};

struct ResidualBlock final : public ResidualBlockIntf {
  const NormActConv normActConv1;
  const NormActConv normActConv2;

  ResidualBlock(WeightUploader& uploader, const ResidualBlockDesc& desc)
    : normActConv1(uploader,desc.preBN,desc.preActivation,desc.regularConv),
      normActConv2(uploader,desc.midBN,desc.midActivation,desc.finalConv)
  {}

  void apply(Graph& graph, const Tensor& trunk) const override {
    Tensor mid = graph.allocateSpatial(normActConv1.conv.params.outChannels);
    normActConv1.apply(graph, trunk, mid, false);
    normActConv2.apply(graph, mid, trunk, true);
    graph.release(mid);
  }
};

struct GlobalPoolingResidualBlock final : public ResidualBlockIntf {
  const NormActLayer preBN;
  const GemmLayer regularConv;
  const GemmLayer gpoolConv;
  const NormActLayer gpoolBN;
  const MatMulLayer gpoolToBiasMul;
  const NormActConv normActConv2;

  GlobalPoolingResidualBlock(WeightUploader& uploader, const GlobalPoolingResidualBlockDesc& desc)
    : preBN(uploader,desc.preBN,desc.preActivation),
      regularConv(makeConvLayer(uploader,desc.regularConv)),
      gpoolConv(makeConvLayer(uploader,desc.gpoolConv)),
      gpoolBN(uploader,desc.gpoolBN,desc.gpoolActivation),
      gpoolToBiasMul(uploader,desc.gpoolToBiasMul,NULL,NULL),
      normActConv2(uploader,desc.midBN,desc.midActivation,desc.finalConv)
  {}

  void apply(Graph& graph, const Tensor& trunk) const override {
    Tensor normed = graph.allocateSpatial(trunk.numChannels);
    Tensor regular = graph.allocateSpatial(regularConv.params.outChannels);
    Tensor gpool = graph.allocateSpatial(gpoolConv.params.outChannels);
    preBN.apply(graph, trunk, normed);
    regularConv.apply(graph, normed, regular, false, NULL);
    gpoolConv.apply(graph, normed, gpool, false, NULL);
    gpoolBN.apply(graph, gpool, gpool);
    Tensor pooled = applyGlobalPooling(graph, gpool, false);
    Tensor bias = gpoolToBiasMul.apply(graph, pooled);
    applyAddBias(graph, bias, regular);
    normActConv2.apply(graph, regular, trunk, true);
    graph.release(normed);
    graph.release(regular);
    graph.release(gpool);
  }
};

struct BlockStack {
  vector<std::unique_ptr<const ResidualBlockIntf>> blocks;

  BlockStack(WeightUploader& uploader, const vector<pair<int, unique_ptr_void>>& descBlocks);

  void apply(Graph& graph, const Tensor& trunk) const {
    for(const auto& block: blocks)
      block->apply(graph, trunk);
  }
};

struct NestedBottleneckResidualBlock final : public ResidualBlockIntf {
  const NormActConv normActConv1;
  const BlockStack blocks;
  const NormActConv normActConv2;

  NestedBottleneckResidualBlock(WeightUploader& uploader, const NestedBottleneckResidualBlockDesc& desc)
    : normActConv1(uploader,desc.preBN,desc.preActivation,desc.preConv),
      blocks(uploader,desc.blocks),
      normActConv2(uploader,desc.postBN,desc.postActivation,desc.postConv)
  {}

  void apply(Graph& graph, const Tensor& trunk) const override {
    Tensor mid = graph.allocateSpatial(normActConv1.conv.params.outChannels);
    normActConv1.apply(graph, trunk, mid, false);
    blocks.apply(graph, mid);
    normActConv2.apply(graph, mid, trunk, true);
    graph.release(mid);
  }
};

// The normalization before the projections consists of a scale per row and a scale per channel. The first one needs a separate pass
// over the input, but applying it is fused with the matrix multiplication, and the second one is folded into its weights.
struct TransformerAttentionBlock final : public ResidualBlockIntf {
  const string name;
  const int numHeads;
  const int numKVHeads;
  // Channels per head
  const int qHeadDim;
  const int vHeadDim;
  // The same, but padded for the shaders
  const int qHeadStride;
  const int vHeadStride;

  const RMSNormScaleLayer preLN;
  const VulkanBuffer* ropeTable;
  std::unique_ptr<const GemmLayer> qkvProj;
  std::unique_ptr<const GemmLayer> outProj;

  // RoPE rotates pairs of adjacent channels of each head of Q and K. It's much easier to apply if each head instead has the first
  // elements of all the pairs in its first half, followed by the second elements of all the pairs in its second half. Since only
  // dot products between Q and K matter, we're free to reorder the channels within a head so long as we do the same to both, and
  // to pad the halves with zeros. So this is done up front to the weights of the projections, making it free at runtime.
  TransformerAttentionBlock(WeightUploader& uploader, const TransformerAttentionDesc& desc)
    : name(desc.name),
      numHeads(desc.numHeads),
      numKVHeads(desc.numKVHeads),
      qHeadDim(desc.qHeadDim),
      vHeadDim(desc.vHeadDim),
      qHeadStride(roundUpToMultiple(desc.qHeadDim, uploader.context->useCoopMat ? 32 : 8)),
      vHeadStride(roundUpToMultiple(desc.vHeadDim, uploader.context->useCoopMat ? 16 : 4)),
      preLN({desc.preLN.numChannels, desc.preLN.epsilon, false}),
      ropeTable(NULL)
  {
    testAssert(numHeads % numKVHeads == 0);
    testAssert(!desc.useRope || qHeadDim % 2 == 0);
    const int inChannels = desc.qProj.inChannels;
    testAssert(preLN.numChannels == inChannels && desc.outProj.outChannels == inChannels);

    GemmLayer::Params params;
    params.inChannels = inChannels;
    params.outChannels = (numHeads + numKVHeads) * qHeadStride + numKVHeads * vHeadStride;
    if(desc.useRope) {
      params.numRopeHeads = numHeads + numKVHeads;
      params.ropeHeadDim = qHeadStride;
      ropeTable = uploadRopeTable(uploader, desc, params.numRopeTableHeads);
      params.ropeTable = ropeTable;
    }
    vector<float> qkvMatrix((size_t)inChannels * params.outChannels, 0.0f);
    auto copyColumn = [&](const MatMulLayerDesc& proj, int srcCol, int destCol) {
      for(int ic = 0; ic < inChannels; ic++)
        qkvMatrix[(size_t)ic * params.outChannels + destCol] = desc.preLN.weight[ic] * proj.weights[(size_t)ic * proj.outChannels + srcCol];
    };
    for(int h = 0; h < numHeads + numKVHeads; h++) {
      const MatMulLayerDesc& proj = h < numHeads ? desc.qProj : desc.kProj;
      const int srcHead = h < numHeads ? h : h - numHeads;
      for(int c = 0; c < qHeadDim; c++) {
        const int destC = !desc.useRope ? c : c % 2 == 0 ? c / 2 : qHeadStride / 2 + c / 2;
        copyColumn(proj, srcHead * qHeadDim + c, h * qHeadStride + destC);
      }
    }
    for(int h = 0; h < numKVHeads; h++)
      for(int c = 0; c < vHeadDim; c++)
        copyColumn(desc.vProj, h * vHeadDim + c, (numHeads + numKVHeads) * qHeadStride + h * vHeadStride + c);
    qkvProj = std::make_unique<GemmLayer>(uploader, "attention qkv", params, qkvMatrix);

    GemmLayer::Params outParams;
    outParams.inChannels = numHeads * vHeadStride;
    outParams.outChannels = inChannels;
    vector<float> outMatrix((size_t)outParams.inChannels * inChannels, 0.0f);
    for(int h = 0; h < numHeads; h++)
      for(int c = 0; c < vHeadDim; c++)
        for(int oc = 0; oc < inChannels; oc++)
          outMatrix[(size_t)(h * vHeadStride + c) * inChannels + oc] = desc.outProj.weights[(size_t)(h * vHeadDim + c) * inChannels + oc];
    outProj = std::make_unique<GemmLayer>(uploader, "attention out", outParams, outMatrix);
  }

  // Cosines and sines as [table head][row][half][pair]. The table of a head of Q or K is at the number of the head modulo numTableHeads.
  const VulkanBuffer* uploadRopeTable(
    WeightUploader& uploader, const TransformerAttentionDesc& desc, int& numTableHeads
  ) const {
    const int xyLen = uploader.nnXLen * uploader.nnYLen;
    const int numPairs = qHeadDim / 2;
    const int half = qHeadStride / 2;
    const int numRows = xyLen + MAX_COOPERATIVE_MATRIX_ROWS;
    vector<float> cosTable;
    vector<float> sinTable;
    desc.computeRopeCosSin(uploader.nnXLen, uploader.nnYLen, xyLen, cosTable, sinTable);
    numTableHeads = !desc.learnableRope ? 1 : numHeads == numKVHeads ? numHeads : numHeads + numKVHeads;
    vector<float> table((size_t)numTableHeads * numRows * qHeadStride, 0.0f);
    for(int h = 0; h < numTableHeads; h++) {
      const int kvHead = !desc.learnableRope ? 0 : h < numHeads ? h * numKVHeads / numHeads : h - numHeads;
      for(int row = 0; row < numRows; row++) {
        float* dest = table.data() + ((size_t)h * numRows + row) * qHeadStride;
        for(int p = 0; p < numPairs; p++) {
          const size_t srcIdx = ((size_t)kvHead * numPairs + p) * xyLen + row % xyLen;
          dest[p] = cosTable[srcIdx];
          dest[half + p] = sinTable[srcIdx];
        }
      }
    }
    return uploader.uploadReal(table);
  }

  void apply(Graph& graph, const Tensor& trunk) const override {
    Tensor qkv = graph.allocateSpatial(qkvProj->params.outChannels);
    Tensor attentionOut = graph.allocateSpatial(outProj->params.inChannels);
    const VulkanBuffer* rowScale = preLN.apply(graph, trunk);
    qkvProj->apply(graph, trunk, qkv, false, rowScale);
    applyAttention(graph, qkv, attentionOut);
    outProj->apply(graph, attentionOut, trunk, true, NULL);
    graph.release(qkv);
    graph.release(attentionOut);
  }

  void applyAttention(Graph& graph, const Tensor& qkv, const Tensor& out) const {
    vector<uint32_t> specialization = {
      0, (uint32_t)graph.xyLen, (uint32_t)qHeadStride, (uint32_t)vHeadStride, (uint32_t)numHeads, (uint32_t)numKVHeads,
      (uint32_t)qkv.stride, (uint32_t)out.stride, (uint32_t)graph.useMask, floatBits(1.0f / sqrtf((float)qHeadDim))
    };
    const VulkanPipeline* pipeline = NULL;
    uint32_t queriesPerGroup = 0;
#ifndef VULKAN_NO_COOPMAT2_SHADERS
    const VkPhysicalDeviceLimits& limits = graph.device->info.properties.limits;
    const uint32_t subgroupSize = graph.device->info.coopSubgroupSize;
    const uint32_t numSubgroups = 8;
    const uint32_t queriesPerSubgroup = 16;
    // Smaller tiles if the heads are so large that the shared memory of the shader wouldn't fit
    uint32_t keysPerTile = 64;
    while(keysPerTile >= 16 && 2 * keysPerTile * (2 * (qHeadStride + vHeadStride + 16) + 2) > limits.maxComputeSharedMemorySize)
      keysPerTile /= 2;
    if(
      graph.context->useCoopMat2 && keysPerTile >= 16 &&
      numSubgroups * subgroupSize <= std::min(limits.maxComputeWorkGroupInvocations, limits.maxComputeWorkGroupSize[0])
    ) {
      specialization[0] = numSubgroups * subgroupSize;
      specialization.push_back(queriesPerSubgroup);
      specialization.push_back(keysPerTile);
      float weightScale = 1.0f;
      while(weightScale * graph.xyLen > 64.0f)
        weightScale *= 0.5f;
      specialization.push_back(floatBits(weightScale));
      queriesPerGroup = numSubgroups * queriesPerSubgroup;
      pipeline = graph.device->getPipeline(VulkanShaders::attention_coop, specialization, subgroupSize);
    }
#endif
    if(pipeline == NULL) {
      const uint32_t groupSize = 32;
      queriesPerGroup = groupSize * 4; // ROWS in attention.comp
      specialization[0] = groupSize;
      pipeline = graph.getPipeline(VulkanShaders::attention, specialization);
    }
    graph.program.addDispatch(
      "attention", pipeline, {qkv.buffer, graph.mask, out.buffer}, {out.buffer},
      {fixed(graph.xyLen,queriesPerGroup), fixed(numHeads,1), perBoard(1,1)}
    );
  }
};

struct TransformerFFNBlock final : public ResidualBlockIntf {
  const RMSNormScaleLayer preLN;
  std::unique_ptr<const GemmLayer> linear1AndGate;
  std::unique_ptr<const GemmLayer> linear2;

  TransformerFFNBlock(WeightUploader& uploader, const TransformerFFNDesc& desc)
    : preLN({desc.preLN.numChannels, desc.preLN.epsilon, false})
  {
    if(!desc.useSwiGLU)
      throw StringError("Non-SwiGLU transformer FFN is not yet supported in Vulkan backend");
    GemmLayer::Params params;
    params.inChannels = desc.numChannels;
    params.outChannels = desc.ffnChannels;
    params.swiGLU = true;
    vector<float> matrix((size_t)desc.numChannels * desc.ffnChannels * 2);
    for(int ic = 0; ic < desc.numChannels; ic++) {
      for(int oc = 0; oc < desc.ffnChannels; oc++) {
        float* dest = matrix.data() + (size_t)ic * desc.ffnChannels * 2 + oc;
        dest[0] = desc.preLN.weight[ic] * desc.linear1.weights[(size_t)ic * desc.ffnChannels + oc];
        dest[desc.ffnChannels] = desc.preLN.weight[ic] * desc.linearGate.weights[(size_t)ic * desc.ffnChannels + oc];
      }
    }
    linear1AndGate = std::make_unique<GemmLayer>(uploader, "ffn in", params, matrix);

    GemmLayer::Params params2;
    params2.inChannels = desc.ffnChannels;
    params2.outChannels = desc.numChannels;
    linear2 = std::make_unique<GemmLayer>(uploader, "ffn out", params2, desc.linear2.weights);
  }

  void apply(Graph& graph, const Tensor& trunk) const override {
    Tensor hidden = graph.allocateSpatial(linear1AndGate->params.outChannels);
    const VulkanBuffer* rowScale = preLN.apply(graph, trunk);
    linear1AndGate->apply(graph, trunk, hidden, false, rowScale);
    // The scale of masked positions is zero, so no need to mask again.
    linear2->apply(graph, hidden, trunk, true, NULL);
    graph.release(hidden);
  }
};

BlockStack::BlockStack(WeightUploader& uploader, const vector<pair<int, unique_ptr_void>>& descBlocks) {
  for(const auto& descBlock: descBlocks) {
    const void* desc = descBlock.second.get();
    if(descBlock.first == ORDINARY_BLOCK_KIND)
      blocks.push_back(std::make_unique<ResidualBlock>(uploader, *(const ResidualBlockDesc*)desc));
    else if(descBlock.first == GLOBAL_POOLING_BLOCK_KIND)
      blocks.push_back(std::make_unique<GlobalPoolingResidualBlock>(uploader, *(const GlobalPoolingResidualBlockDesc*)desc));
    else if(descBlock.first == NESTED_BOTTLENECK_BLOCK_KIND)
      blocks.push_back(std::make_unique<NestedBottleneckResidualBlock>(uploader, *(const NestedBottleneckResidualBlockDesc*)desc));
    else if(descBlock.first == TRANSFORMER_ATTENTION_BLOCK_KIND)
      blocks.push_back(std::make_unique<TransformerAttentionBlock>(uploader, *(const TransformerAttentionDesc*)desc));
    else if(descBlock.first == TRANSFORMER_FFN_BLOCK_KIND)
      blocks.push_back(std::make_unique<TransformerFFNBlock>(uploader, *(const TransformerFFNDesc*)desc));
    else
      ASSERT_UNREACHABLE;
  }
}

// Model ----------------------------------------------------------------------------------------------------------------

struct SGFMetadataEncoder {
  const MatMulLayer mul1;
  const MatMulLayer mul2;
  const MatMulLayer mul3;

  SGFMetadataEncoder(WeightUploader& uploader, const SGFMetadataEncoderDesc& desc)
    : mul1(uploader,desc.mul1,&desc.bias1,&desc.act1),
      mul2(uploader,desc.mul2,&desc.bias2,&desc.act2),
      mul3(uploader,desc.mul3,NULL,NULL)
  {}

  Tensor apply(Graph& graph, const Tensor& inputMeta) const {
    return mul3.apply(graph, mul2.apply(graph, mul1.apply(graph, inputMeta)));
  }
};

struct Trunk {
  const GemmLayer initialConv;
  const MatMulLayer initialMatMul;
  std::unique_ptr<const SGFMetadataEncoder> sgfMetadataEncoder;
  const BlockStack blocks;
  std::unique_ptr<const RMSNormScaleLayer> trunkTipRMSNorm;
  std::unique_ptr<const NormActLayer> trunkTipNorm;

  Trunk(WeightUploader& uploader, const TrunkDesc& desc)
    : initialConv(makeConvLayer(uploader,desc.initialConv)),
      initialMatMul(uploader,desc.initialMatMul,NULL,NULL),
      blocks(uploader,desc.blocks)
  {
    if(desc.metaEncoderVersion > 0)
      sgfMetadataEncoder = std::make_unique<SGFMetadataEncoder>(uploader, desc.sgfMetadataEncoder);
    if(desc.trunkNormKind == TRUNK_NORM_KIND_STANDARD) {
      trunkTipNorm = std::make_unique<NormActLayer>(uploader, desc.trunkTipBN, desc.trunkTipActivation);
    }
    else {
      const RMSNormLayerDesc& rmsNorm = desc.trunkTipRMSNorm;
      trunkTipRMSNorm.reset(new RMSNormScaleLayer{rmsNorm.numChannels, rmsNorm.epsilon, rmsNorm.spatial});
      trunkTipNorm = std::make_unique<NormActLayer>(uploader, rmsNorm.name, rmsNorm.gamma, rmsNorm.beta, desc.trunkTipActivation.activation);
    }
  }

  Tensor apply(Graph& graph, const Tensor& input, const Tensor& inputGlobal, const Tensor* inputMeta) const {
    Tensor trunk = graph.allocateSpatial(initialConv.params.outChannels);
    initialConv.apply(graph, input, trunk, false, NULL);
    applyAddBias(graph, initialMatMul.apply(graph, inputGlobal), trunk);
    testAssert((sgfMetadataEncoder != nullptr) == (inputMeta != NULL));
    if(sgfMetadataEncoder != nullptr)
      applyAddBias(graph, sgfMetadataEncoder->apply(graph, *inputMeta), trunk);

    blocks.apply(graph, trunk);

    const VulkanBuffer* rowScale = trunkTipRMSNorm != nullptr ? trunkTipRMSNorm->apply(graph, trunk) : NULL;
    trunkTipNorm->apply(graph, trunk, trunk, rowScale);
    return trunk;
  }
};

struct PolicyHead {
  const GemmLayer p1Conv;
  const GemmLayer g1Conv;
  const NormActLayer g1BN;
  const MatMulLayer gpoolToBiasMul;
  const NormActLayer p1BN;
  const OutputConvLayer p2Conv;
  std::unique_ptr<const MatMulLayer> gpoolToPassMul;
  // Only since model version 15
  std::unique_ptr<const MatMulLayer> gpoolToPassMul2;

  PolicyHead(WeightUploader& uploader, const PolicyHeadDesc& desc)
    : p1Conv(makeConvLayer(uploader,desc.p1Conv)),
      g1Conv(makeConvLayer(uploader,desc.g1Conv)),
      g1BN(uploader,desc.g1BN,desc.g1Activation),
      gpoolToBiasMul(uploader,desc.gpoolToBiasMul,NULL,NULL),
      p1BN(uploader,desc.p1BN,desc.p1Activation),
      p2Conv(uploader,desc.p2Conv)
  {
    if(desc.modelVersion >= 15) {
      gpoolToPassMul = std::make_unique<MatMulLayer>(uploader, desc.gpoolToPassMul, &desc.gpoolToPassBias, &desc.passActivation);
      gpoolToPassMul2 = std::make_unique<MatMulLayer>(uploader, desc.gpoolToPassMul2, nullptr, nullptr);
    }
    else {
      gpoolToPassMul = std::make_unique<MatMulLayer>(uploader, desc.gpoolToPassMul, nullptr, nullptr);
    }
  }

  void apply(Graph& graph, const Tensor& trunk, const VulkanBuffer* policy, Tensor& policyPass) const {
    Tensor p1 = graph.allocateSpatial(p1Conv.params.outChannels);
    Tensor g1 = graph.allocateSpatial(g1Conv.params.outChannels);
    p1Conv.apply(graph, trunk, p1, false, NULL);
    g1Conv.apply(graph, trunk, g1, false, NULL);
    g1BN.apply(graph, g1, g1);
    Tensor pooled = applyGlobalPooling(graph, g1, false);
    applyAddBias(graph, gpoolToBiasMul.apply(graph, pooled), p1);
    p1BN.apply(graph, p1, p1);
    p2Conv.apply(graph, p1, policy);

    policyPass = gpoolToPassMul->apply(graph, pooled);
    if(gpoolToPassMul2 != nullptr)
      policyPass = gpoolToPassMul2->apply(graph, policyPass);
  }
};

struct ValueHead {
  const GemmLayer v1Conv;
  const NormActLayer v1BN;
  const MatMulLayer v2Mul;
  const MatMulLayer v3Mul;
  const MatMulLayer sv3Mul;
  const OutputConvLayer vOwnershipConv;

  ValueHead(WeightUploader& uploader, const ValueHeadDesc& desc)
    : v1Conv(makeConvLayer(uploader,desc.v1Conv)),
      v1BN(uploader,desc.v1BN,desc.v1Activation),
      v2Mul(uploader,desc.v2Mul,&desc.v2Bias,&desc.v2Activation),
      v3Mul(uploader,desc.v3Mul,&desc.v3Bias,NULL),
      sv3Mul(uploader,desc.sv3Mul,&desc.sv3Bias,NULL),
      vOwnershipConv(uploader,desc.vOwnershipConv)
  {}

  void apply(Graph& graph, const Tensor& trunk, Tensor& value, Tensor& scoreValue, const VulkanBuffer* ownership) const {
    Tensor v1 = graph.allocateSpatial(v1Conv.params.outChannels);
    v1Conv.apply(graph, trunk, v1, false, NULL);
    v1BN.apply(graph, v1, v1);
    Tensor v2 = v2Mul.apply(graph, applyGlobalPooling(graph, v1, true));
    value = v3Mul.apply(graph, v2);
    scoreValue = sv3Mul.apply(graph, v2);
    vOwnershipConv.apply(graph, v1, ownership);
  }
};

struct Model {
  const string name;
  const int modelVersion;
  const int numInputChannels;
  const int numInputGlobalChannels;
  const int numInputMetaChannels;
  const int numPolicyChannels;
  const int numValueChannels;
  const int numScoreValueChannels;
  const int numOwnershipChannels;

  WeightUploader uploader;
  const Trunk trunk;
  const PolicyHead policyHead;
  const ValueHead valueHead;

  Model() = delete;
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  Model(const DeviceContext* context, const ModelDesc& desc, int nnXLen, int nnYLen)
    : name(desc.name),
      modelVersion(desc.modelVersion),
      numInputChannels(desc.numInputChannels),
      numInputGlobalChannels(desc.numInputGlobalChannels),
      numInputMetaChannels(desc.numInputMetaChannels),
      numPolicyChannels(desc.numPolicyChannels),
      numValueChannels(desc.numValueChannels),
      numScoreValueChannels(desc.numScoreValueChannels),
      numOwnershipChannels(desc.numOwnershipChannels),
      uploader(context,nnXLen,nnYLen),
      trunk(uploader,desc.trunk),
      policyHead(uploader,desc.policyHead),
      valueHead(uploader,desc.valueHead)
  {}
};

// Converts the spatial input to a tensor, and fills in the mask of the graph
static Tensor applyInputConversion(Graph& graph, const VulkanBuffer* spatialInput, int numChannels, bool inputsUseNHWC) {
  Tensor out = graph.allocateSpatial(numChannels);
  const VulkanPipeline* pipeline = graph.getPipeline(VulkanShaders::convertinput, {
    (uint32_t)numChannels, (uint32_t)out.stride, (uint32_t)graph.nnXLen, (uint32_t)graph.nnYLen, (uint32_t)inputsUseNHWC
  });
  graph.program.addDispatch(
    "convert input", pipeline, {spatialInput, out.buffer, graph.mask, graph.maskSum}, {out.buffer, graph.mask, graph.maskSum},
    {perBoard(1,1), fixed(1,1), fixed(1,1)}
  );
  return out;
}

// Compute Handle -------------------------------------------------------------------------------------------------------

struct ComputeHandle {
  const int nnXLen;
  const int nnYLen;
  const int maxBatchSize;
  const bool inputsUseNHWC;
  DeviceContext* const context;
  VulkanQueue* const queue;
  std::shared_ptr<const Model> model;
  Graph graph;

  // All of these are host visible
  float* spatialInput;
  float* globalInput;
  float* metaInput;
  const float* policyResults;
  const float* policyPassResults;
  const float* valueResults;
  const float* scoreValueResults;
  const float* ownershipResults;

  ComputeHandle() = delete;
  ComputeHandle(const ComputeHandle&) = delete;
  ComputeHandle& operator=(const ComputeHandle&) = delete;

  ComputeHandle(
    const ComputeContext* computeContext, const LoadedModel* loadedModel, int maxBatch, bool requireExactNNLen, bool inputsNHWC, int gpuIdx
  )
    : nnXLen(computeContext->nnXLen),
      nnYLen(computeContext->nnYLen),
      maxBatchSize(maxBatch),
      inputsUseNHWC(inputsNHWC),
      context(computeContext->getDevice(gpuIdx)),
      queue(context->device->getNextQueue()),
      graph(context,nnXLen,nnYLen,maxBatch,!requireExactNNLen)
  {
    const ModelDesc& desc = loadedModel->modelDesc;
    {
      const string modelCacheKey = desc.name + "-" + desc.sha256;
      std::lock_guard<std::mutex> lock(context->cachedModelsMutex);
      model = context->cachedModels[modelCacheKey].lock();
      if(model == nullptr) {
        model = std::make_shared<const Model>(context, desc, nnXLen, nnYLen);
        context->cachedModels[modelCacheKey] = model;
      }
    }

    const int xyLen = nnXLen * nnYLen;
    const VulkanBuffer* spatialInputBuffer = addInput(desc.numInputChannels * xyLen, spatialInput);
    const Tensor global = {addInput(desc.numInputGlobalChannels, globalInput), desc.numInputGlobalChannels, desc.numInputGlobalChannels};
    Tensor meta = {NULL, desc.numInputMetaChannels, desc.numInputMetaChannels};
    metaInput = NULL;
    if(desc.numInputMetaChannels > 0)
      meta.buffer = addInput(desc.numInputMetaChannels, metaInput);

    const Tensor input = applyInputConversion(graph, spatialInputBuffer, desc.numInputChannels, inputsUseNHWC);
    const Tensor trunk = model->trunk.apply(graph, input, global, desc.numInputMetaChannels > 0 ? &meta : NULL);

    const VulkanBuffer* policy = graph.allocateFloats(desc.numPolicyChannels * xyLen);
    Tensor policyPass;
    model->policyHead.apply(graph, trunk, policy, policyPass);
    const VulkanBuffer* ownership = graph.allocateFloats(desc.numOwnershipChannels * xyLen);
    Tensor value;
    Tensor scoreValue;
    model->valueHead.apply(graph, trunk, value, scoreValue, ownership);

    policyResults = addOutput(policy, desc.numPolicyChannels * xyLen);
    policyPassResults = addOutput(policyPass.buffer, desc.numPolicyChannels);
    valueResults = addOutput(value.buffer, desc.numValueChannels);
    scoreValueResults = addOutput(scoreValue.buffer, desc.numScoreValueChannels);
    ownershipResults = addOutput(ownership, desc.numOwnershipChannels * xyLen);
  }

  const VulkanBuffer* addInput(int numFloatsPerBoard, float*& mapped) {
    const size_t bytesPerBoard = numFloatsPerBoard * sizeof(float);
    const VulkanBuffer* hostBuffer = graph.hostArena.allocate(bytesPerBoard * maxBatchSize);
    const VulkanBuffer* buffer = graph.allocateFloats(numFloatsPerBoard);
    graph.program.addUpload(hostBuffer, buffer, bytesPerBoard);
    mapped = (float*)hostBuffer->mapped;
    return buffer;
  }
  const float* addOutput(const VulkanBuffer* buffer, int numFloatsPerBoard) {
    const size_t bytesPerBoard = numFloatsPerBoard * sizeof(float);
    const VulkanBuffer* hostBuffer = graph.hostArena.allocate(bytesPerBoard * maxBatchSize);
    graph.program.addDownload(buffer, hostBuffer, bytesPerBoard);
    return (const float*)hostBuffer->mapped;
  }
};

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
  ComputeHandle* handle = new ComputeHandle(context, loadedModel, maxBatchSize, requireExactNNLen, inputsUseNHWC, gpuIdxForThisThread);
  if(logger != NULL) {
    const DeviceContext* deviceContext = handle->context;
    const string prefix =
      "Vulkan backend thread " + Global::intToString(serverThreadIdx) + ": Device " + Global::intToString(deviceContext->device->info.gpuIdx);
    logger->write(prefix + " Model version " + Global::intToString(loadedModel->modelDesc.modelVersion));
    logger->write(prefix + " Model name: " + loadedModel->modelDesc.name + " (" + loadedModel->modelDesc.getShortInfoString() + ")");
    logger->write(
      prefix + " FP16 " + Global::boolToString(deviceContext->useFP16) +
      " CooperativeMatrix " + Global::boolToString(deviceContext->useCoopMat) +
      " CooperativeMatrix2 " + Global::boolToString(deviceContext->useCoopMat2)
    );
  }
  return handle;
}

void NeuralNet::freeComputeHandle(ComputeHandle* handle) {
  delete handle;
}

bool NeuralNet::isUsingFP16(const ComputeHandle* handle) {
  return handle->context->useFP16;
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

void NeuralNet::printDevices() {
  for(const VulkanDeviceInfo& info: getSharedInstance().deviceInfos) {
    cout << "Found Vulkan Device " << info.gpuIdx << ": " << info.name << " (" << info.driverDesc << ")";
    if(!info.unusableReason.empty())
      cout << " UNUSABLE, " << info.unusableReason;
    cout << endl;
  }
}

std::string NeuralNet::getRuntimeBackendDetail(ConfigParser& cfg) {
  (void)cfg;
  return std::string();
}

NeuralNet::BatchPolicy NeuralNet::getBatchPolicy(ConfigParser& cfg) {
  (void)cfg;
  return NeuralNet::BatchPolicy::Dynamic;
}

int NeuralNet::getNumEffectiveDevices(ConfigParser& cfg, const std::vector<int>& gpuIdxByServerThread) {
  (void)cfg;
  std::set<int> distinctDevices(gpuIdxByServerThread.begin(), gpuIdxByServerThread.end());
  return std::max(1, (int)distinctDevices.size());
}

// Evaluation -----------------------------------------------------------------------------------------------------------

// The buffers are all part of the ComputeHandle since they need to be memory that the GPU can access
struct InputBuffers {
  int maxBatchSize;

  InputBuffers(const LoadedModel* loadedModel, int maxBatchSz) {
    const ModelDesc& m = loadedModel->modelDesc;
    maxBatchSize = maxBatchSz;
    testAssert(NNModelVersion::getNumSpatialFeatures(m.modelVersion) == m.numInputChannels);
    testAssert(NNModelVersion::getNumGlobalFeatures(m.modelVersion) == m.numInputGlobalChannels);
    if(m.numInputMetaChannels > 0) {
      testAssert(SGFMetadata::METADATA_INPUT_NUM_CHANNELS == m.numInputMetaChannels);
    }
  }

  InputBuffers() = delete;
  InputBuffers(const InputBuffers&) = delete;
  InputBuffers& operator=(const InputBuffers&) = delete;
};

InputBuffers* NeuralNet::createInputBuffers(const LoadedModel* loadedModel, int maxBatchSize, int nnXLen, int nnYLen) {
  (void)nnXLen;
  (void)nnYLen;
  return new InputBuffers(loadedModel, maxBatchSize);
}
void NeuralNet::freeInputBuffers(InputBuffers* inputBuffers) {
  delete inputBuffers;
}

void NeuralNet::getOutput(
  ComputeHandle* computeHandle,
  InputBuffers* inputBuffers,
  int numBatchEltsFilled,
  NNResultBuf** inputBufs,
  vector<NNOutput*>& outputs
) {
  assert(numBatchEltsFilled <= inputBuffers->maxBatchSize);
  assert(numBatchEltsFilled <= computeHandle->maxBatchSize);
  assert(numBatchEltsFilled > 0);
  (void)inputBuffers;
  const int batchSize = numBatchEltsFilled;
  const int nnXLen = computeHandle->nnXLen;
  const int nnYLen = computeHandle->nnYLen;
  const int xyLen = nnXLen * nnYLen;
  const Model& model = *computeHandle->model;
  const int modelVersion = model.modelVersion;
  const int numSpatialFeatures = model.numInputChannels;
  const int numGlobalFeatures = model.numInputGlobalChannels;
  const int numMetaFeatures = model.numInputMetaChannels;
  const int numPolicyChannels = model.numPolicyChannels;

  for(int row = 0; row < batchSize; row++) {
    const float* rowSpatial = inputBufs[row]->rowSpatialBuf.data();
    const float* rowGlobal = inputBufs[row]->rowGlobalBuf.data();
    const float* rowMeta = inputBufs[row]->rowMetaBuf.data();
    const bool hasRowMeta = inputBufs[row]->hasRowMeta;
    std::copy(rowGlobal, rowGlobal + numGlobalFeatures, computeHandle->globalInput + (size_t)row * numGlobalFeatures);
    if(numMetaFeatures > 0) {
      testAssert(rowMeta != NULL);
      testAssert(hasRowMeta);
      std::copy(rowMeta, rowMeta + numMetaFeatures, computeHandle->metaInput + (size_t)row * numMetaFeatures);
    }
    else {
      testAssert(!hasRowMeta);
    }
    SymmetryHelpers::copyInputsWithSymmetry(
      rowSpatial, computeHandle->spatialInput + (size_t)row * numSpatialFeatures * xyLen,
      1, nnYLen, nnXLen, numSpatialFeatures, computeHandle->inputsUseNHWC, inputBufs[row]->symmetry
    );
  }

  computeHandle->graph.program.run(computeHandle->queue, batchSize);

  assert(outputs.size() == batchSize);

  float policyProbsTmp[NNPos::MAX_NN_POLICY_SIZE];

  for(int row = 0; row < batchSize; row++) {
    NNOutput* output = outputs[row];
    assert(output->nnXLen == nnXLen);
    assert(output->nnYLen == nnYLen);
    const int symmetry = inputBufs[row]->symmetry;
    const float policyOptimism = (float)inputBufs[row]->policyOptimism;

    const float* policyPassSrcBuf = computeHandle->policyPassResults + (size_t)row * numPolicyChannels;
    const float* policySrcBuf = computeHandle->policyResults + (size_t)row * numPolicyChannels * xyLen;
    float* policyProbs = output->policyProbs;

    // These are in logits, the client does the postprocessing to turn them into
    // policy probabilities and white game outcome probabilities
    // Also we don't fill in the nnHash here either
    // Handle version >= 12 policy optimism
    if(numPolicyChannels == 2 || (numPolicyChannels == 4 && modelVersion >= 16)) {
      // Our outputs are always NHWC
      for(int i = 0; i < xyLen; i++) {
        float p = policySrcBuf[i*numPolicyChannels];
        float pOpt = policySrcBuf[i*numPolicyChannels+1];
        policyProbsTmp[i] = p + (pOpt-p) * policyOptimism;
      }
      SymmetryHelpers::copyOutputsWithSymmetry(policyProbsTmp, policyProbs, 1, nnYLen, nnXLen, symmetry);
      policyProbs[xyLen] = policyPassSrcBuf[0] + (policyPassSrcBuf[1] - policyPassSrcBuf[0]) * policyOptimism;
    }
    else {
      assert(numPolicyChannels == 1);
      SymmetryHelpers::copyOutputsWithSymmetry(policySrcBuf, policyProbs, 1, nnYLen, nnXLen, symmetry);
      policyProbs[xyLen] = policyPassSrcBuf[0];
    }

    testAssert(model.numValueChannels == 3);
    const float* valueSrcBuf = computeHandle->valueResults + (size_t)row * 3;
    output->whiteWinProb = valueSrcBuf[0];
    output->whiteLossProb = valueSrcBuf[1];
    output->whiteNoResultProb = valueSrcBuf[2];

    // As above, these are NOT actually from white's perspective, but rather the player to move.
    // As usual the client does the postprocessing.
    if(output->whiteOwnerMap != NULL) {
      testAssert(model.numOwnershipChannels == 1);
      SymmetryHelpers::copyOutputsWithSymmetry(
        computeHandle->ownershipResults + (size_t)row * xyLen, output->whiteOwnerMap, 1, nnYLen, nnXLen, symmetry
      );
    }

    const int numScoreValueChannels = model.numScoreValueChannels;
    const float* scoreValueSrcBuf = computeHandle->scoreValueResults + (size_t)row * numScoreValueChannels;
    output->whiteScoreMean = scoreValueSrcBuf[0];
    output->varTimeLeft = 0;
    output->shorttermWinlossError = 0;
    output->shorttermScoreError = 0;
    if(modelVersion >= 9) {
      testAssert(numScoreValueChannels == 6);
      output->whiteScoreMeanSq = scoreValueSrcBuf[1];
      output->whiteLead = scoreValueSrcBuf[2];
      output->varTimeLeft = scoreValueSrcBuf[3];
      output->shorttermWinlossError = scoreValueSrcBuf[4];
      output->shorttermScoreError = scoreValueSrcBuf[5];
    }
    else if(modelVersion >= 8) {
      testAssert(numScoreValueChannels == 4);
      output->whiteScoreMeanSq = scoreValueSrcBuf[1];
      output->whiteLead = scoreValueSrcBuf[2];
      output->varTimeLeft = scoreValueSrcBuf[3];
    }
    else if(modelVersion >= 4) {
      testAssert(numScoreValueChannels == 2);
      output->whiteScoreMeanSq = scoreValueSrcBuf[1];
      output->whiteLead = output->whiteScoreMean;
    }
    else if(modelVersion >= 3) {
      testAssert(numScoreValueChannels == 1);
      // Version 3 neural nets don't have any second moment output, implicitly already folding it in, so we just use the mean squared
      output->whiteScoreMeanSq = output->whiteScoreMean * output->whiteScoreMean;
      output->whiteLead = output->whiteScoreMean;
    }
    else {
      ASSERT_UNREACHABLE;
    }
  }
}

// FOR TESTING ----------------------------------------------------------------------------------------------------------

// Runs something that maps a spatial tensor to another one on the default device.
// addLayers gets a graph and the input, and returns the output. If the mask is empty, then everything is on the board.
static bool testEvaluateSpatial(
  int inChannels,
  int outChannels,
  int batchSize,
  int nnXLen,
  int nnYLen,
  bool useFP16,
  bool useNHWC,
  const vector<float>& inputBuffer,
  const vector<float>& maskBuffer,
  vector<float>& outputBuffer,
  const std::function<Tensor(WeightUploader& uploader, Graph& graph, const Tensor& input)>& addLayers
) {
  const int xyLen = nnXLen * nnYLen;
  if(inputBuffer.size() != (size_t)batchSize * xyLen * inChannels)
    throw StringError("testEvaluateSpatial: unexpected input buffer size");

  ComputeContext computeContext({-1}, nnXLen, nnYLen, useFP16 ? enabled_t::Auto : enabled_t::False, true);
  DeviceContext* context = computeContext.getDevice(-1);
  if(context->useFP16 != useFP16)
    return false;

  WeightUploader uploader(context, nnXLen, nnYLen);
  Graph graph(context, nnXLen, nnYLen, batchSize, true);
  Tensor input = applyInputConversion(graph, uploader.uploadFloat(inputBuffer), inChannels, useNHWC);
  // The mask isn't the first channel of the input here, so provide it separately.
  vector<float> mask = maskBuffer;
  if(mask.empty())
    mask.resize((size_t)batchSize * xyLen, 1.0f);
  vector<float> maskSum(batchSize, 0.0f);
  for(size_t i = 0; i < mask.size(); i++)
    maskSum[i / xyLen] += mask[i];
  graph.mask = uploader.uploadFloat(mask);
  graph.maskSum = uploader.uploadFloat(maskSum);

  const Tensor output = addLayers(uploader, graph, input);
  testAssert(output.numChannels == outChannels);

  const size_t numElts = (size_t)batchSize * xyLen * output.stride;
  const size_t bytesPerBoard = (size_t)xyLen * output.stride * (useFP16 ? sizeof(half_t) : sizeof(float));
  const VulkanBuffer* hostBuffer = graph.hostArena.allocate(bytesPerBoard * batchSize);
  graph.program.addDownload(output.buffer, hostBuffer, bytesPerBoard);
  graph.program.run(context->device->getNextQueue(), batchSize);

  vector<float> result(numElts);
  if(useFP16)
    std::copy((const half_t*)hostBuffer->mapped, (const half_t*)hostBuffer->mapped + numElts, result.begin());
  else
    std::copy((const float*)hostBuffer->mapped, (const float*)hostBuffer->mapped + numElts, result.begin());

  outputBuffer.resize((size_t)batchSize * xyLen * outChannels);
  for(int n = 0; n < batchSize; n++) {
    for(int xy = 0; xy < xyLen; xy++) {
      for(int c = 0; c < outChannels; c++) {
        const size_t dest = useNHWC ? ((size_t)n * xyLen + xy) * outChannels + c : ((size_t)n * outChannels + c) * xyLen + xy;
        outputBuffer[dest] = result[((size_t)n * xyLen + xy) * output.stride + c];
      }
    }
  }
  return true;
}

bool NeuralNet::testEvaluateConv(
  const ConvLayerDesc* desc,
  int batchSize,
  int nnXLen,
  int nnYLen,
  bool useFP16,
  bool useNHWC,
  const std::vector<float>& inputBuffer,
  std::vector<float>& outputBuffer
) {
  return testEvaluateSpatial(
    desc->inChannels, desc->outChannels, batchSize, nnXLen, nnYLen, useFP16, useNHWC, inputBuffer, vector<float>(), outputBuffer,
    [&](WeightUploader& uploader, Graph& graph, const Tensor& input) {
      Tensor output = graph.allocateSpatial(desc->outChannels);
      makeConvLayer(uploader,*desc).apply(graph, input, output, false, NULL);
      return output;
    }
  );
}

// Mask should be in 'NHW' format (no "C" channel).
bool NeuralNet::testEvaluateBatchNorm(
  const BatchNormLayerDesc* desc,
  int batchSize,
  int nnXLen,
  int nnYLen,
  bool useFP16,
  bool useNHWC,
  const std::vector<float>& inputBuffer,
  const std::vector<float>& maskBuffer,
  std::vector<float>& outputBuffer
) {
  return testEvaluateSpatial(
    desc->numChannels, desc->numChannels, batchSize, nnXLen, nnYLen, useFP16, useNHWC, inputBuffer, maskBuffer, outputBuffer,
    [&](WeightUploader& uploader, Graph& graph, const Tensor& input) {
      ActivationLayerDesc actDesc;
      actDesc.activation = ACTIVATION_IDENTITY;
      Tensor output = graph.allocateSpatial(desc->numChannels);
      NormActLayer(uploader,*desc,actDesc).apply(graph, input, output);
      return output;
    }
  );
}

bool NeuralNet::testEvaluateResidualBlock(
  const ResidualBlockDesc* desc,
  int batchSize,
  int nnXLen,
  int nnYLen,
  bool useFP16,
  bool useNHWC,
  const std::vector<float>& inputBuffer,
  const std::vector<float>& maskBuffer,
  std::vector<float>& outputBuffer
) {
  const int numChannels = desc->preBN.numChannels;
  return testEvaluateSpatial(
    numChannels, numChannels, batchSize, nnXLen, nnYLen, useFP16, useNHWC, inputBuffer, maskBuffer, outputBuffer,
    [&](WeightUploader& uploader, Graph& graph, const Tensor& input) {
      ResidualBlock(uploader,*desc).apply(graph, input);
      return input;
    }
  );
}

bool NeuralNet::testEvaluateGlobalPoolingResidualBlock(
  const GlobalPoolingResidualBlockDesc* desc,
  int batchSize,
  int nnXLen,
  int nnYLen,
  bool useFP16,
  bool useNHWC,
  const std::vector<float>& inputBuffer,
  const std::vector<float>& maskBuffer,
  std::vector<float>& outputBuffer
) {
  const int numChannels = desc->preBN.numChannels;
  return testEvaluateSpatial(
    numChannels, numChannels, batchSize, nnXLen, nnYLen, useFP16, useNHWC, inputBuffer, maskBuffer, outputBuffer,
    [&](WeightUploader& uploader, Graph& graph, const Tensor& input) {
      GlobalPoolingResidualBlock(uploader,*desc).apply(graph, input);
      return input;
    }
  );
}

#endif  // USE_VULKAN_BACKEND
