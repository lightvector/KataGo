#ifdef USE_OPENCL_BACKEND

#include "../neuralnet/nninterface.h"
#include "../neuralnet/openclincludes.h"
#include "../neuralnet/nninputs.h"
#include "../neuralnet/sgfmetadata.h"
#include "../neuralnet/nneval.h"
#include "../neuralnet/modelversion.h"
#include "../neuralnet/openclkernels.h"
#include "../neuralnet/opencltuner.h"
#include "../neuralnet/activations.h"

#include "../neuralnet/openclhelpers.h"

#include "../core/simpleallocator.h"
#include "../core/test.h"
#include "../neuralnet/debugprint.h"

//------------------------
#include "../core/using.h"
//------------------------

using namespace OpenCLHelpers;

using half_t = half_float::half;

//======================================================================================================
/*
  FP16 CONVENTIONS.

  When using FP16...
  - Every "spatial" tensor is in FP16.
  -- So, the NCHW tensors for the trunk, and the NHW tensor for the mask are FP16.
  - Additionally, batch norm scales and biases are in FP16.
  - But everything else is NOT in FP16. In particular:
  -- The initial matmul for the global features are FP32
  -- Global pooling an FP16 tensor produces FP32 pooled values
  -- Value head and policy head's global pooling produce FP32 pooled values.
  -- This means that every MatMul layer and MatBias layer is operating in FP32.
  -- Basically, everything non-spatial (except for batch norm) is FP32.

*/

//Define this to print out some of the intermediate values of the neural net
//#define DEBUG_INTERMEDIATE_VALUES

//Define this to try profiling some kernels
//#define PROFILE_KERNELS

#ifdef PROFILE_KERNELS
#define MAYBE_EVENT cl_event event
#define MAYBE_EVENTREF &event
#define MAYBE_FREE_EVENT (void)0

#define MAYBE_PROFILE(_name) {                                          \
    const char* _profileName = (_name);                                 \
    bool isNew = false;                                                 \
    if(!contains(handle->profileAddeds,_profileName)) {                         \
      handle->profileAddeds.push_back(_profileName);                            \
      handle->counters[_profileName] = new int[1];                              \
      handle->timeTakens[_profileName] = new double[1];                         \
      handle->counters[_profileName][0] = 0;                            \
      handle->timeTakens[_profileName][0] = 0.0;                        \
      isNew = true;                                                     \
    }                                                                   \
    int* counter = handle->counters[_profileName];                              \
    double* timeTaken = handle->timeTakens[_profileName];                       \
    handle->profileEvents.push_back(event);                             \
    handle->profileCallbacks.push_back(std::function<void()>([event,counter,timeTaken,_profileName]() { \
          cl_int profileErr;                                            \
          cl_ulong time_start, time_end;                                \
          profileErr = clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_START, sizeof(time_start), &time_start, NULL); CHECK_ERR(profileErr); \
          profileErr = clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_END, sizeof(time_end), &time_end, NULL); CHECK_ERR(profileErr) ; \
          *timeTaken += (time_end - time_start) * 1e-9;                 \
          (*counter)++;                                                 \
        }));                                                            \
    if(isNew) {                                                         \
      handle->profileResultPrinters.push_back(std::function<void()>([_profileName,counter,timeTaken]() { \
            cout << "PROFILE " << _profileName << " " << *counter << " " << *timeTaken/ *counter << " " << *timeTaken << "\n"; \
          }));                                                          \
    }                                                                   \
  }
#else
#define MAYBE_EVENT (void)0
#define MAYBE_EVENTREF NULL
#define MAYBE_FREE_EVENT (void)0
#define MAYBE_PROFILE(name) (void)0
#endif

template<typename T>
static size_t byteSizeofVectorContents(const typename std::vector<T>& vec) {
    return sizeof(T) * vec.size();
}

static void checkBufferSize(int batchSize, int nnXLen, int nnYLen, int channels) {
  if((int64_t)batchSize * nnXLen * nnYLen * channels >= (int64_t)1 << 31)
    throw StringError("Batch size too large, resulting GPU buffers might exceed 2^31 entries which is not currently supported");
}

//---------------------------------------------------------------------------------------------------------

void NeuralNet::globalInitialize() {
  // If int is only 2 bytes, this implementation won't work right now.
  static_assert(sizeof(int) >= 4, "");
}

void NeuralNet::globalCleanup() {
}

//------------------------------------------------------------------------------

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

//---------------------------------------------------------------------------------------------------------

// Wraps cl_program with a destructor that calls clReleaseProgram
using CLProgram = WrappedWithDeleter<cl_program,int,clReleaseProgram>;

struct CompiledPrograms {
  const OpenCLTuneParams tuneParams;

  const bool usingFP16Storage;
  const bool usingFP16Compute;
  const bool usingFP16TensorCores;
  const bool usingFP16TensorCoresFor1x1;

  CLProgram conv2dNCHWProgram;
  CLProgram winogradConv3x3NCHWTransformProgram;
  CLProgram winogradConv3x3NCHWBNReluTransformProgram;
  CLProgram winogradConv3x3NCHWBNMishTransformProgram;
  CLProgram winogradConv3x3NCHWBNMishScale8TransformProgram;
  CLProgram winogradConv3x3NCHWBNSiluTransformProgram;
  CLProgram winogradConv3x3NCHWUntransformProgram;
  CLProgram winogradConv5x5NCHWTransformProgram;
  CLProgram winogradConv5x5NCHWBNReluTransformProgram;
  CLProgram winogradConv5x5NCHWBNMishTransformProgram;
  CLProgram winogradConv5x5NCHWBNMishScale8TransformProgram;
  CLProgram winogradConv5x5NCHWBNSiluTransformProgram;
  CLProgram winogradConv5x5NCHWUntransformProgram;
  CLProgram scaleBiasMaskNCHWProgram;
  CLProgram scaleBiasMaskReluNCHWProgram;
  CLProgram scaleBiasMaskMishNCHWProgram;
  CLProgram scaleBiasMaskMishScale8NCHWProgram;
  CLProgram scaleBiasMaskSiluNCHWProgram;
  CLProgram transformerRMSNormProgram;
  CLProgram transformerSpatialRMSNormSumSqProgram;
  CLProgram transformerSpatialRMSNormReduceProgram;
  CLProgram transformerSpatialRMSNormApplyProgram;
  CLProgram transformerApplyRoPEProgram;
  CLProgram transformerSwiGLUProgram;
  CLProgram addPointWiseProgram;
  CLProgram sumChannelsNCHWProgram;
  CLProgram gPoolChannelsNCHWMaskProgram;
  CLProgram valueHeadPoolChannelsNCHWProgram;
  CLProgram addChannelBiasesNCHWProgram;
  CLProgram addCBiasesNCProgram;
  CLProgram addCBiasesNCReluProgram;
  CLProgram addCBiasesNCMishProgram;
  CLProgram addCBiasesNCMishScale8Program;
  CLProgram addCBiasesNCSiluProgram;
  CLProgram extractChannel0NCHWProgram;
  CLProgram xgemmDirectProgram;
  CLProgram xgemmDirectProgramAlwaysFP32;
  CLProgram xgemmProgram;
  CLProgram hgemmWmmaNCHWProgram;

  CompiledPrograms(
    const cl_context& context,
    const vector<cl_device_id>& deviceIdsToUse,
    const OpenCLTuneParams& tParams,
    bool useFP16Storage,
    bool useFP16Compute,
    bool useFP16TensorCores,
    bool useFP16TensorCoresFor1x1
  ) :
    tuneParams(tParams),
    usingFP16Storage(useFP16Storage),
    usingFP16Compute(useFP16Compute),
    usingFP16TensorCores(useFP16TensorCores),
    usingFP16TensorCoresFor1x1(useFP16TensorCoresFor1x1)
  {
    string maybeFP16CompileOptions = "";
    if(useFP16Storage)
      maybeFP16CompileOptions += OpenCLKernels::fp16StorageDefine;
    if(useFP16Compute)
      maybeFP16CompileOptions += OpenCLKernels::fp16ComputeDefine;

    conv2dNCHWProgram = compileProgram(
      "conv2dNCHWProgram", context, deviceIdsToUse, OpenCLKernels::conv2dNCHW,
      maybeFP16CompileOptions
    );
    winogradConv3x3NCHWTransformProgram = compileProgram(
      "winogradConv3x3NCHWTransformProgram", context, deviceIdsToUse, OpenCLKernels::winogradTransformNCHW,
      tuneParams.conv3x3.compileOptions() + maybeFP16CompileOptions
    );
    winogradConv3x3NCHWBNReluTransformProgram = compileProgram(
      "winogradConv3x3NCHWBNReluTransformProgram", context, deviceIdsToUse, OpenCLKernels::winogradBNActTransformNCHW,
      tuneParams.conv3x3.compileOptions() + maybeFP16CompileOptions + OpenCLKernels::actReluDefine
    );
    winogradConv3x3NCHWBNMishTransformProgram = compileProgram(
      "winogradConv3x3NCHWBNMishTransformProgram", context, deviceIdsToUse, OpenCLKernels::winogradBNActTransformNCHW,
      tuneParams.conv3x3.compileOptions() + maybeFP16CompileOptions + OpenCLKernels::actMishDefine
    );
    winogradConv3x3NCHWBNMishScale8TransformProgram = compileProgram(
      "winogradConv3x3NCHWBNMishScale8TransformProgram", context, deviceIdsToUse, OpenCLKernels::winogradBNActTransformNCHW,
      tuneParams.conv3x3.compileOptions() + maybeFP16CompileOptions + OpenCLKernels::actMishScale8Define
    );
    winogradConv3x3NCHWBNSiluTransformProgram = compileProgram(
      "winogradConv3x3NCHWBNSiluTransformProgram", context, deviceIdsToUse, OpenCLKernels::winogradBNActTransformNCHW,
      tuneParams.conv3x3.compileOptions() + maybeFP16CompileOptions + OpenCLKernels::actSiluDefine
    );
    winogradConv3x3NCHWUntransformProgram = compileProgram(
      "winogradConv3x3NCHWUntransformProgram", context, deviceIdsToUse, OpenCLKernels::winogradUntransformNCHW,
      tuneParams.conv3x3.compileOptions() + maybeFP16CompileOptions
    );
    winogradConv5x5NCHWTransformProgram = compileProgram(
      "winogradConv5x5NCHWTransformProgram", context, deviceIdsToUse, OpenCLKernels::winogradTransformNCHW,
      tuneParams.conv5x5.compileOptions() + maybeFP16CompileOptions
    );
    winogradConv5x5NCHWBNReluTransformProgram = compileProgram(
      "winogradConv5x5NCHWBNReluTransformProgram", context, deviceIdsToUse, OpenCLKernels::winogradBNActTransformNCHW,
      tuneParams.conv5x5.compileOptions() + maybeFP16CompileOptions + OpenCLKernels::actReluDefine
    );
    winogradConv5x5NCHWBNMishTransformProgram = compileProgram(
      "winogradConv5x5NCHWBNMishTransformProgram", context, deviceIdsToUse, OpenCLKernels::winogradBNActTransformNCHW,
      tuneParams.conv5x5.compileOptions() + maybeFP16CompileOptions + OpenCLKernels::actMishDefine
    );
    winogradConv5x5NCHWBNMishScale8TransformProgram = compileProgram(
      "winogradConv5x5NCHWBNMishScale8TransformProgram", context, deviceIdsToUse, OpenCLKernels::winogradBNActTransformNCHW,
      tuneParams.conv5x5.compileOptions() + maybeFP16CompileOptions + OpenCLKernels::actMishScale8Define
    );
    winogradConv5x5NCHWBNSiluTransformProgram = compileProgram(
      "winogradConv5x5NCHWBNSiluTransformProgram", context, deviceIdsToUse, OpenCLKernels::winogradBNActTransformNCHW,
      tuneParams.conv5x5.compileOptions() + maybeFP16CompileOptions + OpenCLKernels::actSiluDefine
    );
    winogradConv5x5NCHWUntransformProgram = compileProgram(
      "winogradConv5x5NCHWUntransformProgram", context, deviceIdsToUse, OpenCLKernels::winogradUntransformNCHW,
      tuneParams.conv5x5.compileOptions() + maybeFP16CompileOptions
    );

    scaleBiasMaskNCHWProgram = compileProgram(
      "scaleBiasMaskNCHWProgram", context, deviceIdsToUse, OpenCLKernels::scaleBiasMaskActNCHW,
      maybeFP16CompileOptions + OpenCLKernels::actIdenDefine
    );
    scaleBiasMaskReluNCHWProgram = compileProgram(
      "scaleBiasMaskReluNCHWProgram", context, deviceIdsToUse, OpenCLKernels::scaleBiasMaskActNCHW,
      maybeFP16CompileOptions + OpenCLKernels::actReluDefine
    );
    scaleBiasMaskMishNCHWProgram = compileProgram(
      "scaleBiasMaskMishNCHWProgram", context, deviceIdsToUse, OpenCLKernels::scaleBiasMaskActNCHW,
      maybeFP16CompileOptions + OpenCLKernels::actMishDefine
    );
    scaleBiasMaskMishScale8NCHWProgram = compileProgram(
      "scaleBiasMaskMishScale8NCHWProgram", context, deviceIdsToUse, OpenCLKernels::scaleBiasMaskActNCHW,
      maybeFP16CompileOptions + OpenCLKernels::actMishScale8Define
    );
    scaleBiasMaskSiluNCHWProgram = compileProgram(
      "scaleBiasMaskSiluNCHWProgram", context, deviceIdsToUse, OpenCLKernels::scaleBiasMaskActNCHW,
      maybeFP16CompileOptions + OpenCLKernels::actSiluDefine
    );
    transformerRMSNormProgram = compileProgram(
      "transformerRMSNormProgram", context, deviceIdsToUse, OpenCLKernels::transformerRMSNorm,
      tuneParams.transformerRMSNorm.compileOptions() + " " + maybeFP16CompileOptions
    );
    transformerSpatialRMSNormSumSqProgram = compileProgram(
      "transformerSpatialRMSNormSumSqProgram", context, deviceIdsToUse, OpenCLKernels::transformerSpatialRMSNormSumSq,
      tuneParams.spatialRMSNorm.reduceCompileOptions() + maybeFP16CompileOptions
    );
    transformerSpatialRMSNormReduceProgram = compileProgram(
      "transformerSpatialRMSNormReduceProgram", context, deviceIdsToUse, OpenCLKernels::transformerSpatialRMSNormReduce,
      tuneParams.spatialRMSNorm.reduceCompileOptions()
    );
    transformerSpatialRMSNormApplyProgram = compileProgram(
      "transformerSpatialRMSNormApplyProgram", context, deviceIdsToUse, OpenCLKernels::transformerSpatialRMSNormApply,
      tuneParams.spatialRMSNorm.applyCompileOptions() + maybeFP16CompileOptions
    );
    transformerApplyRoPEProgram = compileProgram(
      "transformerApplyRoPEProgram", context, deviceIdsToUse, OpenCLKernels::transformerApplyRoPE,
      maybeFP16CompileOptions
    );
    transformerSwiGLUProgram = compileProgram(
      "transformerSwiGLUProgram", context, deviceIdsToUse, OpenCLKernels::transformerSwiGLU,
      tuneParams.pointWise.compileOptions() + " " + maybeFP16CompileOptions
    );
    addPointWiseProgram = compileProgram(
      "addPointWiseProgram", context, deviceIdsToUse, OpenCLKernels::addPointWise,
      tuneParams.pointWise.compileOptions() + " " + maybeFP16CompileOptions
    );
    sumChannelsNCHWProgram = compileProgram(
      "sumChannelsNCHWProgram", context, deviceIdsToUse, OpenCLKernels::sumChannelsNCHW,
      tuneParams.gPool.compileOptions() + maybeFP16CompileOptions
    );
    gPoolChannelsNCHWMaskProgram = compileProgram(
      "gPoolChannelsNCHWMaskProgram", context, deviceIdsToUse, OpenCLKernels::gPoolChannelsNCHWMask,
      tuneParams.gPool.compileOptions() + maybeFP16CompileOptions
    );
    valueHeadPoolChannelsNCHWProgram = compileProgram(
      "valueHeadPoolChannelsNCHWProgram", context, deviceIdsToUse, OpenCLKernels::valueHeadPoolChannelsNCHW,
      tuneParams.gPool.compileOptions() + maybeFP16CompileOptions
    );
    addChannelBiasesNCHWProgram = compileProgram(
      "addChannelBiasesNCHWProgram", context, deviceIdsToUse, OpenCLKernels::addChannelBiasesNCHW,
      tuneParams.addChannelBiasesNCHW.compileOptions() + " " + maybeFP16CompileOptions
    );
    addCBiasesNCProgram = compileProgram(
      "addCBiasesNCProgram", context, deviceIdsToUse, OpenCLKernels::addCBiasesNCAct,
      maybeFP16CompileOptions + OpenCLKernels::actIdenDefine
    );
    addCBiasesNCReluProgram = compileProgram(
      "addCBiasesNCReluProgram", context, deviceIdsToUse, OpenCLKernels::addCBiasesNCAct,
      maybeFP16CompileOptions + OpenCLKernels::actReluDefine
    );
    addCBiasesNCMishProgram = compileProgram(
      "addCBiasesNCMishProgram", context, deviceIdsToUse, OpenCLKernels::addCBiasesNCAct,
      maybeFP16CompileOptions + OpenCLKernels::actMishDefine
    );
    addCBiasesNCMishScale8Program = compileProgram(
      "addCBiasesNCMishScale8Program", context, deviceIdsToUse, OpenCLKernels::addCBiasesNCAct,
      maybeFP16CompileOptions + OpenCLKernels::actMishScale8Define
    );
    addCBiasesNCSiluProgram = compileProgram(
      "addCBiasesNCSiluProgram", context, deviceIdsToUse, OpenCLKernels::addCBiasesNCAct,
      maybeFP16CompileOptions + OpenCLKernels::actSiluDefine
    );
    extractChannel0NCHWProgram = compileProgram(
      "extractChannel0NCHWProgram", context, deviceIdsToUse, OpenCLKernels::extractChannel0NCHW,
      maybeFP16CompileOptions
    );
    xgemmDirectProgram = compileProgram(
      "xgemmDirectProgram", context, deviceIdsToUse, OpenCLKernels::xgemmDirect,
      tuneParams.xGemmDirect.compileOptions() + maybeFP16CompileOptions + " -DROUTINE_GEMMSTRIDEDBATCHED"
    );
    xgemmDirectProgramAlwaysFP32 = compileProgram(
      "xgemmDirectProgramAlwaysFP32", context, deviceIdsToUse, OpenCLKernels::xgemmDirect,
      tuneParams.xGemmDirect.compileOptions() + " -DROUTINE_GEMMBATCHED"
    );
    if(usingFP16TensorCores) {
      xgemmProgram = compileProgram(
        "hgemmWmmaProgram", context, deviceIdsToUse, OpenCLKernels::hgemmWmma,
        tuneParams.hGemmWmma.compileOptions() + maybeFP16CompileOptions
      );
      if(usingFP16TensorCoresFor1x1) {
        hgemmWmmaNCHWProgram = compileProgram(
          "hgemmWmmaNCHWProgram", context, deviceIdsToUse, OpenCLKernels::hgemmWmmaNCHW,
          tuneParams.hGemmWmmaNCHW.compileOptions() + maybeFP16CompileOptions
        );
      }
    }
    else if(usingFP16Compute) {
      xgemmProgram = compileProgram(
        "xgemmProgram", context, deviceIdsToUse, OpenCLKernels::xgemm,
        tuneParams.xGemm16.compileOptions() + maybeFP16CompileOptions
      );
    }
    else {
      xgemmProgram = compileProgram(
        "xgemmProgram", context, deviceIdsToUse, OpenCLKernels::xgemm,
        tuneParams.xGemm.compileOptions() + maybeFP16CompileOptions
      );
    }
  }

  ~CompiledPrograms() {
  }

  CompiledPrograms() = delete;
  CompiledPrograms(const CompiledPrograms&) = delete;
  CompiledPrograms& operator=(const CompiledPrograms&) = delete;
};

//---------------------------------------------------------------------------------------------------------

struct ComputeContext {
  const int nnXLen;
  const int nnYLen;
  const enabled_t usingFP16Mode;

  DevicesContext* devicesContext;
  std::map<cl_device_id,CompiledPrograms*> compiledProgramsByDeviceId;

#ifdef PROFILE_KERNELS
  static constexpr bool liveProfilingKernels = true;
#else
  static constexpr bool liveProfilingKernels = false;
#endif

  ComputeContext(
    const vector<int>& gIdxs,
    Logger* logger,
    int nnX,
    int nnY,
    enabled_t useFP16Mode,
    const std::function<OpenCLTuneParams(const string&,int)>& getParamsForDeviceName
  ) :
    nnXLen(nnX),
    nnYLen(nnY),
    usingFP16Mode(useFP16Mode)
  {
    vector<DeviceInfo> allDeviceInfos = DeviceInfo::getAllDeviceInfosOnSystem(logger);
    devicesContext = new DevicesContext(allDeviceInfos,gIdxs,logger,liveProfilingKernels);

    for(int i = 0; i<devicesContext->devicesToUse.size(); i++) {
      const InitializedDevice* device = devicesContext->devicesToUse[i];
      const string& name = device->info.name;
      vector<cl_device_id> deviceIds = { device->info.deviceId };

      OpenCLTuneParams tuneParams = getParamsForDeviceName(name, device->info.gpuIdx);

      bool useFP16Storage = false;
      bool useFP16Compute = false;
      bool useFP16TensorCores = false;
      bool useFP16TensorCoresFor1x1 = false;

      if(useFP16Mode == enabled_t::True) {
        if(!tuneParams.canUseFP16Storage && !tuneParams.canUseFP16Compute && !tuneParams.canUseFP16TensorCores && !tuneParams.canUseFP16TensorCoresFor1x1) {
          if(logger)
            logger->write("Warning: No FP16 support found at all on this device during tuning, but useFP16 is true, trying fp16 storage");
          useFP16Storage = true;
        }
        else {
          useFP16Storage = tuneParams.canUseFP16Storage;
          useFP16Compute = tuneParams.canUseFP16Compute && (tuneParams.shouldUseFP16Compute || (tuneParams.canUseFP16Storage && !tuneParams.canUseFP16TensorCores));
          useFP16TensorCores = tuneParams.canUseFP16TensorCores;
          useFP16TensorCoresFor1x1 = tuneParams.canUseFP16TensorCoresFor1x1;
        }
      }
      else if(useFP16Mode == enabled_t::Auto) {
        useFP16Storage = tuneParams.shouldUseFP16Storage;
        useFP16Compute = tuneParams.shouldUseFP16Compute;
        useFP16TensorCores = tuneParams.shouldUseFP16TensorCores;
        useFP16TensorCoresFor1x1 = tuneParams.shouldUseFP16TensorCoresFor1x1;
      }
      // FP16 tensor cores for 1x1 convolutions (the hgemmWmmaNCHW kernel) are only used when FP16
      // tensor cores are also used for the batched matrix multiplies (hgemmWmma, which the 3x3
      // convolutions use). The tuner only recommends that combination, and CompiledPrograms only
      // compiles the 1x1 kernel in that case.
      if(!useFP16TensorCores)
        useFP16TensorCoresFor1x1 = false;

      CompiledPrograms* compiledPrograms = new CompiledPrograms(
        device->context, deviceIds, tuneParams,
        useFP16Storage, useFP16Compute, useFP16TensorCores, useFP16TensorCoresFor1x1
      );
      compiledProgramsByDeviceId[device->info.deviceId] = compiledPrograms;
    }
  }

  ~ComputeContext() {
    for(auto it = compiledProgramsByDeviceId.begin(); it != compiledProgramsByDeviceId.end(); ++it) {
      CompiledPrograms* compiledPrograms = it->second;
      delete compiledPrograms;
    }
    delete devicesContext;
  }

  ComputeContext() = delete;
  ComputeContext(const ComputeContext&) = delete;
  ComputeContext& operator=(const ComputeContext&) = delete;

};

static ComputeContext* createComputeContextForTesting(
  const std::vector<int>& gpuIdxs,
  Logger* logger,
  int nnXLen,
  int nnYLen,
  bool useFP16
) {
  enabled_t useFP16Mode = useFP16 ? enabled_t::True : enabled_t::False;

  std::function<OpenCLTuneParams(const string&,int)> getParamsForDeviceName =
    [](const string& name, int gpuIdxForTuning) noexcept {
    (void)name;
    (void)gpuIdxForTuning;
    //Just use default values
    OpenCLTuneParams params = OpenCLTuneParams();
    //params.shouldUseFP16TensorCores = true;
    return params;
  };
  return new ComputeContext(gpuIdxs,logger,nnXLen,nnYLen,useFP16Mode,getParamsForDeviceName);
}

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
  if(gpuIdxs.size() <= 0)
    throw StringError("NeuralNet::createComputeContext - specified no gpus to use");

  // OpenCL-specific options, read directly off of the config.
  string openCLTunerFile;
  if(cfg.contains("openclTunerFile"))
    openCLTunerFile = cfg.getString("openclTunerFile");
  bool openCLReTunePerBoardSize = false;
  if(cfg.contains("openclReTunePerBoardSize"))
    openCLReTunePerBoardSize = cfg.getBool("openclReTunePerBoardSize");

  std::function<OpenCLTuneParams(const string&,int)> getParamsForDeviceName =
    [&openCLTunerFile,&homeDataDirOverride,openCLReTunePerBoardSize,logger,nnXLen,nnYLen,useFP16Mode,loadedModel](const string& name, int gpuIdxForTuning) {
    bool full = false;
    // Always PROBE fp16 capabilities (Auto), regardless of the requested precision. The tuning file
    // records hardware capabilities (canUseFP16*), which must not depend on whether this particular
    // run wants fp16: otherwise a first-ever tune under useFP16=false would cache "no FP16 support"
    // and a later fp16 run would silently inherit it (no tensor cores). Whether fp16 is actually USED
    // is decided separately by the backend from the requested useFP16Mode (see ComputeContext ctor),
    // so an fp32 run still runs fp32 even though the file now records fp16 as available.
    enabled_t testFP16Mode = enabled_t::Auto;
    enabled_t testFP16StorageMode = enabled_t::Auto;
    enabled_t testFP16ComputeMode = enabled_t::Auto;
    enabled_t testFP16TensorCoresMode = enabled_t::Auto;

    return OpenCLTuner::loadOrAutoTune(
      openCLTunerFile,homeDataDirOverride,name,gpuIdxForTuning,logger,openCLReTunePerBoardSize,
      nnXLen,nnYLen,
      testFP16Mode,testFP16StorageMode,testFP16ComputeMode,testFP16TensorCoresMode,
      OpenCLTuner::ModelInfoForTuning::ofDesc(&(loadedModel->modelDesc)),
      full
    );
  };
  return new ComputeContext(gpuIdxs,logger,nnXLen,nnYLen,useFP16Mode,getParamsForDeviceName);
}

void NeuralNet::freeComputeContext(ComputeContext* computeContext) {
  delete computeContext;
}


//--------------------------------------------------------------

// Wraps cl_kernel with a destructor that calls clReleaseKernel
using CLKernel = WrappedWithDeleter<cl_kernel,int,clReleaseKernel>;

struct TransformerAttentionKernelSet;

struct ComputeHandleInternal {
  ComputeContext* computeContext;
  cl_context clContext;
  cl_command_queue commandQueue;
  cl_device_id deviceId;
  OpenCLTuneParams tuneParams;

  int nnXLen;
  int nnYLen;
  int paddedNNXYLen; // nnXLen*nnYLen rounded up for spatial alignment

  bool usingFP16Storage;
  bool usingFP16Compute;
  bool usingFP16TensorCores;
  bool usingFP16TensorCoresFor1x1;

  CLKernel conv2dNCHWKernel;
  CLKernel winogradConv3x3NCHWTransformKernel;
  CLKernel winogradConv3x3NCHWBNReluTransformKernel;
  CLKernel winogradConv3x3NCHWBNMishTransformKernel;
  CLKernel winogradConv3x3NCHWBNMishScale8TransformKernel;
  CLKernel winogradConv3x3NCHWBNSiluTransformKernel;
  CLKernel winogradConv3x3NCHWUntransformKernel;
  CLKernel winogradConv5x5NCHWTransformKernel;
  CLKernel winogradConv5x5NCHWBNReluTransformKernel;
  CLKernel winogradConv5x5NCHWBNMishTransformKernel;
  CLKernel winogradConv5x5NCHWBNMishScale8TransformKernel;
  CLKernel winogradConv5x5NCHWBNSiluTransformKernel;
  CLKernel winogradConv5x5NCHWUntransformKernel;
  CLKernel scaleBiasMaskNCHWKernel;
  CLKernel scaleBiasMaskReluNCHWKernel;
  CLKernel scaleBiasMaskMishNCHWKernel;
  CLKernel scaleBiasMaskMishScale8NCHWKernel;
  CLKernel scaleBiasMaskSiluNCHWKernel;
  CLKernel transformerRMSNormKernel;
  CLKernel transformerSpatialRMSNormSumSqKernel;
  CLKernel transformerSpatialRMSNormReduceKernel;
  CLKernel transformerSpatialRMSNormApplyKernel;
  CLKernel transformerApplyRoPEKernel;
  CLKernel transformerSwiGLUKernel;
  CLKernel addPointWiseKernel;
  CLKernel sumChannelsNCHWKernel;
  CLKernel gPoolChannelsNCHWMaskKernel;
  CLKernel valueHeadPoolChannelsNCHWKernel;
  CLKernel addChannelBiasesNCHWKernel;
  CLKernel addCBiasesNCKernel;
  CLKernel addCBiasesNCReluKernel;
  CLKernel addCBiasesNCMishKernel;
  CLKernel addCBiasesNCMishScale8Kernel;
  CLKernel addCBiasesNCSiluKernel;
  CLKernel extractChannel0NCHWKernel;
  CLKernel xgemmDirectBatchedTTKernelAlwaysFP32;
  CLKernel xgemmDirectStridedBatchedNNKernel;
  CLKernel xgemmBatchedNNKernel;
  CLKernel hgemmWmmaNCHWKernel;

  // Shared transformer attention kernel set (lazily created)
  TransformerAttentionKernelSet* attnKernelSet;

  std::vector<const char*> profileAddeds;
  std::map<const char*, int*> counters;
  std::map<const char*, double*> timeTakens;
  vector<cl_event> profileEvents;
  vector<std::function<void()>> profileCallbacks;
  vector<std::function<void()>> profileResultPrinters;

  ComputeHandleInternal(ComputeContext* ctx, int gpuIdx, bool inputsUseNHWC) {
    computeContext = ctx;
    attnKernelSet = nullptr;

    const InitializedDevice* device = computeContext->devicesContext->findGpuExn(gpuIdx);
    clContext = device->context;
    deviceId = device->info.deviceId;
    // Each handle gets its own queue so that multiple server threads on one device do not serialize each other.
    // Handles share no buffers or kernels, so no other synchronization is needed.
    {
      cl_int queueErr;
      cl_command_queue_properties queueProps =
        ComputeContext::liveProfilingKernels ? CL_QUEUE_PROFILING_ENABLE : 0;
      commandQueue = clCreateCommandQueue(clContext, deviceId, queueProps, &queueErr);
      CHECK_ERR(queueErr);
    }
    CompiledPrograms* progs = computeContext->compiledProgramsByDeviceId[device->info.deviceId];
    testAssert(progs != NULL);
    tuneParams = progs->tuneParams;

    nnXLen = ctx->nnXLen;
    nnYLen = ctx->nnYLen;

    if(inputsUseNHWC != false)
      throw StringError("OpenCL backend: inputsUseNHWC = false required, other configurations not supported");

    usingFP16Storage = progs->usingFP16Storage;
    usingFP16Compute = progs->usingFP16Compute;
    usingFP16TensorCores = progs->usingFP16TensorCores;
    usingFP16TensorCoresFor1x1 = progs->usingFP16TensorCoresFor1x1;

    paddedNNXYLen = tuneParams.getPaddedNNXYLen(nnXLen, nnYLen, usingFP16TensorCoresFor1x1);

    cl_int err;
    conv2dNCHWKernel = clCreateKernel(progs->conv2dNCHWProgram, "conv2dNCHW", &err);
    CHECK_ERR(err);

    winogradConv3x3NCHWTransformKernel = clCreateKernel(progs->winogradConv3x3NCHWTransformProgram, "transform", &err);
    CHECK_ERR(err);
    winogradConv3x3NCHWBNReluTransformKernel = clCreateKernel(progs->winogradConv3x3NCHWBNReluTransformProgram, "bnActTransform", &err);
    CHECK_ERR(err);
    winogradConv3x3NCHWBNMishTransformKernel = clCreateKernel(progs->winogradConv3x3NCHWBNMishTransformProgram, "bnActTransform", &err);
    CHECK_ERR(err);
    winogradConv3x3NCHWBNMishScale8TransformKernel = clCreateKernel(progs->winogradConv3x3NCHWBNMishScale8TransformProgram, "bnActTransform", &err);
    CHECK_ERR(err);
    winogradConv3x3NCHWBNSiluTransformKernel = clCreateKernel(progs->winogradConv3x3NCHWBNSiluTransformProgram, "bnActTransform", &err);
    CHECK_ERR(err);
    winogradConv3x3NCHWUntransformKernel = clCreateKernel(progs->winogradConv3x3NCHWUntransformProgram, "untransform", &err);
    CHECK_ERR(err);

    winogradConv5x5NCHWTransformKernel = clCreateKernel(progs->winogradConv5x5NCHWTransformProgram, "transform", &err);
    CHECK_ERR(err);
    winogradConv5x5NCHWBNReluTransformKernel = clCreateKernel(progs->winogradConv5x5NCHWBNReluTransformProgram, "bnActTransform", &err);
    CHECK_ERR(err);
    winogradConv5x5NCHWBNMishTransformKernel = clCreateKernel(progs->winogradConv5x5NCHWBNMishTransformProgram, "bnActTransform", &err);
    CHECK_ERR(err);
    winogradConv5x5NCHWBNMishScale8TransformKernel = clCreateKernel(progs->winogradConv5x5NCHWBNMishScale8TransformProgram, "bnActTransform", &err);
    CHECK_ERR(err);
    winogradConv5x5NCHWBNSiluTransformKernel = clCreateKernel(progs->winogradConv5x5NCHWBNSiluTransformProgram, "bnActTransform", &err);
    CHECK_ERR(err);
    winogradConv5x5NCHWUntransformKernel = clCreateKernel(progs->winogradConv5x5NCHWUntransformProgram, "untransform", &err);
    CHECK_ERR(err);

    scaleBiasMaskNCHWKernel = clCreateKernel(progs->scaleBiasMaskNCHWProgram, "scaleBiasMaskActNCHW", &err);
    CHECK_ERR(err);
    scaleBiasMaskReluNCHWKernel = clCreateKernel(progs->scaleBiasMaskReluNCHWProgram, "scaleBiasMaskActNCHW", &err);
    CHECK_ERR(err);
    scaleBiasMaskMishNCHWKernel = clCreateKernel(progs->scaleBiasMaskMishNCHWProgram, "scaleBiasMaskActNCHW", &err);
    CHECK_ERR(err);
    scaleBiasMaskMishScale8NCHWKernel = clCreateKernel(progs->scaleBiasMaskMishScale8NCHWProgram, "scaleBiasMaskActNCHW", &err);
    CHECK_ERR(err);
    scaleBiasMaskSiluNCHWKernel = clCreateKernel(progs->scaleBiasMaskSiluNCHWProgram, "scaleBiasMaskActNCHW", &err);
    CHECK_ERR(err);
    transformerRMSNormKernel = clCreateKernel(progs->transformerRMSNormProgram, "transformerRMSNorm", &err);
    CHECK_ERR(err);
    transformerSpatialRMSNormSumSqKernel = clCreateKernel(progs->transformerSpatialRMSNormSumSqProgram, "transformerSpatialRMSNormSumSq", &err);
    CHECK_ERR(err);
    transformerSpatialRMSNormReduceKernel = clCreateKernel(progs->transformerSpatialRMSNormReduceProgram, "transformerSpatialRMSNormReduce", &err);
    CHECK_ERR(err);
    transformerSpatialRMSNormApplyKernel = clCreateKernel(progs->transformerSpatialRMSNormApplyProgram, "transformerSpatialRMSNormApply", &err);
    CHECK_ERR(err);
    transformerApplyRoPEKernel = clCreateKernel(progs->transformerApplyRoPEProgram, "transformerApplyRoPE", &err);
    CHECK_ERR(err);
    transformerSwiGLUKernel = clCreateKernel(progs->transformerSwiGLUProgram, "transformerSwiGLU", &err);
    CHECK_ERR(err);
    addPointWiseKernel = clCreateKernel(progs->addPointWiseProgram, "addPointWise", &err);
    CHECK_ERR(err);
    sumChannelsNCHWKernel = clCreateKernel(progs->sumChannelsNCHWProgram, "sumChannelsNCHW", &err);
    CHECK_ERR(err);
    gPoolChannelsNCHWMaskKernel = clCreateKernel(progs->gPoolChannelsNCHWMaskProgram, "gPoolChannelsNCHWMask", &err);
    CHECK_ERR(err);
    valueHeadPoolChannelsNCHWKernel = clCreateKernel(progs->valueHeadPoolChannelsNCHWProgram, "valueHeadPoolChannelsNCHW", &err);
    CHECK_ERR(err);
    addChannelBiasesNCHWKernel = clCreateKernel(progs->addChannelBiasesNCHWProgram, "addChannelBiasesNCHW", &err);
    CHECK_ERR(err);
    addCBiasesNCKernel = clCreateKernel(progs->addCBiasesNCProgram, "addCBiasesNCAct", &err);
    CHECK_ERR(err);
    addCBiasesNCReluKernel = clCreateKernel(progs->addCBiasesNCReluProgram, "addCBiasesNCAct", &err);
    CHECK_ERR(err);
    addCBiasesNCMishKernel = clCreateKernel(progs->addCBiasesNCMishProgram, "addCBiasesNCAct", &err);
    CHECK_ERR(err);
    addCBiasesNCMishScale8Kernel = clCreateKernel(progs->addCBiasesNCMishScale8Program, "addCBiasesNCAct", &err);
    CHECK_ERR(err);
    addCBiasesNCSiluKernel = clCreateKernel(progs->addCBiasesNCSiluProgram, "addCBiasesNCAct", &err);
    CHECK_ERR(err);
    extractChannel0NCHWKernel = clCreateKernel(progs->extractChannel0NCHWProgram, "extractChannel0NCHW", &err);
    CHECK_ERR(err);
    xgemmDirectBatchedTTKernelAlwaysFP32 = clCreateKernel(progs->xgemmDirectProgramAlwaysFP32, "XgemmDirectBatchedTT", &err);
    CHECK_ERR(err);
    xgemmDirectStridedBatchedNNKernel = clCreateKernel(progs->xgemmDirectProgram, "XgemmDirectStridedBatchedNN", &err);
    CHECK_ERR(err);
    if(usingFP16TensorCores)
      xgemmBatchedNNKernel = clCreateKernel(progs->xgemmProgram, "hgemmWmmaBatched", &err);
    else
      xgemmBatchedNNKernel = clCreateKernel(progs->xgemmProgram, "XgemmBatched", &err);
    CHECK_ERR(err);
    if(usingFP16TensorCoresFor1x1) {
      hgemmWmmaNCHWKernel = clCreateKernel(progs->hgemmWmmaNCHWProgram, "hgemmWmmaNCHW", &err);
      CHECK_ERR(err);
    }
  }

  ~ComputeHandleInternal();

  ComputeHandleInternal() = delete;
  ComputeHandleInternal(const ComputeHandleInternal&) = delete;
  ComputeHandleInternal& operator=(const ComputeHandleInternal&) = delete;

  const TransformerAttentionKernelSet* getOrCreateAttnKernels(int qHeadDim, int vHeadDim);

  int getXGemmMPaddingMult() const {
    return tuneParams.getXGemmMPaddingMult(usingFP16Compute,usingFP16TensorCores);
  }
  int getXGemmNPaddingMult() const {
    return tuneParams.getXGemmNPaddingMult(usingFP16Compute,usingFP16TensorCores);
  }
  int getXGemmKPaddingMult() const {
    return tuneParams.getXGemmKPaddingMult(usingFP16Compute,usingFP16TensorCores);
  }
  int getHGemmWmmaNCHWRequiredCDivisor() const {
    return tuneParams.hGemmWmmaNCHW.getRequiredCDivisor();
  }

  string getFP16CompileOptions() const {
    string opts;
    if(usingFP16Storage)
      opts += OpenCLKernels::fp16StorageDefine;
    if(usingFP16Compute)
      opts += OpenCLKernels::fp16ComputeDefine;
    return opts;
  }
};

static cl_mem createReadOnlyBuffer(ComputeHandleInternal* handle, vector<float>& data, bool useFP16) {
  if(useFP16) {
    vector<half_t> dataHalf(data.size());
    for(size_t i = 0; i<data.size(); i++)
      dataHalf[i] = half_float::half_cast<half_t>(data[i]);
    return createReadOnlyBuffer(handle->clContext,dataHalf);
  }
  else
    return createReadOnlyBuffer(handle->clContext,data);
}
static cl_mem createReadWriteBuffer(ComputeHandleInternal* handle, vector<float>& data, bool useFP16) {
  if(useFP16) {
    vector<half_t> dataHalf(data.size());
    for(size_t i = 0; i<data.size(); i++)
      dataHalf[i] = half_float::half_cast<half_t>(data[i]);
    return createReadWriteBuffer(handle->clContext,dataHalf);
  }
  else
    return createReadWriteBuffer(handle->clContext,data);
}
static cl_mem createReadWriteBuffer(ComputeHandleInternal* handle, size_t numElts, bool useFP16) {
  if(useFP16)
    return createReadWriteBufferHalf(handle->clContext,numElts);
  else
    return createReadWriteBufferFloat(handle->clContext,numElts);
}

static void addChannelBiases(ComputeHandleInternal* handle, cl_mem src, cl_mem bias, int ncSize, int nnXYLen) {
  cl_int err;
  int xyEltsPerThread = handle->tuneParams.addChannelBiasesNCHW.XY_ELTS_PER_THREAD;
  int ncEltsPerThread = handle->tuneParams.addChannelBiasesNCHW.NC_ELTS_PER_THREAD;
  size_t xyThreads = ((size_t)nnXYLen + xyEltsPerThread - 1) / xyEltsPerThread;
  size_t ncThreads = ((size_t)ncSize + ncEltsPerThread - 1) / ncEltsPerThread;

  static constexpr int nKernelDims = 2;
  size_t globalSizes[nKernelDims] = {roundUpToMultiple(xyThreads, (size_t)32), ncThreads};
  size_t localSizes[nKernelDims] = {32, 1};

  cl_kernel kernel = handle->addChannelBiasesNCHWKernel;
  clSetKernelArg(kernel, 0, sizeof(cl_mem), (const void *)&src);
  clSetKernelArg(kernel, 1, sizeof(cl_mem), (const void *)&bias);
  clSetKernelArg(kernel, 2, sizeof(int), (const void *)&ncSize);
  clSetKernelArg(kernel, 3, sizeof(int), (const void *)&nnXYLen);

  MAYBE_EVENT;
  err = clEnqueueNDRangeKernel(
    handle->commandQueue, kernel, nKernelDims, NULL, globalSizes, localSizes, 0, NULL, MAYBE_EVENTREF
  );
  CHECK_ERR(err);
  MAYBE_PROFILE("AddChannelBiases");
  MAYBE_FREE_EVENT;
}

// The elementwise/transformer OpenCL kernels index buffers with 32-bit int. For every size KataGo
// runs the total element count fits comfortably, but guard the product so an extreme size fails
// loudly rather than silently overflowing into out-of-bounds access. Computes in int64, throws if it
// would not fit in a positive int, and returns it as int for the kernel arg.
static int checkedTotalElts(int64_t a, int64_t b, int64_t c, const char* whatKernel) {
  int64_t total = a * b * c;
  if(total > TensorLimits::MAX_ELEMENTS_INT32_INDEXED)
    throw StringError(
      std::string(whatKernel) + ": total element count " + Global::int64ToString(total) +
      " exceeds the 32-bit index limit used by this kernel");
  return (int)total;
}

static void addPointWise(ComputeHandleInternal* handle, cl_mem acc, cl_mem value, int totalSize) {
  cl_int err;
  MAYBE_EVENT;
  err = OpenCLHelpers::doAddPointWise(handle->addPointWiseKernel, handle->commandQueue, handle->tuneParams, acc, value, totalSize, MAYBE_EVENTREF);
  CHECK_ERR(err);
  MAYBE_PROFILE("AddPointWise");
  MAYBE_FREE_EVENT;
}

static void performGPoolMask(ComputeHandleInternal* handle, int batchSize, int gpoolChannels, int nnXYLen, cl_mem gpoolConvOut, cl_mem gpoolConcat, cl_mem mask, cl_mem maskSum) {
  cl_int err;
  MAYBE_EVENT;
  err = OpenCLHelpers::performGPoolMask(
    handle->gPoolChannelsNCHWMaskKernel,
    handle->commandQueue,
    handle->tuneParams,
    batchSize, gpoolChannels, nnXYLen,
    gpoolConvOut, gpoolConcat, mask, maskSum,
    MAYBE_EVENTREF
  );
  CHECK_ERR(err);
  MAYBE_PROFILE("PerformGPoolMask");
  MAYBE_FREE_EVENT;
}

static void performValueHeadPool(ComputeHandleInternal* handle, int batchSize, int gpoolChannels, int nnXYLen, cl_mem gpoolConvOut, cl_mem gpoolConcat, cl_mem maskSum) {
  cl_int err;
  MAYBE_EVENT;
  err = OpenCLHelpers::performValueHeadPool(
    handle->valueHeadPoolChannelsNCHWKernel,
    handle->commandQueue,
    handle->tuneParams,
    batchSize, gpoolChannels, nnXYLen,
    gpoolConvOut, gpoolConcat, maskSum,
    MAYBE_EVENTREF
  );
  CHECK_ERR(err);
  MAYBE_PROFILE("PerformVHPool");
  MAYBE_FREE_EVENT;
}


#ifdef DEBUG_INTERMEDIATE_VALUES
static void debugPrint2D(const string& name, ComputeHandleInternal* handle, cl_mem deviceBuf, int batchSize, int cSize) {
  vector<float> values;
  blockingReadBuffer(handle->commandQueue, deviceBuf, batchSize * cSize, values);
  DebugPrint::print2DSummary(name, values.data(), batchSize, cSize);
#ifdef DEBUG_INTERMEDIATE_VALUES_VERBOSE
  DebugPrint::print2DVerbose(name, values.data(), batchSize, cSize);
#endif
}

// Print spatial NCHW tensor with padded spatial dimension.
// If maskBuf is provided, reads it from device for stats. Otherwise builds mask from valid region.
static void debugPrint3D(const string& name, ComputeHandleInternal* handle, cl_mem deviceBuf, int batchSize, int cSize, cl_mem maskBuf = NULL) {
  int paddedNNXYLen = handle->paddedNNXYLen;
  bool useFP16 = handle->usingFP16Storage;
  vector<float> values;
  blockingReadBuffer(handle->commandQueue, deviceBuf, batchSize * cSize * paddedNNXYLen, values, useFP16);

  vector<float> mask;
  if(maskBuf != NULL) {
    blockingReadBuffer(handle->commandQueue, maskBuf, batchSize * paddedNNXYLen, mask, useFP16);
  }
  else {
    // Build mask from valid region
    int nnXLen = handle->nnXLen;
    int nnYLen = handle->nnYLen;
    mask.resize(batchSize * paddedNNXYLen, 0.0f);
    for(int n = 0; n < batchSize; n++)
      for(int y = 0; y < nnYLen; y++)
        for(int x = 0; x < nnXLen; x++)
          mask[n * paddedNNXYLen + y * nnXLen + x] = 1.0f;
  }

  DebugPrint::print3DSummary(name, values.data(), batchSize, cSize, paddedNNXYLen, "NCS", batchSize, paddedNNXYLen, mask.data());
#ifdef DEBUG_INTERMEDIATE_VALUES_VERBOSE
  DebugPrint::print3DVerbose(name, values.data(), batchSize, cSize, paddedNNXYLen, "NCS");
#endif
}
#endif

//--------------------------------------------------------------

struct ScratchBuffers {

  const size_t batchXYFloatBytes;
  const size_t batchFloatBytes;
  const size_t batchXYBytes;
  const size_t batchBytes;

  ComputeHandleInternal* handle;
  SimpleAllocator<cl_mem>* allocator;

  ScratchBuffers() = delete;
  ScratchBuffers(const ScratchBuffers&) = delete;
  ScratchBuffers& operator=(const ScratchBuffers&) = delete;

  ScratchBuffers(ComputeHandleInternal* handle_, int maxBatchSize)
    : batchXYFloatBytes((size_t)maxBatchSize * handle_->paddedNNXYLen * sizeof(float)),
      batchFloatBytes((size_t)maxBatchSize * sizeof(float)),
      batchXYBytes((size_t)maxBatchSize * handle_->paddedNNXYLen * (handle_->usingFP16Storage ? sizeof(half_t) : sizeof(float))),
      batchBytes((size_t)maxBatchSize * (handle_->usingFP16Storage ? sizeof(half_t) : sizeof(float))),
      handle(handle_)
  {
    std::function<cl_mem(size_t)> allocateFunc = [this](size_t size) {
      return createReadWriteBufferBytes(handle->clContext, size);
    };
    std::function<void(cl_mem)> releaseFunc = [this](cl_mem buf) {
      clReleaseMemObject(buf);
    };

    allocator = new SimpleAllocator<cl_mem>(allocateFunc, releaseFunc);
  }
  ~ScratchBuffers() {
    delete allocator;
  }

  size_t getBufSizeXY(int channels) const {
    return channels * batchXYBytes;
  }
  size_t getBufSizeXYFloat(int channels) const {
    return channels * batchXYFloatBytes;
  }
  size_t getBufSizeFloat(int channels) const {
    return channels * batchFloatBytes;
  }
  size_t getBufSize(int channels) const {
    return channels * batchBytes;
  }

};

//--------------------------------------------------------------

struct ConvWorkspaceEltsNeeded {
  size_t size1;
  size_t size2;
  ConvWorkspaceEltsNeeded()
    :size1(0),size2(0)
  {}
  ConvWorkspaceEltsNeeded(size_t s1, size_t s2)
    :size1(s1),size2(s2)
  {}
  static ConvWorkspaceEltsNeeded getMax(ConvWorkspaceEltsNeeded a, ConvWorkspaceEltsNeeded b) {
    return ConvWorkspaceEltsNeeded(std::max(a.size1,b.size1),std::max(a.size2,b.size2));
  }
};

//--------------------------------------------------------------

struct BatchNormLayer {
  const string name;
  const int numChannels;
  const float epsilon;
  const int activation;

  const int paddedNNXYLen;
  cl_mem mergedScaleBuf;
  cl_mem mergedBiasBuf;

  static constexpr int nKernelDims = 2;
  size_t globalSizes[nKernelDims];

  BatchNormLayer(
    ComputeHandleInternal* handle,
    const BatchNormLayerDesc* desc,
    const ActivationLayerDesc* actDesc,
    bool useFP16
  ) :
    name(desc->name),
    numChannels(desc->numChannels),
    epsilon(desc->epsilon),
    activation(actDesc->activation),
    paddedNNXYLen(handle->paddedNNXYLen)
  {
    testAssert(desc->mean.size() == numChannels);
    testAssert(desc->variance.size() == numChannels);
    testAssert(desc->scale.size() == numChannels);
    testAssert(desc->bias.size() == numChannels);
    testAssert(desc->mergedScale.size() == numChannels);
    testAssert(desc->mergedBias.size() == numChannels);

    std::vector<float> mergedScale = desc->mergedScale;
    std::vector<float> mergedBias = desc->mergedBias;
    mergedScaleBuf = createReadOnlyBuffer(handle,mergedScale,useFP16);
    mergedBiasBuf = createReadOnlyBuffer(handle,mergedBias,useFP16);

    globalSizes[0] = powerOf2ify(paddedNNXYLen);
    globalSizes[1] = powerOf2ify(numChannels);
  }

  ~BatchNormLayer() {
    clReleaseMemObject(mergedScaleBuf);
    clReleaseMemObject(mergedBiasBuf);
  }

  void apply(ComputeHandleInternal* handle, int batchSize, cl_mem input, cl_mem output, cl_mem mask) const {
    cl_kernel kernel;
    if(activation == ACTIVATION_IDENTITY)
      kernel = handle->scaleBiasMaskNCHWKernel;
    else if(activation == ACTIVATION_RELU)
      kernel = handle->scaleBiasMaskReluNCHWKernel;
    else if(activation == ACTIVATION_MISH)
      kernel = handle->scaleBiasMaskMishNCHWKernel;
    else if(activation == ACTIVATION_MISH_SCALE8)
      kernel = handle->scaleBiasMaskMishScale8NCHWKernel;
    else if(activation == ACTIVATION_SILU)
      kernel = handle->scaleBiasMaskSiluNCHWKernel;
    else {
      assert(false);
      Global::fatalError("bad activation");
    }

    clSetKernelArg(kernel, 0, sizeof(cl_mem), (const void *)&input);
    clSetKernelArg(kernel, 1, sizeof(cl_mem), (const void *)&output);
    clSetKernelArg(kernel, 2, sizeof(cl_mem), (const void *)&mergedScaleBuf);
    clSetKernelArg(kernel, 3, sizeof(cl_mem), (const void *)&mergedBiasBuf);
    clSetKernelArg(kernel, 4, sizeof(cl_mem), (const void *)&mask);
    clSetKernelArg(kernel, 5, sizeof(int), (const void *)&batchSize);
    clSetKernelArg(kernel, 6, sizeof(int), (const void *)&numChannels);
    clSetKernelArg(kernel, 7, sizeof(int), (const void *)&paddedNNXYLen);

    cl_int err;
    size_t* localSizes = NULL; //TODO actually pick these with tuning? Or fuse with conv untransform?
    MAYBE_EVENT;
    err = clEnqueueNDRangeKernel(
      handle->commandQueue, kernel, nKernelDims, NULL, globalSizes, localSizes, 0, NULL, MAYBE_EVENTREF
    );
    CHECK_ERR(err);
    MAYBE_PROFILE("BatchNorm");
    MAYBE_FREE_EVENT;
  }

  BatchNormLayer() = delete;
  BatchNormLayer(const BatchNormLayer&) = delete;
  BatchNormLayer& operator=(const BatchNormLayer&) = delete;
};

//--------------------------------------------------------------

struct ConvLayer {
  const string name;
  const int convYSize;
  const int convXSize;
  const int convYRadius;
  const int convXRadius;
  const int inChannels;
  const int outChannels;
  const int dilationY;
  const int dilationX;

  const int nnXLen;
  const int nnYLen;
  const int paddedNNXYLen;

  bool usingHGemmWmmaNCHW; // For 1x1 convs

  int numTilesX;
  int numTilesY;
  int inTileXYSize;
  int outTileXYSize;

  cl_mem filter;

  static constexpr int nKernelDims = 3;

  ConvLayer(
    ComputeHandleInternal* handle,
    const ConvLayerDesc* desc,
    int nnX,
    int nnY,
    bool useFP16
  ) :
    name(desc->name),
    convYSize(desc->convYSize),
    convXSize(desc->convXSize),
    convYRadius(desc->convYSize / 2),
    convXRadius(desc->convXSize / 2),
    inChannels(desc->inChannels),
    outChannels(desc->outChannels),
    dilationY(desc->dilationY),
    dilationX(desc->dilationX),
    nnXLen(nnX),
    nnYLen(nnY),
    paddedNNXYLen(handle->paddedNNXYLen)
  {
    testAssert(convXSize % 2 == 1);
    testAssert(convYSize % 2 == 1);
    if(dilationX != 1 || dilationY != 1)
      throw StringError("OpenCL backend: Encountered convolution dilation factors other than 1, not supported");

    //Initial values unless overrided below
    usingHGemmWmmaNCHW = false;
    numTilesX = 0;
    numTilesY = 0;
    inTileXYSize = 0;
    outTileXYSize = 0;

    if(convXSize == 1 && convYSize == 1) {
      //ic,oc
      vector<float> transWeights(inChannels * outChannels);
      for(int oc = 0; oc < outChannels; oc++) {
        for(int ic = 0; ic < inChannels; ic++) {
          transWeights[ic * outChannels + oc] = desc->weights[oc * inChannels + ic];
        }
      }
      filter = createReadOnlyBuffer(handle,transWeights,useFP16);
      if(handle->usingFP16TensorCoresFor1x1) {
        if(inChannels % handle->getHGemmWmmaNCHWRequiredCDivisor() == 0 && outChannels % handle->getHGemmWmmaNCHWRequiredCDivisor() == 0) {
          usingHGemmWmmaNCHW = true;
        }
      }
    }
    else if((convXSize == 3 && convYSize == 3) || (convXSize == 5 && convYSize == 5)) {
      int inTileXSize = convXSize == 3 ? handle->tuneParams.conv3x3.INTILE_XSIZE : handle->tuneParams.conv5x5.INTILE_XSIZE;
      int inTileYSize = convYSize == 3 ? handle->tuneParams.conv3x3.INTILE_YSIZE : handle->tuneParams.conv5x5.INTILE_YSIZE;
      int outTileXSize = convXSize == 3 ? handle->tuneParams.conv3x3.OUTTILE_XSIZE : handle->tuneParams.conv5x5.OUTTILE_XSIZE;
      int outTileYSize = convYSize == 3 ? handle->tuneParams.conv3x3.OUTTILE_YSIZE : handle->tuneParams.conv5x5.OUTTILE_YSIZE;

      int outChannelsPadded = roundUpToMultipleInt(outChannels, handle->getXGemmNPaddingMult());
      int inChannelsPadded = roundUpToMultipleInt(inChannels, handle->getXGemmKPaddingMult());

      numTilesX = (nnXLen + outTileXSize - 1) / outTileXSize;
      numTilesY = (nnYLen + outTileYSize - 1) / outTileYSize;
      inTileXYSize = inTileXSize * inTileYSize;
      outTileXYSize = outTileXSize * outTileYSize;

      static constexpr int maxTileXSize = 6;
      static constexpr int maxTileYSize = 6;

      testAssert((convXSize == 3 && convYSize == 3) ? (inTileXSize == 4 && outTileXSize == 2) || (inTileXSize == 6 && outTileXSize == 4) : true);
      testAssert((convXSize == 5 && convYSize == 5) ? (inTileYSize == 6 && outTileYSize == 2) : true);

      //INTILE_YSIZE, INTILE_XSIZE, ic, oc
      vector<float> transWeights(inTileXYSize * inChannelsPadded * outChannelsPadded);
      auto transform3x3_4 = [](float& a0, float& a1, float& a2, float& a3) {
        float z0 = a0; float z1 = a1; float z2 = a2;
        a0 = z0;
        a1 = 0.5f * (z0 + z1 + z2);
        a2 = 0.5f * (z0 - z1 + z2);
        a3 = z2;
      };
      auto transform3x3_6 = [](float& a0, float& a1, float& a2, float& a3, float& a4, float& a5) {
        float z0 = a0; float z1 = a1; float z2 = a2;
        // Low error winograd
        // double sqrt2 = sqrt(2.0);
        // a0 = z0;
        // a1 = (float)( (1.0 / 3.0) * (-2.0*z0 - sqrt2*z1 - z2) );
        // a2 = (float)( (1.0 / 3.0) * (-2.0*z0 + sqrt2*z1 - z2) );
        // a3 = (float)( (1.0 / 6.0) * (z0 + sqrt2*z1 + 2.0*z2) );
        // a4 = (float)( (1.0 / 6.0) * (z0 - sqrt2*z1 + 2.0*z2) );
        // a5 = z2;
        a0 = 0.25f * z0;
        a1 = (float)( (1.0 / 6.0) * (-z0 - z1 - z2) );
        a2 = (float)( (1.0 / 6.0) * (-z0 + z1 - z2) );
        a3 = (float)( (1.0 / 24.0) * (z0 + 2.0*z1 + 4.0*z2) );
        a4 = (float)( (1.0 / 24.0) * (z0 - 2.0*z1 + 4.0*z2) );
        a5 = 1.0f * z2;
      };
      auto transform5x5_6 = [](float& a0, float& a1, float& a2, float& a3, float& a4, float& a5) {
        float z0 = a0; float z1 = a1; float z2 = a2; float z3 = a3; float z4 = a4;
        a0 = 0.25f * z0;
        a1 = (float)( (1.0 / 6.0) * (-z0 - z1 - z2 - z3 - z4) );
        a2 = (float)( (1.0 / 6.0) * (-z0 + z1 - z2 + z3 - z4) );
        a3 = (float)( (1.0 / 24.0) * (z0 + 2.0*z1 + 4.0*z2 + 8.0*z3 + 16.0*z4) );
        a4 = (float)( (1.0 / 24.0) * (z0 - 2.0*z1 + 4.0*z2 - 8.0*z3 + 16.0*z4) );
        a5 = 1.0f * z4;
      };

      for(int oc = 0; oc < outChannelsPadded; oc++) {
        for(int ic = 0; ic < inChannelsPadded; ic++) {
          float tmp[maxTileYSize][maxTileXSize];
          for(int subY = 0; subY < convYSize; subY++) {
            for(int subX = 0; subX < convXSize; subX++) {
              if(oc < outChannels && ic < inChannels)
                tmp[subY][subX] = desc->weights[((oc * inChannels + ic) * convYSize + subY) * convXSize + subX];
              else
                tmp[subY][subX] = 0.0f;
            }
          }

          if(convXSize == 3 && inTileXSize == 4) {
            for(int subY = 0; subY < convYSize; subY++)
              transform3x3_4(tmp[subY][0], tmp[subY][1], tmp[subY][2], tmp[subY][3]);
          }
          else if(convXSize == 3 && inTileXSize == 6) {
            for(int subY = 0; subY < convYSize; subY++)
              transform3x3_6(tmp[subY][0], tmp[subY][1], tmp[subY][2], tmp[subY][3], tmp[subY][4], tmp[subY][5]);
          }
          else if(convXSize == 5 && inTileXSize == 6) {
            for(int subY = 0; subY < convYSize; subY++)
              transform5x5_6(tmp[subY][0], tmp[subY][1], tmp[subY][2], tmp[subY][3], tmp[subY][4], tmp[subY][5]);
          }

          if(convYSize == 3 && inTileYSize == 4) {
            for(int subX = 0; subX < inTileXSize; subX++)
              transform3x3_4(tmp[0][subX], tmp[1][subX], tmp[2][subX], tmp[3][subX]);
          }
          else if(convYSize == 3 && inTileYSize == 6) {
            for(int subX = 0; subX < inTileXSize; subX++)
              transform3x3_6(tmp[0][subX], tmp[1][subX], tmp[2][subX], tmp[3][subX], tmp[4][subX], tmp[5][subX]);
          }
          else if(convYSize == 5 && inTileYSize == 6) {
            for(int subX = 0; subX < inTileXSize; subX++)
              transform5x5_6(tmp[0][subX], tmp[1][subX], tmp[2][subX], tmp[3][subX], tmp[4][subX], tmp[5][subX]);
          }

          for(int subY = 0; subY < inTileYSize; subY++) {
            for(int subX = 0; subX < inTileXSize; subX++) {
              transWeights[((subY*inTileXSize + subX)*inChannelsPadded + ic)*outChannelsPadded + oc] = tmp[subY][subX];
            }
          }
        }
      }

      filter = createReadOnlyBuffer(handle,transWeights,useFP16);
    }
    else {
      vector<float> weights = desc->weights;
      filter = createReadOnlyBuffer(handle,weights,useFP16);
    }
  }

  ~ConvLayer() {
    clReleaseMemObject(filter);
  }

  ConvWorkspaceEltsNeeded requiredConvWorkspaceElts(ComputeHandleInternal* handle, size_t maxBatchSize) const {
    ConvWorkspaceEltsNeeded elts;
    // Winograd workspace for 3x3/5x5 convolutions
    int numTilesTotalPadded = roundUpToMultipleInt(maxBatchSize * numTilesX * numTilesY, handle->getXGemmMPaddingMult());
    int outChannelsPadded = roundUpToMultipleInt(outChannels, handle->getXGemmNPaddingMult());
    int inChannelsPadded = roundUpToMultipleInt(inChannels, handle->getXGemmKPaddingMult());
    elts = ConvWorkspaceEltsNeeded(
      (size_t)numTilesTotalPadded * inChannelsPadded * inTileXYSize,
      (size_t)numTilesTotalPadded * outChannelsPadded * inTileXYSize
    );
    // No separate pad buffer needed for WMMA 1x1 - input is pre-padded to paddedNNXYLen
    return elts;
  }

  void apply(ComputeHandleInternal* handle, int batchSize, cl_mem input, cl_mem output, cl_mem convWorkspace, cl_mem convWorkspace2) const {
    if(convXSize == 1 && convYSize == 1) {
      if(!usingHGemmWmmaNCHW) {
        int filterStride = 0; //Reuse same filter for all matrices in batch
        int inputStride = paddedNNXYLen * inChannels;
        int outputStride = paddedNNXYLen * outChannels;
        cl_int err;
        MAYBE_EVENT;
        err = doStridedBatchedXGemmDirect_KM_KN_NM(
          handle->xgemmDirectStridedBatchedNNKernel,
          handle->commandQueue,
          handle->tuneParams,
          paddedNNXYLen, outChannels, inChannels,
          inputStride, filterStride, outputStride,
          input, filter, output,
          batchSize,
          MAYBE_EVENTREF
        );
        CHECK_ERR(err);
        MAYBE_PROFILE("MATMULCONV1x1");
        MAYBE_FREE_EVENT;
      }
      else {
        // Input is already padded to paddedNNXYLen which satisfies WMMA alignment
        cl_int err;
        MAYBE_EVENT;
        err = doHGemmWmma_NCHW_ICOC(
          handle->hgemmWmmaNCHWKernel,
          handle->commandQueue,
          handle->tuneParams,
          batchSize, inChannels, paddedNNXYLen, outChannels,
          input, filter, output,
          MAYBE_EVENTREF
        );
        CHECK_ERR(err);
        MAYBE_PROFILE("HGEMM1x1");
        MAYBE_FREE_EVENT;
      }
    }
    else if((convXSize == 3 && convYSize == 3) || (convXSize == 5 && convYSize == 5)) {

      {
        cl_int err;
        MAYBE_EVENT;
        err = doWinogradTransform(
          (convXSize == 3 && convYSize == 3) ?
          handle->winogradConv3x3NCHWTransformKernel :
          handle->winogradConv5x5NCHWTransformKernel,
          handle->commandQueue,
          handle->tuneParams,
          input,convWorkspace,
          nnXLen,nnYLen,paddedNNXYLen,
          batchSize,numTilesX,numTilesY,handle->getXGemmMPaddingMult(), //M in gemm
          inChannels,handle->getXGemmKPaddingMult(),                    //K in gemm
          convXSize,
          MAYBE_EVENTREF
        );
        CHECK_ERR(err);
        if(convXSize == 3 && convYSize == 3) { MAYBE_PROFILE("3x3TRANSFORM"); }
        else { MAYBE_PROFILE("5x5TRANSFORM"); }
        MAYBE_FREE_EVENT;
      }

      {
        int numTilesTotalPadded = roundUpToMultipleInt(batchSize * numTilesX * numTilesY, handle->getXGemmMPaddingMult());
        int outChannelsPadded = roundUpToMultipleInt(outChannels, handle->getXGemmNPaddingMult());
        int inChannelsPadded = roundUpToMultipleInt(inChannels, handle->getXGemmKPaddingMult());

        cl_int err;
        MAYBE_EVENT;
        if(handle->usingFP16TensorCores) {
          err = doBatchedHGemmWmma_KM_KN_NM(
            handle->xgemmBatchedNNKernel,
            handle->commandQueue,
            handle->tuneParams,
            numTilesTotalPadded, outChannelsPadded, inChannelsPadded,
            convWorkspace, filter, convWorkspace2,
            inTileXYSize,
            MAYBE_EVENTREF
          );
        }
        else {
          err = doBatchedXGemm_KM_KN_NM(
            handle->xgemmBatchedNNKernel,
            handle->commandQueue,
            handle->usingFP16Compute ? handle->tuneParams.xGemm16 : handle->tuneParams.xGemm,
            numTilesTotalPadded, outChannelsPadded, inChannelsPadded,
            convWorkspace, filter, convWorkspace2,
            inTileXYSize,
            MAYBE_EVENTREF
          );
        }
        CHECK_ERR(err);
        if(convXSize == 3 && convYSize == 3) { MAYBE_PROFILE("MATMULCONV3x3"); }
        else { MAYBE_PROFILE("MATMULCONV5x5"); }
        MAYBE_FREE_EVENT;
      }

      {
        cl_int err;
        MAYBE_EVENT;
        err = doWinogradUntransform(
          (convXSize == 3 && convYSize == 3) ?
          handle->winogradConv3x3NCHWUntransformKernel :
          handle->winogradConv5x5NCHWUntransformKernel,
          handle->commandQueue,
          handle->tuneParams,
          convWorkspace2,output,
          nnXLen,nnYLen,paddedNNXYLen,
          batchSize,numTilesX,numTilesY,handle->getXGemmMPaddingMult(), //M in gemm
          outChannels,handle->getXGemmNPaddingMult(),                   //N in gemm
          convXSize,
          MAYBE_EVENTREF
        );
        CHECK_ERR(err);
        if(convXSize == 3 && convYSize == 3) { MAYBE_PROFILE("3x3UNTRANSFORM"); }
        else { MAYBE_PROFILE("5x5UNTRANSFORM"); }
        MAYBE_FREE_EVENT;
      }

    }

    else {
      cl_kernel kernel = handle->conv2dNCHWKernel;
      clSetKernelArg(kernel, 0, sizeof(cl_mem), (const void *)&input);
      clSetKernelArg(kernel, 1, sizeof(cl_mem), (const void *)&filter);
      clSetKernelArg(kernel, 2, sizeof(cl_mem), (const void *)&output);

      //TODO throw this all away and just use winograd entirely
      static const size_t TILE_XSIZE = 32;
      static const size_t TILE_YSIZE = 4;
      static const size_t TILE_CHANNELS = 4;
      const size_t inputTileXSize = TILE_XSIZE + 2*convXRadius;
      const size_t inputTileYSize = TILE_YSIZE + 2*convYRadius;
      clSetKernelArg(kernel, 3, sizeof(float) * TILE_CHANNELS * inputTileXSize * inputTileYSize, NULL);
      clSetKernelArg(kernel, 4, sizeof(float) * TILE_XSIZE * TILE_YSIZE, NULL);
      clSetKernelArg(kernel, 5, sizeof(int), (const void *)&batchSize);
      clSetKernelArg(kernel, 6, sizeof(int), (const void *)&nnXLen);
      clSetKernelArg(kernel, 7, sizeof(int), (const void *)&nnYLen);
      clSetKernelArg(kernel, 8, sizeof(int), (const void *)&outChannels);
      clSetKernelArg(kernel, 9, sizeof(int), (const void *)&inChannels);
      clSetKernelArg(kernel, 10, sizeof(int), (const void *)&convXRadius);
      clSetKernelArg(kernel, 11, sizeof(int), (const void *)&convYRadius);
      clSetKernelArg(kernel, 12, sizeof(int), (const void *)&paddedNNXYLen);

      static const int workPerThreadX = 1;
      static const int workPerThreadY = 1;
      size_t localSizes[nKernelDims];
      localSizes[0] = TILE_XSIZE / workPerThreadX;
      localSizes[1] = TILE_YSIZE / workPerThreadY;
      localSizes[2] = 1;

      size_t globalSizes[nKernelDims];
      globalSizes[0] = roundUpToMultiple(nnXLen,TILE_XSIZE);
      globalSizes[1] = roundUpToMultiple(nnYLen,TILE_YSIZE);
      globalSizes[2] = outChannels;

      cl_int err;
      MAYBE_EVENT;
      err = clEnqueueNDRangeKernel(
        handle->commandQueue, kernel, nKernelDims, NULL, globalSizes, localSizes, 0, NULL, MAYBE_EVENTREF
      );
      CHECK_ERR(err);
      if(convXRadius == 2 && convYRadius == 2) {
        MAYBE_PROFILE("CONV5");
      }
      else {
        MAYBE_PROFILE("CONV");
      }
      MAYBE_FREE_EVENT;
    }
  }

  bool canApplyWithBNAct() const {
    return (convXSize == 3 && convYSize == 3) || (convXSize == 5 && convYSize == 5);
  }

  void applyWithBNAct(
    ComputeHandleInternal* handle, const BatchNormLayer* bnLayer, int batchSize,
    cl_mem input, cl_mem output, cl_mem mask, cl_mem convWorkspace, cl_mem convWorkspace2
  ) const {
    if((convXSize == 3 && convYSize == 3) || (convXSize == 5 && convYSize == 5)) {
      {
        cl_kernel bnActKernel;
        if(convXSize == 3 && convYSize == 3) {
          if(bnLayer->activation == ACTIVATION_RELU)
            bnActKernel = handle->winogradConv3x3NCHWBNReluTransformKernel;
          else if(bnLayer->activation == ACTIVATION_MISH)
            bnActKernel = handle->winogradConv3x3NCHWBNMishTransformKernel;
          else if(bnLayer->activation == ACTIVATION_SILU)
            bnActKernel = handle->winogradConv3x3NCHWBNSiluTransformKernel;
          else if(bnLayer->activation == ACTIVATION_MISH_SCALE8)
            bnActKernel = handle->winogradConv3x3NCHWBNMishScale8TransformKernel;
          else
            throw StringError("ConvLayer::applyWithBNAct: Unsupported activation for 3x3 conv: " + Global::intToString(bnLayer->activation));
        }
        else {
          if(bnLayer->activation == ACTIVATION_RELU)
            bnActKernel = handle->winogradConv5x5NCHWBNReluTransformKernel;
          else if(bnLayer->activation == ACTIVATION_MISH)
            bnActKernel = handle->winogradConv5x5NCHWBNMishTransformKernel;
          else if(bnLayer->activation == ACTIVATION_SILU)
            bnActKernel = handle->winogradConv5x5NCHWBNSiluTransformKernel;
          else if(bnLayer->activation == ACTIVATION_MISH_SCALE8)
            bnActKernel = handle->winogradConv5x5NCHWBNMishScale8TransformKernel;
          else
            throw StringError("ConvLayer::applyWithBNAct: Unsupported activation for 5x5 conv: " + Global::intToString(bnLayer->activation));
        }
        cl_int err;
        MAYBE_EVENT;
        err = doWinogradTransformWithBNAct(
          bnActKernel,
          handle->commandQueue,
          handle->tuneParams,
          input,convWorkspace,
          bnLayer->mergedScaleBuf,
          bnLayer->mergedBiasBuf,
          mask,
          nnXLen,nnYLen,paddedNNXYLen,
          batchSize,numTilesX,numTilesY,handle->getXGemmMPaddingMult(), //M in gemm
          inChannels,handle->getXGemmKPaddingMult(),                    //K in gemm
          convXSize,
          MAYBE_EVENTREF
        );
        CHECK_ERR(err);
        if(convXSize == 3 && convYSize == 3) { MAYBE_PROFILE("3x3TRANSFORMBNACT"); }
        else { MAYBE_PROFILE("5x5TRANSFORMBNACT"); }
        MAYBE_FREE_EVENT;
      }

      {
        int numTilesTotalPadded = roundUpToMultipleInt(batchSize * numTilesX * numTilesY, handle->getXGemmMPaddingMult());
        int outChannelsPadded = roundUpToMultipleInt(outChannels, handle->getXGemmNPaddingMult());
        int inChannelsPadded = roundUpToMultipleInt(inChannels, handle->getXGemmKPaddingMult());

        cl_int err;
        MAYBE_EVENT;
        if(handle->usingFP16TensorCores) {
          err = doBatchedHGemmWmma_KM_KN_NM(
            handle->xgemmBatchedNNKernel,
            handle->commandQueue,
            handle->tuneParams,
            numTilesTotalPadded, outChannelsPadded, inChannelsPadded,
            convWorkspace, filter, convWorkspace2,
            inTileXYSize,
            MAYBE_EVENTREF
          );
        }
        else {
          err = doBatchedXGemm_KM_KN_NM(
            handle->xgemmBatchedNNKernel,
            handle->commandQueue,
            handle->usingFP16Compute ? handle->tuneParams.xGemm16 : handle->tuneParams.xGemm,
            numTilesTotalPadded, outChannelsPadded, inChannelsPadded,
            convWorkspace, filter, convWorkspace2,
            inTileXYSize,
            MAYBE_EVENTREF
          );
        }
        CHECK_ERR(err);
        if(convXSize == 3 && convYSize == 3) { MAYBE_PROFILE("MATMULCONV3x3BNACT"); }
        else { MAYBE_PROFILE("MATMULCONV5x5BNACT"); }
        MAYBE_FREE_EVENT;
      }

      {
        cl_int err;
        MAYBE_EVENT;
        err = doWinogradUntransform(
          (convXSize == 3 && convYSize == 3) ?
          handle->winogradConv3x3NCHWUntransformKernel :
          handle->winogradConv5x5NCHWUntransformKernel,
          handle->commandQueue,
          handle->tuneParams,
          convWorkspace2,output,
          nnXLen,nnYLen,paddedNNXYLen,
          batchSize,numTilesX,numTilesY,handle->getXGemmMPaddingMult(), //M in gemm
          outChannels,handle->getXGemmNPaddingMult(),                   //N in gemm
          convXSize,
          MAYBE_EVENTREF
        );
        CHECK_ERR(err);
        if(convXSize == 3 && convYSize == 3) { MAYBE_PROFILE("3x3UNTRANSFORMBNACT"); }
        else { MAYBE_PROFILE("5x5UNTRANSFORMBNACT"); }
        MAYBE_FREE_EVENT;
      }

    }
    else {
      throw StringError("Attempted ConvLayer::applyWithBNAct on non-3x3 or non-5x5 conv, implementation dues not currently support this");
    }
  }

  ConvLayer() = delete;
  ConvLayer(const ConvLayer&) = delete;
  ConvLayer& operator=(const ConvLayer&) = delete;
};

//--------------------------------------------------------------

struct MatMulLayer {
  const string name;
  const int inChannels;
  const int outChannels;

  cl_mem matBuf;

  MatMulLayer(ComputeHandleInternal* handle, const MatMulLayerDesc* desc)
    : name(desc->name),
      inChannels(desc->inChannels),
      outChannels(desc->outChannels)
  {
    if(inChannels > 0 && outChannels > 0) {
      testAssert(desc->weights.size() == inChannels * outChannels);
      vector<float> weights(desc->weights.size());
      //Transpose weights, we implemented the opencl kernel to expect oc,ic
      for(int oc = 0; oc < outChannels; oc++) {
        for(int ic = 0; ic < inChannels; ic++) {
          weights[oc * inChannels + ic] = desc->weights[ic * outChannels + oc];
        }
      }
      //See notes about FP16 conventions at the top of file
      bool useFP16 = false;
      matBuf = createReadOnlyBuffer(handle,weights,useFP16);
    }
    else {
      matBuf = (cl_mem)(NULL);
    }
  }

  ~MatMulLayer() {
    if(inChannels > 0 && outChannels > 0)
      clReleaseMemObject(matBuf);
  }

  void apply(ComputeHandleInternal* handle, int batchSize, cl_mem input, cl_mem output) const {
    MAYBE_EVENT;
    cl_int err = doBatchedXGemmDirect_MK_NK_MN(
      handle->xgemmDirectBatchedTTKernelAlwaysFP32,
      handle->commandQueue,
      handle->tuneParams,
      batchSize, outChannels, inChannels,
      input, matBuf, output,
      1,
      MAYBE_EVENTREF

    );
    CHECK_ERR(err);
    MAYBE_PROFILE("PLAINMATMUL");
    MAYBE_FREE_EVENT;
  }

  MatMulLayer() = delete;
  MatMulLayer(const MatMulLayer&) = delete;
  MatMulLayer& operator=(const MatMulLayer&) = delete;
};

//--------------------------------------------------------------

struct MatBiasLayer {
  const string name;
  const int numChannels;
  const int activation;

  cl_mem biasBuf;

  MatBiasLayer(ComputeHandleInternal* handle, const MatBiasLayerDesc* desc, int activation_)
    : name(desc->name),
      numChannels(desc->numChannels),
      activation(activation_)
  {
    if(numChannels > 0) {
      testAssert(desc->weights.size() == numChannels);
      vector<float> weights = desc->weights;
      //See notes about FP16 conventions at the top of file
      bool useFP16 = false;
      biasBuf = createReadOnlyBuffer(handle,weights,useFP16);
    }
    else {
      biasBuf = (cl_mem)(NULL);
    }
  }

  ~MatBiasLayer() {
    if(numChannels > 0)
      clReleaseMemObject(biasBuf);
  }

  void apply(ComputeHandleInternal* handle, int batchSize, cl_mem input) const {
    cl_kernel kernel;
    if(activation == ACTIVATION_IDENTITY)
      kernel = handle->addCBiasesNCKernel;
    else if(activation == ACTIVATION_RELU)
      kernel = handle->addCBiasesNCReluKernel;
    else if(activation == ACTIVATION_MISH)
      kernel = handle->addCBiasesNCMishKernel;
    else if(activation == ACTIVATION_MISH_SCALE8)
      kernel = handle->addCBiasesNCMishScale8Kernel;
    else if(activation == ACTIVATION_SILU)
      kernel = handle->addCBiasesNCSiluKernel;
    else {
      assert(false);
      Global::fatalError("bad activation");
    }

    clSetKernelArg(kernel, 0, sizeof(cl_mem), (const void *)&input);
    clSetKernelArg(kernel, 1, sizeof(cl_mem), (const void *)&biasBuf);
    clSetKernelArg(kernel, 2, sizeof(int), (const void *)&batchSize);
    clSetKernelArg(kernel, 3, sizeof(int), (const void *)&numChannels);

    cl_int err;
    static constexpr int nKernelDims = 2;
    size_t globalSizes[nKernelDims] = {powerOf2ify((size_t)numChannels), powerOf2ify((size_t)batchSize)};
    size_t* localSizes = NULL;
    MAYBE_EVENT;
    err = clEnqueueNDRangeKernel(
      handle->commandQueue, kernel, nKernelDims, NULL, globalSizes, localSizes, 0, NULL, MAYBE_EVENTREF
    );
    CHECK_ERR(err);
    MAYBE_PROFILE("MatBias");
    MAYBE_FREE_EVENT;
  }

  MatBiasLayer() = delete;
  MatBiasLayer(const MatBiasLayer&) = delete;
  MatBiasLayer& operator=(const MatBiasLayer&) = delete;
};

//--------------------------------------------------------------

struct NormActConv {
  const BatchNormLayer norm;
  const ConvLayer conv;
  const int inChannels;
  const int outChannels;

  NormActConv(
    ComputeHandleInternal* handle,
    const BatchNormLayerDesc* normDesc,
    const ActivationLayerDesc* actDesc,
    const ConvLayerDesc* convDesc,
    int nnX,
    int nnY,
    bool useFP16
  ) :
    norm(handle,normDesc,actDesc,useFP16),
    conv(handle,convDesc,nnX,nnY,useFP16),
    inChannels(norm.numChannels),
    outChannels(conv.outChannels)
  {
    testAssert(norm.numChannels == conv.inChannels);
  }

  ~NormActConv() {
  }

  ConvWorkspaceEltsNeeded requiredConvWorkspaceElts(ComputeHandleInternal* handle, size_t maxBatchSize) const {
    return conv.requiredConvWorkspaceElts(handle,maxBatchSize);
  }

  void apply(
    ComputeHandleInternal* handle,
    int batchSize,
    cl_mem input,
    cl_mem inputScratchOrInput, //It's okay if this is the same as input, if it's okay to mutate input.
    cl_mem output,
    cl_mem mask,
    cl_mem convWorkspace,
    cl_mem convWorkspace2
  ) const {
    if(conv.canApplyWithBNAct())
      conv.applyWithBNAct(handle,&norm,batchSize,input,output,mask,convWorkspace,convWorkspace2);
    else {
      norm.apply(handle,batchSize,input,inputScratchOrInput,mask);
      conv.apply(handle,batchSize,inputScratchOrInput,output,convWorkspace,convWorkspace2);
    }
  }

  NormActConv() = delete;
  NormActConv(const NormActConv&) = delete;
  NormActConv& operator=(const NormActConv&) = delete;

};


//--------------------------------------------------------------

struct ResidualBlock {
  const string name;
  const NormActConv normActConv1;
  const NormActConv normActConv2;
  const int paddedNNXYLen;

  ResidualBlock(
    ComputeHandleInternal* handle,
    const ResidualBlockDesc* desc,
    int nnX,
    int nnY,
    bool useFP16
  ) :
    name(desc->name),
    normActConv1(handle,&desc->preBN,&desc->preActivation,&desc->regularConv,nnX,nnY,useFP16),
    normActConv2(handle,&desc->midBN,&desc->midActivation,&desc->finalConv,nnX,nnY,useFP16),
    paddedNNXYLen(handle->paddedNNXYLen)
  {
  }

  ~ResidualBlock() {
  }

  ConvWorkspaceEltsNeeded requiredConvWorkspaceElts(ComputeHandleInternal* handle, size_t maxBatchSize) const {
    return ConvWorkspaceEltsNeeded::getMax(
      normActConv1.requiredConvWorkspaceElts(handle,maxBatchSize),
      normActConv2.requiredConvWorkspaceElts(handle,maxBatchSize)
    );
  }

  void apply(
    ComputeHandleInternal* handle,
    ScratchBuffers* scratch,
    int batchSize,
    cl_mem trunk,
    cl_mem trunkScratch,
    cl_mem mask,
    cl_mem convWorkspace,
    cl_mem convWorkspace2
  ) const {
    SizedBuf<cl_mem> mid(scratch->allocator, scratch->getBufSizeXY(normActConv1.outChannels));
    normActConv1.apply(handle,batchSize,trunk,trunkScratch,mid.buf,mask,convWorkspace,convWorkspace2);
    normActConv2.apply(handle,batchSize,mid.buf,mid.buf,trunkScratch,mask,convWorkspace,convWorkspace2);
    addPointWise(handle, trunk, trunkScratch, checkedTotalElts(batchSize, normActConv2.outChannels, paddedNNXYLen, "OpenCL addPointWise"));
  }

  ResidualBlock() = delete;
  ResidualBlock(const ResidualBlock&) = delete;
  ResidualBlock& operator=(const ResidualBlock&) = delete;

};

//--------------------------------------------------------------

struct GlobalPoolingResidualBlock {
  const string name;
  const BatchNormLayer preBN;
  const ConvLayer regularConv;
  const ConvLayer gpoolConv;
  const BatchNormLayer gpoolBN;
  const MatMulLayer gpoolToBiasMul;
  const NormActConv normActConv2;

  const int paddedNNXYLen;
  const int regularChannels;
  const int gpoolChannels;

  GlobalPoolingResidualBlock(
    ComputeHandleInternal* handle,
    const GlobalPoolingResidualBlockDesc* desc,
    int nnX,
    int nnY,
    bool useFP16
  ) :
    name(desc->name),
    preBN(handle,&desc->preBN,&desc->preActivation,useFP16),
    regularConv(handle,&desc->regularConv,nnX,nnY,useFP16),
    gpoolConv(handle,&desc->gpoolConv,nnX,nnY,useFP16),
    gpoolBN(handle,&desc->gpoolBN,&desc->gpoolActivation,useFP16),
    gpoolToBiasMul(handle,&desc->gpoolToBiasMul),
    normActConv2(handle,&desc->midBN,&desc->midActivation,&desc->finalConv,nnX,nnY,useFP16),
    paddedNNXYLen(handle->paddedNNXYLen),
    regularChannels(desc->regularConv.outChannels),
    gpoolChannels(desc->gpoolConv.outChannels)
  {
  }

  ~GlobalPoolingResidualBlock() {
  }

  ConvWorkspaceEltsNeeded requiredConvWorkspaceElts(ComputeHandleInternal* handle, size_t maxBatchSize) const {
    ConvWorkspaceEltsNeeded maxElts;
    maxElts = ConvWorkspaceEltsNeeded::getMax(maxElts,regularConv.requiredConvWorkspaceElts(handle,maxBatchSize));
    maxElts = ConvWorkspaceEltsNeeded::getMax(maxElts,gpoolConv.requiredConvWorkspaceElts(handle,maxBatchSize));
    maxElts = ConvWorkspaceEltsNeeded::getMax(maxElts,normActConv2.requiredConvWorkspaceElts(handle,maxBatchSize));
    return maxElts;
  }

  void apply(
    ComputeHandleInternal* handle,
    ScratchBuffers* scratch,
    int batchSize,
    cl_mem trunk,
    cl_mem trunkScratch,
    cl_mem mask,
    cl_mem maskSum,
    cl_mem convWorkspace,
    cl_mem convWorkspace2
  ) const {
    SizedBuf<cl_mem> regularOut(scratch->allocator, scratch->getBufSizeXY(regularChannels));
    SizedBuf<cl_mem> gpoolOut(scratch->allocator, scratch->getBufSizeXY(gpoolChannels));
    SizedBuf<cl_mem> gpoolConcat(scratch->allocator, scratch->getBufSizeFloat(gpoolChannels*3));
    SizedBuf<cl_mem> gpoolBias(scratch->allocator, scratch->getBufSizeFloat(regularChannels));

    preBN.apply(handle,batchSize,trunk,trunkScratch,mask);
    regularConv.apply(handle,batchSize,trunkScratch,regularOut.buf,convWorkspace,convWorkspace2);
    gpoolConv.apply(handle,batchSize,trunkScratch,gpoolOut.buf,convWorkspace,convWorkspace2);
    gpoolBN.apply(handle,batchSize,gpoolOut.buf,gpoolOut.buf,mask);

    performGPoolMask(handle, batchSize, gpoolChannels, paddedNNXYLen, gpoolOut.buf, gpoolConcat.buf, mask, maskSum);

    gpoolToBiasMul.apply(handle,batchSize,gpoolConcat.buf,gpoolBias.buf);
    addChannelBiases(handle, regularOut.buf, gpoolBias.buf, batchSize * regularChannels, paddedNNXYLen);

    // vector<float> tmp(batchSize*regularChannels);
    // clEnqueueReadBuffer(handle->commandQueue, gpoolBias, CL_TRUE, 0, byteSizeofVectorContents(tmp), tmp.data(), 0, NULL, NULL);
    // cout << "TEST" << endl;
    // for(int i = 0; i<tmp.size(); i++)
    //   cout << tmp[i] << endl;

    normActConv2.apply(handle,batchSize,regularOut.buf,regularOut.buf,trunkScratch,mask,convWorkspace,convWorkspace2);
    addPointWise(handle, trunk, trunkScratch, checkedTotalElts(batchSize, normActConv2.outChannels, paddedNNXYLen, "OpenCL addPointWise"));
  }

  GlobalPoolingResidualBlock() = delete;
  GlobalPoolingResidualBlock(const GlobalPoolingResidualBlock&) = delete;
  GlobalPoolingResidualBlock& operator=(const GlobalPoolingResidualBlock&) = delete;

};

//--------------------------------------------------------------

struct BlockStack {
  const int numBlocks;
  const int trunkNumChannels;
  const int nnXLen;
  const int nnYLen;
  vector<pair<int,unique_ptr_void>> blocks;

  BlockStack() = delete;
  BlockStack(const BlockStack&) = delete;
  BlockStack& operator=(const BlockStack&) = delete;

  BlockStack(
    ComputeHandleInternal* handle,
    const std::vector<std::pair<int, unique_ptr_void>>& descBlocks,
    int nBlocks,
    int trunkChannels,
    int nnX,
    int nnY,
    bool useFP16
  );
  ~BlockStack();

  ConvWorkspaceEltsNeeded requiredConvWorkspaceElts(ComputeHandleInternal* handle, size_t maxBatchSize) const;

  void apply(
    ComputeHandleInternal* handle,
    ScratchBuffers* scratch,
    int batchSize,
    cl_mem trunk,
    cl_mem trunkScratch,
    cl_mem mask,
    cl_mem maskSum,
    cl_mem convWorkspace,
    cl_mem convWorkspace2
  ) const;

};

//--------------------------------------------------------------

struct NestedBottleneckResidualBlock {
  const string name;
  const NormActConv normActConv1;
  const BlockStack blocks;
  const NormActConv normActConv2;
  const int paddedNNXYLen;

  NestedBottleneckResidualBlock(
    ComputeHandleInternal* handle,
    const NestedBottleneckResidualBlockDesc* desc,
    int nnX,
    int nnY,
    bool useFP16
  ) :
    name(desc->name),
    normActConv1(handle,&desc->preBN,&desc->preActivation,&desc->preConv,nnX,nnY,useFP16),
    blocks(handle,desc->blocks,desc->numBlocks,desc->preConv.outChannels,nnX,nnY,useFP16),
    normActConv2(handle,&desc->postBN,&desc->postActivation,&desc->postConv,nnX,nnY,useFP16),
    paddedNNXYLen(handle->paddedNNXYLen)
  {
  }

  ~NestedBottleneckResidualBlock() {
  }

  ConvWorkspaceEltsNeeded requiredConvWorkspaceElts(ComputeHandleInternal* handle, size_t maxBatchSize) const {
    return ConvWorkspaceEltsNeeded::getMax(
      normActConv1.requiredConvWorkspaceElts(handle,maxBatchSize),
      ConvWorkspaceEltsNeeded::getMax(
        blocks.requiredConvWorkspaceElts(handle,maxBatchSize),
        normActConv2.requiredConvWorkspaceElts(handle,maxBatchSize)
      )
    );
  }

  void apply(
    ComputeHandleInternal* handle,
    ScratchBuffers* scratch,
    int batchSize,
    cl_mem trunk,
    cl_mem trunkScratch,
    cl_mem mask,
    cl_mem maskSum,
    cl_mem convWorkspace,
    cl_mem convWorkspace2
  ) const {
    SizedBuf<cl_mem> mid(scratch->allocator, scratch->getBufSizeXY(normActConv1.outChannels));
    SizedBuf<cl_mem> midScratch(scratch->allocator, scratch->getBufSizeXY(normActConv1.outChannels));
    normActConv1.apply(handle,batchSize,trunk,trunkScratch,mid.buf,mask,convWorkspace,convWorkspace2);
    blocks.apply(handle,scratch,batchSize,mid.buf,midScratch.buf,mask,maskSum,convWorkspace,convWorkspace2);
    normActConv2.apply(handle,batchSize,mid.buf,mid.buf,trunkScratch,mask,convWorkspace,convWorkspace2);
    addPointWise(handle, trunk, trunkScratch, checkedTotalElts(batchSize, normActConv2.outChannels, paddedNNXYLen, "OpenCL addPointWise"));
  }

  NestedBottleneckResidualBlock() = delete;
  NestedBottleneckResidualBlock(const NestedBottleneckResidualBlock&) = delete;
  NestedBottleneckResidualBlock& operator=(const NestedBottleneckResidualBlock&) = delete;

};

//--------------------------------------------------------------

struct TransformerRMSNormLayer {
  const string name;
  const int numChannels;
  const float epsilon;
  const int paddedNNXYLen;
  cl_mem weightBuf;
  cl_mem zeroBetaBuf;  // TransformerRMSNorm has no bias; the shared kernel takes a per-channel beta, so pass zeros.

  TransformerRMSNormLayer(
    ComputeHandleInternal* handle,
    const TransformerRMSNormDesc* desc
  ) :
    name(desc->name),
    numChannels(desc->numChannels),
    epsilon(desc->epsilon),
    paddedNNXYLen(handle->paddedNNXYLen)
  {
    testAssert(desc->weight.size() == numChannels);
    vector<float> weight = desc->weight;
    bool useFP16 = false;  // Keep weights in FP32
    weightBuf = createReadOnlyBuffer(handle, weight, useFP16);
    vector<float> zeroBeta(numChannels, 0.0f);
    zeroBetaBuf = createReadOnlyBuffer(handle, zeroBeta, useFP16);
  }

  ~TransformerRMSNormLayer() {
    clReleaseMemObject(weightBuf);
    clReleaseMemObject(zeroBetaBuf);
  }

  void apply(ComputeHandleInternal* handle, int batchSize, cl_mem input, cl_mem output, cl_mem mask) const {
    cl_kernel kernel = handle->transformerRMSNormKernel;

    clSetKernelArg(kernel, 0, sizeof(cl_mem), (const void *)&input);
    clSetKernelArg(kernel, 1, sizeof(cl_mem), (const void *)&output);
    clSetKernelArg(kernel, 2, sizeof(cl_mem), (const void *)&weightBuf);
    clSetKernelArg(kernel, 3, sizeof(cl_mem), (const void *)&zeroBetaBuf);
    clSetKernelArg(kernel, 4, sizeof(cl_mem), (const void *)&mask);
    clSetKernelArg(kernel, 5, sizeof(int), (const void *)&batchSize);
    clSetKernelArg(kernel, 6, sizeof(int), (const void *)&numChannels);
    clSetKernelArg(kernel, 7, sizeof(int), (const void *)&paddedNNXYLen);
    clSetKernelArg(kernel, 8, sizeof(float), (const void *)&epsilon);

    cl_int err;
    int wgCSize = handle->tuneParams.transformerRMSNorm.WG_C_SIZE;
    int wgXYSize = handle->tuneParams.transformerRMSNorm.WG_XY_SIZE;
    int numXYGroups = (paddedNNXYLen + wgXYSize - 1) / wgXYSize;
    static constexpr int nKernelDims = 2;
    size_t globalSizes[nKernelDims] = {(size_t)(wgCSize * wgXYSize) * (size_t)numXYGroups, (size_t)batchSize};
    size_t localSizes[nKernelDims] = {(size_t)(wgCSize * wgXYSize), 1};
    MAYBE_EVENT;
    err = clEnqueueNDRangeKernel(
      handle->commandQueue, kernel, nKernelDims, NULL, globalSizes, localSizes, 0, NULL, MAYBE_EVENTREF
    );
    CHECK_ERR(err);
    MAYBE_PROFILE("TransformerRMSNorm");
    MAYBE_FREE_EVENT;
  }

  TransformerRMSNormLayer() = delete;
  TransformerRMSNormLayer(const TransformerRMSNormLayer&) = delete;
  TransformerRMSNormLayer& operator=(const TransformerRMSNormLayer&) = delete;
};

//--------------------------------------------------------------

struct RMSNormLayer {
  const string name;
  const int numChannels;
  const float epsilon;
  const bool spatial;
  const int paddedNNXYLen;
  const int activation;
  cl_mem gammaBuf;
  cl_mem betaBuf;
  cl_mem actOnesBuf;
  cl_mem actZerosBuf;

  // Spatial RMSNorm precomputed sizing
  OpenCLHelpers::SpatialRMSNormSizing sizing;

  RMSNormLayer(
    ComputeHandleInternal* handle,
    const RMSNormLayerDesc* desc,
    int activation_
  ) :
    name(desc->name),
    numChannels(desc->numChannels),
    epsilon(desc->epsilon),
    spatial(desc->spatial),
    paddedNNXYLen(handle->paddedNNXYLen),
    activation(activation_),
    actOnesBuf(NULL),
    actZerosBuf(NULL)
  {
    testAssert(desc->gamma.size() == numChannels);
    testAssert(desc->beta.size() == numChannels);
    vector<float> gamma = desc->gamma;
    vector<float> beta = desc->beta;
    bool useFP16 = false;
    gammaBuf = createReadOnlyBuffer(handle, gamma, useFP16);
    betaBuf = createReadOnlyBuffer(handle, beta, useFP16);

    if(spatial) {
      int tileSize = handle->tuneParams.spatialRMSNorm.TILE_SIZE;
      int chwSize = numChannels * paddedNNXYLen;
      sizing = OpenCLHelpers::computeSpatialRMSNormSizing(tileSize, chwSize);
    }

    if(activation != ACTIVATION_IDENTITY) {
      if(activation != ACTIVATION_SILU)
        throw StringError("RMSNormLayer: Unsupported activation: " + Global::intToString(activation));
      vector<float> ones(numChannels, 1.0f);
      vector<float> zeros(numChannels, 0.0f);
      bool useFP16Act = handle->usingFP16Storage;
      actOnesBuf = createReadOnlyBuffer(handle, ones, useFP16Act);
      actZerosBuf = createReadOnlyBuffer(handle, zeros, useFP16Act);
    }
  }

  ~RMSNormLayer() {
    clReleaseMemObject(gammaBuf);
    clReleaseMemObject(betaBuf);
    if(actOnesBuf != NULL) clReleaseMemObject(actOnesBuf);
    if(actZerosBuf != NULL) clReleaseMemObject(actZerosBuf);
  }

  // Report scratch space needed for spatial RMSNorm reduction buffers.
  // Uses convWorkspace for partial sums and convWorkspace2 for final sums.
  // Both are float buffers reinterpreted from the (possibly FP16) workspace,
  // so element counts are scaled by 2 when FP16 storage is in use.
  ConvWorkspaceEltsNeeded requiredConvWorkspaceElts(ComputeHandleInternal* handle, size_t maxBatchSize) const {
    if(!spatial)
      return ConvWorkspaceEltsNeeded();
    size_t floatToEltScale = handle->usingFP16Storage ? 2 : 1;
    size_t partialSumsFloats = maxBatchSize * (size_t)sizing.numCHWWorkgroups;
    size_t finalSumFloats = maxBatchSize;
    return ConvWorkspaceEltsNeeded(partialSumsFloats * floatToEltScale, finalSumFloats * floatToEltScale);
  }

  void apply(ComputeHandleInternal* handle, int batchSize, cl_mem input, cl_mem output, cl_mem mask, cl_mem maskSum, cl_mem convWorkspace, cl_mem convWorkspace2) const {
    if(!spatial) {
      // Non-spatial per-channel RMSNorm: normalize per position across channels, then apply gamma+beta.
      // Gamma and beta are both per-channel; the kernel applies both, indexing by channel so
      // it stays correct for every batch element (NOT batchSize*numChannels, which would read
      // past the end of the per-channel beta buffer for batch elements beyond the first).
      cl_kernel kernel = handle->transformerRMSNormKernel;
      clSetKernelArg(kernel, 0, sizeof(cl_mem), (const void *)&input);
      clSetKernelArg(kernel, 1, sizeof(cl_mem), (const void *)&output);
      clSetKernelArg(kernel, 2, sizeof(cl_mem), (const void *)&gammaBuf);
      clSetKernelArg(kernel, 3, sizeof(cl_mem), (const void *)&betaBuf);
      clSetKernelArg(kernel, 4, sizeof(cl_mem), (const void *)&mask);
      clSetKernelArg(kernel, 5, sizeof(int), (const void *)&batchSize);
      clSetKernelArg(kernel, 6, sizeof(int), (const void *)&numChannels);
      clSetKernelArg(kernel, 7, sizeof(int), (const void *)&paddedNNXYLen);
      clSetKernelArg(kernel, 8, sizeof(float), (const void *)&epsilon);

      cl_int err;
      int wgCSize = handle->tuneParams.transformerRMSNorm.WG_C_SIZE;
      int wgXYSize = handle->tuneParams.transformerRMSNorm.WG_XY_SIZE;
      int numXYGroups = (paddedNNXYLen + wgXYSize - 1) / wgXYSize;
      static constexpr int nKernelDims = 2;
      size_t globalSizes[nKernelDims] = {(size_t)(wgCSize * wgXYSize) * (size_t)numXYGroups, (size_t)batchSize};
      size_t localSizes[nKernelDims] = {(size_t)(wgCSize * wgXYSize), 1};
      MAYBE_EVENT;
      err = clEnqueueNDRangeKernel(
        handle->commandQueue, kernel, nKernelDims, NULL, globalSizes, localSizes, 0, NULL, MAYBE_EVENTREF
      );
      CHECK_ERR(err);
      MAYBE_PROFILE("RMSNorm");
      MAYBE_FREE_EVENT;
    }
    else {
      // Spatial RMSNorm: deterministic three-kernel approach
      // convWorkspace = partial sums buffer, convWorkspace2 = final sum buffer
      int tileSize = handle->tuneParams.spatialRMSNorm.TILE_SIZE;

      // Pass 1: SumSq
      {
        MAYBE_EVENT;
        cl_int err = OpenCLHelpers::doSpatialRMSNormSumSq(
          handle->transformerSpatialRMSNormSumSqKernel,
          handle->commandQueue,
          batchSize, numChannels, paddedNNXYLen,
          tileSize, sizing.tilesPerGroupPass1, sizing.numCHWWorkgroups,
          input, mask, convWorkspace,
          MAYBE_EVENTREF
        );
        CHECK_ERR(err);
        MAYBE_PROFILE("SpatialRMSNormSumSq");
        MAYBE_FREE_EVENT;
      }

      // Pass 2: Reduce partial sums to final sum
      {
        MAYBE_EVENT;
        cl_int err = OpenCLHelpers::doSpatialRMSNormReduce(
          handle->transformerSpatialRMSNormReduceKernel,
          handle->commandQueue,
          batchSize, sizing.numCHWWorkgroups,
          tileSize, sizing.tilesPerGroupPass2,
          convWorkspace, convWorkspace2,
          MAYBE_EVENTREF
        );
        CHECK_ERR(err);
        MAYBE_PROFILE("SpatialRMSNormReduce");
        MAYBE_FREE_EVENT;
      }

      // Apply normalization
      {
        MAYBE_EVENT;
        cl_int err = OpenCLHelpers::doSpatialRMSNormApply(
          handle->transformerSpatialRMSNormApplyKernel,
          handle->commandQueue,
          handle->tuneParams,
          batchSize, numChannels, paddedNNXYLen,
          epsilon,
          input, output,
          gammaBuf, betaBuf,
          mask, maskSum, convWorkspace2,
          MAYBE_EVENTREF
        );
        CHECK_ERR(err);
        MAYBE_PROFILE("SpatialRMSNormApply");
        MAYBE_FREE_EVENT;
      }
    }

    // Apply activation in-place on output if needed
    if(activation == ACTIVATION_SILU) {
      cl_kernel actKernel = handle->scaleBiasMaskSiluNCHWKernel;
      clSetKernelArg(actKernel, 0, sizeof(cl_mem), (const void *)&output);
      clSetKernelArg(actKernel, 1, sizeof(cl_mem), (const void *)&output);
      clSetKernelArg(actKernel, 2, sizeof(cl_mem), (const void *)&actOnesBuf);
      clSetKernelArg(actKernel, 3, sizeof(cl_mem), (const void *)&actZerosBuf);
      clSetKernelArg(actKernel, 4, sizeof(cl_mem), (const void *)&mask);
      clSetKernelArg(actKernel, 5, sizeof(int), (const void *)&batchSize);
      clSetKernelArg(actKernel, 6, sizeof(int), (const void *)&numChannels);
      clSetKernelArg(actKernel, 7, sizeof(int), (const void *)&paddedNNXYLen);

      cl_int err;
      size_t actGlobalSizes[2] = {powerOf2ify((size_t)paddedNNXYLen), powerOf2ify((size_t)numChannels)};
      size_t* actLocalSizes = NULL;
      MAYBE_EVENT;
      err = clEnqueueNDRangeKernel(handle->commandQueue, actKernel, 2, NULL, actGlobalSizes, actLocalSizes, 0, NULL, MAYBE_EVENTREF);
      CHECK_ERR(err);
      MAYBE_PROFILE("RMSNormSiLU");
      MAYBE_FREE_EVENT;
    }
  }

  RMSNormLayer() = delete;
  RMSNormLayer(const RMSNormLayer&) = delete;
  RMSNormLayer& operator=(const RMSNormLayer&) = delete;
};

//--------------------------------------------------------------

struct TransformerMatMulLayer {
  const string name;
  const int inChannels;
  const int outChannels;
  const int paddedNNXYLen;
  bool usingHGemmWmmaNCHW;

  cl_mem filter;

  TransformerMatMulLayer(
    ComputeHandleInternal* handle,
    const MatMulLayerDesc* desc
  ) :
    name(desc->name),
    inChannels(desc->inChannels),
    outChannels(desc->outChannels),
    paddedNNXYLen(handle->paddedNNXYLen),
    usingHGemmWmmaNCHW(false)
  {
    testAssert(desc->weights.size() == (size_t)(inChannels * outChannels));
    // MatMulLayerDesc weights are (inC, outC): weights[ic * outC + oc]
    // This is already the correct layout for XGemmDirect (K * N col-major with K=inC, N=outC)
    vector<float> weights = desc->weights;
    bool useFP16 = handle->usingFP16Storage;
    filter = createReadOnlyBuffer(handle, weights, useFP16);

    if(handle->usingFP16TensorCoresFor1x1) {
      if(inChannels % handle->getHGemmWmmaNCHWRequiredCDivisor() == 0 && outChannels % handle->getHGemmWmmaNCHWRequiredCDivisor() == 0) {
        usingHGemmWmmaNCHW = true;
      }
    }
  }

  ~TransformerMatMulLayer() {
    clReleaseMemObject(filter);
  }

  // Apply per-position linear projection: input NCHW -> output NCHW
  // This is identical to a 1x1 convolution: output[n,oc,xy] = sum_ic input[n,ic,xy] * weight[ic,oc]
  void apply(ComputeHandleInternal* handle, int batchSize, cl_mem input, cl_mem output, cl_mem mask, cl_mem convWorkspace) const {
    (void)mask;
    if(!usingHGemmWmmaNCHW) {
      (void)convWorkspace;
      int filterStride = 0; // Reuse same filter for all batch elements
      int inputStride = paddedNNXYLen * inChannels;
      int outputStride = paddedNNXYLen * outChannels;
      cl_int err;
      MAYBE_EVENT;
      err = doStridedBatchedXGemmDirect_KM_KN_NM(
        handle->xgemmDirectStridedBatchedNNKernel,
        handle->commandQueue,
        handle->tuneParams,
        paddedNNXYLen, outChannels, inChannels,
        inputStride, filterStride, outputStride,
        input, filter, output,
        batchSize,
        MAYBE_EVENTREF
      );
      CHECK_ERR(err);
      MAYBE_PROFILE("TransformerMatMul");
      MAYBE_FREE_EVENT;
    }
    else {
      // Input is already padded to paddedNNXYLen which satisfies WMMA alignment
      (void)convWorkspace;
      cl_int err;
      MAYBE_EVENT;
      err = doHGemmWmma_NCHW_ICOC(
        handle->hgemmWmmaNCHWKernel,
        handle->commandQueue,
        handle->tuneParams,
        batchSize, inChannels, paddedNNXYLen, outChannels,
        input, filter, output,
        MAYBE_EVENTREF
      );
      CHECK_ERR(err);
      MAYBE_PROFILE("TransformerMatMulHGemm");
      MAYBE_FREE_EVENT;
    }
  }

  ConvWorkspaceEltsNeeded requiredConvWorkspaceElts(ComputeHandleInternal* handle, size_t maxBatchSize) const {
    // No separate pad buffer needed - input is pre-padded to paddedNNXYLen
    (void)handle;
    (void)maxBatchSize;
    return ConvWorkspaceEltsNeeded();
  }

  TransformerMatMulLayer() = delete;
  TransformerMatMulLayer(const TransformerMatMulLayer&) = delete;
  TransformerMatMulLayer& operator=(const TransformerMatMulLayer&) = delete;
};

//--------------------------------------------------------------

// Shared attention kernel program, compiled once per unique (headDim, vHeadDim) tuple.
// Owned by ComputeHandleInternal, lazily created on first use.
// Supports both tiled and naive approaches based on tuned parameters.
struct TransformerAttentionKernelSet {
  cl_program program;
  cl_kernel kernel;
  int attnBlockQ;   // workgroup size for dim 0 (tiled mode), or 0 if naive
  bool useTiled;
  int headDim;
  int vHeadDim;

  TransformerAttentionKernelSet(
    ComputeHandleInternal* handle,
    int qHeadDim_,
    int vHeadDim_
  ) :
    program(NULL),
    kernel(NULL),
    attnBlockQ(handle->tuneParams.transformer.ATTN_BLOCK_Q),
    useTiled(handle->tuneParams.transformer.USE_TILED_ATTN != 0),
    headDim(qHeadDim_),
    vHeadDim(vHeadDim_)
  {
    string compileOpts = handle->getFP16CompileOptions();
    compileOpts += " -DATTN_HEAD_DIM=" + Global::intToString(headDim);
    compileOpts += " -DATTN_V_HEAD_DIM=" + Global::intToString(vHeadDim);

    vector<cl_device_id> deviceIdsToUse = {handle->deviceId};

    if(useTiled) {
      int blockKV = handle->tuneParams.transformer.ATTN_BLOCK_KV;
      compileOpts += " -DATTN_BLOCK_Q=" + Global::intToString(attnBlockQ);
      compileOpts += " -DATTN_BLOCK_KV=" + Global::intToString(blockKV);
      compileOpts += " -DQ_PER_THREAD=" + Global::intToString(handle->tuneParams.transformer.Q_PER_THREAD);
      program = OpenCLHelpers::compileProgram(
        "transformerAttentionProgram", handle->clContext, deviceIdsToUse,
        OpenCLKernels::transformerScaledDotProductAttention,
        compileOpts
      );
      cl_int err;
      kernel = clCreateKernel(program, "scaledDotProductAttention", &err);
      CHECK_ERR(err);
    }
    else {
      program = OpenCLHelpers::compileProgram(
        "transformerAttentionNaiveProgram", handle->clContext, deviceIdsToUse,
        OpenCLKernels::transformerScaledDotProductAttentionNaive,
        compileOpts
      );
      cl_int err;
      kernel = clCreateKernel(program, "scaledDotProductAttentionNaive", &err);
      CHECK_ERR(err);
    }
  }

  ~TransformerAttentionKernelSet() {
    if(kernel != NULL)
      clReleaseKernel(kernel);
    if(program != NULL)
      clReleaseProgram(program);
  }

  TransformerAttentionKernelSet() = delete;
  TransformerAttentionKernelSet(const TransformerAttentionKernelSet&) = delete;
  TransformerAttentionKernelSet& operator=(const TransformerAttentionKernelSet&) = delete;
};

ComputeHandleInternal::~ComputeHandleInternal() {
  delete attnKernelSet;
  for(int i = 0; i<profileEvents.size(); i++) {
    if(profileEvents[i] != NULL)
      clReleaseEvent(profileEvents[i]);
  }
  clFinish(commandQueue);
  clReleaseCommandQueue(commandQueue);
}

const TransformerAttentionKernelSet* ComputeHandleInternal::getOrCreateAttnKernels(int qHeadDim, int vHeadDim) {
  if(attnKernelSet == nullptr) {
    attnKernelSet = new TransformerAttentionKernelSet(this, qHeadDim, vHeadDim);
  }
  else {
    testAssert(attnKernelSet->headDim == qHeadDim);
    testAssert(attnKernelSet->vHeadDim == vHeadDim);
  }
  return attnKernelSet;
}

struct TransformerAttentionBlock {
  const string name;
  const int numHeads;
  const int numKVHeads;
  const int qHeadDim;
  const int vHeadDim;
  const bool useRope;
  const bool learnableRope;

  const int nnXLen;
  const int nnYLen;
  const int paddedNNXYLen;

  const int inChannels;  // = numHeads * qHeadDim (or whatever c_main is)

  const TransformerRMSNormLayer preLN;
  const TransformerMatMulLayer qProj;
  const TransformerMatMulLayer kProj;
  const TransformerMatMulLayer vProj;
  const TransformerMatMulLayer outProj;

  // RoPE data
  cl_mem ropeCosTable;
  cl_mem ropeSinTable;
  int ropeNumPairs;

  // Shared attention kernel (not owned by this block)
  const TransformerAttentionKernelSet* attnKernels;

  TransformerAttentionBlock(
    ComputeHandleInternal* handle,
    const TransformerAttentionDesc* desc,
    int nnX,
    int nnY
  ) :
    name(desc->name),
    numHeads(desc->numHeads),
    numKVHeads(desc->numKVHeads),
    qHeadDim(desc->qHeadDim),
    vHeadDim(desc->vHeadDim),
    useRope(desc->useRope),
    learnableRope(desc->learnableRope),
    nnXLen(nnX),
    nnYLen(nnY),
    paddedNNXYLen(handle->paddedNNXYLen),
    inChannels(desc->qProj.inChannels),
    preLN(handle, &desc->preLN),
    qProj(handle, &desc->qProj),
    kProj(handle, &desc->kProj),
    vProj(handle, &desc->vProj),
    outProj(handle, &desc->outProj),
    ropeCosTable(NULL),
    ropeSinTable(NULL),
    ropeNumPairs(0),
    attnKernels(handle->getOrCreateAttnKernels(desc->qHeadDim, desc->vHeadDim))
  {

    if(useRope) {
      ropeNumPairs = qHeadDim / 2;

      vector<float> cosTableData;
      vector<float> sinTableData;
      desc->computeRopeCosSin(nnXLen, nnYLen, paddedNNXYLen, cosTableData, sinTableData);

      bool useFP16 = false;
      ropeCosTable = createReadOnlyBuffer(handle, cosTableData, useFP16);
      ropeSinTable = createReadOnlyBuffer(handle, sinTableData, useFP16);
    }
  }

  ~TransformerAttentionBlock() {
    if(ropeCosTable != NULL)
      clReleaseMemObject(ropeCosTable);
    if(ropeSinTable != NULL)
      clReleaseMemObject(ropeSinTable);
  }

  void apply(
    ComputeHandleInternal* handle,
    ScratchBuffers* scratch,
    int batchSize,
    cl_mem trunk,       // (N, C, H, W) - both input and where residual is added
    cl_mem trunkScratch, // temp of same size as trunk
    cl_mem mask,
    cl_mem maskSum,
    cl_mem convWorkspace
  ) const {
    (void)maskSum;
    int seqLen = paddedNNXYLen;
    int qTotalDim = numHeads * qHeadDim;
    int kTotalDim = numKVHeads * qHeadDim;
    int vTotalDim = numKVHeads * vHeadDim;

    // Step 1: RMSNorm
    // preLN: trunk -> trunkScratch (normalized)
    preLN.apply(handle, batchSize, trunk, trunkScratch, mask);

#ifdef DEBUG_INTERMEDIATE_VALUES
    debugPrint3D("OPENCL Attn RMSNorm out", handle, trunkScratch, batchSize, inChannels, mask);
#endif

    // Step 2: Q/K/V projections using tuned xgemm (same as 1x1 conv)
    SizedBuf<cl_mem> qBuf(scratch->allocator, scratch->getBufSizeXY(qTotalDim));
    SizedBuf<cl_mem> kBuf(scratch->allocator, scratch->getBufSizeXY(kTotalDim));
    SizedBuf<cl_mem> vBuf(scratch->allocator, scratch->getBufSizeXY(vTotalDim));

    qProj.apply(handle, batchSize, trunkScratch, qBuf.buf, mask, convWorkspace);
    kProj.apply(handle, batchSize, trunkScratch, kBuf.buf, mask, convWorkspace);
    vProj.apply(handle, batchSize, trunkScratch, vBuf.buf, mask, convWorkspace);

#ifdef DEBUG_INTERMEDIATE_VALUES
    debugPrint3D("OPENCL Attn Q", handle, qBuf.buf, batchSize, qTotalDim, mask);
#endif

    // Step 3: Apply RoPE to Q and K
    if(useRope) {
      cl_kernel ropeKernel = handle->transformerApplyRoPEKernel;
      int learnableInt = learnableRope ? 1 : 0;

      // Apply to Q - Q is (N, numHeads*qHeadDim, HW), reshape as (N*numHeads, qHeadDim, HW)
      clSetKernelArg(ropeKernel, 0, sizeof(cl_mem), (const void *)&qBuf.buf);
      clSetKernelArg(ropeKernel, 1, sizeof(cl_mem), (const void *)&ropeCosTable);
      clSetKernelArg(ropeKernel, 2, sizeof(cl_mem), (const void *)&ropeSinTable);
      clSetKernelArg(ropeKernel, 3, sizeof(int), (const void *)&batchSize);
      clSetKernelArg(ropeKernel, 4, sizeof(int), (const void *)&numHeads);
      clSetKernelArg(ropeKernel, 5, sizeof(int), (const void *)&numKVHeads);
      clSetKernelArg(ropeKernel, 6, sizeof(int), (const void *)&qHeadDim);
      clSetKernelArg(ropeKernel, 7, sizeof(int), (const void *)&seqLen);
      clSetKernelArg(ropeKernel, 8, sizeof(int), (const void *)&ropeNumPairs);
      clSetKernelArg(ropeKernel, 9, sizeof(int), (const void *)&learnableInt);

      size_t* localSizes = NULL;
      {
        cl_int err;
        size_t globalSizes[3] = {
          powerOf2ify((size_t)seqLen),
          powerOf2ify((size_t)ropeNumPairs),
          powerOf2ify((size_t)(batchSize * numHeads))
        };
        MAYBE_EVENT;
        err = clEnqueueNDRangeKernel(
          handle->commandQueue, ropeKernel, 3, NULL, globalSizes, localSizes, 0, NULL, MAYBE_EVENTREF
        );
        CHECK_ERR(err);
        MAYBE_PROFILE("RoPE_Q");
        MAYBE_FREE_EVENT;
      }

      // Apply to K
      clSetKernelArg(ropeKernel, 0, sizeof(cl_mem), (const void *)&kBuf.buf);
      clSetKernelArg(ropeKernel, 4, sizeof(int), (const void *)&numKVHeads);
      clSetKernelArg(ropeKernel, 5, sizeof(int), (const void *)&numKVHeads);

      {
        cl_int err;
        size_t globalSizesK[3] = {
          powerOf2ify((size_t)seqLen),
          powerOf2ify((size_t)ropeNumPairs),
          powerOf2ify((size_t)(batchSize * numKVHeads))
        };
        MAYBE_EVENT;
        err = clEnqueueNDRangeKernel(
          handle->commandQueue, ropeKernel, 3, NULL, globalSizesK, localSizes, 0, NULL, MAYBE_EVENTREF
        );
        CHECK_ERR(err);
        MAYBE_PROFILE("RoPE_K");
        MAYBE_FREE_EVENT;
      }
    }

    // Step 4: Scaled dot product attention
    // Q: (N*numHeads, qHeadDim, seqLen), K: (N*numKVHeads, qHeadDim, seqLen), V: (N*numKVHeads, vHeadDim, seqLen)
    // Output: (N*numHeads, vHeadDim, seqLen)
    SizedBuf<cl_mem> attnOut(scratch->allocator, scratch->getBufSizeXY(numHeads * vHeadDim));
    {
      cl_kernel kernel = attnKernels->kernel;
      float scale = 1.0f / sqrtf((float)qHeadDim);

      clSetKernelArg(kernel, 0, sizeof(cl_mem), (const void *)&qBuf.buf);
      clSetKernelArg(kernel, 1, sizeof(cl_mem), (const void *)&kBuf.buf);
      clSetKernelArg(kernel, 2, sizeof(cl_mem), (const void *)&vBuf.buf);
      clSetKernelArg(kernel, 3, sizeof(cl_mem), (const void *)&attnOut.buf);
      clSetKernelArg(kernel, 4, sizeof(cl_mem), (const void *)&mask);
      clSetKernelArg(kernel, 5, sizeof(int), (const void *)&seqLen);
      clSetKernelArg(kernel, 6, sizeof(int), (const void *)&numHeads);
      clSetKernelArg(kernel, 7, sizeof(int), (const void *)&numKVHeads);
      clSetKernelArg(kernel, 8, sizeof(float), (const void *)&scale);

      cl_int err;
      if(attnKernels->useTiled) {
        int blockQ = attnKernels->attnBlockQ;
        int qPerThread = handle->tuneParams.transformer.Q_PER_THREAD;
        int totalQPerWG = blockQ * qPerThread;
        size_t numQGroups = ((size_t)seqLen + totalQPerWG - 1) / totalQPerWG;
        size_t globalSizes[2] = {
          numQGroups * (size_t)blockQ,
          (size_t)(batchSize * numHeads)
        };
        size_t localSizes[2] = {(size_t)blockQ, 1};
        MAYBE_EVENT;
        err = clEnqueueNDRangeKernel(
          handle->commandQueue, kernel, 2, NULL, globalSizes, localSizes, 0, NULL, MAYBE_EVENTREF
        );
        CHECK_ERR(err);
        MAYBE_PROFILE("Attention");
        MAYBE_FREE_EVENT;
      }
      else {
        size_t globalSizes[2] = {
          powerOf2ify((size_t)seqLen),
          (size_t)(batchSize * numHeads)
        };
        size_t* localSizes = NULL;
        MAYBE_EVENT;
        err = clEnqueueNDRangeKernel(
          handle->commandQueue, kernel, 2, NULL, globalSizes, localSizes, 0, NULL, MAYBE_EVENTREF
        );
        CHECK_ERR(err);
        MAYBE_PROFILE("Attention");
        MAYBE_FREE_EVENT;
      }
    }

    // Step 5: Output projection: attnOut (N, numHeads*vHeadDim, H, W) -> trunkScratch (N, C, H, W)
    outProj.apply(handle, batchSize, attnOut.buf, trunkScratch, mask, convWorkspace);

#ifdef DEBUG_INTERMEDIATE_VALUES
    debugPrint3D("OPENCL Attn outProj", handle, trunkScratch, batchSize, inChannels, mask);
#endif

    // Step 6: Add residual: trunk += trunkScratch
    addPointWise(handle, trunk, trunkScratch, checkedTotalElts(batchSize, inChannels, paddedNNXYLen, "OpenCL addPointWise"));

#ifdef DEBUG_INTERMEDIATE_VALUES
    debugPrint3D("OPENCL Attn residual", handle, trunk, batchSize, inChannels, mask);
#endif
  }

  ConvWorkspaceEltsNeeded requiredConvWorkspaceElts(ComputeHandleInternal* handle, size_t maxBatchSize) const {
    ConvWorkspaceEltsNeeded maxElts;
    maxElts = ConvWorkspaceEltsNeeded::getMax(maxElts, qProj.requiredConvWorkspaceElts(handle, maxBatchSize));
    maxElts = ConvWorkspaceEltsNeeded::getMax(maxElts, kProj.requiredConvWorkspaceElts(handle, maxBatchSize));
    maxElts = ConvWorkspaceEltsNeeded::getMax(maxElts, vProj.requiredConvWorkspaceElts(handle, maxBatchSize));
    maxElts = ConvWorkspaceEltsNeeded::getMax(maxElts, outProj.requiredConvWorkspaceElts(handle, maxBatchSize));
    return maxElts;
  }

  TransformerAttentionBlock() = delete;
  TransformerAttentionBlock(const TransformerAttentionBlock&) = delete;
  TransformerAttentionBlock& operator=(const TransformerAttentionBlock&) = delete;
};

//--------------------------------------------------------------

struct TransformerFFNBlock {
  const string name;
  const int numChannels;
  const int ffnChannels;
  const bool useSwiGLU;

  const int paddedNNXYLen;

  const TransformerRMSNormLayer preLN;
  const TransformerMatMulLayer linear1;
  std::unique_ptr<TransformerMatMulLayer> linearGate; // only if useSwiGLU
  const TransformerMatMulLayer linear2;

  TransformerFFNBlock(
    ComputeHandleInternal* handle,
    const TransformerFFNDesc* desc
  ) :
    name(desc->name),
    numChannels(desc->numChannels),
    ffnChannels(desc->ffnChannels),
    useSwiGLU(desc->useSwiGLU),
    paddedNNXYLen(handle->paddedNNXYLen),
    preLN(handle, &desc->preLN),
    linear1(handle, &desc->linear1),
    linear2(handle, &desc->linear2)
  {
    if(!useSwiGLU) {
      throw StringError("Non-SwiGLU transformer FFN is not yet supported in OpenCL backend");
    }
    linearGate = std::make_unique<TransformerMatMulLayer>(handle, &desc->linearGate);
  }

  ~TransformerFFNBlock() {
  }

  void apply(
    ComputeHandleInternal* handle,
    ScratchBuffers* scratch,
    int batchSize,
    cl_mem trunk,        // (N, C, H, W) - input and residual target
    cl_mem trunkScratch, // temp
    cl_mem mask,
    cl_mem maskSum,
    cl_mem convWorkspace
  ) const {
    (void)maskSum;

    // Step 1: RMSNorm
    preLN.apply(handle, batchSize, trunk, trunkScratch, mask);

#ifdef DEBUG_INTERMEDIATE_VALUES
    debugPrint3D("OPENCL FFN RMSNorm out", handle, trunkScratch, batchSize, numChannels, mask);
#endif

    // Step 2: linear1 projection -> ffn buffer
    SizedBuf<cl_mem> ffnBuf(scratch->allocator, scratch->getBufSizeXY(ffnChannels));
    linear1.apply(handle, batchSize, trunkScratch, ffnBuf.buf, mask, convWorkspace);

    // Non-SwiGLU FFN is rejected at construction, so useSwiGLU is guaranteed true here.
    // Step 2b: gate projection
    SizedBuf<cl_mem> gateBuf(scratch->allocator, scratch->getBufSizeXY(ffnChannels));
    linearGate->apply(handle, batchSize, trunkScratch, gateBuf.buf, mask, convWorkspace);

    // Step 3: SwiGLU: output = SiLU(linear1) * gate (no mask needed, inputs already masked)
    int totalSize = checkedTotalElts(batchSize, ffnChannels, paddedNNXYLen, "OpenCL SwiGLU");
    cl_int err;
    MAYBE_EVENT;
    err = OpenCLHelpers::doSwiGLU(
      handle->transformerSwiGLUKernel, handle->commandQueue, handle->tuneParams,
      ffnBuf.buf, gateBuf.buf, ffnBuf.buf, totalSize, MAYBE_EVENTREF
    );
    CHECK_ERR(err);
    MAYBE_PROFILE("SwiGLU");
    MAYBE_FREE_EVENT;

#ifdef DEBUG_INTERMEDIATE_VALUES
    debugPrint3D("OPENCL FFN SwiGLU", handle, ffnBuf.buf, batchSize, ffnChannels, mask);
#endif

    // Step 4: linear2 projection: ffnBuf (N, ffnC, H, W) -> trunkScratch (N, C, H, W)
    linear2.apply(handle, batchSize, ffnBuf.buf, trunkScratch, mask, convWorkspace);

    // Step 5: Add residual
    addPointWise(handle, trunk, trunkScratch, checkedTotalElts(batchSize, numChannels, paddedNNXYLen, "OpenCL addPointWise"));

#ifdef DEBUG_INTERMEDIATE_VALUES
    debugPrint3D("OPENCL FFN residual", handle, trunk, batchSize, numChannels, mask);
#endif
  }

  ConvWorkspaceEltsNeeded requiredConvWorkspaceElts(ComputeHandleInternal* handle, size_t maxBatchSize) const {
    ConvWorkspaceEltsNeeded maxElts;
    maxElts = ConvWorkspaceEltsNeeded::getMax(maxElts, linear1.requiredConvWorkspaceElts(handle, maxBatchSize));
    if(linearGate)
      maxElts = ConvWorkspaceEltsNeeded::getMax(maxElts, linearGate->requiredConvWorkspaceElts(handle, maxBatchSize));
    maxElts = ConvWorkspaceEltsNeeded::getMax(maxElts, linear2.requiredConvWorkspaceElts(handle, maxBatchSize));
    return maxElts;
  }

  TransformerFFNBlock() = delete;
  TransformerFFNBlock(const TransformerFFNBlock&) = delete;
  TransformerFFNBlock& operator=(const TransformerFFNBlock&) = delete;
};


//--------------------------------------------------------------

BlockStack::BlockStack(
  ComputeHandleInternal* handle,
  const std::vector<std::pair<int, unique_ptr_void>>& descBlocks,
  int nBlocks,
  int trunkChannels,
  int nnX,
  int nnY,
  bool useFP16
) :
  numBlocks(nBlocks),
  trunkNumChannels(trunkChannels),
  nnXLen(nnX),
  nnYLen(nnY)
{
  testAssert(descBlocks.size() == numBlocks);
  for(int i = 0; i<numBlocks; i++) {
    if(descBlocks[i].first == ORDINARY_BLOCK_KIND) {
      ResidualBlockDesc* blockDesc = (ResidualBlockDesc*)descBlocks[i].second.get();
      unique_ptr_void blockPtr = make_unique_void(
        new ResidualBlock(
          handle,
          blockDesc,
          nnXLen,
          nnYLen,
          useFP16
        )
      );
      blocks.emplace_back(ORDINARY_BLOCK_KIND,std::move(blockPtr));
    }
    else if(descBlocks[i].first == GLOBAL_POOLING_BLOCK_KIND) {
      GlobalPoolingResidualBlockDesc* blockDesc = (GlobalPoolingResidualBlockDesc*)descBlocks[i].second.get();
      unique_ptr_void blockPtr = make_unique_void(
        new GlobalPoolingResidualBlock(
          handle,
          blockDesc,
          nnXLen,
          nnYLen,
          useFP16
        )
      );
      blocks.emplace_back(GLOBAL_POOLING_BLOCK_KIND,std::move(blockPtr));
    }
    else if(descBlocks[i].first == NESTED_BOTTLENECK_BLOCK_KIND) {
      NestedBottleneckResidualBlockDesc* blockDesc = (NestedBottleneckResidualBlockDesc*)descBlocks[i].second.get();
      unique_ptr_void blockPtr = make_unique_void(
        new NestedBottleneckResidualBlock(
          handle,
          blockDesc,
          nnXLen,
          nnYLen,
          useFP16
        )
      );
      blocks.emplace_back(NESTED_BOTTLENECK_BLOCK_KIND,std::move(blockPtr));
    }
    else if(descBlocks[i].first == TRANSFORMER_ATTENTION_BLOCK_KIND) {
      TransformerAttentionDesc* blockDesc = (TransformerAttentionDesc*)descBlocks[i].second.get();
      unique_ptr_void blockPtr = make_unique_void(
        new TransformerAttentionBlock(handle, blockDesc, nnXLen, nnYLen)
      );
      blocks.emplace_back(TRANSFORMER_ATTENTION_BLOCK_KIND, std::move(blockPtr));
    }
    else if(descBlocks[i].first == TRANSFORMER_FFN_BLOCK_KIND) {
      TransformerFFNDesc* blockDesc = (TransformerFFNDesc*)descBlocks[i].second.get();
      unique_ptr_void blockPtr = make_unique_void(
        new TransformerFFNBlock(handle, blockDesc)
      );
      blocks.emplace_back(TRANSFORMER_FFN_BLOCK_KIND, std::move(blockPtr));
    }
    else {
      ASSERT_UNREACHABLE;
    }
  }
}

BlockStack::~BlockStack() {
}

ConvWorkspaceEltsNeeded BlockStack::requiredConvWorkspaceElts(ComputeHandleInternal* handle, size_t maxBatchSize) const {
  ConvWorkspaceEltsNeeded maxElts;

  for(int i = 0; i<blocks.size(); i++) {
    if(blocks[i].first == ORDINARY_BLOCK_KIND) {
      ResidualBlock* block = (ResidualBlock*)blocks[i].second.get();
      maxElts = ConvWorkspaceEltsNeeded::getMax(maxElts,block->requiredConvWorkspaceElts(handle,maxBatchSize));
    }
    else if(blocks[i].first == GLOBAL_POOLING_BLOCK_KIND) {
      GlobalPoolingResidualBlock* block = (GlobalPoolingResidualBlock*)blocks[i].second.get();
      maxElts = ConvWorkspaceEltsNeeded::getMax(maxElts,block->requiredConvWorkspaceElts(handle,maxBatchSize));
    }
    else if(blocks[i].first == NESTED_BOTTLENECK_BLOCK_KIND) {
      NestedBottleneckResidualBlock* block = (NestedBottleneckResidualBlock*)blocks[i].second.get();
      maxElts = ConvWorkspaceEltsNeeded::getMax(maxElts,block->requiredConvWorkspaceElts(handle,maxBatchSize));
    }
    else if(blocks[i].first == TRANSFORMER_ATTENTION_BLOCK_KIND) {
      TransformerAttentionBlock* block = (TransformerAttentionBlock*)blocks[i].second.get();
      maxElts = ConvWorkspaceEltsNeeded::getMax(maxElts,block->requiredConvWorkspaceElts(handle,maxBatchSize));
    }
    else if(blocks[i].first == TRANSFORMER_FFN_BLOCK_KIND) {
      TransformerFFNBlock* block = (TransformerFFNBlock*)blocks[i].second.get();
      maxElts = ConvWorkspaceEltsNeeded::getMax(maxElts,block->requiredConvWorkspaceElts(handle,maxBatchSize));
    }
    else {
      ASSERT_UNREACHABLE;
    }
  }
  return maxElts;
}

void BlockStack::apply(
  ComputeHandleInternal* handle,
  ScratchBuffers* scratch,
  int batchSize,
  cl_mem trunk,
  cl_mem trunkScratch,
  cl_mem mask,
  cl_mem maskSum,
  cl_mem convWorkspace,
  cl_mem convWorkspace2
) const {
  for(int i = 0; i<blocks.size(); i++) {
#ifdef DEBUG_INTERMEDIATE_VALUES
    debugPrint3D("OPENCL Blockstack block " + Global::intToString(i), handle, trunk, batchSize, trunkNumChannels, mask);
#endif

    if(blocks[i].first == ORDINARY_BLOCK_KIND) {
      ResidualBlock* block = (ResidualBlock*)blocks[i].second.get();
      block->apply(
        handle,
        scratch,
        batchSize,
        trunk,
        trunkScratch,
        mask,
        convWorkspace,
        convWorkspace2
      );
    }
    else if(blocks[i].first == GLOBAL_POOLING_BLOCK_KIND) {
      GlobalPoolingResidualBlock* block = (GlobalPoolingResidualBlock*)blocks[i].second.get();
      block->apply(
        handle,
        scratch,
        batchSize,
        trunk,
        trunkScratch,
        mask,
        maskSum,
        convWorkspace,
        convWorkspace2
      );
    }
    else if(blocks[i].first == NESTED_BOTTLENECK_BLOCK_KIND) {
      NestedBottleneckResidualBlock* block = (NestedBottleneckResidualBlock*)blocks[i].second.get();
      block->apply(
        handle,
        scratch,
        batchSize,
        trunk,
        trunkScratch,
        mask,
        maskSum,
        convWorkspace,
        convWorkspace2
      );
    }
    else if(blocks[i].first == TRANSFORMER_ATTENTION_BLOCK_KIND) {
      TransformerAttentionBlock* block = (TransformerAttentionBlock*)blocks[i].second.get();
      block->apply(handle, scratch, batchSize, trunk, trunkScratch, mask, maskSum, convWorkspace);
    }
    else if(blocks[i].first == TRANSFORMER_FFN_BLOCK_KIND) {
      TransformerFFNBlock* block = (TransformerFFNBlock*)blocks[i].second.get();
      block->apply(handle, scratch, batchSize, trunk, trunkScratch, mask, maskSum, convWorkspace);
    }
    else {
      ASSERT_UNREACHABLE;
    }

  }
}

//--------------------------------------------------------------

struct SGFMetadataEncoder {
  const string name;

  const MatMulLayer mul1;
  const MatBiasLayer bias1;
  const MatMulLayer mul2;
  const MatBiasLayer bias2;
  const MatMulLayer mul3;

  SGFMetadataEncoder(
    ComputeHandleInternal* handle,
    const SGFMetadataEncoderDesc* desc
  ) :
    name(desc->name),
    mul1(handle,&desc->mul1),
    bias1(handle,&desc->bias1,desc->act1.activation),
    mul2(handle,&desc->mul2),
    bias2(handle,&desc->bias2,desc->act2.activation),
    mul3(handle,&desc->mul3)
  {
  }

  ~SGFMetadataEncoder() {
  }

  void apply(
    ComputeHandleInternal* handle,
    ScratchBuffers* scratch,
    int batchSize,
    cl_mem input,
    cl_mem output
  ) const {
    SizedBuf<cl_mem> internalBuf1(scratch->allocator, scratch->getBufSizeFloat(std::max(mul1.outChannels,mul2.outChannels)));
    SizedBuf<cl_mem> internalBuf2(scratch->allocator, scratch->getBufSizeFloat(std::max(mul1.outChannels,mul2.outChannels)));
    mul1.apply(handle,batchSize,input,internalBuf1.buf);
    bias1.apply(handle,batchSize,internalBuf1.buf);
    mul2.apply(handle,batchSize,internalBuf1.buf,internalBuf2.buf);
    bias2.apply(handle,batchSize,internalBuf2.buf);
    mul3.apply(handle,batchSize,internalBuf2.buf,output);
  }

  SGFMetadataEncoder() = delete;
  SGFMetadataEncoder(const SGFMetadataEncoder&) = delete;
  SGFMetadataEncoder& operator=(const SGFMetadataEncoder&) = delete;

};


//--------------------------------------------------------------

struct Trunk {
  const string name;
  const int modelVersion;
  const int trunkNumChannels;
  const int midNumChannels;
  const int regularNumChannels;
  const int gpoolNumChannels;
  const int trunkNormKind;

  const int nnXLen;
  const int nnYLen;
  const int paddedNNXYLen;

  std::unique_ptr<ConvLayer> initialConv;
  std::unique_ptr<MatMulLayer> initialMatMul;
  std::unique_ptr<SGFMetadataEncoder> sgfMetadataEncoder;
  const BlockStack blocks;
  std::unique_ptr<BatchNormLayer> trunkTipBN;
  std::unique_ptr<RMSNormLayer> trunkTipRMSNorm;

  Trunk() = delete;
  Trunk(const Trunk&) = delete;
  Trunk& operator=(const Trunk&) = delete;

  Trunk(
    ComputeHandleInternal* handle,
    const TrunkDesc* desc,
    int maxBatchSize,
    int nnX,
    int nnY,
    bool useFP16
  ) :
    name(desc->name),
    modelVersion(desc->modelVersion),
    trunkNumChannels(desc->trunkNumChannels),
    midNumChannels(desc->midNumChannels),
    regularNumChannels(desc->regularNumChannels),
    gpoolNumChannels(desc->gpoolNumChannels),
    trunkNormKind(desc->trunkNormKind),
    nnXLen(nnX),
    nnYLen(nnY),
    paddedNNXYLen(handle->paddedNNXYLen),
    blocks(handle,desc->blocks,desc->numBlocks,desc->trunkNumChannels,nnX,nnY,useFP16)
  {
    checkBufferSize(maxBatchSize,nnXLen,nnYLen,trunkNumChannels);
    checkBufferSize(maxBatchSize,nnXLen,nnYLen,midNumChannels);
    checkBufferSize(maxBatchSize,nnXLen,nnYLen,regularNumChannels);
    checkBufferSize(maxBatchSize,nnXLen,nnYLen,gpoolNumChannels);

    initialConv = std::make_unique<ConvLayer>(handle,&desc->initialConv,nnXLen,nnYLen,useFP16);
    initialMatMul = std::make_unique<MatMulLayer>(handle,&desc->initialMatMul);
    if(desc->metaEncoderVersion > 0) {
      sgfMetadataEncoder = std::make_unique<SGFMetadataEncoder>(handle,&desc->sgfMetadataEncoder);
      testAssert(sgfMetadataEncoder->mul3.outChannels == initialMatMul->outChannels);
    }
    if(desc->trunkNormKind == TRUNK_NORM_KIND_STANDARD) {
      trunkTipBN = std::make_unique<BatchNormLayer>(handle,&desc->trunkTipBN,&desc->trunkTipActivation,useFP16);
    }
    else {
      trunkTipRMSNorm = std::make_unique<RMSNormLayer>(handle,&desc->trunkTipRMSNorm,desc->trunkTipActivation.activation);
    }
  }

  ~Trunk() {
  }

  ConvWorkspaceEltsNeeded requiredConvWorkspaceElts(ComputeHandleInternal* handle, size_t maxBatchSize) const {
    ConvWorkspaceEltsNeeded maxElts = ConvWorkspaceEltsNeeded::getMax(
      initialConv->requiredConvWorkspaceElts(handle,maxBatchSize),
      blocks.requiredConvWorkspaceElts(handle,maxBatchSize)
    );
    if(trunkTipRMSNorm)
      maxElts = ConvWorkspaceEltsNeeded::getMax(maxElts, trunkTipRMSNorm->requiredConvWorkspaceElts(handle,maxBatchSize));
    return maxElts;
  }

  void apply(
    ComputeHandleInternal* handle,
    ScratchBuffers* scratch,
    int batchSize,
    cl_mem input,
    cl_mem inputGlobal,
    cl_mem inputMeta,
    cl_mem trunk,
    cl_mem mask,
    cl_mem maskSum,
    cl_mem convWorkspace,
    cl_mem convWorkspace2
  ) const {

    SizedBuf<cl_mem> trunkScratch(scratch->allocator, scratch->getBufSizeXY(trunkNumChannels));

    initialConv->apply(handle,batchSize,input,trunk,convWorkspace,convWorkspace2);

    #ifdef DEBUG_INTERMEDIATE_VALUES
    debugPrint3D(string("Initial bin features"), handle, input, batchSize, initialConv->inChannels);
    debugPrint3D(string("After initial conv"), handle, trunk, batchSize, trunkNumChannels);
    #endif

    //The matmul and metadata encoder outputs are FP32 per batch and channel, so they get their own buffer.
    //Writing them into trunkScratch would leave FP32 bit patterns in its spatial padding, which no later kernel
    //overwrites, and the residual adds would carry them into the trunk as arbitrary FP16 values, including inf/NaN.
    SizedBuf<cl_mem> channelBiases(scratch->allocator, scratch->getBufSizeFloat(trunkNumChannels));
    initialMatMul->apply(handle,batchSize,inputGlobal,channelBiases.buf);
    //Then accumulate it into trunk, broadcasting during the process
    addChannelBiases(handle, trunk, channelBiases.buf, batchSize * trunkNumChannels, paddedNNXYLen);

    if(sgfMetadataEncoder != nullptr) {
      testAssert(inputMeta != NULL);
      sgfMetadataEncoder->apply(handle,scratch,batchSize,inputMeta,channelBiases.buf);
      //Then accumulate it into trunk, broadcasting during the process
      addChannelBiases(handle, trunk, channelBiases.buf, batchSize * trunkNumChannels, paddedNNXYLen);
    }
    else {
      testAssert(inputMeta == NULL);
    }

    blocks.apply(handle,scratch,batchSize,trunk,trunkScratch.buf,mask,maskSum,convWorkspace,convWorkspace2);

    if(trunkNormKind == TRUNK_NORM_KIND_STANDARD) {
      trunkTipBN->apply(handle,batchSize,trunk,trunk,mask);
    }
    else {
      // RMSNorm (spatial or non-spatial or grouped) for trunk tip, with fused activation
      trunkTipRMSNorm->apply(handle,batchSize,trunk,trunk,mask,maskSum,convWorkspace,convWorkspace2);
    }

    #ifdef DEBUG_INTERMEDIATE_VALUES
    debugPrint3D(string("Trunk tip"), handle, trunk, batchSize, trunkNumChannels);
    #endif
  }

};

//--------------------------------------------------------------

struct PolicyHead {
  const string name;
  const int modelVersion;
  const int nnXLen;
  const int nnYLen;
  const int paddedNNXYLen;
  const int p1Channels;
  const int g1Channels;
  const int p2Channels;

  std::unique_ptr<ConvLayer> p1Conv;
  std::unique_ptr<ConvLayer> g1Conv;
  std::unique_ptr<BatchNormLayer> g1BN;
  std::unique_ptr<MatMulLayer> gpoolToBiasMul;
  std::unique_ptr<BatchNormLayer> p1BN;
  std::unique_ptr<ConvLayer> p2Conv;
  std::unique_ptr<MatMulLayer> gpoolToPassMul;
  std::unique_ptr<MatBiasLayer> gpoolToPassBias;
  std::unique_ptr<MatMulLayer> gpoolToPassMul2;

  PolicyHead() = delete;
  PolicyHead(const PolicyHead&) = delete;
  PolicyHead& operator=(const PolicyHead&) = delete;

  PolicyHead(
    ComputeHandleInternal* handle,
    const PolicyHeadDesc* desc,
    int nnX,
    int nnY,
    bool useFP16
  ) :
    name(desc->name),
    modelVersion(desc->modelVersion),
    nnXLen(nnX),
    nnYLen(nnY),
    paddedNNXYLen(handle->paddedNNXYLen),
    p1Channels(desc->p1Conv.outChannels),
    g1Channels(desc->g1Conv.outChannels),
    p2Channels(desc->p2Conv.outChannels)
  {
    p1Conv = std::make_unique<ConvLayer>(handle,&desc->p1Conv,nnXLen,nnYLen,useFP16);
    g1Conv = std::make_unique<ConvLayer>(handle,&desc->g1Conv,nnXLen,nnYLen,useFP16);
    g1BN = std::make_unique<BatchNormLayer>(handle,&desc->g1BN,&desc->g1Activation,useFP16);
    gpoolToBiasMul = std::make_unique<MatMulLayer>(handle,&desc->gpoolToBiasMul);
    p1BN = std::make_unique<BatchNormLayer>(handle,&desc->p1BN,&desc->p1Activation,useFP16);
    p2Conv = std::make_unique<ConvLayer>(handle,&desc->p2Conv,nnXLen,nnYLen,useFP16);
    gpoolToPassMul = std::make_unique<MatMulLayer>(handle,&desc->gpoolToPassMul);
    gpoolToPassBias = std::make_unique<MatBiasLayer>(handle,&desc->gpoolToPassBias,desc->passActivation.activation);
    gpoolToPassMul2 = std::make_unique<MatMulLayer>(handle,&desc->gpoolToPassMul2);
  }

  ~PolicyHead() {
  }

  ConvWorkspaceEltsNeeded requiredConvWorkspaceElts(ComputeHandleInternal* handle, size_t maxBatchSize) const {
    ConvWorkspaceEltsNeeded maxElts;
    maxElts = ConvWorkspaceEltsNeeded::getMax(maxElts,p1Conv->requiredConvWorkspaceElts(handle,maxBatchSize));
    maxElts = ConvWorkspaceEltsNeeded::getMax(maxElts,g1Conv->requiredConvWorkspaceElts(handle,maxBatchSize));
    maxElts = ConvWorkspaceEltsNeeded::getMax(maxElts,p2Conv->requiredConvWorkspaceElts(handle,maxBatchSize));
    return maxElts;
  }

  void apply(
    ComputeHandleInternal* handle,
    ScratchBuffers* scratch,
    int batchSize,
    cl_mem mask,
    cl_mem maskSum,
    cl_mem trunk,
    cl_mem policyPass,
    cl_mem policy,
    cl_mem convWorkspace,
    cl_mem convWorkspace2
  ) const {
    SizedBuf<cl_mem> p1Out(scratch->allocator, scratch->getBufSizeXY(p1Channels));
    SizedBuf<cl_mem> gpoolOut(scratch->allocator, scratch->getBufSizeXY(g1Channels));
    SizedBuf<cl_mem> gpoolConcat(scratch->allocator, scratch->getBufSizeFloat(g1Channels*3));
    SizedBuf<cl_mem> gpoolBias(scratch->allocator, scratch->getBufSizeFloat(p1Channels));
    SizedBuf<cl_mem> p1Pass(scratch->allocator, scratch->getBufSizeFloat(p1Channels));

    p1Conv->apply(handle,batchSize,trunk,p1Out.buf,convWorkspace,convWorkspace2);

    g1Conv->apply(handle,batchSize,trunk,gpoolOut.buf,convWorkspace,convWorkspace2);
    g1BN->apply(handle,batchSize,gpoolOut.buf,gpoolOut.buf,mask);

    performGPoolMask(handle, batchSize, g1Channels, paddedNNXYLen, gpoolOut.buf, gpoolConcat.buf, mask, maskSum);

    gpoolToBiasMul->apply(handle,batchSize,gpoolConcat.buf,gpoolBias.buf);

    #ifdef DEBUG_INTERMEDIATE_VALUES
    debugPrint3D(string("p1 pre-gpool-sum"), handle, p1Out.buf, batchSize, p1Channels);
    debugPrint3D(string("g1 pre-gpool"), handle, gpoolOut.buf, batchSize, g1Channels);
    debugPrint2D(string("g1 pooled"), handle, gpoolConcat.buf, batchSize, g1Channels*3);
    debugPrint2D(string("g1 biases"), handle, gpoolBias.buf, batchSize, p1Channels);
    #endif

    addChannelBiases(handle, p1Out.buf, gpoolBias.buf, batchSize * p1Channels, paddedNNXYLen);

    p1BN->apply(handle,batchSize,p1Out.buf,p1Out.buf,mask);

    p2Conv->apply(handle,batchSize,p1Out.buf,policy,convWorkspace,convWorkspace2);
    if(modelVersion >= 15) {
      gpoolToPassMul->apply(handle,batchSize,gpoolConcat.buf,p1Pass.buf);
      gpoolToPassBias->apply(handle,batchSize,p1Pass.buf);
      gpoolToPassMul2->apply(handle,batchSize,p1Pass.buf,policyPass);
    }
    else {
      gpoolToPassMul->apply(handle,batchSize,gpoolConcat.buf,policyPass);
    }

    #ifdef DEBUG_INTERMEDIATE_VALUES
    debugPrint3D(string("p1 after-gpool-sum"), handle, p1Out.buf, batchSize, p1Channels);
    debugPrint3D(string("p2"), handle, policy, batchSize, p2Channels);
    debugPrint2D(string("p2pass"), handle, policyPass, batchSize, 1);
    #endif
  }

};

//--------------------------------------------------------------

struct ValueHead {
  string name;
  int modelVersion;
  int nnXLen;
  int nnYLen;
  int paddedNNXYLen;
  int v1Channels;
  int v2Channels;
  int valueChannels;
  int scoreValueChannels;
  int ownershipChannels;

  std::unique_ptr<ConvLayer> v1Conv;
  std::unique_ptr<BatchNormLayer> v1BN;
  std::unique_ptr<MatMulLayer> v2Mul;
  std::unique_ptr<MatBiasLayer> v2Bias;
  std::unique_ptr<MatMulLayer> v3Mul;
  std::unique_ptr<MatBiasLayer> v3Bias;
  std::unique_ptr<MatMulLayer> sv3Mul;
  std::unique_ptr<MatBiasLayer> sv3Bias;
  std::unique_ptr<ConvLayer> vOwnershipConv;

  ValueHead() = delete;
  ValueHead(const ValueHead&) = delete;
  ValueHead& operator=(const ValueHead&) = delete;

  ValueHead(
    ComputeHandleInternal* handle,
    const ValueHeadDesc* desc,
    int nnX,
    int nnY,
    bool useFP16
  ) {
    name = desc->name;
    modelVersion = desc->modelVersion;
    nnXLen = nnX;
    nnYLen = nnY;
    paddedNNXYLen = handle->paddedNNXYLen;
    v1Channels = desc->v1Conv.outChannels;
    v2Channels = desc->v2Mul.outChannels;
    valueChannels = desc->v3Mul.outChannels;
    scoreValueChannels = desc->sv3Mul.outChannels;
    ownershipChannels = desc->vOwnershipConv.outChannels;

    v1Conv = std::make_unique<ConvLayer>(handle,&desc->v1Conv,nnXLen,nnYLen,useFP16);
    v1BN = std::make_unique<BatchNormLayer>(handle,&desc->v1BN,&desc->v1Activation,useFP16);
    v2Mul = std::make_unique<MatMulLayer>(handle,&desc->v2Mul);
    v2Bias = std::make_unique<MatBiasLayer>(handle,&desc->v2Bias,desc->v2Activation.activation);
    v3Mul = std::make_unique<MatMulLayer>(handle,&desc->v3Mul);
    v3Bias = std::make_unique<MatBiasLayer>(handle,&desc->v3Bias,ACTIVATION_IDENTITY);
    sv3Mul = std::make_unique<MatMulLayer>(handle,&desc->sv3Mul);
    sv3Bias = std::make_unique<MatBiasLayer>(handle,&desc->sv3Bias,ACTIVATION_IDENTITY);
    vOwnershipConv = std::make_unique<ConvLayer>(handle,&desc->vOwnershipConv,nnXLen,nnYLen,useFP16);
  }

  ~ValueHead() {
  }

  ConvWorkspaceEltsNeeded requiredConvWorkspaceElts(ComputeHandleInternal* handle, size_t maxBatchSize) const {
    ConvWorkspaceEltsNeeded maxElts;
    maxElts = ConvWorkspaceEltsNeeded::getMax(maxElts,v1Conv->requiredConvWorkspaceElts(handle,maxBatchSize));
    maxElts = ConvWorkspaceEltsNeeded::getMax(maxElts,vOwnershipConv->requiredConvWorkspaceElts(handle,maxBatchSize));
    return maxElts;
  }

  void apply(
    ComputeHandleInternal* handle,
    ScratchBuffers* scratch,
    int batchSize,
    cl_mem mask,
    cl_mem maskSum,
    cl_mem trunk,
    cl_mem value,
    cl_mem scoreValue,
    cl_mem ownership,
    cl_mem convWorkspace,
    cl_mem convWorkspace2
  ) const {
    SizedBuf<cl_mem> v1Out(scratch->allocator, scratch->getBufSizeXY(v1Channels));
    SizedBuf<cl_mem> v1Mean(scratch->allocator, scratch->getBufSizeFloat(v1Channels*3));
    SizedBuf<cl_mem> v2Out(scratch->allocator, scratch->getBufSizeFloat(v2Channels));

    v1Conv->apply(handle,batchSize,trunk,v1Out.buf,convWorkspace,convWorkspace2);
    v1BN->apply(handle,batchSize,v1Out.buf,v1Out.buf,mask);

    performValueHeadPool(handle, batchSize, v1Channels, paddedNNXYLen, v1Out.buf, v1Mean.buf, maskSum);

    v2Mul->apply(handle,batchSize,v1Mean.buf,v2Out.buf);
    v2Bias->apply(handle,batchSize,v2Out.buf);
    v3Mul->apply(handle,batchSize,v2Out.buf,value);
    v3Bias->apply(handle,batchSize,value);

    sv3Mul->apply(handle,batchSize,v2Out.buf,scoreValue);
    sv3Bias->apply(handle,batchSize,scoreValue);

    #ifdef DEBUG_INTERMEDIATE_VALUES
    debugPrint3D(string("v1"), handle, v1Out.buf, batchSize, v1Channels);
    debugPrint2D(string("v1 pooled"), handle, v1Mean.buf, batchSize, v1Channels);
    debugPrint2D(string("v2"), handle, v2Out.buf, batchSize, v1Channels);
    #endif

    vOwnershipConv->apply(handle,batchSize,v1Out.buf,ownership,convWorkspace,convWorkspace2);
  }

};

//--------------------------------------------------------------

static void computeMaskSums(
  ComputeHandleInternal* handle,
  cl_mem mask,
  cl_mem maskSum,
  int batchSize,
  int paddedNNXYLen
) {
  cl_int err;
  MAYBE_EVENT;
  err = OpenCLHelpers::computeMaskSums(
    handle->sumChannelsNCHWKernel,
    handle->commandQueue,
    handle->tuneParams,
    mask,
    maskSum,
    batchSize,
    paddedNNXYLen,
    MAYBE_EVENTREF
  );
  CHECK_ERR(err);
  MAYBE_PROFILE("MaskSums");
  MAYBE_FREE_EVENT;
}


//--------------------------------------------------------------

struct Model {
  string name;
  int modelVersion;
  int maxBatchSize;
  int nnXLen;
  int nnYLen;
  int paddedNNXYLen;
  int numInputChannels;
  int numInputGlobalChannels;
  int numInputMetaChannels;
  int numPolicyChannels;
  int numValueChannels;
  int numScoreValueChannels;
  int numOwnershipChannels;

  std::unique_ptr<Trunk> trunk;
  std::unique_ptr<PolicyHead> policyHead;
  std::unique_ptr<ValueHead> valueHead;

  Model() = delete;
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  Model(
    ComputeHandleInternal* handle,
    const ModelDesc* desc,
    int maxBatchSz,
    int nnX,
    int nnY
  ) {
    name = desc->name;
    modelVersion = desc->modelVersion;
    maxBatchSize = maxBatchSz;

    nnXLen = nnX;
    nnYLen = nnY;
    paddedNNXYLen = handle->paddedNNXYLen;
    if(nnXLen > NNPos::MAX_BOARD_LEN)
      throw StringError(Global::strprintf("nnXLen (%d) is greater than NNPos::MAX_BOARD_LEN (%d)",
        nnXLen, NNPos::MAX_BOARD_LEN
      ));
    if(nnYLen > NNPos::MAX_BOARD_LEN)
      throw StringError(Global::strprintf("nnYLen (%d) is greater than NNPos::MAX_BOARD_LEN (%d)",
        nnYLen, NNPos::MAX_BOARD_LEN
      ));
    // Most kernels index a tensor of batch * padded board positions * channels with 32-bit ints.
    {
      const int maxChannels = desc->maxChannelsPerPosition();
      ModelDesc::checkMaxBatchSizeFits(
        "OpenCL",
        "its widest activation tensor, with " + Global::intToString(maxChannels) + " channels over " +
        Global::intToString(paddedNNXYLen) + " padded board positions,",
        maxBatchSize, (int64_t)paddedNNXYLen * maxChannels, TensorLimits::MAX_ELEMENTS_INT32_INDEXED);
    }

    numInputChannels = desc->numInputChannels;
    numInputGlobalChannels = desc->numInputGlobalChannels;
    numInputMetaChannels = desc->numInputMetaChannels;
    numPolicyChannels = desc->numPolicyChannels;
    numValueChannels = desc->numValueChannels;
    numScoreValueChannels = desc->numScoreValueChannels;
    numOwnershipChannels = desc->numOwnershipChannels;

    int numFeatures = NNModelVersion::getNumSpatialFeatures(modelVersion);
    if(numInputChannels != numFeatures)
      throw StringError(Global::strprintf("Neural net numInputChannels (%d) was not the expected number based on version (%d)",
        numInputChannels, numFeatures
      ));
    int numGlobalFeatures = NNModelVersion::getNumGlobalFeatures(modelVersion);
    if(numInputGlobalChannels != numGlobalFeatures)
      throw StringError(Global::strprintf("Neural net numInputGlobalChannels (%d) was not the expected number based on version (%d)",
        numInputGlobalChannels, numGlobalFeatures
      ));
    if(numInputMetaChannels > 0) {
      if(numInputMetaChannels != SGFMetadata::METADATA_INPUT_NUM_CHANNELS)
        throw StringError(Global::strprintf("Neural net numInputMetaChannels (%d) was not the expected number (%d)",
          numInputMetaChannels, SGFMetadata::METADATA_INPUT_NUM_CHANNELS
        ));
    }

    checkBufferSize(maxBatchSize,nnXLen,nnYLen,numInputChannels);
    checkBufferSize(maxBatchSize,nnXLen,nnYLen,numInputGlobalChannels);
    checkBufferSize(maxBatchSize,nnXLen,nnYLen,numInputMetaChannels);
    checkBufferSize(maxBatchSize,nnXLen,nnYLen,numPolicyChannels);
    checkBufferSize(maxBatchSize,nnXLen,nnYLen,numValueChannels);
    checkBufferSize(maxBatchSize,nnXLen,nnYLen,numScoreValueChannels);
    checkBufferSize(maxBatchSize,nnXLen,nnYLen,numOwnershipChannels);

    bool useFP16 = handle->usingFP16Storage;
    trunk = std::make_unique<Trunk>(handle,&desc->trunk,maxBatchSize,nnXLen,nnYLen,useFP16);
    policyHead = std::make_unique<PolicyHead>(handle,&desc->policyHead,nnXLen,nnYLen,useFP16);
    valueHead = std::make_unique<ValueHead>(handle,&desc->valueHead,nnXLen,nnYLen,useFP16);
  }

  ~Model() {
  }


  ConvWorkspaceEltsNeeded requiredConvWorkspaceElts(ComputeHandleInternal* handle) const {
    return requiredConvWorkspaceElts(handle, maxBatchSize);
  }
  ConvWorkspaceEltsNeeded requiredConvWorkspaceElts(ComputeHandleInternal* handle, int batchSize) const {
    ConvWorkspaceEltsNeeded maxElts;
    maxElts = ConvWorkspaceEltsNeeded::getMax(maxElts,trunk->requiredConvWorkspaceElts(handle,batchSize));
    maxElts = ConvWorkspaceEltsNeeded::getMax(maxElts,policyHead->requiredConvWorkspaceElts(handle,batchSize));
    maxElts = ConvWorkspaceEltsNeeded::getMax(maxElts,valueHead->requiredConvWorkspaceElts(handle,batchSize));
    return maxElts;
  }

  // The Winograd convolution kernels index their workspaces with 32-bit ints. The workspace size depends
  // on the tuned tile size and padding, so this is checked separately from the activation tensors.
  void checkConvWorkspaceFits(ComputeHandleInternal* handle) const {
    const size_t maxElts = (size_t)TensorLimits::MAX_ELEMENTS_INT32_INDEXED;
    auto fits = [&](int batchSize) {
      ConvWorkspaceEltsNeeded elts = requiredConvWorkspaceElts(handle, batchSize);
      return elts.size1 <= maxElts && elts.size2 <= maxElts;
    };
    if(fits(maxBatchSize))
      return;
    int lo = 0;
    int hi = maxBatchSize;
    while(hi - lo > 1) {
      int mid = lo + (hi - lo) / 2;
      if(fits(mid))
        lo = mid;
      else
        hi = mid;
    }
    throw StringError(
      "OpenCL backend: nnMaxBatchSize is " + Global::intToString(maxBatchSize) + ", but at most " +
      Global::intToString(lo) + " is supported for this neural net at this board size (its convolution workspace " +
      "would exceed " + Global::uint64ToString(maxElts) + " elements). Lower nnMaxBatchSize.");
  }


  void apply(
    ComputeHandleInternal* handle,
    ScratchBuffers* scratch,
    int batchSize,

    cl_mem input,
    cl_mem inputGlobal,
    cl_mem inputMeta,
    cl_mem mask,
    cl_mem maskSum,
    cl_mem trunkBuf,

    cl_mem policyPass,
    cl_mem policy,

    cl_mem value,
    cl_mem scoreValue,
    cl_mem ownership,

    cl_mem convWorkspace,
    cl_mem convWorkspace2
  ) const {

    {
      cl_kernel kernel = handle->extractChannel0NCHWKernel;
      clSetKernelArg(kernel, 0, sizeof(cl_mem), (const void *)&input);
      clSetKernelArg(kernel, 1, sizeof(cl_mem), (const void *)&mask);
      clSetKernelArg(kernel, 2, sizeof(int), (const void *)&batchSize);
      clSetKernelArg(kernel, 3, sizeof(int), (const void *)&numInputChannels);
      clSetKernelArg(kernel, 4, sizeof(int), (const void *)&paddedNNXYLen);

      cl_int err;
      static constexpr int nKernelDims = 2;
      size_t globalSizes[nKernelDims] = {powerOf2ify((size_t)paddedNNXYLen), powerOf2ify((size_t)batchSize)};
      size_t* localSizes = NULL;
      MAYBE_EVENT;
      err = clEnqueueNDRangeKernel(
        handle->commandQueue, kernel, nKernelDims, NULL, globalSizes, localSizes, 0, NULL, MAYBE_EVENTREF
      );
      CHECK_ERR(err);
      MAYBE_PROFILE("ExtractMask");
      MAYBE_FREE_EVENT;
    }

    computeMaskSums(handle,mask,maskSum,batchSize,paddedNNXYLen);

    trunk->apply(
      handle,
      scratch,
      batchSize,
      input,
      inputGlobal,
      inputMeta,
      trunkBuf,
      mask,
      maskSum,
      convWorkspace,
      convWorkspace2
    );
    policyHead->apply(
      handle,
      scratch,
      batchSize,
      mask,
      maskSum,
      trunkBuf,
      policyPass,
      policy,
      convWorkspace,
      convWorkspace2
    );
    valueHead->apply(
      handle,
      scratch,
      batchSize,
      mask,
      maskSum,
      trunkBuf,
      value,
      scoreValue,
      ownership,
      convWorkspace,
      convWorkspace2
    );
  }

};

//--------------------------------------------------------------

struct Buffers {
  cl_mem input;
  cl_mem inputGlobal;
  cl_mem inputMeta;
  size_t inputElts;
  size_t inputGlobalElts;
  size_t inputMetaElts;

  cl_mem mask;
  cl_mem maskSum;

  cl_mem trunk;

  cl_mem policyPass;
  cl_mem policy;
  size_t policyPassElts;
  size_t policyElts;

  cl_mem value;
  size_t valueElts;
  cl_mem scoreValue;
  size_t scoreValueElts;
  cl_mem ownership;
  size_t ownershipElts;

  cl_mem convWorkspace;
  cl_mem convWorkspace2;

  Buffers() = delete;
  Buffers(const Buffers&) = delete;
  Buffers& operator=(const Buffers&) = delete;

  Buffers(ComputeHandleInternal* handle, const Model& m) {
    size_t batchXYElts = (size_t)m.maxBatchSize * m.paddedNNXYLen;
    size_t batchElts = (size_t)m.maxBatchSize;

    bool useFP16 = handle->usingFP16Storage;

    inputElts = m.numInputChannels * batchXYElts;
    inputGlobalElts = m.numInputGlobalChannels * batchElts;
    inputMetaElts = m.numInputMetaChannels * batchElts;

    input = createReadWriteBuffer(handle, inputElts, useFP16);
    inputGlobal = createReadWriteBuffer(handle, inputGlobalElts, false);
    if(m.numInputMetaChannels > 0) {
      inputMeta = createReadWriteBuffer(handle, inputMetaElts, false);
    }
    else {
      inputMeta = NULL;
    }

    mask = createReadWriteBuffer(handle, batchXYElts, useFP16);
    maskSum = createReadWriteBuffer(handle, batchElts, false);

    trunk = createReadWriteBuffer(handle, m.trunk->trunkNumChannels * batchXYElts, useFP16);

    if(m.modelVersion >= 17)
      testAssert(m.policyHead->p2Channels == 2 || m.policyHead->p2Channels == 4);
    else if(m.modelVersion >= 16)
      testAssert(m.policyHead->p2Channels == 4);
    else if(m.modelVersion >= 12)
      testAssert(m.policyHead->p2Channels == 2);
    else
      testAssert(m.policyHead->p2Channels == 1);

    policyPassElts = m.policyHead->p2Channels * batchElts;
    policyPass = createReadWriteBuffer(handle, policyPassElts, false);
    policyElts = m.policyHead->p2Channels * batchXYElts;
    policy = createReadWriteBuffer(handle, policyElts, useFP16);

    valueElts = m.valueHead->valueChannels * batchElts;
    value = createReadWriteBuffer(handle, valueElts, false);

    scoreValueElts = m.valueHead->scoreValueChannels * batchElts;
    scoreValue = createReadWriteBuffer(handle, scoreValueElts, false);

    ownershipElts = m.valueHead->ownershipChannels * batchXYElts;
    ownership = createReadWriteBuffer(handle, ownershipElts, useFP16);

    m.checkConvWorkspaceFits(handle);
    ConvWorkspaceEltsNeeded convWorkspaceElts = m.requiredConvWorkspaceElts(handle);
    convWorkspace = createReadWriteBuffer(handle, convWorkspaceElts.size1, useFP16);
    convWorkspace2 = createReadWriteBuffer(handle, convWorkspaceElts.size2, useFP16);
  }

  ~Buffers() {
    clReleaseMemObject(input);
    clReleaseMemObject(inputGlobal);
    if(inputMeta != NULL)
      clReleaseMemObject(inputMeta);

    clReleaseMemObject(mask);
    clReleaseMemObject(maskSum);

    clReleaseMemObject(trunk);

    clReleaseMemObject(policyPass);
    clReleaseMemObject(policy);

    clReleaseMemObject(value);
    clReleaseMemObject(scoreValue);
    clReleaseMemObject(ownership);

    clReleaseMemObject(convWorkspace);
    clReleaseMemObject(convWorkspace2);

  }

};



//--------------------------------------------------------------

struct ComputeHandle {
  std::unique_ptr<ComputeHandleInternal> handle;
  std::unique_ptr<Model> model;
  std::unique_ptr<ScratchBuffers> scratch;
  std::unique_ptr<Buffers> buffers;
  const int nnXLen;
  const int nnYLen;
  const int policySize;
  const bool inputsUseNHWC;

  ComputeHandle(
    ComputeContext* context, const LoadedModel* loadedModel, int maxBatchSize, int gpuIdx, bool inputsUseNHWC_
  ):
    nnXLen(context->nnXLen),
    nnYLen(context->nnYLen),
    policySize(NNPos::getPolicySize(nnXLen, nnYLen)),
    inputsUseNHWC(inputsUseNHWC_)
  {
    handle = std::make_unique<ComputeHandleInternal>(context, gpuIdx, inputsUseNHWC);
    model = std::make_unique<Model>(handle.get(), &(loadedModel->modelDesc), maxBatchSize, nnXLen, nnYLen);
    scratch = std::make_unique<ScratchBuffers>(handle.get(), maxBatchSize);
    buffers = std::make_unique<Buffers>(handle.get(), *model);
  }

  ~ComputeHandle() {
  }

  ComputeHandle() = delete;
  ComputeHandle(const ComputeHandle&) = delete;
  ComputeHandle& operator=(const ComputeHandle&) = delete;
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
  auto deviceStr = [&]() {
    if(gpuIdxForThisThread < 0)
      return string("");
    return " Device " + Global::intToString(gpuIdxForThisThread);
  };

  if(logger != NULL) {
    logger->write("OpenCL backend thread " + Global::intToString(serverThreadIdx) + ":" + deviceStr() + " Model version " + Global::intToString(loadedModel->modelDesc.modelVersion));
    logger->write("OpenCL backend thread " + Global::intToString(serverThreadIdx) + ":" + deviceStr() + " Model name: " + loadedModel->modelDesc.name + " (" + loadedModel->modelDesc.getShortInfoString() + ")");
  }

  //Current implementation always tolerates excess nn len
  (void)requireExactNNLen;
  ComputeHandle* handle = new ComputeHandle(context,loadedModel,maxBatchSize,gpuIdxForThisThread,inputsUseNHWC);

  if(logger != NULL) {
    logger->write(
      "OpenCL backend thread " + Global::intToString(serverThreadIdx) + ":" + deviceStr() +
      " FP16Storage " + Global::boolToString(handle->handle->usingFP16Storage) +
      " FP16Compute " + Global::boolToString(handle->handle->usingFP16Compute) +
      " FP16TensorCores " + Global::boolToString(handle->handle->usingFP16TensorCores) +
      " FP16TensorCoresFor1x1 " + Global::boolToString(handle->handle->usingFP16TensorCoresFor1x1)
    );
  }
  return handle;
}

void NeuralNet::freeComputeHandle(ComputeHandle* handle) {
  delete handle;
}

bool NeuralNet::isUsingFP16(const ComputeHandle* handle) {
  return (
    handle->handle->usingFP16Storage ||
    handle->handle->usingFP16Compute ||
    handle->handle->usingFP16TensorCores ||
    handle->handle->usingFP16TensorCoresFor1x1
  );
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

void NeuralNet::printDevices() {
  vector<DeviceInfo> devices = DeviceInfo::getAllDeviceInfosOnSystem(NULL);
  for(int i = 0; i<devices.size(); i++) {
    const DeviceInfo& device = devices[i];
    string msg =
      "Found OpenCL Device " + Global::intToString(device.gpuIdx) + ": " + device.name + " (" + device.vendor + ")" +
      " (score " + Global::intToString(device.defaultDesirability) + ")";
    cout << msg << endl;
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

//--------------------------------------------------------------

struct InputBuffers {
  int maxBatchSize;

  size_t singleInputElts;
  size_t singleInputGlobalElts;
  size_t singleInputMetaElts;
  size_t singlePolicyPassResultElts;
  size_t singlePolicyResultElts;
  size_t singleValueResultElts;
  size_t singleScoreValueResultElts;
  size_t singleOwnershipResultElts;

  size_t userInputBufferElts;
  size_t userInputGlobalBufferElts;
  size_t userInputMetaBufferElts;
  size_t policyPassResultBufferElts;
  size_t policyResultBufferElts;
  size_t valueResultBufferElts;
  size_t scoreValueResultBufferElts;
  size_t ownershipResultBufferElts;

  float* userInputBuffer; //Host pointer
  half_t* userInputBufferHalf; //Host pointer
  float* userInputGlobalBuffer; //Host pointer
  float* userInputMetaBuffer; //Host pointer

  float* policyPassResults; //Host pointer
  float* policyResults; //Host pointer
  half_t* policyResultsHalf; //Host pointer
  float* valueResults; //Host pointer
  float* scoreValueResults; //Host pointer
  float* ownershipResults; //Host pointer
  half_t* ownershipResultsHalf; //Host pointer

  InputBuffers(const LoadedModel* loadedModel, int maxBatchSz, int nnXLen, int nnYLen) {
    const ModelDesc& m = loadedModel->modelDesc;

    maxBatchSize = maxBatchSz;
    singleInputElts = (size_t)m.numInputChannels * nnXLen * nnYLen;
    singleInputGlobalElts = (size_t)m.numInputGlobalChannels;
    singleInputMetaElts = (size_t)m.numInputMetaChannels;
    singlePolicyPassResultElts = (size_t)(m.numPolicyChannels);
    singlePolicyResultElts = (size_t)(m.numPolicyChannels * nnXLen * nnYLen);
    singleValueResultElts = (size_t)m.numValueChannels;
    singleScoreValueResultElts = (size_t)m.numScoreValueChannels;
    singleOwnershipResultElts = (size_t)m.numOwnershipChannels * nnXLen * nnYLen;

    testAssert(NNModelVersion::getNumSpatialFeatures(m.modelVersion) == m.numInputChannels);
    testAssert(NNModelVersion::getNumGlobalFeatures(m.modelVersion) == m.numInputGlobalChannels);
    if(m.numInputMetaChannels > 0) {
      testAssert(SGFMetadata::METADATA_INPUT_NUM_CHANNELS == m.numInputMetaChannels);
    }

    userInputBufferElts = (size_t)m.numInputChannels * maxBatchSize * nnXLen * nnYLen;
    userInputGlobalBufferElts = (size_t)m.numInputGlobalChannels * maxBatchSize;
    userInputMetaBufferElts = (size_t)m.numInputMetaChannels * maxBatchSize;
    policyPassResultBufferElts = (size_t)maxBatchSize * m.numPolicyChannels;
    policyResultBufferElts = (size_t)maxBatchSize * m.numPolicyChannels * nnXLen * nnYLen;
    valueResultBufferElts = (size_t)maxBatchSize * m.numValueChannels;
    scoreValueResultBufferElts = (size_t)maxBatchSize * m.numScoreValueChannels;
    ownershipResultBufferElts = (size_t)maxBatchSize * nnXLen * nnYLen * m.numOwnershipChannels;

    userInputBuffer = new float[(size_t)m.numInputChannels * maxBatchSize * nnXLen * nnYLen];
    // Allocate half buffer large enough for padded spatial dimensions (paddedNNXYLen may be larger than nnXLen*nnYLen)
    int maxPaddedNNXYLen = roundUpToMultipleInt(nnXLen * nnYLen, OpenCLParams::HGemmWmmaNCHWParams::MAX_MWARP);
    userInputBufferHalf = new half_t[(size_t)m.numInputChannels * maxBatchSize * maxPaddedNNXYLen];
    userInputGlobalBuffer = new float[(size_t)m.numInputGlobalChannels * maxBatchSize];
    if(m.numInputMetaChannels > 0)
      userInputMetaBuffer = new float[(size_t)m.numInputMetaChannels * maxBatchSize];
    else
      userInputMetaBuffer = NULL;

    policyPassResults = new float[(size_t)maxBatchSize * m.numPolicyChannels];
    policyResults = new float[(size_t)maxBatchSize * m.numPolicyChannels * nnXLen * nnYLen];
    policyResultsHalf = new half_t[(size_t)maxBatchSize * m.numPolicyChannels * maxPaddedNNXYLen];
    valueResults = new float[(size_t)maxBatchSize * m.numValueChannels];

    scoreValueResults = new float[(size_t)maxBatchSize * m.numScoreValueChannels];
    ownershipResults = new float[(size_t)maxBatchSize * nnXLen * nnYLen * m.numOwnershipChannels];
    ownershipResultsHalf = new half_t[(size_t)maxBatchSize * maxPaddedNNXYLen * m.numOwnershipChannels];
  }

  ~InputBuffers() {
    delete[] userInputBuffer;
    delete[] userInputBufferHalf;
    delete[] userInputGlobalBuffer;
    if(userInputMetaBuffer != NULL)
      delete[] userInputMetaBuffer;
    delete[] policyPassResults;
    delete[] policyResults;
    delete[] policyResultsHalf;
    delete[] valueResults;
    delete[] scoreValueResults;
    delete[] ownershipResults;
    delete[] ownershipResultsHalf;
  }

  InputBuffers() = delete;
  InputBuffers(const InputBuffers&) = delete;
  InputBuffers& operator=(const InputBuffers&) = delete;

};


InputBuffers* NeuralNet::createInputBuffers(const LoadedModel* loadedModel, int maxBatchSize, int nnXLen, int nnYLen) {
  return new InputBuffers(loadedModel,maxBatchSize,nnXLen,nnYLen);
}
void NeuralNet::freeInputBuffers(InputBuffers* inputBuffers) {
  delete inputBuffers;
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
  vector<NNOutput*>& outputs
) {
  assert(numBatchEltsFilled <= inputBuffers->maxBatchSize);
  assert(numBatchEltsFilled > 0);
  const int batchSize = numBatchEltsFilled;
  const int nnXLen = gpuHandle->nnXLen;
  const int nnYLen = gpuHandle->nnYLen;
  const int paddedNNXYLen = gpuHandle->handle->paddedNNXYLen;
  const int nnXYLen = nnXLen * nnYLen;
  const int modelVersion = gpuHandle->model->modelVersion;

  const int numSpatialFeatures = NNModelVersion::getNumSpatialFeatures(modelVersion);
  const int numGlobalFeatures = NNModelVersion::getNumGlobalFeatures(modelVersion);
  const int numMetaFeatures = inputBuffers->singleInputMetaElts;
  assert(numSpatialFeatures == gpuHandle->model->numInputChannels);
  assert(numSpatialFeatures * nnXYLen == inputBuffers->singleInputElts);
  assert(numGlobalFeatures == inputBuffers->singleInputGlobalElts);
  const int numPolicyChannels = gpuHandle->model->numPolicyChannels;

  for(int nIdx = 0; nIdx<batchSize; nIdx++) {
    float* rowSpatialInput = inputBuffers->userInputBuffer + (inputBuffers->singleInputElts * nIdx);
    float* rowGlobalInput = inputBuffers->userInputGlobalBuffer + (inputBuffers->singleInputGlobalElts * nIdx);
    float* rowMetaInput = inputBuffers->userInputMetaBuffer + (inputBuffers->singleInputMetaElts * nIdx);

    const float* rowGlobal = inputBufs[nIdx]->rowGlobalBuf.data();
    const float* rowSpatial = inputBufs[nIdx]->rowSpatialBuf.data();
    const float* rowMeta = inputBufs[nIdx]->rowMetaBuf.data();
    const bool hasRowMeta = inputBufs[nIdx]->hasRowMeta;
    std::copy(rowGlobal,rowGlobal+numGlobalFeatures,rowGlobalInput);
    if(numMetaFeatures > 0) {
      testAssert(rowMeta != NULL);
      testAssert(hasRowMeta);
      std::copy(rowMeta,rowMeta+numMetaFeatures,rowMetaInput);
    }
    else {
      testAssert(!hasRowMeta);
    }
    SymmetryHelpers::copyInputsWithSymmetry(rowSpatial, rowSpatialInput, 1, nnYLen, nnXLen, numSpatialFeatures, gpuHandle->inputsUseNHWC, inputBufs[nIdx]->symmetry);
  }

  Buffers* buffers = gpuHandle->buffers.get();

  assert(inputBuffers->userInputGlobalBufferElts == buffers->inputGlobalElts);
  assert(inputBuffers->userInputMetaBufferElts == buffers->inputMetaElts);
  assert(inputBuffers->valueResultBufferElts == buffers->valueElts);
  assert(inputBuffers->singlePolicyPassResultElts == numPolicyChannels);
  assert(inputBuffers->singlePolicyResultElts == numPolicyChannels * nnXYLen);
  assert(inputBuffers->singlePolicyResultElts + inputBuffers->singlePolicyPassResultElts == gpuHandle->policySize * numPolicyChannels);
  assert(inputBuffers->scoreValueResultBufferElts == buffers->scoreValueElts);
  assert(inputBuffers->singleOwnershipResultElts == nnXYLen);

  ComputeHandleInternal* handle = gpuHandle->handle.get();
  bool useFP16Storage = gpuHandle->handle->usingFP16Storage;

  cl_int err;

  // Upload input to GPU, padding from nnXYLen to paddedNNXYLen per channel
  if(useFP16Storage) {
    size_t paddedInputElts = (size_t)numSpatialFeatures * paddedNNXYLen * batchSize;
    size_t totalChannels = (size_t)numSpatialFeatures * batchSize;
    // Convert float to half with padding
    if(paddedNNXYLen == nnXYLen) {
      for(size_t i = 0; i < totalChannels * nnXYLen; i++)
        inputBuffers->userInputBufferHalf[i] = half_float::half_cast<half_t>(inputBuffers->userInputBuffer[i]);
    }
    else {
      for(size_t c = 0; c < totalChannels; c++) {
        for(int xy = 0; xy < nnXYLen; xy++)
          inputBuffers->userInputBufferHalf[c * paddedNNXYLen + xy] = half_float::half_cast<half_t>(inputBuffers->userInputBuffer[c * nnXYLen + xy]);
        for(int xy = nnXYLen; xy < paddedNNXYLen; xy++)
          inputBuffers->userInputBufferHalf[c * paddedNNXYLen + xy] = half_float::half_cast<half_t>(0.0f);
      }
    }

    err = clEnqueueWriteBuffer(
      handle->commandQueue,
      buffers->input,
      CL_FALSE,
      0,
      paddedInputElts * sizeof(half_t),
      inputBuffers->userInputBufferHalf,
      0,
      NULL,
      NULL
    );
    CHECK_ERR(err);
  }
  else {
    if(paddedNNXYLen == nnXYLen) {
      err = clEnqueueWriteBuffer(
        handle->commandQueue,
        buffers->input,
        CL_FALSE,
        0,
        inputBuffers->singleInputElts * sizeof(float) * batchSize,
        inputBuffers->userInputBuffer,
        0,
        NULL,
        NULL
      );
      CHECK_ERR(err);
    }
    else {
      // Padding only happens when usingFP16TensorCoresFor1x1, which implies useFP16Storage,
      // so we should never reach here with paddedNNXYLen != nnXYLen.
      ASSERT_UNREACHABLE;
    }
  }

  err = clEnqueueWriteBuffer(
    handle->commandQueue,
    buffers->inputGlobal,
    CL_FALSE,
    0,
    inputBuffers->singleInputGlobalElts * sizeof(float) * batchSize,
    inputBuffers->userInputGlobalBuffer,
    0,
    NULL,
    NULL
  );
  CHECK_ERR(err);

  if(numMetaFeatures > 0) {
    err = clEnqueueWriteBuffer(
      handle->commandQueue,
      buffers->inputMeta,
      CL_FALSE,
      0,
      inputBuffers->singleInputMetaElts * sizeof(float) * batchSize,
      inputBuffers->userInputMetaBuffer,
      0,
      NULL,
      NULL
    );
    CHECK_ERR(err);
  }

  gpuHandle->model->apply(
    handle,
    gpuHandle->scratch.get(),
    batchSize,

    buffers->input,
    buffers->inputGlobal,
    buffers->inputMeta,

    buffers->mask,
    buffers->maskSum,

    buffers->trunk,

    buffers->policyPass,
    buffers->policy,

    buffers->value,
    buffers->scoreValue,
    buffers->ownership,

    buffers->convWorkspace,
    buffers->convWorkspace2
  );

  cl_bool blocking = CL_TRUE;
  err = clEnqueueReadBuffer(
    handle->commandQueue, buffers->policyPass, blocking, 0,
    inputBuffers->singlePolicyPassResultElts*sizeof(float)*batchSize, inputBuffers->policyPassResults, 0, NULL, NULL
  );
  CHECK_ERR(err);

  // Read back policy (spatial) - GPU buffer is padded, need to unpad
  size_t paddedPolicyElts = (size_t)numPolicyChannels * paddedNNXYLen * batchSize;
  if(useFP16Storage) {
    err = clEnqueueReadBuffer(
      handle->commandQueue, buffers->policy, blocking, 0,
      paddedPolicyElts * sizeof(half_t), inputBuffers->policyResultsHalf, 0, NULL, NULL
    );
    CHECK_ERR(err);
    // Convert half to float, unpadding from paddedNNXYLen to nnXYLen
    size_t totalChannels = (size_t)numPolicyChannels * batchSize;
    if(paddedNNXYLen == nnXYLen) {
      for(size_t i = 0; i < totalChannels * nnXYLen; i++)
        inputBuffers->policyResults[i] = inputBuffers->policyResultsHalf[i];
    }
    else {
      for(size_t c = 0; c < totalChannels; c++)
        for(int xy = 0; xy < nnXYLen; xy++)
          inputBuffers->policyResults[c * nnXYLen + xy] = inputBuffers->policyResultsHalf[c * paddedNNXYLen + xy];
    }
  }
  else {
    if(paddedNNXYLen == nnXYLen) {
      err = clEnqueueReadBuffer(
        handle->commandQueue, buffers->policy, blocking, 0,
        inputBuffers->singlePolicyResultElts*sizeof(float)*batchSize, inputBuffers->policyResults, 0, NULL, NULL
      );
      CHECK_ERR(err);
    }
    else {
      ASSERT_UNREACHABLE;
    }
  }

  err = clEnqueueReadBuffer(
    handle->commandQueue, buffers->value, blocking, 0,
    inputBuffers->singleValueResultElts*sizeof(float)*batchSize, inputBuffers->valueResults, 0, NULL, NULL
  );
  CHECK_ERR(err);
  err = clEnqueueReadBuffer(
    handle->commandQueue, buffers->scoreValue, blocking, 0,
    inputBuffers->singleScoreValueResultElts*sizeof(float)*batchSize, inputBuffers->scoreValueResults, 0, NULL, NULL
  );
  CHECK_ERR(err);

  // Read back ownership (spatial) - GPU buffer is padded, need to unpad
  size_t paddedOwnershipElts = (size_t)gpuHandle->model->numOwnershipChannels * paddedNNXYLen * batchSize;
  if(useFP16Storage) {
    err = clEnqueueReadBuffer(
      handle->commandQueue, buffers->ownership, blocking, 0,
      paddedOwnershipElts * sizeof(half_t), inputBuffers->ownershipResultsHalf, 0, NULL, NULL
    );
    CHECK_ERR(err);
    size_t totalChannels = (size_t)gpuHandle->model->numOwnershipChannels * batchSize;
    if(paddedNNXYLen == nnXYLen) {
      for(size_t i = 0; i < totalChannels * nnXYLen; i++)
        inputBuffers->ownershipResults[i] = inputBuffers->ownershipResultsHalf[i];
    }
    else {
      for(size_t c = 0; c < totalChannels; c++)
        for(int xy = 0; xy < nnXYLen; xy++)
          inputBuffers->ownershipResults[c * nnXYLen + xy] = inputBuffers->ownershipResultsHalf[c * paddedNNXYLen + xy];
    }
  }
  else {
    if(paddedNNXYLen == nnXYLen) {
      err = clEnqueueReadBuffer(
        handle->commandQueue, buffers->ownership, blocking, 0,
        inputBuffers->singleOwnershipResultElts*sizeof(float)*batchSize, inputBuffers->ownershipResults, 0, NULL, NULL
      );
      CHECK_ERR(err);
    }
    else {
      ASSERT_UNREACHABLE;
    }
  }

  #ifdef PROFILE_KERNELS
  {
    cl_int profileErr;
    profileErr = clWaitForEvents(handle->profileEvents.size(), handle->profileEvents.data());
    CHECK_ERR(profileErr);
    for(int i = 0; i<handle->profileCallbacks.size(); i++) {
      handle->profileCallbacks[i]();
    }
    for(int i = 0; i<handle->profileEvents.size(); i++) {
      clReleaseEvent(handle->profileEvents[i]);
    }
    handle->profileEvents.clear();
    handle->profileCallbacks.clear();

    static int profileResultPrintCounter = 0;
    profileResultPrintCounter += 1;
    if(profileResultPrintCounter % 100 == 0) {
      for(int i = 0; i<handle->profileResultPrinters.size(); i++) {
        handle->profileResultPrinters[i]();
      }
    }
  }
  #else
  assert(handle->profileEvents.size() == 0);
  assert(handle->profileCallbacks.size() == 0);
  assert(handle->profileResultPrinters.size() == 0);
  #endif

  assert(outputs.size() == batchSize);

  float policyProbsTmp[NNPos::MAX_NN_POLICY_SIZE];

  for(int row = 0; row < batchSize; row++) {
    NNOutput* output = outputs[row];
    assert(output->nnXLen == nnXLen);
    assert(output->nnYLen == nnYLen);
    float policyOptimism = (float)inputBufs[row]->policyOptimism;

    const float* policyPassSrcBuf = inputBuffers->policyPassResults + row * numPolicyChannels;
    const float* policySrcBuf = inputBuffers->policyResults + row * numPolicyChannels * nnXLen * nnYLen;
    float* policyProbs = output->policyProbs;

    // These are in logits, the client does the postprocessing to turn them into
    // policy probabilities and white game outcome probabilities
    // Also we don't fill in the nnHash here either
    // Handle modelVersion >= 12 policy optimism
    if(numPolicyChannels == 2 || (numPolicyChannels == 4 && modelVersion >= 16)) {
      // OpenCL is all NCHW
      for(int i = 0; i<nnXLen*nnYLen; i++) {
        float p = policySrcBuf[i];
        float pOpt = policySrcBuf[i+nnXLen*nnYLen];
        policyProbsTmp[i] = p + (pOpt-p) * policyOptimism;
      }
      SymmetryHelpers::copyOutputsWithSymmetry(policyProbsTmp, policyProbs, 1, nnYLen, nnXLen, inputBufs[row]->symmetry);
      policyProbs[nnXLen*nnYLen] = policyPassSrcBuf[0] + (policyPassSrcBuf[1] - policyPassSrcBuf[0]) * policyOptimism;
    }
    else {
      assert(numPolicyChannels == 1);
      SymmetryHelpers::copyOutputsWithSymmetry(policySrcBuf, policyProbs, 1, nnYLen, nnXLen, inputBufs[row]->symmetry);
      policyProbs[nnXLen*nnYLen] = policyPassSrcBuf[0];
    }

    int numValueChannels = gpuHandle->model->numValueChannels;
    assert(numValueChannels == 3);
    output->whiteWinProb = inputBuffers->valueResults[row * numValueChannels];
    output->whiteLossProb = inputBuffers->valueResults[row * numValueChannels + 1];
    output->whiteNoResultProb = inputBuffers->valueResults[row * numValueChannels + 2];

    //As above, these are NOT actually from white's perspective, but rather the player to move.
    //As usual the client does the postprocessing.
    if(output->whiteOwnerMap != NULL) {
      const float* ownershipSrcBuf = inputBuffers->ownershipResults + row * nnXLen * nnYLen;
      assert(gpuHandle->model->numOwnershipChannels == 1);
      SymmetryHelpers::copyOutputsWithSymmetry(ownershipSrcBuf, output->whiteOwnerMap, 1, nnYLen, nnXLen, inputBufs[row]->symmetry);
    }

    if(modelVersion >= 9) {
      int numScoreValueChannels = gpuHandle->model->numScoreValueChannels;
      assert(numScoreValueChannels == 6);
      output->whiteScoreMean = inputBuffers->scoreValueResults[row * numScoreValueChannels];
      output->whiteScoreMeanSq = inputBuffers->scoreValueResults[row * numScoreValueChannels + 1];
      output->whiteLead = inputBuffers->scoreValueResults[row * numScoreValueChannels + 2];
      output->varTimeLeft = inputBuffers->scoreValueResults[row * numScoreValueChannels + 3];
      output->shorttermWinlossError = inputBuffers->scoreValueResults[row * numScoreValueChannels + 4];
      output->shorttermScoreError = inputBuffers->scoreValueResults[row * numScoreValueChannels + 5];
    }
    else if(modelVersion >= 8) {
      int numScoreValueChannels = gpuHandle->model->numScoreValueChannels;
      assert(numScoreValueChannels == 4);
      output->whiteScoreMean = inputBuffers->scoreValueResults[row * numScoreValueChannels];
      output->whiteScoreMeanSq = inputBuffers->scoreValueResults[row * numScoreValueChannels + 1];
      output->whiteLead = inputBuffers->scoreValueResults[row * numScoreValueChannels + 2];
      output->varTimeLeft = inputBuffers->scoreValueResults[row * numScoreValueChannels + 3];
      output->shorttermWinlossError = 0;
      output->shorttermScoreError = 0;
    }
    else if(modelVersion >= 4) {
      int numScoreValueChannels = gpuHandle->model->numScoreValueChannels;
      assert(numScoreValueChannels == 2);
      output->whiteScoreMean = inputBuffers->scoreValueResults[row * numScoreValueChannels];
      output->whiteScoreMeanSq = inputBuffers->scoreValueResults[row * numScoreValueChannels + 1];
      output->whiteLead = output->whiteScoreMean;
      output->varTimeLeft = 0;
      output->shorttermWinlossError = 0;
      output->shorttermScoreError = 0;
    }
    else if(modelVersion >= 3) {
      int numScoreValueChannels = gpuHandle->model->numScoreValueChannels;
      assert(numScoreValueChannels == 1);
      output->whiteScoreMean = inputBuffers->scoreValueResults[row * numScoreValueChannels];
      //Version 3 neural nets don't have any second moment output, implicitly already folding it in, so we just use the mean squared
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
  Logger* logger = NULL;
  cl_int err;
  int gpuIdx = 0;

  if(useNHWC != false)
    return false;

  ComputeContext* context = createComputeContextForTesting({gpuIdx}, logger, nnXLen, nnYLen, useFP16);
  ComputeHandleInternal* handle = new ComputeHandleInternal(context, gpuIdx, useNHWC);

  ConvLayer* layer = new ConvLayer(handle, desc, nnXLen, nnYLen, useFP16);

  size_t numInputFloats = (size_t)batchSize * nnXLen * nnYLen * desc->inChannels;
  size_t numOutputFloats = (size_t)batchSize * nnXLen * nnYLen * desc->outChannels;
  if(numInputFloats != inputBuffer.size())
    throw StringError("testEvaluateConv: unexpected input buffer size");
  outputBuffer.resize(numOutputFloats);

  vector<float> inputTmp = inputBuffer;
  cl_mem input = createReadOnlyBuffer(handle,inputTmp,useFP16);
  ConvWorkspaceEltsNeeded convWorkspaceElts = layer->requiredConvWorkspaceElts(handle,batchSize);
  cl_mem convWorkspace = createReadWriteBuffer(handle, convWorkspaceElts.size1, useFP16);
  cl_mem convWorkspace2 = createReadWriteBuffer(handle, convWorkspaceElts.size2, useFP16);

  cl_mem output = clCreateBuffer(handle->clContext, CL_MEM_READ_WRITE, byteSizeofVectorContents(outputBuffer), NULL, &err);
  CHECK_ERR(err);
  layer->apply(handle, batchSize, input, output, convWorkspace, convWorkspace2);

  blockingReadBuffer(handle->commandQueue, output, numOutputFloats, outputBuffer, useFP16);

  clReleaseMemObject(output);
  clReleaseMemObject(convWorkspace);
  clReleaseMemObject(convWorkspace2);
  clReleaseMemObject(input);
  delete layer;
  delete handle;
  freeComputeContext(context);

  return true;
}

//Mask should be in 'NHW' format (no "C" channel).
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
  Logger* logger = NULL;
  cl_int err;
  int gpuIdx = 0;

  if(useNHWC != false)
    return false;

  ComputeContext* context = createComputeContextForTesting({gpuIdx}, logger, nnXLen, nnYLen, useFP16);
  ComputeHandleInternal* handle = new ComputeHandleInternal(context, gpuIdx, useNHWC);

  ActivationLayerDesc actDesc;
  actDesc.activation = ACTIVATION_IDENTITY;

  BatchNormLayer* layer = new BatchNormLayer(handle, desc, &actDesc, useFP16);

  size_t numInputFloats = (size_t)batchSize * nnXLen * nnYLen * desc->numChannels;
  size_t numOutputFloats = (size_t)batchSize * nnXLen * nnYLen * desc->numChannels;
  if(numInputFloats != inputBuffer.size())
    throw StringError("testEvaluateBatchNorm: unexpected input buffer size");
  outputBuffer.resize(numOutputFloats);

  vector<float> inputTmp = inputBuffer;
  vector<float> maskTmp = maskBuffer;
  cl_mem input = createReadOnlyBuffer(handle,inputTmp,useFP16);
  cl_mem mask = createReadOnlyBuffer(handle,maskTmp,useFP16);

  cl_mem output = clCreateBuffer(handle->clContext, CL_MEM_WRITE_ONLY, byteSizeofVectorContents(outputBuffer), NULL, &err);
  CHECK_ERR(err);
  layer->apply(handle, batchSize, input, output, mask);

  blockingReadBuffer(handle->commandQueue, output, numOutputFloats, outputBuffer, useFP16);

  clReleaseMemObject(input);
  clReleaseMemObject(mask);
  clReleaseMemObject(output);
  delete layer;
  delete handle;
  freeComputeContext(context);

  return true;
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
  Logger* logger = NULL;
  int gpuIdx = 0;

  if(useNHWC != false)
    return false;

  ComputeContext* context = createComputeContextForTesting({gpuIdx}, logger, nnXLen, nnYLen, useFP16);
  ComputeHandleInternal* handle = new ComputeHandleInternal(context, gpuIdx, useNHWC);

  ResidualBlock* layer = new ResidualBlock(handle, desc, nnXLen, nnYLen, useFP16);

  size_t numTrunkFloats = (size_t)batchSize * nnXLen * nnYLen * desc->preBN.numChannels;
  size_t numMaskFloats = (size_t)batchSize * nnXLen * nnYLen;
  if(numTrunkFloats != inputBuffer.size())
    throw StringError("testEvaluateResidualBlock: unexpected input buffer size");
  if(numMaskFloats != maskBuffer.size())
    throw StringError("testEvaluateResidualBlock: unexpected mask buffer size");
  outputBuffer.resize(numTrunkFloats);

  ScratchBuffers* scratch = new ScratchBuffers(handle, batchSize);

  vector<float> inputTmp = inputBuffer;
  vector<float> maskTmp = maskBuffer;
  cl_mem trunk = createReadWriteBuffer(handle,inputTmp,useFP16);
  cl_mem mask = createReadOnlyBuffer(handle,maskTmp,useFP16);
  cl_mem trunkScratch = createReadWriteBuffer(handle,numTrunkFloats,useFP16);

  ConvWorkspaceEltsNeeded convWorkspaceElts = layer->requiredConvWorkspaceElts(handle,batchSize);
  cl_mem convWorkspace = createReadWriteBuffer(handle, convWorkspaceElts.size1, useFP16);
  cl_mem convWorkspace2 = createReadWriteBuffer(handle, convWorkspaceElts.size2, useFP16);

  layer->apply(handle, scratch, batchSize, trunk, trunkScratch, mask, convWorkspace, convWorkspace2);

  blockingReadBuffer(handle->commandQueue, trunk, numTrunkFloats, outputBuffer, useFP16);

  clReleaseMemObject(trunk);
  clReleaseMemObject(mask);
  clReleaseMemObject(trunkScratch);
  clReleaseMemObject(convWorkspace);
  clReleaseMemObject(convWorkspace2);
  delete scratch;
  delete layer;
  delete handle;
  freeComputeContext(context);

  return true;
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
  Logger* logger = NULL;
  int gpuIdx = 0;

  if(useNHWC != false)
    return false;

  ComputeContext* context = createComputeContextForTesting({gpuIdx}, logger, nnXLen, nnYLen, useFP16);
  ComputeHandleInternal* handle = new ComputeHandleInternal(context, gpuIdx, useNHWC);

  GlobalPoolingResidualBlock* layer = new GlobalPoolingResidualBlock(handle, desc, nnXLen, nnYLen, useFP16);

  size_t numTrunkFloats = (size_t)batchSize * nnXLen * nnYLen * desc->preBN.numChannels;
  size_t numMaskFloats = (size_t)batchSize * nnXLen * nnYLen;
  size_t numMaskSumFloats = (size_t)batchSize;

  if(numTrunkFloats != inputBuffer.size())
    throw StringError("testEvaluateResidualBlock: unexpected input buffer size");
  if(numMaskFloats != maskBuffer.size())
    throw StringError("testEvaluateResidualBlock: unexpected mask buffer size");
  outputBuffer.resize(numTrunkFloats);

  ScratchBuffers* scratch = new ScratchBuffers(handle, batchSize);

  vector<float> inputTmp = inputBuffer;
  vector<float> maskTmp = maskBuffer;
  cl_mem trunk = createReadWriteBuffer(handle,inputTmp,useFP16);
  cl_mem mask = createReadOnlyBuffer(handle,maskTmp,useFP16);
  cl_mem maskSum = createReadWriteBuffer(handle,numMaskSumFloats,false);
  cl_mem trunkScratch = createReadWriteBuffer(handle,numTrunkFloats,useFP16);

  ConvWorkspaceEltsNeeded convWorkspaceElts = layer->requiredConvWorkspaceElts(handle,batchSize);
  cl_mem convWorkspace = createReadWriteBuffer(handle, convWorkspaceElts.size1, useFP16);
  cl_mem convWorkspace2 = createReadWriteBuffer(handle, convWorkspaceElts.size2, useFP16);

  computeMaskSums(handle,mask,maskSum,batchSize,handle->paddedNNXYLen);

  layer->apply(
    handle,
    scratch,
    batchSize,
    trunk,
    trunkScratch,
    mask,
    maskSum,
    convWorkspace,
    convWorkspace2
  );

  blockingReadBuffer(handle->commandQueue, trunk, numTrunkFloats, outputBuffer, useFP16);

  clReleaseMemObject(trunk);
  clReleaseMemObject(mask);
  clReleaseMemObject(maskSum);
  clReleaseMemObject(trunkScratch);
  clReleaseMemObject(convWorkspace);
  clReleaseMemObject(convWorkspace2);
  delete scratch;
  delete layer;
  delete handle;
  freeComputeContext(context);

  return true;
}


#endif  // USE_OPENCL_BACKEND
