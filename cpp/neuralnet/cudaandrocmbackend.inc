// KataGo GPU neural net backend implementation shared between the CUDA backend
// (cudabackend.cpp, compiled as host C++ against cuDNN/cuBLAS) and the ROCm backend
// (rocmbackend.cpp, compiled by hip clang against MIOpen/hipBLAS). This file is never compiled
// directly. It is #included by exactly one of those two wrapper files per build. The GPU kernels
// the code below launches and the CudaUtils helper functions are shared the same way, in
// cudaandrocmhelpers.inc and cudaandrocmutils.inc.
//
// The wrapper must, before including this file:
//   - Include the backend's vendor headers and error-check header (cudaerrorcheck.h or
//     rocmerrorcheck.h, which define the same macro names CUDA_ERR, CUBLAS_ERR and CUDNN_ERR),
//     plus the backend's kernel-launcher header (cudahelpers.h / rocmhelpers.h) and utils header
//     (cudautils.h / rocmutils.h).
//   - Define exactly one of KATAGO_GPU_CUDA or KATAGO_GPU_HIP (to 1). These gate the regions
//     where the two backends genuinely differ.
//   - Define KATAGO_GPU_BACKEND_NAME to a short string literal ("CUDA" / "ROCm") used in error
//     messages and debug labels that are otherwise identical across the backends.
//   - Provide `using cublas_half_t = ...;`, the element type cublasHgemm/hipblasHgemm expects
//     buffers to be cast to (half / hipblasHalf).
//   - (ROCm only) Include rocmcudanames.h, which maps the CUDA spellings used in shared code
//     (cudaMalloc, cublasSgemm, cudnnTensorDescriptor_t, ...) to their HIP/hipBLAS/MIOpen
//     equivalents. Shared code is written with CUDA spellings, while code inside KATAGO_GPU_HIP
//     regions uses native HIP/MIOpen spellings.
//   - Optionally define KATAGO_CUDA_HAS_SDPA (CUDA) or KATAGO_ROCM_HAS_CK_FMHA /
//     KATAGO_ROCM_CK_FMHA_ARCH_OK (ROCm) to 1 to enable that backend's fused attention path.
//     All safely evaluate as 0 where left undefined.
//
// Editing rules: code outside the KATAGO_GPU_* gates must be valid for both backends. In
// particular it may only use CUDA API spellings that rocmcudanames.h maps (extend that shim
// when adding a new API use - a HIP build error is the reminder), and may only touch fields of
// cudaDeviceProp/hipDeviceProp_t that exist in both (major, minor, name, totalGlobalMem).
// Struct names (CudaHandles, CudnnManager, ...) and the customCuda* kernel names keep their
// historical CUDA-flavored spellings on both platforms, which is unambiguous because only one
// backend is ever compiled into a build.
//
// A call whose error return is deliberately ignored, such as a cleanup-path free, must be written
// as (void)cudaFoo(...). The HIP entry points these map to are declared [[nodiscard]] while their
// CUDA counterparts are not, so a bare call warns on the ROCm build only. Use the cast only where
// ignoring the error is genuinely intended, and CUDA_ERR everywhere else.

#ifdef KATAGO_BACKEND_INC_INCLUDED
#error "cudaandrocmbackend.inc may only be included once"
#endif
#define KATAGO_BACKEND_INC_INCLUDED 1
#if !defined(KATAGO_GPU_CUDA) && !defined(KATAGO_GPU_HIP)
#error "Define KATAGO_GPU_CUDA or KATAGO_GPU_HIP before including cudaandrocmbackend.inc"
#endif
#if defined(KATAGO_GPU_CUDA) && defined(KATAGO_GPU_HIP)
#error "Define only one of KATAGO_GPU_CUDA and KATAGO_GPU_HIP (the gates below are if/else)"
#endif

#include <array>
#include <atomic>
#include <map>
#include <mutex>
#include <shared_mutex>
#include <thread>
#include <tuple>

#include "../neuralnet/modelversion.h"
#include "../neuralnet/nninterface.h"
#include "../neuralnet/nninputs.h"
#include "../neuralnet/sgfmetadata.h"
#include "../neuralnet/nneval.h"
#include "../neuralnet/desc.h"
#ifdef KATAGO_FASTCUDA
#include "../neuralnet/fastcuda_calibrate.h"
#include "../neuralnet/fastcuda_dispatch.h"
#include "../tests/tests.h"
#endif

#include "../core/simpleallocator.h"
#include "../core/timer.h"
#include "../core/test.h"
#ifdef KATAGO_GPU_CUDA
#include "../core/hash.h"
#endif

#include "../external/half-2.2.0/include/half.hpp"

//------------------------
#include "../core/using.h"
//------------------------

using half_t = half_float::half;

//Define this to print out some of the intermediate values of the neural net
//#define DEBUG_INTERMEDIATE_VALUES

void NeuralNet::globalInitialize() {
  //Empty in this backend
}

void NeuralNet::globalCleanup() {
  (void)cudaDeviceReset();
}

// Serializes GPU library calls that pick or build algorithms and kernels: cudnn convolution
// algorithm queries, and MIOpen convolution solution queries and compiles. These libraries keep
// process-global caches that are not always safe to update from several handles at once. cudnn
// 9.8's convolution algorithm query inserts into an unsynchronized global std::map, and NN server
// threads building their models at the same time intermittently corrupted the heap (double free
// at exit), segfaulted, or hung. These calls run only while building compute handles.
// cudnn SDPA plan builds are deliberately not serialized here: they take several seconds per
// handle, and serializing them multiplied startup time with several server threads. They rely
// instead on NNEvaluator making one server thread build and warm up its handle first.
static std::mutex gpuLibraryPlanningMutex;

#ifdef KATAGO_GPU_CUDA
//---------------------------------------------------------------------------------
// cudnn SDPA support. Graphs + execution plans cached lazily per SDPAGraphKey (batch size, head
// geometry, seqLen, hasMask, dtype - see SDPAGraphKey below).
// Used only when useFP16=true and cudnn supports SDPA at runtime. Otherwise falls back to
// customCudaFlashAttention (see cudaandrocmhelpers.inc).
//
// Tensor layout: BSHD physical, with strides chosen so that the (B,H,S,D)-dim graph view matches
// the existing CUDA backend's Q/K/V/output buffers from MatMulLayer:
//   element at (n, xy, h, d) lives at offset (h*headDim + d) + (n*seqLen + xy) * (numHeads*headDim).
//
// Masking: when a mask is present, we build a fully-materialized additive attention bias of shape
// [B, 1, S, S] from the [B, S] mask: bias[b,q,k] = (mask[b,k] != 0 ? 0 : -3e4). cudnn does not have
// plans for the [B,1,1,S] broadcast pattern that would let us avoid this materialization, but the
// full bias is correct for arbitrary (non-prefix) masks, which we need to support sub-board games.
// The mask is the same across all attention blocks, so the bias is built once per forward
// (ScratchBuffers::attnBiasBuf, flagged by attnBiasBuiltThisForward) and shared by every
// attention block that runs SDPA.
//
// The bias tensor dtype MUST match the io dtype (fp16). An fp32 bias with fp16 Q/K/V passes
// validate/check_support/build_plans on cudnn 9.x but silently misexecutes (nonfinite outputs -
// the fused kernel evidently reinterprets the buffer). Since cudnn adds the (converted) bias to the
// fp32 scores and computes the softmax in fp32, the fp16-range-limited -3e4 constant still masks
// exactly (exp underflow) for any model whose genuine logit spread is below ~3e4.
// See the customCudaMaskToAttnBiasFull kernel comment in cudaandrocmhelpers.inc for details.
//
// When mask is NULL (full-board, requireExactNNLen case), we build a no-bias graph instead, which
// avoids both the extra memory and the bias build kernel.

#if KATAGO_CUDA_HAS_SDPA
struct SDPAPlanForBatchSize {
  std::shared_ptr<cudnn_frontend::graph::Graph> graph;
  int64_t workspaceBytes;
  bool hasMask;  // true if the graph expects a bias variant-pack entry

  // UIDs for the variant pack, fixed at graph build time.
  static constexpr int64_t Q_UID = 1;
  static constexpr int64_t K_UID = 2;
  static constexpr int64_t V_UID = 3;
  static constexpr int64_t O_UID = 4;
  static constexpr int64_t BIAS_UID = 5;
};

// Full discriminating key for an SDPA execution plan. Every field that changes the cudnn graph shape
// must be here: if any attention layer in a future model differs in head count/dim/seqLen, it gets its
// own plan rather than incorrectly reusing another layer's. (batchSize and hasMask vary at runtime.)
struct SDPAGraphKey {
  int numHeads;
  int numKVHeads;
  int qHeadDim;
  int vHeadDim;
  int seqLen;
  int batchSize;
  bool hasMask;
  bool usingFP16;

  bool operator==(const SDPAGraphKey& o) const {
    return
      numHeads == o.numHeads &&
      numKVHeads == o.numKVHeads &&
      qHeadDim == o.qHeadDim &&
      vHeadDim == o.vHeadDim &&
      seqLen == o.seqLen &&
      batchSize == o.batchSize &&
      hasMask == o.hasMask &&
      usingFP16 == o.usingFP16;
  }
};
struct SDPAGraphKeyHash {
  uint64_t operator()(const SDPAGraphKey& k) const noexcept {
    uint64_t acc = (uint64_t)123456789;
    auto mix = [&acc](uint64_t x) {
      acc += x;
      acc += acc << 13;
      acc ^= acc >> 6;
    };
    mix((uint64_t)k.numHeads);
    mix((uint64_t)k.numKVHeads);
    mix((uint64_t)k.qHeadDim);
    mix((uint64_t)k.vHeadDim);
    mix((uint64_t)k.seqLen);
    mix((uint64_t)k.batchSize);
    mix(k.hasMask ? 1 : 0);
    mix(k.usingFP16 ? 1 : 0);
    acc = Hash::basicLCong(acc);
    return (size_t)(acc ^ (acc >> 32));
  }
};

struct SDPAGraphCache {
  std::unordered_map<SDPAGraphKey, std::shared_ptr<SDPAPlanForBatchSize>, SDPAGraphKeyHash> plansByKey;
  bool sdpaSupported;
  string disableReason;

  SDPAGraphCache() :
    plansByKey(),
    sdpaSupported(true),
    disableReason()
  {}

  // Build (or fetch from cache) an execution plan for the given attention shape + batchSize + hasMask.
  // Returns nullptr if SDPA is not supported for this configuration; caller should use fallback.
  // On a build or check_support failure, SDPA is disabled going forward and nullptr is returned
  // (the caller falls back to the custom kernel): such a failure means cudnn cannot handle this
  // shape/config (e.g. cuDNN 8.9.x rejects head dims that 9.x accepts), which is a capability
  // rejection rather than a correctness failure, and it normally surfaces during warmup, which
  // pre-builds plans for every batch size. The disable is deliberately cache-wide rather than
  // per-key: within one model's handle the keys differ in batch size and mask presence (real
  // models use one head config throughout), known rejection causes depend on neither, and
  // disabling wholesale avoids re-attempting doomed plan builds at each new batch size.
  // logger (if non-NULL) reports a disable.
  std::shared_ptr<SDPAPlanForBatchSize> getOrBuildPlan(cudnnHandle_t cudnn, const SDPAGraphKey& key, Logger* logger) {
    if(!sdpaSupported)
      return nullptr;

    // Cuda graphs for SDPA path only well-tested for FP16/BF16; FP32 uses fallback
    if(!key.usingFP16)
      return nullptr;

    auto it = plansByKey.find(key);
    if(it != plansByKey.end())
      return it->second;

    namespace fe = cudnn_frontend;

    // Disable SDPA and report the reason, falling back to the custom kernel (see the doc above).
    auto disable = [&](const string& reason) -> std::shared_ptr<SDPAPlanForBatchSize> {
      sdpaSupported = false;
      disableReason = reason;
      if(logger != NULL)
        logger->write("Cuda backend: disabling cudnn SDPA and falling back to custom attention kernel: " + reason);
      return nullptr;
    };
    auto plan = std::make_shared<SDPAPlanForBatchSize>();
    plan->hasMask = key.hasMask;
    auto graph = std::make_shared<fe::graph::Graph>();

    bool useFP16 = key.usingFP16;

    fe::DataType_t ioType = useFP16 ? fe::DataType_t::HALF : fe::DataType_t::FLOAT;
    graph->set_io_data_type(ioType)
      .set_intermediate_data_type(fe::DataType_t::FLOAT)
      .set_compute_data_type(fe::DataType_t::FLOAT);

    int64_t B = key.batchSize;
    int64_t Hq = key.numHeads;
    int64_t Hkv = key.numKVHeads;
    int64_t S = key.seqLen;
    int64_t Dq = key.qHeadDim;
    int64_t Dv = key.vHeadDim;

    // BSHD physical layout, with logical dim ordering (B, H, S, D):
    // stride for B = S * H_inner * D
    // stride for H = D
    // stride for S = H_inner * D
    // stride for D = 1
    // where H_inner is the number of heads packed for this tensor (numHeads or numKVHeads).
    int64_t qHinner = key.numHeads;
    int64_t kHinner = key.numKVHeads;
    int64_t vHinner = key.numKVHeads;

    auto Q = graph->tensor(
      fe::graph::Tensor_attributes()
      .set_name("Q")
      .set_uid(SDPAPlanForBatchSize::Q_UID)
      .set_dim({B, Hq, S, Dq})
      .set_stride({S * qHinner * Dq, Dq, qHinner * Dq, 1})
    );
    auto K = graph->tensor(
      fe::graph::Tensor_attributes()
      .set_name("K")
      .set_uid(SDPAPlanForBatchSize::K_UID)
      .set_dim({B, Hkv, S, Dq})
      .set_stride({S * kHinner * Dq, Dq, kHinner * Dq, 1})
    );
    auto V = graph->tensor(
      fe::graph::Tensor_attributes()
      .set_name("V")
      .set_uid(SDPAPlanForBatchSize::V_UID)
      .set_dim({B, Hkv, S, Dv})
      .set_stride({S * vHinner * Dv, Dv, vHinner * Dv, 1})
    );

    float scale = 1.0f / std::sqrt((float)key.qHeadDim);
    auto sdpa_options = (
      fe::graph::SDPA_attributes()
      .set_name("sdpa_fwd")
      .set_generate_stats(false)
      .set_attn_scale(scale)
    );

    if(key.hasMask) {
      // Full [B, 1, S, S] additive bias, broadcast over heads only. Per cudnn 9.8 empirical
      // testing the broadcast-over-q variant ([B,1,1,S]) has no supported plans for our shape.
      auto bias = graph->tensor(
        fe::graph::Tensor_attributes()
        .set_name("bias")
        .set_uid(SDPAPlanForBatchSize::BIAS_UID)
        .set_dim({B, 1, S, S})
        .set_stride({S * S, S * S, S, 1})
      );
      sdpa_options.set_bias(bias);
    }

    auto [O, Stats] = graph->sdpa(Q, K, V, sdpa_options);
    (void)Stats;

    // Output O also uses BSHD physical layout (matches what outProj expects).
    int64_t oHinner = key.numHeads;
    O->set_output(true)
      .set_dim({B, Hq, S, Dv})
      .set_stride({S * oHinner * Dv, Dv, oHinner * Dv, 1})
      .set_uid(SDPAPlanForBatchSize::O_UID);

    auto status = graph->validate();
    if(status.is_bad())
      return disable(string("cudnn SDPA graph validate failed: ") + status.get_message());
    status = graph->build_operation_graph(cudnn);
    if(status.is_bad())
      return disable(string("cudnn SDPA build_operation_graph failed: ") + status.get_message());
    status = graph->create_execution_plans({fe::HeurMode_t::A});
    if(status.is_bad())
      return disable(string("cudnn SDPA create_execution_plans failed: ") + status.get_message());
    status = graph->check_support(cudnn);
    if(status.is_bad())
      return disable(string("cudnn SDPA check_support failed: ") + status.get_message());
    status = graph->build_plans(cudnn);
    if(status.is_bad())
      return disable(string("cudnn SDPA build_plans failed: ") + status.get_message());

    int64_t ws = 0;
    status = graph->get_workspace_size(ws);
    if(status.is_bad())
      return disable(string("cudnn SDPA get_workspace_size failed: ") + status.get_message());

    plan->graph = graph;
    plan->workspaceBytes = ws;
    plansByKey[key] = plan;
    return plan;
  }
};
#else
struct SDPAGraphCache {
  SDPAGraphCache() {}
};
#endif
#else  // KATAGO_GPU_HIP
// Whether the CK (Composable Kernel) FMHA fused attention kernels can run on this device at all.
// This must stay in sync with two things: the arch families CK's generated dispatcher
// (fmha_fwd_api.cpp) matches by device-name prefix, and the archs CMakeLists.txt actually
// compiles the CK kernels for (CMAKE_HIP_ARCHITECTURES minus the pre-MFMA gfx9 and RDNA1 archs
// its CK section excludes). The dispatcher matches "gfx9"
// as a bare prefix, so without this check a gfx906 or gfx900 device would dispatch to kernels
// whose code objects were never compiled for it and fail (throw) at launch instead of falling
// back to the plain attention kernel. Archs the dispatcher has no branch for at all (e.g. RDNA2
// gfx103x) safely return -1 from fmha_fwd, but we exclude them here too so we don't pay for a
// doomed attempt (and its attention-bias materialization) before the runtime-disable kicks in.
static bool isCkFmhaSupportedArch(const hipDeviceProp_t& prop) {
  std::string arch(prop.gcnArchName);
  size_t colonPos = arch.find(':');  // e.g. "gfx942:sramecc+:xnack-"
  if(colonPos != std::string::npos)
    arch = arch.substr(0, colonPos);
  return
    arch == "gfx908" || arch == "gfx90a" ||
    arch.compare(0, 5, "gfx94") == 0 || arch.compare(0, 5, "gfx95") == 0 ||
    arch.compare(0, 5, "gfx11") == 0 || arch.compare(0, 5, "gfx12") == 0;
}

// Archs where MIOpen's NHWC FP16 convolutions (MFMA implicit GEMM) are known faster than NCHW,
// so NHWC mode "Auto" should enable NHWC when using FP16 - the analog of the CUDA backend
// enabling NHWC on tensor-core (Volta+) GPUs. Currently the CDNA/MFMA family only, where NHWC
// measured substantially faster on convnets. RDNA (WMMA) is unmeasured rather than known
// slower. Extend this list if NHWC measures faster there too, testable via rocmUseNHWC=true.
static bool isNhwcFp16PreferredArch(const hipDeviceProp_t& prop) {
  std::string arch(prop.gcnArchName);
  size_t colonPos = arch.find(':');
  if(colonPos != std::string::npos)
    arch = arch.substr(0, colonPos);
  return
    arch == "gfx908" || arch == "gfx90a" ||
    arch.compare(0, 5, "gfx94") == 0 || arch.compare(0, 5, "gfx95") == 0;
}
#endif


//---------------------------------------------------------------------------------
//RAII owners so that when a constructor throws partway through (model load can fail at many
//points - bad weights, failed algo queries, out of memory), whatever was already created is
//destroyed instead of leaked.

//Owner for the compute stream held by CudaHandles. Non-blocking so that streams of different
//NN server threads on the same GPU run concurrently and do not synchronize with the legacy
//default stream.
struct OwnedComputeStream {
  cudaStream_t stream;
  OwnedComputeStream() { CUDA_ERR("CudaHandles",cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking)); }
  ~OwnedComputeStream() { (void)cudaStreamDestroy(stream); }
  operator cudaStream_t() const { return stream; }
  OwnedComputeStream(const OwnedComputeStream&) = delete;
  OwnedComputeStream& operator=(const OwnedComputeStream&) = delete;
};

//Owners for the cublas/hipblas and cudnn/miopen library handles held by CudaHandles.
struct OwnedCublasHandle {
  cublasHandle_t handle;
  OwnedCublasHandle() { CUBLAS_ERR("CudaHandles",cublasCreate(&handle)); }
  ~OwnedCublasHandle() { (void)cublasDestroy(handle); }
  operator cublasHandle_t() const { return handle; }
  OwnedCublasHandle(const OwnedCublasHandle&) = delete;
  OwnedCublasHandle& operator=(const OwnedCublasHandle&) = delete;
};
struct OwnedCudnnHandle {
  cudnnHandle_t handle;
  OwnedCudnnHandle() { CUDNN_ERR("CudaHandles",cudnnCreate(&handle)); }
  ~OwnedCudnnHandle() { (void)cudnnDestroy(handle); }
  operator cudnnHandle_t() const { return handle; }
  OwnedCudnnHandle(const OwnedCudnnHandle&) = delete;
  OwnedCudnnHandle& operator=(const OwnedCudnnHandle&) = delete;
};

//Owner for a vendor descriptor object (ConvLayer's filter/convolution descriptors). Starts
//null, and the owning code creates it by passing &desc to the vendor create call.
template<typename T, cudnnStatus_t (*DestroyFn)(T)>
struct OwnedDesc {
  T desc = nullptr;
  OwnedDesc() {}
  ~OwnedDesc() { if(desc != nullptr) (void)DestroyFn(desc); }
  operator T() const { return desc; }
  OwnedDesc(const OwnedDesc&) = delete;
  OwnedDesc& operator=(const OwnedDesc&) = delete;
};

//Owner for a raw device buffer (filled via CudaUtils::mallocAndCopyToDevice and the like).
struct OwnedDeviceBuf {
  void* buf = nullptr;
  OwnedDeviceBuf() {}
  ~OwnedDeviceBuf() { if(buf != nullptr) (void)cudaFree(buf); }
  OwnedDeviceBuf(const OwnedDeviceBuf&) = delete;
  OwnedDeviceBuf& operator=(const OwnedDeviceBuf&) = delete;
};

//Refcounted owner for a device weight buffer that may be shared between the compute handles of
//multiple NN server threads on the same GPU (cudaShareModelWeights). Freed when the last handle
//using it is destroyed.
struct SharedDeviceBuf {
  std::shared_ptr<void> owner;
  void* buf = nullptr;
};

//Discriminates the multiple weight buffers that can be keyed by one descriptor, and guards
//against distinct descriptors aliasing (a struct and its first member share an address).
enum class SharedWeightsKind : int {
  MATMUL = 0,
  CONV_FILTER = 1,
  CONV_1X1_MATMUL = 2,
  QKV_PACKED = 3,
  FFN_PACKED = 4,
  // Out-major ([outC][inC]) linear1 then gate weights, for the CUTLASS fused FFN on CUDA.
  FFN_FUSED_PACKED = 5,
  QKV_COMBINED = 6,
  // Out-major ([outC][inC]) variants used by the ROCm fused GEMM kernels, see rocmTokenGemmFusedOrHipblas.
  MATMUL_OUT_MAJOR = 7,
  CONV_1X1_OUT_MAJOR = 8,
  QKV_COMBINED_OUT_MAJOR = 9,
  // Out-major linear1 and gate weights interleaved by row, for RocmGemmOp::SWIGLU.
  FFN_SWIGLU_OUT_MAJOR = 10,
};

//Upload a weight buffer to the device, taking ownership of the allocation even if the upload
//itself throws partway.
static std::shared_ptr<void> uploadOwnedDeviceWeights(const std::function<void(void*&)>& uploadFn) {
  void* buf = nullptr;
  try {
    uploadFn(buf);
  }
  catch(...) {
    if(buf != nullptr)
      (void)cudaFree(buf);
    throw;
  }
  return std::shared_ptr<void>(buf, [](void* p){ if(p != nullptr) (void)cudaFree(p); });
}

//Get a shared read-only weight buffer, uploading it via uploadFn only if no other live handle
//has already uploaded the same weights to the same device at the same precision. shareKey is
//the descriptor address. Contract: the LoadedModel owning the descriptor must outlive every
//compute handle built from it, or a recycled descriptor address could silently alias a
//different model's weights (NNEvaluator upholds this by joining its server threads, which own
//the handles, before freeing its LoadedModel). The registry is process-global keyed by
//(desc, kind, device, fp16). This is sound because descriptor addresses are unique across
//live LoadedModels, layout-affecting context settings are uniform per ComputeContext (and
//descs are private to one context), and layouts chosen per handle (combined QKV, fused FFN)
//are distinguished by kind. With sharing disabled the upload is unconditional and unshared.
static SharedDeviceBuf mallocAndCopyToDeviceMaybeShared(
  const string& name, const std::function<void(void*&)>& uploadFn,
  const void* shareKey, SharedWeightsKind kind, bool useFP16, bool shareEnabled
) {
  SharedDeviceBuf out;
  if(!shareEnabled || shareKey == nullptr) {
    out.owner = uploadOwnedDeviceWeights(uploadFn);
    out.buf = out.owner.get();
    return out;
  }
  struct Key {
    const void* k; int kind; int device; bool fp16;
    bool operator<(const Key& o) const { return std::tie(k,kind,device,fp16) < std::tie(o.k,o.kind,o.device,o.fp16); }
  };
  static std::mutex registryMutex;
  static std::map<Key, std::weak_ptr<void>> registry;
  int device = 0;
  CUDA_ERR(name.c_str(), cudaGetDevice(&device));
  Key key{shareKey, (int)kind, device, useFP16};
  std::lock_guard<std::mutex> lock(registryMutex);
  auto it = registry.find(key);
  if(it != registry.end()) {
    std::shared_ptr<void> p = it->second.lock();
    if(p != nullptr) {
      out.owner = p;
      out.buf = p.get();
      return out;
    }
    registry.erase(it);
  }
  std::shared_ptr<void> p = uploadOwnedDeviceWeights(uploadFn);
  // Sweep entries whose buffers are gone, so the map stays bounded by live weights in
  // long-running processes that load and unload many models. Uploads are rare (model load),
  // so the linear sweep is cheap.
  for(auto iter = registry.begin(); iter != registry.end();) {
    if(iter->second.expired())
      iter = registry.erase(iter);
    else
      ++iter;
  }
  registry[key] = p;
  out.owner = p;
  out.buf = p.get();
  return out;
}

#ifdef KATAGO_FASTCUDA
struct CudaHandles;

// Records fc::ProjectionMoments during FP16 forward passes with a mask, see fastcuda_calibrate.h.
struct FastCudaMomentsRecorder {
  using DeviceBuf = std::unique_ptr<void,void(*)(void*)>;
  struct Sum {
    DeviceBuf buf;
    int dim;
  };
  std::map<string,Sum> in;
  std::map<string,Sum> out;

  // x is [batchSize, seqLen, dim] in FP16.
  void add(
    const CudaHandles* cudaHandles, std::map<string,Sum>& sums, const string& name,
    const void* x, const void* mask, int batchSize, int seqLen, int dim);
  fc::ProjectionMoments read(cudaStream_t stream) const;

private:
  DeviceBuf maskedBuf = allocate(0);
  DeviceBuf floatBuf = allocate(0);
  size_t capacity = 0;

  static DeviceBuf allocate(size_t bytes) {
    void* p = nullptr;
    if(bytes > 0)
      CUDA_ERR("FastCudaMomentsRecorder",cudaMalloc(&p,bytes));
    return DeviceBuf(p,[](void* q) { (void)cudaFree(q); });
  }
};
#endif

#ifdef KATAGO_GPU_CUDA
struct CudaHandles {
#ifdef KATAGO_FASTCUDA
  fc::Mode fastMode = fc::Mode::Off;
  bool hasFastStack = false;
  bool allowV16 = false;
  // True until the first attention block is built, if the config asks for the first attention and FFN blocks of the
  // net to stay in FP16. Blocks are built in the order in which they run.
  bool keepNextPairInFP16 = false;

  bool supportsV16(int qDim, int vDim) const {
    return allowV16 && mmaAttentionEnabled && qDim == 32 && vDim == 16;
  }

  // Null unless fastMode is Calibrated.
  std::shared_ptr<const fc::Calibration> calibration;
  // Set only while calibrating.
  FastCudaMomentsRecorder* momentsRecorder = nullptr;
#endif
  // All kernels, library calls, and inference-time transfers for this handle are issued on this
  // stream, so that multiple NN server threads on one GPU can overlap. The constructor body
  // binds the cublas and cudnn handles to it.
  OwnedComputeStream stream;
  OwnedCublasHandle cublas;
  OwnedCudnnHandle cudnn;
  const int majorComputeCapability;
  const int minorComputeCapability;
  std::unique_ptr<SDPAGraphCache> sdpaCache;
  // Logger for this handle's server thread; may be NULL. Used to report cudnn SDPA falling back.
  Logger* logger;
  // Set while warming up (see NNEvaluator::maybeWarmupComputeHandle). When true, a failed cudnn SDPA
  // execution is tolerated (fall back to the custom kernel); when false such a failure is fatal.
  bool isWarmup;
  // If true, the cudnn graph SDPA path is skipped entirely and the custom attention kernel is always used.
  bool cudaDisableGraphSDPA;
  // Set once we have logged that cudaDisableGraphSDPA actually suppressed an otherwise-usable SDPA path,
  // so the message is emitted only a single time per handle rather than on every attention block.
  bool loggedGraphSDPADisabled;
  // Set during Model construction if some attention block may run cudnn graph SDPA: FP16, SDPA
  // compiled in and not disabled by cudaDisableGraphSDPA, and the mma kernel either disabled or
  // not supporting the block's shape. cudnn builds an SDPA execution plan the first time each
  // batch size is used, so such handles warm up every batch size at startup.
  bool attentionMayUseCudnnSDPA;
  // Controls whether 1x1 NHWC convs run as a cuBLAS GEMM (vs cuDNN). Auto = matmul iff FP16.
  // True/False force the choice regardless of precision.
  enabled_t use1x1MatmulMode;
  // Whether attention blocks try the tensor-core mma flash kernel first (requires compute capability 7.5+).
  bool mmaAttentionEnabled;
  // Whether the mma attention kernel's matrix multiplies accumulate in FP16 instead of FP32.
  bool mmaAttentionFP16Accum;
  // Fuse each transformer block's masked residual add into the next block's pre-norm kernel.
  // Numerically identical to the unfused path, kept as an escape hatch for debugging and
  // benchmarking.
  bool fuseResidualNorm;
  // Run Q/K/V projections as one combined GEMM writing an interleaved [tokens, q|k|v] buffer
  // consumed via strides, instead of a strided-batched GEMM into separate slices. Only takes
  // effect for attention shapes the mma kernel handles. Escape hatch for benchmarking.
  bool combineQKV;
  // CUTLASS fused FFN (dual GEMM + SwiGLU epilogue). Requires a build with USE_CUTLASS_FUSED_FFN,
  // FP16, and sm_80+. Must be set before Model construction: TransformerFFNBlock commits to a
  // weight layout based on it.
  bool fusedFFNEnabled;
  bool loggedUsingFusedFFN;
  bool loggedFusedFFNRejected;
  bool loggedMmaAttentionRejectedShape;
  // Set once the first successful mma attention launch has been logged.
  bool loggedUsingMmaAttention;
  // Set once the first successful cudnn graph SDPA execution has been logged.
  bool loggedUsingGraphSDPA;
  // Set once the first attention block constructed with the combined QKV layout has been logged.
  bool loggedUsingCombinedQKV;
  // Set once the first engaged residual-add-into-pre-norm deferral has been logged.
  bool loggedUsingFusedResidualNorm;
  // Set once the first 1x1 conv taking the GEMM path has been logged.
  bool loggedUsing1x1Matmul;
  // Whether large read-only weight buffers are shared between the handles of multiple NN
  // server threads on the same GPU. Must be set before Model construction.
  bool shareModelWeights;

  CudaHandles(int major, int minor)
    : majorComputeCapability(major),
      minorComputeCapability(minor),
      sdpaCache(std::make_unique<SDPAGraphCache>()),
      logger(NULL),
      isWarmup(false),
      cudaDisableGraphSDPA(false),
      loggedGraphSDPADisabled(false),
      attentionMayUseCudnnSDPA(false),
      use1x1MatmulMode(enabled_t::Auto),
      mmaAttentionEnabled(false),
      mmaAttentionFP16Accum(true),
      fuseResidualNorm(true),
      combineQKV(true),
      fusedFFNEnabled(false),
      loggedUsingFusedFFN(false),
      loggedFusedFFNRejected(false),
      loggedMmaAttentionRejectedShape(false),
      loggedUsingMmaAttention(false),
      loggedUsingGraphSDPA(false),
      loggedUsingCombinedQKV(false),
      loggedUsingFusedResidualNorm(false),
      loggedUsing1x1Matmul(false),
      shareModelWeights(false)
  {
    CUBLAS_ERR("CudaHandles",cublasSetStream(cublas.handle,stream.stream));
    CUDNN_ERR("CudaHandles",cudnnSetStream(cudnn.handle,stream.stream));
  }

  static CudaHandles* cudaHandlesTesting() {
    const int gpuIdxForThisThread = 0;
    cudaDeviceProp prop;
    CUDA_ERR("cudaHandlesTesting",cudaGetDeviceProperties(&prop,gpuIdxForThisThread));
    return new CudaHandles(prop.major, prop.minor);
  }

  CudaHandles(const CudaHandles&) = delete;
  CudaHandles& operator=(const CudaHandles&) = delete;
};

#ifdef KATAGO_FASTCUDA
void FastCudaMomentsRecorder::add(
  const CudaHandles* cudaHandles, std::map<string,Sum>& sums, const string& name,
  const void* x, const void* mask, int batchSize, int seqLen, int dim
) {
  cudaStream_t stream = cudaHandles->stream;
  const size_t elts = (size_t)batchSize * seqLen * dim;
  if(elts > capacity) {
    CUDA_ERR("FastCudaMomentsRecorder",cudaStreamSynchronize(stream));
    maskedBuf = allocate(elts * sizeof(half));
    floatBuf = allocate(elts * sizeof(float));
    capacity = elts;
  }
  auto iter = sums.find(name);
  const bool isNew = iter == sums.end();
  if(isNew)
    iter = sums.emplace(name,Sum{allocate((size_t)dim * dim * sizeof(float)),dim}).first;
  testAssert(iter->second.dim == dim);

  // Off-board points hold values that the net ignores.
  CUDA_ERR("FastCudaMomentsRecorder",cudaMemsetAsync(maskedBuf.get(),0,elts * sizeof(half),stream));
  customCudaMaskedResidualAddNHWC((half*)maskedBuf.get(),(const half*)x,(const half*)mask,batchSize,seqLen,dim,stream);
  customCudaCopyFromHalf((const half*)maskedBuf.get(),(float*)floatBuf.get(),(int)elts,stream);
  CUDA_ERR("FastCudaMomentsRecorder",cudaPeekAtLastError());
  const float alpha = 1.0f;
  const float beta = isNew ? 0.0f : 1.0f;
  CUBLAS_ERR("FastCudaMomentsRecorder",cublasSsyrk(
    cudaHandles->cublas,CUBLAS_FILL_MODE_LOWER,CUBLAS_OP_N,dim,batchSize * seqLen,
    &alpha,(const float*)floatBuf.get(),dim,&beta,(float*)iter->second.buf.get(),dim));
}

fc::ProjectionMoments FastCudaMomentsRecorder::read(cudaStream_t stream) const {
  auto readSums = [&](const std::map<string,Sum>& sums, std::map<string,std::vector<float>>& dst) {
    for(const auto& kv : sums) {
      const size_t dim = kv.second.dim;
      std::vector<float>& m = dst[kv.first];
      m.resize(dim * dim);
      CUDA_ERR("FastCudaMomentsRecorder",cudaMemcpyAsync(m.data(),kv.second.buf.get(),m.size() * sizeof(float),cudaMemcpyDeviceToHost,stream));
      CUDA_ERR("FastCudaMomentsRecorder",cudaStreamSynchronize(stream));
      // Only one triangle was computed.
      for(size_t i = 0; i < dim; i++)
        for(size_t j = 0; j < i; j++)
          m[i*dim+j] = m[j*dim+i];
    }
  };
  fc::ProjectionMoments moments;
  readSums(in,moments.in);
  readSums(out,moments.out);
  return moments;
}
#endif

#else  // KATAGO_GPU_HIP
struct CudaHandles {
  // See the CUDA variant: per-handle compute stream that all work for this handle runs on.
  OwnedComputeStream stream;
  OwnedCublasHandle cublas;
  OwnedCudnnHandle cudnn;
  const int majorComputeCapability;
  const int minorComputeCapability;
  // May be NULL. Not owned. Used for one-time notices (e.g. disabling the fused attention path).
  Logger* logger;
  // Whether this device's architecture can run the CK FMHA fused attention kernels. See
  // isCkFmhaSupportedArch above.
  const bool ckFmhaArchSupported;
  // Disables the optional CK FMHA fused attention path (see KATAGO_ROCM_HAS_CK_FMHA), falling back
  // to the plain attention kernel unconditionally. Off by default.
  const bool disableFusedAttention;
  // Set once if a CK FMHA call fails or reports unsupported at runtime, so subsequent calls skip
  // the attempt (and its attention-bias materialization) entirely. Only touched by the single
  // server thread that owns this handle, hence no synchronization.
  bool fusedAttentionRuntimeDisabled;
  // See the CUDA variant. Must be set before Model construction.
  bool shareModelWeights;
  // See the CUDA variant.
  bool fuseResidualNorm;
  // See the CUDA variant.
  bool loggedUsingFusedResidualNorm;
  // Set once the first successful CK fused attention call has been logged.
  bool loggedUsingCkFmha;
  // Set once the report that disableFusedAttention alone is suppressing the CK path has been logged.
  bool loggedCkFmhaDisabled;
  // See the CUDA variant.
  bool loggedUsing1x1Matmul;
  // Whether 1x1 NHWC convs run as a hipBLAS GEMM instead of a MIOpen conv, already resolved
  // against the GPU architecture, so Auto here means on. Set before Model construction.
  enabled_t use1x1MatmulMode;
  // Whether FP16 attention may use the dot2 kernels in rocmkernels.h: the arch has
  // v_dot2_f32_f16 and rocmUseDot2Attention is not false. Set before Model construction, which
  // picks the QKV layout by it.
  bool dot2AttentionEnabled;
  // Whether the dot2 kernels run instead of trying the CK fused path first: rocmUseDot2Attention
  // is true, or auto on an arch where dot2 measured faster (rocmDot2AttentionPreferredArch). See
  // also rocmDot2PreferredForShape.
  bool dot2AttentionPreferred;
  // Whether rocmUseDot2Attention = true, which prefers the dot2 kernels for every head shape they
  // support.
  bool dot2AttentionForced;
  bool loggedUsingDot2Attention;
  // hipDeviceProp_t::multiProcessorCount and warpSize, which size the dot2 attention launch.
  int numMultiprocessors;
  int waveSize;
  // Whether FP16 token GEMMs (transformer projections, NHWC 1x1 convs) may run on the CK DPP GEMM
  // kernels (rocmckgemm.h) or the matrix core kernels (rocmmmagemm.h, of family mmaFamily), which
  // fuse neighboring elementwise kernels into the GEMM. fusedGemmEnabled is whether either may.
  // Set before Model construction, since the layers that use them upload their weights out-major
  // and fold norms into them for them.
  bool ckGemmEnabled;
  bool mmaGemmEnabled;
  RocmMmaFamily mmaFamily;
  bool fusedGemmEnabled;
  // Per GEMM problem {M, N, K, lda, ldb, ldc, op}: the kernel to run, -1 for hipBLAS, a CK instance,
  // or MMA_GEMM_CANDIDATE_BASE plus a matrix core instance, chosen from timings of the real calls,
  // see rocmTokenGemmFusedOrHipblas. Only touched by this handle's server thread.
  struct FusedGemmChoice {
    // hipBLAS (-1), then the CK and matrix core instances supporting the problem.
    std::vector<int> candidates;
    // While undecided, the start and stop events of each timed call, the calls rotating through
    // the candidates.
    std::vector<hipEvent_t> sampleEvents;
    bool decided = false;
    int instance = -1;
    FusedGemmChoice() = default;
    FusedGemmChoice(const FusedGemmChoice&) = delete;
    FusedGemmChoice& operator=(const FusedGemmChoice&) = delete;
    ~FusedGemmChoice() {
      for(hipEvent_t e : sampleEvents)
        (void)hipEventDestroy(e);
    }
  };
  std::map<std::array<int,6>, FusedGemmChoice> fusedGemmChoices;
  // Set by rocmTokenGemmFusedOrHipblas whenever a call is still timing candidates or deciding
  // between them, which records and queries events and so must not be captured in a graph.
  // Cleared by runForwardMaybeGraph before each forward pass, so it describes only the most recent
  // pass on this handle, whatever its batch size.
  bool fusedGemmTuningActive;
  // Set while warming up (see NNEvaluator::maybeWarmupComputeHandle). Warmup passes are never
  // captured as graphs.
  bool isWarmup;

  CudaHandles(int major, int minor, Logger* logger_, bool ckFmhaArchSupported_, bool disableFusedAttention_)
    : majorComputeCapability(major),
      minorComputeCapability(minor),
      logger(logger_),
      ckFmhaArchSupported(ckFmhaArchSupported_),
      disableFusedAttention(disableFusedAttention_),
      fusedAttentionRuntimeDisabled(false),
      shareModelWeights(false),
      fuseResidualNorm(true),
      loggedUsingFusedResidualNorm(false),
      loggedUsingCkFmha(false),
      loggedCkFmhaDisabled(false),
      loggedUsing1x1Matmul(false),
      use1x1MatmulMode(enabled_t::Auto),
      dot2AttentionEnabled(false),
      dot2AttentionPreferred(false),
      dot2AttentionForced(false),
      loggedUsingDot2Attention(false),
      numMultiprocessors(0),
      waveSize(0),
      ckGemmEnabled(false),
      mmaGemmEnabled(false),
      mmaFamily(RocmMmaFamily::NONE),
      fusedGemmEnabled(false),
      fusedGemmTuningActive(false),
      isWarmup(false)
  {
    CUBLAS_ERR("CudaHandles",cublasSetStream(cublas.handle,stream.stream));
    CUDNN_ERR("CudaHandles",cudnnSetStream(cudnn.handle,stream.stream));
  }

  static CudaHandles* cudaHandlesTesting() {
    const int gpuIdxForThisThread = 0;
    hipDeviceProp_t prop;
    CUDA_ERR("cudaHandlesTesting",hipGetDeviceProperties(&prop,gpuIdxForThisThread));
    return new CudaHandles(prop.major, prop.minor, NULL, isCkFmhaSupportedArch(prop), false);
  }

  CudaHandles(const CudaHandles&) = delete;
  CudaHandles& operator=(const CudaHandles&) = delete;
};
#endif

#ifdef KATAGO_GPU_HIP
// The key of a GEMM problem in CudaHandles::fusedGemmChoices. The input-row RMSNorm changes the cost,
// so it is part of the problem.
static std::array<int,6> rocmFusedGemmKey(
  int tokens, int outChannels, int inChannels, int inStride, int outStride, RocmGemmOp op, bool rmsInput
) {
  return {tokens, outChannels, inChannels, inStride, outStride, (int)op | (rmsInput ? 0x100 : 0)};
}

// Whether the timed choice of rocmTokenGemmFusedOrHipblas for this problem settled on hipBLAS.
static bool rocmFusedGemmChoseHipblas(
  const CudaHandles* cudaHandles, int tokens, int outChannels, int inChannels, int inStride, int outStride,
  RocmGemmOp op, bool rmsInput
) {
  auto it = cudaHandles->fusedGemmChoices.find(rocmFusedGemmKey(tokens, outChannels, inChannels, inStride, outStride, op, rmsInput));
  return it != cudaHandles->fusedGemmChoices.end() && it->second.decided && it->second.instance < 0;
}

// Candidate number of matrix core instance i in CudaHandles::FusedGemmChoice (CK instances are 0..).
static constexpr int MMA_GEMM_CANDIDATE_BASE = 1000;

//FP16 GEMM over tokens on the fused GEMM kernels, the CK DPP kernels (rocmckgemm.h) or the matrix
//core kernels (rocmmmagemm.h), whichever are enabled: the product
//  p[t][o] = sum_i in[t][i] (row stride inStride) * weights[o][i]
//with weights out-major, [outC][inC] row-major, and FP32 accumulation, goes to out (row stride
//outStride) as op says (RocmGemmOp, with params for the custom-epilogue ops). runHipblas must
//compute the same through hipBLAS (from the layer's in-major weights) and whatever kernels the op
//folds in. Which kernel is fastest per problem shape is decided by timing the real calls: the calls
//of each shape rotate through the candidates, each timed with events, until every candidate has
//GEMM_SAMPLES timings and the last one has completed (polled, never waited for); the candidate with
//the best median timing runs from then on. Timing in place rather than in isolation matters: back-to-back
//runs on cache-hot operands rank the candidates differently than the model's interleaved calls do.
//All candidates compute the same product with FP32 accumulation, so until the choice settles,
//results differ from the steady state only by summation order (and the fused kernels' FP16 add or
//single-rounding SwiGLU, see RocmGemmOp). The choice is per handle, so it is not bit-reproducible
//across runs.
template<typename RunHipblas>
static void rocmTokenGemmFusedOrHipblas(
  CudaHandles* cudaHandles,
  const string& name,
  const void* weights,
  int outChannels,
  int inChannels,
  const void* inputBuf,
  int inStride,
  void* outputBuf,
  int outStride,
  int tokens,
  RocmGemmOp op,
  RunHipblas runHipblas,
  const RocmGemmEpilogueParams* params = nullptr
) {
  constexpr int GEMM_SAMPLES = 5;
  auto runCandidate = [&](int instance) {
    if(instance < 0) {
      runHipblas();
      return;
    }
    if(instance >= MMA_GEMM_CANDIDATE_BASE) {
      rocmMmaGemmRun(
        cudaHandles->mmaFamily, instance - MMA_GEMM_CANDIDATE_BASE, op,
        (const half*)inputBuf, inStride, (const half*)weights, inChannels, (half*)outputBuf, outStride,
        tokens, outChannels, inChannels, cudaHandles->stream, params);
    }
    else {
#if KATAGO_ROCM_HAS_CK_GEMM
      rocmCkGemmRun(
        instance, op,
        (const half*)inputBuf, inStride, (const half*)weights, inChannels, (half*)outputBuf, outStride,
        tokens, outChannels, inChannels, cudaHandles->stream, params);
#else
      ASSERT_UNREACHABLE;
#endif
    }
    CUDA_ERR(name.c_str(), hipPeekAtLastError());
  };
  const std::array<int,6> key = rocmFusedGemmKey(
    tokens, outChannels, inChannels, inStride, outStride, op, params != nullptr && params->rmsRowSumSq != nullptr);
  CudaHandles::FusedGemmChoice& choice = cudaHandles->fusedGemmChoices[key];
  if(!choice.decided) {
    cudaHandles->fusedGemmTuningActive = true;
    if(choice.candidates.empty()) {
      // hipBLAS always competes. For the custom-epilogue ops it also runs the kernels the op folds
      // in: that loses to CK on RDNA2, but on archs with matrix cores hipBLAS can win at large sizes.
      choice.candidates.push_back(-1);
#if KATAGO_ROCM_HAS_CK_GEMM
      if(cudaHandles->ckGemmEnabled) {
        for(int i = 0; i < rocmCkGemmNumInstances(); i++) {
          if(rocmCkGemmSupports(i, op, tokens, outChannels, inChannels, inStride, inChannels, outStride))
            choice.candidates.push_back(i);
        }
      }
#endif
      if(cudaHandles->mmaGemmEnabled) {
        for(int i = 0; i < rocmMmaGemmNumInstances(cudaHandles->mmaFamily); i++) {
          if(rocmMmaGemmSupports(cudaHandles->mmaFamily, i, op, tokens, outChannels, inChannels, inStride, inChannels, outStride))
            choice.candidates.push_back(MMA_GEMM_CANDIDATE_BASE + i);
        }
      }
    }
    const size_t numTaken = choice.sampleEvents.size() / 2;
    bool samplesReady = false;
    if(numTaken >= choice.candidates.size() * GEMM_SAMPLES) {
      const hipError_t status = hipEventQuery(choice.sampleEvents.back());
      if(status != hipErrorNotReady)
        CUDA_ERR(name.c_str(), status);
      samplesReady = status == hipSuccess;
    }
    if(!samplesReady) {
      const int candidate = choice.candidates[numTaken % choice.candidates.size()];
      hipEvent_t start, stop;
      CUDA_ERR(name.c_str(), hipEventCreate(&start));
      choice.sampleEvents.push_back(start);
      CUDA_ERR(name.c_str(), hipEventCreate(&stop));
      choice.sampleEvents.push_back(stop);
      CUDA_ERR(name.c_str(), hipEventRecord(start, cudaHandles->stream));
      runCandidate(candidate);
      CUDA_ERR(name.c_str(), hipEventRecord(stop, cudaHandles->stream));
      return;
    }
    // The candidate with the best (smallest) median sample wins, except that hipBLAS, the first
    // candidate, keeps the problem unless another candidate is at least HIPBLAS_MARGIN faster. The
    // median rather than the minimum: with close candidates, the minimum favors the ones whose times
    // vary more, which then lose in steady state. The margin, because even the median of in-place
    // samples slightly favors the fused kernels: on gfx11 at large batch sizes, choices they won by a
    // few percent left whole forward passes slower. Every sample has completed: the stream ran them in
    // order.
    constexpr float HIPBLAS_MARGIN = 0.03f;
    vector<vector<float>> samples(choice.candidates.size());
    for(size_t s = 0; s < numTaken; s++) {
      float ms = 0.0f;
      CUDA_ERR(name.c_str(), hipEventElapsedTime(&ms, choice.sampleEvents[2 * s], choice.sampleEvents[2 * s + 1]));
      samples[s % choice.candidates.size()].push_back(ms);
    }
    vector<float> bestMs(choice.candidates.size(), 1e30f);
    for(size_t j = 0; j < choice.candidates.size(); j++) {
      std::sort(samples[j].begin(), samples[j].end());
      if(!samples[j].empty())
        bestMs[j] = samples[j][samples[j].size() / 2];
    }
    size_t best = 0;
    for(size_t j = 1; j < choice.candidates.size(); j++) {
      if(bestMs[j] < (best == 0 ? bestMs[0] * (1.0f - HIPBLAS_MARGIN) : bestMs[best]))
        best = j;
    }
    choice.instance = choice.candidates[best];
    choice.decided = true;
    for(hipEvent_t e : choice.sampleEvents)
      CUDA_ERR(name.c_str(), hipEventDestroy(e));
    choice.sampleEvents.clear();
  }
  runCandidate(choice.instance);
}

//ROCm FP16: out[t][o] += sum_i in[t][i] * w[o][i] and normOut = act(out * scale + bias) * mask of the
//updated out (RocmGemmOp::ADD_NORMACT), a following norm fused into the GEMM that produces its
//input, with weightsOutMajor for the fused GEMM kernels and weightsInMajor ([inC][outC]) for the
//hipBLAS candidate. The
//tokens are batchSize * xySize positions, for the mask ([batchSize][xySize]).
static void rocmTokenGemmAddNormAct(
  CudaHandles* cudaHandles,
  const string& name,
  const void* weightsOutMajor,
  const void* weightsInMajor,
  int outChannels,
  int inChannels,
  const void* inputBuf,
  void* outputBuf,
  int batchSize,
  int xySize,
  const void* maskBuf,
  const void* scale,
  const void* bias,
  int activation,
  void* normOutBuf
) {
  const int tokens = batchSize * xySize;
  RocmGemmEpilogueParams prm;
  prm.normAct.out = (half*)normOutBuf;
  prm.normAct.outStride = outChannels;
  prm.normAct.scale = (const half*)scale;
  prm.normAct.bias = (const half*)bias;
  prm.normAct.mask = (const half*)maskBuf;
  prm.normAct.activation = activation;
  auto runHipblas = [&]() {
#if defined(hipblasVersionMajor) && hipblasVersionMajor >= 2
    const float alpha = 1.0f;
    const float beta = 1.0f;
    CUBLAS_ERR(name.c_str(),hipblasGemmEx(
      cudaHandles->cublas, HIPBLAS_OP_N, HIPBLAS_OP_N,
      outChannels, tokens, inChannels,
      &alpha,
      weightsInMajor, HIP_R_16F, outChannels,
      inputBuf, HIP_R_16F, inChannels,
      &beta,
      outputBuf, HIP_R_16F, outChannels,
      HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
    customCudaApplyCScaleBiasNHWC(
      (const half*)outputBuf, (half*)normOutBuf, (const half*)scale, (const half*)bias, (const half*)maskBuf,
      batchSize, xySize, outChannels, activation, cudaHandles->stream);
    CUDA_ERR(name.c_str(), hipPeekAtLastError());
#else
    // Never reached: the fused GEMM kernels are only enabled with hipBLAS 2.0 or newer.
    (void)weightsInMajor; (void)batchSize; (void)xySize;
    throw StringError(name + ": the ADD_NORMACT hipBLAS fallback needs hipBLAS 2.0 or newer");
#endif
  };
  rocmTokenGemmFusedOrHipblas(
    cudaHandles, name, weightsOutMajor, outChannels, inChannels, inputBuf, inChannels, outputBuf, outChannels,
    tokens, RocmGemmOp::ADD_NORMACT, runHipblas, &prm);
}

//Transposes in-major [inC][outC] weights (the layout of MatMulLayerDesc) to out-major [outC][inC].
static vector<float> transposeInMajorWeights(const vector<float>& w, int inChannels, int outChannels) {
  vector<float> t((size_t)inChannels * outChannels);
  for(int i = 0; i < inChannels; i++)
    for(int o = 0; o < outChannels; o++)
      t[(size_t)o * inChannels + i] = w[(size_t)i * outChannels + o];
  return t;
}

//Whether an attention block with this head shape runs the dot2 kernels without trying the CK fused
//path first. With rocmUseDot2Attention = auto, only at head dim 32: at head dim 64 the CK fused
//attention was faster on RDNA3 and RDNA4 (dot2 measured 0.85-0.94x of it), while at head dim 32
//dot2 was faster on every GPU compared.
static bool rocmDot2PreferredForShape(const CudaHandles* cudaHandles, int numHeads, int numKVHeads, int qHeadDim, int vHeadDim) {
  return
    cudaHandles->dot2AttentionPreferred &&
    rocmDot2AttentionSupportsShape(numHeads, numKVHeads, qHeadDim, vHeadDim) &&
    (cudaHandles->dot2AttentionForced || qHeadDim == 32);
}

//Whether TransformerAttentionBlock::apply attempts the CK fused attention path for FP16 attention,
//given rocmDot2PreferredForShape for the block. Over a handle's lifetime this can only turn from
//true to false (fusedAttentionRuntimeDisabled), so a false at model construction holds for every
//apply.
static bool rocmCkFmhaWillBeTried(const CudaHandles* cudaHandles, bool dot2PreferredForShape) {
#if KATAGO_ROCM_HAS_CK_FMHA && KATAGO_ROCM_CK_FMHA_ARCH_OK
  return
    !cudaHandles->disableFusedAttention && cudaHandles->ckFmhaArchSupported &&
    !cudaHandles->fusedAttentionRuntimeDisabled && !dot2PreferredForShape;
#else
  (void)cudaHandles; (void)dot2PreferredForShape;
  return false;
#endif
}
#endif

//---------------------------------------------------------------------------------

//Destructor helpers for ByBatchSize. Descriptor-style entries are opaque pointers and may be
//null if construction threw partway, while non-pointer entries (algo/solution structs) never
//have a destroyFunc, but both overloads must compile for every instantiation.
template<typename U> static bool byBatchSizeEntryNonNull(U* p) { return p != nullptr; }
template<typename U> static bool byBatchSizeEntryNonNull(const U&) { return true; }

template<typename T>
struct ByBatchSize {
  const int maxBatchSize;
  T* data;
  cudnnStatus_t (*destroyFunc)(T);

  ByBatchSize()
    : maxBatchSize(0), data(nullptr), destroyFunc(nullptr)
  {}

  ByBatchSize(
    int maxBatchSize_
  ) : maxBatchSize(maxBatchSize_), data(nullptr), destroyFunc(nullptr) {
    data = new T[maxBatchSize]();  //value-init: descriptor entries start null
  }

  ByBatchSize(const ByBatchSize&) = delete;
  ByBatchSize& operator=(const ByBatchSize&) = delete;

  ~ByBatchSize() {
    if(destroyFunc != nullptr && data != nullptr) {
      for(int batchSize = 1; batchSize <= maxBatchSize; batchSize++) {
        if(byBatchSizeEntryNonNull(data[batchSize-1]))
          (*destroyFunc)(data[batchSize-1]);
      }
    }
    if(data != nullptr) {
      delete[] data;
      data = nullptr;
    }
  }
  T& operator[](int batchSize) {
    return data[batchSize-1];
  }
  const T& operator[](int batchSize) const {
    return data[batchSize-1];
  }
};

template<typename T>
struct ByBatchSizeView {
  int maxBatchSize;
  T* data;

  ByBatchSizeView()
    : maxBatchSize(0), data(nullptr)
  {}

  ByBatchSizeView(const ByBatchSize<T>& toView)
    : maxBatchSize(toView.maxBatchSize), data(toView.data)
  {}
  ByBatchSizeView& operator=(const ByBatchSize<T>& toView) {
    maxBatchSize = toView.maxBatchSize;
    data = toView.data;
    return *this;
  }

  ~ByBatchSizeView() {
  }
  T& operator[](int batchSize) {
    return data[batchSize-1];
  }
  const T& operator[](int batchSize) const {
    return data[batchSize-1];
  }
};

//---------------------------------------------------------------------------------


//channels, useFP16, useNHWC
typedef std::tuple<int, bool, bool> CudnnTensorDesc4DKey;

struct CudnnManager {
  const string name;
  const int maxBatchSize;
  const int nnXLen;
  const int nnYLen;
  std::map<CudnnTensorDesc4DKey, ByBatchSize<cudnnTensorDescriptor_t>*> tensorDesc4DByBatchSizeByKey;

  CudnnManager(string name_, int maxBatchSize_, int nnXLen_, int nnYLen_)
    :name(name_),
     maxBatchSize(maxBatchSize_),
     nnXLen(nnXLen_),
     nnYLen(nnYLen_),
     tensorDesc4DByBatchSizeByKey()
  {
  }

  ~CudnnManager() {
    for(auto& iter: tensorDesc4DByBatchSizeByKey) {
      delete iter.second;
    }
  }

  ByBatchSizeView<cudnnTensorDescriptor_t> getTensorDesc4DByBatchSize(
    int channels, bool useFP16, bool useNHWC
  ) {
    auto iter = tensorDesc4DByBatchSizeByKey.find({channels, useFP16, useNHWC});
    if(iter != tensorDesc4DByBatchSizeByKey.end()) {
      return ByBatchSizeView<cudnnTensorDescriptor_t>(*(iter->second));
    }
    //Hold in a unique_ptr with destroyFunc set before creating anything, so that if descriptor
    //creation throws partway through, the already-created descriptors are destroyed with it.
    auto descs = std::make_unique<ByBatchSize<cudnnTensorDescriptor_t>>(maxBatchSize);
    descs->destroyFunc = cudnnDestroyTensorDescriptor;
    for(int batchSize = 1; batchSize <= maxBatchSize; batchSize++) {
      cudnnTensorDescriptor_t& desc = (*descs)[batchSize];
      CUDNN_ERR(name.c_str(),cudnnCreateTensorDescriptor(&desc));
#ifdef KATAGO_GPU_CUDA
      CUDNN_ERR(name.c_str(),cudnnSetTensor4dDescriptor(
                  desc,
                  (useNHWC ? CUDNN_TENSOR_NHWC : CUDNN_TENSOR_NCHW),
                  (useFP16 ? CUDNN_DATA_HALF : CUDNN_DATA_FLOAT),
                  batchSize,
                  channels,
                  nnYLen,
                  nnXLen
                ));
#else  // KATAGO_GPU_HIP
      if(useNHWC) {
        int lens[4] = {batchSize, channels, nnYLen, nnXLen};
        CUDNN_ERR(name.c_str(),miopenSetNdTensorDescriptorWithLayout(
                    desc,
                    (useFP16 ? miopenHalf : miopenFloat),
                    miopenTensorNHWC,
                    lens,
                    4
                  ));
      }
      else {
        CUDNN_ERR(name.c_str(),miopenSet4dTensorDescriptor(
                    desc,
                    (useFP16 ? miopenHalf : miopenFloat),
                    batchSize,
                    channels,
                    nnYLen,
                    nnXLen
                  ));
      }
#endif
    }
    tensorDesc4DByBatchSizeByKey[{channels, useFP16, useNHWC}] = descs.get();
    return ByBatchSizeView<cudnnTensorDescriptor_t>(*descs.release());
  }
};

//---------------------------------------------------------------------------------

struct ScratchBuffers {

  const int maxBatchSize;
  const size_t batchXYFloatBytes;
  const size_t batchFloatBytes;
  const size_t batchXYBytes;
  const size_t batchBytes;

  SimpleAllocator<void*>* allocator;

  // Not scratch, but convenient to have here
  void* zeroBuf;
  void* oneBuf;

  // Per-forward cache of the [batchSize, seqLen, seqLen] additive attention bias derived from the
  // mask, shared by all attention blocks of one forward pass. Model::apply clears the flag at the
  // start of each forward and the first attention block needing the bias builds it. The buffer
  // itself is allocated lazily once (its size depends only on max batch size) and then reused.
  std::unique_ptr<SizedBuf<void*>> attnBiasBuf;
  bool attnBiasBuiltThisForward = false;

  ScratchBuffers() = delete;
  ScratchBuffers(const ScratchBuffers&) = delete;
  ScratchBuffers& operator=(const ScratchBuffers&) = delete;

  ScratchBuffers(int maxBatchSize_, int nnXLen, int nnYLen, bool useFP16)
    : maxBatchSize(maxBatchSize_),
      batchXYFloatBytes((size_t)maxBatchSize_ * nnXLen * nnYLen * sizeof(float)),
      batchFloatBytes((size_t)maxBatchSize_ * sizeof(float)),
      batchXYBytes((size_t)maxBatchSize_ * nnXLen * nnYLen * (useFP16 ? sizeof(half_t) : sizeof(float))),
      batchBytes((size_t)maxBatchSize_ * (useFP16 ? sizeof(half_t) : sizeof(float)))
  {
    std::function<void*(size_t)> allocateFunc = [](size_t size) {
      void* buf;
      CUDA_ERR("ScratchBuffers",cudaMalloc(&buf, size));
      return buf;
    };
    std::function<void(void*)> releaseFunc = [](void* buf) {
      (void)cudaFree(buf);
    };

    //Build into a unique_ptr first (same pattern as ByBatchSize) so that if
    //hostMallocZeroOneBufs throws, the allocator is not leaked.
    auto allocatorOwned = std::make_unique<SimpleAllocator<void*>>(allocateFunc, releaseFunc);

    CudaUtils::hostMallocZeroOneBufs(zeroBuf, oneBuf, useFP16);
    allocator = allocatorOwned.release();
  }
  ~ScratchBuffers() {
    //Before the allocator: ~SizedBuf hands its buffer back to the allocator, and members are
    //destroyed after this body runs.
    attnBiasBuf.reset();
    delete allocator;
    free(zeroBuf);
    free(oneBuf);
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


//---------------------------------------------------------------------------------

#ifdef KATAGO_GPU_CUDA
struct ConvLayer {
  const string name;
  const int inChannels;
  const int outChannels;
  ByBatchSizeView<cudnnTensorDescriptor_t> inputDescriptors;
  ByBatchSizeView<cudnnTensorDescriptor_t> outputDescriptors;
  OwnedDesc<cudnnFilterDescriptor_t, cudnnDestroyFilterDescriptor> filterDescriptor;
  OwnedDesc<cudnnConvolutionDescriptor_t, cudnnDestroyConvolutionDescriptor> convolutionDescriptor;
#if CUDNN_MAJOR >= 8
  std::unique_ptr<ByBatchSize<cudnnConvolutionFwdAlgoPerf_t>> convolutionAlgorithms; //array of one for each batch size
#else
  std::unique_ptr<ByBatchSize<cudnnConvolutionFwdAlgo_t>> convolutionAlgorithms; //array of one for each batch size
#endif
  SharedDeviceBuf filterBuf;
  // A 1x1 conv is equivalent to a matmul. When use1x1Matmul is set we run it as a cuBLAS GEMM over
  // batch*spatial tokens and build NO cuDNN objects. This is the default for 1x1 NHWC FP16 convs.
  // matmulWeightBuf is [inC, outC] row-major, which cuBLAS reads as column-major [outC, inC].
  bool use1x1Matmul;
  int matmulSpatialSize;
  SharedDeviceBuf matmulWeightBuf;
  bool usingFP16;

  ConvLayer() = delete;
  ConvLayer(const ConvLayer&) = delete;
  ConvLayer& operator=(const ConvLayer&) = delete;

  ConvLayer(
    CudaHandles* cudaHandles,
    CudnnManager* manager,
    const ConvLayerDesc* desc,
    bool useFP16,
    bool useNHWC
  ) : ConvLayer(cudaHandles, manager, desc, useFP16, useNHWC, useNHWC)
  {}

  ConvLayer(
    CudaHandles* cudaHandles,
    CudnnManager* manager,
    const ConvLayerDesc* desc,
    bool useFP16,
    bool useNHWCIn,
    bool useNHWCOut
  ) :
    name(desc->name),
    inChannels(desc->inChannels),
    outChannels(desc->outChannels)
  {
    int convYSize = desc->convYSize;
    int convXSize = desc->convXSize;
    int dilationY = desc->dilationY;
    int dilationX = desc->dilationX;
    int paddingX = (convXSize / 2) * dilationX;
    int paddingY = (convYSize / 2) * dilationY;

    testAssert(convXSize % 2 == 1);
    testAssert(convYSize % 2 == 1);

    usingFP16 = useFP16;

    // A 1x1 conv is a matmul, and cuBLAS is faster than cuDNN's conv in FP16 (tensor cores).
    // Benchmarked as slightly faster on convnets and neutral on transformers.
    // In FP32 there wasn't an improvement, so the default (cudaUse1x1Matmul=Auto) only uses GEMM in FP16.
    // The config flag can force it either way regardless of precision. Supports NHWC only (the GEMM assumes
    // channel-contiguous-per-position layout).
    use1x1Matmul = false;
    if(convXSize == 1 && convYSize == 1 && useNHWCIn && useNHWCOut) {
      enabled_t mode = cudaHandles->use1x1MatmulMode;
      use1x1Matmul = (mode == enabled_t::True) || (mode == enabled_t::Auto && useFP16);
    }
    matmulSpatialSize = use1x1Matmul ? (manager->nnYLen * manager->nnXLen) : 0;

    if(use1x1Matmul) {
      // 1x1 conv weights are [outC, inC]. cuBLAS GEMM wants column-major, i.e. [inC, outC] in row-major notation.
      // So transpose. No cuDNN objects are built.
      vector<float> wT((size_t)inChannels * outChannels);
      for(int oc = 0; oc < outChannels; oc++)
        for(int ic = 0; ic < inChannels; ic++)
          wT[(size_t)oc + (size_t)ic * outChannels] = desc->weights[(size_t)oc * inChannels + ic];
      matmulWeightBuf = mallocAndCopyToDeviceMaybeShared(
        name + ":matmulW",
        [&](void*& b){ CudaUtils::mallocAndCopyToDevice(name + ":matmulW", wT, b, useFP16); },
        desc, SharedWeightsKind::CONV_1X1_MATMUL, useFP16, cudaHandles->shareModelWeights);
      if(!cudaHandles->loggedUsing1x1Matmul) {
        cudaHandles->loggedUsing1x1Matmul = true;
        if(cudaHandles->logger != NULL)
          cudaHandles->logger->write(KATAGO_GPU_BACKEND_NAME " backend: running 1x1 NHWC convolutions as a GEMM");
      }
      return;
    }

    inputDescriptors = manager->getTensorDesc4DByBatchSize(inChannels,useFP16,useNHWCIn);
    outputDescriptors = manager->getTensorDesc4DByBatchSize(outChannels,useFP16,useNHWCOut);
    int maxBatchSize = manager->maxBatchSize;

    bool filterNHWC = useNHWCOut && dilationY == 1 && dilationX == 1;

    CUDNN_ERR(name.c_str(),cudnnCreateFilterDescriptor(&filterDescriptor.desc));
    CUDNN_ERR(name.c_str(),cudnnSetFilter4dDescriptor(
      filterDescriptor,
      (useFP16 ? CUDNN_DATA_HALF : CUDNN_DATA_FLOAT),
      (filterNHWC ? CUDNN_TENSOR_NHWC : CUDNN_TENSOR_NCHW),
      outChannels,
      inChannels,
      convYSize,
      convXSize
    ));

    int yStride = 1;
    int xStride = 1;

    //NVIDIA compute capability 7 is when we first hit Volta architecture, with tensor cores
    //See https://en.wikipedia.org/wiki/CUDA#Version_features_and_specifications
    bool tensorCoresSupported = cudaHandles->majorComputeCapability >= 7;

    CUDNN_ERR(name.c_str(),cudnnCreateConvolutionDescriptor(&convolutionDescriptor.desc));
    CUDNN_ERR(name.c_str(),cudnnSetConvolution2dDescriptor(
      convolutionDescriptor,
      paddingY,
      paddingX,
      yStride,
      xStride,
      dilationY,
      dilationX,
      CUDNN_CROSS_CORRELATION,
      (useFP16 && !tensorCoresSupported) ? CUDNN_DATA_HALF : CUDNN_DATA_FLOAT
    ));
    if(useFP16 && tensorCoresSupported)
      CUDNN_ERR(name.c_str(),cudnnSetConvolutionMathType(convolutionDescriptor, CUDNN_TENSOR_OP_MATH));
    // FP32 mode deliberately keeps the default math type, which on Ampere and newer lets cuDNN use TF32
    // for convolutions: about twice as fast for convnets, with errors around 0.2-0.5x of FP16's. Setting
    // the environment variable NVIDIA_TF32_OVERRIDE=0 gives exact FP32, e.g. for reference comparisons.

#if CUDNN_MAJOR >= 8
    convolutionAlgorithms = std::make_unique<ByBatchSize<cudnnConvolutionFwdAlgoPerf_t>>(maxBatchSize);
#else
    convolutionAlgorithms = std::make_unique<ByBatchSize<cudnnConvolutionFwdAlgo_t>>(maxBatchSize);
#endif

    for(int batchSize = 1; batchSize <= maxBatchSize; batchSize++) {
      if(useFP16 && dilationX <= 1 && dilationY <= 1) {
#if CUDNN_MAJOR >= 8
        (*convolutionAlgorithms)[batchSize].algo = CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM;
#else
        (*convolutionAlgorithms)[batchSize] = CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM;
#endif
      }
      else {
        const cudnnTensorDescriptor_t& inputDescriptor = inputDescriptors[batchSize];
        const cudnnTensorDescriptor_t& outputDescriptor = outputDescriptors[batchSize];

        // Not safe to call concurrently even on different cudnn handles, see gpuLibraryPlanningMutex.
        std::lock_guard<std::mutex> planningLock(gpuLibraryPlanningMutex);

#if CUDNN_MAJOR >= 8
        int requestedAlgoCount = CUDNN_CONVOLUTION_FWD_ALGO_COUNT;
        int returnedAlgoCount = -1;
        cudnnConvolutionFwdAlgoPerf_t results[2 * CUDNN_CONVOLUTION_FWD_ALGO_COUNT];
        CUDNN_ERR(name.c_str(),cudnnGetConvolutionForwardAlgorithm_v7(
          cudaHandles->cudnn,
          inputDescriptor,
          filterDescriptor,
          convolutionDescriptor,
          outputDescriptor,
          requestedAlgoCount,
          &returnedAlgoCount,
          results
        ));
        if(returnedAlgoCount <= 0)
          throw StringError("cudnnGetConvolutionForwardAlgorithm_v7 returned no algorithms?");
        (*convolutionAlgorithms)[batchSize] = results[0];
#else
        size_t bytesMemoryLimit = 0;
        CUDNN_ERR(name.c_str(),cudnnGetConvolutionForwardAlgorithm(
           cudaHandles->cudnn,
           inputDescriptor,
           filterDescriptor,
           convolutionDescriptor,
           outputDescriptor,
           CUDNN_CONVOLUTION_FWD_PREFER_FASTEST,
           bytesMemoryLimit,
           &((*convolutionAlgorithms)[batchSize])
         ));
#endif
      }
    }

    testAssert(desc->weights.size() == convYSize * convXSize * inChannels * outChannels);

    if(filterNHWC) {
      vector<float> weightsTransposed(desc->weights.size());
      for(int y = 0; y < convYSize; y++) {
        for(int x = 0; x < convXSize; x++) {
          for(int ic = 0; ic < inChannels; ic++) {
            for(int oc = 0; oc < outChannels; oc++) {
              weightsTransposed[((oc*convYSize + y)*convXSize + x)*inChannels + ic] =
                desc->weights[((oc*inChannels + ic)*convYSize + y)*convXSize + x];
            }
          }
        }
      }
      filterBuf = mallocAndCopyToDeviceMaybeShared(
        name,
        [&](void*& b){ CudaUtils::mallocAndCopyToDevice(name,weightsTransposed,b,useFP16); },
        desc, SharedWeightsKind::CONV_FILTER, useFP16, cudaHandles->shareModelWeights);
    }
    else
      filterBuf = mallocAndCopyToDeviceMaybeShared(
        name,
        [&](void*& b){ CudaUtils::mallocAndCopyToDevice(name,desc->weights,b,useFP16); },
        desc, SharedWeightsKind::CONV_FILTER, useFP16, cudaHandles->shareModelWeights);
  }

  size_t requiredWorkspaceBytes(
    CudaHandles* cudaHandles,
    int batchSize
  ) const {
    if(use1x1Matmul)
      return 0;
    size_t workspaceBytes = 0;
#if CUDNN_MAJOR >= 8
    CUDNN_ERR(name.c_str(),cudnnGetConvolutionForwardWorkspaceSize(
      cudaHandles->cudnn,
      inputDescriptors[batchSize],
      filterDescriptor,
      convolutionDescriptor,
      outputDescriptors[batchSize],
      (*convolutionAlgorithms)[batchSize].algo,
      &workspaceBytes
    ));
#else
    CUDNN_ERR(name.c_str(),cudnnGetConvolutionForwardWorkspaceSize(
      cudaHandles->cudnn,
      inputDescriptors[batchSize],
      filterDescriptor,
      convolutionDescriptor,
      outputDescriptors[batchSize],
      (*convolutionAlgorithms)[batchSize],
      &workspaceBytes
    ));
#endif
    return workspaceBytes;
  }

  void apply(
    CudaHandles* cudaHandles,
    ScratchBuffers* scratch,
    int batchSize,
    bool accumulate,
    void* inputBuf,
    void* outputBuf,
    void* workspaceBuf,
    size_t workspaceBytes
  ) const {
    //Unused here, but the ROCm backend's version of this function needs it to emulate accumulate.
    (void)scratch;
    if(use1x1Matmul) {
      // out[outC, tokens] = W[outC, inC] x in[inC, tokens]
      // where tokens = batchSize * spatial. NHWC buffers are [tokens, C] row-major = [C, tokens] column-major
      // matching cuBLAS's expectation. Same as MatMulLayer.
      int tokens = batchSize * matmulSpatialSize;
      if(!usingFP16) {
        const float alpha = 1.0f;
        const float beta = accumulate ? 1.0f : 0.0f;
        CUBLAS_ERR(name.c_str(),cublasSgemm(
          cudaHandles->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
          outChannels, tokens, inChannels,
          &alpha, (const float*)matmulWeightBuf.buf, outChannels,
          (const float*)inputBuf, inChannels,
          &beta, (float*)outputBuf, outChannels));
      }
      else {
        const half alpha = __float2half(1.0f);
        const half beta = __float2half(accumulate ? 1.0f : 0.0f);
        CUBLAS_ERR(name.c_str(),cublasHgemm(
          cudaHandles->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
          outChannels, tokens, inChannels,
          &alpha, (const half*)matmulWeightBuf.buf, outChannels,
          (const half*)inputBuf, inChannels,
          &beta, (half*)outputBuf, outChannels));
      }
      return;
    }
    const float alpha = 1.0f;
    const float beta = accumulate ? 1.0f : 0.0f;
#if CUDNN_MAJOR >= 8
    CUDNN_ERR(name.c_str(),cudnnConvolutionForward(
      cudaHandles->cudnn,
      &alpha,
      inputDescriptors[batchSize],
      inputBuf,
      filterDescriptor,
      filterBuf.buf,
      convolutionDescriptor,
      (*convolutionAlgorithms)[batchSize].algo,
      workspaceBuf,
      workspaceBytes,
      &beta,
      outputDescriptors[batchSize],
      outputBuf
    ));
#else
    CUDNN_ERR(name.c_str(),cudnnConvolutionForward(
      cudaHandles->cudnn,
      &alpha,
      inputDescriptors[batchSize],
      inputBuf,
      filterDescriptor,
      filterBuf.buf,
      convolutionDescriptor,
      (*convolutionAlgorithms)[batchSize],
      workspaceBuf,
      workspaceBytes,
      &beta,
      outputDescriptors[batchSize],
      outputBuf
    ));
#endif
  }

};
#else  // KATAGO_GPU_HIP
struct ConvLayer {
  const string name;
  const int inChannels;
  const int outChannels;
  const int nnXLen;
  const int nnYLen;
  const int maxBatchSize;
  const bool usingFP16;
  ByBatchSizeView<miopenTensorDescriptor_t> inputDescriptors;
  ByBatchSizeView<miopenTensorDescriptor_t> outputDescriptors;
  OwnedDesc<miopenTensorDescriptor_t, miopenDestroyTensorDescriptor> filterDescriptor;
  OwnedDesc<miopenConvolutionDescriptor_t, miopenDestroyConvolutionDescriptor> convolutionDescriptor;
  std::unique_ptr<ByBatchSize<miopenConvSolution_t>> convolutionAlgorithms; //array of one for each batch size
  SharedDeviceBuf filterBuf;
  // A 1x1 conv is a matmul. When use1x1Matmul is set it runs as a hipBLAS GEMM over
  // batch*spatial tokens and no MIOpen objects are built. matmulWeightBuf is [inC, outC]
  // row-major, which hipBLAS reads as column-major [outC, inC].
  bool use1x1Matmul;
  int matmulSpatialSize;
  SharedDeviceBuf matmulWeightBuf;
  // With use1x1Matmul in FP16 when the fused GEMM kernels are enabled, also the desc weights
  // unchanged, [outC, inC] (out-major), for the fused GEMM kernels via rocmTokenGemmFusedOrHipblas, which
  // falls back to hipBLAS on matmulWeightBuf where that is faster.
  SharedDeviceBuf matmulWeightOutMajorBuf;
  // Set when MIOpen's only NHWC solution for this conv is its naive fallback. The conv is then
  // re-expressed as NCHW at runtime, transposing the input and output around it.
  bool useNchwFallback;
  ByBatchSizeView<miopenTensorDescriptor_t> nchwInputDescriptors;
  ByBatchSizeView<miopenTensorDescriptor_t> nchwOutputDescriptors;
  OwnedDesc<miopenTensorDescriptor_t, miopenDestroyTensorDescriptor> nchwFilterDescriptor;
  OwnedDesc<miopenConvolutionDescriptor_t, miopenDestroyConvolutionDescriptor> nchwConvolutionDescriptor;
  std::unique_ptr<ByBatchSize<miopenConvSolution_t>> nchwConvolutionAlgorithms;
  // Unshared: the registry keys on the descriptor address, which filterBuf already uses, and
  // both filters exist at once.
  SharedDeviceBuf nchwFilterBuf;

  ConvLayer() = delete;
  ConvLayer(const ConvLayer&) = delete;
  ConvLayer& operator=(const ConvLayer&) = delete;

  ConvLayer(
    CudaHandles* cudaHandles,
    CudnnManager* manager,
    const ConvLayerDesc* desc,
    bool useFP16,
    bool useNHWC
  ) : ConvLayer(cudaHandles, manager, desc, useFP16, useNHWC, useNHWC)
  {}

  ConvLayer(
    CudaHandles* cudaHandles,
    CudnnManager* manager,
    const ConvLayerDesc* desc,
    bool useFP16,
    bool useNHWCIn,
    bool useNHWCOut
  ) :
    name(desc->name),
    inChannels(desc->inChannels),
    outChannels(desc->outChannels),
    nnXLen(manager->nnXLen),
    nnYLen(manager->nnYLen),
    maxBatchSize(manager->maxBatchSize),
    usingFP16(useFP16)
  {
    int convYSize = desc->convYSize;
    int convXSize = desc->convXSize;
    int dilationY = desc->dilationY;
    int dilationX = desc->dilationX;

    testAssert(convXSize % 2 == 1);
    testAssert(convYSize % 2 == 1);

    use1x1Matmul = false;
    useNchwFallback = false;
    // NHWC only, since the GEMM assumes channels are contiguous per position.
    if(convXSize == 1 && convYSize == 1 && useNHWCIn && useNHWCOut) {
      enabled_t mode = cudaHandles->use1x1MatmulMode;
      use1x1Matmul = (mode == enabled_t::True) || (mode == enabled_t::Auto);
    }
    matmulSpatialSize = use1x1Matmul ? (manager->nnYLen * manager->nnXLen) : 0;

    if(use1x1Matmul) {
      // Desc weights are [outC, inC], but hipBLAS wants column-major, which is [inC, outC] here.
      vector<float> wT((size_t)inChannels * outChannels);
      for(int oc = 0; oc < outChannels; oc++)
        for(int ic = 0; ic < inChannels; ic++)
          wT[(size_t)oc + (size_t)ic * outChannels] = desc->weights[(size_t)oc * inChannels + ic];
      // Keying on desc is safe despite filterBuf using the same key, since this path builds
      // no filter.
      matmulWeightBuf = mallocAndCopyToDeviceMaybeShared(
        name + ":matmulW",
        [&](void*& b){ CudaUtils::mallocAndCopyToDevice(name + ":matmulW",wT,b,useFP16); },
        desc, SharedWeightsKind::CONV_1X1_MATMUL, useFP16, cudaHandles->shareModelWeights);
      if(useFP16 && cudaHandles->fusedGemmEnabled && inChannels % 8 == 0 && outChannels % 8 == 0) {
        matmulWeightOutMajorBuf = mallocAndCopyToDeviceMaybeShared(
          name + ":matmulWOutMajor",
          [&](void*& b){ CudaUtils::mallocAndCopyToDevice(name + ":matmulWOutMajor",desc->weights,b,useFP16); },
          desc, SharedWeightsKind::CONV_1X1_OUT_MAJOR, useFP16, cudaHandles->shareModelWeights);
      }
      if(!cudaHandles->loggedUsing1x1Matmul) {
        cudaHandles->loggedUsing1x1Matmul = true;
        if(cudaHandles->logger != NULL)
          cudaHandles->logger->write(KATAGO_GPU_BACKEND_NAME " backend: running 1x1 NHWC convolutions as a GEMM");
      }
      return;
    }

    inputDescriptors = manager->getTensorDesc4DByBatchSize(inChannels,useFP16,useNHWCIn);
    outputDescriptors = manager->getTensorDesc4DByBatchSize(outChannels,useFP16,useNHWCOut);

    bool filterNHWC = useNHWCOut && dilationY == 1 && dilationX == 1;

    bool anyNaive = buildMiopenConvPath(
      cudaHandles, name, desc, useFP16, filterNHWC, maxBatchSize, desc,
      inputDescriptors, outputDescriptors, filterDescriptor, convolutionDescriptor,
      convolutionAlgorithms, filterBuf);

    // On some architectures MIOpen's NHWC coverage drops all the way to its naive fallback for a
    // layer. Its NCHW coverage is much better, so re-express the conv there instead and pay a
    // transpose on either side.
    if(anyNaive && useNHWCIn && useNHWCOut) {
      string convDescStr = Global::intToString(inChannels) + "->" + Global::intToString(outChannels) +
        " " + Global::intToString(convYSize) + "x" + Global::intToString(convXSize);
      nchwInputDescriptors = manager->getTensorDesc4DByBatchSize(inChannels,useFP16,false);
      nchwOutputDescriptors = manager->getTensorDesc4DByBatchSize(outChannels,useFP16,false);
      bool nchwNaive = buildMiopenConvPath(
        cudaHandles, name + ":nchw", desc, useFP16, false, maxBatchSize, NULL,
        nchwInputDescriptors, nchwOutputDescriptors, nchwFilterDescriptor, nchwConvolutionDescriptor,
        nchwConvolutionAlgorithms, nchwFilterBuf);
      if(!nchwNaive) {
        useNchwFallback = true;
        if(cudaHandles->logger != NULL)
          cudaHandles->logger->write(
            "ROCm backend: MIOpen offers only its naive direct-conv fallback for NHWC conv layer '" +
            name + "' (" + convDescStr + "); re-expressing it as NCHW with per-call transposes instead");
      }
      else if(cudaHandles->logger != NULL)
        cudaHandles->logger->write(
          "ROCm backend: WARNING: MIOpen offers only its naive direct-conv fallback for NHWC conv layer '" +
          name + "' (" + convDescStr + "), and the NCHW alternative is naive too - expect reduced conv performance");
    }
    else if(anyNaive && cudaHandles->logger != NULL)
      cudaHandles->logger->write(
        "ROCm backend: WARNING: MIOpen offers only its naive direct-conv fallback for conv layer '" +
        name + "' - expect reduced conv performance");
  }

  // Builds the MIOpen objects and the filter for one layout choice of this conv, and compiles the
  // chosen solution for every batch size. Returns whether any of those solutions is MIOpen's naive
  // fallback. shareKey may be NULL to keep the filter unshared, which the NCHW call must do: the
  // two filters hold different bytes and the registry keys on the descriptor address.
  static bool buildMiopenConvPath(
    CudaHandles* cudaHandles,
    const string& name,
    const ConvLayerDesc* desc,
    bool useFP16,
    bool filterNHWC,
    int maxBatchSize,
    const void* shareKey,
    ByBatchSizeView<miopenTensorDescriptor_t>& inputDescriptors,
    ByBatchSizeView<miopenTensorDescriptor_t>& outputDescriptors,
    OwnedDesc<miopenTensorDescriptor_t, miopenDestroyTensorDescriptor>& filterDescriptor,
    OwnedDesc<miopenConvolutionDescriptor_t, miopenDestroyConvolutionDescriptor>& convolutionDescriptor,
    std::unique_ptr<ByBatchSize<miopenConvSolution_t>>& convolutionAlgorithms,
    SharedDeviceBuf& filterBuf
  ) {
    int convYSize = desc->convYSize;
    int convXSize = desc->convXSize;
    int dilationY = desc->dilationY;
    int dilationX = desc->dilationX;
    int paddingX = (convXSize / 2) * dilationX;
    int paddingY = (convYSize / 2) * dilationY;
    int inChannels = desc->inChannels;
    int outChannels = desc->outChannels;

    CUDNN_ERR(name.c_str(),miopenCreateTensorDescriptor(&filterDescriptor.desc));
    if(filterNHWC) {
      int lens[4] = {outChannels, inChannels, convYSize, convXSize};
      CUDNN_ERR(name.c_str(),miopenSetNdTensorDescriptorWithLayout(
        filterDescriptor,
        (useFP16 ? miopenHalf : miopenFloat),
        miopenTensorNHWC,
        lens,
        4
      ));
    }
    else {
      CUDNN_ERR(name.c_str(),miopenSet4dTensorDescriptor(
        filterDescriptor,
        (useFP16 ? miopenHalf : miopenFloat),
        outChannels,
        inChannels,
        convYSize,
        convXSize
      ));
    }

    int yStride = 1;
    int xStride = 1;


    CUDNN_ERR(name.c_str(),miopenCreateConvolutionDescriptor(&convolutionDescriptor.desc));
    CUDNN_ERR(name.c_str(),miopenInitConvolutionDescriptor(
      convolutionDescriptor,
      miopenConvolution,
      paddingY,
      paddingX,
      yStride,
      xStride,
      dilationY,
      dilationX
    ));
    if(useFP16) {
      int alt = 1; // Nonzero enables MIOpen's alternate FP16 implementation on MI200-series and newer GPUs.
      CUDNN_ERR(name.c_str(),miopenSetConvolutionAttribute(convolutionDescriptor,MIOPEN_CONVOLUTION_ATTRIB_FP16_ALT_IMPL,alt));
    }

    convolutionAlgorithms = std::make_unique<ByBatchSize<miopenConvSolution_t>>(maxBatchSize);

    bool anyNaive = false;
    for(int batchSize = 1; batchSize <= maxBatchSize; batchSize++) {
      const miopenTensorDescriptor_t& inputDescriptor = inputDescriptors[batchSize];
      const miopenTensorDescriptor_t& outputDescriptor = outputDescriptors[batchSize];
      // MIOpen's solution queries and kernel compiles go through process-global find/perf
      // databases and kernel caches, see gpuLibraryPlanningMutex.
      std::lock_guard<std::mutex> planningLock(gpuLibraryPlanningMutex);
      size_t availableAlgoCount = 0;
      CUDNN_ERR(name.c_str(),miopenConvolutionForwardGetSolutionCount(
        cudaHandles->cudnn,
        filterDescriptor,
        inputDescriptor,
        convolutionDescriptor,
        outputDescriptor,
        &availableAlgoCount
      ));
      if(availableAlgoCount <= 0)
        throw StringError("miopenConvolutionForwardGetSolutionCount returned 0 algorithms?");
      std::vector<miopenConvSolution_t> solutions(availableAlgoCount);
      size_t returnedAlgoCount = 0;
      CUDNN_ERR(name.c_str(),miopenConvolutionForwardGetSolution(
          cudaHandles->cudnn,
          filterDescriptor,
          inputDescriptor,
          convolutionDescriptor,
          outputDescriptor,
          availableAlgoCount,
          &returnedAlgoCount,
          solutions.data()
        ));
      if(returnedAlgoCount <= 0)
        throw StringError("miopenConvolutionForwardGetSolution returned no algorithms?");
      (*convolutionAlgorithms)[batchSize] = solutions[0];
      // MIOpen stamps its naive fallback with a sentinel time of 1000ms so that it sorts last.
      // Do not also test the solver id: ids are not stable across MIOpen versions, and one that
      // names the naive solver in one version names an implicit-GEMM solver in another, which
      // would reroute a well-served layer through the transposes. The algorithm check stops a
      // genuinely slow estimate from a real solver tripping this.
      if(solutions[0].time >= 999.0f && solutions[0].algorithm == miopenConvolutionAlgoDirect)
        anyNaive = true;
      CUDNN_ERR(name.c_str(),miopenConvolutionForwardCompileSolution(
        cudaHandles->cudnn,
        filterDescriptor,
        inputDescriptor,
        convolutionDescriptor,
        outputDescriptor,
        (*convolutionAlgorithms)[batchSize].solution_id
      ));
    }

    testAssert(desc->weights.size() == convYSize * convXSize * inChannels * outChannels);

    if(filterNHWC) {
      vector<float> weightsTransposed(desc->weights.size());
      for(int y = 0; y < convYSize; y++) {
        for(int x = 0; x < convXSize; x++) {
          for(int ic = 0; ic < inChannels; ic++) {
            for(int oc = 0; oc < outChannels; oc++) {
              weightsTransposed[((oc*convYSize + y)*convXSize + x)*inChannels + ic] =
                desc->weights[((oc*inChannels + ic)*convYSize + y)*convXSize + x];
            }
          }
        }
      }
      filterBuf = mallocAndCopyToDeviceMaybeShared(
        name,
        [&](void*& b){ CudaUtils::mallocAndCopyToDevice(name,weightsTransposed,b,useFP16); },
        shareKey, SharedWeightsKind::CONV_FILTER, useFP16, cudaHandles->shareModelWeights);
    }
    else
      filterBuf = mallocAndCopyToDeviceMaybeShared(
        name,
        [&](void*& b){ CudaUtils::mallocAndCopyToDevice(name,desc->weights,b,useFP16); },
        shareKey, SharedWeightsKind::CONV_FILTER, useFP16, cudaHandles->shareModelWeights);

    return anyNaive;
  }

  size_t requiredWorkspaceBytes(
    CudaHandles* cudaHandles,
    int batchSize
  ) const {
    if(use1x1Matmul)
      return 0;
    if(useNchwFallback) {
      size_t workspaceBytes = 0;
      CUDNN_ERR(name.c_str(),miopenConvolutionForwardGetSolutionWorkspaceSize(
        cudaHandles->cudnn,
        nchwFilterDescriptor,
        nchwInputDescriptors[batchSize],
        nchwConvolutionDescriptor,
        nchwOutputDescriptors[batchSize],
        (*nchwConvolutionAlgorithms)[batchSize].solution_id,
        &workspaceBytes
      ));
      return workspaceBytes;
    }
    size_t workspaceBytes = 0;
    CUDNN_ERR(name.c_str(),miopenConvolutionForwardGetSolutionWorkspaceSize(
      cudaHandles->cudnn,
      filterDescriptor,
      inputDescriptors[batchSize],
      convolutionDescriptor,
      outputDescriptors[batchSize],
      (*convolutionAlgorithms)[batchSize].solution_id,
      &workspaceBytes
    ));
    return workspaceBytes;
  }

  // Whether applyAddNormAct runs: the 1x1 GEMM path in FP16 with the fused GEMM kernels' weights.
  bool canApplyAddNormAct() const {
    return use1x1Matmul && usingFP16 && matmulWeightOutMajorBuf.buf != nullptr;
  }
  // out += conv1x1(in), and normOut = act(out * scale + bias) * mask of the updated out, see
  // rocmTokenGemmAddNormAct.
  void applyAddNormAct(
    CudaHandles* cudaHandles,
    int batchSize,
    const void* inputBuf,
    void* outputBuf,
    const void* maskBuf,
    const void* scale,
    const void* bias,
    int activation,
    void* normOutBuf
  ) const {
    testAssert(canApplyAddNormAct());
    rocmTokenGemmAddNormAct(
      cudaHandles, name, matmulWeightOutMajorBuf.buf, matmulWeightBuf.buf, outChannels, inChannels, inputBuf, outputBuf,
      batchSize, matmulSpatialSize, maskBuf, scale, bias, activation, normOutBuf);
  }

  void apply(
    CudaHandles* cudaHandles,
    ScratchBuffers* scratch,
    int batchSize,
    bool accumulate,
    void* inputBuf,
    void* outputBuf,
    void* workspaceBuf,
    size_t workspaceBytes
  ) const {
    if(use1x1Matmul) {
      // out[outC, tokens] = W[outC, inC] x in[inC, tokens], tokens = batchSize * spatial. NHWC
      // buffers are [tokens, C] row-major, which is the [C, tokens] column-major hipBLAS wants.
      int tokens = batchSize * matmulSpatialSize;
      if(!usingFP16) {
        const float alpha = 1.0f;
        const float beta = accumulate ? 1.0f : 0.0f;
        CUBLAS_ERR(name.c_str(),cublasSgemm(
          cudaHandles->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
          outChannels, tokens, inChannels,
          &alpha, (const float*)matmulWeightBuf.buf, outChannels,
          (const float*)inputBuf, inChannels,
          &beta, (float*)outputBuf, outChannels));
      }
      else {
        auto runHipblas = [&]() {
#if defined(hipblasVersionMajor) && hipblasVersionMajor >= 2
          // FP32 compute for accuracy, as in MatMulLayer.
          const float alpha = 1.0f;
          const float beta = accumulate ? 1.0f : 0.0f;
          CUBLAS_ERR(name.c_str(),hipblasGemmEx(
            cudaHandles->cublas,
            HIPBLAS_OP_N,
            HIPBLAS_OP_N,
            outChannels,
            tokens,
            inChannels,
            &alpha,
            matmulWeightBuf.buf, HIP_R_16F, outChannels,
            inputBuf, HIP_R_16F, inChannels,
            &beta,
            outputBuf, HIP_R_16F, outChannels,
            HIPBLAS_COMPUTE_32F,
            HIPBLAS_GEMM_DEFAULT
          ));
#else
          // hipBLAS older than 2.0, below the minimum Compiling.md documents.
          const cublas_half_t* alpha = (const cublas_half_t*)scratch->oneBuf;
          const cublas_half_t* betaHalf = (const cublas_half_t*)(accumulate ? scratch->oneBuf : scratch->zeroBuf);
          CUBLAS_ERR(name.c_str(),cublasHgemm(
            cudaHandles->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            outChannels, tokens, inChannels,
            alpha, (const cublas_half_t*)matmulWeightBuf.buf, outChannels,
            (const cublas_half_t*)inputBuf, inChannels,
            betaHalf, (cublas_half_t*)outputBuf, outChannels));
#endif
        };
        if(matmulWeightOutMajorBuf.buf != nullptr)
          rocmTokenGemmFusedOrHipblas(
            cudaHandles, name, matmulWeightOutMajorBuf.buf, outChannels, inChannels,
            inputBuf, inChannels, outputBuf, outChannels, tokens, accumulate ? RocmGemmOp::ADD : RocmGemmOp::SET,
            runHipblas);
        else
          runHipblas();
      }
      return;
    }
    // miopenConvolutionForwardImmediate does NOT support alpha/beta (unlike cuDNN).
    // When accumulate=true, we need: outputBuf = conv(inputBuf) + outputBuf (residual skip
    // connection). Convolve into a scratch buffer and add that into outputBuf, so that emulating
    // accumulate costs only the add. Convolving in place instead would additionally require saving
    // outputBuf to scratch first, a full copy of the output tensor per accumulating conv.
    // The SizedBuf may be handed back to the allocator's pool before the async ops complete, but
    // any later user of the same allocation enqueues on the same stream, so this is safe - the
    // same pattern every other transient buffer in this file relies on.
    // The buffer is sized by maxBatchSize (getBufSizeXY), NOT the actual batch size: the allocator
    // pools buffers by exact byte size and retains them for the handle's lifetime, so sizing by
    // actual batch size would mint (and keep) a separate allocation for every distinct batch size
    // that ever runs.
    size_t outputElts = (size_t)batchSize * outChannels * nnXLen * nnYLen;
    if(outputElts > (size_t)TensorLimits::MAX_ELEMENTS_INT32_INDEXED)
      throw StringError(name + ": conv output element count exceeds the 32-bit index limit used by the accumulate kernel");
    std::unique_ptr<SizedBuf<void*>> accumBuf;
    void* convOutputBuf = outputBuf;
    if(accumulate) {
      accumBuf = std::make_unique<SizedBuf<void*>>(scratch->allocator, scratch->getBufSizeXY(outChannels));
      convOutputBuf = accumBuf->buf;
    }

    if(useNchwFallback) {
      // Transpose to NCHW, run the conv, transpose back. Targeting convOutputBuf keeps
      // accumulate to a single add, as on the direct path below.
      int xySize = nnXLen * nnYLen;
      SizedBuf<void*> inNchw(scratch->allocator, scratch->getBufSizeXY(inChannels));
      SizedBuf<void*> outNchw(scratch->allocator, scratch->getBufSizeXY(outChannels));
      if(usingFP16)
        customCudaCopyNHWCtoNCHW((const half*)inputBuf, (half*)inNchw.buf, batchSize, inChannels, xySize,cudaHandles->stream);
      else
        customCudaCopyNHWCtoNCHW((const float*)inputBuf, (float*)inNchw.buf, batchSize, inChannels, xySize,cudaHandles->stream);
      CUDNN_ERR(name.c_str(), miopenConvolutionForwardImmediate(
        cudaHandles->cudnn,
        nchwFilterDescriptor,
        nchwFilterBuf.buf,
        nchwInputDescriptors[batchSize],
        inNchw.buf,
        nchwConvolutionDescriptor,
        nchwOutputDescriptors[batchSize],
        outNchw.buf,
        workspaceBuf,
        workspaceBytes,
        (*nchwConvolutionAlgorithms)[batchSize].solution_id
      ));
      if(usingFP16)
        customCudaCopyNCHWtoNHWC((const half*)outNchw.buf, (half*)convOutputBuf, batchSize, outChannels, xySize,cudaHandles->stream);
      else
        customCudaCopyNCHWtoNHWC((const float*)outNchw.buf, (float*)convOutputBuf, batchSize, outChannels, xySize,cudaHandles->stream);
      if(accumulate) {
        if(usingFP16)
          customCudaAddTensorInplace((half*)outputBuf, (const half*)accumBuf->buf, (int)outputElts,cudaHandles->stream);
        else
          customCudaAddTensorInplace((float*)outputBuf, (const float*)accumBuf->buf, (int)outputElts,cudaHandles->stream);
      }
      CUDA_ERR(name.c_str(), hipPeekAtLastError());
      return;
    }

    CUDNN_ERR(name.c_str(), miopenConvolutionForwardImmediate(
      cudaHandles->cudnn,
      filterDescriptor,
      filterBuf.buf,
      inputDescriptors[batchSize],
      inputBuf,
      convolutionDescriptor,
      outputDescriptors[batchSize],
      convOutputBuf,
      workspaceBuf,
      workspaceBytes,
      (*convolutionAlgorithms)[batchSize].solution_id
    ));

    if(accumulate) {
      if(usingFP16)
        customCudaAddTensorInplace((half*)outputBuf, (const half*)accumBuf->buf, (int)outputElts,cudaHandles->stream);
      else
        customCudaAddTensorInplace((float*)outputBuf, (const float*)accumBuf->buf, (int)outputElts,cudaHandles->stream);
      CUDA_ERR(name.c_str(), hipPeekAtLastError());
    }
  }

};
#endif


//---------------------------------------------------------------------------------

struct BatchNormLayer {
  const string name;
  const int numChannels;
  const float epsilon;
  const int activation;
  const int nnXLen;
  const int nnYLen;

  const bool usingFP16;
  const bool usingNHWC;

  OwnedDeviceBuf mergedScaleBuf;
  OwnedDeviceBuf mergedBiasBuf;

  BatchNormLayer() = delete;
  BatchNormLayer(const BatchNormLayer&) = delete;
  BatchNormLayer& operator=(const BatchNormLayer&) = delete;

  BatchNormLayer(
    CudaHandles* cudaHandles,
    const BatchNormLayerDesc* desc,
    const ActivationLayerDesc* actDesc,
    int nnX,
    int nnY,
    bool useFP16,
    bool useNHWC
  ) :
    name(desc->name),
    numChannels(desc->numChannels),
    epsilon(desc->epsilon),
    activation(actDesc->activation),
    nnXLen(nnX),
    nnYLen(nnY),
    usingFP16(useFP16),
    usingNHWC(useNHWC)
  {
    (void)cudaHandles;

    testAssert(desc->mean.size() == numChannels);
    testAssert(desc->variance.size() == numChannels);
    testAssert(desc->scale.size() == numChannels);
    testAssert(desc->bias.size() == numChannels);
    testAssert(desc->mergedScale.size() == numChannels);
    testAssert(desc->mergedBias.size() == numChannels);
    CudaUtils::mallocAndCopyToDevice(name,desc->mergedScale,mergedScaleBuf.buf,useFP16);
    CudaUtils::mallocAndCopyToDevice(name,desc->mergedBias,mergedBiasBuf.buf,useFP16);
  }
  void apply(
    CudaHandles* cudaHandles,
    int batchSize,
    void* inputBuf,
    const void* maskBuf, //ok to be null
    void* outputBuf
  ) const {
    if(!usingFP16) {
      if(!usingNHWC)
        customCudaApplyCScaleBiasNCHW((const float*)inputBuf,(float*)outputBuf,(const float*)mergedScaleBuf.buf,(const float*)mergedBiasBuf.buf,
                                      (const float*)maskBuf,
                                      batchSize,numChannels,nnXLen*nnYLen,activation,cudaHandles->stream);
      else
        customCudaApplyCScaleBiasNHWC((const float*)inputBuf,(float*)outputBuf,(const float*)mergedScaleBuf.buf,(const float*)mergedBiasBuf.buf,
                                      (const float*)maskBuf,
                                      batchSize,nnXLen*nnYLen,numChannels,activation,cudaHandles->stream);
    }
    else {
      if(!usingNHWC)
        customCudaApplyCScaleBiasNCHW((const half*)inputBuf,(half*)outputBuf,(const half*)mergedScaleBuf.buf,(const half*)mergedBiasBuf.buf,
                                      (const half*)maskBuf,
                                      batchSize,numChannels,nnXLen*nnYLen,activation,cudaHandles->stream);
      else
        customCudaApplyCScaleBiasNHWC((const half*)inputBuf,(half*)outputBuf,(const half*)mergedScaleBuf.buf,(const half*)mergedBiasBuf.buf,
                                      (const half*)maskBuf,
                                      batchSize,nnXLen*nnYLen,numChannels,activation,cudaHandles->stream);
    }
    CUDA_ERR(name.c_str(),cudaPeekAtLastError());
  }

};


//---------------------------------------------------------------------------------

struct MatMulLayer {
  const string name;
  const int inChannels;
  const int outChannels;
  const bool usingFP16;
  SharedDeviceBuf matBuf;
  // ROCm only: an additional out-major ([outC][inC]) copy of the weights for the fused GEMM kernels
  // via rocmTokenGemmFusedOrHipblas. Uploaded for layers that multiply over all board positions
  // (tokenGemm) when the fused GEMM kernels are enabled. matBuf stays for hipBLAS, which wins on
  // some shapes.
  SharedDeviceBuf matBufOutMajor;

  MatMulLayer() = delete;
  MatMulLayer(const MatMulLayer&) = delete;
  MatMulLayer& operator=(const MatMulLayer&) = delete;

  // tokenGemm: this layer's apply() always multiplies over every board position of the batch
  // (transformer projections), so it is worth the fused GEMM path (ROCm only).
  MatMulLayer(
    CudaHandles* cudaHandles,
    const MatMulLayerDesc* desc,
    bool useFP16,
    bool tokenGemm = false
  ) :
    name(desc->name),
    inChannels(desc->inChannels),
    outChannels(desc->outChannels),
    usingFP16(useFP16)
  {
    if(inChannels > 0 && outChannels > 0) {
      testAssert(desc->weights.size() == inChannels * outChannels);
      matBuf = mallocAndCopyToDeviceMaybeShared(
        name,
        [&](void*& b){ CudaUtils::mallocAndCopyToDevice(name,desc->weights,b,useFP16); },
        desc, SharedWeightsKind::MATMUL, useFP16, cudaHandles->shareModelWeights);
#ifdef KATAGO_GPU_HIP
      if(tokenGemm && useFP16 && cudaHandles->fusedGemmEnabled && inChannels % 8 == 0 && outChannels % 8 == 0) {
        matBufOutMajor = mallocAndCopyToDeviceMaybeShared(
          name + ":outMajor",
          [&](void*& b){ CudaUtils::mallocAndCopyToDevice(name + ":outMajor",transposeInMajorWeights(desc->weights,inChannels,outChannels),b,useFP16); },
          desc, SharedWeightsKind::MATMUL_OUT_MAJOR, useFP16, cudaHandles->shareModelWeights);
      }
#else
      (void)tokenGemm;
#endif
    }
  }

  size_t requiredWorkspaceBytes(
    CudaHandles* cudaHandles
  ) const {
    (void)cudaHandles;
    size_t workspaceBytes = 0;
    return workspaceBytes;
  }

  //If accumulate is true, adds the matmul result into outputBuf (GEMM beta=1) instead of
  //overwriting it, letting a residual add fuse into the GEMM epilogue. ROCm FP16 only: with
  //accumulate, rowSumSqOut can receive the sums of squares of the updated output rows (see
  //TrunkRowSumSq).
  void apply(
    CudaHandles* cudaHandles,
    ScratchBuffers* scratch,
    int batchSize,
    void* inputBuf,
    void* outputBuf,
    void* workspaceBuf,
    size_t workspaceBytes,
    bool accumulate = false,
    float* rowSumSqOut = nullptr
  ) const {
    (void)workspaceBuf;
    (void)workspaceBytes;
    assert(inChannels > 0 && outChannels > 0);
    testAssert(rowSumSqOut == nullptr || accumulate);

    if(!usingFP16) {
      testAssert(rowSumSqOut == nullptr);
      const float alpha = 1.0f;
      const float beta = accumulate ? 1.0f : 0.0f;
      CUBLAS_ERR(name.c_str(),cublasSgemm(
        cudaHandles->cublas,
        CUBLAS_OP_N,
        CUBLAS_OP_N,
        outChannels,
        batchSize,
        inChannels,
        &alpha,
        (const float*)matBuf.buf,outChannels,
        (const float*)inputBuf,inChannels,
        &beta,
        (float*)outputBuf,outChannels
      ));
    }
    else {
#if defined(KATAGO_GPU_HIP) && defined(hipblasVersionMajor) && hipblasVersionMajor >= 2
      //hipblasHgemm computes in FP16, which costs real accuracy - enough that on transformer nets
      //the ROCm backend's FP16 error exceeded the backend accuracy test limits. hipblasGemmEx with
      //FP16 in/out and FP32 compute fixes that and costs nothing in speed. alpha/beta must match
      //the compute type, so they are plain host floats here rather than the half zeroBuf/oneBuf
      //the CUDA path uses.
      auto runHipblas = [&]() {
        const float alpha = 1.0f;
        const float beta = accumulate ? 1.0f : 0.0f;
        CUBLAS_ERR(name.c_str(),hipblasGemmEx(
          cudaHandles->cublas,
          HIPBLAS_OP_N,
          HIPBLAS_OP_N,
          outChannels,
          batchSize,
          inChannels,
          &alpha,
          matBuf.buf, HIP_R_16F, outChannels,
          inputBuf, HIP_R_16F, inChannels,
          &beta,
          outputBuf, HIP_R_16F, outChannels,
          HIPBLAS_COMPUTE_32F,
          HIPBLAS_GEMM_DEFAULT
        ));
      };
      auto runHipblasAndRowSumSq = [&]() {
        runHipblas();
        if(rowSumSqOut != nullptr)
          rocmRowSumSq((const half*)outputBuf, rowSumSqOut, batchSize, outChannels, cudaHandles->stream);
      };
      if(matBufOutMajor.buf != nullptr && rowSumSqOut != nullptr) {
        RocmGemmEpilogueParams params;
        params.rowSumSqOut = rowSumSqOut;
        rocmTokenGemmFusedOrHipblas(
          cudaHandles, name, matBufOutMajor.buf, outChannels, inChannels,
          inputBuf, inChannels, outputBuf, outChannels, batchSize, RocmGemmOp::ADD_ROWSS, runHipblasAndRowSumSq,
          &params);
      }
      else if(matBufOutMajor.buf != nullptr)
        rocmTokenGemmFusedOrHipblas(
          cudaHandles, name, matBufOutMajor.buf, outChannels, inChannels,
          inputBuf, inChannels, outputBuf, outChannels, batchSize, accumulate ? RocmGemmOp::ADD : RocmGemmOp::SET,
          runHipblas);
      else
        runHipblasAndRowSumSq();
#else
      //CUDA, or hipBLAS older than 2.0 (below ROCm 6.0, itself below the minimum Compiling.md
      //documents). There hipblasGemmEx has no spelling that takes hipblasComputeType_t at all, so
      //keep the FP16-compute path: correct, just less accurate and slower.
      testAssert(rowSumSqOut == nullptr);
      const cublas_half_t* alpha = (const cublas_half_t*)scratch->oneBuf;
      const cublas_half_t* beta = (const cublas_half_t*)(accumulate ? scratch->oneBuf : scratch->zeroBuf);
      CUBLAS_ERR(name.c_str(),cublasHgemm(
        cudaHandles->cublas,
        CUBLAS_OP_N,
        CUBLAS_OP_N,
        outChannels,
        batchSize,
        inChannels,
        alpha,
        (const cublas_half_t*)matBuf.buf,outChannels,
        (const cublas_half_t*)inputBuf,inChannels,
        beta,
        (cublas_half_t*)outputBuf,outChannels
      ));
#endif
    }

  }

#ifdef KATAGO_GPU_HIP
  // Whether applyAddNormAct runs: FP16 with the fused GEMM kernels' weights.
  bool canApplyAddNormAct() const {
    return usingFP16 && matBufOutMajor.buf != nullptr;
  }
  // output += input * W over batchSize * xySize tokens, and normOut = act(output * scale + bias) * mask
  // of the updated output, see rocmTokenGemmAddNormAct.
  void applyAddNormAct(
    CudaHandles* cudaHandles,
    int batchSize,
    int xySize,
    const void* inputBuf,
    void* outputBuf,
    const void* maskBuf,
    const void* scale,
    const void* bias,
    int activation,
    void* normOutBuf
  ) const {
    testAssert(canApplyAddNormAct());
    rocmTokenGemmAddNormAct(
      cudaHandles, name, matBufOutMajor.buf, matBuf.buf, outChannels, inChannels, inputBuf, outputBuf,
      batchSize, xySize, maskBuf, scale, bias, activation, normOutBuf);
  }
#endif

};

//---------------------------------------------------------------------------------

//Run `count` GEMMs that share one input (B stride 0) over weight matrices packed contiguously
//in device memory, writing the outputs at a fixed stride, each output row at outputLd elements.
//Used to batch the Q/K/V projections and the FFN linear+gate projections of transformer blocks
//into single GEMM calls: outputs one after another (outputStrideElts a whole output, outputLd =
//outChannels), or interleaved per row (outputStrideElts = outChannels, outputLd = count *
//outChannels). Precision behavior matches MatMulLayer::apply.
static void applySharedInputStridedMatMuls(
  CudaHandles* cudaHandles,
  ScratchBuffers* scratch,
  bool usingFP16,
  const string& name,
  int outChannels,
  int batchSize,
  int inChannels,
  const void* packedWeights,
  const void* inputBuf,
  void* outputBuf,
  long long outputStrideElts,
  int outputLd,
  int count
) {
  const long long weightStrideElts = (long long)inChannels * outChannels;
  if(!usingFP16) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    CUBLAS_ERR(name.c_str(),cublasSgemmStridedBatched(
      cudaHandles->cublas,
      CUBLAS_OP_N,
      CUBLAS_OP_N,
      outChannels,
      batchSize,
      inChannels,
      &alpha,
      (const float*)packedWeights, outChannels, weightStrideElts,
      (const float*)inputBuf, inChannels, 0LL,
      &beta,
      (float*)outputBuf, outputLd, outputStrideElts,
      count
    ));
  }
  else {
#if defined(KATAGO_GPU_HIP) && defined(hipblasVersionMajor) && hipblasVersionMajor >= 2
    //FP32 compute for accuracy, same reasoning as in MatMulLayer::apply.
    const float alpha = 1.0f;
    const float beta = 0.0f;
    CUBLAS_ERR(name.c_str(),hipblasGemmStridedBatchedEx(
      cudaHandles->cublas,
      HIPBLAS_OP_N,
      HIPBLAS_OP_N,
      outChannels,
      batchSize,
      inChannels,
      &alpha,
      packedWeights, HIP_R_16F, outChannels, weightStrideElts,
      inputBuf, HIP_R_16F, inChannels, 0LL,
      &beta,
      outputBuf, HIP_R_16F, outputLd, outputStrideElts,
      count,
      HIPBLAS_COMPUTE_32F,
      HIPBLAS_GEMM_DEFAULT
    ));
#else
    const cublas_half_t* alpha = (const cublas_half_t*)scratch->oneBuf;
    const cublas_half_t* beta = (const cublas_half_t*)scratch->zeroBuf;
    CUBLAS_ERR(name.c_str(),cublasHgemmStridedBatched(
      cudaHandles->cublas,
      CUBLAS_OP_N,
      CUBLAS_OP_N,
      outChannels,
      batchSize,
      inChannels,
      alpha,
      (const cublas_half_t*)packedWeights, outChannels, weightStrideElts,
      (const cublas_half_t*)inputBuf, inChannels, 0LL,
      beta,
      (cublas_half_t*)outputBuf, outputLd, outputStrideElts,
      count
    ));
#endif
  }
}

//---------------------------------------------------------------------------------

struct MatBiasLayer {
  const string name;
  const int numChannels;
  const bool usingFP16;
  const int activation;

  OwnedDeviceBuf biasBuf;

  MatBiasLayer() = delete;
  MatBiasLayer(const MatBiasLayer&) = delete;
  MatBiasLayer& operator=(const MatBiasLayer&) = delete;

  MatBiasLayer(
    CudaHandles* cudaHandles,
    const MatBiasLayerDesc* desc,
    bool useFP16,
    int activation_
  ) :
    name(desc->name),
    numChannels(desc->numChannels),
    usingFP16(useFP16),
    activation(activation_)
  {
    (void)cudaHandles;
    if(numChannels > 0) {
      testAssert(desc->weights.size() == numChannels);
      CudaUtils::mallocAndCopyToDevice(name,desc->weights,biasBuf.buf,useFP16);
    }
  }

  void apply(
    CudaHandles* cudaHandles,
    int batchSize,
    void* matBuf
  ) const {
    assert(numChannels > 0);
    if(!usingFP16) {
      customCudaAddCBiasInplaceNC((float*)matBuf,(const float*)biasBuf.buf,batchSize,numChannels,activation,cudaHandles->stream);
      CUDA_ERR(name.c_str(),cudaPeekAtLastError());
    }
    else {
      customCudaAddCBiasInplaceNC((half*)matBuf,(const half*)biasBuf.buf,batchSize,numChannels,activation,cudaHandles->stream);
      CUDA_ERR(name.c_str(),cudaPeekAtLastError());
    }
  }

};

//---------------------------------------------------------------------------------

struct NormActConv {
  const BatchNormLayer norm;
  const ConvLayer conv;

  const int inChannels;
  const int outChannels;
  const int nnXLen;
  const int nnYLen;
  const bool usingFP16;
  const bool usingNHWC;

  NormActConv() = delete;
  NormActConv(const NormActConv&) = delete;
  NormActConv& operator=(const NormActConv&) = delete;

  NormActConv(
    CudaHandles* cudaHandles,
    CudnnManager* manager,
    const BatchNormLayerDesc* normDesc,
    const ActivationLayerDesc* actDesc,
    const ConvLayerDesc* convDesc,
    int nnX,
    int nnY,
    bool useFP16,
    bool useNHWC
  ): norm(cudaHandles,normDesc,actDesc,nnX,nnY,useFP16,useNHWC),
     conv(cudaHandles,manager,convDesc,useFP16,useNHWC),
     inChannels(norm.numChannels),
     outChannels(conv.outChannels),
     nnXLen(nnX),
     nnYLen(nnY),
     usingFP16(useFP16),
     usingNHWC(useNHWC)
  {
    testAssert(norm.numChannels == conv.inChannels);
  }

  ~NormActConv()
  {}

  size_t requiredWorkspaceBytes(
    CudaHandles* cudaHandles,
    int batchSize
  ) const {
    size_t bytes = 0;
    size_t b;
    b = conv.requiredWorkspaceBytes(cudaHandles,batchSize);
    bytes = std::max(bytes,b);
    return bytes;
  }

  void apply(
    CudaHandles* cudaHandles,
    ScratchBuffers* scratch,
    int batchSize,
    bool accumulate,
    void* inBuf,
    void* inScratchBuf,
    void* outBuf,
    void* maskBuf,
    void* workspaceBuf,
    size_t workspaceBytes
  ) const {
    norm.apply(cudaHandles,batchSize,inBuf,maskBuf,inScratchBuf);
#ifdef DEBUG_INTERMEDIATE_VALUES
    CudaUtils::debugPrint3D(string("AFTER NORM "), inScratchBuf, batchSize, inChannels, nnXLen*nnYLen, usingNHWC, usingFP16);
#endif
    conv.apply(cudaHandles,scratch,batchSize,accumulate,inScratchBuf,outBuf,workspaceBuf,workspaceBytes);
  }

};


//---------------------------------------------------------------------------------

struct ResidualBlock {
  const string name;
  const NormActConv normActConv1;
  const NormActConv normActConv2;

  ResidualBlock() = delete;
  ResidualBlock(const ResidualBlock&) = delete;
  ResidualBlock& operator=(const ResidualBlock&) = delete;

  ResidualBlock(
    CudaHandles* cudaHandles,
    CudnnManager* manager,
    const ResidualBlockDesc* desc,
    int nnX,
    int nnY,
    bool useFP16,
    bool useNHWC
  ): name(desc->name),
     normActConv1(cudaHandles,manager,&desc->preBN,&desc->preActivation,&desc->regularConv,nnX,nnY,useFP16,useNHWC),
     normActConv2(cudaHandles,manager,&desc->midBN,&desc->midActivation,&desc->finalConv,nnX,nnY,useFP16,useNHWC)
  {
  }

  ~ResidualBlock()
  {}

  size_t requiredWorkspaceBytes(
    CudaHandles* cudaHandles,
    int batchSize
  ) const {
    size_t bytes = 0;
    size_t b;
    b = normActConv1.requiredWorkspaceBytes(cudaHandles,batchSize);
    bytes = std::max(bytes,b);
    b = normActConv2.requiredWorkspaceBytes(cudaHandles,batchSize);
    bytes = std::max(bytes,b);
    return bytes;
  }

  void apply(
    CudaHandles* cudaHandles,
    ScratchBuffers* scratch,
    int batchSize,
    void* trunkBuf,
    void* trunkScratchBuf,
    void* maskBuf,
    void* workspaceBuf,
    size_t workspaceBytes
  ) const {
    SizedBuf<void*> midIn(scratch->allocator, scratch->getBufSizeXY(normActConv1.outChannels));
    SizedBuf<void*> midScratch(scratch->allocator, scratch->getBufSizeXY(normActConv1.outChannels));
    normActConv1.apply(cudaHandles,scratch,batchSize,false,trunkBuf,trunkScratchBuf,midIn.buf,maskBuf,workspaceBuf,workspaceBytes);
    normActConv2.apply(cudaHandles,scratch,batchSize,true,midIn.buf,midScratch.buf,trunkBuf,maskBuf,workspaceBuf,workspaceBytes);
  }

};


//----------------------------------------------------------------------------


struct GlobalPoolingResidualBlock {
  const string name;
  const BatchNormLayer preBN;
  const ConvLayer regularConv;
  const ConvLayer gpoolConv;
  const BatchNormLayer gpoolBN;
  const MatMulLayer gpoolToBiasMul;
  const NormActConv normActConv2;

  const int nnXLen;
  const int nnYLen;
  const int regularChannels;
  const int gpoolChannels;
  const bool usingFP16;
  const bool usingNHWC;

  GlobalPoolingResidualBlock() = delete;
  GlobalPoolingResidualBlock(const GlobalPoolingResidualBlock&) = delete;
  GlobalPoolingResidualBlock& operator=(const GlobalPoolingResidualBlock&) = delete;

  GlobalPoolingResidualBlock(
    CudaHandles* cudaHandles,
    CudnnManager* manager,
    const GlobalPoolingResidualBlockDesc* desc,
    int nnX,
    int nnY,
    bool useFP16,
    bool useNHWC
  ): name(desc->name),
     preBN(cudaHandles,&desc->preBN,&desc->preActivation,nnX,nnY,useFP16,useNHWC),
     regularConv(cudaHandles,manager,&desc->regularConv,useFP16,useNHWC),
     gpoolConv(cudaHandles,manager,&desc->gpoolConv,useFP16,useNHWC),
     gpoolBN(cudaHandles,&desc->gpoolBN,&desc->gpoolActivation,nnX,nnY,useFP16,useNHWC),
     gpoolToBiasMul(cudaHandles,&desc->gpoolToBiasMul,useFP16),
     normActConv2(cudaHandles,manager,&desc->midBN,&desc->midActivation,&desc->finalConv,nnX,nnY,useFP16,useNHWC),
     nnXLen(nnX),
     nnYLen(nnY),
     regularChannels(desc->regularConv.outChannels),
     gpoolChannels(desc->gpoolConv.outChannels),
     usingFP16(useFP16),
     usingNHWC(useNHWC)
  {
  }

  ~GlobalPoolingResidualBlock() {
  }

  size_t requiredWorkspaceBytes(
    CudaHandles* cudaHandles,
    int batchSize
  ) const {
    size_t bytes = 0;
    size_t b;
    b = regularConv.requiredWorkspaceBytes(cudaHandles,batchSize);
    bytes = std::max(bytes,b);
    b = gpoolConv.requiredWorkspaceBytes(cudaHandles,batchSize);
    bytes = std::max(bytes,b);
    b = gpoolToBiasMul.requiredWorkspaceBytes(cudaHandles);
    bytes = std::max(bytes,b);
    b = normActConv2.requiredWorkspaceBytes(cudaHandles,batchSize);
    bytes = std::max(bytes,b);
    b = sizeof(float)*batchSize*gpoolChannels*nnXLen*nnYLen;
    bytes = std::max(bytes,b);
    return bytes;
  }

  void apply(
    CudaHandles* cudaHandles,
    ScratchBuffers* scratch,
    int batchSize,
    void* trunkBuf,
    void* trunkScratchBuf,
    void* maskBuf,
    float* maskSumBuf,
    void* workspaceBuf,
    size_t workspaceBytes
  ) const {
    SizedBuf<void*> regularOut(scratch->allocator, scratch->getBufSizeXY(regularChannels));
    SizedBuf<void*> regularScratch(scratch->allocator, scratch->getBufSizeXY(regularChannels));
    SizedBuf<void*> gpoolOut(scratch->allocator, scratch->getBufSizeXY(gpoolChannels));
    SizedBuf<void*> gpoolOut2(scratch->allocator, scratch->getBufSizeXY(gpoolChannels));
    SizedBuf<void*> gpoolConcat(scratch->allocator, scratch->getBufSize(gpoolChannels*3));
    SizedBuf<void*> gpoolBias(scratch->allocator, scratch->getBufSize(regularChannels));

    preBN.apply(cudaHandles,batchSize,trunkBuf,maskBuf,trunkScratchBuf);
    regularConv.apply(cudaHandles,scratch,batchSize,false,trunkScratchBuf,regularOut.buf,workspaceBuf,workspaceBytes);
    gpoolConv.apply(cudaHandles,scratch,batchSize,false,trunkScratchBuf,gpoolOut.buf,workspaceBuf,workspaceBytes);
    gpoolBN.apply(cudaHandles,batchSize,gpoolOut.buf,maskBuf,gpoolOut2.buf);

    if(!usingFP16) {
      if(!usingNHWC)
        customCudaPoolRowsGPoolNCHW((const float*)gpoolOut2.buf,(float*)gpoolConcat.buf,batchSize,gpoolChannels,nnXLen*nnYLen,(const float*)maskBuf,maskSumBuf,cudaHandles->stream);
      else
        customCudaPoolRowsGPoolNHWC((const float*)gpoolOut2.buf,(float*)gpoolConcat.buf,batchSize,nnXLen*nnYLen,gpoolChannels,(const float*)maskBuf,maskSumBuf,cudaHandles->stream);
    }
    else {
      if(!usingNHWC)
        customCudaPoolRowsGPoolNCHW((const half*)gpoolOut2.buf,(half*)gpoolConcat.buf,batchSize,gpoolChannels,nnXLen*nnYLen,(const half*)maskBuf,maskSumBuf,cudaHandles->stream);
      else
        customCudaPoolRowsGPoolNHWC((const half*)gpoolOut2.buf,(half*)gpoolConcat.buf,batchSize,nnXLen*nnYLen,gpoolChannels,(const half*)maskBuf,maskSumBuf,cudaHandles->stream);
    }
    CUDA_ERR(name.c_str(),cudaPeekAtLastError());

    gpoolToBiasMul.apply(cudaHandles,scratch,batchSize,gpoolConcat.buf,gpoolBias.buf,workspaceBuf,workspaceBytes);

    if(!usingFP16) {
      if(!usingNHWC)
        customCudaAddNCBiasInplaceNCHW((float*)regularOut.buf,(const float*)gpoolBias.buf,batchSize,regularChannels,nnXLen*nnYLen,cudaHandles->stream);
      else
        customCudaAddNCBiasInplaceNHWC((float*)regularOut.buf,(const float*)gpoolBias.buf,batchSize,nnXLen*nnYLen,regularChannels,cudaHandles->stream);
    }
    else {
      if(!usingNHWC)
        customCudaAddNCBiasInplaceNCHW((half*)regularOut.buf,(const half*)gpoolBias.buf,batchSize,regularChannels,nnXLen*nnYLen,cudaHandles->stream);
      else
        customCudaAddNCBiasInplaceNHWC((half*)regularOut.buf,(const half*)gpoolBias.buf,batchSize,nnXLen*nnYLen,regularChannels,cudaHandles->stream);
    }
    CUDA_ERR(name.c_str(),cudaPeekAtLastError());

    normActConv2.apply(cudaHandles,scratch,batchSize,true,regularOut.buf,regularScratch.buf,trunkBuf,maskBuf,workspaceBuf,workspaceBytes);
  }

};

//------------------------------------------------------------------------------

struct BlockStack {
#ifdef KATAGO_FASTCUDA
  // Local implementation detail. Never serialized as a model block kind.
  static constexpr int FAST_STACK_KIND = -1;
  using FastStack = std::shared_ptr<fc::Stack>;
#endif
  const int numBlocks;
  const int trunkNumChannels;
  const int nnXLen;
  const int nnYLen;
  const bool usingFP16;
  const bool usingNHWC;
  vector<pair<int,unique_ptr_void>> blocks;

  BlockStack() = delete;
  BlockStack(const BlockStack&) = delete;
  BlockStack& operator=(const BlockStack&) = delete;

  BlockStack(
    CudaHandles* cudaHandles,
    CudnnManager* manager,
    int nBlocks,
    int trunkChannels,
    const std::vector<std::pair<int, unique_ptr_void>>& descBlocks,
    int nnX,
    int nnY,
    bool useFP16,
    bool useNHWC
  );
  ~BlockStack();

  size_t requiredWorkspaceBytes(
    CudaHandles* cudaHandles,
    int batchSize
  ) const;

  void apply(
    CudaHandles* cudaHandles,
    ScratchBuffers* scratch,
    int batchSize,
    void* maskBuf,
    float* maskSumBuf,
    void* trunkBuf,
    void* trunkScratchBuf,
    void* workspaceBuf,
    size_t workspaceBytes,
    const BatchNormLayer* finalNorm = NULL,
    void* finalNormBuf = NULL
  ) const;

};

//------------------------------------------------------------------------------

struct NestedBottleneckResidualBlock {
  const string name;
  const NormActConv normActConv1;
  const BlockStack blocks;
  const NormActConv normActConv2;

  NestedBottleneckResidualBlock() = delete;
  NestedBottleneckResidualBlock(const NestedBottleneckResidualBlock&) = delete;
  NestedBottleneckResidualBlock& operator=(const NestedBottleneckResidualBlock&) = delete;

  NestedBottleneckResidualBlock(
    CudaHandles* cudaHandles,
    CudnnManager* manager,
    const NestedBottleneckResidualBlockDesc* desc,
    int nnX,
    int nnY,
    bool useFP16,
    bool useNHWC
  ): name(desc->name),
     normActConv1(cudaHandles,manager,&desc->preBN,&desc->preActivation,&desc->preConv,nnX,nnY,useFP16,useNHWC),
     blocks(cudaHandles,manager,desc->numBlocks,desc->preConv.outChannels,desc->blocks,nnX,nnY,useFP16,useNHWC),
     normActConv2(cudaHandles,manager,&desc->postBN,&desc->postActivation,&desc->postConv,nnX,nnY,useFP16,useNHWC)
  {
  }

  ~NestedBottleneckResidualBlock()
  {}

  size_t requiredWorkspaceBytes(
    CudaHandles* cudaHandles,
    int batchSize
  ) const {
    size_t bytes = 0;
    size_t b;
    b = normActConv1.requiredWorkspaceBytes(cudaHandles,batchSize);
    bytes = std::max(bytes,b);
    b = blocks.requiredWorkspaceBytes(cudaHandles,batchSize);
    bytes = std::max(bytes,b);
    b = normActConv2.requiredWorkspaceBytes(cudaHandles,batchSize);
    bytes = std::max(bytes,b);
    return bytes;
  }

  // When inputNormed is set, preBN of trunkBuf has already been computed into trunkScratchBuf.
  // With outNorm, also applies outNorm (with maskBuf) to the updated trunk into outNormBuf, fused
  // into postConv's GEMM where possible.
  void apply(
    CudaHandles* cudaHandles,
    ScratchBuffers* scratch,
    int batchSize,
    void* trunkBuf,
    void* trunkScratchBuf,
    void* maskBuf,
    float* maskSumBuf,
    void* workspaceBuf,
    size_t workspaceBytes,
    bool inputNormed = false,
    const BatchNormLayer* outNorm = NULL,
    void* outNormBuf = NULL
  ) const {
    SizedBuf<void*> mid(scratch->allocator, scratch->getBufSizeXY(normActConv1.outChannels));
    SizedBuf<void*> midScratch(scratch->allocator, scratch->getBufSizeXY(normActConv1.outChannels));
    assert(normActConv1.outChannels == normActConv2.inChannels);
    if(inputNormed) {
#ifdef DEBUG_INTERMEDIATE_VALUES
      CudaUtils::debugPrint3D(string("AFTER NORM "), trunkScratchBuf, batchSize, normActConv1.inChannels, normActConv1.nnXLen*normActConv1.nnYLen, normActConv1.usingNHWC, normActConv1.usingFP16);
#endif
      normActConv1.conv.apply(cudaHandles,scratch,batchSize,false,trunkScratchBuf,mid.buf,workspaceBuf,workspaceBytes);
    }
    else
      normActConv1.apply(cudaHandles,scratch,batchSize,false,trunkBuf,trunkScratchBuf,mid.buf,maskBuf,workspaceBuf,workspaceBytes);
    // The inner stack applies postBN to its output (into midScratch, fused into its last linear2
    // where possible), so only the postConv is left.
    blocks.apply(
      cudaHandles,
      scratch,
      batchSize,
      maskBuf,
      maskSumBuf,
      mid.buf,
      midScratch.buf,
      workspaceBuf,
      workspaceBytes,
      &normActConv2.norm,
      midScratch.buf
    );
#ifdef DEBUG_INTERMEDIATE_VALUES
    CudaUtils::debugPrint3D(string("AFTER NORM "), midScratch.buf, batchSize, normActConv2.inChannels, normActConv2.nnXLen*normActConv2.nnYLen, normActConv2.usingNHWC, normActConv2.usingFP16);
#else
#ifdef KATAGO_GPU_HIP
    if(outNorm != NULL && normActConv2.conv.canApplyAddNormAct() && outNorm->usingFP16 && outNorm->usingNHWC) {
      normActConv2.conv.applyAddNormAct(
        cudaHandles, batchSize, midScratch.buf, trunkBuf, maskBuf,
        outNorm->mergedScaleBuf.buf, outNorm->mergedBiasBuf.buf, outNorm->activation, outNormBuf);
      return;
    }
#endif
#endif
    normActConv2.conv.apply(cudaHandles,scratch,batchSize,true,midScratch.buf,trunkBuf,workspaceBuf,workspaceBytes);
    if(outNorm != NULL)
      outNorm->apply(cudaHandles,batchSize,trunkBuf,maskBuf,outNormBuf);
  }

};

//------------------------------------------------------------------------------

// ROCm, exact boards: the sums of squares of each trunk row over each 32 channels (the
// [tokens][channels / 32] layout of RocmGemmOp::ADD_ROWSS), written by the GEMM that last added
// into the trunk when the next transformer block will use them (produce), so that that block's fused
// GEMM can apply the pre-norm itself (RocmGemmEpilogueParams::rmsRowSumSq) without an RMSNorm
// kernel. valid says whether buf holds them for the current trunk: BlockStack::apply clears it before
// any other block writes the trunk, and a block that needs them while invalid computes them.
struct TrunkRowSumSq {
  float* buf = nullptr;
  bool valid = false;
  // Set by BlockStack::apply before each block: whether the next block will use the statistics (see
  // usesTrunkRowSumSq), so whether this block's last GEMM should produce them.
  bool produce = true;
};

// Lightweight RMSNorm used inside transformer blocks (weight only, no bias, no spatial modes)
struct TransformerRMSNormLayer {
  const string name;
  const int numChannels;
  const float epsilon;
  const bool usingFP16;
  OwnedDeviceBuf weightBuf;
  OwnedDeviceBuf zeroBetaBuf;

  TransformerRMSNormLayer() = delete;
  TransformerRMSNormLayer(const TransformerRMSNormLayer&) = delete;
  TransformerRMSNormLayer& operator=(const TransformerRMSNormLayer&) = delete;

  // With unitGain, normalizes without the gain, which the consumer has folded into its weights
  // (ROCm, see the foldsPreLNGain of the transformer blocks).
  TransformerRMSNormLayer(
    CudaHandles* cudaHandles,
    const TransformerRMSNormDesc* desc,
    bool useFP16,
    bool unitGain = false
  ) :
    name(desc->name),
    numChannels(desc->numChannels),
    epsilon(desc->epsilon),
    usingFP16(useFP16)
  {
    (void)cudaHandles;
    testAssert((int)desc->weight.size() == numChannels);
    if(unitGain)
      CudaUtils::mallocAndCopyToDevice(name, vector<float>(numChannels, 1.0f), weightBuf.buf, useFP16);
    else
      CudaUtils::mallocAndCopyToDevice(name, desc->weight, weightBuf.buf, useFP16);
    // Allocate a zero buffer for beta (TransformerRMSNorm has no bias)
    vector<float> zeros(numChannels, 0.0f);
    CudaUtils::mallocAndCopyToDevice(name + ":zeroBeta", zeros, zeroBetaBuf.buf, useFP16);
  }

  // Apply RMSNorm on NHWC data [N, XY, C], applying mask [N, XY] to zero padded positions.
  // Uses the RMSNormGammaBeta kernel with gamma=weight, beta=0, no activation.
  // If residualDeltaBuf is non-NULL, first performs inputBuf += residualDeltaBuf * mask in
  // place (a deferred masked residual add) fused into the same kernel. outputBuf may alias
  // residualDeltaBuf in that case.
  void apply(
    CudaHandles* cudaHandles,
    int batchSize,
    int xySize,
    void* inputBuf,
    void* outputBuf,
    const void* maskBuf,
    const void* residualDeltaBuf = NULL
  ) const {
    // RMSNormGammaBetaNHWC with gamma=weight, beta=zero, mask, identity activation.
    if(!usingFP16) {
      if(residualDeltaBuf != NULL)
        customCudaMaskedResidualAddRMSNormNHWC(
          (float*)inputBuf, (const float*)residualDeltaBuf, (float*)outputBuf,
          (const float*)weightBuf.buf, (const float*)zeroBetaBuf.buf,
          (const float*)maskBuf,
          batchSize, xySize, numChannels, epsilon, ACTIVATION_IDENTITY,cudaHandles->stream);
      else
        customCudaRMSNormGammaBetaNHWC(
          (const float*)inputBuf, (float*)outputBuf,
          (const float*)weightBuf.buf, (const float*)zeroBetaBuf.buf,
          (const float*)maskBuf,
          batchSize, xySize, numChannels, epsilon, ACTIVATION_IDENTITY,cudaHandles->stream);
    }
    else {
      if(residualDeltaBuf != NULL)
        customCudaMaskedResidualAddRMSNormNHWC(
          (half*)inputBuf, (const half*)residualDeltaBuf, (half*)outputBuf,
          (const half*)weightBuf.buf, (const half*)zeroBetaBuf.buf,
          (const half*)maskBuf,
          batchSize, xySize, numChannels, epsilon, ACTIVATION_IDENTITY,cudaHandles->stream);
      else
        customCudaRMSNormGammaBetaNHWC(
          (const half*)inputBuf, (half*)outputBuf,
          (const half*)weightBuf.buf, (const half*)zeroBetaBuf.buf,
          (const half*)maskBuf,
          batchSize, xySize, numChannels, epsilon, ACTIVATION_IDENTITY,cudaHandles->stream);
    }
    CUDA_ERR(name.c_str(), cudaPeekAtLastError());
  }
};

//------------------------------------------------------------------------------

struct RMSNormLayer {
  const string name;
  const int numChannels;
  const bool spatial;
  const int activation;
  const float epsilon;
  const int nnXLen;
  const int nnYLen;
  const bool usingFP16;
  const bool usingNHWC;

  OwnedDeviceBuf gammaBuf;
  OwnedDeviceBuf betaBuf;

  RMSNormLayer() = delete;
  RMSNormLayer(const RMSNormLayer&) = delete;
  RMSNormLayer& operator=(const RMSNormLayer&) = delete;

  RMSNormLayer(
    CudaHandles* cudaHandles,
    const RMSNormLayerDesc* desc,
    int act,
    int nnX,
    int nnY,
    bool useFP16,
    bool useNHWC
  ) :
    name(desc->name),
    numChannels(desc->numChannels),
    spatial(desc->spatial),
    activation(act),
    epsilon(desc->epsilon),
    nnXLen(nnX),
    nnYLen(nnY),
    usingFP16(useFP16),
    usingNHWC(useNHWC)
  {
    (void)cudaHandles;
    testAssert((int)desc->gamma.size() == numChannels);
    testAssert((int)desc->beta.size() == numChannels);
    // The device kernels apply only RELU/MISH/SILU explicitly and treat anything else as
    // identity; guard here so an unsupported kind (e.g. MISH_SCALE8, which applyScale8 can
    // produce for non-transformer nets) fails loudly instead of silently skipping activation.
    if(activation != ACTIVATION_IDENTITY && activation != ACTIVATION_RELU &&
       activation != ACTIVATION_MISH && activation != ACTIVATION_SILU)
      throw StringError(name + ": RMSNorm layer unsupported activation: " + Global::intToString(activation));
    CudaUtils::mallocAndCopyToDevice(name, desc->gamma, gammaBuf.buf, useFP16);
    CudaUtils::mallocAndCopyToDevice(name, desc->beta, betaBuf.buf, useFP16);
  }

  void apply(
    CudaHandles* cudaHandles,
    ScratchBuffers* scratch,
    int batchSize,
    void* inputBuf,
    void* outputBuf,
    const void* maskBuf,
    const float* maskSumBuf
  ) const {
    int xySize = nnXLen * nnYLen;
    if(!spatial) {
      if(!usingFP16) {
        if(!usingNHWC)
          customCudaRMSNormGammaBetaNCHW(
            (const float*)inputBuf, (float*)outputBuf, (const float*)gammaBuf.buf, (const float*)betaBuf.buf,
            (const float*)maskBuf, batchSize, numChannels, xySize, epsilon, activation,cudaHandles->stream);
        else
          customCudaRMSNormGammaBetaNHWC(
            (const float*)inputBuf, (float*)outputBuf, (const float*)gammaBuf.buf, (const float*)betaBuf.buf,
            (const float*)maskBuf, batchSize, xySize, numChannels, epsilon, activation,cudaHandles->stream);
      }
      else {
        if(!usingNHWC)
          customCudaRMSNormGammaBetaNCHW(
            (const half*)inputBuf, (half*)outputBuf, (const half*)gammaBuf.buf, (const half*)betaBuf.buf,
            (const half*)maskBuf, batchSize, numChannels, xySize, epsilon, activation,cudaHandles->stream);
        else
          customCudaRMSNormGammaBetaNHWC(
            (const half*)inputBuf, (half*)outputBuf, (const half*)gammaBuf.buf, (const half*)betaBuf.buf,
            (const half*)maskBuf, batchSize, xySize, numChannels, epsilon, activation,cudaHandles->stream);
      }
    }
    else {
      // Allocate temp buffer for spatial reduction from scratch (float regardless of FP16 mode).
      // Holds per-block partial sums plus the final reduced value per batch element; see
      // SPATIAL_RMSNORM_BLOCKS_PER_BATCH in cudaandrocmhelpers.inc (partialStride = that + 1).
      SizedBuf<void*> sumSqBuf(scratch->allocator, scratch->getBufSizeFloat(CUDA_SPATIAL_RMSNORM_SUMSQ_STRIDE));
      if(!usingFP16) {
        if(!usingNHWC)
          customCudaSpatialRMSNormNCHW(
            (const float*)inputBuf, (float*)outputBuf, (const float*)gammaBuf.buf, (const float*)betaBuf.buf,
            (const float*)maskBuf, maskSumBuf, batchSize, numChannels, xySize, epsilon, activation, (float*)sumSqBuf.buf,cudaHandles->stream);
        else
          customCudaSpatialRMSNormNHWC(
            (const float*)inputBuf, (float*)outputBuf, (const float*)gammaBuf.buf, (const float*)betaBuf.buf,
            (const float*)maskBuf, maskSumBuf, batchSize, xySize, numChannels, epsilon, activation, (float*)sumSqBuf.buf,cudaHandles->stream);
      }
      else {
        if(!usingNHWC)
          customCudaSpatialRMSNormNCHW(
            (const half*)inputBuf, (half*)outputBuf, (const half*)gammaBuf.buf, (const half*)betaBuf.buf,
            (const half*)maskBuf, maskSumBuf, batchSize, numChannels, xySize, epsilon, activation, (float*)sumSqBuf.buf,cudaHandles->stream);
        else
          customCudaSpatialRMSNormNHWC(
            (const half*)inputBuf, (half*)outputBuf, (const half*)gammaBuf.buf, (const half*)betaBuf.buf,
            (const half*)maskBuf, maskSumBuf, batchSize, xySize, numChannels, epsilon, activation, (float*)sumSqBuf.buf,cudaHandles->stream);
      }
    }
    CUDA_ERR(name.c_str(), cudaPeekAtLastError());
  }
};

//------------------------------------------------------------------------------

struct TransformerAttentionBlock {
  const string name;
  const int numHeads;
  const int numKVHeads;
  const int qHeadDim;
  const int vHeadDim;
  const bool useRope;
  const bool learnableRope;
  const int inChannels;

  const int nnXLen;
  const int nnYLen;
  const bool usingFP16;
  const bool usingNHWC;

  const TransformerRMSNormLayer preLN;
  const MatMulLayer outProj;

  // When the Q, K, and V projections all share one shape (numKVHeads == numHeads and
  // qHeadDim == vHeadDim), their weights are packed contiguously in qkvPackedWeights and the
  // three projections run as a single strided-batched GEMM sharing the input. Otherwise the
  // three separate projection layers below are constructed and applied individually.
  const bool sameQKVShapes;
  // When the mma attention path (CUDA) or the dot2 attention path (ROCm) will consume Q/K/V, the
  // three projections instead run as ONE combined GEMM writing an interleaved [tokens, q|k|v]
  // buffer that downstream kernels read via strides.
  // qkvPackedWeights then holds the combined interleaved layout (SharedWeightsKind::QKV_COMBINED)
  // instead of the strided-batched slices.
  const bool useCombinedQKV;
  SharedDeviceBuf qkvPackedWeights;
  // ROCm only, with useCombinedQKV and the fused GEMM kernels enabled: the combined weights
  // out-major ([q|k|v][inC]) for the fused GEMM kernels, see rocmTokenGemmFusedOrHipblas.
  SharedDeviceBuf qkvCombinedOutMajorWeights;
  std::unique_ptr<MatMulLayer> qProj;
  std::unique_ptr<MatMulLayer> kProj;
  std::unique_ptr<MatMulLayer> vProj;

  // Fixed RoPE: precomputed cos/sin tables on device (NULL for learnable RoPE).
  // Learnable RoPE: per-head frequencies on device (ropeFreqsBuf, FP32), cos/sin recomputed in-kernel.
  OwnedDeviceBuf ropeCosTable;
  OwnedDeviceBuf ropeSinTable;
  OwnedDeviceBuf ropeFreqsBuf;
  int ropeNumPairs;
  int ropeNumKVHeads;
  // ROCm, combined QKV with RoPE: FP32 cos/sin [numKVHeads][seqLen][numPairs] (one head's worth
  // with ropeEpilogueHeadStride 0 for fixed RoPE) for the fused GEMM's ATTN_QKV epilogue.
  OwnedDeviceBuf ropeEpilogueCos;
  OwnedDeviceBuf ropeEpilogueSin;
  int ropeEpilogueHeadStride;

#ifdef KATAGO_GPU_CUDA
  // A combined buffer is safe only if the attention kernel honors all
  // three token strides, including the shorter V stride in a GQA model.
  static bool supportsMma(CudaHandles* handles, const TransformerAttentionDesc* desc) {
#ifdef KATAGO_FASTCUDA
    if(handles->supportsV16(desc->qHeadDim,desc->vHeadDim))
      return true;
#else
    (void)handles;
#endif
    return customCudaFlashAttentionMmaSupportsShape(
      desc->numHeads,desc->numKVHeads,desc->qHeadDim,desc->vHeadDim);
  }
#endif

  static bool shouldCombineQKV(CudaHandles* cudaHandles, const TransformerAttentionDesc* desc, bool useFP16) {
#if defined(DEBUG_INTERMEDIATE_VALUES)
    // The intermediate-value debug prints assume packed per-tensor layouts, so keep them
    // meaningful by never using the interleaved combined layout in debug-print builds.
    (void)cudaHandles; (void)desc; (void)useFP16;
    return false;
#elif defined(KATAGO_GPU_CUDA)
    return
      useFP16 &&
      cudaHandles->mmaAttentionEnabled &&
      cudaHandles->combineQKV &&
      desc->qProj.inChannels == desc->kProj.inChannels &&
      desc->qProj.inChannels == desc->vProj.inChannels &&
      supportsMma(cudaHandles, desc);
#else
    // ROCm: one combined GEMM is at least as fast as the three strided-batched projections (0-3%
    // faster end to end on gfx942 with hipBLAS, more with the CK GEMM kernels on RDNA2). Only
    // when the dot2 kernels are the sole consumer of Q/K/V, since they apply RoPE themselves and the
    // CK fused attention path is only set up for separate Q, K and V buffers.
    const bool dot2SupportsShape =
      rocmDot2AttentionSupportsShape(desc->numHeads, desc->numKVHeads, desc->qHeadDim, desc->vHeadDim);
    return
      useFP16 &&
      cudaHandles->dot2AttentionEnabled &&
      dot2SupportsShape &&
      !rocmCkFmhaWillBeTried(
        cudaHandles, rocmDot2PreferredForShape(cudaHandles, desc->numHeads, desc->numKVHeads, desc->qHeadDim, desc->vHeadDim)) &&
      desc->qProj.inChannels == desc->kProj.inChannels &&
      desc->qProj.inChannels == desc->vProj.inChannels;
#endif
  }

  // ROCm with the fused GEMM kernels and the combined QKV layout: preLN's gain is folded into the QKV
  // weights, and preLN, where it still runs, normalizes with a unit gain. Then on exact boards the fused
  // GEMM can normalize its input rows itself (RocmGemmEpilogueParams::rmsRowSumSq), replacing the
  // RMSNorm kernel. Without the fused GEMM kernels the fold would gain nothing, so the weights stay as they are.
  static bool foldsPreLNGain(CudaHandles* cudaHandles, const TransformerAttentionDesc* desc, bool useFP16) {
#ifdef KATAGO_GPU_HIP
    return cudaHandles->fusedGemmEnabled && shouldCombineQKV(cudaHandles, desc, useFP16);
#else
    (void)cudaHandles; (void)desc; (void)useFP16;
    return false;
#endif
  }

#ifdef KATAGO_GPU_HIP
  // Exact boards: whether the QKV GEMM can apply preLN from the trunk's row statistics (see
  // TrunkRowSumSq), and that variant has not lost the timed choice to hipBLAS, which applies preLN
  // first and would leave the statistics unused.
  bool usesTrunkRowSumSq(const CudaHandles* cudaHandles, int batchSize) const {
    if(!useCombinedQKV || qkvCombinedOutMajorWeights.buf == nullptr || inChannels % 32 != 0)
      return false;
    const int combinedN = numHeads * qHeadDim + numKVHeads * qHeadDim + numKVHeads * vHeadDim;
    return !rocmFusedGemmChoseHipblas(
      cudaHandles, batchSize * nnXLen * nnYLen, combinedN, inChannels, inChannels, combinedN, RocmGemmOp::ATTN_QKV, true);
  }
#endif

  TransformerAttentionBlock() = delete;
  TransformerAttentionBlock(const TransformerAttentionBlock&) = delete;
  TransformerAttentionBlock& operator=(const TransformerAttentionBlock&) = delete;

  TransformerAttentionBlock(
    CudaHandles* cudaHandles,
    const TransformerAttentionDesc* desc,
    int nnX,
    int nnY,
    bool useFP16,
    bool useNHWC
  ) :
    name(desc->name),
    numHeads(desc->numHeads),
    numKVHeads(desc->numKVHeads),
    qHeadDim(desc->qHeadDim),
    vHeadDim(desc->vHeadDim),
    useRope(desc->useRope),
    learnableRope(desc->learnableRope),
    inChannels(desc->qProj.inChannels),
    nnXLen(nnX),
    nnYLen(nnY),
    usingFP16(useFP16),
    usingNHWC(useNHWC),
    preLN(cudaHandles, &desc->preLN, useFP16, foldsPreLNGain(cudaHandles, desc, useFP16)),
    outProj(cudaHandles, &desc->outProj, useFP16, true),
    sameQKVShapes(
      desc->qProj.inChannels == desc->kProj.inChannels &&
      desc->qProj.inChannels == desc->vProj.inChannels &&
      desc->qProj.outChannels == desc->kProj.outChannels &&
      desc->qProj.outChannels == desc->vProj.outChannels
    ),
    useCombinedQKV(shouldCombineQKV(cudaHandles, desc, useFP16)),
    ropeNumPairs(0),
    ropeNumKVHeads(0),
    ropeEpilogueHeadStride(0)
  {
    if(!useNHWC) {
      throw StringError("Transformer blocks with NCHW layout are not yet supported by the " KATAGO_GPU_BACKEND_NAME " backend");
    }
    // The Q, K, and V slices of the packed projection buffer must be 16-byte aligned for the
    // attention implementations, which holds whenever each projection's total channel count is
    // a multiple of 8. Enforced rather than handled: no real model comes close to violating it
    // (head dims are 32+), and the python side rejects such configs at model creation too.
    if(numHeads * qHeadDim % 8 != 0 || numKVHeads * qHeadDim % 8 != 0 || numKVHeads * vHeadDim % 8 != 0)
      throw StringError(
        name + ": " KATAGO_GPU_BACKEND_NAME
        " backend requires each of the attention Q, K, and V projections to have a total"
        " channel count (numHeads * headDim) that is a multiple of 8, got " +
        Global::intToString(numHeads * qHeadDim) + ", " + Global::intToString(numKVHeads * qHeadDim) +
        ", " + Global::intToString(numKVHeads * vHeadDim));
    {
      // Refuse at load a shape that no attention path can run, rather than failing at the first
      // evaluation. Mirrors the attention dispatch in apply, where the plain kernel is the last
      // fallback on both backends. A shape that only a library path (cudnn SDPA, CK fused attention)
      // might handle is accepted, since only running that path shows whether it supports the shape.
#ifdef KATAGO_GPU_CUDA
      const bool kernelHandlesShape =
        useFP16 && cudaHandles->mmaAttentionEnabled &&
        supportsMma(cudaHandles, desc);
      const bool libraryMayHandleShape =
        KATAGO_CUDA_HAS_SDPA && useFP16 && !cudaHandles->cudaDisableGraphSDPA && !kernelHandlesShape;
      if(libraryMayHandleShape)
        cudaHandles->attentionMayUseCudnnSDPA = true;
      const string noKernelReason =
        !useFP16 ? " in FP32" :
        !KATAGO_CUDA_HAS_SDPA ? " in a build without cuDNN SDPA" :
        " with cudaDisableGraphSDPA set";
#else
      const bool kernelHandlesShape =
        useFP16 && cudaHandles->dot2AttentionEnabled &&
        rocmDot2AttentionSupportsShape(numHeads, numKVHeads, qHeadDim, vHeadDim);
      const bool libraryMayHandleShape =
        useFP16 &&
        rocmCkFmhaWillBeTried(
          cudaHandles, rocmDot2PreferredForShape(cudaHandles, numHeads, numKVHeads, qHeadDim, vHeadDim));
      const string noKernelReason = !useFP16 ? " in FP32" : " without CK fused attention, which is unavailable or disabled";
#endif
      if(!kernelHandlesShape && !libraryMayHandleShape && !customCudaFlashAttentionSupportsShape(qHeadDim, vHeadDim))
        throw StringError(
          name + ": " KATAGO_GPU_BACKEND_NAME " backend has no attention kernel for query and value head dims " +
          Global::intToString(qHeadDim) + " and " + Global::intToString(vHeadDim) + noKernelReason);
    }
    if(useCombinedQKV) {
#ifdef KATAGO_GPU_CUDA
      if(!cudaHandles->loggedUsingCombinedQKV) {
        cudaHandles->loggedUsingCombinedQKV = true;
        if(cudaHandles->logger != NULL)
          cudaHandles->logger->write("Cuda backend: using combined QKV projection for attention");
      }
#endif
      // Interleave per input channel: the q, k, then v output weights of each input channel,
      // giving in-major [inChannels, qTotal+kTotal+vTotal] for one combined GEMM.
      const int qTot = numHeads * qHeadDim;
      const int kTot = numKVHeads * qHeadDim;
      const int vTot = numKVHeads * vHeadDim;
      const size_t combinedN = (size_t)qTot + kTot + vTot;
      testAssert(desc->qProj.weights.size() == (size_t)inChannels * qTot);
      testAssert(desc->kProj.weights.size() == (size_t)inChannels * kTot);
      testAssert(desc->vProj.weights.size() == (size_t)inChannels * vTot);
      vector<float> packed((size_t)inChannels * combinedN);
      for(int i = 0; i < inChannels; i++) {
        std::copy(
          desc->qProj.weights.begin() + (size_t)i * qTot, desc->qProj.weights.begin() + (size_t)(i+1) * qTot,
          packed.begin() + i * combinedN);
        std::copy(
          desc->kProj.weights.begin() + (size_t)i * kTot, desc->kProj.weights.begin() + (size_t)(i+1) * kTot,
          packed.begin() + i * combinedN + qTot);
        std::copy(
          desc->vProj.weights.begin() + (size_t)i * vTot, desc->vProj.weights.begin() + (size_t)(i+1) * vTot,
          packed.begin() + i * combinedN + qTot + kTot);
      }
      if(foldsPreLNGain(cudaHandles, desc, useFP16)) {
        for(int i = 0; i < inChannels; i++)
          for(size_t o = 0; o < combinedN; o++)
            packed[(size_t)i * combinedN + o] *= desc->preLN.weight[i];
      }
      qkvPackedWeights = mallocAndCopyToDeviceMaybeShared(
        name + ":qkvCombined",
        [&](void*& b){ CudaUtils::mallocAndCopyToDevice(name + ":qkvCombined", packed, b, useFP16); },
        desc, SharedWeightsKind::QKV_COMBINED, useFP16, cudaHandles->shareModelWeights);
#ifdef KATAGO_GPU_HIP
      if(cudaHandles->fusedGemmEnabled)
        qkvCombinedOutMajorWeights = mallocAndCopyToDeviceMaybeShared(
          name + ":qkvCombinedOutMajor",
          [&](void*& b){ CudaUtils::mallocAndCopyToDevice(name + ":qkvCombinedOutMajor", transposeInMajorWeights(packed, inChannels, (int)combinedN), b, useFP16); },
          desc, SharedWeightsKind::QKV_COMBINED_OUT_MAJOR, useFP16, cudaHandles->shareModelWeights);
#endif
    }
    else if(sameQKVShapes) {
      vector<float> packed;
      packed.reserve(desc->qProj.weights.size() * 3);
      packed.insert(packed.end(), desc->qProj.weights.begin(), desc->qProj.weights.end());
      packed.insert(packed.end(), desc->kProj.weights.begin(), desc->kProj.weights.end());
      packed.insert(packed.end(), desc->vProj.weights.begin(), desc->vProj.weights.end());
      qkvPackedWeights = mallocAndCopyToDeviceMaybeShared(
        name + ":qkvPacked",
        [&](void*& b){ CudaUtils::mallocAndCopyToDevice(name + ":qkvPacked", packed, b, useFP16); },
        desc, SharedWeightsKind::QKV_PACKED, useFP16, cudaHandles->shareModelWeights);
    }
    else {
      qProj = std::make_unique<MatMulLayer>(cudaHandles, &desc->qProj, useFP16);
      kProj = std::make_unique<MatMulLayer>(cudaHandles, &desc->kProj, useFP16);
      vProj = std::make_unique<MatMulLayer>(cudaHandles, &desc->vProj, useFP16);
    }
    if(useRope) {
      ropeNumPairs = qHeadDim / 2;
      ropeNumKVHeads = numKVHeads;
      if(learnableRope) {
        // Table-free: upload the tiny per-head frequencies (FP32) and recompute cos/sin in-kernel.
        // Avoids the numKVHeads-times-larger cos/sin table that otherwise spills L2 (see kernel comment).
        testAssert(desc->ropeFreqs.size() == (size_t)(numKVHeads * ropeNumPairs * 2));
        CudaUtils::mallocAndCopyToDevice(name + ":ropeFreqs", desc->ropeFreqs.data(), (int)desc->ropeFreqs.size(), ropeFreqsBuf.buf, false);
      }
      else {
        int seqLen = nnXLen * nnYLen;
        vector<float> cosTableData;
        vector<float> sinTableData;
        desc->computeRopeCosSin(nnXLen, nnYLen, seqLen, cosTableData, sinTableData);
        CudaUtils::mallocAndCopyToDevice(name + ":ropeCos", cosTableData.data(), (int)cosTableData.size(), ropeCosTable.buf, useFP16);
        CudaUtils::mallocAndCopyToDevice(name + ":ropeSin", sinTableData.data(), (int)sinTableData.size(), ropeSinTable.buf, useFP16);
      }
#ifdef KATAGO_GPU_HIP
      if(useCombinedQKV) {
        // computeRopeCosSin's layout is [heads][pairs][positions], heads only when learnable.
        const int seqLen = nnXLen * nnYLen;
        const int tableHeads = learnableRope ? numKVHeads : 1;
        vector<float> cosTableData;
        vector<float> sinTableData;
        desc->computeRopeCosSin(nnXLen, nnYLen, seqLen, cosTableData, sinTableData);
        vector<float> cosT((size_t)tableHeads * seqLen * ropeNumPairs);
        vector<float> sinT((size_t)tableHeads * seqLen * ropeNumPairs);
        for(int h = 0; h < tableHeads; h++)
          for(int p = 0; p < ropeNumPairs; p++)
            for(int pos = 0; pos < seqLen; pos++) {
              cosT[((size_t)h * seqLen + pos) * ropeNumPairs + p] = cosTableData[((size_t)h * ropeNumPairs + p) * seqLen + pos];
              sinT[((size_t)h * seqLen + pos) * ropeNumPairs + p] = sinTableData[((size_t)h * ropeNumPairs + p) * seqLen + pos];
            }
        CudaUtils::mallocAndCopyToDevice(name + ":ropeEpilogueCos", cosT.data(), (int)cosT.size(), ropeEpilogueCos.buf, false);
        CudaUtils::mallocAndCopyToDevice(name + ":ropeEpilogueSin", sinT.data(), (int)sinT.size(), ropeEpilogueSin.buf, false);
        ropeEpilogueHeadStride = learnableRope ? seqLen * ropeNumPairs : 0;
      }
#endif
    }
  }

  size_t requiredWorkspaceBytes(
    CudaHandles* cudaHandles,
    int batchSize
  ) const {
    (void)cudaHandles;
    (void)batchSize;
    return 0;
  }

  // pendingTrunkDelta, if non-NULL, carries a deferred masked residual delta for trunkBuf
  // between consecutive transformer blocks (see BlockStack::apply): a non-NULL *pendingTrunkDelta
  // on entry is added into trunkBuf fused with the pre-norm, and on exit this block's own
  // masked residual delta is left pending in *pendingTrunkDelta instead of being applied.
  // trunkRowSumSq, if non-NULL (ROCm, exact boards), carries the trunk's row statistics between
  // transformer blocks, see TrunkRowSumSq.
  void apply(
    CudaHandles* cudaHandles,
    ScratchBuffers* scratch,
    int batchSize,
    void* trunkBuf,
    void* trunkScratchBuf,
    void* maskBuf,
    float* maskSumBuf,
    void* workspaceBuf,
    size_t workspaceBytes,
    void** pendingTrunkDelta = NULL,
    TrunkRowSumSq* trunkRowSumSq = NULL
  ) const {
    (void)maskSumBuf;

    int seqLen = nnXLen * nnYLen;
    int qTotalDim = numHeads * qHeadDim;
    int kTotalDim = numKVHeads * qHeadDim;
    int vTotalDim = numKVHeads * vHeadDim;

    // NHWC: trunk is [N, XY, C]. RMSNorm + mask zeroing, with any deferred residual add fused in.
    const void* pendingDeltaIn = (pendingTrunkDelta != NULL) ? *pendingTrunkDelta : NULL;
#ifdef KATAGO_GPU_HIP
    // Exact boards with the combined layout: the QKV GEMM applies preLN itself from the trunk's row
    // statistics (see foldsPreLNGain and TrunkRowSumSq), unless its hipBLAS candidate runs, which
    // applies preLN first.
    const bool preLNInQKVGemm =
      maskBuf == NULL && pendingDeltaIn == NULL && trunkRowSumSq != NULL && usesTrunkRowSumSq(cudaHandles, batchSize);
    if(preLNInQKVGemm && !trunkRowSumSq->valid) {
      rocmRowSumSq((const half*)trunkBuf, trunkRowSumSq->buf, batchSize * seqLen, inChannels, cudaHandles->stream);
      trunkRowSumSq->valid = true;
    }
#else
    const bool preLNInQKVGemm = false;
    (void)trunkRowSumSq;
#endif
    auto runPreLN = [&]() {
      preLN.apply(cudaHandles, batchSize, seqLen, trunkBuf, trunkScratchBuf, maskBuf, pendingDeltaIn);
    };
    if(!preLNInQKVGemm)
      runPreLN();
    if(pendingTrunkDelta != NULL)
      *pendingTrunkDelta = NULL;

#ifdef DEBUG_INTERMEDIATE_VALUES
    CudaUtils::debugPrint3D(KATAGO_GPU_BACKEND_NAME " Attn RMSNorm out", trunkScratchBuf, batchSize, inChannels, seqLen, usingNHWC, usingFP16, maskBuf);
#endif
#ifdef KATAGO_FASTCUDA
    if(cudaHandles->momentsRecorder != nullptr)
      cudaHandles->momentsRecorder->add(
        cudaHandles, cudaHandles->momentsRecorder->in, name, trunkScratchBuf, maskBuf, batchSize, seqLen, inChannels);
#endif

#ifdef KATAGO_GPU_HIP
    // The dot2 attention path (rocmkernels.h) compacts and re-lays-out Q/K/V in a prep kernel that
    // can apply RoPE on the way, replacing Step 3's separate RoPE launch. That only happens when
    // nothing else will consume Q/K first, i.e. when the CK fused path will not be attempted.
    const bool dot2SupportsShape = rocmDot2AttentionSupportsShape(numHeads, numKVHeads, qHeadDim, vHeadDim);
    const bool useDot2Attention = usingFP16 && cudaHandles->dot2AttentionEnabled && dot2SupportsShape;
    const bool dot2PreferredForShape = rocmDot2PreferredForShape(cudaHandles, numHeads, numKVHeads, qHeadDim, vHeadDim);
    const bool ckWillBeTried = usingFP16 && rocmCkFmhaWillBeTried(cudaHandles, dot2PreferredForShape);
    const bool fuseRopeIntoDot2Prep = useRope && useDot2Attention && !ckWillBeTried;
    // The combined layout is chosen at construction only for dot2 attention as the sole consumer.
    testAssert(!useCombinedQKV || (useDot2Attention && !ckWillBeTried));
    RocmAttnRope dot2Rope;
    if(fuseRopeIntoDot2Prep) {
      if(learnableRope) {
        dot2Rope.mode = RocmAttnRope::RECOMPUTE;
        dot2Rope.freqs = (const float*)ropeFreqsBuf.buf;
        dot2Rope.nnXLen = nnXLen;
      }
      else {
        dot2Rope.mode = RocmAttnRope::TABLE;
        dot2Rope.cosTable = (const half*)ropeCosTable.buf;
        dot2Rope.sinTable = (const half*)ropeSinTable.buf;
        dot2Rope.learnableTable = false;
      }
    }
    // The dot2 prep's outputs, allocated where first needed. Sized by max batch size like every
    // transient buffer here, see the comment on qkvBuf.
    std::unique_ptr<SizedBuf<void*>> dot2KcBuf, dot2VcBuf, dot2PermBuf;
    auto allocDot2Bufs = [&]() {
      if(dot2KcBuf != nullptr)
        return;
      const size_t kvBytes = rocmDot2AttentionKVBytes(scratch->maxBatchSize, seqLen, numKVHeads, qHeadDim);
      dot2KcBuf = std::make_unique<SizedBuf<void*>>(scratch->allocator, kvBytes);
      dot2VcBuf = std::make_unique<SizedBuf<void*>>(scratch->allocator, kvBytes);
      dot2PermBuf = std::make_unique<SizedBuf<void*>>(scratch->allocator, rocmDot2AttentionPermBytes(scratch->maxBatchSize, seqLen));
    };
    // Set when the QKV GEMM has already done the prep's work (RocmGemmOp::ATTN_QKV).
    bool dot2Prepped = false;
#else
    const bool fuseRopeIntoDot2Prep = false;
#endif

    // Step 2: Q/K/V projections
    // trunkScratchBuf is [N, XY, C] NHWC = [C, N*seqLen] column-major.
    // MatMulLayer expects input as [inChannels, batchSize], which matches.
    int matBatchSize = batchSize * seqLen;

    //Every transient buffer here is sized by max batch size rather than the actual batch size.
    //SimpleAllocator pools by exact byte size and never frees, so sizing by the actual batch size
    //would retain a separate allocation for every distinct batch size ever seen, which costs
    //O(maxBatchSize) times more memory than reusing one max-sized allocation.
    SizedBuf<void*> qkvBuf(scratch->allocator, scratch->getBufSizeXY(qTotalDim + kTotalDim + vTotalDim));
    void* qPtr;
    void* kPtr;
    void* vPtr;
    // Per-token row strides (in elements) of the Q slice and of the K/V slices, consumed by
    // the RoPE and mma attention kernels.
    int qStrideElts;
    int kvStrideElts;
#ifdef KATAGO_GPU_HIP
    auto runDot2Prep = [&]() {
      allocDot2Bufs();
      rocmDot2AttentionPrep(
        (half*)qPtr, (const half*)kPtr, (const half*)vPtr, (const half*)maskBuf,
        (half*)dot2KcBuf->buf, (half*)dot2VcBuf->buf, (short*)dot2PermBuf->buf,
        batchSize, seqLen, numHeads, numKVHeads, qHeadDim, qStrideElts, kvStrideElts, dot2Rope, cudaHandles->stream);
    };
#endif
    if(useCombinedQKV) {
      // One combined GEMM writes an interleaved [tokens, q|k|v] buffer, and Q/K/V are interior
      // column slices read via the combined row stride. FP16-only by construction.
      const int combinedN = qTotalDim + kTotalDim + vTotalDim;
      qPtr = qkvBuf.buf;
      kPtr = (char*)qkvBuf.buf + (size_t)qTotalDim * sizeof(half);
      vPtr = (char*)qkvBuf.buf + (size_t)(qTotalDim + kTotalDim) * sizeof(half);
      qStrideElts = combinedN;
      kvStrideElts = combinedN;
      // The mma kernel wants 16-byte-aligned slice pointers, so the interior offsets must be
      // multiples of 8 halfs. True for every real head configuration, so assert.
      testAssert(qTotalDim % 8 == 0 && kTotalDim % 8 == 0);
      auto runBlas = [&]() {
        applySharedInputStridedMatMuls(
          cudaHandles, scratch, usingFP16, name,
          combinedN, matBatchSize, inChannels,
          qkvPackedWeights.buf, trunkScratchBuf, qkvBuf.buf, 0, combinedN, 1
        );
      };
#ifdef KATAGO_GPU_HIP
      if(qkvCombinedOutMajorWeights.buf != nullptr) {
        if(maskBuf == NULL) {
          // Exact boards: the GEMM epilogue does the prep's work too (and preLN's, see preLNInQKVGemm),
          // or the hipBLAS candidate runs hipBLAS and those kernels.
          allocDot2Bufs();
          RocmGemmEpilogueParams params;
          params.rmsRowSumSq = preLNInQKVGemm ? trunkRowSumSq->buf : nullptr;
          params.rmsEpsilon = preLN.epsilon;
          RocmGemmAttnQKVOut& attnOut = params.attn;
          attnOut.kc = (half*)dot2KcBuf->buf;
          attnOut.vc = (half*)dot2VcBuf->buf;
          attnOut.perm = (short*)dot2PermBuf->buf;
          if(useRope) {
            attnOut.ropeCos = (const float*)ropeEpilogueCos.buf;
            attnOut.ropeSin = (const float*)ropeEpilogueSin.buf;
            attnOut.ropeHeadStride = ropeEpilogueHeadStride;
          }
          attnOut.seqLen = seqLen;
          attnOut.numHeads = numHeads;
          attnOut.numKVHeads = numKVHeads;
          attnOut.headDim = qHeadDim;
          attnOut.kScale = rocmDot2AttentionKScale(qHeadDim);
          auto runBlasAndPrep = [&]() {
            if(preLNInQKVGemm)
              runPreLN();
            runBlas();
            runDot2Prep();
          };
          rocmTokenGemmFusedOrHipblas(
            cudaHandles, name, qkvCombinedOutMajorWeights.buf, combinedN, inChannels,
            preLNInQKVGemm ? trunkBuf : trunkScratchBuf, inChannels, qkvBuf.buf, combinedN, matBatchSize,
            RocmGemmOp::ATTN_QKV, runBlasAndPrep, &params);
          dot2Prepped = true;
        }
        else {
          rocmTokenGemmFusedOrHipblas(
            cudaHandles, name, qkvCombinedOutMajorWeights.buf, combinedN, inChannels,
            trunkScratchBuf, inChannels, qkvBuf.buf, combinedN, matBatchSize, RocmGemmOp::SET, runBlas);
        }
      }
      else {
        runBlas();
      }
#else
      runBlas();
#endif
    }
    else {
      qPtr = qkvBuf.buf;
      kPtr = (char*)qkvBuf.buf + scratch->getBufSizeXY(qTotalDim);
      vPtr = (char*)qkvBuf.buf + scratch->getBufSizeXY(qTotalDim + kTotalDim);
      qStrideElts = qTotalDim;
      kvStrideElts = kTotalDim;
      // The attention implementations (cudnn SDPA, CK FMHA, the mma kernel) want 16-byte-aligned
      // tensors, which these interior pointers only get if the sub-buffer offsets cooperate.
      // Guaranteed by the constructor's multiple-of-8 projection-width check.
      testAssert(scratch->getBufSizeXY(qTotalDim) % 16 == 0);
      testAssert(scratch->getBufSizeXY(qTotalDim + kTotalDim) % 16 == 0);

      if(sameQKVShapes) {
        const size_t eltBytes = usingFP16 ? sizeof(cublas_half_t) : sizeof(float);
        const long long strideElts = (long long)(scratch->getBufSizeXY(qTotalDim) / eltBytes);
        applySharedInputStridedMatMuls(
          cudaHandles, scratch, usingFP16, name,
          qTotalDim, matBatchSize, inChannels,
          qkvPackedWeights.buf, trunkScratchBuf, qPtr, strideElts, qTotalDim, 3
        );
      }
      else {
        qProj->apply(cudaHandles, scratch, matBatchSize, trunkScratchBuf, qPtr, workspaceBuf, workspaceBytes);
        kProj->apply(cudaHandles, scratch, matBatchSize, trunkScratchBuf, kPtr, workspaceBuf, workspaceBytes);
        vProj->apply(cudaHandles, scratch, matBatchSize, trunkScratchBuf, vPtr, workspaceBuf, workspaceBytes);
      }
    }

#ifdef DEBUG_INTERMEDIATE_VALUES
    CudaUtils::debugPrint2D(KATAGO_GPU_BACKEND_NAME " Attn Q", qPtr, matBatchSize, qTotalDim, usingFP16);
#endif

    // Step 3: Apply RoPE to Q and K
    // Q is [qTotalDim, seqLen*batchSize] column-major = [batchSize*seqLen, qTotalDim] row-major
    if(useRope && !fuseRopeIntoDot2Prep) {
      // The fused Q+K kernels assume each KV head maps to a whole number of query heads.
      // Models always satisfy this, but fall back to separate launches if not.
      bool fuseQK = (numHeads % numKVHeads == 0);
      // The combined interleaved layout is only correct through the stride-aware fused kernels,
      // since the separate-launch fallback hardcodes packed row strides. Currently implied because
      // the combined layout requires an mma-supported shape, which requires divisibility, but
      // assert so that widening mma shape support cannot silently break this.
      testAssert(fuseQK || !useCombinedQKV);
      if(learnableRope) {
        // Table-free recompute path (cos/sin computed in-kernel from ropeFreqsBuf).
        if(!usingFP16) {
          if(fuseQK)
            customCudaApplyRoPEQKLearnableRecompute((float*)qPtr, (float*)kPtr, (const float*)ropeFreqsBuf.buf,
              batchSize, seqLen, numHeads, numKVHeads, qHeadDim, qStrideElts, kvStrideElts, ropeNumPairs, nnXLen,cudaHandles->stream);
          else {
            customCudaApplyRoPELearnableRecompute((float*)qPtr, (const float*)ropeFreqsBuf.buf,
              batchSize, seqLen, numHeads, numKVHeads, qHeadDim, ropeNumPairs, nnXLen,cudaHandles->stream);
            customCudaApplyRoPELearnableRecompute((float*)kPtr, (const float*)ropeFreqsBuf.buf,
              batchSize, seqLen, numKVHeads, numKVHeads, qHeadDim, ropeNumPairs, nnXLen,cudaHandles->stream);
          }
        }
        else {
          if(fuseQK)
            customCudaApplyRoPEQKLearnableRecompute((half*)qPtr, (half*)kPtr, (const float*)ropeFreqsBuf.buf,
              batchSize, seqLen, numHeads, numKVHeads, qHeadDim, qStrideElts, kvStrideElts, ropeNumPairs, nnXLen,cudaHandles->stream);
          else {
            customCudaApplyRoPELearnableRecompute((half*)qPtr, (const float*)ropeFreqsBuf.buf,
              batchSize, seqLen, numHeads, numKVHeads, qHeadDim, ropeNumPairs, nnXLen,cudaHandles->stream);
            customCudaApplyRoPELearnableRecompute((half*)kPtr, (const float*)ropeFreqsBuf.buf,
              batchSize, seqLen, numKVHeads, numKVHeads, qHeadDim, ropeNumPairs, nnXLen,cudaHandles->stream);
          }
        }
      }
      else {
        if(!usingFP16) {
          if(fuseQK)
            customCudaApplyRoPEQK((float*)qPtr, (float*)kPtr, (const float*)ropeCosTable.buf, (const float*)ropeSinTable.buf,
              batchSize, seqLen, numHeads, numKVHeads, qHeadDim, qStrideElts, kvStrideElts, ropeNumPairs, learnableRope,cudaHandles->stream);
          else {
            customCudaApplyRoPE((float*)qPtr, (const float*)ropeCosTable.buf, (const float*)ropeSinTable.buf,
              batchSize, seqLen, numHeads, numKVHeads, qHeadDim, ropeNumPairs, learnableRope,cudaHandles->stream);
            customCudaApplyRoPE((float*)kPtr, (const float*)ropeCosTable.buf, (const float*)ropeSinTable.buf,
              batchSize, seqLen, numKVHeads, numKVHeads, qHeadDim, ropeNumPairs, learnableRope,cudaHandles->stream);
          }
        }
        else {
          if(fuseQK)
            customCudaApplyRoPEQK((half*)qPtr, (half*)kPtr, (const half*)ropeCosTable.buf, (const half*)ropeSinTable.buf,
              batchSize, seqLen, numHeads, numKVHeads, qHeadDim, qStrideElts, kvStrideElts, ropeNumPairs, learnableRope,cudaHandles->stream);
          else {
            customCudaApplyRoPE((half*)qPtr, (const half*)ropeCosTable.buf, (const half*)ropeSinTable.buf,
              batchSize, seqLen, numHeads, numKVHeads, qHeadDim, ropeNumPairs, learnableRope,cudaHandles->stream);
            customCudaApplyRoPE((half*)kPtr, (const half*)ropeCosTable.buf, (const half*)ropeSinTable.buf,
              batchSize, seqLen, numKVHeads, numKVHeads, qHeadDim, ropeNumPairs, learnableRope,cudaHandles->stream);
          }
        }
      }
      CUDA_ERR(name.c_str(), cudaPeekAtLastError());
    }

#ifdef KATAGO_GPU_CUDA
    // Step 4: Scaled dot-product attention.
    // Preference order: our tensor-core mma flash kernel (compute capability 7.5+, FP16, head dims
    // 32/64, or QK32/V16 with cudaUseInt8), then cudnn SDPA (FP16 + cudnn >= 8.9.3 + supported GPU), then a scalar online-softmax kernel.
    // All paths consume Q/K/V in BSHD layout and produce attnOut in the same layout as expected by outProj:
    //   attnOut: [numHeads*vHeadDim, seqLen*batchSize] col-major = [batchSize*seqLen, numHeads*vHeadDim] row-major.

    SizedBuf<void*> attnOutBuf(scratch->allocator, scratch->getBufSizeXY(numHeads * vHeadDim));

    bool usedSDPA = false;
    // The mma kernel consumes the raw per-position mask directly, so unlike cudnn SDPA the
    // masked path needs no materialized [B,S,S] attention bias at all.
    if(usingFP16 && cudaHandles->mmaAttentionEnabled) {
#ifdef KATAGO_FASTCUDA
      if(cudaHandles->supportsV16(qHeadDim,vHeadDim)) {
        // Separate projections have different K and V token strides.
        fc::evaluateV16(qPtr,kPtr,vPtr,maskBuf,attnOutBuf.buf,batchSize,numHeads,numKVHeads,
                        qStrideElts,kvStrideElts,useCombinedQKV ? kvStrideElts : vTotalDim,cudaHandles->stream);
        usedSDPA = true;
      }
      else
#endif
      {
        usedSDPA = customCudaFlashAttentionMma(
          (const half*)qPtr, (const half*)kPtr, (const half*)vPtr, (const half*)maskBuf, (half*)attnOutBuf.buf,
          batchSize, seqLen, numHeads, numKVHeads, qHeadDim, vHeadDim,
          qStrideElts, kvStrideElts, cudaHandles->mmaAttentionFP16Accum, cudaHandles->stream);
      }
      if(usedSDPA) {
        CUDA_ERR(name.c_str(), cudaPeekAtLastError());
        if(!cudaHandles->loggedUsingMmaAttention) {
          cudaHandles->loggedUsingMmaAttention = true;
          if(cudaHandles->logger != NULL)
            cudaHandles->logger->write(
              string("Cuda backend: using tensor-core mma flash attention kernel") +
              (cudaHandles->mmaAttentionFP16Accum ? "" : " with FP32 accumulation"));
        }
      }
      else if(!cudaHandles->loggedMmaAttentionRejectedShape) {
        cudaHandles->loggedMmaAttentionRejectedShape = true;
        if(cudaHandles->logger != NULL)
          cudaHandles->logger->write(
            "Cuda backend: mma flash attention kernel rejected this launch (heads " +
            Global::intToString(numHeads) + "/" + Global::intToString(numKVHeads) +
            " head dims " + Global::intToString(qHeadDim) + "/" + Global::intToString(vHeadDim) +
            " batch " + Global::intToString(batchSize) +
            "), unsupported shape or launch limits, using slower fallback attention paths");
      }
    }
    // The fallback attention paths below assume the packed (non-interleaved) Q/K/V layout.
    // useCombinedQKV was gated at construction on the mma kernel supporting this shape, so
    // the only reachable rejection here is a launch limit (batch size over 65535), and anything
    // else means an invariant broke.
    if(!usedSDPA && useCombinedQKV)
      throw StringError(
        name + ": combined QKV layout requires the mma attention kernel, which rejected this launch (batch " +
        Global::intToString(batchSize) + "); a batch size over 65535 is unsupported, anything else is a bug");
#if KATAGO_CUDA_HAS_SDPA
    SDPAGraphCache* sdpaCache = cudaHandles->sdpaCache.get();
    // Report once if cudaDisableGraphSDPA is the only reason we are not taking the cudnn graph SDPA path,
    // i.e. FP16 and a still-enabled cache are available so SDPA would otherwise have been used.
    if(!usedSDPA && usingFP16 && sdpaCache != NULL && sdpaCache->sdpaSupported && cudaHandles->cudaDisableGraphSDPA && !cudaHandles->loggedGraphSDPADisabled) {
      cudaHandles->loggedGraphSDPADisabled = true;
      if(cudaHandles->logger != NULL)
        cudaHandles->logger->write(
          "Cuda backend: cudaDisableGraphSDPA is set, using the custom attention kernel instead of the cudnn graph SDPA path that would otherwise have been used");
    }
    if(!usedSDPA && usingFP16 && sdpaCache != NULL && !cudaHandles->cudaDisableGraphSDPA) {
      bool hasMask = (maskBuf != NULL);
      SDPAGraphKey sdpaKey = {numHeads, numKVHeads, qHeadDim, vHeadDim, seqLen, batchSize, hasMask, usingFP16};
      auto plan = sdpaCache->getOrBuildPlan(cudaHandles->cudnn, sdpaKey, cudaHandles->logger);
      if(plan != nullptr) {
        std::unordered_map<int64_t, void*> variant_pack = {
          {SDPAPlanForBatchSize::Q_UID, qPtr},
          {SDPAPlanForBatchSize::K_UID, kPtr},
          {SDPAPlanForBatchSize::V_UID, vPtr},
          {SDPAPlanForBatchSize::O_UID, attnOutBuf.buf},
        };

        // When a mask is present, use a [B, 1, S, S] additive bias: bias[b,q,k] = (mask[b,k] != 0 ? 0 : -3e4).
        // The bias only depends on the mask, so it is built once per forward pass and shared by
        // all attention blocks (see ScratchBuffers::attnBiasBuf).
        if(hasMask) {
          if(!scratch->attnBiasBuiltThisForward) {
            if(scratch->attnBiasBuf == nullptr)
              scratch->attnBiasBuf = std::make_unique<SizedBuf<void*>>(scratch->allocator, scratch->getBufSizeXY(seqLen));
            customCudaMaskToAttnBiasFull((const half*)maskBuf, (half*)scratch->attnBiasBuf->buf, batchSize, seqLen,cudaHandles->stream);
            CUDA_ERR(name.c_str(),cudaPeekAtLastError());
            scratch->attnBiasBuiltThisForward = true;
          }
          variant_pack[SDPAPlanForBatchSize::BIAS_UID] = scratch->attnBiasBuf->buf;
        }

        // Workspace from cudnn (separate from the conv workspace - different shape and lifetime).
        SizedBuf<void*> sdpaWs(scratch->allocator, (size_t)plan->workspaceBytes);

        auto status = plan->graph->execute(cudaHandles->cudnn, variant_pack, sdpaWs.buf);
        if(status.is_bad()) {
          string reason = string("cudnn SDPA execute failed: ") + status.get_message();
          // During warmup we tolerate this: disable SDPA from here on and fall through to the custom
          // kernel. Outside of warmup a failure here is fatal - the plan was already validated and
          // built, so an execute failure means something is genuinely wrong.
          if(!cudaHandles->isWarmup)
            throw StringError(reason);
          sdpaCache->sdpaSupported = false;
          sdpaCache->disableReason = reason;
          if(cudaHandles->logger != NULL)
            cudaHandles->logger->write("Cuda backend: disabling cudnn SDPA and falling back to custom attention kernel: " + reason);
        }
        else {
          usedSDPA = true;
          if(!cudaHandles->loggedUsingGraphSDPA) {
            cudaHandles->loggedUsingGraphSDPA = true;
            if(cudaHandles->logger != NULL)
              cudaHandles->logger->write("Cuda backend: using cudnn graph SDPA attention");
          }
        }
      }
    }
#endif
#else  // KATAGO_GPU_HIP
    // Step 4: Scaled dot-product attention. When enabled and available, and the dot2 kernels are not
    // preferred for this shape (rocmDot2PreferredForShape), try the CK FMHA fused path first (FP16
    // only, like the CUDA backend's cudnn-frontend SDPA path). Otherwise, or if CK reports the
    // shape as unsupported at runtime, use the dot2 kernels where they apply, else the plain
    // online-softmax kernel.
    SizedBuf<void*> attnOutBuf(scratch->allocator, scratch->getBufSizeXY(numHeads * vHeadDim));

    bool usedSDPA = false;
#if KATAGO_ROCM_HAS_CK_FMHA && KATAGO_ROCM_CK_FMHA_ARCH_OK
    if(ckWillBeTried) {
      bool hasMask = (maskBuf != NULL);

      // CK's fused path takes a pre-materialized additive bias rather than a raw per-position
      // mask, so build a [B, S, S] bias broadcast over heads, matching what the CUDA backend does
      // for its cudnn-frontend graph SDPA path. Built once per forward and shared by all
      // attention blocks (see ScratchBuffers::attnBiasBuf).
      if(hasMask && !scratch->attnBiasBuiltThisForward) {
        if(scratch->attnBiasBuf == nullptr)
          scratch->attnBiasBuf = std::make_unique<SizedBuf<void*>>(scratch->allocator, scratch->getBufSizeXY(seqLen));
        customCudaMaskToAttnBiasFull((const half*)maskBuf, (half*)scratch->attnBiasBuf->buf, batchSize, seqLen,cudaHandles->stream);
        CUDA_ERR(name.c_str(), hipPeekAtLastError());
        scratch->attnBiasBuiltThisForward = true;
      }

      fmha_fwd_traits traits;
      traits.hdim_q = qHeadDim;
      traits.hdim_v = vHeadDim;
      traits.data_type = "fp16";
      traits.is_group_mode = false;
      traits.is_v_rowmajor = true;
      traits.has_logits_soft_cap = false;
      traits.mask_type = mask_enum::no_mask;
      traits.bias_type = hasMask ? bias_enum::elementwise_bias : bias_enum::no_bias;
      traits.has_lse = false;
      traits.has_dropout = false;
      traits.qscale_type = quant_scale_enum::no_scale;
      traits.skip_min_seqlen_q = false;
      traits.has_sink = false;

      // Physical layout for Q/K/V/O is [N, S, H, D] (i_perm=false, o_perm=false), V is row-major
      // ([N, S, H, Dv], is_v_rowmajor=true) - all matching the BSHD buffers MatMulLayer produces.
      // Value-initialized so the fields not assigned below (e.g. the batch-mode cu_seqlen
      // pointers) are null/zero. Not memset: args contains a std::variant member, which raw
      // byte-zeroing may not legally overwrite.
      fmha_fwd_args args{};
      args.q_ptr = qPtr;
      args.k_ptr = kPtr;
      args.v_ptr = vPtr;
      args.bias_ptr = hasMask ? scratch->attnBiasBuf->buf : nullptr;
      args.o_ptr = attnOutBuf.buf;
      args.seqlen_q = seqLen;
      args.seqlen_k = seqLen;
      args.batch = batchSize;
      args.max_seqlen_q = seqLen;
      args.hdim_q = qHeadDim;
      args.hdim_v = vHeadDim;
      args.nhead_q = numHeads;
      args.nhead_k = numKVHeads;
      args.scale_s = 1.0f / sqrtf((float)qHeadDim);
      args.logits_soft_cap = 0.0f;
      args.stride_q = (ck_tile::index_t)numHeads * qHeadDim;
      args.stride_k = (ck_tile::index_t)numKVHeads * qHeadDim;
      args.stride_v = (ck_tile::index_t)numKVHeads * vHeadDim;
      args.stride_bias = hasMask ? seqLen : 0;
      args.stride_o = (ck_tile::index_t)numHeads * vHeadDim;
      args.nhead_stride_q = qHeadDim;
      args.nhead_stride_k = qHeadDim;
      args.nhead_stride_v = vHeadDim;
      args.nhead_stride_bias = 0; // broadcast the bias over heads
      args.nhead_stride_o = vHeadDim;
      args.batch_stride_q = (ck_tile::index_t)numHeads * seqLen * qHeadDim;
      args.batch_stride_k = (ck_tile::index_t)numKVHeads * seqLen * qHeadDim;
      args.batch_stride_v = (ck_tile::index_t)numKVHeads * seqLen * vHeadDim;
      args.batch_stride_bias = hasMask ? (ck_tile::index_t)seqLen * seqLen : 0;
      args.batch_stride_o = (ck_tile::index_t)numHeads * seqLen * vHeadDim;
      args.window_size_left = -1;
      args.window_size_right = -1;
      args.mask_type = static_cast<ck_tile::index_t>(mask_enum::no_mask);
      args.min_seqlen_q = 0;
      args.p_drop = 0.0f;
      args.s_randval = false;
      args.drop_seed_offset = std::pair<uint64_t, uint64_t>{0, 0};

      // fmha_fwd returns a negative value if no generated kernel supports this shape/config.
      // ck_tile can also throw (std::runtime_error) if a kernel launch itself fails - e.g. a
      // device that slipped past the arch gating with no compiled code object. Either way,
      // permanently fall back to the plain attention kernel for this handle so we don't pay for
      // the attempt (or the bias materialization above) again on every batch.
      float ckResult = -1.0f;
      string ckFailure;
      // Note on a speedup deliberately left on the table: because a bias is present here, CK's
      // dispatch selects its synchronous QRKSVS pipeline, not the asynchronous QRKSVSAsync one it
      // uses when there is no bias. The async pipeline supports bias perfectly well and is much
      // faster (on gfx942, 195 vs 239 us per call, worth roughly 8-12% whole-net on masked boards)
      // with no accuracy cost, but CK's kernel codegen never emits that combination, so taking it
      // means instantiating the kernel ourselves. That was tried and works, but the async pipeline
      // only compiles for CDNA - its LDS-direct loads do not exist on RDNA - so it would speed up
      // datacenter cards while adding a second place that tracks CK's internal pipeline names.
      // Revisit if CK starts emitting async+bias itself, or gains RDNA support.
      try {
        ckResult = fmha_fwd(traits, args, ck_tile::stream_config{cudaHandles->stream.stream});
      }
      catch(const std::exception& e) {
        ckFailure = e.what();
      }
      if(ckResult >= 0.0f) {
        usedSDPA = true;
        if(!cudaHandles->loggedUsingCkFmha) {
          cudaHandles->loggedUsingCkFmha = true;
          if(cudaHandles->logger != NULL)
            cudaHandles->logger->write("ROCm backend: using CK fused attention");
        }
      }
      else {
        cudaHandles->fusedAttentionRuntimeDisabled = true;
        if(cudaHandles->logger != NULL) {
          cudaHandles->logger->write(
            "ROCm backend: CK fused attention unavailable" +
            (ckFailure.empty() ? string(" (unsupported shape/config)") : (": " + ckFailure)) +
            (useDot2Attention ? "; using the dot2 attention kernel instead" : "; using the plain attention kernel instead"));
        }
      }
    }
    // Report once if rocmDisableFusedAttention is the only reason the CK path is not taken, so
    // that the knob can be distinguished from an arch or shape that never supported it anyway.
    if(usingFP16 && cudaHandles->disableFusedAttention && cudaHandles->ckFmhaArchSupported &&
       !dot2PreferredForShape &&
       !cudaHandles->loggedCkFmhaDisabled) {
      cudaHandles->loggedCkFmhaDisabled = true;
      if(cudaHandles->logger != NULL)
        cudaHandles->logger->write(string(
          "ROCm backend: rocmDisableFusedAttention is set, using the ") +
          (useDot2Attention ? "dot2" : "plain") +
          " attention kernel instead of the CK fused attention path that would otherwise have been used");
    }
#endif
    // dot2 attention (see useDot2Attention above), when the CK path was not taken or failed.
    if(!usedSDPA && useDot2Attention) {
      if(!dot2Prepped)
        runDot2Prep();
      rocmDot2Attention(
        (const half*)qPtr, (const half*)dot2KcBuf->buf, (const half*)dot2VcBuf->buf, (const short*)dot2PermBuf->buf,
        (half*)attnOutBuf.buf, batchSize, seqLen, numHeads, numKVHeads, qHeadDim, qStrideElts,
        cudaHandles->numMultiprocessors, cudaHandles->waveSize, cudaHandles->stream);
      CUDA_ERR(name.c_str(), hipPeekAtLastError());
      // Not SDPA proper, but it is what keeps the plain fallback below from running.
      usedSDPA = true;
      if(!cudaHandles->loggedUsingDot2Attention) {
        cudaHandles->loggedUsingDot2Attention = true;
        if(cudaHandles->logger != NULL)
          cudaHandles->logger->write("ROCm backend: using dot2 attention");
      }
    }
#endif

    if(!usedSDPA) {
      if(!usingFP16) {
        customCudaFlashAttention(
          (const float*)qPtr, (const float*)kPtr, (const float*)vPtr,
          (const float*)maskBuf, (float*)attnOutBuf.buf,
          batchSize, seqLen, numHeads, numKVHeads, qHeadDim, vHeadDim,cudaHandles->stream);
      }
      else {
        customCudaFlashAttention(
          (const half*)qPtr, (const half*)kPtr, (const half*)vPtr,
          (const half*)maskBuf, (half*)attnOutBuf.buf,
          batchSize, seqLen, numHeads, numKVHeads, qHeadDim, vHeadDim,cudaHandles->stream);
      }
      CUDA_ERR(name.c_str(), cudaPeekAtLastError());
    }

#ifdef KATAGO_FASTCUDA
    if(cudaHandles->momentsRecorder != nullptr)
      cudaHandles->momentsRecorder->add(
        cudaHandles, cudaHandles->momentsRecorder->out, name, attnOutBuf.buf, maskBuf, batchSize, seqLen, numHeads * vHeadDim);
#endif

    // Step 5 and 6: Output projection and residual addition.
    // attnOutBuf is [numHeads*vHeadDim, seqLen*batchSize] col-major
    // outProj maps to [inChannels, seqLen*batchSize]
    // With no mask the residual add folds into the projection GEMM (beta=1). With a mask the add
    // must stay a separate masked kernel: the attention outputs are nonzero at off-board query
    // positions (the bias masks only keys), so an unmasked beta=1 add would let off-board trunk
    // values grow block over block. Downstream consumers do re-zero off-board positions, but once
    // an off-board value overflows FP16 to infinity, the masking multiply produces inf * 0 = NaN,
    // which then propagates into on-board results. FP32 cannot realistically overflow but takes
    // the same masked path so both precisions behave identically.
    if(maskBuf == NULL) {
      // Also leave the updated trunk's row statistics for the next block if it uses them.
      const bool produceRowSumSq = trunkRowSumSq != NULL && trunkRowSumSq->produce;
      outProj.apply(
        cudaHandles, scratch, matBatchSize, attnOutBuf.buf, trunkBuf, workspaceBuf, workspaceBytes, true,
        produceRowSumSq ? trunkRowSumSq->buf : nullptr);
      if(trunkRowSumSq != NULL)
        trunkRowSumSq->valid = produceRowSumSq;
      CUDA_ERR(name.c_str(), cudaPeekAtLastError());
    }
    else {
      outProj.apply(cudaHandles, scratch, matBatchSize, attnOutBuf.buf, trunkScratchBuf, workspaceBuf, workspaceBytes);

#ifdef DEBUG_INTERMEDIATE_VALUES
      CudaUtils::debugPrint3D(KATAGO_GPU_BACKEND_NAME " Attn outProj", trunkScratchBuf, batchSize, inChannels, seqLen, usingNHWC, usingFP16, maskBuf);
#endif

      if(pendingTrunkDelta != NULL) {
        // Defer the add so the next block can fuse it into its pre-norm.
        *pendingTrunkDelta = trunkScratchBuf;
      }
      // NHWC: trunk is [N, XY, C], mask is [N, XY]
      else if(!usingFP16) {
        customCudaMaskedResidualAddNHWC((float*)trunkBuf, (const float*)trunkScratchBuf, (const float*)maskBuf, batchSize, seqLen, inChannels,cudaHandles->stream);
      }
      else {
        customCudaMaskedResidualAddNHWC((half*)trunkBuf, (const half*)trunkScratchBuf, (const half*)maskBuf, batchSize, seqLen, inChannels,cudaHandles->stream);
      }
      CUDA_ERR(name.c_str(), cudaPeekAtLastError());
    }

#ifdef DEBUG_INTERMEDIATE_VALUES
    CudaUtils::debugPrint3D(KATAGO_GPU_BACKEND_NAME " Attn residual", trunkBuf, batchSize, inChannels, seqLen, usingNHWC, usingFP16, maskBuf);
#endif
  }
};

//------------------------------------------------------------------------------

struct TransformerFFNBlock {
  const string name;
  const int numChannels;
  const int ffnChannels;
  const bool useSwiGLU;

  const int nnXLen;
  const int nnYLen;
  const bool usingFP16;
  const bool usingNHWC;

  const TransformerRMSNormLayer preLN;
  const MatMulLayer linear2;

  // linear1 and the gate share the same shape and input, so their weights are packed
  // contiguously: in-major for the unfused strided-batched GEMM path, or out-major
  // (transposed) when the CUTLASS fused kernel is used. Whether the fused kernel runs is
  // decided once at construction, since its shape support depends only on dimensions and
  // alignment, so only one layout is ever uploaded and the fused path never falls back at
  // apply time.
  SharedDeviceBuf ffnPackedWeights;
#if defined(KATAGO_GPU_CUDA) && defined(USE_CUTLASS_FUSED_FFN)
  bool usingFusedFFN = false;
#endif
  // ROCm only: additionally, when the fused GEMM kernels are enabled for FP16, the out-major linear1
  // and gate weights interleaved by row for RocmGemmOp::SWIGLU, whose GEMM computes the SwiGLU
  // result directly. It competes with the unfused hipBLAS path (see rocmTokenGemmFusedOrHipblas).
  SharedDeviceBuf ffnSwiGLUWeights;

  // ROCm: whether ffnSwiGLUWeights exist. Then preLN's gain is folded into the linear1 and gate
  // weights, and preLN, where it still runs, normalizes with a unit gain: on exact boards the fused
  // GEMM normalizes its input rows itself (RocmGemmEpilogueParams::rmsRowSumSq), replacing the
  // RMSNorm kernel.
  static bool foldsPreLNGain(CudaHandles* cudaHandles, const TransformerFFNDesc* desc, bool useFP16) {
#if defined(KATAGO_GPU_HIP) && !defined(DEBUG_INTERMEDIATE_VALUES)
    return useFP16 && cudaHandles->fusedGemmEnabled && desc->ffnChannels % 8 == 0 && desc->numChannels % 8 == 0;
#else
    (void)cudaHandles; (void)desc; (void)useFP16;
    return false;
#endif
  }

#ifdef KATAGO_GPU_HIP
  // Exact boards: whether the SwiGLU GEMM can apply preLN from the trunk's row statistics, as for
  // TransformerAttentionBlock::usesTrunkRowSumSq.
  bool usesTrunkRowSumSq(const CudaHandles* cudaHandles, int batchSize) const {
    if(ffnSwiGLUWeights.buf == nullptr || numChannels % 32 != 0)
      return false;
    return !rocmFusedGemmChoseHipblas(
      cudaHandles, batchSize * nnXLen * nnYLen, 2 * ffnChannels, numChannels, numChannels, ffnChannels,
      RocmGemmOp::SWIGLU, true);
  }
#endif

  TransformerFFNBlock() = delete;
  TransformerFFNBlock(const TransformerFFNBlock&) = delete;
  TransformerFFNBlock& operator=(const TransformerFFNBlock&) = delete;

  TransformerFFNBlock(
    CudaHandles* cudaHandles,
    const TransformerFFNDesc* desc,
    int nnX,
    int nnY,
    bool useFP16,
    bool useNHWC
  ) :
    name(desc->name),
    numChannels(desc->numChannels),
    ffnChannels(desc->ffnChannels),
    useSwiGLU(desc->useSwiGLU),
    nnXLen(nnX),
    nnYLen(nnY),
    usingFP16(useFP16),
    usingNHWC(useNHWC),
    preLN(cudaHandles, &desc->preLN, useFP16, foldsPreLNGain(cudaHandles, desc, useFP16)),
    linear2(cudaHandles, &desc->linear2, useFP16, true)
  {
    if(!useSwiGLU) {
      throw StringError("Non-SwiGLU transformer FFN is not yet supported in " KATAGO_GPU_BACKEND_NAME " backend");
    }
    if(!useNHWC) {
      throw StringError("Transformer blocks with NCHW layout are not yet supported by the " KATAGO_GPU_BACKEND_NAME " backend");
    }
    testAssert(desc->linearGate.inChannels == desc->linear1.inChannels);
    testAssert(desc->linearGate.outChannels == desc->linear1.outChannels);
    testAssert(desc->linear1.inChannels == numChannels);
    testAssert(desc->linear1.outChannels == ffnChannels);
#if defined(KATAGO_GPU_CUDA) && defined(USE_CUTLASS_FUSED_FFN)
    if(cudaHandles->fusedFFNEnabled && useFP16) {
      usingFusedFFN = CudaFusedFFN::supportsShape(ffnChannels, numChannels);
      if(!usingFusedFFN && !cudaHandles->loggedFusedFFNRejected) {
        cudaHandles->loggedFusedFFNRejected = true;
        if(cudaHandles->logger != NULL)
          cudaHandles->logger->write(
            "Cuda backend: CUTLASS fused FFN kernel does not support this FFN shape (channels " +
            Global::intToString(numChannels) + " -> " + Global::intToString(ffnChannels) +
            "), using the unfused path");
      }
    }
    if(usingFusedFFN) {
      if(!cudaHandles->loggedUsingFusedFFN) {
        cudaHandles->loggedUsingFusedFFN = true;
        if(cudaHandles->logger != NULL)
          cudaHandles->logger->write("Cuda backend: using CUTLASS fused FFN kernel");
      }
      // Desc weights are in-major ([inC][outC] flat, what the cuBLAS path consumes directly),
      // so transpose each to out-major for the fused kernel.
      const int inC = numChannels;
      const int outC = ffnChannels;
      vector<float> packedT((size_t)2 * outC * inC);
      for(int o = 0; o < outC; o++) {
        for(int i = 0; i < inC; i++) {
          packedT[(size_t)o * inC + i] = desc->linear1.weights[(size_t)i * outC + o];
          packedT[(size_t)outC * inC + (size_t)o * inC + i] = desc->linearGate.weights[(size_t)i * outC + o];
        }
      }
      ffnPackedWeights = mallocAndCopyToDeviceMaybeShared(
        name + ":ffnFusedPacked",
        [&](void*& b){ CudaUtils::mallocAndCopyToDevice(name + ":ffnFusedPacked", packedT, b, useFP16); },
        desc, SharedWeightsKind::FFN_FUSED_PACKED, useFP16, cudaHandles->shareModelWeights);
    }
    else
#endif
    {
      vector<float> packed;
      packed.reserve(desc->linear1.weights.size() * 2);
      packed.insert(packed.end(), desc->linear1.weights.begin(), desc->linear1.weights.end());
      packed.insert(packed.end(), desc->linearGate.weights.begin(), desc->linearGate.weights.end());
      const bool foldGain = foldsPreLNGain(cudaHandles, desc, useFP16);
      if(foldGain) {
        // Each of the two [numChannels][ffnChannels] halves: input channel i scales by the gain.
        for(size_t part = 0; part < 2; part++)
          for(int i = 0; i < numChannels; i++)
            for(int o = 0; o < ffnChannels; o++)
              packed[(part * numChannels + i) * ffnChannels + o] *= desc->preLN.weight[i];
      }
      ffnPackedWeights = mallocAndCopyToDeviceMaybeShared(
        name + ":ffnPacked",
        [&](void*& b){ CudaUtils::mallocAndCopyToDevice(name + ":ffnPacked", packed, b, useFP16); },
        desc, SharedWeightsKind::FFN_PACKED, useFP16, cudaHandles->shareModelWeights);
      if(foldGain) {
        // Out-major, linear1 and gate rows interleaved: row 2c is linear1's channel c, row 2c+1 the gate's.
        const size_t gateOffset = (size_t)numChannels * ffnChannels;
        vector<float> interleaved((size_t)2 * ffnChannels * numChannels);
        for(int c = 0; c < ffnChannels; c++) {
          for(int i = 0; i < numChannels; i++) {
            interleaved[(size_t)(2 * c) * numChannels + i] = packed[(size_t)i * ffnChannels + c];
            interleaved[(size_t)(2 * c + 1) * numChannels + i] = packed[gateOffset + (size_t)i * ffnChannels + c];
          }
        }
        ffnSwiGLUWeights = mallocAndCopyToDeviceMaybeShared(
          name + ":ffnSwiGLU",
          [&](void*& b){ CudaUtils::mallocAndCopyToDevice(name + ":ffnSwiGLU", interleaved, b, useFP16); },
          desc, SharedWeightsKind::FFN_SWIGLU_OUT_MAJOR, useFP16, cudaHandles->shareModelWeights);
      }
    }
  }

  ~TransformerFFNBlock()
  {}

  size_t requiredWorkspaceBytes(
    CudaHandles* cudaHandles,
    int batchSize
  ) const {
    (void)cudaHandles;
    (void)batchSize;
    return 0;
  }

  // pendingTrunkDelta, trunkRowSumSq: see TransformerAttentionBlock::apply. outNorm (exact boards
  // only, maskBuf null): also applies outNorm to the updated trunk into outNormBuf, fused into the
  // linear2 GEMM where possible (the stack's final norm, see BlockStack::apply).
  void apply(
    CudaHandles* cudaHandles,
    ScratchBuffers* scratch,
    int batchSize,
    void* trunkBuf,
    void* trunkScratchBuf,
    void* maskBuf,
    float* maskSumBuf,
    void* workspaceBuf,
    size_t workspaceBytes,
    void** pendingTrunkDelta = NULL,
    TrunkRowSumSq* trunkRowSumSq = NULL,
    const BatchNormLayer* outNorm = NULL,
    void* outNormBuf = NULL
  ) const {
    testAssert(outNorm == NULL || maskBuf == NULL);
    (void)maskSumBuf;

    int seqLen = nnXLen * nnYLen;
    int matBatchSize = batchSize * seqLen;

    // Step 1: RMSNorm, with any deferred residual add fused in. On exact boards with the CK SwiGLU
    // GEMM, that GEMM applies it itself from the trunk's row statistics (see foldsPreLNGain and
    // TrunkRowSumSq), unless its hipBLAS candidate runs, which applies preLN first.
    const void* pendingDeltaIn = (pendingTrunkDelta != NULL) ? *pendingTrunkDelta : NULL;
#ifdef KATAGO_GPU_HIP
    const bool preLNInFFNGemm =
      maskBuf == NULL && pendingDeltaIn == NULL && trunkRowSumSq != NULL && usesTrunkRowSumSq(cudaHandles, batchSize);
    if(preLNInFFNGemm && !trunkRowSumSq->valid) {
      rocmRowSumSq((const half*)trunkBuf, trunkRowSumSq->buf, matBatchSize, numChannels, cudaHandles->stream);
      trunkRowSumSq->valid = true;
    }
#else
    const bool preLNInFFNGemm = false;
    (void)trunkRowSumSq;
#endif
    auto runPreLN = [&]() {
      preLN.apply(cudaHandles, batchSize, seqLen, trunkBuf, trunkScratchBuf, maskBuf, pendingDeltaIn);
    };
    if(!preLNInFFNGemm)
      runPreLN();
    if(pendingTrunkDelta != NULL)
      *pendingTrunkDelta = NULL;

#ifdef DEBUG_INTERMEDIATE_VALUES
    CudaUtils::debugPrint3D(KATAGO_GPU_BACKEND_NAME " FFN RMSNorm out", trunkScratchBuf, batchSize, numChannels, seqLen, usingNHWC, usingFP16, maskBuf);
#endif
#ifdef KATAGO_FASTCUDA
    if(cudaHandles->momentsRecorder != nullptr)
      cudaHandles->momentsRecorder->add(
        cudaHandles, cudaHandles->momentsRecorder->in, name, trunkScratchBuf, maskBuf, batchSize, seqLen, numChannels);
#endif

    // Steps 2 and 3: linear1 and gate projections, then SwiGLU combining them. When chosen at
    // construction, the CUTLASS fused dual GEMM (CUDA) or a fused GEMM with a SwiGLU epilogue (ROCm,
    // if it times faster) computes all three in one kernel with no intermediate global memory
    // traffic. Otherwise one strided-batched GEMM over the shared input runs both projections, then a
    // separate SwiGLU kernel.
    //Max-batch-sized. See the scratch-sizing note at the attention q/k/v buffers.
    // The gate half starts at a 16-byte boundary: the FP16 SwiGLU kernel reads it as half2, which an
    // odd ffnChannels times an odd batch and board size would otherwise misalign.
    const size_t gateOffsetBytes = (scratch->getBufSizeXY(ffnChannels) + 15) / 16 * 16;
    SizedBuf<void*> ffnBuf(scratch->allocator, gateOffsetBytes + scratch->getBufSizeXY(ffnChannels));
    void* gatePtr = (char*)ffnBuf.buf + gateOffsetBytes;
    bool usedFusedFFN = false;
#if defined(KATAGO_GPU_CUDA) && defined(USE_CUTLASS_FUSED_FFN)
    if(usingFusedFFN) {
      // Same output-element-count limit the unfused SwiGLU path enforces below, for parity
      // and so CUTLASS's int-based problem coordinates stay comfortably in range.
      if((size_t)ffnChannels * (size_t)matBatchSize > (size_t)TensorLimits::MAX_ELEMENTS_INT32_INDEXED)
        throw StringError(KATAGO_GPU_BACKEND_NAME " fused FFN element count exceeds the 32-bit limit");
      const half* w1 = (const half*)ffnPackedWeights.buf;
      const half* wGate = w1 + (size_t)ffnChannels * numChannels;
      CudaFusedFFN::runSwiGLU(
        (const half*)trunkScratchBuf, w1, wGate, (half*)ffnBuf.buf,
        matBatchSize, ffnChannels, numChannels, cudaHandles->stream);
      CUDA_ERR(name.c_str(), cudaPeekAtLastError());
      usedFusedFFN = true;
    }
#endif
    auto runUnfused = [&]() {
      {
        const size_t eltBytes = usingFP16 ? sizeof(cublas_half_t) : sizeof(float);
        const long long strideElts = (long long)(gateOffsetBytes / eltBytes);
        applySharedInputStridedMatMuls(
          cudaHandles, scratch, usingFP16, name,
          ffnChannels, matBatchSize, numChannels,
          ffnPackedWeights.buf, trunkScratchBuf, ffnBuf.buf, strideElts, ffnChannels, 2
        );
      }

      if((size_t)ffnChannels * (size_t)matBatchSize > (size_t)TensorLimits::MAX_ELEMENTS_INT32_INDEXED)
        throw StringError(KATAGO_GPU_BACKEND_NAME " SwiGLU element count exceeds the 32-bit index limit used by the kernel");
      int totalSize = (int)((size_t)ffnChannels * matBatchSize);
      if(!usingFP16) {
        customCudaSwiGLU((const float*)ffnBuf.buf, (const float*)gatePtr, (float*)ffnBuf.buf, totalSize,cudaHandles->stream);
      }
      else {
        customCudaSwiGLU((const half*)ffnBuf.buf, (const half*)gatePtr, (half*)ffnBuf.buf, totalSize,cudaHandles->stream);
      }
      CUDA_ERR(name.c_str(), cudaPeekAtLastError());
    };
#ifdef KATAGO_GPU_HIP
    if(ffnSwiGLUWeights.buf != nullptr) {
      RocmGemmEpilogueParams params;
      params.rmsRowSumSq = preLNInFFNGemm ? trunkRowSumSq->buf : nullptr;
      params.rmsEpsilon = preLN.epsilon;
      auto runPreLNAndUnfused = [&]() {
        if(preLNInFFNGemm)
          runPreLN();
        runUnfused();
      };
      rocmTokenGemmFusedOrHipblas(
        cudaHandles, name, ffnSwiGLUWeights.buf, 2 * ffnChannels, numChannels,
        preLNInFFNGemm ? trunkBuf : trunkScratchBuf, numChannels, ffnBuf.buf, ffnChannels, matBatchSize,
        RocmGemmOp::SWIGLU, runPreLNAndUnfused, &params);
    }
    else
#endif
    if(!usedFusedFFN)
      runUnfused();

#ifdef DEBUG_INTERMEDIATE_VALUES
    CudaUtils::debugPrint2D(KATAGO_GPU_BACKEND_NAME " FFN SwiGLU", ffnBuf.buf, matBatchSize, ffnChannels, usingFP16);
#endif
#ifdef KATAGO_FASTCUDA
    if(cudaHandles->momentsRecorder != nullptr)
      cudaHandles->momentsRecorder->add(
        cudaHandles, cudaHandles->momentsRecorder->out, name, ffnBuf.buf, maskBuf, batchSize, seqLen, ffnChannels);
#endif

    // Step 4 and 5: linear2 projection back to trunk channels, and residual addition.
    // Same masking logic as the attention block's output projection: fuse the residual into the
    // GEMM only when there is no mask.
    if(maskBuf == NULL) {
#if defined(KATAGO_GPU_HIP) && !defined(DEBUG_INTERMEDIATE_VALUES)
      // The stack's final norm in linear2's epilogue; nothing after this block needs row statistics.
      if(outNorm != NULL && linear2.canApplyAddNormAct() && outNorm->usingFP16 && outNorm->usingNHWC) {
        linear2.applyAddNormAct(
          cudaHandles, batchSize, seqLen, ffnBuf.buf, trunkBuf, NULL,
          outNorm->mergedScaleBuf.buf, outNorm->mergedBiasBuf.buf, outNorm->activation, outNormBuf);
        if(trunkRowSumSq != NULL)
          trunkRowSumSq->valid = false;
        CUDA_ERR(name.c_str(), cudaPeekAtLastError());
        return;
      }
#endif
      // Also leave the updated trunk's row statistics for the next block if it uses them.
      const bool produceRowSumSq = trunkRowSumSq != NULL && trunkRowSumSq->produce;
      linear2.apply(
        cudaHandles, scratch, matBatchSize, ffnBuf.buf, trunkBuf, workspaceBuf, workspaceBytes, true,
        produceRowSumSq ? trunkRowSumSq->buf : nullptr);
      if(trunkRowSumSq != NULL)
        trunkRowSumSq->valid = produceRowSumSq;
      CUDA_ERR(name.c_str(), cudaPeekAtLastError());
      if(outNorm != NULL)
        outNorm->apply(cudaHandles,batchSize,trunkBuf,maskBuf,outNormBuf);
    }
    else {
      linear2.apply(cudaHandles, scratch, matBatchSize, ffnBuf.buf, trunkScratchBuf, workspaceBuf, workspaceBytes, false);

      if(pendingTrunkDelta != NULL) {
        // Defer the add so the next block can fuse it into its pre-norm.
        *pendingTrunkDelta = trunkScratchBuf;
      }
      // trunk += trunkScratch * mask
      else if(!usingFP16) {
        customCudaMaskedResidualAddNHWC((float*)trunkBuf, (const float*)trunkScratchBuf, (const float*)maskBuf, batchSize, seqLen, numChannels,cudaHandles->stream);
      }
      else {
        customCudaMaskedResidualAddNHWC((half*)trunkBuf, (const half*)trunkScratchBuf, (const half*)maskBuf, batchSize, seqLen, numChannels,cudaHandles->stream);
      }
      CUDA_ERR(name.c_str(), cudaPeekAtLastError());
    }

#ifdef DEBUG_INTERMEDIATE_VALUES
    CudaUtils::debugPrint3D(KATAGO_GPU_BACKEND_NAME " FFN residual", trunkBuf, batchSize, numChannels, seqLen, usingNHWC, usingFP16, maskBuf);
#endif
  }
};

//------------------------------------------------------------------------------

BlockStack::BlockStack(
  CudaHandles* cudaHandles,
  CudnnManager* manager,
  int nBlocks,
  int trunkChannels,
  const std::vector<std::pair<int, unique_ptr_void>>& descBlocks,
  int nnX,
  int nnY,
  bool useFP16,
  bool useNHWC
) :
  numBlocks(nBlocks),
  trunkNumChannels(trunkChannels),
  nnXLen(nnX),
  nnYLen(nnY),
  usingFP16(useFP16),
  usingNHWC(useNHWC)
{
  testAssert(numBlocks == descBlocks.size());
  for(int i = 0; i<numBlocks; i++) {
#ifdef KATAGO_FASTCUDA
    if(useFP16 && useNHWC && cudaHandles->fastMode != fc::Mode::Off) {
      int consumed = 0;
      std::shared_ptr<fc::Stack> stack;
      if(cudaHandles->keepNextPairInFP16 && descBlocks[i].first == TRANSFORMER_ATTENTION_BLOCK_KIND)
        cudaHandles->keepNextPairInFP16 = false;
      else
        stack = fc::makeStack(
          10*cudaHandles->majorComputeCapability + cudaHandles->minorComputeCapability,
          trunkChannels, nnXLen, nnYLen, descBlocks, i, consumed, cudaHandles->stream, cudaHandles->calibration.get());
      if(stack) {
        testAssert(consumed > 0 && consumed <= numBlocks-i);
        blocks.emplace_back(FAST_STACK_KIND,make_unique_void(new FastStack(std::move(stack))));
        cudaHandles->hasFastStack = true;
        i += consumed-1;
        continue;
      }
    }
#endif
    if(descBlocks[i].first == ORDINARY_BLOCK_KIND) {
      ResidualBlockDesc* blockDesc = (ResidualBlockDesc*)descBlocks[i].second.get();
      unique_ptr_void blockPtr = make_unique_void(
        new ResidualBlock(
          cudaHandles,
          manager,
          blockDesc,
          nnXLen,
          nnYLen,
          useFP16,
          useNHWC
        )
      );
      blocks.emplace_back(ORDINARY_BLOCK_KIND,std::move(blockPtr));
    }
    else if(descBlocks[i].first == GLOBAL_POOLING_BLOCK_KIND) {
      GlobalPoolingResidualBlockDesc* blockDesc = (GlobalPoolingResidualBlockDesc*)descBlocks[i].second.get();
      unique_ptr_void blockPtr = make_unique_void(
        new GlobalPoolingResidualBlock(
          cudaHandles,
          manager,
          blockDesc,
          nnXLen,
          nnYLen,
          useFP16,
          useNHWC
        )
      );
      blocks.emplace_back(GLOBAL_POOLING_BLOCK_KIND,std::move(blockPtr));
    }
    else if(descBlocks[i].first == NESTED_BOTTLENECK_BLOCK_KIND) {
      NestedBottleneckResidualBlockDesc* blockDesc = (NestedBottleneckResidualBlockDesc*)descBlocks[i].second.get();
      unique_ptr_void blockPtr = make_unique_void(
        new NestedBottleneckResidualBlock(
          cudaHandles,
          manager,
          blockDesc,
          nnXLen,
          nnYLen,
          useFP16,
          useNHWC
        )
      );
      blocks.emplace_back(NESTED_BOTTLENECK_BLOCK_KIND,std::move(blockPtr));
    }
    else if(descBlocks[i].first == TRANSFORMER_ATTENTION_BLOCK_KIND) {
      TransformerAttentionDesc* blockDesc = (TransformerAttentionDesc*)descBlocks[i].second.get();
      unique_ptr_void blockPtr = make_unique_void(
        new TransformerAttentionBlock(
          cudaHandles,
          blockDesc,
          nnXLen,
          nnYLen,
          useFP16,
          useNHWC
        )
      );
      blocks.emplace_back(TRANSFORMER_ATTENTION_BLOCK_KIND, std::move(blockPtr));
    }
    else if(descBlocks[i].first == TRANSFORMER_FFN_BLOCK_KIND) {
      TransformerFFNDesc* blockDesc = (TransformerFFNDesc*)descBlocks[i].second.get();
      unique_ptr_void blockPtr = make_unique_void(
        new TransformerFFNBlock(
          cudaHandles,
          blockDesc,
          nnXLen,
          nnYLen,
          useFP16,
          useNHWC
        )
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

size_t BlockStack::requiredWorkspaceBytes(
  CudaHandles* cudaHandles,
  int batchSize
) const {
  size_t bytes = 0;
  size_t b;

  for(int i = 0; i<blocks.size(); i++) {
#ifdef KATAGO_FASTCUDA
    if(blocks[i].first == FAST_STACK_KIND) {
      const auto& stack = *static_cast<const FastStack*>(blocks[i].second.get());
      bytes = std::max(bytes,fc::workspaceBytes(*stack,batchSize));
      continue;
    }
#endif
    if(blocks[i].first == ORDINARY_BLOCK_KIND) {
      ResidualBlock* block = (ResidualBlock*)blocks[i].second.get();
      b = block->requiredWorkspaceBytes(cudaHandles,batchSize);
      bytes = std::max(bytes,b);
    }
    else if(blocks[i].first == GLOBAL_POOLING_BLOCK_KIND) {
      GlobalPoolingResidualBlock* block = (GlobalPoolingResidualBlock*)blocks[i].second.get();
      b = block->requiredWorkspaceBytes(cudaHandles,batchSize);
      bytes = std::max(bytes,b);
    }
    else if(blocks[i].first == NESTED_BOTTLENECK_BLOCK_KIND) {
      NestedBottleneckResidualBlock* block = (NestedBottleneckResidualBlock*)blocks[i].second.get();
      b = block->requiredWorkspaceBytes(cudaHandles,batchSize);
      bytes = std::max(bytes,b);
    }
    else if(blocks[i].first == TRANSFORMER_ATTENTION_BLOCK_KIND) {
      TransformerAttentionBlock* block = (TransformerAttentionBlock*)blocks[i].second.get();
      b = block->requiredWorkspaceBytes(cudaHandles, batchSize);
      bytes = std::max(bytes, b);
    }
    else if(blocks[i].first == TRANSFORMER_FFN_BLOCK_KIND) {
      TransformerFFNBlock* block = (TransformerFFNBlock*)blocks[i].second.get();
      b = block->requiredWorkspaceBytes(cudaHandles, batchSize);
      bytes = std::max(bytes, b);
    }
    else {
      ASSERT_UNREACHABLE;
    }
  }
  return bytes;
}

void BlockStack::apply(
  CudaHandles* cudaHandles,
  ScratchBuffers* scratch,
  int batchSize,
  void* maskBuf,
  float* maskSumBuf,
  void* trunkBuf,
  void* trunkScratchBuf,
  void* workspaceBuf,
  size_t workspaceBytes,
  const BatchNormLayer* finalNorm,
  void* finalNormBuf
) const {
  // Set once finalNorm has been handed to the last block.
  bool finalNormDone = finalNorm == NULL;

  // Consecutive transformer blocks on the masked path defer each block's residual add and fuse
  // it into the next block's pre-norm (one kernel instead of two, one less trunk round trip).
  // pendingDelta points at the deferred delta (in trunkScratchBuf) when one is outstanding,
  // and it must be flushed into trunkBuf before anything other than a transformer block reads trunk.
  void* pendingDelta = NULL;
  auto flushPendingDelta = [&]() {
    if(pendingDelta == NULL)
      return;
    if(!usingFP16)
      customCudaMaskedResidualAddNHWC((float*)trunkBuf, (const float*)pendingDelta, (const float*)maskBuf, batchSize, nnXLen*nnYLen, trunkNumChannels,cudaHandles->stream);
    else
      customCudaMaskedResidualAddNHWC((half*)trunkBuf, (const half*)pendingDelta, (const half*)maskBuf, batchSize, nnXLen*nnYLen, trunkNumChannels,cudaHandles->stream);
    CUDA_ERR("BlockStack::flushPendingDelta", cudaPeekAtLastError());
    pendingDelta = NULL;
  };
  void** pendingDeltaArg = cudaHandles->fuseResidualNorm ? &pendingDelta : NULL;
#ifdef DEBUG_INTERMEDIATE_VALUES
  // Deferral would make the residual debug prints inside the transformer blocks show a stale
  // trunk, so disable it entirely when debug printing is compiled in.
  pendingDeltaArg = NULL;
#endif
  // ROCm, exact boards: see TrunkRowSumSq. Stays valid only across transformer blocks.
  TrunkRowSumSq trunkRowSumSq;
  std::unique_ptr<SizedBuf<void*>> trunkRowSumSqBuf;
#if defined(KATAGO_GPU_HIP) && !defined(DEBUG_INTERMEDIATE_VALUES)
  if(usingFP16 && maskBuf == NULL && cudaHandles->fusedGemmEnabled && trunkNumChannels % 32 == 0) {
    trunkRowSumSqBuf = std::make_unique<SizedBuf<void*>>(scratch->allocator, scratch->getBufSizeXYFloat(trunkNumChannels / 32));
    trunkRowSumSq.buf = (float*)trunkRowSumSqBuf->buf;
  }
#endif
  TrunkRowSumSq* trunkRowSumSqArg = trunkRowSumSq.buf != nullptr ? &trunkRowSumSq : NULL;

  // Set when the previous block (a nested bottleneck one) left the current nested bottleneck block's
  // preBN of the trunk in trunkScratchBuf.
  bool trunkScratchHoldsNorm = false;
  for(int i = 0; i<blocks.size(); i++) {
#ifdef DEBUG_INTERMEDIATE_VALUES
    CudaUtils::debugPrint3D(KATAGO_GPU_BACKEND_NAME " Blockstack block " + Global::intToString(i), trunkBuf, batchSize, trunkNumChannels, nnXLen*nnYLen, usingNHWC, usingFP16, maskBuf);
#endif
    const bool isLast = i + 1 == (int)blocks.size();
    const bool inputNormed = trunkScratchHoldsNorm;
#if defined(KATAGO_GPU_HIP) && !defined(DEBUG_INTERMEDIATE_VALUES)
    if(trunkRowSumSqArg != NULL) {
      trunkRowSumSq.produce = false;
      if(!isLast && blocks[i+1].first == TRANSFORMER_ATTENTION_BLOCK_KIND)
        trunkRowSumSq.produce = ((TransformerAttentionBlock*)blocks[i+1].second.get())->usesTrunkRowSumSq(cudaHandles, batchSize);
      else if(!isLast && blocks[i+1].first == TRANSFORMER_FFN_BLOCK_KIND)
        trunkRowSumSq.produce = ((TransformerFFNBlock*)blocks[i+1].second.get())->usesTrunkRowSumSq(cudaHandles, batchSize);
    }
#endif
    trunkScratchHoldsNorm = false;

#ifdef KATAGO_FASTCUDA
    if(blocks[i].first == FAST_STACK_KIND) {
      flushPendingDelta();
      const auto& stack = *static_cast<const FastStack*>(blocks[i].second.get());
      testAssert(workspaceBytes >= fc::workspaceBytes(*stack,batchSize));
      fc::evaluateStack(*stack,cudaHandles->stream,batchSize,trunkBuf,maskBuf,workspaceBuf);
      CUDA_ERR("BlockStack::evaluateStack",cudaPeekAtLastError());
      continue;
    }
#endif
    if(blocks[i].first == ORDINARY_BLOCK_KIND) {
      flushPendingDelta();
      trunkRowSumSq.valid = false;
      ResidualBlock* block = (ResidualBlock*)blocks[i].second.get();
      block->apply(
        cudaHandles,
        scratch,
        batchSize,
        trunkBuf,
        trunkScratchBuf,
        maskBuf,
        workspaceBuf,
        workspaceBytes
      );
    }
    else if(blocks[i].first == GLOBAL_POOLING_BLOCK_KIND) {
      flushPendingDelta();
      trunkRowSumSq.valid = false;
      GlobalPoolingResidualBlock* block = (GlobalPoolingResidualBlock*)blocks[i].second.get();
      block->apply(
        cudaHandles,
        scratch,
        batchSize,
        trunkBuf,
        trunkScratchBuf,
        maskBuf,
        maskSumBuf,
        workspaceBuf,
        workspaceBytes
      );
    }
    else if(blocks[i].first == NESTED_BOTTLENECK_BLOCK_KIND) {
      flushPendingDelta();
      trunkRowSumSq.valid = false;
      NestedBottleneckResidualBlock* block = (NestedBottleneckResidualBlock*)blocks[i].second.get();
      // A following nested bottleneck block's preBN reads only the trunk this block's postConv
      // writes, so it is computed there (fused into the GEMM where possible).
      const BatchNormLayer* nextNorm = NULL;
      if(!isLast && blocks[i+1].first == NESTED_BOTTLENECK_BLOCK_KIND)
        nextNorm = &((NestedBottleneckResidualBlock*)blocks[i+1].second.get())->normActConv1.norm;
      block->apply(
        cudaHandles,
        scratch,
        batchSize,
        trunkBuf,
        trunkScratchBuf,
        maskBuf,
        maskSumBuf,
        workspaceBuf,
        workspaceBytes,
        inputNormed,
        isLast ? finalNorm : nextNorm,
        isLast ? finalNormBuf : trunkScratchBuf
      );
      trunkScratchHoldsNorm = nextNorm != NULL;
      finalNormDone |= isLast;
    }
    else if(blocks[i].first == TRANSFORMER_ATTENTION_BLOCK_KIND) {
      TransformerAttentionBlock* block = (TransformerAttentionBlock*)blocks[i].second.get();
      block->apply(
        cudaHandles,
        scratch,
        batchSize,
        trunkBuf,
        trunkScratchBuf,
        maskBuf,
        maskSumBuf,
        workspaceBuf,
        workspaceBytes,
        pendingDeltaArg,
        trunkRowSumSqArg
      );
    }
    else if(blocks[i].first == TRANSFORMER_FFN_BLOCK_KIND) {
      TransformerFFNBlock* block = (TransformerFFNBlock*)blocks[i].second.get();
      // On exact boards the residual add is not deferred, so the final norm can follow it here.
      const bool takesFinalNorm = isLast && maskBuf == NULL;
      block->apply(
        cudaHandles,
        scratch,
        batchSize,
        trunkBuf,
        trunkScratchBuf,
        maskBuf,
        maskSumBuf,
        workspaceBuf,
        workspaceBytes,
        pendingDeltaArg,
        trunkRowSumSqArg,
        takesFinalNorm ? finalNorm : NULL,
        takesFinalNorm ? finalNormBuf : NULL
      );
      finalNormDone |= takesFinalNorm;
    }
    else {
      ASSERT_UNREACHABLE;
    }

    if(!cudaHandles->loggedUsingFusedResidualNorm && pendingDelta != NULL) {
      cudaHandles->loggedUsingFusedResidualNorm = true;
      if(cudaHandles->logger != NULL)
        cudaHandles->logger->write(KATAGO_GPU_BACKEND_NAME " backend: using fused residual add and pre-norm for transformer blocks");
    }
  }
  flushPendingDelta();
  if(!finalNormDone)
    finalNorm->apply(cudaHandles,batchSize,trunkBuf,maskBuf,finalNormBuf);
}
//------------------------------------------------------------------------------

struct SGFMetadataEncoder {
  const string name;

  const bool usingFP16;

  const MatMulLayer mul1;
  const MatBiasLayer bias1;
  const MatMulLayer mul2;
  const MatBiasLayer bias2;
  const MatMulLayer mul3;

  SGFMetadataEncoder() = delete;
  SGFMetadataEncoder(const SGFMetadataEncoder&) = delete;
  SGFMetadataEncoder& operator=(const SGFMetadataEncoder&) = delete;

  SGFMetadataEncoder(
    CudaHandles* cudaHandles,
    const SGFMetadataEncoderDesc* desc,
    bool useFP16
  ) :
    name(desc->name),
    usingFP16(useFP16),
    mul1(cudaHandles,&desc->mul1,useFP16),
    bias1(cudaHandles,&desc->bias1,useFP16,desc->act1.activation),
    mul2(cudaHandles,&desc->mul2,useFP16),
    bias2(cudaHandles,&desc->bias2,useFP16,desc->act2.activation),
    mul3(cudaHandles,&desc->mul3,useFP16)
  {
  }

  ~SGFMetadataEncoder()
  {
  }

  size_t requiredWorkspaceBytes(
    CudaHandles* cudaHandles,
    int batchSize
  ) const {
    (void)batchSize;
    size_t bytes = 0;
    size_t b;

    b = mul1.requiredWorkspaceBytes(cudaHandles);
    bytes = std::max(bytes,b);
    b = mul2.requiredWorkspaceBytes(cudaHandles);
    bytes = std::max(bytes,b);
    b = mul3.requiredWorkspaceBytes(cudaHandles);
    bytes = std::max(bytes,b);

    return bytes;
  }

  void apply(
    CudaHandles* cudaHandles,
    ScratchBuffers* scratch,
    int batchSize,
    void* inputBuf,
    void* outputBuf,
    void* workspaceBuf,
    size_t workspaceBytes
  ) const {
    SizedBuf<void*> internalBuf1(scratch->allocator, scratch->getBufSizeFloat(std::max(mul1.outChannels,mul2.outChannels)));
    SizedBuf<void*> internalBuf2(scratch->allocator, scratch->getBufSizeFloat(std::max(mul1.outChannels,mul2.outChannels)));

    mul1.apply(cudaHandles,scratch,batchSize,inputBuf,internalBuf1.buf,workspaceBuf,workspaceBytes);
    bias1.apply(cudaHandles,batchSize,internalBuf1.buf);
    mul2.apply(cudaHandles,scratch,batchSize,internalBuf1.buf,internalBuf2.buf,workspaceBuf,workspaceBytes);
    bias2.apply(cudaHandles,batchSize,internalBuf2.buf);
    mul3.apply(cudaHandles,scratch,batchSize,internalBuf2.buf,outputBuf,workspaceBuf,workspaceBytes);
  }

};


//----------------------------------------------------------------------------

struct Trunk {
  const string name;
  const int modelVersion;
  const int numBlocks;
  const int trunkNumChannels;

  const int nnXLen;
  const int nnYLen;
  const bool usingFP16;
  const bool usingNHWC;
#ifdef KATAGO_GPU_HIP
  // MIOpen (unlike cuDNN) requires the input and output tensors of a convolution to share one
  // layout, so when the layout the CPU wrote the input in differs from the layout the model runs
  // in, the input is converted on-device before the initial convolution (see apply).
  const bool inputsRequireLayoutConversion;
#endif

  std::unique_ptr<ConvLayer> initialConv;
  std::unique_ptr<MatMulLayer> initialMatMul;
  std::unique_ptr<SGFMetadataEncoder> sgfMetadataEncoder;
  const BlockStack blocks;
  const int trunkNormKind;
  std::unique_ptr<BatchNormLayer> trunkTipBN;
  std::unique_ptr<RMSNormLayer> trunkTipRMSNorm;

  Trunk() = delete;
  Trunk(const Trunk&) = delete;
  Trunk& operator=(const Trunk&) = delete;

  Trunk(
    CudaHandles* cudaHandles,
    CudnnManager* manager,
    const TrunkDesc* desc,
    int nnX,
    int nnY,
    bool inputsUseNHWC,
    bool useFP16,
    bool useNHWC
  ) :
    name(desc->name),
    modelVersion(desc->modelVersion),
    numBlocks(desc->numBlocks),
    trunkNumChannels(desc->trunkNumChannels),
    nnXLen(nnX),
    nnYLen(nnY),
    usingFP16(useFP16),
    usingNHWC(useNHWC),
#ifdef KATAGO_GPU_HIP
    inputsRequireLayoutConversion(inputsUseNHWC != useNHWC),
#endif
    blocks(cudaHandles,manager,desc->numBlocks,desc->trunkNumChannels,desc->blocks,nnX,nnY,useFP16,useNHWC),
    trunkNormKind(desc->trunkNormKind)
  {
    int midNumChannels = desc->midNumChannels;
    int regularNumChannels = desc->regularNumChannels;
    int gpoolNumChannels = desc->gpoolNumChannels;

    int maxBatchSize = manager->maxBatchSize;
    CudaUtils::checkBufferSize(maxBatchSize,nnXLen,nnYLen,trunkNumChannels);
    CudaUtils::checkBufferSize(maxBatchSize,nnXLen,nnYLen,midNumChannels);
    CudaUtils::checkBufferSize(maxBatchSize,nnXLen,nnYLen,regularNumChannels);
    CudaUtils::checkBufferSize(maxBatchSize,nnXLen,nnYLen,gpoolNumChannels);

#ifdef KATAGO_GPU_CUDA
    initialConv = std::make_unique<ConvLayer>(cudaHandles,manager,&desc->initialConv,useFP16,inputsUseNHWC,useNHWC);
#else  // KATAGO_GPU_HIP
    // The initial conv's input descriptor uses the model's layout, not the CPU-side input layout:
    // if the two differ, apply() converts the input on-device first (MIOpen cannot do the
    // conversion inside the convolution the way cuDNN does with mixed input/output descriptors).
    initialConv = std::make_unique<ConvLayer>(cudaHandles,manager,&desc->initialConv,useFP16,useNHWC,useNHWC);
#endif
    initialMatMul = std::make_unique<MatMulLayer>(cudaHandles,&desc->initialMatMul,useFP16);
    if(desc->metaEncoderVersion > 0) {
      sgfMetadataEncoder = std::make_unique<SGFMetadataEncoder>(cudaHandles,&desc->sgfMetadataEncoder,useFP16);
      testAssert(sgfMetadataEncoder->mul3.outChannels == initialMatMul->outChannels);
    }

    if(desc->trunkNormKind == TRUNK_NORM_KIND_STANDARD) {
      trunkTipBN = std::make_unique<BatchNormLayer>(cudaHandles,&desc->trunkTipBN,&desc->trunkTipActivation,nnXLen,nnYLen,useFP16,useNHWC);
    }
    else if(desc->trunkNormKind == TRUNK_NORM_KIND_RMSNORM) {
      trunkTipRMSNorm = std::make_unique<RMSNormLayer>(cudaHandles,&desc->trunkTipRMSNorm,desc->trunkTipActivation.activation,nnXLen,nnYLen,useFP16,useNHWC);
    }
    else {
      throw StringError("Unsupported trunk norm kind: " + Global::intToString(desc->trunkNormKind));
    }
    testAssert(desc->blocks.size() == numBlocks);
  }

  ~Trunk()
  {
  }

  size_t requiredWorkspaceBytes(
    CudaHandles* cudaHandles,
    int batchSize
  ) const {
    size_t bytes = 0;
    size_t b;

    b = initialConv->requiredWorkspaceBytes(cudaHandles,batchSize);
    bytes = std::max(bytes,b);

    b = initialMatMul->requiredWorkspaceBytes(cudaHandles);
    bytes = std::max(bytes,b);

    if(sgfMetadataEncoder != nullptr) {
      b = sgfMetadataEncoder->requiredWorkspaceBytes(cudaHandles,batchSize);
      bytes = std::max(bytes,b);
    }

    b = blocks.requiredWorkspaceBytes(cudaHandles,batchSize);
    bytes = std::max(bytes,b);
    return bytes;
  }

  void apply(
    CudaHandles* cudaHandles,
    ScratchBuffers* scratch,
    int batchSize,
    void* inputBuf,
    void* inputGlobalBuf,
    void* inputMetaBuf,
    void* maskBuf,
    float* maskSumBuf,
    void* trunkBuf,
    void* workspaceBuf,
    size_t workspaceBytes
  ) const {

    SizedBuf<void*> trunkScratch(scratch->allocator, scratch->getBufSizeXY(trunkNumChannels));

#ifdef KATAGO_GPU_CUDA
    //Feed the conv into trunkScratch.buf, not trunkBuf
    initialConv->apply(cudaHandles,scratch,batchSize,false,inputBuf,trunkScratch.buf,workspaceBuf,workspaceBytes);
#else  // KATAGO_GPU_HIP
    // Convert the input tensor to the model's layout if the CPU wrote it in the other one.
    // Every other consumer of inputBuf (mask extraction) is layout-independent, so only the
    // initial conv's input needs this. See inputsRequireLayoutConversion.
    SizedBuf<void*> inputConverted(
      scratch->allocator,
      inputsRequireLayoutConversion ? scratch->getBufSizeXY(initialConv->inChannels) : 1);
    void* initialConvInput = inputBuf;
    if(inputsRequireLayoutConversion) {
      int inChannels = initialConv->inChannels;
      int xySize = nnXLen * nnYLen;
      if(usingNHWC) {
        if(!usingFP16)
          customCudaCopyNCHWtoNHWC((const float*)inputBuf,(float*)inputConverted.buf,batchSize,inChannels,xySize,cudaHandles->stream);
        else
          customCudaCopyNCHWtoNHWC((const half*)inputBuf,(half*)inputConverted.buf,batchSize,inChannels,xySize,cudaHandles->stream);
      }
      else {
        if(!usingFP16)
          customCudaCopyNHWCtoNCHW((const float*)inputBuf,(float*)inputConverted.buf,batchSize,inChannels,xySize,cudaHandles->stream);
        else
          customCudaCopyNHWCtoNCHW((const half*)inputBuf,(half*)inputConverted.buf,batchSize,inChannels,xySize,cudaHandles->stream);
      }
      CUDA_ERR(name.c_str(),hipPeekAtLastError());
      initialConvInput = inputConverted.buf;
    }

    //Feed the conv into trunkScratch.buf, not trunkBuf
    initialConv->apply(cudaHandles,scratch,batchSize,false,initialConvInput,trunkScratch.buf,workspaceBuf,workspaceBytes);
#endif

    #ifdef DEBUG_INTERMEDIATE_VALUES
    CudaUtils::debugPrint3D(string("After initial conv"), trunkScratch.buf, batchSize, trunkNumChannels, nnXLen*nnYLen, usingNHWC, usingFP16);
    #endif

    //Feed the matmul into trunkBuf
    initialMatMul->apply(cudaHandles,scratch,batchSize,inputGlobalBuf,trunkBuf,workspaceBuf,workspaceBytes);
    //Then accumulate it into trunkScratch.buf, broadcasting during the process
    if(!usingFP16) {
      if(!usingNHWC)
        customCudaAddNCBiasInplaceNCHW((float*)trunkScratch.buf,(const float*)trunkBuf,batchSize,trunkNumChannels,nnXLen*nnYLen,cudaHandles->stream);
      else
        customCudaAddNCBiasInplaceNHWC((float*)trunkScratch.buf,(const float*)trunkBuf,batchSize,nnXLen*nnYLen,trunkNumChannels,cudaHandles->stream);
    }
    else {
      if(!usingNHWC)
        customCudaAddNCBiasInplaceNCHW((half*)trunkScratch.buf,(const half*)trunkBuf,batchSize,trunkNumChannels,nnXLen*nnYLen,cudaHandles->stream);
      else
        customCudaAddNCBiasInplaceNHWC((half*)trunkScratch.buf,(const half*)trunkBuf,batchSize,nnXLen*nnYLen,trunkNumChannels,cudaHandles->stream);
    }
    CUDA_ERR(name.c_str(),cudaPeekAtLastError());

    if(sgfMetadataEncoder != nullptr) {
      testAssert(inputMetaBuf != NULL);
      //Feed the result into trunkBuf
      sgfMetadataEncoder->apply(cudaHandles,scratch,batchSize,inputMetaBuf,trunkBuf,workspaceBuf,workspaceBytes);
      //Then accumulate it into trunkScratch.buf, broadcasting during the process
      if(!usingFP16) {
        if(!usingNHWC)
          customCudaAddNCBiasInplaceNCHW((float*)trunkScratch.buf,(const float*)trunkBuf,batchSize,trunkNumChannels,nnXLen*nnYLen,cudaHandles->stream);
        else
          customCudaAddNCBiasInplaceNHWC((float*)trunkScratch.buf,(const float*)trunkBuf,batchSize,nnXLen*nnYLen,trunkNumChannels,cudaHandles->stream);
      }
      else {
        if(!usingNHWC)
          customCudaAddNCBiasInplaceNCHW((half*)trunkScratch.buf,(const half*)trunkBuf,batchSize,trunkNumChannels,nnXLen*nnYLen,cudaHandles->stream);
        else
          customCudaAddNCBiasInplaceNHWC((half*)trunkScratch.buf,(const half*)trunkBuf,batchSize,nnXLen*nnYLen,trunkNumChannels,cudaHandles->stream);
      }
      CUDA_ERR(name.c_str(),cudaPeekAtLastError());
    }
    else {
      testAssert(inputMetaBuf == NULL);
    }

    //Flip trunkBuf and trunkScratch.buf so that the result gets accumulated in trunkScratch.buf,
    //and then with the final norm port it from trunkScratch.buf to trunkBuf. A batch norm is handed
    //to the stack, whose last block can fuse it.
    blocks.apply(
      cudaHandles,
      scratch,
      batchSize,
      maskBuf,
      maskSumBuf,
      trunkScratch.buf,
      trunkBuf,
      workspaceBuf,
      workspaceBytes,
      trunkNormKind == TRUNK_NORM_KIND_STANDARD ? trunkTipBN.get() : NULL,
      trunkBuf
    );
    if(trunkNormKind != TRUNK_NORM_KIND_STANDARD)
      trunkTipRMSNorm->apply(cudaHandles,scratch,batchSize,trunkScratch.buf,trunkBuf,maskBuf,maskSumBuf);

    #ifdef DEBUG_INTERMEDIATE_VALUES
    CudaUtils::debugPrint3D(string("Trunk tip"), trunkBuf, batchSize, trunkNumChannels, nnXLen*nnYLen, usingNHWC, usingFP16);
    #endif
  }

};

//------------------------------------------------------------------------------

static void fillMaskFloatBufAndMaskSumBuf(CudaHandles* cudaHandles, void* maskBuf, float*& maskFloatBuf, float*& maskSumBuf, bool usingFP16, int batchSize, int nnXLen, int nnYLen) {
  if(!usingFP16) {
    maskFloatBuf = (float*)maskBuf;
    customCudaPoolRowsSumNCHW((const float*)maskFloatBuf,maskSumBuf,batchSize,1,nnXLen*nnYLen,1.0,cudaHandles->stream);
    CUDA_ERR("sumMask",cudaPeekAtLastError());
  }
  else {
    customCudaCopyFromHalf((const half*)maskBuf,maskFloatBuf,batchSize*nnXLen*nnYLen,cudaHandles->stream);
    CUDA_ERR("copyMaskFromHalf",cudaPeekAtLastError());
    customCudaPoolRowsSumNCHW((const float*)maskFloatBuf,maskSumBuf,batchSize,1,nnXLen*nnYLen,1.0,cudaHandles->stream);
    CUDA_ERR("sumMask",cudaPeekAtLastError());
  }
}


//------------------------------------------------------------------------------

struct PolicyHead {
  const string name;
  const int modelVersion;
  const int nnXLen;
  const int nnYLen;
  const int p1Channels;
  const int g1Channels;
  const int p2Channels;
  const bool usingFP16;
  const bool usingNHWC;

  const ConvLayer p1Conv;
  const ConvLayer g1Conv;
  const BatchNormLayer g1BN;
  const MatMulLayer gpoolToBiasMul;
  const BatchNormLayer p1BN;
  const ConvLayer p2Conv;
  const MatMulLayer gpoolToPassMul;
  const MatBiasLayer gpoolToPassBias;
  const MatMulLayer gpoolToPassMul2;

  PolicyHead() = delete;
  PolicyHead(const PolicyHead&) = delete;
  PolicyHead& operator=(const PolicyHead&) = delete;

  PolicyHead(
    CudaHandles* cudaHandles,
    CudnnManager* manager,
    const PolicyHeadDesc* desc,
    int nnX,
    int nnY,
    bool useFP16,
    bool useNHWC
  ) :
    name(desc->name),
    modelVersion(desc->modelVersion),
    nnXLen(nnX),
    nnYLen(nnY),
    p1Channels(desc->p1Conv.outChannels),
    g1Channels(desc->g1Conv.outChannels),
    p2Channels(desc->p2Conv.outChannels),
    usingFP16(useFP16),
    usingNHWC(useNHWC),
    p1Conv(cudaHandles,manager,&desc->p1Conv,useFP16,useNHWC),
    g1Conv(cudaHandles,manager,&desc->g1Conv,useFP16,useNHWC),
    g1BN(cudaHandles,&desc->g1BN,&desc->g1Activation,nnX,nnY,useFP16,useNHWC),
    gpoolToBiasMul(cudaHandles,&desc->gpoolToBiasMul,false),
    p1BN(cudaHandles,&desc->p1BN,&desc->p1Activation,nnX,nnY,false,useNHWC),
    p2Conv(cudaHandles,manager,&desc->p2Conv,false,useNHWC),
    gpoolToPassMul(cudaHandles,&desc->gpoolToPassMul,false),
    gpoolToPassBias(cudaHandles,&desc->gpoolToPassBias,false,desc->passActivation.activation),
    gpoolToPassMul2(cudaHandles,&desc->gpoolToPassMul2,false)
  {
  }

  ~PolicyHead()
  {
  }

  size_t requiredWorkspaceBytes(
    CudaHandles* cudaHandles,
    int batchSize
  ) const {
    size_t bytes = 0;
    size_t b;

    b = p1Conv.requiredWorkspaceBytes(cudaHandles,batchSize);
    bytes = std::max(bytes,b);
    b = g1Conv.requiredWorkspaceBytes(cudaHandles,batchSize);
    bytes = std::max(bytes,b);
    b = gpoolToBiasMul.requiredWorkspaceBytes(cudaHandles);
    bytes = std::max(bytes,b);
    b = p2Conv.requiredWorkspaceBytes(cudaHandles,batchSize);
    bytes = std::max(bytes,b);
    b = gpoolToPassMul.requiredWorkspaceBytes(cudaHandles);
    bytes = std::max(bytes,b);
    b = gpoolToPassMul2.requiredWorkspaceBytes(cudaHandles);
    bytes = std::max(bytes,b);
    b = sizeof(float)*batchSize*g1Channels*nnXLen*nnYLen;
    bytes = std::max(bytes,b);

    return bytes;
  }

  void apply(
    CudaHandles* cudaHandles,
    ScratchBuffers* scratch,
    int batchSize,
    void* maskBuf,
    float* maskFloatBuf,
    float* maskSumBuf,
    void* trunkBuf,
    float* policyPassBuf,
    float* policyBuf,
    void* workspaceBuf,
    size_t workspaceBytes
  ) const {

    SizedBuf<void*> p1Out(scratch->allocator, scratch->getBufSizeXYFloat(p1Channels)); //Need to hold floats, not just halfs
    SizedBuf<void*> p1Out2(scratch->allocator, scratch->getBufSizeXYFloat(p1Channels)); //Need to hold floats, not just halfs
    SizedBuf<void*> g1Out(scratch->allocator, scratch->getBufSizeXY(g1Channels));
    SizedBuf<void*> g1Out2(scratch->allocator, scratch->getBufSizeXY(g1Channels));
    SizedBuf<void*> g1Concat(scratch->allocator, scratch->getBufSizeFloat(g1Channels*3));
    SizedBuf<void*> g1Bias(scratch->allocator, scratch->getBufSizeFloat(p1Channels));
    SizedBuf<void*> p1Pass(scratch->allocator, scratch->getBufSizeFloat(p1Channels));

    p1Conv.apply(cudaHandles,scratch,batchSize,false,trunkBuf,p1Out.buf,workspaceBuf,workspaceBytes);
    g1Conv.apply(cudaHandles,scratch,batchSize,false,trunkBuf,g1Out.buf,workspaceBuf,workspaceBytes);
    g1BN.apply(cudaHandles,batchSize,g1Out.buf,maskBuf,g1Out2.buf);

    if(!usingFP16) {
      if(!usingNHWC)
        customCudaPoolRowsGPoolNCHW((const float*)g1Out2.buf,(float*)g1Concat.buf,batchSize,g1Channels,nnXLen*nnYLen,maskFloatBuf,maskSumBuf,cudaHandles->stream);
      else
        customCudaPoolRowsGPoolNHWC((const float*)g1Out2.buf,(float*)g1Concat.buf,batchSize,nnXLen*nnYLen,g1Channels,maskFloatBuf,maskSumBuf,cudaHandles->stream);
      CUDA_ERR(name.c_str(),cudaPeekAtLastError());
    }
    else {
      customCudaCopyFromHalf((const half*)g1Out2.buf,(float*)workspaceBuf,batchSize*g1Channels*nnXLen*nnYLen,cudaHandles->stream);
      CUDA_ERR(name.c_str(),cudaPeekAtLastError());
      if(!usingNHWC)
        customCudaPoolRowsGPoolNCHW((const float*)workspaceBuf,(float*)g1Concat.buf,batchSize,g1Channels,nnXLen*nnYLen,maskFloatBuf,maskSumBuf,cudaHandles->stream);
      else
        customCudaPoolRowsGPoolNHWC((const float*)workspaceBuf,(float*)g1Concat.buf,batchSize,nnXLen*nnYLen,g1Channels,maskFloatBuf,maskSumBuf,cudaHandles->stream);
      CUDA_ERR(name.c_str(),cudaPeekAtLastError());
    }

    gpoolToBiasMul.apply(cudaHandles,scratch,batchSize,g1Concat.buf,g1Bias.buf,workspaceBuf,workspaceBytes);

    #ifdef DEBUG_INTERMEDIATE_VALUES
    CudaUtils::debugPrint3D(string("p1 pre-gpool-sum"), p1Out.buf, batchSize, p1Channels, nnXLen*nnYLen, usingNHWC, usingFP16);
    CudaUtils::debugPrint3D(string("g1 pre-gpool"), g1Out.buf, batchSize, g1Channels, nnXLen*nnYLen, usingNHWC, usingFP16);
    CudaUtils::debugPrint2D(string("g1 pooled"), g1Concat.buf, batchSize, g1Channels*3, false);
    CudaUtils::debugPrint2D(string("g1 biases"), g1Bias.buf, batchSize, p1Channels, false);
    #endif

    float* p1OutBufA;
    float* p1OutBufB;
    if(!usingFP16) {
      p1OutBufA = (float*)p1Out.buf;
      p1OutBufB = (float*)p1Out2.buf;
    }
    else {
      customCudaCopyFromHalf((const half*)p1Out.buf,(float*)p1Out2.buf,batchSize*p1Channels*nnXLen*nnYLen,cudaHandles->stream);
      CUDA_ERR(name.c_str(),cudaPeekAtLastError());
      p1OutBufA = (float*)p1Out2.buf;
      p1OutBufB = (float*)p1Out.buf;
    }

    if(!usingNHWC)
      customCudaAddNCBiasInplaceNCHW(p1OutBufA,(float*)g1Bias.buf,batchSize,p1Channels,nnXLen*nnYLen,cudaHandles->stream);
    else
      customCudaAddNCBiasInplaceNHWC(p1OutBufA,(float*)g1Bias.buf,batchSize,nnXLen*nnYLen,p1Channels,cudaHandles->stream);
    CUDA_ERR(name.c_str(),cudaPeekAtLastError());

    p1BN.apply(cudaHandles,batchSize,p1OutBufA,maskFloatBuf,p1OutBufB);
    p2Conv.apply(cudaHandles,scratch,batchSize,false,p1OutBufB,(float*)policyBuf,workspaceBuf,workspaceBytes);

    if(modelVersion >= 15) {
      gpoolToPassMul.apply(cudaHandles,scratch,batchSize,g1Concat.buf,p1Pass.buf,workspaceBuf,workspaceBytes);
      gpoolToPassBias.apply(cudaHandles,batchSize,p1Pass.buf);
      gpoolToPassMul2.apply(cudaHandles,scratch,batchSize,p1Pass.buf,policyPassBuf,workspaceBuf,workspaceBytes);
    }
    else {
      gpoolToPassMul.apply(cudaHandles,scratch,batchSize,g1Concat.buf,policyPassBuf,workspaceBuf,workspaceBytes);
    }

    #ifdef DEBUG_INTERMEDIATE_VALUES
    CudaUtils::debugPrint3D(string("p1 after-gpool-sum"), p1OutBufA, batchSize, p1Channels, nnXLen*nnYLen, usingNHWC, false);
    CudaUtils::debugPrint2D(string("policypass"), policyPassBuf, batchSize, 1, false);
    CudaUtils::debugPrint3D(string("policy"), policyBuf, batchSize, p2Channels, nnXLen*nnYLen, usingNHWC, false);
    #endif

  }

};

//------------------------------------------------------------------------------

struct ValueHead {
  const string name;
  const int modelVersion;
  const int nnXLen;
  const int nnYLen;
  const int v1Channels;
  const int v2Channels;
  const int valueChannels;
  const int scoreValueChannels;
  const int ownershipChannels;
  const bool usingFP16;
  const bool usingNHWC;

  const ConvLayer v1Conv;
  const BatchNormLayer v1BN;
  const MatMulLayer v2Mul;
  const MatBiasLayer v2Bias;
  const MatMulLayer v3Mul;
  const MatBiasLayer v3Bias;
  const MatMulLayer sv3Mul;
  const MatBiasLayer sv3Bias;
  const ConvLayer vOwnershipConv;

  ValueHead() = delete;
  ValueHead(const ValueHead&) = delete;
  ValueHead& operator=(const ValueHead&) = delete;

  ValueHead(
    CudaHandles* cudaHandles,
    CudnnManager* manager,
    const ValueHeadDesc* desc,
    int nnX,
    int nnY,
    bool useFP16,
    bool useNHWC
  ) :
    name(desc->name),
    modelVersion(desc->modelVersion),
    nnXLen(nnX),
    nnYLen(nnY),
    v1Channels(desc->v1Conv.outChannels),
    v2Channels(desc->v2Mul.outChannels),
    valueChannels(desc->v3Mul.outChannels),
    scoreValueChannels(desc->sv3Mul.outChannels),
    ownershipChannels(desc->vOwnershipConv.outChannels),
    usingFP16(useFP16),
    usingNHWC(useNHWC),
    v1Conv(cudaHandles,manager,&desc->v1Conv,useFP16,useNHWC),
    v1BN(cudaHandles,&desc->v1BN,&desc->v1Activation,nnX,nnY,useFP16,useNHWC),
    v2Mul(cudaHandles,&desc->v2Mul,false),
    v2Bias(cudaHandles,&desc->v2Bias,false,desc->v2Activation.activation),
    v3Mul(cudaHandles,&desc->v3Mul,false),
    v3Bias(cudaHandles,&desc->v3Bias,false,ACTIVATION_IDENTITY),
    sv3Mul(cudaHandles,&desc->sv3Mul,false),
    sv3Bias(cudaHandles,&desc->sv3Bias,false,ACTIVATION_IDENTITY),
    vOwnershipConv(cudaHandles,manager,&desc->vOwnershipConv,useFP16,useNHWC)
  {
  }

  ~ValueHead()
  {
  }

  size_t requiredWorkspaceBytes(
    CudaHandles* cudaHandles,
    int batchSize
  ) const {
    size_t bytes = 0;
    size_t b;

    b = v1Conv.requiredWorkspaceBytes(cudaHandles,batchSize);
    bytes = std::max(bytes,b);
    b = v2Mul.requiredWorkspaceBytes(cudaHandles);
    bytes = std::max(bytes,b);
    b = v3Mul.requiredWorkspaceBytes(cudaHandles);
    bytes = std::max(bytes,b);
    b = sizeof(float)*batchSize*v1Channels*nnXLen*nnYLen;
    bytes = std::max(bytes,b);

    b = sv3Mul.requiredWorkspaceBytes(cudaHandles);
    bytes = std::max(bytes,b);
    b = vOwnershipConv.requiredWorkspaceBytes(cudaHandles,batchSize);
    bytes = std::max(bytes,b);
    b = sizeof(float)*batchSize*ownershipChannels*nnXLen*nnYLen;
    bytes = std::max(bytes,b);

    return bytes;
  }


  void apply(
    CudaHandles* cudaHandles,
    ScratchBuffers* scratch,
    int batchSize,
    void* maskBuf,
    float* maskSumBuf,
    void* trunkBuf,
    float* valueBuf,
    float* scoreValueBuf,
    void* ownershipBuf,
    void* workspaceBuf,
    size_t workspaceBytes
  ) const {
    SizedBuf<void*> v1Out(scratch->allocator, scratch->getBufSizeXY(v1Channels));
    SizedBuf<void*> v1Out2(scratch->allocator, scratch->getBufSizeXY(v1Channels));
    SizedBuf<void*> v1Mean(scratch->allocator, scratch->getBufSizeFloat(v1Channels*3));
    SizedBuf<void*> v2Out(scratch->allocator, scratch->getBufSizeFloat(v2Channels));
    SizedBuf<void*> ownershipScratch(scratch->allocator, scratch->getBufSizeXYFloat(ownershipChannels));

    v1Conv.apply(cudaHandles,scratch,batchSize,false,trunkBuf,v1Out.buf,workspaceBuf,workspaceBytes);
    v1BN.apply(cudaHandles,batchSize,v1Out.buf,maskBuf,v1Out2.buf);

    void* bufToBePooled = v1Out2.buf;
    if(usingFP16) {
      customCudaCopyFromHalf((const half*)v1Out2.buf,(float*)workspaceBuf,batchSize*v1Channels*nnXLen*nnYLen,cudaHandles->stream);
      CUDA_ERR(name.c_str(),cudaPeekAtLastError());
      bufToBePooled = workspaceBuf;
    }

    if(!usingNHWC)
      customCudaValueHeadPoolNCHW((float*)bufToBePooled,(float*)v1Mean.buf,batchSize,v1Channels,nnXLen*nnYLen,maskSumBuf,cudaHandles->stream);
    else
      customCudaValueHeadPoolNHWC((const float*)bufToBePooled,(float*)v1Mean.buf,batchSize,nnXLen*nnYLen,v1Channels,maskSumBuf,cudaHandles->stream);
    CUDA_ERR(name.c_str(),cudaPeekAtLastError());

    v2Mul.apply(cudaHandles,scratch,batchSize,v1Mean.buf,v2Out.buf,workspaceBuf,workspaceBytes);
    v2Bias.apply(cudaHandles,batchSize,v2Out.buf);
    v3Mul.apply(cudaHandles,scratch,batchSize,v2Out.buf,valueBuf,workspaceBuf,workspaceBytes);
    v3Bias.apply(cudaHandles,batchSize,valueBuf);

    sv3Mul.apply(cudaHandles,scratch,batchSize,v2Out.buf,scoreValueBuf,workspaceBuf,workspaceBytes);
    sv3Bias.apply(cudaHandles,batchSize,scoreValueBuf);

    #ifdef DEBUG_INTERMEDIATE_VALUES
    CudaUtils::debugPrint3D(string("v1"), v1Out.buf, batchSize, v1Channels, nnXLen*nnYLen, usingNHWC, usingFP16);
    CudaUtils::debugPrint2D(string("v1 pooled"), v1Mean.buf, batchSize, v1Channels, false);
    CudaUtils::debugPrint2D(string("v2"), v2Out.buf, batchSize, v2Channels, false);
    #endif

    if(!usingFP16) {
      vOwnershipConv.apply(cudaHandles,scratch,batchSize,false,v1Out2.buf,ownershipBuf,workspaceBuf,workspaceBytes);
    }
    else {
      vOwnershipConv.apply(cudaHandles,scratch,batchSize,false,v1Out2.buf,ownershipScratch.buf,workspaceBuf,workspaceBytes);
      customCudaCopyFromHalf((const half*)ownershipScratch.buf,(float*)ownershipBuf,batchSize*ownershipChannels*nnXLen*nnYLen,cudaHandles->stream);
      CUDA_ERR("vOwnership copy",cudaPeekAtLastError());
    }

  }

};

//------------------------------------------------------------------------------

struct Model {
  const string name;
  const int modelVersion;
  const int maxBatchSize;
  const int nnXLen;
  const int nnYLen;
  const int numInputChannels;
  const int numInputGlobalChannels;
  const int numInputMetaChannels;
  const int numPolicyChannels;
  const int numValueChannels;
  const int numScoreValueChannels;
  const int numOwnershipChannels;
  const bool usingFP16;
  const bool usingNHWC;
  const bool inputsUsingNHWC;

  std::unique_ptr<Trunk> trunk;
  std::unique_ptr<PolicyHead> policyHead;
  std::unique_ptr<ValueHead> valueHead;
  std::unique_ptr<CudnnManager> manager;

  Model() = delete;
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  Model(
    CudaHandles* cudaHandles,
    const ModelDesc* desc,
    int maxBatchSz,
    int nnX,
    int nnY,
    bool inputsUseNHWC,
    bool useFP16,
    bool useNHWC
  ) :
    name(desc->name),
    modelVersion(desc->modelVersion),
    maxBatchSize(maxBatchSz),
    nnXLen(nnX),
    nnYLen(nnY),
    numInputChannels(desc->numInputChannels),
    numInputGlobalChannels(desc->numInputGlobalChannels),
    numInputMetaChannels(desc->numInputMetaChannels),
    numPolicyChannels(desc->numPolicyChannels),
    numValueChannels(desc->numValueChannels),
    numScoreValueChannels(desc->numScoreValueChannels),
    numOwnershipChannels(desc->numOwnershipChannels),
    usingFP16(useFP16),
    usingNHWC(useNHWC),
    inputsUsingNHWC(inputsUseNHWC)
  {
    if(nnXLen > NNPos::MAX_BOARD_LEN)
      throw StringError(Global::strprintf("nnXLen (%d) is greater than NNPos::MAX_BOARD_LEN (%d)",
        nnXLen, NNPos::MAX_BOARD_LEN
      ));
    if(nnYLen > NNPos::MAX_BOARD_LEN)
      throw StringError(Global::strprintf("nnYLen (%d) is greater than NNPos::MAX_BOARD_LEN (%d)",
        nnYLen, NNPos::MAX_BOARD_LEN
      ));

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

    CudaUtils::checkBufferSize(maxBatchSize,nnXLen,nnYLen,numInputChannels);
    CudaUtils::checkBufferSize(maxBatchSize,nnXLen,nnYLen,numInputGlobalChannels);
    CudaUtils::checkBufferSize(maxBatchSize,nnXLen,nnYLen,numInputMetaChannels);
    CudaUtils::checkBufferSize(maxBatchSize,nnXLen,nnYLen,numPolicyChannels);
    CudaUtils::checkBufferSize(maxBatchSize,nnXLen,nnYLen,numValueChannels);
    CudaUtils::checkBufferSize(maxBatchSize,nnXLen,nnYLen,numScoreValueChannels);
    CudaUtils::checkBufferSize(maxBatchSize,nnXLen,nnYLen,numOwnershipChannels);

    manager = std::make_unique<CudnnManager>(name, maxBatchSize, nnXLen, nnYLen);
    trunk = std::make_unique<Trunk>(cudaHandles,manager.get(),&desc->trunk,nnXLen,nnYLen,inputsUseNHWC,useFP16,useNHWC);
    policyHead = std::make_unique<PolicyHead>(cudaHandles,manager.get(),&desc->policyHead,nnXLen,nnYLen,useFP16,useNHWC);
    valueHead = std::make_unique<ValueHead>(cudaHandles,manager.get(),&desc->valueHead,nnXLen,nnYLen,useFP16,useNHWC);
  }

  ~Model()
  {
  }

  size_t requiredWorkspaceBytes(
    CudaHandles* cudaHandles,
    int batchSize
  ) const {
    size_t bytes = 0;
    size_t b;

    b = trunk->requiredWorkspaceBytes(cudaHandles,batchSize);
    bytes = std::max(bytes,b);
    b = policyHead->requiredWorkspaceBytes(cudaHandles,batchSize);
    bytes = std::max(bytes,b);
    b = valueHead->requiredWorkspaceBytes(cudaHandles,batchSize);
    bytes = std::max(bytes,b);

    return bytes;
  }

  void apply(
    CudaHandles* cudaHandles,
    ScratchBuffers* scratch,
    int batchSize,
    bool requireExactNNLen,

    void* inputBuf,
    void* inputGlobalBuf,
    void* inputMetaBuf,

    float* policyPassBuf,
    float* policyBuf,

    float* valueBuf,
    float* scoreValueBuf,
    void* ownershipBuf,

    void* workspaceBuf,
    size_t workspaceBytes
  ) const {
    // The attention bias derived from this forward's mask has not been built yet.
    scratch->attnBiasBuiltThisForward = false;

    SizedBuf<void*> mask(scratch->allocator, scratch->getBufSizeXY(1));
    SizedBuf<void*> maskFloat(scratch->allocator, scratch->getBufSizeXYFloat(1));
    SizedBuf<void*> maskSum(scratch->allocator, scratch->getBufSizeFloat(1));

    void* maskBuf = mask.buf;
    float* maskFloatBuf = (float*)maskFloat.buf;
    float* maskSumBuf = (float*)maskSum.buf;

    if(!usingFP16) {
      if(inputsUsingNHWC)
        customCudaChannel0ExtractNHWC((const float*)inputBuf, (float*)maskBuf, batchSize, nnXLen*nnYLen, numInputChannels,cudaHandles->stream);
      else
        customCudaChannel0ExtractNCHW((const float*)inputBuf, (float*)maskBuf, batchSize, numInputChannels, nnXLen*nnYLen,cudaHandles->stream);
      CUDA_ERR("modelExtractMask",cudaPeekAtLastError());
    }
    else {
      if(inputsUsingNHWC)
        customCudaChannel0ExtractNHWC((const half*)inputBuf, (half*)maskBuf, batchSize, nnXLen*nnYLen, numInputChannels,cudaHandles->stream);
      else
        customCudaChannel0ExtractNCHW((const half*)inputBuf, (half*)maskBuf, batchSize, numInputChannels, nnXLen*nnYLen,cudaHandles->stream);
      CUDA_ERR("modelExtractMask",cudaPeekAtLastError());
    }

    fillMaskFloatBufAndMaskSumBuf(cudaHandles,maskBuf,maskFloatBuf,maskSumBuf,usingFP16,batchSize,nnXLen,nnYLen);

    //Don't do any masking if we know the board is exactly the desired size
    if(requireExactNNLen) {
      //Set to NULL to signal downstream that this buf doesn't need to be used
      maskBuf = NULL;
      maskFloatBuf = NULL;
      //The global pooling structures need this no matter what, for normalizing based on this and its sqrt.
      //maskSumBuf = NULL;
    }

    #ifdef DEBUG_INTERMEDIATE_VALUES
    CudaUtils::debugPrint3D(string("Initial bin features"), inputBuf, batchSize, trunk->initialConv->inChannels, nnXLen*nnYLen, inputsUsingNHWC, usingFP16);
    CudaUtils::debugPrint2D(string("Initial global features"), inputGlobalBuf, batchSize, trunk->initialMatMul->inChannels, usingFP16);
    if(trunk->sgfMetadataEncoder != nullptr) {
      assert(inputMetaBuf != NULL);
      CudaUtils::debugPrint2D(string("Initial meta features"), inputMetaBuf, batchSize, trunk->sgfMetadataEncoder->mul1.inChannels, usingFP16);
    }
    #endif

    SizedBuf<void*> trunkBuf(scratch->allocator, scratch->getBufSizeXY(trunk->trunkNumChannels));

    trunk->apply(
      cudaHandles,
      scratch,
      batchSize,
      inputBuf,
      inputGlobalBuf,
      inputMetaBuf,
      maskBuf,
      maskSumBuf,
      trunkBuf.buf,
      workspaceBuf,
      workspaceBytes
    );
    policyHead->apply(
      cudaHandles,
      scratch,
      batchSize,
      maskBuf,
      maskFloatBuf,
      maskSumBuf,
      trunkBuf.buf,
      policyPassBuf,
      policyBuf,
      workspaceBuf,
      workspaceBytes
    );
    valueHead->apply(
      cudaHandles,
      scratch,
      batchSize,
      maskBuf,
      maskSumBuf,
      trunkBuf.buf,
      valueBuf,
      scoreValueBuf,
      ownershipBuf,
      workspaceBuf,
      workspaceBytes
    );
  }

};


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

//------------------------------------------------------------------------------

struct Buffers {
  //All of these are device pointers

  float* inputBufFloat;
  void* inputBuf;
  float* inputGlobalBufFloat;
  void* inputGlobalBuf;
  float* inputMetaBufFloat;
  void* inputMetaBuf;
  size_t inputBufBytesFloat;
  size_t inputBufBytes;
  size_t inputGlobalBufBytesFloat;
  size_t inputGlobalBufBytes;
  size_t inputMetaBufBytesFloat;
  size_t inputMetaBufBytes;

  float* policyPassBuf;
  size_t policyPassBufBytes;
  float* policyBuf;
  size_t policyBufBytes;

  float* valueBuf;
  size_t valueBufBytes;
  float* scoreValueBuf;
  size_t scoreValueBufBytes;
  void* ownershipBuf;
  size_t ownershipBufBytes;

  void* workspaceBuf;
  size_t workspaceBytes;

  Buffers() = delete;
  Buffers(const Buffers&) = delete;
  Buffers& operator=(const Buffers&) = delete;

  Buffers(CudaHandles* cudaHandles, const Model& m, const ScratchBuffers& scratch) {
    size_t batchXYFloatBytes = (size_t)scratch.batchXYFloatBytes;
    size_t batchFloatBytes = (size_t)scratch.batchFloatBytes;
    size_t batchXYBytes = (size_t)scratch.batchXYBytes;
    size_t batchBytes = (size_t)scratch.batchBytes;

    inputBufBytesFloat = m.numInputChannels * batchXYFloatBytes;
    inputBufBytes = m.numInputChannels * batchXYBytes;
    inputGlobalBufBytesFloat = m.numInputGlobalChannels * batchFloatBytes;
    inputGlobalBufBytes = m.numInputGlobalChannels * batchBytes;
    inputMetaBufBytesFloat = m.numInputMetaChannels * batchFloatBytes;
    inputMetaBufBytes = m.numInputMetaChannels * batchBytes;

    CUDA_ERR("Buffers",cudaMalloc(reinterpret_cast<void**>(&inputBufFloat), inputBufBytesFloat));
    CUDA_ERR("Buffers",cudaMalloc(&inputBuf, inputBufBytes));
    CUDA_ERR("Buffers",cudaMalloc(reinterpret_cast<void**>(&inputGlobalBufFloat), inputGlobalBufBytesFloat));
    CUDA_ERR("Buffers",cudaMalloc(&inputGlobalBuf, inputGlobalBufBytes));
    if(m.numInputMetaChannels > 0) {
      CUDA_ERR("Buffers",cudaMalloc(reinterpret_cast<void**>(&inputMetaBufFloat), inputMetaBufBytesFloat));
      CUDA_ERR("Buffers",cudaMalloc(&inputMetaBuf, inputMetaBufBytes));
    }
    else {
      inputMetaBufFloat = NULL;
      inputMetaBuf = NULL;
    }

    if(m.modelVersion >= 17)
      testAssert(m.policyHead->p2Channels == 2 || m.policyHead->p2Channels == 4);
    else if(m.modelVersion >= 16)
      testAssert(m.policyHead->p2Channels == 4);
    else if(m.modelVersion >= 12)
      testAssert(m.policyHead->p2Channels == 2);
    else
      testAssert(m.policyHead->p2Channels == 1);

    policyPassBufBytes = m.policyHead->p2Channels * batchFloatBytes;
    CUDA_ERR("Buffers",cudaMalloc(reinterpret_cast<void**>(&policyPassBuf), policyPassBufBytes));
    policyBufBytes = m.policyHead->p2Channels * batchXYFloatBytes;
    CUDA_ERR("Buffers",cudaMalloc(reinterpret_cast<void**>(&policyBuf), policyBufBytes));

    valueBufBytes = m.valueHead->valueChannels * batchFloatBytes;
    CUDA_ERR("Buffers",cudaMalloc(reinterpret_cast<void**>(&valueBuf), valueBufBytes));

    scoreValueBufBytes = m.valueHead->scoreValueChannels * batchFloatBytes;
    CUDA_ERR("Buffers",cudaMalloc(reinterpret_cast<void**>(&scoreValueBuf), scoreValueBufBytes));

    //This buf is used for both an intermdiate fp16 result in fp16 mode, and ALSO the final fp32 output, so always must be fp32-sized
    ownershipBufBytes = m.valueHead->ownershipChannels * batchXYFloatBytes;
    CUDA_ERR("Buffers",cudaMalloc(&ownershipBuf, ownershipBufBytes));

    //In theory the requiredWorkspaceBytes calls could give us values non-monotone in batch size
    //such as if the convolution algorithm changes between batch size 1 and larger.
    //So we call it for all the batch sizes.
    size_t bytes = 0;
    size_t b;
    for(int batchSize = 1; batchSize <= m.maxBatchSize; batchSize++) {
      b = m.requiredWorkspaceBytes(cudaHandles,batchSize);
      bytes = std::max(bytes,b);
    }

    CUDA_ERR("Buffers",cudaMalloc(&workspaceBuf, bytes));
    workspaceBytes = bytes;
  }

  ~Buffers() {
    (void)cudaFree(inputBufFloat);
    (void)cudaFree(inputBuf);
    (void)cudaFree(inputGlobalBufFloat);
    (void)cudaFree(inputGlobalBuf);
    if(inputMetaBufFloat != NULL)
      (void)cudaFree(inputMetaBufFloat);
    if(inputMetaBuf != NULL)
      (void)cudaFree(inputMetaBuf);

    (void)cudaFree(policyPassBuf);
    (void)cudaFree(policyBuf);

    (void)cudaFree(valueBuf);
    (void)cudaFree(scoreValueBuf);
    (void)cudaFree(ownershipBuf);

    (void)cudaFree(workspaceBuf);
  }

};

//------------------------------------------------------------------------------

#ifdef KATAGO_GPU_CUDA
struct ComputeContext {
#ifdef KATAGO_FASTCUDA
  // The first compute handle that can run INT8 calibrates, or on failure changes fastMode to Off, before any other
  // handle that can run INT8 reads these fields.
  fc::Mode fastMode = fc::Mode::Off;
  // Whether the config asks for INT8.
  bool int8Requested = false;
  bool int8FirstPairFP16 = false;
  // Why fastMode is Off although the config asks for INT8, for the log.
  string int8OffReason;
  // Shared by all handles, including those on other GPUs.
  std::shared_ptr<const fc::Calibration> calibration;
  std::shared_ptr<std::mutex> calibrationMutex = std::make_shared<std::mutex>();
#endif
  int nnXLen;
  int nnYLen;
  enabled_t useFP16Mode;
  enabled_t useNHWCMode;
  // If true, skip the cudnn graph SDPA path entirely and always use the custom attention kernel.
  bool cudaDisableGraphSDPA;
  // Whether 1x1 NHWC convs use the cuBLAS GEMM path. Auto = matmul iff FP16.
  enabled_t use1x1MatmulMode;
  // Tensor-core mma flash attention kernel. Auto = on for compute capability >= 7.5.
  enabled_t useMmaAttentionMode;
  // Share large read-only weight buffers between the handles of NN server threads on the
  // same GPU, roughly halving weight memory for two-thread configs. Off by default because
  // the throughput effect is hardware-dependent and can be slightly negative.
  bool shareModelWeights;
  // Fuse transformer masked residual adds into the next block's pre-norm kernel. Numerically
  // identical either way. On by default, kept as an escape hatch for debugging and benchmarking.
  bool fuseResidualNorm;
  // Combined QKV projection GEMM (see CudaHandles::combineQKV). On by default, escape hatch
  // for benchmarking.
  bool combineQKV;
  // CUTLASS fused FFN (dual GEMM + SwiGLU epilogue). Auto = on when the build has CUTLASS and
  // the GPU and model are eligible (FP16, sm_80+).
  enabled_t useFusedFFNMode;
  // Whether the mma attention kernel accumulates in FP16. This is slightly faster on consumer
  // GPUs and slightly less accurate. On by default. Turn it off to use FP32 accumulation, for
  // debugging and benchmarking, or for a model whose attention logits come near the FP16 limit
  // described in cudaflashmma.cuh.
  bool mmaAttentionFP16Accum;
  // Whether FP16 forward passes are replayed as captured CUDA graphs (see ForwardGraphCache).
  // Auto = on, except on compute capability 8.6 GPUs (see cudaGraphsOnByDefault). Turn it off to
  // save the GPU memory that the graphs hold, or for debugging and benchmarking.
  enabled_t useCudaGraphsMode;
};
#else  // KATAGO_GPU_HIP
struct ComputeContext {
  int nnXLen;
  int nnYLen;
  enabled_t useFP16Mode;
  enabled_t useNHWCMode;
  bool disableFusedAttention;
  // See the CUDA variant's shareModelWeights.
  bool shareModelWeights;
  // See the CUDA variant.
  bool fuseResidualNorm;
  // See CudaHandles::use1x1MatmulMode.
  enabled_t use1x1MatmulMode;
  // See CudaHandles::dot2AttentionEnabled and dot2AttentionPreferred.
  enabled_t useDot2AttentionMode;
  // See CudaHandles::ckGemmEnabled. Auto = on where this build has CK GEMM kernels for the arch.
  enabled_t useCkGemmMode;
  // See CudaHandles::mmaGemmEnabled. Auto = on where the GPU has matrix cores the kernels support.
  enabled_t useMmaGemmMode;
  // Whether FP16 forward passes are replayed as captured HIP graphs (see ForwardGraphCache). On by
  // default.
  bool useGraphs;
};
#endif

#ifdef KATAGO_GPU_CUDA
#ifdef KATAGO_FASTCUDA
// Why this context cannot use INT8 on any GPU, or an empty string if it can.
static string getInt8OffReason(const ComputeContext& context) {
#ifdef DEBUG_INTERMEDIATE_VALUES
  return "this is a debug build";
#endif
  if(context.useFP16Mode == enabled_t::False)
    return "FP16 is disabled";
  if(context.useMmaAttentionMode == enabled_t::False || !context.mmaAttentionFP16Accum)
    return "the config sets cudaUseMmaAttention or cudaMmaAttentionFP16Accum to false";
  if(context.nnXLen > 19 || context.nnYLen > 19)
    return "it needs a neural net size of at most 19x19";
  return "";
}
#endif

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
  (void)logger;
  (void)homeDataDirOverride;
  (void)loadedModel;

  auto context = std::make_unique<ComputeContext>();
  context->nnXLen = nnXLen;
  context->nnYLen = nnYLen;
  context->useFP16Mode = useFP16Mode;

  // NHWC layout is a CUDA-specific option read directly off of cfg. Auto means "NHWC if FP16" (see below).
  context->useNHWCMode =
    cfg.contains("cudaUseNHWC") ? cfg.getEnabled("cudaUseNHWC") : enabled_t::Auto;
  context->cudaDisableGraphSDPA =
    cfg.contains("cudaDisableGraphSDPA") ? cfg.getBool("cudaDisableGraphSDPA") : false;
  context->use1x1MatmulMode =
    cfg.contains("cudaUse1x1Matmul") ? cfg.getEnabled("cudaUse1x1Matmul") : enabled_t::Auto;
  context->useMmaAttentionMode =
    cfg.contains("cudaUseMmaAttention") ? cfg.getEnabled("cudaUseMmaAttention") : enabled_t::Auto;
  context->shareModelWeights =
    cfg.contains("cudaShareModelWeights") ? cfg.getBool("cudaShareModelWeights") : false;
  context->fuseResidualNorm =
    cfg.contains("cudaFuseResidualNorm") ? cfg.getBool("cudaFuseResidualNorm") : true;
  context->combineQKV =
    cfg.contains("cudaCombineQKV") ? cfg.getBool("cudaCombineQKV") : true;
  context->useFusedFFNMode =
    cfg.contains("cudaUseFusedFFN") ? cfg.getEnabled("cudaUseFusedFFN") : enabled_t::Auto;
  context->useCudaGraphsMode =
    cfg.contains("cudaUseCudaGraphs") ? cfg.getEnabled("cudaUseCudaGraphs") : enabled_t::Auto;
  context->mmaAttentionFP16Accum =
    cfg.contains("cudaMmaAttentionFP16Accum") ? cfg.getBool("cudaMmaAttentionFP16Accum") : true;
#ifdef KATAGO_FASTCUDA
  context->fastMode = fc::getMode(cfg);
  context->int8Requested = context->fastMode != fc::Mode::Off;
  context->int8FirstPairFP16 = cfg.contains("cudaInt8FirstPairFP16") ? cfg.getBool("cudaInt8FirstPairFP16") : false;
  if(context->int8Requested) {
    context->int8OffReason = getInt8OffReason(*context);
    if(context->int8OffReason != "")
      context->fastMode = fc::Mode::Off;
  }
#else
  if(cfg.contains("cudaUseInt8") && cfg.getBool("cudaUseInt8") && logger != NULL)
    logger->write("WARNING: Cuda backend: ignoring cudaUseInt8 = true, since this version of KataGo was compiled without INT8 kernels");
#endif
  return context.release();
}
#else  // KATAGO_GPU_HIP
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
  (void)logger;
  (void)homeDataDirOverride;
  (void)loadedModel;

  // ROCm-specific NHWC override, read directly off cfg (mirrors cudaUseNHWC in the CUDA backend).
  enabled_t useNHWCMode =
    cfg.contains("rocmUseNHWC") ? cfg.getEnabled("rocmUseNHWC") : enabled_t::Auto;
  // Disables the optional CK FMHA fused attention path (see KATAGO_ROCM_HAS_CK_FMHA), mirroring
  // the CUDA backend's cudaDisableGraphSDPA. Only meaningful for transformer models.
  bool disableFusedAttention =
    cfg.contains("rocmDisableFusedAttention") ? cfg.getBool("rocmDisableFusedAttention") : false;
  // Mirrors the CUDA backend's cudaUse1x1Matmul, but matters more here, since MIOpen's NHWC conv
  // solver coverage is weak on some architectures where hipBLAS is fast.
  enabled_t use1x1MatmulMode =
    cfg.contains("rocmUse1x1Matmul") ? cfg.getEnabled("rocmUse1x1Matmul") : enabled_t::Auto;

  ComputeContext* context = new ComputeContext();
  context->nnXLen = nnXLen;
  context->nnYLen = nnYLen;
  context->useFP16Mode = useFP16Mode;
  context->useNHWCMode = useNHWCMode;
  context->disableFusedAttention = disableFusedAttention;
  context->shareModelWeights =
    cfg.contains("rocmShareModelWeights") ? cfg.getBool("rocmShareModelWeights") : false;
  context->fuseResidualNorm =
    cfg.contains("rocmFuseResidualNorm") ? cfg.getBool("rocmFuseResidualNorm") : true;
  context->use1x1MatmulMode = use1x1MatmulMode;
  context->useDot2AttentionMode =
    cfg.contains("rocmUseDot2Attention") ? cfg.getEnabled("rocmUseDot2Attention") : enabled_t::Auto;
  context->useCkGemmMode =
    cfg.contains("rocmUseCkGemm") ? cfg.getEnabled("rocmUseCkGemm") : enabled_t::Auto;
  context->useMmaGemmMode =
    cfg.contains("rocmUseMmaGemm") ? cfg.getEnabled("rocmUseMmaGemm") : enabled_t::Auto;
  context->useGraphs =
    cfg.contains("rocmUseGraphs") ? cfg.getBool("rocmUseGraphs") : true;
  return context;
}
#endif

void NeuralNet::freeComputeContext(ComputeContext* computeContext) {
  delete computeContext;
}

//------------------------------------------------------------------------------

// Per-batch-size CUDA graphs (HIP graphs on ROCm) of the device side of a forward pass (FP16
// input conversion plus Model::apply).
//
// The graph for a batch size up to MAX_CAPTURED_BATCH_SIZE is captured the second time that batch
// size is used, and larger batch sizes always run uncaptured. The first use
// does one-time setup for that batch size, such as scratch allocation and lazy initialization
// inside the GPU libraries, and that setup must not be recorded. A warmup pass counts as a use.
// A warmup pass is never captured itself, because in warmup mode a pass can still change which
// kernels the handle uses.
//
// A graph replays the captured kernels with the captured arguments. So the forward pass must
// not branch on anything that can differ between two calls with the same batch size. The
// captured pointers into the handle's buffers and scratch pool stay valid because the scratch
// allocator never frees a buffer before the handle is destroyed.
//
// If any thread synchronizes a whole GPU while a stream on that GPU is capturing, the capture is
// invalidated and the driver can crash the process. cublasDestroy synchronizes the device
// internally, so destroying a handle while another handle on the same GPU is capturing or
// instantiating a graph can segfault inside the driver. So destroying a compute handle holds a lock
// exclusively (cudaGraphCaptureMutex on CUDA, per GPU, and rocmGraphCaptureMutex on ROCm,
// process-wide, where creating a handle holds it too), and a capture holds it shared and is skipped
// when it is not immediately available (see runForwardMaybeGraph). Other code that can run while
// another handle is serving queries, such as handle creation on CUDA, must not synchronize the
// whole device.
struct ForwardGraphCache {
  // Set once at handle creation. Only FP16 handles use graphs. Graphs were also tried for FP32 on
  // CUDA and gave no speedup on the GPUs that normally run FP32, so FP32 was left without them.
  bool enabled = false;
  static constexpr int MAX_CAPTURE_ATTEMPTS = 3;
  // Larger batch sizes always run uncaptured. A graph saves per-kernel launch overhead, which is
  // small at large batch sizes (measured 0-2% at 128 and 0-1% at 256 on CUDA GPUs from RTX 3060
  // to 5090 and A100, and no gain at 256 on RDNA2 to RDNA4 GPUs), while each captured graph holds
  // about 4 MiB of GPU memory on CUDA, for each batch size and server thread, whatever the net.
  static constexpr int MAX_CAPTURED_BATCH_SIZE = 128;
  // A new batch size is not captured while the GPU has less free memory than this, so that graphs
  // do not use up memory that later allocations, such as loading another net, need.
  static constexpr size_t MIN_FREE_BYTES_TO_CAPTURE = (size_t)1 << 30;
  bool loggedLowMemory = false;
  std::vector<cudaGraphExec_t> execs;
  std::vector<int> calls;
  std::vector<int> failedCaptures;
  ~ForwardGraphCache() {
    destroyAll();
  }
  void destroyAll() {
    for(cudaGraphExec_t e: execs)
      if(e != nullptr) (void)cudaGraphExecDestroy(e);
    execs.clear();
  }
};

#ifdef KATAGO_GPU_HIP
// HIP rejects operations on the legacy default stream, such as the synchronous weight uploads and
// the default-stream synchronize of handle creation, while any stream in the process is capturing
// a graph, and the capture then fails too. CUDA allows them while a non-blocking stream captures.
// GPU library setup and teardown may also do this internally. So on ROCm, creating and destroying
// a compute handle holds this lock exclusively, and a capture holds it shared and is skipped when
// it is not immediately available (see runForwardMaybeGraph).
static std::shared_mutex& rocmGraphCaptureMutex() {
  static std::shared_mutex mutex;
  return mutex;
}
#else
// See ForwardGraphCache. One lock per GPU, since a device synchronize only affects captures on its
// own GPU. Devices beyond the array size share locks, which is still safe.
static std::shared_mutex& cudaGraphCaptureMutex(int gpuIdx) {
  static std::shared_mutex mutexes[64];
  return mutexes[(unsigned int)gpuIdx % 64];
}

// Whether CUDA graphs are used when cudaUseCudaGraphs is auto. Off on compute capability 8.6 (RTX
// 30xx, RTX A2000-A6000, A10, A40). There, graph replays can fail with an illegal memory access
// (Xid 31, an instruction or constant fetch from an unmapped address) when a process has two or
// more server threads on a GPU, their graph work overlaps on the GPU, and another process also
// uses that GPU. During testing, not seen on compute capability 7.5, 8.0 or 8.9 GPUs.
// Other compute capabilities, or rocm, are not well tested.
static bool cudaGraphsOnByDefault(int majorComputeCapability, int minorComputeCapability) {
  return !(majorComputeCapability == 8 && minorComputeCapability == 6);
}
#endif

struct ComputeHandle {
  std::unique_ptr<CudaHandles> cudaHandles;
  std::unique_ptr<Model> model;
  std::unique_ptr<ScratchBuffers> scratch;
  std::unique_ptr<Buffers> buffers;
  ForwardGraphCache graphCache;
  const bool usingFP16;
  const int nnXLen;
  const int nnYLen;
  const bool requireExactNNLen;
  const bool inputsUseNHWC;
  const bool usingNHWC;
  // The GPU this handle runs on. Only set and used on CUDA, to pick cudaGraphCaptureMutex.
  const int gpuIdx = 0;

#ifdef KATAGO_GPU_CUDA
  ComputeHandle(
    const ComputeContext* context,
    const LoadedModel* loadedModel,
    Logger* logger,
    int gpuIdx_,
    int majorComputeCapability,
    int minorComputeCapability,
    int maxBatchSize,
    bool requireExactNNLen_,
    bool inputsUseNHWC_,
    bool useFP16,
    bool useNHWC
  ) :
    usingFP16(useFP16),
    nnXLen(context->nnXLen),
    nnYLen(context->nnYLen),
    requireExactNNLen(requireExactNNLen_),
    inputsUseNHWC(inputsUseNHWC_),
    usingNHWC(useNHWC),
    gpuIdx(gpuIdx_)
  {
#ifdef KATAGO_FASTCUDA
    // supportsFastKernels loads the INT8 kernels, which can take long, so call it only if INT8 is requested.
    const bool gpuCanRunFast =
      context->int8Requested && useFP16 && useNHWC && fc::supportsFastKernels(majorComputeCapability);
    const fc::Mode fastMode = gpuCanRunFast ? context->fastMode : fc::Mode::Off;
#endif
    // See ForwardGraphCache. On CUDA, building a handle does not synchronize the whole device, so
    // construction runs without the lock. Only the release of a partly built handle after an
    // exception takes it, since that destroys the cuBLAS handle.
    struct ReleaseOnFailure {
      ComputeHandle* handle;
      bool armed;
      ~ReleaseOnFailure() {
        if(armed) {
          std::unique_lock<std::shared_mutex> captureExclusion(cudaGraphCaptureMutex(handle->gpuIdx));
          handle->buffers.reset();
          handle->scratch.reset();
          handle->model.reset();
          handle->cudaHandles.reset();
        }
      }
    } releaseOnFailure{this, true};
    cudaHandles = std::make_unique<CudaHandles>(majorComputeCapability,minorComputeCapability);
    // Must be set before building the model: ConvLayer reads it at construction to pick the 1x1 conv path,
    // and the weight-owning layers read shareModelWeights at construction.
    cudaHandles->logger = logger;
#ifdef KATAGO_FASTCUDA
    cudaHandles->fastMode = fastMode;
    if(fastMode != fc::Mode::Off) {
      cudaHandles->calibration = context->calibration;
      cudaHandles->allowV16 = maxBatchSize <= 65535 && nnXLen == 19 && nnYLen == 19;
      cudaHandles->keepNextPairInFP16 = context->int8FirstPairFP16;
    }
#endif
    cudaHandles->cudaDisableGraphSDPA = context->cudaDisableGraphSDPA;
    cudaHandles->use1x1MatmulMode = context->use1x1MatmulMode;
    cudaHandles->shareModelWeights = context->shareModelWeights;
    cudaHandles->fuseResidualNorm = context->fuseResidualNorm;
    cudaHandles->combineQKV = context->combineQKV;
    graphCache.enabled =
      useFP16 &&
      (context->useCudaGraphsMode == enabled_t::True ||
       (context->useCudaGraphsMode == enabled_t::Auto && cudaGraphsOnByDefault(majorComputeCapability, minorComputeCapability)));
#ifdef DEBUG_INTERMEDIATE_VALUES
    // The debug prints synchronize the device, which must not happen while a graph is being captured.
    graphCache.enabled = false;
#endif
    cudaHandles->mmaAttentionFP16Accum = context->mmaAttentionFP16Accum;
    // Decided before Model construction: TransformerAttentionBlock commits to the combined
    // QKV weight layout at construction when the mma attention path will handle its shapes.
    {
      bool hasMma =
        majorComputeCapability >= 8 ||
        (majorComputeCapability == 7 && minorComputeCapability >= 5);
      bool wantMmaAttention =
        context->useMmaAttentionMode == enabled_t::True ||
        (context->useMmaAttentionMode == enabled_t::Auto && hasMma);
      cudaHandles->mmaAttentionEnabled = wantMmaAttention && customCudaFlashAttentionMmaSupported();
      if(wantMmaAttention && !cudaHandles->mmaAttentionEnabled) {
        // The probe failing on a compute-capability-7.5+ GPU means the kernel did not survive
        // compilation or JIT for this device (e.g. this binary lacks both SASS and JIT-able PTX
        // for it). Losing the mma path is a large silent slowdown on some GPUs, so be loud.
        if(context->useMmaAttentionMode == enabled_t::True)
          throw StringError("Cuda backend: cudaUseMmaAttention=true but the mma flash attention kernel is not functional on this GPU/driver/build");
        if(logger != NULL)
          logger->write(
            "WARNING: Cuda backend: mma flash attention kernel not functional on this GPU/driver/build, transformer models will fall back to slower attention paths");
      }
    }
#ifdef USE_CUTLASS_FUSED_FFN
    // Decided before Model construction because TransformerFFNBlock commits to a weight layout
    // based on it. The probe runs a real tiny dual GEMM, guarding the same empty-stub JIT
    // hazard as the mma kernel plus any launch-time failure.
    {
      bool wantFusedFFN =
        context->useFusedFFNMode == enabled_t::True ||
        (context->useFusedFFNMode == enabled_t::Auto && majorComputeCapability >= 8);
      bool fusedFFNProbeOk = wantFusedFFN && useFP16 && CudaFusedFFN::supportedOnCurrentDevice();
      cudaHandles->fusedFFNEnabled = fusedFFNProbeOk;
      if(context->useFusedFFNMode == enabled_t::True && !cudaHandles->fusedFFNEnabled)
        throw StringError(
          "Cuda backend: cudaUseFusedFFN=true but the fused FFN kernel is not usable here (requires FP16 and a functional sm_80+ build)");
      // Same loudness policy as the mma attention probe above: losing this kernel on a GPU that
      // should support it is a large silent slowdown, so say so.
      if(wantFusedFFN && useFP16 && !fusedFFNProbeOk && logger != NULL)
        logger->write(
          "WARNING: Cuda backend: CUTLASS fused FFN kernel not functional on this GPU/driver/build, transformer models will use the slower unfused FFN path");
    }
#else
    if(context->useFusedFFNMode == enabled_t::True)
      throw StringError("Cuda backend: cudaUseFusedFFN=true but this build was compiled without CUTLASS (external/cutlass missing at build time)");
#endif
    model = std::make_unique<Model>(
      cudaHandles.get(), &(loadedModel->modelDesc), maxBatchSize,
      nnXLen, nnYLen, inputsUseNHWC, useFP16, useNHWC
    );
#ifdef KATAGO_FASTCUDA
    if(logger != NULL && context->int8Requested) {
      if(cudaHandles->hasFastStack)
        logger->write(string("Cuda backend: using INT8 for transformer blocks") + (cudaHandles->calibration ? ", calibrated" : "") +
          (context->int8FirstPairFP16 ? ", first pair of blocks in FP16" : ""));
      else {
        const string reason =
          context->int8OffReason != "" ? context->int8OffReason :
          !useFP16 || !useNHWC ? "it needs FP16 and NHWC" :
          !gpuCanRunFast ? "it needs compute capability 8.0 or later, and kernels compiled for this GPU" :
          "it does not support the blocks of this neural net";
        logger->write("Cuda backend: not using INT8, since " + reason);
      }
    }
#endif
    scratch = std::make_unique<ScratchBuffers>(maxBatchSize, nnXLen, nnYLen, useFP16);
    buffers = std::make_unique<Buffers>(cudaHandles.get(), *model, *scratch);

    //Synchronize after creating buffers and copying all the weights, just in case. Only this
    //handle's stream and the default stream are synchronized, not the whole device. A device-wide
    //synchronize can crash the process if another handle on this GPU is capturing a CUDA graph at
    //the time (see ForwardGraphCache).
    CUDA_ERR("ComputeHandle", cudaStreamSynchronize(cudaHandles->stream));
    CUDA_ERR("ComputeHandle", cudaStreamSynchronize(0));
    releaseOnFailure.armed = false;
  }
#else  // KATAGO_GPU_HIP
  ComputeHandle(
    const ComputeContext* context,
    const LoadedModel* loadedModel,
    Logger* logger,
    int majorComputeCapability,
    int minorComputeCapability,
    bool ckFmhaArchSupported,
    bool preferMiopen1x1Conv,
    bool archHasDot2,
    bool archDot2AttentionPreferred,
    bool archHasCkGemm,
    RocmMmaFamily mmaFamily,
    int numMultiprocessors,
    int waveSize,
    int maxBatchSize,
    bool requireExactNNLen_,
    bool inputsUseNHWC_,
    bool useFP16,
    bool useNHWC
  ) :
    usingFP16(useFP16),
    nnXLen(context->nnXLen),
    nnYLen(context->nnYLen),
    requireExactNNLen(requireExactNNLen_),
    inputsUseNHWC(inputsUseNHWC_),
    usingNHWC(useNHWC)
  {
    // See rocmGraphCaptureMutex.
    std::unique_lock<std::shared_mutex> captureExclusion(rocmGraphCaptureMutex());
    // If construction throws partway, this releases what was already built while the lock above is
    // still held, rather than leaving it to the member destructors after the lock is released.
    struct ReleaseOnFailure {
      ComputeHandle* handle;
      bool armed;
      ~ReleaseOnFailure() {
        if(armed) {
          handle->buffers.reset();
          handle->scratch.reset();
          handle->model.reset();
          handle->cudaHandles.reset();
        }
      }
    } releaseOnFailure{this, true};
    cudaHandles = std::make_unique<CudaHandles>(
      majorComputeCapability,minorComputeCapability,logger,ckFmhaArchSupported,context->disableFusedAttention);
    // Must be set before building the model: the weight-owning layers and ConvLayer read them
    // at construction.
    cudaHandles->shareModelWeights = context->shareModelWeights;
    cudaHandles->fuseResidualNorm = context->fuseResidualNorm;
    // Resolved here rather than in ConvLayer, which has no device properties. On CDNA, MIOpen
    // sends NHWC 1x1 convs to the same MFMA implicit-GEMM solvers that make NHWC the preferred
    // layout there, and measured slightly faster than the GEMM. Elsewhere its NHWC coverage is
    // weak and the GEMM is much faster. True and False still force the choice.
    cudaHandles->use1x1MatmulMode =
      (context->use1x1MatmulMode == enabled_t::Auto && preferMiopen1x1Conv)
      ? enabled_t::False : context->use1x1MatmulMode;
    if(context->useDot2AttentionMode == enabled_t::True && !archHasDot2)
      throw StringError("rocmUseDot2Attention = true, but this GPU does not support the dot2 attention kernels (it has no v_dot2_f32_f16 instruction); set rocmUseDot2Attention = auto");
    cudaHandles->dot2AttentionEnabled = archHasDot2 && context->useDot2AttentionMode != enabled_t::False;
    cudaHandles->dot2AttentionPreferred =
      cudaHandles->dot2AttentionEnabled &&
      (context->useDot2AttentionMode == enabled_t::True || archDot2AttentionPreferred);
    cudaHandles->dot2AttentionForced = cudaHandles->dot2AttentionEnabled && context->useDot2AttentionMode == enabled_t::True;
    cudaHandles->numMultiprocessors = numMultiprocessors;
    cudaHandles->waveSize = waveSize;
    if(context->useCkGemmMode == enabled_t::True && !archHasCkGemm)
      throw StringError("rocmUseCkGemm = true, but this build has no CK GEMM kernels for this GPU architecture (only gfx103x is supported)");
    // Only the FP16 GEMMs have CK kernels; must be set before building the model, whose layers
    // choose their weight layout by it.
    cudaHandles->ckGemmEnabled = useFP16 && archHasCkGemm && context->useCkGemmMode != enabled_t::False;
    if(context->useMmaGemmMode == enabled_t::True && mmaFamily == RocmMmaFamily::NONE)
      throw StringError("rocmUseMmaGemm = true, but this GPU architecture has no matrix core instructions the backend supports (only CDNA, RDNA3 and RDNA4 GPUs)");
    cudaHandles->mmaFamily = mmaFamily;
    cudaHandles->mmaGemmEnabled = useFP16 && mmaFamily != RocmMmaFamily::NONE && context->useMmaGemmMode != enabled_t::False;
#if !(defined(hipblasVersionMajor) && hipblasVersionMajor >= 2)
    // The fused paths' hipBLAS candidates need hipblasGemmEx with FP32 compute and a row sums of
    // squares output (hipBLAS 2.0, ROCm 6.0); older hipBLAS is below the documented minimum anyway.
    cudaHandles->ckGemmEnabled = false;
    cudaHandles->mmaGemmEnabled = false;
#endif
    cudaHandles->fusedGemmEnabled = cudaHandles->ckGemmEnabled || cudaHandles->mmaGemmEnabled;
    graphCache.enabled = context->useGraphs && useFP16;
#ifdef DEBUG_INTERMEDIATE_VALUES
    // The debug prints synchronize the device, which must not happen while a graph is being captured.
    graphCache.enabled = false;
#endif
    if(cudaHandles->ckGemmEnabled && logger != NULL)
      logger->write("ROCm backend: CK DPP GEMM kernels enabled for FP16 token GEMMs, used per shape where faster than hipBLAS");
    if(cudaHandles->mmaGemmEnabled && logger != NULL)
      logger->write("ROCm backend: matrix core GEMM kernels enabled for FP16 token GEMMs, used per shape where faster than hipBLAS");
    model = std::make_unique<Model>(
      cudaHandles.get(), &(loadedModel->modelDesc), maxBatchSize,
      nnXLen, nnYLen, inputsUseNHWC, useFP16, useNHWC
    );
    scratch = std::make_unique<ScratchBuffers>(maxBatchSize, nnXLen, nnYLen, useFP16);
    buffers = std::make_unique<Buffers>(cudaHandles.get(), *model, *scratch);

    //Synchronize after creating buffers and copying all the weights, just in case. As in the CUDA
    //variant, only this handle's stream and the default stream, not the whole device, since
    //another handle on this GPU may be capturing a graph (see ForwardGraphCache).
    CUDA_ERR("ComputeHandle", hipStreamSynchronize(cudaHandles->stream.stream));
    CUDA_ERR("ComputeHandle", hipStreamSynchronize(0));
    releaseOnFailure.armed = false;
  }
#endif
  ~ComputeHandle() {
    // See ForwardGraphCache. The GPU resources are released below under the lock, rather than by
    // the member destructors after this body returns.
#ifdef KATAGO_GPU_HIP
    std::unique_lock<std::shared_mutex> captureExclusion(rocmGraphCaptureMutex());
#else
    std::unique_lock<std::shared_mutex> captureExclusion(cudaGraphCaptureMutex(gpuIdx));
#endif
    // The resources freed below are released without waiting for pending stream work. Normal
    // paths are safe because getOutput ends with a stream synchronize, but teardown after an error
    // partway through getOutput could otherwise free memory that async copies or kernels still
    // reference.
    (void)cudaStreamSynchronize(cudaHandles->stream.stream);
    graphCache.destroyAll();
    buffers.reset();
    scratch.reset();
    model.reset();
    cudaHandles.reset();
  }

  ComputeHandle() = delete;
  ComputeHandle(const ComputeHandle&) = delete;
  ComputeHandle& operator=(const ComputeHandle&) = delete;
};

// Refuses at load an nnMaxBatchSize whose tensors the kernels cannot index. Most custom kernels index
// with 32-bit ints over batch * board positions * channels of one tensor, with the same limit as the
// run-time guards, and the attention bias that
// cudnn SDPA and CK fused attention take has batch * positions^2 elements. Runs before the handle builds
// anything, since cuDNN and MIOpen setup for every batch size up to the max can take minutes.
static void checkMaxBatchSizeForKernels(const ComputeContext* context, const LoadedModel* loadedModel, int maxBatchSize) {
  const ModelDesc& desc = loadedModel->modelDesc;
  const int64_t numPositions = (int64_t)context->nnXLen * context->nnYLen;
  int64_t maxChannels = desc.maxChannelsPerPosition();
  if(desc.maxAttentionHeads() > 0)
    maxChannels = std::max(maxChannels, numPositions);
  ModelDesc::checkMaxBatchSizeFits(
    KATAGO_GPU_BACKEND_NAME, "its widest activation tensor, with " + Global::int64ToString(maxChannels) + " values per board position,",
    maxBatchSize, numPositions * maxChannels, TensorLimits::MAX_ELEMENTS_INT32_INDEXED);
}

#ifdef KATAGO_FASTCUDA
static std::shared_ptr<const fc::Calibration> calibrateInt8(
  const ComputeContext& context, const LoadedModel* loadedModel, Logger* logger,
  int gpuIdx, int majorComputeCapability, int minorComputeCapability, bool inputsUseNHWC
) {
  const ModelDesc& desc = loadedModel->modelDesc;
  if(!fc::canCalibrate(desc)) {
    if(logger != NULL)
      logger->write("Cuda backend: INT8 calibration skipped, no blocks of this net run in INT8");
    return std::make_shared<fc::Calibration>();
  }
  ClockTimer timer;

  // Most of the positions are 19x19, so evaluate them at that size even if the net will run on smaller inputs.
  ComputeContext passContext = context;
  passContext.nnXLen = 19;
  passContext.nnYLen = 19;

  std::vector<std::unique_ptr<NNResultBuf>> positions;
  TestCommon::getBackendReferenceInputs(
    desc.modelVersion,
    BoardHistoryModes(desc.preferPassAliveUnderSuicideRules,desc.preferExcludeTerritoryAdjacentToAtari),
    passContext.nnXLen,passContext.nnYLen,inputsUseNHWC,desc.numInputMetaChannels > 0,positions);
  const int batchSize = 32;
  // The offsets use two symmetries of each position to reduce their sampling error. More symmetries
  // barely reduce it further, since most of it comes from the choice of positions.
  const int numPasses = 2;
  std::unique_ptr<InputBuffers,void(*)(InputBuffers*)> inputBuffers(
    NeuralNet::createInputBuffers(loadedModel,batchSize,passContext.nnXLen,passContext.nnYLen),NeuralNet::freeInputBuffers);
  std::vector<NNOutput> outputs(batchSize);
  for(NNOutput& output : outputs) {
    output.nnXLen = passContext.nnXLen;
    output.nnYLen = passContext.nnYLen;
    output.whiteOwnerMap = NULL;
  }

  // Evaluates all positions numPasses times, recording the moments in the first pass if a recorder is given.
  auto evaluate = [&](FastCudaMomentsRecorder* recorder) {
    const bool requireExactNNLen = false;
    const bool useFP16 = true;
    const bool useNHWC = true;
    ComputeHandle handle(
      &passContext,loadedModel,NULL,gpuIdx,majorComputeCapability,minorComputeCapability,batchSize,
      requireExactNNLen,inputsUseNHWC,useFP16,useNHWC);
    NeuralNet::setIsWarmup(&handle,true);
    std::vector<fc::RawOutputs> results;
    std::vector<NNResultBuf*> batch;
    std::vector<NNOutput*> batchOutputs;
    for(int pass = 0; pass < numPasses; pass++) {
      handle.cudaHandles->momentsRecorder = pass == 0 ? recorder : nullptr;
      for(size_t start = 0; start < positions.size(); start += batchSize) {
        batch.clear();
        batchOutputs.clear();
        for(size_t i = start; i < std::min(positions.size(),start + batchSize); i++) {
          // Mix the symmetries within each pass, so that the moments cover all of them.
          positions[i]->symmetry = (int)((i + pass) % SymmetryHelpers::NUM_SYMMETRIES);
          batch.push_back(positions[i].get());
          batchOutputs.push_back(&outputs[i - start]);
        }
        NeuralNet::getOutput(&handle,inputBuffers.get(),(int)batch.size(),batch.data(),batchOutputs);
        for(const NNOutput* output : batchOutputs)
          results.push_back(fc::getRawOutputs(*output));
      }
    }
    return results;
  };

  // The recorder runs host code within the forward pass, which a replayed graph would skip.
  passContext.useCudaGraphsMode = enabled_t::False;
  passContext.fastMode = fc::Mode::Off;
  FastCudaMomentsRecorder recorder;
  const std::vector<fc::RawOutputs> reference = evaluate(&recorder);
  OwnedComputeStream stream;
  const fc::ProjectionMoments moments = recorder.read(stream.stream);
  const double momentsSeconds = timer.getSeconds();

  const int numThreads = std::max(1,std::min(16,(int)std::thread::hardware_concurrency()));
  std::shared_ptr<fc::Calibration> calibration = fc::solveRounding(desc,moments,numThreads);
  const double solvedSeconds = timer.getSeconds();

  passContext.fastMode = fc::Mode::Calibrated;
  passContext.calibration = calibration;
  const std::vector<fc::RawOutputs> quantized = evaluate(nullptr);
  calibration->offsets = fc::fitOffsets(desc.postProcessParams,reference,quantized);
  if(logger != NULL) {
    const fc::OutputOffsets& o = calibration->offsets;
    logger->write(Global::strprintf(
      "Cuda backend: INT8 calibration with %d positions took %.1fs (FP16 pass %.1fs, rounding %.1fs on %d threads, INT8 pass %.1fs)",
      (int)positions.size(),timer.getSeconds(),momentsSeconds,solvedSeconds - momentsSeconds,numThreads,
      timer.getSeconds() - solvedSeconds));
    logger->write(Global::strprintf(
      "Cuda backend: INT8 calibration raw output offsets win-loss %.5f scoreMean %.5f scoreStdev %.5f lead %.5f"
      " varTimeLeft %.5f shorttermWinlossError %.5f shorttermScoreError %.5f",
      o.winMinusLoss,o.scoreMean,o.scoreStdev,o.lead,o.varTimeLeft,o.shorttermWinlossError,o.shorttermScoreError));
  }
  return calibration;
}
#endif

#ifdef KATAGO_GPU_CUDA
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
  checkMaxBatchSizeForKernels(context, loadedModel, maxBatchSize);
  //Use whatever CUDA believes GPU 0 to be.
  if(gpuIdxForThisThread == -1)
    gpuIdxForThisThread = 0;

  CUDA_ERR("createComputeHandle",cudaSetDevice(gpuIdxForThisThread));

  cudaDeviceProp prop;
  CUDA_ERR("createComputeHandle",cudaGetDeviceProperties(&prop,gpuIdxForThisThread));

  bool useFP16 = false;
  bool useNHWC = false;
  //Old GPUs - use FP32 and explicitly fail if FP16 enabled
  if(prop.major < 5 || (prop.major == 5 && prop.minor < 3)) {
    if(context->useFP16Mode == enabled_t::True)
      throw StringError("Cuda device versions below 5.3 do not support useFP16=true");
    if(context->useNHWCMode == enabled_t::True)
      useNHWC = true;
  }
  //In theory these GPUs support FP16, so allow if the user wants.
  else if(prop.major < 6) {
    if(context->useFP16Mode == enabled_t::True)
      useFP16 = true;
    if(context->useNHWCMode == enabled_t::True)
      useNHWC = true;
  }
  //On Pascal architecture, default to using FP16 operations
  //Actually, just use FP32 - there's a risk that on certain cards this might just be a lot worse.
  //A user manually fine-tuning for performance can just enable it themselves if they know how.
  //Do the same for the GTX 16 series, which is newer but has no tensor cores. FP16 is much slower on it, and
  //convnets can output NaN in FP16. It shares its compute capability with RTX 20 GPUs, so check the name.
  else if(prop.major < 7 || string(prop.name).find("GTX 16") != string::npos) {
    if(context->useFP16Mode == enabled_t::True)
      useFP16 = true;
    if(context->useNHWCMode == enabled_t::True)
      useNHWC = true;
  }
  //On Volta and higher, use FP16 and NHWC together because we have tensor cores.
  else {
    if(context->useFP16Mode == enabled_t::True || context->useFP16Mode == enabled_t::Auto)
      useFP16 = true;
    if(context->useNHWCMode == enabled_t::True || (context->useNHWCMode == enabled_t::Auto && useFP16))
      useNHWC = true;
  }

  //The CUDA transformer block implementation only supports NHWC (its channel projections, RoPE, and
  //attention all assume the channel dim is contiguous per position). Unlike convnets, NHWC here is not
  //tied to FP16/tensor-cores - the transformer kernels have FP32 paths too. So for transformer models
  //force NHWC regardless of the FP16/NHWC-mode decision above, otherwise FP32 (or NHWC=false) would hit
  //the "NCHW layout not supported" throw. No effect on convnets.
  if(!useNHWC && loadedModel->modelDesc.trunk.hasAnyTransformerBlocks()) {
    if(context->useNHWCMode == enabled_t::False)
      throw StringError("CUDA backend: transformer models require NHWC, but cudaUseNHWC=false was set");
    useNHWC = true;
  }

  if(logger != NULL) {
    logger->write(
      "Cuda backend thread " + Global::intToString(serverThreadIdx) + ": Found GPU " + string(prop.name)
      + " memory " + Global::uint64ToString(prop.totalGlobalMem)
      + " compute capability major " + Global::intToString(prop.major)
      + " minor " + Global::intToString(prop.minor)
    );
    logger->write(
      "Cuda backend thread " + Global::intToString(serverThreadIdx) + ": Model version " + Global::intToString(loadedModel->modelDesc.modelVersion) +
      " useFP16 = " + Global::boolToString(useFP16) +
      " useNHWC = " + Global::boolToString(useNHWC)
    );
    logger->write(
      "Cuda backend thread " + Global::intToString(serverThreadIdx) + ": Model name: " + loadedModel->modelDesc.name +
      " (" + loadedModel->modelDesc.getShortInfoString() + ")"
    );
  }

#ifdef KATAGO_FASTCUDA
  if(context->int8Requested && useFP16 && useNHWC && fc::supportsFastKernels(prop.major)) {
    std::lock_guard<std::mutex> lock(*context->calibrationMutex);
    if(context->fastMode == fc::Mode::Calibrated && !context->calibration) {
      try {
        context->calibration = calibrateInt8(
          *context,loadedModel,logger,gpuIdxForThisThread,prop.major,prop.minor,inputsUseNHWC);
      }
      catch(const std::exception& e) {
        if(logger != NULL)
          logger->write(string("WARNING: Cuda backend: INT8 calibration failed: ") + e.what());
        // Later checks must not report the error of the failed calibration.
        (void)cudaGetLastError();
        context->fastMode = fc::Mode::Off;
        context->int8OffReason = "calibration failed";
      }
    }
  }
#endif

  // A persisting-L2 access policy window on the trunk residual buffer was tried here and
  // removed (see git history): it measured -10% to -30% on H100 and slightly negative on
  // 4090/Blackwell convnets, since the L2 set-aside starves everything else.
  ComputeHandle* gpuHandle = new ComputeHandle(
    context,loadedModel,logger,gpuIdxForThisThread,prop.major,prop.minor,maxBatchSize,requireExactNNLen,inputsUseNHWC,useFP16,useNHWC
  );
  // Graphs are captured lazily, one batch size at a time, so this is logged here at startup and
  // not at the first capture. Only capture failures are logged later.
  if(logger != NULL && gpuHandle->graphCache.enabled)
    logger->write(
      "Cuda backend thread " + Global::intToString(serverThreadIdx) + ": using CUDA graphs for forward passes at batch sizes up to " +
      Global::intToString(ForwardGraphCache::MAX_CAPTURED_BATCH_SIZE));
  else if(logger != NULL && gpuHandle->usingFP16 && context->useCudaGraphsMode == enabled_t::Auto && !cudaGraphsOnByDefault(prop.major, prop.minor))
    logger->write(
      "Cuda backend thread " + Global::intToString(serverThreadIdx) +
      ": not using CUDA graphs, off by default on RTX 30xx or other compute capability 8.6 GPUs due to rare crashes when running concurrently with other GPU use (set cudaUseCudaGraphs = true to use)");
  return gpuHandle;
}
#else  // KATAGO_GPU_HIP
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
  checkMaxBatchSizeForKernels(context, loadedModel, maxBatchSize);
  //Use whatever HIP believes GPU 0 to be.
  if(gpuIdxForThisThread == -1)
    gpuIdxForThisThread = 0;

  CUDA_ERR("createComputeHandle",hipSetDevice(gpuIdxForThisThread));

  hipDeviceProp_t prop;
  CUDA_ERR("createComputeHandle",hipGetDeviceProperties(&prop,gpuIdxForThisThread));

  bool useFP16 = false;
  bool useNHWC = false;
  if(context->useFP16Mode == enabled_t::True || context->useFP16Mode == enabled_t::Auto)
    useFP16 = true;
  if(context->useNHWCMode == enabled_t::True)
    useNHWC = true;

  // Every arch in the default CMAKE_HIP_ARCHITECTURES list supports packed FP16, so FP16 "Auto"
  // enables it unconditionally. But if this build's arch list wasn't recognized by the CMake
  // HIP_SUPPORTS_FP16 check, the half-precision kernels compiled to empty stubs - detect that and
  // refuse (or auto-disable) FP16 loudly rather than silently computing garbage.
  if(useFP16 && !customCudaFp16KernelsCompiled()) {
    if(context->useFP16Mode == enabled_t::True)
      throw StringError("rocmUseFP16 = true, but this build was compiled without FP16 kernel support (HIP_SUPPORTS_FP16 was not defined; check the GPU architecture list the build used)");
    useFP16 = false;
    if(logger != NULL)
      logger->write("ROCm backend: this build was compiled without FP16 kernel support; using FP32");
  }

  // Mirror the CUDA backend's tensor-core rule: on archs whose matrix instructions make NHWC
  // convolutions the fast path, NHWC "Auto" turns NHWC on together with FP16. Decided after the
  // FP16-kernel check above so a build that just downgraded to FP32 does not also switch layouts.
  if(context->useNHWCMode == enabled_t::Auto && useFP16 && isNhwcFp16PreferredArch(prop))
    useNHWC = true;

  // The transformer block implementation (attention/RoPE/FFN) only supports NHWC, since its channel
  // projections assume the channel dim is contiguous per spatial position. Force NHWC for transformer
  // models regardless of the useNHWCMode decision above, matching the CUDA backend's behavior.
  if(!useNHWC && loadedModel->modelDesc.trunk.hasAnyTransformerBlocks()) {
    if(context->useNHWCMode == enabled_t::False)
      throw StringError("ROCm backend: transformer models require NHWC, but rocmUseNHWC=false was set");
    useNHWC = true;
  }

  if(logger != NULL) {
    logger->write(
      "ROCm backend thread " + Global::intToString(serverThreadIdx) + ": Found GPU " + string(prop.name)
      + " memory " + Global::uint64ToString(prop.totalGlobalMem)
      + " compute capability major " + Global::intToString(prop.major)
      + " minor " + Global::intToString(prop.minor)
    );
    logger->write(
      "ROCm backend thread " + Global::intToString(serverThreadIdx) + ": Model version " + Global::intToString(loadedModel->modelDesc.modelVersion) +
      " useFP16 = " + Global::boolToString(useFP16) +
      " useNHWC = " + Global::boolToString(useNHWC)
    );
    logger->write(
      "ROCm backend thread " + Global::intToString(serverThreadIdx) + ": Model name: " + loadedModel->modelDesc.name +
      " (" + loadedModel->modelDesc.getShortInfoString() + ")"
    );
    logger->write(
      "MIOpen finding convolution algorithms for GPU " + string(prop.name) + ". This may take a while, please wait......"
    );
  }

#if KATAGO_ROCM_HAS_CK_GEMM
  const bool archHasCkGemm = rocmCkGemmSupportsArch(prop.gcnArchName);
#else
  const bool archHasCkGemm = false;
#endif
  // Reusing the NHWC predicate: the archs that prefer MIOpen's NHWC 1x1 conv over a GEMM are the
  // same ones that prefer NHWC at all.
  ComputeHandle* gpuHandle = new ComputeHandle(
    context,loadedModel,logger,prop.major,prop.minor,isCkFmhaSupportedArch(prop),
    isNhwcFp16PreferredArch(prop), rocmArchHasDot2(prop.gcnArchName), rocmDot2AttentionPreferredArch(prop.gcnArchName),
    archHasCkGemm, rocmMmaGemmFamily(prop.gcnArchName),
    prop.multiProcessorCount, prop.warpSize,
    maxBatchSize,requireExactNNLen,inputsUseNHWC,useFP16,useNHWC
  );
  // Clear any sticky HIP error left behind by MIOpen/rocBLAS internal kernel probing
  // (e.g. hipFuncGetAttributes returning hipErrorInvalidImage before falling back)
  // so the first cudaPeekAtLastError() in getOutput() does not spuriously fail.
  (void)cudaGetLastError();
  if(logger != NULL && gpuHandle->graphCache.enabled)
    logger->write(
      "ROCm backend thread " + Global::intToString(serverThreadIdx) + ": using HIP graphs for forward passes at batch sizes up to " +
      Global::intToString(ForwardGraphCache::MAX_CAPTURED_BATCH_SIZE));
  return gpuHandle;
}
#endif

void NeuralNet::freeComputeHandle(ComputeHandle* gpuHandle) {
  delete gpuHandle;
}

bool NeuralNet::isUsingFP16(const ComputeHandle* handle) {
  return handle->usingFP16;
}

bool NeuralNet::isUsingInt8(const ComputeHandle* handle) {
#ifdef KATAGO_FASTCUDA
  return handle->cudaHandles->hasFastStack;
#else
  (void)handle;
  return false;
#endif
}

bool NeuralNet::setIsWarmup(const ComputeHandle* handle, bool isWarmup) {
  CudaHandles* cudaHandles = handle->cudaHandles.get();
  bool prev = cudaHandles->isWarmup;
  cudaHandles->isWarmup = isWarmup;
  return prev;
}

#ifdef KATAGO_GPU_CUDA
NeuralNet::WarmupConfig NeuralNet::getWarmupConfig(const ComputeHandle* handle) {
  // cuDNN builds an SDPA execution plan for each batch size the first time that batch size is used,
  // so a handle with an attention block that may use cudnn graph SDPA warms up every batch size.
  // The mma and scalar attention kernels need no per-batch-size setup.
  // A CUDA graph is captured the second time a batch size is used, and a warmup-mode query counts
  // as a use (see ForwardGraphCache). For timing, the two passes get every graph captured before
  // the first timed query. Graphs are only captured up to MAX_CAPTURED_BATCH_SIZE, so for graphs
  // the passes need not go further.
  const int all = WarmupConfig::ALL_BATCH_SIZES;
  const bool mayUseSDPA = handle->cudaHandles->attentionMayUseCudnnSDPA;
  const int graphMax = handle->graphCache.enabled ? ForwardGraphCache::MAX_CAPTURED_BATCH_SIZE : 0;
  WarmupConfig config;
  config.normal.warmupModeMaxBatchSize = mayUseSDPA ? all : 1;
  config.forTiming.warmupModeMaxBatchSize = mayUseSDPA ? all : std::max(1, graphMax);
  config.forTiming.ordinaryMaxBatchSize = graphMax;
  return config;
}
#else  // KATAGO_GPU_HIP
NeuralNet::WarmupConfig NeuralNet::getWarmupConfig(const ComputeHandle* handle) {
  // Nothing here needs a pass at every batch size before the first query, unlike cuDNN's SDPA
  // on CUDA. Such a warmup took 30 seconds at nnMaxBatchSize = 256 for a large transformer on an
  // RX 7900 XTX, so normal startup runs only the default single query.
  // For timing: as on CUDA, a HIP graph is captured the second time a batch size is used, up to
  // MAX_CAPTURED_BATCH_SIZE. With the fused GEMM kernels, each GEMM shape is timed over its first
  // several uses before its kernel choice settles, at every batch size, and a batch size is only
  // captured once its choices have settled (see rocmTokenGemmFusedOrHipblas). So with fused GEMM
  // kernels both passes cover every batch size. Two passes do not settle every choice, though: a
  // GEMM that runs once per forward pass, such as a head 1x1 convolution, takes one pass per timing
  // sample, which with hipBLAS and the 6 or 7 matrix core instances at 5 samples each is 35 to 40
  // passes, so tuning and graph captures continue into the first timed queries.
  const int all = WarmupConfig::ALL_BATCH_SIZES;
  const int graphMax = handle->graphCache.enabled ? ForwardGraphCache::MAX_CAPTURED_BATCH_SIZE : 0;
  const int timingMax = handle->cudaHandles->fusedGemmEnabled ? all : graphMax;
  WarmupConfig config;
  config.forTiming.warmupModeMaxBatchSize = std::max(1, timingMax);
  config.forTiming.ordinaryMaxBatchSize = timingMax;
  return config;
}
#endif

//------------------------------------------------------------------------------

void NeuralNet::printDevices() {
  int numDevices = 0;
  //Best-effort listing, so a failure here prints nothing rather than aborting. The errors are
  //checked rather than discarded because prop is left uninitialized on failure, and printing
  //prop.name would then read uninitialized memory.
  if(cudaGetDeviceCount(&numDevices) != cudaSuccess)
    return;
  for(int i = 0; i<numDevices; i++) {
    cudaDeviceProp prop;
    if(cudaGetDeviceProperties(&prop, i) != cudaSuccess)
      continue;
    cout << "Found " KATAGO_GPU_BACKEND_NAME " device " << i << ": " << prop.name << endl;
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
  // -1 (no device configured) selects device 0 in createComputeHandle.
  std::set<int> distinctDevices;
  for(int gpuIdx : gpuIdxByServerThread)
    distinctDevices.insert(gpuIdx == -1 ? 0 : gpuIdx);
  return std::max(1, (int)distinctDevices.size());
}


//------------------------------------------------------------------------------

struct InputBuffers {
  int maxBatchSize;

  size_t singleInputElts;
  size_t singleInputBytes;
  size_t singleInputGlobalElts;
  size_t singleInputGlobalBytes;
  size_t singleInputMetaElts;
  size_t singleInputMetaBytes;
  size_t singlePolicyPassResultElts;
  size_t singlePolicyPassResultBytes;
  size_t singlePolicyResultElts;
  size_t singlePolicyResultBytes;
  size_t singleValueResultElts;
  size_t singleValueResultBytes;
  size_t singleScoreValueResultElts;
  size_t singleScoreValueResultBytes;
  size_t singleOwnershipResultElts;
  size_t singleOwnershipResultBytes;

  size_t userInputBufferBytes;
  size_t userInputGlobalBufferBytes;
  size_t userInputMetaBufferBytes;
  size_t policyPassResultBufferBytes;
  size_t policyResultBufferBytes;
  size_t valueResultBufferBytes;
  size_t scoreValueResultBufferBytes;
  size_t ownershipResultBufferBytes;

  float* userInputBuffer; //Host pointer
  float* userInputGlobalBuffer; //Host pointer
  float* userInputMetaBuffer; //Host pointer

  float* policyPassResults; //Host pointer
  float* policyResults; //Host pointer
  float* valueResults; //Host pointer
  float* scoreValueResults; //Host pointer
  float* ownershipResults; //Host pointer

  InputBuffers(const LoadedModel* loadedModel, int maxBatchSz, int nnXLen, int nnYLen) {
    const ModelDesc& m = loadedModel->modelDesc;

    maxBatchSize = maxBatchSz;
    singleInputElts = (size_t)m.numInputChannels * nnXLen * nnYLen;
    singleInputBytes = (size_t)m.numInputChannels * nnXLen * nnYLen * sizeof(float);
    singleInputGlobalElts = (size_t)m.numInputGlobalChannels;
    singleInputGlobalBytes = (size_t)m.numInputGlobalChannels * sizeof(float);
    singleInputMetaElts = (size_t)m.numInputMetaChannels;
    singleInputMetaBytes = (size_t)m.numInputMetaChannels * sizeof(float);
    singlePolicyPassResultElts = (size_t)(m.numPolicyChannels);
    singlePolicyPassResultBytes = (size_t)(m.numPolicyChannels) * sizeof(float);
    singlePolicyResultElts = (size_t)(m.numPolicyChannels * nnXLen * nnYLen);
    singlePolicyResultBytes = (size_t)(m.numPolicyChannels * nnXLen * nnYLen) * sizeof(float);
    singleValueResultElts = (size_t)m.numValueChannels;
    singleValueResultBytes = (size_t)m.numValueChannels * sizeof(float);
    singleScoreValueResultElts = (size_t)m.numScoreValueChannels;
    singleScoreValueResultBytes = (size_t)m.numScoreValueChannels * sizeof(float);
    singleOwnershipResultElts = (size_t)m.numOwnershipChannels * nnXLen * nnYLen;
    singleOwnershipResultBytes = (size_t)m.numOwnershipChannels * nnXLen * nnYLen * sizeof(float);

    testAssert(NNModelVersion::getNumSpatialFeatures(m.modelVersion) == m.numInputChannels);
    testAssert(NNModelVersion::getNumGlobalFeatures(m.modelVersion) == m.numInputGlobalChannels);
    if(m.numInputMetaChannels > 0) {
      testAssert(SGFMetadata::METADATA_INPUT_NUM_CHANNELS == m.numInputMetaChannels);
    }

    userInputBufferBytes = (size_t)m.numInputChannels * maxBatchSize * nnXLen * nnYLen * sizeof(float);
    userInputGlobalBufferBytes = (size_t)m.numInputGlobalChannels * maxBatchSize * sizeof(float);
    userInputMetaBufferBytes = (size_t)m.numInputMetaChannels * maxBatchSize * sizeof(float);
    policyPassResultBufferBytes = (size_t)maxBatchSize * m.numPolicyChannels * sizeof(float);
    policyResultBufferBytes = (size_t)maxBatchSize * m.numPolicyChannels * nnXLen * nnYLen * sizeof(float);
    valueResultBufferBytes = (size_t)maxBatchSize * m.numValueChannels * sizeof(float);
    scoreValueResultBufferBytes = (size_t)maxBatchSize * m.numScoreValueChannels * sizeof(float);
    ownershipResultBufferBytes = (size_t)maxBatchSize * nnXLen * nnYLen * m.numOwnershipChannels * sizeof(float);

    // Pinned host memory, so the async transfers in getOutput are true DMA and overlap between
    // the streams of different NN server threads.
    userInputBuffer = NULL;
    userInputGlobalBuffer = NULL;
    userInputMetaBuffer = NULL;
    policyPassResults = NULL;
    policyResults = NULL;
    valueResults = NULL;
    scoreValueResults = NULL;
    ownershipResults = NULL;
    try {
      userInputBuffer = mallocPinned((size_t)m.numInputChannels * maxBatchSize * nnXLen * nnYLen);
      userInputGlobalBuffer = mallocPinned((size_t)m.numInputGlobalChannels * maxBatchSize);
      if(m.numInputMetaChannels > 0)
        userInputMetaBuffer = mallocPinned((size_t)m.numInputMetaChannels * maxBatchSize);

      policyPassResults = mallocPinned((size_t)maxBatchSize * m.numPolicyChannels);
      policyResults = mallocPinned((size_t)maxBatchSize * m.numPolicyChannels * nnXLen * nnYLen);
      valueResults = mallocPinned((size_t)maxBatchSize * m.numValueChannels);

      scoreValueResults = mallocPinned((size_t)maxBatchSize * m.numScoreValueChannels);
      ownershipResults = mallocPinned((size_t)maxBatchSize * nnXLen * nnYLen * m.numOwnershipChannels);
    }
    catch(...) {
      freeBuffers();
      throw;
    }
  }

  //Tracks each allocation's flavor so freeBuffers releases it with the matching call.
  std::vector<void*> pinnedPtrs;
  std::vector<void*> pageablePtrs;

  float* mallocPinned(size_t numFloats) {
    void* buf = NULL;
    if(cudaHostAlloc(&buf, numFloats * sizeof(float), cudaHostAllocPortable) == cudaSuccess) {
      pinnedPtrs.push_back(buf);
      return (float*)buf;
    }
    //Clear the sticky error so a later cudaPeekAtLastError doesn't see this failure.
    (void)cudaGetLastError();
    //Pinned memory is a limited resource (e.g. many KataGo processes on one machine), so degrade
    //to pageable memory rather than failing. Transfers still work, just without DMA overlap.
    static std::atomic<bool> warned(false);
    if(!warned.exchange(true))
      std::cerr << "WARNING: pinned host memory allocation failed, falling back to pageable memory for NN input/output buffers (GPU transfers may overlap less)" << std::endl;
    buf = malloc(numFloats * sizeof(float));
    if(buf == NULL)
      throw StringError("InputBuffers: out of host memory");
    pageablePtrs.push_back(buf);
    return (float*)buf;
  }

  void freeBuffers() {
    for(void* p: pinnedPtrs)
      (void)cudaFreeHost(p);
    for(void* p: pageablePtrs)
      free(p);
    pinnedPtrs.clear();
    pageablePtrs.clear();
  }

  ~InputBuffers() {
    freeBuffers();
  }

  InputBuffers() = delete;
  InputBuffers(const InputBuffers&) = delete;
  InputBuffers& operator=(const InputBuffers&) = delete;

};

InputBuffers* NeuralNet::createInputBuffers(const LoadedModel* loadedModel, int maxBatchSize, int nnXLen, int nnYLen) {
#ifdef KATAGO_GPU_HIP
  // Pinned host allocation, see rocmGraphCaptureMutex.
  std::unique_lock<std::shared_mutex> captureExclusion(rocmGraphCaptureMutex());
#endif
  return new InputBuffers(loadedModel,maxBatchSize,nnXLen,nnYLen);
}
void NeuralNet::freeInputBuffers(InputBuffers* inputBuffers) {
#ifdef KATAGO_GPU_HIP
  std::unique_lock<std::shared_mutex> captureExclusion(rocmGraphCaptureMutex());
#endif
  delete inputBuffers;
}

//---------------------------------------------------------------------------------------


template<class F>
static void runForwardMaybeGraph(ComputeHandle* gpuHandle, int batchSize, cudaStream_t stream, F&& runDeviceForward) {
  CudaHandles* cudaHandles = gpuHandle->cudaHandles.get();
  ForwardGraphCache& gc = gpuHandle->graphCache;
#ifdef KATAGO_GPU_HIP
  // Also for passes that do not capture or launch a captured graph, see NeuralNet::isLastOutputRepeatable.
  cudaHandles->fusedGemmTuningActive = false;
#endif
  if(!gc.enabled || batchSize > ForwardGraphCache::MAX_CAPTURED_BATCH_SIZE) {
    runDeviceForward();
    return;
  }
  if((int)gc.execs.size() <= batchSize) {
    gc.execs.resize(batchSize + 1, nullptr);
    gc.calls.resize(batchSize + 1, 0);
    gc.failedCaptures.resize(batchSize + 1, 0);
  }
  // An uncaptured pass. On ROCm, a pass during which a fused GEMM choice was still being timed or
  // decided does not count as a use, since the next pass may still take different kernels.
  auto runUncaptured = [&]() {
#ifdef KATAGO_GPU_HIP
    cudaHandles->fusedGemmTuningActive = false;
    runDeviceForward();
    if(cudaHandles->fusedGemmTuningActive)
      gc.calls[batchSize] = 0;
#else
    runDeviceForward();
#endif
  };
  if(cudaHandles->isWarmup) {
    if(gc.calls[batchSize] < 1)
      gc.calls[batchSize] = 1;
    runUncaptured();
    return;
  }
  if(gc.execs[batchSize] != nullptr) {
    CUDA_ERR("getOutput graph launch", cudaGraphLaunch(gc.execs[batchSize], stream));
    return;
  }
  if(gc.failedCaptures[batchSize] >= ForwardGraphCache::MAX_CAPTURE_ATTEMPTS || ++gc.calls[batchSize] < 2) {
    runUncaptured();
    return;
  }
  auto giveUp = [&](const string& why) {
    (void)cudaGetLastError();
    gc.failedCaptures[batchSize]++;
    if(cudaHandles->logger != NULL)
      cudaHandles->logger->write(
#ifdef KATAGO_GPU_HIP
        "ROCm backend: HIP graph capture failed for batch size " + Global::intToString(batchSize) + " (" + why + "), " +
#else
        "Cuda backend: CUDA graph capture failed for batch size " + Global::intToString(batchSize) + " (" + why + "), " +
#endif
        (gc.failedCaptures[batchSize] >= ForwardGraphCache::MAX_CAPTURE_ATTEMPTS ?
         "this batch size will run uncaptured from now on" : "running this batch uncaptured and retrying the capture later"));
    runUncaptured();
  };
  // See ForwardGraphCache. While another handle holds the lock exclusively, run this pass uncaptured
  // and capture on a later use of this batch size.
#ifdef KATAGO_GPU_HIP
  std::shared_lock<std::shared_mutex> captureLock(rocmGraphCaptureMutex(), std::try_to_lock);
#else
  std::shared_lock<std::shared_mutex> captureLock(cudaGraphCaptureMutex(gpuHandle->gpuIdx), std::try_to_lock);
#endif
  if(!captureLock.owns_lock()) {
    gc.calls[batchSize] = 1;
    runUncaptured();
    return;
  }
  size_t freeBytes = 0;
  size_t totalBytes = 0;
  if(cudaMemGetInfo(&freeBytes, &totalBytes) != cudaSuccess || freeBytes < ForwardGraphCache::MIN_FREE_BYTES_TO_CAPTURE) {
    (void)cudaGetLastError();
    gc.failedCaptures[batchSize] = ForwardGraphCache::MAX_CAPTURE_ATTEMPTS;
    if(!gc.loggedLowMemory && cudaHandles->logger != NULL) {
      gc.loggedLowMemory = true;
      cudaHandles->logger->write(
#ifdef KATAGO_GPU_HIP
        "ROCm backend: less than 1 GiB of GPU memory was free, so some batch sizes will run without a HIP graph"
#else
        "Cuda backend: less than 1 GiB of GPU memory was free, so some batch sizes will run without a CUDA graph"
#endif
      );
    }
    runUncaptured();
    return;
  }
  if(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
    giveUp("begin capture");
    return;
  }
  bool threw = false;
  // On ROCm, fusedGemmTuningActive is always already false here, cleared at the start of this function.
  try {
    runDeviceForward();
  }
  catch(const std::exception&) {
    threw = true;
  }
  cudaGraph_t graph = nullptr;
  cudaError_t endErr = cudaStreamEndCapture(stream, &graph);
#ifdef KATAGO_GPU_HIP
  // Should not happen, since the previous pass of this batch size had no tuning activity and
  // takes the same GEMM shapes, but a capture that recorded event operations is not reusable.
  const bool tuningDuringCapture = cudaHandles->fusedGemmTuningActive;
#else
  const bool tuningDuringCapture = false;
#endif
  if(threw || endErr != cudaSuccess || graph == nullptr || tuningDuringCapture) {
    if(graph != nullptr) (void)cudaGraphDestroy(graph);
#ifdef KATAGO_GPU_HIP
    // Events recorded during the failed capture cannot be queried, so restart the timing of any
    // GEMM choice that was still undecided.
    for(auto it = cudaHandles->fusedGemmChoices.begin(); it != cudaHandles->fusedGemmChoices.end();) {
      if(!it->second.decided)
        it = cudaHandles->fusedGemmChoices.erase(it);
      else
        ++it;
    }
#endif
    giveUp(threw ? "exception during capture" : tuningDuringCapture ? "GEMM tuning during capture" : cudaGetErrorString(endErr));
    return;
  }
  cudaGraphExec_t exec = nullptr;
  // CUDA 12 replaced the error-node and log-buffer arguments with a flags argument.
#if CUDART_VERSION >= 12000
  cudaError_t instErr = cudaGraphInstantiate(&exec, graph, 0);
#else
  cudaError_t instErr = cudaGraphInstantiate(&exec, graph, NULL, NULL, 0);
#endif
  (void)cudaGraphDestroy(graph);
  if(instErr != cudaSuccess || exec == nullptr) {
    giveUp(string("instantiate: ") + cudaGetErrorString(instErr));
    return;
  }
  // A failed first launch is treated like a failed capture rather than as a fatal error.
  cudaError_t launchErr = cudaGraphLaunch(exec, stream);
  if(launchErr != cudaSuccess) {
    (void)cudaGraphExecDestroy(exec);
    giveUp(string("first launch: ") + cudaGetErrorString(launchErr));
    return;
  }
  gc.execs[batchSize] = exec;
}

bool NeuralNet::isLastOutputRepeatable(const ComputeHandle* handle) {
#ifdef KATAGO_GPU_HIP
  return !handle->cudaHandles->fusedGemmTuningActive;
#else
  (void)handle;
  return true;
#endif
}

void NeuralNet::getOutput(
  ComputeHandle* gpuHandle,
  InputBuffers* inputBuffers,
  int numBatchEltsFilled,
  NNResultBuf** inputBufs,
  vector<NNOutput*>& outputs
) {
  //testAssert rather than assert: these guard the sizes of every device memcpy below, so an
  //oversized batch must fail loudly in release builds too rather than overflow GPU buffers.
  testAssert(numBatchEltsFilled <= inputBuffers->maxBatchSize);
  testAssert(numBatchEltsFilled > 0);
  const int batchSize = numBatchEltsFilled;
  const int nnXLen = gpuHandle->nnXLen;
  const int nnYLen = gpuHandle->nnYLen;
  const int modelVersion = gpuHandle->model->modelVersion;

  const int numSpatialFeatures = NNModelVersion::getNumSpatialFeatures(modelVersion);
  const int numGlobalFeatures = NNModelVersion::getNumGlobalFeatures(modelVersion);
  const int numMetaFeatures = inputBuffers->singleInputMetaElts;
  assert(numSpatialFeatures == gpuHandle->model->numInputChannels);
  assert(numSpatialFeatures * nnXLen * nnYLen == inputBuffers->singleInputElts);
  assert(numGlobalFeatures == inputBuffers->singleInputGlobalElts);
  const int numPolicyChannels = gpuHandle->model->numPolicyChannels;

  for(int nIdx = 0; nIdx<batchSize; nIdx++) {
    float* rowSpatialInput = inputBuffers->userInputBuffer + (inputBuffers->singleInputElts * nIdx);
    float* rowGlobalInput = inputBuffers->userInputGlobalBuffer + (inputBuffers->singleInputGlobalElts * nIdx);
    // userInputMetaBuffer is NULL when the model has no meta channels, so don't do pointer
    // arithmetic on it in that case.
    float* rowMetaInput = numMetaFeatures > 0 ? inputBuffers->userInputMetaBuffer + (inputBuffers->singleInputMetaElts * nIdx) : NULL;

    const float* rowGlobal = inputBufs[nIdx]->rowGlobalBuf.data();
    const float* rowSpatial = inputBufs[nIdx]->rowSpatialBuf.data();
    const float* rowMeta = inputBufs[nIdx]->rowMetaBuf.data();
    bool hasRowMeta = inputBufs[nIdx]->hasRowMeta;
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
  ScratchBuffers* scratch = gpuHandle->scratch.get();
  CudaHandles* cudaHandles = gpuHandle->cudaHandles.get();
  cudaStream_t stream = cudaHandles->stream;

  if(!gpuHandle->usingFP16) {
    assert(inputBuffers->userInputBufferBytes == buffers->inputBufBytes);
    assert(inputBuffers->userInputGlobalBufferBytes == buffers->inputGlobalBufBytes);
    assert(inputBuffers->userInputMetaBufferBytes == buffers->inputMetaBufBytes);
    assert(inputBuffers->policyPassResultBufferBytes == buffers->policyPassBufBytes);
    assert(inputBuffers->policyResultBufferBytes == buffers->policyBufBytes);
    assert(inputBuffers->valueResultBufferBytes == buffers->valueBufBytes);
    assert(inputBuffers->singleInputBytes == inputBuffers->singleInputElts*4);
    assert(inputBuffers->singleInputGlobalBytes == inputBuffers->singleInputGlobalElts*4);
    assert(inputBuffers->singleInputMetaBytes == inputBuffers->singleInputMetaElts*4);
    assert(inputBuffers->singlePolicyPassResultElts == numPolicyChannels);
    assert(inputBuffers->singlePolicyPassResultBytes == numPolicyChannels * sizeof(float));
    assert(inputBuffers->singlePolicyResultElts == numPolicyChannels*nnXLen*nnYLen);
    assert(inputBuffers->singlePolicyResultBytes == numPolicyChannels*nnXLen*nnYLen * sizeof(float));
    assert(inputBuffers->scoreValueResultBufferBytes == buffers->scoreValueBufBytes);
    assert(inputBuffers->ownershipResultBufferBytes == buffers->ownershipBufBytes);
    assert(inputBuffers->singleOwnershipResultElts == nnXLen*nnYLen);
    assert(inputBuffers->singleOwnershipResultBytes == nnXLen*nnYLen * sizeof(float));

    CUDA_ERR("getOutput",cudaMemcpyAsync(buffers->inputBuf, inputBuffers->userInputBuffer, inputBuffers->singleInputBytes*batchSize, cudaMemcpyHostToDevice, stream));
    CUDA_ERR("getOutput",cudaMemcpyAsync(buffers->inputGlobalBuf, inputBuffers->userInputGlobalBuffer, inputBuffers->singleInputGlobalBytes*batchSize, cudaMemcpyHostToDevice, stream));
    if(numMetaFeatures > 0) {
      CUDA_ERR("getOutput",cudaMemcpyAsync(buffers->inputMetaBuf, inputBuffers->userInputMetaBuffer, inputBuffers->singleInputMetaBytes*batchSize, cudaMemcpyHostToDevice, stream));
    }
  }
  else {
    assert(inputBuffers->userInputBufferBytes == buffers->inputBufBytesFloat);
    assert(inputBuffers->userInputGlobalBufferBytes == buffers->inputGlobalBufBytesFloat);
    assert(inputBuffers->userInputMetaBufferBytes == buffers->inputMetaBufBytesFloat);
    assert(inputBuffers->policyResultBufferBytes == buffers->policyBufBytes);
    assert(inputBuffers->valueResultBufferBytes == buffers->valueBufBytes);
    assert(inputBuffers->userInputBufferBytes == buffers->inputBufBytes*2);
    assert(inputBuffers->userInputGlobalBufferBytes == buffers->inputGlobalBufBytes*2);
    assert(inputBuffers->userInputMetaBufferBytes == buffers->inputMetaBufBytes*2);
    assert(inputBuffers->singleInputBytes == inputBuffers->singleInputElts*4);
    assert(inputBuffers->singleInputGlobalBytes == inputBuffers->singleInputGlobalElts*4);
    assert(inputBuffers->singleInputMetaBytes == inputBuffers->singleInputMetaElts*4);
    assert(inputBuffers->singlePolicyPassResultElts == numPolicyChannels);
    assert(inputBuffers->singlePolicyPassResultBytes == numPolicyChannels * sizeof(float));
    assert(inputBuffers->singlePolicyResultElts == numPolicyChannels*nnXLen*nnYLen);
    assert(inputBuffers->singlePolicyResultBytes == numPolicyChannels*nnXLen*nnYLen * sizeof(float));
    assert(inputBuffers->scoreValueResultBufferBytes == buffers->scoreValueBufBytes);
    assert(inputBuffers->ownershipResultBufferBytes == buffers->ownershipBufBytes);
    assert(inputBuffers->singleOwnershipResultElts == nnXLen*nnYLen);
    assert(inputBuffers->singleOwnershipResultBytes == nnXLen*nnYLen * sizeof(float));

    CUDA_ERR("getOutput",cudaMemcpyAsync(buffers->inputBufFloat, inputBuffers->userInputBuffer, inputBuffers->singleInputBytes*batchSize, cudaMemcpyHostToDevice, stream));
    CUDA_ERR("getOutput",cudaMemcpyAsync(buffers->inputGlobalBufFloat, inputBuffers->userInputGlobalBuffer, inputBuffers->singleInputGlobalBytes*batchSize, cudaMemcpyHostToDevice, stream));
    if(numMetaFeatures > 0) {
      CUDA_ERR("getOutput",cudaMemcpyAsync(buffers->inputMetaBufFloat, inputBuffers->userInputMetaBuffer, inputBuffers->singleInputMetaBytes*batchSize, cudaMemcpyHostToDevice, stream));
    }

  }

  auto runDeviceForward = [&]() {
  if(gpuHandle->usingFP16) {
    customCudaCopyToHalf((const float*)buffers->inputBufFloat,(half*)buffers->inputBuf,inputBuffers->singleInputElts*batchSize,cudaHandles->stream);
    CUDA_ERR("getOutput",cudaPeekAtLastError());
    customCudaCopyToHalf((const float*)buffers->inputGlobalBufFloat,(half*)buffers->inputGlobalBuf,inputBuffers->singleInputGlobalElts*batchSize,cudaHandles->stream);
    CUDA_ERR("getOutput",cudaPeekAtLastError());
    if(numMetaFeatures > 0) {
      customCudaCopyToHalf((const float*)buffers->inputMetaBufFloat,(half*)buffers->inputMetaBuf,inputBuffers->singleInputMetaElts*batchSize,cudaHandles->stream);
      CUDA_ERR("getOutput",cudaPeekAtLastError());
    }
  }

  gpuHandle->model->apply(
    gpuHandle->cudaHandles.get(),
    scratch,
    batchSize,
    gpuHandle->requireExactNNLen,

    buffers->inputBuf,
    buffers->inputGlobalBuf,
    buffers->inputMetaBuf,

    buffers->policyPassBuf,
    buffers->policyBuf,

    buffers->valueBuf,
    buffers->scoreValueBuf,
    buffers->ownershipBuf,

    buffers->workspaceBuf,
    buffers->workspaceBytes
  );
  };

  runForwardMaybeGraph(gpuHandle, batchSize, stream, runDeviceForward);

  CUDA_ERR("getOutput",cudaMemcpyAsync(inputBuffers->policyPassResults, buffers->policyPassBuf, inputBuffers->singlePolicyPassResultBytes*batchSize, cudaMemcpyDeviceToHost, stream));
  CUDA_ERR("getOutput",cudaMemcpyAsync(inputBuffers->policyResults, buffers->policyBuf, inputBuffers->singlePolicyResultBytes*batchSize, cudaMemcpyDeviceToHost, stream));
  CUDA_ERR("getOutput",cudaMemcpyAsync(inputBuffers->valueResults, buffers->valueBuf, inputBuffers->singleValueResultBytes*batchSize, cudaMemcpyDeviceToHost, stream));
  CUDA_ERR("getOutput",cudaMemcpyAsync(inputBuffers->scoreValueResults, buffers->scoreValueBuf, inputBuffers->singleScoreValueResultBytes*batchSize, cudaMemcpyDeviceToHost, stream));
  CUDA_ERR("getOutput",cudaMemcpyAsync(inputBuffers->ownershipResults, buffers->ownershipBuf, inputBuffers->singleOwnershipResultBytes*batchSize, cudaMemcpyDeviceToHost, stream));
  CUDA_ERR("getOutput",cudaStreamSynchronize(stream));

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
    // Handle version >= 12 policy optimism
    if(numPolicyChannels == 2 || (numPolicyChannels == 4 && modelVersion >= 16)) {
      if(gpuHandle->usingNHWC) {
        for(int i = 0; i<nnXLen*nnYLen; i++) {
          float p = policySrcBuf[i*numPolicyChannels];
          float pOpt = policySrcBuf[i*numPolicyChannels+1];
          policyProbsTmp[i] = p + (pOpt-p) * policyOptimism;
        }
        SymmetryHelpers::copyOutputsWithSymmetry(policyProbsTmp, policyProbs, 1, nnYLen, nnXLen, inputBufs[row]->symmetry);
        policyProbs[nnXLen*nnYLen] = policyPassSrcBuf[0] + (policyPassSrcBuf[1] - policyPassSrcBuf[0]) * policyOptimism;
      }
      else {
        for(int i = 0; i<nnXLen*nnYLen; i++) {
          float p = policySrcBuf[i];
          float pOpt = policySrcBuf[i+nnXLen*nnYLen];
          policyProbsTmp[i] = p + (pOpt-p) * policyOptimism;
        }
        SymmetryHelpers::copyOutputsWithSymmetry(policyProbsTmp, policyProbs, 1, nnYLen, nnXLen, inputBufs[row]->symmetry);
        policyProbs[nnXLen*nnYLen] = policyPassSrcBuf[0] + (policyPassSrcBuf[1] - policyPassSrcBuf[0]) * policyOptimism;
      }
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
#ifdef KATAGO_FASTCUDA
    if(cudaHandles->hasFastStack && cudaHandles->calibration)
      fc::subtractOffsets(cudaHandles->calibration->offsets,*output);
#endif
  }

}

//TESTING ----------------------------------------------------------------------------------


bool NeuralNet::testEvaluateConv(
  const ConvLayerDesc* desc,
  int desiredBatchSize,
  int nnXLen,
  int nnYLen,
  bool useFP16,
  bool useNHWC,
  const vector<float>& inputBuffer,
  vector<float>& outputBuffer
) {
  //If this build was compiled without FP16 kernel support, the half kernels are empty stubs.
  testAssert(!useFP16 || customCudaFp16KernelsCompiled());
  (void)cudaDeviceSynchronize();
  CudaHandles* cudaHandles = CudaHandles::cudaHandlesTesting();

  size_t numInputFloats = (size_t)desiredBatchSize * nnXLen * nnYLen * desc->inChannels;
  size_t numOutputFloats = (size_t)desiredBatchSize * nnXLen * nnYLen * desc->outChannels;
  if(numInputFloats != inputBuffer.size())
    throw StringError("testEvaluateConv: unexpected input buffer size");

  void* deviceInput;
  void* deviceOutput;
  CudaUtils::mallocAndCopyToDevice("deviceInput", inputBuffer.data(), numInputFloats, deviceInput, useFP16);
  CudaUtils::mallocOnDevice("deviceOutput", numOutputFloats, deviceOutput, useFP16);

  int maxBatchSize = desiredBatchSize;

  CudnnManager* manager = new CudnnManager("manager",maxBatchSize,nnXLen,nnYLen);
  ConvLayer* convLayer = new ConvLayer(cudaHandles,manager,desc,useFP16,useNHWC);

  size_t workspaceBytes =
    convLayer->requiredWorkspaceBytes(cudaHandles,desiredBatchSize);
  void* deviceWorkspace;
  CUDA_ERR("deviceWorkspace",cudaMalloc(&deviceWorkspace, workspaceBytes));


  ScratchBuffers* scratch = new ScratchBuffers(desiredBatchSize, nnXLen, nnYLen, useFP16);

  bool accumulate = false;
  convLayer->apply(
    cudaHandles,
    scratch,
    desiredBatchSize,
    accumulate,
    deviceInput,
    deviceOutput,
    deviceWorkspace,
    workspaceBytes
  );

  outputBuffer.resize(numOutputFloats);
  CudaUtils::expensiveCopyFromDevice("copyResultsToHost", outputBuffer.data(), numOutputFloats, deviceOutput, useFP16);

  (void)cudaFree(deviceWorkspace);

  delete convLayer;
  delete manager;
  (void)cudaFree(deviceInput);
  (void)cudaFree(deviceOutput);
  delete scratch;
  delete cudaHandles;

  return true;
}


bool NeuralNet::testEvaluateBatchNorm(
  const BatchNormLayerDesc* desc,
  int desiredBatchSize,
  int nnXLen,
  int nnYLen,
  bool useFP16,
  bool useNHWC,
  const vector<float>& inputBuffer,
  const vector<float>& maskBuffer,
  vector<float>& outputBuffer
) {
  //If this build was compiled without FP16 kernel support, the half kernels are empty stubs.
  testAssert(!useFP16 || customCudaFp16KernelsCompiled());
  (void)cudaDeviceSynchronize();
  CudaHandles* cudaHandles = CudaHandles::cudaHandlesTesting();

  size_t numInputFloats = (size_t)desiredBatchSize * nnXLen * nnYLen * desc->numChannels;
  size_t numMaskFloats = (size_t)desiredBatchSize * nnXLen * nnYLen;
  size_t numOutputFloats = (size_t)desiredBatchSize * nnXLen * nnYLen * desc->numChannels;
  if(numInputFloats != inputBuffer.size())
    throw StringError("testEvaluateBatchNorm: unexpected input buffer size");
  if(numMaskFloats != maskBuffer.size())
    throw StringError("testEvaluateBatchNorm: unexpected mask buffer size");

  ActivationLayerDesc actDesc;
  actDesc.activation = ACTIVATION_IDENTITY;

  void* deviceInput;
  void* deviceMask;
  void* deviceOutput;
  CudaUtils::mallocAndCopyToDevice("deviceInput", inputBuffer.data(), numInputFloats, deviceInput, useFP16);
  CudaUtils::mallocAndCopyToDevice("deviceMask", maskBuffer.data(), numMaskFloats, deviceMask, useFP16);
  CudaUtils::mallocOnDevice("deviceOutput", numOutputFloats, deviceOutput, useFP16);

  BatchNormLayer* batchNormLayer = new BatchNormLayer(cudaHandles,desc,&actDesc,nnXLen,nnYLen,useFP16,useNHWC);

  batchNormLayer->apply(
    cudaHandles,
    desiredBatchSize,
    deviceInput,
    deviceMask,
    deviceOutput
  );

  outputBuffer.resize(numOutputFloats);
  CudaUtils::expensiveCopyFromDevice("copyResultsToHost", outputBuffer.data(), numOutputFloats, deviceOutput, useFP16);

  delete batchNormLayer;

  (void)cudaFree(deviceInput);
  (void)cudaFree(deviceMask);
  (void)cudaFree(deviceOutput);
  delete cudaHandles;

  return true;
}


bool NeuralNet::testEvaluateResidualBlock(
  const ResidualBlockDesc* desc,
  int desiredBatchSize,
  int nnXLen,
  int nnYLen,
  bool useFP16,
  bool useNHWC,
  const vector<float>& inputBuffer,
  const vector<float>& maskBuffer,
  vector<float>& outputBuffer
) {
  //If this build was compiled without FP16 kernel support, the half kernels are empty stubs.
  testAssert(!useFP16 || customCudaFp16KernelsCompiled());
  (void)cudaDeviceSynchronize();
  CudaHandles* cudaHandles = CudaHandles::cudaHandlesTesting();

  size_t numInputFloats = (size_t)desiredBatchSize * nnXLen * nnYLen * desc->preBN.numChannels;
  size_t numMaskFloats = (size_t)desiredBatchSize * nnXLen * nnYLen;
  size_t numOutputFloats = (size_t)desiredBatchSize * nnXLen * nnYLen * desc->finalConv.outChannels;
  if(numInputFloats != inputBuffer.size())
    throw StringError("testEvaluateResidualBlock: unexpected input buffer size");
  if(numMaskFloats != maskBuffer.size())
    throw StringError("testEvaluateResidualBlock: unexpected mask buffer size");

  ScratchBuffers* scratch = new ScratchBuffers(desiredBatchSize, nnXLen, nnYLen, useFP16);

  void* deviceInput;
  void* deviceMask;
  void* deviceScratch;
  CudaUtils::mallocAndCopyToDevice("deviceInput", inputBuffer.data(), numInputFloats, deviceInput, useFP16);
  CudaUtils::mallocAndCopyToDevice("deviceMask", maskBuffer.data(), numMaskFloats, deviceMask, useFP16);
  CudaUtils::mallocOnDevice("deviceScratch", numInputFloats, deviceScratch, useFP16);

  int maxBatchSize = desiredBatchSize;

  CudnnManager* manager = new CudnnManager("manager",maxBatchSize,nnXLen,nnYLen);
  ResidualBlock* residualBlock = new ResidualBlock(cudaHandles,manager,desc,nnXLen,nnYLen,useFP16,useNHWC);

  size_t workspaceBytes =
    residualBlock->requiredWorkspaceBytes(cudaHandles,desiredBatchSize);
  void* deviceWorkspace;
  CUDA_ERR("deviceWorkspace",cudaMalloc(&deviceWorkspace, workspaceBytes));

  residualBlock->apply(
    cudaHandles,
    scratch,
    desiredBatchSize,
    deviceInput,
    deviceScratch,
    deviceMask,
    deviceWorkspace,
    workspaceBytes
  );

  outputBuffer.resize(numOutputFloats);
  CudaUtils::expensiveCopyFromDevice("copyResultsToHost", outputBuffer.data(), numOutputFloats, deviceInput, useFP16);

  (void)cudaFree(deviceWorkspace);

  delete residualBlock;
  delete manager;
  (void)cudaFree(deviceInput);
  (void)cudaFree(deviceMask);
  (void)cudaFree(deviceScratch);
  delete scratch;
  delete cudaHandles;

  return true;
}

bool NeuralNet::testEvaluateGlobalPoolingResidualBlock(
  const GlobalPoolingResidualBlockDesc* desc,
  int desiredBatchSize,
  int nnXLen,
  int nnYLen,
  bool useFP16,
  bool useNHWC,
  const vector<float>& inputBuffer,
  const vector<float>& maskBuffer,
  vector<float>& outputBuffer
) {
  //If this build was compiled without FP16 kernel support, the half kernels are empty stubs.
  testAssert(!useFP16 || customCudaFp16KernelsCompiled());
  (void)cudaDeviceSynchronize();
  CudaHandles* cudaHandles = CudaHandles::cudaHandlesTesting();

  size_t numInputFloats = (size_t)desiredBatchSize * nnXLen * nnYLen * desc->preBN.numChannels;
  size_t numMaskFloats = (size_t)desiredBatchSize * nnXLen * nnYLen;
  size_t numMaskSumFloats = (size_t)desiredBatchSize;
  size_t numOutputFloats = (size_t)desiredBatchSize * nnXLen * nnYLen * desc->finalConv.outChannels;

  if(numInputFloats != inputBuffer.size())
    throw StringError("testEvaluateGlobalPoolingResidualBlock: unexpected input buffer size");
  if(numMaskFloats != maskBuffer.size())
    throw StringError("testEvaluateGlobalPoolingResidualBlock: unexpected mask buffer size");

  ScratchBuffers* scratch = new ScratchBuffers(desiredBatchSize, nnXLen, nnYLen, useFP16);

  void* deviceInput;
  void* deviceMask;
  float* deviceMaskFloatOrig;
  float* deviceMaskFloat;
  float* deviceMaskSum;
  void* deviceScratch;

  CudaUtils::mallocAndCopyToDevice("deviceInput", inputBuffer.data(), numInputFloats, deviceInput, useFP16);
  CudaUtils::mallocAndCopyToDevice("deviceMask", maskBuffer.data(), numMaskFloats, deviceMask, useFP16);
  CUDA_ERR("deviceMaskFloat",cudaMalloc(reinterpret_cast<void**>(&deviceMaskFloat), numMaskFloats * sizeof(float)));
  CUDA_ERR("deviceMaskSum",cudaMalloc(reinterpret_cast<void**>(&deviceMaskSum), numMaskSumFloats * sizeof(float)));
  deviceMaskFloatOrig = deviceMaskFloat;
  CudaUtils::mallocOnDevice("deviceScratch", numInputFloats, deviceScratch, useFP16);

  fillMaskFloatBufAndMaskSumBuf(cudaHandles,deviceMask, deviceMaskFloat, deviceMaskSum, useFP16, desiredBatchSize, nnXLen, nnYLen);

  int maxBatchSize = desiredBatchSize;

  CudnnManager* manager = new CudnnManager("manager",maxBatchSize,nnXLen,nnYLen);
  GlobalPoolingResidualBlock* residualBlock = new GlobalPoolingResidualBlock(
    cudaHandles,manager,desc,nnXLen,nnYLen,useFP16,useNHWC
  );

  size_t workspaceBytes =
    residualBlock->requiredWorkspaceBytes(
      cudaHandles,desiredBatchSize
    );

  void* deviceWorkspace;
  CUDA_ERR("deviceWorkspace",cudaMalloc(&deviceWorkspace, workspaceBytes));

  residualBlock->apply(
    cudaHandles,
    scratch,
    desiredBatchSize,
    deviceInput,
    deviceScratch,
    deviceMask,
    deviceMaskSum,
    deviceWorkspace,
    workspaceBytes
  );

  outputBuffer.resize(numOutputFloats);
  CudaUtils::expensiveCopyFromDevice("copyResultsToHost", outputBuffer.data(), numOutputFloats, deviceInput, useFP16);

  (void)cudaFree(deviceWorkspace);

  delete residualBlock;
  delete manager;

  (void)cudaFree(deviceInput);
  (void)cudaFree(deviceMask);
  (void)cudaFree(deviceMaskFloatOrig);
  (void)cudaFree(deviceMaskSum);
  (void)cudaFree(deviceScratch);
  delete scratch;
  delete cudaHandles;

  return true;
}
