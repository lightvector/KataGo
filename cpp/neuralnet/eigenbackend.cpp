#ifdef USE_EIGEN_BACKEND

/** Eigen3 backend.
 *
 * Only supports float32 computation with NHWC memory layout (at runtime and as input).
 */

//TODO someday - not sure how to make thread pool work with TensorMap. It works with Tensor, but TensorMap doesn't seem to have a device(...) method.
//#define EIGEN_USE_THREADS

#include "../neuralnet/nninterface.h"

#include <Eigen/Dense>
#include <unsupported/Eigen/CXX11/Tensor>

#include "../neuralnet/desc.h"
#include "../neuralnet/modelversion.h"
#include "../neuralnet/nninputs.h"
#include "../neuralnet/nneval.h"
#include "../neuralnet/activations.h"
#include "../neuralnet/eigenkernels.h"

#include "../core/simpleallocator.h"
#include "../core/test.h"
#include "../neuralnet/debugprint.h"

//Define this to print out some of the intermediate values of the neural net
//#define DEBUG_INTERMEDIATE_VALUES

using namespace std;
using Eigen::Tensor;
using Eigen::TensorMap;

//Eigen doesn't seem to have a way to make a const tensor map out of a const float* ??
//So we have to cast away qualifiers to build it.
#pragma GCC diagnostic ignored "-Wcast-qual"

// Eigen tensors are stored in column-major order, so an NHWC memory layout is given by Tensor<4>(C,W,H,N).

#define SCALAR float
#define TENSOR2 Tensor<SCALAR, 2>
#define TENSOR3 Tensor<SCALAR, 3>
#define TENSOR4 Tensor<SCALAR, 4>
#define TENSORMAP2 TensorMap<Tensor<SCALAR, 2>>
#define TENSORMAP3 TensorMap<Tensor<SCALAR, 3>>
#define TENSORMAP4 TensorMap<Tensor<SCALAR, 4>>

#define CONSTTENSOR2 const Tensor<SCALAR, 2>
#define CONSTTENSOR3 const Tensor<SCALAR, 3>
#define CONSTTENSOR4 const Tensor<SCALAR, 4>
#define CONSTTENSORMAP2 const TensorMap<Tensor<SCALAR, 2>>
#define CONSTTENSORMAP3 const TensorMap<Tensor<SCALAR, 3>>
#define CONSTTENSORMAP4 const TensorMap<Tensor<SCALAR, 4>>


// Debugging -----------------------------------------------------------------------------------------------------------
// #define DEBUG true

template <typename T>
void printTensorShape(const string& name, const T* t) {
  auto d = t->dimensions();
  cout << name << " rank=" << d.size() << " - (";
  for (int i = 0; i < d.size(); i++) {
    cout << d[i] << ",";
  }
  cout << ")" << endl;
}

#if DEBUG
#define DSHAPE(n, x) printTensorShape(n,x)
#define DTENSOR(n, x) cout << n << *x << endl
#else
#define DSHAPE(n, x)
#define DTENSOR(n, x)
#endif

#ifdef DEBUG_INTERMEDIATE_VALUES
// Debug print helpers for the Eigen backend. Data is already on the host.
// 3D spatial: data is [N, S, C] (Eigen NHWC col-major), mask is [N, S].
static void eigenDebugPrint3D(const string& name, const float* data, int batchSize, int seqLen, int cSize, const float* mask) {
  DebugPrint::print3DSummary(name, data, batchSize, seqLen, cSize, "NSC", batchSize, seqLen, mask);
#ifdef DEBUG_INTERMEDIATE_VALUES_VERBOSE
  DebugPrint::print3DVerbose(name, data, batchSize, seqLen, cSize, "NSC");
#endif
}
// 2D non-spatial: data is [N, C].
static void eigenDebugPrint2D(const string& name, const float* data, int nSize, int cSize) {
  DebugPrint::print2DSummary(name, data, nSize, cSize);
#ifdef DEBUG_INTERMEDIATE_VALUES_VERBOSE
  DebugPrint::print2DVerbose(name, data, nSize, cSize);
#endif
}
#endif

// LoadedModel / ModelDesc ---------------------------------------------------------------------------------------------

struct LoadedModel {
  ModelDesc modelDesc;

  LoadedModel(const string& fileName, const string& expectedSha256) {
    ModelDesc::loadFromFileMaybeGZipped(fileName,modelDesc,expectedSha256);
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

static void computeMaskSum(CONSTTENSORMAP3* mask, float* maskSum) {
  for (int n = 0; n < mask->dimension(2); n++) {
    float s = 0.0f;
    for (int h = 0; h < mask->dimension(1); h++) {
      for (int w = 0; w < mask->dimension(0); w++) {
        s += (*mask)(w, h, n);
      }
    }
    maskSum[n] = s;
  }
}

// in NxHxWxC, bias NxC
static void addNCBiasInplace(TENSORMAP4* in, CONSTTENSORMAP2* bias) {
  assert(in->dimension(0) == bias->dimension(0) && in->dimension(3) == bias->dimension(1));
  for (int n = 0; n < in->dimension(3); n++) {
    for (int h = 0; h < in->dimension(2); h++) {
      for (int w = 0; w < in->dimension(1); w++) {
        for (int c = 0; c < in->dimension(0); c++) {
          (*in)(c,w,h,n) += (*bias)(c,n);
        }
      }
    }
  }
}

// in nhwc
// mask nhw
static void poolRowsGPool(CONSTTENSORMAP4* in, TENSORMAP2* out, CONSTTENSORMAP3* mask, const float* maskSum) {
  const int numChannels = in->dimension(0);
  const int area = in->dimension(1) * in->dimension(2);
  for (int n = 0; n < in->dimension(3); n++) {
    const float* inRow = in->data() + (size_t)n * area * numChannels;
    const float* maskRow = mask->data() + (size_t)n * area;
    float* outMean = out->data() + (size_t)n * numChannels * 3;
    float* outScaled = outMean + numChannels;
    float* outMax = outScaled + numChannels;
    std::fill(outMean, outMean + numChannels, 0.0f);
    std::fill(outMax, outMax + numChannels, -1.0f);
    for (int xy = 0; xy < area; xy++) {
      // Init to -1.0 above and + mask - 1.0 is because it will effectively make all padded space into -1.0
      // which is lower than the lowest value that any current activation function will produce.
      // so the max over all valid spaces will the same as the mask over all spaces including padding
      // We're relying on all padded space being equal to 0 because this gpool only ever follows a BN+Activate with a mask.
      const float maskShift = maskRow[xy] - 1.0f;
      const float* x = inRow + (size_t)xy * numChannels;
      EigenKernels::forEachPacket(numChannels, [&](auto p, int c) {
        typedef decltype(p) P;
        const P v = EigenKernels::ploadu<P>(x+c);
        EigenKernels::pstoreu(outMean+c, EigenKernels::padd(EigenKernels::ploadu<P>(outMean+c), v));
        EigenKernels::pstoreu(outMax+c, EigenKernels::pmax(
          EigenKernels::ploadu<P>(outMax+c), EigenKernels::padd(v, EigenKernels::pset1<P>(maskShift))
        ));
      });
    }
    const float div = maskSum[n];
    const float sqrtdiv = sqrt(div);
    for (int c = 0; c < numChannels; c++) {
      const float mean = outMean[c] / div;
      outMean[c] = mean;
      outScaled[c] = mean * (sqrtdiv - 14.0f) * 0.1f;
    }
  }
}

static void poolRowsValueHead(CONSTTENSORMAP4* in, TENSORMAP2* out, const float* maskSum) {
  const int numChannels = in->dimension(0);
  const int area = in->dimension(1) * in->dimension(2);
  for (int n = 0; n < in->dimension(3); n++) {
    const float* inRow = in->data() + (size_t)n * area * numChannels;
    float* outMean = out->data() + (size_t)n * numChannels * 3;
    float* outScaled = outMean + numChannels;
    float* outScaled2 = outScaled + numChannels;
    std::fill(outMean, outMean + numChannels, 0.0f);
    for (int xy = 0; xy < area; xy++) {
      const float* x = inRow + (size_t)xy * numChannels;
      for (int c = 0; c < numChannels; c++)
        outMean[c] += x[c];
    }
    const float div = maskSum[n];
    const float sqrtdiv = sqrt(div);
    for (int c = 0; c < numChannels; c++) {
      const float mean = outMean[c] / div;
      outMean[c] = mean;
      outScaled[c] = mean * (sqrtdiv - 14.0f) * 0.1f;
      outScaled2[c] = mean * ((sqrtdiv - 14.0f) * (sqrtdiv - 14.0f) * 0.01f - 0.1f);
    }
  }
}

// --------------------------------------------------------------------------------------------------------------

struct Model;

struct ComputeContext {
  const int nnXLen;
  const int nnYLen;

  std::mutex cachedModelsMutex;
  std::map<std::string,std::shared_ptr<const Model>> cachedModels;
  std::map<std::string,int> cachedModelsRefCount;

  ComputeContext() = delete;
  ComputeContext(const ComputeContext&) = delete;
  ComputeContext& operator=(const ComputeContext&) = delete;

  ComputeContext(int nnX, int nnY)
    : nnXLen(nnX),
      nnYLen(nnY),
      cachedModelsMutex(),
      cachedModels(),
      cachedModelsRefCount()
  {}
  ~ComputeContext()
  {
    // This should only be freed after all the handles are freed
    assert(cachedModels.size() == 0);
  }
};

// --------------------------------------------------------------------------------------------------------------

struct ComputeHandleInternal {
  //static constexpr int numEigenThreads = 2;
  //Eigen::ThreadPool threadPool;
  //Eigen::ThreadPoolDevice device;

  const int nnXLen;
  const int nnYLen;

  ComputeHandleInternal(const ComputeContext* ctx)
    :
    nnXLen(ctx->nnXLen),
    nnYLen(ctx->nnYLen)
  {}
};


//--------------------------------------------------------------

struct ScratchBuffers {

  const size_t batchXYBytes;
  const size_t batchBytes;

  SimpleAllocator<float*>* allocator;

  ScratchBuffers() = delete;
  ScratchBuffers(const ScratchBuffers&) = delete;
  ScratchBuffers& operator=(const ScratchBuffers&) = delete;

  ScratchBuffers(int maxBatchSize, int nnXLen, int nnYLen)
    : batchXYBytes((size_t)maxBatchSize * nnXLen * nnYLen * sizeof(float)),
      batchBytes((size_t)maxBatchSize * sizeof(float))
  {
    std::function<float*(size_t)> allocateFunc = [](size_t size) {
      return EigenKernels::AlignedBuffer::allocate(size/sizeof(float));
    };
    std::function<void(float*)> releaseFunc = [](float* buf) noexcept {
      EigenKernels::AlignedBuffer::release(buf);
    };

    allocator = new SimpleAllocator<float*>(allocateFunc, releaseFunc);
  }
  ~ScratchBuffers() {
    delete allocator;
  }

  size_t getBufSizeXY(int channels) const {
    return channels * batchXYBytes;
  }
  size_t getBufSize(int channels) const {
    return channels * batchBytes;
  }

};

// Layers --------------------------------------------------------------------------------------------------------------

// Convolution layer with zero-padding.
struct ConvLayer {
  const string name;
  const int convYSize;
  const int convXSize;
  const int inChannels;
  const int outChannels;
  const int nnXLen;
  const int nnYLen;

  // Used for 3x3 and 5x5 convs. One packed matrix per element of the winograd tile.
  EigenKernels::AlignedBuffer winogradKernel;
  // Used for 1x1 convs
  EigenKernels::PackedMatrix pointwiseKernel;
  // Used for all other convs
  TENSOR2 imagePatchKernel;
  int imagePatchSize;

  int numTilesX;
  int numTilesY;
  int inTileXYSize;
  int outTileXYSize;

  ConvLayer() = delete;
  ConvLayer(const ConvLayer&) = delete;
  ConvLayer& operator=(const ConvLayer&) = delete;

  ConvLayer(const ConvLayerDesc& desc, int nnX, int nnY)
    : name(desc.name),
      convYSize(desc.convYSize),
      convXSize(desc.convXSize),
      inChannels(desc.inChannels),
      outChannels(desc.outChannels),
      nnXLen(nnX),
      nnYLen(nnY)
  {
    //Currently eigen impl doesn't support dilated convs
    int dilationY = desc.dilationY;
    int dilationX = desc.dilationX;

    if(dilationX != 1 || dilationY != 1)
      throw StringError("Eigen backend: Encountered convolution dilation factors other than 1, not supported");

    testAssert(convXSize % 2 == 1);
    testAssert(convYSize % 2 == 1);

    if((convXSize == 3 && convYSize == 3) || (convXSize == 5 && convYSize == 5)) {
      imagePatchSize = 0; //not used in this branch

      const int inTileXSize = 6;
      const int inTileYSize = 6;
      const int outTileXSize = convXSize == 5 ? 2 : 4;
      const int outTileYSize = convYSize == 5 ? 2 : 4;

      numTilesX = (nnXLen + outTileXSize - 1) / outTileXSize;
      numTilesY = (nnYLen + outTileYSize - 1) / outTileYSize;
      inTileXYSize = inTileXSize * inTileYSize;
      outTileXYSize = outTileXSize * outTileYSize;

      static constexpr int maxTileXSize = 6;
      static constexpr int maxTileYSize = 6;

      //INTILE_YSIZE, INTILE_XSIZE, ic, oc
      vector<float> transWeights(inTileXYSize * inChannels * outChannels);
      auto transform3x3_6 = [](float& a0, float& a1, float& a2, float& a3, float& a4, float& a5) {
        float z0 = a0; float z1 = a1; float z2 = a2;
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

      for(int oc = 0; oc < outChannels; oc++) {
        for(int ic = 0; ic < inChannels; ic++) {
          float tmp[maxTileYSize][maxTileXSize];
          for(int subY = 0; subY < convYSize; subY++) {
            for(int subX = 0; subX < convXSize; subX++) {
              if(oc < outChannels && ic < inChannels)
                tmp[subY][subX] = desc.weights[((oc * inChannels + ic) * convYSize + subY) * convXSize + subX];
              else
                tmp[subY][subX] = 0.0f;
            }
          }

          if(convXSize == 3) {
            for(int subY = 0; subY < convYSize; subY++)
              transform3x3_6(tmp[subY][0], tmp[subY][1], tmp[subY][2], tmp[subY][3], tmp[subY][4], tmp[subY][5]);
          }
          else if(convXSize == 5) {
            for(int subY = 0; subY < convYSize; subY++)
              transform5x5_6(tmp[subY][0], tmp[subY][1], tmp[subY][2], tmp[subY][3], tmp[subY][4], tmp[subY][5]);
          }

          if(convYSize == 3) {
            for(int subX = 0; subX < inTileXSize; subX++)
              transform3x3_6(tmp[0][subX], tmp[1][subX], tmp[2][subX], tmp[3][subX], tmp[4][subX], tmp[5][subX]);
          }
          else if(convYSize == 5) {
            for(int subX = 0; subX < inTileXSize; subX++)
              transform5x5_6(tmp[0][subX], tmp[1][subX], tmp[2][subX], tmp[3][subX], tmp[4][subX], tmp[5][subX]);
          }

          for(int subY = 0; subY < inTileYSize; subY++) {
            for(int subX = 0; subX < inTileXSize; subX++) {
              transWeights[((subY*inTileXSize + subX)*inChannels + ic)*outChannels + oc] = tmp[subY][subX];
            }
          }
        }
      }

      const size_t packedSize = EigenKernels::gemmPackedSize(inChannels,outChannels);
      winogradKernel = EigenKernels::AlignedBuffer(packedSize * inTileXYSize);
      for(int subTileIdx = 0; subTileIdx < inTileXYSize; subTileIdx++) {
        const float* subTileWeights = transWeights.data() + (size_t)subTileIdx * inChannels * outChannels;
        EigenKernels::gemmPack(
          inChannels, outChannels, winogradKernel.data() + subTileIdx * packedSize,
          [&](int ic, int oc) { return subTileWeights[(size_t)ic * outChannels + oc]; }
        );
      }
    }

    else if(convXSize == 1 && convYSize == 1) {
      imagePatchSize = 0; //not used in this branch
      numTilesX = 0; //not used in this branch
      numTilesY = 0; //not used in this branch
      inTileXYSize = 0; //not used in this branch
      outTileXYSize = 0; //not used in this branch

      pointwiseKernel = EigenKernels::PackedMatrix(
        inChannels, outChannels,
        [&](int ic, int oc) { return desc.weights[(size_t)oc * inChannels + ic]; }
      );
    }

    else {
      numTilesX = 0; //not used in this branch
      numTilesY = 0; //not used in this branch
      inTileXYSize = 0; //not used in this branch
      outTileXYSize = 0; //not used in this branch

      TENSOR4 kernel = TensorMap<const Tensor<const SCALAR, 4>>(desc.weights.data(), convXSize, convYSize, inChannels, outChannels);
      imagePatchSize = convXSize * convYSize * inChannels;
      Eigen::array<Eigen::Index, 4> dimensionPermutatation = {3, 2, 0, 1};
      Eigen::array<Eigen::Index, 2> newShape = {outChannels, imagePatchSize};
      imagePatchKernel = kernel.shuffle(dimensionPermutatation).reshape(newShape);
    }
  }

  size_t requiredConvWorkspaceElts(size_t maxBatchSize) const {
    if((convXSize == 3 && convYSize == 3) || (convXSize == 5 && convYSize == 5)) {
      const size_t numTiles = maxBatchSize * numTilesY * numTilesX;
      // Input, output, and a row of zeros that stands in for positions off the edge of the board
      return (
        EigenKernels::roundUpTo(numTiles * inChannels * inTileXYSize, 16) +
        EigenKernels::roundUpTo(numTiles * outChannels * inTileXYSize, 16) +
        inChannels
      );
    }
    return 0;
  }

  template <int CONV_SIZE, bool ACCUMULATE>
  void applyWinograd(const float* input, float* output, int batchSize, float* convWorkspace) const {
    constexpr int inTileSize = EigenKernels::WINO_TILE;
    constexpr int inTileOffset = -(CONV_SIZE / 2);
    constexpr int outTileSize = inTileSize + 1 - CONV_SIZE;

    const int numTiles = batchSize * numTilesY * numTilesX;
    const size_t transformedInStride = (size_t)numTiles * inChannels;
    const size_t transformedOutStride = (size_t)numTiles * outChannels;
    float* transformedInput = convWorkspace;
    float* transformedOutput = transformedInput + EigenKernels::roundUpTo(transformedInStride * inTileXYSize, 16);
    float* zeros = transformedOutput + EigenKernels::roundUpTo(transformedOutStride * inTileXYSize, 16);
    std::fill(zeros, zeros + inChannels, 0.0f);

    for(int tileIdx = 0; tileIdx < numTiles; tileIdx++) {
      const int n = tileIdx / (numTilesY * numTilesX);
      const int yTile = tileIdx / numTilesX % numTilesY;
      const int xTile = tileIdx % numTilesX;
      const float* src[inTileSize * inTileSize];
      for(int dy = 0; dy < inTileSize; dy++) {
        for(int dx = 0; dx < inTileSize; dx++) {
          const int x = xTile*outTileSize+dx+inTileOffset;
          const int y = yTile*outTileSize+dy+inTileOffset;
          const bool inBounds = x >= 0 && y >= 0 && x < nnXLen && y < nnYLen;
          src[dy*inTileSize+dx] = inBounds ? input + (((size_t)n * nnYLen + y) * nnXLen + x) * inChannels : zeros;
        }
      }
      float* dst = transformedInput + (size_t)tileIdx * inChannels;
      EigenKernels::forEachPacket(inChannels, [&](auto p, int c) {
        EigenKernels::winogradInputTile<decltype(p)>(src, dst, transformedInStride, c);
      });
    }

    const size_t packedSize = EigenKernels::gemmPackedSize(inChannels,outChannels);
    for(int subTileIdx = 0; subTileIdx < inTileXYSize; subTileIdx++) {
      EigenKernels::gemm(
        numTiles, inChannels, outChannels,
        transformedInput + subTileIdx * transformedInStride, inChannels,
        winogradKernel.data() + subTileIdx * packedSize,
        transformedOutput + subTileIdx * transformedOutStride, outChannels,
        false
      );
    }

    for(int tileIdx = 0; tileIdx < numTiles; tileIdx++) {
      const int n = tileIdx / (numTilesY * numTilesX);
      const int yTile = tileIdx / numTilesX % numTilesY;
      const int xTile = tileIdx % numTilesX;
      float* dst[outTileSize * outTileSize];
      for(int dy = 0; dy < outTileSize; dy++) {
        for(int dx = 0; dx < outTileSize; dx++) {
          const int x = xTile*outTileSize+dx;
          const int y = yTile*outTileSize+dy;
          const bool inBounds = x < nnXLen && y < nnYLen;
          dst[dy*outTileSize+dx] = inBounds ? output + (((size_t)n * nnYLen + y) * nnXLen + x) * outChannels : NULL;
        }
      }
      const float* src = transformedOutput + (size_t)tileIdx * outChannels;
      EigenKernels::forEachPacket(outChannels, [&](auto p, int c) {
        EigenKernels::winogradOutputTile<decltype(p),CONV_SIZE,ACCUMULATE>(src, transformedOutStride, dst, c);
      });
    }
  }

  void apply(ComputeHandleInternal* handle, CONSTTENSORMAP4* input, TENSORMAP4* output, float* convWorkspace, bool accumulate) const {
    (void)handle;
    assert(output->dimension(0) == outChannels);
    assert(input->dimension(0) == inChannels);
    assert(input->dimension(1) == nnXLen);
    assert(input->dimension(2) == nnYLen);
    const int batchSize = input->dimension(3);

    if(convXSize == 3 && convYSize == 3) {
      if(accumulate)
        applyWinograd<3,true>(input->data(), output->data(), batchSize, convWorkspace);
      else
        applyWinograd<3,false>(input->data(), output->data(), batchSize, convWorkspace);
    }
    else if(convXSize == 5 && convYSize == 5) {
      if(accumulate)
        applyWinograd<5,true>(input->data(), output->data(), batchSize, convWorkspace);
      else
        applyWinograd<5,false>(input->data(), output->data(), batchSize, convWorkspace);
    }
    else if(convXSize == 1 && convYSize == 1) {
      pointwiseKernel.apply(batchSize * nnYLen * nnXLen, input->data(), output->data(), accumulate);
    }
    else {
      Eigen::array<Eigen::Index, 2> imagePatchColVectorShape = {imagePatchSize, nnXLen*nnYLen*batchSize};
      Eigen::array<Eigen::IndexPair<int>, 1> contractionDims = {Eigen::IndexPair<int>(1, 0)};
      Eigen::array<Eigen::Index, 4> outputShape = {outChannels,nnXLen,nnYLen,batchSize};
      auto imagePatches = input->extract_image_patches(convXSize,convYSize).reshape(imagePatchColVectorShape);
      auto convolution = imagePatchKernel.contract(imagePatches, contractionDims).reshape(outputShape);
      if(accumulate)
        *output += convolution;
      else
        *output = convolution;
    }
  }
};

//--------------------------------------------------------------

struct BatchNormLayer {
  const string name;
  const int activation;

  vector<float> mergedScale;
  vector<float> mergedBias;

  BatchNormLayer() = delete;
  BatchNormLayer(const BatchNormLayer&) = delete;
  BatchNormLayer& operator=(const BatchNormLayer&) = delete;

  BatchNormLayer(
    const BatchNormLayerDesc& desc,
    const ActivationLayerDesc& actDesc
  ) :
    name(desc.name),
    activation(actDesc.activation)
  {
    int numChannels = desc.numChannels;

    testAssert(desc.mergedScale.size() == numChannels);
    testAssert(desc.mergedBias.size() == numChannels);

    mergedScale.resize(numChannels);
    mergedBias.resize(numChannels);
    for(int c = 0; c < numChannels; c++) {
      mergedScale[c] = desc.mergedScale[c];
      mergedBias[c] = desc.mergedBias[c];
    }
  }

  // Mask should be in 'NHW' format (no "C" channel).
  void apply(
    CONSTTENSORMAP4* input,
    TENSORMAP4* output,
    CONSTTENSORMAP3* mask
  ) const {
    if(activation == ACTIVATION_IDENTITY)
      applyRows<EigenKernels::ActIdentity>(input, output, mask);
    else if(activation == ACTIVATION_RELU)
      applyRows<EigenKernels::ActRelu>(input, output, mask);
    else if(activation == ACTIVATION_MISH)
      applyRows<EigenKernels::ActMish>(input, output, mask);
    else if(activation == ACTIVATION_SILU)
      applyRows<EigenKernels::ActSilu>(input, output, mask);
    else if(activation == ACTIVATION_MISH_SCALE8)
      testAssert(false); // Eigen does not use scaled mish activations due to no fp16
    else
      testAssert(false);
  }

  template <typename ACT>
  void applyRows(
    CONSTTENSORMAP4* input,
    TENSORMAP4* output,
    CONSTTENSORMAP3* mask
  ) const {
    const int numChannels = input->dimension(0);
    const size_t numRows = mask->size();
    const float* in = input->data();
    const float* maskData = mask->data();
    float* out = output->data();
    for(size_t i = 0; i < numRows; i++) {
      if(maskData[i] == 1.0f)
        EigenKernels::scaleBiasActivateRow<ACT>(numChannels, in + i*numChannels, mergedScale.data(), mergedBias.data(), out + i*numChannels);
      else
        std::fill(out + i*numChannels, out + (i+1)*numChannels, 0.0f);
    }
  }
};

//--------------------------------------------------------------

struct ActivationLayer {
  const string name;
  const int activation;

  ActivationLayer() = delete;
  ActivationLayer(const ActivationLayer&) = delete;
  ActivationLayer& operator=(const ActivationLayer&) = delete;

  ActivationLayer(const ActivationLayerDesc& desc)
    : name(desc.name),
      activation(desc.activation)
  {}

  template <int N>
  void apply(const Tensor<SCALAR, N>* input, Tensor<SCALAR, N>* output) const {
    if(activation == ACTIVATION_IDENTITY)
      *output = *input;
    else if(activation == ACTIVATION_RELU)
      *output = input->cwiseMax(0.0f);
    else if(activation == ACTIVATION_MISH)
      *output = (*input) * ((input->cwiseMin(20.0f)).exp().log1p() + (input->cwiseMax(20.0f) - 20.0f)).tanh();
    else if(activation == ACTIVATION_SILU)
      *output = (*input) / ((-*input).exp() + 1.0f);
    else if(activation == ACTIVATION_MISH_SCALE8)
      testAssert(false); // Eigen does not use scaled mish activations due to no fp16
    else
      testAssert(false);
  }
  template <int N>
  void apply(const TensorMap<Tensor<SCALAR, N>>* input, TensorMap<Tensor<SCALAR, N>>* output) const {
    if(activation == ACTIVATION_IDENTITY)
      *output = *input;
    else if(activation == ACTIVATION_RELU)
      *output = input->cwiseMax(0.0f);
    else if(activation == ACTIVATION_MISH)
      *output = (*input) * ((input->cwiseMin(20.0f)).exp().log1p() + (input->cwiseMax(20.0f) - 20.0f)).tanh();
    else if(activation == ACTIVATION_SILU)
      *output = (*input) / ((-*input).exp() + 1.0f);
    else if(activation == ACTIVATION_MISH_SCALE8)
      testAssert(false); // Eigen does not use scaled mish activations due to no fp16
    else
      testAssert(false);
  }
};

//--------------------------------------------------------------

struct MatMulLayer {
  const string name;
  const int inChannels;
  const int outChannels;

  EigenKernels::PackedMatrix weights;

  MatMulLayer() = delete;
  MatMulLayer(const MatMulLayer&) = delete;
  MatMulLayer& operator=(const MatMulLayer&) = delete;

  MatMulLayer(const MatMulLayerDesc& desc)
    : MatMulLayer(desc, [](int oc) { return oc; })
  {}

  // Reorders the output channels, so that output channel oc is what would have been output channel origChannel(oc).
  template <typename F>
  MatMulLayer(const MatMulLayerDesc& desc, F&& origChannel)
    : name(desc.name),
      inChannels(desc.inChannels),
      outChannels(desc.outChannels)
  {
    if(inChannels > 0 && outChannels > 0) {
      weights = EigenKernels::PackedMatrix(
        inChannels, outChannels,
        [&](int ic, int oc) { return desc.weights[(size_t)ic * outChannels + origChannel(oc)]; }
      );
    }
  }

  void apply(CONSTTENSORMAP2* in, TENSORMAP2* out) const {
    assert(in->dimension(0) == inChannels && out->dimension(0) == outChannels);
    weights.apply(in->dimension(1), in->data(), out->data(), false);
  }
};

struct MatBiasLayer {
  const string name;
  const std::vector<float> weights;

  MatBiasLayer() = delete;
  MatBiasLayer(const MatBiasLayer&) = delete;
  MatBiasLayer& operator=(const MatBiasLayer&) = delete;

  MatBiasLayer(const MatBiasLayerDesc& desc)
    : name(desc.name),
      weights(desc.weights)
  {}

  void apply(TENSORMAP2* mat) const {
    for(int n = 0; n < mat->dimension(1); n++) {
      for(int c = 0; c < mat->dimension(0); c++) {
        (*mat)(c, n) += weights[c];
      }
    }
  }
};

// --------------------------------------------------------------------------------------------------------------

// Lightweight RMSNorm used inside transformer blocks (weight only, no bias)
struct TransformerRMSNormLayer {
  const string name;
  const int numChannels;
  const float epsilon;
  vector<float> weight;

  TransformerRMSNormLayer() = delete;
  TransformerRMSNormLayer(const TransformerRMSNormLayer&) = delete;
  TransformerRMSNormLayer& operator=(const TransformerRMSNormLayer&) = delete;

  TransformerRMSNormLayer(const TransformerRMSNormDesc& desc)
    : name(desc.name),
      numChannels(desc.numChannels),
      epsilon(desc.epsilon),
      weight(desc.weight)
  {}

  // Apply RMSNorm: for each spatial position, normalize across channels, scale by weight, mask output.
  // Input/output are NHWC layout as (C,W,H,N).
  void apply(
    CONSTTENSORMAP4* input,
    TENSORMAP4* output,
    CONSTTENSORMAP3* mask
  ) const {
    const size_t numRows = mask->size();
    for(size_t i = 0; i < numRows; i++) {
      const float* inRow = input->data() + i * numChannels;
      float* outRow = output->data() + i * numChannels;
      if(mask->data()[i] == 0.0f) {
        std::fill(outRow, outRow + numChannels, 0.0f);
        continue;
      }
      const float sumSq = EigenKernels::sumOfSquares(numChannels, inRow);
      const float rms = 1.0f / sqrtf(sumSq / (float)numChannels + epsilon);
      EigenKernels::multScaleRow(numChannels, inRow, rms, weight.data(), outRow);
    }
  }
};

// --------------------------------------------------------------------------------------------------------------

// Full-featured RMSNorm for trunk tip, with gamma/beta, spatial mode, and optional activation.
struct RMSNormLayer {
  const string name;
  const int numChannels;
  const float epsilon;
  const bool spatial;
  const int activation;
  vector<float> gamma;
  vector<float> beta;

  RMSNormLayer() = delete;
  RMSNormLayer(const RMSNormLayer&) = delete;
  RMSNormLayer& operator=(const RMSNormLayer&) = delete;

  RMSNormLayer(const RMSNormLayerDesc& desc, int activation_)
    : name(desc.name),
      numChannels(desc.numChannels),
      epsilon(desc.epsilon),
      spatial(desc.spatial),
      activation(activation_),
      gamma(desc.gamma),
      beta(desc.beta)
  {
    // All activation kinds desc.cpp can produce for a trunk tip are implemented in apply();
    // reject anything else so a future kind fails loudly instead of silently acting as identity.
    if(activation != ACTIVATION_IDENTITY && activation != ACTIVATION_RELU &&
       activation != ACTIVATION_MISH && activation != ACTIVATION_SILU)
      throw StringError(name + ": RMSNorm layer unsupported activation: " + Global::intToString(activation));
  }

  void apply(
    CONSTTENSORMAP4* input,
    TENSORMAP4* output,
    CONSTTENSORMAP3* mask,
    const float* maskSum
  ) const {
    (void)maskSum;
    if(activation == ACTIVATION_RELU)
      applyRows<EigenKernels::ActRelu>(input, output, mask);
    else if(activation == ACTIVATION_MISH)
      applyRows<EigenKernels::ActMish>(input, output, mask);
    else if(activation == ACTIVATION_SILU)
      applyRows<EigenKernels::ActSilu>(input, output, mask);
    else
      applyRows<EigenKernels::ActIdentity>(input, output, mask);
  }

  template <typename ACT>
  void applyRows(
    CONSTTENSORMAP4* input,
    TENSORMAP4* output,
    CONSTTENSORMAP3* mask
  ) const {
    const int batchSize = input->dimension(3);
    const int area = input->dimension(1) * input->dimension(2);

    for(int n = 0; n < batchSize; n++) {
      const float* in = input->data() + (size_t)n * area * numChannels;
      float* out = output->data() + (size_t)n * area * numChannels;
      const float* maskRow = mask->data() + (size_t)n * area;

      // Spatial: RMSNorm over all channels AND spatial positions for each batch element
      float spatialRms = 0.0f;
      if(spatial) {
        float sumSq = 0.0f;
        int count = 0;
        for(int xy = 0; xy < area; xy++) {
          if(maskRow[xy] != 0.0f) {
            sumSq += EigenKernels::sumOfSquares(numChannels, in + (size_t)xy * numChannels);
            count++;
          }
        }
        const float totalElts = (float)count * (float)numChannels;
        spatialRms = 1.0f / sqrtf(sumSq / totalElts + epsilon);
      }

      for(int xy = 0; xy < area; xy++) {
        const float* inRow = in + (size_t)xy * numChannels;
        float* outRow = out + (size_t)xy * numChannels;
        if(maskRow[xy] == 0.0f) {
          std::fill(outRow, outRow + numChannels, 0.0f);
          continue;
        }
        // Non-spatial: per-position RMSNorm across channels
        // (same as TransformerRMSNormLayer but with gamma+beta+activation)
        const float rms =
          spatial ? spatialRms :
          1.0f / sqrtf(EigenKernels::sumOfSquares(numChannels, inRow) / (float)numChannels + epsilon);
        EigenKernels::multScaleBiasActivateRow<ACT>(numChannels, inRow, rms, gamma.data(), beta.data(), outRow);
      }
    }
  }
};

// --------------------------------------------------------------------------------------------------------------

struct NormActConv {
  const BatchNormLayer norm;
  const ConvLayer conv;
  const int inChannels;
  const int outChannels;

  NormActConv() = delete;
  NormActConv(const NormActConv&) = delete;
  NormActConv& operator=(const NormActConv&) = delete;

  ~NormActConv(){}

  NormActConv(
    const BatchNormLayerDesc& normDesc,
    const ActivationLayerDesc& actDesc,
    const ConvLayerDesc& convDesc,
    int nnX,
    int nnY
  )
    : norm(normDesc,actDesc),
      conv(convDesc,nnX,nnY),
      inChannels(convDesc.inChannels),
      outChannels(convDesc.outChannels)
  {}

  size_t requiredConvWorkspaceElts(size_t maxBatchSize) const {
    return conv.requiredConvWorkspaceElts(maxBatchSize);
  }

  void apply(
    ComputeHandleInternal* handle,
    TENSORMAP4* input,
    TENSORMAP4* inputScratch,
    TENSORMAP4* output,
    CONSTTENSORMAP3* mask,
    float* convWorkspace,
    bool accumulate
  ) const {
    norm.apply(input, inputScratch, mask);
    conv.apply(handle, inputScratch, output, convWorkspace, accumulate);
  }
};



// --------------------------------------------------------------------------------------------------------------

struct ResidualBlockIntf {
  virtual ~ResidualBlockIntf(){}

  virtual void apply(
    ComputeHandleInternal* handle,
    ScratchBuffers* scratch,
    TENSORMAP4* trunk,
    TENSORMAP4* trunkScratch,
    CONSTTENSORMAP3* mask,
    const float* maskSum,
    float* convWorkspace
  ) const = 0;

  virtual size_t requiredConvWorkspaceElts(size_t maxBatchSize) const = 0;
};

// --------------------------------------------------------------------------------------------------------------

struct ResidualBlock final : public ResidualBlockIntf {
  const string name;
  const NormActConv normActConv1;
  const NormActConv normActConv2;

  ResidualBlock() = delete;
  ResidualBlock(const ResidualBlock&) = delete;
  ResidualBlock& operator=(const ResidualBlock&) = delete;

  ~ResidualBlock(){}

  ResidualBlock(const ResidualBlockDesc& desc, int nnX, int nnY)
    : name(desc.name),
      normActConv1(desc.preBN,desc.preActivation,desc.regularConv,nnX,nnY),
      normActConv2(desc.midBN,desc.midActivation,desc.finalConv,nnX,nnY)
  {}

  size_t requiredConvWorkspaceElts(size_t maxBatchSize) const override {
    return std::max(
      normActConv1.requiredConvWorkspaceElts(maxBatchSize),
      normActConv2.requiredConvWorkspaceElts(maxBatchSize)
    );
  }

  void apply(
    ComputeHandleInternal* handle,
    ScratchBuffers* scratch,
    TENSORMAP4* trunk,
    TENSORMAP4* trunkScratch,
    CONSTTENSORMAP3* mask,
    const float* maskSum,
    float* convWorkspace
  ) const override {
    (void)maskSum;
    int batchSize = trunk->dimension(3);
    SizedBuf<float*> midInBuf(scratch->allocator, scratch->getBufSizeXY(normActConv1.outChannels));
    SizedBuf<float*> midScratchBuf(scratch->allocator, scratch->getBufSizeXY(normActConv1.outChannels));
    TENSORMAP4 midIn(midInBuf.buf, normActConv1.outChannels, handle->nnXLen, handle->nnYLen, batchSize);
    TENSORMAP4 midScratch(midScratchBuf.buf, normActConv1.outChannels, handle->nnXLen, handle->nnYLen, batchSize);

    normActConv1.apply(handle, trunk, trunkScratch, &midIn, mask, convWorkspace, false);
    normActConv2.apply(handle, &midIn, &midScratch, trunk, mask, convWorkspace, true);
  }
};

// --------------------------------------------------------------------------------------------------------------

struct GlobalPoolingResidualBlock final : public ResidualBlockIntf {
  const string name;
  const BatchNormLayer preBN;
  const ConvLayer regularConv;
  const ConvLayer gpoolConv;
  const BatchNormLayer gpoolBN;
  const MatMulLayer gpoolToBiasMul;
  const NormActConv normActConv2;

  GlobalPoolingResidualBlock() = delete;
  GlobalPoolingResidualBlock(const GlobalPoolingResidualBlock&) = delete;
  GlobalPoolingResidualBlock& operator=(const GlobalPoolingResidualBlock&) = delete;

  ~GlobalPoolingResidualBlock(){}

  GlobalPoolingResidualBlock(const GlobalPoolingResidualBlockDesc& desc, int nnX, int nnY)
    : name(desc.name),
      preBN(desc.preBN,desc.preActivation),
      regularConv(desc.regularConv,nnX,nnY),
      gpoolConv(desc.gpoolConv,nnX,nnY),
      gpoolBN(desc.gpoolBN,desc.gpoolActivation),
      gpoolToBiasMul(desc.gpoolToBiasMul),
      normActConv2(desc.midBN,desc.midActivation,desc.finalConv,nnX,nnY)
  {}

  size_t requiredConvWorkspaceElts(size_t maxBatchSize) const override {
    size_t maxElts = 0;
    maxElts = std::max(maxElts,regularConv.requiredConvWorkspaceElts(maxBatchSize));
    maxElts = std::max(maxElts,gpoolConv.requiredConvWorkspaceElts(maxBatchSize));
    maxElts = std::max(maxElts,normActConv2.requiredConvWorkspaceElts(maxBatchSize));
    return maxElts;
  }

  void apply(
    ComputeHandleInternal* handle,
    ScratchBuffers* scratch,
    TENSORMAP4* trunk,
    TENSORMAP4* trunkScratch,
    CONSTTENSORMAP3* mask,
    const float* maskSum,
    float* convWorkspace
  ) const override {
    int batchSize = trunk->dimension(3);
    SizedBuf<float*> regularOutBuf(scratch->allocator, scratch->getBufSizeXY(regularConv.outChannels));
    SizedBuf<float*> regularScratchBuf(scratch->allocator, scratch->getBufSizeXY(regularConv.outChannels));
    SizedBuf<float*> gpoolOutBuf(scratch->allocator, scratch->getBufSizeXY(gpoolConv.outChannels));
    SizedBuf<float*> gpoolOut2Buf(scratch->allocator, scratch->getBufSizeXY(gpoolConv.outChannels));
    SizedBuf<float*> gpoolConcatBuf(scratch->allocator, scratch->getBufSize(gpoolConv.outChannels*3));
    SizedBuf<float*> gpoolBiasBuf(scratch->allocator, scratch->getBufSize(regularConv.outChannels));

    TENSORMAP4 regularOut(regularOutBuf.buf, regularConv.outChannels, handle->nnXLen, handle->nnYLen, batchSize);
    TENSORMAP4 regularScratch(regularScratchBuf.buf, regularConv.outChannels, handle->nnXLen, handle->nnYLen, batchSize);
    TENSORMAP4 gpoolOut(gpoolOutBuf.buf, gpoolConv.outChannels, handle->nnXLen, handle->nnYLen, batchSize);
    TENSORMAP4 gpoolOut2(gpoolOut2Buf.buf, gpoolConv.outChannels, handle->nnXLen, handle->nnYLen, batchSize);
    TENSORMAP2 gpoolConcat(gpoolConcatBuf.buf, gpoolConv.outChannels*3, batchSize);
    TENSORMAP2 gpoolBias(gpoolBiasBuf.buf, regularConv.outChannels, batchSize);

    DTENSOR("trunk", trunk);
    DTENSOR("mask", mask);
    preBN.apply(trunk, trunkScratch, mask);
    DTENSOR("trunkScratch", trunkScratch);
    regularConv.apply(handle, trunkScratch, &regularOut, convWorkspace, false);
    DTENSOR("regularOut", &regularOut);
    gpoolConv.apply(handle, trunkScratch, &gpoolOut, convWorkspace, false);
    DTENSOR("gpoolOut", &gpoolOut);
    gpoolBN.apply(&gpoolOut, &gpoolOut2, mask);
    DTENSOR("gpoolOut2", &gpoolOut2);
    poolRowsGPool(&gpoolOut2, &gpoolConcat, mask, maskSum);
    gpoolToBiasMul.apply(&gpoolConcat, &gpoolBias);
    addNCBiasInplace(&regularOut, &gpoolBias);
    normActConv2.apply(handle, &regularOut, &regularScratch, trunk, mask, convWorkspace, true);
    DSHAPE("trunk", trunk);
    DSHAPE("trunkScratch", trunkScratch);
    DSHAPE("regularOut", &regularOut);
    DSHAPE("gpoolOut", &gpoolOut);
    DSHAPE("gpoolOut2", &gpoolOut2);
    DSHAPE("gpoolConcat", &gpoolConcat);
    DSHAPE("gpoolBias", &gpoolBias);
    DSHAPE("mask", mask);
  }
};

// --------------------------------------------------------------------------------------------------------------

struct BlockStack {
  const int numBlocks;
  vector<pair<int, std::unique_ptr<ResidualBlockIntf>>> blocks;

  BlockStack() = delete;
  BlockStack(const BlockStack&) = delete;
  BlockStack& operator=(const BlockStack&) = delete;

  BlockStack(
    const std::vector<std::pair<int, unique_ptr_void>>& descBlocks,
    int nBlocks,
    int nnX,
    int nnY
  );

  ~BlockStack();

  size_t requiredConvWorkspaceElts(size_t maxBatchSize) const;

  void apply(
    ComputeHandleInternal* handle,
    ScratchBuffers* scratch,
    TENSORMAP4* trunk,
    TENSORMAP4* trunkScratch,
    CONSTTENSORMAP3* mask,
    const float* maskSum,
    float* convWorkspace
  ) const;
};

// --------------------------------------------------------------------------------------------------------------

struct NestedBottleneckResidualBlock final : public ResidualBlockIntf {
  const string name;
  const NormActConv normActConv1;
  const BlockStack blocks;
  const NormActConv normActConv2;

  NestedBottleneckResidualBlock() = delete;
  NestedBottleneckResidualBlock(const NestedBottleneckResidualBlock&) = delete;
  NestedBottleneckResidualBlock& operator=(const NestedBottleneckResidualBlock&) = delete;

  ~NestedBottleneckResidualBlock(){}

  NestedBottleneckResidualBlock(const NestedBottleneckResidualBlockDesc& desc, int nnX, int nnY)
    : name(desc.name),
      normActConv1(desc.preBN,desc.preActivation,desc.preConv,nnX,nnY),
      blocks(desc.blocks,desc.numBlocks,nnX,nnY),
      normActConv2(desc.postBN,desc.postActivation,desc.postConv,nnX,nnY)
  {}

  size_t requiredConvWorkspaceElts(size_t maxBatchSize) const override {
    return std::max(
      normActConv1.requiredConvWorkspaceElts(maxBatchSize),
      std::max(
        blocks.requiredConvWorkspaceElts(maxBatchSize),
        normActConv2.requiredConvWorkspaceElts(maxBatchSize)
      )
    );
  }

  void apply(
    ComputeHandleInternal* handle,
    ScratchBuffers* scratch,
    TENSORMAP4* trunk,
    TENSORMAP4* trunkScratch,
    CONSTTENSORMAP3* mask,
    const float* maskSum,
    float* convWorkspace
  ) const override {
    (void)maskSum;
    int batchSize = trunk->dimension(3);
    SizedBuf<float*> midInBuf(scratch->allocator, scratch->getBufSizeXY(normActConv1.outChannels));
    SizedBuf<float*> midScratchBuf(scratch->allocator, scratch->getBufSizeXY(normActConv1.outChannels));
    TENSORMAP4 midIn(midInBuf.buf, normActConv1.outChannels, handle->nnXLen, handle->nnYLen, batchSize);
    TENSORMAP4 midScratch(midScratchBuf.buf, normActConv1.outChannels, handle->nnXLen, handle->nnYLen, batchSize);

    normActConv1.apply(handle, trunk, trunkScratch, &midIn, mask, convWorkspace, false);
    blocks.apply(handle,scratch,&midIn,&midScratch,mask,maskSum,convWorkspace);
    normActConv2.apply(handle, &midIn, &midScratch, trunk, mask, convWorkspace, true);
  }
};

// --------------------------------------------------------------------------------------------------------------

struct TransformerAttentionBlock final : public ResidualBlockIntf {
  const string name;
  const int numHeads;
  const int numKVHeads;
  const int qHeadDim;
  const int vHeadDim;
  const bool useRope;
  const bool learnableRope;
  const int inChannels;

  const TransformerRMSNormLayer preLN;
  const MatMulLayer qProj;
  const MatMulLayer kProj;
  const MatMulLayer vProj;
  const MatMulLayer outProj;

  // Precomputed RoPE cos/sin tables, indexed [kvHead or 0 if not learnable][xy][pair]
  vector<float> ropeCosTable;
  vector<float> ropeSinTable;
  int ropeNumPairs;

  TransformerAttentionBlock() = delete;
  TransformerAttentionBlock(const TransformerAttentionBlock&) = delete;
  TransformerAttentionBlock& operator=(const TransformerAttentionBlock&) = delete;

  ~TransformerAttentionBlock(){}

  TransformerAttentionBlock(const TransformerAttentionDesc& desc, int nnX, int nnY)
    : name(desc.name),
      numHeads(desc.numHeads),
      numKVHeads(desc.numKVHeads),
      qHeadDim(desc.qHeadDim),
      vHeadDim(desc.vHeadDim),
      useRope(desc.useRope),
      learnableRope(desc.learnableRope),
      inChannels(desc.qProj.inChannels),
      preLN(desc.preLN),
      qProj(desc.qProj, [&desc](int oc) { return getRopeSplitChannel(desc,oc); }),
      kProj(desc.kProj, [&desc](int oc) { return getRopeSplitChannel(desc,oc); }),
      vProj(desc.vProj),
      outProj(desc.outProj),
      ropeNumPairs(0)
  {
    if(useRope) {
      ropeNumPairs = qHeadDim / 2;
      const int seqLen = nnX * nnY;
      vector<float> cosTable;
      vector<float> sinTable;
      desc.computeRopeCosSin(nnX, nnY, seqLen, cosTable, sinTable);
      // Reorder from [kvHead][pair][xy]
      const int numTableHeads = learnableRope ? numKVHeads : 1;
      const size_t tableSize = (size_t)numTableHeads * seqLen * ropeNumPairs;
      testAssert(cosTable.size() == tableSize && sinTable.size() == tableSize);
      ropeCosTable.resize(tableSize);
      ropeSinTable.resize(tableSize);
      for(int h = 0; h < numTableHeads; h++) {
        for(int xy = 0; xy < seqLen; xy++) {
          for(int p = 0; p < ropeNumPairs; p++) {
            ropeCosTable[((size_t)h*seqLen + xy)*ropeNumPairs + p] = cosTable[((size_t)h*ropeNumPairs + p)*seqLen + xy];
            ropeSinTable[((size_t)h*seqLen + xy)*ropeNumPairs + p] = sinTable[((size_t)h*ropeNumPairs + p)*seqLen + xy];
          }
        }
      }
    }
  }

  // RoPE rotates pairs of adjacent channels of each head of Q and K. It vectorizes far better if each head instead has
  // the first elements of all the pairs followed by the second elements of all the pairs. Since only dot products between
  // Q and K matter, we're free to reorder the channels within a head so long as we do the same to both, so the weights of
  // the projections get reordered up front, making this free at runtime.
  static int getRopeSplitChannel(const TransformerAttentionDesc& desc, int oc) {
    if(!desc.useRope)
      return oc;
    const int numPairs = desc.qHeadDim / 2;
    const int head = oc / desc.qHeadDim;
    const int c = oc % desc.qHeadDim;
    const int origC = c < numPairs ? 2*c : c < 2*numPairs ? 2*(c-numPairs)+1 : c;
    return head * desc.qHeadDim + origC;
  }

  // data is [batch*xy][head][qHeadDim]
  void applyRope(float* data, int numBufHeads, int batchSize, int seqLen) const {
    for(int n = 0; n < batchSize; n++) {
      for(int xy = 0; xy < seqLen; xy++) {
        float* row = data + ((size_t)n * seqLen + xy) * numBufHeads * qHeadDim;
        for(int h = 0; h < numBufHeads; h++) {
          // Learnable: per KV head. For Q heads, map to corresponding KV head.
          const int tableHead = learnableRope ? h * numKVHeads / numBufHeads : 0;
          const size_t tableIdx = ((size_t)tableHead * seqLen + xy) * ropeNumPairs;
          EigenKernels::rotatePairs(ropeNumPairs, row + h * qHeadDim, ropeCosTable.data() + tableIdx, ropeSinTable.data() + tableIdx);
        }
      }
    }
  }

  size_t requiredConvWorkspaceElts(size_t maxBatchSize) const override {
    (void)maxBatchSize;
    return 0;
  }

  void apply(
    ComputeHandleInternal* handle,
    ScratchBuffers* scratch,
    TENSORMAP4* trunk,
    TENSORMAP4* trunkScratch,
    CONSTTENSORMAP3* mask,
    const float* maskSum,
    float* convWorkspace
  ) const override {
    (void)maskSum;
    (void)convWorkspace;
    int batchSize = trunk->dimension(3);
    int nnXLen = handle->nnXLen;
    int nnYLen = handle->nnYLen;
    int seqLen = nnXLen * nnYLen;

    int qTotalDim = numHeads * qHeadDim;
    int kTotalDim = numKVHeads * qHeadDim;
    int vTotalDim = numKVHeads * vHeadDim;

    // Step 1: RMSNorm: trunk -> trunkScratch
    preLN.apply(trunk, trunkScratch, mask);

#ifdef DEBUG_INTERMEDIATE_VALUES
    eigenDebugPrint3D("EIGEN Attn RMSNorm out", trunkScratch->data(), batchSize, seqLen, inChannels, mask->data());
#endif

    // Step 2: Q/K/V projections
    // trunkScratch is (C, W, H, N) in NHWC Eigen layout.
    // We treat the spatial dims as sequence: reshape to (C, seqLen*N) for matmul.
    SizedBuf<float*> qBuf(scratch->allocator, scratch->getBufSizeXY(qTotalDim));
    SizedBuf<float*> kBuf(scratch->allocator, scratch->getBufSizeXY(kTotalDim));
    SizedBuf<float*> vBuf(scratch->allocator, scratch->getBufSizeXY(vTotalDim));

    {
      TENSORMAP2 trunkFlat(trunkScratch->data(), inChannels, seqLen * batchSize);
      TENSORMAP2 qFlat(qBuf.buf, qTotalDim, seqLen * batchSize);
      TENSORMAP2 kFlat(kBuf.buf, kTotalDim, seqLen * batchSize);
      TENSORMAP2 vFlat(vBuf.buf, vTotalDim, seqLen * batchSize);
      qProj.apply(&trunkFlat, &qFlat);
      kProj.apply(&trunkFlat, &kFlat);
      vProj.apply(&trunkFlat, &vFlat);
    }

#ifdef DEBUG_INTERMEDIATE_VALUES
    eigenDebugPrint2D("EIGEN Attn Q", qBuf.buf, batchSize * seqLen, qTotalDim);
#endif

    // Step 3: Apply RoPE to Q and K
    if(useRope) {
      applyRope(qBuf.buf, numHeads, batchSize, seqLen);
      applyRope(kBuf.buf, numKVHeads, batchSize, seqLen);
    }

    // Step 4: Scaled dot-product attention
    // All of Q,K,V and the output are [batch*xy][head][headDim]
    SizedBuf<float*> attnOutBuf(scratch->allocator, scratch->getBufSizeXY(numHeads * vHeadDim));
    {
      const float scale = 1.0f / sqrtf((float)qHeadDim);
      const int kvGroupSize = numHeads / numKVHeads;
      const int outTotalDim = numHeads * vHeadDim;

      // Pad the key dimension to a whole number of panels, with the padding masked out.
      const int paddedSeqLen = (int)EigenKernels::roundUpTo(seqLen, EigenKernels::GEMM_NR);
      // Number of queries to handle at once, so that the scores stay within L2 cache.
      constexpr int queryBlockSize = EigenKernels::GEMM_MR * 8;

      const size_t kPackedSize = EigenKernels::gemmPackedSize(qHeadDim, paddedSeqLen);
      const size_t vPackedSize = EigenKernels::gemmPackedSize(seqLen, vHeadDim);
      const size_t scoresSize = (size_t)queryBlockSize * paddedSeqLen;
      const size_t totalSize = kPackedSize + vPackedSize + scoresSize + 2 * paddedSeqLen;
      SizedBuf<float*> workBuf(scratch->allocator, totalSize * sizeof(float));
      float* kPacked = workBuf.buf;
      float* vPacked = kPacked + kPackedSize;
      float* scores = vPacked + vPackedSize;
      float* keyMask = scores + scoresSize;
      float* keyMaskBias = keyMask + paddedSeqLen;

      for(int n = 0; n < batchSize; n++) {
        const float* maskN = mask->data() + (size_t)n * seqLen;
        for(int ki = 0; ki < paddedSeqLen; ki++) {
          const bool on = ki < seqLen && maskN[ki] != 0.0f;
          keyMask[ki] = on ? 1.0f : 0.0f;
          keyMaskBias[ki] = on ? 0.0f : -1e30f;
        }

        for(int h = 0; h < numHeads; h++) {
          const int kvh = h / kvGroupSize;
          if(h % kvGroupSize == 0) {
            EigenKernels::gemmPackTransposed(
              qHeadDim, seqLen, kPacked, kBuf.buf + (size_t)n * seqLen * kTotalDim + kvh * qHeadDim, kTotalDim
            );
            EigenKernels::gemmPackRows(
              seqLen, vHeadDim, vPacked, vBuf.buf + (size_t)n * seqLen * vTotalDim + kvh * vHeadDim, vTotalDim
            );
          }
          const float* q = qBuf.buf + (size_t)n * seqLen * qTotalDim + h * qHeadDim;
          float* out = attnOutBuf.buf + (size_t)n * seqLen * outTotalDim + h * vHeadDim;

          for(int qStart = 0; qStart < seqLen; qStart += queryBlockSize) {
            const int numQ = std::min(queryBlockSize, seqLen - qStart);
            EigenKernels::gemm(
              numQ, qHeadDim, paddedSeqLen, q + (size_t)qStart * qTotalDim, qTotalDim, kPacked, scores, paddedSeqLen, false
            );
            for(int i = 0; i < numQ; i++) {
              float* row = scores + (size_t)i * paddedSeqLen;
              if(maskN[qStart+i] == 0.0f)
                std::fill(row, row + paddedSeqLen, 0.0f);
              else
                EigenKernels::maskedSoftmaxRow(paddedSeqLen, row, scale, keyMask, keyMaskBias);
            }
            EigenKernels::gemm(
              numQ, seqLen, vHeadDim, scores, paddedSeqLen, vPacked, out + (size_t)qStart * outTotalDim, outTotalDim, false
            );
          }
        }
      }
    }

    // Step 5: Output projection
    {
      int outC = outProj.outChannels;
      TENSORMAP2 attnFlat(attnOutBuf.buf, numHeads * vHeadDim, seqLen * batchSize);
      TENSORMAP2 outFlat(trunkScratch->data(), outC, seqLen * batchSize);
      outProj.apply(&attnFlat, &outFlat);
    }

#ifdef DEBUG_INTERMEDIATE_VALUES
    eigenDebugPrint3D("EIGEN Attn outProj", trunkScratch->data(), batchSize, seqLen, inChannels, mask->data());
#endif

    // Step 6: Residual addition + mask
    for(int n = 0; n < batchSize; n++) {
      for(int h = 0; h < nnYLen; h++) {
        for(int w = 0; w < nnXLen; w++) {
          float maskVal = (*mask)(w, h, n);
          for(int c = 0; c < inChannels; c++) {
            (*trunk)(c, w, h, n) += (*trunkScratch)(c, w, h, n) * maskVal;
          }
        }
      }
    }

#ifdef DEBUG_INTERMEDIATE_VALUES
    eigenDebugPrint3D("EIGEN Attn residual", trunk->data(), batchSize, seqLen, inChannels, mask->data());
#endif
  }
};

// --------------------------------------------------------------------------------------------------------------

struct TransformerFFNBlock final : public ResidualBlockIntf {
  const string name;
  const int numChannels;
  const int ffnChannels;
  const bool useSwiGLU;

  const TransformerRMSNormLayer preLN;
  const MatMulLayer linear1;
  std::unique_ptr<MatMulLayer> linearGate;
  const MatMulLayer linear2;

  TransformerFFNBlock() = delete;
  TransformerFFNBlock(const TransformerFFNBlock&) = delete;
  TransformerFFNBlock& operator=(const TransformerFFNBlock&) = delete;

  ~TransformerFFNBlock(){}

  TransformerFFNBlock(const TransformerFFNDesc& desc)
    : name(desc.name),
      numChannels(desc.numChannels),
      ffnChannels(desc.ffnChannels),
      useSwiGLU(desc.useSwiGLU),
      preLN(desc.preLN),
      linear1(desc.linear1),
      linear2(desc.linear2)
  {
    if(useSwiGLU) {
      linearGate = std::make_unique<MatMulLayer>(desc.linearGate);
    }
    if(!useSwiGLU) {
      throw StringError("Non-SwiGLU transformer FFN is not yet supported in Eigen backend");
    }
  }

  size_t requiredConvWorkspaceElts(size_t maxBatchSize) const override {
    (void)maxBatchSize;
    return 0;
  }

  void apply(
    ComputeHandleInternal* handle,
    ScratchBuffers* scratch,
    TENSORMAP4* trunk,
    TENSORMAP4* trunkScratch,
    CONSTTENSORMAP3* mask,
    const float* maskSum,
    float* convWorkspace
  ) const override {
    (void)maskSum;
    (void)convWorkspace;
    int batchSize = trunk->dimension(3);
    int nnXLen = handle->nnXLen;
    int nnYLen = handle->nnYLen;
    int seqLen = nnXLen * nnYLen;

    // Step 1: RMSNorm
    preLN.apply(trunk, trunkScratch, mask);

#ifdef DEBUG_INTERMEDIATE_VALUES
    eigenDebugPrint3D("EIGEN FFN RMSNorm out", trunkScratch->data(), batchSize, seqLen, numChannels, mask->data());
#endif

    // Step 2: linear1 projection
    SizedBuf<float*> ffnBuf(scratch->allocator, scratch->getBufSizeXY(ffnChannels));
    {
      TENSORMAP2 trunkFlat(trunkScratch->data(), numChannels, seqLen * batchSize);
      TENSORMAP2 ffnFlat(ffnBuf.buf, ffnChannels, seqLen * batchSize);
      linear1.apply(&trunkFlat, &ffnFlat);
    }

    // Step 3: SwiGLU
    {
      SizedBuf<float*> gateBuf(scratch->allocator, scratch->getBufSizeXY(ffnChannels));
      {
        TENSORMAP2 trunkFlat(trunkScratch->data(), numChannels, seqLen * batchSize);
        TENSORMAP2 gateFlat(gateBuf.buf, ffnChannels, seqLen * batchSize);
        linearGate->apply(&trunkFlat, &gateFlat);
      }

      // SwiGLU: output = SiLU(linear1_out) * gate
      EigenKernels::siluGate((size_t)ffnChannels * seqLen * batchSize, ffnBuf.buf, gateBuf.buf);
    }

#ifdef DEBUG_INTERMEDIATE_VALUES
    eigenDebugPrint2D("EIGEN FFN SwiGLU", ffnBuf.buf, batchSize * seqLen, ffnChannels);
#endif

    // Step 4: linear2 projection
    {
      TENSORMAP2 ffnFlat(ffnBuf.buf, ffnChannels, seqLen * batchSize);
      TENSORMAP2 outFlat(trunkScratch->data(), numChannels, seqLen * batchSize);
      linear2.apply(&ffnFlat, &outFlat);
    }

    // Step 5: Residual addition + mask
    for(int n = 0; n < batchSize; n++) {
      for(int h = 0; h < nnYLen; h++) {
        for(int w = 0; w < nnXLen; w++) {
          float maskVal = (*mask)(w, h, n);
          for(int c = 0; c < numChannels; c++) {
            (*trunk)(c, w, h, n) += (*trunkScratch)(c, w, h, n) * maskVal;
          }
        }
      }
    }

#ifdef DEBUG_INTERMEDIATE_VALUES
    eigenDebugPrint3D("EIGEN FFN residual", trunk->data(), batchSize, seqLen, numChannels, mask->data());
#endif
  }
};

// --------------------------------------------------------------------------------------------------------------

BlockStack::BlockStack(
  const std::vector<std::pair<int, unique_ptr_void>>& descBlocks,
  int nBlocks,
  int nnX,
  int nnY
) :
  numBlocks(nBlocks)
{
  for (int i = 0; i < numBlocks; ++i) {
    if (descBlocks[i].first == ORDINARY_BLOCK_KIND) {
      ResidualBlockDesc* blockDesc = (ResidualBlockDesc*)descBlocks[i].second.get();
      std::unique_ptr<ResidualBlockIntf> block = std::make_unique<ResidualBlock>(*blockDesc,nnX,nnY);
      blocks.emplace_back(ORDINARY_BLOCK_KIND, std::move(block));
    }
    else if (descBlocks[i].first == GLOBAL_POOLING_BLOCK_KIND) {
      GlobalPoolingResidualBlockDesc* blockDesc = (GlobalPoolingResidualBlockDesc*)descBlocks[i].second.get();
      std::unique_ptr<GlobalPoolingResidualBlock> block = std::make_unique<GlobalPoolingResidualBlock>(*blockDesc,nnX,nnY);
      blocks.emplace_back(GLOBAL_POOLING_BLOCK_KIND, std::move(block));
    }
    else if (descBlocks[i].first == NESTED_BOTTLENECK_BLOCK_KIND) {
      NestedBottleneckResidualBlockDesc* blockDesc = (NestedBottleneckResidualBlockDesc*)descBlocks[i].second.get();
      std::unique_ptr<NestedBottleneckResidualBlock> block = std::make_unique<NestedBottleneckResidualBlock>(*blockDesc,nnX,nnY);
      blocks.emplace_back(NESTED_BOTTLENECK_BLOCK_KIND, std::move(block));
    }
    else if(descBlocks[i].first == TRANSFORMER_ATTENTION_BLOCK_KIND) {
      TransformerAttentionDesc* blockDesc = (TransformerAttentionDesc*)descBlocks[i].second.get();
      std::unique_ptr<TransformerAttentionBlock> block = std::make_unique<TransformerAttentionBlock>(*blockDesc,nnX,nnY);
      blocks.emplace_back(TRANSFORMER_ATTENTION_BLOCK_KIND, std::move(block));
    }
    else if(descBlocks[i].first == TRANSFORMER_FFN_BLOCK_KIND) {
      TransformerFFNDesc* blockDesc = (TransformerFFNDesc*)descBlocks[i].second.get();
      std::unique_ptr<TransformerFFNBlock> block = std::make_unique<TransformerFFNBlock>(*blockDesc);
      blocks.emplace_back(TRANSFORMER_FFN_BLOCK_KIND, std::move(block));
    }
    else {
      ASSERT_UNREACHABLE;
    }
  }
}

BlockStack::~BlockStack() {
}

size_t BlockStack::requiredConvWorkspaceElts(size_t maxBatchSize) const {
  size_t maxElts = 0;
  for(int i = 0; i<blocks.size(); i++) {
    maxElts = std::max(maxElts,blocks[i].second->requiredConvWorkspaceElts(maxBatchSize));
  }
  return maxElts;
}

void BlockStack::apply(
  ComputeHandleInternal* handle,
  ScratchBuffers* scratch,
  TENSORMAP4* trunk,
  TENSORMAP4* trunkScratch,
  CONSTTENSORMAP3* mask,
  const float* maskSum,
  float* convWorkspace
) const {
  int blockIdx = 0;
  for(auto& block : blocks) {
#ifdef DEBUG_INTERMEDIATE_VALUES
    {
      int numChannels = trunk->dimension(0);
      int nnXLen = handle->nnXLen;
      int nnYLen = handle->nnYLen;
      int batchSize = trunk->dimension(3);
      int seqLen = nnXLen * nnYLen;
      // Eigen NHWC: trunk is (C, W, H, N) col-major = [N, H, W, C] row-major = [N, S, C]
      // mask is (W, H, N) col-major = [N, S]
      eigenDebugPrint3D("EIGEN Blockstack block " + Global::intToString(blockIdx),
        trunk->data(), batchSize, seqLen, numChannels, mask->data());
    }
#endif
    block.second->apply(
      handle,
      scratch,
      trunk,
      trunkScratch,
      mask,
      maskSum,
      convWorkspace
    );
    blockIdx++;
  }
}

// --------------------------------------------------------------------------------------------------------------

struct SGFMetadataEncoder {
  const string name;

  const MatMulLayer mul1;
  const MatBiasLayer bias1;
  const ActivationLayer act1;
  const MatMulLayer mul2;
  const MatBiasLayer bias2;
  const ActivationLayer act2;
  const MatMulLayer mul3;

  SGFMetadataEncoder() = delete;
  SGFMetadataEncoder(const SGFMetadataEncoder&) = delete;
  SGFMetadataEncoder& operator=(const SGFMetadataEncoder&) = delete;

  SGFMetadataEncoder(const SGFMetadataEncoderDesc& desc)
    : name(desc.name),
      mul1(desc.mul1),
      bias1(desc.bias1),
      act1(desc.act1),
      mul2(desc.mul2),
      bias2(desc.bias2),
      act2(desc.act2),
      mul3(desc.mul3)
  {}

  void apply(
    ScratchBuffers* scratch,
    CONSTTENSORMAP2* input,
    TENSORMAP2* output
  ) const {
    int batchSize = input->dimension(1);
    SizedBuf<float*> internalBuf1(scratch->allocator, scratch->getBufSize(std::max(mul1.outChannels,mul2.outChannels)));
    SizedBuf<float*> internalBuf2(scratch->allocator, scratch->getBufSize(std::max(mul1.outChannels,mul2.outChannels)));

    TENSORMAP2 internal1(internalBuf1.buf, mul1.outChannels, batchSize);
    TENSORMAP2 internal2(internalBuf2.buf, mul2.outChannels, batchSize);

    mul1.apply(input, &internal1);
    bias1.apply(&internal1);
    act1.apply(&internal1, &internal1);
    mul2.apply(&internal1, &internal2);
    bias2.apply(&internal2);
    act2.apply(&internal2, &internal2);
    mul3.apply(&internal2, output);
  }
};

// --------------------------------------------------------------------------------------------------------------

struct Trunk {
  const string name;
  const int modelVersion;
  const int trunkNormKind;

  const ConvLayer initialConv;
  const MatMulLayer initialMatMul;
  std::unique_ptr<SGFMetadataEncoder> sgfMetadataEncoder;
  const BlockStack blocks;
  std::unique_ptr<BatchNormLayer> trunkTipBN;
  std::unique_ptr<RMSNormLayer> trunkTipRMSNorm;

  Trunk() = delete;
  Trunk(const Trunk&) = delete;
  Trunk& operator=(const Trunk&) = delete;

  Trunk(const TrunkDesc& desc, int nnX, int nnY)
    : name(desc.name),
      modelVersion(desc.modelVersion),
      trunkNormKind(desc.trunkNormKind),
      initialConv(desc.initialConv,nnX,nnY),
      initialMatMul(desc.initialMatMul),
      blocks(desc.blocks,desc.numBlocks,nnX,nnY)
  {
    if(desc.trunkNormKind == TRUNK_NORM_KIND_STANDARD) {
      trunkTipBN = std::make_unique<BatchNormLayer>(desc.trunkTipBN, desc.trunkTipActivation);
    }
    else {
      trunkTipRMSNorm = std::make_unique<RMSNormLayer>(desc.trunkTipRMSNorm, desc.trunkTipActivation.activation);
    }
    if(desc.metaEncoderVersion > 0) {
      sgfMetadataEncoder = std::make_unique<SGFMetadataEncoder>(desc.sgfMetadataEncoder);
      testAssert(sgfMetadataEncoder->mul3.outChannels == initialMatMul.outChannels);
    }
  }

  ~Trunk() {
  }

  size_t requiredConvWorkspaceElts(size_t maxBatchSize) const {
    return std::max(
      initialConv.requiredConvWorkspaceElts(maxBatchSize),
      blocks.requiredConvWorkspaceElts(maxBatchSize)
    );
  }

  void apply(
    ComputeHandleInternal* handle,
    ScratchBuffers* scratch,
    CONSTTENSORMAP4* input,
    CONSTTENSORMAP2* inputGlobal,
    CONSTTENSORMAP2* inputMeta,
    TENSORMAP4* trunk,
    CONSTTENSORMAP3* mask,
    const float* maskSum,
    float* convWorkspace
  ) const {
    int batchSize = trunk->dimension(3);
    SizedBuf<float*> trunkScratchBuf(scratch->allocator, scratch->getBufSizeXY(initialConv.outChannels));
    SizedBuf<float*> inputMatMulOutBuf(scratch->allocator, scratch->getBufSize(initialMatMul.outChannels));
    TENSORMAP4 trunkScratch(trunkScratchBuf.buf, initialConv.outChannels, handle->nnXLen, handle->nnYLen, batchSize);
    TENSORMAP2 inputMatMulOut(inputMatMulOutBuf.buf, initialMatMul.outChannels, batchSize);

    initialConv.apply(handle, input, &trunkScratch, convWorkspace, false);
    initialMatMul.apply(inputGlobal, &inputMatMulOut);
    addNCBiasInplace(&trunkScratch, &inputMatMulOut);
    if(sgfMetadataEncoder != nullptr) {
      testAssert(inputMeta != NULL);
      sgfMetadataEncoder->apply(scratch,inputMeta,&inputMatMulOut);
      addNCBiasInplace(&trunkScratch, &inputMatMulOut);
    }
    else {
      testAssert(inputMeta == NULL);
    }

    // Flip trunkBuf and trunkScratchBuf so that the result gets accumulated in trunkScratchBuf
    blocks.apply(handle,scratch,&trunkScratch,trunk,mask,maskSum,convWorkspace);
    // And now with the final normalization port it from trunkScratchBuf to trunkBuf.
    if(trunkNormKind == TRUNK_NORM_KIND_STANDARD) {
      trunkTipBN->apply(&trunkScratch, trunk, mask);
    }
    else {
      trunkTipRMSNorm->apply(&trunkScratch, trunk, mask, maskSum);
    }
  }
};

struct PolicyHead {
  const string name;
  const int modelVersion;

  const ConvLayer p1Conv;
  const ConvLayer g1Conv;
  const BatchNormLayer g1BN;
  const MatMulLayer gpoolToBiasMul;
  const BatchNormLayer p1BN;
  const ConvLayer p2Conv;
  const MatMulLayer gpoolToPassMul;
  const MatBiasLayer gpoolToPassBias;
  const ActivationLayer passActivation;
  const MatMulLayer gpoolToPassMul2;

  PolicyHead() = delete;
  PolicyHead(const PolicyHead&) = delete;
  PolicyHead& operator=(const PolicyHead&) = delete;

  PolicyHead(const PolicyHeadDesc& desc, int nnX, int nnY)
    : name(desc.name),
      modelVersion(desc.modelVersion),
      p1Conv(desc.p1Conv,nnX,nnY),
      g1Conv(desc.g1Conv,nnX,nnY),
      g1BN(desc.g1BN,desc.g1Activation),
      gpoolToBiasMul(desc.gpoolToBiasMul),
      p1BN(desc.p1BN,desc.p1Activation),
      p2Conv(desc.p2Conv,nnX,nnY),
      gpoolToPassMul(desc.gpoolToPassMul),
      gpoolToPassBias(desc.gpoolToPassBias),
      passActivation(desc.passActivation),
      gpoolToPassMul2(desc.gpoolToPassMul2)
  {}

  size_t requiredConvWorkspaceElts(size_t maxBatchSize) const {
    size_t maxElts = 0;
    maxElts = std::max(maxElts,p1Conv.requiredConvWorkspaceElts(maxBatchSize));
    maxElts = std::max(maxElts,g1Conv.requiredConvWorkspaceElts(maxBatchSize));
    maxElts = std::max(maxElts,p2Conv.requiredConvWorkspaceElts(maxBatchSize));
    return maxElts;
  }

  void apply(
    ComputeHandleInternal* handle,
    ScratchBuffers* scratch,
    CONSTTENSORMAP4* trunk,
    TENSORMAP2* policyPass,
    TENSORMAP4* policy,
    CONSTTENSORMAP3* mask,
    const float* maskSum,
    float* convWorkspace
  ) const {
    int batchSize = trunk->dimension(3);
    SizedBuf<float*> p1OutBuf(scratch->allocator, scratch->getBufSizeXY(p1Conv.outChannels));
    SizedBuf<float*> p1Out2Buf(scratch->allocator, scratch->getBufSizeXY(p1Conv.outChannels));
    SizedBuf<float*> g1OutBuf(scratch->allocator, scratch->getBufSizeXY(g1Conv.outChannels));
    SizedBuf<float*> g1Out2Buf(scratch->allocator, scratch->getBufSizeXY(g1Conv.outChannels));
    SizedBuf<float*> g1ConcatBuf(scratch->allocator, scratch->getBufSize(g1Conv.outChannels*3));
    SizedBuf<float*> g1BiasBuf(scratch->allocator, scratch->getBufSize(p1Conv.outChannels));
    SizedBuf<float*> p1PassBuf(scratch->allocator, scratch->getBufSize(p1Conv.outChannels));
    TENSORMAP4 p1Out(p1OutBuf.buf, p1Conv.outChannels, handle->nnXLen, handle->nnYLen, batchSize);
    TENSORMAP4 p1Out2(p1Out2Buf.buf, p1Conv.outChannels, handle->nnXLen, handle->nnYLen, batchSize);
    TENSORMAP4 g1Out(g1OutBuf.buf, g1Conv.outChannels, handle->nnXLen, handle->nnYLen, batchSize);
    TENSORMAP4 g1Out2(g1Out2Buf.buf, g1Conv.outChannels, handle->nnXLen, handle->nnYLen, batchSize);
    TENSORMAP2 g1Concat(g1ConcatBuf.buf, g1Conv.outChannels*3, batchSize);
    TENSORMAP2 g1Bias(g1BiasBuf.buf, p1Conv.outChannels, batchSize);
    TENSORMAP2 p1Pass(p1PassBuf.buf, p1Conv.outChannels, batchSize);

    p1Conv.apply(handle, trunk, &p1Out, convWorkspace, false);
    g1Conv.apply(handle, trunk, &g1Out, convWorkspace, false);
    g1BN.apply(&g1Out, &g1Out2, mask);
    poolRowsGPool(&g1Out2, &g1Concat, mask, maskSum);
    gpoolToBiasMul.apply(&g1Concat, &g1Bias);
    addNCBiasInplace(&p1Out, &g1Bias);
    p1BN.apply(&p1Out, &p1Out2, mask);
    p2Conv.apply(handle, &p1Out2, policy, convWorkspace, false);

    if(modelVersion >= 15) {
      gpoolToPassMul.apply(&g1Concat, &p1Pass);
      gpoolToPassBias.apply(&p1Pass);
      passActivation.apply(&p1Pass, &p1Pass);
      gpoolToPassMul2.apply(&p1Pass, policyPass);
    }
    else {
      gpoolToPassMul.apply(&g1Concat, policyPass);
    }
  }
};

struct ValueHead {
  const string name;
  const int modelVersion;

  const ConvLayer v1Conv;
  const BatchNormLayer v1BN;
  const MatMulLayer v2Mul;
  const MatBiasLayer v2Bias;
  const ActivationLayer v2Activation;
  const MatMulLayer v3Mul;
  const MatBiasLayer v3Bias;
  const MatMulLayer sv3Mul;
  const MatBiasLayer sv3Bias;
  const ConvLayer vOwnershipConv;

  ValueHead() = delete;
  ValueHead(const ValueHead&) = delete;
  ValueHead& operator=(const ValueHead&) = delete;

  ValueHead(const ValueHeadDesc& desc, int nnX, int nnY)
    : name(desc.name),
      modelVersion(desc.modelVersion),
      v1Conv(desc.v1Conv,nnX,nnY),
      v1BN(desc.v1BN,desc.v1Activation),
      v2Mul(desc.v2Mul),
      v2Bias(desc.v2Bias),
      v2Activation(desc.v2Activation),
      v3Mul(desc.v3Mul),
      v3Bias(desc.v3Bias),
      sv3Mul(desc.sv3Mul),
      sv3Bias(desc.sv3Bias),
      vOwnershipConv(desc.vOwnershipConv,nnX,nnY) {}

  size_t requiredConvWorkspaceElts(size_t maxBatchSize) const {
    size_t maxElts = 0;
    maxElts = std::max(maxElts,v1Conv.requiredConvWorkspaceElts(maxBatchSize));
    maxElts = std::max(maxElts,vOwnershipConv.requiredConvWorkspaceElts(maxBatchSize));
    return maxElts;
  }

  void apply(
    ComputeHandleInternal* handle,
    ScratchBuffers* scratch,
    CONSTTENSORMAP4* trunk,
    TENSORMAP2* value,
    TENSORMAP2* scoreValue,
    TENSORMAP4* ownership,
    CONSTTENSORMAP3* mask,
    const float* maskSum,
    float* convWorkspace
  ) const {
    int batchSize = trunk->dimension(3);
    SizedBuf<float*> v1OutBuf(scratch->allocator, scratch->getBufSizeXY(v1Conv.outChannels));
    SizedBuf<float*> v1Out2Buf(scratch->allocator, scratch->getBufSizeXY(v1Conv.outChannels));
    SizedBuf<float*> v1MeanBuf(scratch->allocator, scratch->getBufSize(v1Conv.outChannels*3));
    SizedBuf<float*> v2OutBuf(scratch->allocator, scratch->getBufSize(v2Mul.outChannels));

    TENSORMAP4 v1Out(v1OutBuf.buf, v1Conv.outChannels, handle->nnXLen, handle->nnYLen, batchSize);
    TENSORMAP4 v1Out2(v1Out2Buf.buf, v1Conv.outChannels, handle->nnXLen, handle->nnYLen, batchSize);
    TENSORMAP2 v1Mean(v1MeanBuf.buf, v1Conv.outChannels*3, batchSize);
    TENSORMAP2 v2Out(v2OutBuf.buf, v2Mul.outChannels, batchSize);

    v1Conv.apply(handle, trunk, &v1Out, convWorkspace, false);
    v1BN.apply(&v1Out, &v1Out2, mask);
    poolRowsValueHead(&v1Out2, &v1Mean, maskSum);
    v2Mul.apply(&v1Mean, &v2Out);
    v2Bias.apply(&v2Out);
    v2Activation.apply(&v2Out, &v2Out);
    v3Mul.apply(&v2Out, value);
    v3Bias.apply(value);

    sv3Mul.apply(&v2Out, scoreValue);
    sv3Bias.apply(scoreValue);

    vOwnershipConv.apply(handle, &v1Out2, ownership, convWorkspace, false);
  }
};


// Model and Buffer I/O ------------------------------------------------------------------------------------------------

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

  const Trunk trunk;
  const PolicyHead policyHead;
  const ValueHead valueHead;

  Model() = delete;
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  Model(const ModelDesc& desc, int nnX, int nnY)
    : name(desc.name),
      modelVersion(desc.modelVersion),
      numInputChannels(desc.numInputChannels),
      numInputGlobalChannels(desc.numInputGlobalChannels),
      numInputMetaChannels(desc.numInputMetaChannels),
      numPolicyChannels(desc.numPolicyChannels),
      numValueChannels(desc.numValueChannels),
      numScoreValueChannels(desc.numScoreValueChannels),
      numOwnershipChannels(desc.numOwnershipChannels),
      trunk(desc.trunk,nnX,nnY),
      policyHead(desc.policyHead,nnX,nnY),
      valueHead(desc.valueHead,nnX,nnY)
  {}

  size_t requiredConvWorkspaceElts(size_t maxBatchSize) const {
    size_t maxElts = 0;
    maxElts = std::max(maxElts,trunk.requiredConvWorkspaceElts(maxBatchSize));
    maxElts = std::max(maxElts,policyHead.requiredConvWorkspaceElts(maxBatchSize));
    maxElts = std::max(maxElts,valueHead.requiredConvWorkspaceElts(maxBatchSize));
    return maxElts;
  }

  void apply(
    ComputeHandleInternal* handle,
    ScratchBuffers* scratch,
    CONSTTENSORMAP4* input,
    CONSTTENSORMAP2* inputGlobal,
    CONSTTENSORMAP2* inputMeta,
    TENSORMAP4* trunkBuf,

    TENSORMAP2* policyPass,
    TENSORMAP4* policy,

    TENSORMAP2* value,
    TENSORMAP2* scoreValue,
    TENSORMAP4* ownership,

    TENSORMAP3* mask,
    float* maskSum,
    float* convWorkspace
  ) const {
    *mask = input->chip(0,0);
    computeMaskSum(mask,maskSum);

    trunk.apply(
      handle,
      scratch,
      input,
      inputGlobal,
      inputMeta,
      trunkBuf,
      mask,
      maskSum,
      convWorkspace
    );
    policyHead.apply(
      handle,
      scratch,
      trunkBuf,
      policyPass,
      policy,
      mask,
      maskSum,
      convWorkspace
    );
    valueHead.apply(
      handle,
      scratch,
      trunkBuf,
      value,
      scoreValue,
      ownership,
      mask,
      maskSum,
      convWorkspace
    );
  }
};

//--------------------------------------------------------------

struct Buffers {
  TENSOR4 trunk;

  TENSOR2 policyPass;
  TENSOR4 policy;

  TENSOR2 value;
  TENSOR2 scoreValue;
  TENSOR4 ownership;

  TENSOR3 mask;
  vector<float> maskSum;
  EigenKernels::AlignedBuffer convWorkspace;

  Buffers(
    const ModelDesc& desc,
    const Model& m,
    int maxBatchSize,
    int nnXLen,
    int nnYLen
  ) :
    trunk(desc.trunk.trunkNumChannels, nnXLen, nnYLen, maxBatchSize),

    policyPass(desc.numPolicyChannels, maxBatchSize),
    policy(desc.numPolicyChannels, nnXLen, nnYLen, maxBatchSize),

    value(desc.numValueChannels, maxBatchSize),
    scoreValue(desc.numScoreValueChannels, maxBatchSize),
    ownership(desc.numOwnershipChannels, nnXLen, nnYLen, maxBatchSize),

    mask(nnXLen, nnYLen, maxBatchSize),
    maskSum(maxBatchSize),
    convWorkspace(m.requiredConvWorkspaceElts(maxBatchSize))
  {}
};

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

  std::vector<float> spatialInput;
  std::vector<float> globalInput;
  std::vector<float> metaInput;

  InputBuffers(const LoadedModel* loadedModel, int maxBatchSz, int nnXLen, int nnYLen) {
    const ModelDesc& m = loadedModel->modelDesc;

    maxBatchSize = maxBatchSz;
    singleInputElts = m.numInputChannels * nnXLen * nnYLen;
    singleInputGlobalElts = m.numInputGlobalChannels;
    singleInputMetaElts = m.numInputMetaChannels;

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

    spatialInput = vector<float>(m.numInputChannels * nnXLen * nnYLen * maxBatchSize);
    globalInput = vector<float>(m.numInputGlobalChannels * maxBatchSize);
    if(m.numInputMetaChannels > 0)
      metaInput = vector<float>(m.numInputMetaChannels * maxBatchSize);
    else
      metaInput = vector<float>(1);
  }

  ~InputBuffers() { }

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


// NeuralNet -----------------------------------------------------------------------------------------------------------

void NeuralNet::globalInitialize() {
  // no-op for cpu
}

void NeuralNet::globalCleanup() {
  // no-op for cpu
}


//------------------------------------------------------------------------------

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
  (void)cfg;

  bool useFP16 = useFP16Mode == enabled_t::True ? true : false;

  if(useFP16)
    throw StringError("Eigen backend: useFP16 = true not supported");

  ComputeContext* context = new ComputeContext(nnXLen,nnYLen);
  return context;
}

void NeuralNet::freeComputeContext(ComputeContext* computeContext) {
  delete computeContext;
}

//------------------------------------------------------------------------------

struct ComputeHandle {
  ComputeContext* context;
  bool inputsUseNHWC;
  ComputeHandleInternal handleInternal;
  const std::string modelCacheKey;
  std::shared_ptr<const Model> model;
  std::unique_ptr<ScratchBuffers> scratch;
  std::unique_ptr<Buffers> buffers;

  ComputeHandle() = delete;
  ComputeHandle(const ComputeHandle&) = delete;
  ComputeHandle& operator=(const ComputeHandle&) = delete;

  ComputeHandle(ComputeContext* ctx, const LoadedModel& loadedModel, int maxBatchSize, bool iNHWC)
    : context(ctx),
      inputsUseNHWC(iNHWC),
      handleInternal(ctx),
      modelCacheKey(loadedModel.modelDesc.name + "-" + loadedModel.modelDesc.sha256),
      model(nullptr)
  {
    {
      std::lock_guard<std::mutex> lock(context->cachedModelsMutex);
      if(context->cachedModels.find(modelCacheKey) == context->cachedModels.end()) {
        context->cachedModels[modelCacheKey] = std::make_shared<const Model>(loadedModel.modelDesc,context->nnXLen,context->nnYLen);
      }
      model = context->cachedModels[modelCacheKey];
      context->cachedModelsRefCount[modelCacheKey] += 1;
    }

    scratch = std::make_unique<ScratchBuffers>(maxBatchSize,context->nnXLen,context->nnYLen);
    buffers = std::make_unique<Buffers>(loadedModel.modelDesc,*model,maxBatchSize,context->nnXLen,context->nnYLen);
  }

  ~ComputeHandle() {
    std::lock_guard<std::mutex> lock(context->cachedModelsMutex);
    context->cachedModelsRefCount[modelCacheKey] -= 1;
    assert(context->cachedModelsRefCount[modelCacheKey] >= 0);
    if(context->cachedModelsRefCount[modelCacheKey] == 0) {
      context->cachedModelsRefCount.erase(modelCacheKey);
      context->cachedModels.erase(modelCacheKey);
    }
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
  if(logger != NULL) {
    logger->write("Eigen (CPU) backend thread " + Global::intToString(serverThreadIdx) + ": Model version " + Global::intToString(loadedModel->modelDesc.modelVersion));
    logger->write("Eigen (CPU) backend thread " + Global::intToString(serverThreadIdx) + ": Model name: " + loadedModel->modelDesc.name + " (" + loadedModel->modelDesc.getShortInfoString() + ")");
  }

  (void)requireExactNNLen; //We don't bother with mask optimizations if we know exact sizes right now.
  (void)gpuIdxForThisThread; //Doesn't matter

  if(!inputsUseNHWC)
    throw StringError("Eigen backend: inputsUseNHWC = false unsupported");
  return new ComputeHandle(context, *loadedModel, maxBatchSize, inputsUseNHWC);
}

void NeuralNet::freeComputeHandle(ComputeHandle* gpuHandle) {
  delete gpuHandle;
}

bool NeuralNet::isUsingFP16(const ComputeHandle* handle) {
  (void)handle;
  return false;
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

bool NeuralNet::isLastOutputRepeatable(const ComputeHandle* handle) {
  (void)handle;
  return true;
}

void NeuralNet::getOutput(
  ComputeHandle* computeHandle,
  InputBuffers* inputBuffers,
  int numBatchEltsFilled,
  NNResultBuf** inputBufs,
  vector<NNOutput*>& outputs
) {
  assert(numBatchEltsFilled <= inputBuffers->maxBatchSize);
  assert(numBatchEltsFilled > 0);
  const int batchSize = numBatchEltsFilled;
  const int nnXLen = computeHandle->context->nnXLen;
  const int nnYLen = computeHandle->context->nnYLen;
  const int modelVersion = computeHandle->model->modelVersion;

  const int numSpatialFeatures = NNModelVersion::getNumSpatialFeatures(modelVersion);
  const int numGlobalFeatures = NNModelVersion::getNumGlobalFeatures(modelVersion);
  const int numMetaFeatures = inputBuffers->singleInputMetaElts;
  assert(numSpatialFeatures == computeHandle->model->numInputChannels);
  assert(numSpatialFeatures * nnXLen * nnYLen == inputBuffers->singleInputElts);
  assert(numGlobalFeatures == inputBuffers->singleInputGlobalElts);
  const int numPolicyChannels = computeHandle->model->numPolicyChannels;

  for(int nIdx = 0; nIdx<batchSize; nIdx++) {
    float* rowSpatialInput = inputBuffers->spatialInput.data() + (inputBuffers->singleInputElts * nIdx);
    float* rowGlobalInput = inputBuffers->globalInput.data() + (inputBuffers->singleInputGlobalElts * nIdx);
    float* rowMetaInput = inputBuffers->metaInput.data() + (inputBuffers->singleInputMetaElts * nIdx);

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
    SymmetryHelpers::copyInputsWithSymmetry(rowSpatial, rowSpatialInput, 1, nnYLen, nnXLen, numSpatialFeatures, computeHandle->inputsUseNHWC, inputBufs[nIdx]->symmetry);
  }

  Buffers& buffers = *(computeHandle->buffers);

  CONSTTENSORMAP4 input(inputBuffers->spatialInput.data(), numSpatialFeatures, nnXLen, nnYLen, batchSize);
  CONSTTENSORMAP2 inputGlobal(inputBuffers->globalInput.data(), numGlobalFeatures, batchSize);
  CONSTTENSORMAP2 inputMeta(inputBuffers->metaInput.data(), numMetaFeatures, batchSize);

#define MAP4(NAME) TENSORMAP4 NAME(buffers.NAME.data(), buffers.NAME.dimension(0), buffers.NAME.dimension(1), buffers.NAME.dimension(2), batchSize)
#define MAP3(NAME) TENSORMAP3 NAME(buffers.NAME.data(), buffers.NAME.dimension(0), buffers.NAME.dimension(1), batchSize)
#define MAP2(NAME) TENSORMAP2 NAME(buffers.NAME.data(), buffers.NAME.dimension(0), batchSize)

  MAP4(trunk);
  MAP2(policyPass);
  MAP4(policy);
  MAP2(value);
  MAP2(scoreValue);
  MAP4(ownership);
  MAP3(mask);
  vector<float>& maskSum = buffers.maskSum;
  computeMaskSum(&mask,maskSum.data());
  EigenKernels::AlignedBuffer& convWorkspace = buffers.convWorkspace;

  computeHandle->model->apply(
    &computeHandle->handleInternal,
    computeHandle->scratch.get(),
    &input,
    &inputGlobal,
    (numMetaFeatures > 0 ? &inputMeta : NULL),
    &trunk,
    &policyPass,
    &policy,
    &value,
    &scoreValue,
    &ownership,
    &mask,
    maskSum.data(),
    convWorkspace.data()
  );

  assert(inputBuffers->singlePolicyPassResultElts == numPolicyChannels);
  assert(inputBuffers->singlePolicyResultElts == numPolicyChannels * nnXLen * nnYLen);

  assert(outputs.size() == batchSize);

  float policyProbsTmp[NNPos::MAX_NN_POLICY_SIZE];

  float* policyPassData = policyPass.data();
  float* policyData = policy.data();
  float* valueData = value.data();
  float* scoreValueData = scoreValue.data();
  float* ownershipData = ownership.data();

  for(int row = 0; row < batchSize; row++) {
    NNOutput* output = outputs[row];
    assert(output->nnXLen == nnXLen);
    assert(output->nnYLen == nnYLen);
    float policyOptimism = (float)inputBufs[row]->policyOptimism;

    const float* policyPassSrcBuf = policyPassData + row * numPolicyChannels;
    const float* policySrcBuf = policyData + row * numPolicyChannels * nnXLen * nnYLen;
    float* policyProbs = output->policyProbs;

    // These are in logits, the client does the postprocessing to turn them into
    // policy probabilities and white game outcome probabilities
    // Also we don't fill in the nnHash here either
    // Handle version >= 12 policy optimism
    if(numPolicyChannels == 2 || (numPolicyChannels == 4 && modelVersion >= 16)) {
      // Eigen is all NHWC
      for(int i = 0; i<nnXLen*nnYLen; i++) {
        float p = policySrcBuf[i*numPolicyChannels];
        float pOpt = policySrcBuf[i*numPolicyChannels+1];
        policyProbsTmp[i] = p + (pOpt-p) * policyOptimism;
      }
      SymmetryHelpers::copyOutputsWithSymmetry(policyProbsTmp, policyProbs, 1, nnYLen, nnXLen, inputBufs[row]->symmetry);
      policyProbs[nnXLen*nnYLen] = policyPassSrcBuf[0] + (policyPassSrcBuf[1] - policyPassSrcBuf[0]) * policyOptimism;
    }
    else {
      assert(numPolicyChannels == 1);
      SymmetryHelpers::copyOutputsWithSymmetry(policySrcBuf, policyProbs, 1, nnYLen, nnXLen, inputBufs[row]->symmetry);
      policyProbs[inputBuffers->singlePolicyResultElts] = policyPassSrcBuf[0];
    }

    int numValueChannels = computeHandle->model->numValueChannels;
    assert(numValueChannels == 3);
    output->whiteWinProb = valueData[row * numValueChannels];
    output->whiteLossProb = valueData[row * numValueChannels + 1];
    output->whiteNoResultProb = valueData[row * numValueChannels + 2];

    //As above, these are NOT actually from white's perspective, but rather the player to move.
    //As usual the client does the postprocessing.
    if(output->whiteOwnerMap != NULL) {
      const float* ownershipSrcBuf = ownershipData + row * nnXLen * nnYLen;
      assert(computeHandle->model->numOwnershipChannels == 1);
      SymmetryHelpers::copyOutputsWithSymmetry(ownershipSrcBuf, output->whiteOwnerMap, 1, nnYLen, nnXLen, inputBufs[row]->symmetry);
    }

    if(modelVersion >= 9) {
      int numScoreValueChannels = computeHandle->model->numScoreValueChannels;
      assert(numScoreValueChannels == 6);
      output->whiteScoreMean = scoreValueData[row * numScoreValueChannels];
      output->whiteScoreMeanSq = scoreValueData[row * numScoreValueChannels + 1];
      output->whiteLead = scoreValueData[row * numScoreValueChannels + 2];
      output->varTimeLeft = scoreValueData[row * numScoreValueChannels + 3];
      output->shorttermWinlossError = scoreValueData[row * numScoreValueChannels + 4];
      output->shorttermScoreError = scoreValueData[row * numScoreValueChannels + 5];
    }
    else if(modelVersion >= 8) {
      int numScoreValueChannels = computeHandle->model->numScoreValueChannels;
      assert(numScoreValueChannels == 4);
      output->whiteScoreMean = scoreValueData[row * numScoreValueChannels];
      output->whiteScoreMeanSq = scoreValueData[row * numScoreValueChannels + 1];
      output->whiteLead = scoreValueData[row * numScoreValueChannels + 2];
      output->varTimeLeft = scoreValueData[row * numScoreValueChannels + 3];
      output->shorttermWinlossError = 0;
      output->shorttermScoreError = 0;
    }
    else if(modelVersion >= 4) {
      int numScoreValueChannels = computeHandle->model->numScoreValueChannels;
      assert(numScoreValueChannels == 2);
      output->whiteScoreMean = scoreValueData[row * numScoreValueChannels];
      output->whiteScoreMeanSq = scoreValueData[row * numScoreValueChannels + 1];
      output->whiteLead = output->whiteScoreMean;
      output->varTimeLeft = 0;
      output->shorttermWinlossError = 0;
      output->shorttermScoreError = 0;
    }
    else if(modelVersion >= 3) {
      int numScoreValueChannels = computeHandle->model->numScoreValueChannels;
      assert(numScoreValueChannels == 1);
      output->whiteScoreMean = scoreValueData[row * numScoreValueChannels];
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


void NeuralNet::printDevices() {
}

std::string NeuralNet::getRuntimeBackendDetail(ConfigParser& cfg) {
  (void)cfg;
  return std::string();
}

NeuralNet::BatchPolicy NeuralNet::getBatchPolicy(ConfigParser& cfg) {
  (void)cfg;
  return NeuralNet::BatchPolicy::CpuLocal;
}

int NeuralNet::getNumEffectiveDevices(ConfigParser& cfg, const std::vector<int>& gpuIdxByServerThread) {
  // There are no devices to select - the server threads are CPU workers on the one machine - so
  // ignore any gpu/device config keys rather than letting stray ones inflate the count.
  (void)cfg;
  (void)gpuIdxByServerThread;
  return 1;
}

// FOR TESTING ---------------------------------------------------------------------------------------------------------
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
  if(!useNHWC || useFP16)
    return false;
  ConvLayer layer(*desc,nnXLen,nnYLen);
  TENSORMAP4 inTensor(
    (float*)inputBuffer.data(), desc->inChannels, nnXLen, nnYLen, batchSize);
  TENSOR4 outTensorBuf(desc->outChannels, nnXLen, nnYLen, batchSize);
  TENSORMAP4 outTensor(outTensorBuf);
  size_t convWorkspaceElts = layer.requiredConvWorkspaceElts(batchSize);
  vector<float> convWorkspace(convWorkspaceElts);

  ComputeContext ctx(nnXLen,nnYLen);
  ComputeHandleInternal handle(&ctx);
  layer.apply(&handle, &inTensor, &outTensor, convWorkspace.data(), false);

  outputBuffer.resize(outTensorBuf.size());
  memcpy(outputBuffer.data(), outTensorBuf.data(), sizeof(SCALAR) * outTensorBuf.size());
  return true;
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
  if(!useNHWC || useFP16)
    return false;

  ActivationLayerDesc actDesc;
  actDesc.activation = ACTIVATION_IDENTITY;

  BatchNormLayer layer(*desc,actDesc);
  TENSORMAP4 inTensor((float*)inputBuffer.data(), desc->numChannels, nnXLen, nnYLen, batchSize);
  TENSORMAP3 mask((float*)maskBuffer.data(), nnXLen, nnYLen, batchSize);
  TENSOR4 outTensorBuf(desc->numChannels, nnXLen, nnYLen, batchSize);
  TENSORMAP4 outTensor(outTensorBuf);

  layer.apply(&inTensor, &outTensor, &mask);

  outputBuffer.resize(outTensorBuf.size());
  memcpy(outputBuffer.data(), outTensorBuf.data(), sizeof(SCALAR) * outTensorBuf.size());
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
  if(!useNHWC || useFP16)
    return false;
  ResidualBlock block(*desc,nnXLen,nnYLen);
  TENSORMAP4 inTensor((float*)inputBuffer.data(), desc->preBN.numChannels, nnXLen, nnYLen, batchSize);
  TENSORMAP3 mask((float*)maskBuffer.data(), nnXLen, nnYLen, batchSize);
  size_t convWorkspaceElts = block.requiredConvWorkspaceElts(batchSize);
  vector<float> convWorkspace(convWorkspaceElts);

  TENSOR4 trunkBuf(desc->preBN.numChannels, nnXLen, nnYLen, batchSize);
  TENSOR4 trunkScratchBuf(desc->preBN.numChannels, nnXLen, nnYLen, batchSize);
  TENSOR4 midBuf(desc->finalConv.inChannels, nnXLen, nnYLen, batchSize);
  TENSOR4 midScratchBuf(desc->finalConv.inChannels, nnXLen, nnYLen, batchSize);

  TENSORMAP4 trunk(trunkBuf);
  TENSORMAP4 trunkScratch(trunkScratchBuf);
  TENSORMAP4 mid(midBuf);
  TENSORMAP4 midScratch(midScratchBuf);

  trunk = inTensor;

  ComputeContext ctx(nnXLen,nnYLen);
  ComputeHandleInternal handle(&ctx);
  ScratchBuffers scratch(batchSize, nnXLen, nnYLen);
  block.apply(
    &handle,
    &scratch,
    &trunk,
    &trunkScratch,
    &mask,
    NULL,
    convWorkspace.data()
  );

  outputBuffer.resize(trunk.size());
  memcpy(outputBuffer.data(), trunk.data(), sizeof(SCALAR) * trunk.size());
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
  std::vector<float>& outputBuffer) {
  if(!useNHWC || useFP16)
    return false;

  GlobalPoolingResidualBlock block(*desc,nnXLen,nnYLen);

  TENSORMAP4 inTensor((float*)inputBuffer.data(), desc->preBN.numChannels, nnXLen, nnYLen, batchSize);
  TENSORMAP3 mask((float*)maskBuffer.data(), nnXLen, nnYLen, batchSize);
  size_t convWorkspaceElts = block.requiredConvWorkspaceElts(batchSize);
  vector<float> convWorkspace(convWorkspaceElts);

  TENSOR4 trunkBuf(desc->preBN.numChannels, nnXLen, nnYLen, batchSize);
  TENSOR4 trunkScratchBuf(desc->preBN.numChannels, nnXLen, nnYLen, batchSize);
  TENSOR4 regularOutBuf(desc->finalConv.inChannels, nnXLen, nnYLen, batchSize);
  TENSOR4 regularScratchBuf(desc->finalConv.inChannels, nnXLen, nnYLen, batchSize);
  TENSOR4 gpoolOutBuf(desc->gpoolConv.outChannels, nnXLen, nnYLen, batchSize);
  TENSOR4 gpoolOut2Buf(desc->gpoolConv.outChannels, nnXLen, nnYLen, batchSize);
  TENSOR2 gpoolConcatBuf(desc->gpoolConv.outChannels*3, batchSize);
  TENSOR2 gpoolBiasBuf(desc->gpoolToBiasMul.outChannels, batchSize);

  TENSORMAP4 trunk(trunkBuf);
  TENSORMAP4 trunkScratch(trunkScratchBuf);
  TENSORMAP4 regularOut(regularOutBuf);
  TENSORMAP4 regularScratch(regularScratchBuf);
  TENSORMAP4 gpoolOut(gpoolOutBuf);
  TENSORMAP4 gpoolOut2(gpoolOut2Buf);
  TENSORMAP2 gpoolConcat(gpoolConcatBuf);
  TENSORMAP2 gpoolBias(gpoolBiasBuf);

  std::vector<float> maskSum(batchSize);
  computeMaskSum(&mask,maskSum.data());

  trunk = inTensor;

  ComputeContext ctx(nnXLen,nnYLen);
  ComputeHandleInternal handle(&ctx);
  ScratchBuffers scratch(batchSize, nnXLen, nnYLen);
  block.apply(
    &handle,
    &scratch,
    &trunk,
    &trunkScratch,
    &mask,
    maskSum.data(),
    convWorkspace.data()
  );

  outputBuffer.resize(trunk.size());
  memcpy(outputBuffer.data(), trunk.data(), sizeof(SCALAR) * trunk.size());

  return true;
}

#endif  // USE_EIGEN_BACKEND
