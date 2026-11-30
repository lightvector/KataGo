// Shared GPU kernel implementations for the CUDA and ROCm backends.
//
// This file is not compiled directly. It is #included by exactly one of
//   cudahelpers.cu   (CUDA backend, compiled by nvcc)
//   rocmhelpers.hip  (ROCm backend, compiled by hip clang)
// HIP is deliberately CUDA-syntax-compatible, so nearly everything here (chevron kernel launches,
// dim3, __half/half2 intrinsics, shared memory, libm device functions) compiles identically for
// both. The wrapper that includes this file must define:
//   KATAGO_GPU_CUDA or KATAGO_GPU_HIP - which platform is being compiled, used to gate the few
//     kernels that cannot be shared.
//   KATAGO_GPU_SUPPORTS_FP16 - defined iff the half-precision kernel bodies should be compiled.
//     On CUDA it is defined per-device-arch from __CUDA_ARCH__. On ROCm it comes from the build
//     system's HIP_SUPPORTS_FP16 for all archs at once, and its absence is queryable at runtime
//     via customCudaFp16KernelsCompiled() so the backend can refuse FP16 loudly instead of
//     silently running the empty kernel bodies.
//   KATAGO_GPU_SINCOSF - device sincosf used by the RoPE kernels. CUDA maps it to the fast
//     approximate __sincosf and ROCm to the precise sincosf, a deliberate precision/speed
//     divergence that preserves each backend's existing numerics even though HIP also provides
//     __sincosf. __expf exists on both platforms and is used directly below without a macro.
// The function names retain the historical customCuda* prefix on both platforms, which is
// unambiguous because only one backend is ever compiled into a build.
//
// When editing: anything outside a KATAGO_GPU_* ifdef must remain valid for BOTH compilers - in
// particular avoid warp-size assumptions (__shfl*_sync with 32-bit masks, hardcoded 32-lane
// reductions) outside KATAGO_GPU_CUDA regions. AMD wavefronts are 64 lanes on CDNA and either 32
// or 64 on RDNA, and one ROCm binary can target both, so warp width is not a compile-time constant
// there. Use warpReduceSumFloat below rather than open-coding a shuffle reduction.

#ifdef KATAGO_HELPERS_INC_INCLUDED
#error "cudaandrocmhelpers.inc may only be included once"
#endif
#define KATAGO_HELPERS_INC_INCLUDED 1

#include <stdexcept>
#include <string>


//TODO maybe tune this number, it varies by GPU
static const int targetNumThreads = 512;

// The custom kernels below compute flattened element indices in 32-bit int (e.g.
// (n*cSize+c)*xySize+xy). For every board/batch/channel size KataGo actually runs this stays well
// under INT_MAX, but an extreme size would silently overflow into out-of-bounds memory access rather
// than fail cleanly. Guard the launchers: throw loudly if the total element count (the largest index
// any kernel here forms) does not fit in a positive int. Takes the dimensions as int64 so the
// product itself can't overflow during the check.
static void checkBufferIndexFitsInt(int64_t a, int64_t b, int64_t c, const char* whatKernel) {
  int64_t total = a * b * c;
  if(total >= (int64_t)2147483647)  // INT_MAX; indices range over [0,total) so total itself must fit
    throw std::runtime_error(
      std::string(whatKernel) + ": total element count " + std::to_string(total) +
      " exceeds the 32-bit index limit used by this kernel");
}

static void splitThreadsAcrossDim01(int dim0Size, int dim1Size, int& threads0, int& blocks0, int& threads1, int& blocks1) {
  if(dim0Size > targetNumThreads) {
    threads0 = targetNumThreads/2;
    blocks0 = (dim0Size + threads0 - 1) / threads0;
    threads1 = 1;
    blocks1 = dim1Size;
  }
  else if(dim0Size > targetNumThreads/2) {
    threads0 = dim0Size;
    blocks0 = 1;
    threads1 = 1;
    blocks1 = dim1Size;
  }
  else {
    threads0 = dim0Size;
    blocks0 = 1;
    threads1 = targetNumThreads / dim0Size;
    blocks1 = (dim1Size + threads1 - 1) / threads1;
  }
}

//Mish is x * tanh(softplus(x)). Writing u = exp(x), tanh(log1p(u)) is exactly
//(u*u + 2u) / (u*u + 2u + 2), so one exp and one divide replace exp, log1p, and tanh. The
//elementwise activation kernels are the largest non-GEMM cost of a convnet forward and are
//dominated by those three library calls, so this roughly halves them.
//Above the cutoffs tanh is 1.0 to within float precision and x passes through unchanged. Below
//them the same cutoffs keep u*u five orders of magnitude away from overflowing.
//This is an exact identity evaluated in ordinary float, not a fast-math substitution, but it is
//not bit-for-bit equal: over all 65536 half inputs it differs from the three-call form on a few
//of them (1 to 4, depending on the platform's libm), by one half ulp each.
__forceinline__ __device__ float mishTanhSoftplus(float u) {
  float t = u * u + 2.0f * u;
  return t / (t + 2.0f);
}
__forceinline__ __device__ float mishf(float a) {
  return a < 20.0f ? a * mishTanhSoftplus(expf(a)) : a;
}
__forceinline__ __device__ float mishf_scale8(float a) {
  return a < 2.5f ? a * mishTanhSoftplus(expf(a*8.0f)) : a;
}

#ifdef KATAGO_GPU_SUPPORTS_FP16
__forceinline__ __device__ half mishh(half h) {
  return __float2half(mishf(__half2float(h)));
}
__forceinline__ __device__ half mishh_scale8(half h) {
  return __float2half(mishf_scale8(__half2float(h)));
}
__forceinline__ __device__ half siluh(half h) {
  float a = __half2float(h);
  return __float2half(a / (1.0f + expf(-a)));
}
#endif

__forceinline__ __device__ float siluf(float x) {
  return x / (1.0f + expf(-x));
}

//--------------------------------------------------------------------------------------------------------------

template <typename T>
__global__
void channelConcatKernel(
  const T* inA,
  const T* inB,
  T* out,
  int chwA,
  int chwB,
  int numBlocksA,
  int numBlocksB,
  int n
) {
  if(blockIdx.x < numBlocksA) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if(index < chwA) {
      int nchwA = n*chwA;
      int chwOut = (chwA+chwB);

      int aIdx = index;
      int outIdx = index;
      while(aIdx < nchwA) {
        out[outIdx] = inA[aIdx];
        aIdx += chwA;
        outIdx += chwOut;
      }
    }
  }
  else {
    int index = (blockIdx.x - numBlocksA) * blockDim.x + threadIdx.x;
    if(index < chwB) {
      int nchwB = n*chwB;
      int chwOut = (chwA+chwB);

      int bIdx = index;
      int outIdx = chwA+index;
      while(bIdx < nchwB) {
        out[outIdx] = inB[bIdx];
        bIdx += chwB;
        outIdx += chwOut;
      }
    }
  }
}

template <typename T>
void customCudaChannelConcatTemplate(const T* inA, const T* inB, T* out, int chwA, int chwB, int n, cudaStream_t stream) {
  //The kernel forms indices up to n*(chwA+chwB) in 32-bit int.
  checkBufferIndexFitsInt(n, (int64_t)chwA + chwB, 1, "customCudaChannelConcat");
  int blockSize = targetNumThreads;
  int numBlocksA = (chwA + blockSize-1) / blockSize;
  int numBlocksB = (chwB + blockSize-1) / blockSize;
  int numBlocks = numBlocksA + numBlocksB;
  channelConcatKernel<<<numBlocks, blockSize, 0, stream>>>(inA,inB,out,chwA,chwB,numBlocksA,numBlocksB,n);
}
template void customCudaChannelConcatTemplate<float>(const float* inA, const float* inB, float* out, int chwA, int chwB, int n, cudaStream_t stream);
template void customCudaChannelConcatTemplate<half>(const half* inA, const half* inB, half* out, int chwA, int chwB, int n, cudaStream_t stream);

void customCudaChannelConcat(const float* inA, const float* inB, float* out, int chwA, int chwB, int n, cudaStream_t stream) {
  customCudaChannelConcatTemplate<float>(inA,inB,out,chwA,chwB,n,stream);
}
void customCudaChannelConcat(const half* inA, const half* inB, half* out, int chwA, int chwB, int n, cudaStream_t stream) {
  customCudaChannelConcatTemplate<half>(inA,inB,out,chwA,chwB,n,stream);
}

//--------------------------------------------------------------------------------------------------------------

template <typename T>
__global__
void extractChannel0KernelNHWC(const T *in, T* out, int nhwSize, int cSize)
{
  int nhwIdx = blockIdx.x * blockDim.x + threadIdx.x;
  if(nhwIdx < nhwSize) {
    out[nhwIdx] = in[nhwIdx*cSize];
  }
}
template <typename T>
void customCudaChannel0ExtractNHWCTemplate(const T *in, T* out, int n, int hw, int c, cudaStream_t stream) {
  int nhw = n*hw;
  int blockSize = targetNumThreads;
  int numBlocks = (nhw+blockSize-1)/blockSize;
  extractChannel0KernelNHWC<<<numBlocks,blockSize,0,stream>>>(in,out,nhw,c);
}

template <typename T>
__global__
void extractChannel0KernelNCHW(const T *in, T* out, int nSize, int cSize, int hwSize)
{
  int hwIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int nIdx = blockIdx.y * blockDim.y + threadIdx.y;
  if(hwIdx < hwSize && nIdx < nSize) {
    out[nIdx * hwSize + hwIdx] = in[nIdx * cSize * hwSize + hwIdx];
  }
}
template <typename T>
void customCudaChannel0ExtractNCHWTemplate(const T *in, T* out, int nSize, int cSize, int hwSize, cudaStream_t stream) {
  int hwThreads;
  int hwBlocks;
  int nThreads;
  int nBlocks;
  splitThreadsAcrossDim01(hwSize, nSize, hwThreads, hwBlocks, nThreads, nBlocks);

  if(nBlocks > 65535)
    throw std::runtime_error("customCudaChannel0ExtractNCHW: nSize too large given hwSize");

  dim3 grid(hwBlocks,nBlocks,1);
  dim3 threads(hwThreads,nThreads,1);
  extractChannel0KernelNCHW<<<grid,threads,0,stream>>>(in,out,nSize,cSize,hwSize);
}

void customCudaChannel0ExtractNCHW(const float* in, float* out, int n, int c, int hw, cudaStream_t stream) {
  customCudaChannel0ExtractNCHWTemplate<float>(in,out,n,c,hw,stream);
}
void customCudaChannel0ExtractNCHW(const half* in, half* out, int n, int c, int hw, cudaStream_t stream) {
  customCudaChannel0ExtractNCHWTemplate<half>(in,out,n,c,hw,stream);
}
void customCudaChannel0ExtractNHWC(const float* in, float* out, int n, int hw, int c, cudaStream_t stream) {
  customCudaChannel0ExtractNHWCTemplate<float>(in,out,n,hw,c,stream);
}
void customCudaChannel0ExtractNHWC(const half* in, half* out, int n, int hw, int c, cudaStream_t stream) {
  customCudaChannel0ExtractNHWCTemplate<half>(in,out,n,hw,c,stream);
}

//--------------------------------------------------------------------------------------------------------------

__global__
void sumChannelsNCHWKernel(const float* in, float* out, int cSize, int xySize, float scaleSum)
{
  extern __shared__ float sumPoolNCHWShared[];
  int xyId = threadIdx.x;
  int xyBlockDim = blockDim.x;
  int cId = threadIdx.y;
  int cBlockDim = blockDim.y;
  int cIdx = blockIdx.y * cBlockDim + cId;
  int nIdx = blockIdx.z;

  int xycSize = xySize*cSize;
  int sharedIdx = xyId + cId * xyBlockDim;

  float acc = 0.0f;
  if(cIdx < cSize) {
    int xyIdx = xyId;
    while(xyIdx < xySize) {
      acc += in[xyIdx + cIdx * xySize + nIdx * xycSize];
      xyIdx += xyBlockDim;
    }
  }
  //Store unconditionally (like the NHWC variants) so the reduction below never reads
  //uninitialized shared memory in rows where cIdx >= cSize.
  sumPoolNCHWShared[sharedIdx] = acc;
  __syncthreads();

  for(int s = xyBlockDim>>1; s > 0; s >>= 1) {
    if(xyId < s) {
      sumPoolNCHWShared[sharedIdx] += sumPoolNCHWShared[sharedIdx + s];
    }
    __syncthreads();
  }
  if(xyId == 0 && cIdx < cSize)
    out[cIdx + nIdx * cSize] = sumPoolNCHWShared[sharedIdx] * scaleSum;
}
__global__
void valueHeadPoolChannelsNCHWKernel(const float* in, float* out, int nSize, int cSize, int xySize, const float* maskSum)
{
  extern __shared__ float sumPoolNCHWShared[];
  int xyId = threadIdx.x;
  int xyBlockDim = blockDim.x;
  int cId = threadIdx.y;
  int cBlockDim = blockDim.y;
  int cIdx = blockIdx.y * cBlockDim + cId;
  int nIdx = blockIdx.z;

  int xycSize = xySize*cSize;
  int sharedIdx = xyId + cId * xyBlockDim;

  float acc = 0.0f;
  if(cIdx < cSize) {
    int xyIdx = xyId;
    while(xyIdx < xySize) {
      acc += in[xyIdx + cIdx * xySize + nIdx * xycSize];
      xyIdx += xyBlockDim;
    }
  }
  sumPoolNCHWShared[sharedIdx] = acc;
  __syncthreads();

  for(int s = xyBlockDim>>1; s > 0; s >>= 1) {
    if(xyId < s) {
      sumPoolNCHWShared[sharedIdx] += sumPoolNCHWShared[sharedIdx + s];
    }
    __syncthreads();
  }
  if(xyId == 0 && cIdx < cSize) {
    float sum = sumPoolNCHWShared[sharedIdx];
    float div = maskSum[nIdx];
    float sqrtdiv = sqrt(div);
    float mean = sum/div;
    out[cIdx + nIdx * cSize*3] = mean;
    out[cIdx + nIdx * cSize*3 + cSize] = mean * (sqrtdiv - 14.0f) * 0.1f;
    out[cIdx + nIdx * cSize*3 + cSize*2] = mean * ((sqrtdiv - 14.0f) * (sqrtdiv - 14.0f) * 0.01f - 0.1f);
  }
}
__global__
void gPoolChannelsNCHWKernel(const float* in, float* out, int cSize, int xySize, const float* maskSum, int sharedMemElts)
{
  extern __shared__ float poolNCHWShared[];
  float* sumShared = (float*)poolNCHWShared;
  float* maxShared = (float*)poolNCHWShared + sharedMemElts;

  int xyId = threadIdx.x;
  int xyBlockDim = blockDim.x;
  int cId = threadIdx.y;
  int cBlockDim = blockDim.y;
  int cIdx = blockIdx.y * cBlockDim + cId;
  int nIdx = blockIdx.z;

  int xycSize = xySize*cSize;
  int sharedIdx = xyId + cId * xyBlockDim;

  if(cIdx < cSize) {
    float accSum = 0.0f;
    float accMax = -1.0f;
    int xyIdx = xyId;
    while(xyIdx < xySize) {
      float a = in[xyIdx + cIdx * xySize + nIdx * xycSize];
      accSum += a;
      accMax = fmaxf(accMax, a);
      xyIdx += xyBlockDim;
    }
    sumShared[sharedIdx] = accSum;
    maxShared[sharedIdx] = accMax;
  }
  __syncthreads();

  for(int s = xyBlockDim>>1; s > 0; s >>= 1) {
    if(xyId < s) {
      sumShared[sharedIdx] += sumShared[sharedIdx + s];
      maxShared[sharedIdx] = fmaxf(maxShared[sharedIdx], maxShared[sharedIdx + s]);
    }
    __syncthreads();
  }
  if(xyId == 0 && cIdx < cSize) {
    float sum = sumShared[sharedIdx];
    float div = maskSum[nIdx];
    float sqrtdiv = sqrt(div);
    float mean = sum/div;

    out[cIdx + nIdx * (cSize*3)] = mean;
    out[cIdx + nIdx * (cSize*3) + cSize] = mean * (sqrtdiv - 14.0f) * 0.1f;
    out[cIdx + nIdx * (cSize*3) + cSize*2] = maxShared[sharedIdx];
  }
}
__global__
void gPoolChannelsNCHWMaskKernel(const float* in, float* out, int cSize, int xySize, const float* mask, const float* maskSum, int sharedMemElts)
{
  extern __shared__ float poolNCHWShared[];
  float* sumShared = (float*)poolNCHWShared;
  float* maxShared = (float*)poolNCHWShared + sharedMemElts;

  int xyId = threadIdx.x;
  int xyBlockDim = blockDim.x;
  int cId = threadIdx.y;
  int cBlockDim = blockDim.y;
  int cIdx = blockIdx.y * cBlockDim + cId;
  int nIdx = blockIdx.z;

  int xycSize = xySize*cSize;
  int sharedIdx = xyId + cId * xyBlockDim;

  if(cIdx < cSize) {
    float accSum = 0.0f;
    float accMax = -1.0f;
    int xyIdx = xyId;
    while(xyIdx < xySize) {
      float a = in[xyIdx + cIdx * xySize + nIdx * xycSize];
      accSum += a;
      // Init to -1.0 above and + mask - 1.0 is because it will effectively make all padded space into -1.0
      // which is lower than the lowest value that any current activation function will produce.
      // so the max over all valid spaces will the same as the mask over all spaces including padding
      // We're relying on all padded space being equal to 0 because this gpool only ever follows a BN+Activate with a mask.
      accMax = fmaxf(accMax, a + (mask[xyIdx + nIdx * xySize] - 1.0f));
      xyIdx += xyBlockDim;
    }
    sumShared[sharedIdx] = accSum;
    maxShared[sharedIdx] = accMax;
  }
  __syncthreads();

  for(int s = xyBlockDim>>1; s > 0; s >>= 1) {
    if(xyId < s) {
      sumShared[sharedIdx] += sumShared[sharedIdx + s];
      maxShared[sharedIdx] = fmaxf(maxShared[sharedIdx], maxShared[sharedIdx + s]);
    }
    __syncthreads();
  }
  if(xyId == 0 && cIdx < cSize) {
    float sum = sumShared[sharedIdx];
    float div = maskSum[nIdx];
    float sqrtdiv = sqrt(div);
    float mean = sum/div;

    out[cIdx + nIdx * (cSize*3)] = mean;
    out[cIdx + nIdx * (cSize*3) + cSize] = mean * (sqrtdiv - 14.0f) * 0.1f;
    out[cIdx + nIdx * (cSize*3) + cSize*2] = maxShared[sharedIdx];
  }
}

void customCudaPoolRowsSumNCHW(const float* in, float* out, int nSize, int cSize, int xySize, float scaleSum, cudaStream_t stream) {
  if(nSize > 65535)
    throw std::runtime_error("customCudaPoolRowsSumNCHW: nSize too large");
  if(cSize > 65535)
    throw std::runtime_error("customCudaPoolRowsSumNCHW: cSize too large");
  checkBufferIndexFitsInt(nSize, cSize, xySize, "customCudaPoolRowsSumNCHW");

  //Use up as many threads as possible along the xy dimension.
  int xyThreads = 1;
  while(xyThreads < targetNumThreads && xyThreads < xySize/2)
    xyThreads *= 2;

  //Distribute the extra threads along the c dimension.
  int cThreads = (targetNumThreads < xyThreads) ? 1 : (targetNumThreads / xyThreads);
  int cBlocks = (cSize + cThreads - 1) / cThreads;

  //We need one shared memory spot per thread
  int sharedMemSize = sizeof(float) * cThreads * xyThreads;

  dim3 grid(1,cBlocks,nSize);
  dim3 threads(xyThreads,cThreads,1);
  sumChannelsNCHWKernel<<<grid,threads,sharedMemSize,stream>>>(in,out,cSize,xySize,scaleSum);
}
void customCudaValueHeadPoolNCHW(const float* in, float* out, int nSize, int cSize, int xySize, const float* maskSum, cudaStream_t stream) {
  if(nSize > 65535)
    throw std::runtime_error("customCudaValueHeadPoolNCHW: nSize too large");
  if(cSize > 65535)
    throw std::runtime_error("customCudaValueHeadPoolNCHW: cSize too large");
  checkBufferIndexFitsInt(nSize, cSize, xySize, "customCudaValueHeadPoolNCHW");

  //Use up as many threads as possible along the xy dimension.
  int xyThreads = 1;
  while(xyThreads < targetNumThreads && xyThreads < xySize/2)
    xyThreads *= 2;

  //Distribute the extra threads along the c dimension.
  int cThreads = (targetNumThreads < xyThreads) ? 1 : (targetNumThreads / xyThreads);
  int cBlocks = (cSize + cThreads - 1) / cThreads;

  //We need one shared memory spot per thread
  int sharedMemSize = sizeof(float) * cThreads * xyThreads;

  dim3 grid(1,cBlocks,nSize);
  dim3 threads(xyThreads,cThreads,1);
  valueHeadPoolChannelsNCHWKernel<<<grid,threads,sharedMemSize,stream>>>(in,out,nSize,cSize,xySize,maskSum);
}
void customCudaPoolRowsGPoolNCHW(const float* in, float* out, int nSize, int cSize, int xySize, const float* mask, const float* maskSum, cudaStream_t stream) {
  if(nSize > 65535)
    throw std::runtime_error("customCudaPoolRowsGPoolNCHW: nSize too large");
  if(cSize > 65535)
    throw std::runtime_error("customCudaPoolRowsGPoolNCHW: cSize too large");
  checkBufferIndexFitsInt(nSize, cSize, xySize, "customCudaPoolRowsGPoolNCHW");

  //Use up as many threads as possible along the xy dimension.
  int xyThreads = 1;
  while(xyThreads < targetNumThreads && xyThreads < xySize/2)
    xyThreads *= 2;

  //Distribute the extra threads along the c dimension.
  int cThreads = (targetNumThreads < xyThreads) ? 1 : (targetNumThreads / xyThreads);
  int cBlocks = (cSize + cThreads - 1) / cThreads;

  //We need one shared memory spot per thread, and then we double it because we need both sum and max.
  //We also make sure it's a power of two to address any alignment concerns.
  int sharedMemElts = 128;
  while(sharedMemElts < cThreads * xyThreads)
    sharedMemElts *= 2;
  int sharedMemSize = sizeof(float) * sharedMemElts * 2;

  dim3 grid(1,cBlocks,nSize);
  dim3 threads(xyThreads,cThreads,1);
  if(mask != NULL)
    gPoolChannelsNCHWMaskKernel<<<grid,threads,sharedMemSize,stream>>>(in,out,cSize,xySize,mask,maskSum,sharedMemElts);
  else
    gPoolChannelsNCHWKernel<<<grid,threads,sharedMemSize,stream>>>(in,out,cSize,xySize,maskSum,sharedMemElts);
}

//--------------------------------------------------------------------------------------------------------------

__global__
void gPoolChannelsNCHWHalfKernel(const half* in, half* out, int cSize, int xySize, const float* maskSum, int sharedMemElts)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  extern __shared__ float poolNCHWShared[];
  float* sumShared = (float*)poolNCHWShared;
  float* maxShared = (float*)poolNCHWShared + sharedMemElts;

  int xyId = threadIdx.x;
  int xyBlockDim = blockDim.x;
  int cId = threadIdx.y;
  int cBlockDim = blockDim.y;
  int cIdx = blockIdx.y * cBlockDim + cId;
  int nIdx = blockIdx.z;

  int xycSize = xySize*cSize;
  int sharedIdx = xyId + cId * xyBlockDim;

  if(cIdx < cSize) {
    float accSum = 0.0f;
    float accMax = -1.0f;
    int xyIdx = xyId;
    while(xyIdx < xySize) {
      float a = __half2float(in[xyIdx + cIdx * xySize + nIdx * xycSize]);
      accSum += a;
      accMax = fmaxf(accMax, a);
      xyIdx += xyBlockDim;
    }
    sumShared[sharedIdx] = accSum;
    maxShared[sharedIdx] = accMax;
  }
  __syncthreads();

  for(int s = xyBlockDim>>1; s > 0; s >>= 1) {
    if(xyId < s) {
      sumShared[sharedIdx] += sumShared[sharedIdx + s];
      maxShared[sharedIdx] = fmaxf(maxShared[sharedIdx], maxShared[sharedIdx + s]);
    }
    __syncthreads();
  }
  if(xyId == 0 && cIdx < cSize) {
    float sum = sumShared[sharedIdx];
    float div = maskSum[nIdx];
    float sqrtdiv = sqrt(div);
    float mean = sum/div;

    out[cIdx + nIdx * (cSize*3)] = __float2half(mean);
    out[cIdx + nIdx * (cSize*3) + cSize] = __float2half(mean * (sqrtdiv - 14.0f) * 0.1f);
    out[cIdx + nIdx * (cSize*3) + cSize*2] = __float2half(maxShared[sharedIdx]);
  }
#else
  //Do nothing, FP16 not supported
#endif
}
__global__
void gPoolChannelsNCHWHalfMaskKernel(const half* in, half* out, int cSize, int xySize, const half* mask, const float* maskSum, int sharedMemElts)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  extern __shared__ float poolNCHWShared[];
  float* sumShared = (float*)poolNCHWShared;
  float* maxShared = (float*)poolNCHWShared + sharedMemElts;

  int xyId = threadIdx.x;
  int xyBlockDim = blockDim.x;
  int cId = threadIdx.y;
  int cBlockDim = blockDim.y;
  int cIdx = blockIdx.y * cBlockDim + cId;
  int nIdx = blockIdx.z;

  int xycSize = xySize*cSize;
  int sharedIdx = xyId + cId * xyBlockDim;

  if(cIdx < cSize) {
    float accSum = 0.0f;
    float accMax = -1.0f;
    int xyIdx = xyId;
    while(xyIdx < xySize) {
      float a = __half2float(in[xyIdx + cIdx * xySize + nIdx * xycSize]);
      accSum += a;
      // Init to -1.0 above and + mask - 1.0 is because it will effectively make all padded space into -1.0
      // which is lower than the lowest value that any current activation function will produce.
      // so the max over all valid spaces will the same as the mask over all spaces including padding
      accMax = fmaxf(accMax, a + (__half2float(mask[xyIdx + nIdx * xySize]) - 1.0f));
      xyIdx += xyBlockDim;
    }
    sumShared[sharedIdx] = accSum;
    maxShared[sharedIdx] = accMax;
  }
  __syncthreads();

  for(int s = xyBlockDim>>1; s > 0; s >>= 1) {
    if(xyId < s) {
      sumShared[sharedIdx] += sumShared[sharedIdx + s];
      maxShared[sharedIdx] = fmaxf(maxShared[sharedIdx], maxShared[sharedIdx + s]);
    }
    __syncthreads();
  }
  if(xyId == 0 && cIdx < cSize) {
    float sum = sumShared[sharedIdx];
    float div = maskSum[nIdx];
    float sqrtdiv = sqrt(div);
    float mean = sum/div;

    out[cIdx + nIdx * (cSize*3)] = __float2half(mean);
    out[cIdx + nIdx * (cSize*3) + cSize] = __float2half(mean * (sqrtdiv - 14.0f) * 0.1f);
    out[cIdx + nIdx * (cSize*3) + cSize*2] = __float2half(maxShared[sharedIdx]);
  }
#else
  //Do nothing, FP16 not supported
#endif
}

void customCudaPoolRowsGPoolNCHW(const half* in, half* out, int nSize, int cSize, int xySize, const half* mask, const float* maskSum, cudaStream_t stream) {
  if(nSize > 65535)
    throw std::runtime_error("customCudaPoolRowsGPoolNCHW: nSize too large");
  if(cSize > 65535)
    throw std::runtime_error("customCudaPoolRowsGPoolNCHW: cSize too large");
  checkBufferIndexFitsInt(nSize, cSize, xySize, "customCudaPoolRowsGPoolNCHW");

  //Use up as many threads as possible along the xy dimension.
  int xyThreads = 1;
  while(xyThreads < targetNumThreads && xyThreads < xySize/2)
    xyThreads *= 2;

  //Distribute the extra threads along the c dimension.
  int cThreads = (targetNumThreads < xyThreads) ? 1 : (targetNumThreads / xyThreads);
  int cBlocks = (cSize + cThreads - 1) / cThreads;

  //We need one shared memory spot per thread, and then we double it because we need both sum and max.
  //We also make sure it's a power of two to address any alignment concerns.
  int sharedMemElts = 128;
  while(sharedMemElts < cThreads * xyThreads)
    sharedMemElts *= 2;
  int sharedMemSize = sizeof(float) * sharedMemElts * 2;

  dim3 grid(1,cBlocks,nSize);
  dim3 threads(xyThreads,cThreads,1);
  if(mask != NULL)
    gPoolChannelsNCHWHalfMaskKernel<<<grid,threads,sharedMemSize,stream>>>(in,out,cSize,xySize,mask,maskSum,sharedMemElts);
  else
    gPoolChannelsNCHWHalfKernel<<<grid,threads,sharedMemSize,stream>>>(in,out,cSize,xySize,maskSum,sharedMemElts);
}



//--------------------------------------------------------------------------------------------------------------

__global__
void sumChannelsNHWCKernel(const float* in, float* out, int xySize, int cSize, float scaleSum)
{
  extern __shared__ float sumPoolNHWCShared[];
  int cId = threadIdx.x;
  int cBlockDim = blockDim.x;
  int xyId = threadIdx.y;
  int xyBlockDim = blockDim.y;

  int cIdx = blockIdx.x * cBlockDim + cId;
  int nIdx = blockIdx.z;
  int sharedIdx = cId + cBlockDim * xyId;
  int xycSize = xySize*cSize;

  sumPoolNHWCShared[sharedIdx] = 0;

  if(cIdx < cSize) {
    int xyIdx = xyId;
    while(xyIdx < xySize) {
      sumPoolNHWCShared[sharedIdx] += in[cIdx + xyIdx * cSize + nIdx * xycSize];
      xyIdx += xyBlockDim;
    }
  }
  __syncthreads();

  for(int s = xyBlockDim>>1; s > 0; s >>= 1) {
    if(xyId < s) {
      sumPoolNHWCShared[sharedIdx] += sumPoolNHWCShared[sharedIdx + cBlockDim * s];
    }
    __syncthreads();
  }
  if(xyId == 0 && cIdx < cSize)
    out[cIdx + nIdx * cSize] = sumPoolNHWCShared[sharedIdx] * scaleSum;
}
__global__
void valueHeadPoolChannelsNHWCKernel(const float* in, float* out, int nSize, int xySize, int cSize, const float* maskSum)
{
  extern __shared__ float sumPoolNHWCShared[];
  int cId = threadIdx.x;
  int cBlockDim = blockDim.x;
  int xyId = threadIdx.y;
  int xyBlockDim = blockDim.y;

  int cIdx = blockIdx.x * cBlockDim + cId;
  int nIdx = blockIdx.z;
  int sharedIdx = cId + cBlockDim * xyId;
  int xycSize = xySize*cSize;

  sumPoolNHWCShared[sharedIdx] = 0;

  if(cIdx < cSize) {
    int xyIdx = xyId;
    while(xyIdx < xySize) {
      sumPoolNHWCShared[sharedIdx] += in[cIdx + xyIdx * cSize + nIdx * xycSize];
      xyIdx += xyBlockDim;
    }
  }
  __syncthreads();

  for(int s = xyBlockDim>>1; s > 0; s >>= 1) {
    if(xyId < s) {
      sumPoolNHWCShared[sharedIdx] += sumPoolNHWCShared[sharedIdx + cBlockDim * s];
    }
    __syncthreads();
  }
  if(xyId == 0 && cIdx < cSize) {
    float sum = sumPoolNHWCShared[sharedIdx];
    float div = maskSum[nIdx];
    float sqrtdiv = sqrt(div);
    float mean = sum/div;
    out[cIdx + nIdx * cSize*3] = mean;
    out[cIdx + nIdx * cSize*3 + cSize] = mean * (sqrtdiv - 14.0f) * 0.1f;
    out[cIdx + nIdx * cSize*3 + cSize*2] = mean * ((sqrtdiv - 14.0f) * (sqrtdiv - 14.0f) * 0.01f - 0.1f);
  }
}
__global__
void gPoolChannelsNHWCKernel(const float* in, float* out, int xySize, int cSize, const float* maskSum, int sharedMemElts)
{
  extern __shared__ float poolNHWCShared[];
  float* sumShared = (float*)poolNHWCShared;
  float* maxShared = (float*)poolNHWCShared + sharedMemElts;

  int cId = threadIdx.x;
  int cBlockDim = blockDim.x;
  int xyId = threadIdx.y;
  int xyBlockDim = blockDim.y;

  int cIdx = blockIdx.x * cBlockDim + cId;
  int nIdx = blockIdx.z;
  int sharedIdx = cId + cBlockDim * xyId;
  int xycSize = xySize*cSize;

  sumShared[sharedIdx] = 0;
  maxShared[sharedIdx] = -1.0f;

  if(cIdx < cSize) {
    int xyIdx = xyId;
    while(xyIdx < xySize) {
      float a = in[cIdx + xyIdx * cSize + nIdx * xycSize];
      sumShared[sharedIdx] += a;
      maxShared[sharedIdx] = fmaxf(maxShared[sharedIdx], a);
      xyIdx += xyBlockDim;
    }
  }
  __syncthreads();

  for(int s = xyBlockDim>>1; s > 0; s >>= 1) {
    if(xyId < s) {
      sumShared[sharedIdx] += sumShared[sharedIdx + cBlockDim * s];
      maxShared[sharedIdx] = fmaxf(maxShared[sharedIdx],maxShared[sharedIdx + cBlockDim * s]);
    }
    __syncthreads();
  }
  if(xyId == 0 && cIdx < cSize) {
    float sum = sumShared[sharedIdx];
    float div = maskSum[nIdx];
    float sqrtdiv = sqrt(div);
    float mean = sum/div;

    out[cIdx + nIdx * (cSize*3)] = mean;
    out[cIdx + nIdx * (cSize*3) + cSize] = mean * (sqrtdiv - 14.0f) * 0.1f;
    out[cIdx + nIdx * (cSize*3) + cSize*2] = maxShared[sharedIdx];
  }
}
__global__
void gPoolChannelsNHWCMaskKernel(const float* in, float* out, int xySize, int cSize, const float* mask, const float* maskSum, int sharedMemElts)
{
  extern __shared__ float poolNHWCShared[];
  float* sumShared = (float*)poolNHWCShared;
  float* maxShared = (float*)poolNHWCShared + sharedMemElts;

  int cId = threadIdx.x;
  int cBlockDim = blockDim.x;
  int xyId = threadIdx.y;
  int xyBlockDim = blockDim.y;

  int cIdx = blockIdx.x * cBlockDim + cId;
  int nIdx = blockIdx.z;
  int sharedIdx = cId + cBlockDim * xyId;
  int xycSize = xySize*cSize;

  sumShared[sharedIdx] = 0;
  maxShared[sharedIdx] = -1.0f;

  if(cIdx < cSize) {
    int xyIdx = xyId;
    while(xyIdx < xySize) {
      float a = in[cIdx + xyIdx * cSize + nIdx * xycSize];
      sumShared[sharedIdx] += a;
      // Init to -1.0 above and + mask - 1.0 is because it will effectively make all padded space into -1.0
      // which is lower than the lowest value that any current activation function will produce.
      // so the max over all valid spaces will the same as the mask over all spaces including padding
      maxShared[sharedIdx] = fmaxf(maxShared[sharedIdx], a + (mask[xyIdx + nIdx * xySize] - 1.0f));
      xyIdx += xyBlockDim;
    }
  }
  __syncthreads();

  for(int s = xyBlockDim>>1; s > 0; s >>= 1) {
    if(xyId < s) {
      sumShared[sharedIdx] += sumShared[sharedIdx + cBlockDim * s];
      maxShared[sharedIdx] = fmaxf(maxShared[sharedIdx],maxShared[sharedIdx + cBlockDim * s]);
    }
    __syncthreads();
  }
  if(xyId == 0 && cIdx < cSize) {
    float sum = sumShared[sharedIdx];
    float div = maskSum[nIdx];
    float sqrtdiv = sqrt(div);
    float mean = sum/div;

    out[cIdx + nIdx * (cSize*3)] = mean;
    out[cIdx + nIdx * (cSize*3) + cSize] = mean * (sqrtdiv - 14.0f) * 0.1f;
    out[cIdx + nIdx * (cSize*3) + cSize*2] = maxShared[sharedIdx];
  }
}


void customCudaPoolRowsSumNHWC(const float* in, float* out, int nSize, int xySize, int cSize, float scaleSum, cudaStream_t stream) {
  if(nSize > 65535)
    throw std::runtime_error("customCudaPoolRowsSumNHWC: nSize too large");
  if(cSize > 65535)
    throw std::runtime_error("customCudaPoolRowsSumNHWC: cSize too large");
  checkBufferIndexFitsInt(nSize, xySize, cSize, "customCudaPoolRowsSumNHWC");

  //Use up to two warps worth of threads along the channel dimension, which is the
  //most compact
  int cThreads = 1;
  while(cThreads < 64 && cThreads < cSize/2)
    cThreads *= 2;
  int cBlocks = (cSize + cThreads - 1) / cThreads;

  //Distribute the extra threads to perform parallel reduction along the xy dimension.
  int xyThreads = (targetNumThreads < cThreads) ? 1 : (targetNumThreads / cThreads);

  //We need one shared memory spot per thread
  int sharedMemSize = sizeof(float) * cThreads * xyThreads;

  dim3 grid(cBlocks,1,nSize);
  dim3 threads(cThreads,xyThreads,1);
  sumChannelsNHWCKernel<<<grid,threads,sharedMemSize,stream>>>(in,out,xySize,cSize,scaleSum);
}

void customCudaValueHeadPoolNHWC(const float* in, float* out, int nSize, int xySize, int cSize, const float* maskSum, cudaStream_t stream) {
  if(nSize > 65535)
    throw std::runtime_error("customCudaValueHeadPoolNHWC: nSize too large");
  if(cSize > 65535)
    throw std::runtime_error("customCudaValueHeadPoolNHWC: cSize too large");
  checkBufferIndexFitsInt(nSize, xySize, cSize, "customCudaValueHeadPoolNHWC");

  //Use up to two warps worth of threads along the channel dimension, which is the
  //most compact
  int cThreads = 1;
  while(cThreads < 64 && cThreads < cSize/2)
    cThreads *= 2;
  int cBlocks = (cSize + cThreads - 1) / cThreads;

  //Distribute the extra threads to perform parallel reduction along the xy dimension.
  int xyThreads = (targetNumThreads < cThreads) ? 1 : (targetNumThreads / cThreads);

  //We need one shared memory spot per thread
  int sharedMemSize = sizeof(float) * cThreads * xyThreads;

  dim3 grid(cBlocks,1,nSize);
  dim3 threads(cThreads,xyThreads,1);
  valueHeadPoolChannelsNHWCKernel<<<grid,threads,sharedMemSize,stream>>>(in,out,nSize,xySize,cSize,maskSum);
}

void customCudaPoolRowsGPoolNHWC(const float* in, float* out, int nSize, int xySize, int cSize, const float* mask, const float* maskSum, cudaStream_t stream) {
  if(nSize > 65535)
    throw std::runtime_error("customCudaPoolRowsGPoolNHWC: nSize too large");
  if(cSize > 65535)
    throw std::runtime_error("customCudaPoolRowsGPoolNHWC: cSize too large");
  checkBufferIndexFitsInt(nSize, xySize, cSize, "customCudaPoolRowsGPoolNHWC");

  //Use up to two warps worth of threads along the channel dimension, which is the
  //most compact
  int cThreads = 1;
  while(cThreads < 64 && cThreads < cSize/2)
    cThreads *= 2;
  int cBlocks = (cSize + cThreads - 1) / cThreads;

  //Distribute the extra threads to perform parallel reduction along the xy dimension.
  int xyThreads = (targetNumThreads < cThreads) ? 1 : (targetNumThreads / cThreads);

  //We need one shared memory spot per thread, and then we double it because we need both sum and max.
  //We also make sure it's a power of two to address any alignment concerns.
  int sharedMemElts = 128;
  while(sharedMemElts < cThreads * xyThreads)
    sharedMemElts *= 2;
  int sharedMemSize = sizeof(float) * sharedMemElts * 2;

  dim3 grid(cBlocks,1,nSize);
  dim3 threads(cThreads,xyThreads,1);
  if(mask != NULL)
    gPoolChannelsNHWCMaskKernel<<<grid,threads,sharedMemSize,stream>>>(in,out,xySize,cSize,mask,maskSum,sharedMemElts);
  else
    gPoolChannelsNHWCKernel<<<grid,threads,sharedMemSize,stream>>>(in,out,xySize,cSize,maskSum,sharedMemElts);
}

//--------------------------------------------------------------------------------------------------------------

__global__
void gPoolChannelsNHWCHalfKernel(const half* in, half* out, int xySize, int cSize, const float* maskSum, int sharedMemElts)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  extern __shared__ float poolNHWCShared[];
  float* sumShared = (float*)poolNHWCShared;
  float* maxShared = (float*)poolNHWCShared + sharedMemElts;

  int cId = threadIdx.x;
  int cBlockDim = blockDim.x;
  int xyId = threadIdx.y;
  int xyBlockDim = blockDim.y;

  int cIdx = blockIdx.x * cBlockDim + cId;
  int nIdx = blockIdx.z;
  int sharedIdx = cId + cBlockDim * xyId;
  int xycSize = xySize*cSize;

  sumShared[sharedIdx] = 0;
  maxShared[sharedIdx] = -1.0f;

  if(cIdx < cSize) {
    int xyIdx = xyId;
    while(xyIdx < xySize) {
      float a = __half2float(in[cIdx + xyIdx * cSize + nIdx * xycSize]);
      sumShared[sharedIdx] += a;
      maxShared[sharedIdx] = fmaxf(maxShared[sharedIdx], a);
      xyIdx += xyBlockDim;
    }
  }
  __syncthreads();

  for(int s = xyBlockDim>>1; s > 0; s >>= 1) {
    if(xyId < s) {
      sumShared[sharedIdx] += sumShared[sharedIdx + cBlockDim * s];
      maxShared[sharedIdx] = fmaxf(maxShared[sharedIdx],maxShared[sharedIdx + cBlockDim * s]);
    }
    __syncthreads();
  }
  if(xyId == 0 && cIdx < cSize) {
    float sum = sumShared[sharedIdx];
    float div = maskSum[nIdx];
    float sqrtdiv = sqrt(div);
    float mean = sum/div;

    out[cIdx + nIdx * (cSize*3)] = __float2half(mean);
    out[cIdx + nIdx * (cSize*3) + cSize] = __float2half(mean * (sqrtdiv - 14.0f) * 0.1f);
    out[cIdx + nIdx * (cSize*3) + cSize*2] = __float2half(maxShared[sharedIdx]);
  }
#else
  //Do nothing, FP16 not supported
#endif
}
__global__
void gPoolChannelsNHWCHalfMaskKernel(const half* in, half* out, int xySize, int cSize, const half* mask, const float* maskSum, int sharedMemElts)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  extern __shared__ float poolNHWCShared[];
  float* sumShared = (float*)poolNHWCShared;
  float* maxShared = (float*)poolNHWCShared + sharedMemElts;

  int cId = threadIdx.x;
  int cBlockDim = blockDim.x;
  int xyId = threadIdx.y;
  int xyBlockDim = blockDim.y;

  int cIdx = blockIdx.x * cBlockDim + cId;
  int nIdx = blockIdx.z;
  int sharedIdx = cId + cBlockDim * xyId;
  int xycSize = xySize*cSize;

  sumShared[sharedIdx] = 0;
  maxShared[sharedIdx] = -1.0f;

  if(cIdx < cSize) {
    int xyIdx = xyId;
    while(xyIdx < xySize) {
      float a = __half2float(in[cIdx + xyIdx * cSize + nIdx * xycSize]);
      sumShared[sharedIdx] += a;
      // Init to -1.0 above and + mask - 1.0 is because it will effectively make all padded space into -1.0
      // which is lower than the lowest value that any current activation function will produce.
      // so the max over all valid spaces will the same as the mask over all spaces including padding
      maxShared[sharedIdx] = fmaxf(maxShared[sharedIdx], a + (__half2float(mask[xyIdx + nIdx * xySize]) - 1.0f));
      xyIdx += xyBlockDim;
    }
  }
  __syncthreads();

  for(int s = xyBlockDim>>1; s > 0; s >>= 1) {
    if(xyId < s) {
      sumShared[sharedIdx] += sumShared[sharedIdx + cBlockDim * s];
      maxShared[sharedIdx] = fmaxf(maxShared[sharedIdx],maxShared[sharedIdx + cBlockDim * s]);
    }
    __syncthreads();
  }
  if(xyId == 0 && cIdx < cSize) {
    float sum = sumShared[sharedIdx];
    float div = maskSum[nIdx];
    float sqrtdiv = sqrt(div);
    float mean = sum/div;

    out[cIdx + nIdx * (cSize*3)] = __float2half(mean);
    out[cIdx + nIdx * (cSize*3) + cSize] = __float2half(mean * (sqrtdiv - 14.0f) * 0.1f);
    out[cIdx + nIdx * (cSize*3) + cSize*2] = __float2half(maxShared[sharedIdx]);
  }
#else
  //Do nothing, FP16 not supported
#endif
}

void customCudaPoolRowsGPoolNHWC(const half* in, half* out, int nSize, int xySize, int cSize, const half* mask, const float* maskSum, cudaStream_t stream) {
  if(nSize > 65535)
    throw std::runtime_error("customCudaPoolRowsGPoolNHWC: nSize too large");
  if(cSize > 65535)
    throw std::runtime_error("customCudaPoolRowsGPoolNHWC: cSize too large");
  checkBufferIndexFitsInt(nSize, xySize, cSize, "customCudaPoolRowsGPoolNHWC");

  //Use up to two warps worth of threads along the channel dimension, which is the
  //most compact
  int cThreads = 1;
  while(cThreads < 64 && cThreads < cSize/2)
    cThreads *= 2;
  int cBlocks = (cSize + cThreads - 1) / cThreads;

  //Distribute the extra threads to perform parallel reduction along the xy dimension.
  int xyThreads = (targetNumThreads < cThreads) ? 1 : (targetNumThreads / cThreads);

  //We need one shared memory spot per thread, and then we double it because we need both sum and max.
  //We also make sure it's a power of two to address any alignment concerns.
  int sharedMemElts = 128;
  while(sharedMemElts < cThreads * xyThreads)
    sharedMemElts *= 2;
  int sharedMemSize = sizeof(float) * sharedMemElts * 2;

  dim3 grid(cBlocks,1,nSize);
  dim3 threads(cThreads,xyThreads,1);
  if(mask != NULL)
    gPoolChannelsNHWCHalfMaskKernel<<<grid,threads,sharedMemSize,stream>>>(in,out,xySize,cSize,mask,maskSum,sharedMemElts);
  else
    gPoolChannelsNHWCHalfKernel<<<grid,threads,sharedMemSize,stream>>>(in,out,xySize,cSize,maskSum,sharedMemElts);
}


//--------------------------------------------------------------------------------------------------------------

__global__
void copyToHalfKernel(const float *in, half* out, int n)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if(idx < n) {
    out[idx] = __float2half(in[idx]);
  }
}
__global__
void copyFromHalfKernel(const half *in, float* out, int n)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if(idx < n) {
    out[idx] = __half2float(in[idx]);
  }
}

void customCudaCopyToHalf(const float* in, half* out, int n, cudaStream_t stream) {
  int blockSize = targetNumThreads;
  int numBlocks = (n+blockSize-1)/blockSize;
  copyToHalfKernel<<<numBlocks, blockSize, 0, stream>>>(in,out,n);
}
void customCudaCopyFromHalf(const half* in, float* out, int n, cudaStream_t stream) {
  int blockSize = targetNumThreads;
  int numBlocks = (n+blockSize-1)/blockSize;
  copyFromHalfKernel<<<numBlocks, blockSize, 0, stream>>>(in,out,n);
}

//--------------------------------------------------------------------------------------------------------------


__global__
void addTensorInplaceHalfKernel(half *buf, const half* biases, int nSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if(idx < nSize) {
    buf[idx] = __hadd(buf[idx],biases[idx]);
  }
#else
  //Do nothing, FP16 not supported
#endif
}
void customCudaAddTensorInplace(half* buf, const half* biases, int nSize, cudaStream_t stream) {
  int blockSize = targetNumThreads;
  int numBlocks = (nSize+blockSize-1)/blockSize;
  addTensorInplaceHalfKernel<<<numBlocks, blockSize, 0, stream>>>(buf,biases,nSize);
}

__global__
void addTensorInplaceKernel(float *buf, const float* biases, int nSize)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if(idx < nSize) {
    buf[idx] += biases[idx];
  }
}
void customCudaAddTensorInplace(float* buf, const float* biases, int nSize, cudaStream_t stream) {
  int blockSize = targetNumThreads;
  int numBlocks = (nSize+blockSize-1)/blockSize;
  addTensorInplaceKernel<<<numBlocks, blockSize, 0, stream>>>(buf,biases,nSize);
}

#ifdef KATAGO_GPU_HIP
//--------------------------------------------------------------------------------------------------------------
// ROCm-only: batched 2D transpose between NCHW and NHWC layouts.
//
// cuDNN convolutions accept different layouts for the input and output tensors, so the CUDA
// backend can feed its NCHW-laid-out input buffer directly to an NHWC-mode initial convolution.
// MIOpen requires all tensors of a convolution to share one layout, so the ROCm backend instead
// converts the uploaded input tensor on-device to the model's layout before the initial
// convolution when the two differ. Only the initial convolution's input ever needs this.
//
// out[n][b][a] = in[n][a][b]. For NCHW->NHWC call with (a=C, b=HW), for NHWC->NCHW with (a=HW, b=C).
// Besides the input planes, this also transposes the output of a conv re-expressed as NCHW (see
// ConvLayer::useNchwFallback), e.g. a 512-channel trunk, so it is tiled through shared memory to
// keep both the reads and the writes coalesced: one 32x32 tile per block, 32x8 threads.

template<typename T>
__global__
void batchedTranspose2DKernel(const T* in, T* out, int aSize, int bSize)
{
  __shared__ T tile[32][33];
  const int b0 = blockIdx.x * 32;
  const int a0 = blockIdx.y * 32;
  const int n = blockIdx.z;
  const T* inN = in + (size_t)n * aSize * bSize;
  T* outN = out + (size_t)n * aSize * bSize;
  for(int i = threadIdx.y; i < 32; i += 8) {
    int a = a0 + i;
    int b = b0 + threadIdx.x;
    if(a < aSize && b < bSize)
      tile[i][threadIdx.x] = inN[(size_t)a * bSize + b];
  }
  __syncthreads();
  for(int i = threadIdx.y; i < 32; i += 8) {
    int b = b0 + i;
    int a = a0 + threadIdx.x;
    if(a < aSize && b < bSize)
      outN[(size_t)b * aSize + a] = tile[threadIdx.x][i];
  }
}

template<typename T>
static void applyBatchedTranspose2D(const T* in, T* out, int nSize, int aSize, int bSize, const char* name, cudaStream_t stream) {
  checkBufferIndexFitsInt(nSize, aSize, bSize, name);
  if(nSize > 65535 || (aSize + 31) / 32 > 65535)
    throw std::runtime_error(std::string(name) + ": dimension exceeds the grid y/z size limit");
  dim3 grid((bSize + 31) / 32, (aSize + 31) / 32, nSize);
  dim3 threads(32, 8);
  batchedTranspose2DKernel<<<grid, threads, 0, stream>>>(in, out, aSize, bSize);
}

void customCudaCopyNCHWtoNHWC(const float* in, float* out, int nSize, int cSize, int xySize, cudaStream_t stream) {
  applyBatchedTranspose2D(in, out, nSize, cSize, xySize, "customCudaCopyNCHWtoNHWC", stream);
}
void customCudaCopyNCHWtoNHWC(const half* in, half* out, int nSize, int cSize, int xySize, cudaStream_t stream) {
  applyBatchedTranspose2D(in, out, nSize, cSize, xySize, "customCudaCopyNCHWtoNHWC", stream);
}
void customCudaCopyNHWCtoNCHW(const float* in, float* out, int nSize, int cSize, int xySize, cudaStream_t stream) {
  applyBatchedTranspose2D(in, out, nSize, xySize, cSize, "customCudaCopyNHWCtoNCHW", stream);
}
void customCudaCopyNHWCtoNCHW(const half* in, half* out, int nSize, int cSize, int xySize, cudaStream_t stream) {
  applyBatchedTranspose2D(in, out, nSize, xySize, cSize, "customCudaCopyNHWCtoNCHW", stream);
}

#endif  // KATAGO_GPU_HIP

//--------------------------------------------------------------------------------------------------------------
// Whether the half-precision kernel bodies in this file were compiled with real implementations.
// On ROCm, KATAGO_GPU_SUPPORTS_FP16 comes from the build system uniformly for all target archs
// (see the file header comment), so if it is absent every half kernel above is an empty stub.
// On CUDA this is always true: KATAGO_GPU_SUPPORTS_FP16 is evaluated per-arch from __CUDA_ARCH__
// during nvcc's device compilation passes (and is undefined during the host pass, so it cannot
// be tested here), and the backend separately refuses FP16 at runtime on pre-5.3 compute
// capability devices before any half kernel could run.

bool customCudaFp16KernelsCompiled() {
#ifdef KATAGO_GPU_CUDA
  return true;
#elif defined(KATAGO_GPU_SUPPORTS_FP16)
  return true;
#else
  return false;
#endif
}

//--------------------------------------------------------------------------------------------------------------


__global__
void addCBiasInplaceNCKernel(float *buf, const float* biases, int nSize, int cSize)
{
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int nIdx = blockIdx.y * blockDim.y + threadIdx.y;
  if(cIdx < cSize && nIdx < nSize) {
    int idx = nIdx * cSize + cIdx;
    buf[idx] = buf[idx] + biases[cIdx];
  }
}
__global__
void addCBiasInplaceNCHalfKernel(half *buf, const half* biases, int nSize, int cSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int nIdx = blockIdx.y * blockDim.y + threadIdx.y;
  if(cIdx < cSize && nIdx < nSize) {
    int idx = nIdx * cSize + cIdx;
    buf[idx] = __hadd(buf[idx],biases[cIdx]);
  }
#else
  //Do nothing, FP16 not supported
#endif
}

__global__
void addCBiasInplaceNCKernelRelu(float *buf, const float* biases, int nSize, int cSize)
{
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int nIdx = blockIdx.y * blockDim.y + threadIdx.y;
  if(cIdx < cSize && nIdx < nSize) {
    int idx = nIdx * cSize + cIdx;
    buf[idx] = fmaxf(buf[idx] + biases[cIdx],0.0f);
  }
}
__global__
void addCBiasInplaceNCHalfKernelRelu(half *buf, const half* biases, int nSize, int cSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int nIdx = blockIdx.y * blockDim.y + threadIdx.y;
  if(cIdx < cSize && nIdx < nSize) {
    int idx = nIdx * cSize + cIdx;
    const half halfzero = __float2half(0.0f);
    half a = __hadd(buf[idx],biases[cIdx]);
    buf[idx] = __hgt(a,halfzero) ? a : halfzero;
  }
#else
  //Do nothing, FP16 not supported
#endif
}

__global__
void addCBiasInplaceNCKernelMish(float *buf, const float* biases, int nSize, int cSize)
{
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int nIdx = blockIdx.y * blockDim.y + threadIdx.y;
  if(cIdx < cSize && nIdx < nSize) {
    int idx = nIdx * cSize + cIdx;
    buf[idx] = mishf(buf[idx] + biases[cIdx]);
  }
}
__global__
void addCBiasInplaceNCHalfKernelMish(half *buf, const half* biases, int nSize, int cSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int nIdx = blockIdx.y * blockDim.y + threadIdx.y;
  if(cIdx < cSize && nIdx < nSize) {
    int idx = nIdx * cSize + cIdx;
    half a = __hadd(buf[idx],biases[cIdx]);
    buf[idx] = mishh(a);
  }
#else
  //Do nothing, FP16 not supported
#endif
}
__global__
void addCBiasInplaceNCKernelMishScale8(float *buf, const float* biases, int nSize, int cSize)
{
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int nIdx = blockIdx.y * blockDim.y + threadIdx.y;
  if(cIdx < cSize && nIdx < nSize) {
    int idx = nIdx * cSize + cIdx;
    buf[idx] = mishf_scale8(buf[idx] + biases[cIdx]);
  }
}
__global__
void addCBiasInplaceNCHalfKernelMishScale8(half *buf, const half* biases, int nSize, int cSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int nIdx = blockIdx.y * blockDim.y + threadIdx.y;
  if(cIdx < cSize && nIdx < nSize) {
    int idx = nIdx * cSize + cIdx;
    half a = __hadd(buf[idx],biases[cIdx]);
    buf[idx] = mishh_scale8(a);
  }
#else
  //Do nothing, FP16 not supported
#endif
}
__global__
void addCBiasInplaceNCKernelSilu(float *buf, const float* biases, int nSize, int cSize)
{
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int nIdx = blockIdx.y * blockDim.y + threadIdx.y;
  if(cIdx < cSize && nIdx < nSize) {
    int idx = nIdx * cSize + cIdx;
    buf[idx] = siluf(buf[idx] + biases[cIdx]);
  }
}
__global__
void addCBiasInplaceNCHalfKernelSilu(half *buf, const half* biases, int nSize, int cSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int nIdx = blockIdx.y * blockDim.y + threadIdx.y;
  if(cIdx < cSize && nIdx < nSize) {
    int idx = nIdx * cSize + cIdx;
    half a = __hadd(buf[idx],biases[cIdx]);
    buf[idx] = siluh(a);
  }
#else
  //Do nothing, FP16 not supported
#endif
}

static void sharedAddCBiasInplaceNC(void* buf, const void* biases, int nSize, int cSize, bool isHalf, int activation, cudaStream_t stream) {
  int cThreads;
  int cBlocks;
  int nThreads;
  int nBlocks;
  splitThreadsAcrossDim01(cSize, nSize, cThreads, cBlocks, nThreads, nBlocks);

  if(nBlocks > 65535)
    throw std::runtime_error("customCudaAddCBiasInplaceNC: nSize too large given cSize");

  dim3 grid(cBlocks,nBlocks,1);
  dim3 threads(cThreads,nThreads,1);

  if(activation == ACTIVATION_IDENTITY) {
    if(isHalf)
      addCBiasInplaceNCHalfKernel<<<grid,threads,0,stream>>>((half*)buf,(const half*)biases,nSize,cSize);
    else
      addCBiasInplaceNCKernel<<<grid,threads,0,stream>>>((float*)buf,(const float*)biases,nSize,cSize);
  }
  else if(activation == ACTIVATION_RELU) {
    if(isHalf)
      addCBiasInplaceNCHalfKernelRelu<<<grid,threads,0,stream>>>((half*)buf,(const half*)biases,nSize,cSize);
    else
      addCBiasInplaceNCKernelRelu<<<grid,threads,0,stream>>>((float*)buf,(const float*)biases,nSize,cSize);
  }
  else if(activation == ACTIVATION_MISH) {
    if(isHalf)
      addCBiasInplaceNCHalfKernelMish<<<grid,threads,0,stream>>>((half*)buf,(const half*)biases,nSize,cSize);
    else
      addCBiasInplaceNCKernelMish<<<grid,threads,0,stream>>>((float*)buf,(const float*)biases,nSize,cSize);
  }
  else if(activation == ACTIVATION_SILU) {
    if(isHalf)
      addCBiasInplaceNCHalfKernelSilu<<<grid,threads,0,stream>>>((half*)buf,(const half*)biases,nSize,cSize);
    else
      addCBiasInplaceNCKernelSilu<<<grid,threads,0,stream>>>((float*)buf,(const float*)biases,nSize,cSize);
  }
  else if(activation == ACTIVATION_MISH_SCALE8) {
    if(isHalf)
      addCBiasInplaceNCHalfKernelMishScale8<<<grid,threads,0,stream>>>((half*)buf,(const half*)biases,nSize,cSize);
    else
      addCBiasInplaceNCKernelMishScale8<<<grid,threads,0,stream>>>((float*)buf,(const float*)biases,nSize,cSize);
  }
  else {
    throw std::runtime_error("customCudaAddCBiasInplaceNC: unsupported activation");
  }
}

void customCudaAddCBiasInplaceNC(float* buf, const float* biases, int nSize, int cSize, int activation, cudaStream_t stream) {
  sharedAddCBiasInplaceNC(buf,biases,nSize,cSize,false,activation,stream);
}
void customCudaAddCBiasInplaceNC(half* buf, const half* biases, int nSize, int cSize, int activation, cudaStream_t stream) {
  sharedAddCBiasInplaceNC(buf,biases,nSize,cSize,true,activation,stream);
}

//--------------------------------------------------------------------------------------------------------------

__global__
void addNCBiasInplaceNCHWKernel(float *buf, const float* biases, int cSize, int sSize)
{
  int sIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int cIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int ncIdx = nIdx * cSize + cIdx;
    int idx = ncIdx * sSize + sIdx;
    buf[idx] = buf[idx] + biases[ncIdx];
  }
}
__global__
void addNCBiasInplaceNCHWHalfKernel(half *buf, const half* biases, int cSize, int sSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int sIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int cIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int ncIdx = nIdx * cSize + cIdx;
    int idx = ncIdx * sSize + sIdx;
    buf[idx] = __hadd(buf[idx],biases[ncIdx]);
  }
#else
  //Do nothing, FP16 not supported
#endif
}

static void sharedAddNCBiasInplaceNCHW(void *buf, const void* biases, int nSize, int cSize, int xySize, bool isHalf, cudaStream_t stream) {
  if(nSize > 65535)
    throw std::runtime_error("customCudaAddNCBiasInplaceNCHW: nSize too large");
  if(cSize > 65535)
    throw std::runtime_error("customCudaAddNCBiasInplaceNCHW: cSize too large");
  checkBufferIndexFitsInt(nSize, cSize, xySize, "customCudaAddNCBiasInplaceNCHW");

  int sSize = xySize;
  int sThreads;
  int sBlocks;
  int cThreads;
  int cBlocks;
  splitThreadsAcrossDim01(sSize, cSize, sThreads, sBlocks, cThreads, cBlocks);

  dim3 grid(sBlocks,cBlocks,nSize);
  dim3 threads(sThreads,cThreads,1);
  if(isHalf)
    addNCBiasInplaceNCHWHalfKernel<<<grid,threads,0,stream>>>((half*)buf,(const half*)biases,cSize,sSize);
  else
    addNCBiasInplaceNCHWKernel<<<grid,threads,0,stream>>>((float*)buf,(const float*)biases,cSize,sSize);
}

void customCudaAddNCBiasInplaceNCHW(float *buf, const float* biases, int nSize, int cSize, int xySize, cudaStream_t stream) {
  sharedAddNCBiasInplaceNCHW(buf,biases,nSize,cSize,xySize,false,stream);
}
void customCudaAddNCBiasInplaceNCHW(half *buf, const half* biases, int nSize, int cSize, int xySize, cudaStream_t stream) {
  sharedAddNCBiasInplaceNCHW(buf,biases,nSize,cSize,xySize,true,stream);
}

//--------------------------------------------------------------------------------------------------------------

__global__
void addNCBiasInplaceNHWCKernel(float *buf, const float* biases, int sSize, int cSize)
{
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int sIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int ncIdx = nIdx * cSize + cIdx;
    int idx = (nIdx * sSize + sIdx) * cSize + cIdx;
    buf[idx] = buf[idx] + biases[ncIdx];
  }
}
__global__
void addNCBiasInplaceNHWCHalfKernel(half *buf, const half* biases, int sSize, int cSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int sIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int ncIdx = nIdx * cSize + cIdx;
    int idx = (nIdx * sSize + sIdx) * cSize + cIdx;
    buf[idx] = __hadd(buf[idx],biases[ncIdx]);
  }
#else
  //Do nothing, FP16 not supported
#endif
}

static void sharedAddNCBiasInplaceNHWC(void *buf, const void* biases, int nSize, int xySize, int cSize, bool isHalf, cudaStream_t stream) {
  if(nSize > 65535)
    throw std::runtime_error("customCudaAddNCBiasInplaceNHWC: nSize too large");
  if(xySize > 65535)
    throw std::runtime_error("customCudaAddNCBiasInplaceNHWC: xySize too large");
  checkBufferIndexFitsInt(nSize, xySize, cSize, "customCudaAddNCBiasInplaceNHWC");

  int sSize = xySize;
  int cThreads;
  int cBlocks;
  int sThreads;
  int sBlocks;
  splitThreadsAcrossDim01(cSize, sSize, cThreads, cBlocks, sThreads, sBlocks);

  dim3 grid(cBlocks,sBlocks,nSize);
  dim3 threads(cThreads,sThreads,1);
  if(isHalf)
    addNCBiasInplaceNHWCHalfKernel<<<grid,threads,0,stream>>>((half*)buf,(const half*)biases,sSize,cSize);
  else
    addNCBiasInplaceNHWCKernel<<<grid,threads,0,stream>>>((float*)buf,(const float*)biases,sSize,cSize);
}

void customCudaAddNCBiasInplaceNHWC(float *buf, const float* biases, int nSize, int xySize, int cSize, cudaStream_t stream) {
  sharedAddNCBiasInplaceNHWC(buf,biases,nSize,xySize,cSize,false,stream);
}
void customCudaAddNCBiasInplaceNHWC(half *buf, const half* biases, int nSize, int xySize, int cSize, cudaStream_t stream) {
  sharedAddNCBiasInplaceNHWC(buf,biases,nSize,xySize,cSize,true,stream);
}

//--------------------------------------------------------------------------------------------------------------

__global__
void applyCScaleBiasNCHWKernel(const float *in, float* out, const float* scale, const float* biases, int cSize, int sSize)
{
  int sIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int cIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * cSize + cIdx) * sSize + sIdx;
    out[idx] = in[idx] * scale[cIdx] + biases[cIdx];
  }
}
__global__
void applyCScaleBiasNCHWReluKernel(const float *in, float* out, const float* scale, const float* biases, int cSize, int sSize)
{
  int sIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int cIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * cSize + cIdx) * sSize + sIdx;
    out[idx] = fmaxf(in[idx] * scale[cIdx] + biases[cIdx],0.0f);
  }
}
__global__
void applyCScaleBiasNCHWMishKernel(const float *in, float* out, const float* scale, const float* biases, int cSize, int sSize)
{
  int sIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int cIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * cSize + cIdx) * sSize + sIdx;
    out[idx] = mishf(in[idx] * scale[cIdx] + biases[cIdx]);
  }
}
__global__
void applyCScaleBiasNCHWMishScale8Kernel(const float *in, float* out, const float* scale, const float* biases, int cSize, int sSize)
{
  int sIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int cIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * cSize + cIdx) * sSize + sIdx;
    out[idx] = mishf_scale8(in[idx] * scale[cIdx] + biases[cIdx]);
  }
}
__global__
void applyCScaleBiasNCHWSiluKernel(const float *in, float* out, const float* scale, const float* biases, int cSize, int sSize)
{
  int sIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int cIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * cSize + cIdx) * sSize + sIdx;
    out[idx] = siluf(in[idx] * scale[cIdx] + biases[cIdx]);
  }
}
__global__
void applyCScaleBiasNCHWMaskKernel(const float *in, float* out, const float* scale, const float* biases, const float* mask, int cSize, int sSize)
{
  int sIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int cIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * cSize + cIdx) * sSize + sIdx;
    out[idx] = (in[idx] * scale[cIdx] + biases[cIdx]) * mask[nIdx*sSize+sIdx];
  }
}
__global__
void applyCScaleBiasNCHWReluMaskKernel(const float *in, float* out, const float* scale, const float* biases, const float* mask, int cSize, int sSize)
{
  int sIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int cIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * cSize + cIdx) * sSize + sIdx;
    out[idx] = fmaxf(in[idx] * scale[cIdx] + biases[cIdx],0.0f) * mask[nIdx*sSize+sIdx];
  }
}
__global__
void applyCScaleBiasNCHWMishMaskKernel(const float *in, float* out, const float* scale, const float* biases, const float* mask, int cSize, int sSize)
{
  int sIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int cIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * cSize + cIdx) * sSize + sIdx;
    out[idx] = mishf(in[idx] * scale[cIdx] + biases[cIdx]) * mask[nIdx*sSize+sIdx];
  }
}
__global__
void applyCScaleBiasNCHWMishScale8MaskKernel(const float *in, float* out, const float* scale, const float* biases, const float* mask, int cSize, int sSize)
{
  int sIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int cIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * cSize + cIdx) * sSize + sIdx;
    out[idx] = mishf_scale8(in[idx] * scale[cIdx] + biases[cIdx]) * mask[nIdx*sSize+sIdx];
  }
}
__global__
void applyCScaleBiasNCHWSiluMaskKernel(const float *in, float* out, const float* scale, const float* biases, const float* mask, int cSize, int sSize)
{
  int sIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int cIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * cSize + cIdx) * sSize + sIdx;
    out[idx] = siluf(in[idx] * scale[cIdx] + biases[cIdx]) * mask[nIdx*sSize+sIdx];
  }
}
__global__
void applyCScaleBiasNCHWHalfKernel(const half *in, half* out, const half* scale, const half* biases, int cSize, int sSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int sIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int cIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * cSize + cIdx) * sSize + sIdx;
    out[idx] = __hfma(in[idx],scale[cIdx],biases[cIdx]);
  }
#else
  //Do nothing, FP16 not supported
#endif
}
__global__
void applyCScaleBiasNCHWReluHalfKernel(const half *in, half* out, const half* scale, const half* biases, int cSize, int sSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int sIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int cIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * cSize + cIdx) * sSize + sIdx;
    half a = __hfma(in[idx],scale[cIdx],biases[cIdx]);
    const half halfzero = __float2half(0.0f);
    out[idx] = __hgt(a,halfzero) ? a : halfzero;
  }
#else
  //Do nothing, FP16 not supported
#endif
}
__global__
void applyCScaleBiasNCHWMishHalfKernel(const half *in, half* out, const half* scale, const half* biases, int cSize, int sSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int sIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int cIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * cSize + cIdx) * sSize + sIdx;
    half a = __hfma(in[idx],scale[cIdx],biases[cIdx]);
    out[idx] = mishh(a);
  }
#else
  //Do nothing, FP16 not supported
#endif
}
__global__
void applyCScaleBiasNCHWMishScale8HalfKernel(const half *in, half* out, const half* scale, const half* biases, int cSize, int sSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int sIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int cIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * cSize + cIdx) * sSize + sIdx;
    half a = __hfma(in[idx],scale[cIdx],biases[cIdx]);
    out[idx] = mishh_scale8(a);
  }
#else
  //Do nothing, FP16 not supported
#endif
}
__global__
void applyCScaleBiasNCHWSiluHalfKernel(const half *in, half* out, const half* scale, const half* biases, int cSize, int sSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int sIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int cIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * cSize + cIdx) * sSize + sIdx;
    half a = __hfma(in[idx],scale[cIdx],biases[cIdx]);
    out[idx] = siluh(a);
  }
#else
  //Do nothing, FP16 not supported
#endif
}
__global__
void applyCScaleBiasNCHWMaskHalfKernel(const half *in, half* out, const half* scale, const half* biases, const half* mask, int cSize, int sSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int sIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int cIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * cSize + cIdx) * sSize + sIdx;
    out[idx] = __hmul(__hfma(in[idx],scale[cIdx],biases[cIdx]),mask[nIdx*sSize+sIdx]);
  }
#else
  //Do nothing, FP16 not supported
#endif
}
__global__
void applyCScaleBiasNCHWReluMaskHalfKernel(const half *in, half* out, const half* scale, const half* biases, const half* mask, int cSize, int sSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int sIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int cIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * cSize + cIdx) * sSize + sIdx;
    half a = __hmul(__hfma(in[idx],scale[cIdx],biases[cIdx]),mask[nIdx*sSize+sIdx]);
    const half halfzero = __float2half(0.0f);
    out[idx] = __hgt(a,halfzero) ? a : halfzero;
  }
#else
  //Do nothing, FP16 not supported
#endif
}
__global__
void applyCScaleBiasNCHWMishMaskHalfKernel(const half *in, half* out, const half* scale, const half* biases, const half* mask, int cSize, int sSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int sIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int cIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * cSize + cIdx) * sSize + sIdx;
    half a = __hmul(__hfma(in[idx],scale[cIdx],biases[cIdx]),mask[nIdx*sSize+sIdx]);
    out[idx] = mishh(a);
  }
#else
  //Do nothing, FP16 not supported
#endif
}
__global__
void applyCScaleBiasNCHWMishScale8MaskHalfKernel(const half *in, half* out, const half* scale, const half* biases, const half* mask, int cSize, int sSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int sIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int cIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * cSize + cIdx) * sSize + sIdx;
    half a = __hmul(__hfma(in[idx],scale[cIdx],biases[cIdx]),mask[nIdx*sSize+sIdx]);
    out[idx] = mishh_scale8(a);
  }
#else
  //Do nothing, FP16 not supported
#endif
}
__global__
void applyCScaleBiasNCHWSiluMaskHalfKernel(const half *in, half* out, const half* scale, const half* biases, const half* mask, int cSize, int sSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int sIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int cIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * cSize + cIdx) * sSize + sIdx;
    half a = __hmul(__hfma(in[idx],scale[cIdx],biases[cIdx]),mask[nIdx*sSize+sIdx]);
    out[idx] = siluh(a);
  }
#else
  //Do nothing, FP16 not supported
#endif
}

static void sharedApplyCScaleBiasNCHW(const void* in, void* out, const void* scale, const void* biases, const void* mask, int nSize, int cSize, int xySize, bool isHalf, int activation, cudaStream_t stream) {
  if(nSize > 65535)
    throw std::runtime_error("customCudaApplyCScaleBiasNCHW: nSize too large");
  if(cSize > 65535)
    throw std::runtime_error("customCudaApplyCScaleBiasNCHW: cSize too large");
  checkBufferIndexFitsInt(nSize, cSize, xySize, "customCudaApplyCScaleBiasNCHW");

  int sSize = xySize;
  int sThreads;
  int sBlocks;
  int cThreads;
  int cBlocks;
  splitThreadsAcrossDim01(sSize, cSize, sThreads, sBlocks, cThreads, cBlocks);

  dim3 grid(sBlocks,cBlocks,nSize);
  dim3 threads(sThreads,cThreads,1);
  if(mask == NULL) {
    if(activation == ACTIVATION_IDENTITY) {
      if(isHalf)
        applyCScaleBiasNCHWHalfKernel<<<grid,threads,0,stream>>>((const half*)in,(half*)out,(const half*)scale,(const half*)biases,cSize,sSize);
      else
        applyCScaleBiasNCHWKernel<<<grid,threads,0,stream>>>((const float*)in,(float*)out,(const float*)scale,(const float*)biases,cSize,sSize);
    }
    else if(activation == ACTIVATION_RELU) {
      if(isHalf)
        applyCScaleBiasNCHWReluHalfKernel<<<grid,threads,0,stream>>>((const half*)in,(half*)out,(const half*)scale,(const half*)biases,cSize,sSize);
      else
        applyCScaleBiasNCHWReluKernel<<<grid,threads,0,stream>>>((const float*)in,(float*)out,(const float*)scale,(const float*)biases,cSize,sSize);
    }
    else if(activation == ACTIVATION_MISH) {
      if(isHalf)
        applyCScaleBiasNCHWMishHalfKernel<<<grid,threads,0,stream>>>((const half*)in,(half*)out,(const half*)scale,(const half*)biases,cSize,sSize);
      else
        applyCScaleBiasNCHWMishKernel<<<grid,threads,0,stream>>>((const float*)in,(float*)out,(const float*)scale,(const float*)biases,cSize,sSize);
    }
    else if(activation == ACTIVATION_SILU) {
      if(isHalf)
        applyCScaleBiasNCHWSiluHalfKernel<<<grid,threads,0,stream>>>((const half*)in,(half*)out,(const half*)scale,(const half*)biases,cSize,sSize);
      else
        applyCScaleBiasNCHWSiluKernel<<<grid,threads,0,stream>>>((const float*)in,(float*)out,(const float*)scale,(const float*)biases,cSize,sSize);
    }
    else if(activation == ACTIVATION_MISH_SCALE8) {
      if(isHalf)
        applyCScaleBiasNCHWMishScale8HalfKernel<<<grid,threads,0,stream>>>((const half*)in,(half*)out,(const half*)scale,(const half*)biases,cSize,sSize);
      else
        applyCScaleBiasNCHWMishScale8Kernel<<<grid,threads,0,stream>>>((const float*)in,(float*)out,(const float*)scale,(const float*)biases,cSize,sSize);
    }
    else {
      throw std::runtime_error("customCudaApplyCScaleBiasNCHW: unsupported activation");
    }
  }
  else {
    if(activation == ACTIVATION_IDENTITY) {
      if(isHalf)
        applyCScaleBiasNCHWMaskHalfKernel<<<grid,threads,0,stream>>>((const half*)in,(half*)out,(const half*)scale,(const half*)biases,(const half*)mask,cSize,sSize);
      else
        applyCScaleBiasNCHWMaskKernel<<<grid,threads,0,stream>>>((const float*)in,(float*)out,(const float*)scale,(const float*)biases,(const float*)mask,cSize,sSize);
    }
    else if(activation == ACTIVATION_RELU) {
      if(isHalf)
        applyCScaleBiasNCHWReluMaskHalfKernel<<<grid,threads,0,stream>>>((const half*)in,(half*)out,(const half*)scale,(const half*)biases,(const half*)mask,cSize,sSize);
      else
        applyCScaleBiasNCHWReluMaskKernel<<<grid,threads,0,stream>>>((const float*)in,(float*)out,(const float*)scale,(const float*)biases,(const float*)mask,cSize,sSize);
    }
    else if(activation == ACTIVATION_MISH) {
      if(isHalf)
        applyCScaleBiasNCHWMishMaskHalfKernel<<<grid,threads,0,stream>>>((const half*)in,(half*)out,(const half*)scale,(const half*)biases,(const half*)mask,cSize,sSize);
      else
        applyCScaleBiasNCHWMishMaskKernel<<<grid,threads,0,stream>>>((const float*)in,(float*)out,(const float*)scale,(const float*)biases,(const float*)mask,cSize,sSize);
    }
    else if(activation == ACTIVATION_SILU) {
      if(isHalf)
        applyCScaleBiasNCHWSiluMaskHalfKernel<<<grid,threads,0,stream>>>((const half*)in,(half*)out,(const half*)scale,(const half*)biases,(const half*)mask,cSize,sSize);
      else
        applyCScaleBiasNCHWSiluMaskKernel<<<grid,threads,0,stream>>>((const float*)in,(float*)out,(const float*)scale,(const float*)biases,(const float*)mask,cSize,sSize);
    }
    else if(activation == ACTIVATION_MISH_SCALE8) {
      if(isHalf)
        applyCScaleBiasNCHWMishScale8MaskHalfKernel<<<grid,threads,0,stream>>>((const half*)in,(half*)out,(const half*)scale,(const half*)biases,(const half*)mask,cSize,sSize);
      else
        applyCScaleBiasNCHWMishScale8MaskKernel<<<grid,threads,0,stream>>>((const float*)in,(float*)out,(const float*)scale,(const float*)biases,(const float*)mask,cSize,sSize);
    }
    else {
      throw std::runtime_error("customCudaApplyCScaleBiasNCHW: unsupported activation");
    }
  }
}

void customCudaApplyCScaleBiasNCHW(const float* in, float* out, const float* scale, const float* biases, const float* mask, int nSize, int cSize, int xySize, int activation, cudaStream_t stream) {
  sharedApplyCScaleBiasNCHW(in,out,scale,biases,mask,nSize,cSize,xySize,false,activation,stream);
}
void customCudaApplyCScaleBiasNCHW(const half* in, half* out, const half* scale, const half* biases, const half* mask, int nSize, int cSize, int xySize, int activation, cudaStream_t stream) {
  sharedApplyCScaleBiasNCHW(in,out,scale,biases,mask,nSize,cSize,xySize,true,activation,stream);
}


//--------------------------------------------------------------------------------------------------------------

__global__
void applyCScaleBiasNHWCKernel(const float* in, float* out, const float* scale, const float* biases, int sSize, int cSize)
{
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int sIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * sSize + sIdx) * cSize + cIdx;
    out[idx] = in[idx] * scale[cIdx] + biases[cIdx];
  }
}
__global__
void applyCScaleBiasNHWCReluKernel(const float* in, float* out, const float* scale, const float* biases, int sSize, int cSize)
{
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int sIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * sSize + sIdx) * cSize + cIdx;
    out[idx] = fmaxf(in[idx] * scale[cIdx] + biases[cIdx],0.0f);
  }
}
__global__
void applyCScaleBiasNHWCMishKernel(const float* in, float* out, const float* scale, const float* biases, int sSize, int cSize)
{
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int sIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * sSize + sIdx) * cSize + cIdx;
    out[idx] = mishf(in[idx] * scale[cIdx] + biases[cIdx]);
  }
}
__global__
void applyCScaleBiasNHWCMishScale8Kernel(const float* in, float* out, const float* scale, const float* biases, int sSize, int cSize)
{
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int sIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * sSize + sIdx) * cSize + cIdx;
    out[idx] = mishf_scale8(in[idx] * scale[cIdx] + biases[cIdx]);
  }
}
__global__
void applyCScaleBiasNHWCSiluKernel(const float* in, float* out, const float* scale, const float* biases, int sSize, int cSize)
{
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int sIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * sSize + sIdx) * cSize + cIdx;
    out[idx] = siluf(in[idx] * scale[cIdx] + biases[cIdx]);
  }
}
__global__
void applyCScaleBiasNHWCMaskKernel(const float* in, float* out, const float* scale, const float* biases, const float* mask, int sSize, int cSize)
{
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int sIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * sSize + sIdx) * cSize + cIdx;
    out[idx] = (in[idx] * scale[cIdx] + biases[cIdx]) * mask[nIdx*sSize+sIdx];
  }
}
__global__
void applyCScaleBiasNHWCReluMaskKernel(const float* in, float* out, const float* scale, const float* biases, const float* mask, int sSize, int cSize)
{
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int sIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * sSize + sIdx) * cSize + cIdx;
    out[idx] = fmaxf(in[idx] * scale[cIdx] + biases[cIdx],0.0f) * mask[nIdx*sSize+sIdx];
  }
}
__global__
void applyCScaleBiasNHWCMishMaskKernel(const float* in, float* out, const float* scale, const float* biases, const float* mask, int sSize, int cSize)
{
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int sIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * sSize + sIdx) * cSize + cIdx;
    out[idx] = mishf(in[idx] * scale[cIdx] + biases[cIdx]) * mask[nIdx*sSize+sIdx];
  }
}
__global__
void applyCScaleBiasNHWCMishScale8MaskKernel(const float* in, float* out, const float* scale, const float* biases, const float* mask, int sSize, int cSize)
{
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int sIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * sSize + sIdx) * cSize + cIdx;
    out[idx] = mishf_scale8(in[idx] * scale[cIdx] + biases[cIdx]) * mask[nIdx*sSize+sIdx];
  }
}
__global__
void applyCScaleBiasNHWCSiluMaskKernel(const float* in, float* out, const float* scale, const float* biases, const float* mask, int sSize, int cSize)
{
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int sIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * sSize + sIdx) * cSize + cIdx;
    out[idx] = siluf(in[idx] * scale[cIdx] + biases[cIdx]) * mask[nIdx*sSize+sIdx];
  }
}
__global__
void applyCScaleBiasNHWCHalfKernel(const half* in, half* out, const half* scale, const half* biases, int sSize, int cSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int sIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * sSize + sIdx) * cSize + cIdx;
    out[idx] = __hfma(in[idx],scale[cIdx],biases[cIdx]);
  }
#else
  //Do nothing, FP16 not supported
#endif
}
__global__
void applyCScaleBiasNHWCReluHalfKernel(const half* in, half* out, const half* scale, const half* biases, int sSize, int cSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int sIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * sSize + sIdx) * cSize + cIdx;
    half a = __hfma(in[idx],scale[cIdx],biases[cIdx]);
    const half halfzero = __float2half(0.0f);
    out[idx] = __hgt(a,halfzero) ? a : halfzero;
  }
#else
  //Do nothing, FP16 not supported
#endif
}
__global__
void applyCScaleBiasNHWCMishHalfKernel(const half* in, half* out, const half* scale, const half* biases, int sSize, int cSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int sIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * sSize + sIdx) * cSize + cIdx;
    half a = __hfma(in[idx],scale[cIdx],biases[cIdx]);
    out[idx] = mishh(a);
  }
#else
  //Do nothing, FP16 not supported
#endif
}
__global__
void applyCScaleBiasNHWCMishScale8HalfKernel(const half* in, half* out, const half* scale, const half* biases, int sSize, int cSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int sIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * sSize + sIdx) * cSize + cIdx;
    half a = __hfma(in[idx],scale[cIdx],biases[cIdx]);
    out[idx] = mishh_scale8(a);
  }
#else
  //Do nothing, FP16 not supported
#endif
}
__global__
void applyCScaleBiasNHWCSiluHalfKernel(const half* in, half* out, const half* scale, const half* biases, int sSize, int cSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int sIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * sSize + sIdx) * cSize + cIdx;
    half a = __hfma(in[idx],scale[cIdx],biases[cIdx]);
    out[idx] = siluh(a);
  }
#else
  //Do nothing, FP16 not supported
#endif
}
__global__
void applyCScaleBiasNHWCMaskHalfKernel(const half* in, half* out, const half* scale, const half* biases, const half* mask, int sSize, int cSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int sIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * sSize + sIdx) * cSize + cIdx;
    out[idx] = __hmul(__hfma(in[idx],scale[cIdx],biases[cIdx]),mask[nIdx*sSize+sIdx]);
  }
#else
  //Do nothing, FP16 not supported
#endif
}
__global__
void applyCScaleBiasNHWCReluMaskHalfKernel(const half* in, half* out, const half* scale, const half* biases, const half* mask, int sSize, int cSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int sIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * sSize + sIdx) * cSize + cIdx;
    half a = __hmul(__hfma(in[idx],scale[cIdx],biases[cIdx]),mask[nIdx*sSize+sIdx]);
    const half halfzero = __float2half(0.0f);
    out[idx] = __hgt(a,halfzero) ? a : halfzero;
  }
#else
  //Do nothing, FP16 not supported
#endif
}
__global__
void applyCScaleBiasNHWCMishMaskHalfKernel(const half* in, half* out, const half* scale, const half* biases, const half* mask, int sSize, int cSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int sIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * sSize + sIdx) * cSize + cIdx;
    half a = __hmul(__hfma(in[idx],scale[cIdx],biases[cIdx]),mask[nIdx*sSize+sIdx]);
    out[idx] = mishh(a);
  }
#else
  //Do nothing, FP16 not supported
#endif
}
__global__
void applyCScaleBiasNHWCMishScale8MaskHalfKernel(const half* in, half* out, const half* scale, const half* biases, const half* mask, int sSize, int cSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int sIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * sSize + sIdx) * cSize + cIdx;
    half a = __hmul(__hfma(in[idx],scale[cIdx],biases[cIdx]),mask[nIdx*sSize+sIdx]);
    out[idx] = mishh_scale8(a);
  }
#else
  //Do nothing, FP16 not supported
#endif
}
__global__
void applyCScaleBiasNHWCSiluMaskHalfKernel(const half* in, half* out, const half* scale, const half* biases, const half* mask, int sSize, int cSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int sIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx < cSize && sIdx < sSize) {
    int idx = (nIdx * sSize + sIdx) * cSize + cIdx;
    half a = __hmul(__hfma(in[idx],scale[cIdx],biases[cIdx]),mask[nIdx*sSize+sIdx]);
    out[idx] = siluh(a);
  }
#else
  //Do nothing, FP16 not supported
#endif
}

//==============================================================================================
// Vectorized elementwise kernels, CUDA only except where marked (ROCm has its own versions of the
// others further down). Same per-element math as the scalar kernels they
// replace, but each thread moves 8 halfs per memory op and RMSNorm uses one warp per position
// with shuffle-only reductions instead of one block per position. These ops are memory/latency
// bound, and on a mid-size GPU running two NN server threads they take a large share of SM time.
//==============================================================================================
#ifdef KATAGO_GPU_CUDA
// out = act((in*scale + bias) [* mask]), NHWC, cSize % 8 == 0. ACT is one of the ACTIVATION_
// constants handled below. Each element goes through the same operations as in the scalar kernels.
template<int ACT, bool MASK>
__global__ void applyCScaleBiasNHWCHalfVec8Kernel(
  const half* __restrict__ in, half* __restrict__ out, const half* __restrict__ scale, const half* __restrict__ biases,
  const half* __restrict__ mask, int cSize, int totalVec8
) {
  static_assert(
    ACT == ACTIVATION_IDENTITY || ACT == ACTIVATION_RELU || ACT == ACTIVATION_MISH ||
    ACT == ACTIVATION_MISH_SCALE8 || ACT == ACTIVATION_SILU,
    "applyCScaleBiasNHWCHalfVec8Kernel: unhandled activation");
#ifdef KATAGO_GPU_SUPPORTS_FP16
  for(int v = blockIdx.x * blockDim.x + threadIdx.x; v < totalVec8; v += gridDim.x * blockDim.x) {
    const int e0 = v * 8;
    const int c0 = e0 % cSize;
    uint4 x = reinterpret_cast<const uint4*>(in)[v];
    uint4 sc = *reinterpret_cast<const uint4*>(scale + c0);
    uint4 bi = *reinterpret_cast<const uint4*>(biases + c0);
    const half* xh = reinterpret_cast<const half*>(&x);
    const half* sh = reinterpret_cast<const half*>(&sc);
    const half* bh = reinterpret_cast<const half*>(&bi);
    half m = MASK ? mask[e0 / cSize] : __float2half(1.0f);
    uint4 o;
    half* oh = reinterpret_cast<half*>(&o);
    #pragma unroll
    for(int j = 0; j < 8; j++) {
      half a = __hfma(xh[j], sh[j], bh[j]);
      if(MASK) a = __hmul(a, m);
      if(ACT == ACTIVATION_RELU) {
        const half halfzero = __float2half(0.0f);
        a = __hgt(a, halfzero) ? a : halfzero;
      }
      else if(ACT == ACTIVATION_MISH) a = mishh(a);
      else if(ACT == ACTIVATION_MISH_SCALE8) a = mishh_scale8(a);
      else if(ACT == ACTIVATION_SILU) a = siluh(a);
      oh[j] = a;
    }
    reinterpret_cast<uint4*>(out)[v] = o;
  }
#endif
}

#endif  // KATAGO_GPU_CUDA

// The two helpers below are shared with the ROCm vectorized kernel further down. HIP counts a CU
// as a multiprocessor on CDNA, and a WGP (two CUs) on RDNA.
// Number of streaming multiprocessors of the calling thread's current device, or 0 if unknown.
static int currentDeviceNumSMs() {
  thread_local int cachedDevice = -1;
  thread_local int cachedNumSMs = 0;
  int device = 0;
#ifdef KATAGO_GPU_HIP
  if(hipGetDevice(&device) != hipSuccess)
    return 0;
  if(device != cachedDevice) {
    hipDeviceProp_t prop;
    if(hipGetDeviceProperties(&prop, device) != hipSuccess)
      return 0;
#else
  if(cudaGetDevice(&device) != cudaSuccess)
    return 0;
  if(device != cachedDevice) {
    cudaDeviceProp prop;
    if(cudaGetDeviceProperties(&prop, device) != cudaSuccess)
      return 0;
#endif
    cachedDevice = device;
    cachedNumSMs = prop.multiProcessorCount;
  }
  return cachedNumSMs;
}

// Returns whether a call that covers totalElements values should use
// applyCScaleBiasNHWCHalfVec8Kernel. In that kernel each thread computes 8 values one after
// another, so it uses an eighth as many threads as the scalar kernels. Mish is expensive to
// compute. When a mish call is small, the vectorized kernel leaves much of a large GPU idle and
// the scalar kernel is faster. In measurements on NVIDIA GPUs with 68 to 170 multiprocessors, the
// two kernels were equally fast for mish at 4000 to 7000 values per multiprocessor, and the same
// threshold held on a 304-CU MI300X.
static bool useVec8ForCScaleBias(int activation, int64_t totalElements) {
  if(activation != ACTIVATION_MISH && activation != ACTIVATION_MISH_SCALE8)
    return true;
  const int numSMs = currentDeviceNumSMs();
  const int64_t minElements = numSMs > 0 ? (int64_t)6000 * numSMs : (int64_t)800000;
  return totalElements >= minElements;
}

#ifdef KATAGO_GPU_CUDA
template<int ACT>
static void launchApplyCScaleBiasNHWCHalfVec8(
  const half* in, half* out, const half* scale, const half* biases, const half* mask,
  int cSize, int totalVec8, int nBlocks, int nThreads, cudaStream_t stream
) {
  if(mask == NULL)
    applyCScaleBiasNHWCHalfVec8Kernel<ACT, false><<<nBlocks, nThreads, 0, stream>>>(in, out, scale, biases, mask, cSize, totalVec8);
  else
    applyCScaleBiasNHWCHalfVec8Kernel<ACT, true><<<nBlocks, nThreads, 0, stream>>>(in, out, scale, biases, mask, cSize, totalVec8);
}

// RMSNorm over C channels, one warp per (n, xy) position. C must be a multiple of 128, so that
// each of the 32 lanes takes a whole number of 4-half groups. Same math as
// rmsNormGammaBetaNHWCHalfVecKernel: v = in*mask, rms = rsqrt(mean(v^2) + eps),
// o = act(v*rms*gamma + beta) * mask.
template<int C>
__global__ void __launch_bounds__(256) rmsNormWarpNHWCHalfKernel(
  const half* __restrict__ in, half* __restrict__ out, const half* __restrict__ gamma, const half* __restrict__ beta,
  const half* __restrict__ mask, int totalPositions, float epsilon, int activation
) {
  static_assert(C > 0 && C % 128 == 0, "rmsNormWarpNHWCHalfKernel needs a channel count that is a multiple of 128");
#ifdef KATAGO_GPU_SUPPORTS_FP16
  constexpr int PER = C / 128;  // uint2 (4 halfs) per lane
  const int pos = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if(pos >= totalPositions)
    return;
  const float maskVal = (mask != NULL) ? __half2float(mask[pos]) : 1.0f;
  const uint2* row = reinterpret_cast<const uint2*>(in + (size_t)pos * C);
  float v[PER * 4];
  float acc = 0.0f;
  #pragma unroll
  for(int j = 0; j < PER; j++) {
    uint2 u = row[j * 32 + lane];
    float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
    float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
    v[4*j+0] = a.x * maskVal; v[4*j+1] = a.y * maskVal; v[4*j+2] = b.x * maskVal; v[4*j+3] = b.y * maskVal;
    acc += v[4*j+0] * v[4*j+0] + v[4*j+1] * v[4*j+1];
    acc += v[4*j+2] * v[4*j+2] + v[4*j+3] * v[4*j+3];
  }
  #pragma unroll
  for(int off = 16; off > 0; off >>= 1)
    acc += __shfl_xor_sync(0xffffffffu, acc, off);
  const float rms = rsqrtf(acc / (float)C + epsilon);
  uint2* orow = reinterpret_cast<uint2*>(out + (size_t)pos * C);
  #pragma unroll
  for(int j = 0; j < PER; j++) {
    const int idx = j * 32 + lane;
    uint2 g = reinterpret_cast<const uint2*>(gamma)[idx];
    uint2 bb = reinterpret_cast<const uint2*>(beta)[idx];
    float2 g01 = __half22float2(*reinterpret_cast<const half2*>(&g.x));
    float2 g23 = __half22float2(*reinterpret_cast<const half2*>(&g.y));
    float2 b01 = __half22float2(*reinterpret_cast<const half2*>(&bb.x));
    float2 b23 = __half22float2(*reinterpret_cast<const half2*>(&bb.y));
    float o[4] = {v[4*j+0] * rms * g01.x + b01.x, v[4*j+1] * rms * g01.y + b01.y,
                  v[4*j+2] * rms * g23.x + b23.x, v[4*j+3] * rms * g23.y + b23.y};
    #pragma unroll
    for(int t = 0; t < 4; t++) {
      if(activation == ACTIVATION_RELU) o[t] = fmaxf(o[t], 0.0f);
      else if(activation == ACTIVATION_MISH) o[t] = mishf(o[t]);
      else if(activation == ACTIVATION_SILU) o[t] = siluf(o[t]);
      o[t] *= maskVal;
    }
    half2 lo = __halves2half2(__float2half(o[0]), __float2half(o[1]));
    half2 hi = __halves2half2(__float2half(o[2]), __float2half(o[3]));
    uint2 w;
    w.x = *reinterpret_cast<uint32_t*>(&lo);
    w.y = *reinterpret_cast<uint32_t*>(&hi);
    orow[idx] = w;
  }
#endif
}

#endif  // KATAGO_GPU_CUDA

// Shared with ROCm.
// Learnable 2D RoPE on Q and K, one thread per (token, kv head, group of 4 pairs). Same math as
// applyRoPEQKLearnableRecomputeHalfKernel, with each cos/sin computed once and applied to K and
// to every query head sharing that kv head. Requires numPairs % 4 == 0 and 16-byte aligned rows.
__global__ void applyRoPEQKLearnableRecomputeHalfVecKernel(
  half* qBuf, half* kBuf, const float* __restrict__ freqs,
  int totalTokens, int seqLen, int numHeads, int numKVHeads, int qHeadDim, int qTotalDim, int kTotalDim, int numPairs, int nnXLen
) {
#ifdef KATAGO_GPU_SUPPORTS_FP16
  const int groupsPerHead = numPairs / 4;
  const int perToken = numKVHeads * groupsPerHead;
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if(t >= totalTokens * perToken)
    return;
  const int tok = t / perToken;
  const int r = t % perToken;
  const int kvh = r / groupsPerHead;
  const int p0 = (r % groupsPerHead) * 4;
  const int xy = tok % seqLen;
  const int x = xy % nnXLen;
  const int y = xy / nnXLen;
  float cs[4], sn[4];
  #pragma unroll
  for(int j = 0; j < 4; j++) {
    float freqX = freqs[(kvh * numPairs + p0 + j) * 2 + 0];
    float freqY = freqs[(kvh * numPairs + p0 + j) * 2 + 1];
    float angle = (float)x * freqX + (float)y * freqY;
    KATAGO_GPU_SINCOSF(angle, &sn[j], &cs[j]);
  }
  auto rot = [&](half* p) {
    uint4 u = *reinterpret_cast<uint4*>(p);
    half2* h = reinterpret_cast<half2*>(&u);
    #pragma unroll
    for(int j = 0; j < 4; j++) {
      float q0 = __low2float(h[j]);
      float q1 = __high2float(h[j]);
      h[j] = __halves2half2(__float2half(q0 * cs[j] - q1 * sn[j]), __float2half(q0 * sn[j] + q1 * cs[j]));
    }
    *reinterpret_cast<uint4*>(p) = u;
  };
  rot(kBuf + (size_t)tok * kTotalDim + kvh * qHeadDim + 2 * p0);
  const int qPerKV = numHeads / numKVHeads;
  for(int i = 0; i < qPerKV; i++) {
    int h = kvh * qPerKV + i;
    rot(qBuf + (size_t)tok * qTotalDim + h * qHeadDim + 2 * p0);
  }
#endif
}

#ifdef KATAGO_GPU_HIP
// ROCm only so far: these vectorized FP16 kernels (here and the masked residual add, wave-per-row
// RMSNorm, and SwiGLU ones below) were measured on ROCm (gfx1030) only, so the CUDA backend keeps
// the kernels they bypass.
//
// Vectorized FP16 NHWC variant of the kernels above: one thread per 8 consecutive channels of one
// position, with 16-byte loads and stores, used whenever cSize is a multiple of 8 and the buffers
// are 16-byte aligned. The scalar kernels move 2 bytes per thread and reach only a fraction of
// memory bandwidth, which made them a visible cost next to the GEMMs. Per-element arithmetic is
// exactly that of the scalar half kernels (half fma, then half mask multiply, then the activation),
// so results are bit-identical.
#ifdef KATAGO_GPU_SUPPORTS_FP16
template<int ACTIVATION>
__device__ __forceinline__ half applyActivationHalf(half a) {
  if(ACTIVATION == ACTIVATION_RELU) {
    const half halfzero = __float2half(0.0f);
    return __hgt(a,halfzero) ? a : halfzero;
  }
  else if(ACTIVATION == ACTIVATION_MISH)
    return mishh(a);
  else if(ACTIVATION == ACTIVATION_MISH_SCALE8)
    return mishh_scale8(a);
  else if(ACTIVATION == ACTIVATION_SILU)
    return siluh(a);
  else
    return a;
}
#endif

template<int ACTIVATION, bool HAS_MASK>
__global__
void applyCScaleBiasNHWCHalfVec8Kernel(const half* in, half* out, const half* scale, const half* biases, const half* mask, int numPositions, int cSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  const int c8Size = cSize / 8;
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if(t >= numPositions * c8Size)
    return;
  const int pos = t / c8Size;
  const int c8 = t - pos * c8Size;
  uint4 v = ((const uint4*)in)[t];
  const uint4 s = ((const uint4*)scale)[c8];
  const uint4 b = ((const uint4*)biases)[c8];
  half* hv = (half*)&v;
  const half* hs = (const half*)&s;
  const half* hb = (const half*)&b;
  const half m = HAS_MASK ? mask[pos] : __float2half(1.0f);
  #pragma unroll
  for(int k = 0; k < 8; k++) {
    half a = __hfma(hv[k],hs[k],hb[k]);
    if(HAS_MASK)
      a = __hmul(a,m);
    hv[k] = applyActivationHalf<ACTIVATION>(a);
  }
  ((uint4*)out)[t] = v;
#else
  //Do nothing, FP16 not supported
#endif
}

template<bool HAS_MASK>
static void launchApplyCScaleBiasNHWCHalfVec8(const half* in, half* out, const half* scale, const half* biases, const half* mask, int numPositions, int cSize, int activation, cudaStream_t stream) {
  const int total = numPositions * (cSize / 8);
  const int threads = 256;
  const int blocks = (total + threads - 1) / threads;
  if(activation == ACTIVATION_IDENTITY)
    applyCScaleBiasNHWCHalfVec8Kernel<ACTIVATION_IDENTITY,HAS_MASK><<<blocks,threads,0,stream>>>(in,out,scale,biases,mask,numPositions,cSize);
  else if(activation == ACTIVATION_RELU)
    applyCScaleBiasNHWCHalfVec8Kernel<ACTIVATION_RELU,HAS_MASK><<<blocks,threads,0,stream>>>(in,out,scale,biases,mask,numPositions,cSize);
  else if(activation == ACTIVATION_MISH)
    applyCScaleBiasNHWCHalfVec8Kernel<ACTIVATION_MISH,HAS_MASK><<<blocks,threads,0,stream>>>(in,out,scale,biases,mask,numPositions,cSize);
  else if(activation == ACTIVATION_SILU)
    applyCScaleBiasNHWCHalfVec8Kernel<ACTIVATION_SILU,HAS_MASK><<<blocks,threads,0,stream>>>(in,out,scale,biases,mask,numPositions,cSize);
  else if(activation == ACTIVATION_MISH_SCALE8)
    applyCScaleBiasNHWCHalfVec8Kernel<ACTIVATION_MISH_SCALE8,HAS_MASK><<<blocks,threads,0,stream>>>(in,out,scale,biases,mask,numPositions,cSize);
  else
    throw std::runtime_error("customCudaApplyCScaleBiasNHWC: unsupported activation");
}

static bool isAligned16(const void* p) {
  return ((uintptr_t)p & 15) == 0;
}
#endif  // KATAGO_GPU_HIP

static void sharedApplyCScaleBiasNHWC(const void* in, void* out, const void* scale, const void* biases, const void* mask, int nSize, int xySize, int cSize, bool isHalf, int activation, cudaStream_t stream) {
  if(nSize > 65535)
    throw std::runtime_error("customCudaApplyCScaleBiasNHWC: nSize too large");
  if(xySize > 65535)
    throw std::runtime_error("customCudaApplyCScaleBiasNHWC: xySize too large");
  checkBufferIndexFitsInt(nSize, xySize, cSize, "customCudaApplyCScaleBiasNHWC");

#ifdef KATAGO_GPU_HIP
  if(isHalf && cSize % 8 == 0 && isAligned16(in) && isAligned16(out) && isAligned16(scale) && isAligned16(biases) &&
     useVec8ForCScaleBias(activation, (int64_t)nSize * xySize * cSize)) {
    if(mask == NULL)
      launchApplyCScaleBiasNHWCHalfVec8<false>((const half*)in,(half*)out,(const half*)scale,(const half*)biases,NULL,nSize*xySize,cSize,activation,stream);
    else
      launchApplyCScaleBiasNHWCHalfVec8<true>((const half*)in,(half*)out,(const half*)scale,(const half*)biases,(const half*)mask,nSize*xySize,cSize,activation,stream);
    return;
  }
#endif

  int sSize = xySize;
  int cThreads;
  int cBlocks;
  int sThreads;
  int sBlocks;
  splitThreadsAcrossDim01(cSize, sSize, cThreads, cBlocks, sThreads, sBlocks);

  dim3 grid(cBlocks,sBlocks,nSize);
  dim3 threads(cThreads,sThreads,1);
#ifdef KATAGO_GPU_CUDA
  if(isHalf && cSize % 8 == 0 &&
     ((((uintptr_t)in) | ((uintptr_t)out) | ((uintptr_t)scale) | ((uintptr_t)biases)) & 15) == 0 &&
     useVec8ForCScaleBias(activation, (int64_t)nSize * xySize * cSize)) {
    int totalVec8 = nSize * xySize * cSize / 8;
    int nThreads = 256;
    int nBlocks = std::min((totalVec8 + nThreads - 1) / nThreads, 65535);
    const half* h_in = (const half*)in; half* h_out = (half*)out;
    const half* h_sc = (const half*)scale; const half* h_bi = (const half*)biases; const half* h_m = (const half*)mask;
    switch(activation) {
      case ACTIVATION_IDENTITY: launchApplyCScaleBiasNHWCHalfVec8<ACTIVATION_IDENTITY>(h_in, h_out, h_sc, h_bi, h_m, cSize, totalVec8, nBlocks, nThreads, stream); return;
      case ACTIVATION_RELU: launchApplyCScaleBiasNHWCHalfVec8<ACTIVATION_RELU>(h_in, h_out, h_sc, h_bi, h_m, cSize, totalVec8, nBlocks, nThreads, stream); return;
      case ACTIVATION_MISH: launchApplyCScaleBiasNHWCHalfVec8<ACTIVATION_MISH>(h_in, h_out, h_sc, h_bi, h_m, cSize, totalVec8, nBlocks, nThreads, stream); return;
      case ACTIVATION_MISH_SCALE8: launchApplyCScaleBiasNHWCHalfVec8<ACTIVATION_MISH_SCALE8>(h_in, h_out, h_sc, h_bi, h_m, cSize, totalVec8, nBlocks, nThreads, stream); return;
      case ACTIVATION_SILU: launchApplyCScaleBiasNHWCHalfVec8<ACTIVATION_SILU>(h_in, h_out, h_sc, h_bi, h_m, cSize, totalVec8, nBlocks, nThreads, stream); return;
      default: break;
    }
  }
#endif
  if(mask == NULL) {
    if(activation == ACTIVATION_IDENTITY) {
      if(isHalf)
        applyCScaleBiasNHWCHalfKernel<<<grid,threads,0,stream>>>((const half*)in,(half*)out,(const half*)scale,(const half*)biases,sSize,cSize);
      else
        applyCScaleBiasNHWCKernel<<<grid,threads,0,stream>>>((const float*)in,(float*)out,(const float*)scale,(const float*)biases,sSize,cSize);
    }
    else if(activation == ACTIVATION_RELU) {
      if(isHalf)
        applyCScaleBiasNHWCReluHalfKernel<<<grid,threads,0,stream>>>((const half*)in,(half*)out,(const half*)scale,(const half*)biases,sSize,cSize);
      else
        applyCScaleBiasNHWCReluKernel<<<grid,threads,0,stream>>>((const float*)in,(float*)out,(const float*)scale,(const float*)biases,sSize,cSize);
    }
    else if(activation == ACTIVATION_MISH) {
      if(isHalf)
        applyCScaleBiasNHWCMishHalfKernel<<<grid,threads,0,stream>>>((const half*)in,(half*)out,(const half*)scale,(const half*)biases,sSize,cSize);
      else
        applyCScaleBiasNHWCMishKernel<<<grid,threads,0,stream>>>((const float*)in,(float*)out,(const float*)scale,(const float*)biases,sSize,cSize);
    }
    else if(activation == ACTIVATION_SILU) {
      if(isHalf)
        applyCScaleBiasNHWCSiluHalfKernel<<<grid,threads,0,stream>>>((const half*)in,(half*)out,(const half*)scale,(const half*)biases,sSize,cSize);
      else
        applyCScaleBiasNHWCSiluKernel<<<grid,threads,0,stream>>>((const float*)in,(float*)out,(const float*)scale,(const float*)biases,sSize,cSize);
    }
    else if(activation == ACTIVATION_MISH_SCALE8) {
      if(isHalf)
        applyCScaleBiasNHWCMishScale8HalfKernel<<<grid,threads,0,stream>>>((const half*)in,(half*)out,(const half*)scale,(const half*)biases,sSize,cSize);
      else
        applyCScaleBiasNHWCMishScale8Kernel<<<grid,threads,0,stream>>>((const float*)in,(float*)out,(const float*)scale,(const float*)biases,sSize,cSize);
    }
    else {
      throw std::runtime_error("customCudaApplyCScaleBiasNHWC: unsupported activation");
    }
  }
  else {
    if(activation == ACTIVATION_IDENTITY) {
      if(isHalf)
        applyCScaleBiasNHWCMaskHalfKernel<<<grid,threads,0,stream>>>((const half*)in,(half*)out,(const half*)scale,(const half*)biases,(const half*)mask,sSize,cSize);
      else
        applyCScaleBiasNHWCMaskKernel<<<grid,threads,0,stream>>>((const float*)in,(float*)out,(const float*)scale,(const float*)biases,(const float*)mask,sSize,cSize);
    }
    else if(activation == ACTIVATION_RELU) {
      if(isHalf)
        applyCScaleBiasNHWCReluMaskHalfKernel<<<grid,threads,0,stream>>>((const half*)in,(half*)out,(const half*)scale,(const half*)biases,(const half*)mask,sSize,cSize);
      else
        applyCScaleBiasNHWCReluMaskKernel<<<grid,threads,0,stream>>>((const float*)in,(float*)out,(const float*)scale,(const float*)biases,(const float*)mask,sSize,cSize);
    }
    else if(activation == ACTIVATION_MISH) {
      if(isHalf)
        applyCScaleBiasNHWCMishMaskHalfKernel<<<grid,threads,0,stream>>>((const half*)in,(half*)out,(const half*)scale,(const half*)biases,(const half*)mask,sSize,cSize);
      else
        applyCScaleBiasNHWCMishMaskKernel<<<grid,threads,0,stream>>>((const float*)in,(float*)out,(const float*)scale,(const float*)biases,(const float*)mask,sSize,cSize);
    }
    else if(activation == ACTIVATION_SILU) {
      if(isHalf)
        applyCScaleBiasNHWCSiluMaskHalfKernel<<<grid,threads,0,stream>>>((const half*)in,(half*)out,(const half*)scale,(const half*)biases,(const half*)mask,sSize,cSize);
      else
        applyCScaleBiasNHWCSiluMaskKernel<<<grid,threads,0,stream>>>((const float*)in,(float*)out,(const float*)scale,(const float*)biases,(const float*)mask,sSize,cSize);
    }
    else if(activation == ACTIVATION_MISH_SCALE8) {
      if(isHalf)
        applyCScaleBiasNHWCMishScale8MaskHalfKernel<<<grid,threads,0,stream>>>((const half*)in,(half*)out,(const half*)scale,(const half*)biases,(const half*)mask,sSize,cSize);
      else
        applyCScaleBiasNHWCMishScale8MaskKernel<<<grid,threads,0,stream>>>((const float*)in,(float*)out,(const float*)scale,(const float*)biases,(const float*)mask,sSize,cSize);
    }
    else {
      throw std::runtime_error("customCudaApplyCScaleBiasNHWC: unsupported activation");
    }
  }
}

void customCudaApplyCScaleBiasNHWC(const float* in, float* out, const float* scale, const float* biases, const float* mask, int nSize, int xySize, int cSize, int activation, cudaStream_t stream) {
  sharedApplyCScaleBiasNHWC(in,out,scale,biases,mask,nSize,xySize,cSize,false,activation,stream);
}
void customCudaApplyCScaleBiasNHWC(const half* in, half* out, const half* scale, const half* biases, const half* mask, int nSize, int xySize, int cSize, int activation, cudaStream_t stream) {
  sharedApplyCScaleBiasNHWC(in,out,scale,biases,mask,nSize,xySize,cSize,true,activation,stream);
}

//==============================================================================================
// Transformer support kernels
//==============================================================================================

//--------------------------------------------------------------------------------------------------------------
//--------------------------------------------------------------------------------------------------------------
// RoPE: Apply rotary position embeddings in-place.
// buf: [totalDim, seqLen*batchSize] column-major (totalDim = numBufHeads*qHeadDim, fast-moving).
// Each thread handles one (pair, xy, n, h) combination.

// See coalescing comment on applyRoPEHalfKernel below for the layout reasoning.
__global__
void applyRoPEKernel(
  float* buf, const float* cosTable, const float* sinTable,
  int batchSize, int seqLen, int numBufHeads, int numKVHeads, int qHeadDim, int totalDim, int numPairs, int learnableRope
) {
  int xy = blockIdx.x;
  int n = blockIdx.y;
  int hp = threadIdx.x;
  int totalHP = numBufHeads * numPairs;
  if(xy >= seqLen || n >= batchSize || hp >= totalHP)
    return;

  int h = hp / numPairs;
  int pairIdx = hp % numPairs;
  int c0 = h * qHeadDim + 2 * pairIdx;
  int c1 = c0 + 1;
  size_t col = (size_t)n * seqLen + xy;
  size_t idx0 = c0 + col * totalDim;
  size_t idx1 = c1 + col * totalDim;

  int tableIdx;
  if(learnableRope) {
    int kvh = h * numKVHeads / numBufHeads;
    tableIdx = (kvh * numPairs + pairIdx) * seqLen + xy;
  } else {
    tableIdx = pairIdx * seqLen + xy;
  }

  float cosVal = cosTable[tableIdx];
  float sinVal = sinTable[tableIdx];
  float x0 = buf[idx0];
  float x1 = buf[idx1];
  buf[idx0] = x0 * cosVal - x1 * sinVal;
  buf[idx1] = x0 * sinVal + x1 * cosVal;
}

// RoPE for BSHD-laid-out Q or K buffer. Buffer linear index is:
//   buf[h*qHeadDim + d + (n*seqLen + xy) * totalDim]   where totalDim = numBufHeads*qHeadDim.
// For a warp to coalesce, consecutive threads must access consecutive memory addresses.
// The contiguous axis is "channel within position": (h, d) jointly varying with d innermost.
// So threadIdx.x walks over channel pairs within a single (n, xy) row, and grid.x walks over xy.
//
// Each thread processes one pair (d=2*pairIdx, d=2*pairIdx+1) for one head: c0 = h*qHeadDim + 2*p.
// We pack the (h, p) pair index into threadIdx.x: hp = h*numPairs + p, range 0..numBufHeads*numPairs.
//
// Memory access pattern: for fixed (n, xy), consecutive hp threads read consecutive (c0, c1)
// halfs, which are 2 halfs = 4 bytes apart. 32 threads = 128 bytes = 2 cache lines, fully
// coalesced.

__global__
void applyRoPEHalfKernel(
  half* buf, const half* cosTable, const half* sinTable,
  int batchSize, int seqLen, int numBufHeads, int numKVHeads, int qHeadDim, int totalDim, int numPairs, int learnableRope
) {
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int xy = blockIdx.x;
  int n = blockIdx.y;
  int hp = threadIdx.x;  // hp = h * numPairs + pairIdx
  int totalHP = numBufHeads * numPairs;
  if(xy >= seqLen || n >= batchSize || hp >= totalHP)
    return;

  int h = hp / numPairs;
  int pairIdx = hp % numPairs;
  int c0 = h * qHeadDim + 2 * pairIdx;
  int c1 = c0 + 1;
  size_t col = (size_t)n * seqLen + xy;
  size_t idx0 = c0 + col * totalDim;
  size_t idx1 = c1 + col * totalDim;

  int tableIdx;
  if(learnableRope) {
    int kvh = h * numKVHeads / numBufHeads;
    tableIdx = (kvh * numPairs + pairIdx) * seqLen + xy;
  } else {
    tableIdx = pairIdx * seqLen + xy;
  }

  float cosVal = __half2float(cosTable[tableIdx]);
  float sinVal = __half2float(sinTable[tableIdx]);
  float x0 = __half2float(buf[idx0]);
  float x1 = __half2float(buf[idx1]);
  buf[idx0] = __float2half(x0 * cosVal - x1 * sinVal);
  buf[idx1] = __float2half(x0 * sinVal + x1 * cosVal);
#else
  //Do nothing, FP16 not supported
#endif
}

// Learnable RoPE, table-free variant: recompute cos/sin in-kernel from the per-head frequencies
// instead of reading a precomputed [numKVHeads, numPairs, seqLen] cos/sin table.
//
// The precomputed table is numKVHeads-times larger than the fixed-RoPE table (per-head rather than
// shared), and for many heads its aggregate footprint across all transformer blocks exceeds L2, so
// the (non-coalesced, stride-seqLen) table reads spill to DRAM and dominate the kernel. The
// frequencies are tiny (numKVHeads*numPairs*2 floats, ~KB) and stay resident in cache, so we read
// those and compute angle = x*freqX + y*freqY with __sincosf. The (x,y) decode is uniform across the
// block (one block == one xy), and buf access is unchanged (still coalesced over channel pairs).
//
// freqs layout: (numKVHeads, numPairs, 2) flattened; [...,0]=freqX (width/x), [...,1]=freqY (height/y).
__global__
void applyRoPELearnableRecomputeKernel(
  float* buf, const float* freqs,
  int batchSize, int seqLen, int numBufHeads, int numKVHeads, int qHeadDim, int totalDim, int numPairs, int nnXLen
) {
  int xy = blockIdx.x;
  int n = blockIdx.y;
  int hp = threadIdx.x;
  int totalHP = numBufHeads * numPairs;
  if(xy >= seqLen || n >= batchSize || hp >= totalHP)
    return;

  int h = hp / numPairs;
  int pairIdx = hp % numPairs;
  int c0 = h * qHeadDim + 2 * pairIdx;
  int c1 = c0 + 1;
  size_t col = (size_t)n * seqLen + xy;
  size_t idx0 = c0 + col * totalDim;
  size_t idx1 = c1 + col * totalDim;

  int kvh = h * numKVHeads / numBufHeads;
  int x = xy % nnXLen;
  int y = xy / nnXLen;
  float freqX = freqs[(kvh * numPairs + pairIdx) * 2 + 0];
  float freqY = freqs[(kvh * numPairs + pairIdx) * 2 + 1];
  float angle = (float)x * freqX + (float)y * freqY;
  float cosVal, sinVal;
  KATAGO_GPU_SINCOSF(angle, &sinVal, &cosVal);

  float x0 = buf[idx0];
  float x1 = buf[idx1];
  buf[idx0] = x0 * cosVal - x1 * sinVal;
  buf[idx1] = x0 * sinVal + x1 * cosVal;
}

__global__
void applyRoPELearnableRecomputeHalfKernel(
  half* buf, const float* freqs,
  int batchSize, int seqLen, int numBufHeads, int numKVHeads, int qHeadDim, int totalDim, int numPairs, int nnXLen
) {
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int xy = blockIdx.x;
  int n = blockIdx.y;
  int hp = threadIdx.x;
  int totalHP = numBufHeads * numPairs;
  if(xy >= seqLen || n >= batchSize || hp >= totalHP)
    return;

  int h = hp / numPairs;
  int pairIdx = hp % numPairs;
  int c0 = h * qHeadDim + 2 * pairIdx;
  int c1 = c0 + 1;
  size_t col = (size_t)n * seqLen + xy;
  size_t idx0 = c0 + col * totalDim;
  size_t idx1 = c1 + col * totalDim;

  int kvh = h * numKVHeads / numBufHeads;
  int x = xy % nnXLen;
  int y = xy / nnXLen;
  float freqX = freqs[(kvh * numPairs + pairIdx) * 2 + 0];
  float freqY = freqs[(kvh * numPairs + pairIdx) * 2 + 1];
  float angle = (float)x * freqX + (float)y * freqY;
  float cosVal, sinVal;
  KATAGO_GPU_SINCOSF(angle, &sinVal, &cosVal);

  float x0 = __half2float(buf[idx0]);
  float x1 = __half2float(buf[idx1]);
  buf[idx0] = __float2half(x0 * cosVal - x1 * sinVal);
  buf[idx1] = __float2half(x0 * sinVal + x1 * cosVal);
#else
  //Do nothing, FP16 not supported
#endif
}

// One block per (xy, n). threadIdx.x = h*numPairs + pairIdx covers all channel pairs for the
// position. Block dim is rounded up to a multiple of 32 for warp alignment; out-of-range threads
// short-circuit.
void customCudaApplyRoPE(
  float* buf, const float* cosTable, const float* sinTable,
  int batchSize, int seqLen, int numBufHeads, int numKVHeads, int qHeadDim, int numPairs, bool learnableRope, cudaStream_t stream
) {
  int totalDim = numBufHeads * qHeadDim;
  int totalHP = numBufHeads * numPairs;
  // The kernel maps one thread per (head,pair) within a single block (no grid-stride loop), so
  // totalHP must fit in one block. Fail loudly rather than silently clamping and skipping rotations.
  if(totalHP > 1024)
    throw std::runtime_error("customCudaApplyRoPE: numBufHeads*numPairs (" + std::to_string(totalHP) + ") exceeds the 1024 threads/block limit");
  int threads = ((totalHP + 31) / 32) * 32;  // round up to warp size
  dim3 blocks(seqLen, batchSize, 1);
  applyRoPEKernel<<<blocks, threads, 0, stream>>>(
    buf, cosTable, sinTable, batchSize, seqLen, numBufHeads, numKVHeads, qHeadDim, totalDim, numPairs, learnableRope ? 1 : 0
  );
}
void customCudaApplyRoPE(
  half* buf, const half* cosTable, const half* sinTable,
  int batchSize, int seqLen, int numBufHeads, int numKVHeads, int qHeadDim, int numPairs, bool learnableRope, cudaStream_t stream
) {
  int totalDim = numBufHeads * qHeadDim;
  int totalHP = numBufHeads * numPairs;
  if(totalHP > 1024)
    throw std::runtime_error("customCudaApplyRoPE: numBufHeads*numPairs (" + std::to_string(totalHP) + ") exceeds the 1024 threads/block limit");
  int threads = ((totalHP + 31) / 32) * 32;
  dim3 blocks(seqLen, batchSize, 1);
  applyRoPEHalfKernel<<<blocks, threads, 0, stream>>>(
    buf, cosTable, sinTable, batchSize, seqLen, numBufHeads, numKVHeads, qHeadDim, totalDim, numPairs, learnableRope ? 1 : 0
  );
}

// Table-free learnable RoPE: same block/thread mapping as customCudaApplyRoPE, but recomputes cos/sin
// in-kernel from the per-head frequencies (numKVHeads, numPairs, 2) flattened. See kernel comment.
void customCudaApplyRoPELearnableRecompute(
  float* buf, const float* freqs,
  int batchSize, int seqLen, int numBufHeads, int numKVHeads, int qHeadDim, int numPairs, int nnXLen, cudaStream_t stream
) {
  int totalDim = numBufHeads * qHeadDim;
  int totalHP = numBufHeads * numPairs;
  if(totalHP > 1024)
    throw std::runtime_error("customCudaApplyRoPELearnableRecompute: numBufHeads*numPairs (" + std::to_string(totalHP) + ") exceeds the 1024 threads/block limit");
  int threads = ((totalHP + 31) / 32) * 32;
  dim3 blocks(seqLen, batchSize, 1);
  applyRoPELearnableRecomputeKernel<<<blocks, threads, 0, stream>>>(
    buf, freqs, batchSize, seqLen, numBufHeads, numKVHeads, qHeadDim, totalDim, numPairs, nnXLen
  );
}
void customCudaApplyRoPELearnableRecompute(
  half* buf, const float* freqs,
  int batchSize, int seqLen, int numBufHeads, int numKVHeads, int qHeadDim, int numPairs, int nnXLen, cudaStream_t stream
) {
  int totalDim = numBufHeads * qHeadDim;
  int totalHP = numBufHeads * numPairs;
  if(totalHP > 1024)
    throw std::runtime_error("customCudaApplyRoPELearnableRecompute: numBufHeads*numPairs (" + std::to_string(totalHP) + ") exceeds the 1024 threads/block limit");
  int threads = ((totalHP + 31) / 32) * 32;
  dim3 blocks(seqLen, batchSize, 1);
  applyRoPELearnableRecomputeHalfKernel<<<blocks, threads, 0, stream>>>(
    buf, freqs, batchSize, seqLen, numBufHeads, numKVHeads, qHeadDim, totalDim, numPairs, nnXLen
  );
}

// Fused Q+K RoPE: one launch rotates both the Q and the K buffer, sharing the cos/sin work.
// Thread mapping covers Q's (head, pair) space like the single-buffer kernels above. The K buffer
// has numKVHeads heads and uses the same angles as the Q heads mapping onto them, so the first Q
// head of each KV group also rotates the corresponding K pair.

__global__
void applyRoPEQKKernel(
  float* qBuf, float* kBuf, const float* cosTable, const float* sinTable,
  int batchSize, int seqLen, int numHeads, int numKVHeads, int qHeadDim, int qTotalDim, int kTotalDim, int numPairs, int learnableRope
) {
  int xy = blockIdx.x;
  int n = blockIdx.y;
  int hp = threadIdx.x;
  int totalHP = numHeads * numPairs;
  if(xy >= seqLen || n >= batchSize || hp >= totalHP)
    return;

  int h = hp / numPairs;
  int pairIdx = hp % numPairs;
  int kvh = h * numKVHeads / numHeads;
  size_t col = (size_t)n * seqLen + xy;

  int tableIdx;
  if(learnableRope)
    tableIdx = (kvh * numPairs + pairIdx) * seqLen + xy;
  else
    tableIdx = pairIdx * seqLen + xy;
  float cosVal = cosTable[tableIdx];
  float sinVal = sinTable[tableIdx];

  int c0 = h * qHeadDim + 2 * pairIdx;
  size_t qIdx0 = c0 + col * qTotalDim;
  float q0 = qBuf[qIdx0];
  float q1 = qBuf[qIdx0+1];
  qBuf[qIdx0] = q0 * cosVal - q1 * sinVal;
  qBuf[qIdx0+1] = q0 * sinVal + q1 * cosVal;

  if(h == kvh * numHeads / numKVHeads) {
    int kc0 = kvh * qHeadDim + 2 * pairIdx;
    size_t kIdx0 = kc0 + col * kTotalDim;
    float k0 = kBuf[kIdx0];
    float k1 = kBuf[kIdx0+1];
    kBuf[kIdx0] = k0 * cosVal - k1 * sinVal;
    kBuf[kIdx0+1] = k0 * sinVal + k1 * cosVal;
  }
}

__global__
void applyRoPEQKHalfKernel(
  half* qBuf, half* kBuf, const half* cosTable, const half* sinTable,
  int batchSize, int seqLen, int numHeads, int numKVHeads, int qHeadDim, int qTotalDim, int kTotalDim, int numPairs, int learnableRope
) {
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int xy = blockIdx.x;
  int n = blockIdx.y;
  int hp = threadIdx.x;
  int totalHP = numHeads * numPairs;
  if(xy >= seqLen || n >= batchSize || hp >= totalHP)
    return;

  int h = hp / numPairs;
  int pairIdx = hp % numPairs;
  int kvh = h * numKVHeads / numHeads;
  size_t col = (size_t)n * seqLen + xy;

  int tableIdx;
  if(learnableRope)
    tableIdx = (kvh * numPairs + pairIdx) * seqLen + xy;
  else
    tableIdx = pairIdx * seqLen + xy;
  float cosVal = __half2float(cosTable[tableIdx]);
  float sinVal = __half2float(sinTable[tableIdx]);

  int c0 = h * qHeadDim + 2 * pairIdx;
  size_t qIdx0 = c0 + col * qTotalDim;
  float q0 = __half2float(qBuf[qIdx0]);
  float q1 = __half2float(qBuf[qIdx0+1]);
  qBuf[qIdx0] = __float2half(q0 * cosVal - q1 * sinVal);
  qBuf[qIdx0+1] = __float2half(q0 * sinVal + q1 * cosVal);

  if(h == kvh * numHeads / numKVHeads) {
    int kc0 = kvh * qHeadDim + 2 * pairIdx;
    size_t kIdx0 = kc0 + col * kTotalDim;
    float k0 = __half2float(kBuf[kIdx0]);
    float k1 = __half2float(kBuf[kIdx0+1]);
    kBuf[kIdx0] = __float2half(k0 * cosVal - k1 * sinVal);
    kBuf[kIdx0+1] = __float2half(k0 * sinVal + k1 * cosVal);
  }
#else
  //Do nothing, FP16 not supported
#endif
}

__global__
void applyRoPEQKLearnableRecomputeKernel(
  float* qBuf, float* kBuf, const float* freqs,
  int batchSize, int seqLen, int numHeads, int numKVHeads, int qHeadDim, int qTotalDim, int kTotalDim, int numPairs, int nnXLen
) {
  int xy = blockIdx.x;
  int n = blockIdx.y;
  int hp = threadIdx.x;
  int totalHP = numHeads * numPairs;
  if(xy >= seqLen || n >= batchSize || hp >= totalHP)
    return;

  int h = hp / numPairs;
  int pairIdx = hp % numPairs;
  int kvh = h * numKVHeads / numHeads;
  size_t col = (size_t)n * seqLen + xy;

  int x = xy % nnXLen;
  int y = xy / nnXLen;
  float freqX = freqs[(kvh * numPairs + pairIdx) * 2 + 0];
  float freqY = freqs[(kvh * numPairs + pairIdx) * 2 + 1];
  float angle = (float)x * freqX + (float)y * freqY;
  float cosVal, sinVal;
  KATAGO_GPU_SINCOSF(angle, &sinVal, &cosVal);

  int c0 = h * qHeadDim + 2 * pairIdx;
  size_t qIdx0 = c0 + col * qTotalDim;
  float q0 = qBuf[qIdx0];
  float q1 = qBuf[qIdx0+1];
  qBuf[qIdx0] = q0 * cosVal - q1 * sinVal;
  qBuf[qIdx0+1] = q0 * sinVal + q1 * cosVal;

  if(h == kvh * numHeads / numKVHeads) {
    int kc0 = kvh * qHeadDim + 2 * pairIdx;
    size_t kIdx0 = kc0 + col * kTotalDim;
    float k0 = kBuf[kIdx0];
    float k1 = kBuf[kIdx0+1];
    kBuf[kIdx0] = k0 * cosVal - k1 * sinVal;
    kBuf[kIdx0+1] = k0 * sinVal + k1 * cosVal;
  }
}

__global__
void applyRoPEQKLearnableRecomputeHalfKernel(
  half* qBuf, half* kBuf, const float* freqs,
  int batchSize, int seqLen, int numHeads, int numKVHeads, int qHeadDim, int qTotalDim, int kTotalDim, int numPairs, int nnXLen
) {
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int xy = blockIdx.x;
  int n = blockIdx.y;
  int hp = threadIdx.x;
  int totalHP = numHeads * numPairs;
  if(xy >= seqLen || n >= batchSize || hp >= totalHP)
    return;

  int h = hp / numPairs;
  int pairIdx = hp % numPairs;
  int kvh = h * numKVHeads / numHeads;
  size_t col = (size_t)n * seqLen + xy;

  int x = xy % nnXLen;
  int y = xy / nnXLen;
  float freqX = freqs[(kvh * numPairs + pairIdx) * 2 + 0];
  float freqY = freqs[(kvh * numPairs + pairIdx) * 2 + 1];
  float angle = (float)x * freqX + (float)y * freqY;
  float cosVal, sinVal;
  KATAGO_GPU_SINCOSF(angle, &sinVal, &cosVal);

  int c0 = h * qHeadDim + 2 * pairIdx;
  size_t qIdx0 = c0 + col * qTotalDim;
  float q0 = __half2float(qBuf[qIdx0]);
  float q1 = __half2float(qBuf[qIdx0+1]);
  qBuf[qIdx0] = __float2half(q0 * cosVal - q1 * sinVal);
  qBuf[qIdx0+1] = __float2half(q0 * sinVal + q1 * cosVal);

  if(h == kvh * numHeads / numKVHeads) {
    int kc0 = kvh * qHeadDim + 2 * pairIdx;
    size_t kIdx0 = kc0 + col * kTotalDim;
    float k0 = __half2float(kBuf[kIdx0]);
    float k1 = __half2float(kBuf[kIdx0+1]);
    kBuf[kIdx0] = __float2half(k0 * cosVal - k1 * sinVal);
    kBuf[kIdx0+1] = __float2half(k0 * sinVal + k1 * cosVal);
  }
#else
  //Do nothing, FP16 not supported
#endif
}

void customCudaApplyRoPEQK(
  float* qBuf, float* kBuf, const float* cosTable, const float* sinTable,
  int batchSize, int seqLen, int numHeads, int numKVHeads, int qHeadDim, int qStride, int kvStride, int numPairs, bool learnableRope, cudaStream_t stream
) {
  // The fused Q+K kernels only rotate every K head when numHeads is a whole multiple of
  // numKVHeads. Other GQA ratios must use the separate single-buffer launchers.
  if(numHeads % numKVHeads != 0)
    throw std::runtime_error("fused RoPE QK launchers require numHeads divisible by numKVHeads");
  int qTotalDim = qStride;
  int kTotalDim = kvStride;
  int totalHP = numHeads * numPairs;
  if(totalHP > 1024)
    throw std::runtime_error("customCudaApplyRoPEQK: numHeads*numPairs (" + std::to_string(totalHP) + ") exceeds the 1024 threads/block limit");
  int threads = ((totalHP + 31) / 32) * 32;
  dim3 blocks(seqLen, batchSize, 1);
  applyRoPEQKKernel<<<blocks, threads, 0, stream>>>(
    qBuf, kBuf, cosTable, sinTable, batchSize, seqLen, numHeads, numKVHeads, qHeadDim, qTotalDim, kTotalDim, numPairs, learnableRope ? 1 : 0
  );
}
void customCudaApplyRoPEQK(
  half* qBuf, half* kBuf, const half* cosTable, const half* sinTable,
  int batchSize, int seqLen, int numHeads, int numKVHeads, int qHeadDim, int qStride, int kvStride, int numPairs, bool learnableRope, cudaStream_t stream
) {
  // The fused Q+K kernels only rotate every K head when numHeads is a whole multiple of
  // numKVHeads. Other GQA ratios must use the separate single-buffer launchers.
  if(numHeads % numKVHeads != 0)
    throw std::runtime_error("fused RoPE QK launchers require numHeads divisible by numKVHeads");
  int qTotalDim = qStride;
  int kTotalDim = kvStride;
  int totalHP = numHeads * numPairs;
  if(totalHP > 1024)
    throw std::runtime_error("customCudaApplyRoPEQK: numHeads*numPairs (" + std::to_string(totalHP) + ") exceeds the 1024 threads/block limit");
  int threads = ((totalHP + 31) / 32) * 32;
  dim3 blocks(seqLen, batchSize, 1);
  applyRoPEQKHalfKernel<<<blocks, threads, 0, stream>>>(
    qBuf, kBuf, cosTable, sinTable, batchSize, seqLen, numHeads, numKVHeads, qHeadDim, qTotalDim, kTotalDim, numPairs, learnableRope ? 1 : 0
  );
}

void customCudaApplyRoPEQKLearnableRecompute(
  float* qBuf, float* kBuf, const float* freqs,
  int batchSize, int seqLen, int numHeads, int numKVHeads, int qHeadDim, int qStride, int kvStride, int numPairs, int nnXLen, cudaStream_t stream
) {
  // The fused Q+K kernels only rotate every K head when numHeads is a whole multiple of
  // numKVHeads. Other GQA ratios must use the separate single-buffer launchers.
  if(numHeads % numKVHeads != 0)
    throw std::runtime_error("fused RoPE QK launchers require numHeads divisible by numKVHeads");
  int qTotalDim = qStride;
  int kTotalDim = kvStride;
  int totalHP = numHeads * numPairs;
  if(totalHP > 1024)
    throw std::runtime_error("customCudaApplyRoPEQKLearnableRecompute: numHeads*numPairs (" + std::to_string(totalHP) + ") exceeds the 1024 threads/block limit");
  int threads = ((totalHP + 31) / 32) * 32;
  dim3 blocks(seqLen, batchSize, 1);
  applyRoPEQKLearnableRecomputeKernel<<<blocks, threads, 0, stream>>>(
    qBuf, kBuf, freqs, batchSize, seqLen, numHeads, numKVHeads, qHeadDim, qTotalDim, kTotalDim, numPairs, nnXLen
  );
}
void customCudaApplyRoPEQKLearnableRecompute(
  half* qBuf, half* kBuf, const float* freqs,
  int batchSize, int seqLen, int numHeads, int numKVHeads, int qHeadDim, int qStride, int kvStride, int numPairs, int nnXLen, cudaStream_t stream
) {
  // The fused Q+K kernels only rotate every K head when numHeads is a whole multiple of
  // numKVHeads. Other GQA ratios must use the separate single-buffer launchers.
  if(numHeads % numKVHeads != 0)
    throw std::runtime_error("fused RoPE QK launchers require numHeads divisible by numKVHeads");
  int qTotalDim = qStride;
  int kTotalDim = kvStride;
  int totalHP = numHeads * numPairs;
  if(totalHP > 1024)
    throw std::runtime_error("customCudaApplyRoPEQKLearnableRecompute: numHeads*numPairs (" + std::to_string(totalHP) + ") exceeds the 1024 threads/block limit");
  if(numPairs % 4 == 0 && qHeadDim % 8 == 0 && qTotalDim % 8 == 0 && kTotalDim % 8 == 0 &&
     ((((uintptr_t)qBuf) | ((uintptr_t)kBuf)) & 15) == 0) {
    int totalTokens = batchSize * seqLen;
    int totalThreads = totalTokens * numKVHeads * (numPairs / 4);
    int nThreads = 256;
    applyRoPEQKLearnableRecomputeHalfVecKernel<<<(totalThreads + nThreads - 1) / nThreads, nThreads, 0, stream>>>(
      qBuf, kBuf, freqs, totalTokens, seqLen, numHeads, numKVHeads, qHeadDim, qTotalDim, kTotalDim, numPairs, nnXLen);
    return;
  }
  int threads = ((totalHP + 31) / 32) * 32;
  dim3 blocks(seqLen, batchSize, 1);
  applyRoPEQKLearnableRecomputeHalfKernel<<<blocks, threads, 0, stream>>>(
    qBuf, kBuf, freqs, batchSize, seqLen, numHeads, numKVHeads, qHeadDim, qTotalDim, kTotalDim, numPairs, nnXLen
  );
}

//Wrapper for the CUDA-only tensor-core flash attention (see cudaflashmma.cuh). On builds
//without it (ROCm), always reports unsupported so the caller falls back.
bool customCudaFlashAttentionMma(
  const half* Q, const half* K, const half* V, const half* mask, half* output,
  int batchSize, int seqLen, int numHeads, int numKVHeads, int qHeadDim, int vHeadDim,
  int qStride, int kvStride, bool fp16Accum, cudaStream_t stream
) {
#ifdef KATAGO_HAS_FLASH_MMA
  return launchFlashAttentionMma(
    Q, K, V, mask, output, batchSize, seqLen, numHeads, numKVHeads, qHeadDim, vHeadDim,
    qStride, kvStride, fp16Accum, stream);
#else
  (void)Q; (void)K; (void)V; (void)mask; (void)output;
  (void)batchSize; (void)seqLen; (void)numHeads; (void)numKVHeads; (void)qHeadDim; (void)vHeadDim;
  (void)qStride; (void)kvStride; (void)fp16Accum; (void)stream;
  return false;
#endif
}

bool customCudaFlashAttentionMmaSupportsShape(int numHeads, int numKVHeads, int qHeadDim, int vHeadDim) {
#ifdef KATAGO_HAS_FLASH_MMA
  return flashAttentionMmaSupportsShape(numHeads, numKVHeads, qHeadDim, vHeadDim);
#else
  (void)numHeads; (void)numKVHeads; (void)qHeadDim; (void)vHeadDim;
  return false;
#endif
}

bool customCudaFlashAttentionMmaSupported() {
#ifdef KATAGO_HAS_FLASH_MMA
  return flashAttentionMmaSupportedOnCurrentDevice();
#else
  return false;
#endif
}

//--------------------------------------------------------------------------------------------------------------
// FlashAttention-style scaled dot product attention with online softmax (tiled).
// Grid: (numQGroups, batchSize * numHeads), block: BLOCK_Q threads.
// Each thread handles Q_PER_THREAD query positions, separated by BLOCK_Q within a workgroup.
// BLOCK_KV K/V rows are loaded into shared memory and reused across BLOCK_Q*Q_PER_THREAD queries.
// Layout: BSHD row-major (see header). Templated on qHeadDim/vHeadDim so inner loops unroll.
//
// Coalescing notes: K/V row stride in memory is qHeadDim/vHeadDim (== inner D dim of BSHD), so the
// cooperative tile-load loop reads consecutive D values across the warp -> fully coalesced if
// qHeadDim is a multiple of 32 (or BLOCK_Q divides qHeadDim cleanly).

template<int qHeadDim, int vHeadDim, int BLOCK_Q, int BLOCK_KV, int Q_PER_THREAD, typename T>
__device__ __forceinline__
void flashAttentionTiledImpl(
  const T* Q, const T* K, const T* V, const T* mask, T* output,
  int seqLen, int numHeads, int numKVHeads, float scale
) {
  const int tid = threadIdx.x;
  const int qBlockStart = blockIdx.x * (BLOCK_Q * Q_PER_THREAD);
  const int bh = blockIdx.y;
  const int n = bh / numHeads;
  const int h = bh % numHeads;
  const int kvh = h * numKVHeads / numHeads;

  const int qTotalDim = numHeads * qHeadDim;
  const int kTotalDim = numKVHeads * qHeadDim;
  const int vTotalDim = numKVHeads * vHeadDim;
  const int oTotalDim = numHeads * vHeadDim;

  constexpr int K_TILE_STRIDE = qHeadDim;
  constexpr int V_TILE_STRIDE = vHeadDim;
  __shared__ float kTile[BLOCK_KV * K_TILE_STRIDE];
  __shared__ float vTile[BLOCK_KV * V_TILE_STRIDE];
  __shared__ float kMaskTile[BLOCK_KV];

  float qReg[Q_PER_THREAD * qHeadDim];
  float qMask[Q_PER_THREAD];
  float runningMax[Q_PER_THREAD];
  float runningSum[Q_PER_THREAD];
  float acc[Q_PER_THREAD * vHeadDim];

  // Load Q for the Q_PER_THREAD positions this thread owns.
  #pragma unroll
  for(int qi = 0; qi < Q_PER_THREAD; qi++) {
    int qPos = qBlockStart + qi * BLOCK_Q + tid;
    qMask[qi] = 0.0f;
    if(qPos < seqLen) {
      if(mask != NULL) {
        qMask[qi] = (float)mask[n * seqLen + qPos];
      } else {
        qMask[qi] = 1.0f;
      }
      if(qMask[qi] != 0.0f) {
        const T* qPtr = Q + ((size_t)n * seqLen + qPos) * qTotalDim + h * qHeadDim;
        #pragma unroll
        for(int d = 0; d < qHeadDim; d++) qReg[qi * qHeadDim + d] = (float)qPtr[d];
      }
    }
    runningMax[qi] = -1e30f;
    runningSum[qi] = 0.0f;
    #pragma unroll
    for(int d = 0; d < vHeadDim; d++) acc[qi * vHeadDim + d] = 0.0f;
  }

  // Iterate over K/V in BLOCK_KV-row tiles.
  for(int kvStart = 0; kvStart < seqLen; kvStart += BLOCK_KV) {
    // Cooperatively load K tile: BLOCK_KV rows of qHeadDim values (stride K_TILE_STRIDE).
    #pragma unroll
    for(int t = tid; t < BLOCK_KV * qHeadDim; t += BLOCK_Q) {
      int tileKPos = t / qHeadDim;
      int tileD = t % qHeadDim;
      int globalKPos = kvStart + tileKPos;
      float v = 0.0f;
      if(globalKPos < seqLen) {
        const T* kPtr = K + ((size_t)n * seqLen + globalKPos) * kTotalDim + kvh * qHeadDim;
        v = (float)kPtr[tileD];
      }
      kTile[tileKPos * K_TILE_STRIDE + tileD] = v;
    }
    // Cooperatively load V tile: BLOCK_KV rows of vHeadDim values (stride V_TILE_STRIDE).
    #pragma unroll
    for(int t = tid; t < BLOCK_KV * vHeadDim; t += BLOCK_Q) {
      int tileKPos = t / vHeadDim;
      int tileD = t % vHeadDim;
      int globalKPos = kvStart + tileKPos;
      float v = 0.0f;
      if(globalKPos < seqLen) {
        const T* vPtr = V + ((size_t)n * seqLen + globalKPos) * vTotalDim + kvh * vHeadDim;
        v = (float)vPtr[tileD];
      }
      vTile[tileKPos * V_TILE_STRIDE + tileD] = v;
    }
    // Cooperatively load mask tile.
    for(int t = tid; t < BLOCK_KV; t += BLOCK_Q) {
      int globalKPos = kvStart + t;
      float m = 0.0f;
      if(globalKPos < seqLen) {
        m = (mask != NULL) ? (float)mask[n * seqLen + globalKPos] : 1.0f;
      }
      kMaskTile[t] = m;
    }
    __syncthreads();

    int kvEnd = min(BLOCK_KV, seqLen - kvStart);

    // Each thread updates its Q_PER_THREAD queries against the shared K/V tile.
    #pragma unroll
    for(int qi = 0; qi < Q_PER_THREAD; qi++) {
      int qPos = qBlockStart + qi * BLOCK_Q + tid;
      if(qPos >= seqLen || qMask[qi] == 0.0f) continue;

      for(int tk = 0; tk < kvEnd; tk++) {
        if(kMaskTile[tk] == 0.0f) continue;

        float dot = 0.0f;
        #pragma unroll
        for(int d = 0; d < qHeadDim; d++) {
          dot += qReg[qi * qHeadDim + d] * kTile[tk * K_TILE_STRIDE + d];
        }
        dot *= scale;

        float newMax = fmaxf(runningMax[qi], dot);
        float expOldMax = __expf(runningMax[qi] - newMax);
        float expCur = __expf(dot - newMax);

        #pragma unroll
        for(int d = 0; d < vHeadDim; d++) {
          acc[qi * vHeadDim + d] = acc[qi * vHeadDim + d] * expOldMax + expCur * vTile[tk * V_TILE_STRIDE + d];
        }
        runningSum[qi] = runningSum[qi] * expOldMax + expCur;
        runningMax[qi] = newMax;
      }
    }
    __syncthreads();
  }

  // Write outputs.
  #pragma unroll
  for(int qi = 0; qi < Q_PER_THREAD; qi++) {
    int qPos = qBlockStart + qi * BLOCK_Q + tid;
    if(qPos >= seqLen) continue;
    T* outRow = output + ((size_t)n * seqLen + qPos) * oTotalDim + h * vHeadDim;
    if(qMask[qi] == 0.0f) {
      #pragma unroll
      for(int d = 0; d < vHeadDim; d++) outRow[d] = (T)0.0f;
    } else {
      float invSum = (runningSum[qi] > 0.0f) ? (1.0f / runningSum[qi]) : 0.0f;
      #pragma unroll
      for(int d = 0; d < vHeadDim; d++) outRow[d] = (T)(acc[qi * vHeadDim + d] * invSum);
    }
  }
}

template<int qHeadDim, int vHeadDim, int BLOCK_Q, int BLOCK_KV, int Q_PER_THREAD>
__global__
void flashAttentionKernelFloat(
  const float* Q, const float* K, const float* V, const float* mask, float* output,
  int seqLen, int numHeads, int numKVHeads, float scale
) {
  flashAttentionTiledImpl<qHeadDim, vHeadDim, BLOCK_Q, BLOCK_KV, Q_PER_THREAD, float>(
    Q, K, V, mask, output, seqLen, numHeads, numKVHeads, scale);
}

template<int qHeadDim, int vHeadDim, int BLOCK_Q, int BLOCK_KV, int Q_PER_THREAD>
__global__
void flashAttentionKernelHalf(
  const half* Q, const half* K, const half* V, const half* mask, half* output,
  int seqLen, int numHeads, int numKVHeads, float scale
) {
#ifdef KATAGO_GPU_SUPPORTS_FP16
  flashAttentionTiledImpl<qHeadDim, vHeadDim, BLOCK_Q, BLOCK_KV, Q_PER_THREAD, half>(
    Q, K, V, mask, output, seqLen, numHeads, numKVHeads, scale);
#endif
}

// Dispatch: pick template instantiation by (qHeadDim, vHeadDim). Add more shapes as needed.

#define FA_LAUNCH_FLOAT(QD, VD, BQ, BKV, QPT)                                   \
  do {                                                                          \
    int totalQPerBlock = (BQ) * (QPT);                                          \
    dim3 grid((seqLen + totalQPerBlock - 1) / totalQPerBlock, batchSize * numHeads); \
    flashAttentionKernelFloat<(QD), (VD), (BQ), (BKV), (QPT)><<<grid, (BQ), 0, stream>>>( \
      Q, K, V, mask, output, seqLen, numHeads, numKVHeads, scale);              \
  } while(0)

#define FA_LAUNCH_HALF(QD, VD, BQ, BKV, QPT)                                    \
  do {                                                                          \
    int totalQPerBlock = (BQ) * (QPT);                                          \
    dim3 grid((seqLen + totalQPerBlock - 1) / totalQPerBlock, batchSize * numHeads); \
    flashAttentionKernelHalf<(QD), (VD), (BQ), (BKV), (QPT)><<<grid, (BQ), 0, stream>>>(  \
      Q, K, V, mask, output, seqLen, numHeads, numKVHeads, scale);              \
  } while(0)

void customCudaFlashAttention(
  const float* Q, const float* K, const float* V, const float* mask, float* output,
  int batchSize, int seqLen, int numHeads, int numKVHeads, int qHeadDim, int vHeadDim, cudaStream_t stream
) {
  if(batchSize * numHeads > 65535)
    throw std::runtime_error("customCudaFlashAttention: batchSize * numHeads too large");
  float scale = 1.0f / sqrtf((float)qHeadDim);
  // Only (qHeadDim,vHeadDim) pairs that stay comfortably under the 255-register-per-thread cap on
  // EVERY target arch are instantiated. The per-thread qReg[qHeadDim]+acc[vHeadDim] arrays (at
  // Q_PER_THREAD=1) dominate register use, and ptxas allocation varies by arch: pairs with a head dim
  // >= 96 measure ~226-254 regs on sm_80 (clean) but spill on sm_120 (Blackwell), a perf cliff. So
  // 96/64, 64/96, 96/96, 128/64, 64/128 and 128/128 are deliberately left unsupported until the
  // kernel is restructured (e.g. accumulator/Q tiles in shared memory) to fit large dims under the
  // cap on all archs. BLOCK_Q/BLOCK_KV tuning can't fix this (the spill is from the per-thread arrays).
  if(qHeadDim == 32 && vHeadDim == 32) FA_LAUNCH_FLOAT(32, 32, 128, 32, 1);
  else if(qHeadDim == 32 && vHeadDim == 16) FA_LAUNCH_FLOAT(32, 16, 128, 32, 1);
  else if(qHeadDim == 64 && vHeadDim == 64) FA_LAUNCH_FLOAT(64, 64, 128, 32, 1);
  else if(qHeadDim == 64 && vHeadDim == 32) FA_LAUNCH_FLOAT(64, 32, 128, 32, 1);
  else if(qHeadDim == 32 && vHeadDim == 64) FA_LAUNCH_FLOAT(32, 64, 128, 32, 1);
  else throw std::runtime_error("customCudaFlashAttention: unsupported (qHeadDim,vHeadDim) combination");
}
void customCudaFlashAttention(
  const half* Q, const half* K, const half* V, const half* mask, half* output,
  int batchSize, int seqLen, int numHeads, int numKVHeads, int qHeadDim, int vHeadDim, cudaStream_t stream
) {
  if(batchSize * numHeads > 65535)
    throw std::runtime_error("customCudaFlashAttention: batchSize * numHeads too large");
  float scale = 1.0f / sqrtf((float)qHeadDim);
  // See the float overload above for why only these small pairs are instantiated (255-register cap,
  // arch-dependent spills for head dims >= 96).
  if(qHeadDim == 32 && vHeadDim == 32) FA_LAUNCH_HALF(32, 32, 128, 32, 1);
  else if(qHeadDim == 32 && vHeadDim == 16) FA_LAUNCH_HALF(32, 16, 128, 32, 1);
  else if(qHeadDim == 64 && vHeadDim == 64) FA_LAUNCH_HALF(64, 64, 128, 32, 1);
  else if(qHeadDim == 64 && vHeadDim == 32) FA_LAUNCH_HALF(64, 32, 128, 32, 1);
  else if(qHeadDim == 32 && vHeadDim == 64) FA_LAUNCH_HALF(32, 64, 128, 32, 1);
  else throw std::runtime_error("customCudaFlashAttention: unsupported (qHeadDim,vHeadDim) combination");
}

#undef FA_LAUNCH_FLOAT
#undef FA_LAUNCH_HALF

//--------------------------------------------------------------------------------------------------------------
// Convert mask [batchSize, seqLen] (0/1) into a fully-materialized additive attention bias of shape
// [batchSize, seqLen, seqLen] suitable for cuDNN SDPA's `[B, 1, S, S]` bias input.
//   bias[b, q, k] = (mask[b, k] != 0 ? 0 : -3e4).
// Note: the q dim is fully replicated since the mask only depends on k.
//
// The constant must be a large finite negative to avoid any chance of misbehavior in
// cuDNN's softmax, and it must fit in fp16 (max ~65504) since the bias tensor's dtype must match
// Q/K/V's. We use -3e4, the largest round value that leaves fp16 headroom for the model's own
// logits on top. Measured logit magnitudes on real models as of mid-2026 are < ~500.
//
// Threading: one thread per (b, q, k). Inner-most (warp) axis = k so we write contiguous bytes per
// (b, q) row. Each thread broadcast-reads mask[b, k], so within a warp all 32 lanes read consecutive
// halfs from mask[b, k..k+32) - fully coalesced.

__global__
void maskToAttnBiasFullKernel(const float* mask, float* outBias, int seqLen) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  int q = blockIdx.y;
  int b = blockIdx.z;
  if(k >= seqLen)
    return;
  float m = mask[b * seqLen + k];
  outBias[((size_t)b * seqLen + q) * seqLen + k] = (m != 0.0f) ? 0.0f : -3e4f;
}

__global__
void maskToAttnBiasFullHalfKernel(const half* mask, half* outBias, int seqLen) {
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  int q = blockIdx.y;
  int b = blockIdx.z;
  if(k >= seqLen)
    return;
  float m = __half2float(mask[b * seqLen + k]);
  outBias[((size_t)b * seqLen + q) * seqLen + k] = __float2half((m != 0.0f) ? 0.0f : -3e4f);
#endif
}

void customCudaMaskToAttnBiasFull(const float* mask, float* outBias, int batchSize, int seqLen, cudaStream_t stream) {
  if(batchSize <= 0 || seqLen <= 0)
    return;
  int threads = 128;
  dim3 blocks((seqLen + threads - 1) / threads, seqLen, batchSize);
  maskToAttnBiasFullKernel<<<blocks, threads, 0, stream>>>(mask, outBias, seqLen);
}
void customCudaMaskToAttnBiasFull(const half* mask, half* outBias, int batchSize, int seqLen, cudaStream_t stream) {
  if(batchSize <= 0 || seqLen <= 0)
    return;
  int threads = 128;
  dim3 blocks((seqLen + threads - 1) / threads, seqLen, batchSize);
  maskToAttnBiasFullHalfKernel<<<blocks, threads, 0, stream>>>(mask, outBias, seqLen);
}

//--------------------------------------------------------------------------------------------------------------
// SwiGLU: out[i] = SiLU(a[i]) * b[i]

__global__
void swiGLUKernel(const float* a, const float* b, float* out, int size)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if(idx < size) {
    out[idx] = siluf(a[idx]) * b[idx];
  }
}

// Grid-stride pattern (mirrors OpenCL transformerSwiGLU): each thread handles ELTS_PER_THREAD
// half2 pairs separated by blockDim.x. swiGLU is purely memory-bound, so the win is issuing wide
// (32-bit half2) loads/stores instead of scalar 16-bit ones to better use memory bandwidth.
// Operates on pairCount = size/2 half2 elements; a scalar tail handles an odd final element.
template<int ELTS_PER_THREAD>
__global__
void swiGLUHalfStrideKernel(const half* a, const half* b, half* out, int size)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  const half2* a2 = reinterpret_cast<const half2*>(a);
  const half2* b2 = reinterpret_cast<const half2*>(b);
  half2* out2 = reinterpret_cast<half2*>(out);
  int pairCount = size >> 1;
  int tileStart = blockIdx.x * blockDim.x * ELTS_PER_THREAD;
  int lid = threadIdx.x;
  #pragma unroll
  for(int d = 0; d < ELTS_PER_THREAD; d++) {
    int p = tileStart + d * blockDim.x + lid;
    if(p < pairCount) {
      half2 av = a2[p];
      half2 bv = b2[p];
      float a0 = __half2float(__low2half(av));
      float a1 = __half2float(__high2half(av));
      float b0 = __half2float(__low2half(bv));
      float b1 = __half2float(__high2half(bv));
      out2[p] = __halves2half2(__float2half(siluf(a0) * b0), __float2half(siluf(a1) * b1));
    }
  }
  // Tail: if size is odd, the last element isn't covered by any half2 pair. Handle it once.
  if((size & 1) != 0) {
    int last = size - 1;
    if(blockIdx.x == 0 && lid == 0) {
      float av = __half2float(a[last]);
      float bv = __half2float(b[last]);
      out[last] = __float2half(siluf(av) * bv);
    }
  }
#else
  (void)a; (void)b; (void)out; (void)size;
#endif
}

void customCudaSwiGLU(const float* a, const float* b, float* out, int size, cudaStream_t stream) {
  if(size <= 0)
    return;
  int threads = targetNumThreads;
  int blocks = (size + threads - 1) / threads;
  swiGLUKernel<<<blocks, threads, 0, stream>>>(a, b, out, size);
}
#ifdef KATAGO_GPU_HIP
// Vectorized variant over rows (ROCm only, see applyCScaleBiasNHWCHalfVec8Kernel): out[r][c] =
// SiLU(a[r][c]) * b[r][c] for c < cols, every operand at row stride rowStride (elements), one thread
// per 8 consecutive elements with 16-byte accesses. Same per-element arithmetic as the kernel above.
__global__
void swiGLURowsHalfVec8Kernel(const half* a, const half* b, half* out, int rows, int cols, int rowStride)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  const int c8Size = cols / 8;
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if(t >= rows * c8Size)
    return;
  const int r = t / c8Size;
  const int c = (t - r * c8Size) * 8;
  const size_t offset = (size_t)r * rowStride + c;
  uint4 av = *(const uint4*)(a + offset);
  const uint4 bv = *(const uint4*)(b + offset);
  half* ha = (half*)&av;
  const half* hb = (const half*)&bv;
  #pragma unroll
  for(int e = 0; e < 8; e++)
    ha[e] = __float2half(siluf(__half2float(ha[e])) * __half2float(hb[e]));
  *(uint4*)(out + offset) = av;
#else
  (void)a; (void)b; (void)out; (void)rows; (void)cols; (void)rowStride;
#endif
}

static void launchSwiGLURowsHalfVec8(const half* a, const half* b, half* out, int rows, int cols, int rowStride, cudaStream_t stream) {
  const int total = rows * (cols / 8);
  const int threads = 256;
  swiGLURowsHalfVec8Kernel<<<(total + threads - 1) / threads, threads, 0, stream>>>(a, b, out, rows, cols, rowStride);
}
#endif  // KATAGO_GPU_HIP

void customCudaSwiGLU(const half* a, const half* b, half* out, int size, cudaStream_t stream) {
  if(size <= 0)
    return;
#ifdef KATAGO_GPU_HIP
  // Contiguous operands are a single row for the vectorized kernel, about 1.5x faster at the
  // transformer FFN sizes of small batches.
  if(size % 8 == 0 && isAligned16(a) && isAligned16(b) && isAligned16(out)) {
    launchSwiGLURowsHalfVec8(a, b, out, 1, size, size, stream);
    return;
  }
#endif
  constexpr int ELTS_PER_THREAD = 4;  // half2 pairs per thread
  int threads = 256;
  int pairCount = size >> 1;
  int blocks = (pairCount + threads * ELTS_PER_THREAD - 1) / (threads * ELTS_PER_THREAD);
  if(blocks < 1) blocks = 1;  // ensure the odd-size tail still gets a block
  swiGLUHalfStrideKernel<ELTS_PER_THREAD><<<blocks, threads, 0, stream>>>(a, b, out, size);
}
#ifdef KATAGO_GPU_HIP
void customCudaSwiGLURows(const half* a, const half* b, half* out, int rows, int cols, int rowStride, cudaStream_t stream) {
  if(rows <= 0 || cols <= 0)
    return;
  if(cols % 8 != 0 || rowStride % 8 != 0 || !isAligned16(a) || !isAligned16(b) || !isAligned16(out))
    throw std::runtime_error("customCudaSwiGLURows: cols and rowStride must be multiples of 8, pointers 16-byte aligned");
  if((long long)rows * (cols / 8) >= (1LL << 31))
    throw std::runtime_error("customCudaSwiGLURows: too many elements");
  launchSwiGLURowsHalfVec8(a, b, out, rows, cols, rowStride, stream);
}
#endif

//--------------------------------------------------------------------------------------------------------------
// Masked residual add: trunk[i] += residual[i] * mask[spatial_idx]
// NCHW: trunk/residual [n, c, xy], mask [n, xy]
// NHWC: trunk/residual [n, xy, c], mask [n, xy]

__global__
void maskedResidualAddNCHWKernel(float* trunk, const float* residual, const float* mask, int cSize, int xySize)
{
  int xyIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int cIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(xyIdx >= xySize || cIdx >= cSize)
    return;
  int idx = (nIdx * cSize + cIdx) * xySize + xyIdx;
  float m = (mask != NULL) ? mask[nIdx * xySize + xyIdx] : 1.0f;
  trunk[idx] += residual[idx] * m;
}

__global__
void maskedResidualAddNCHWHalfKernel(half* trunk, const half* residual, const half* mask, int cSize, int xySize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int xyIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int cIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(xyIdx >= xySize || cIdx >= cSize)
    return;
  int idx = (nIdx * cSize + cIdx) * xySize + xyIdx;
  float m = (mask != NULL) ? __half2float(mask[nIdx * xySize + xyIdx]) : 1.0f;
  trunk[idx] = __float2half(__half2float(trunk[idx]) + __half2float(residual[idx]) * m);
#else
  //Do nothing, FP16 not supported
#endif
}

void customCudaMaskedResidualAddNCHW(float* trunk, const float* residual, const float* mask, int nSize, int cSize, int xySize, cudaStream_t stream) {
  if(nSize > 65535)
    throw std::runtime_error("customCudaMaskedResidualAddNCHW: nSize too large");
  checkBufferIndexFitsInt(nSize, cSize, xySize, "customCudaMaskedResidualAddNCHW");
  int xyThreads, xyBlocks, cThreads, cBlocks;
  splitThreadsAcrossDim01(xySize, cSize, xyThreads, xyBlocks, cThreads, cBlocks);
  dim3 grid(xyBlocks, cBlocks, nSize);
  dim3 threads(xyThreads, cThreads, 1);
  maskedResidualAddNCHWKernel<<<grid, threads, 0, stream>>>(trunk, residual, mask, cSize, xySize);
}
void customCudaMaskedResidualAddNCHW(half* trunk, const half* residual, const half* mask, int nSize, int cSize, int xySize, cudaStream_t stream) {
  if(nSize > 65535)
    throw std::runtime_error("customCudaMaskedResidualAddNCHW: nSize too large");
  checkBufferIndexFitsInt(nSize, cSize, xySize, "customCudaMaskedResidualAddNCHW");
  int xyThreads, xyBlocks, cThreads, cBlocks;
  splitThreadsAcrossDim01(xySize, cSize, xyThreads, xyBlocks, cThreads, cBlocks);
  dim3 grid(xyBlocks, cBlocks, nSize);
  dim3 threads(xyThreads, cThreads, 1);
  maskedResidualAddNCHWHalfKernel<<<grid, threads, 0, stream>>>(trunk, residual, mask, cSize, xySize);
}

__global__
void maskedResidualAddNHWCKernel(float* trunk, const float* residual, const float* mask, int xySize, int cSize)
{
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int xyIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx >= cSize || xyIdx >= xySize)
    return;
  int idx = (nIdx * xySize + xyIdx) * cSize + cIdx;
  float m = (mask != NULL) ? mask[nIdx * xySize + xyIdx] : 1.0f;
  trunk[idx] += residual[idx] * m;
}

__global__
void maskedResidualAddNHWCHalfKernel(half* trunk, const half* residual, const half* mask, int xySize, int cSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int cIdx = blockIdx.x * blockDim.x + threadIdx.x;
  int xyIdx = blockIdx.y * blockDim.y + threadIdx.y;
  int nIdx = blockIdx.z;
  if(cIdx >= cSize || xyIdx >= xySize)
    return;
  int idx = (nIdx * xySize + xyIdx) * cSize + cIdx;
  float m = (mask != NULL) ? __half2float(mask[nIdx * xySize + xyIdx]) : 1.0f;
  trunk[idx] = __float2half(__half2float(trunk[idx]) + __half2float(residual[idx]) * m);
#else
  //Do nothing, FP16 not supported
#endif
}

void customCudaMaskedResidualAddNHWC(float* trunk, const float* residual, const float* mask, int nSize, int xySize, int cSize, cudaStream_t stream) {
  if(nSize > 65535)
    throw std::runtime_error("customCudaMaskedResidualAddNHWC: nSize too large");
  checkBufferIndexFitsInt(nSize, xySize, cSize, "customCudaMaskedResidualAddNHWC");
  int cThreads, cBlocks, xyThreads, xyBlocks;
  splitThreadsAcrossDim01(cSize, xySize, cThreads, cBlocks, xyThreads, xyBlocks);
  dim3 grid(cBlocks, xyBlocks, nSize);
  dim3 threads(cThreads, xyThreads, 1);
  maskedResidualAddNHWCKernel<<<grid, threads, 0, stream>>>(trunk, residual, mask, xySize, cSize);
}
#ifdef KATAGO_GPU_HIP
// Vectorized variant (ROCm only, see applyCScaleBiasNHWCHalfVec8Kernel): one thread per 8
// consecutive channels (16-byte accesses), same arithmetic.
__global__
void maskedResidualAddNHWCHalfVec8Kernel(half* trunk, const half* residual, const half* mask, int numPositions, int cSize)
{
#ifdef KATAGO_GPU_SUPPORTS_FP16
  const int c8Size = cSize / 8;
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if(t >= numPositions * c8Size)
    return;
  const int pos = t / c8Size;
  const float m = (mask != NULL) ? __half2float(mask[pos]) : 1.0f;
  uint4 tv = ((const uint4*)trunk)[t];
  const uint4 rv = ((const uint4*)residual)[t];
  half* ht = (half*)&tv;
  const half* hr = (const half*)&rv;
  #pragma unroll
  for(int e = 0; e < 8; e++)
    ht[e] = __float2half(__half2float(ht[e]) + __half2float(hr[e]) * m);
  ((uint4*)trunk)[t] = tv;
#else
  //Do nothing, FP16 not supported
#endif
}
#endif

void customCudaMaskedResidualAddNHWC(half* trunk, const half* residual, const half* mask, int nSize, int xySize, int cSize, cudaStream_t stream) {
  if(nSize > 65535)
    throw std::runtime_error("customCudaMaskedResidualAddNHWC: nSize too large");
  checkBufferIndexFitsInt(nSize, xySize, cSize, "customCudaMaskedResidualAddNHWC");
#ifdef KATAGO_GPU_HIP
  if(cSize % 8 == 0 && isAligned16(trunk) && isAligned16(residual)) {
    const int total = nSize * xySize * (cSize / 8);
    maskedResidualAddNHWCHalfVec8Kernel<<<(total + 255) / 256, 256, 0, stream>>>(trunk, residual, mask, nSize * xySize, cSize);
    return;
  }
#endif
  int cThreads, cBlocks, xyThreads, xyBlocks;
  splitThreadsAcrossDim01(cSize, xySize, cThreads, cBlocks, xyThreads, xyBlocks);
  dim3 grid(cBlocks, xyBlocks, nSize);
  dim3 threads(cThreads, xyThreads, 1);
  maskedResidualAddNHWCHalfKernel<<<grid, threads, 0, stream>>>(trunk, residual, mask, xySize, cSize);
}

//--------------------------------------------------------------------------------------------------------------
// RMSNorm with gamma/beta/activation (for trunk tip, non-spatial mode).
// NHWC: input/output [n, xy, c], gamma/beta [c], mask [n, xy]
// Each block handles one (n, xy) position.

__global__
void rmsNormGammaBetaNHWCKernel(
  const float* in, float* out, const float* gamma, const float* beta, const float* mask,
  int nSize, int xySize, int cSize, float epsilon, int activation
) {
  extern __shared__ float rmsShared[];
  int pos = blockIdx.x; // n * xySize + xy
  int tid = threadIdx.x;
  int n = pos / xySize;
  int xy = pos % xySize;
  if(n >= nSize)
    return;

  float maskVal = (mask != NULL) ? mask[n * xySize + xy] : 1.0f;

  const float* inRow = in + (size_t)pos * cSize;

  float acc = 0.0f;
  for(int c = tid; c < cSize; c += blockDim.x) {
    float val = inRow[c] * maskVal;
    acc += val * val;
  }
  rmsShared[tid] = acc;
  __syncthreads();
  for(int s = blockDim.x / 2; s > 0; s >>= 1) {
    if(tid < s) rmsShared[tid] += rmsShared[tid + s];
    __syncthreads();
  }
  float rms = rsqrtf(rmsShared[0] / (float)cSize + epsilon);

  float* outRow = out + (size_t)pos * cSize;
  for(int c = tid; c < cSize; c += blockDim.x) {
    float val = inRow[c] * maskVal * rms * gamma[c] + beta[c];
    if(activation == ACTIVATION_RELU) val = fmaxf(val, 0.0f);
    else if(activation == ACTIVATION_MISH) val = mishf(val);
    else if(activation == ACTIVATION_SILU) val = siluf(val);
    val *= maskVal;
    outRow[c] = val;
  }
}

// Lane count of a warp (CUDA) / wavefront (ROCm), for device code. On CUDA this is a literal so
// the reduction unrolls and the warp-id arithmetic stays a shift. On ROCm it has to be the runtime
// warpSize: wavefronts are 64 lanes on CDNA and either width on RDNA, and one binary can target
// both, so there is no compile-time answer.
#ifdef KATAGO_GPU_CUDA
#define KATAGO_WARP_LANES 32
#else
#define KATAGO_WARP_LANES warpSize
#endif

// Sum one value per lane across a warp/wavefront.
__device__ __forceinline__ float warpReduceSumFloat(float acc) {
#ifdef KATAGO_GPU_CUDA
  #pragma unroll
  for(int off = KATAGO_WARP_LANES / 2; off > 0; off >>= 1)
    acc += __shfl_xor_sync(0xffffffffu, acc, off);
#else
  for(int off = KATAGO_WARP_LANES / 2; off > 0; off >>= 1)
    acc += __shfl_xor(acc, off);
#endif
  return acc;
}

// Thread-block sizes for the shuffle-reducing kernels below must be a whole number of warps. This
// is the host-side multiple to round to: 64 on ROCm regardless of the actual wavefront width,
// which is a multiple of 32 and so is warp-aligned on wave32 RDNA as well.
#ifdef KATAGO_GPU_CUDA
static constexpr int gpuWarpBlockMultiple = 32;
#else
static constexpr int gpuWarpBlockMultiple = 64;
#endif

// Vectorized half2 path: each thread loads ELTS_PER_THREAD half2 values (= 2*ELTS_PER_THREAD halfs).
// Block size = cSize / (2 * ELTS_PER_THREAD), which the launcher only picks when it is a whole
// number of warps. In-row values are kept in registers across the two passes so the kernel reads
// `in` only once. Per-warp shuffle reduction, then one inter-warp reduction in shared memory.
//
// Requires cSize % (2 * ELTS_PER_THREAD) == 0.

template<int ELTS_PER_THREAD>
__global__
void rmsNormGammaBetaNHWCHalfVecKernel(
  const half* in, half* out, const half* gamma, const half* beta, const half* mask,
  int nSize, int xySize, int cSize, float epsilon, int activation
) {
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int pos = blockIdx.x;
  int tid = threadIdx.x;
  int n = pos / xySize;
  int xy = pos % xySize;
  if(n >= nSize)
    return;

  constexpr int VALS_PER_THREAD = 2 * ELTS_PER_THREAD;
  float maskVal = (mask != NULL) ? __half2float(mask[n * xySize + xy]) : 1.0f;

  const half2* inRow2 = reinterpret_cast<const half2*>(in + (size_t)pos * cSize);
  const half2* gamma2 = reinterpret_cast<const half2*>(gamma);
  const half2* beta2  = reinterpret_cast<const half2*>(beta);
  half2* outRow2 = reinterpret_cast<half2*>(out + (size_t)pos * cSize);

  // Stage 1: load all of this thread's values into registers, compute sum of squares.
  float vals[VALS_PER_THREAD];
  float acc = 0.0f;
  #pragma unroll
  for(int e = 0; e < ELTS_PER_THREAD; e++) {
    int idx2 = tid + e * blockDim.x;       // half2-pair index
    half2 v2 = inRow2[idx2];
    float v0 = __half2float(__low2half(v2)) * maskVal;
    float v1 = __half2float(__high2half(v2)) * maskVal;
    vals[2*e]     = v0;
    vals[2*e + 1] = v1;
    acc += v0 * v0 + v1 * v1;
  }

  // Stage 2: warp reduce, then inter-warp reduce via shared memory.
  acc = warpReduceSumFloat(acc);
  __shared__ float warpSums[32];  // blockDim is capped at 512, so at most 16 warps are used.
  int warpId = tid / KATAGO_WARP_LANES;
  int laneId = tid % KATAGO_WARP_LANES;
  if(laneId == 0) warpSums[warpId] = acc;
  __syncthreads();

  // First warp combines per-warp sums. blockDim is at most 512 and a warp is at least 32 lanes,
  // so numWarps is at most 16 and always fits in one warp.
  int numWarps = ((int)blockDim.x + KATAGO_WARP_LANES - 1) / KATAGO_WARP_LANES;
  float total = 0.0f;
  if(tid < numWarps) total = warpSums[tid];
  if(tid < KATAGO_WARP_LANES) {
    total = warpReduceSumFloat(total);
    if(tid == 0) warpSums[0] = total;
  }
  __syncthreads();
  float rms = rsqrtf(warpSums[0] / (float)cSize + epsilon);

  // Stage 3: compute output, reusing `vals` from registers.
  #pragma unroll
  for(int e = 0; e < ELTS_PER_THREAD; e++) {
    int idx2 = tid + e * blockDim.x;
    half2 g2 = gamma2[idx2];
    half2 b2 = beta2[idx2];
    float g0 = __half2float(__low2half(g2));
    float g1 = __half2float(__high2half(g2));
    float b0 = __half2float(__low2half(b2));
    float b1 = __half2float(__high2half(b2));
    float o0 = vals[2*e]     * rms * g0 + b0;
    float o1 = vals[2*e + 1] * rms * g1 + b1;
    if(activation == ACTIVATION_RELU) {
      o0 = fmaxf(o0, 0.0f);
      o1 = fmaxf(o1, 0.0f);
    } else if(activation == ACTIVATION_MISH) {
      o0 = mishf(o0);
      o1 = mishf(o1);
    } else if(activation == ACTIVATION_SILU) {
      o0 = siluf(o0);
      o1 = siluf(o1);
    }
    o0 *= maskVal;
    o1 *= maskVal;
    outRow2[idx2] = __halves2half2(__float2half(o0), __float2half(o1));
  }
#else
  (void)in; (void)out; (void)gamma; (void)beta; (void)mask;
  (void)nSize; (void)xySize; (void)cSize; (void)epsilon; (void)activation;
#endif
}

// Generic (scalar) fallback for shapes the vectorized path can't handle.
__global__
void rmsNormGammaBetaNHWCHalfKernel(
  const half* in, half* out, const half* gamma, const half* beta, const half* mask,
  int nSize, int xySize, int cSize, float epsilon, int activation
) {
#ifdef KATAGO_GPU_SUPPORTS_FP16
  extern __shared__ float rmsShared[];
  int pos = blockIdx.x;
  int tid = threadIdx.x;
  int n = pos / xySize;
  int xy = pos % xySize;
  if(n >= nSize)
    return;

  float maskVal = (mask != NULL) ? __half2float(mask[n * xySize + xy]) : 1.0f;

  const half* inRow = in + (size_t)pos * cSize;

  float acc = 0.0f;
  for(int c = tid; c < cSize; c += blockDim.x) {
    float val = __half2float(inRow[c]) * maskVal;
    acc += val * val;
  }
  rmsShared[tid] = acc;
  __syncthreads();
  for(int s = blockDim.x / 2; s > 0; s >>= 1) {
    if(tid < s) rmsShared[tid] += rmsShared[tid + s];
    __syncthreads();
  }
  float rms = rsqrtf(rmsShared[0] / (float)cSize + epsilon);

  half* outRow = out + (size_t)pos * cSize;
  for(int c = tid; c < cSize; c += blockDim.x) {
    float val = __half2float(inRow[c]) * maskVal * rms * __half2float(gamma[c]) + __half2float(beta[c]);
    if(activation == ACTIVATION_RELU) val = fmaxf(val, 0.0f);
    else if(activation == ACTIVATION_MISH) val = mishf(val);
    else if(activation == ACTIVATION_SILU) val = siluf(val);
    val *= maskVal;
    outRow[c] = __float2half(val);
  }
#else
  //Do nothing, FP16 not supported
#endif
}

// Fused masked residual add + RMSNorm: trunk += delta * mask (rounded to storage precision),
// then RMSNorm of the updated trunk into out. Numerically identical to
// customCudaMaskedResidualAddNHWC followed by customCudaRMSNormGammaBetaNHWC, but reads the
// data once instead of twice plus an extra round trip. out may alias delta: each row's delta
// values are fully consumed before anything is written to that row of out.

__global__
void residualAddRmsNormGammaBetaNHWCKernel(
  float* trunk, const float* delta, float* out, const float* gamma, const float* beta, const float* mask,
  int nSize, int xySize, int cSize, float epsilon, int activation
) {
  extern __shared__ float rmsShared[];
  int pos = blockIdx.x;
  int tid = threadIdx.x;
  int n = pos / xySize;
  int xy = pos % xySize;
  if(n >= nSize)
    return;

  float maskVal = (mask != NULL) ? mask[n * xySize + xy] : 1.0f;

  float* trunkRow = trunk + (size_t)pos * cSize;
  const float* deltaRow = delta + (size_t)pos * cSize;

  float acc = 0.0f;
  for(int c = tid; c < cSize; c += blockDim.x) {
    float t = trunkRow[c] + deltaRow[c] * maskVal;
    trunkRow[c] = t;
    float val = t * maskVal;
    acc += val * val;
  }
  rmsShared[tid] = acc;
  __syncthreads();
  for(int s = blockDim.x / 2; s > 0; s >>= 1) {
    if(tid < s) rmsShared[tid] += rmsShared[tid + s];
    __syncthreads();
  }
  float rms = rsqrtf(rmsShared[0] / (float)cSize + epsilon);

  float* outRow = out + (size_t)pos * cSize;
  for(int c = tid; c < cSize; c += blockDim.x) {
    float val = trunkRow[c] * maskVal * rms * gamma[c] + beta[c];
    if(activation == ACTIVATION_RELU) val = fmaxf(val, 0.0f);
    else if(activation == ACTIVATION_MISH) val = mishf(val);
    else if(activation == ACTIVATION_SILU) val = siluf(val);
    val *= maskVal;
    outRow[c] = val;
  }
}

__global__
void residualAddRmsNormGammaBetaNHWCHalfKernel(
  half* trunk, const half* delta, half* out, const half* gamma, const half* beta, const half* mask,
  int nSize, int xySize, int cSize, float epsilon, int activation
) {
#ifdef KATAGO_GPU_SUPPORTS_FP16
  extern __shared__ float rmsShared[];
  int pos = blockIdx.x;
  int tid = threadIdx.x;
  int n = pos / xySize;
  int xy = pos % xySize;
  if(n >= nSize)
    return;

  float maskVal = (mask != NULL) ? __half2float(mask[n * xySize + xy]) : 1.0f;

  half* trunkRow = trunk + (size_t)pos * cSize;
  const half* deltaRow = delta + (size_t)pos * cSize;

  float acc = 0.0f;
  for(int c = tid; c < cSize; c += blockDim.x) {
    // Round through half so the stored trunk and the norm input match the unfused kernels.
    half th = __float2half(__half2float(trunkRow[c]) + __half2float(deltaRow[c]) * maskVal);
    trunkRow[c] = th;
    float val = __half2float(th) * maskVal;
    acc += val * val;
  }
  rmsShared[tid] = acc;
  __syncthreads();
  for(int s = blockDim.x / 2; s > 0; s >>= 1) {
    if(tid < s) rmsShared[tid] += rmsShared[tid + s];
    __syncthreads();
  }
  float rms = rsqrtf(rmsShared[0] / (float)cSize + epsilon);

  half* outRow = out + (size_t)pos * cSize;
  for(int c = tid; c < cSize; c += blockDim.x) {
    float val = __half2float(trunkRow[c]) * maskVal * rms * __half2float(gamma[c]) + __half2float(beta[c]);
    if(activation == ACTIVATION_RELU) val = fmaxf(val, 0.0f);
    else if(activation == ACTIVATION_MISH) val = mishf(val);
    else if(activation == ACTIVATION_SILU) val = siluf(val);
    val *= maskVal;
    outRow[c] = __float2half(val);
  }
#else
  //Do nothing, FP16 not supported
#endif
}

// Vectorized variant of the fused kernel, mirroring rmsNormGammaBetaNHWCHalfVecKernel
// (same layout and reduction, see the comments there).
template<int ELTS_PER_THREAD>
__global__
void residualAddRmsNormGammaBetaNHWCHalfVecKernel(
  half* trunk, const half* delta, half* out, const half* gamma, const half* beta, const half* mask,
  int nSize, int xySize, int cSize, float epsilon, int activation
) {
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int pos = blockIdx.x;
  int tid = threadIdx.x;
  int n = pos / xySize;
  int xy = pos % xySize;
  if(n >= nSize)
    return;

  constexpr int VALS_PER_THREAD = 2 * ELTS_PER_THREAD;
  float maskVal = (mask != NULL) ? __half2float(mask[n * xySize + xy]) : 1.0f;

  half2* trunkRow2 = reinterpret_cast<half2*>(trunk + (size_t)pos * cSize);
  const half2* deltaRow2 = reinterpret_cast<const half2*>(delta + (size_t)pos * cSize);
  const half2* gamma2 = reinterpret_cast<const half2*>(gamma);
  const half2* beta2  = reinterpret_cast<const half2*>(beta);
  half2* outRow2 = reinterpret_cast<half2*>(out + (size_t)pos * cSize);

  // Stage 1: residual add (rounded through half, matching the unfused kernels), write the
  // updated trunk, keep the values in registers, and accumulate the sum of squares.
  float vals[VALS_PER_THREAD];
  float acc = 0.0f;
  #pragma unroll
  for(int e = 0; e < ELTS_PER_THREAD; e++) {
    int idx2 = tid + e * blockDim.x;
    half2 t2 = trunkRow2[idx2];
    half2 d2 = deltaRow2[idx2];
    half th0 = __float2half(__half2float(__low2half(t2)) + __half2float(__low2half(d2)) * maskVal);
    half th1 = __float2half(__half2float(__high2half(t2)) + __half2float(__high2half(d2)) * maskVal);
    trunkRow2[idx2] = __halves2half2(th0, th1);
    float v0 = __half2float(th0) * maskVal;
    float v1 = __half2float(th1) * maskVal;
    vals[2*e]     = v0;
    vals[2*e + 1] = v1;
    acc += v0 * v0 + v1 * v1;
  }

  // Stage 2: warp reduce, then inter-warp reduce via shared memory.
  acc = warpReduceSumFloat(acc);
  __shared__ float warpSums[32];
  int warpId = tid / KATAGO_WARP_LANES;
  int laneId = tid % KATAGO_WARP_LANES;
  if(laneId == 0) warpSums[warpId] = acc;
  __syncthreads();

  int numWarps = ((int)blockDim.x + KATAGO_WARP_LANES - 1) / KATAGO_WARP_LANES;
  float total = 0.0f;
  if(tid < numWarps) total = warpSums[tid];
  if(tid < KATAGO_WARP_LANES) {
    total = warpReduceSumFloat(total);
    if(tid == 0) warpSums[0] = total;
  }
  __syncthreads();
  float rms = rsqrtf(warpSums[0] / (float)cSize + epsilon);

  // Stage 3: compute output, reusing `vals` from registers.
  #pragma unroll
  for(int e = 0; e < ELTS_PER_THREAD; e++) {
    int idx2 = tid + e * blockDim.x;
    half2 g2 = gamma2[idx2];
    half2 b2 = beta2[idx2];
    float o0 = vals[2*e]     * rms * __half2float(__low2half(g2)) + __half2float(__low2half(b2));
    float o1 = vals[2*e + 1] * rms * __half2float(__high2half(g2)) + __half2float(__high2half(b2));
    if(activation == ACTIVATION_RELU) {
      o0 = fmaxf(o0, 0.0f);
      o1 = fmaxf(o1, 0.0f);
    } else if(activation == ACTIVATION_MISH) {
      o0 = mishf(o0);
      o1 = mishf(o1);
    } else if(activation == ACTIVATION_SILU) {
      o0 = siluf(o0);
      o1 = siluf(o1);
    }
    o0 *= maskVal;
    o1 *= maskVal;
    outRow2[idx2] = __halves2half2(__float2half(o0), __float2half(o1));
  }
#else
  (void)trunk; (void)delta; (void)out; (void)gamma; (void)beta; (void)mask;
  (void)nSize; (void)xySize; (void)cSize; (void)epsilon; (void)activation;
#endif
}

#ifdef KATAGO_GPU_HIP
// Wave-per-row variants (ROCm only, see applyCScaleBiasNHWCHalfVec8Kernel) of the two vectorized
// kernels above (RMSNorm, optionally fused with the masked residual add), for cSize a multiple of 8
// and at most 8 * MAX_CHUNKS * 32. One warp / wavefront handles one position with 16-byte accesses
// and a pure shuffle reduction, instead of one block per position with a two-level shared memory
// reduction: at the trunk widths of transformer blocks (256-768 channels) the per-block overhead
// dominated those kernels. Positions are walked with a grid-stride loop over warps, so the launch
// does not depend on the warp width. Arithmetic per element matches the kernels above; only the
// order of the float sum of squares differs.
template<bool RESIDUAL, int MAX_CHUNKS>
__global__
void rmsNormGammaBetaNHWCHalfWaveRowKernel(
  half* trunk, const half* in, half* out, const half* gamma, const half* beta, const half* mask,
  int totalPositions, int cSize, float epsilon, int activation
) {
#ifdef KATAGO_GPU_SUPPORTS_FP16
  const int lanes = KATAGO_WARP_LANES;
  const int lane = threadIdx.x % lanes;
  const int wavesPerBlock = blockDim.x / lanes;
  const int numChunks = cSize / 8;
  for(int pos = blockIdx.x * wavesPerBlock + threadIdx.x / lanes; pos < totalPositions; pos += gridDim.x * wavesPerBlock) {
    const float maskVal = (mask != NULL) ? __half2float(mask[pos]) : 1.0f;
    const uint4* inRow = (const uint4*)(in + (size_t)pos * cSize);
    uint4* trunkRow = RESIDUAL ? (uint4*)(trunk + (size_t)pos * cSize) : NULL;
    float vals[MAX_CHUNKS][8];
    float acc = 0.0f;
    #pragma unroll
    for(int j = 0; j < MAX_CHUNKS; j++) {
      const int k = lane + j * lanes;
      if(k < numChunks) {
        uint4 v = inRow[k];
        const half* hv = (const half*)&v;
        if(RESIDUAL) {
          // in is the delta: trunk += delta * mask, rounded through half, then normalize trunk.
          uint4 t = trunkRow[k];
          half* ht = (half*)&t;
          #pragma unroll
          for(int e = 0; e < 8; e++)
            ht[e] = __float2half(__half2float(ht[e]) + __half2float(hv[e]) * maskVal);
          trunkRow[k] = t;
          #pragma unroll
          for(int e = 0; e < 8; e++)
            vals[j][e] = __half2float(ht[e]) * maskVal;
        }
        else {
          #pragma unroll
          for(int e = 0; e < 8; e++)
            vals[j][e] = __half2float(hv[e]) * maskVal;
        }
        #pragma unroll
        for(int e = 0; e < 8; e++)
          acc += vals[j][e] * vals[j][e];
      }
    }
    acc = warpReduceSumFloat(acc);
    const float rms = rsqrtf(acc / (float)cSize + epsilon);
    #pragma unroll
    for(int j = 0; j < MAX_CHUNKS; j++) {
      const int k = lane + j * lanes;
      if(k < numChunks) {
        const uint4 g = ((const uint4*)gamma)[k];
        const uint4 b = ((const uint4*)beta)[k];
        const half* hg = (const half*)&g;
        const half* hb = (const half*)&b;
        uint4 o;
        half* ho = (half*)&o;
        #pragma unroll
        for(int e = 0; e < 8; e++) {
          float x = vals[j][e] * rms * __half2float(hg[e]) + __half2float(hb[e]);
          if(activation == ACTIVATION_RELU)
            x = fmaxf(x, 0.0f);
          else if(activation == ACTIVATION_MISH)
            x = mishf(x);
          else if(activation == ACTIVATION_SILU)
            x = siluf(x);
          ho[e] = __float2half(x * maskVal);
        }
        ((uint4*)(out + (size_t)pos * cSize))[k] = o;
      }
    }
  }
#else
  (void)trunk; (void)in; (void)out; (void)gamma; (void)beta; (void)mask;
  (void)totalPositions; (void)cSize; (void)epsilon; (void)activation;
#endif
}

// Launches the wave-per-row kernel if the shape and alignment allow it, returning whether it did.
template<bool RESIDUAL>
static bool tryLaunchRmsNormWaveRow(
  half* trunk, const half* in, half* out, const half* gamma, const half* beta, const half* mask,
  int totalPositions, int cSize, float epsilon, int activation, cudaStream_t stream
) {
  constexpr int MAX_CHUNKS = 4;
  if(cSize % 8 != 0 || cSize / 8 > MAX_CHUNKS * 32)
    return false;
  if(!isAligned16(in) || !isAligned16(out) || !isAligned16(gamma) || !isAligned16(beta) || (RESIDUAL && !isAligned16(trunk)))
    return false;
  // 8 positions per 256-thread block at a warp width of 32 (64-wide wavefronts loop twice).
  const int threads = 256;
  const int blocks = (totalPositions + 7) / 8;
  rmsNormGammaBetaNHWCHalfWaveRowKernel<RESIDUAL, MAX_CHUNKS><<<blocks, threads, 0, stream>>>(
    trunk, in, out, gamma, beta, mask, totalPositions, cSize, epsilon, activation);
  return true;
}
#endif  // KATAGO_GPU_HIP

void customCudaMaskedResidualAddRMSNormNHWC(
  float* trunk, const float* delta, float* out, const float* gamma, const float* beta, const float* mask,
  int nSize, int xySize, int cSize, float epsilon, int activation, cudaStream_t stream
) {
  checkBufferIndexFitsInt(nSize, xySize, cSize, "customCudaMaskedResidualAddRMSNormNHWC");
  int totalPositions = nSize * xySize;
  if(totalPositions <= 0)
    return;
  int threads = 1;
  while(threads < cSize && threads < targetNumThreads) threads *= 2;
  int sharedMem = threads * sizeof(float);
  residualAddRmsNormGammaBetaNHWCKernel<<<totalPositions, threads, sharedMem, stream>>>(
    trunk, delta, out, gamma, beta, mask, nSize, xySize, cSize, epsilon, activation);
}
void customCudaMaskedResidualAddRMSNormNHWC(
  half* trunk, const half* delta, half* out, const half* gamma, const half* beta, const half* mask,
  int nSize, int xySize, int cSize, float epsilon, int activation, cudaStream_t stream
) {
  checkBufferIndexFitsInt(nSize, xySize, cSize, "customCudaMaskedResidualAddRMSNormNHWC");
  int totalPositions = nSize * xySize;
  if(totalPositions <= 0)
    return;
#ifdef KATAGO_GPU_HIP
  if(tryLaunchRmsNormWaveRow<true>(trunk, delta, out, gamma, beta, mask, totalPositions, cSize, epsilon, activation, stream))
    return;
#endif
  // Same vectorized-path eligibility as customCudaRMSNormGammaBetaNHWC.
  if(cSize % 2 == 0) {
    int halfPairs = cSize / 2;
    if(halfPairs <= 512 && halfPairs % gpuWarpBlockMultiple == 0) {
      residualAddRmsNormGammaBetaNHWCHalfVecKernel<1><<<totalPositions, halfPairs, 0, stream>>>(
        trunk, delta, out, gamma, beta, mask, nSize, xySize, cSize, epsilon, activation);
      return;
    }
    if(halfPairs % (2 * gpuWarpBlockMultiple) == 0 && halfPairs / 2 <= 512) {
      residualAddRmsNormGammaBetaNHWCHalfVecKernel<2><<<totalPositions, halfPairs / 2, 0, stream>>>(
        trunk, delta, out, gamma, beta, mask, nSize, xySize, cSize, epsilon, activation);
      return;
    }
    if(halfPairs % (4 * gpuWarpBlockMultiple) == 0 && halfPairs / 4 <= 512) {
      residualAddRmsNormGammaBetaNHWCHalfVecKernel<4><<<totalPositions, halfPairs / 4, 0, stream>>>(
        trunk, delta, out, gamma, beta, mask, nSize, xySize, cSize, epsilon, activation);
      return;
    }
  }
  int threads = 1;
  while(threads < cSize && threads < targetNumThreads) threads *= 2;
  int sharedMem = threads * sizeof(float);
  residualAddRmsNormGammaBetaNHWCHalfKernel<<<totalPositions, threads, sharedMem, stream>>>(
    trunk, delta, out, gamma, beta, mask, nSize, xySize, cSize, epsilon, activation);
}

void customCudaRMSNormGammaBetaNHWC(
  const float* in, float* out, const float* gamma, const float* beta, const float* mask,
  int nSize, int xySize, int cSize, float epsilon, int activation, cudaStream_t stream
) {
  checkBufferIndexFitsInt(nSize, xySize, cSize, "customCudaRMSNormGammaBetaNHWC");
  int totalPositions = nSize * xySize;
  if(totalPositions <= 0)
    return;
  int threads = 1;
  while(threads < cSize && threads < targetNumThreads) threads *= 2;
  int sharedMem = threads * sizeof(float);
  rmsNormGammaBetaNHWCKernel<<<totalPositions, threads, sharedMem, stream>>>(
    in, out, gamma, beta, mask, nSize, xySize, cSize, epsilon, activation);
}
void customCudaRMSNormGammaBetaNHWC(
  const half* in, half* out, const half* gamma, const half* beta, const half* mask,
  int nSize, int xySize, int cSize, float epsilon, int activation, cudaStream_t stream
) {
  checkBufferIndexFitsInt(nSize, xySize, cSize, "customCudaRMSNormGammaBetaNHWC");
  int totalPositions = nSize * xySize;
  if(totalPositions <= 0)
    return;
#ifdef KATAGO_GPU_CUDA
  // The warp kernel needs the channel count as a template parameter and takes any multiple of 128.
  // Other channel counts use the kernels below.
  if(cSize % 128 == 0 && cSize <= 1024 &&
     ((((uintptr_t)in) | ((uintptr_t)out) | ((uintptr_t)gamma) | ((uintptr_t)beta)) & 7) == 0) {
    const int warpsPerBlock = 8;
    const int blocks = (totalPositions + warpsPerBlock - 1) / warpsPerBlock;
    const int threads = warpsPerBlock * 32;
    switch(cSize) {
      case 128: rmsNormWarpNHWCHalfKernel<128><<<blocks, threads, 0, stream>>>(in, out, gamma, beta, mask, totalPositions, epsilon, activation); return;
      case 256: rmsNormWarpNHWCHalfKernel<256><<<blocks, threads, 0, stream>>>(in, out, gamma, beta, mask, totalPositions, epsilon, activation); return;
      case 384: rmsNormWarpNHWCHalfKernel<384><<<blocks, threads, 0, stream>>>(in, out, gamma, beta, mask, totalPositions, epsilon, activation); return;
      case 512: rmsNormWarpNHWCHalfKernel<512><<<blocks, threads, 0, stream>>>(in, out, gamma, beta, mask, totalPositions, epsilon, activation); return;
      case 640: rmsNormWarpNHWCHalfKernel<640><<<blocks, threads, 0, stream>>>(in, out, gamma, beta, mask, totalPositions, epsilon, activation); return;
      case 768: rmsNormWarpNHWCHalfKernel<768><<<blocks, threads, 0, stream>>>(in, out, gamma, beta, mask, totalPositions, epsilon, activation); return;
      case 896: rmsNormWarpNHWCHalfKernel<896><<<blocks, threads, 0, stream>>>(in, out, gamma, beta, mask, totalPositions, epsilon, activation); return;
      case 1024: rmsNormWarpNHWCHalfKernel<1024><<<blocks, threads, 0, stream>>>(in, out, gamma, beta, mask, totalPositions, epsilon, activation); return;
      default: break;
    }
  }
#endif
#ifdef KATAGO_GPU_HIP
  if(tryLaunchRmsNormWaveRow<false>(NULL, in, out, gamma, beta, mask, totalPositions, cSize, epsilon, activation, stream))
    return;
#endif
  // Vectorized path: cSize must be even (use half2). Pick ELTS_PER_THREAD so we end up with a
  // thread count that is a whole number of warps and <= 512.
  // For cSize=192 -> 96 half2 pairs -> 96 threads, 1 elt/thread.
  // For cSize=320 -> 160 half2 pairs -> 160 threads, 1 elt/thread.
  // On CUDA, multiples of 128 up to 1024 normally take the warp kernel above instead.
  // Larger cSize -> 2 or more pairs per thread. Note the multi-pair branches engage only for
  // cSize > 1024, wider than any model in the standard test suites. To validate changes to
  // them, temporarily disable the earlier branches so an existing test model takes the
  // multi-pair path (any whole-warp block size is valid) and run testgpuerror.
  if(cSize % 2 == 0) {
    int halfPairs = cSize / 2;
    if(halfPairs <= 512 && halfPairs % gpuWarpBlockMultiple == 0) {
      rmsNormGammaBetaNHWCHalfVecKernel<1><<<totalPositions, halfPairs, 0, stream>>>(
        in, out, gamma, beta, mask, nSize, xySize, cSize, epsilon, activation);
      return;
    }
    if(halfPairs % (2 * gpuWarpBlockMultiple) == 0 && halfPairs / 2 <= 512) {
      rmsNormGammaBetaNHWCHalfVecKernel<2><<<totalPositions, halfPairs / 2, 0, stream>>>(
        in, out, gamma, beta, mask, nSize, xySize, cSize, epsilon, activation);
      return;
    }
    if(halfPairs % (4 * gpuWarpBlockMultiple) == 0 && halfPairs / 4 <= 512) {
      rmsNormGammaBetaNHWCHalfVecKernel<4><<<totalPositions, halfPairs / 4, 0, stream>>>(
        in, out, gamma, beta, mask, nSize, xySize, cSize, epsilon, activation);
      return;
    }
  }
  // Fallback to scalar kernel for shapes the vectorized path cannot cover.
  int threads = 1;
  while(threads < cSize && threads < targetNumThreads) threads *= 2;
  int sharedMem = threads * sizeof(float);
  rmsNormGammaBetaNHWCHalfKernel<<<totalPositions, threads, sharedMem, stream>>>(
    in, out, gamma, beta, mask, nSize, xySize, cSize, epsilon, activation);
}

// NCHW variant: input/output [n, c, xy], gamma/beta [c], mask [n, xy]
// Each block handles one (n, xy) position. Need to stride over channels.
__global__
void rmsNormGammaBetaNCHWKernel(
  const float* in, float* out, const float* gamma, const float* beta, const float* mask,
  int nSize, int cSize, int xySize, float epsilon, int activation
) {
  extern __shared__ float rmsShared[];
  int pos = blockIdx.x; // n * xySize + xy
  int tid = threadIdx.x;
  int n = pos / xySize;
  int xy = pos % xySize;
  if(n >= nSize)
    return;

  float maskVal = (mask != NULL) ? mask[n * xySize + xy] : 1.0f;

  float acc = 0.0f;
  for(int c = tid; c < cSize; c += blockDim.x) {
    float val = in[(n * cSize + c) * xySize + xy] * maskVal;
    acc += val * val;
  }
  rmsShared[tid] = acc;
  __syncthreads();
  for(int s = blockDim.x / 2; s > 0; s >>= 1) {
    if(tid < s) rmsShared[tid] += rmsShared[tid + s];
    __syncthreads();
  }
  float rms = rsqrtf(rmsShared[0] / (float)cSize + epsilon);

  for(int c = tid; c < cSize; c += blockDim.x) {
    float val = in[(n * cSize + c) * xySize + xy] * maskVal * rms * gamma[c] + beta[c];
    if(activation == ACTIVATION_RELU) val = fmaxf(val, 0.0f);
    else if(activation == ACTIVATION_MISH) val = mishf(val);
    else if(activation == ACTIVATION_SILU) val = siluf(val);
    val *= maskVal;
    out[(n * cSize + c) * xySize + xy] = val;
  }
}

__global__
void rmsNormGammaBetaNCHWHalfKernel(
  const half* in, half* out, const half* gamma, const half* beta, const half* mask,
  int nSize, int cSize, int xySize, float epsilon, int activation
) {
#ifdef KATAGO_GPU_SUPPORTS_FP16
  extern __shared__ float rmsShared[];
  int pos = blockIdx.x;
  int tid = threadIdx.x;
  int n = pos / xySize;
  int xy = pos % xySize;
  if(n >= nSize)
    return;

  float maskVal = (mask != NULL) ? __half2float(mask[n * xySize + xy]) : 1.0f;

  float acc = 0.0f;
  for(int c = tid; c < cSize; c += blockDim.x) {
    float val = __half2float(in[(n * cSize + c) * xySize + xy]) * maskVal;
    acc += val * val;
  }
  rmsShared[tid] = acc;
  __syncthreads();
  for(int s = blockDim.x / 2; s > 0; s >>= 1) {
    if(tid < s) rmsShared[tid] += rmsShared[tid + s];
    __syncthreads();
  }
  float rms = rsqrtf(rmsShared[0] / (float)cSize + epsilon);

  for(int c = tid; c < cSize; c += blockDim.x) {
    float val = __half2float(in[(n * cSize + c) * xySize + xy]) * maskVal * rms * __half2float(gamma[c]) + __half2float(beta[c]);
    if(activation == ACTIVATION_RELU) val = fmaxf(val, 0.0f);
    else if(activation == ACTIVATION_MISH) val = mishf(val);
    else if(activation == ACTIVATION_SILU) val = siluf(val);
    val *= maskVal;
    out[(n * cSize + c) * xySize + xy] = __float2half(val);
  }
#else
  //Do nothing, FP16 not supported
#endif
}

void customCudaRMSNormGammaBetaNCHW(
  const float* in, float* out, const float* gamma, const float* beta, const float* mask,
  int nSize, int cSize, int xySize, float epsilon, int activation, cudaStream_t stream
) {
  checkBufferIndexFitsInt(nSize, cSize, xySize, "customCudaRMSNormGammaBetaNCHW");
  int totalPositions = nSize * xySize;
  if(totalPositions <= 0)
    return;
  int threads = 1;
  while(threads < cSize && threads < targetNumThreads) threads *= 2;
  int sharedMem = threads * sizeof(float);
  rmsNormGammaBetaNCHWKernel<<<totalPositions, threads, sharedMem, stream>>>(
    in, out, gamma, beta, mask, nSize, cSize, xySize, epsilon, activation);
}
void customCudaRMSNormGammaBetaNCHW(
  const half* in, half* out, const half* gamma, const half* beta, const half* mask,
  int nSize, int cSize, int xySize, float epsilon, int activation, cudaStream_t stream
) {
  checkBufferIndexFitsInt(nSize, cSize, xySize, "customCudaRMSNormGammaBetaNCHW");
  int totalPositions = nSize * xySize;
  if(totalPositions <= 0)
    return;
  int threads = 1;
  while(threads < cSize && threads < targetNumThreads) threads *= 2;
  int sharedMem = threads * sizeof(float);
  rmsNormGammaBetaNCHWHalfKernel<<<totalPositions, threads, sharedMem, stream>>>(
    in, out, gamma, beta, mask, nSize, cSize, xySize, epsilon, activation);
}

//--------------------------------------------------------------------------------------------------------------
// Spatial RMSNorm: normalize over all C*H*W per batch element.
// NHWC: input/output [n, xy, c], gamma/beta [c], mask [n, xy], maskSum [n]
// NCHW: input/output [n, c, xy], gamma/beta [c], mask [n, xy], maskSum [n]
//
// Three-pass, deterministic:
//   Pass 1 (SumSq):  grid (numBlocksPerBatch, nSize). Many blocks per batch element grid-stride over
//                    the flat C*xy range, reduce in-block, write one partial per block into partialBuf.
//   Pass 2 (Reduce): grid (nSize). One block per batch element sums its numBlocksPerBatch partials
//                    (fixed order) into sumSqBuf[n].
//   Pass 3 (Apply):  grid (numApplyBlocks, nSize). Normalize + activation + remask, vectorized.
//
// The reduction in pass 1 is layout-agnostic: the value array is flat [n, C*xy] in both NHWC and NCHW,
// so we load it flat (half2-vectorized). Only the mask's xy derivation differs by layout.
//
// sumSqBuf layout: [nSize * (SPATIAL_RMSNORM_BLOCKS_PER_BATCH + 1)] floats.
//   [n * stride + 0 .. + numBlocksPerBatch-1] = pass-1 partials, written by pass 1, read by pass 2.
//   [n * stride + numBlocksPerBatch]          = final sum of squares, written by pass 2, read by pass 3.

static const int SPATIAL_RMSNORM_BLOCKS_PER_BATCH = 8;
// partialStride is always CUDA_SPATIAL_RMSNORM_SUMSQ_STRIDE; keep them in sync with the backend's alloc.
static_assert(CUDA_SPATIAL_RMSNORM_SUMSQ_STRIDE == SPATIAL_RMSNORM_BLOCKS_PER_BATCH + 1,
  "CUDA_SPATIAL_RMSNORM_SUMSQ_STRIDE must equal SPATIAL_RMSNORM_BLOCKS_PER_BATCH + 1");

// Choose how many blocks per batch element to launch for pass 1. Capped so each block gets enough
// work to amortize launch/reduction, and so pass 2 can reduce the partials within a single block.
static int spatialRMSNormBlocksPerBatch(int totalElems) {
  int maxUseful = (totalElems + targetNumThreads - 1) / targetNumThreads;
  if(maxUseful < 1) maxUseful = 1;
  int b = SPATIAL_RMSNORM_BLOCKS_PER_BATCH;
  if(b > maxUseful) b = maxUseful;
  return b;
}

// Pass 1: partial sum of squares. One block computes one partial over a strided slice of the flat range.
template<bool IS_NHWC>
__global__
void spatialRMSNormSumSqKernel(
  const float* in, const float* mask, float* partialBuf,
  int totalElems, int cSize, int xySize, int numBlocksPerBatch, int partialStride
) {
  extern __shared__ float srmsShared[];
  int n = blockIdx.y;
  int blk = blockIdx.x;
  int tid = threadIdx.x;

  const float* inRow = in + (size_t)n * totalElems;

  float acc = 0.0f;
  // Grid-stride over the flat range, this block covers indices blk, blk+numBlocksPerBatch, ... in tiles.
  for(int i = blk * blockDim.x + tid; i < totalElems; i += blockDim.x * numBlocksPerBatch) {
    int xy = IS_NHWC ? (i / cSize) : (i % xySize);
    float m = (mask != NULL) ? mask[n * xySize + xy] : 1.0f;
    float val = inRow[i] * m;
    acc += val * val;
  }
  srmsShared[tid] = acc;
  __syncthreads();
  for(int s = blockDim.x / 2; s > 0; s >>= 1) {
    if(tid < s) srmsShared[tid] += srmsShared[tid + s];
    __syncthreads();
  }
  if(tid == 0) partialBuf[n * partialStride + blk] = srmsShared[0];
}

template<bool IS_NHWC>
__global__
void spatialRMSNormSumSqHalfKernel(
  const half* in, const half* mask, float* partialBuf,
  int totalElems, int cSize, int xySize, int numBlocksPerBatch, int partialStride
) {
#ifdef KATAGO_GPU_SUPPORTS_FP16
  extern __shared__ float srmsShared[];
  int n = blockIdx.y;
  int blk = blockIdx.x;
  int tid = threadIdx.x;

  const half* inRow = in + (size_t)n * totalElems;

  float acc = 0.0f;
  // For NHWC, two consecutive flat elements share the same xy (same mask), so vectorize with half2.
  if(IS_NHWC && (cSize & 1) == 0) {
    int totalPairs = totalElems >> 1;
    const half2* inRow2 = reinterpret_cast<const half2*>(inRow);
    int cPairs = cSize >> 1;
    for(int p = blk * blockDim.x + tid; p < totalPairs; p += blockDim.x * numBlocksPerBatch) {
      int xy = p / cPairs;
      float m = (mask != NULL) ? __half2float(mask[n * xySize + xy]) : 1.0f;
      half2 v2 = inRow2[p];
      float v0 = __half2float(__low2half(v2)) * m;
      float v1 = __half2float(__high2half(v2)) * m;
      acc += v0 * v0 + v1 * v1;
    }
  }
  else {
    for(int i = blk * blockDim.x + tid; i < totalElems; i += blockDim.x * numBlocksPerBatch) {
      int xy = IS_NHWC ? (i / cSize) : (i % xySize);
      float m = (mask != NULL) ? __half2float(mask[n * xySize + xy]) : 1.0f;
      float val = __half2float(inRow[i]) * m;
      acc += val * val;
    }
  }
  srmsShared[tid] = acc;
  __syncthreads();
  for(int s = blockDim.x / 2; s > 0; s >>= 1) {
    if(tid < s) srmsShared[tid] += srmsShared[tid + s];
    __syncthreads();
  }
  if(tid == 0) partialBuf[n * partialStride + blk] = srmsShared[0];
#else
  //Do nothing, FP16 not supported
#endif
}

// Pass 2: reduce numBlocksPerBatch partials per batch element to a single value, in fixed order.
__global__
void spatialRMSNormReduceKernel(
  const float* partialBuf, float* sumSqBuf, int numBlocksPerBatch, int partialStride
) {
  int n = blockIdx.x;
  // numBlocksPerBatch is small (<= SPATIAL_RMSNORM_BLOCKS_PER_BATCH); a single thread sums in fixed order.
  if(threadIdx.x != 0)
    return;
  float total = 0.0f;
  const float* row = partialBuf + (size_t)n * partialStride;
  for(int b = 0; b < numBlocksPerBatch; b++)
    total += row[b];
  sumSqBuf[n * partialStride + numBlocksPerBatch] = total;
}

// Pass 3 (apply): NHWC. grid (numApplyBlocks, nSize). Flat over C*xy; recover c = i % cSize, xy = i / cSize.
__global__
void spatialRMSNormApplyNHWCKernel(
  const float* in, float* out, const float* gamma, const float* beta, const float* mask,
  const float* maskSum, const float* sumSqBuf,
  int totalElems, int cSize, int xySize, float epsilon, int activation, int numBlocksPerBatch, int partialStride
) {
  int n = blockIdx.y;
  float mSum = maskSum[n];
  float totalSize = mSum * (float)cSize;
  float rms = rsqrtf(sumSqBuf[n * partialStride + numBlocksPerBatch] / totalSize + epsilon);

  const float* inRow = in + (size_t)n * totalElems;
  float* outRow = out + (size_t)n * totalElems;

  for(int i = blockIdx.x * blockDim.x + threadIdx.x; i < totalElems; i += blockDim.x * gridDim.x) {
    int xy = i / cSize;
    int c = i - xy * cSize;
    float maskVal = (mask != NULL) ? mask[n * xySize + xy] : 1.0f;
    float val = inRow[i] * maskVal * rms * gamma[c] + beta[c];
    if(activation == ACTIVATION_RELU) val = fmaxf(val, 0.0f);
    else if(activation == ACTIVATION_MISH) val = mishf(val);
    else if(activation == ACTIVATION_SILU) val = siluf(val);
    val *= maskVal;
    outRow[i] = val;
  }
}

__global__
void spatialRMSNormApplyNHWCHalfKernel(
  const half* in, half* out, const half* gamma, const half* beta, const half* mask,
  const float* maskSum, const float* sumSqBuf,
  int totalElems, int cSize, int xySize, float epsilon, int activation, int numBlocksPerBatch, int partialStride
) {
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int n = blockIdx.y;
  float mSum = maskSum[n];
  float totalSize = mSum * (float)cSize;
  float rms = rsqrtf(sumSqBuf[n * partialStride + numBlocksPerBatch] / totalSize + epsilon);

  const half* inRow = in + (size_t)n * totalElems;
  half* outRow = out + (size_t)n * totalElems;

  // half2 path: a pair (i, i+1) shares xy/mask; gamma/beta indexed at c, c+1.
  if((cSize & 1) == 0) {
    int totalPairs = totalElems >> 1;
    int cPairs = cSize >> 1;
    const half2* inRow2 = reinterpret_cast<const half2*>(inRow);
    const half2* gamma2 = reinterpret_cast<const half2*>(gamma);
    const half2* beta2 = reinterpret_cast<const half2*>(beta);
    half2* outRow2 = reinterpret_cast<half2*>(outRow);
    for(int p = blockIdx.x * blockDim.x + threadIdx.x; p < totalPairs; p += blockDim.x * gridDim.x) {
      int xy = p / cPairs;
      int cp = p - xy * cPairs;
      float maskVal = (mask != NULL) ? __half2float(mask[n * xySize + xy]) : 1.0f;
      half2 v2 = inRow2[p];
      half2 g2 = gamma2[cp];
      half2 b2 = beta2[cp];
      float o0 = __half2float(__low2half(v2)) * maskVal * rms * __half2float(__low2half(g2)) + __half2float(__low2half(b2));
      float o1 = __half2float(__high2half(v2)) * maskVal * rms * __half2float(__high2half(g2)) + __half2float(__high2half(b2));
      if(activation == ACTIVATION_RELU) { o0 = fmaxf(o0, 0.0f); o1 = fmaxf(o1, 0.0f); }
      else if(activation == ACTIVATION_MISH) { o0 = mishf(o0); o1 = mishf(o1); }
      else if(activation == ACTIVATION_SILU) { o0 = siluf(o0); o1 = siluf(o1); }
      o0 *= maskVal; o1 *= maskVal;
      outRow2[p] = __halves2half2(__float2half(o0), __float2half(o1));
    }
  }
  else {
    for(int i = blockIdx.x * blockDim.x + threadIdx.x; i < totalElems; i += blockDim.x * gridDim.x) {
      int xy = i / cSize;
      int c = i - xy * cSize;
      float maskVal = (mask != NULL) ? __half2float(mask[n * xySize + xy]) : 1.0f;
      float val = __half2float(inRow[i]) * maskVal * rms * __half2float(gamma[c]) + __half2float(beta[c]);
      if(activation == ACTIVATION_RELU) val = fmaxf(val, 0.0f);
      else if(activation == ACTIVATION_MISH) val = mishf(val);
      else if(activation == ACTIVATION_SILU) val = siluf(val);
      val *= maskVal;
      outRow[i] = __float2half(val);
    }
  }
#else
  //Do nothing, FP16 not supported
#endif
}

// Pass 3 (apply): NCHW. Flat over C*xy; recover c = i / xySize, xy = i % xySize.
__global__
void spatialRMSNormApplyNCHWKernel(
  const float* in, float* out, const float* gamma, const float* beta, const float* mask,
  const float* maskSum, const float* sumSqBuf,
  int totalElems, int cSize, int xySize, float epsilon, int activation, int numBlocksPerBatch, int partialStride
) {
  int n = blockIdx.y;
  float mSum = maskSum[n];
  float totalSize = mSum * (float)cSize;
  float rms = rsqrtf(sumSqBuf[n * partialStride + numBlocksPerBatch] / totalSize + epsilon);

  const float* inRow = in + (size_t)n * totalElems;
  float* outRow = out + (size_t)n * totalElems;

  for(int i = blockIdx.x * blockDim.x + threadIdx.x; i < totalElems; i += blockDim.x * gridDim.x) {
    int c = i / xySize;
    int xy = i - c * xySize;
    float maskVal = (mask != NULL) ? mask[n * xySize + xy] : 1.0f;
    float val = inRow[i] * maskVal * rms * gamma[c] + beta[c];
    if(activation == ACTIVATION_RELU) val = fmaxf(val, 0.0f);
    else if(activation == ACTIVATION_MISH) val = mishf(val);
    else if(activation == ACTIVATION_SILU) val = siluf(val);
    val *= maskVal;
    outRow[i] = val;
  }
}

__global__
void spatialRMSNormApplyNCHWHalfKernel(
  const half* in, half* out, const half* gamma, const half* beta, const half* mask,
  const float* maskSum, const float* sumSqBuf,
  int totalElems, int cSize, int xySize, float epsilon, int activation, int numBlocksPerBatch, int partialStride
) {
#ifdef KATAGO_GPU_SUPPORTS_FP16
  int n = blockIdx.y;
  float mSum = maskSum[n];
  float totalSize = mSum * (float)cSize;
  float rms = rsqrtf(sumSqBuf[n * partialStride + numBlocksPerBatch] / totalSize + epsilon);

  const half* inRow = in + (size_t)n * totalElems;
  half* outRow = out + (size_t)n * totalElems;

  for(int i = blockIdx.x * blockDim.x + threadIdx.x; i < totalElems; i += blockDim.x * gridDim.x) {
    int c = i / xySize;
    int xy = i - c * xySize;
    float maskVal = (mask != NULL) ? __half2float(mask[n * xySize + xy]) : 1.0f;
    float val = __half2float(inRow[i]) * maskVal * rms * __half2float(gamma[c]) + __half2float(beta[c]);
    if(activation == ACTIVATION_RELU) val = fmaxf(val, 0.0f);
    else if(activation == ACTIVATION_MISH) val = mishf(val);
    else if(activation == ACTIVATION_SILU) val = siluf(val);
    val *= maskVal;
    outRow[i] = __float2half(val);
  }
#else
  //Do nothing, FP16 not supported
#endif
}

//-- Host launchers ----------------------------------------------------------------------------------

static int spatialRMSNormApplyBlocks(int totalElems, int threads) {
  int blocks = (totalElems + threads - 1) / threads;
  if(blocks < 1) blocks = 1;
  if(blocks > 256) blocks = 256;  // grid-stride caps the block count; this saturates the GPU
  return blocks;
}

void customCudaSpatialRMSNormNHWC(
  const float* in, float* out, const float* gamma, const float* beta, const float* mask, const float* maskSum,
  int nSize, int xySize, int cSize, float epsilon, int activation, float* sumSqBuf, cudaStream_t stream
) {
  if(nSize <= 0)
    return;
  if(nSize > 65535)
    throw std::runtime_error("customCudaSpatialRMSNormNHWC: nSize too large");
  checkBufferIndexFitsInt(nSize, xySize, cSize, "customCudaSpatialRMSNormNHWC");
  int totalElems = xySize * cSize;
  int numBlocksPerBatch = spatialRMSNormBlocksPerBatch(totalElems);
  int partialStride = SPATIAL_RMSNORM_BLOCKS_PER_BATCH + 1;

  int threads1 = targetNumThreads;
  int sharedMem1 = threads1 * sizeof(float);
  dim3 grid1(numBlocksPerBatch, nSize);
  spatialRMSNormSumSqKernel<true><<<grid1, threads1, sharedMem1, stream>>>(
    in, mask, sumSqBuf, totalElems, cSize, xySize, numBlocksPerBatch, partialStride);

  spatialRMSNormReduceKernel<<<nSize, 1, 0, stream>>>(sumSqBuf, sumSqBuf, numBlocksPerBatch, partialStride);

  int threads2 = targetNumThreads;
  int applyBlocks = spatialRMSNormApplyBlocks(totalElems, threads2);
  dim3 grid2(applyBlocks, nSize);
  spatialRMSNormApplyNHWCKernel<<<grid2, threads2, 0, stream>>>(
    in, out, gamma, beta, mask, maskSum, sumSqBuf, totalElems, cSize, xySize, epsilon, activation, numBlocksPerBatch, partialStride);
}
void customCudaSpatialRMSNormNHWC(
  const half* in, half* out, const half* gamma, const half* beta, const half* mask, const float* maskSum,
  int nSize, int xySize, int cSize, float epsilon, int activation, float* sumSqBuf, cudaStream_t stream
) {
  if(nSize <= 0)
    return;
  if(nSize > 65535)
    throw std::runtime_error("customCudaSpatialRMSNormNHWC: nSize too large");
  checkBufferIndexFitsInt(nSize, xySize, cSize, "customCudaSpatialRMSNormNHWC");
  int totalElems = xySize * cSize;
  int numBlocksPerBatch = spatialRMSNormBlocksPerBatch(totalElems);
  int partialStride = SPATIAL_RMSNORM_BLOCKS_PER_BATCH + 1;

  int threads1 = targetNumThreads;
  int sharedMem1 = threads1 * sizeof(float);
  dim3 grid1(numBlocksPerBatch, nSize);
  spatialRMSNormSumSqHalfKernel<true><<<grid1, threads1, sharedMem1, stream>>>(
    in, mask, sumSqBuf, totalElems, cSize, xySize, numBlocksPerBatch, partialStride);

  spatialRMSNormReduceKernel<<<nSize, 1, 0, stream>>>(sumSqBuf, sumSqBuf, numBlocksPerBatch, partialStride);

  int threads2 = targetNumThreads;
  //totalElems/2: the half kernel processes half2 pairs when cSize is even, the common case.
  //For odd cSize it falls back to a scalar loop and this undercounts blocks, which
  //grid-striding keeps correct.
  int applyBlocks = spatialRMSNormApplyBlocks(totalElems / 2, threads2);
  dim3 grid2(applyBlocks, nSize);
  spatialRMSNormApplyNHWCHalfKernel<<<grid2, threads2, 0, stream>>>(
    in, out, gamma, beta, mask, maskSum, sumSqBuf, totalElems, cSize, xySize, epsilon, activation, numBlocksPerBatch, partialStride);
}

void customCudaSpatialRMSNormNCHW(
  const float* in, float* out, const float* gamma, const float* beta, const float* mask, const float* maskSum,
  int nSize, int cSize, int xySize, float epsilon, int activation, float* sumSqBuf, cudaStream_t stream
) {
  if(nSize <= 0)
    return;
  if(nSize > 65535)
    throw std::runtime_error("customCudaSpatialRMSNormNCHW: nSize too large");
  checkBufferIndexFitsInt(nSize, cSize, xySize, "customCudaSpatialRMSNormNCHW");
  int totalElems = cSize * xySize;
  int numBlocksPerBatch = spatialRMSNormBlocksPerBatch(totalElems);
  int partialStride = SPATIAL_RMSNORM_BLOCKS_PER_BATCH + 1;

  int threads1 = targetNumThreads;
  int sharedMem1 = threads1 * sizeof(float);
  dim3 grid1(numBlocksPerBatch, nSize);
  spatialRMSNormSumSqKernel<false><<<grid1, threads1, sharedMem1, stream>>>(
    in, mask, sumSqBuf, totalElems, cSize, xySize, numBlocksPerBatch, partialStride);

  spatialRMSNormReduceKernel<<<nSize, 1, 0, stream>>>(sumSqBuf, sumSqBuf, numBlocksPerBatch, partialStride);

  int threads2 = targetNumThreads;
  int applyBlocks = spatialRMSNormApplyBlocks(totalElems, threads2);
  dim3 grid2(applyBlocks, nSize);
  spatialRMSNormApplyNCHWKernel<<<grid2, threads2, 0, stream>>>(
    in, out, gamma, beta, mask, maskSum, sumSqBuf, totalElems, cSize, xySize, epsilon, activation, numBlocksPerBatch, partialStride);
}
void customCudaSpatialRMSNormNCHW(
  const half* in, half* out, const half* gamma, const half* beta, const half* mask, const float* maskSum,
  int nSize, int cSize, int xySize, float epsilon, int activation, float* sumSqBuf, cudaStream_t stream
) {
  if(nSize <= 0)
    return;
  if(nSize > 65535)
    throw std::runtime_error("customCudaSpatialRMSNormNCHW: nSize too large");
  checkBufferIndexFitsInt(nSize, cSize, xySize, "customCudaSpatialRMSNormNCHW");
  int totalElems = cSize * xySize;
  int numBlocksPerBatch = spatialRMSNormBlocksPerBatch(totalElems);
  int partialStride = SPATIAL_RMSNORM_BLOCKS_PER_BATCH + 1;

  int threads1 = targetNumThreads;
  int sharedMem1 = threads1 * sizeof(float);
  dim3 grid1(numBlocksPerBatch, nSize);
  spatialRMSNormSumSqHalfKernel<false><<<grid1, threads1, sharedMem1, stream>>>(
    in, mask, sumSqBuf, totalElems, cSize, xySize, numBlocksPerBatch, partialStride);

  spatialRMSNormReduceKernel<<<nSize, 1, 0, stream>>>(sumSqBuf, sumSqBuf, numBlocksPerBatch, partialStride);

  int threads2 = targetNumThreads;
  int applyBlocks = spatialRMSNormApplyBlocks(totalElems, threads2);
  dim3 grid2(applyBlocks, nSize);
  spatialRMSNormApplyNCHWHalfKernel<<<grid2, threads2, 0, stream>>>(
    in, out, gamma, beta, mask, maskSum, sumSqBuf, totalElems, cSize, xySize, epsilon, activation, numBlocksPerBatch, partialStride);
}
