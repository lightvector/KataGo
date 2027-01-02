// INT8 kernels for pairs of transformer attention and FFN blocks on inputs of up to 19x19, and the code that
// launches them. The projections run in INT8 and the attention itself in FP16. The residual stream
// stays in FP16, so the ordinary CUDA backend can run every other part of the net.
//
// The scale of the activations is found at run time, for each token and, after attention and SwiGLU,
// for each group of channels. The scale of the weights is fixed per output channel.
//
// These kernels need compute capability 8.0 or later, and this file is only compiled for those.

#include "fastcuda_kernels.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace fc {
namespace {

void checkCuda(cudaError_t err, int line) {
  if (err != cudaSuccess)
    throw std::runtime_error(
      "FastCUDA error at " __FILE__ ":" + std::to_string(line) + ": " + cudaGetErrorString(err));
}
#define FC_CHECK_CUDA(x) checkCuda((x), __LINE__)

constexpr int MASK_WORDS = 12; // Mask bits per input, in 32-bit words, whatever its size
constexpr int ATTENTION_WARPS = 12;
constexpr int FFN_UP_WARPS = 8;

//--------------------------------------------------------------------------------------------------
// Device helpers
//--------------------------------------------------------------------------------------------------

__device__ __forceinline__ int8_t float_to_int8_sym(float x) {
  int v = __float2int_rn(fminf(fmaxf(x, -127.0f), 127.0f));
  return static_cast<int8_t>(v);
}

__device__ __forceinline__ uint32_t packNormalizedS8x4(float a, float b, float c, float d) {
  // These activations have already been normalized to [-127,127].
  // At 1.5 * 2^23 the spacing is exactly one on both sides. The low
  // byte holds the rounded signed integer, allowing scale+bias to fuse.
  constexpr float bias = 12582912.0f;
  uint32_t r0 = __float_as_uint(a + bias);
  uint32_t r1 = __float_as_uint(b + bias);
  uint32_t r2 = __float_as_uint(c + bias);
  uint32_t r3 = __float_as_uint(d + bias);
  uint32_t lo, hi, res;
  asm("prmt.b32 %0, %1, %2, 0x0040;" : "=r"(lo) : "r"(r0), "r"(r1));
  asm("prmt.b32 %0, %1, %2, 0x0040;" : "=r"(hi) : "r"(r2), "r"(r3));
  asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(res) : "r"(lo), "r"(hi));
  return res;
}

__device__ __forceinline__ void mma_f16_16816(uint32_t d[2], const uint32_t a[4], const uint32_t b[2]) {
  asm volatile(
    "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
    "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
    : "+r"(d[0]), "+r"(d[1])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void mma_s8_16832(int32_t d[4], const uint32_t a[4], const uint32_t b[2]) {
  asm volatile(
    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
    : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
  uint32_t addr = (uint32_t)__cvta_generic_to_shared(ptr);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
    : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
  uint32_t addr = (uint32_t)__cvta_generic_to_shared(ptr);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
    : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
  uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(d), "l"(src));
}

__device__ __forceinline__ uint32_t fast_exp2_f16x2(uint32_t x) {
  uint32_t y;
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(y) : "r"(x));
  return y;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
__device__ __forceinline__ float2 fast_tanh2(float a, float b) {
  __half2 h = __floats2half2_rn(a, b);
  uint32_t u = *reinterpret_cast<uint32_t*>(&h), y;
  asm("tanh.approx.f16x2 %0, %1;" : "=r"(y) : "r"(u));
  return __half22float2(*reinterpret_cast<__half2*>(&y));
}
#else
__device__ __forceinline__ float fast_tanh(float x) {
  float r;
  asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ float2 fast_tanh2(float a, float b) {
  return make_float2(fast_tanh(a), fast_tanh(b));
}
#endif

__device__ __forceinline__ float fast_rcp(float x) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
  __half2 h = __float22half2_rn(make_float2(a, b));
  return *reinterpret_cast<uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t apply_rope_fp16x2(uint32_t v_u, uint32_t cs_u) {
  uint32_t aa, bb_sw, sc;
  asm("prmt.b32 %0, %1, %1, 0x1010;" : "=r"(aa) : "r"(v_u));
  asm("prmt.b32 %0, %1, %1, 0x3232;" : "=r"(bb_sw) : "r"(v_u));
  asm("prmt.b32 %0, %1, %1, 0x1032;" : "=r"(sc) : "r"(cs_u));
  bb_sw ^= 0x00008000u;
  __half2 r = __hmul2(*reinterpret_cast<const __half2*>(&aa), *reinterpret_cast<const __half2*>(&cs_u));
  r = __hfma2(*reinterpret_cast<const __half2*>(&bb_sw), *reinterpret_cast<const __half2*>(&sc), r);
  return *reinterpret_cast<uint32_t*>(&r);
}

// A row spans four 16-byte chunks. ldmatrix reads the same chunk
// from eight consecutive rows. Row parity selects the half of the
// shared-memory banks, and the next two bits permute chunks within
// that half. Use the same permutation on the staging and read sides.
__device__ __forceinline__ int bankXor64(int row) {
  return (row >> 1) & 3;
}

__device__ __forceinline__ int swz_off32(int row, int col_half) {
  int chunk = col_half >> 3;
  int swz_chunk = chunk ^ bankXor64(row);
  return (row << 5) | (swz_chunk << 3) | (col_half & 7);
}

//--------------------------------------------------------------------------------------------------
// Weight packing
//--------------------------------------------------------------------------------------------------

// One 32-channel head is a 4x4 matrix of half2 pairs. A lane owning
// (2*l, 2*l+8, 2*l+16, 2*l+24) can write it in one vector store. This
// permutation is its own inverse and never separates a rotary pair.
__host__ __device__ constexpr int laneOrder32(int c) {
  return (c & ~30) | ((c & 6) << 2) | ((c & 24) >> 2);
}

enum class WeightLayout { Projection, Qkv, DualFfn };

// Converts each row of W to INT8 with a scale of its largest magnitude / 127.
__global__ void packWeightsKernel(
  const float* __restrict__ W,
  int8_t* __restrict__ W_q,
  float* __restrict__ W_s,
  int N, int K, WeightLayout layout
) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  if (row >= N) return;

  __shared__ float smem_max[16];
  int srcRow = laneOrder32(row);
  if (layout == WeightLayout::Qkv) {
    // Q is read as an MMA A fragment, and V cancels the PV output lane
    // permutation. Only K needs the regular projection packing.
    if (row < K || row >= 2 * K) srcRow = row;
  } else if (layout == WeightLayout::DualFfn) {
    // Interleave 64 up rows with their corresponding 64 gate rows.
    srcRow = (row / 128) * 64 + ((row / 64) % 2) * (N / 2) + laneOrder32(row % 64);
  }
  const float* rowPtr = W + (size_t)srcRow * K;
  float mx = 0.0f;
  for (int k = tid; k < K; k += blockDim.x)
    mx = fmaxf(mx, fabsf(rowPtr[k]));
  mx = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(mx)));
  if ((tid & 31) == 0) smem_max[tid >> 5] = mx;
  __syncthreads();

  float rowMax = smem_max[0];
  for (int w = 1; w < (blockDim.x >> 5); w++) rowMax = fmaxf(rowMax, smem_max[w]);
  const float scale = fmaxf(rowMax, 1e-12f) * (1.0f / 127.0f);
  const float inv_s = 1.0f / scale;
  if (tid == 0) W_s[row] = scale;

  int8_t* dstPtr = W_q + (size_t)row * K;
  for (int k = tid; k < K; k += blockDim.x)
    dstPtr[k] = float_to_int8_sym(rowPtr[k] * inv_s);
}

//--------------------------------------------------------------------------------------------------
// RMSNorm, producing INT8 rows with one scale per token
//--------------------------------------------------------------------------------------------------

// LANES lanes of a warp handle one row, each owning several vectors of 4 consecutive channels.
// MaxC is the number of channels, or the largest supported number if Variable.
template<int MaxC, int LANES, bool Rotate, bool Variable>
__global__ void __launch_bounds__(256, 4)
rmsNormKernel(
  const half* __restrict__ X,
  const half* __restrict__ gamma,
  int8_t* __restrict__ Y,
  float* __restrict__ rowScale,
  int M, int Mp_alloc, float eps, int runtimeC
) {
  static_assert(MaxC % (4*LANES) == 0 && LANES >= 2);
  constexpr int VECS = MaxC / (4*LANES);
  const int channels = Variable ? runtimeC : MaxC;
  const int row = (blockIdx.x * blockDim.x + threadIdx.x) / LANES;
  if (row >= Mp_alloc) return;
  // A group of lanes can finish in padding while its neighbors still reduce valid rows.
  const unsigned group = (0xffffffffu >> (32-LANES)) << (threadIdx.x & (32-LANES));
  const int lane = threadIdx.x % LANES;
  const half* src = X + (size_t)row * channels;
  int8_t* dst = Y + (size_t)row * channels;
  if (row >= M) {
    #pragma unroll
    for (int v = 0; v < VECS; v++) {
      const int col = (v * LANES + lane) * 4;
      if (!Variable || col < channels)
        *reinterpret_cast<uint32_t*>(dst + col) = 0u;
    }
    if (lane == 0) rowScale[row] = 0.0f;
    return;
  }

  float vals[VECS][4];
  float ss = 0.0f;
  float mx = 0.0f;
  #pragma unroll
  for (int v = 0; v < VECS; v++) {
    const int col = (v * LANES + lane) * 4;
    // Lanes past the last channel hold zeros instead of dropping out of the reductions.
    const bool live = !Variable || col < channels;
    uint2 raw = live ? *reinterpret_cast<const uint2*>(src + col) : make_uint2(0,0);
    uint2 graw = live ? __ldg(reinterpret_cast<const uint2*>(gamma + col)) : make_uint2(0,0);
    float2 a  = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
    float2 b  = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
    float2 ga = __half22float2(*reinterpret_cast<const half2*>(&graw.x));
    float2 gb = __half22float2(*reinterpret_cast<const half2*>(&graw.y));
    ss = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(b.x, b.x, fmaf(b.y, b.y, ss))));
    float y0 = a.x * ga.x, y1 = a.y * ga.y, y2 = b.x * gb.x, y3 = b.y * gb.y;
    if constexpr (Rotate) {
      // An 8-point Hadamard transform. The matching weight rows and gamma were
      // prepared by rotateInputs in fastcuda_dispatch.cpp. Adjacent lanes finish
      // the last butterfly without a second pass over the activations.
      const float a0 = y0+y1, a1 = y0-y1, a2 = y2+y3, a3 = y2-y3;
      y0 = a0+a2; y1 = a1+a3; y2 = a0-a2; y3 = a1-a3;
      const float sign = (lane & 1) ? -1.0f : 1.0f;
      y0 = __shfl_xor_sync(group,y0,1,LANES) + sign*y0;
      y1 = __shfl_xor_sync(group,y1,1,LANES) + sign*y1;
      y2 = __shfl_xor_sync(group,y2,1,LANES) + sign*y2;
      y3 = __shfl_xor_sync(group,y3,1,LANES) + sign*y3;
    }
    vals[v][0] = y0; vals[v][1] = y1; vals[v][2] = y2; vals[v][3] = y3;
    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))));
  }
  #pragma unroll
  for (int i = LANES / 2; i > 0; i >>= 1) {
    ss += __shfl_xor_sync(group,ss,i,LANES);
    if constexpr (LANES != 32)
      mx = fmaxf(mx,__shfl_xor_sync(group,mx,i,LANES));
  }
  if constexpr (LANES == 32)
    mx = __uint_as_float(__reduce_max_sync(group, __float_as_uint(mx)));

  float rstd = rsqrtf(ss * (1.0f / (float)channels) + eps);
  float mxC = fmaxf(mx * rstd, 1e-12f);
  float inv_s = (127.0f * fast_rcp(mxC)) * rstd;
  if (lane == 0) rowScale[row] = mxC * (1.0f / 127.0f);

  #pragma unroll
  for (int v = 0; v < VECS; v++) {
    const int col = (v * LANES + lane) * 4;
    if (!Variable || col < channels)
      *reinterpret_cast<uint32_t*>(dst + col) =
        packNormalizedS8x4(vals[v][0]*inv_s, vals[v][1]*inv_s, vals[v][2]*inv_s, vals[v][3]*inv_s);
  }
}

__global__ void compactMask(const half* mask, uint32_t* words, int area) {
  const int i = threadIdx.x;
  const bool valid = i < area && __half2float(mask[(size_t)blockIdx.x * area + i]) > 0.5f;
  const unsigned bits = __ballot_sync(0xffffffff, valid);
  if((i & 31) == 0)
    words[blockIdx.x * MASK_WORDS + (i >> 5)] = bits;
}

//--------------------------------------------------------------------------------------------------
// FP16 attention with 32 Q and K channels per head
//--------------------------------------------------------------------------------------------------

// The CUDA path supplies Q and K after RoPE in BSHD order. The quantized
// stacks instead supply a single buffer in head-major, MMA lane order.
struct NativeQkv {
  const half* q;
  const half* k;
  const half* v;
  const half* mask;
  int queriesPerKV, qStride, kStride, vStride;
};

template<bool V16>
using AttentionInput = std::conditional_t<V16,NativeQkv,const half*>;

// Each lane keeps its share of the softmax denominator across all K tiles.
// All four lanes use identical row maxima, so one reduction at the end suffices.
__device__ __forceinline__ float attentionRowSum(float x) {
  x += __shfl_xor_sync(0xffffffff, x, 1);
  x += __shfl_xor_sync(0xffffffff, x, 2);
  return x;
}

__device__ __forceinline__ half2 attentionRowMax(half2 row0, half2 row1) {
  half2 m = __hmax2(__lows2half2(row0, row1), __highs2half2(row0, row1));
  m = __hmax2(m, __shfl_xor_sync(0xffffffff, m, 1));
  m = __hmax2(m, __shfl_xor_sync(0xffffffff, m, 2));
  return m;
}

#if __CUDA_ARCH__ >= 890
__device__ __forceinline__ float fast_exp2(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
#endif

// A register holds the two row maxima owned by a lane. Rescale the two
// partial outputs and their denominators by exactly the same factor. For
// unpeeled loops the first iteration rescales zero, avoiding a first-tile
// branch. Keep the denominator accumulators in float across tiles.
template<bool FIRST>
__device__ __forceinline__ void updateAttentionMax(
  half2 tileMax, half2& rowMax, float& sum0, float& sum1, uint32_t acc[4][2]
) {
  const half2 next = __hmax2(rowMax, tileMax);
  if constexpr (!FIRST) {
#if __CUDA_ARCH__ < 890
    half2 shift = __hsub2(rowMax, next);
    uint32_t bits = fast_exp2_f16x2(*reinterpret_cast<uint32_t*>(&shift));
    const half2 alpha = *reinterpret_cast<half2*>(&bits);
    const half2 a0 = __low2half2(alpha), a1 = __high2half2(alpha);
    sum0 *= __low2float(alpha);
    sum1 *= __high2float(alpha);
#else
    // Retain the precision of the running denominator across key tiles.
    const float alpha0 = fast_exp2(__low2float(rowMax) - __low2float(next));
    const float alpha1 = fast_exp2(__high2float(rowMax) - __high2float(next));
    const half2 a0 = __float2half2_rn(alpha0), a1 = __float2half2_rn(alpha1);
    sum0 *= alpha0;
    sum1 *= alpha1;
#endif
    #pragma unroll
    for (int nt = 0; nt < 4; nt++) {
      half2* v = reinterpret_cast<half2*>(acc[nt]);
      v[0] = __hmul2(v[0], a0);
      v[1] = __hmul2(v[1], a1);
    }
  }
  rowMax = next;
}

// Small inputs have fewer query tiles of 16 points than the usual number of warps.
__host__ __device__ constexpr int attentionWarps(int paddedArea) {
  return paddedArea / 16 < ATTENTION_WARPS ? paddedArea / 16 : ATTENTION_WARPS;
}

// Computes the output of one head for the query tiles of one split. ROTATED means that Q and K already
// carry the RoPE transform. V16 is attention with 16 V channels per head for the CUDA backend, with
// unquantized output. Otherwise the output is INT8 with one scale per token and head.
//
// FIXED_S is the number of points of the input. If it is 0, the number is given at launch instead as runtimeS, and
// must be in (S_PAD - 96, S_PAD]. S_PAD is a multiple of 96 and determines how much shared memory the kernel uses.
template<bool HAS_MASK, int Q_SPLITS, bool ROTATED, bool V16 = false, int FIXED_S = 361, int S_PAD = 384>
__global__ void __launch_bounds__(attentionWarps(S_PAD) * 32, 2)
attentionKernel(
  AttentionInput<V16> QKV,
  const half2* __restrict__ ropeCosSin,
  const uint32_t* __restrict__ maskBits, // [B * 12] when HAS_MASK and not V16
  void* __restrict__ O_out,              // [M, C], FP16 if V16, else INT8
  float* __restrict__ O_grp_scale,       // [heads, Mp_alloc], unused if V16
  int Mp_alloc,
  int runtimeS
) {
  static_assert(!V16 || ROTATED);
  constexpr int DV = V16 ? 16 : 32;
  const int C_DIM = static_cast<int>(gridDim.y) * DV;
  constexpr int QKV_STRIDE = 32;
  const int S = FIXED_S ? FIXED_S : runtimeS;
  constexpr int BKV = 96;                  // Keys and values per tile
  constexpr int NUM_TILES = S_PAD / BKV;
  constexpr int WORDS_PER_TILE = BKV / 32;
  constexpr int D = 32;
  constexpr int NT = BKV / 8;
  constexpr int NWARPS = attentionWarps(S_PAD);
  constexpr int NTHREADS = NWARPS * 32;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gr = lane >> 2;
  const int q4 = lane & 3;

  const int qSplit = blockIdx.x;
  const int h = blockIdx.y;
  const int b = blockIdx.z;

  half* kSmem;
  half* vSmem;
  uint32_t* s_mBits;
  if constexpr (V16) {
    __shared__ __align__(16) half st[(D + DV) * S_PAD];
    __shared__ uint32_t packed[MASK_WORDS];
    kSmem = st;
    vSmem = st + D * S_PAD;
    s_mBits = packed;
  } else if constexpr (!HAS_MASK) {
    __shared__ __align__(16) half st_kv[2 * S_PAD * D]; // 48 KB for 19x19
    kSmem = st_kv;
    vSmem = st_kv + S_PAD * D;
    s_mBits = nullptr;
  } else {
    extern __shared__ __align__(16) half dyn_smem[];    // See maskedBytes
    kSmem = dyn_smem;
    vSmem = dyn_smem + S_PAD * D;
    s_mBits = reinterpret_cast<uint32_t*>(dyn_smem + 2 * S_PAD * D);
    if (tid < S_PAD / 32) s_mBits[tid] = maskBits[(size_t)b * MASK_WORDS + tid];
  }

  const size_t rows = (size_t)gridDim.z * S;
  const half* Qbase;
  const half* Kbase;
  const half* Vbase;
  const half2* ropeHead = nullptr;
  int kStride = D, vStride = DV;
  if constexpr (V16) {
    const int kvHead = h / QKV.queriesPerKV;
    Qbase = QKV.q + (size_t)b * S * QKV.qStride + h * D;
    Kbase = QKV.k + (size_t)b * S * QKV.kStride + kvHead * D;
    Vbase = QKV.v + (size_t)b * S * QKV.vStride + kvHead * DV;
    kStride = QKV.kStride;
    vStride = QKV.vStride;
    if constexpr (HAS_MASK) {
      for (int i = tid; i < S_PAD; i += NTHREADS) {
        bool valid = i < S && __half2float(QKV.mask[b*S+i]) > 0.5f;
        auto word = __ballot_sync(0xffffffff, valid);
        if (lane == 0) s_mBits[i >> 5] = word;
      }
    }
  } else {
    Qbase = QKV + (h * rows + b * S) * D;
    Kbase = Qbase + C_DIM * rows;
    Vbase = Qbase + C_DIM * rows * 2;
    ropeHead = ropeCosSin + (size_t)h * S * 16;
  }
  auto vIndex = [](int r, int c) {
    // Two consecutive V16 rows share one 32-channel bank swizzle.
    if constexpr (V16) return swz_off32(r >> 1, ((r & 1) << 4) + c);
    else return swz_off32(r,c);
  };

  // Before Hopper, load K directly into the rotary transform while staging
  // V asynchronously. Other architectures prefetch both matrices.
#if __CUDA_ARCH__ < 900
  constexpr bool directKey = !ROTATED;
#else
  constexpr bool directKey = false;
#endif
  if constexpr (!directKey) {
    #pragma unroll
    for (int i = tid; i < (FIXED_S ? FIXED_S : S_PAD) * 4; i += NTHREADS) {
      int row = i >> 2;
      if (!FIXED_S && row >= S) break;
      int chunk = i & 3;
      int swz = (row << 5) | ((chunk ^ bankXor64(row)) << 3);
      cp_async16(&kSmem[swz], Kbase + (size_t)row * kStride + (chunk << 3));
    }
    asm volatile("cp.async.commit_group;\n");
  }
  #pragma unroll
  for (int i = tid; i < (FIXED_S ? FIXED_S : S_PAD) * (DV/8); i += NTHREADS) {
    const int row = i / (DV/8);
    if (!FIXED_S && row >= S) break;
    const int col = (i % (DV/8)) * 8;
    cp_async16(&vSmem[vIndex(row,col)],Vbase + (size_t)row * vStride + col);
  }
  asm volatile("cp.async.commit_group;\n");
  for (int i = tid; i < (S_PAD - S) * 4; i += NTHREADS) {
    int row = S + (i >> 2);
    int chunk = i & 3;
    int swz = (row << 5) | ((chunk ^ bankXor64(row)) << 3);
    *reinterpret_cast<uint4*>(&kSmem[swz]) = make_uint4(0, 0, 0, 0);
    if (chunk < DV/8)
      *reinterpret_cast<uint4*>(&vSmem[vIndex(row,chunk*8)]) = make_uint4(0, 0, 0, 0);
  }
  if constexpr (!directKey && !ROTATED) {
    asm volatile("cp.async.wait_group 1;\n");
    __syncthreads();
  }

  auto is_valid_pos = [&](int pos) -> bool {
    if constexpr (HAS_MASK) {
      return (pos < S) && (((s_mBits[pos >> 5] >> (pos & 31)) & 1u) != 0u);
    } else {
      return pos < S;
    }
  };

  const float scaleLog2 = 0.17677669529663687f * 1.4426950408889634f; // log2(e) / sqrt(32)
  constexpr int TOTAL_QTILES = ((FIXED_S ? FIXED_S : S_PAD) + 15) / 16;
  constexpr int QTILES_PER_SPLIT = (TOTAL_QTILES + Q_SPLITS - 1) / Q_SPLITS;
  constexpr int QTILES_PER_WARP = (QTILES_PER_SPLIT + NWARPS - 1) / NWARPS;
  constexpr bool DO_Q_OVL = QTILES_PER_WARP == 1 && !HAS_MASK;

  // In-place 128-bit FP16 2D RoPE on kSmem
  if constexpr (!ROTATED) {
    constexpr int ROW_STEP = NTHREADS >> 2;
    const int row_grp = tid >> 2;
    for (int base = 0; base < S; base += ROW_STEP) {
      int row = base + row_grp;
      if (row < S) {
        int swz = (row << 5) | ((q4 ^ bankXor64(row)) << 3);
        uint4 kv;
        if constexpr (directKey)
          kv = __ldg(reinterpret_cast<const uint4*>(Kbase + (size_t)row * QKV_STRIDE + q4 * 8));
        else
          kv = *reinterpret_cast<const uint4*>(&kSmem[swz]);
        uint4 cs_u = __ldg(reinterpret_cast<const uint4*>(ropeHead + row * 16 + q4 * 4));
        *reinterpret_cast<uint4*>(&kSmem[swz]) = make_uint4(
          apply_rope_fp16x2(kv.x, cs_u.x), apply_rope_fp16x2(kv.y, cs_u.y),
          apply_rope_fp16x2(kv.z, cs_u.z), apply_rope_fp16x2(kv.w, cs_u.w));
      }
    }
  }

  auto load_q_tile_fn = [&](int qRowStart, uint32_t qA[2][4]) {
    __half2 scH2 = __float2half2_rn(scaleLog2);
    auto load_q_row = [&](int r, uint32_t& o0, uint32_t& o1, uint32_t& o2, uint32_t& o3) {
      const bool live = (r < S);
      const int r_safe = live ? r : 0;
      if constexpr (V16) {
        // Each lane supplies one pair per group of eight columns.
        auto pair = [&](int col) {
          if (!live) return 0u;
          const half2 a = *reinterpret_cast<const half2*>(Qbase + (size_t)r * QKV.qStride + q4*2 + col);
          half2 x = __hmul2(a,scH2);
          return *reinterpret_cast<uint32_t*>(&x);
        };
        o0 = pair(0); o1 = pair(8); o2 = pair(16); o3 = pair(24);
        return;
      }
      uint4 qv  = live ? __ldg(reinterpret_cast<const uint4*>(Qbase + (size_t)r_safe * QKV_STRIDE + q4 * 8)) : make_uint4(0, 0, 0, 0);
      if constexpr (ROTATED) {
        o0 = qv.x; o1 = qv.y; o2 = qv.z; o3 = qv.w;
        return;
      }
      uint4 csu = live ? __ldg(reinterpret_cast<const uint4*>(ropeHead + (C_DIM / 32) * S * 16 + r_safe * 16 + q4 * 4)) : make_uint4(0, 0, 0, 0);
      if (live) {
        __half2 s0 = __hmul2(*reinterpret_cast<__half2*>(&qv.x), scH2);
        __half2 s1 = __hmul2(*reinterpret_cast<__half2*>(&qv.y), scH2);
        __half2 s2 = __hmul2(*reinterpret_cast<__half2*>(&qv.z), scH2);
        __half2 s3 = __hmul2(*reinterpret_cast<__half2*>(&qv.w), scH2);
        o0 = apply_rope_fp16x2(*reinterpret_cast<uint32_t*>(&s0), csu.x);
        o1 = apply_rope_fp16x2(*reinterpret_cast<uint32_t*>(&s1), csu.y);
        o2 = apply_rope_fp16x2(*reinterpret_cast<uint32_t*>(&s2), csu.z);
        o3 = apply_rope_fp16x2(*reinterpret_cast<uint32_t*>(&s3), csu.w);
      } else {
        o0 = o1 = o2 = o3 = 0u;
      }
    };
    load_q_row(qRowStart + gr,     qA[0][0], qA[0][2], qA[1][0], qA[1][2]);
    load_q_row(qRowStart + gr + 8, qA[0][1], qA[0][3], qA[1][1], qA[1][3]);
  };

  uint32_t qA_ovl[2][4];
  if constexpr (DO_Q_OVL) {
    int qTileIdx = qSplit * QTILES_PER_SPLIT + warp;
    if (qTileIdx < TOTAL_QTILES) load_q_tile_fn(qTileIdx * 16, qA_ovl);
  }

  asm volatile("cp.async.wait_group 0;\n");
  __syncthreads();

  #pragma unroll 1
  for (int qt = 0; qt < QTILES_PER_WARP; qt++) {
    int qTileIdx = qSplit * QTILES_PER_SPLIT + warp + qt * NWARPS;
    if (qTileIdx >= TOTAL_QTILES || qTileIdx >= (qSplit + 1) * QTILES_PER_SPLIT) continue;
    int qRowStart = qTileIdx * 16;

    if constexpr (HAS_MASK) {
      uint32_t qMask16 = (s_mBits[qTileIdx >> 1] >> ((qTileIdx & 1) << 4)) & 0xFFFFu;
      if (qMask16 == 0u) {
        auto zero_row = [&](int r) {
          if (r >= S) return;
          int global_row = b * S + r;
          if constexpr (V16) {
            #pragma unroll
            for(int vc = 0; vc < DV; vc += 8)
              *reinterpret_cast<uint32_t*>(static_cast<half*>(O_out) + (size_t)global_row*C_DIM + h*DV + q4*2 + vc) = 0;
          } else {
            *reinterpret_cast<uint2*>(reinterpret_cast<int8_t*>(O_out) + (size_t)global_row * C_DIM + h * 32 + q4 * 8) = make_uint2(0, 0);
            if (q4 == 0) O_grp_scale[(size_t)h * Mp_alloc + global_row] = 0.0f;
          }
        };
        zero_row(qRowStart + gr);
        zero_row(qRowStart + gr + 8);
        continue;
      }
    }

    uint32_t qA[2][4];
    if constexpr (DO_Q_OVL) {
      #pragma unroll
      for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) qA[i][j] = qA_ovl[i][j];
    } else {
      load_q_tile_fn(qRowStart, qA);
    }

    // The output before normalization, a sum over up to 361 keys with weights of at most 1. In FP16 it can only
    // overflow if the V values average more than about 180.
    uint32_t oAccH[4][2] = {{0,0},{0,0},{0,0},{0,0}};
    half2 rowMax = __float2half2_rn(-65504.0f);
    float rowSum0 = 0.0f, rowSum1 = 0.0f;

    // Prefetch V only while the registers of a second query tile are not needed.
    // A type, since CUDA 11 does not accept captured constants as conditions in the lambda below.
    using UsePvBpref = std::integral_constant<bool,DO_Q_OVL>;

    // Without a mask, only the last tile has padding.
    auto run_tile = [&](int tile, auto firstTag, auto lastTag) {
      constexpr bool FIRST = decltype(firstTag)::value;
      [[maybe_unused]] constexpr bool LAST = decltype(lastTag)::value;
      uint32_t anyMask = 0xFFFFFFFFu, allMask = 0xFFFFFFFFu;
      (void)anyMask; (void)allMask;
      if constexpr (HAS_MASK) {
        anyMask = 0u;
        allMask = 0xFFFFFFFFu;
        #pragma unroll
        for (int wi = 0; wi < WORDS_PER_TILE; wi++) {
          uint32_t w = s_mBits[tile * WORDS_PER_TILE + wi];
          anyMask |= w;
          allMask &= w;
        }
        if (anyMask == 0u) return;
      }
      const int kvOff = tile * BKV;
      uint32_t sH[NT][2];
      #pragma unroll
      for (int nt = 0; nt < NT; nt++) { sH[nt][0] = 0u; sH[nt][1] = 0u; }

      #pragma unroll
      for (int kt = 0; kt < 2; kt++) {
        #pragma unroll
        for (int ntp = 0; ntp < NT / 2; ntp++) {
          uint32_t bf[4];
          int kr = kvOff + ntp * 16 + ((lane >> 4) & 1) * 8 + (lane & 7);
          int kc = kt * 16 + ((lane >> 3) & 1) * 8;
          ldmatrix_x4(bf[0], bf[1], bf[2], bf[3], &kSmem[swz_off32(kr, kc)]);
          mma_f16_16816(sH[2 * ntp], qA[kt], bf);
          mma_f16_16816(sH[2 * ntp + 1], qA[kt], bf + 2);
        }
      }

      __half2 hmax0 = __float2half2_rn(-65504.0f);
      __half2 hmax1 = __float2half2_rn(-65504.0f);
      if constexpr (HAS_MASK) {
        if (allMask != 0xFFFFFFFFu) {
          #pragma unroll
          for (int nt = 0; nt < NT; nt++) {
            uint32_t w = s_mBits[tile * WORDS_PER_TILE + (nt >> 2)];
            uint32_t pair = (w >> (((nt & 3) << 3) + (q4 << 1))) & 3u;
            uint32_t keep = ((pair & 1u) ? 0x0000FFFFu : 0u) | ((pair & 2u) ? 0xFFFF0000u : 0u);
            uint32_t fill = 0xFC00FC00u & ~keep; // -infinity in FP16. rowMax is always finite, so exp2 of the difference is 0.
            sH[nt][0] = (sH[nt][0] & keep) | fill;
            sH[nt][1] = (sH[nt][1] & keep) | fill;
          }
        }
        #pragma unroll
        for (int nt = 0; nt < NT; nt++) {
          hmax0 = __hmax2(hmax0, *reinterpret_cast<__half2*>(&sH[nt][0]));
          hmax1 = __hmax2(hmax1, *reinterpret_cast<__half2*>(&sH[nt][1]));
        }
      } else {
        if constexpr (!LAST) {
          #pragma unroll
          for (int nt = 0; nt < NT; nt++) {
            hmax0 = __hmax2(hmax0, *reinterpret_cast<__half2*>(&sH[nt][0]));
            hmax1 = __hmax2(hmax1, *reinterpret_cast<__half2*>(&sH[nt][1]));
          }
        } else {
          #pragma unroll
          for (int nt = 0; nt < NT; nt++) {
            int c0 = kvOff + nt * 8 + q4 * 2;
            uint32_t keep = ((c0 < S) ? 0x0000FFFFu : 0u) | ((c0 + 1 < S) ? 0xFFFF0000u : 0u);
            uint32_t fill = 0xFC00FC00u & ~keep;
            sH[nt][0] = (sH[nt][0] & keep) | fill;
            sH[nt][1] = (sH[nt][1] & keep) | fill;
            hmax0 = __hmax2(hmax0, *reinterpret_cast<__half2*>(&sH[nt][0]));
            hmax1 = __hmax2(hmax1, *reinterpret_cast<__half2*>(&sH[nt][1]));
          }
        }
      }
      updateAttentionMax<FIRST>(attentionRowMax(hmax0, hmax1), rowMax, rowSum0, rowSum1, oAccH);

      half2 hSum0 = __float2half2_rn(0.0f), hSum1 = __float2half2_rn(0.0f);
      const half2 nm0H = __low2half2(rowMax), nm1H = __high2half2(rowMax);
      #pragma unroll
      for (int c = 0; c < NT / 4; c++) {
        uint32_t pA[2][4];
        #pragma unroll
        for (int sub = 0; sub < 2; sub++) {
          int kt2 = 2 * c + sub;
          __half2 d0 = __hsub2(*reinterpret_cast<__half2*>(&sH[2*kt2][0]), nm0H);
          __half2 d1 = __hsub2(*reinterpret_cast<__half2*>(&sH[2*kt2][1]), nm1H);
          __half2 d2 = __hsub2(*reinterpret_cast<__half2*>(&sH[2*kt2+1][0]), nm0H);
          __half2 d3 = __hsub2(*reinterpret_cast<__half2*>(&sH[2*kt2+1][1]), nm1H);
          pA[sub][0] = fast_exp2_f16x2(*reinterpret_cast<uint32_t*>(&d0));
          pA[sub][1] = fast_exp2_f16x2(*reinterpret_cast<uint32_t*>(&d1));
          pA[sub][2] = fast_exp2_f16x2(*reinterpret_cast<uint32_t*>(&d2));
          pA[sub][3] = fast_exp2_f16x2(*reinterpret_cast<uint32_t*>(&d3));
          hSum0 = __hadd2(hSum0, __hadd2(*reinterpret_cast<__half2*>(&pA[sub][0]), *reinterpret_cast<__half2*>(&pA[sub][2])));
          hSum1 = __hadd2(hSum1, __hadd2(*reinterpret_cast<__half2*>(&pA[sub][1]), *reinterpret_cast<__half2*>(&pA[sub][3])));
        }
        if constexpr (UsePvBpref::value && !V16) {
          uint32_t vb0[4], vb1[4];
          int vr0 = kvOff + (2 * c) * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
          int vc0 = ((lane >> 4) & 1) * 8;
          ldmatrix_x4_trans(vb0[0], vb0[1], vb0[2], vb0[3], &vSmem[swz_off32(vr0, vc0)]);
          ldmatrix_x4_trans(vb1[0], vb1[1], vb1[2], vb1[3], &vSmem[swz_off32(vr0, 16 + vc0)]);
          mma_f16_16816(oAccH[0], pA[0], vb0);
          mma_f16_16816(oAccH[1], pA[0], vb0 + 2);
          int vr1 = vr0 + 16;
          ldmatrix_x4_trans(vb0[0], vb0[1], vb0[2], vb0[3], &vSmem[swz_off32(vr1, vc0)]);
          mma_f16_16816(oAccH[2], pA[0], vb1);
          mma_f16_16816(oAccH[3], pA[0], vb1 + 2);
          ldmatrix_x4_trans(vb1[0], vb1[1], vb1[2], vb1[3], &vSmem[swz_off32(vr1, 16 + vc0)]);
          mma_f16_16816(oAccH[0], pA[1], vb0);
          mma_f16_16816(oAccH[1], pA[1], vb0 + 2);
          mma_f16_16816(oAccH[2], pA[1], vb1);
          mma_f16_16816(oAccH[3], pA[1], vb1 + 2);
        } else {
          #pragma unroll
          for (int sub = 0; sub < 2; sub++) {
            int vr = kvOff + (2 * c + sub) * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
            int vc = ((lane >> 4) & 1) * 8;
            uint32_t vb[4];
            ldmatrix_x4_trans(vb[0], vb[1], vb[2], vb[3], &vSmem[vIndex(vr,vc)]);
            mma_f16_16816(oAccH[0], pA[sub], vb);
            mma_f16_16816(oAccH[1], pA[sub], vb + 2);
            if constexpr (!V16) {
              ldmatrix_x4_trans(vb[0], vb[1], vb[2], vb[3], &vSmem[swz_off32(vr, 16 + vc)]);
              mma_f16_16816(oAccH[2], pA[sub], vb);
              mma_f16_16816(oAccH[3], pA[sub], vb + 2);
            }
          }
        }
      }
      const float2 hs0 = __half22float2(hSum0), hs1 = __half22float2(hSum1);
      rowSum0 += hs0.x + hs0.y;
      rowSum1 += hs1.x + hs1.y;
    };

    if constexpr (!HAS_MASK) {
      run_tile(0, std::true_type{}, std::bool_constant<NUM_TILES == 1>{});
      if constexpr (NUM_TILES > 1) {
        #pragma unroll 1
        for (int tile = 1; tile < NUM_TILES - 1; tile++)
          run_tile(tile, std::false_type{}, std::false_type{});
        run_tile(NUM_TILES - 1, std::false_type{}, std::true_type{});
      }
    } else {
      #pragma unroll 1
      for (int tile = 0; tile < NUM_TILES; tile++)
        run_tile(tile, std::false_type{}, std::false_type{});
    }

    int r0 = qRowStart + gr;
    int r1 = r0 + 8;

    auto write_row = [&](int r, float partialSum, int halfIdx) {
      const float rSum = attentionRowSum(partialSum);
      bool live = (r < S) && is_valid_pos(r);
      if constexpr (V16) {
        const float inv = (live && rSum > 0.0f) ? fast_rcp(rSum) : 0.0f;
        const half2 invH = __float2half2_rn(inv);
        if (r < S) {
          half* out = static_cast<half*>(O_out) + (size_t)(b*S+r)*C_DIM + h*DV + q4*2;
          #pragma unroll
          for (int j = 0; j < DV/8; j++)
            *reinterpret_cast<half2*>(out + j*8) = __hmul2(*reinterpret_cast<half2*>(&oAccH[j][halfIdx]),invH);
        }
      } else {
        const half2 h0 = *reinterpret_cast<__half2*>(&oAccH[0][halfIdx]);
        const half2 h1 = *reinterpret_cast<__half2*>(&oAccH[1][halfIdx]);
        const half2 h2 = *reinterpret_cast<__half2*>(&oAccH[2][halfIdx]);
        const half2 h3 = *reinterpret_cast<__half2*>(&oAccH[3][halfIdx]);
        const half2 hmx = __hmax2(__hmax2(__habs2(h0), __habs2(h1)), __hmax2(__habs2(h2), __habs2(h3)));
        const float inv = (rSum > 0.0f) ? fast_rcp(rSum) : 0.0f;
        const float2 mf = __half22float2(hmx);
        float amax = fmaxf(mf.x, mf.y);
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
        const float sc = live ? (fmaxf(amax * inv, 1e-12f) * (1.0f / 127.0f)) : 0.0f;
        const float inv_s = (live && amax > 1e-12f) ? (127.0f * fast_rcp(amax)) : 0.0f;
        float2 f0 = __half22float2(h0), f1 = __half22float2(h1), f2 = __half22float2(h2), f3 = __half22float2(h3);
        uint32_t u0 = packNormalizedS8x4(f0.x * inv_s, f0.y * inv_s, f1.x * inv_s, f1.y * inv_s);
        uint32_t u1 = packNormalizedS8x4(f2.x * inv_s, f2.y * inv_s, f3.x * inv_s, f3.y * inv_s);
        const uint2 out8 = make_uint2(u0, u1);
        if (r < S) {
          int global_row = b * S + r;
          *reinterpret_cast<uint2*>(reinterpret_cast<int8_t*>(O_out) + (size_t)global_row * C_DIM + h * 32 + q4 * 8) = out8;
          if (q4 == 0) O_grp_scale[(size_t)h * Mp_alloc + global_row] = sc;
        }
      }
    };
    write_row(r0, rowSum0, 0);
    write_row(r1, rowSum1, 1);
  }
}

//--------------------------------------------------------------------------------------------------
// INT8 projections
//--------------------------------------------------------------------------------------------------

// In all projections, a zero template width means that the width is given at launch instead. The grid
// always covers the output with an integral number of tiles.

// Copies columns [kOff, kOff+64) of Rows rows of src, each K bytes long, into shared memory.
// K is a multiple of 32, so the last tile of a row may be half empty and is filled with zeros.
template<bool Partial, int Rows, int Threads>
__device__ __forceinline__ void loadTile64(int8_t* smem, const int8_t* src, int kOff, int K) {
  // The number of copies per thread is a constant where possible, which avoids slow branches.
  constexpr int Vectors = Rows*4;
  #pragma unroll
  for (int i = 0; i < (Vectors + Threads - 1) / Threads; i++) {
    const int vec = threadIdx.x + i*Threads;
    if (Vectors % Threads != 0 && vec >= Vectors) break;
    const int row = vec >> 2;
    const int col = vec & 3;
    const int k = kOff + col*16;
    int8_t* dst = smem + row*64 + (col ^ bankXor64(row))*16;
    if (!Partial || k < K)
      cp_async16(dst,src + (size_t)row*K + k);
    else
      *reinterpret_cast<int4*>(dst) = make_int4(0,0,0,0);
  }
}

// The Q, K and V projections, with FP16 output in the layout that attentionKernel reads.
template<int FixedK, int BM, int BN, int WM_W, int WN_W, int MB, int STAGES, bool PREF_AB, bool ROTATE>
__global__ void __launch_bounds__(WM_W * WN_W * 32, MB)
qkvKernel(
  const int8_t* __restrict__ A,
  const float*  __restrict__ sA,
  const int8_t* __restrict__ W,
  const float*  __restrict__ sW,
  half* __restrict__ D,
  int M, const half2* __restrict__ rope, int area, int runtimeK
) {
  const int K_DIM = FixedK ? FixedK : runtimeK;
  const int N_DIM = 3 * K_DIM;
  constexpr bool PARTIAL = FixedK == 0 || FixedK % 64 != 0;
  constexpr int NTH = WM_W * WN_W * 32;
  constexpr int WM = BM / WM_W;
  constexpr int WN = BN / WN_W;
  constexpr int MR = WM / 16;
  constexpr int NT = WN / 8;
  __shared__ __align__(16) struct {
    int8_t a[STAGES][BM * 64];
    int8_t w[STAGES][BN * 64];
  } smem;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gr = lane >> 2;
  const int q4 = lane & 3;
  const int wm = (WN_W == 2) ? (warp >> 1) : ((WN_W == 4) ? (warp >> 2) : (warp / WN_W));
  const int wn = (WN_W == 2) ? (warp & 1)  : ((WN_W == 4) ? (warp & 3)  : (warp % WN_W));

  constexpr int GROUP_M = 8;
  const int numM = gridDim.x;
  const int numN = N_DIM / BN;
  const int lin = blockIdx.y * numM + blockIdx.x;
  const int grpSz = GROUP_M * numN;
  const int grpId = lin / grpSz;
  const int firstM = grpId * GROUP_M;
  const int gm = min(GROUP_M, numM - firstM);
  const int inGrp = lin - grpId * grpSz;
  const int mTile = firstM + (inGrp % gm);
  const int nTile = inGrp / gm;
  const int mBase = mTile * BM;
  const int nBase = nTile * BN;

  auto load_stage = [&](int stage, int kStage) {
    loadTile64<PARTIAL,BM,NTH>(smem.a[stage],A + (size_t)mBase*K_DIM,kStage*64,K_DIM);
    loadTile64<PARTIAL,BN,NTH>(smem.w[stage],W + (size_t)nBase*K_DIM,kStage*64,K_DIM);
    asm volatile("cp.async.commit_group;\n");
  };

  int32_t acc[MR][NT][4];
  #pragma unroll
  for (int mr = 0; mr < MR; mr++)
    #pragma unroll
    for (int nt = 0; nt < NT; nt++)
      #pragma unroll
      for (int k = 0; k < 4; k++) acc[mr][nt][k] = 0;

  auto compute_stage = [&](int cur) {
    if constexpr (PREF_AB && BM / WM_W == 32 && BN / WN_W == 64) {
      uint32_t aF[2][2][4];
      uint32_t b[2][4];
      #pragma unroll
      for (int mr = 0; mr < 2; mr++) {
        int ar = wm * WM + mr * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
        int ac = (lane >> 4);
        ldmatrix_x4(aF[0][mr][0], aF[0][mr][1], aF[0][mr][2], aF[0][mr][3], &smem.a[cur][(ar << 6) | ((ac ^ bankXor64(ar)) << 4)]);
      }
      {
        int br = wn * WN + (lane >> 4) * 8 + (lane & 7);
        int bc = ((lane >> 3) & 1);
        ldmatrix_x4(b[0][0], b[0][1], b[0][2], b[0][3], &smem.w[cur][(br << 6) | ((bc ^ bankXor64(br)) << 4)]);
      }
      #pragma unroll
      for (int kk = 0; kk < 2; kk++) {
        #pragma unroll
        for (int ntp = 0; ntp < 4; ntp++) {
          int c = (kk * 4 + ntp) & 1, nxt = c ^ 1;
          if (ntp + 1 < 4) {
            int br = wn * WN + (2 * (ntp + 1) + (lane >> 4)) * 8 + (lane & 7);
            int bc = kk * 2 + ((lane >> 3) & 1);
            ldmatrix_x4(b[nxt][0], b[nxt][1], b[nxt][2], b[nxt][3], &smem.w[cur][(br << 6) | ((bc ^ bankXor64(br)) << 4)]);
          } else if (kk == 0) {
            #pragma unroll
            for (int mr = 0; mr < 2; mr++) {
              int ar = wm * WM + mr * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
              int ac = 2 + (lane >> 4);
              ldmatrix_x4(aF[1][mr][0], aF[1][mr][1], aF[1][mr][2], aF[1][mr][3], &smem.a[cur][(ar << 6) | ((ac ^ bankXor64(ar)) << 4)]);
            }
            int br = wn * WN + (lane >> 4) * 8 + (lane & 7);
            int bc = 2 + ((lane >> 3) & 1);
            ldmatrix_x4(b[nxt][0], b[nxt][1], b[nxt][2], b[nxt][3], &smem.w[cur][(br << 6) | ((bc ^ bankXor64(br)) << 4)]);
          }
          mma_s8_16832(acc[0][2 * ntp],     aF[kk][0], &b[c][0]);
          mma_s8_16832(acc[1][2 * ntp],     aF[kk][1], &b[c][0]);
          mma_s8_16832(acc[0][2 * ntp + 1], aF[kk][0], &b[c][2]);
          mma_s8_16832(acc[1][2 * ntp + 1], aF[kk][1], &b[c][2]);
        }
      }
    } else {
      #pragma unroll
      for (int kk = 0; kk < 2; kk++) {
        uint32_t aFrag[MR][4];
        #pragma unroll
        for (int mr = 0; mr < MR; mr++) {
          int ar = wm * WM + mr * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
          int ac = kk * 2 + (lane >> 4);
          ldmatrix_x4(aFrag[mr][0], aFrag[mr][1], aFrag[mr][2], aFrag[mr][3], &smem.a[cur][(ar << 6) | ((ac ^ bankXor64(ar)) << 4)]);
        }
        #pragma unroll
        for (int ntp = 0; ntp < NT / 2; ntp++) {
          int br = wn * WN + (2 * ntp + (lane >> 4)) * 8 + (lane & 7);
          int bc = kk * 2 + ((lane >> 3) & 1);
          uint32_t b0[2], b1[2];
          ldmatrix_x4(b0[0], b0[1], b1[0], b1[1], &smem.w[cur][(br << 6) | ((bc ^ bankXor64(br)) << 4)]);
          #pragma unroll
          for (int mr = 0; mr < MR; mr++) mma_s8_16832(acc[mr][2 * ntp], aFrag[mr], b0);
          #pragma unroll
          for (int mr = 0; mr < MR; mr++) mma_s8_16832(acc[mr][2 * ntp + 1], aFrag[mr], b1);
        }
      }
    }
  };

  const int K_STAGES = (K_DIM + 63) / 64;
  if constexpr (STAGES == 3) {
    load_stage(0, 0);
    load_stage(1, 1);
    #pragma unroll
    for (int ks = 0; ks < K_STAGES; ks++) {
      if (ks + 1 < K_STAGES) { asm volatile("cp.async.wait_group 1;\n"); }
      else                   { asm volatile("cp.async.wait_group 0;\n"); }
      __syncthreads();
      if (ks + 2 < K_STAGES) load_stage((ks + 2) % 3, ks + 2);
      compute_stage(ks % 3);
    }
  } else {
    load_stage(0, 0);
    #pragma unroll
    for (int ks = 0; ks < K_STAGES; ks++) {
      int cur = ks & 1;
      if (ks + 1 < K_STAGES) {
        load_stage(cur ^ 1, ks + 1);
        asm volatile("cp.async.wait_group 1;\n");
      } else {
        asm volatile("cp.async.wait_group 0;\n");
      }
      __syncthreads();
      compute_stage(cur);
      if (ks + 1 < K_STAGES) __syncthreads();
    }
  }

  // For short QKV projections it can be cheaper to do RoPE here once
  // than to reload and rotate every key in each attention split.
  auto rotate = [&](uint4 v, int r, int c) {
    if constexpr (ROTATE) {
      if (c < 2*K_DIM) {
        const int head = (c < K_DIM ? c + K_DIM : c - K_DIM) >> 5;
        const uint4 cs = __ldg(reinterpret_cast<const uint4*>(rope + (head * area + (area == 361 ? r % 361 : r % area)) * 16 + q4 * 4));
        if (c < K_DIM) {
          const half2 gain = __float2half2_rn(0.17677669529663687f * 1.4426950408889634f);
          half2* p = reinterpret_cast<half2*>(&v);
          #pragma unroll
          for (int i = 0; i < 4; i++) p[i] = __hmul2(p[i],gain);
        }
        return make_uint4(apply_rope_fp16x2(v.x,cs.x),apply_rope_fp16x2(v.y,cs.y),
                          apply_rope_fp16x2(v.z,cs.z),apply_rope_fp16x2(v.w,cs.w));
      }
    }
    return v;
  };

  // Give each attention CTA a contiguous [M, 32] head.
  auto address = [&](int row, int col) {
    return D + (size_t)(col & ~31) * M + row * 32 + (col & 31);
  };

  float2 sw[NT];
  #pragma unroll
  for (int nt = 0; nt < NT; nt++)
    sw[nt] = __ldg(reinterpret_cast<const float2*>(sW + nBase + wn * WN + nt * 8 + q4 * 2));
  #pragma unroll
  for (int mr = 0; mr < MR; mr++) {
    #pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      const int r = mBase + wm * WM + mr * 16 + gr + hr * 8;
      if (r >= M) continue;
      const float sa = sA[r];
      #pragma unroll
      for (int g = 0; g < NT / 4; g++) {
        const int col = nBase + wn * WN + g * 32;
        uint32_t v[4];
        #pragma unroll
        for (int k = 0; k < 4; k++)
          v[k] = pack_h2((float)acc[mr][4*g+k][2*hr]*sa*sw[4*g+k].x, (float)acc[mr][4*g+k][2*hr+1]*sa*sw[4*g+k].y);
        *reinterpret_cast<uint4*>(address(r, col + q4 * 8)) = rotate(make_uint4(v[0],v[1],v[2],v[3]),r,col);
      }
    }
  }
}

// The two input projections of the FFN and SwiGLU, with INT8 output and one scale per token and group
// of 64 channels.
template<int FixedK, int FixedF, int STAGES, bool Rotate>
__global__ void __launch_bounds__(FFN_UP_WARPS * 32, 2)
ffnUpKernel(
  const int8_t* __restrict__ A,
  const float*  __restrict__ sA,
  const int8_t* __restrict__ W_ug,
  const float*  __restrict__ sW_ug,
  int8_t* __restrict__ P_i8,
  float*  __restrict__ sP_col,
  int M, int Mp_alloc, int runtimeK
) {
  const int C_DIM = FixedK ? FixedK : runtimeK;
  const int FFN_DIM = FixedF ? FixedF : int(gridDim.y) * 64;
  constexpr bool PARTIAL = FixedK == 0 || FixedK % 64 != 0;
  constexpr int NTH = FFN_UP_WARPS * 32;
  constexpr int BM = 128;
  constexpr int WM = 32;
  constexpr int MR = WM / 16;

  __shared__ __align__(16) struct {
    int8_t a[STAGES][BM * 64];
    int8_t wu[STAGES][64 * 64];
    int8_t wg[STAGES][64 * 64];
  } smem;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gr = lane >> 2, q4 = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;

  constexpr int GROUP_M = 8;
  const int numM = gridDim.x, numN = FFN_DIM / 64;
  const int lin = blockIdx.y * numM + blockIdx.x;
  const int grpSz = GROUP_M * numN, grpId = lin / grpSz, firstM = grpId * GROUP_M;
  const int gm = min(GROUP_M, numM - firstM), inGrp = lin - grpId * grpSz;
  const int mTile = firstM + (inGrp % gm), nTile = inGrp / gm;
  const int mBase = mTile * BM, nBase = nTile * 64;
  const int8_t* W_up = W_ug + (size_t)nTile * 128 * C_DIM;
  const int8_t* W_gt = W_up + (size_t)64 * C_DIM;

  auto ld = [&](int st, int ks) {
    loadTile64<PARTIAL,BM,NTH>(smem.a[st],A + (size_t)mBase*C_DIM,ks*64,C_DIM);
    loadTile64<PARTIAL,64,NTH>(smem.wu[st],W_up,ks*64,C_DIM);
    loadTile64<PARTIAL,64,NTH>(smem.wg[st],W_gt,ks*64,C_DIM);
    asm volatile("cp.async.commit_group;\n");
  };

  int32_t accU[MR][4][4], accG[MR][4][4];
  #pragma unroll
  for (int mr = 0; mr < MR; mr++)
    #pragma unroll
    for (int nt = 0; nt < 4; nt++)
      #pragma unroll
      for (int k = 0; k < 4; k++) { accU[mr][nt][k] = 0; accG[mr][nt][k] = 0; }

  auto comp = [&](int cur) {
    uint32_t aF[2][4], bu0[2], bu1[2], bg0[2], bg1[2];
    #pragma unroll
    for (int mr = 0; mr < 2; mr++) {
      int ar = wm*WM + mr*16 + ((lane>>3)&1)*8 + (lane&7), ac = (lane>>4);
      ldmatrix_x4(aF[mr][0], aF[mr][1], aF[mr][2], aF[mr][3], &smem.a[cur][(ar<<6)|((ac^ bankXor64(ar))<<4)]);
    }
    {
      int br = wn*32 + (lane>>4)*8 + (lane&7), bc = ((lane>>3)&1), sw = (br<<6)|((bc^ bankXor64(br))<<4);
      ldmatrix_x4(bu0[0], bu0[1], bu1[0], bu1[1], &smem.wu[cur][sw]);
      ldmatrix_x4(bg0[0], bg0[1], bg1[0], bg1[1], &smem.wg[cur][sw]);
    }
    #pragma unroll
    for (int kk = 0; kk < 2; kk++) {
      mma_s8_16832(accU[0][0], aF[0], bu0); mma_s8_16832(accU[0][1], aF[0], bu1);
      mma_s8_16832(accU[1][0], aF[1], bu0); mma_s8_16832(accU[1][1], aF[1], bu1);
      {
        int br = wn*32 + (2 + (lane>>4))*8 + (lane&7), bc = kk*2 + ((lane>>3)&1);
        ldmatrix_x4(bu0[0], bu0[1], bu1[0], bu1[1], &smem.wu[cur][(br<<6)|((bc^ bankXor64(br))<<4)]);
      }
      mma_s8_16832(accG[0][0], aF[0], bg0); mma_s8_16832(accG[0][1], aF[0], bg1);
      mma_s8_16832(accG[1][0], aF[1], bg0); mma_s8_16832(accG[1][1], aF[1], bg1);
      {
        int br = wn*32 + (2 + (lane>>4))*8 + (lane&7), bc = kk*2 + ((lane>>3)&1);
        ldmatrix_x4(bg0[0], bg0[1], bg1[0], bg1[1], &smem.wg[cur][(br<<6)|((bc^ bankXor64(br))<<4)]);
      }
      mma_s8_16832(accU[0][2], aF[0], bu0); mma_s8_16832(accU[0][3], aF[0], bu1);
      mma_s8_16832(accU[1][2], aF[1], bu0); mma_s8_16832(accU[1][3], aF[1], bu1);
      if (kk == 0) {
        int br = wn*32 + (lane>>4)*8 + (lane&7), bc = 2 + ((lane>>3)&1);
        ldmatrix_x4(bu0[0], bu0[1], bu1[0], bu1[1], &smem.wu[cur][(br<<6)|((bc^ bankXor64(br))<<4)]);
      }
      mma_s8_16832(accG[0][2], aF[0], bg0); mma_s8_16832(accG[0][3], aF[0], bg1);
      if (kk == 0) {
        int ar = wm*WM + ((lane>>3)&1)*8 + (lane&7), ac = 2 + (lane>>4);
        ldmatrix_x4(aF[0][0], aF[0][1], aF[0][2], aF[0][3], &smem.a[cur][(ar<<6)|((ac^ bankXor64(ar))<<4)]);
      }
      mma_s8_16832(accG[1][2], aF[1], bg0); mma_s8_16832(accG[1][3], aF[1], bg1);
      if (kk == 0) {
        int ar = wm*WM + 16 + ((lane>>3)&1)*8 + (lane&7), ac = 2 + (lane>>4);
        ldmatrix_x4(aF[1][0], aF[1][1], aF[1][2], aF[1][3], &smem.a[cur][(ar<<6)|((ac^ bankXor64(ar))<<4)]);
        int br = wn*32 + (lane>>4)*8 + (lane&7), bc = 2 + ((lane>>3)&1);
        ldmatrix_x4(bg0[0], bg0[1], bg1[0], bg1[1], &smem.wg[cur][(br<<6)|((bc^ bankXor64(br))<<4)]);
      }
    }
  };

  const int KS = (C_DIM + 63) / 64;
  if constexpr (STAGES == 3) {
    ld(0, 0); ld(1, 1);
    #pragma unroll
    for (int ks = 0; ks < KS; ks++) {
      if (ks + 1 < KS) asm volatile("cp.async.wait_group 1;\n");
      else             asm volatile("cp.async.wait_group 0;\n");
      __syncthreads();
      if (ks + 2 < KS) ld((ks + 2) % 3, ks + 2);
      comp(ks % 3);
    }
  } else {
    ld(0, 0);
    #pragma unroll
    for (int ks = 0; ks < KS; ks++) {
      int cur = ks & 1;
      // The previous stage is free once every warp reaches this barrier.
      // Prefetch while computing instead of taking two barriers per step.
      asm volatile("cp.async.wait_group 0;\n");
      __syncthreads();
      if (ks + 1 < KS) ld(cur ^ 1, ks + 1);
      comp(cur);
    }
  }

  // Stage KS % STAGES precedes the last sync, even when KS is odd.
  half2* pairMax = reinterpret_cast<half2*>(smem.a[KS % STAGES]);
  float2 swu[4], swg[4];
  #pragma unroll
  for (int nt = 0; nt < 4; nt++) {
    int c0 = nTile * 128 + wn*32 + nt*8 + q4*2;
    swu[nt] = __ldg(reinterpret_cast<const float2*>(sW_ug + c0));
    swg[nt] = __ldg(reinterpret_cast<const float2*>(sW_ug + c0 + 64));
    swu[nt].x *= 0.5f; swu[nt].y *= 0.5f;
  }
  __half2 hp[MR * 2][4];
  half2 prevPeak;
  #pragma unroll
  for (int mr = 0; mr < MR; mr++) {
    #pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      int ridx = mr * 2 + hr;
      int lr = wm*WM + mr*16 + hr*8 + gr;
      int gr_out = mBase + lr;
      bool live = (gr_out < M);
      float sa = live ? sA[gr_out] : 0.0f;
      float p[8];
      #pragma unroll
      for (int nt = 0; nt < 4; nt++) {
        float h0 = (float)accU[mr][nt][hr*2]   * sa * swu[nt].x;
        float h1 = (float)accU[mr][nt][hr*2+1] * sa * swu[nt].y;
        float g0 = (float)accG[mr][nt][hr*2]   * sa * swg[nt].x;
        float g1 = (float)accG[mr][nt][hr*2+1] * sa * swg[nt].y;
        float2 th = fast_tanh2(h0, h1);
        float su0 = fmaf(h0, th.x, h0), su1 = fmaf(h1, th.y, h1);
        if constexpr (Rotate) {
          // The first of the three steps of an 8-point Hadamard transform. Because of laneOrder32, p holds 8 consecutive
          // channels. The matching rows of the output projection and the gate were prepared by packPair in
          // fastcuda_dispatch.cpp.
          const float b = su1 * g1;
          p[nt*2] = fmaf(su0, g0, b);
          p[nt*2+1] = fmaf(su0, g0, -b);
        }
        else {
          p[nt*2] = su0 * g0;
          p[nt*2+1] = su1 * g1;
        }
      }
      #pragma unroll
      for (int nt = 0; nt < 4; nt++)
        hp[ridx][nt] = live ? __floats2half2_rn(p[nt*2], p[nt*2+1]) : __float2half2_rn(0.0f);
      if constexpr (Rotate) {
        #pragma unroll
        for (int step = 1; step < 4; step *= 2) {
          #pragma unroll
          for (int i = 0; i < 4; i++) {
            if (i & step) continue;
            const __half2 a = hp[ridx][i], b = hp[ridx][i+step];
            hp[ridx][i] = __hadd2(a, b);
            hp[ridx][i+step] = __hsub2(a, b);
          }
        }
      }
      __half2 hmx = __float2half2_rn(0.0f);
      #pragma unroll
      for (int nt = 0; nt < 4; nt++)
        hmx = __hmax2(hmx, __habs2(hp[ridx][nt]));
      if (hr == 0) prevPeak = hmx;
      else {
        half2 m = __hmax2(__lows2half2(prevPeak,hmx),__highs2half2(prevPeak,hmx));
        m = __hmax2(m,__shfl_xor_sync(0xffffffffu,m,1));
        m = __hmax2(m,__shfl_xor_sync(0xffffffffu,m,2));
        if (q4 == 0) pairMax[wm*32 + mr*16 + gr*2 + wn] = m;
      }
    }
  }
  __syncthreads();
  #pragma unroll
  for (int mr = 0; mr < MR; mr++) {
    #pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      int ridx = mr * 2 + hr;
      int lr = wm*WM + mr*16 + hr*8 + gr;
      int gr_out = mBase + lr;
      bool live = (gr_out < M);
      const half2* peak = pairMax + wm*32 + mr*16 + gr*2;
      const half2 both = __hmax2(peak[0],peak[1]);
      const float mx = hr == 0 ? __low2float(both) : __high2float(both);
      float mxC = fmaxf(mx, 1e-12f);
      float sc = live ? (mxC * (1.0f / 127.0f)) : 0.0f;
      float inv_s = live ? (127.0f * fast_rcp(mxC)) : 0.0f;
      float2 f0 = __half22float2(hp[ridx][0]), f1 = __half22float2(hp[ridx][1]);
      float2 f2 = __half22float2(hp[ridx][2]), f3 = __half22float2(hp[ridx][3]);
      uint32_t u0 = packNormalizedS8x4(f0.x*inv_s, f0.y*inv_s, f1.x*inv_s, f1.y*inv_s);
      uint32_t u1 = packNormalizedS8x4(f2.x*inv_s, f2.y*inv_s, f3.x*inv_s, f3.y*inv_s);
      const uint2 out8 = make_uint2(u0, u1);
      if (gr_out < Mp_alloc) {
        *reinterpret_cast<uint2*>(P_i8 + (size_t)gr_out * FFN_DIM + nBase + wn*32 + q4*8) = out8;
        if (wn == 0 && q4 == 0) sP_col[(size_t)nTile * Mp_alloc + gr_out] = sc;
      }
    }
  }
}

// The output projection of attention, added to the residual stream in D. The input has one scale per
// token and group of 32 channels.
template<int FixedK, int FixedN, int BN>
__global__ void __launch_bounds__(4 * BN, 2)
attentionOutKernel(
  const int8_t* __restrict__ A,
  const float*  __restrict__ sA_col,
  const int8_t* __restrict__ W,
  const float*  __restrict__ sW,
  half* __restrict__ D,
  int M, int Mp_alloc, int runtimeK
) {
  const int K_DIM = FixedK ? FixedK : runtimeK;
  const int N_DIM = FixedN ? FixedN : int(gridDim.y) * BN;
  constexpr int BM = 128, WM = 32, WN = 32, WM_W = BM / WM, WN_W = BN / WN, MR = WM / 16, NT = WN / 8;
  constexpr int NTH = WM_W * WN_W * 32;
  __shared__ __align__(16) struct { int8_t a[2][BM * 64]; int8_t w[2][BN * 64]; } smem;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gr = lane >> 2, q4 = lane & 3;
  const int wm = (WN_W == 2) ? (warp >> 1) : ((WN_W == 4) ? (warp >> 2) : (warp / WN_W));
  const int wn = (WN_W == 2) ? (warp & 1)  : ((WN_W == 4) ? (warp & 3)  : (warp - wm * WN_W));

  constexpr int GROUP_M = 8;
  const int numM = gridDim.x, numN = N_DIM / BN;
  const int lin = blockIdx.y * numM + blockIdx.x;
  const int grpSz = GROUP_M * numN, grpId = lin / grpSz, firstM = grpId * GROUP_M;
  const int gm = min(GROUP_M, numM - firstM), inGrp = lin - grpId * grpSz;
  const int mBase = (firstM + (inGrp % gm)) * BM, nBase = (inGrp / gm) * BN;

  auto ld = [&](int st, int ks) {
    loadTile64<FixedK == 0 || FixedK % 64 != 0,BM,NTH>(smem.a[st],A + (size_t)mBase*K_DIM,ks*64,K_DIM);
    loadTile64<FixedK == 0 || FixedK % 64 != 0,BN,NTH>(smem.w[st],W + (size_t)nBase*K_DIM,ks*64,K_DIM);
    asm volatile("cp.async.commit_group;\n");
  };

  float accF[MR][NT][4];
  #pragma unroll
  for (int mr = 0; mr < MR; mr++)
    #pragma unroll
    for (int nt = 0; nt < NT; nt++)
      #pragma unroll
      for (int k = 0; k < 4; k++) accF[mr][nt][k] = 0.0f;

  auto comp = [&](int cur, int ks) {
    int r00 = mBase + wm * WM + gr, r01 = r00 + 8, r10 = r00 + 16, r11 = r00 + 24;
    #pragma unroll
    for (int kk = 0; kk < 2; kk++) {
      if constexpr (FixedK == 0 || FixedK % 64 != 0) if (ks * 2 + kk >= K_DIM / 32) continue;
      const float* sCol = sA_col + (size_t)(ks * 2 + kk) * Mp_alloc;
      float sa00 = (r00 < M) ? __ldg(sCol + r00) : 0.0f;
      float sa01 = (r01 < M) ? __ldg(sCol + r01) : 0.0f;
      float sa10 = (r10 < M) ? __ldg(sCol + r10) : 0.0f;
      float sa11 = (r11 < M) ? __ldg(sCol + r11) : 0.0f;
      uint32_t a0[4], a1[4], b[2][4];
      {
        int ar0 = wm * WM + ((lane >> 3) & 1) * 8 + (lane & 7), ac = kk * 2 + (lane >> 4);
        int ar1 = ar0 + 16;
        ldmatrix_x4(a0[0], a0[1], a0[2], a0[3], &smem.a[cur][(ar0 << 6) | ((ac ^ bankXor64(ar0)) << 4)]);
        ldmatrix_x4(a1[0], a1[1], a1[2], a1[3], &smem.a[cur][(ar1 << 6) | ((ac ^ bankXor64(ar1)) << 4)]);
        int br0 = wn * WN + (lane >> 4) * 8 + (lane & 7), bc = kk * 2 + ((lane >> 3) & 1);
        ldmatrix_x4(b[0][0], b[0][1], b[0][2], b[0][3], &smem.w[cur][(br0 << 6) | ((bc ^ bankXor64(br0)) << 4)]);
      }
      #pragma unroll
      for (int ntp = 0; ntp < NT / 2; ntp++) {
        int c = ntp & 1, nxt = c ^ 1;
        if (ntp + 1 < NT / 2) {
          int br = wn * WN + (2 * (ntp + 1) + (lane >> 4)) * 8 + (lane & 7), bc = kk * 2 + ((lane >> 3) & 1);
          ldmatrix_x4(b[nxt][0], b[nxt][1], b[nxt][2], b[nxt][3], &smem.w[cur][(br << 6) | ((bc ^ bankXor64(br)) << 4)]);
        }
        int32_t t00[4]={0,0,0,0}, t01[4]={0,0,0,0}, t10[4]={0,0,0,0}, t11[4]={0,0,0,0};
        mma_s8_16832(t00, a0, &b[c][0]); mma_s8_16832(t01, a0, &b[c][2]);
        mma_s8_16832(t10, a1, &b[c][0]); mma_s8_16832(t11, a1, &b[c][2]);
        accF[0][2*ntp][0]   = fmaf((float)t00[0], sa00, accF[0][2*ntp][0]);
        accF[0][2*ntp][1]   = fmaf((float)t00[1], sa00, accF[0][2*ntp][1]);
        accF[0][2*ntp][2]   = fmaf((float)t00[2], sa01, accF[0][2*ntp][2]);
        accF[0][2*ntp][3]   = fmaf((float)t00[3], sa01, accF[0][2*ntp][3]);
        accF[0][2*ntp+1][0] = fmaf((float)t01[0], sa00, accF[0][2*ntp+1][0]);
        accF[0][2*ntp+1][1] = fmaf((float)t01[1], sa00, accF[0][2*ntp+1][1]);
        accF[0][2*ntp+1][2] = fmaf((float)t01[2], sa01, accF[0][2*ntp+1][2]);
        accF[0][2*ntp+1][3] = fmaf((float)t01[3], sa01, accF[0][2*ntp+1][3]);
        accF[1][2*ntp][0]   = fmaf((float)t10[0], sa10, accF[1][2*ntp][0]);
        accF[1][2*ntp][1]   = fmaf((float)t10[1], sa10, accF[1][2*ntp][1]);
        accF[1][2*ntp][2]   = fmaf((float)t10[2], sa11, accF[1][2*ntp][2]);
        accF[1][2*ntp][3]   = fmaf((float)t10[3], sa11, accF[1][2*ntp][3]);
        accF[1][2*ntp+1][0] = fmaf((float)t11[0], sa10, accF[1][2*ntp+1][0]);
        accF[1][2*ntp+1][1] = fmaf((float)t11[1], sa10, accF[1][2*ntp+1][1]);
        accF[1][2*ntp+1][2] = fmaf((float)t11[2], sa11, accF[1][2*ntp+1][2]);
        accF[1][2*ntp+1][3] = fmaf((float)t11[3], sa11, accF[1][2*ntp+1][3]);
      }
    }
  };

  const int KS = (K_DIM + 63) / 64;
  ld(0, 0);
  #pragma unroll 1
  for (int ks = 0; ks < KS; ks++) {
    int cur = ks & 1;
    // The previous stage is free once every warp reaches this barrier.
    // Prefetch while computing instead of taking two barriers per step.
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();
    if (ks + 1 < KS) ld(cur ^ 1, ks + 1);
    comp(cur, ks);
  }

  #pragma unroll
  for (int mr = 0; mr < MR; mr++) {
    const int r0 = mBase + wm*WM + mr*16 + gr, r1 = r0 + 8;
    #pragma unroll
    for (int g = 0; g < NT / 4; g++) {
      const int colBase = nBase + wn*WN + g*32;
      float2 sw0 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 0  + q4*2));
      float2 sw1 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 8  + q4*2));
      float2 sw2 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 16 + q4*2));
      float2 sw3 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 24 + q4*2));
      if (r0 < M) {
        uint4 cur0 = *reinterpret_cast<const uint4*>(D + (size_t)r0 * N_DIM + colBase + q4*8);
        uint32_t v0 = pack_h2(accF[mr][4*g+0][0]*sw0.x, accF[mr][4*g+0][1]*sw0.y);
        uint32_t v1 = pack_h2(accF[mr][4*g+1][0]*sw1.x, accF[mr][4*g+1][1]*sw1.y);
        uint32_t v2 = pack_h2(accF[mr][4*g+2][0]*sw2.x, accF[mr][4*g+2][1]*sw2.y);
        uint32_t v3 = pack_h2(accF[mr][4*g+3][0]*sw3.x, accF[mr][4*g+3][1]*sw3.y);
        uint4 val = make_uint4(v0, v1, v2, v3);
        half2* vh = reinterpret_cast<half2*>(&val);
        const half2* ch = reinterpret_cast<const half2*>(&cur0);
        #pragma unroll
        for (int k = 0; k < 4; k++) vh[k] = __hadd2(ch[k], vh[k]);
        *reinterpret_cast<uint4*>(D + (size_t)r0 * N_DIM + colBase + q4*8) = val;
      }
      if (r1 < M) {
        uint4 cur1 = *reinterpret_cast<const uint4*>(D + (size_t)r1 * N_DIM + colBase + q4*8);
        uint32_t v0 = pack_h2(accF[mr][4*g+0][2]*sw0.x, accF[mr][4*g+0][3]*sw0.y);
        uint32_t v1 = pack_h2(accF[mr][4*g+1][2]*sw1.x, accF[mr][4*g+1][3]*sw1.y);
        uint32_t v2 = pack_h2(accF[mr][4*g+2][2]*sw2.x, accF[mr][4*g+2][3]*sw2.y);
        uint32_t v3 = pack_h2(accF[mr][4*g+3][2]*sw3.x, accF[mr][4*g+3][3]*sw3.y);
        uint4 val = make_uint4(v0, v1, v2, v3);
        half2* vh = reinterpret_cast<half2*>(&val);
        const half2* ch = reinterpret_cast<const half2*>(&cur1);
        #pragma unroll
        for (int k = 0; k < 4; k++) vh[k] = __hadd2(ch[k], vh[k]);
        *reinterpret_cast<uint4*>(D + (size_t)r1 * N_DIM + colBase + q4*8) = val;
      }
    }
  }
}

// The output projection of the FFN, added to the residual stream in D. The input has one scale per
// token and group of 64 channels.
template<int FixedK, int FixedN, int BN, int WN, int UNROLL>
__global__ void __launch_bounds__(4 * (BN / WN) * 32, 2)
ffnDownKernel(
  const int8_t* __restrict__ A,
  const float*  __restrict__ sA_col,
  const int8_t* __restrict__ W,
  const float*  __restrict__ sW,
  half* __restrict__ D,
  int M, int Mp_alloc, int runtimeK
) {
  const int K_DIM = FixedK ? FixedK : runtimeK;
  const int N_DIM = FixedN ? FixedN : int(gridDim.y) * BN;
  constexpr int BM = 128, WM = 32, WM_W = BM / WM, WN_W = BN / WN, MR = WM / 16, NT = WN / 8;
  constexpr int NTH = WM_W * WN_W * 32;
  __shared__ __align__(16) struct { int8_t a[2][BM * 64]; int8_t w[2][BN * 64]; } smem;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gr = lane >> 2, q4 = lane & 3;
  const int wm = (WN_W == 2) ? (warp >> 1) : ((WN_W == 4) ? (warp >> 2) : (warp / WN_W));
  const int wn = (WN_W == 2) ? (warp & 1)  : ((WN_W == 4) ? (warp & 3)  : (warp - wm * WN_W));

  constexpr int GROUP_M = 8;
  const int numM = gridDim.x, numN = N_DIM / BN;
  const int lin = blockIdx.y * numM + blockIdx.x;
  const int grpSz = GROUP_M * numN, grpId = lin / grpSz, firstM = grpId * GROUP_M;
  const int gm = min(GROUP_M, numM - firstM), inGrp = lin - grpId * grpSz;
  const int mBase = (firstM + (inGrp % gm)) * BM, nBase = (inGrp / gm) * BN;

  auto ld = [&](int st, int ks) {
    loadTile64<false,BM,NTH>(smem.a[st],A + (size_t)mBase*K_DIM,ks*64,K_DIM);
    loadTile64<false,BN,NTH>(smem.w[st],W + (size_t)nBase*K_DIM,ks*64,K_DIM);
    asm volatile("cp.async.commit_group;\n");
  };

  float accF[MR][NT][4];
  #pragma unroll
  for (int mr = 0; mr < MR; mr++)
    #pragma unroll
    for (int nt = 0; nt < NT; nt++)
      #pragma unroll
      for (int k = 0; k < 4; k++) accF[mr][nt][k] = 0.0f;

  auto comp = [&](int cur, int ks) {
    const float* sCol = sA_col + (size_t)ks * Mp_alloc;
    if constexpr (WN == 32) {
      int r00 = mBase + wm * WM + gr, r01 = r00 + 8, r10 = r00 + 16, r11 = r00 + 24;
      float sa00 = (r00 < M) ? __ldg(sCol + r00) : 0.0f;
      float sa01 = (r01 < M) ? __ldg(sCol + r01) : 0.0f;
      float sa10 = (r10 < M) ? __ldg(sCol + r10) : 0.0f;
      float sa11 = (r11 < M) ? __ldg(sCol + r11) : 0.0f;
      int ar0 = wm * WM + ((lane >> 3) & 1) * 8 + (lane & 7), ar1 = ar0 + 16, ac_hi = (lane >> 4);
      int bc_lo = ((lane >> 3) & 1);
      #pragma unroll
      for (int ntp = 0; ntp < NT / 2; ntp++) {
        int br = wn * WN + (2 * ntp + (lane >> 4)) * 8 + (lane & 7);
        int32_t t00[4]={0,0,0,0}, t01[4]={0,0,0,0}, t10[4]={0,0,0,0}, t11[4]={0,0,0,0};
        uint32_t a0[4], a1[4], b[2][4];
        ldmatrix_x4(b[0][0], b[0][1], b[0][2], b[0][3], &smem.w[cur][(br << 6) | ((bc_lo ^ bankXor64(br)) << 4)]);
        #pragma unroll
        for (int kk = 0; kk < 2; kk++) {
          ldmatrix_x4(a0[0], a0[1], a0[2], a0[3], &smem.a[cur][(ar0 << 6) | (((kk * 2 + ac_hi) ^ bankXor64(ar0)) << 4)]);
          ldmatrix_x4(a1[0], a1[1], a1[2], a1[3], &smem.a[cur][(ar1 << 6) | (((kk * 2 + ac_hi) ^ bankXor64(ar1)) << 4)]);
          if (kk == 0) {
            ldmatrix_x4(b[1][0], b[1][1], b[1][2], b[1][3], &smem.w[cur][(br << 6) | (((2 + bc_lo) ^ bankXor64(br)) << 4)]);
          }
          mma_s8_16832(t00, a0, &b[kk][0]); mma_s8_16832(t01, a0, &b[kk][2]);
          mma_s8_16832(t10, a1, &b[kk][0]); mma_s8_16832(t11, a1, &b[kk][2]);
        }
        accF[0][2*ntp][0]   = fmaf((float)t00[0], sa00, accF[0][2*ntp][0]);
        accF[0][2*ntp][1]   = fmaf((float)t00[1], sa00, accF[0][2*ntp][1]);
        accF[0][2*ntp][2]   = fmaf((float)t00[2], sa01, accF[0][2*ntp][2]);
        accF[0][2*ntp][3]   = fmaf((float)t00[3], sa01, accF[0][2*ntp][3]);
        accF[0][2*ntp+1][0] = fmaf((float)t01[0], sa00, accF[0][2*ntp+1][0]);
        accF[0][2*ntp+1][1] = fmaf((float)t01[1], sa00, accF[0][2*ntp+1][1]);
        accF[0][2*ntp+1][2] = fmaf((float)t01[2], sa01, accF[0][2*ntp+1][2]);
        accF[0][2*ntp+1][3] = fmaf((float)t01[3], sa01, accF[0][2*ntp+1][3]);
        accF[1][2*ntp][0]   = fmaf((float)t10[0], sa10, accF[1][2*ntp][0]);
        accF[1][2*ntp][1]   = fmaf((float)t10[1], sa10, accF[1][2*ntp][1]);
        accF[1][2*ntp][2]   = fmaf((float)t10[2], sa11, accF[1][2*ntp][2]);
        accF[1][2*ntp][3]   = fmaf((float)t10[3], sa11, accF[1][2*ntp][3]);
        accF[1][2*ntp+1][0] = fmaf((float)t11[0], sa10, accF[1][2*ntp+1][0]);
        accF[1][2*ntp+1][1] = fmaf((float)t11[1], sa10, accF[1][2*ntp+1][1]);
        accF[1][2*ntp+1][2] = fmaf((float)t11[2], sa11, accF[1][2*ntp+1][2]);
        accF[1][2*ntp+1][3] = fmaf((float)t11[3], sa11, accF[1][2*ntp+1][3]);
      }
    } else {
      #pragma unroll
      for (int mr = 0; mr < MR; mr++) {
        uint32_t aF[2][4];
        #pragma unroll
        for (int kk = 0; kk < 2; kk++) {
          int ar = wm*WM + mr*16 + ((lane>>3)&1)*8 + (lane&7), ac = kk*2 + (lane>>4);
          ldmatrix_x4(aF[kk][0], aF[kk][1], aF[kk][2], aF[kk][3], &smem.a[cur][(ar<<6)|((ac^ bankXor64(ar))<<4)]);
        }
        int gr0 = mBase + wm*WM + mr*16 + gr;
        float sa0 = (gr0 < M) ? __ldg(sCol + gr0) : 0.0f;
        float sa1 = (gr0 + 8 < M) ? __ldg(sCol + gr0 + 8) : 0.0f;
        #pragma unroll
        for (int ntp = 0; ntp < NT / 2; ntp++) {
          int32_t t0[4] = {0,0,0,0}, t1[4] = {0,0,0,0};
          #pragma unroll
          for (int kk = 0; kk < 2; kk++) {
            int br = wn*WN + (2*ntp + (lane>>4))*8 + (lane&7), bc = kk*2 + ((lane>>3)&1);
            uint32_t b0[2], b1[2];
            ldmatrix_x4(b0[0], b0[1], b1[0], b1[1], &smem.w[cur][(br<<6)|((bc^ bankXor64(br))<<4)]);
            mma_s8_16832(t0, aF[kk], b0);
            mma_s8_16832(t1, aF[kk], b1);
          }
          accF[mr][2*ntp][0]   = fmaf((float)t0[0], sa0, accF[mr][2*ntp][0]);
          accF[mr][2*ntp][1]   = fmaf((float)t0[1], sa0, accF[mr][2*ntp][1]);
          accF[mr][2*ntp][2]   = fmaf((float)t0[2], sa1, accF[mr][2*ntp][2]);
          accF[mr][2*ntp][3]   = fmaf((float)t0[3], sa1, accF[mr][2*ntp][3]);
          accF[mr][2*ntp+1][0] = fmaf((float)t1[0], sa0, accF[mr][2*ntp+1][0]);
          accF[mr][2*ntp+1][1] = fmaf((float)t1[1], sa0, accF[mr][2*ntp+1][1]);
          accF[mr][2*ntp+1][2] = fmaf((float)t1[2], sa1, accF[mr][2*ntp+1][2]);
          accF[mr][2*ntp+1][3] = fmaf((float)t1[3], sa1, accF[mr][2*ntp+1][3]);
        }
      }
    }
  };

  const int KS = K_DIM / 64;
  ld(0, 0);
  #pragma unroll UNROLL
  for (int ks = 0; ks < KS; ks++) {
    int cur = ks & 1;
    // The previous stage is free once every warp reaches this barrier.
    // Prefetch while computing instead of taking two barriers per step.
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();
    if (ks + 1 < KS) ld(cur ^ 1, ks + 1);
    comp(cur, ks);
  }

  #pragma unroll
  for (int mr = 0; mr < MR; mr++) {
    const int r0 = mBase + wm*WM + mr*16 + gr, r1 = r0 + 8;
    if (r0 < M) {
      #pragma unroll
      for (int g = 0; g < NT / 4; g++) {
        const int colBase = nBase + wn*WN + g*32;
        uint4 cur = *reinterpret_cast<const uint4*>(D + (size_t)r0 * N_DIM + colBase + q4*8);
        float2 w0 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 0  + q4*2));
        float2 w1 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 8  + q4*2));
        float2 w2 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 16 + q4*2));
        float2 w3 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 24 + q4*2));
        uint32_t v0 = pack_h2(accF[mr][4*g+0][0]*w0.x, accF[mr][4*g+0][1]*w0.y);
        uint32_t v1 = pack_h2(accF[mr][4*g+1][0]*w1.x, accF[mr][4*g+1][1]*w1.y);
        uint32_t v2 = pack_h2(accF[mr][4*g+2][0]*w2.x, accF[mr][4*g+2][1]*w2.y);
        uint32_t v3 = pack_h2(accF[mr][4*g+3][0]*w3.x, accF[mr][4*g+3][1]*w3.y);
        uint4 val = make_uint4(v0, v1, v2, v3);
        half2* vh = reinterpret_cast<half2*>(&val);
        const half2* ch = reinterpret_cast<const half2*>(&cur);
        #pragma unroll
        for (int k = 0; k < 4; k++) vh[k] = __hadd2(ch[k], vh[k]);
        *reinterpret_cast<uint4*>(D + (size_t)r0 * N_DIM + colBase + q4*8) = val;
      }
    }
    if (r1 < M) {
      #pragma unroll
      for (int g = 0; g < NT / 4; g++) {
        const int colBase = nBase + wn*WN + g*32;
        uint4 cur = *reinterpret_cast<const uint4*>(D + (size_t)r1 * N_DIM + colBase + q4*8);
        float2 w0 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 0  + q4*2));
        float2 w1 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 8  + q4*2));
        float2 w2 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 16 + q4*2));
        float2 w3 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 24 + q4*2));
        uint32_t v0 = pack_h2(accF[mr][4*g+0][2]*w0.x, accF[mr][4*g+0][3]*w0.y);
        uint32_t v1 = pack_h2(accF[mr][4*g+1][2]*w1.x, accF[mr][4*g+1][3]*w1.y);
        uint32_t v2 = pack_h2(accF[mr][4*g+2][2]*w2.x, accF[mr][4*g+2][3]*w2.y);
        uint32_t v3 = pack_h2(accF[mr][4*g+3][2]*w3.x, accF[mr][4*g+3][3]*w3.y);
        uint4 val = make_uint4(v0, v1, v2, v3);
        half2* vh = reinterpret_cast<half2*>(&val);
        const half2* ch = reinterpret_cast<const half2*>(&cur);
        #pragma unroll
        for (int k = 0; k < 4; k++) vh[k] = __hadd2(ch[k], vh[k]);
        *reinterpret_cast<uint4*>(D + (size_t)r1 * N_DIM + colBase + q4*8) = val;
      }
    }
  }
}

//--------------------------------------------------------------------------------------------------
// Weights on the device
//--------------------------------------------------------------------------------------------------

struct DeviceBuffers {
  std::vector<void*> owned;
  int gpuIdx = 0;

  DeviceBuffers() = default;
  DeviceBuffers(const DeviceBuffers&) = delete;
  DeviceBuffers& operator=(const DeviceBuffers&) = delete;
  ~DeviceBuffers() {
    int current = 0;
    const bool restore = cudaGetDevice(&current) == cudaSuccess && current != gpuIdx;
    (void)cudaSetDevice(gpuIdx);
    for (void* p : owned)
      (void)cudaFree(p);
    if (restore)
      (void)cudaSetDevice(current);
  }

  template<typename T>
  T* allocate(size_t count) {
    T* ptr = nullptr;
    FC_CHECK_CUDA(cudaMalloc(&ptr, count * sizeof(T)));
    owned.push_back(ptr);
    return ptr;
  }
};

half* uploadHalf(const std::vector<float>& vec, DeviceBuffers& buffers) {
  std::vector<half> h(vec.size());
  for (size_t i = 0; i < vec.size(); i++) h[i] = __float2half_rn(vec[i]);
  half* ptr = buffers.allocate<half>(h.size());
  FC_CHECK_CUDA(cudaMemcpy(ptr, h.data(), h.size() * sizeof(half), cudaMemcpyHostToDevice));
  return ptr;
}

struct DeviceMatrix {
  int8_t* w = nullptr;
  float* scale = nullptr;
};

DeviceMatrix uploadWeights(
  const std::vector<float>& wHost, int N, int K, WeightLayout layout, DeviceBuffers& buffers, cudaStream_t stream
) {
  DeviceMatrix m;
  m.w = buffers.allocate<int8_t>((size_t)N * K);
  m.scale = buffers.allocate<float>(N);
  DeviceBuffers scratch;
  scratch.gpuIdx = buffers.gpuIdx;
  float* tmp = scratch.allocate<float>((size_t)N * K);
  FC_CHECK_CUDA(cudaMemcpyAsync(tmp, wHost.data(), (size_t)N * K * sizeof(float), cudaMemcpyHostToDevice, stream));
  packWeightsKernel<<<N, 256, 0, stream>>>(tmp, m.w, m.scale, N, K, layout);
  FC_CHECK_CUDA(cudaPeekAtLastError());
  FC_CHECK_CUDA(cudaStreamSynchronize(stream));
  return m;
}

struct DevicePair {
  half* norm1Gamma;
  float norm1Eps;
  half2* rope;
  DeviceMatrix qkv;
  DeviceMatrix out;
  half* norm2Gamma;
  float norm2Eps;
  DeviceMatrix upGate;
  DeviceMatrix down;
};

DevicePair uploadPair(const HostPair& src, int C, int F, DeviceBuffers& buffers, cudaStream_t stream) {
  DevicePair dst;
  dst.norm1Gamma = uploadHalf(src.norm1.gamma, buffers);
  dst.norm1Eps = src.norm1.epsilon;
  dst.norm2Gamma = uploadHalf(src.norm2.gamma, buffers);
  dst.norm2Eps = src.norm2.epsilon;
  // K is read with contiguous channels and Q in lane order, so store the table in both orders.
  const size_t ropeSize = src.ropeCosSin.size();
  std::vector<float> rope = src.ropeCosSin;
  rope.resize(2 * ropeSize);
  for (size_t j = 0; j < ropeSize; j++)
    rope[ropeSize + j] = src.ropeCosSin[laneOrder32(static_cast<int>(j))];
  dst.rope = reinterpret_cast<half2*>(uploadHalf(rope, buffers));

  dst.qkv = uploadWeights(src.wQkv, 3 * C, C, WeightLayout::Qkv, buffers, stream);
  dst.out = uploadWeights(src.wOut, C, C, WeightLayout::Projection, buffers, stream);
  dst.upGate = uploadWeights(src.wUg, 2 * F, C, WeightLayout::DualFfn, buffers, stream);
  dst.down = uploadWeights(src.wDown, C, F, WeightLayout::Projection, buffers, stream);
  return dst;
}

struct StackScratch;
using RunStack = void (*)(const Stack&, int, half*, bool, StackScratch&, cudaStream_t);
} // namespace

struct Stack {
  RunStack run;
  int channels;
  int ffn;
  int area;
  int sm;
  DeviceBuffers buffers;
  std::vector<DevicePair> pairs;
};

namespace {

//--------------------------------------------------------------------------------------------------
// Launching
//--------------------------------------------------------------------------------------------------

// The dynamic shared memory of attentionKernel with a mask, for K, V and the mask bits.
constexpr size_t maskedBytes(int paddedArea) {
  return 2 * paddedArea * 32 * sizeof(half) + paddedArea / 32 * sizeof(uint32_t);
}

// Each tile loader may read the padding on its last block. Reserve whole
// tiles, including for non-power-of-two batches. QKV is dead by the time
// the FFN intermediate is produced, so both use the same scratch region.
struct StackScratch {
  const int rows;
  const int padded;
  int8_t* quant;
  half* qkv;
  float* rowScale;
  float* groupScale;
  uint32_t* maskBits;
  size_t bytes = 0;

  StackScratch(const Stack& stack, int batch, void* workspace) :
    rows(batch * stack.area), padded(((rows + 127) / 128 + 1) * 128) {
    auto take = [&](size_t len) {
      auto ptr = workspace ? static_cast<uint8_t*>(workspace) + bytes : nullptr;
      bytes += (len + 255) & ~size_t(255);
      return ptr;
    };
    const size_t elements = size_t(padded) * stack.channels;
    quant = reinterpret_cast<int8_t*>(take(elements));
    qkv = reinterpret_cast<half*>(take(std::max(6 * elements, size_t(padded) * stack.ffn)));
    rowScale = reinterpret_cast<float*>(take(sizeof(float) * padded));
    groupScale = reinterpret_cast<float*>(take(sizeof(float) * padded * std::max(stack.channels / 32, stack.ffn / 64)));
    maskBits = reinterpret_cast<uint32_t*>(take(sizeof(uint32_t) * batch * MASK_WORDS));
  }
};

// If pair is null, only sets the shared memory limit of the kernel, which is not allowed during graph capture.
template<bool Masked>
void attention(const Stack& stack, int batch, const DevicePair* pair, StackScratch* buf, cudaStream_t stream) {
  auto run = [&](auto kernel, int splits, int paddedArea) {
    const size_t sharedBytes = Masked ? maskedBytes(paddedArea) : 0;
    if(!pair) {
      if constexpr (Masked)
        FC_CHECK_CUDA(cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,int(sharedBytes)));
      return;
    }
    kernel<<<dim3(splits,stack.channels/32,batch),attentionWarps(paddedArea) * 32,sharedBytes,stream>>>(
      buf->qkv,pair->rope,buf->maskBits,buf->quant,buf->groupScale,buf->padded,stack.area);
  };
  // For widths that are not a multiple of 128, qkvKernel has already applied RoPE.
  const bool rotated = stack.channels % 128 != 0;
  const bool oneSplit = !rotated && stack.sm >= 90;
  if(stack.area == 361) {
    if(rotated) run(attentionKernel<Masked,2,true>,2,384);
    else if(oneSplit) run(attentionKernel<Masked,1,false>,1,384);
    else run(attentionKernel<Masked,2,false>,2,384);
  }
  else if(stack.area <= 96) {
    if(rotated) run(attentionKernel<Masked,1,true,false,0,96>,1,96);
    else run(attentionKernel<Masked,1,false,false,0,96>,1,96);
  }
  else if(stack.area <= 192) {
    if(rotated) run(attentionKernel<Masked,1,true,false,0,192>,1,192);
    else run(attentionKernel<Masked,1,false,false,0,192>,1,192);
  }
  else if(stack.area <= 288) {
    if(rotated) run(attentionKernel<Masked,2,true,false,0,288>,2,288);
    else if(oneSplit) run(attentionKernel<Masked,1,false,false,0,288>,1,288);
    else run(attentionKernel<Masked,2,false,false,0,288>,2,288);
  }
  else {
    if(rotated) run(attentionKernel<Masked,2,true,false,0,384>,2,384);
    else if(oneSplit) run(attentionKernel<Masked,1,false,false,0,384>,1,384);
    else run(attentionKernel<Masked,2,false,false,0,384>,2,384);
  }
}

void attention(const Stack& stack, bool masked, int batch, const DevicePair& pair, StackScratch& b, cudaStream_t s) {
  if(masked) attention<true>(stack,batch,&pair,&b,s);
  else attention<false>(stack,batch,&pair,&b,s);
}

// The launch functions below take the channels C and the padded FFN width F as template arguments, or zeros to
// use the widths of the stack.

dim3 tileGrid(int rows, int tileRows, int columns, int tileColumns) {
  return dim3((rows + tileRows - 1) / tileRows,columns / tileColumns);
}

template<int C>
void qkv(const Stack& stack, const DevicePair& l, StackScratch& b, cudaStream_t s) {
  const int columns = 3 * stack.channels;
  auto run = [&](auto kernel, int tileRows, int tileColumns, int threads) {
    kernel<<<tileGrid(b.rows,tileRows,columns,tileColumns),threads,0,s>>>(
      b.quant,b.rowScale,l.qkv.w,l.qkv.scale,b.qkv,b.rows,l.rope,stack.area,stack.channels);
  };
  if constexpr (C == 0) {
    if(stack.channels % 128 != 0)
      run(qkvKernel<0,128,96,4,3,2,3,false,true>,128,96,384);
    else
      run(qkvKernel<0,128,96,4,3,2,3,false,false>,128,96,384);
  }
  else if constexpr (C % 128 != 0) {
    if(stack.sm < 89)
      run(qkvKernel<C,96,96,3,3,3,2,false,true>,96,96,288);
    else
      run(qkvKernel<C,128,96,4,3,2,3,false,true>,128,96,384);
  }
  else if(stack.sm == 89)
    run(qkvKernel<C,128,128,4,2,2,3,true,false>,128,128,256);
  else
    run(qkvKernel<C,128,128,4,2,2,2,true,false>,128,128,256);
}

template<int C>
void attentionOut(const Stack& stack, const DevicePair& l, half* x, StackScratch& b, cudaStream_t s) {
  auto run = [&](auto kernel, int tileColumns) {
    kernel<<<tileGrid(b.rows,128,stack.channels,tileColumns),4 * tileColumns,0,s>>>(
      b.quant,b.groupScale,l.out.w,l.out.scale,x,b.rows,b.padded,stack.channels);
  };
  if constexpr (C == 0) {
    if(stack.channels % 64 != 0)
      run(attentionOutKernel<0,0,32>,32);
    else
      run(attentionOutKernel<0,0,64>,64);
  }
  else {
    constexpr int columns = C == 96 ? 96 : C % 64 == 0 ? 64 : 32;
    run(attentionOutKernel<C,C,columns>,columns);
  }
}

template<int C, int F>
void ffnUp(const Stack& stack, const DevicePair& l, StackScratch& b, cudaStream_t s) {
  auto run = [&](auto kernel) {
    kernel<<<tileGrid(b.rows,128,stack.ffn,64),FFN_UP_WARPS * 32,0,s>>>(
      b.quant,b.rowScale,l.upGate.w,l.upGate.scale,reinterpret_cast<int8_t*>(b.qkv),b.groupScale,b.rows,b.padded,
      stack.channels);
  };
  if constexpr (C == 0) {
    if(usesHadamard(stack.channels))
      run(ffnUpKernel<0,0,2,true>);
    else
      run(ffnUpKernel<0,0,2,false>);
  }
  else if((stack.sm == 89 && C != 192) || (stack.sm >= 90 && C >= 256))
    run(ffnUpKernel<C,F,3,usesHadamard(C)>);
  else
    run(ffnUpKernel<C,F,2,usesHadamard(C)>);
}

template<int C, int F>
void ffnDown(const Stack& stack, const DevicePair& l, half* x, StackScratch& b, cudaStream_t s) {
  auto run = [&](auto kernel, int tileColumns, int warpColumns) {
    kernel<<<tileGrid(b.rows,128,stack.channels,tileColumns),4 * 32 * (tileColumns / warpColumns),0,s>>>(
      reinterpret_cast<int8_t*>(b.qkv),b.groupScale,l.down.w,l.down.scale,x,b.rows,b.padded,stack.ffn);
  };
  if constexpr (C == 0) {
    if(stack.channels % 64 != 0)
      run(ffnDownKernel<0,0,32,32,1>,32,32);
    else
      run(ffnDownKernel<0,0,64,32,1>,64,32);
  }
  else if constexpr (C == 96)
    run(ffnDownKernel<F,C,96,32,1>,96,32);
  else if constexpr (C % 64 != 0)
    run(ffnDownKernel<F,C,32,32,1>,32,32);
  else if constexpr (C == 192) {
    if(stack.sm == 89)
      run(ffnDownKernel<F,C,96,32,1>,96,32);
    else
      run(ffnDownKernel<F,C,64,32,1>,64,32);
  }
  else if constexpr (C % 128 != 0)
    run(ffnDownKernel<F,C,64,32,1>,64,32);
  else {
    if(stack.sm >= 90 || (C == 128 && stack.sm < 89))
      run(ffnDownKernel<F,C,64,32,1>,64,32);
    else
      run(ffnDownKernel<F,C,128,64,(C == 256 || C == 512) ? 4 : 1>,128,64);
  }
}

template<int C>
void rmsNorm(const Stack& stack, const half* x, const half* gamma, float eps, StackScratch& b, cudaStream_t s) {
  const int c = stack.channels;
  auto run = [&](auto kernel, int lanes) {
    kernel<<<b.padded / 8,8 * lanes,0,s>>>(x,gamma,b.quant,b.rowScale,b.rows,b.padded,eps,c);
  };
  if constexpr (C == 0) {
    if(!usesHadamard(c)) run(rmsNormKernel<256,32,false,true>,32);
    else if(c <= 256) run(rmsNormKernel<256,32,true,true>,32);
    else if(c <= 384) run(rmsNormKernel<384,32,true,true>,32);
    else if(c <= 512) run(rmsNormKernel<512,32,true,true>,32);
    else if(c <= 768) run(rmsNormKernel<768,32,true,true>,32);
    else run(rmsNormKernel<1024,32,true,true>,32);
  }
  else {
    constexpr int lanes = C % 64 != 0 ? 8 : C % 128 != 0 ? 16 : 32;
    run(rmsNormKernel<C,lanes,usesHadamard(C),false>,lanes);
  }
}

template<int C, int F>
void runStack(const Stack& stack, int batch, half* x, bool masked, StackScratch& b, cudaStream_t s) {
  static_assert(C == 0 || (C >= 96 && C % 32 == 0 && F % 64 == 0));
  for(const DevicePair& l : stack.pairs) {
    rmsNorm<C>(stack,x,l.norm1Gamma,l.norm1Eps,b,s);
    qkv<C>(stack,l,b,s);
    attention(stack,masked,batch,l,b,s);
    attentionOut<C>(stack,l,x,b,s);
    rmsNorm<C>(stack,x,l.norm2Gamma,l.norm2Eps,b,s);
    ffnUp<C,F>(stack,l,b,s);
    ffnDown<C,F>(stack,l,x,b,s);
  }
}

struct StackKernel {
  int channels;
  int ffn;
  RunStack run;
};

template<int C, int F>
constexpr StackKernel entry() { return {C,F,runStack<C,F>}; }

// Finds kernels compiled for these channels and for an FFN width that is not much larger than ffn.
// List smaller FFNs first, so that nets use the closest one.
const StackKernel* findStack(int channels, int ffn) {
  static const StackKernel kernels[] = {
    entry<96,256>(), entry<96,320>(), entry<128,384>(), entry<160,448>(),
    entry<192,512>(), entry<192,576>(), entry<224,640>(), entry<256,768>(),
    entry<320,896>(), entry<320,960>(), entry<384,1024>(), entry<384,1152>(),
    entry<448,1280>(), entry<512,1536>(), entry<640,1920>(), entry<768,2304>(),
  };
  for(const auto& k : kernels)
    if(k.channels == channels && ffn <= k.ffn && 8LL * ffn >= 5 * k.ffn)
      return &k;
  return nullptr;
}

// For widths without their own kernels, round up only the FFN width.
int variableFfnWidth(int channels, int ffn) {
  if(channels < 96 || channels > 1024 || channels % 32 != 0 || ffn < 128 || ffn > 8192)
    return 0;
  return ((ffn + 63) / 64) * 64;
}
} // namespace

void evaluateV16(
  const void* q, const void* k, const void* v, const void* mask, void* out,
  int batch, int qHeads, int kvHeads, int qStride, int kStride, int vStride, cudaStream_t stream
) {
  const NativeQkv input{
    static_cast<const half*>(q), static_cast<const half*>(k), static_cast<const half*>(v),
    static_cast<const half*>(mask), qHeads / kvHeads, qStride, kStride, vStride};
  const dim3 grid(1,qHeads,batch);
  if(mask)
    attentionKernel<true,1,true,true><<<grid,ATTENTION_WARPS * 32,0,stream>>>(input,nullptr,nullptr,out,nullptr,0,0);
  else
    attentionKernel<false,1,true,true><<<grid,ATTENTION_WARPS * 32,0,stream>>>(input,nullptr,nullptr,out,nullptr,0,0);
}

int stackFfnWidth(int channels, int ffn) {
  const auto* k = findStack(channels,ffn);
  return k ? k->ffn : variableFfnWidth(channels,ffn);
}

std::shared_ptr<Stack> uploadStack(
  int sm, int channels, int ffn, int area, const std::vector<HostPair>& pairs, cudaStream_t stream
) {
  if(area <= 0 || area > 361)
    throw std::logic_error("Unexpected FastCUDA input size");
  auto stack = std::make_shared<Stack>();
  stack->channels = channels;
  stack->ffn = ffn;
  stack->area = area;
  stack->sm = sm;
  const auto* k = findStack(channels,ffn);
  if(k && k->ffn == ffn)
    stack->run = k->run;
  else if(ffn > 0 && ffn == variableFfnWidth(channels,ffn))
    stack->run = runStack<0,0>;
  else
    throw std::logic_error("Unexpected FastCUDA stack width");
  FC_CHECK_CUDA(cudaGetDevice(&stack->buffers.gpuIdx));
  for(const HostPair& pair : pairs)
    stack->pairs.push_back(uploadPair(pair,channels,ffn,stack->buffers,stream));
  attention<true>(*stack,0,nullptr,nullptr,stream);
  return stack;
}

bool currentDeviceHasKernels() {
  cudaFuncAttributes attributes;
  const bool found = cudaFuncGetAttributes(&attributes,compactMask) == cudaSuccess;
  // Clear the error, so that later checks do not report it.
  (void)cudaGetLastError();
  return found;
}

size_t workspaceBytes(const Stack& stack, int batch) {
  return StackScratch(stack,batch,nullptr).bytes;
}

void evaluateStack(
  const Stack& stack, cudaStream_t stream, int batch, void* trunk, const void* mask, void* workspace
) {
  StackScratch buf(stack,batch,workspace);
  if(mask)
    compactMask<<<batch,MASK_WORDS * 32,0,stream>>>(static_cast<const half*>(mask),buf.maskBits,stack.area);
  stack.run(stack,batch,static_cast<half*>(trunk),mask != nullptr,buf,stream);
}

} // namespace fc
