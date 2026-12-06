// Device code of the fused FP16 token GEMM epilogues (see RocmGemmOp in rocmgemmepilogue.h), shared
// by the CK DPP kernels (rocmckgemm.hip) and the matrix core kernels (rocmmmagemm.hip). Only for
// .hip files.
//
// Each GEMM kernel leaves every thread the FP32 products of G consecutive, G-aligned output channels
// m..m+G-1 of one token n (G = 8 for the DPP and RDNA WMMA kernels, 4 for the CDNA MFMA kernels),
// which go to an epilogue's apply. apply returns the sum of squares of what it wrote where the
// epilogue's ROW_SUM_SQ is set (0 otherwise), for the kernel to reduce per 32 channels.

#ifndef NEURALNET_ROCMGEMMEPILOGUE_DEVICE_H_
#define NEURALNET_ROCMGEMMEPILOGUE_DEVICE_H_

#include "../neuralnet/rocmgemmepilogue.h"
#include "../neuralnet/rocmfastactivation.h"

#include <cstdint>

// What every epilogue gets besides the products. See RocmGemmEpilogueParams for the fields copied
// from there.
struct RocmGemmEpilogueArgs {
  _Float16* out;
  int outStride;
  int outChannels;
  int tokens;
  int inChannels;
  const float* rmsRowSumSq;
  float rmsEpsilon;
  float* rowSumSqOut;
  RocmGemmAttnQKVOut attn;
  RocmGemmNormActOut normAct;
};

// Single loads and stores of N elements, which must be aligned to their total size in memory (the
// local arrays are copied with memcpy, so they need no alignment).
template<int BYTES> struct RocmGemmAccess;
template<> struct RocmGemmAccess<4> { using T = uint32_t; };
template<> struct RocmGemmAccess<8> { using T = uint2; };
template<> struct RocmGemmAccess<16> { using T = uint4; };

template<int N, typename E>
__device__ __forceinline__ void rocmGemmLoad(const E* p, E (&x)[N]) {
  using T = typename RocmGemmAccess<N * (int)sizeof(E)>::T;
  const T t = *reinterpret_cast<const T*>(p);
  __builtin_memcpy(x, &t, sizeof(T));
}
template<int N, typename E>
__device__ __forceinline__ void rocmGemmStore(E* p, const E (&x)[N]) {
  using T = typename RocmGemmAccess<N * (int)sizeof(E)>::T;
  T t;
  __builtin_memcpy(&t, x, sizeof(T));
  *reinterpret_cast<T*>(p) = t;
}

// RocmGemmOp::SET.
template<int G>
struct RocmGemmSetEpilogue {
  static constexpr bool ROW_SUM_SQ = false;
  __device__ static float apply(const RocmGemmEpilogueArgs& args, const float (&v)[G], int m, int n) {
    _Float16 h[G];
    #pragma unroll
    for(int i = 0; i < G; i++)
      h[i] = (_Float16)v[i];
    rocmGemmStore(args.out + (size_t)n * args.outStride + m, h);
    return 0.0f;
  }
};

// RocmGemmOp::ADD (and the add of ADD_ROWSS): the product rounded to FP16, then added in FP16, as
// CK's Add does.
template<int G>
struct RocmGemmAddEpilogue {
  static constexpr bool ROW_SUM_SQ = false;
  __device__ static void add(const RocmGemmEpilogueArgs& args, const float (&v)[G], int m, int n, _Float16 (&h)[G]) {
    _Float16* p = args.out + (size_t)n * args.outStride + m;
    rocmGemmLoad(p, h);
    #pragma unroll
    for(int i = 0; i < G; i++)
      h[i] = h[i] + (_Float16)v[i];
    rocmGemmStore(p, h);
  }
  __device__ static float apply(const RocmGemmEpilogueArgs& args, const float (&v)[G], int m, int n) {
    _Float16 h[G];
    add(args, v, m, n, h);
    return 0.0f;
  }
};

// RocmGemmOp::ADD_ROWSS.
template<int G>
struct RocmGemmAddRowSumSqEpilogue {
  static constexpr bool ROW_SUM_SQ = true;
  __device__ static float apply(const RocmGemmEpilogueArgs& args, const float (&v)[G], int m, int n) {
    _Float16 h[G];
    RocmGemmAddEpilogue<G>::add(args, v, m, n, h);
    float ss = 0.0f;
    #pragma unroll
    for(int i = 0; i < G; i++)
      ss += (float)h[i] * (float)h[i];
    return ss;
  }
};

// RocmGemmOp::ADD_NORMACT: ADD's add, then the batch norm and activation of the updated values
// into normAct.out. The activation is a runtime switch: uniform, and one kernel per tile instead of
// one per activation.
template<int G>
struct RocmGemmAddNormActEpilogue {
  static constexpr bool ROW_SUM_SQ = false;
  template<int ACTIVATION>
  __device__ static void normAct(const RocmGemmNormActOut& o, half (&h)[G], int m, int n) {
    half s[G];
    half b[G];
    rocmGemmLoad(o.scale + m, s);
    rocmGemmLoad(o.bias + m, b);
    const half mk = o.mask != nullptr ? o.mask[n] : __float2half(1.0f);
    #pragma unroll
    for(int i = 0; i < G; i++) {
      half a = __hfma(h[i], s[i], b[i]);
      if(o.mask != nullptr)
        a = __hmul(a, mk);
      h[i] = rocmFastActivation<ACTIVATION>(a);
    }
  }
  __device__ static float apply(const RocmGemmEpilogueArgs& args, const float (&v)[G], int m, int n) {
    _Float16 sum[G];
    RocmGemmAddEpilogue<G>::add(args, v, m, n, sum);
    half h[G];
    #pragma unroll
    for(int i = 0; i < G; i++)
      h[i] = __builtin_bit_cast(half, sum[i]);
    const RocmGemmNormActOut& o = args.normAct;
    switch(o.activation) {
      case ACTIVATION_RELU: normAct<ACTIVATION_RELU>(o, h, m, n); break;
      case ACTIVATION_MISH: normAct<ACTIVATION_MISH>(o, h, m, n); break;
      case ACTIVATION_MISH_SCALE8: normAct<ACTIVATION_MISH_SCALE8>(o, h, m, n); break;
      case ACTIVATION_SILU: normAct<ACTIVATION_SILU>(o, h, m, n); break;
      default: normAct<ACTIVATION_IDENTITY>(o, h, m, n); break;
    }
    rocmGemmStore(o.out + (size_t)n * o.outStride + m, h);
    return 0.0f;
  }
};

// RocmGemmOp::SWIGLU: with the weight rows interleaved in (linear1, gate) pairs, the G product
// channels of a thread are both operands of G / 2 consecutive FFN channels, written as one store.
// This saves the separate SwiGLU kernel and half of the GEMM's output traffic, and rounds once
// instead of three times.
template<int G>
struct RocmGemmSwiGLUEpilogue {
  static constexpr bool ROW_SUM_SQ = false;
  __device__ static float apply(const RocmGemmEpilogueArgs& args, const float (&v)[G], int m, int n) {
    _Float16 r[G / 2];
    #pragma unroll
    for(int j = 0; j < G / 2; j++) {
      const float a = v[2 * j];
      r[j] = (_Float16)(a / (1.0f + __expf(-a)) * v[2 * j + 1]);
    }
    rocmGemmStore(args.out + (size_t)n * args.outStride + m / 2, r);
    return 0.0f;
  }
};

// RocmGemmOp::ATTN_QKV: the work of rkAttnPrepKernel (rocmkernels.hip) with no mask, so with the
// identity permutation, on the G channels of one head (headDim a power of two, at least 8) that a
// thread holds. The Kc / Vc / perm layouts must stay in sync with that kernel and rocmDot2Attention.
template<int G>
struct RocmGemmAttnQKVEpilogue {
  static constexpr bool ROW_SUM_SQ = false;
  __device__ static float apply(const RocmGemmEpilogueArgs& args, const float (&v)[G], int m, int n) {
    const RocmGemmAttnQKVOut& a = args.attn;
    const int D = a.headDim;
    const int logD = __builtin_ctz(D);
    const int seqLen = a.seqLen;
    // n / seqLen without an integer division: exact after the corrections for n < 2^24.
    int b = (int)((float)n * (1.0f / (float)seqLen));
    b -= b * seqLen > n ? 1 : 0;
    b += (b + 1) * seqLen <= n ? 1 : 0;
    const int pos = n - b * seqLen;
    const int SP = (seqLen + 1) & ~1;
    const int qTot = a.numHeads * D;
    const int kTot = a.numKVHeads * D;
    if(m == 0) {
      short* perm = a.perm + (size_t)b * ((seqLen + 2) & ~1);
      perm[pos] = (short)pos;
      if(pos == 0)
        perm[seqLen] = (short)seqLen;
    }
    // Rotates the G / 2 pairs of the thread's channels in place, as the prep kernel does in float.
    auto rotate = [&](float (&x)[G], int kvh, int d0) {
      if(a.ropeCos == nullptr)
        return;
      const size_t t = (size_t)kvh * a.ropeHeadStride + (size_t)pos * (D / 2) + d0 / 2;
      float cs[G / 2];
      float sn[G / 2];
      rocmGemmLoad(a.ropeCos + t, cs);
      rocmGemmLoad(a.ropeSin + t, sn);
      #pragma unroll
      for(int p = 0; p < G / 2; p++) {
        const float x0 = x[2 * p], x1 = x[2 * p + 1];
        x[2 * p] = x0 * cs[p] - x1 * sn[p];
        x[2 * p + 1] = x0 * sn[p] + x1 * cs[p];
      }
    };
    auto round = [](const float (&x)[G], float scale, _Float16 (&h)[G]) {
      #pragma unroll
      for(int i = 0; i < G; i++)
        h[i] = (_Float16)(x[i] * scale);
    };
    float x[G];
    #pragma unroll
    for(int i = 0; i < G; i++)
      x[i] = v[i];
    _Float16 h[G];
    if(m < qTot) {
      const int head = m >> logD;
      const int group = a.numHeads / a.numKVHeads;
      rotate(x, group == 1 ? head : head / group, m & (D - 1));
      round(x, 1.0f, h);
      rocmGemmStore(args.out + (size_t)n * args.outStride + m, h);
    }
    else if(m < qTot + kTot) {
      const int kvh = (m - qTot) >> logD;
      const int d0 = m & (D - 1);
      rotate(x, kvh, d0);
      round(x, a.kScale, h);
      _Float16* row = reinterpret_cast<_Float16*>(a.kc) + (((size_t)b * a.numKVHeads + kvh) * SP + pos) * D + d0;
      rocmGemmStore(row, h);
      // The slot past an odd count repeats the last key.
      if(pos == seqLen - 1 && (seqLen & 1))
        rocmGemmStore(row + D, h);
    }
    else {
      const int kvh = (m - qTot - kTot) >> logD;
      const int d0 = m & (D - 1);
      // Word d of pair row jp holds (V[key 2jp][d], V[key 2jp+1][d]); the slot past an odd count
      // is zero.
      uint16_t* words = reinterpret_cast<uint16_t*>(
        a.vc + (((size_t)b * a.numKVHeads + kvh) * (SP / 2) + pos / 2) * D * 2 + (size_t)d0 * 2);
      if(pos == seqLen - 1 && (seqLen & 1)) {
        uint32_t w[G];
        #pragma unroll
        for(int i = 0; i < G; i++)
          w[i] = __builtin_bit_cast(uint16_t, (_Float16)x[i]);
        #pragma unroll
        for(int c = 0; c < G / 4; c++) {
          const uint32_t (&w4)[4] = *reinterpret_cast<const uint32_t (*)[4]>(w + 4 * c);
          rocmGemmStore(reinterpret_cast<uint32_t*>(words) + 4 * c, w4);
        }
      }
      else {
        #pragma unroll
        for(int i = 0; i < G; i++)
          words[2 * i + (pos & 1)] = __builtin_bit_cast(uint16_t, (_Float16)x[i]);
      }
    }
    return 0.0f;
  }
};

#endif  // NEURALNET_ROCMGEMMEPILOGUE_DEVICE_H_
