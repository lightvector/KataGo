// Matrix core FP16 token GEMMs with fused epilogues, see rocmmmagemm.h.
//
// Each kernel computes c[m][n] = sum_k w[m][k] * in[n][k] with M along the output channels and N
// along the tokens, so both operands are read along K (out-major weights [outC][inC], NHWC
// activations [tokens][inC]), and the 16x16 matrix instruction tiles leave each lane G consecutive
// output channels of one token, as the epilogues of rocmgemmepilogue_device.h need. A block computes
// a BM x BN tile, staging BK = 32 or 64 wide slices of both operands through double-buffered LDS, and its
// WARPS_M x WARPS_N waves each compute a (BM / WARPS_M) x (BN / WARPS_N) part of it as 16x16 tiles.
//
// Every kernel is compiled for every arch of the build, but only the family matching the arch it is
// compiled for gets a body (see KATAGO_ROCM_MMA_DEVICE_FAMILY), so a fat build works, and the host side
// launches only the family of the device (rocmMmaGemmFamily). A kernel launched on a device whose code
// object has no body for it traps instead of silently writing nothing.

#include "../neuralnet/rocmmmagemm.h"
#include "../neuralnet/rocmgemmepilogue_device.h"

#include <stdexcept>
#include <string>

// The family this device compilation pass has instructions for (RocmMmaFamily), 0 for none and on
// the host pass.
// It must agree with rocmMmaGemmFamily for every arch that code objects of this pass run on, so generic
// targets are listed too. Both sides list each arch by name, since __GFX11__ and __GFX12__ are also defined
// for archs with different WMMA instructions, such as gfx1170 and gfx1250.
#if defined(__gfx908__) || defined(__gfx90a__) || defined(__gfx940__) || defined(__gfx941__) || \
    defined(__gfx942__) || defined(__gfx950__) || defined(__gfx9_4_generic__)
#define KATAGO_ROCM_MMA_DEVICE_FAMILY 1
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__) || defined(__gfx11_generic__)
#define KATAGO_ROCM_MMA_DEVICE_FAMILY 2
#elif defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12_generic__)
#define KATAGO_ROCM_MMA_DEVICE_FAMILY 3
#else
#define KATAGO_ROCM_MMA_DEVICE_FAMILY 0
#endif

namespace {

typedef _Float16 h4 __attribute__((ext_vector_type(4)));
typedef _Float16 h8 __attribute__((ext_vector_type(8)));
typedef _Float16 h16 __attribute__((ext_vector_type(16)));
typedef float f4 __attribute__((ext_vector_type(4)));
typedef float f8 __attribute__((ext_vector_type(8)));

// Every kernel needs inChannels to be a multiple of the smallest slice width.
constexpr int MIN_BK = 32;

// Per family: the wave size and G, the consecutive output channels per lane after extract.
template<int FAMILY> struct FamilyInfo;
template<> struct FamilyInfo<1> { static constexpr int WAVE = 64; static constexpr int G = 4; };
template<> struct FamilyInfo<2> { static constexpr int WAVE = 32; static constexpr int G = 8; };
template<> struct FamilyInfo<3> { static constexpr int WAVE = 32; static constexpr int G = 8; };

// LDS holds operand slices as rows of BK halves with no padding, the 16-byte chunks of each row
// XOR-swizzled by the row, so that 16-byte accesses of 8 consecutive rows at the same k hit 8 different
// bank groups. Rows of BK = 32 are 64 bytes, two to a 128-byte line of the 32 banks, so pairs of
// rows share a swizzle. The offset in halves of element k of row r:
template<int BK>
__device__ __forceinline__ int ldsOffset(int r, int k) {
  constexpr int CHUNKS = BK / 8;
  constexpr int ROWS_PER_LINE = BK >= 64 ? 1 : 128 / (BK * 2);
  return r * BK + (((k / 8) ^ ((r / ROWS_PER_LINE) % CHUNKS)) * 8) + (k % 8);
}

// The matrix instruction of a family: fragment loads from LDS of the 16 rows row0.. of an operand
// slice (see ldsOffset), k from kk to kk + 15, the multiply-accumulate, and extract, which gives a lane the G consecutive
// rows (output channels) mOff.. of column (token) nOff of the 16x16 accumulator. Only defined for
// the family of the current device pass.
template<int FAMILY> struct Mma;

#if KATAGO_ROCM_MMA_DEVICE_FAMILY == 1
// v_mfma_f32_16x16x16_f16: lane l supplies row l % 16 of A and column l % 16 of B at
// k = 4 * (l / 16) + [0, 4), and holds rows 4 * (l / 16) + [0, 4) of column l % 16 of the result.
template<> struct Mma<1> {
  using Frag = h4;
  using Acc = f4;
  template<int BK>
  __device__ static Frag load(const _Float16* buf, int row0, int kk, int lane) {
    return *reinterpret_cast<const h4*>(buf + ldsOffset<BK>(row0 + lane % 16, kk + 4 * (lane / 16)));
  }
  __device__ static void mma(Acc& c, const Frag& a, const Frag& b) {
    c = __builtin_amdgcn_mfma_f32_16x16x16f16(a, b, c, 0, 0, 0);
  }
  __device__ static void extract(const Acc& c, int lane, float (&v)[4], int& mOff, int& nOff) {
    #pragma unroll
    for(int i = 0; i < 4; i++)
      v[i] = c[i];
    mOff = 4 * (lane / 16);
    nOff = lane % 16;
  }
};
#endif

#if KATAGO_ROCM_MMA_DEVICE_FAMILY == 2
// gfx11 v_wmma_f32_16x16x16_f16 (wave32): lane l supplies all 16 k of row l % 16 of A and of column
// l % 16 of B (the two half-waves duplicate), and holds rows 2 * j + l / 16 (j in [0, 8)) of column
// l % 16 of the result. extract swaps half of them with lane l ^ 16, so that lane l holds rows
// 8 * (l / 16) + [0, 8).
template<> struct Mma<2> {
  using Frag = h16;
  using Acc = f8;
  template<int BK>
  __device__ static Frag load(const _Float16* buf, int row0, int kk, int lane) {
    const h8 lo = *reinterpret_cast<const h8*>(buf + ldsOffset<BK>(row0 + lane % 16, kk));
    const h8 hi = *reinterpret_cast<const h8*>(buf + ldsOffset<BK>(row0 + lane % 16, kk + 8));
    return __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
  }
  __device__ static void mma(Acc& c, const Frag& a, const Frag& b) {
    c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
  }
  __device__ static void extract(const Acc& c, int lane, float (&v)[8], int& mOff, int& nOff) {
    const bool upper = lane >= 16;
    float recv[4];
    #pragma unroll
    for(int j = 0; j < 4; j++)
      recv[j] = __shfl_xor(upper ? c[j] : c[4 + j], 16, 32);
    #pragma unroll
    for(int j = 0; j < 4; j++) {
      // Lower lanes: own even rows 2j, partner's odd rows 2j+1. Upper lanes: partner's even rows
      // 8 + 2j, own odd rows 9 + 2j.
      v[2 * j] = upper ? recv[j] : c[j];
      v[2 * j + 1] = upper ? c[4 + j] : recv[j];
    }
    mOff = upper ? 8 : 0;
    nOff = lane % 16;
  }
};
#endif

#if KATAGO_ROCM_MMA_DEVICE_FAMILY == 3
// gfx12 v_wmma_f32_16x16x16_f16 (wave32): lane l supplies row l % 16 of A and column l % 16 of B at
// k = 8 * (l / 16) + [0, 8), and holds rows 8 * (l / 16) + [0, 8) of column l % 16 of the result.
template<> struct Mma<3> {
  using Frag = h8;
  using Acc = f8;
  template<int BK>
  __device__ static Frag load(const _Float16* buf, int row0, int kk, int lane) {
    return *reinterpret_cast<const h8*>(buf + ldsOffset<BK>(row0 + lane % 16, kk + 8 * (lane / 16)));
  }
  __device__ static void mma(Acc& c, const Frag& a, const Frag& b) {
    c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
  }
  __device__ static void extract(const Acc& c, int lane, float (&v)[8], int& mOff, int& nOff) {
    #pragma unroll
    for(int i = 0; i < 8; i++)
      v[i] = c[i];
    mOff = 8 * (lane / 16);
    nOff = lane % 16;
  }
};
#endif

struct MmaArgs : RocmGemmEpilogueArgs {
  const _Float16* w;
  const _Float16* in;
  int wStride;
  int inStride;
};

template<int FAMILY, int BM, int BN, int WARPS_M, int WARPS_N, int BK, typename Epilogue>
__global__ void __launch_bounds__(WARPS_M * WARPS_N * FamilyInfo<FAMILY>::WAVE)
kernelMmaGemm(const MmaArgs args) {
#if KATAGO_ROCM_MMA_DEVICE_FAMILY != 0
  if constexpr(FAMILY == KATAGO_ROCM_MMA_DEVICE_FAMILY) {
    using MO = Mma<FAMILY>;
    constexpr int WAVE = FamilyInfo<FAMILY>::WAVE;
    constexpr int G = FamilyInfo<FAMILY>::G;
    constexpr int NT = WARPS_M * WARPS_N * WAVE;
    constexpr int TM = BM / WARPS_M / 16;
    constexpr int TN = BN / WARPS_N / 16;
    static_assert(TM >= 1 && TN >= 1 && BM % (16 * WARPS_M) == 0 && BN % (16 * WARPS_N) == 0, "tile shape");
    static_assert(BM % 32 == 0, "the row sums of squares group 32 channels within a block");
    constexpr int CHUNKS_A = BM * BK / 8;
    constexpr int CHUNKS_B = BN * BK / 8;
    constexpr int PA = (CHUNKS_A + NT - 1) / NT;
    constexpr int PB = (CHUNKS_B + NT - 1) / NT;
    constexpr int BUF = (BM + BN) * BK;

    __shared__ __attribute__((aligned(16))) _Float16 smem[2 * BUF];

    const int tid = threadIdx.x;
    const int lane = tid % WAVE;
    const int warp = tid / WAVE;
    const int wm = warp % WARPS_M;
    const int wn = warp / WARPS_M;
    const int mBase = blockIdx.x * BM;
    const int nBase = blockIdx.y * BN;
    const int M = args.outChannels;
    const int N = args.tokens;

    uint4 ra[PA];
    uint4 rb[PB];
    auto loadGlobal = [&](int k0) {
      #pragma unroll
      for(int i = 0; i < PA; i++) {
        const int c = tid + i * NT;
        const int row = c / (BK / 8);
        const int kc = (c % (BK / 8)) * 8;
        const int m = mBase + row;
        ra[i] = (c < CHUNKS_A && m < M)
          ? *reinterpret_cast<const uint4*>(args.w + (size_t)m * args.wStride + k0 + kc) : make_uint4(0, 0, 0, 0);
      }
      #pragma unroll
      for(int i = 0; i < PB; i++) {
        const int c = tid + i * NT;
        const int row = c / (BK / 8);
        const int kc = (c % (BK / 8)) * 8;
        const int n = nBase + row;
        rb[i] = (c < CHUNKS_B && n < N)
          ? *reinterpret_cast<const uint4*>(args.in + (size_t)n * args.inStride + k0 + kc) : make_uint4(0, 0, 0, 0);
      }
    };
    auto storeLds = [&](int buf) {
      _Float16* as = smem + buf * BUF;
      _Float16* bs = as + BM * BK;
      #pragma unroll
      for(int i = 0; i < PA; i++) {
        const int c = tid + i * NT;
        if(c < CHUNKS_A)
          *reinterpret_cast<uint4*>(as + ldsOffset<BK>(c / (BK / 8), (c % (BK / 8)) * 8)) = ra[i];
      }
      #pragma unroll
      for(int i = 0; i < PB; i++) {
        const int c = tid + i * NT;
        if(c < CHUNKS_B)
          *reinterpret_cast<uint4*>(bs + ldsOffset<BK>(c / (BK / 8), (c % (BK / 8)) * 8)) = rb[i];
      }
    };

    typename MO::Acc acc[TM][TN];
    #pragma unroll
    for(int tm = 0; tm < TM; tm++)
      #pragma unroll
      for(int tn = 0; tn < TN; tn++)
        acc[tm][tn] = {};

    const int kTiles = args.inChannels / BK;
    loadGlobal(0);
    storeLds(0);
    __syncthreads();
    // One barrier per slice: the buffer written while computing on the other was last read in the
    // previous iteration, before its barrier.
    for(int kt = 0; kt < kTiles; kt++) {
      const int cur = kt & 1;
      if(kt + 1 < kTiles)
        loadGlobal((kt + 1) * BK);
      const _Float16* as = smem + cur * BUF;
      const _Float16* bs = as + BM * BK;
      #pragma unroll
      for(int kk = 0; kk < BK; kk += 16) {
        typename MO::Frag fa[TM];
        typename MO::Frag fb[TN];
        #pragma unroll
        for(int tm = 0; tm < TM; tm++)
          fa[tm] = MO::template load<BK>(as, (wm * TM + tm) * 16, kk, lane);
        #pragma unroll
        for(int tn = 0; tn < TN; tn++)
          fb[tn] = MO::template load<BK>(bs, (wn * TN + tn) * 16, kk, lane);
        #pragma unroll
        for(int tm = 0; tm < TM; tm++)
          #pragma unroll
          for(int tn = 0; tn < TN; tn++)
            MO::mma(acc[tm][tn], fa[tm], fb[tn]);
      }
      if(kt + 1 < kTiles)
        storeLds(cur ^ 1);
      __syncthreads();
    }

    // The operand buffers are free now: the input-row scales, then the per-thread sums of squares.
    float* rowScale = reinterpret_cast<float*>(smem);
    float* slots = rowScale + BN;
    static_assert((BN + BN * (BM / G)) * sizeof(float) <= sizeof(_Float16) * 2 * BUF, "LDS reuse");
    if(args.rmsRowSumSq != nullptr) {
      const int groups = args.inChannels / 32;
      for(int nl = tid; nl < BN; nl += NT) {
        const int n = nBase + nl;
        float ss = 0.0f;
        if(n < N) {
          for(int g = 0; g < groups; g++)
            ss += args.rmsRowSumSq[(size_t)n * groups + g];
        }
        rowScale[nl] = rsqrtf(ss / (float)args.inChannels + args.rmsEpsilon);
      }
      __syncthreads();
    }
    #pragma unroll
    for(int tm = 0; tm < TM; tm++) {
      #pragma unroll
      for(int tn = 0; tn < TN; tn++) {
        float v[G];
        int mOff, nOff;
        MO::extract(acc[tm][tn], lane, v, mOff, nOff);
        const int ml = (wm * TM + tm) * 16 + mOff;
        const int nl = (wn * TN + tn) * 16 + nOff;
        const int m = mBase + ml;
        const int n = nBase + nl;
        float ss = 0.0f;
        if(m < M && n < N) {
          if(args.rmsRowSumSq != nullptr) {
            const float scale = rowScale[nl];
            #pragma unroll
            for(int i = 0; i < G; i++)
              v[i] *= scale;
          }
          ss = Epilogue::apply(args, v, m, n);
        }
        if constexpr(Epilogue::ROW_SUM_SQ)
          slots[nl * (BM / G) + ml / G] = ss;
      }
    }
    if constexpr(Epilogue::ROW_SUM_SQ) {
      __syncthreads();
      // Every slot was written: the waves' tiles cover the block's. Pairwise over each 32 channels.
      constexpr int SLOTS_PER_GROUP = 32 / G;
      constexpr int GROUPS_PER_BLOCK = BM / 32;
      const int outGroups = M / 32;
      for(int i = tid; i < BN * GROUPS_PER_BLOCK; i += NT) {
        const int nl = i / GROUPS_PER_BLOCK;
        const int g = i - nl * GROUPS_PER_BLOCK;
        const int n = nBase + nl;
        const int og = mBase / 32 + g;
        if(n < N && og < outGroups) {
          float s[SLOTS_PER_GROUP];
          #pragma unroll
          for(int j = 0; j < SLOTS_PER_GROUP; j++)
            s[j] = slots[nl * (BM / G) + g * SLOTS_PER_GROUP + j];
          #pragma unroll
          for(int w = SLOTS_PER_GROUP / 2; w >= 1; w /= 2)
            #pragma unroll
            for(int j = 0; j < w; j++)
              s[j] = s[2 * j] + s[2 * j + 1];
          args.rowSumSqOut[(size_t)n * outGroups + og] = s[0];
        }
      }
    }
  }
  else {
    __builtin_trap();
  }
#elif defined(__HIP_DEVICE_COMPILE__)
  (void)args;
  __builtin_trap();
#else
  (void)args;
#endif
}

template<int FAMILY, int BM_, int BN_, int WARPS_M_, int WARPS_N_, int BK_>
struct Tile {
  static constexpr int F = FAMILY, BM = BM_, BN = BN_, WARPS_M = WARPS_M_, WARPS_N = WARPS_N_, BK = BK_;
  static constexpr int THREADS = WARPS_M * WARPS_N * FamilyInfo<FAMILY>::WAVE;
};

template<typename T, typename Epilogue>
bool runTileEpilogue(
  bool checkOnly, const half* in, int inStride, const half* w, int wStride, half* out, int outStride,
  int tokens, int outChannels, int inChannels, hipStream_t stream, const RocmGemmEpilogueParams* params
) {
  if(inChannels % T::BK != 0)
    return false;
  if(checkOnly)
    return true;
  MmaArgs args;
  args.out = reinterpret_cast<_Float16*>(out);
  args.outStride = outStride;
  args.outChannels = outChannels;
  args.tokens = tokens;
  args.inChannels = inChannels;
  args.rmsRowSumSq = params != nullptr ? params->rmsRowSumSq : nullptr;
  args.rmsEpsilon = params != nullptr ? params->rmsEpsilon : 0.0f;
  args.rowSumSqOut = params != nullptr ? params->rowSumSqOut : nullptr;
  args.attn = params != nullptr ? params->attn : RocmGemmAttnQKVOut{};
  args.normAct = params != nullptr ? params->normAct : RocmGemmNormActOut{};
  args.w = reinterpret_cast<const _Float16*>(w);
  args.in = reinterpret_cast<const _Float16*>(in);
  args.wStride = wStride;
  args.inStride = inStride;
  const dim3 grid((outChannels + T::BM - 1) / T::BM, (tokens + T::BN - 1) / T::BN);
  kernelMmaGemm<T::F, T::BM, T::BN, T::WARPS_M, T::WARPS_N, T::BK, Epilogue><<<grid, T::THREADS, 0, stream>>>(args);
  return true;
}

template<typename T>
bool runTile(
  RocmGemmOp op, bool checkOnly, const half* in, int inStride, const half* w, int wStride, half* out, int outStride,
  int tokens, int outChannels, int inChannels, hipStream_t stream, const RocmGemmEpilogueParams* params
) {
  constexpr int G = FamilyInfo<T::F>::G;
  if((tokens + T::BN - 1) / T::BN > 65535)
    return false;
#define KATAGO_MMA_RUN(EPI) \
  return runTileEpilogue<T, EPI<G>>(checkOnly, in, inStride, w, wStride, out, outStride, tokens, outChannels, inChannels, stream, params)
  switch(op) {
    case RocmGemmOp::SET: KATAGO_MMA_RUN(RocmGemmSetEpilogue);
    case RocmGemmOp::ADD: KATAGO_MMA_RUN(RocmGemmAddEpilogue);
    case RocmGemmOp::ADD_ROWSS: KATAGO_MMA_RUN(RocmGemmAddRowSumSqEpilogue);
    case RocmGemmOp::ADD_NORMACT: KATAGO_MMA_RUN(RocmGemmAddNormActEpilogue);
    case RocmGemmOp::SWIGLU: KATAGO_MMA_RUN(RocmGemmSwiGLUEpilogue);
    case RocmGemmOp::ATTN_QKV: KATAGO_MMA_RUN(RocmGemmAttnQKVEpilogue);
  }
#undef KATAGO_MMA_RUN
  return false;
}

// The tile shapes of each family (BM x BN, WARPS_M x WARPS_N waves, BK), each kept because it was
// the fastest on some of the transformer projection and 1x1 conv shapes of the tf3 nets at batch
// sizes 1 to 32: in a sweep of 16 shapes, these subsets came within 0.3% of the best of all of them.
template<int F> struct Instances;
template<> struct Instances<1> {
  static constexpr int COUNT = 6;
};
template<> struct Instances<2> {
  static constexpr int COUNT = 7;
};
template<> struct Instances<3> {
  static constexpr int COUNT = 6;
};

template<int F>
bool runIndexed(
  int instance, RocmGemmOp op, bool checkOnly, const half* in, int inStride, const half* w, int wStride,
  half* out, int outStride, int tokens, int outChannels, int inChannels, hipStream_t stream,
  const RocmGemmEpilogueParams* params
) {
#define KATAGO_MMA_TILE(I, BM, BN, WM, WN, BK) \
  case I: return runTile<Tile<F, BM, BN, WM, WN, BK>>( \
    op, checkOnly, in, inStride, w, wStride, out, outStride, tokens, outChannels, inChannels, stream, params)
#ifdef KATAGO_MMA_SWEEP
  // For tuning benchmarks only (gemmbench), not in KataGo builds: candidate shapes for all families.
  switch(instance) {
    KATAGO_MMA_TILE(0, 128, 128, 2, 2, 32);
    KATAGO_MMA_TILE(1, 128, 128, 2, 2, 64);
    KATAGO_MMA_TILE(2, 128, 128, 2, 4, 32);
    KATAGO_MMA_TILE(3, 128, 128, 2, 4, 64);
    KATAGO_MMA_TILE(4, 128, 64, 4, 1, 32);
    KATAGO_MMA_TILE(5, 128, 64, 4, 2, 32);
    KATAGO_MMA_TILE(6, 128, 64, 4, 2, 64);
    KATAGO_MMA_TILE(7, 128, 64, 2, 2, 64);
    KATAGO_MMA_TILE(8, 64, 128, 2, 4, 64);
    KATAGO_MMA_TILE(9, 64, 64, 2, 2, 32);
    KATAGO_MMA_TILE(10, 64, 64, 2, 2, 64);
    KATAGO_MMA_TILE(11, 64, 32, 2, 2, 64);
    KATAGO_MMA_TILE(12, 32, 32, 2, 2, 64);
    KATAGO_MMA_TILE(13, 32, 64, 2, 2, 64);
    KATAGO_MMA_TILE(14, 256, 64, 4, 2, 32);
    KATAGO_MMA_TILE(15, 64, 32, 2, 2, 32);
    default: return false;
  }
#endif
  if constexpr(F == 1) {
    switch(instance) {
      KATAGO_MMA_TILE(0, 32, 32, 2, 2, 64);
      KATAGO_MMA_TILE(1, 128, 64, 4, 1, 32);
      KATAGO_MMA_TILE(2, 128, 128, 2, 2, 32);
      KATAGO_MMA_TILE(3, 64, 64, 2, 2, 64);
      KATAGO_MMA_TILE(4, 128, 128, 2, 4, 64);
      KATAGO_MMA_TILE(5, 64, 64, 2, 2, 32);
      default: return false;
    }
  }
  else if constexpr(F == 2) {
    switch(instance) {
      KATAGO_MMA_TILE(0, 64, 64, 2, 2, 32);
      KATAGO_MMA_TILE(1, 32, 32, 2, 2, 64);
      KATAGO_MMA_TILE(2, 128, 128, 2, 4, 64);
      KATAGO_MMA_TILE(3, 64, 32, 2, 2, 32);
      KATAGO_MMA_TILE(4, 128, 128, 2, 4, 32);
      KATAGO_MMA_TILE(5, 128, 64, 4, 2, 32);
      KATAGO_MMA_TILE(6, 128, 128, 2, 2, 32);
      default: return false;
    }
  }
  else {
    switch(instance) {
      KATAGO_MMA_TILE(0, 128, 128, 2, 4, 32);
      KATAGO_MMA_TILE(1, 64, 32, 2, 2, 64);
      KATAGO_MMA_TILE(2, 128, 128, 2, 4, 64);
      KATAGO_MMA_TILE(3, 64, 64, 2, 2, 32);
      KATAGO_MMA_TILE(4, 32, 32, 2, 2, 64);
      KATAGO_MMA_TILE(5, 128, 64, 4, 2, 32);
      default: return false;
    }
  }
#undef KATAGO_MMA_TILE
}

bool dispatch(
  RocmMmaFamily family, int instance, RocmGemmOp op, bool checkOnly, const half* in, int inStride, const half* w,
  int wStride, half* out, int outStride, int tokens, int outChannels, int inChannels, hipStream_t stream,
  const RocmGemmEpilogueParams* params
) {
  switch(family) {
    case RocmMmaFamily::MFMA:
      return runIndexed<1>(instance, op, checkOnly, in, inStride, w, wStride, out, outStride, tokens, outChannels, inChannels, stream, params);
    case RocmMmaFamily::WMMA_GFX11:
      return runIndexed<2>(instance, op, checkOnly, in, inStride, w, wStride, out, outStride, tokens, outChannels, inChannels, stream, params);
    case RocmMmaFamily::WMMA_GFX12:
      return runIndexed<3>(instance, op, checkOnly, in, inStride, w, wStride, out, outStride, tokens, outChannels, inChannels, stream, params);
    default:
      return false;
  }
}

}  // namespace

RocmMmaFamily rocmMmaGemmFamily(const char* gcnArchName) {
  std::string arch(gcnArchName);
  const size_t colon = arch.find(':');
  if(colon != std::string::npos)
    arch = arch.substr(0, colon);
  if(arch == "gfx908" || arch == "gfx90a" || arch == "gfx940" || arch == "gfx941" || arch == "gfx942" || arch == "gfx950")
    return RocmMmaFamily::MFMA;
  if(arch == "gfx1100" || arch == "gfx1101" || arch == "gfx1102" || arch == "gfx1103" ||
     arch == "gfx1150" || arch == "gfx1151" || arch == "gfx1152" || arch == "gfx1153")
    return RocmMmaFamily::WMMA_GFX11;
  if(arch == "gfx1200" || arch == "gfx1201")
    return RocmMmaFamily::WMMA_GFX12;
  return RocmMmaFamily::NONE;
}

int rocmMmaGemmNumInstances(RocmMmaFamily family) {
#ifdef KATAGO_MMA_SWEEP
  if(family != RocmMmaFamily::NONE)
    return 16;
#endif
  switch(family) {
    case RocmMmaFamily::MFMA: return Instances<1>::COUNT;
    case RocmMmaFamily::WMMA_GFX11: return Instances<2>::COUNT;
    case RocmMmaFamily::WMMA_GFX12: return Instances<3>::COUNT;
    default: return 0;
  }
}

bool rocmMmaGemmSupports(
  RocmMmaFamily family, int instance, RocmGemmOp op,
  int tokens, int outChannels, int inChannels, int inStride, int wStride, int outStride
) {
  // 16-byte operand loads, whole BK slices, and whole 8-channel groups for the epilogues.
  if(tokens <= 0 || inChannels <= 0 || inChannels % MIN_BK != 0 || outChannels % 8 != 0)
    return false;
  if(inStride % 8 != 0 || wStride % 8 != 0 || outStride % 8 != 0)
    return false;
  if(op == RocmGemmOp::ADD_ROWSS && outChannels % 32 != 0)
    return false;
  return dispatch(
    family, instance, op, true, nullptr, inStride, nullptr, wStride, nullptr, outStride, tokens, outChannels, inChannels,
    nullptr, nullptr);
}

void rocmMmaGemmRun(
  RocmMmaFamily family, int instance, RocmGemmOp op,
  const half* in, int inStride, const half* w, int wStride, half* out, int outStride,
  int tokens, int outChannels, int inChannels, hipStream_t stream, const RocmGemmEpilogueParams* params
) {
  if(op == RocmGemmOp::ATTN_QKV) {
    const int d = params != nullptr ? params->attn.headDim : 0;
    if(d < 8 || (d & (d - 1)) != 0)
      throw std::runtime_error("rocmMmaGemmRun: ATTN_QKV needs attn.headDim a power of two, at least 8");
  }
  if(op == RocmGemmOp::ADD_ROWSS && (params == nullptr || params->rowSumSqOut == nullptr))
    throw std::runtime_error("rocmMmaGemmRun: ADD_ROWSS needs params->rowSumSqOut");
  if(op == RocmGemmOp::ADD_NORMACT) {
    if(params == nullptr || params->normAct.out == nullptr || params->normAct.scale == nullptr ||
       params->normAct.bias == nullptr || params->normAct.outStride % 8 != 0)
      throw std::runtime_error("rocmMmaGemmRun: ADD_NORMACT needs params->normAct (outStride a multiple of 8)");
    const int a = params->normAct.activation;
    if(a != ACTIVATION_IDENTITY && a != ACTIVATION_RELU && a != ACTIVATION_MISH && a != ACTIVATION_MISH_SCALE8 &&
       a != ACTIVATION_SILU)
      throw std::runtime_error("rocmMmaGemmRun: ADD_NORMACT does not support this activation");
  }
  if(params != nullptr && params->rmsRowSumSq != nullptr && inChannels % 32 != 0)
    throw std::runtime_error("rocmMmaGemmRun: rmsRowSumSq needs inChannels a multiple of 32");
  if((op == RocmGemmOp::SET || op == RocmGemmOp::ADD) && params != nullptr)
    throw std::runtime_error("rocmMmaGemmRun: epilogue params are only for the custom-epilogue ops");
  if(!dispatch(family, instance, op, false, in, inStride, w, wStride, out, outStride, tokens, outChannels, inChannels, stream, params))
    throw std::runtime_error("rocmMmaGemmRun: instance does not support this problem");
}
