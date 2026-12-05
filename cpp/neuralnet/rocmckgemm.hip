// CK DPP GEMM instances, see rocmckgemm.h. Built as its own object only for the gfx103x archs of
// the build (CK's DPP GEMM targets RDNA2 and its headers are slow to compile), listed in
// KATAGO_ROCM_CK_GEMM_ARCHS by CMakeLists.txt.

#include "../neuralnet/rocmckgemm.h"
#include "../neuralnet/rocmfastactivation.h"

#include <stdexcept>
#include <string>

#include "ck/ck.hpp"
#include "ck/tensor_operation/gpu/device/tensor_layout.hpp"
#include "ck/tensor_operation/gpu/device/gemm_specialization.hpp"
#include "ck/tensor_operation/gpu/device/impl/device_gemm_dpp.hpp"
#include "ck/tensor_operation/gpu/element/element_wise_operation.hpp"

#ifndef KATAGO_ROCM_CK_GEMM_ARCHS
#error "KATAGO_ROCM_CK_GEMM_ARCHS must list the archs this file is compiled for, separated by ';'"
#endif

namespace {

using F16 = ck::half_t;
using F32 = float;
using Row = ck::tensor_layout::gemm::RowMajor;
using Col = ck::tensor_layout::gemm::ColumnMajor;
template <ck::index_t... Is> using S = ck::Sequence<Is...>;
using PassThrough = ck::tensor_operation::element_wise::PassThrough;
constexpr auto MNPadding = ck::tensor_operation::device::GemmSpecialization::MNPadding;

// In CK's terms each instance computes c[m][n] = sum_k a[m][k] * b[n][k] with A = the weights
// ([outC][inC], row-major), B = the activations ([tokens][inC], CK's column-major B), and C = the
// output as column-major [outC][tokens], i.e. KataGo's row-major [tokens][outC]. With M along the
// output channels, each thread's 8 consecutive M values of C are contiguous in memory, so C is
// stored (and for Add, read) 16 bytes at a time, which measured 0-17% faster than the transposed
// formulation (M along tokens, C row-major), whose C accesses can only be scalar.
//
// Tile configurations: the subset of CK's device_gemm_dpp_f16_f16_f16_mk_nk_mn instance list that
// measured fastest on gfx1030 for 361 to 23104 tokens and 256 to 1536 channels, plus two 32x32x64
// tiles for the under-filled 256-channel projections of small batches (linear2 at 1444 tokens:
// 31.5 -> 23.3 us), with MN padding so that the token count (batch * board area) need not be a tile
// multiple. Instantiated directly as the gridwise GEMM that DeviceGemmDpp wraps, because
// DeviceGemmDpp fixes the C memory operation to Set, while accumulating needs Add and the custom
// epilogues their own C store.
template<ck::index_t BS_, ck::index_t MB_, ck::index_t NB_, ck::index_t KB_, ck::index_t MD_, ck::index_t ND_,
         ck::index_t MW_, ck::index_t NW_, ck::index_t AC1_, ck::index_t BC1_,
         ck::index_t PREFETCH_ = 1, ck::PipelineVersion PIPELINE_ = ck::PipelineVersion::v1>
struct Tile {
  static constexpr ck::index_t BS = BS_, MB = MB_, NB = NB_, KB = KB_, MD = MD_, ND = ND_;
  static constexpr ck::index_t MW = MW_, NW = NW_, AC1 = AC1_, BC1 = BC1_;
  static constexpr ck::index_t PREFETCH = PREFETCH_;
  static constexpr ck::PipelineVersion PIPELINE = PIPELINE_;
};

using Tile0 = Tile<256, 64, 64, 64, 16, 16, 1, 2, 64, 64>;
using Tile1 = Tile<128, 64, 64, 64, 32, 8, 2, 2, 32, 32>;
using Tile2 = Tile<128, 32, 64, 64, 16, 16, 1, 2, 16, 32>;
using Tile3 = Tile<128, 32, 32, 32, 32, 8, 1, 1, 32, 32>;
using Tile4 = Tile<128, 32, 32, 64, 16, 16, 1, 1, 32, 32, 2, ck::PipelineVersion::v2>;
using Tile5 = Tile<128, 32, 32, 64, 32, 8, 1, 1, 32, 32>;
constexpr int NUM_INSTANCES = 6;

// As DeviceGemmDpp<F16, F16, F16, F32, Row, Col, Col, PassThrough x3, MNPadding, BS, MB, NB, KB, 8, 8,
// MD, ND, MW, NW, S<4, AC1, 1>, S<1, 0, 2>, S<1, 0, 2>, 2, 8, 8, true, S<4, BC1, 1>, S<1, 0, 2>,
// S<1, 0, 2>, 2, 8, 8, true, 4, 8, PREFETCH, PIPELINE> would instantiate it: C vectorized along M2
// (dimension 4 of the per-thread C slice, 8 elements).
template<ck::InMemoryDataOperationEnum COp, typename T>
using Gridwise = ck::GridwiseGemm_ak0mak1_bk0nbk1_mn_dpp<
  T::BS, F16, F32, F16, COp, Row, Col, Col, PassThrough, PassThrough, PassThrough, MNPadding,
  T::MB, T::NB, T::KB, T::MD, T::ND, 8, 8, T::MW, T::NW,
  S<4, T::AC1, 1>, S<1, 0, 2>, S<1, 0, 2>, 2, 8, 8, false, true,
  S<4, T::BC1, 1>, S<1, 0, 2>, S<1, 0, 2>, 2, 8, 8, false, true,
  S<0, 2, 4, 1, 3, 5>, 4, 8, T::PREFETCH, T::PIPELINE>;

// Arguments of the custom-epilogue kernels below.
struct EpilogueArgs {
  const F16* w;
  const F16* in;
  _Float16* out;
  int outStride;
  int outChannels;
  int tokens;
  int inChannels;
  int wStride;
  int inStride;
  // See RocmCkGemmEpilogueParams.
  const float* rmsRowSumSq;
  float rmsEpsilon;
  float* rowSumSqOut;
  RocmCkAttnQKVOut attn;
  RocmCkNormActOut normAct;
};

// Each epilogue's apply gets the 8 product channels m..m+7 of token n, in FP32, and returns the sum
// of squares of what it wrote where ROW_SUM_SQ (0 otherwise).

// RocmCkGemmOp::ADD_ROWSS: CK's Add (the product rounded to FP16, then added in FP16).
struct AddRowSumSqEpilogue {
  static constexpr bool ROW_SUM_SQ = true;
  __device__ static float apply(const EpilogueArgs& args, const float (&v)[8], int m, int n) {
    uint4* p = reinterpret_cast<uint4*>(args.out + (size_t)n * args.outStride + m);
    uint4 u = *p;
    _Float16* h = reinterpret_cast<_Float16*>(&u);
    float ss = 0.0f;
    #pragma unroll
    for(int i = 0; i < 8; i++) {
      h[i] = h[i] + (_Float16)v[i];
      ss += (float)h[i] * (float)h[i];
    }
    *p = u;
    return ss;
  }
};

// RocmCkGemmOp::ADD_NORMACT: ADD_ROWSS's add, then the batch norm and activation of the updated
// values into normAct.out. The activation is a runtime switch: uniform, and one kernel per tile
// instead of one per activation.
struct AddNormActEpilogue {
  static constexpr bool ROW_SUM_SQ = false;
  template<int ACTIVATION>
  __device__ static uint4 normAct(const RocmCkNormActOut& o, uint4 u, int m, int n) {
    const uint4 su = *reinterpret_cast<const uint4*>(o.scale + m);
    const uint4 bu = *reinterpret_cast<const uint4*>(o.bias + m);
    half* h = reinterpret_cast<half*>(&u);
    const half* s = reinterpret_cast<const half*>(&su);
    const half* b = reinterpret_cast<const half*>(&bu);
    const half mk = o.mask != nullptr ? o.mask[n] : __float2half(1.0f);
    #pragma unroll
    for(int i = 0; i < 8; i++) {
      half a = __hfma(h[i], s[i], b[i]);
      if(o.mask != nullptr)
        a = __hmul(a, mk);
      h[i] = rocmFastActivation<ACTIVATION>(a);
    }
    return u;
  }
  __device__ static float apply(const EpilogueArgs& args, const float (&v)[8], int m, int n) {
    uint4* p = reinterpret_cast<uint4*>(args.out + (size_t)n * args.outStride + m);
    uint4 u = *p;
    _Float16* h = reinterpret_cast<_Float16*>(&u);
    #pragma unroll
    for(int i = 0; i < 8; i++)
      h[i] = h[i] + (_Float16)v[i];
    *p = u;
    const RocmCkNormActOut& o = args.normAct;
    uint4 r;
    switch(o.activation) {
      case ACTIVATION_RELU: r = normAct<ACTIVATION_RELU>(o, u, m, n); break;
      case ACTIVATION_MISH: r = normAct<ACTIVATION_MISH>(o, u, m, n); break;
      case ACTIVATION_MISH_SCALE8: r = normAct<ACTIVATION_MISH_SCALE8>(o, u, m, n); break;
      case ACTIVATION_SILU: r = normAct<ACTIVATION_SILU>(o, u, m, n); break;
      default: r = normAct<ACTIVATION_IDENTITY>(o, u, m, n); break;
    }
    *reinterpret_cast<uint4*>(o.out + (size_t)n * o.outStride + m) = r;
    return 0.0f;
  }
};

// RocmCkGemmOp::SWIGLU: with the weight rows interleaved in (linear1, gate) pairs, the 8 product
// channels of a thread are both operands of 4 consecutive FFN channels, written as one 8-byte
// store. This saves the separate SwiGLU kernel and half of the GEMM's output traffic, and rounds
// once instead of three times.
struct SwiGLUEpilogue {
  static constexpr bool ROW_SUM_SQ = false;
  __device__ static float apply(const EpilogueArgs& args, const float (&v)[8], int m, int n) {
    _Float16 r[4];
    #pragma unroll
    for(int j = 0; j < 4; j++) {
      const float a = v[2 * j];
      r[j] = (_Float16)(a / (1.0f + __expf(-a)) * v[2 * j + 1]);
    }
    *reinterpret_cast<uint2*>(args.out + (size_t)n * args.outStride + m / 2) = *reinterpret_cast<const uint2*>(r);
    return 0.0f;
  }
};

// RocmCkGemmOp::ATTN_QKV: the work of rkAttnPrepKernel (rocmkernels.hip) with no mask, so with the
// identity permutation, on the 8 channels of one head (headDim a power of two, at least 8) that a
// thread holds. The Kc / Vc / perm layouts must stay in sync with that kernel and rocmDot2Attention.
struct AttnQKVEpilogue {
  static constexpr bool ROW_SUM_SQ = false;
  __device__ static float apply(const EpilogueArgs& args, const float (&v)[8], int m, int n) {
    const RocmCkAttnQKVOut& a = args.attn;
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
    // Rotates the 4 pairs of the thread's channels in place, as the prep kernel does in float.
    auto rotate = [&](float (&x)[8], int kvh, int d0) {
      if(a.ropeCos == nullptr)
        return;
      const size_t t = (size_t)kvh * a.ropeHeadStride + (size_t)pos * (D / 2) + d0 / 2;
      const float4 c = *reinterpret_cast<const float4*>(a.ropeCos + t);
      const float4 s = *reinterpret_cast<const float4*>(a.ropeSin + t);
      const float cs[4] = {c.x, c.y, c.z, c.w};
      const float sn[4] = {s.x, s.y, s.z, s.w};
      #pragma unroll
      for(int p = 0; p < 4; p++) {
        const float x0 = x[2 * p], x1 = x[2 * p + 1];
        x[2 * p] = x0 * cs[p] - x1 * sn[p];
        x[2 * p + 1] = x0 * sn[p] + x1 * cs[p];
      }
    };
    auto pack = [](const float (&x)[8], float scale) {
      uint32_t w[4];
      #pragma unroll
      for(int p = 0; p < 4; p++) {
        const _Float16 lo = (_Float16)(x[2 * p] * scale);
        const _Float16 hi = (_Float16)(x[2 * p + 1] * scale);
        w[p] = (uint32_t)__builtin_bit_cast(uint16_t, lo) | ((uint32_t)__builtin_bit_cast(uint16_t, hi) << 16);
      }
      return make_uint4(w[0], w[1], w[2], w[3]);
    };
    float x[8];
    #pragma unroll
    for(int i = 0; i < 8; i++)
      x[i] = v[i];
    if(m < qTot) {
      const int h = m >> logD;
      const int group = a.numHeads / a.numKVHeads;
      rotate(x, group == 1 ? h : h / group, m & (D - 1));
      *reinterpret_cast<uint4*>(args.out + (size_t)n * args.outStride + m) = pack(x, 1.0f);
    }
    else if(m < qTot + kTot) {
      const int kvh = (m - qTot) >> logD;
      const int d0 = m & (D - 1);
      rotate(x, kvh, d0);
      const uint4 k = pack(x, a.kScale);
      uint4* row = reinterpret_cast<uint4*>(a.kc + (((size_t)b * a.numKVHeads + kvh) * SP + pos) * D + d0);
      *row = k;
      // The slot past an odd count repeats the last key.
      if(pos == seqLen - 1 && (seqLen & 1))
        *reinterpret_cast<uint4*>(reinterpret_cast<_Float16*>(row) + D) = k;
    }
    else {
      const int kvh = (m - qTot - kTot) >> logD;
      const int d0 = m & (D - 1);
      // Word d of pair row jp holds (V[key 2jp][d], V[key 2jp+1][d]); the slot past an odd count
      // is zero.
      uint16_t* words = reinterpret_cast<uint16_t*>(
        a.vc + (((size_t)b * a.numKVHeads + kvh) * (SP / 2) + pos / 2) * D * 2 + (size_t)d0 * 2);
      if(pos == seqLen - 1 && (seqLen & 1)) {
        uint32_t w[8];
        #pragma unroll
        for(int i = 0; i < 8; i++)
          w[i] = __builtin_bit_cast(uint16_t, (_Float16)x[i]);
        reinterpret_cast<uint4*>(words)[0] = make_uint4(w[0], w[1], w[2], w[3]);
        reinterpret_cast<uint4*>(words)[1] = make_uint4(w[4], w[5], w[6], w[7]);
      }
      else {
        #pragma unroll
        for(int i = 0; i < 8; i++)
          words[2 * i + (pos & 1)] = __builtin_bit_cast(uint16_t, (_Float16)x[i]);
      }
    }
    return 0.0f;
  }
};

// The Set GEMM with one of the custom epilogues above. Run is CK's
// GridwiseGemm_ak0mak1_bk0nbk1_mn_dpp::Run (MIT licensed) up to the end of the main loop; only the C
// store differs: every C-vector-8 DPP op leaves each thread 8 consecutive, 8-aligned M rows (product
// channels) of one N column (token), which go to Epilogue::apply, scaled first by the token's
// input-row 1 / RMS with rmsRowSumSq. With Epilogue::ROW_SUM_SQ, the block then sums what the
// epilogue returns per token over each 32 consecutive channels into rowSumSqOut.
template<typename T, typename Epilogue>
struct EpilogueGemm : Gridwise<ck::InMemoryDataOperationEnum::Set, T> {
  using Base = Gridwise<ck::InMemoryDataOperationEnum::Set, T>;
  static_assert(T::MB % 32 == 0, "rowSumSqOut groups 32 channels within a block");
  // Per-thread partial sums of squares, [NB][MB / 8], when Epilogue::ROW_SUM_SQ.
  static constexpr int ROW_SUM_SQ_SLOTS = Epilogue::ROW_SUM_SQ ? T::NB * (T::MB / 8) : 1;

  template<bool HasMainKBlockLoop>
  __device__ static void Run(
    const EpilogueArgs& args, void* __restrict__ p_shared, float* __restrict__ rowScale, float* __restrict__ rowSumSqSlots
  ) {
    using namespace ck;
    constexpr auto I0 = Number<0>{};
    constexpr auto I1 = Number<1>{};
    constexpr auto I4 = Number<4>{};
    constexpr auto I5 = Number<5>{};

    const auto a_grid_desc_ak0_m_ak1 = amd_wave_read_first_lane(Base::MakeAGridDescriptor_AK0_M_AK1(
      args.outChannels, args.inChannels, args.inChannels / Base::AK1, args.wStride));
    const auto b_grid_desc_bk0_n_bk1 = amd_wave_read_first_lane(Base::MakeBGridDescriptor_BK0_N_BK1(
      args.inChannels, args.tokens, args.inChannels / Base::BK1, args.inStride));
    // Only for the tile map: the epilogue addresses its outputs directly.
    const auto c_grid_desc_m_n = amd_wave_read_first_lane(
      Base::MakeCGridDescriptor_M_N(args.outChannels, args.tokens, args.outChannels));
    const auto c_grid_desc_m0_n0_m1_n1_m2_n2 = Base::MakeCGridDescriptor_M0_N0_M1_N1_M2_N2(c_grid_desc_m_n);

    const auto a_grid_buf = make_dynamic_buffer<AddressSpaceEnum::Global>(args.w, a_grid_desc_ak0_m_ak1.GetElementSpaceSize());
    const auto b_grid_buf = make_dynamic_buffer<AddressSpaceEnum::Global>(args.in, b_grid_desc_bk0_n_bk1.GetElementSpaceSize());

    const auto block_2_ctile_map =
      typename Base::Block2CTileMap{c_grid_desc_m_n.GetLength(I0), c_grid_desc_m_n.GetLength(I1)};
    const auto block_work_idx = block_2_ctile_map.CalculateBottomIndex(make_multi_index(get_block_1d_id()));
    if(!block_2_ctile_map.ValidCTileIndex(
         block_work_idx,
         make_tuple(c_grid_desc_m0_n0_m1_n1_m2_n2.GetLength(I0), c_grid_desc_m0_n0_m1_n1_m2_n2.GetLength(I1))))
      return;
    const index_t m_block_data_idx_on_grid = __builtin_amdgcn_readfirstlane(block_work_idx[I0] * T::MB);
    const index_t n_block_data_idx_on_grid = __builtin_amdgcn_readfirstlane(block_work_idx[I1] * T::NB);

    constexpr auto a_block_desc_ak0_m_ak1 = Base::GetABlockDescriptor_AK0PerBlock_MPerBlock_AK1();
    constexpr auto b_block_desc_bk0_n_bk1 = Base::GetBBlockDescriptor_BK0PerBlock_NPerBlock_BK1();
    constexpr auto AK0PerBlock = Base::AK0PerBlock;
    constexpr auto BK0PerBlock = Base::BK0PerBlock;
    constexpr auto AK1 = Base::AK1;
    constexpr auto BK1 = Base::BK1;
    using ThisThreadBlock = typename Base::ThisThreadBlock;

    auto a_blockwise_copy = ThreadGroupTensorSliceTransfer_v4r1<
      ThisThreadBlock, PassThrough, PassThrough, InMemoryDataOperationEnum::Set,
      Sequence<AK0PerBlock, T::MB, AK1>, S<4, T::AC1, 1>, S<1, 0, 2>, F16, F16,
      decltype(a_grid_desc_ak0_m_ak1), decltype(a_block_desc_ak0_m_ak1), S<1, 0, 2>, Sequence<1, 0, 2>,
      2, 2, 8, 8, 1, 1, false, true, T::PREFETCH>(
        a_grid_desc_ak0_m_ak1, make_multi_index(0, m_block_data_idx_on_grid, 0), PassThrough{},
        a_block_desc_ak0_m_ak1, make_multi_index(0, 0, 0), PassThrough{});
    auto b_blockwise_copy = ThreadGroupTensorSliceTransfer_v4r1<
      ThisThreadBlock, PassThrough, PassThrough, InMemoryDataOperationEnum::Set,
      Sequence<BK0PerBlock, T::NB, BK1>, S<4, T::BC1, 1>, S<1, 0, 2>, F16, F16,
      decltype(b_grid_desc_bk0_n_bk1), decltype(b_block_desc_bk0_n_bk1), S<1, 0, 2>, Sequence<1, 0, 2>,
      2, 2, 8, 8, 1, 1, false, true, T::PREFETCH>(
        b_grid_desc_bk0_n_bk1, make_multi_index(0, n_block_data_idx_on_grid, 0), PassThrough{},
        b_block_desc_bk0_n_bk1, make_multi_index(0, 0, 0), PassThrough{});

    constexpr index_t KPack = math::max(math::lcm(AK1, BK1), DppSelector<F16, T::MD, T::ND>::selected_dpp.k_per_dpp);
    auto blockwise_gemm = BlockwiseGemmDpp_ak0mak1_bk0nbk1_m0n0m1n1m2n2<
      T::BS, F16, F32, decltype(a_block_desc_ak0_m_ak1), decltype(b_block_desc_bk0_n_bk1),
      T::MD, T::ND, T::MW, T::NW, KPack>();
    auto c_thread_buf = blockwise_gemm.GetCThreadBuffer();

    constexpr auto a_block_space_size_aligned =
      math::integer_least_multiple(a_block_desc_ak0_m_ak1.GetElementSpaceSize(), Base::max_lds_align);
    auto a_block_buf = make_dynamic_buffer<AddressSpaceEnum::Lds>(
      static_cast<F16*>(p_shared), a_block_desc_ak0_m_ak1.GetElementSpaceSize());
    auto b_block_buf = make_dynamic_buffer<AddressSpaceEnum::Lds>(
      static_cast<F16*>(p_shared) + a_block_space_size_aligned, b_block_desc_bk0_n_bk1.GetElementSpaceSize());

    constexpr auto a_block_slice_copy_step = make_multi_index(AK0PerBlock, 0, 0);
    constexpr auto b_block_slice_copy_step = make_multi_index(BK0PerBlock, 0, 0);
    const auto AK0 = a_grid_desc_ak0_m_ak1.GetLength(I0);
    const index_t num_k_block_main_loop = __builtin_amdgcn_readfirstlane(AK0 / AK0PerBlock);
    Base::GridwiseGemmPipe::template Run<HasMainKBlockLoop>(
      a_grid_desc_ak0_m_ak1, a_block_desc_ak0_m_ak1, a_blockwise_copy, a_grid_buf, a_block_buf, a_block_slice_copy_step,
      b_grid_desc_bk0_n_bk1, b_block_desc_bk0_n_bk1, b_blockwise_copy, b_grid_buf, b_block_buf, b_block_slice_copy_step,
      blockwise_gemm, c_thread_buf, num_k_block_main_loop);

    const index_t tid = get_thread_local_1d_id();
    if(args.rmsRowSumSq != nullptr) {
      const index_t groups = args.inChannels / 32;
      for(index_t nl = tid; nl < T::NB; nl += T::BS) {
        const index_t n = n_block_data_idx_on_grid + nl;
        float ss = 0.0f;
        if(n < args.tokens) {
          for(index_t g = 0; g < groups; g++)
            ss += args.rmsRowSumSq[(size_t)n * groups + g];
        }
        rowScale[nl] = rsqrtf(ss / (float)args.inChannels + args.rmsEpsilon);
      }
      __syncthreads();
    }

    constexpr auto c_thread_desc = blockwise_gemm.GetCThreadDescriptor_M0_N0_M1_N1_M2_N2();
    static_assert(c_thread_desc.GetLength(I4) == 8 && c_thread_desc.GetLength(I5) == 1,
                  "the custom epilogues need 8 consecutive M per thread");
    static_for<0, c_thread_desc.GetLength(I0), 1>{}([&](auto m0) {
      static_for<0, c_thread_desc.GetLength(I1), 1>{}([&](auto n0) {
        const auto origin = blockwise_gemm.CalculateCThreadOriginDataIndex(m0, n0);
        const index_t m = m_block_data_idx_on_grid + origin[I0];
        const index_t n = n_block_data_idx_on_grid + origin[I1];
        float ss = 0.0f;
        if(m < args.outChannels && n < args.tokens) {
          const float scale = args.rmsRowSumSq != nullptr ? rowScale[origin[I1]] : 1.0f;
          float v[8];
          static_for<0, 8, 1>{}([&](auto i) {
            v[i] = c_thread_buf[Number<c_thread_desc.CalculateOffset(make_tuple(m0, n0, 0, 0, i, 0))>{}] * scale;
          });
          ss = Epilogue::apply(args, v, m, n);
        }
        if constexpr(Epilogue::ROW_SUM_SQ)
          rowSumSqSlots[origin[I1] * (T::MB / 8) + origin[I0] / 8] = ss;
      });
    });

    if constexpr(Epilogue::ROW_SUM_SQ) {
      __syncthreads();
      // Every slot was written: the repeats of the block's threads cover its whole tile.
      constexpr index_t GROUPS_PER_BLOCK = T::MB / 32;
      const index_t outGroups = args.outChannels / 32;
      for(index_t i = tid; i < T::NB * GROUPS_PER_BLOCK; i += T::BS) {
        const index_t nl = i / GROUPS_PER_BLOCK;
        const index_t g = i - nl * GROUPS_PER_BLOCK;
        const index_t n = n_block_data_idx_on_grid + nl;
        const index_t og = m_block_data_idx_on_grid / 32 + g;
        if(n < args.tokens && og < outGroups) {
          const float* s = rowSumSqSlots + nl * (T::MB / 8) + g * 4;
          args.rowSumSqOut[(size_t)n * outGroups + og] = (s[0] + s[1]) + (s[2] + s[3]);
        }
      }
    }
  }
};

template<typename T, typename Epilogue, bool HasMainKBlockLoop>
__global__ void __launch_bounds__(T::BS) kernelGemmDppEpilogue(const EpilogueArgs args) {
#if defined(__gfx103__)
  __shared__ char p_shared[EpilogueGemm<T, Epilogue>::Base::GetSharedMemoryNumberOfByte()];
  __shared__ float rowScale[T::NB];
  __shared__ float rowSumSqSlots[EpilogueGemm<T, Epilogue>::ROW_SUM_SQ_SLOTS];
  EpilogueGemm<T, Epilogue>::template Run<HasMainKBlockLoop>(args, p_shared, rowScale, rowSumSqSlots);
#else
  (void)args;
#endif
}

template<ck::InMemoryDataOperationEnum COp, typename T>
bool runGemm(
  bool checkOnly, const half* in, int inStride, const half* w, int wStride, half* out, int outStride,
  int tokens, int outChannels, int inChannels, hipStream_t stream
) {
  using G = Gridwise<COp, T>;
  const typename G::Argument arg(
    reinterpret_cast<const F16*>(w), reinterpret_cast<const F16*>(in), reinterpret_cast<F16*>(out),
    outChannels, tokens, inChannels, wStride, inStride, outStride);
  if(!G::CheckValidity(arg))
    return false;
  if(checkOnly)
    return true;
  // As DeviceGemmDpp's invoker launches it.
  const auto [gdx, gdy, gdz] = G::CalculateGridSize(outChannels, tokens);
  if(G::CalculateHasMainKBlockLoop(inChannels))
    ck::kernel_gemm_dpp<G, true><<<dim3(gdx, gdy, gdz), dim3(T::BS), 0, stream>>>(arg);
  else
    ck::kernel_gemm_dpp<G, false><<<dim3(gdx, gdy, gdz), dim3(T::BS), 0, stream>>>(arg);
  return true;
}

template<typename T, typename Epilogue>
bool runEpilogueGemm(
  bool checkOnly, const half* in, int inStride, const half* w, int wStride, half* out, int outStride,
  int tokens, int outChannels, int inChannels, hipStream_t stream, const RocmCkGemmEpilogueParams* params
) {
  using G = typename EpilogueGemm<T, Epilogue>::Base;
  // The C stride only matters to the Set kernel's store, which the epilogue replaces.
  const typename G::Argument arg(
    reinterpret_cast<const F16*>(w), reinterpret_cast<const F16*>(in), nullptr,
    outChannels, tokens, inChannels, wStride, inStride, outChannels);
  if(!G::CheckValidity(arg))
    return false;
  if(checkOnly)
    return true;
  EpilogueArgs args{
    reinterpret_cast<const F16*>(w), reinterpret_cast<const F16*>(in), reinterpret_cast<_Float16*>(out),
    outStride, outChannels, tokens, inChannels, wStride, inStride,
    params != nullptr ? params->rmsRowSumSq : nullptr, params != nullptr ? params->rmsEpsilon : 0.0f,
    params != nullptr ? params->rowSumSqOut : nullptr, params != nullptr ? params->attn : RocmCkAttnQKVOut{},
    params != nullptr ? params->normAct : RocmCkNormActOut{}};
  const auto [gdx, gdy, gdz] = G::CalculateGridSize(outChannels, tokens);
  if(G::CalculateHasMainKBlockLoop(inChannels))
    kernelGemmDppEpilogue<T, Epilogue, true><<<dim3(gdx, gdy, gdz), dim3(T::BS), 0, stream>>>(args);
  else
    kernelGemmDppEpilogue<T, Epilogue, false><<<dim3(gdx, gdy, gdz), dim3(T::BS), 0, stream>>>(args);
  return true;
}

template<typename T>
bool runTile(
  RocmCkGemmOp op, bool checkOnly, const half* in, int inStride, const half* w, int wStride, half* out, int outStride,
  int tokens, int outChannels, int inChannels, hipStream_t stream, const RocmCkGemmEpilogueParams* params
) {
  switch(op) {
    case RocmCkGemmOp::SET:
      return runGemm<ck::InMemoryDataOperationEnum::Set, T>(
        checkOnly, in, inStride, w, wStride, out, outStride, tokens, outChannels, inChannels, stream);
    case RocmCkGemmOp::ADD:
      return runGemm<ck::InMemoryDataOperationEnum::Add, T>(
        checkOnly, in, inStride, w, wStride, out, outStride, tokens, outChannels, inChannels, stream);
    case RocmCkGemmOp::ADD_ROWSS:
      return runEpilogueGemm<T, AddRowSumSqEpilogue>(
        checkOnly, in, inStride, w, wStride, out, outStride, tokens, outChannels, inChannels, stream, params);
    case RocmCkGemmOp::ADD_NORMACT:
      return runEpilogueGemm<T, AddNormActEpilogue>(
        checkOnly, in, inStride, w, wStride, out, outStride, tokens, outChannels, inChannels, stream, params);
    case RocmCkGemmOp::SWIGLU:
      return runEpilogueGemm<T, SwiGLUEpilogue>(
        checkOnly, in, inStride, w, wStride, out, outStride, tokens, outChannels, inChannels, stream, params);
    case RocmCkGemmOp::ATTN_QKV:
      return runEpilogueGemm<T, AttnQKVEpilogue>(
        checkOnly, in, inStride, w, wStride, out, outStride, tokens, outChannels, inChannels, stream, params);
  }
  return false;
}

bool runIndexed(
  int instance, RocmCkGemmOp op, bool checkOnly, const half* in, int inStride, const half* w, int wStride,
  half* out, int outStride, int tokens, int outChannels, int inChannels, hipStream_t stream,
  const RocmCkGemmEpilogueParams* params
) {
  switch(instance) {
    case 0: return runTile<Tile0>(op, checkOnly, in, inStride, w, wStride, out, outStride, tokens, outChannels, inChannels, stream, params);
    case 1: return runTile<Tile1>(op, checkOnly, in, inStride, w, wStride, out, outStride, tokens, outChannels, inChannels, stream, params);
    case 2: return runTile<Tile2>(op, checkOnly, in, inStride, w, wStride, out, outStride, tokens, outChannels, inChannels, stream, params);
    case 3: return runTile<Tile3>(op, checkOnly, in, inStride, w, wStride, out, outStride, tokens, outChannels, inChannels, stream, params);
    case 4: return runTile<Tile4>(op, checkOnly, in, inStride, w, wStride, out, outStride, tokens, outChannels, inChannels, stream, params);
    case 5: return runTile<Tile5>(op, checkOnly, in, inStride, w, wStride, out, outStride, tokens, outChannels, inChannels, stream, params);
    default: return false;
  }
}

}  // namespace

bool rocmCkGemmSupportsArch(const char* gcnArchName) {
  std::string arch(gcnArchName);
  size_t colonPos = arch.find(':');
  if(colonPos != std::string::npos)
    arch = arch.substr(0, colonPos);
  std::string list = KATAGO_ROCM_CK_GEMM_ARCHS;
  size_t start = 0;
  while(start <= list.size()) {
    size_t end = list.find(';', start);
    if(end == std::string::npos)
      end = list.size();
    std::string entry = list.substr(start, end - start);
    size_t entryColon = entry.find(':');
    if(entryColon != std::string::npos)
      entry = entry.substr(0, entryColon);
    if(!entry.empty() && entry == arch)
      return true;
    start = end + 1;
  }
  return false;
}

int rocmCkGemmNumInstances() {
  return NUM_INSTANCES;
}

bool rocmCkGemmSupports(
  int instance, RocmCkGemmOp op, int tokens, int outChannels, int inChannels, int inStride, int wStride, int outStride
) {
  // The vectorized loads and stores need 8-element (16-byte) aligned rows, which CK's shape check
  // does not cover for C. All ops share the tile's shape constraints otherwise.
  if(outChannels % 8 != 0 || inStride % 8 != 0 || wStride % 8 != 0 || outStride % 8 != 0)
    return false;
  if(op == RocmCkGemmOp::ADD_ROWSS && outChannels % 32 != 0)
    return false;
  return runIndexed(
    instance, op, true, nullptr, inStride, nullptr, wStride, nullptr, outStride, tokens, outChannels, inChannels,
    nullptr, nullptr);
}

void rocmCkGemmRun(
  int instance, RocmCkGemmOp op,
  const half* in, int inStride, const half* w, int wStride, half* out, int outStride,
  int tokens, int outChannels, int inChannels, hipStream_t stream, const RocmCkGemmEpilogueParams* params
) {
  if(op == RocmCkGemmOp::ATTN_QKV) {
    const int d = params != nullptr ? params->attn.headDim : 0;
    if(d < 8 || (d & (d - 1)) != 0)
      throw std::runtime_error("rocmCkGemmRun: ATTN_QKV needs attn.headDim a power of two, at least 8");
  }
  if(op == RocmCkGemmOp::ADD_ROWSS && (params == nullptr || params->rowSumSqOut == nullptr))
    throw std::runtime_error("rocmCkGemmRun: ADD_ROWSS needs params->rowSumSqOut");
  if(op == RocmCkGemmOp::ADD_NORMACT) {
    if(params == nullptr || params->normAct.out == nullptr || params->normAct.scale == nullptr ||
       params->normAct.bias == nullptr || params->normAct.outStride % 8 != 0)
      throw std::runtime_error("rocmCkGemmRun: ADD_NORMACT needs params->normAct (outStride a multiple of 8)");
    const int a = params->normAct.activation;
    if(a != ACTIVATION_IDENTITY && a != ACTIVATION_RELU && a != ACTIVATION_MISH && a != ACTIVATION_MISH_SCALE8 &&
       a != ACTIVATION_SILU)
      throw std::runtime_error("rocmCkGemmRun: ADD_NORMACT does not support this activation");
  }
  if(params != nullptr && params->rmsRowSumSq != nullptr && inChannels % 32 != 0)
    throw std::runtime_error("rocmCkGemmRun: rmsRowSumSq needs inChannels a multiple of 32");
  if((op == RocmCkGemmOp::SET || op == RocmCkGemmOp::ADD) && params != nullptr)
    throw std::runtime_error("rocmCkGemmRun: epilogue params are only for the custom-epilogue ops");
  if(!runIndexed(instance, op, false, in, inStride, w, wStride, out, outStride, tokens, outChannels, inChannels, stream, params))
    throw std::runtime_error("rocmCkGemmRun: instance does not support this problem");
}
