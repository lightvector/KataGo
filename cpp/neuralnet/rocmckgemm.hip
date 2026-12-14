// CK DPP GEMM instances, see rocmckgemm.h. Built as its own object only for the gfx103x archs of
// the build (CK's DPP GEMM targets RDNA2 and its headers are slow to compile), listed in
// KATAGO_ROCM_CK_GEMM_ARCHS by CMakeLists.txt.

#include "../neuralnet/rocmckgemm.h"
#include "../neuralnet/rocmgemmepilogue_device.h"

#include <algorithm>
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

// The kernels below compile to empty bodies without __gfx103__, which rocmCkGemmSupportsArch would
// still report as supported, so compiling this file for any arch where ck.hpp does not define it is
// an error. CMakeLists.txt's configure probe then disables CK GEMM for the build.
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx103__)
#error "rocmckgemm.hip compiled for an arch that the installed CK headers do not define __gfx103__ for"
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

// Arguments of the custom-epilogue kernels below: the GEMM operands, plus what the epilogues get.
struct EpilogueArgs : RocmGemmEpilogueArgs {
  const F16* w;
  const F16* in;
  int wStride;
  int inStride;
};

// The Set GEMM with one of the custom epilogues of rocmgemmepilogue_device.h. Run is CK's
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
  __builtin_trap();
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
  int tokens, int outChannels, int inChannels, hipStream_t stream, const RocmGemmEpilogueParams* params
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
    {reinterpret_cast<_Float16*>(out), outStride, outChannels, tokens, inChannels,
     params != nullptr ? params->rmsRowSumSq : nullptr, params != nullptr ? params->rmsEpsilon : 0.0f,
     params != nullptr ? params->rowSumSqOut : nullptr, params != nullptr ? params->attn : RocmGemmAttnQKVOut{},
     params != nullptr ? params->normAct : RocmGemmNormActOut{}},
    reinterpret_cast<const F16*>(w), reinterpret_cast<const F16*>(in), wStride, inStride};
  const auto [gdx, gdy, gdz] = G::CalculateGridSize(outChannels, tokens);
  if(G::CalculateHasMainKBlockLoop(inChannels))
    kernelGemmDppEpilogue<T, Epilogue, true><<<dim3(gdx, gdy, gdz), dim3(T::BS), 0, stream>>>(args);
  else
    kernelGemmDppEpilogue<T, Epilogue, false><<<dim3(gdx, gdy, gdz), dim3(T::BS), 0, stream>>>(args);
  return true;
}

template<typename T>
bool runTile(
  RocmGemmOp op, bool checkOnly, const half* in, int inStride, const half* w, int wStride, half* out, int outStride,
  int tokens, int outChannels, int inChannels, hipStream_t stream, const RocmGemmEpilogueParams* params
) {
  switch(op) {
    case RocmGemmOp::SET:
      return runGemm<ck::InMemoryDataOperationEnum::Set, T>(
        checkOnly, in, inStride, w, wStride, out, outStride, tokens, outChannels, inChannels, stream);
    case RocmGemmOp::ADD:
      return runGemm<ck::InMemoryDataOperationEnum::Add, T>(
        checkOnly, in, inStride, w, wStride, out, outStride, tokens, outChannels, inChannels, stream);
    case RocmGemmOp::ADD_ROWSS:
      return runEpilogueGemm<T, RocmGemmAddRowSumSqEpilogue<8>>(
        checkOnly, in, inStride, w, wStride, out, outStride, tokens, outChannels, inChannels, stream, params);
    case RocmGemmOp::ADD_NORMACT:
      return runEpilogueGemm<T, RocmGemmAddNormActEpilogue<8>>(
        checkOnly, in, inStride, w, wStride, out, outStride, tokens, outChannels, inChannels, stream, params);
    case RocmGemmOp::SWIGLU:
      return runEpilogueGemm<T, RocmGemmSwiGLUEpilogue<8>>(
        checkOnly, in, inStride, w, wStride, out, outStride, tokens, outChannels, inChannels, stream, params);
    case RocmGemmOp::ATTN_QKV:
      return runEpilogueGemm<T, RocmGemmAttnQKVEpilogue<8>>(
        checkOnly, in, inStride, w, wStride, out, outStride, tokens, outChannels, inChannels, stream, params);
  }
  return false;
}

bool runIndexed(
  int instance, RocmGemmOp op, bool checkOnly, const half* in, int inStride, const half* w, int wStride,
  half* out, int outStride, int tokens, int outChannels, int inChannels, hipStream_t stream,
  const RocmGemmEpilogueParams* params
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
  int instance, RocmGemmOp op, int tokens, int outChannels, int inChannels, int inStride, int wStride, int outStride
) {
  // The vectorized loads and stores need 8-element (16-byte) aligned rows, which CK's shape check
  // does not cover for C. All ops share the tile's shape constraints otherwise.
  if(outChannels % 8 != 0 || inStride % 8 != 0 || wStride % 8 != 0 || outStride % 8 != 0)
    return false;
  if(op == RocmGemmOp::ADD_ROWSS && outChannels % 32 != 0)
    return false;
  // CK's classic gridwise GEMM addresses operands with 32-bit tensor descriptors and buffer offsets,
  // including for the out-of-range rows of a partial last tile, so leave operands of 1 GB or more to
  // hipBLAS and the mma kernels. Only RDNA2 uses these kernels, and its GPUs run out of memory first.
  constexpr int64_t maxOperandBytes = (int64_t)1 << 30;
  const int64_t halfBytes = (int64_t)sizeof(half);
  if((int64_t)tokens * std::max(inStride, inChannels) * halfBytes >= maxOperandBytes ||
     (int64_t)tokens * std::max(outStride, outChannels) * halfBytes >= maxOperandBytes ||
     (int64_t)outChannels * std::max(wStride, inChannels) * halfBytes >= maxOperandBytes)
    return false;
  return runIndexed(
    instance, op, true, nullptr, inStride, nullptr, wStride, nullptr, outStride, tokens, outChannels, inChannels,
    nullptr, nullptr);
}

void rocmCkGemmRun(
  int instance, RocmGemmOp op,
  const half* in, int inStride, const half* w, int wStride, half* out, int outStride,
  int tokens, int outChannels, int inChannels, hipStream_t stream, const RocmGemmEpilogueParams* params
) {
  if(op == RocmGemmOp::ATTN_QKV) {
    const int d = params != nullptr ? params->attn.headDim : 0;
    if(d < 8 || (d & (d - 1)) != 0)
      throw std::runtime_error("rocmCkGemmRun: ATTN_QKV needs attn.headDim a power of two, at least 8");
  }
  if(op == RocmGemmOp::ADD_ROWSS && (params == nullptr || params->rowSumSqOut == nullptr))
    throw std::runtime_error("rocmCkGemmRun: ADD_ROWSS needs params->rowSumSqOut");
  if(op == RocmGemmOp::ADD_NORMACT) {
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
  if((op == RocmGemmOp::SET || op == RocmGemmOp::ADD) && params != nullptr)
    throw std::runtime_error("rocmCkGemmRun: epilogue params are only for the custom-epilogue ops");
  if(!runIndexed(instance, op, false, in, inStride, w, wStride, out, outStride, tokens, outChannels, inChannels, stream, params))
    throw std::runtime_error("rocmCkGemmRun: instance does not support this problem");
}
