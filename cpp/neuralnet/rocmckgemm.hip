// CK DPP GEMM instances, see rocmckgemm.h. Built as its own object only for the gfx103x archs of
// the build (CK's DPP GEMM targets RDNA2 and its headers are slow to compile), listed in
// KATAGO_ROCM_CK_GEMM_ARCHS by CMakeLists.txt.

#include "../neuralnet/rocmckgemm.h"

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
// measured fastest on gfx1030 for 361 to 23104 tokens and 256 to 1536 channels, with MN padding so
// that the token count (batch * board area) need not be a tile multiple. Instantiated directly as
// the gridwise GEMM that DeviceGemmDpp wraps, because DeviceGemmDpp fixes the C memory operation
// to Set, while accumulating needs Add and SwiGLU its own epilogue.
template<ck::index_t BS_, ck::index_t MB_, ck::index_t NB_, ck::index_t KB_, ck::index_t MD_, ck::index_t ND_,
         ck::index_t MW_, ck::index_t NW_, ck::index_t AC1_, ck::index_t BC1_>
struct Tile {
  static constexpr ck::index_t BS = BS_, MB = MB_, NB = NB_, KB = KB_, MD = MD_, ND = ND_;
  static constexpr ck::index_t MW = MW_, NW = NW_, AC1 = AC1_, BC1 = BC1_;
};

using Tile0 = Tile<256, 64, 64, 64, 16, 16, 1, 2, 64, 64>;
using Tile1 = Tile<128, 64, 64, 64, 32, 8, 2, 2, 32, 32>;
using Tile2 = Tile<128, 32, 64, 64, 16, 16, 1, 2, 16, 32>;
using Tile3 = Tile<128, 32, 32, 32, 32, 8, 1, 1, 32, 32>;
constexpr int NUM_INSTANCES = 4;

// As DeviceGemmDpp<F16, F16, F16, F32, Row, Col, Col, PassThrough x3, MNPadding, BS, MB, NB, KB, 8, 8,
// MD, ND, MW, NW, S<4, AC1, 1>, S<1, 0, 2>, S<1, 0, 2>, 2, 8, 8, true, S<4, BC1, 1>, S<1, 0, 2>,
// S<1, 0, 2>, 2, 8, 8, true, 4, 8> would instantiate it: C vectorized along M2 (dimension 4 of the
// per-thread C slice, 8 elements).
template<ck::InMemoryDataOperationEnum COp, typename T>
using Gridwise = ck::GridwiseGemm_ak0mak1_bk0nbk1_mn_dpp<
  T::BS, F16, F32, F16, COp, Row, Col, Col, PassThrough, PassThrough, PassThrough, MNPadding,
  T::MB, T::NB, T::KB, T::MD, T::ND, 8, 8, T::MW, T::NW,
  S<4, T::AC1, 1>, S<1, 0, 2>, S<1, 0, 2>, 2, 8, 8, false, true,
  S<4, T::BC1, 1>, S<1, 0, 2>, S<1, 0, 2>, 2, 8, 8, false, true,
  S<0, 2, 4, 1, 3, 5>, 4, 8>;

// The Set GEMM with a SwiGLU epilogue (RocmCkGemmOp::SWIGLU). Run is CK's
// GridwiseGemm_ak0mak1_bk0nbk1_mn_dpp::Run (MIT licensed) up to the end of the main loop; only the C
// store differs. Every C-vector-8 DPP op leaves each thread 8 consecutive M rows of one N column,
// 8-aligned, so with the weight rows interleaved in (linear1, gate) pairs a thread holds both
// operands of 4 consecutive FFN channels and writes their 4 outputs as one 8-byte store. This saves
// the separate SwiGLU kernel and half of the GEMM's output traffic, and rounds once instead of
// three times.
template<typename T>
struct SwiGLUGemm : Gridwise<ck::InMemoryDataOperationEnum::Set, T> {
  using Base = Gridwise<ck::InMemoryDataOperationEnum::Set, T>;

  struct Args {
    const F16* w;
    const F16* in;
    F16* out;
    int outStride;
    int outChannels;
    int tokens;
    int inChannels;
    int wStride;
    int inStride;
  };

  template<bool HasMainKBlockLoop>
  __device__ static void Run(const Args& args, void* __restrict__ p_shared) {
    using namespace ck;
    constexpr auto I0 = Number<0>{};
    constexpr auto I1 = Number<1>{};
    constexpr auto I4 = Number<4>{};
    constexpr auto I5 = Number<5>{};

    const auto a_grid_desc_ak0_m_ak1 = amd_wave_read_first_lane(Base::MakeAGridDescriptor_AK0_M_AK1(
      args.outChannels, args.inChannels, args.inChannels / Base::AK1, args.wStride));
    const auto b_grid_desc_bk0_n_bk1 = amd_wave_read_first_lane(Base::MakeBGridDescriptor_BK0_N_BK1(
      args.inChannels, args.tokens, args.inChannels / Base::BK1, args.inStride));
    // Only for the tile map: the epilogue below addresses out directly.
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
      2, 2, 8, 8, 1, 1, false, true, 1>(
        a_grid_desc_ak0_m_ak1, make_multi_index(0, m_block_data_idx_on_grid, 0), PassThrough{},
        a_block_desc_ak0_m_ak1, make_multi_index(0, 0, 0), PassThrough{});
    auto b_blockwise_copy = ThreadGroupTensorSliceTransfer_v4r1<
      ThisThreadBlock, PassThrough, PassThrough, InMemoryDataOperationEnum::Set,
      Sequence<BK0PerBlock, T::NB, BK1>, S<4, T::BC1, 1>, S<1, 0, 2>, F16, F16,
      decltype(b_grid_desc_bk0_n_bk1), decltype(b_block_desc_bk0_n_bk1), S<1, 0, 2>, Sequence<1, 0, 2>,
      2, 2, 8, 8, 1, 1, false, true, 1>(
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

    constexpr auto c_thread_desc = blockwise_gemm.GetCThreadDescriptor_M0_N0_M1_N1_M2_N2();
    static_assert(c_thread_desc.GetLength(I4) == 8 && c_thread_desc.GetLength(I5) == 1,
                  "the SwiGLU epilogue needs 8 consecutive M per thread");
    static_for<0, c_thread_desc.GetLength(I0), 1>{}([&](auto m0) {
      static_for<0, c_thread_desc.GetLength(I1), 1>{}([&](auto n0) {
        const auto origin = blockwise_gemm.CalculateCThreadOriginDataIndex(m0, n0);
        const index_t m = m_block_data_idx_on_grid + origin[I0];
        const index_t n = n_block_data_idx_on_grid + origin[I1];
        if(m < args.outChannels && n < args.tokens) {
          _Float16 r[4];
          static_for<0, 4, 1>{}([&](auto j) {
            const float a = c_thread_buf[Number<c_thread_desc.CalculateOffset(make_tuple(m0, n0, 0, 0, 2 * j, 0))>{}];
            const float b = c_thread_buf[Number<c_thread_desc.CalculateOffset(make_tuple(m0, n0, 0, 0, 2 * j + 1, 0))>{}];
            r[j] = (_Float16)(a / (1.0f + __expf(-a)) * b);
          });
          *reinterpret_cast<uint2*>(args.out + (size_t)n * args.outStride + m / 2) = *reinterpret_cast<const uint2*>(r);
        }
      });
    });
  }
};

template<typename T, bool HasMainKBlockLoop>
__global__ void __launch_bounds__(T::BS) kernelGemmDppSwiGLU(const typename SwiGLUGemm<T>::Args args) {
#if defined(__gfx103__)
  __shared__ char p_shared[SwiGLUGemm<T>::Base::GetSharedMemoryNumberOfByte()];
  SwiGLUGemm<T>::template Run<HasMainKBlockLoop>(args, p_shared);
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

template<typename T>
bool runSwiGLU(
  bool checkOnly, const half* in, int inStride, const half* w, int wStride, half* out, int outStride,
  int tokens, int outChannels, int inChannels, hipStream_t stream
) {
  using G = typename SwiGLUGemm<T>::Base;
  // The C stride only matters to the Set kernel's store, which the SwiGLU epilogue replaces.
  const typename G::Argument arg(
    reinterpret_cast<const F16*>(w), reinterpret_cast<const F16*>(in), nullptr,
    outChannels, tokens, inChannels, wStride, inStride, outChannels);
  if(!G::CheckValidity(arg))
    return false;
  if(checkOnly)
    return true;
  const typename SwiGLUGemm<T>::Args args{
    reinterpret_cast<const F16*>(w), reinterpret_cast<const F16*>(in), reinterpret_cast<F16*>(out),
    outStride, outChannels, tokens, inChannels, wStride, inStride};
  const auto [gdx, gdy, gdz] = G::CalculateGridSize(outChannels, tokens);
  if(G::CalculateHasMainKBlockLoop(inChannels))
    kernelGemmDppSwiGLU<T, true><<<dim3(gdx, gdy, gdz), dim3(T::BS), 0, stream>>>(args);
  else
    kernelGemmDppSwiGLU<T, false><<<dim3(gdx, gdy, gdz), dim3(T::BS), 0, stream>>>(args);
  return true;
}

template<typename T>
bool runTile(
  RocmCkGemmOp op, bool checkOnly, const half* in, int inStride, const half* w, int wStride, half* out, int outStride,
  int tokens, int outChannels, int inChannels, hipStream_t stream
) {
  switch(op) {
    case RocmCkGemmOp::SET:
      return runGemm<ck::InMemoryDataOperationEnum::Set, T>(
        checkOnly, in, inStride, w, wStride, out, outStride, tokens, outChannels, inChannels, stream);
    case RocmCkGemmOp::ADD:
      return runGemm<ck::InMemoryDataOperationEnum::Add, T>(
        checkOnly, in, inStride, w, wStride, out, outStride, tokens, outChannels, inChannels, stream);
    case RocmCkGemmOp::SWIGLU:
      return runSwiGLU<T>(checkOnly, in, inStride, w, wStride, out, outStride, tokens, outChannels, inChannels, stream);
  }
  return false;
}

bool runIndexed(
  int instance, RocmCkGemmOp op, bool checkOnly, const half* in, int inStride, const half* w, int wStride,
  half* out, int outStride, int tokens, int outChannels, int inChannels, hipStream_t stream
) {
  switch(instance) {
    case 0: return runTile<Tile0>(op, checkOnly, in, inStride, w, wStride, out, outStride, tokens, outChannels, inChannels, stream);
    case 1: return runTile<Tile1>(op, checkOnly, in, inStride, w, wStride, out, outStride, tokens, outChannels, inChannels, stream);
    case 2: return runTile<Tile2>(op, checkOnly, in, inStride, w, wStride, out, outStride, tokens, outChannels, inChannels, stream);
    case 3: return runTile<Tile3>(op, checkOnly, in, inStride, w, wStride, out, outStride, tokens, outChannels, inChannels, stream);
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
  return runIndexed(
    instance, op, true, nullptr, inStride, nullptr, wStride, nullptr, outStride, tokens, outChannels, inChannels, nullptr);
}

void rocmCkGemmRun(
  int instance, RocmCkGemmOp op,
  const half* in, int inStride, const half* w, int wStride, half* out, int outStride,
  int tokens, int outChannels, int inChannels, hipStream_t stream
) {
  if(!runIndexed(instance, op, false, in, inStride, w, wStride, out, outStride, tokens, outChannels, inChannels, stream))
    throw std::runtime_error("rocmCkGemmRun: instance does not support this problem");
}
