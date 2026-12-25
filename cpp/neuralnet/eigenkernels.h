#ifndef NEURALNET_EIGENKERNELS_H_
#define NEURALNET_EIGENKERNELS_H_

/**
 * Vectorized kernels for the Eigen (CPU) backend.
 *
 * These are written on top of Eigen's own packet primitives rather than raw intrinsics, so they compile to
 * SSE, AVX2+FMA, AVX512, NEON, or plain scalar code depending only on how Eigen itself is being compiled.
 *
 * Throughout, matrices and images are dense with channels contiguous, i.e. a "row" is one spatial position (or one
 * batch element, or one winograd tile) and consists of all of its channels next to each other in memory.
 */

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <new>
#include <vector>

#include <Eigen/Core>

// The fast vectorized exp below needs Eigen 3.4. Older versions use Eigen's own exp, which is correct but
// slower, so nets that use SiLU, Mish or attention run a few percent slower.
#if !EIGEN_VERSION_AT_LEAST(3,4,0)
#pragma message("KataGo: Eigen is older than 3.4. The Eigen backend works, but nets that use SiLU, Mish or attention run a few percent slower than with Eigen 3.4 or newer.")
#endif

#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace EigenKernels {

typedef Eigen::internal::packet_traits<float>::type Packet;
static constexpr int PACKET_SIZE = Eigen::internal::packet_traits<float>::size;

using Eigen::internal::pset1;
using Eigen::internal::ploadu;
using Eigen::internal::pstoreu;
using Eigen::internal::padd;
using Eigen::internal::psub;
using Eigen::internal::pmul;
using Eigen::internal::pdiv;
using Eigen::internal::pmin;
using Eigen::internal::pmax;
using Eigen::internal::pmadd;
using Eigen::internal::pexp;

static inline size_t roundUpTo(size_t x, size_t multiple) {
  return (x + multiple - 1) / multiple * multiple;
}

// Run f with Packet for as many whole packets as fit in [0,n), then with plain float for whatever is left over.
// f takes a dummy value whose type is the packet type to use, and the index to start at.
template <typename F>
static EIGEN_STRONG_INLINE void forEachPacket(int n, F&& f) {
  int i = 0;
  for(; i + PACKET_SIZE <= n; i += PACKET_SIZE)
    f(Packet(), i);
  for(; i < n; i++)
    f(float(), i);
}

// Aligned memory ------------------------------------------------------------------------------------------------------

// Uninitialized float buffer aligned to a cache line.
struct AlignedBuffer {
  static constexpr size_t CACHE_LINE = 64;
  static constexpr size_t HUGE_PAGE = (size_t)2 << 20;

  static float* allocate(size_t numFloats) {
    return (float*)::operator new(std::max(numFloats,(size_t)1) * sizeof(float), std::align_val_t(CACHE_LINE));
  }
  static void release(float* buf) noexcept {
    ::operator delete((void*)buf, std::align_val_t(CACHE_LINE));
  }

  AlignedBuffer()
    : buf(NULL), numFloats(0), alignment(CACHE_LINE)
  {}
  explicit AlignedBuffer(size_t n)
    : buf(NULL), numFloats(n), alignment(CACHE_LINE)
  {
    const size_t bytes = std::max(n,(size_t)1) * sizeof(float);
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    // Transformed weights are big and get streamed through once per evaluation, where 4K pages cost a lot of TLB misses.
    if(bytes >= HUGE_PAGE)
      alignment = HUGE_PAGE;
#endif
    buf = (float*)::operator new(bytes, std::align_val_t(alignment));
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    // Purely a hint, harmless if it fails.
    if(alignment == HUGE_PAGE)
      (void)madvise((void*)buf, bytes / HUGE_PAGE * HUGE_PAGE, MADV_HUGEPAGE);
#endif
  }
  ~AlignedBuffer() {
    if(buf != NULL)
      ::operator delete((void*)buf, std::align_val_t(alignment));
  }
  AlignedBuffer(AlignedBuffer&& other) noexcept
    : buf(other.buf), numFloats(other.numFloats), alignment(other.alignment)
  {
    other.buf = NULL;
    other.numFloats = 0;
  }
  AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
    std::swap(buf,other.buf);
    std::swap(numFloats,other.numFloats);
    std::swap(alignment,other.alignment);
    return *this;
  }
  AlignedBuffer(const AlignedBuffer&) = delete;
  AlignedBuffer& operator=(const AlignedBuffer&) = delete;

  float* data() { return buf; }
  const float* data() const { return buf; }
  size_t size() const { return numFloats; }

private:
  float* buf;
  size_t numFloats;
  size_t alignment;
};

// Matrix multiplication -----------------------------------------------------------------------------------------------
//
// Computes out[row][oc] = sum_ic in[row][ic] * weights[ic][oc].
//
// Eigen's own product repacks both operands on every call. Here the weights are fixed, so they get packed once up front
// into panels of GEMM_NR output channels, and the input rows need no packing at all since the kernel only broadcasts
// single floats from them.

// Number of output channels and max number of rows that the innermost kernel handles at once.
static constexpr int GEMM_NR = 2 * PACKET_SIZE;
static constexpr int GEMM_MR =
  EIGEN_ARCH_DEFAULT_NUMBER_OF_REGISTERS >= 32 ? 8 :
  EIGEN_ARCH_DEFAULT_NUMBER_OF_REGISTERS >= 16 ? 6 :
  2;
// Max number of input channels to handle in one pass, so that a panel stays within L1 cache.
static constexpr int GEMM_MAX_KC = 256;

static inline int gemmBlockSize(int inChannels) {
  const int numBlocks = std::max(1, (inChannels + GEMM_MAX_KC - 1) / GEMM_MAX_KC);
  return std::max(1, (inChannels + numBlocks - 1) / numBlocks);
}

static inline size_t gemmPackedSize(int inChannels, int outChannels) {
  return (size_t)inChannels * roundUpTo(outChannels,GEMM_NR);
}

// getWeight(ic,oc) returns the weight.
template <typename F>
static void gemmPack(int inChannels, int outChannels, float* packed, F&& getWeight) {
  const int blockSize = gemmBlockSize(inChannels);
  for(int icStart = 0; icStart < inChannels; icStart += blockSize) {
    const int icEnd = std::min(icStart + blockSize, inChannels);
    for(int ocStart = 0; ocStart < outChannels; ocStart += GEMM_NR) {
      for(int ic = icStart; ic < icEnd; ic++) {
        for(int r = 0; r < GEMM_NR; r++)
          *(packed++) = ocStart + r < outChannels ? getWeight(ic, ocStart + r) : 0.0f;
      }
    }
  }
}

// Manually unrolled, since compilers can't be relied on to keep an array of packets in registers.
#define EIGENKERNELS_FOR_EACH_ROW(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7)

template <int MR, bool ACCUMULATE>
static void gemmKernel(
  int kc,
  const float* EIGEN_RESTRICT in, ptrdiff_t inStride,
  const float* EIGEN_RESTRICT panel,
  float* EIGEN_RESTRICT out, ptrdiff_t outStride,
  const char* prefetch, ptrdiff_t prefetchStep
) {
  static_assert(MR >= 1 && MR <= 8, "");
#define EIGENKERNELS_INIT(i) \
  const float* EIGEN_RESTRICT in##i = in + std::min(i,MR-1) * inStride; \
  Packet a##i = pset1<Packet>(0.0f); \
  Packet b##i = a##i;
#define EIGENKERNELS_STEP(i) \
  if constexpr(MR > i) { \
    const Packet x = pset1<Packet>(in##i[k]); \
    a##i = pmadd(x,w0,a##i); \
    b##i = pmadd(x,w1,b##i); \
  }
#define EIGENKERNELS_FINISH(i) \
  if constexpr(MR > i) { \
    float* o = out + i * outStride; \
    if constexpr(ACCUMULATE) { \
      a##i = padd(a##i,ploadu<Packet>(o)); \
      b##i = padd(b##i,ploadu<Packet>(o+PACKET_SIZE)); \
    } \
    pstoreu(o,a##i); \
    pstoreu(o+PACKET_SIZE,b##i); \
  } \
  else { \
    (void)in##i; (void)a##i; (void)b##i; \
  }

  EIGENKERNELS_FOR_EACH_ROW(EIGENKERNELS_INIT)
  for(int k = 0; k < kc; k++) {
    const Packet w0 = ploadu<Packet>(panel);
    const Packet w1 = ploadu<Packet>(panel+PACKET_SIZE);
    EIGENKERNELS_FOR_EACH_ROW(EIGENKERNELS_STEP)
    Eigen::internal::prefetch(prefetch);
    prefetch += prefetchStep;
    panel += GEMM_NR;
  }
  EIGENKERNELS_FOR_EACH_ROW(EIGENKERNELS_FINISH)

#undef EIGENKERNELS_INIT
#undef EIGENKERNELS_STEP
#undef EIGENKERNELS_FINISH
}

typedef void (*GemmKernelFunc)(int, const float*, ptrdiff_t, const float*, float*, ptrdiff_t, const char*, ptrdiff_t);

template <bool ACCUMULATE>
static inline GemmKernelFunc getGemmKernel(int mr) {
  switch(mr) {
  case 1: return gemmKernel<1,ACCUMULATE>;
  case 2: return gemmKernel<2,ACCUMULATE>;
  case 3: return gemmKernel<std::min(3,GEMM_MR),ACCUMULATE>;
  case 4: return gemmKernel<std::min(4,GEMM_MR),ACCUMULATE>;
  case 5: return gemmKernel<std::min(5,GEMM_MR),ACCUMULATE>;
  case 6: return gemmKernel<std::min(6,GEMM_MR),ACCUMULATE>;
  case 7: return gemmKernel<std::min(7,GEMM_MR),ACCUMULATE>;
  default: return gemmKernel<std::min(8,GEMM_MR),ACCUMULATE>;
  }
}

// Multiply all the rows by a single packed panel, writing numChannels (<= GEMM_NR) channels of output.
static inline void gemmPanel(
  int numRows, int kc,
  const float* in, ptrdiff_t inStride,
  const float* panel, int numChannels,
  float* out, ptrdiff_t outStride,
  bool accumulate
) {
  // Split rows evenly, which avoids ending with a kernel that has too few rows to be efficient.
  const int numGroups = (numRows + GEMM_MR - 1) / GEMM_MR;
  // Spread fetching the next panel over the whole time spent on this one, since otherwise we stall waiting on memory.
  const ptrdiff_t panelBytes = (ptrdiff_t)kc * GEMM_NR * sizeof(float);
  const ptrdiff_t prefetchStep = ((ptrdiff_t)GEMM_NR * sizeof(float) + numGroups - 1) / numGroups;
  int rowStart = 0;
  for(int g = 0; g < numGroups; g++) {
    const char* prefetch = (const char*)panel + panelBytes + (ptrdiff_t)g * kc * prefetchStep;
    const int rowEnd = (int)((int64_t)numRows * (g+1) / numGroups);
    const int mr = rowEnd - rowStart;
    const float* groupIn = in + rowStart * inStride;
    float* groupOut = out + rowStart * outStride;
    if(numChannels == GEMM_NR) {
      GemmKernelFunc kernel = accumulate ? getGemmKernel<true>(mr) : getGemmKernel<false>(mr);
      kernel(kc, groupIn, inStride, panel, groupOut, outStride, prefetch, prefetchStep);
    }
    else {
      float tmp[GEMM_MR * GEMM_NR];
      getGemmKernel<false>(mr)(kc, groupIn, inStride, panel, tmp, GEMM_NR, prefetch, prefetchStep);
      for(int i = 0; i < mr; i++) {
        for(int c = 0; c < numChannels; c++)
          groupOut[i*outStride+c] = tmp[i*GEMM_NR+c] + (accumulate ? groupOut[i*outStride+c] : 0.0f);
      }
    }
    rowStart = rowEnd;
  }
}

static inline void gemm(
  int numRows, int inChannels, int outChannels,
  const float* in, ptrdiff_t inStride,
  const float* packed,
  float* out, ptrdiff_t outStride,
  bool accumulate
) {
  const int blockSize = gemmBlockSize(inChannels);
  for(int icStart = 0; icStart < inChannels; icStart += blockSize) {
    const int kc = std::min(blockSize, inChannels - icStart);
    for(int ocStart = 0; ocStart < outChannels; ocStart += GEMM_NR) {
      gemmPanel(
        numRows, kc,
        in + icStart, inStride,
        packed, std::min(GEMM_NR, outChannels - ocStart),
        out + ocStart, outStride,
        accumulate || icStart > 0
      );
      packed += (size_t)kc * GEMM_NR;
    }
  }
}

// Versions of gemmPack for packing a matrix that is recomputed every time, where packing speed matters.
// Pack weights[ic][oc] = src[ic*stride+oc]
static inline void gemmPackRows(int inChannels, int outChannels, float* packed, const float* src, ptrdiff_t stride) {
  const int blockSize = gemmBlockSize(inChannels);
  for(int icStart = 0; icStart < inChannels; icStart += blockSize) {
    const int icEnd = std::min(icStart + blockSize, inChannels);
    for(int ocStart = 0; ocStart < outChannels; ocStart += GEMM_NR) {
      const int numChannels = std::min(GEMM_NR, outChannels - ocStart);
      for(int ic = icStart; ic < icEnd; ic++) {
        const float* s = src + ic * stride + ocStart;
        if(numChannels == GEMM_NR)
          std::memcpy(packed, s, GEMM_NR * sizeof(float));
        else {
          std::fill(packed, packed + GEMM_NR, 0.0f);
          std::copy(s, s + numChannels, packed);
        }
        packed += GEMM_NR;
      }
    }
  }
}
// Pack weights[ic][oc] = src[oc*stride+ic]
static inline void gemmPackTransposed(int inChannels, int outChannels, float* packed, const float* src, ptrdiff_t stride) {
  const int blockSize = gemmBlockSize(inChannels);
  for(int icStart = 0; icStart < inChannels; icStart += blockSize) {
    const int kc = std::min(blockSize, inChannels - icStart);
    for(int ocStart = 0; ocStart < outChannels; ocStart += GEMM_NR) {
      for(int r = 0; r < GEMM_NR; r++) {
        if(ocStart + r < outChannels) {
          const float* s = src + (ocStart + r) * stride + icStart;
          for(int k = 0; k < kc; k++)
            packed[k * GEMM_NR + r] = s[k];
        }
        else {
          for(int k = 0; k < kc; k++)
            packed[k * GEMM_NR + r] = 0.0f;
        }
      }
      packed += (size_t)kc * GEMM_NR;
    }
  }
}

// A fixed weight matrix.
struct PackedMatrix {
  int inChannels;
  int outChannels;
  AlignedBuffer packed;

  PackedMatrix()
    : inChannels(0), outChannels(0), packed()
  {}
  template <typename F>
  PackedMatrix(int inC, int outC, F&& getWeight)
    : inChannels(inC), outChannels(outC), packed(gemmPackedSize(inC,outC))
  {
    gemmPack(inC,outC,packed.data(),getWeight);
  }

  void apply(int numRows, const float* in, float* out, bool accumulate) const {
    gemm(numRows, inChannels, outChannels, in, inChannels, packed.data(), out, outChannels, accumulate);
  }
};

// Winograd ------------------------------------------------------------------------------------------------------------
//
// F(4x4,3x3) and F(2x2,5x5), which share the same 6x6 input tiles and the same input transform.

static constexpr int WINO_TILE = 6;
static constexpr int WINO_TILE_SQ = WINO_TILE * WINO_TILE;

template <typename P>
static EIGEN_STRONG_INLINE void winogradInput1D(
  const P& z0, const P& z1, const P& z2, const P& z3, const P& z4, const P& z5,
  P& t0, P& t1, P& t2, P& t3, P& t4, P& t5
) {
  const P c4 = pset1<P>(4.0f);
  const P cm4 = pset1<P>(-4.0f);
  const P cm5 = pset1<P>(-5.0f);
  const P a = pmadd(cm4,z2,z4);
  const P b = pmadd(cm4,z1,z3);
  const P c = psub(z4,z2);
  const P d = psub(z3,z1);
  const P d2 = padd(d,d);
  t0 = pmadd(c4,z0,pmadd(cm5,z2,z4));
  t1 = padd(a,b);
  t2 = psub(a,b);
  t3 = padd(c,d2);
  t4 = psub(c,d2);
  t5 = pmadd(c4,z1,pmadd(cm5,z3,z5));
}

// src is one pointer per position of the tile, reading channels starting at c.
// dst is written with each of the 36 transformed elements separated by dstStride.
template <typename P>
static EIGEN_STRONG_INLINE void winogradInputTile(const float* const* src, float* dst, ptrdiff_t dstStride, int c) {
  P tmp[WINO_TILE_SQ];
  for(int y = 0; y < WINO_TILE; y++) {
    const float* const* s = src + y * WINO_TILE;
    P* t = tmp + y * WINO_TILE;
    winogradInput1D<P>(
      ploadu<P>(s[0]+c), ploadu<P>(s[1]+c), ploadu<P>(s[2]+c), ploadu<P>(s[3]+c), ploadu<P>(s[4]+c), ploadu<P>(s[5]+c),
      t[0], t[1], t[2], t[3], t[4], t[5]
    );
  }
  for(int x = 0; x < WINO_TILE; x++) {
    P t0, t1, t2, t3, t4, t5;
    winogradInput1D<P>(tmp[x], tmp[6+x], tmp[12+x], tmp[18+x], tmp[24+x], tmp[30+x], t0, t1, t2, t3, t4, t5);
    float* d = dst + x * dstStride + c;
    pstoreu(d, t0);
    pstoreu(d +  6*dstStride, t1);
    pstoreu(d + 12*dstStride, t2);
    pstoreu(d + 18*dstStride, t3);
    pstoreu(d + 24*dstStride, t4);
    pstoreu(d + 30*dstStride, t5);
  }
}

// CONV_SIZE 3 gives 4 outputs, CONV_SIZE 5 gives 2 outputs.
template <typename P, int CONV_SIZE>
static EIGEN_STRONG_INLINE void winogradOutput1D(
  const P& z0, const P& z1, const P& z2, const P& z3, const P& z4, const P& z5,
  P* t, int tStride
) {
  const P a = padd(z1,z2);
  const P b = psub(z1,z2);
  const P c = padd(z3,z4);
  const P d = psub(z3,z4);
  t[0] = padd(padd(z0,a),c);
  if constexpr(CONV_SIZE == 5) {
    t[tStride] = padd(pmadd(pset1<P>(2.0f),d,b),z5);
  }
  else {
    t[tStride] = pmadd(pset1<P>(2.0f),d,b);
    t[2*tStride] = pmadd(pset1<P>(4.0f),c,a);
    t[3*tStride] = padd(pmadd(pset1<P>(8.0f),d,b),z5);
  }
}

// dst is one pointer per position of the output tile, or NULL for positions that are out of bounds.
template <typename P, int CONV_SIZE, bool ACCUMULATE>
static EIGEN_STRONG_INLINE void winogradOutputTile(const float* src, ptrdiff_t srcStride, float* const* dst, int c) {
  constexpr int OUT_TILE = WINO_TILE + 1 - CONV_SIZE;
  P tmp[OUT_TILE * WINO_TILE];
  for(int x = 0; x < WINO_TILE; x++) {
    const float* s = src + x * srcStride + c;
    winogradOutput1D<P,CONV_SIZE>(
      ploadu<P>(s), ploadu<P>(s+6*srcStride), ploadu<P>(s+12*srcStride),
      ploadu<P>(s+18*srcStride), ploadu<P>(s+24*srcStride), ploadu<P>(s+30*srcStride),
      tmp + x, WINO_TILE
    );
  }
  for(int y = 0; y < OUT_TILE; y++) {
    P t[OUT_TILE];
    const P* s = tmp + y * WINO_TILE;
    winogradOutput1D<P,CONV_SIZE>(s[0], s[1], s[2], s[3], s[4], s[5], t, 1);
    for(int x = 0; x < OUT_TILE; x++) {
      float* d = dst[y*OUT_TILE+x];
      if(d != NULL)
        pstoreu(d+c, ACCUMULATE ? padd(ploadu<P>(d+c),t[x]) : t[x]);
    }
  }
}

// Activations ---------------------------------------------------------------------------------------------------------

// Relative error about 2e-7, and around half the cost of Eigen's pexp, which handles the full range of floats.
// x gets clamped to [-87,88].
template <typename P>
static EIGEN_STRONG_INLINE P fastExp(const P& x) {
  return pexp(x);
}
#if EIGEN_VERSION_AT_LEAST(3,4,0) && defined(EIGEN_VECTORIZE)
#if defined(__GNUC__) && !defined(__clang__)
// GCC warns that the alignment of packet types doesn't carry over to template arguments, which is harmless here.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wignored-attributes"
#endif
template <>
EIGEN_STRONG_INLINE Packet fastExp<Packet>(const Packet& xOrig) {
  typedef Eigen::internal::unpacket_traits<Packet>::integer_packet PacketI;
  const Packet x = pmax(pmin(xOrig,pset1<Packet>(88.0f)),pset1<Packet>(-87.0f));
  // Adding 1.5*2^23 rounds to integer and leaves that integer in the low bits. Also add the exponent bias.
  const Packet magic = pset1<Packet>(12582912.0f + 127.0f);
  const Packet t = pmadd(x,pset1<Packet>(1.44269504f),magic);
  const Packet n = psub(t,magic);
  const PacketI bits = Eigen::internal::plogical_shift_left<23>(Eigen::internal::preinterpret<PacketI,Packet>(t));
  const Packet pow2n = Eigen::internal::preinterpret<Packet,PacketI>(bits);
  const Packet r = pmadd(n,pset1<Packet>(2.12194440e-4f),pmadd(n,pset1<Packet>(-0.693359375f),x));
  Packet y = pset1<Packet>(8.290311661e-03f);
  y = pmadd(y,r,pset1<Packet>(4.189793079e-02f));
  y = pmadd(y,r,pset1<Packet>(1.666763624e-01f));
  y = pmadd(y,r,pset1<Packet>(4.999914952e-01f));
  y = pmadd(y,r,pset1<Packet>(9.999997072e-01f));
  y = pmadd(y,r,pset1<Packet>(1.0f));
  return pmul(y,pow2n);
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
#endif

struct ActIdentity {
  template <typename P> static EIGEN_STRONG_INLINE P apply(const P& x) { return x; }
};
struct ActRelu {
  template <typename P> static EIGEN_STRONG_INLINE P apply(const P& x) { return pmax(x,pset1<P>(0.0f)); }
};
struct ActMish {
  // x * tanh(log(1+e^x)), and tanh(log(1+e^x)) simplifies to ((1+e^x)^2-1) / ((1+e^x)^2+1).
  // Written in terms of y = (1+e^x)^2-1 = e^x(e^x+2) so as to not lose precision for negative x.
  template <typename P> static EIGEN_STRONG_INLINE P apply(const P& x) {
    const P two = pset1<P>(2.0f);
    const P e = fastExp(pmin(x,pset1<P>(20.0f)));
    const P y = pmul(e,padd(e,two));
    // Divide before multiplying by x, since x*y overflows for very large x.
    return pmul(x,pdiv(y,padd(y,two)));
  }
};
struct ActSilu {
  template <typename P> static EIGEN_STRONG_INLINE P apply(const P& x) {
    return pdiv(x,padd(pset1<P>(1.0f),fastExp(psub(pset1<P>(0.0f),x))));
  }
};

// out = act(in * scale + bias), for a single row
template <typename ACT>
static inline void scaleBiasActivateRow(int numChannels, const float* in, const float* scale, const float* bias, float* out) {
  forEachPacket(numChannels, [&](auto p, int c) {
    typedef decltype(p) P;
    pstoreu(out+c, ACT::template apply<P>(pmadd(ploadu<P>(in+c),ploadu<P>(scale+c),ploadu<P>(bias+c))));
  });
}

// Normalization and attention -----------------------------------------------------------------------------------------

static inline float sumOfSquares(int n, const float* x) {
  Packet s0 = pset1<Packet>(0.0f);
  Packet s1 = s0;
  int i = 0;
  for(; i + 2*PACKET_SIZE <= n; i += 2*PACKET_SIZE) {
    const Packet x0 = ploadu<Packet>(x+i);
    const Packet x1 = ploadu<Packet>(x+i+PACKET_SIZE);
    s0 = pmadd(x0,x0,s0);
    s1 = pmadd(x1,x1,s1);
  }
  float sum = Eigen::internal::predux(padd(s0,s1));
  for(; i < n; i++)
    sum += x[i] * x[i];
  return sum;
}

// out = act(in * mult * scale + bias), for a single row
template <typename ACT>
static inline void multScaleBiasActivateRow(int numChannels, const float* in, float mult, const float* scale, const float* bias, float* out) {
  forEachPacket(numChannels, [&](auto p, int c) {
    typedef decltype(p) P;
    const P x = pmul(ploadu<P>(in+c),pset1<P>(mult));
    pstoreu(out+c, ACT::template apply<P>(pmadd(x,ploadu<P>(scale+c),ploadu<P>(bias+c))));
  });
}

// out = in * mult * scale, for a single row
static inline void multScaleRow(int numChannels, const float* in, float mult, const float* scale, float* out) {
  forEachPacket(numChannels, [&](auto p, int c) {
    typedef decltype(p) P;
    pstoreu(out+c, pmul(pmul(ploadu<P>(in+c),pset1<P>(mult)),ploadu<P>(scale+c)));
  });
}

// Rotate each pair (x[i], x[numPairs+i])
static inline void rotatePairs(int numPairs, float* x, const float* cosTable, const float* sinTable) {
  forEachPacket(numPairs, [&](auto p, int i) {
    typedef decltype(p) P;
    const P x0 = ploadu<P>(x+i);
    const P x1 = ploadu<P>(x+numPairs+i);
    const P cosVal = ploadu<P>(cosTable+i);
    const P sinVal = ploadu<P>(sinTable+i);
    pstoreu(x+i, psub(pmul(x0,cosVal),pmul(x1,sinVal)));
    pstoreu(x+numPairs+i, pmadd(x0,sinVal,pmul(x1,cosVal)));
  });
}

// Inplace softmax(scores * scale) over the entries where mask is 1, with 0 for the entries where mask is 0.
// maskBias should be 0 where the mask is 1 and hugely negative where the mask is 0.
// n must be a multiple of PACKET_SIZE, pad with mask 0.
static inline void maskedSoftmaxRow(int n, float* scores, float scale, const float* mask, const float* maskBias) {
  Packet maxVal = pset1<Packet>(-1e30f);
  for(int i = 0; i < n; i += PACKET_SIZE)
    maxVal = pmax(maxVal, padd(ploadu<Packet>(scores+i),ploadu<Packet>(maskBias+i)));
  const Packet maxAll = pset1<Packet>(Eigen::internal::predux_max(maxVal));
  const Packet scaleVal = pset1<Packet>(scale);
  const Packet zero = pset1<Packet>(0.0f);
  Packet sum = zero;
  for(int i = 0; i < n; i += PACKET_SIZE) {
    // The exponent is already <= 0 except for masked-out entries, whose scores can exceed the max. Clamping it keeps
    // their exp finite, so multiplying by the 0 mask gives 0 rather than NaN when fastExp is an unclamped exp.
    // pmin follows std::min and returns its first argument if that is NaN, so NaN scores still propagate.
    const Packet arg = pmin(pmul(psub(ploadu<Packet>(scores+i),maxAll),scaleVal),zero);
    const Packet e = pmul(fastExp(arg),ploadu<Packet>(mask+i));
    pstoreu(scores+i, e);
    sum = padd(sum,e);
  }
  const Packet invSum = pset1<Packet>(1.0f / Eigen::internal::predux(sum));
  for(int i = 0; i < n; i += PACKET_SIZE)
    pstoreu(scores+i, pmul(ploadu<Packet>(scores+i),invSum));
}

// a = silu(a) * gate
static inline void siluGate(size_t n, float* a, const float* gate) {
  size_t i = 0;
  for(; i + PACKET_SIZE <= n; i += PACKET_SIZE)
    pstoreu(a+i, pmul(ActSilu::apply<Packet>(ploadu<Packet>(a+i)),ploadu<Packet>(gate+i)));
  for(; i < n; i++)
    a[i] = ActSilu::apply<float>(a[i]) * gate[i];
}

}

#endif // NEURALNET_EIGENKERNELS_H_
