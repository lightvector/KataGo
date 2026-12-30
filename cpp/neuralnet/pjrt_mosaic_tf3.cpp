#ifdef USE_PJRT_BACKEND

#include "../neuralnet/pjrt_mosaic_tf3.h"

#ifdef __linux__
#include <sched.h>
#endif
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif
#include <zlib.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "../core/global.h"
#include "../core/logger.h"
#include "../core/test.h"
#include "../game/board.h"
#include "../game/boardhistory.h"
#include "../game/rules.h"
#include "../neuralnet/activations.h"
#include "../neuralnet/desc.h"
#include "../neuralnet/nninputs.h"
#include "../neuralnet/pjrt_mosaic_tf3_templates.h"

namespace NeuralNet {

namespace {

constexpr int kNumOuter = 11;
constexpr int kNumInnerPer = 3;
constexpr int kNumLayers = 33;
constexpr int kCIn = 384;
constexpr int kCOut = 768;
constexpr int kHeads = 12;
constexpr int kHeadDim = 32;
constexpr int kHalfDim = 16;
constexpr int kCFfn = 1152;
constexpr int kC0Ffn = 512;
constexpr int kC1Ffn = 640;
constexpr int kNQkv = 1152;
constexpr int kNWgu = 2304;
constexpr int kSReal = 361;
constexpr int kSPad = 384;
constexpr float kRmsEps = 1.0e-6f;
constexpr float kScale11B = 0.17677669529663689f;        // 1 / sqrt(32)
constexpr float kLog2eScale = 0.25503486655972706f;      // log2(e) / sqrt(32)
constexpr size_t kMaxQbinEntries = 8;
constexpr uint32_t kQbinMagic = 0x4D514231u;             // "MQB1"
constexpr uint32_t kQbinSchemaVer = 3u;
// Keep >= 3072 so step = max(1, nValidTok / kCalibMaxTok) stays 1 on CleanCalib64 (~4,805 valid tokens).
constexpr int kCalibMaxTok = 3072;

uint64_t getCurrentPidU64() {
#ifdef _WIN32
  return static_cast<uint64_t>(_getpid());
#else
  return static_cast<uint64_t>(getpid());
#endif
}

// Deterministic cross-toolchain SplitMix64 RNG (identical across libstdc++/libc++)
struct SplitMix64 {
  uint64_t state;
  explicit SplitMix64(uint64_t seed) : state(seed) {}
  uint64_t nextU64() {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }
  int nextInt(int lo, int hiExclusive) {
    if(hiExclusive <= lo) return lo;
    uint64_t span = static_cast<uint64_t>(hiExclusive - lo);
    return lo + static_cast<int>(nextU64() % span);
  }
  float nextSign() {
    return (nextU64() & 1ULL) ? 1.0f : -1.0f;
  }
};

// IEEE-754 bit-level non-finite checks (immune to -ffast-math)
bool isNonFiniteF32Bits(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  return (u & 0x7F800000u) == 0x7F800000u;
}

bool isNonFiniteF64Bits(double d) {
  uint64_t u = 0;
  std::memcpy(&u, &d, sizeof(u));
  return (u & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL;
}

bool isNonFiniteBf16Bits(uint16_t b) {
  return (b & 0x7F80u) == 0x7F80u;
}

bool hasAnyNonFiniteF32(const float* p, size_t n) {
  for(size_t i = 0; i < n; ++i) {
    if(isNonFiniteF32Bits(p[i])) return true;
  }
  return false;
}

bool hasAnyNonFiniteBf16(const uint16_t* p, size_t n) {
  for(size_t i = 0; i < n; ++i) {
    if(isNonFiniteBf16Bits(p[i])) return true;
  }
  return false;
}

float bf16ToFloat32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

// Deterministic IEEE-754 round-to-nearest-even (matches TPU jnp.round, independent of fesetround)
float roundToEvenF32(float x) {
  if(isNonFiniteF32Bits(x) || std::fabs(x) >= 8388608.0f) return x;
  float fl = std::floor(x);
  float diff = x - fl;
  if(diff > 0.5f) return fl + 1.0f;
  if(diff < 0.5f) return fl;
  int32_t fi = static_cast<int32_t>(fl);
  return (fi & 1) ? (fl + 1.0f) : fl;
}

int8_t quantI8Safe(float x) {
  if(isNonFiniteF32Bits(x)) return 0;
  float r = roundToEvenF32(x);
  if(r > 127.0f) r = 127.0f;
  else if(r < -127.0f) r = -127.0f;
  return static_cast<int8_t>(static_cast<int>(r));
}

// In-place fast Walsh-Hadamard transform for K=384: kron(I3 - 2/3*11^T, H128/sqrt(128))
void fwht384InPlace(float* v) {
  for(int i = 0; i < 128; ++i) {
    float a = v[i];
    float b = v[128 + i];
    float c = v[256 + i];
    float s = (a + b + c) * (2.0f / 3.0f);
    v[i] = a - s;
    v[128 + i] = b - s;
    v[256 + i] = c - s;
  }
  constexpr float kInvSqrt128 = 0.08838834764831845f;
  for(int blk = 0; blk < 3; ++blk) {
    float* x = v + blk * 128;
    for(int h = 1; h < 128; h <<= 1) {
      for(int i = 0; i < 128; i += (h << 1)) {
        for(int j = 0; j < h; ++j) {
          float u = x[i + j];
          float w = x[i + j + h];
          x[i + j] = u + w;
          x[i + j + h] = u - w;
        }
      }
    }
    for(int i = 0; i < 128; ++i) x[i] *= kInvSqrt128;
  }
}

// Deterministically derive Stage-2 butterfly diagonal signs d2 from Stage-1 signs d1 (zero .qbin bloat).
void deriveStage2Signs(const float* d1, float* d2) {
  uint64_t h = 0xCBF29CE484222325ULL ^ (2ULL * 0x94D049BB133111EBULL);
  for(int i = 0; i < kCIn; ++i) {
    const uint64_t bit = (d1[i] >= 0.0f) ? 1ULL : 0ULL;
    h ^= (bit + static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ULL);
    h *= 0x100000001B3ULL;
  }
  SplitMix64 rng(h ^ 0x517CC1B727220A95ULL);
  for(int i = 0; i < kCIn; ++i) d2[i] = rng.nextSign();
}

// Apply 2-stage orthogonal butterfly rotation Q = H384 * diag(d2) * H384 * diag(d1) in-place.
void applyOrthoBf2(float* v, const float* d1, const float* d2) {
  for(int k = 0; k < kCIn; ++k) v[k] *= d1[k];
  fwht384InPlace(v);
  for(int k = 0; k < kCIn; ++k) v[k] *= d2[k];
  fwht384InPlace(v);
}

// Build explicit 384x384 Q^T where Q = H384 * diag(d2) * H384 * diag(d1) (Q^T[row, col] = (Q e_row)[col]).
void buildQTransposeFromSigns(const float* signs, float* qtOut) {
  float d2[kCIn];
  deriveStage2Signs(signs, d2);
  for(int row = 0; row < kCIn; ++row) {
    float* dst = qtOut + static_cast<size_t>(row) * kCIn;
    std::memset(dst, 0, static_cast<size_t>(kCIn) * sizeof(float));
    dst[row] = 1.0f;
    applyOrthoBf2(dst, signs, d2);
  }
}

// Compute W_nk [N, 384] = (Q @ W_kn [384, N])^T using 2-stage BF2 FWHT-384 (O(N * K log K)).
void rotateWknToWnkWithSigns(const float* signs, const float* wKn, float* wNk, int nOut) {
  float d2[kCIn];
  deriveStage2Signs(signs, d2);
  for(int n = 0; n < nOut; ++n) {
    float* dst = wNk + static_cast<size_t>(n) * kCIn;
    for(int k = 0; k < kCIn; ++k) dst[k] = wKn[static_cast<size_t>(k) * nOut + n];
    applyOrthoBf2(dst, signs, d2);
  }
}

// Compute Y [384, N] = Q @ W_kn [384, N] using 2-stage BF2 FWHT-384 (for preConv [384, 768]).
void rotateWknInPlaceColWise(const float* signs, const float* wKn, float* outKn, int nCols) {
  float d2[kCIn];
  deriveStage2Signs(signs, d2);
  float colBuf[kCIn];
  for(int c = 0; c < nCols; ++c) {
    for(int k = 0; k < kCIn; ++k) colBuf[k] = wKn[static_cast<size_t>(k) * nCols + c];
    applyOrthoBf2(colBuf, signs, d2);
    for(int r = 0; r < kCIn; ++r) outKn[static_cast<size_t>(r) * nCols + c] = colBuf[r];
  }
}

// Compute Y [384, N] = (Q @ B_nk^T) * colScale[None, :] using 2-stage BF2 FWHT-384 (for outProj/linear2).
// If signs == nullptr (unrotated block), computes B_nk^T * colScale[None, :].
void rotateRowsToColsScaledWithSigns(
  const float* signs, const float* bNk, const float* colScale, float* outKn, int nCols
) {
  float d2[kCIn];
  if(signs != nullptr) deriveStage2Signs(signs, d2);
  float colBuf[kCIn];
  for(int c = 0; c < nCols; ++c) {
    const float* src = bNk + static_cast<size_t>(c) * kCIn;
    const float sc = (colScale != nullptr) ? colScale[c] : 1.0f;
    if(signs != nullptr) {
      std::memcpy(colBuf, src, static_cast<size_t>(kCIn) * sizeof(float));
      applyOrthoBf2(colBuf, signs, d2);
      for(int r = 0; r < kCIn; ++r) outKn[static_cast<size_t>(r) * nCols + c] = colBuf[r] * sc;
    } else {
      for(int r = 0; r < kCIn; ++r) outKn[static_cast<size_t>(r) * nCols + c] = src[r] * sc;
    }
  }
}

// Compute X_rot [T, 384] = X [T, 384] @ Q^T [384, 384] using 2-stage BF2 FWHT-384.
void rotateXWithSigns(const float* xTk, const float* signs, float* xRot, int nTok) {
  float d2[kCIn];
  deriveStage2Signs(signs, d2);
  for(int t = 0; t < nTok; ++t) {
    const float* src = xTk + static_cast<size_t>(t) * kCIn;
    float* dst = xRot + static_cast<size_t>(t) * kCIn;
    std::memcpy(dst, src, static_cast<size_t>(kCIn) * sizeof(float));
    applyOrthoBf2(dst, signs, d2);
  }
}

// Zero-copy indexed single-pass BF16 unpack + 2-stage BF2 FWHT-384 over valid non-zero tokens.
void rotateXFromBf16IndexedWithSigns(
  const uint16_t* xBf16, const std::vector<int>& tokIdx, const float* signs, float* xRot
) {
  float d2[kCIn];
  deriveStage2Signs(signs, d2);
  const size_t nValid = tokIdx.size();
  for(size_t vi = 0; vi < nValid; ++vi) {
    const uint16_t* src = xBf16 + static_cast<size_t>(tokIdx[vi]) * kCIn;
    float* dst = xRot + vi * kCIn;
    for(int k = 0; k < kCIn; ++k) dst[k] = bf16ToFloat32(src[k]);
    applyOrthoBf2(dst, signs, d2);
  }
}

// Build effective W_qkv [384, 1152] = concat(perm(Wq), perm(Wk), Wv) * g_att[:, None]
void buildWqkvEff(const TransformerAttentionDesc& att, std::vector<float>& outKn) {
  outKn.resize(static_cast<size_t>(kCIn) * kNQkv);
  const float* g = att.preLN.weight.data();
  const float* wq = att.qProj.weights.data();
  const float* wk = att.kProj.weights.data();
  const float* wv = att.vProj.weights.data();
  for(int ic = 0; ic < kCIn; ++ic) {
    float gic = g[ic];
    float* dst = outKn.data() + static_cast<size_t>(ic) * kNQkv;
    const float* qr = wq + static_cast<size_t>(ic) * kCIn;
    const float* kr = wk + static_cast<size_t>(ic) * kCIn;
    const float* vr = wv + static_cast<size_t>(ic) * kCIn;
    for(int h = 0; h < kHeads; ++h) {
      int base = h * kHeadDim;
      for(int p = 0; p < kHalfDim; ++p) {
        dst[base + p] = qr[base + 2 * p] * gic;
        dst[base + kHalfDim + p] = qr[base + 2 * p + 1] * gic;
        dst[kCIn + base + p] = kr[base + 2 * p] * gic;
        dst[kCIn + base + kHalfDim + p] = kr[base + 2 * p + 1] * gic;
      }
    }
    for(int oc = 0; oc < kCIn; ++oc) {
      dst[2 * kCIn + oc] = vr[oc] * gic;
    }
  }
  if(hasAnyNonFiniteF32(outKn.data(), outKn.size())) {
    throw StringError("PJRT Mosaic: non-finite effective QKV weight");
  }
}

// Build effective W_gu [384, 2304] = concat(g0, u0, g1, u1) * g_ffn[:, None]
void buildWguEff(const TransformerFFNDesc& ffn, std::vector<float>& outKn) {
  outKn.resize(static_cast<size_t>(kCIn) * kNWgu);
  const float* g = ffn.preLN.weight.data();
  const float* wg = ffn.linear1.weights.data();
  const float* wu = ffn.linearGate.weights.data();
  for(int ic = 0; ic < kCIn; ++ic) {
    float gic = g[ic];
    float* dst = outKn.data() + static_cast<size_t>(ic) * kNWgu;
    const float* gr = wg + static_cast<size_t>(ic) * kCFfn;
    const float* ur = wu + static_cast<size_t>(ic) * kCFfn;
    for(int c = 0; c < kC0Ffn; ++c) dst[c] = gr[c] * gic;
    for(int c = 0; c < kC0Ffn; ++c) dst[kC0Ffn + c] = ur[c] * gic;
    for(int c = 0; c < kC1Ffn; ++c) dst[2 * kC0Ffn + c] = gr[kC0Ffn + c] * gic;
    for(int c = 0; c < kC1Ffn; ++c) dst[2 * kC0Ffn + kC1Ffn + c] = ur[kC0Ffn + c] * gic;
  }
  if(hasAnyNonFiniteF32(outKn.data(), outKn.size())) {
    throw StringError("PJRT Mosaic: non-finite effective WGU weight");
  }
}

// Output-MSE optimal c_clip using symmetric trace tr(G @ (dx^T @ dx)) + 6-iter golden-section refinement
float calibrateCClipFast(
  const float* xTk, int nTok, const float* wNk, int nOut, int maxTok, double* outBestLoss = nullptr
) {
  if(nTok <= 0) {
    if(outBestLoss != nullptr) *outBestLoss = 0.0;
    return 4.5f;
  }
  const int step = std::max(1, nTok / maxTok);
  const int ts = (nTok + step - 1) / step;
  const size_t totalElts = static_cast<size_t>(ts) * kCIn;
  std::vector<float> xsBuf;
  const float* xsPtr = xTk;
  if(step > 1) {
    xsBuf.resize(totalElts);
    for(int i = 0, t = 0; t < nTok; t += step, ++i) {
      std::memcpy(
        xsBuf.data() + static_cast<size_t>(i) * kCIn,
        xTk + static_cast<size_t>(t) * kCIn,
        static_cast<size_t>(kCIn) * sizeof(float)
      );
    }
    xsPtr = xsBuf.data();
  }
  std::vector<float> absVals;
  absVals.reserve(totalElts);
  for(size_t z = 0; z < totalElts; ++z) {
    const float v = xsPtr[z];
    if(isNonFiniteF32Bits(v)) {
      if(outBestLoss != nullptr) *outBestLoss = std::numeric_limits<double>::infinity();
      return std::numeric_limits<float>::quiet_NaN();
    }
    absVals.push_back(std::fabs(v));
  }
  if(absVals.empty()) {
    if(outBestLoss != nullptr) *outBestLoss = 0.0;
    return 4.5f;
  }

  // G [K, K] = W_nk^T @ W_nk (upper triangle)
  std::vector<float> gMat(static_cast<size_t>(kCIn) * kCIn, 0.0f);
  for(int n = 0; n < nOut; ++n) {
    const float* wn = wNk + static_cast<size_t>(n) * kCIn;
    for(int i = 0; i < kCIn; ++i) {
      float wi = wn[i];
      float* gi = gMat.data() + static_cast<size_t>(i) * kCIn;
      for(int j = i; j < kCIn; ++j) gi[j] += wi * wn[j];
    }
  }

  size_t idx994 = static_cast<size_t>(0.994 * static_cast<double>(absVals.size() - 1));
  std::nth_element(absVals.begin(), absVals.begin() + static_cast<ptrdiff_t>(idx994), absVals.end());
  float lo = std::max(absVals[idx994], 1.0e-4f);
  float mx = *std::max_element(absVals.begin() + static_cast<ptrdiff_t>(idx994), absVals.end());
  float hi = std::max({mx * 1.02f, lo * 1.05f, 1.0e-3f});
  // Release absVals immediately (~7.4 MB/thread on CleanCalib64) before allocating dx.
  std::vector<float>().swap(absVals);
  if(isNonFiniteF32Bits(hi)) {
    if(outBestLoss != nullptr) *outBestLoss = std::numeric_limits<double>::infinity();
    return hi;
  }

  std::vector<float> dx(totalElts);
  std::vector<float> cMat(static_cast<size_t>(kCIn) * kCIn);
  auto evalLoss = [&](float cVal) -> double {
    float sVal = cVal / 127.0f;
    float invS = 127.0f / cVal;
    for(size_t zIdx = 0; zIdx < dx.size(); ++zIdx) {
      float qVal = roundToEvenF32(xsPtr[zIdx] * invS);
      if(qVal > 127.0f) qVal = 127.0f;
      else if(qVal < -127.0f) qVal = -127.0f;
      dx[zIdx] = qVal * sVal - xsPtr[zIdx];
    }
    std::fill(cMat.begin(), cMat.end(), 0.0f);
    for(int tIdx = 0; tIdx < ts; ++tIdx) {
      const float* dt = dx.data() + static_cast<size_t>(tIdx) * kCIn;
      for(int iIdx = 0; iIdx < kCIn; ++iIdx) {
        float di = dt[iIdx];
        float* crow = cMat.data() + static_cast<size_t>(iIdx) * kCIn;
        for(int jIdx = iIdx; jIdx < kCIn; ++jIdx) crow[jIdx] += di * dt[jIdx];
      }
    }
    double loss = 0.0;
    for(int iIdx = 0; iIdx < kCIn; ++iIdx) {
      const float* crow = cMat.data() + static_cast<size_t>(iIdx) * kCIn;
      const float* grow = gMat.data() + static_cast<size_t>(iIdx) * kCIn;
      loss += static_cast<double>(crow[iIdx]) * static_cast<double>(grow[iIdx]);
      for(int jIdx = iIdx + 1; jIdx < kCIn; ++jIdx) {
        loss += 2.0 * static_cast<double>(crow[jIdx]) * static_cast<double>(grow[jIdx]);
      }
    }
    return isNonFiniteF64Bits(loss) ? std::numeric_limits<double>::infinity() : loss;
  };

  float bestC = lo;
  double bestLoss = std::numeric_limits<double>::infinity();
  for(int ci = 0; ci < 16; ++ci) {
    float cGrid = lo + (hi - lo) * (static_cast<float>(ci) / 15.0f);
    double loss = evalLoss(cGrid);
    if(loss < bestLoss) {
      bestLoss = loss;
      bestC = cGrid;
    }
  }
  float stepC = (hi - lo) / 15.0f;
  float a = std::max(lo, bestC - stepC);
  float b = std::min(hi, bestC + stepC);
  constexpr float kInvPhi = 0.61803398875f;
  float c1 = b - (b - a) * kInvPhi;
  float c2 = a + (b - a) * kInvPhi;
  double f1 = evalLoss(c1);
  double f2 = evalLoss(c2);
  if(f1 < bestLoss) { bestLoss = f1; bestC = c1; }
  if(f2 < bestLoss) { bestLoss = f2; bestC = c2; }
  for(int it = 0; it < 6; ++it) {
    if(f1 < f2) {
      b = c2; c2 = c1; f2 = f1;
      c1 = b - (b - a) * kInvPhi;
      f1 = evalLoss(c1);
      if(f1 < bestLoss) { bestLoss = f1; bestC = c1; }
    } else {
      a = c1; c1 = c2; f1 = f2;
      c2 = a + (b - a) * kInvPhi;
      f2 = evalLoss(c2);
      if(f2 < bestLoss) { bestLoss = f2; bestC = c2; }
    }
  }
  if(outBestLoss != nullptr) *outBestLoss = bestLoss / std::max(1.0, static_cast<double>(ts));
  return std::max(bestC, 1.0e-4f);
}

bool choleskyLowerSafe(const std::vector<double>& aMat, std::vector<double>& lMat, int dim) {
  lMat.assign(static_cast<size_t>(dim) * dim, 0.0);
  for(int i = 0; i < dim; ++i) {
    for(int j = 0; j <= i; ++j) {
      double s = aMat[static_cast<size_t>(i) * dim + j];
      const double* li = lMat.data() + static_cast<size_t>(i) * dim;
      const double* lj = lMat.data() + static_cast<size_t>(j) * dim;
      for(int k = 0; k < j; ++k) s -= li[k] * lj[k];
      if(i == j) {
        if(isNonFiniteF64Bits(s) || s <= 1.0e-18) return false;
        lMat[static_cast<size_t>(i) * dim + j] = std::sqrt(s);
      } else {
        double v = s / lMat[static_cast<size_t>(j) * dim + j];
        if(isNonFiniteF64Bits(v)) return false;
        lMat[static_cast<size_t>(i) * dim + j] = v;
      }
    }
  }
  return true;
}

bool quantWeightGptq(
  const float* wNk, const float* xHat, int nTok, int nOut,
  std::vector<int8_t>& qOut, std::vector<float>& wsOut
) {
  if(nOut <= 0) {
    wsOut.clear();
    qOut.clear();
    return true;
  }
  wsOut.resize(static_cast<size_t>(nOut));
  for(int n = 0; n < nOut; ++n) {
    const float* w = wNk + static_cast<size_t>(n) * kCIn;
    float amax = 1.0e-8f;
    for(int k = 0; k < kCIn; ++k) {
      const float wk = w[k];
      if(isNonFiniteF32Bits(wk)) return false;
      amax = std::max(amax, std::fabs(wk));
    }
    wsOut[static_cast<size_t>(n)] = amax / 127.0f;
  }
  qOut.resize(static_cast<size_t>(nOut) * kCIn);

  std::vector<float> hF32(static_cast<size_t>(kCIn) * kCIn, 0.0f);
  for(int t = 0; t < nTok; ++t) {
    const float* xt = xHat + static_cast<size_t>(t) * kCIn;
    for(int i = 0; i < kCIn; ++i) {
      float xi = xt[i];
      float* hi = hF32.data() + static_cast<size_t>(i) * kCIn;
      for(int j = i; j < kCIn; ++j) hi[j] += xi * xt[j];
    }
  }

  std::vector<double> hBase(static_cast<size_t>(kCIn) * kCIn, 0.0);
  double invT = 1.0 / std::max(1.0, static_cast<double>(nTok));
  double dMean = 0.0;
  for(int i = 0; i < kCIn; ++i) {
    for(int j = i; j < kCIn; ++j) {
      double v = static_cast<double>(hF32[static_cast<size_t>(i) * kCIn + j]) * invT;
      if(isNonFiniteF64Bits(v)) return false;
      hBase[static_cast<size_t>(i) * kCIn + j] = v;
      hBase[static_cast<size_t>(j) * kCIn + i] = v;
    }
    dMean += hBase[static_cast<size_t>(i) * kCIn + i];
  }
  dMean /= static_cast<double>(kCIn);
  if(isNonFiniteF64Bits(dMean)) return false;

  // ActDenoise diagonal shrinkage (0.06 * h_ii) + two-level damping retry (0.025 -> 0.12)
  const double damps[2] = {0.025, 0.12};
  std::vector<int> perm(kCIn);
  std::vector<int> invPerm(kCIn);
  std::vector<double> lHinv;
  bool cholOk = false;

  for(double damp : damps) {
    std::vector<double> hMat = hBase;
    double addD = std::max(damp * dMean, 1.0e-6);
    for(int i = 0; i < kCIn; ++i) {
      double& hii = hMat[static_cast<size_t>(i) * kCIn + i];
      hii += 0.06 * std::max(hBase[static_cast<size_t>(i) * kCIn + i], 0.0) + addD;
    }

    std::iota(perm.begin(), perm.end(), 0);
    std::stable_sort(perm.begin(), perm.end(), [&](int a, int b) {
      return hMat[static_cast<size_t>(a) * kCIn + a] > hMat[static_cast<size_t>(b) * kCIn + b];
    });
    for(int i = 0; i < kCIn; ++i) invPerm[static_cast<size_t>(perm[static_cast<size_t>(i)])] = i;

    std::vector<double> hp(static_cast<size_t>(kCIn) * kCIn);
    for(int i = 0; i < kCIn; ++i) {
      for(int j = 0; j < kCIn; ++j) {
        hp[static_cast<size_t>(i) * kCIn + j] =
          hMat[static_cast<size_t>(perm[static_cast<size_t>(i)]) * kCIn + perm[static_cast<size_t>(j)]];
      }
    }

    std::vector<double> lMat;
    if(!choleskyLowerSafe(hp, lMat, kCIn)) continue;

    std::vector<double> lInv(static_cast<size_t>(kCIn) * kCIn, 0.0);
    for(int i = 0; i < kCIn; ++i) {
      double invD = 1.0 / lMat[static_cast<size_t>(i) * kCIn + i];
      lInv[static_cast<size_t>(i) * kCIn + i] = invD;
      for(int j = 0; j < i; ++j) {
        double s = 0.0;
        for(int k = j; k < i; ++k) {
          s += lMat[static_cast<size_t>(i) * kCIn + k] * lInv[static_cast<size_t>(k) * kCIn + j];
        }
        lInv[static_cast<size_t>(i) * kCIn + j] = -s * invD;
      }
    }
    std::vector<double> hInv(static_cast<size_t>(kCIn) * kCIn, 0.0);
    for(int i = 0; i < kCIn; ++i) {
      for(int j = i; j < kCIn; ++j) {
        double s = 0.0;
        for(int k = j; k < kCIn; ++k) {
          s += lInv[static_cast<size_t>(k) * kCIn + i] * lInv[static_cast<size_t>(k) * kCIn + j];
        }
        hInv[static_cast<size_t>(i) * kCIn + j] = s;
        hInv[static_cast<size_t>(j) * kCIn + i] = s;
      }
    }
    if(choleskyLowerSafe(hInv, lHinv, kCIn)) {
      cholOk = true;
      break;
    }
  }
  if(!cholOk) return false;

  std::vector<float> lUp(static_cast<size_t>(kCIn) * kCIn, 0.0f);
  for(int r = 0; r < kCIn; ++r) {
    for(int c = r; c < kCIn; ++c) {
      const float v = static_cast<float>(lHinv[static_cast<size_t>(c) * kCIn + r]);
      if(isNonFiniteF32Bits(v)) return false;
      lUp[static_cast<size_t>(r) * kCIn + c] = v;
    }
  }

  // 2-Pass Trajectory-Aware Scaling (TrajScale): Pass 0 tracks peak compensated weight magnitude;
  // Pass 1 re-quantizes with exact peak scale to prevent mid-trajectory int8 saturation.
  std::vector<float> ww(static_cast<size_t>(nOut) * kCIn);
  std::vector<int8_t> qp(static_cast<size_t>(nOut) * kCIn, 0);
  const int blk = 64;
  std::vector<float> errs(static_cast<size_t>(nOut) * blk);
  std::vector<float> trajMax(static_cast<size_t>(nOut), 1.0e-8f);
  for(int pass = 0; pass < 2; ++pass) {
    for(int n = 0; n < nOut; ++n) {
      for(int j = 0; j < kCIn; ++j) {
        ww[static_cast<size_t>(n) * kCIn + j] = wNk[static_cast<size_t>(n) * kCIn + perm[static_cast<size_t>(j)]];
      }
      trajMax[static_cast<size_t>(n)] = 1.0e-8f;
    }
    for(int first = 0; first < kCIn; first += blk) {
      int last = std::min(first + blk, kCIn);
      int bl = last - first;
      for(int rel = 0; rel < bl; ++rel) {
        int colIdx = first + rel;
        float diag = std::max(lUp[static_cast<size_t>(colIdx) * kCIn + colIdx], 1.0e-8f);
        float invDiag = 1.0f / diag;
        const float* lupRow = lUp.data() + static_cast<size_t>(colIdx) * kCIn + first;
        for(int n = 0; n < nOut; ++n) {
          float* wn = ww.data() + static_cast<size_t>(n) * kCIn + first;
          float val = wn[rel];
          if(isNonFiniteF32Bits(val)) return false;
          if(pass == 0) trajMax[static_cast<size_t>(n)] = std::max(trajMax[static_cast<size_t>(n)], std::fabs(val));
          float ws = wsOut[static_cast<size_t>(n)];
          int8_t codeI8 = quantI8Safe(val / ws);
          qp[static_cast<size_t>(n) * kCIn + colIdx] = codeI8;
          float err = (val - static_cast<float>(codeI8) * ws) * invDiag;
          errs[static_cast<size_t>(n) * bl + rel] = err;
          for(int r2 = rel; r2 < bl; ++r2) wn[r2] -= err * lupRow[r2];
        }
      }
      if(last < kCIn) {
        int rem = kCIn - last;
        for(int n = 0; n < nOut; ++n) {
          const float* en = errs.data() + static_cast<size_t>(n) * bl;
          float* wdst = ww.data() + static_cast<size_t>(n) * kCIn + last;
          for(int rel = 0; rel < bl; ++rel) {
            float e = en[rel];
            const float* lr = lUp.data() + static_cast<size_t>(first + rel) * kCIn + last;
            for(int j = 0; j < rem; ++j) wdst[j] -= e * lr[j];
          }
        }
      }
    }
    if(pass == 0) {
      for(int n = 0; n < nOut; ++n) {
        wsOut[static_cast<size_t>(n)] = std::max(trajMax[static_cast<size_t>(n)], 1.0e-8f) / 127.0f;
      }
    }
  }
  for(int n = 0; n < nOut; ++n) {
    for(int k = 0; k < kCIn; ++k) {
      qOut[static_cast<size_t>(n) * kCIn + k] =
        qp[static_cast<size_t>(n) * kCIn + invPerm[static_cast<size_t>(k)]];
    }
  }
  return true;
}

int readLinuxCgroupCpuQuotaCeil() {
#ifdef __linux__
  auto parseV2CpuMax = [](const std::string& path) -> int {
    std::ifstream f(path);
    std::string qStr;
    int64_t period = 0;
    if(!(f >> qStr >> period) || qStr == "max" || period <= 0) return 0;
    try {
      const int64_t quota = std::stoll(qStr);
      if(quota <= 0) return 0;
      return static_cast<int>(std::max<int64_t>(1, (quota + period - 1) / period));
    } catch(...) {
      return 0;
    }
  };
  auto parseV1Quota = [](const std::string& dir) -> int {
    std::ifstream fq(dir + "/cpu.cfs_quota_us");
    std::ifstream fp(dir + "/cpu.cfs_period_us");
    int64_t quota = -1, period = 0;
    if(!(fq >> quota) || !(fp >> period) || quota <= 0 || period <= 0) return 0;
    return static_cast<int>(std::max<int64_t>(1, (quota + period - 1) / period));
  };
  std::string v2Rel, v1Rel;
  {
    std::ifstream cg("/proc/self/cgroup");
    std::string line;
    while(std::getline(cg, line)) {
      const size_t c1 = line.find(':');
      if(c1 == std::string::npos) continue;
      const size_t c2 = line.find(':', c1 + 1);
      if(c2 == std::string::npos) continue;
      const std::string subs = line.substr(c1 + 1, c2 - c1 - 1);
      const std::string rel = line.substr(c2 + 1);
      if(subs.empty()) {
        v2Rel = rel;
      } else {
        size_t pos = 0;
        while(pos <= subs.size()) {
          const size_t comma = subs.find(',', pos);
          const size_t len = (comma == std::string::npos) ? (subs.size() - pos) : (comma - pos);
          if(len == 3 && subs.compare(pos, 3, "cpu") == 0) {
            v1Rel = rel;
            break;
          }
          if(comma == std::string::npos) break;
          pos = comma + 1;
        }
      }
    }
  }
  if(!v2Rel.empty() && v2Rel != "/") {
    int cap = parseV2CpuMax("/sys/fs/cgroup" + v2Rel + "/cpu.max");
    if(cap > 0) return cap;
  }
  if(int cap = parseV2CpuMax("/sys/fs/cgroup/cpu.max"); cap > 0) return cap;
  if(!v1Rel.empty() && v1Rel != "/") {
    int cap = parseV1Quota("/sys/fs/cgroup/cpu" + v1Rel);
    if(cap > 0) return cap;
  }
  if(int cap = parseV1Quota("/sys/fs/cgroup/cpu"); cap > 0) return cap;
#endif
  return 0;
}

int getCgroupAwareThreadCount() {
  int nCpu = 0;
#ifdef __linux__
  cpu_set_t set;
  CPU_ZERO(&set);
  if(sched_getaffinity(0, sizeof(set), &set) == 0) {
    nCpu = CPU_COUNT(&set);
  }
#endif
  if(nCpu <= 0) {
    nCpu = static_cast<int>(std::thread::hardware_concurrency());
  }
  if(nCpu <= 0) nCpu = 4;
  const int cgroupCap = readLinuxCgroupCpuQuotaCeil();
  if(cgroupCap > 0) {
    nCpu = std::min(nCpu, cgroupCap);
  }
  return std::clamp(nCpu, 1, kNumLayers);
}

std::string base64Encode(const uint8_t* in, size_t len) {
  static const char* kTbl = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(((len + 2) / 3) * 4);
  for(size_t i = 0; i < len; i += 3) {
    uint32_t v = static_cast<uint32_t>(in[i]) << 16;
    if(i + 1 < len) v |= static_cast<uint32_t>(in[i + 1]) << 8;
    if(i + 2 < len) v |= static_cast<uint32_t>(in[i + 2]);
    out.push_back(kTbl[(v >> 18) & 63u]);
    out.push_back(kTbl[(v >> 12) & 63u]);
    out.push_back((i + 1 < len) ? kTbl[(v >> 6) & 63u] : '=');
    out.push_back((i + 2 < len) ? kTbl[v & 63u] : '=');
  }
  return out;
}

std::string mlirEscape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 128);
  for(char c : s) {
    if(c == '"') out += "\\22";
    else if(c == '\\') out += "\\\\";
    else if(c == '\n') out += "\\0A";
    else out.push_back(c);
  }
  return out;
}

std::string tensorTypeStr(const std::vector<int64_t>& dims, PjrtDType dt) {
  std::ostringstream ss;
  ss << "tensor<";
  for(int64_t d : dims) ss << d << "x";
  switch(dt) {
    case PjrtDType::BF16: ss << "bf16>"; break;
    case PjrtDType::S8: ss << "i8>"; break;
    case PjrtDType::F32: ss << "f32>"; break;
    default: ss << "f32>"; break;
  }
  return ss.str();
}

std::string descLayoutAttr(int rank) {
  std::string s = "dense<[";
  for(int k = rank - 1; k >= 0; --k) {
    s += std::to_string(k);
    if(k > 0) s += ", ";
  }
  return s + "]> : tensor<" + std::to_string(rank) + "xindex>";
}

std::string makeLayoutAttrs(const std::vector<int>& opRanks, const std::vector<int>& resRanks, const char* kernelName) {
  std::string s = std::string(", kernel_name = \"") + kernelName +
    "\", mhlo.frontend_attributes = {kernel_metadata = \"{}\"}, operand_layouts = [";
  for(size_t i = 0; i < opRanks.size(); ++i) {
    if(i > 0) s += ", ";
    s += descLayoutAttr(opRanks[i]);
  }
  s += "], result_layouts = [";
  for(size_t i = 0; i < resRanks.size(); ++i) {
    if(i > 0) s += ", ";
    s += descLayoutAttr(resRanks[i]);
  }
  return s + "]";
}

void packWs8N(const float* src, int n, std::vector<float>& dst) {
  dst.resize(8ULL * static_cast<size_t>(n));
  for(int r = 0; r < 8; ++r) {
    std::memcpy(dst.data() + static_cast<size_t>(r) * n, src, static_cast<size_t>(n) * sizeof(float));
  }
}

void packBn2x8xN(const float* s, const float* b, int n, std::vector<float>& dst) {
  dst.resize(2ULL * 8ULL * static_cast<size_t>(n));
  for(int r = 0; r < 8; ++r) {
    std::memcpy(dst.data() + static_cast<size_t>(r) * n, s, static_cast<size_t>(n) * sizeof(float));
    std::memcpy(dst.data() + static_cast<size_t>(8 + r) * n, b, static_cast<size_t>(n) * sizeof(float));
  }
}

void packWsN128(const float* src, int n, std::vector<float>& dst) {
  dst.resize(static_cast<size_t>(n) * 128ULL);
  for(int i = 0; i < n; ++i) {
    float* row = dst.data() + static_cast<size_t>(i) * 128ULL;
    std::fill(row, row + 128, src[i]);
  }
}

void packSc2x8x384(float invCQkv, float invCWgu, std::vector<float>& dst) {
  dst.assign(2ULL * 8ULL * static_cast<size_t>(kSPad), 0.0f);
  for(int r = 0; r < 8; ++r) {
    float* r0 = dst.data() + static_cast<size_t>(r) * kSPad;
    float* r1 = dst.data() + static_cast<size_t>(8 + r) * kSPad;
    std::fill(r0, r0 + kSReal, invCQkv);
    std::fill(r1, r1 + kSReal, invCWgu);
  }
}

void convertF32ToBf16Checked(const float* src, size_t n, std::vector<uint16_t>& dst, const char* tag) {
  dst.resize(n);
  for(size_t i = 0; i < n; ++i) {
    if(isNonFiniteF32Bits(src[i])) {
      throw StringError(std::string("PJRT Mosaic: non-finite F32 weight before BF16 pack in ") + tag);
    }
    uint16_t b = float32ToBf16RNE(src[i]);
    if(isNonFiniteBf16Bits(b)) {
      throw StringError(std::string("PJRT Mosaic: BF16 overflow during weight pack in ") + tag);
    }
    dst[i] = b;
  }
}

void buildRopePairBf16(
  const TransformerAttentionDesc& att, int padLen, bool layoutHsp,
  std::vector<uint16_t>& outCos, std::vector<uint16_t>& outSin
) {
  // layoutHsp == false: [12, 16, padLen] (for Mosaic kernels, padLen=384)
  // layoutHsp == true : [12, padLen, 16] (for BF16 collector, padLen=361)
  const size_t total = static_cast<size_t>(kHeads) * kHalfDim * static_cast<size_t>(padLen);
  std::vector<float> cF32(total, 0.0f);
  std::vector<float> sF32(total, 0.0f);
  if(!att.useRope) {
    for(int h = 0; h < kHeads; ++h) {
      for(int p = 0; p < kHalfDim; ++p) {
        for(int s = 0; s < kSReal; ++s) {
          size_t idx = layoutHsp
            ? ((static_cast<size_t>(h) * static_cast<size_t>(padLen) + static_cast<size_t>(s)) * kHalfDim + static_cast<size_t>(p))
            : ((static_cast<size_t>(h) * kHalfDim + static_cast<size_t>(p)) * static_cast<size_t>(padLen) + static_cast<size_t>(s));
          cF32[idx] = 1.0f;
          sF32[idx] = 0.0f;
        }
      }
    }
  } else {
    std::vector<float> cosRaw;
    std::vector<float> sinRaw;
    att.computeRopeCosSin(19, 19, padLen, cosRaw, sinRaw);
    for(int h = 0; h < kHeads; ++h) {
      int kvH = att.learnableRope ? (h / (kHeads / att.numKVHeads)) : 0;
      for(int p = 0; p < kHalfDim; ++p) {
        size_t srcBase = att.learnableRope
          ? ((static_cast<size_t>(kvH) * kHalfDim + static_cast<size_t>(p)) * static_cast<size_t>(padLen))
          : (static_cast<size_t>(p) * static_cast<size_t>(padLen));
        for(int s = 0; s < padLen; ++s) {
          size_t dstIdx = layoutHsp
            ? ((static_cast<size_t>(h) * static_cast<size_t>(padLen) + static_cast<size_t>(s)) * kHalfDim + static_cast<size_t>(p))
            : ((static_cast<size_t>(h) * kHalfDim + static_cast<size_t>(p)) * static_cast<size_t>(padLen) + static_cast<size_t>(s));
          cF32[dstIdx] = cosRaw[srcBase + static_cast<size_t>(s)];
          sF32[dstIdx] = sinRaw[srcBase + static_cast<size_t>(s)];
        }
      }
    }
  }
  convertF32ToBf16Checked(cF32.data(), total, outCos, "rope_cos");
  convertF32ToBf16Checked(sF32.data(), total, outSin, "rope_sin");
}

struct ParsedTf3Refs {
  const NestedBottleneckResidualBlockDesc* outer[kNumOuter];
  const TransformerAttentionDesc* attn[kNumLayers];
  const TransformerFFNDesc* ffn[kNumLayers];
};

bool extractTf3Refs(const ModelDesc& md, ParsedTf3Refs& out, std::string* failReason = nullptr) {
  auto fail = [&](const std::string& msg) -> bool {
    if(failReason != nullptr) *failReason = msg;
    return false;
  };
  if(Board::MAX_LEN < 19) return fail("Board::MAX_LEN < 19");
  if(md.archSummary.present) return fail("archSummary.present (external ONNX)");
  if(md.modelVersion < 15 || md.modelVersion > 17) return fail("modelVersion=" + std::to_string(md.modelVersion) + " not in [15,17]");
  if(md.numInputChannels != 22 || md.numInputGlobalChannels != 19) return fail("input channels != 22/19");
  if(md.metaEncoderVersion != 0 || md.numInputMetaChannels != 0) return fail("metaEncoder present");
  if(md.numValueChannels != 3 || md.numScoreValueChannels != 6 || md.numOwnershipChannels != 1) return fail("head output channels mismatch");
  if(md.numPolicyChannels < 1 || md.policyHead.policyOutChannels != md.numPolicyChannels) return fail("policy channels mismatch");

  const TrunkDesc& tr = md.trunk;
  if(tr.trunkNormKind != TRUNK_NORM_KIND_STANDARD) return fail("trunkNormKind != STANDARD");
  if(tr.trunkNumChannels != kCOut || tr.numBlocks != kNumOuter) return fail("trunk shape != b11c768");
  if(static_cast<int>(tr.blocks.size()) != kNumOuter) return fail("trunk.blocks.size() != 11");

  auto checkConv = [](const ConvLayerDesc& c, int ky, int kx, int ic, int oc) -> bool {
    return c.convYSize == ky && c.convXSize == kx &&
      c.dilationY == 1 && c.dilationX == 1 &&
      c.inChannels == ic && c.outChannels == oc &&
      c.weights.size() == static_cast<size_t>(ky) * static_cast<size_t>(kx) *
        static_cast<size_t>(ic) * static_cast<size_t>(oc);
  };
  auto checkBN = [](const BatchNormLayerDesc& bn, int c) -> bool {
    return bn.numChannels == c &&
      bn.mergedScale.size() == static_cast<size_t>(c) &&
      bn.mergedBias.size() == static_cast<size_t>(c);
  };
  auto checkMM = [](const MatMulLayerDesc& mm, int ic, int oc) -> bool {
    return mm.inChannels == ic && mm.outChannels == oc &&
      mm.weights.size() == static_cast<size_t>(ic) * static_cast<size_t>(oc);
  };
  auto checkBias = [](const MatBiasLayerDesc& mb, int c) -> bool {
    return mb.numChannels == c && mb.weights.size() == static_cast<size_t>(c);
  };
  auto checkRms = [](const TransformerRMSNormDesc& rn, int c) -> bool {
    return rn.numChannels == c &&
      rn.weight.size() == static_cast<size_t>(c) &&
      std::fabs(static_cast<double>(rn.epsilon) - static_cast<double>(kRmsEps)) <= 1.0e-9;
  };

  if(!checkConv(tr.initialConv, 3, 3, 22, kCOut)) return fail("trunk.initialConv != 3x3 22->768");
  if(!checkMM(tr.initialMatMul, 19, kCOut)) return fail("trunk.initialMatMul != 19->768");
  if(!checkBN(tr.trunkTipBN, kCOut)) return fail("trunk.trunkTipBN != 768");
  if(tr.trunkTipActivation.activation != ACTIVATION_SILU) return fail("trunk.trunkTipActivation != SiLU");

  for(int oi = 0; oi < kNumOuter; ++oi) {
    if(tr.blocks[static_cast<size_t>(oi)].first != NESTED_BOTTLENECK_BLOCK_KIND)
      return fail("outer[" + std::to_string(oi) + "] not NESTED_BOTTLENECK");
    const auto* nb = static_cast<const NestedBottleneckResidualBlockDesc*>(
      tr.blocks[static_cast<size_t>(oi)].second.get()
    );
    if(nb == nullptr) return fail("outer[" + std::to_string(oi) + "] null");
    if(!checkBN(nb->preBN, kCOut) || nb->preActivation.activation != ACTIVATION_SILU)
      return fail("outer[" + std::to_string(oi) + "].preBN/SiLU mismatch");
    if(!checkConv(nb->preConv, 1, 1, kCOut, kCIn))
      return fail("outer[" + std::to_string(oi) + "].preConv != 1x1 768->384");
    if(!checkBN(nb->postBN, kCIn) || nb->postActivation.activation != ACTIVATION_SILU)
      return fail("outer[" + std::to_string(oi) + "].postBN/SiLU mismatch");
    if(!checkConv(nb->postConv, 1, 1, kCIn, kCOut))
      return fail("outer[" + std::to_string(oi) + "].postConv != 1x1 384->768");
    if(static_cast<int>(nb->blocks.size()) != 2 * kNumInnerPer)
      return fail("outer[" + std::to_string(oi) + "] inner block count != 6");
    out.outer[oi] = nb;

    for(int ii = 0; ii < kNumInnerPer; ++ii) {
      int li = oi * kNumInnerPer + ii;
      const auto& abPair = nb->blocks[static_cast<size_t>(2 * ii)];
      const auto& fbPair = nb->blocks[static_cast<size_t>(2 * ii + 1)];
      if(abPair.first != TRANSFORMER_ATTENTION_BLOCK_KIND)
        return fail("layer[" + std::to_string(li) + "] not TRANSFORMER_ATTENTION");
      if(fbPair.first != TRANSFORMER_FFN_BLOCK_KIND)
        return fail("layer[" + std::to_string(li) + "] not TRANSFORMER_FFN");
      const auto* ab = static_cast<const TransformerAttentionDesc*>(abPair.second.get());
      const auto* fb = static_cast<const TransformerFFNDesc*>(fbPair.second.get());
      if(ab == nullptr || fb == nullptr) return fail("layer[" + std::to_string(li) + "] null");

      if(ab->numHeads != kHeads || ab->numKVHeads != kHeads)
        return fail("attn[" + std::to_string(li) + "] heads != 12/12");
      if(ab->qHeadDim != kHeadDim || ab->vHeadDim != kHeadDim)
        return fail("attn[" + std::to_string(li) + "] headDim != 32");
      if(!checkRms(ab->preLN, kCIn))
        return fail("attn[" + std::to_string(li) + "] preLN mismatch (eps=" + std::to_string(ab->preLN.epsilon) + ", expected 1e-6)");
      if(!checkMM(ab->qProj, kCIn, kCIn) || !checkMM(ab->kProj, kCIn, kCIn) ||
         !checkMM(ab->vProj, kCIn, kCIn) || !checkMM(ab->outProj, kCIn, kCIn))
        return fail("attn[" + std::to_string(li) + "] QKV/O proj shape != 384x384");
      if(ab->useRope) {
        if(ab->learnableRope) {
          if(ab->ropeNumKVHeads != kHeads || ab->ropeNumPairs != kHalfDim)
            return fail("attn[" + std::to_string(li) + "] learnable RoPE head/pair mismatch");
          if(ab->ropeFreqs.size() != static_cast<size_t>(kHeads) * kHalfDim * 2ULL)
            return fail("attn[" + std::to_string(li) + "] ropeFreqs size mismatch");
        } else {
          if(isNonFiniteF32Bits(ab->ropeTheta) || ab->ropeTheta <= 0.0f)
            return fail("attn[" + std::to_string(li) + "] invalid ropeTheta");
        }
      }

      if(fb->numChannels != kCIn || fb->ffnChannels != kCFfn || !fb->useSwiGLU)
        return fail("ffn[" + std::to_string(li) + "] shape != 384/1152 SwiGLU");
      if(!checkRms(fb->preLN, kCIn))
        return fail("ffn[" + std::to_string(li) + "] preLN mismatch (eps=" + std::to_string(fb->preLN.epsilon) + ", expected 1e-6)");
      if(!checkMM(fb->linear1, kCIn, kCFfn) ||
         !checkMM(fb->linearGate, kCIn, kCFfn) ||
         !checkMM(fb->linear2, kCFfn, kCIn))
        return fail("ffn[" + std::to_string(li) + "] linear weight shape mismatch");

      out.attn[li] = ab;
      out.ffn[li] = fb;
    }
  }

  // Policy head checks
  const PolicyHeadDesc& ph = md.policyHead;
  const int polOc = ph.policyOutChannels;
  const int passMid = ph.gpoolToPassMul.outChannels;
  if(passMid <= 0) return fail("policyHead.passMid <= 0");
  if(!checkConv(ph.p1Conv, 1, 1, kCOut, 96)) return fail("policyHead.p1Conv != 1x1 768->96");
  if(!checkConv(ph.g1Conv, 1, 1, kCOut, 96)) return fail("policyHead.g1Conv != 1x1 768->96");
  if(!checkBN(ph.g1BN, 96) || ph.g1Activation.activation != ACTIVATION_SILU) return fail("policyHead.g1BN/SiLU mismatch");
  if(!checkMM(ph.gpoolToBiasMul, 288, 96)) return fail("policyHead.gpoolToBiasMul != 288->96");
  if(!checkBN(ph.p1BN, 96) || ph.p1Activation.activation != ACTIVATION_SILU) return fail("policyHead.p1BN/SiLU mismatch");
  if(!checkConv(ph.p2Conv, 1, 1, 96, polOc)) return fail("policyHead.p2Conv != 1x1 96->polOc");
  if(!checkMM(ph.gpoolToPassMul, 288, passMid)) return fail("policyHead.gpoolToPassMul mismatch");
  if(!checkBias(ph.gpoolToPassBias, passMid)) return fail("policyHead.gpoolToPassBias mismatch");
  if(ph.passActivation.activation != ACTIVATION_SILU) return fail("policyHead.passActivation != SiLU");
  if(!checkMM(ph.gpoolToPassMul2, passMid, polOc)) return fail("policyHead.gpoolToPassMul2 mismatch");

  // Value head checks
  const ValueHeadDesc& vh = md.valueHead;
  const int v2C = vh.v2Mul.outChannels;
  if(v2C <= 0) return fail("valueHead.v2C <= 0");
  if(!checkConv(vh.v1Conv, 1, 1, kCOut, 192)) return fail("valueHead.v1Conv != 1x1 768->192");
  if(!checkBN(vh.v1BN, 192) || vh.v1Activation.activation != ACTIVATION_SILU) return fail("valueHead.v1BN/SiLU mismatch");
  if(!checkMM(vh.v2Mul, 576, v2C) || !checkBias(vh.v2Bias, v2C)) return fail("valueHead.v2Mul/Bias mismatch");
  if(vh.v2Activation.activation != ACTIVATION_SILU) return fail("valueHead.v2Activation != SiLU");
  if(!checkMM(vh.v3Mul, v2C, 3) || !checkBias(vh.v3Bias, 3)) return fail("valueHead.v3Mul/Bias mismatch");
  if(!checkMM(vh.sv3Mul, v2C, 6) || !checkBias(vh.sv3Bias, 6)) return fail("valueHead.sv3Mul/Bias mismatch");
  if(!checkConv(vh.vOwnershipConv, 1, 1, 192, 1)) return fail("valueHead.vOwnershipConv != 1x1 192->1");

  return true;
}

void decompressTemplatesBlob(std::vector<uint8_t>& rawBlob) {
  rawBlob.resize(KataGoPjrtMosaic::kMosaicBlobRawBytes);
  uLongf dstLen = static_cast<uLongf>(rawBlob.size());
  int zrc = uncompress(
    rawBlob.data(),
    &dstLen,
    KataGoPjrtMosaic::kMosaicBlobZlib,
    static_cast<uLong>(KataGoPjrtMosaic::kMosaicBlobZlibBytes)
  );
  if(zrc != Z_OK || dstLen != KataGoPjrtMosaic::kMosaicBlobRawBytes) {
    throw StringError("PJRT Mosaic: zlib decompression of embedded BT4 templates failed");
  }
}

void buildPatchedBackendConfigs(
  const std::vector<uint8_t>& rawBlob,
  int runBatchSize,
  std::string outConfigs[7]
) {
  for(int i = 0; i < 7; ++i) {
    const auto& tm = KataGoPjrtMosaic::kMosaicTemplates[i];
    if(runBatchSize <= 0 || (runBatchSize % tm.bTile) != 0) {
      throw StringError("PJRT Mosaic: runBatchSize must be positive multiple of bTile");
    }
    if(tm.blobOffset + tm.bytecodeLen > rawBlob.size() || tm.gridByteOffset + 8u > tm.bytecodeLen) {
      throw StringError("PJRT Mosaic: template metadata out of bounds");
    }
    std::vector<uint8_t> bc(
      rawBlob.begin() + static_cast<ptrdiff_t>(tm.blobOffset),
      rawBlob.begin() + static_cast<ptrdiff_t>(tm.blobOffset + tm.bytecodeLen)
    );
    int64_t origGrid = 0;
    std::memcpy(&origGrid, bc.data() + tm.gridByteOffset, sizeof(int64_t));
    if(origGrid != 10LL) {
      throw StringError("PJRT Mosaic: template grid int64 sentinel mismatch (expected 10)");
    }
    int64_t newGrid = static_cast<int64_t>(runBatchSize / tm.bTile);
    std::memcpy(bc.data() + tm.gridByteOffset, &newGrid, sizeof(int64_t));

    std::ostringstream js;
    js << "{\"custom_call_config\":{\"body\":\"" << base64Encode(bc.data(), bc.size())
       << "\",\"serialization_format\":1,\"needs_layout_passes\":true,\"disable_bounds_checks\":true},"
       << "\"scoped_memory_configs\":[{\"memory_space\":1,\"offset\":0,\"size\":" << tm.scopedVmemBytes << "}]}";
    outConfigs[i] = mlirEscape(js.str());
  }
}

int findTemplateRoleIndex(const char* role) {
  for(int i = 0; i < 7; ++i) {
    if(std::strcmp(KataGoPjrtMosaic::kMosaicTemplates[i].role, role) == 0) return i;
  }
  throw StringError(std::string("PJRT Mosaic: unknown template role ") + role);
}

// Play legal clustered moves on a KataGo Board/BoardHistory (zero suicide/0-liberty asserts!)
void playLegalClusteredMoves(
  Board& board, BoardHistory& hist, Player& nextPla, int nMoves, SplitMix64& rng
) {
  const int bx = board.x_size;
  const int by = board.y_size;
  std::vector<Loc> played;
  played.reserve(static_cast<size_t>(nMoves));
  for(int mv = 0; mv < nMoves; ++mv) {
    Loc chosen = Board::NULL_LOC;
    // Try clustered neighbors around recent stones first (75% probability)
    if(!played.empty() && rng.nextInt(0, 4) < 3) {
      for(int tries = 0; tries < 24; ++tries) {
        Loc anchor = played[static_cast<size_t>(rng.nextInt(0, static_cast<int>(played.size())))];
        int ax = Location::getX(anchor, bx);
        int ay = Location::getY(anchor, bx);
        int nx = std::clamp(ax + rng.nextInt(-2, 3), 0, bx - 1);
        int ny = std::clamp(ay + rng.nextInt(-2, 3), 0, by - 1);
        Loc cand = Location::getLoc(nx, ny, bx);
        if(board.colors[cand] == C_EMPTY && hist.isLegal(board, cand, nextPla)) {
          chosen = cand;
          break;
        }
      }
    }
    // Fallback to uniform random legal move
    if(chosen == Board::NULL_LOC) {
      for(int tries = 0; tries < 48; ++tries) {
        int nx = rng.nextInt(0, bx);
        int ny = rng.nextInt(0, by);
        Loc cand = Location::getLoc(nx, ny, bx);
        if(board.colors[cand] == C_EMPTY && hist.isLegal(board, cand, nextPla)) {
          chosen = cand;
          break;
        }
      }
    }
    if(chosen == Board::NULL_LOC) break;
    hist.makeBoardMoveAssumeLegal(board, chosen, nextPla, nullptr);
    played.push_back(chosen);
    nextPla = getOpp(nextPla);
  }
}

struct QbinHeader {
  uint32_t magic;
  uint32_t schemaVer;
  char sha256[64];
  uint64_t payloadBytes;
  uint32_t payloadCrc32;
  uint32_t reserved;
};
static_assert(sizeof(QbinHeader) == 88, "QbinHeader layout mismatch");
static_assert(sizeof(float) == 4 && sizeof(int8_t) == 1, "Qbin payload element size assumption");

size_t qbinExpectedPayloadBytes() {
  return
    (static_cast<size_t>(kNumOuter) * kCIn) * sizeof(int8_t) +
    (static_cast<size_t>(kNumLayers) * 2ULL) * sizeof(float) +
    (static_cast<size_t>(kNumLayers) * kNQkv * kCIn) * sizeof(int8_t) +
    (static_cast<size_t>(kNumLayers) * kNWgu * kCIn) * sizeof(int8_t) +
    (static_cast<size_t>(kNumLayers) * kNQkv) * sizeof(float) +
    (static_cast<size_t>(kNumLayers) * kNWgu) * sizeof(float);
}

bool validateMosaicQuantCache(const MosaicQuantCache& cache) {
  if(cache.rotSigns.size() != static_cast<size_t>(kNumOuter) * kCIn) return false;
  if(cache.cQkv.size() != static_cast<size_t>(kNumLayers)) return false;
  if(cache.cWgu.size() != static_cast<size_t>(kNumLayers)) return false;
  if(cache.wqkvI8.size() != static_cast<size_t>(kNumLayers) * kNQkv * kCIn) return false;
  if(cache.wguI8.size() != static_cast<size_t>(kNumLayers) * kNWgu * kCIn) return false;
  if(cache.wsQkv.size() != static_cast<size_t>(kNumLayers) * kNQkv) return false;
  if(cache.wsGu.size() != static_cast<size_t>(kNumLayers) * kNWgu) return false;
  for(int8_t s : cache.rotSigns) {
    if(s != 1 && s != -1) return false;
  }
  if(hasAnyNonFiniteF32(cache.cQkv.data(), cache.cQkv.size()) ||
     hasAnyNonFiniteF32(cache.cWgu.data(), cache.cWgu.size()) ||
     hasAnyNonFiniteF32(cache.wsQkv.data(), cache.wsQkv.size()) ||
     hasAnyNonFiniteF32(cache.wsGu.data(), cache.wsGu.size())) {
    return false;
  }
  for(int i = 0; i < kNumLayers; ++i) {
    const float cq = cache.cQkv[static_cast<size_t>(i)];
    const float cg = cache.cWgu[static_cast<size_t>(i)];
    if(cq < 1.0e-5f || cq > 1.0e5f || cg < 1.0e-5f || cg > 1.0e5f) return false;
  }
  for(float v : cache.wsQkv) {
    if(v <= 0.0f || v > 1.0e5f) return false;
  }
  for(float v : cache.wsGu) {
    if(v <= 0.0f || v > 1.0e5f) return false;
  }
  return true;
}

bool isValidSha256Hex(const std::string& sha) {
  if(sha.size() != 64) return false;
  for(char c : sha) {
    const bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
    if(!ok) return false;
  }
  return true;
}

uint32_t crc32Checked(const uint8_t* data, size_t len) {
  uLong crc = crc32(0L, Z_NULL, 0);
  size_t off = 0;
  constexpr size_t kChunk = 1u << 30;  // Safe 1 GiB chunks well below 32-bit zlib uInt max
  while(off < len) {
    const uInt n = static_cast<uInt>(std::min(kChunk, len - off));
    crc = crc32(crc, data + off, n);
    off += static_cast<size_t>(n);
  }
  return static_cast<uint32_t>(crc);
}

void serializeQbinPayload(const MosaicQuantCache& cache, std::vector<uint8_t>& out) {
  out.resize(qbinExpectedPayloadBytes());
  size_t off = 0;
  auto put = [&](const void* p, size_t n) {
    std::memcpy(out.data() + off, p, n);
    off += n;
  };
  put(cache.rotSigns.data(), cache.rotSigns.size() * sizeof(int8_t));
  put(cache.cQkv.data(), cache.cQkv.size() * sizeof(float));
  put(cache.cWgu.data(), cache.cWgu.size() * sizeof(float));
  put(cache.wqkvI8.data(), cache.wqkvI8.size() * sizeof(int8_t));
  put(cache.wguI8.data(), cache.wguI8.size() * sizeof(int8_t));
  put(cache.wsQkv.data(), cache.wsQkv.size() * sizeof(float));
  put(cache.wsGu.data(), cache.wsGu.size() * sizeof(float));
}

bool deserializeQbinPayload(const std::vector<uint8_t>& in, MosaicQuantCache& cache) {
  if(in.size() != qbinExpectedPayloadBytes()) return false;
  MosaicQuantCache tmp;
  tmp.rotSigns.resize(static_cast<size_t>(kNumOuter) * kCIn);
  tmp.cQkv.resize(kNumLayers);
  tmp.cWgu.resize(kNumLayers);
  tmp.wqkvI8.resize(static_cast<size_t>(kNumLayers) * kNQkv * kCIn);
  tmp.wguI8.resize(static_cast<size_t>(kNumLayers) * kNWgu * kCIn);
  tmp.wsQkv.resize(static_cast<size_t>(kNumLayers) * kNQkv);
  tmp.wsGu.resize(static_cast<size_t>(kNumLayers) * kNWgu);
  size_t off = 0;
  auto get = [&](void* p, size_t n) {
    std::memcpy(p, in.data() + off, n);
    off += n;
  };
  get(tmp.rotSigns.data(), tmp.rotSigns.size() * sizeof(int8_t));
  get(tmp.cQkv.data(), tmp.cQkv.size() * sizeof(float));
  get(tmp.cWgu.data(), tmp.cWgu.size() * sizeof(float));
  get(tmp.wqkvI8.data(), tmp.wqkvI8.size() * sizeof(int8_t));
  get(tmp.wguI8.data(), tmp.wguI8.size() * sizeof(int8_t));
  get(tmp.wsQkv.data(), tmp.wsQkv.size() * sizeof(float));
  get(tmp.wsGu.data(), tmp.wsGu.size() * sizeof(float));

  if(!validateMosaicQuantCache(tmp)) return false;
  tmp.fromDisk = true;
  cache = std::move(tmp);
  return true;
}

std::atomic<uint64_t> gQbinTmpSeq{0};

}  // namespace

PjrtMosaicMode parsePjrtMosaicMode(const std::string& raw) {
  std::string low = Global::toLower(Global::trim(raw));
  if(low == "auto") return PjrtMosaicMode::Auto;
  if(low == "off" || low == "false" || low == "none" || low == "0") return PjrtMosaicMode::Off;
  if(low == "bf16") return PjrtMosaicMode::Bf16;
  if(low == "mixed16") return PjrtMosaicMode::Mixed16;
  if(low == "mixed6") return PjrtMosaicMode::Mixed6;
  if(low == "int8") return PjrtMosaicMode::Int8;
  throw StringError(
    "PJRT: invalid pjrtMosaicMode '" + raw +
    "' (expected one of: auto, off, bf16, mixed16, mixed6, int8)"
  );
}

PjrtMosaicMode resolvePjrtMosaicMode(PjrtMosaicMode mode) {
  if(mode == PjrtMosaicMode::Auto) return PjrtMosaicMode::Bf16;
  return mode;
}

const char* pjrtMosaicModeToString(PjrtMosaicMode mode) {
  switch(mode) {
    case PjrtMosaicMode::Off: return "off";
    case PjrtMosaicMode::Auto: return "auto";
    case PjrtMosaicMode::Bf16: return "bf16";
    case PjrtMosaicMode::Mixed16: return "mixed16";
    case PjrtMosaicMode::Mixed6: return "mixed6";
    case PjrtMosaicMode::Int8: return "int8";
    default: return "unknown";
  }
}

bool matchesMosaicTf3B11C768(const ModelDesc& md, std::string* failReason) {
  ParsedTf3Refs refs{};
  return extractTf3Refs(md, refs, failReason);
}

void generateMosaicCalibBoards64(
  std::vector<float>& outSpatialNchw,
  std::vector<float>& outGlobal
) {
  Board::initHash();
  constexpr int kNumBoards = 64;
  constexpr size_t kSpatialElts = 22ULL * 19ULL * 19ULL;
  constexpr size_t kGlobalElts = 19ULL;
  outSpatialNchw.assign(static_cast<size_t>(kNumBoards) * kSpatialElts, 0.0f);
  outGlobal.assign(static_cast<size_t>(kNumBoards) * kGlobalElts, 0.0f);

  Rules rules = Rules::getTrompTaylorish();
  rules.komi = 7.5f;
  MiscNNInputParams nnParams;
  SplitMix64 rng(20267777ULL);

  int bIdx = 0;
  auto emitBoard = [&](int bx, int by, int nMoves) {
    if(bIdx >= kNumBoards) {
      throw StringError("PJRT Mosaic: CleanCalib64 board count exceeds 64");
    }
    Board board(bx, by);
    BoardHistory hist(board, P_BLACK, rules, 0, BoardHistoryModes());
    Player nextPla = P_BLACK;
    if(nMoves > 0) playLegalClusteredMoves(board, hist, nextPla, nMoves, rng);
    NNInputs::fillRowV7(
      board, hist, nextPla, nnParams, 19, 19, /*useNHWC=*/false,
      outSpatialNchw.data() + static_cast<size_t>(bIdx) * kSpatialElts,
      outGlobal.data() + static_cast<size_t>(bIdx) * kGlobalElts
    );
    ++bIdx;
  };

  // CleanCalib64 exact composition (64 Mosaic-eligible boards: 40x 19x19, 17x 13x13, 7x 19x13):
  // 3 pure empty boards (19x19, 13x13, 19x13)
  emitBoard(19, 19, 0);
  emitBoard(13, 13, 0);
  emitBoard(19, 13, 0);
  // 5 ultra-early 1-4 move boards
  emitBoard(19, 19, 1);
  emitBoard(19, 19, 2);
  emitBoard(19, 19, 4);
  emitBoard(13, 13, 1);
  emitBoard(13, 13, 2);
  // 36 x 19x19 (8 opening, 14 midgame, 10 endgame, 4 extreme)
  for(int i = 0; i < 8; ++i) emitBoard(19, 19, rng.nextInt(6, 44));
  for(int i = 0; i < 14; ++i) emitBoard(19, 19, rng.nextInt(80, 190));
  for(int i = 0; i < 10; ++i) emitBoard(19, 19, rng.nextInt(200, 295));
  for(int i = 0; i < 4; ++i) emitBoard(19, 19, rng.nextInt(60, 270));
  // 14 x 13x13 (3 opening, 7 midgame, 4 endgame)
  for(int i = 0; i < 3; ++i) emitBoard(13, 13, rng.nextInt(6, 28));
  for(int i = 0; i < 7; ++i) emitBoard(13, 13, rng.nextInt(44, 96));
  for(int i = 0; i < 4; ++i) emitBoard(13, 13, rng.nextInt(104, 144));
  // 6 x 19x13 rectangular boards (2 opening, 2 midgame, 2 endgame)
  for(int i = 0; i < 2; ++i) emitBoard(19, 13, rng.nextInt(6, 32));
  for(int i = 0; i < 2; ++i) emitBoard(19, 13, rng.nextInt(55, 135));
  for(int i = 0; i < 2; ++i) emitBoard(19, 13, rng.nextInt(140, 200));
  if(bIdx != kNumBoards) {
    throw StringError("PJRT Mosaic: CleanCalib64 board count mismatch");
  }
}

StableHloConvertResult buildMosaicCalibCollector(const ModelDesc& md, int batchSize) {
  ParsedTf3Refs refs{};
  if(!extractTf3Refs(md, refs)) {
    throw StringError("PJRT Mosaic: buildMosaicCalibCollector called on incompatible ModelDesc");
  }
  const int64_t B = static_cast<int64_t>(batchSize);
  const int64_t SSub = 91;  // 0:361:4

  StableHloConvertResult res;
  res.usesInputMask = false;
  res.matchedAttnBlocks = kNumLayers;
  res.graphInputs.push_back({"InputSpatial", {B, 22, 19, 19}, PjrtDType::F32});
  res.graphInputs.push_back({"InputGlobal", {B, 19}, PjrtDType::F32});

  auto addW = [&](const std::string& nm, const std::vector<int64_t>& dims, PjrtDType dt) -> int {
    int argIdx = static_cast<int>(res.graphInputs.size() + res.weightParams.size());
    StableHloWeightParam wp;
    wp.name = nm;
    wp.dims = dims;
    wp.dtype = dt;
    res.weightParams.push_back(std::move(wp));
    return argIdx;
  };
  auto addF32 = [&](const std::string& nm, const std::vector<int64_t>& dims, const float* data, size_t n) -> int {
    if(hasAnyNonFiniteF32(data, n)) {
      throw StringError("PJRT Mosaic: non-finite F32 weight in " + nm);
    }
    int idx = addW(nm, dims, PjrtDType::F32);
    res.weightParams.back().f32Data.assign(data, data + n);
    return idx;
  };
  auto addBf16 = [&](const std::string& nm, const std::vector<int64_t>& dims, const float* data, size_t n) -> int {
    int idx = addW(nm, dims, PjrtDType::BF16);
    convertF32ToBf16Checked(data, n, res.weightParams.back().bf16Data, nm.c_str());
    return idx;
  };

  // Stem weights: initialConv [768, 22, 3, 3] -> HWIO [3, 3, 22, 768]
  std::vector<float> c3Hwio(3ULL * 3ULL * 22ULL * kCOut);
  const float* c3Src = md.trunk.initialConv.weights.data();
  for(int oc = 0; oc < kCOut; ++oc) {
    for(int ic = 0; ic < 22; ++ic) {
      for(int y = 0; y < 3; ++y) {
        for(int x = 0; x < 3; ++x) {
          c3Hwio[(((static_cast<size_t>(y) * 3 + x) * 22 + ic) * kCOut) + oc] =
            c3Src[((static_cast<size_t>(oc) * 22 + ic) * 3 + y) * 3 + x];
        }
      }
    }
  }
  int argC3 = addBf16("c_c3", {3, 3, 22, kCOut}, c3Hwio.data(), c3Hwio.size());
  int argGl = addBf16("c_gl", {19, kCOut}, md.trunk.initialMatMul.weights.data(), 19ULL * kCOut);

  int argBn768S[kNumOuter], argBn768B[kNumOuter], argWin[kNumOuter];
  int argBn384S[kNumOuter - 1], argBn384B[kNumOuter - 1], argWout[kNumOuter - 1];
  for(int oi = 0; oi < kNumOuter; ++oi) {
    argBn768S[oi] = addF32("cb7s_" + std::to_string(oi), {kCOut}, refs.outer[oi]->preBN.mergedScale.data(), kCOut);
    argBn768B[oi] = addF32("cb7b_" + std::to_string(oi), {kCOut}, refs.outer[oi]->preBN.mergedBias.data(), kCOut);
    // preConv [384, 768] -> transpose to [768, 384] for NHWC dot_general
    std::vector<float> winKn(static_cast<size_t>(kCOut) * kCIn);
    const float* pSrc = refs.outer[oi]->preConv.weights.data();
    for(int oc = 0; oc < kCIn; ++oc)
      for(int ic = 0; ic < kCOut; ++ic)
        winKn[static_cast<size_t>(ic) * kCIn + oc] = pSrc[static_cast<size_t>(oc) * kCOut + ic];
    argWin[oi] = addBf16("cwin_" + std::to_string(oi), {kCOut, kCIn}, winKn.data(), winKn.size());

    if(oi + 1 < kNumOuter) {
      argBn384S[oi] = addF32("cb3s_" + std::to_string(oi), {kCIn}, refs.outer[oi]->postBN.mergedScale.data(), kCIn);
      argBn384B[oi] = addF32("cb3b_" + std::to_string(oi), {kCIn}, refs.outer[oi]->postBN.mergedBias.data(), kCIn);
      // postConv [768, 384] -> transpose to [384, 768]
      std::vector<float> woutKn(static_cast<size_t>(kCIn) * kCOut);
      const float* oSrc = refs.outer[oi]->postConv.weights.data();
      for(int oc = 0; oc < kCOut; ++oc)
        for(int ic = 0; ic < kCIn; ++ic)
          woutKn[static_cast<size_t>(ic) * kCOut + oc] = oSrc[static_cast<size_t>(oc) * kCIn + ic];
      argWout[oi] = addBf16("cwout_" + std::to_string(oi), {kCIn, kCOut}, woutKn.data(), woutKn.size());
    }
  }

  // Per-layer unified 4-weight + half-swap RoPE
  int argWqkv[kNumLayers], argWo[kNumLayers], argWgu[kNumLayers], argWd[kNumLayers];
  int argRc[kNumLayers], argRs[kNumLayers];
  std::vector<float> wqkvBuf, wguBuf;
  for(int li = 0; li < kNumLayers; ++li) {
    buildWqkvEff(*refs.attn[li], wqkvBuf);
    // Fold 1/sqrt(32) into Q columns [0..383]
    for(int ic = 0; ic < kCIn; ++ic) {
      float* row = wqkvBuf.data() + static_cast<size_t>(ic) * kNQkv;
      for(int oc = 0; oc < kCIn; ++oc) row[oc] *= kScale11B;
    }
    argWqkv[li] = addBf16("cwqkv_" + std::to_string(li), {kCIn, kNQkv}, wqkvBuf.data(), wqkvBuf.size());
    argWo[li] = addBf16("cwo_" + std::to_string(li), {kCIn, kCIn}, refs.attn[li]->outProj.weights.data(), static_cast<size_t>(kCIn) * kCIn);

    // Standard concat [linear1, linearGate] * g_ffn -> [384, 2304]
    wguBuf.resize(static_cast<size_t>(kCIn) * kNWgu);
    const float* gf = refs.ffn[li]->preLN.weight.data();
    const float* l1 = refs.ffn[li]->linear1.weights.data();
    const float* lg = refs.ffn[li]->linearGate.weights.data();
    for(int ic = 0; ic < kCIn; ++ic) {
      float gic = gf[ic];
      float* dst = wguBuf.data() + static_cast<size_t>(ic) * kNWgu;
      const float* r1 = l1 + static_cast<size_t>(ic) * kCFfn;
      const float* rg = lg + static_cast<size_t>(ic) * kCFfn;
      for(int c = 0; c < kCFfn; ++c) dst[c] = r1[c] * gic;
      for(int c = 0; c < kCFfn; ++c) dst[kCFfn + c] = rg[c] * gic;
    }
    argWgu[li] = addBf16("cwgu_" + std::to_string(li), {kCIn, kNWgu}, wguBuf.data(), wguBuf.size());
    argWd[li] = addBf16("cwd_" + std::to_string(li), {kCFfn, kCIn}, refs.ffn[li]->linear2.weights.data(), static_cast<size_t>(kCFfn) * kCIn);

    argRc[li] = addW("crc_" + std::to_string(li), {kHeads, kSReal, kHalfDim}, PjrtDType::BF16);
    argRs[li] = addW("crs_" + std::to_string(li), {kHeads, kSReal, kHalfDim}, PjrtDType::BF16);
    buildRopePairBf16(
      *refs.attn[li], kSReal, /*layoutHsp=*/true,
      res.weightParams[static_cast<size_t>(argRc[li]) - res.graphInputs.size()].bf16Data,
      res.weightParams[static_cast<size_t>(argRs[li]) - res.graphInputs.size()].bf16Data
    );
  }

  std::ostringstream b;
  int vid = 0;
  auto tmp = [&](const char* pfx) { return "%" + std::string(pfx) + std::to_string(vid++); };
  auto silu = [&](const std::string& x, const std::vector<int64_t>& sh) {
    std::string ty = tensorTypeStr(sh, PjrtDType::F32);
    std::string sg = tmp("sg"), o = tmp("sl");
    b << "    " << sg << " = stablehlo.logistic " << x << " : " << ty << "\n";
    b << "    " << o << " = stablehlo.multiply " << x << ", " << sg << " : " << ty << "\n";
    return o;
  };

  // Mask & Stem
  std::string mSl = tmp("msl"), m361 = tmp("m361"), m3_768 = tmp("m768"), m3_384 = tmp("m384");
  std::string m4d = tmp("m4d"), c05 = tmp("c05"), mkGt = tmp("mkgt"), cNeg = tmp("cneg");
  std::string cZero = tmp("cz"), cNinf = tmp("cninf"), cEps = tmp("ceps"), cInvC = tmp("cinvc"), cTiny = tmp("ctiny");
  b << "    " << cZero << " = stablehlo.constant dense<0.000000e+00> : tensor<f32>\n";
  b << "    " << cNinf << " = stablehlo.constant dense<-3.40282347e+38> : tensor<f32>\n";
  b << "    " << cEps << " = stablehlo.constant dense<1.000000e-06> : " << tensorTypeStr({B, kSReal}, PjrtDType::F32) << "\n";
  b << "    " << cInvC << " = stablehlo.constant dense<2.60416674e-03> : " << tensorTypeStr({B, kSReal}, PjrtDType::F32) << "\n";
  b << "    " << cTiny << " = stablehlo.constant dense<1.000000e-30> : " << tensorTypeStr({B, kHeads, kSReal, 1}, PjrtDType::F32) << "\n";
  b << "    " << mSl << " = stablehlo.slice %arg0 [0:" << B << ", 0:1, 0:19, 0:19] : (" << tensorTypeStr({B, 22, 19, 19}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, 1, 19, 19}, PjrtDType::F32) << "\n";
  b << "    " << m361 << " = stablehlo.reshape " << mSl << " : (" << tensorTypeStr({B, 1, 19, 19}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, kSReal}, PjrtDType::F32) << "\n";
  b << "    " << m3_768 << " = stablehlo.broadcast_in_dim " << m361 << ", dims = [0, 1] : (" << tensorTypeStr({B, kSReal}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, kSReal, kCOut}, PjrtDType::F32) << "\n";
  b << "    " << m3_384 << " = stablehlo.broadcast_in_dim " << m361 << ", dims = [0, 1] : (" << tensorTypeStr({B, kSReal}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, kSReal, kCIn}, PjrtDType::F32) << "\n";
  b << "    " << m4d << " = stablehlo.broadcast_in_dim " << m361 << ", dims = [0, 3] : (" << tensorTypeStr({B, kSReal}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, kHeads, kSReal, kSReal}, PjrtDType::F32) << "\n";
  b << "    " << c05 << " = stablehlo.constant dense<5.000000e-01> : " << tensorTypeStr({B, kHeads, kSReal, kSReal}, PjrtDType::F32) << "\n";
  b << "    " << mkGt << " = stablehlo.compare GT, " << m4d << ", " << c05 << ", FLOAT : (" << tensorTypeStr({B, kHeads, kSReal, kSReal}, PjrtDType::F32) << ", " << tensorTypeStr({B, kHeads, kSReal, kSReal}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, kHeads, kSReal, kSReal}, PjrtDType::F32).replace(tensorTypeStr({B, kHeads, kSReal, kSReal}, PjrtDType::F32).size() - 4, 3, "i1") << "\n";
  b << "    " << cNeg << " = stablehlo.constant dense<-1.000000e+09> : " << tensorTypeStr({B, kHeads, kSReal, kSReal}, PjrtDType::F32) << "\n";

  std::string xsb = tmp("xsb"), xgb = tmp("xgb"), cv = tmp("cv"), cvr = tmp("cvr"), glm = tmp("glm"), glb = tmp("glb"), sta = tmp("sta"), ro = tmp("ro");
  b << "    " << xsb << " = stablehlo.convert %arg0 : (" << tensorTypeStr({B, 22, 19, 19}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, 22, 19, 19}, PjrtDType::BF16) << "\n";
  b << "    " << xgb << " = stablehlo.convert %arg1 : (" << tensorTypeStr({B, 19}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, 19}, PjrtDType::BF16) << "\n";
  b << "    " << cv << " = stablehlo.convolution(" << xsb << ", %arg" << argC3 << ") dim_numbers = [b, f, 0, 1]x[0, 1, i, o]->[b, 0, 1, f], window = {stride = [1, 1], pad = [[1, 1], [1, 1]], rhs_dilate = [1, 1]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64} : (" << tensorTypeStr({B, 22, 19, 19}, PjrtDType::BF16) << ", " << tensorTypeStr({3, 3, 22, kCOut}, PjrtDType::BF16) << ") -> " << tensorTypeStr({B, 19, 19, kCOut}, PjrtDType::F32) << "\n";
  b << "    " << cvr << " = stablehlo.reshape " << cv << " : (" << tensorTypeStr({B, 19, 19, kCOut}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, kSReal, kCOut}, PjrtDType::F32) << "\n";
  b << "    " << glm << " = stablehlo.dot_general " << xgb << ", %arg" << argGl << ", contracting_dims = [1] x [0] : (" << tensorTypeStr({B, 19}, PjrtDType::BF16) << ", " << tensorTypeStr({19, kCOut}, PjrtDType::BF16) << ") -> " << tensorTypeStr({B, kCOut}, PjrtDType::F32) << "\n";
  b << "    " << glb << " = stablehlo.broadcast_in_dim " << glm << ", dims = [0, 2] : (" << tensorTypeStr({B, kCOut}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, kSReal, kCOut}, PjrtDType::F32) << "\n";
  b << "    " << sta << " = stablehlo.add " << cvr << ", " << glb << " : " << tensorTypeStr({B, kSReal, kCOut}, PjrtDType::F32) << "\n";
  b << "    " << ro << " = stablehlo.multiply " << sta << ", " << m3_768 << " : " << tensorTypeStr({B, kSReal, kCOut}, PjrtDType::F32) << "\n";

  std::vector<std::string> xqSlices, xgSlices;
  xqSlices.reserve(kNumLayers);
  xgSlices.reserve(kNumLayers);

  auto emitRmsNorm = [&](const std::string& xIn, std::string& outNormF32, std::string& outSubBf16) {
    std::string sq = tmp("rsq"), sm = tmp("rsm"), mn = tmp("rmn"), ad = tmp("rad"), rsq = tmp("rrsq"), bc = tmp("rbc"), nm = tmp("rnm");
    b << "    " << sq << " = stablehlo.multiply " << xIn << ", " << xIn << " : " << tensorTypeStr({B, kSReal, kCIn}, PjrtDType::F32) << "\n";
    b << "    " << sm << " = stablehlo.reduce(" << sq << " init: " << cZero << ") applies stablehlo.add across dimensions = [2] : (" << tensorTypeStr({B, kSReal, kCIn}, PjrtDType::F32) << ", tensor<f32>) -> " << tensorTypeStr({B, kSReal}, PjrtDType::F32) << "\n";
    b << "    " << mn << " = stablehlo.multiply " << sm << ", " << cInvC << " : " << tensorTypeStr({B, kSReal}, PjrtDType::F32) << "\n";
    b << "    " << ad << " = stablehlo.add " << mn << ", " << cEps << " : " << tensorTypeStr({B, kSReal}, PjrtDType::F32) << "\n";
    b << "    " << rsq << " = stablehlo.rsqrt " << ad << " : " << tensorTypeStr({B, kSReal}, PjrtDType::F32) << "\n";
    b << "    " << bc << " = stablehlo.broadcast_in_dim " << rsq << ", dims = [0, 1] : (" << tensorTypeStr({B, kSReal}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, kSReal, kCIn}, PjrtDType::F32) << "\n";
    b << "    " << nm << " = stablehlo.multiply " << xIn << ", " << bc << " : " << tensorTypeStr({B, kSReal, kCIn}, PjrtDType::F32) << "\n";
    outNormF32 = tmp("rnmk");
    b << "    " << outNormF32 << " = stablehlo.multiply " << nm << ", " << m3_384 << " : " << tensorTypeStr({B, kSReal, kCIn}, PjrtDType::F32) << "\n";
    std::string sl = tmp("rsub"), rs = tmp("rrsh");
    b << "    " << sl << " = stablehlo.slice " << outNormF32 << " [0:" << B << ", 0:361:4, 0:384] : (" << tensorTypeStr({B, kSReal, kCIn}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, SSub, kCIn}, PjrtDType::F32) << "\n";
    b << "    " << rs << " = stablehlo.reshape " << sl << " : (" << tensorTypeStr({B, SSub, kCIn}, PjrtDType::F32) << ") -> " << tensorTypeStr({1, B * SSub, kCIn}, PjrtDType::F32) << "\n";
    outSubBf16 = tmp("rsubb");
    b << "    " << outSubBf16 << " = stablehlo.convert " << rs << " : (" << tensorTypeStr({1, B * SSub, kCIn}, PjrtDType::F32) << ") -> " << tensorTypeStr({1, B * SSub, kCIn}, PjrtDType::BF16) << "\n";
  };

  auto emitRopeHalf = [&](const std::string& xBhsp, const std::string& cBc, const std::string& sBc) -> std::string {
    std::string x0 = tmp("rx0"), x1 = tmp("rx1"), a0 = tmp("ra0"), a1 = tmp("ra1"), b0 = tmp("rb0"), b1 = tmp("rb1"), y0 = tmp("ry0"), y1 = tmp("ry1"), y = tmp("ry");
    std::string halfTy = tensorTypeStr({B, kHeads, kSReal, kHalfDim}, PjrtDType::BF16);
    std::string fullTy = tensorTypeStr({B, kHeads, kSReal, kHeadDim}, PjrtDType::BF16);
    b << "    " << x0 << " = stablehlo.slice " << xBhsp << " [0:" << B << ", 0:12, 0:361, 0:16] : (" << fullTy << ") -> " << halfTy << "\n";
    b << "    " << x1 << " = stablehlo.slice " << xBhsp << " [0:" << B << ", 0:12, 0:361, 16:32] : (" << fullTy << ") -> " << halfTy << "\n";
    b << "    " << a0 << " = stablehlo.multiply " << x0 << ", " << cBc << " : " << halfTy << "\n";
    b << "    " << a1 << " = stablehlo.multiply " << x1 << ", " << sBc << " : " << halfTy << "\n";
    b << "    " << y0 << " = stablehlo.subtract " << a0 << ", " << a1 << " : " << halfTy << "\n";
    b << "    " << b0 << " = stablehlo.multiply " << x1 << ", " << cBc << " : " << halfTy << "\n";
    b << "    " << b1 << " = stablehlo.multiply " << x0 << ", " << sBc << " : " << halfTy << "\n";
    b << "    " << y1 << " = stablehlo.add " << b0 << ", " << b1 << " : " << halfTy << "\n";
    b << "    " << y << " = stablehlo.concatenate " << y0 << ", " << y1 << ", dim = 3 : (" << halfTy << ", " << halfTy << ") -> " << fullTy << "\n";
    return y;
  };

  for(int oi = 0; oi < kNumOuter; ++oi) {
    // Outer preBN + SiLU + mask + preConv
    std::string bs = tmp("bs"), bb = tmp("bb"), sc = tmp("sc"), bn = tmp("bn"), xom = tmp("xom"), xob = tmp("xob"), ri0 = tmp("ri0"), ri = tmp("ri");
    b << "    " << bs << " = stablehlo.broadcast_in_dim %arg" << argBn768S[oi] << ", dims = [2] : (" << tensorTypeStr({kCOut}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, kSReal, kCOut}, PjrtDType::F32) << "\n";
    b << "    " << bb << " = stablehlo.broadcast_in_dim %arg" << argBn768B[oi] << ", dims = [2] : (" << tensorTypeStr({kCOut}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, kSReal, kCOut}, PjrtDType::F32) << "\n";
    b << "    " << sc << " = stablehlo.multiply " << ro << ", " << bs << " : " << tensorTypeStr({B, kSReal, kCOut}, PjrtDType::F32) << "\n";
    b << "    " << bn << " = stablehlo.add " << sc << ", " << bb << " : " << tensorTypeStr({B, kSReal, kCOut}, PjrtDType::F32) << "\n";
    std::string actO = silu(bn, {B, kSReal, kCOut});
    b << "    " << xom << " = stablehlo.multiply " << actO << ", " << m3_768 << " : " << tensorTypeStr({B, kSReal, kCOut}, PjrtDType::F32) << "\n";
    b << "    " << xob << " = stablehlo.convert " << xom << " : (" << tensorTypeStr({B, kSReal, kCOut}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, kSReal, kCOut}, PjrtDType::BF16) << "\n";
    b << "    " << ri0 << " = stablehlo.dot_general " << xob << ", %arg" << argWin[oi] << ", contracting_dims = [2] x [0] : (" << tensorTypeStr({B, kSReal, kCOut}, PjrtDType::BF16) << ", " << tensorTypeStr({kCOut, kCIn}, PjrtDType::BF16) << ") -> " << tensorTypeStr({B, kSReal, kCIn}, PjrtDType::F32) << "\n";
    b << "    " << ri << " = stablehlo.multiply " << ri0 << ", " << m3_384 << " : " << tensorTypeStr({B, kSReal, kCIn}, PjrtDType::F32) << "\n";

    for(int ii = 0; ii < kNumInnerPer; ++ii) {
      int li = oi * kNumInnerPer + ii;
      std::string xbF, xqSub;
      emitRmsNorm(ri, xbF, xqSub);
      xqSlices.push_back(xqSub);

      std::string xb = tmp("xb"), qkvF = tmp("qkvf"), qkvB = tmp("qkvb");
      b << "    " << xb << " = stablehlo.convert " << xbF << " : (" << tensorTypeStr({B, kSReal, kCIn}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, kSReal, kCIn}, PjrtDType::BF16) << "\n";
      b << "    " << qkvF << " = stablehlo.dot_general " << xb << ", %arg" << argWqkv[li] << ", contracting_dims = [2] x [0] : (" << tensorTypeStr({B, kSReal, kCIn}, PjrtDType::BF16) << ", " << tensorTypeStr({kCIn, kNQkv}, PjrtDType::BF16) << ") -> " << tensorTypeStr({B, kSReal, kNQkv}, PjrtDType::F32) << "\n";
      b << "    " << qkvB << " = stablehlo.convert " << qkvF << " : (" << tensorTypeStr({B, kSReal, kNQkv}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, kSReal, kNQkv}, PjrtDType::BF16) << "\n";

      auto splitHead = [&](int startC) -> std::string {
        std::string sl = tmp("qsl"), rs = tmp("qrs"), tr = tmp("qtr");
        b << "    " << sl << " = stablehlo.slice " << qkvB << " [0:" << B << ", 0:361, " << startC << ":" << (startC + kCIn) << "] : (" << tensorTypeStr({B, kSReal, kNQkv}, PjrtDType::BF16) << ") -> " << tensorTypeStr({B, kSReal, kCIn}, PjrtDType::BF16) << "\n";
        b << "    " << rs << " = stablehlo.reshape " << sl << " : (" << tensorTypeStr({B, kSReal, kCIn}, PjrtDType::BF16) << ") -> " << tensorTypeStr({B, kSReal, kHeads, kHeadDim}, PjrtDType::BF16) << "\n";
        b << "    " << tr << " = stablehlo.transpose " << rs << ", dims = [0, 2, 1, 3] : (" << tensorTypeStr({B, kSReal, kHeads, kHeadDim}, PjrtDType::BF16) << ") -> " << tensorTypeStr({B, kHeads, kSReal, kHeadDim}, PjrtDType::BF16) << "\n";
        return tr;
      };
      std::string qh = splitHead(0), kh = splitHead(kCIn), vh = splitHead(2 * kCIn);
      std::string rcBc = tmp("rcbc"), rsBc = tmp("rsbc");
      b << "    " << rcBc << " = stablehlo.broadcast_in_dim %arg" << argRc[li] << ", dims = [1, 2, 3] : (" << tensorTypeStr({kHeads, kSReal, kHalfDim}, PjrtDType::BF16) << ") -> " << tensorTypeStr({B, kHeads, kSReal, kHalfDim}, PjrtDType::BF16) << "\n";
      b << "    " << rsBc << " = stablehlo.broadcast_in_dim %arg" << argRs[li] << ", dims = [1, 2, 3] : (" << tensorTypeStr({kHeads, kSReal, kHalfDim}, PjrtDType::BF16) << ") -> " << tensorTypeStr({B, kHeads, kSReal, kHalfDim}, PjrtDType::BF16) << "\n";
      std::string qr = emitRopeHalf(qh, rcBc, rsBc);
      std::string kr = emitRopeHalf(kh, rcBc, rsBc);

      std::string scA = tmp("sca"), scM = tmp("scm"), mx1 = tmp("mx1"), mxB = tmp("mxb"), sub = tmp("sub"), ex0 = tmp("ex0"), ex = tmp("ex");
      std::string sm1 = tmp("sm1"), smR = tmp("smr"), smS = tmp("sms"), smB = tmp("smb"), prF = tmp("prf"), prB = tmp("prb");
      std::string sv = tmp("sv"), svT = tmp("svt"), aoF = tmp("aof"), aoM = tmp("aom"), aoB = tmp("aob"), oP = tmp("op"), oM = tmp("om"), ri1 = tmp("ri1");
      std::string ty4 = tensorTypeStr({B, kHeads, kSReal, kSReal}, PjrtDType::F32);
      std::string ty4i1 = ty4;
      ty4i1.replace(ty4i1.size() - 4, 3, "i1");
      b << "    " << scA << " = stablehlo.dot_general " << qr << ", " << kr << ", batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [3] : (" << tensorTypeStr({B, kHeads, kSReal, kHeadDim}, PjrtDType::BF16) << ", " << tensorTypeStr({B, kHeads, kSReal, kHeadDim}, PjrtDType::BF16) << ") -> " << ty4 << "\n";
      b << "    " << scM << " = stablehlo.select " << mkGt << ", " << scA << ", " << cNeg << " : " << ty4i1 << ", " << ty4 << "\n";
      b << "    " << mx1 << " = stablehlo.reduce(" << scM << " init: " << cNinf << ") applies stablehlo.maximum across dimensions = [3] : (" << ty4 << ", tensor<f32>) -> " << tensorTypeStr({B, kHeads, kSReal}, PjrtDType::F32) << "\n";
      b << "    " << mxB << " = stablehlo.broadcast_in_dim " << mx1 << ", dims = [0, 1, 2] : (" << tensorTypeStr({B, kHeads, kSReal}, PjrtDType::F32) << ") -> " << ty4 << "\n";
      b << "    " << sub << " = stablehlo.subtract " << scM << ", " << mxB << " : " << ty4 << "\n";
      b << "    " << ex0 << " = stablehlo.exponential " << sub << " : " << ty4 << "\n";
      b << "    " << ex << " = stablehlo.multiply " << ex0 << ", " << m4d << " : " << ty4 << "\n";
      b << "    " << sm1 << " = stablehlo.reduce(" << ex << " init: " << cZero << ") applies stablehlo.add across dimensions = [3] : (" << ty4 << ", tensor<f32>) -> " << tensorTypeStr({B, kHeads, kSReal}, PjrtDType::F32) << "\n";
      b << "    " << smR << " = stablehlo.reshape " << sm1 << " : (" << tensorTypeStr({B, kHeads, kSReal}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, kHeads, kSReal, 1}, PjrtDType::F32) << "\n";
      b << "    " << smS << " = stablehlo.maximum " << smR << ", " << cTiny << " : " << tensorTypeStr({B, kHeads, kSReal, 1}, PjrtDType::F32) << "\n";
      b << "    " << smB << " = stablehlo.broadcast_in_dim " << smS << ", dims = [0, 1, 2, 3] : (" << tensorTypeStr({B, kHeads, kSReal, 1}, PjrtDType::F32) << ") -> " << ty4 << "\n";
      b << "    " << prF << " = stablehlo.divide " << ex << ", " << smB << " : " << ty4 << "\n";
      b << "    " << prB << " = stablehlo.convert " << prF << " : (" << ty4 << ") -> " << tensorTypeStr({B, kHeads, kSReal, kSReal}, PjrtDType::BF16) << "\n";
      b << "    " << sv << " = stablehlo.dot_general " << prB << ", " << vh << ", batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (" << tensorTypeStr({B, kHeads, kSReal, kSReal}, PjrtDType::BF16) << ", " << tensorTypeStr({B, kHeads, kSReal, kHeadDim}, PjrtDType::BF16) << ") -> " << tensorTypeStr({B, kHeads, kSReal, kHeadDim}, PjrtDType::F32) << "\n";
      b << "    " << svT << " = stablehlo.transpose " << sv << ", dims = [0, 2, 1, 3] : (" << tensorTypeStr({B, kHeads, kSReal, kHeadDim}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, kSReal, kHeads, kHeadDim}, PjrtDType::F32) << "\n";
      b << "    " << aoF << " = stablehlo.reshape " << svT << " : (" << tensorTypeStr({B, kSReal, kHeads, kHeadDim}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, kSReal, kCIn}, PjrtDType::F32) << "\n";
      b << "    " << aoM << " = stablehlo.multiply " << aoF << ", " << m3_384 << " : " << tensorTypeStr({B, kSReal, kCIn}, PjrtDType::F32) << "\n";
      b << "    " << aoB << " = stablehlo.convert " << aoM << " : (" << tensorTypeStr({B, kSReal, kCIn}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, kSReal, kCIn}, PjrtDType::BF16) << "\n";
      b << "    " << oP << " = stablehlo.dot_general " << aoB << ", %arg" << argWo[li] << ", contracting_dims = [2] x [0] : (" << tensorTypeStr({B, kSReal, kCIn}, PjrtDType::BF16) << ", " << tensorTypeStr({kCIn, kCIn}, PjrtDType::BF16) << ") -> " << tensorTypeStr({B, kSReal, kCIn}, PjrtDType::F32) << "\n";
      b << "    " << oM << " = stablehlo.multiply " << oP << ", " << m3_384 << " : " << tensorTypeStr({B, kSReal, kCIn}, PjrtDType::F32) << "\n";
      b << "    " << ri1 << " = stablehlo.add " << ri << ", " << oM << " : " << tensorTypeStr({B, kSReal, kCIn}, PjrtDType::F32) << "\n";

      // FFN RMSNorm + SwiGLU
      std::string xfF, xgSub;
      emitRmsNorm(ri1, xfF, xgSub);
      xgSlices.push_back(xgSub);
      std::string xfB = tmp("xfb"), gu = tmp("gu"), g1 = tmp("g1"), u1 = tmp("u1"), sw = tmp("sw"), swB = tmp("swb"), dP = tmp("dp"), dM = tmp("dm"), ri2 = tmp("ri2");
      b << "    " << xfB << " = stablehlo.convert " << xfF << " : (" << tensorTypeStr({B, kSReal, kCIn}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, kSReal, kCIn}, PjrtDType::BF16) << "\n";
      b << "    " << gu << " = stablehlo.dot_general " << xfB << ", %arg" << argWgu[li] << ", contracting_dims = [2] x [0] : (" << tensorTypeStr({B, kSReal, kCIn}, PjrtDType::BF16) << ", " << tensorTypeStr({kCIn, kNWgu}, PjrtDType::BF16) << ") -> " << tensorTypeStr({B, kSReal, kNWgu}, PjrtDType::F32) << "\n";
      b << "    " << g1 << " = stablehlo.slice " << gu << " [0:" << B << ", 0:361, 0:1152] : (" << tensorTypeStr({B, kSReal, kNWgu}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, kSReal, kCFfn}, PjrtDType::F32) << "\n";
      b << "    " << u1 << " = stablehlo.slice " << gu << " [0:" << B << ", 0:361, 1152:2304] : (" << tensorTypeStr({B, kSReal, kNWgu}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, kSReal, kCFfn}, PjrtDType::F32) << "\n";
      std::string gAct = silu(g1, {B, kSReal, kCFfn});
      b << "    " << sw << " = stablehlo.multiply " << gAct << ", " << u1 << " : " << tensorTypeStr({B, kSReal, kCFfn}, PjrtDType::F32) << "\n";
      b << "    " << swB << " = stablehlo.convert " << sw << " : (" << tensorTypeStr({B, kSReal, kCFfn}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, kSReal, kCFfn}, PjrtDType::BF16) << "\n";
      b << "    " << dP << " = stablehlo.dot_general " << swB << ", %arg" << argWd[li] << ", contracting_dims = [2] x [0] : (" << tensorTypeStr({B, kSReal, kCFfn}, PjrtDType::BF16) << ", " << tensorTypeStr({kCFfn, kCIn}, PjrtDType::BF16) << ") -> " << tensorTypeStr({B, kSReal, kCIn}, PjrtDType::F32) << "\n";
      b << "    " << dM << " = stablehlo.multiply " << dP << ", " << m3_384 << " : " << tensorTypeStr({B, kSReal, kCIn}, PjrtDType::F32) << "\n";
      b << "    " << ri2 << " = stablehlo.add " << ri1 << ", " << dM << " : " << tensorTypeStr({B, kSReal, kCIn}, PjrtDType::F32) << "\n";
      ri = ri2;
    }

    if(oi + 1 < kNumOuter) {
      std::string ps = tmp("ps"), pb = tmp("pb"), psc = tmp("psc"), pbn = tmp("pbn"), xim = tmp("xim"), xib = tmp("xib"), up = tmp("up"), upm = tmp("upm"), roNext = tmp("ron");
      b << "    " << ps << " = stablehlo.broadcast_in_dim %arg" << argBn384S[oi] << ", dims = [2] : (" << tensorTypeStr({kCIn}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, kSReal, kCIn}, PjrtDType::F32) << "\n";
      b << "    " << pb << " = stablehlo.broadcast_in_dim %arg" << argBn384B[oi] << ", dims = [2] : (" << tensorTypeStr({kCIn}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, kSReal, kCIn}, PjrtDType::F32) << "\n";
      b << "    " << psc << " = stablehlo.multiply " << ri << ", " << ps << " : " << tensorTypeStr({B, kSReal, kCIn}, PjrtDType::F32) << "\n";
      b << "    " << pbn << " = stablehlo.add " << psc << ", " << pb << " : " << tensorTypeStr({B, kSReal, kCIn}, PjrtDType::F32) << "\n";
      std::string actI = silu(pbn, {B, kSReal, kCIn});
      b << "    " << xim << " = stablehlo.multiply " << actI << ", " << m3_384 << " : " << tensorTypeStr({B, kSReal, kCIn}, PjrtDType::F32) << "\n";
      b << "    " << xib << " = stablehlo.convert " << xim << " : (" << tensorTypeStr({B, kSReal, kCIn}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, kSReal, kCIn}, PjrtDType::BF16) << "\n";
      b << "    " << up << " = stablehlo.dot_general " << xib << ", %arg" << argWout[oi] << ", contracting_dims = [2] x [0] : (" << tensorTypeStr({B, kSReal, kCIn}, PjrtDType::BF16) << ", " << tensorTypeStr({kCIn, kCOut}, PjrtDType::BF16) << ") -> " << tensorTypeStr({B, kSReal, kCOut}, PjrtDType::F32) << "\n";
      b << "    " << upm << " = stablehlo.multiply " << up << ", " << m3_768 << " : " << tensorTypeStr({B, kSReal, kCOut}, PjrtDType::F32) << "\n";
      b << "    " << roNext << " = stablehlo.add " << ro << ", " << upm << " : " << tensorTypeStr({B, kSReal, kCOut}, PjrtDType::F32) << "\n";
      ro = roNext;
    }
  }

  std::string xqOut = tmp("xqall"), xgOut = tmp("xgall");
  std::string oneTy = tensorTypeStr({1, B * SSub, kCIn}, PjrtDType::BF16);
  std::string stkTy = tensorTypeStr({kNumLayers, B * SSub, kCIn}, PjrtDType::BF16);
  b << "    " << xqOut << " = stablehlo.concatenate ";
  for(int li = 0; li < kNumLayers; ++li) { if(li > 0) b << ", "; b << xqSlices[static_cast<size_t>(li)]; }
  b << ", dim = 0 : (";
  for(int li = 0; li < kNumLayers; ++li) { if(li > 0) b << ", "; b << oneTy; }
  b << ") -> " << stkTy << "\n";

  b << "    " << xgOut << " = stablehlo.concatenate ";
  for(int li = 0; li < kNumLayers; ++li) { if(li > 0) b << ", "; b << xgSlices[static_cast<size_t>(li)]; }
  b << ", dim = 0 : (";
  for(int li = 0; li < kNumLayers; ++li) { if(li > 0) b << ", "; b << oneTy; }
  b << ") -> " << stkTy << "\n";
  b << "    return " << xqOut << ", " << xgOut << " : " << stkTy << ", " << stkTy << "\n";

  res.graphOutputs.push_back({"CalibXq", {kNumLayers, B * SSub, kCIn}, PjrtDType::BF16});
  res.graphOutputs.push_back({"CalibXg", {kNumLayers, B * SSub, kCIn}, PjrtDType::BF16});

  std::ostringstream full;
  full << "module @katago_mosaic_calib attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {\n"
       << "  func.func public @main(";
  size_t totalArgs = res.graphInputs.size() + res.weightParams.size();
  for(size_t i = 0; i < totalArgs; ++i) {
    if(i > 0) full << ", ";
    if(i < res.graphInputs.size()) {
      full << "%arg" << i << ": " << tensorTypeStr(res.graphInputs[i].dims, res.graphInputs[i].dtype);
    } else {
      const auto& wp = res.weightParams[i - res.graphInputs.size()];
      full << "%arg" << i << ": " << tensorTypeStr(wp.dims, wp.dtype);
    }
  }
  full << ") -> (" << stkTy << ", " << stkTy << ") {\n" << b.str() << "  }\n}\n";
  res.mlirText = full.str();
  return res;
}

MosaicQuantCache quantizeMosaicTf3Weights(
  const ModelDesc& md,
  const std::vector<uint16_t>& xqAllBf16,
  const std::vector<uint16_t>& xgAllBf16,
  int numTokensPerLayer
) {
  ParsedTf3Refs refs{};
  if(!extractTf3Refs(md, refs)) {
    throw StringError("PJRT Mosaic: quantizeMosaicTf3Weights called on incompatible ModelDesc");
  }
  if(numTokensPerLayer <= 0) {
    throw StringError("PJRT Mosaic: numTokensPerLayer must be positive");
  }
  const size_t perLayerElts = static_cast<size_t>(numTokensPerLayer) * kCIn;
  const size_t totalElts = static_cast<size_t>(kNumLayers) * perLayerElts;
  if(xqAllBf16.size() != totalElts || xgAllBf16.size() != totalElts) {
    throw StringError("PJRT Mosaic: calibration activation buffer size mismatch");
  }
  // Front-gate bit-level non-finite check (prevents nth_element/sort UB on NaN)
  if(hasAnyNonFiniteBf16(xqAllBf16.data(), totalElts) || hasAnyNonFiniteBf16(xgAllBf16.data(), totalElts)) {
    throw StringError("PJRT Mosaic: non-finite activation detected from BF16 calibration collector");
  }

  // Filter out off-board zero-padded tokens (from 13x13 / 19x13 boards) so c_clip and Hessian are unpolluted.
  std::vector<int> validTokIdx;
  validTokIdx.reserve(static_cast<size_t>(numTokensPerLayer));
  {
    const uint16_t* sq0 = xqAllBf16.data();
    for(int t = 0; t < numTokensPerLayer; ++t) {
      const uint16_t* row = sq0 + static_cast<size_t>(t) * kCIn;
      bool anyNonZero = false;
      for(int k = 0; k < kCIn; ++k) {
        if((row[k] & 0x7FFFu) != 0u) {
          anyNonZero = true;
          break;
        }
      }
      if(anyNonZero) validTokIdx.push_back(t);
    }
  }
  if(validTokIdx.empty()) {
    validTokIdx.resize(static_cast<size_t>(numTokensPerLayer));
    std::iota(validTokIdx.begin(), validTokIdx.end(), 0);
  }
  const int nValidTok = static_cast<int>(validTokIdx.size());

  // Step 1: Deterministic 2-stage BF2 FWHT-384 SpinQuant-lite search per outer block (C128 coarse -> Top-8 exact MSE)
  std::vector<std::vector<float>> bestSigns(kNumOuter, std::vector<float>(kCIn, 1.0f));
  MosaicQuantCache cache;
  cache.rotSigns.resize(static_cast<size_t>(kNumOuter) * kCIn, 1);
  cache.cQkv.resize(kNumLayers, 0.0f);
  cache.cWgu.resize(kNumLayers, 0.0f);
  cache.wqkvI8.resize(static_cast<size_t>(kNumLayers) * kNQkv * kCIn);
  cache.wguI8.resize(static_cast<size_t>(kNumLayers) * kNWgu * kCIn);
  cache.wsQkv.resize(static_cast<size_t>(kNumLayers) * kNQkv);
  cache.wsGu.resize(static_cast<size_t>(kNumLayers) * kNWgu);

  const int nThreads = getCgroupAwareThreadCount();

  struct ThreadPoolGuard {
    std::atomic<bool>& abort;
    std::vector<std::thread>& threads;
    bool committed = false;
    ~ThreadPoolGuard() {
      if(!committed) {
        abort.store(true, std::memory_order_release);
      }
      for(auto& th : threads) {
        if(th.joinable()) th.join();
      }
    }
  };

  // Parallel 2-stage BF2 SpinQuant-lite search across 11 outer blocks (candSigns freed upon leaving scope)
  {
    SplitMix64 rng(20261224ULL);
    constexpr int kNumCands = 128;
    constexpr int kTopKStage2 = 8;
    std::vector<float> candSigns(static_cast<size_t>(kNumOuter) * static_cast<size_t>(kNumCands) * kCIn);
    for(size_t i = 0; i < candSigns.size(); ++i) candSigns[i] = rng.nextSign();

    std::atomic<int> nextOi{0};
    std::atomic<bool> abortFlag{false};
    const int searchThreads = std::min(nThreads, kNumOuter);
    std::vector<std::exception_ptr> errs(static_cast<size_t>(searchThreads));
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(searchThreads));
    {
      ThreadPoolGuard poolGuard{abortFlag, pool};
      for(int ti = 0; ti < searchThreads; ++ti) {
        pool.emplace_back([&, ti]() {
          try {
            std::vector<float> wqEff[kNumInnerPer], wgEff[kNumInnerPer];
            std::vector<float> xqSub[kNumInnerPer], xgSub[kNumInnerPer];
            std::vector<float> xrBuf, wrBuf, absBuf;
            const int subStep = std::max(1, nValidTok / 512);
            const int subTok = (nValidTok + subStep - 1) / subStep;
            xrBuf.resize(static_cast<size_t>(subTok) * kCIn);
            wrBuf.resize(static_cast<size_t>(kNWgu) * kCIn);
            absBuf.resize(static_cast<size_t>(subTok) * kCIn);
            std::vector<std::pair<double, int>> candScores;
            candScores.reserve(static_cast<size_t>(kNumCands));

            while(!abortFlag.load(std::memory_order_acquire)) {
              int oi = nextOi.fetch_add(1);
              if(oi >= kNumOuter) break;
              for(int ii = 0; ii < kNumInnerPer; ++ii) {
                int li = oi * kNumInnerPer + ii;
                buildWqkvEff(*refs.attn[li], wqEff[ii]);
                buildWguEff(*refs.ffn[li], wgEff[ii]);
                xqSub[ii].resize(static_cast<size_t>(subTok) * kCIn);
                xgSub[ii].resize(static_cast<size_t>(subTok) * kCIn);
                const uint16_t* sq = xqAllBf16.data() + static_cast<size_t>(li) * perLayerElts;
                const uint16_t* sg = xgAllBf16.data() + static_cast<size_t>(li) * perLayerElts;
                for(int st = 0, vi = 0; vi < nValidTok; vi += subStep, ++st) {
                  const int t = validTokIdx[static_cast<size_t>(vi)];
                  for(int k = 0; k < kCIn; ++k) {
                    xqSub[ii][static_cast<size_t>(st) * kCIn + k] = bf16ToFloat32(sq[static_cast<size_t>(t) * kCIn + k]);
                    xgSub[ii][static_cast<size_t>(st) * kCIn + k] = bf16ToFloat32(sg[static_cast<size_t>(t) * kCIn + k]);
                  }
                }
              }

              candScores.clear();
              const size_t p9995Idx = static_cast<size_t>(0.9995 * static_cast<double>(absBuf.size() - 1));
              for(int ci = 0; ci < kNumCands; ++ci) {
                const float* sVec = candSigns.data() +
                  (static_cast<size_t>(oi) * static_cast<size_t>(kNumCands) + static_cast<size_t>(ci)) * kCIn;
                double score = 0.0;
                auto evalBranch = [&](const std::vector<float>& xIn, const std::vector<float>& wKn, int nOut, double branchW) {
                  rotateXWithSigns(xIn.data(), sVec, xrBuf.data(), subTok);
                  for(size_t z = 0; z < absBuf.size(); ++z) {
                    const float xv = xrBuf[z];
                    if(isNonFiniteF32Bits(xv)) {
                      throw StringError("PJRT Mosaic: non-finite rotated activation in SpinQuant Stage-1");
                    }
                    absBuf[z] = std::fabs(xv);
                  }
                  std::nth_element(absBuf.begin(), absBuf.begin() + static_cast<ptrdiff_t>(p9995Idx), absBuf.end());
                  const double xP = static_cast<double>(absBuf[p9995Idx]);

                  rotateWknToWnkWithSigns(sVec, wKn.data(), wrBuf.data(), nOut);
                  double wMeanMax = 0.0;
                  for(int n = 0; n < nOut; ++n) {
                    const float* row = wrBuf.data() + static_cast<size_t>(n) * kCIn;
                    float rm = 0.0f;
                    for(int k = 0; k < kCIn; ++k) {
                      const float rv = row[k];
                      if(isNonFiniteF32Bits(rv)) {
                        throw StringError("PJRT Mosaic: non-finite rotated weight in SpinQuant Stage-1");
                      }
                      rm = std::max(rm, std::fabs(rv));
                    }
                    wMeanMax += static_cast<double>(rm);
                  }
                  wMeanMax /= static_cast<double>(nOut);
                  score += branchW * xP * wMeanMax;
                };
                for(int ii = 0; ii < kNumInnerPer; ++ii) {
                  evalBranch(xqSub[ii], wqEff[ii], kNQkv, 1.5);
                  evalBranch(xgSub[ii], wgEff[ii], kNWgu, 1.0);
                }
                if(isNonFiniteF64Bits(score)) {
                  throw StringError("PJRT Mosaic: non-finite SpinQuant Stage-1 score on outer block " + std::to_string(oi));
                }
                candScores.push_back({score, ci});
              }
              std::stable_sort(candScores.begin(), candScores.end());
              int bestCi = candScores[0].second;

              // Stage 2: exact output-MSE proxy rerank over Top-8 candidates
              double bestExact = std::numeric_limits<double>::infinity();
              for(int ti2 = 0; ti2 < kTopKStage2; ++ti2) {
                const int ci = candScores[static_cast<size_t>(ti2)].second;
                const float* sVec = candSigns.data() +
                  (static_cast<size_t>(oi) * static_cast<size_t>(kNumCands) + static_cast<size_t>(ci)) * kCIn;
                double exactLoss = 0.0;
                auto evalExact = [&](const std::vector<float>& xIn, const std::vector<float>& wKn, int nOut, double bW) {
                  rotateXWithSigns(xIn.data(), sVec, xrBuf.data(), subTok);
                  rotateWknToWnkWithSigns(sVec, wKn.data(), wrBuf.data(), nOut);
                  double actLoss = 0.0;
                  calibrateCClipFast(xrBuf.data(), subTok, wrBuf.data(), nOut, subTok, &actLoss);
                  double xEnergy = 0.0;
                  for(float v : xrBuf) xEnergy += static_cast<double>(v) * static_cast<double>(v);
                  xEnergy /= static_cast<double>(subTok);
                  double wStepSqSum = 0.0;
                  for(int n = 0; n < nOut; ++n) {
                    const float* row = wrBuf.data() + static_cast<size_t>(n) * kCIn;
                    float rm = 1.0e-8f;
                    for(int k = 0; k < kCIn; ++k) {
                      const float rv = row[k];
                      if(isNonFiniteF32Bits(rv)) {
                        throw StringError("PJRT Mosaic: non-finite rotated weight in SpinQuant Stage-2");
                      }
                      rm = std::max(rm, std::fabs(rv));
                    }
                    const double d = static_cast<double>(rm) / 127.0;
                    wStepSqSum += d * d / 12.0;
                  }
                  exactLoss += bW * (actLoss + xEnergy * wStepSqSum);
                };
                for(int ii = 0; ii < kNumInnerPer; ++ii) {
                  evalExact(xqSub[ii], wqEff[ii], kNQkv, 1.5);
                  evalExact(xgSub[ii], wgEff[ii], kNWgu, 1.0);
                }
                if(isNonFiniteF64Bits(exactLoss)) {
                  throw StringError("PJRT Mosaic: non-finite SpinQuant Stage-2 loss on outer block " + std::to_string(oi));
                }
                if(exactLoss < bestExact) {
                  bestExact = exactLoss;
                  bestCi = ci;
                }
              }

              const float* winS = candSigns.data() +
                (static_cast<size_t>(oi) * static_cast<size_t>(kNumCands) + static_cast<size_t>(bestCi)) * kCIn;
              bestSigns[static_cast<size_t>(oi)].assign(winS, winS + kCIn);
              int8_t* dstS = cache.rotSigns.data() + static_cast<size_t>(oi) * kCIn;
              for(int k = 0; k < kCIn; ++k) dstS[k] = (winS[k] >= 0.0f) ? 1 : -1;
            }
          } catch(...) {
            abortFlag.store(true, std::memory_order_release);
            errs[static_cast<size_t>(ti)] = std::current_exception();
          }
        });
      }
      poolGuard.committed = true;
    }
    for(const auto& ep : errs) {
      if(ep) std::rethrow_exception(ep);
    }
  }

  // Step 2: Parallel 33-layer c_clip + ActDenoise/TrajScale GPTQ (zero-copy indexed BF16 rotate -> minimal RAM peak)
  {
    std::atomic<int> nextLi{0};
    std::atomic<bool> abortFlag{false};
    std::vector<std::exception_ptr> errs(static_cast<size_t>(nThreads));
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(nThreads));
    {
      ThreadPoolGuard poolGuard{abortFlag, pool};
      for(int ti = 0; ti < nThreads; ++ti) {
        pool.emplace_back([&, ti]() {
          try {
            std::vector<float> wKn;
            std::vector<float> wNk(static_cast<size_t>(kNWgu) * kCIn);
            std::vector<float> xRot(static_cast<size_t>(nValidTok) * kCIn);
            std::vector<int8_t> qi;
            std::vector<float> ws;

            auto prepBranch = [&](const uint16_t* srcAll, const float* sVecArg, int nOutArg, float& outC) {
              rotateXFromBf16IndexedWithSigns(srcAll, validTokIdx, sVecArg, xRot.data());
              outC = calibrateCClipFast(xRot.data(), nValidTok, wNk.data(), nOutArg, kCalibMaxTok);
              if(isNonFiniteF32Bits(outC) || outC < 1.0e-5f || outC > 1.0e5f) {
                throw StringError("PJRT Mosaic: out-of-range or non-finite c_clip during quantization");
              }
              const float sc = outC / 127.0f;
              const float invSc = 127.0f / outC;
              for(float& v : xRot) v = static_cast<float>(quantI8Safe(v * invSc)) * sc;
            };

            while(!abortFlag.load(std::memory_order_acquire)) {
              int li = nextLi.fetch_add(1);
              if(li >= kNumLayers) break;
              const float* sVec = bestSigns[static_cast<size_t>(li / kNumInnerPer)].data();

              // QKV branch
              buildWqkvEff(*refs.attn[li], wKn);
              rotateWknToWnkWithSigns(sVec, wKn.data(), wNk.data(), kNQkv);
              const uint16_t* xqSrc = xqAllBf16.data() + static_cast<size_t>(li) * perLayerElts;
              float cq = 0.0f;
              prepBranch(xqSrc, sVec, kNQkv, cq);
              cache.cQkv[static_cast<size_t>(li)] = cq;
              if(!quantWeightGptq(wNk.data(), xRot.data(), nValidTok, kNQkv, qi, ws)) {
                abortFlag.store(true, std::memory_order_release);
                throw StringError("PJRT Mosaic: GPTQ quantization failed on QKV layer " + std::to_string(li));
              }
              std::memcpy(
                cache.wqkvI8.data() + static_cast<size_t>(li) * kNQkv * kCIn,
                qi.data(),
                static_cast<size_t>(kNQkv) * kCIn * sizeof(int8_t)
              );
              std::memcpy(
                cache.wsQkv.data() + static_cast<size_t>(li) * kNQkv,
                ws.data(),
                static_cast<size_t>(kNQkv) * sizeof(float)
              );

              // WGU branch (reuses wNk, xRot!)
              buildWguEff(*refs.ffn[li], wKn);
              rotateWknToWnkWithSigns(sVec, wKn.data(), wNk.data(), kNWgu);
              const uint16_t* xgSrc = xgAllBf16.data() + static_cast<size_t>(li) * perLayerElts;
              float cg = 0.0f;
              prepBranch(xgSrc, sVec, kNWgu, cg);
              cache.cWgu[static_cast<size_t>(li)] = cg;
              if(!quantWeightGptq(wNk.data(), xRot.data(), nValidTok, kNWgu, qi, ws)) {
                abortFlag.store(true, std::memory_order_release);
                throw StringError("PJRT Mosaic: GPTQ quantization failed on WGU layer " + std::to_string(li));
              }
              std::memcpy(
                cache.wguI8.data() + static_cast<size_t>(li) * kNWgu * kCIn,
                qi.data(),
                static_cast<size_t>(kNWgu) * kCIn * sizeof(int8_t)
              );
              std::memcpy(
                cache.wsGu.data() + static_cast<size_t>(li) * kNWgu,
                ws.data(),
                static_cast<size_t>(kNWgu) * sizeof(float)
              );
            }
          } catch(...) {
            abortFlag.store(true, std::memory_order_release);
            errs[static_cast<size_t>(ti)] = std::current_exception();
          }
        });
      }
      poolGuard.committed = true;
    }
    for(const auto& ep : errs) {
      if(ep) std::rethrow_exception(ep);
    }
  }

  if(!validateMosaicQuantCache(cache)) {
    throw StringError("PJRT Mosaic: quantization produced out-of-range or non-finite parameters");
  }
  cache.fromDisk = false;
  return cache;
}

bool tryLoadMosaicQuantCache(
  const std::string& cacheDir,
  const std::string& modelSha256,
  MosaicQuantCache& outCache,
  Logger* logger
) {
  if(cacheDir.empty() || !isValidSha256Hex(modelSha256)) return false;
  const std::string shaLow = Global::toLower(modelSha256);
  namespace fs = std::filesystem;
  std::error_code ec;
  const fs::path p = fs::path(cacheDir) / ("pjrt_mq_" + shaLow.substr(0, 16) + "_v3.qbin");
  if(!fs::is_regular_file(p, ec)) return false;
  const uint64_t expectedFileBytes = sizeof(QbinHeader) + qbinExpectedPayloadBytes();
  const uint64_t actualFileBytes = fs::file_size(p, ec);
  if(ec || actualFileBytes != expectedFileBytes) return false;

  std::ifstream ifs(p, std::ios::binary);
  if(!ifs.is_open()) return false;
  QbinHeader hdr{};
  if(!ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) return false;
  if(hdr.magic != kQbinMagic || hdr.schemaVer != kQbinSchemaVer || hdr.reserved != 0u) return false;
  if(hdr.payloadBytes != qbinExpectedPayloadBytes()) return false;

  char expectedSha64[64];
  std::memset(expectedSha64, 0, sizeof(expectedSha64));
  std::memcpy(expectedSha64, shaLow.data(), std::min<size_t>(64, shaLow.size()));
  if(std::memcmp(expectedSha64, hdr.sha256, 64) != 0) return false;

  std::vector<uint8_t> payload(static_cast<size_t>(hdr.payloadBytes));
  if(!ifs.read(reinterpret_cast<char*>(payload.data()), static_cast<std::streamsize>(payload.size()))) return false;
  if(crc32Checked(payload.data(), payload.size()) != hdr.payloadCrc32) {
    if(logger != nullptr) {
      logger->write("PJRT Mosaic: WARNING - ignoring corrupted .qbin cache (CRC32 mismatch): " + p.string());
    }
    return false;
  }
  if(!deserializeQbinPayload(payload, outCache)) return false;
  fs::last_write_time(p, fs::file_time_type::clock::now(), ec);
  return true;
}

void trySaveMosaicQuantCache(
  const std::string& cacheDir,
  const std::string& modelSha256,
  const MosaicQuantCache& cache,
  Logger* logger
) {
  if(cacheDir.empty() || !isValidSha256Hex(modelSha256) || !validateMosaicQuantCache(cache)) return;
  const std::string shaLow = Global::toLower(modelSha256);
  try {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::create_directories(cacheDir, ec);
    if(ec) {
      if(logger != nullptr) logger->write("PJRT Mosaic: WARNING - cannot create cacheDir for .qbin: " + cacheDir);
      return;
    }
    std::vector<uint8_t> payload;
    serializeQbinPayload(cache, payload);
    const uint32_t crcVal = crc32Checked(payload.data(), payload.size());

    QbinHeader hdr{};
    hdr.magic = kQbinMagic;
    hdr.schemaVer = kQbinSchemaVer;
    std::memset(hdr.sha256, 0, sizeof(hdr.sha256));
    std::memcpy(hdr.sha256, shaLow.data(), std::min<size_t>(64, shaLow.size()));
    hdr.payloadBytes = static_cast<uint64_t>(payload.size());
    hdr.payloadCrc32 = crcVal;
    hdr.reserved = 0u;

    const std::string stem = "pjrt_mq_" + shaLow.substr(0, 16) + "_v3";
    const fs::path dst = fs::path(cacheDir) / (stem + ".qbin");
    const fs::path tmp = fs::path(cacheDir) /
      (stem + ".qbin.tmp." + std::to_string(getCurrentPidU64()) + "." + std::to_string(gQbinTmpSeq.fetch_add(1)));

    bool ok = false;
    {
      std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
      if(ofs.is_open()) {
        ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        ofs.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
        ofs.flush();
        ok = ofs.good();
        ofs.close();
        ok = ok && !ofs.fail();
      }
    }
    bool savedOk = false;
    if(ok) {
      fs::rename(tmp, dst, ec);
      if(ec) {
        fs::remove(tmp, ec);
        if(logger != nullptr) logger->write("PJRT Mosaic: WARNING - failed to rename .qbin cache file");
      } else {
        savedOk = true;
      }
    } else {
      fs::remove(tmp, ec);
      if(logger != nullptr) logger->write("PJRT Mosaic: WARNING - failed to write .qbin cache file");
    }
    if(!savedOk) return;

    // Independent 8-entry LRU cleanup strictly scoped to pjrt_mq_*.qbin (also naturally evicts legacy _v1/_v2.qbin).
    // Never evict the freshly written `dst` even under coarse filesystem mtime granularity.
    std::vector<std::pair<fs::file_time_type, fs::path>> files;
    for(const auto& ent : fs::directory_iterator(cacheDir, ec)) {
      if(!ent.is_regular_file(ec)) continue;
      if(ent.path() == dst) continue;
      const std::string fn = ent.path().filename().string();
      if(fn.rfind("pjrt_mq_", 0) == 0 && fn.size() > 5 && fn.compare(fn.size() - 5, 5, ".qbin") == 0) {
        std::error_code tec;
        auto mt = ent.last_write_time(tec);
        if(!tec) files.emplace_back(mt, ent.path());
      }
    }
    const size_t maxOthers = (kMaxQbinEntries > 1) ? (kMaxQbinEntries - 1) : 0;
    if(files.size() > maxOthers) {
      std::sort(files.begin(), files.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
      for(size_t i = 0; i + maxOthers < files.size(); ++i) fs::remove(files[i].second, ec);
    }
  } catch(...) {
    if(logger != nullptr) logger->write("PJRT Mosaic: WARNING - exception while saving .qbin cache (continuing)");
  }
}

StableHloConvertResult buildMosaicTf3Program(
  const ModelDesc& md,
  const MosaicQuantCache* qcache,
  PjrtMosaicMode resolvedMode,
  int runBatchSize,
  int nnXLen,
  int nnYLen
) {
  if(nnXLen <= 0 || nnYLen <= 0 || nnXLen > 19 || nnYLen > 19) {
    throw StringError("PJRT Mosaic: board dimensions must be within 1..19");
  }
  if(runBatchSize <= 0 || (runBatchSize % 4) != 0 || runBatchSize > 256) {
    throw StringError("PJRT Mosaic: runBatchSize must be 4k in [4, 256]");
  }
  ParsedTf3Refs refs{};
  if(!extractTf3Refs(md, refs)) {
    throw StringError("PJRT Mosaic: ModelDesc failed tf3-b11c768 whitelist check");
  }

  bool isBf16Layer[kNumLayers] = {};
  bool isUnrotBlock[kNumOuter] = {};
  switch(resolvedMode) {
    case PjrtMosaicMode::Bf16:
      for(int i = 0; i < kNumLayers; ++i) isBf16Layer[i] = true;
      break;
    case PjrtMosaicMode::Mixed16: {
      // 16/33 BF16 (4 full unrotated outer blocks B1/B4/B6/B7 + L00, L01, L28, L30)
      static constexpr int kMixed16Layers[16] = {
        0, 1, 3, 4, 5, 12, 13, 14, 18, 19, 20, 21, 22, 23, 28, 30
      };
      for(int li : kMixed16Layers) isBf16Layer[li] = true;
      break;
    }
    case PjrtMosaicMode::Mixed6: {
      // 6/33 sensitivity-reordered BF16 layers (0% throughput penalty vs endpoint-only 6L)
      static constexpr int kMixed6Layers[6] = {0, 13, 14, 20, 21, 30};
      for(int li : kMixed6Layers) isBf16Layer[li] = true;
      break;
    }
    case PjrtMosaicMode::Int8:
      break;
    case PjrtMosaicMode::Off:
    case PjrtMosaicMode::Auto:
    default:
      throw StringError("PJRT Mosaic: buildMosaicTf3Program requires a resolved tier (bf16/mixed16/mixed6/int8)");
  }
  for(int oi = 0; oi < kNumOuter; ++oi) {
    isUnrotBlock[oi] = isBf16Layer[oi * 3] && isBf16Layer[oi * 3 + 1] && isBf16Layer[oi * 3 + 2];
  }
  if(resolvedMode != PjrtMosaicMode::Bf16 && qcache == nullptr) {
    throw StringError("PJRT Mosaic: quantized mode requires non-null MosaicQuantCache");
  }

  // Decompress & patch 7 BT4 templates (8-byte int64_t grid patch)
  std::vector<uint8_t> rawBlob;
  decompressTemplatesBlob(rawBlob);
  std::string bcfg[7];
  buildPatchedBackendConfigs(rawBlob, runBatchSize, bcfg);
  const int roleEntry = findTemplateRoleIndex("outer_entry");
  const int roleBrNorot = findTemplateRoleIndex("outer_bridge_norot");
  const int roleBrUnrot = findTemplateRoleIndex("outer_bridge_unrot");
  const int roleExNorot = findTemplateRoleIndex("outer_exit_norot");
  const int roleExUnrot = findTemplateRoleIndex("outer_exit_unrot");
  const int roleInBf16 = findTemplateRoleIndex("inner_bf16");
  const int roleInInt8 = findTemplateRoleIndex("inner_int8_wobf");

  // Effective rotation signs per outer block:
  // nullptr => unrotated (identity), non-null => 2-stage BF2 FWHT-384 Q = H384 * diag(d2(s)) * H384 * diag(s).
  float blockSigns[kNumOuter][kCIn];
  if(resolvedMode != PjrtMosaicMode::Bf16) {
    if(!validateMosaicQuantCache(*qcache)) {
      throw StringError("PJRT Mosaic: invalid or corrupted MosaicQuantCache");
    }
    for(int oi = 0; oi < kNumOuter; ++oi) {
      for(int k = 0; k < kCIn; ++k) {
        blockSigns[oi][k] = static_cast<float>(qcache->rotSigns[static_cast<size_t>(oi) * kCIn + k]);
      }
    }
  }
  auto getSignsEff = [&](int oi) -> const float* {
    if(isUnrotBlock[oi]) return nullptr;
    return blockSigns[oi];
  };

  const int64_t B = static_cast<int64_t>(runBatchSize);
  const int64_t Y = static_cast<int64_t>(nnYLen);
  const int64_t X = static_cast<int64_t>(nnXLen);
  const int64_t polOc = static_cast<int64_t>(md.policyHead.policyOutChannels);
  const int64_t passMid = static_cast<int64_t>(md.policyHead.gpoolToPassMul.outChannels);
  const int64_t v2C = static_cast<int64_t>(md.valueHead.v2Mul.outChannels);

  StableHloConvertResult res;
  res.usesInputMask = false;
  res.matchedAttnBlocks = kNumLayers;
  res.graphInputs.push_back({"InputSpatial", {B, 22, Y, X}, PjrtDType::F32});
  res.graphInputs.push_back({"InputGlobal", {B, 19}, PjrtDType::F32});

  auto addW = [&](const std::string& nm, const std::vector<int64_t>& dims, PjrtDType dt) -> int {
    int argIdx = static_cast<int>(res.graphInputs.size() + res.weightParams.size());
    StableHloWeightParam wp;
    wp.name = nm;
    wp.dims = dims;
    wp.dtype = dt;
    res.weightParams.push_back(std::move(wp));
    return argIdx;
  };
  auto addF32 = [&](const std::string& nm, const std::vector<int64_t>& dims, const std::vector<float>& v) -> int {
    if(hasAnyNonFiniteF32(v.data(), v.size())) {
      throw StringError("PJRT Mosaic: non-finite F32 weight in " + nm);
    }
    int idx = addW(nm, dims, PjrtDType::F32);
    res.weightParams.back().f32Data = v;
    return idx;
  };
  auto addF32Ptr = [&](const std::string& nm, const std::vector<int64_t>& dims, const float* p, size_t n) -> int {
    if(hasAnyNonFiniteF32(p, n)) {
      throw StringError("PJRT Mosaic: non-finite F32 weight in " + nm);
    }
    int idx = addW(nm, dims, PjrtDType::F32);
    res.weightParams.back().f32Data.assign(p, p + n);
    return idx;
  };
  auto addBf16 = [&](const std::string& nm, const std::vector<int64_t>& dims, const float* p, size_t n) -> int {
    int idx = addW(nm, dims, PjrtDType::BF16);
    convertF32ToBf16Checked(p, n, res.weightParams.back().bf16Data, nm.c_str());
    return idx;
  };
  auto addS8 = [&](const std::string& nm, const std::vector<int64_t>& dims, const int8_t* p, size_t n) -> int {
    int idx = addW(nm, dims, PjrtDType::S8);
    res.weightParams.back().s8Data.assign(p, p + n);
    return idx;
  };

  // Stem weights (arg 2, 3)
  std::vector<float> c3Hwio(3ULL * 3ULL * 22ULL * kCOut);
  const float* c3Src = md.trunk.initialConv.weights.data();
  for(int oc = 0; oc < kCOut; ++oc)
    for(int ic = 0; ic < 22; ++ic)
      for(int y = 0; y < 3; ++y)
        for(int x = 0; x < 3; ++x)
          c3Hwio[(((static_cast<size_t>(y) * 3 + x) * 22 + ic) * kCOut) + oc] =
            c3Src[((static_cast<size_t>(oc) * 22 + ic) * 3 + y) * 3 + x];
  int argC3 = addBf16("w_c3", {3, 3, 22, kCOut}, c3Hwio.data(), c3Hwio.size());
  int argGl = addBf16("w_gl", {19, kCOut}, md.trunk.initialMatMul.weights.data(), 19ULL * kCOut);

  // Helper: win_t [384, 768] = Q_eff[oi] @ preConv [384, 768] via 2-stage BF2 FWHT-384 (preConv is already [384, 768])
  auto packWinT = [&](int oi) -> int {
    const float* preW = refs.outer[oi]->preConv.weights.data();
    const float* sEff = getSignsEff(oi);
    if(sEff == nullptr) {
      return addBf16("wint_" + std::to_string(oi), {kCIn, kCOut}, preW, static_cast<size_t>(kCIn) * kCOut);
    }
    std::vector<float> rot(static_cast<size_t>(kCIn) * kCOut);
    rotateWknInPlaceColWise(sEff, preW, rot.data(), kCOut);
    return addBf16("wint_" + std::to_string(oi), {kCIn, kCOut}, rot.data(), rot.size());
  };
  auto packQunT = [&](int oi) -> int {
    const float* sEff = getSignsEff(oi);
    std::vector<float> qt(static_cast<size_t>(kCIn) * kCIn, 0.0f);
    if(sEff == nullptr) {
      for(int i = 0; i < kCIn; ++i) qt[static_cast<size_t>(i) * kCIn + i] = 1.0f;
    } else {
      buildQTransposeFromSigns(sEff, qt.data());
    }
    return addBf16("qun_" + std::to_string(oi), {kCIn, kCIn}, qt.data(), qt.size());
  };

  // Outer Entry args
  std::vector<float> bnTmp;
  int entWin = packWinT(0);
  packBn2x8xN(refs.outer[0]->preBN.mergedScale.data(), refs.outer[0]->preBN.mergedBias.data(), kCOut, bnTmp);
  int entBn = addF32("ent_bn768", {2, 8, kCOut}, bnTmp);

  // Outer Bridges (oi = 0..9)
  struct BridgeArgs { int qun = -1; int wout = -1; int win = -1; int bn384 = -1; int bn768 = -1; };
  BridgeArgs brs[kNumOuter - 1];
  for(int oi = 0; oi < kNumOuter - 1; ++oi) {
    if(!isUnrotBlock[oi]) brs[oi].qun = packQunT(oi);
    // postConv is ALREADY [768, 384] = wout_t!
    brs[oi].wout = addBf16(
      "woutt_" + std::to_string(oi), {kCOut, kCIn},
      refs.outer[oi]->postConv.weights.data(), static_cast<size_t>(kCOut) * kCIn
    );
    brs[oi].win = packWinT(oi + 1);
    packBn2x8xN(refs.outer[oi]->postBN.mergedScale.data(), refs.outer[oi]->postBN.mergedBias.data(), kCIn, bnTmp);
    brs[oi].bn384 = addF32("br384_" + std::to_string(oi), {2, 8, kCIn}, bnTmp);
    packBn2x8xN(refs.outer[oi + 1]->preBN.mergedScale.data(), refs.outer[oi + 1]->preBN.mergedBias.data(), kCOut, bnTmp);
    brs[oi].bn768 = addF32("br768_" + std::to_string(oi), {2, 8, kCOut}, bnTmp);
  }

  // Outer Exit PGV (oi = 10)
  int exQun = (!isUnrotBlock[10]) ? packQunT(10) : -1;
  int exWout = addBf16(
    "woutt_10", {kCOut, kCIn},
    refs.outer[10]->postConv.weights.data(), static_cast<size_t>(kCOut) * kCIn
  );
  packBn2x8xN(refs.outer[10]->postBN.mergedScale.data(), refs.outer[10]->postBN.mergedBias.data(), kCIn, bnTmp);
  int exBn384 = addF32("ex384", {2, 8, kCIn}, bnTmp);
  packBn2x8xN(md.trunk.trunkTipBN.mergedScale.data(), md.trunk.trunkTipBN.mergedBias.data(), kCOut, bnTmp);
  int exBn768 = addF32("ex768", {2, 8, kCOut}, bnTmp);

  // pgv_t [384, 768] = concat(p1Conv[96,768], g1Conv[96,768], v1Conv[192,768]) -- ZERO transpose!
  std::vector<float> pgvF32;
  pgvF32.reserve(static_cast<size_t>(kCIn) * kCOut);
  pgvF32.insert(pgvF32.end(), md.policyHead.p1Conv.weights.begin(), md.policyHead.p1Conv.weights.end());
  pgvF32.insert(pgvF32.end(), md.policyHead.g1Conv.weights.begin(), md.policyHead.g1Conv.weights.end());
  pgvF32.insert(pgvF32.end(), md.valueHead.v1Conv.weights.begin(), md.valueHead.v1Conv.weights.end());
  int exPgv = addBf16("ex_pgv", {kCIn, kCOut}, pgvF32.data(), pgvF32.size());

  std::vector<float> gvS(288), gvB(288), gvPk;
  std::memcpy(gvS.data(), md.policyHead.g1BN.mergedScale.data(), 96ULL * sizeof(float));
  std::memcpy(gvS.data() + 96, md.valueHead.v1BN.mergedScale.data(), 192ULL * sizeof(float));
  std::memcpy(gvB.data(), md.policyHead.g1BN.mergedBias.data(), 96ULL * sizeof(float));
  std::memcpy(gvB.data() + 96, md.valueHead.v1BN.mergedBias.data(), 192ULL * sizeof(float));
  packWsN128(gvS.data(), 288, gvPk);
  int exGvs = addF32("ex_gvs", {288, 128}, gvPk);
  packWsN128(gvB.data(), 288, gvPk);
  int exGvb = addF32("ex_gvb", {288, 128}, gvPk);

  // 5-Head Tail weights (parametric polOc, passMid, v2C)
  const PolicyHeadDesc& ph = md.policyHead;
  const ValueHeadDesc& vh = md.valueHead;
  int hGpbw = addF32Ptr("h_gpbw", {288, 96}, ph.gpoolToBiasMul.weights.data(), ph.gpoolToBiasMul.weights.size());
  int hP1ms = addF32Ptr("h_p1ms", {96}, ph.p1BN.mergedScale.data(), 96);
  int hP1mb = addF32Ptr("h_p1mb", {96}, ph.p1BN.mergedBias.data(), 96);
  // p2Conv is [polOc, 96] -> transpose to [96, polOc]
  std::vector<float> p2Kn(static_cast<size_t>(96) * static_cast<size_t>(polOc));
  for(int oc = 0; oc < polOc; ++oc)
    for(int ic = 0; ic < 96; ++ic)
      p2Kn[static_cast<size_t>(ic) * static_cast<size_t>(polOc) + static_cast<size_t>(oc)] =
        ph.p2Conv.weights[static_cast<size_t>(oc) * 96 + static_cast<size_t>(ic)];
  int hP2w = addF32("h_p2w", {96, polOc}, p2Kn);
  int hGppw = addF32Ptr("h_gppw", {288, passMid}, ph.gpoolToPassMul.weights.data(), ph.gpoolToPassMul.weights.size());
  int hGppb = addF32Ptr("h_gppb", {passMid}, ph.gpoolToPassBias.weights.data(), ph.gpoolToPassBias.weights.size());
  int hGpp2w = addF32Ptr("h_gpp2w", {passMid, polOc}, ph.gpoolToPassMul2.weights.data(), ph.gpoolToPassMul2.weights.size());
  int hV2w = addF32Ptr("h_v2w", {576, v2C}, vh.v2Mul.weights.data(), vh.v2Mul.weights.size());
  int hV2b = addF32Ptr("h_v2b", {v2C}, vh.v2Bias.weights.data(), vh.v2Bias.weights.size());
  int hV3w = addF32Ptr("h_v3w", {v2C, 3}, vh.v3Mul.weights.data(), vh.v3Mul.weights.size());
  int hV3b = addF32Ptr("h_v3b", {3}, vh.v3Bias.weights.data(), vh.v3Bias.weights.size());
  int hSv3w = addF32Ptr("h_sv3w", {v2C, 6}, vh.sv3Mul.weights.data(), vh.sv3Mul.weights.size());
  int hSv3b = addF32Ptr("h_sv3b", {6}, vh.sv3Bias.weights.data(), vh.sv3Bias.weights.size());
  int hOwnw = addF32Ptr("h_ownw", {192, 1}, vh.vOwnershipConv.weights.data(), 192);

  // 33 inner layer weights (BF16: 4 args, INT8 WOBF: 7 args)
  std::vector<int> lyrArgs[kNumLayers];
  std::vector<float> tmpKn, tmpNk, tmpMat, tmpPk;
  std::vector<float> colScTmp;
  for(int li = 0; li < kNumLayers; ++li) {
    int oi = li / kNumInnerPer;
    const float* sEff = getSignsEff(oi);
    if(isBf16Layer[li]) {
      buildWqkvEff(*refs.attn[li], tmpKn);
      tmpNk.resize(static_cast<size_t>(kNQkv) * kCIn);
      if(sEff == nullptr) {
        for(int n = 0; n < kNQkv; ++n)
          for(int k = 0; k < kCIn; ++k)
            tmpNk[static_cast<size_t>(n) * kCIn + k] = tmpKn[static_cast<size_t>(k) * kNQkv + n];
      } else {
        rotateWknToWnkWithSigns(sEff, tmpKn.data(), tmpNk.data(), kNQkv);
      }
      for(int n = 0; n < kCIn; ++n) {
        float* row = tmpNk.data() + static_cast<size_t>(n) * kCIn;
        for(int k = 0; k < kCIn; ++k) row[k] *= kLog2eScale;
      }
      lyrArgs[li].push_back(addBf16("bf_wqkv_" + std::to_string(li), {kNQkv, kCIn}, tmpNk.data(), tmpNk.size()));

      // wo_t [384, 384] = Q_eff @ outProj^T via FWHT-384
      tmpMat.resize(static_cast<size_t>(kCIn) * kCIn);
      rotateRowsToColsScaledWithSigns(sEff, refs.attn[li]->outProj.weights.data(), nullptr, tmpMat.data(), kCIn);
      lyrArgs[li].push_back(addBf16("bf_wo_" + std::to_string(li), {kCIn, kCIn}, tmpMat.data(), tmpMat.size()));

      buildWguEff(*refs.ffn[li], tmpKn);
      tmpNk.resize(static_cast<size_t>(kNWgu) * kCIn);
      if(sEff == nullptr) {
        for(int n = 0; n < kNWgu; ++n)
          for(int k = 0; k < kCIn; ++k)
            tmpNk[static_cast<size_t>(n) * kCIn + k] = tmpKn[static_cast<size_t>(k) * kNWgu + n];
      } else {
        rotateWknToWnkWithSigns(sEff, tmpKn.data(), tmpNk.data(), kNWgu);
      }
      lyrArgs[li].push_back(addBf16("bf_wgu_" + std::to_string(li), {kNWgu, kCIn}, tmpNk.data(), tmpNk.size()));

      // wd_t [384, 1152] = Q_eff @ linear2^T via FWHT-384
      tmpMat.resize(static_cast<size_t>(kCIn) * kCFfn);
      rotateRowsToColsScaledWithSigns(sEff, refs.ffn[li]->linear2.weights.data(), nullptr, tmpMat.data(), kCFfn);
      lyrArgs[li].push_back(addBf16("bf_wd_" + std::to_string(li), {kCIn, kCFfn}, tmpMat.data(), tmpMat.size()));
    } else {
      const float cQ = qcache->cQkv[static_cast<size_t>(li)];
      const float cG = qcache->cWgu[static_cast<size_t>(li)];
      const float actMq = cQ / 127.0f;
      const float actMg = cG / 127.0f;
      const float* wsQkv = qcache->wsQkv.data() + static_cast<size_t>(li) * kNQkv;
      const float* wsGu = qcache->wsGu.data() + static_cast<size_t>(li) * kNWgu;

      lyrArgs[li].push_back(addS8(
        "i8_wqkv_" + std::to_string(li), {kNQkv, kCIn},
        qcache->wqkvI8.data() + static_cast<size_t>(li) * kNQkv * kCIn,
        static_cast<size_t>(kNQkv) * kCIn
      ));

      // wo_w [384, 384] = (Q_eff @ outProj^T) * (ws_qkv[768..1151] * actMq)[None, :] via FWHT-384
      colScTmp.resize(kCIn);
      for(int c = 0; c < kCIn; ++c) colScTmp[static_cast<size_t>(c)] = wsQkv[2 * kCIn + c] * actMq;
      tmpMat.resize(static_cast<size_t>(kCIn) * kCIn);
      rotateRowsToColsScaledWithSigns(sEff, refs.attn[li]->outProj.weights.data(), colScTmp.data(), tmpMat.data(), kCIn);
      lyrArgs[li].push_back(addBf16("wo_wobf_" + std::to_string(li), {kCIn, kCIn}, tmpMat.data(), tmpMat.size()));

      lyrArgs[li].push_back(addS8(
        "i8_wgu_" + std::to_string(li), {kNWgu, kCIn},
        qcache->wguI8.data() + static_cast<size_t>(li) * kNWgu * kCIn,
        static_cast<size_t>(kNWgu) * kCIn
      ));

      // ws_g [1152], ws_u [1152]
      std::vector<float> wsG(kCFfn), wsU(kCFfn);
      std::memcpy(wsG.data(), wsGu, static_cast<size_t>(kC0Ffn) * sizeof(float));
      std::memcpy(wsG.data() + kC0Ffn, wsGu + 2 * kC0Ffn, static_cast<size_t>(kC1Ffn) * sizeof(float));
      std::memcpy(wsU.data(), wsGu + kC0Ffn, static_cast<size_t>(kC0Ffn) * sizeof(float));
      std::memcpy(wsU.data() + kC0Ffn, wsGu + 2 * kC0Ffn + kC1Ffn, static_cast<size_t>(kC1Ffn) * sizeof(float));

      // wd_w [384, 1152] = (Q_eff @ linear2^T) * (ws_u * actMg)[None, :] via FWHT-384
      colScTmp.resize(kCFfn);
      for(int c = 0; c < kCFfn; ++c) colScTmp[static_cast<size_t>(c)] = wsU[static_cast<size_t>(c)] * actMg;
      tmpMat.resize(static_cast<size_t>(kCIn) * kCFfn);
      rotateRowsToColsScaledWithSigns(sEff, refs.ffn[li]->linear2.weights.data(), colScTmp.data(), tmpMat.data(), kCFfn);
      lyrArgs[li].push_back(addBf16("wd_wdbf_" + std::to_string(li), {kCIn, kCFfn}, tmpMat.data(), tmpMat.size()));

      std::vector<float> wsQkv2(2 * kCIn);
      for(int c = 0; c < kCIn; ++c) wsQkv2[static_cast<size_t>(c)] = wsQkv[c] * actMq * kLog2eScale;
      for(int c = 0; c < kCIn; ++c) wsQkv2[static_cast<size_t>(kCIn + c)] = wsQkv[kCIn + c] * actMq;
      packWs8N(wsQkv2.data(), 2 * kCIn, tmpPk);
      lyrArgs[li].push_back(addF32("wsqkv_" + std::to_string(li), {8, 2 * kCIn}, tmpPk));

      packSc2x8x384(127.0f / cQ, 127.0f / cG, tmpPk);
      lyrArgs[li].push_back(addF32("sc384_" + std::to_string(li), {2, 8, kSPad}, tmpPk));

      for(float& v : wsG) v *= actMg;
      packWs8N(wsG.data(), kCFfn, tmpPk);
      lyrArgs[li].push_back(addF32("wsgh_" + std::to_string(li), {8, kCFfn}, tmpPk));
    }
  }

  // 33 layer RoPE [12, 16, 384] bf16
  int ropeC[kNumLayers], ropeS[kNumLayers];
  for(int li = 0; li < kNumLayers; ++li) {
    ropeC[li] = addW("rc_" + std::to_string(li), {kHeads, kHalfDim, kSPad}, PjrtDType::BF16);
    ropeS[li] = addW("rs_" + std::to_string(li), {kHeads, kHalfDim, kSPad}, PjrtDType::BF16);
    buildRopePairBf16(
      *refs.attn[li], kSPad, /*layoutHsp=*/false,
      res.weightParams[static_cast<size_t>(ropeC[li]) - res.graphInputs.size()].bf16Data,
      res.weightParams[static_cast<size_t>(ropeS[li]) - res.graphInputs.size()].bf16Data
    );
  }

  auto argType = [&](int idx) -> std::string {
    if(idx < static_cast<int>(res.graphInputs.size())) {
      const auto& gi = res.graphInputs[static_cast<size_t>(idx)];
      return tensorTypeStr(gi.dims, gi.dtype);
    }
    const auto& wp = res.weightParams[static_cast<size_t>(idx) - res.graphInputs.size()];
    return tensorTypeStr(wp.dims, wp.dtype);
  };
  auto argRank = [&](int idx) -> int {
    if(idx < static_cast<int>(res.graphInputs.size())) {
      return static_cast<int>(res.graphInputs[static_cast<size_t>(idx)].dims.size());
    }
    return static_cast<int>(res.weightParams[static_cast<size_t>(idx) - res.graphInputs.size()].dims.size());
  };

  std::ostringstream b;
  int vid = 0;
  auto tmp = [&](const char* pfx) { return "%" + std::string(pfx) + std::to_string(vid++); };
  auto silu = [&](const std::string& x, const std::vector<int64_t>& sh) {
    std::string ty = tensorTypeStr(sh, PjrtDType::F32);
    std::string sg = tmp("sg"), o = tmp("sl");
    b << "    " << sg << " = stablehlo.logistic " << x << " : " << ty << "\n";
    b << "    " << o << " = stablehlo.multiply " << x << ", " << sg << " : " << ty << "\n";
    return o;
  };

  // Optional 2D (nnYLen, nnXLen) -> (19, 19) zero-pad on bottom/right
  std::string xsp19 = "%arg0";
  std::string c0 = tmp("c0");
  b << "    " << c0 << " = stablehlo.constant dense<0.000000e+00> : tensor<f32>\n";
  if(nnYLen < 19 || nnXLen < 19) {
    xsp19 = tmp("xpad");
    b << "    " << xsp19 << " = stablehlo.pad %arg0, " << c0
      << ", low = [0, 0, 0, 0], high = [0, 0, " << (19 - nnYLen) << ", " << (19 - nnXLen)
      << "], interior = [0, 0, 0, 0] : (" << tensorTypeStr({B, 22, Y, X}, PjrtDType::F32)
      << ", tensor<f32>) -> " << tensorTypeStr({B, 22, 19, 19}, PjrtDType::F32) << "\n";
  }

  // Dynamic mask pack [B, 8, 384] f32 + Stem
  std::string mSl = tmp("msl"), m361 = tmp("m361"), z23 = tmp("z23"), m384 = tmp("m384");
  std::string ms1 = tmp("ms1"), msb = tmp("msb"), c384 = tmp("c384"), np1 = tmp("np1"), npr = tmp("npr");
  std::string m3r = tmp("m3r"), nrr = tmp("nrr"), z6 = tmp("z6"), mpk = tmp("mpk");
  b << "    " << mSl << " = stablehlo.slice " << xsp19 << " [0:" << B << ", 0:1, 0:19, 0:19] : (" << tensorTypeStr({B, 22, 19, 19}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, 1, 19, 19}, PjrtDType::F32) << "\n";
  b << "    " << m361 << " = stablehlo.reshape " << mSl << " : (" << tensorTypeStr({B, 1, 19, 19}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, 361}, PjrtDType::F32) << "\n";
  b << "    " << z23 << " = stablehlo.constant dense<0.000000e+00> : " << tensorTypeStr({B, 23}, PjrtDType::F32) << "\n";
  b << "    " << m384 << " = stablehlo.concatenate " << m361 << ", " << z23 << ", dim = 1 : (" << tensorTypeStr({B, 361}, PjrtDType::F32) << ", " << tensorTypeStr({B, 23}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, 384}, PjrtDType::F32) << "\n";
  b << "    " << ms1 << " = stablehlo.reduce(" << m384 << " init: " << c0 << ") applies stablehlo.add across dimensions = [1] : (" << tensorTypeStr({B, 384}, PjrtDType::F32) << ", tensor<f32>) -> " << tensorTypeStr({B}, PjrtDType::F32) << "\n";
  b << "    " << msb << " = stablehlo.reshape " << ms1 << " : (" << tensorTypeStr({B}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, 1}, PjrtDType::F32) << "\n";
  b << "    " << c384 << " = stablehlo.constant dense<3.840000e+02> : " << tensorTypeStr({B, 1}, PjrtDType::F32) << "\n";
  b << "    " << np1 << " = stablehlo.subtract " << c384 << ", " << msb << " : " << tensorTypeStr({B, 1}, PjrtDType::F32) << "\n";
  b << "    " << npr << " = stablehlo.broadcast_in_dim " << np1 << ", dims = [0, 1] : (" << tensorTypeStr({B, 1}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, 384}, PjrtDType::F32) << "\n";
  b << "    " << m3r << " = stablehlo.reshape " << m384 << " : (" << tensorTypeStr({B, 384}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, 1, 384}, PjrtDType::F32) << "\n";
  b << "    " << nrr << " = stablehlo.reshape " << npr << " : (" << tensorTypeStr({B, 384}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, 1, 384}, PjrtDType::F32) << "\n";
  b << "    " << z6 << " = stablehlo.constant dense<0.000000e+00> : " << tensorTypeStr({B, 6, 384}, PjrtDType::F32) << "\n";
  b << "    " << mpk << " = stablehlo.concatenate " << m3r << ", " << nrr << ", " << z6 << ", dim = 1 : (" << tensorTypeStr({B, 1, 384}, PjrtDType::F32) << ", " << tensorTypeStr({B, 1, 384}, PjrtDType::F32) << ", " << tensorTypeStr({B, 6, 384}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, 8, 384}, PjrtDType::F32) << "\n";

  std::string xsb = tmp("xsb"), xgb = tmp("xgb"), cv = tmp("cv"), cvr = tmp("cvr"), glm = tmp("glm");
  std::string glb = tmp("glb"), sta = tmp("sta"), mbc = tmp("mbc"), stm = tmp("stm"), stem = tmp("stem");
  b << "    " << xsb << " = stablehlo.convert " << xsp19 << " : (" << tensorTypeStr({B, 22, 19, 19}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, 22, 19, 19}, PjrtDType::BF16) << "\n";
  b << "    " << xgb << " = stablehlo.convert %arg1 : (" << tensorTypeStr({B, 19}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, 19}, PjrtDType::BF16) << "\n";
  b << "    " << cv << " = stablehlo.convolution(" << xsb << ", %arg" << argC3 << ") dim_numbers = [b, f, 0, 1]x[0, 1, i, o]->[b, 0, 1, f], window = {stride = [1, 1], pad = [[1, 1], [1, 1]], rhs_dilate = [1, 1]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64} : (" << tensorTypeStr({B, 22, 19, 19}, PjrtDType::BF16) << ", " << argType(argC3) << ") -> " << tensorTypeStr({B, 19, 19, 768}, PjrtDType::F32) << "\n";
  b << "    " << cvr << " = stablehlo.reshape " << cv << " : (" << tensorTypeStr({B, 19, 19, 768}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, 361, 768}, PjrtDType::F32) << "\n";
  b << "    " << glm << " = stablehlo.dot_general " << xgb << ", %arg" << argGl << ", contracting_dims = [1] x [0] : (" << tensorTypeStr({B, 19}, PjrtDType::BF16) << ", " << argType(argGl) << ") -> " << tensorTypeStr({B, 768}, PjrtDType::F32) << "\n";
  b << "    " << glb << " = stablehlo.broadcast_in_dim " << glm << ", dims = [0, 2] : (" << tensorTypeStr({B, 768}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, 361, 768}, PjrtDType::F32) << "\n";
  b << "    " << sta << " = stablehlo.add " << cvr << ", " << glb << " : " << tensorTypeStr({B, 361, 768}, PjrtDType::F32) << "\n";
  b << "    " << mbc << " = stablehlo.broadcast_in_dim " << m361 << ", dims = [0, 1] : (" << tensorTypeStr({B, 361}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, 361, 768}, PjrtDType::F32) << "\n";
  b << "    " << stm << " = stablehlo.multiply " << sta << ", " << mbc << " : " << tensorTypeStr({B, 361, 768}, PjrtDType::F32) << "\n";
  b << "    " << stem << " = stablehlo.convert " << stm << " : (" << tensorTypeStr({B, 361, 768}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, 361, 768}, PjrtDType::BF16) << "\n";

  // Outer Entry
  std::string ent = tmp("ent");
  b << "    " << ent << ":2 = stablehlo.custom_call @tpu_custom_call(" << stem << ", %arg" << entWin
    << ", %arg" << entBn << ", " << mpk << ") {backend_config = \"" << bcfg[roleEntry] << "\""
    << makeLayoutAttrs({3, argRank(entWin), argRank(entBn), 3}, {3, 3}, "_kernel")
    << "} : (" << tensorTypeStr({B, 361, 768}, PjrtDType::BF16) << ", " << argType(entWin) << ", "
    << argType(entBn) << ", " << tensorTypeStr({B, 8, 384}, PjrtDType::F32) << ") -> ("
    << tensorTypeStr({B, 768, 384}, PjrtDType::BF16) << ", " << tensorTypeStr({B, 384, 384}, PjrtDType::F32) << ")\n";
  std::string resO = ent + "#0";
  std::string resI = ent + "#1";

  // 11 Outer x 3 Inner layers + 10 Bridges
  for(int oi = 0; oi < kNumOuter; ++oi) {
    for(int ii = 0; ii < kNumInnerPer; ++ii) {
      int li = oi * kNumInnerPer + ii;
      int rIdx = isBf16Layer[li] ? roleInBf16 : roleInInt8;
      std::string ni = tmp("ri");
      std::vector<int> rk = {3};
      b << "    " << ni << " = stablehlo.custom_call @tpu_custom_call(" << resI;
      for(int ai : lyrArgs[li]) { b << ", %arg" << ai; rk.push_back(argRank(ai)); }
      b << ", %arg" << ropeC[li] << ", %arg" << ropeS[li] << ", " << mpk << ") {backend_config = \""
        << bcfg[rIdx] << "\"";
      rk.push_back(argRank(ropeC[li]));
      rk.push_back(argRank(ropeS[li]));
      rk.push_back(3);
      b << makeLayoutAttrs(rk, {3}, "_kernel") << "} : (" << tensorTypeStr({B, 384, 384}, PjrtDType::F32);
      for(int ai : lyrArgs[li]) b << ", " << argType(ai);
      b << ", " << argType(ropeC[li]) << ", " << argType(ropeS[li]) << ", "
        << tensorTypeStr({B, 8, 384}, PjrtDType::F32) << ") -> "
        << tensorTypeStr({B, 384, 384}, PjrtDType::F32) << "\n";
      resI = ni;
    }
    if(oi < kNumOuter - 1) {
      bool doUn = !isUnrotBlock[oi];
      int rIdx = doUn ? roleBrUnrot : roleBrNorot;
      std::string bro = tmp("br");
      std::vector<int> rk = {3, 3};
      b << "    " << bro << ":2 = stablehlo.custom_call @tpu_custom_call(" << resO << ", " << resI;
      if(doUn) { b << ", %arg" << brs[oi].qun; rk.push_back(argRank(brs[oi].qun)); }
      b << ", %arg" << brs[oi].wout << ", %arg" << brs[oi].win << ", %arg" << brs[oi].bn384
        << ", %arg" << brs[oi].bn768 << ", " << mpk << ") {backend_config = \"" << bcfg[rIdx] << "\"";
      rk.push_back(argRank(brs[oi].wout));
      rk.push_back(argRank(brs[oi].win));
      rk.push_back(argRank(brs[oi].bn384));
      rk.push_back(argRank(brs[oi].bn768));
      rk.push_back(3);
      b << makeLayoutAttrs(rk, {3, 3}, "_kernel_ov") << "} : ("
        << tensorTypeStr({B, 768, 384}, PjrtDType::BF16) << ", "
        << tensorTypeStr({B, 384, 384}, PjrtDType::F32);
      if(doUn) b << ", " << argType(brs[oi].qun);
      b << ", " << argType(brs[oi].wout) << ", " << argType(brs[oi].win) << ", "
        << argType(brs[oi].bn384) << ", " << argType(brs[oi].bn768) << ", "
        << tensorTypeStr({B, 8, 384}, PjrtDType::F32) << ") -> ("
        << tensorTypeStr({B, 768, 384}, PjrtDType::BF16) << ", "
        << tensorTypeStr({B, 384, 384}, PjrtDType::F32) << ")\n";
      resO = bro + "#0";
      resI = bro + "#1";
    }
  }

  // Outer Exit PGV (norot when block 10 is unrotated BF16, unrot when block 10 is rotated)
  const bool exUn = !isUnrotBlock[10];
  std::string pgv = tmp("pgv");
  std::vector<int> erk = {3, 3};
  b << "    " << pgv << " = stablehlo.custom_call @tpu_custom_call(" << resO << ", " << resI;
  if(exUn) { b << ", %arg" << exQun; erk.push_back(argRank(exQun)); }
  b << ", %arg" << exWout << ", %arg" << exBn384 << ", %arg" << exBn768
    << ", %arg" << exPgv << ", %arg" << exGvs << ", %arg" << exGvb << ", " << mpk
    << ") {backend_config = \"" << bcfg[exUn ? roleExUnrot : roleExNorot] << "\"";
  erk.push_back(argRank(exWout));
  erk.push_back(argRank(exBn384));
  erk.push_back(argRank(exBn768));
  erk.push_back(argRank(exPgv));
  erk.push_back(argRank(exGvs));
  erk.push_back(argRank(exGvb));
  erk.push_back(3);
  b << makeLayoutAttrs(erk, {3}, "_kernel") << "} : ("
    << tensorTypeStr({B, 768, 384}, PjrtDType::BF16) << ", "
    << tensorTypeStr({B, 384, 384}, PjrtDType::F32);
  if(exUn) b << ", " << argType(exQun);
  b << ", " << argType(exWout) << ", " << argType(exBn384) << ", " << argType(exBn768)
    << ", " << argType(exPgv) << ", " << argType(exGvs) << ", " << argType(exGvb)
    << ", " << tensorTypeStr({B, 8, 384}, PjrtDType::F32) << ") -> "
    << tensorTypeStr({B, 384, 384}, PjrtDType::F32) << "\n";

  // 5-Head Tail -> 5 separate KataGo outputs with fixed 3D/2D ranks
  std::string c1 = tmp("c1"), mss = tmp("mss"), sln = tmp("sln"), c14 = tmp("c14"), sl14 = tmp("sl14");
  std::string c01 = tmp("c01"), msc = tmp("msc"), slq = tmp("slq"), c001 = tmp("c001"), mq0 = tmp("mq0"), mqd = tmp("mqd");
  b << "    " << c1 << " = stablehlo.constant dense<1.000000e+00> : " << tensorTypeStr({B, 1}, PjrtDType::F32) << "\n";
  b << "    " << mss << " = stablehlo.maximum " << msb << ", " << c1 << " : " << tensorTypeStr({B, 1}, PjrtDType::F32) << "\n";
  b << "    " << sln << " = stablehlo.sqrt " << mss << " : " << tensorTypeStr({B, 1}, PjrtDType::F32) << "\n";
  b << "    " << c14 << " = stablehlo.constant dense<1.400000e+01> : " << tensorTypeStr({B, 1}, PjrtDType::F32) << "\n";
  b << "    " << sl14 << " = stablehlo.subtract " << sln << ", " << c14 << " : " << tensorTypeStr({B, 1}, PjrtDType::F32) << "\n";
  b << "    " << c01 << " = stablehlo.constant dense<1.000000e-01> : " << tensorTypeStr({B, 1}, PjrtDType::F32) << "\n";
  b << "    " << msc << " = stablehlo.multiply " << sl14 << ", " << c01 << " : " << tensorTypeStr({B, 1}, PjrtDType::F32) << "\n";
  b << "    " << slq << " = stablehlo.multiply " << sl14 << ", " << sl14 << " : " << tensorTypeStr({B, 1}, PjrtDType::F32) << "\n";
  b << "    " << c001 << " = stablehlo.constant dense<1.000000e-02> : " << tensorTypeStr({B, 1}, PjrtDType::F32) << "\n";
  b << "    " << mq0 << " = stablehlo.multiply " << slq << ", " << c001 << " : " << tensorTypeStr({B, 1}, PjrtDType::F32) << "\n";
  b << "    " << mqd << " = stablehlo.subtract " << mq0 << ", " << c01 << " : " << tensorTypeStr({B, 1}, PjrtDType::F32) << "\n";

  std::string p1cs = tmp("p1cs"), g1cs = tmp("g1cs"), v1cs = tmp("v1cs");
  b << "    " << p1cs << " = stablehlo.slice " << pgv << " [0:" << B << ", 0:96, 0:384] : (" << tensorTypeStr({B, 384, 384}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, 96, 384}, PjrtDType::F32) << "\n";
  b << "    " << g1cs << " = stablehlo.slice " << pgv << " [0:" << B << ", 96:192, 0:384] : (" << tensorTypeStr({B, 384, 384}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, 96, 384}, PjrtDType::F32) << "\n";
  b << "    " << v1cs << " = stablehlo.slice " << pgv << " [0:" << B << ", 192:384, 0:384] : (" << tensorTypeStr({B, 384, 384}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, 192, 384}, PjrtDType::F32) << "\n";

  // Official KataGo applyGPool masked max: g1 + (mask - 1.0f) (safe even on all-zero mask)
  std::string g1s = tmp("g1s"), ms96 = tmp("ms96"), g1m = tmp("g1m"), msc96 = tmp("msc96"), g1ms = tmp("g1ms");
  std::string m384_96 = tmp("m96"), cOne96 = tmp("co96"), mSh = tmp("msh"), g1mk = tmp("g1mk"), cninf = tmp("cninf"), g1x = tmp("g1x"), gpp = tmp("gpp");
  b << "    " << g1s << " = stablehlo.reduce(" << g1cs << " init: " << c0 << ") applies stablehlo.add across dimensions = [2] : (" << tensorTypeStr({B, 96, 384}, PjrtDType::F32) << ", tensor<f32>) -> " << tensorTypeStr({B, 96}, PjrtDType::F32) << "\n";
  b << "    " << ms96 << " = stablehlo.broadcast_in_dim " << mss << ", dims = [0, 1] : (" << tensorTypeStr({B, 1}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, 96}, PjrtDType::F32) << "\n";
  b << "    " << g1m << " = stablehlo.divide " << g1s << ", " << ms96 << " : " << tensorTypeStr({B, 96}, PjrtDType::F32) << "\n";
  b << "    " << msc96 << " = stablehlo.broadcast_in_dim " << msc << ", dims = [0, 1] : (" << tensorTypeStr({B, 1}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, 96}, PjrtDType::F32) << "\n";
  b << "    " << g1ms << " = stablehlo.multiply " << g1m << ", " << msc96 << " : " << tensorTypeStr({B, 96}, PjrtDType::F32) << "\n";
  b << "    " << m384_96 << " = stablehlo.broadcast_in_dim " << m384 << ", dims = [0, 2] : (" << tensorTypeStr({B, 384}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, 96, 384}, PjrtDType::F32) << "\n";
  b << "    " << cOne96 << " = stablehlo.constant dense<1.000000e+00> : " << tensorTypeStr({B, 96, 384}, PjrtDType::F32) << "\n";
  b << "    " << mSh << " = stablehlo.subtract " << m384_96 << ", " << cOne96 << " : " << tensorTypeStr({B, 96, 384}, PjrtDType::F32) << "\n";
  b << "    " << g1mk << " = stablehlo.add " << g1cs << ", " << mSh << " : " << tensorTypeStr({B, 96, 384}, PjrtDType::F32) << "\n";
  b << "    " << cninf << " = stablehlo.constant dense<-3.40282347e+38> : tensor<f32>\n";
  b << "    " << g1x << " = stablehlo.reduce(" << g1mk << " init: " << cninf << ") applies stablehlo.maximum across dimensions = [2] : (" << tensorTypeStr({B, 96, 384}, PjrtDType::F32) << ", tensor<f32>) -> " << tensorTypeStr({B, 96}, PjrtDType::F32) << "\n";
  b << "    " << gpp << " = stablehlo.concatenate " << g1m << ", " << g1ms << ", " << g1x << ", dim = 1 : (" << tensorTypeStr({B, 96}, PjrtDType::F32) << ", " << tensorTypeStr({B, 96}, PjrtDType::F32) << ", " << tensorTypeStr({B, 96}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, 288}, PjrtDType::F32) << "\n";

  // OutputPolicy [B, polOc, Y*X]
  std::string gb = tmp("gb"), gbbc = tmp("gbbc"), p1a = tmp("p1a"), p1ms = tmp("p1ms"), p1mb = tmp("p1mb"), p1sc = tmp("p1sc"), p1bn = tmp("p1bn");
  b << "    " << gb << " = stablehlo.dot_general " << gpp << ", %arg" << hGpbw << ", contracting_dims = [1] x [0] : (" << tensorTypeStr({B, 288}, PjrtDType::F32) << ", " << argType(hGpbw) << ") -> " << tensorTypeStr({B, 96}, PjrtDType::F32) << "\n";
  b << "    " << gbbc << " = stablehlo.broadcast_in_dim " << gb << ", dims = [0, 1] : (" << tensorTypeStr({B, 96}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, 96, 384}, PjrtDType::F32) << "\n";
  b << "    " << p1a << " = stablehlo.add " << p1cs << ", " << gbbc << " : " << tensorTypeStr({B, 96, 384}, PjrtDType::F32) << "\n";
  b << "    " << p1ms << " = stablehlo.broadcast_in_dim %arg" << hP1ms << ", dims = [1] : (" << argType(hP1ms) << ") -> " << tensorTypeStr({B, 96, 384}, PjrtDType::F32) << "\n";
  b << "    " << p1mb << " = stablehlo.broadcast_in_dim %arg" << hP1mb << ", dims = [1] : (" << argType(hP1mb) << ") -> " << tensorTypeStr({B, 96, 384}, PjrtDType::F32) << "\n";
  b << "    " << p1sc << " = stablehlo.multiply " << p1a << ", " << p1ms << " : " << tensorTypeStr({B, 96, 384}, PjrtDType::F32) << "\n";
  b << "    " << p1bn << " = stablehlo.add " << p1sc << ", " << p1mb << " : " << tensorTypeStr({B, 96, 384}, PjrtDType::F32) << "\n";
  std::string p1act = silu(p1bn, {B, 96, 384});
  std::string p1m = tmp("p1m"), p2_384 = tmp("p2a"), p2_361 = tmp("p2b"), outPol = tmp("opol");
  b << "    " << p1m << " = stablehlo.multiply " << p1act << ", " << m384_96 << " : " << tensorTypeStr({B, 96, 384}, PjrtDType::F32) << "\n";
  b << "    " << p2_384 << " = stablehlo.dot_general " << p1m << ", %arg" << hP2w << ", contracting_dims = [1] x [0] : (" << tensorTypeStr({B, 96, 384}, PjrtDType::F32) << ", " << argType(hP2w) << ") -> " << tensorTypeStr({B, 384, polOc}, PjrtDType::F32) << "\n";
  b << "    " << p2_361 << " = stablehlo.slice " << p2_384 << " [0:" << B << ", 0:361, 0:" << polOc << "] : (" << tensorTypeStr({B, 384, polOc}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, 361, polOc}, PjrtDType::F32) << "\n";
  if(nnYLen == 19 && nnXLen == 19) {
    b << "    " << outPol << " = stablehlo.transpose " << p2_361 << ", dims = [0, 2, 1] : (" << tensorTypeStr({B, 361, polOc}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, polOc, 361}, PjrtDType::F32) << "\n";
  } else {
    std::string p2Grid = tmp("p2g"), p2Sl = tmp("p2sl"), p2Tr = tmp("p2tr");
    b << "    " << p2Grid << " = stablehlo.reshape " << p2_361 << " : (" << tensorTypeStr({B, 361, polOc}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, 19, 19, polOc}, PjrtDType::F32) << "\n";
    b << "    " << p2Sl << " = stablehlo.slice " << p2Grid << " [0:" << B << ", 0:" << Y << ", 0:" << X << ", 0:" << polOc << "] : (" << tensorTypeStr({B, 19, 19, polOc}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, Y, X, polOc}, PjrtDType::F32) << "\n";
    b << "    " << p2Tr << " = stablehlo.transpose " << p2Sl << ", dims = [0, 3, 1, 2] : (" << tensorTypeStr({B, Y, X, polOc}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, polOc, Y, X}, PjrtDType::F32) << "\n";
    b << "    " << outPol << " = stablehlo.reshape " << p2Tr << " : (" << tensorTypeStr({B, polOc, Y, X}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, polOc, Y * X}, PjrtDType::F32) << "\n";
  }

  // OutputPolicyPass [B, polOc]
  std::string pm0 = tmp("pm0"), pmb = tmp("pmb"), pm1 = tmp("pm1"), outPass = tmp("opass");
  b << "    " << pm0 << " = stablehlo.dot_general " << gpp << ", %arg" << hGppw << ", contracting_dims = [1] x [0] : (" << tensorTypeStr({B, 288}, PjrtDType::F32) << ", " << argType(hGppw) << ") -> " << tensorTypeStr({B, passMid}, PjrtDType::F32) << "\n";
  b << "    " << pmb << " = stablehlo.broadcast_in_dim %arg" << hGppb << ", dims = [1] : (" << argType(hGppb) << ") -> " << tensorTypeStr({B, passMid}, PjrtDType::F32) << "\n";
  b << "    " << pm1 << " = stablehlo.add " << pm0 << ", " << pmb << " : " << tensorTypeStr({B, passMid}, PjrtDType::F32) << "\n";
  std::string pmact = silu(pm1, {B, passMid});
  b << "    " << outPass << " = stablehlo.dot_general " << pmact << ", %arg" << hGpp2w << ", contracting_dims = [1] x [0] : (" << tensorTypeStr({B, passMid}, PjrtDType::F32) << ", " << argType(hGpp2w) << ") -> " << tensorTypeStr({B, polOc}, PjrtDType::F32) << "\n";

  // Value & ScoreValue [B, 3], [B, 6]
  std::string v1s = tmp("v1s"), ms192 = tmp("ms192"), v1m = tmp("v1m"), msc192 = tmp("msc192"), mqd192 = tmp("mqd192"), v1ms = tmp("v1ms"), v1mq = tmp("v1mq"), gpv = tmp("gpv");
  b << "    " << v1s << " = stablehlo.reduce(" << v1cs << " init: " << c0 << ") applies stablehlo.add across dimensions = [2] : (" << tensorTypeStr({B, 192, 384}, PjrtDType::F32) << ", tensor<f32>) -> " << tensorTypeStr({B, 192}, PjrtDType::F32) << "\n";
  b << "    " << ms192 << " = stablehlo.broadcast_in_dim " << mss << ", dims = [0, 1] : (" << tensorTypeStr({B, 1}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, 192}, PjrtDType::F32) << "\n";
  b << "    " << v1m << " = stablehlo.divide " << v1s << ", " << ms192 << " : " << tensorTypeStr({B, 192}, PjrtDType::F32) << "\n";
  b << "    " << msc192 << " = stablehlo.broadcast_in_dim " << msc << ", dims = [0, 1] : (" << tensorTypeStr({B, 1}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, 192}, PjrtDType::F32) << "\n";
  b << "    " << mqd192 << " = stablehlo.broadcast_in_dim " << mqd << ", dims = [0, 1] : (" << tensorTypeStr({B, 1}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, 192}, PjrtDType::F32) << "\n";
  b << "    " << v1ms << " = stablehlo.multiply " << v1m << ", " << msc192 << " : " << tensorTypeStr({B, 192}, PjrtDType::F32) << "\n";
  b << "    " << v1mq << " = stablehlo.multiply " << v1m << ", " << mqd192 << " : " << tensorTypeStr({B, 192}, PjrtDType::F32) << "\n";
  b << "    " << gpv << " = stablehlo.concatenate " << v1m << ", " << v1ms << ", " << v1mq << ", dim = 1 : (" << tensorTypeStr({B, 192}, PjrtDType::F32) << ", " << tensorTypeStr({B, 192}, PjrtDType::F32) << ", " << tensorTypeStr({B, 192}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, 576}, PjrtDType::F32) << "\n";

  std::string v20 = tmp("v20"), v2b = tmp("v2b"), v21 = tmp("v21");
  b << "    " << v20 << " = stablehlo.dot_general " << gpv << ", %arg" << hV2w << ", contracting_dims = [1] x [0] : (" << tensorTypeStr({B, 576}, PjrtDType::F32) << ", " << argType(hV2w) << ") -> " << tensorTypeStr({B, v2C}, PjrtDType::F32) << "\n";
  b << "    " << v2b << " = stablehlo.broadcast_in_dim %arg" << hV2b << ", dims = [1] : (" << argType(hV2b) << ") -> " << tensorTypeStr({B, v2C}, PjrtDType::F32) << "\n";
  b << "    " << v21 << " = stablehlo.add " << v20 << ", " << v2b << " : " << tensorTypeStr({B, v2C}, PjrtDType::F32) << "\n";
  std::string v2 = silu(v21, {B, v2C});

  std::string v30 = tmp("v30"), v3b = tmp("v3b"), outVal = tmp("oval"), sv30 = tmp("sv30"), sv3b = tmp("sv3b"), outSv = tmp("osv");
  b << "    " << v30 << " = stablehlo.dot_general " << v2 << ", %arg" << hV3w << ", contracting_dims = [1] x [0] : (" << tensorTypeStr({B, v2C}, PjrtDType::F32) << ", " << argType(hV3w) << ") -> " << tensorTypeStr({B, 3}, PjrtDType::F32) << "\n";
  b << "    " << v3b << " = stablehlo.broadcast_in_dim %arg" << hV3b << ", dims = [1] : (" << argType(hV3b) << ") -> " << tensorTypeStr({B, 3}, PjrtDType::F32) << "\n";
  b << "    " << outVal << " = stablehlo.add " << v30 << ", " << v3b << " : " << tensorTypeStr({B, 3}, PjrtDType::F32) << "\n";
  b << "    " << sv30 << " = stablehlo.dot_general " << v2 << ", %arg" << hSv3w << ", contracting_dims = [1] x [0] : (" << tensorTypeStr({B, v2C}, PjrtDType::F32) << ", " << argType(hSv3w) << ") -> " << tensorTypeStr({B, 6}, PjrtDType::F32) << "\n";
  b << "    " << sv3b << " = stablehlo.broadcast_in_dim %arg" << hSv3b << ", dims = [1] : (" << argType(hSv3b) << ") -> " << tensorTypeStr({B, 6}, PjrtDType::F32) << "\n";
  b << "    " << outSv << " = stablehlo.add " << sv30 << ", " << sv3b << " : " << tensorTypeStr({B, 6}, PjrtDType::F32) << "\n";

  // OutputOwnership [B, Y*X]
  std::string owna = tmp("owna"), ownb = tmp("ownb"), outOwn = tmp("oown");
  b << "    " << owna << " = stablehlo.dot_general " << v1cs << ", %arg" << hOwnw << ", contracting_dims = [1] x [0] : (" << tensorTypeStr({B, 192, 384}, PjrtDType::F32) << ", " << argType(hOwnw) << ") -> " << tensorTypeStr({B, 384, 1}, PjrtDType::F32) << "\n";
  b << "    " << ownb << " = stablehlo.slice " << owna << " [0:" << B << ", 0:361, 0:1] : (" << tensorTypeStr({B, 384, 1}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, 361, 1}, PjrtDType::F32) << "\n";
  if(nnYLen == 19 && nnXLen == 19) {
    b << "    " << outOwn << " = stablehlo.reshape " << ownb << " : (" << tensorTypeStr({B, 361, 1}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, 361}, PjrtDType::F32) << "\n";
  } else {
    std::string ownGrid = tmp("owng"), ownSl = tmp("ownsl");
    b << "    " << ownGrid << " = stablehlo.reshape " << ownb << " : (" << tensorTypeStr({B, 361, 1}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, 19, 19}, PjrtDType::F32) << "\n";
    b << "    " << ownSl << " = stablehlo.slice " << ownGrid << " [0:" << B << ", 0:" << Y << ", 0:" << X << "] : (" << tensorTypeStr({B, 19, 19}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, Y, X}, PjrtDType::F32) << "\n";
    b << "    " << outOwn << " = stablehlo.reshape " << ownSl << " : (" << tensorTypeStr({B, Y, X}, PjrtDType::F32) << ") -> " << tensorTypeStr({B, Y * X}, PjrtDType::F32) << "\n";
  }

  const std::string tPol = tensorTypeStr({B, polOc, Y * X}, PjrtDType::F32);
  const std::string tPass = tensorTypeStr({B, polOc}, PjrtDType::F32);
  const std::string tVal = tensorTypeStr({B, 3}, PjrtDType::F32);
  const std::string tSv = tensorTypeStr({B, 6}, PjrtDType::F32);
  const std::string tOwn = tensorTypeStr({B, Y * X}, PjrtDType::F32);
  b << "    return " << outPol << ", " << outPass << ", " << outVal << ", " << outSv << ", " << outOwn
    << " : " << tPol << ", " << tPass << ", " << tVal << ", " << tSv << ", " << tOwn << "\n";

  res.graphOutputs.push_back({"OutputPolicy", {B, polOc, Y * X}, PjrtDType::F32});
  res.graphOutputs.push_back({"OutputPolicyPass", {B, polOc}, PjrtDType::F32});
  res.graphOutputs.push_back({"OutputValue", {B, 3}, PjrtDType::F32});
  res.graphOutputs.push_back({"OutputScoreValue", {B, 6}, PjrtDType::F32});
  res.graphOutputs.push_back({"OutputOwnership", {B, Y * X}, PjrtDType::F32});

  std::ostringstream full;
  full << "module @katago_pjrt_mosaic_" << pjrtMosaicModeToString(resolvedMode)
       << " attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {\n"
       << "  func.func public @main(";
  const size_t nAllArgs = res.graphInputs.size() + res.weightParams.size();
  for(size_t i = 0; i < nAllArgs; ++i) {
    if(i > 0) full << ", ";
    full << "%arg" << i << ": " << argType(static_cast<int>(i));
  }
  full << ") -> (" << tPol << ", " << tPass << ", " << tVal << ", " << tSv << ", " << tOwn << ") {\n"
       << b.str() << "  }\n}\n";
  res.mlirText = full.str();
  return res;
}

void runPjrtMosaicCpuUnitTests(const std::string& scratchDir) {
  // 1. Mode parsing & resolution (auto -> Bf16; 4 active tiers; legacy mixed2 & t0..t3 rejected)
  testAssert(parsePjrtMosaicMode("auto") == PjrtMosaicMode::Auto);
  testAssert(resolvePjrtMosaicMode(PjrtMosaicMode::Auto) == PjrtMosaicMode::Bf16);
  testAssert(parsePjrtMosaicMode("OFF") == PjrtMosaicMode::Off);
  testAssert(parsePjrtMosaicMode("bf16") == PjrtMosaicMode::Bf16);
  testAssert(parsePjrtMosaicMode("mixed16") == PjrtMosaicMode::Mixed16);
  testAssert(parsePjrtMosaicMode("mixed6") == PjrtMosaicMode::Mixed6);
  testAssert(parsePjrtMosaicMode("int8") == PjrtMosaicMode::Int8);
  for(const char* badMode : {"invalid_tier", "mixed2", "t0", "t1", "t2", "t3"}) {
    bool badThrew = false;
    try {
      (void)parsePjrtMosaicMode(badMode);
    } catch(const StringError&) {
      badThrew = true;
    }
    testAssert(badThrew);
  }

  // 2. Embedded zlib template decompression + 8-byte int64_t grid patching
  std::vector<uint8_t> rawBlob;
  decompressTemplatesBlob(rawBlob);
  testAssert(rawBlob.size() == KataGoPjrtMosaic::kMosaicBlobRawBytes);
  std::string cfgs[7];
  buildPatchedBackendConfigs(rawBlob, 24, cfgs);
  for(int i = 0; i < 7; ++i) testAssert(!cfgs[i].empty());

  // 3. roundToEvenF32 & quantI8Safe
  testAssert(isNonFiniteF32Bits(roundToEvenF32(std::numeric_limits<float>::quiet_NaN())));
  testAssert(isNonFiniteF32Bits(roundToEvenF32(std::numeric_limits<float>::infinity())));
  testAssert(roundToEvenF32(0.5f) == 0.0f);
  testAssert(roundToEvenF32(1.5f) == 2.0f);
  testAssert(roundToEvenF32(2.5f) == 2.0f);
  testAssert(roundToEvenF32(-2.5f) == -2.0f);
  testAssert(quantI8Safe(std::numeric_limits<float>::quiet_NaN()) == 0);
  testAssert(quantI8Safe(1000.0f) == 127);
  testAssert(quantI8Safe(-1000.0f) == -127);

  // 4. 2-stage BF2 FWHT-384 orthogonality & helper equivalence vs explicit Q^T
  {
    SplitMix64 rng(42ULL);
    float s[kCIn], d2a[kCIn], d2b[kCIn];
    for(int i = 0; i < kCIn; ++i) s[i] = rng.nextSign();
    deriveStage2Signs(s, d2a);
    deriveStage2Signs(s, d2b);
    for(int i = 0; i < kCIn; ++i) {
      testAssert(d2a[i] == d2b[i] && (d2a[i] == 1.0f || d2a[i] == -1.0f));
    }
    std::vector<float> qt(static_cast<size_t>(kCIn) * kCIn);
    buildQTransposeFromSigns(s, qt.data());
    // Check Q @ x == applyOrthoBf2(x) and Q^T @ (Q @ x) == x
    float x[kCIn], yFast[kCIn];
    for(int i = 0; i < kCIn; ++i) {
      x[i] = static_cast<float>((i % 13) - 6) * 0.25f;
      yFast[i] = x[i];
    }
    applyOrthoBf2(yFast, s, d2a);
    float maxDiff = 0.0f, maxInvDiff = 0.0f;
    for(int r = 0; r < kCIn; ++r) {
      float ref = 0.0f, inv = 0.0f;
      for(int c = 0; c < kCIn; ++c) {
        ref += qt[static_cast<size_t>(c) * kCIn + r] * x[c];
        inv += qt[static_cast<size_t>(r) * kCIn + c] * yFast[c];
      }
      maxDiff = std::max(maxDiff, std::fabs(yFast[r] - ref));
      maxInvDiff = std::max(maxInvDiff, std::fabs(inv - x[r]));
    }
    testAssert(maxDiff < 1.0e-5f);
    testAssert(maxInvDiff < 1.0e-5f);

    // Check rotateRowsToColsScaledWithSigns on 4 columns with scaling
    std::vector<float> bNk(4ULL * kCIn, 0.0f);
    for(size_t i = 0; i < bNk.size(); ++i) bNk[i] = static_cast<float>(static_cast<int>(i % 17u) - 8) * 0.1f;
    float colSc[4] = {0.5f, 1.25f, 0.75f, 2.0f};
    std::vector<float> outKn(static_cast<size_t>(kCIn) * 4ULL);
    rotateRowsToColsScaledWithSigns(s, bNk.data(), colSc, outKn.data(), 4);
    float maxColDiff = 0.0f;
    for(int r = 0; r < kCIn; ++r) {
      for(int c = 0; c < 4; ++c) {
        float ref = 0.0f;
        for(int k = 0; k < kCIn; ++k) ref += qt[static_cast<size_t>(k) * kCIn + r] * bNk[static_cast<size_t>(c) * kCIn + k];
        ref *= colSc[c];
        maxColDiff = std::max(maxColDiff, std::fabs(outKn[static_cast<size_t>(r) * 4ULL + c] - ref));
      }
    }
    testAssert(maxColDiff < 1.0e-5f);

    // Check zero-copy rotateXFromBf16IndexedWithSigns (skipping a zero-padded row) matches rotateXWithSigns
    std::vector<uint16_t> xBf16(3ULL * kCIn, 0u);
    std::vector<float> xF32Ref(2ULL * kCIn);
    for(int k = 0; k < kCIn; ++k) {
      float v0 = static_cast<float>((k % 19) - 9) * 0.125f;
      float v2 = static_cast<float>(((k + 7) % 19) - 9) * 0.125f;
      xBf16[static_cast<size_t>(k)] = float32ToBf16RNE(v0);
      xBf16[2ULL * kCIn + static_cast<size_t>(k)] = float32ToBf16RNE(v2);
      xF32Ref[static_cast<size_t>(k)] = bf16ToFloat32(xBf16[static_cast<size_t>(k)]);
      xF32Ref[kCIn + static_cast<size_t>(k)] = bf16ToFloat32(xBf16[2ULL * kCIn + static_cast<size_t>(k)]);
    }
    std::vector<int> validIdx = {0, 2};
    std::vector<float> outA(2ULL * kCIn), outB(2ULL * kCIn);
    rotateXFromBf16IndexedWithSigns(xBf16.data(), validIdx, s, outA.data());
    rotateXWithSigns(xF32Ref.data(), s, outB.data(), 2);
    for(size_t i = 0; i < outA.size(); ++i) {
      testAssert(std::fabs(outA[i] - outB[i]) < 1.0e-6f);
    }
  }

  // 5. 64-board CleanCalib64 legal generator (first 3 empty boards: 19x19=361, 13x13=169, 19x13=247)
  if(Board::MAX_LEN >= 19) {
    std::vector<float> sp, gl;
    generateMosaicCalibBoards64(sp, gl);
    testAssert(sp.size() == 64ULL * 22ULL * 19ULL * 19ULL);
    testAssert(gl.size() == 64ULL * 19ULL);
    testAssert(!hasAnyNonFiniteF32(sp.data(), sp.size()));
    testAssert(!hasAnyNonFiniteF32(gl.data(), gl.size()));
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
    for(int i = 0; i < 361; ++i) {
      s0 += sp[static_cast<size_t>(i)];
      s1 += sp[22ULL * 361ULL + static_cast<size_t>(i)];
      s2 += sp[44ULL * 361ULL + static_cast<size_t>(i)];
    }
    testAssert(std::fabs(s0 - 361.0f) < 1.0e-3f);
    testAssert(std::fabs(s1 - 169.0f) < 1.0e-3f);
    testAssert(std::fabs(s2 - 247.0f) < 1.0e-3f);
  }

  // 6. .qbin v3 atomic save, CRC32 load, schema/corruption & invalid-sign rejection
  MosaicQuantCache synthQc;
  synthQc.rotSigns.assign(static_cast<size_t>(kNumOuter) * kCIn, 1);
  for(size_t i = 1; i < synthQc.rotSigns.size(); i += 2) synthQc.rotSigns[i] = -1;
  synthQc.cQkv.assign(kNumLayers, 4.5f);
  synthQc.cWgu.assign(kNumLayers, 4.5f);
  synthQc.wqkvI8.assign(static_cast<size_t>(kNumLayers) * kNQkv * kCIn, 1);
  synthQc.wguI8.assign(static_cast<size_t>(kNumLayers) * kNWgu * kCIn, -1);
  synthQc.wsQkv.assign(static_cast<size_t>(kNumLayers) * kNQkv, 0.01f);
  synthQc.wsGu.assign(static_cast<size_t>(kNumLayers) * kNWgu, 0.01f);

  if(!scratchDir.empty()) {
    namespace fs = std::filesystem;
    std::ostringstream shaSs;
    shaSs << std::hex << getCurrentPidU64();
    std::string fakeSha = shaSs.str();
    if(fakeSha.size() < 64) fakeSha.append(64 - fakeSha.size(), 'a');
    else fakeSha.resize(64);

    const fs::path qp = fs::path(scratchDir) / ("pjrt_mq_" + fakeSha.substr(0, 16) + "_v3.qbin");
    struct QbinCleanupGuard {
      fs::path p;
      ~QbinCleanupGuard() { std::error_code ec; fs::remove(p, ec); }
    } cleanupGuard{qp};

    trySaveMosaicQuantCache(scratchDir, fakeSha, synthQc, nullptr);
    MosaicQuantCache loaded;
    testAssert(tryLoadMosaicQuantCache(scratchDir, fakeSha, loaded, nullptr));
    testAssert(loaded.fromDisk);
    testAssert(loaded.rotSigns[0] == 1 && loaded.rotSigns[1] == -1);
    testAssert(loaded.wqkvI8[0] == 1 && loaded.wguI8[0] == -1);

    // Downgrade schemaVer to legacy v2 -> must reject (prevents 1-stage/2-stage basis mismatch)!
    {
      std::fstream f(qp, std::ios::in | std::ios::out | std::ios::binary);
      testAssert(f.is_open());
      const uint32_t oldVer = 2u;
      f.seekp(static_cast<std::streamoff>(offsetof(QbinHeader, schemaVer)));
      f.write(reinterpret_cast<const char*>(&oldVer), sizeof(oldVer));
    }
    {
      MosaicQuantCache oldVerLoad;
      testAssert(!tryLoadMosaicQuantCache(scratchDir, fakeSha, oldVerLoad, nullptr));
    }
    trySaveMosaicQuantCache(scratchDir, fakeSha, synthQc, nullptr);

    // Flip 1 byte in payload -> CRC32 must reject without mutating outCache!
    {
      std::fstream f(qp, std::ios::in | std::ios::out | std::ios::binary);
      testAssert(f.is_open());
      f.seekp(static_cast<std::streamoff>(sizeof(QbinHeader) + 16));
      char bByte = 0x5A;
      f.write(&bByte, 1);
    }
    MosaicQuantCache badLoad;
    testAssert(!tryLoadMosaicQuantCache(scratchDir, fakeSha, badLoad, nullptr));
    // Non-hex / path-traversal sha256 must be rejected
    testAssert(!tryLoadMosaicQuantCache(scratchDir, "../evil_path_0123456789abcdef0123456789abcdef0123456789abcdef0123", badLoad, nullptr));
    testAssert(!tryLoadMosaicQuantCache(scratchDir, "short_sha", badLoad, nullptr));

    // Uppercase SHA-256 save must match lowercase lookup
    std::string upperSha = fakeSha;
    for(char& ch : upperSha) { if(ch >= 'a' && ch <= 'f') ch = static_cast<char>(ch - 'a' + 'A'); }
    trySaveMosaicQuantCache(scratchDir, upperSha, synthQc, nullptr);
    MosaicQuantCache caseLoad;
    testAssert(tryLoadMosaicQuantCache(scratchDir, fakeSha, caseLoad, nullptr));

    // Negative validateMosaicQuantCache checks (ws == 0.0f, rotSigns == 0, cQkv == NaN)
    {
      MosaicQuantCache bad = synthQc;
      bad.wsQkv[0] = 0.0f;
      testAssert(!validateMosaicQuantCache(bad));
      bad = synthQc;
      bad.rotSigns[0] = 0;
      testAssert(!validateMosaicQuantCache(bad));
      bad = synthQc;
      bad.cQkv[0] = std::numeric_limits<float>::quiet_NaN();
      testAssert(!validateMosaicQuantCache(bad));
    }

    // LRU cap test in isolated subdir: 9 entries -> dst must survive and total == kMaxQbinEntries
    {
      const fs::path lruDir = fs::path(scratchDir) / ("pjrt_mq_lru_test_" + std::to_string(getCurrentPidU64()));
      struct DirCleanupGuard {
        fs::path d;
        ~DirCleanupGuard() { std::error_code ec; fs::remove_all(d, ec); }
      } lruGuard{lruDir};
      std::error_code ec;
      fs::create_directories(lruDir, ec);
      std::string lastSha;
      for(int idx = 0; idx < static_cast<int>(kMaxQbinEntries) + 1; ++idx) {
        std::ostringstream ss;
        ss << std::hex << idx;
        std::string s = ss.str();
        s.append(64 - s.size(), 'b');
        trySaveMosaicQuantCache(lruDir.string(), s, synthQc, nullptr);
        lastSha = s;
      }
      MosaicQuantCache lruLast;
      testAssert(tryLoadMosaicQuantCache(lruDir.string(), lastSha, lruLast, nullptr));
      size_t qbinCount = 0;
      for(const auto& ent : fs::directory_iterator(lruDir, ec)) {
        if(ent.is_regular_file(ec) && ent.path().extension() == ".qbin") ++qbinCount;
      }
      testAssert(qbinCount == kMaxQbinEntries);
    }
  }

  // 6b. Single-layer fast calibration (golden-section, zero-copy step=1, NaN rejection) & ActDenoise/TrajScale GPTQ
  {
    double loss0 = 123.0;
    testAssert(calibrateCClipFast(nullptr, 0, nullptr, 0, 32, &loss0) == 4.5f && loss0 == 0.0);

    SplitMix64 rng(12345ULL);
    constexpr int kSmallTok = 32;
    constexpr int kSmallOut = 64;
    std::vector<float> xTok(static_cast<size_t>(kSmallTok) * kCIn);
    std::vector<float> wNk(static_cast<size_t>(kSmallOut) * kCIn);
    for(float& v : xTok) v = (static_cast<float>(rng.nextInt(-1000, 1001)) / 500.0f);
    for(float& v : wNk) v = (static_cast<float>(rng.nextInt(-1000, 1001)) / 2000.0f);
    // Keep row 0 all-zero to verify ws[0] > 0.0f safety under 2-pass TrajScale
    std::fill(wNk.begin(), wNk.begin() + kCIn, 0.0f);
    double bestLoss = -1.0;
    const float cBest = calibrateCClipFast(xTok.data(), kSmallTok, wNk.data(), kSmallOut, 32, &bestLoss);
    testAssert(!isNonFiniteF32Bits(cBest) && cBest >= 1.0e-4f && cBest < 1.0e3f);
    testAssert(!isNonFiniteF64Bits(bestLoss) && bestLoss >= 0.0);
    std::vector<int8_t> qi;
    std::vector<float> ws;
    testAssert(quantWeightGptq(wNk.data(), xTok.data(), kSmallTok, kSmallOut, qi, ws));
    testAssert(qi.size() == static_cast<size_t>(kSmallOut) * kCIn && ws.size() == static_cast<size_t>(kSmallOut));
    for(float v : ws) testAssert(!isNonFiniteF32Bits(v) && v > 0.0f);

    // Negative NaN guards (verifies std::max / nth_element never silently swallow NaN)
    wNk[0] = std::numeric_limits<float>::quiet_NaN();
    testAssert(!quantWeightGptq(wNk.data(), xTok.data(), kSmallTok, kSmallOut, qi, ws));
    wNk[0] = 0.0f;
    xTok[0] = std::numeric_limits<float>::quiet_NaN();
    double nanLoss = 0.0;
    const float cNan = calibrateCClipFast(xTok.data(), kSmallTok, wNk.data(), kSmallOut, 32, &nanLoss);
    testAssert(isNonFiniteF32Bits(cNan) && isNonFiniteF64Bits(nanLoss));
  }

  // 7. Synthetic tf3-b11c768 whitelist positive/negative + 4-tier x multi-geometry MLIR emission
  {
    auto initConv = [](ConvLayerDesc& c, int ky, int kx, int ic, int oc) {
      c.convYSize = ky; c.convXSize = kx; c.dilationY = 1; c.dilationX = 1;
      c.inChannels = ic; c.outChannels = oc;
      c.weights.assign(static_cast<size_t>(ky) * static_cast<size_t>(kx) * static_cast<size_t>(ic) * static_cast<size_t>(oc), 0.01f);
    };
    auto initBN = [](BatchNormLayerDesc& bn, int c) {
      bn.numChannels = c;
      bn.mergedScale.assign(static_cast<size_t>(c), 1.0f);
      bn.mergedBias.assign(static_cast<size_t>(c), 0.0f);
    };
    auto initMM = [](MatMulLayerDesc& mm, int ic, int oc) {
      mm.inChannels = ic; mm.outChannels = oc;
      mm.weights.assign(static_cast<size_t>(ic) * static_cast<size_t>(oc), 0.01f);
    };
    auto initBias = [](MatBiasLayerDesc& mb, int c) {
      mb.numChannels = c;
      mb.weights.assign(static_cast<size_t>(c), 0.0f);
    };
    auto initRms = [](TransformerRMSNormDesc& rn, int c, float eps) {
      rn.numChannels = c; rn.epsilon = eps;
      rn.weight.assign(static_cast<size_t>(c), 1.0f);
    };

    ModelDesc md;
    md.modelVersion = 17;
    md.numInputChannels = 22;
    md.numInputGlobalChannels = 19;
    md.metaEncoderVersion = 0;
    md.numInputMetaChannels = 0;
    md.numPolicyChannels = 4;
    md.numValueChannels = 3;
    md.numScoreValueChannels = 6;
    md.numOwnershipChannels = 1;

    TrunkDesc& tr = md.trunk;
    tr.trunkNormKind = TRUNK_NORM_KIND_STANDARD;
    tr.trunkNumChannels = kCOut;
    tr.numBlocks = kNumOuter;
    initConv(tr.initialConv, 3, 3, 22, kCOut);
    initMM(tr.initialMatMul, 19, kCOut);
    initBN(tr.trunkTipBN, kCOut);
    tr.trunkTipActivation.activation = ACTIVATION_SILU;

    TransformerAttentionDesc* firstAttnPtr = nullptr;
    for(int oi = 0; oi < kNumOuter; ++oi) {
      auto* nb = new NestedBottleneckResidualBlockDesc();
      nb->numBlocks = 2 * kNumInnerPer;
      initBN(nb->preBN, kCOut);
      nb->preActivation.activation = ACTIVATION_SILU;
      initConv(nb->preConv, 1, 1, kCOut, kCIn);
      initBN(nb->postBN, kCIn);
      nb->postActivation.activation = ACTIVATION_SILU;
      initConv(nb->postConv, 1, 1, kCIn, kCOut);
      for(int ii = 0; ii < kNumInnerPer; ++ii) {
        auto* ab = new TransformerAttentionDesc();
        ab->numHeads = kHeads; ab->numKVHeads = kHeads;
        ab->qHeadDim = kHeadDim; ab->vHeadDim = kHeadDim;
        ab->useRope = true; ab->learnableRope = true;
        ab->ropeNumKVHeads = kHeads; ab->ropeNumPairs = kHalfDim;
        ab->ropeFreqs.assign(static_cast<size_t>(kHeads) * kHalfDim * 2ULL, 0.1f);
        initRms(ab->preLN, kCIn, kRmsEps);
        initMM(ab->qProj, kCIn, kCIn); initMM(ab->kProj, kCIn, kCIn);
        initMM(ab->vProj, kCIn, kCIn); initMM(ab->outProj, kCIn, kCIn);
        if(firstAttnPtr == nullptr) firstAttnPtr = ab;

        auto* fb = new TransformerFFNDesc();
        fb->numChannels = kCIn; fb->ffnChannels = kCFfn; fb->useSwiGLU = true;
        initRms(fb->preLN, kCIn, kRmsEps);
        initMM(fb->linear1, kCIn, kCFfn);
        initMM(fb->linearGate, kCIn, kCFfn);
        initMM(fb->linear2, kCFfn, kCIn);

        nb->blocks.emplace_back(TRANSFORMER_ATTENTION_BLOCK_KIND, make_unique_void(ab));
        nb->blocks.emplace_back(TRANSFORMER_FFN_BLOCK_KIND, make_unique_void(fb));
      }
      tr.blocks.emplace_back(NESTED_BOTTLENECK_BLOCK_KIND, make_unique_void(nb));
    }

    PolicyHeadDesc& ph = md.policyHead;
    ph.policyOutChannels = 4;
    initConv(ph.p1Conv, 1, 1, kCOut, 96);
    initConv(ph.g1Conv, 1, 1, kCOut, 96);
    initBN(ph.g1BN, 96); ph.g1Activation.activation = ACTIVATION_SILU;
    initMM(ph.gpoolToBiasMul, 288, 96);
    initBN(ph.p1BN, 96); ph.p1Activation.activation = ACTIVATION_SILU;
    initConv(ph.p2Conv, 1, 1, 96, 4);
    initMM(ph.gpoolToPassMul, 288, 96);
    initBias(ph.gpoolToPassBias, 96); ph.passActivation.activation = ACTIVATION_SILU;
    initMM(ph.gpoolToPassMul2, 96, 4);

    ValueHeadDesc& vh = md.valueHead;
    initConv(vh.v1Conv, 1, 1, kCOut, 192);
    initBN(vh.v1BN, 192); vh.v1Activation.activation = ACTIVATION_SILU;
    initMM(vh.v2Mul, 576, 128); initBias(vh.v2Bias, 128); vh.v2Activation.activation = ACTIVATION_SILU;
    initMM(vh.v3Mul, 128, 3); initBias(vh.v3Bias, 3);
    initMM(vh.sv3Mul, 128, 6); initBias(vh.sv3Bias, 6);
    initConv(vh.vOwnershipConv, 1, 1, 192, 1);

    if(Board::MAX_LEN < 19) {
      std::string smallWhy;
      testAssert(!matchesMosaicTf3B11C768(md, &smallWhy));
      return;
    }
    // Positive whitelist match
    std::string why;
    testAssert(matchesMosaicTf3B11C768(md, &why));

    // Negative whitelist checks: wrong RMSNorm epsilon (1e-5 vs 1e-6) must fail with diagnostic reason
    firstAttnPtr->preLN.epsilon = 1.0e-5f;
    why.clear();
    testAssert(!matchesMosaicTf3B11C768(md, &why));
    testAssert(why.find("preLN") != std::string::npos);
    firstAttnPtr->preLN.epsilon = kRmsEps;

    // Negative whitelist check: external ONNX archSummary
    md.archSummary.present = true;
    why.clear();
    testAssert(!matchesMosaicTf3B11C768(md, &why));
    testAssert(!why.empty());
    md.archSummary.present = false;

    // Non-finite F32 head weight must be rejected at build time (triggers Mosaic fallback cleanly)
    ph.p1BN.mergedBias[0] = std::numeric_limits<float>::quiet_NaN();
    bool caughtNanF32 = false;
    try {
      (void)buildMosaicTf3Program(md, nullptr, PjrtMosaicMode::Bf16, 8, 19, 19);
    } catch(const StringError&) {
      caughtNanF32 = true;
    }
    testAssert(caughtNanF32);
    ph.p1BN.mergedBias[0] = 0.0f;

    // Collector emission
    StableHloConvertResult colRes = buildMosaicCalibCollector(md, 16);
    testAssert(colRes.graphInputs.size() == 2 && colRes.graphOutputs.size() == 2);
    testAssert(colRes.mlirText.find("1.000000e-06") != std::string::npos);

    // Orthogonal 4-tier x 3-geometry MLIR emission (verifies exact per-tier BF16/INT8/Qun counts + pad/slice)
    struct EmitCase { PjrtMosaicMode tier; int gx; int gy; int expBf; int expI8; int expQun; };
    const EmitCase cases[6] = {
      {PjrtMosaicMode::Bf16,    19, 19, 33,  0,  0},
      {PjrtMosaicMode::Bf16,    13, 13, 33,  0,  0},
      {PjrtMosaicMode::Bf16,    19, 13, 33,  0,  0},
      {PjrtMosaicMode::Mixed16, 19, 19, 16, 17,  7},
      {PjrtMosaicMode::Mixed6,  13, 13,  6, 27, 11},
      {PjrtMosaicMode::Int8,    19, 13,  0, 33, 11},
    };
    for(const EmitCase& ec : cases) {
      const MosaicQuantCache* qptr = (ec.tier == PjrtMosaicMode::Bf16) ? nullptr : &synthQc;
      StableHloConvertResult r = buildMosaicTf3Program(md, qptr, ec.tier, 8, ec.gx, ec.gy);
      testAssert(r.graphInputs.size() == 2 && r.graphOutputs.size() == 5);
      testAssert(r.graphOutputs[0].name == "OutputPolicy");
      testAssert(r.graphOutputs[0].numElements() == static_cast<size_t>(8 * 4 * ec.gx * ec.gy));
      testAssert(r.graphOutputs[4].name == "OutputOwnership");
      testAssert(r.graphOutputs[4].numElements() == static_cast<size_t>(8 * ec.gx * ec.gy));
      int nBf = 0, nI8 = 0, nQun = 0;
      for(const auto& wp : r.weightParams) {
        if(wp.name.rfind("bf_wqkv_", 0) == 0) ++nBf;
        else if(wp.name.rfind("i8_wqkv_", 0) == 0) ++nI8;
        else if(wp.name.rfind("qun_", 0) == 0) ++nQun;
      }
      testAssert(nBf == ec.expBf && nI8 == ec.expI8 && nQun == ec.expQun);
      bool hasPad = (r.mlirText.find("stablehlo.pad") != std::string::npos);
      testAssert(hasPad == (ec.gx < 19 || ec.gy < 19));
    }
  }
}

}  // namespace NeuralNet

#endif  // USE_PJRT_BACKEND
