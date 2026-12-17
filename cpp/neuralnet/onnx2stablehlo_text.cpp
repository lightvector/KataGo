// Direct ONNX ModelProto -> StableHLO MLIR text converter for KataGo's PJRT backend.
//
// Pipeline (runs once per unique model/shape/batch during compilation):
//   - Pass 0   : Offline Half-Swap RoPE weight/table permutation (useFP16 only).
//   - Pass 1   : Semantic FP32/BF16 dtype partitioning (masks, reductions, softmax, RMSNorm
//                normalization, whitelisted nodes, and transformer residual spine in FP32).
//   - Pass 1.5 : Static shape inference for attention & projection guards.
//   - Pass 2   : Guarded VMEM-chunked Sink-BSHD attention detection, post-max key-padding
//                mask eligibility, TPU v6 Q-scale folding into Q RoPE tables, offline
//                RMSNorm gamma folding, reverse-topological redundant interior NHWC mask
//                removal, and offline BF16 2D MatMul weight transposition.
//   - Pass 3   : StableHLO MLIR emission with externalized >1-element float weight buffers.
// When opts.useFP16 == false, all BF16-only IR rewrites are bypassed and every dot/conv uses
// FP32 HIGHEST precision for exact reference alignment against Eigen.

#include "onnx2stablehlo_text.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iomanip>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "onnx.pb.h"

namespace NeuralNet {

uint16_t float32ToBf16RNE(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(uint32_t));
  const bool isNan = ((u & 0x7F800000u) == 0x7F800000u) && ((u & 0x007FFFFFu) != 0u);
  if(isNan) {
    return static_cast<uint16_t>((u >> 16) | 0x0040u);
  }
  const uint32_t lsb = (u >> 16) & 1u;
  const uint64_t rounded = (static_cast<uint64_t>(u) + 0x7FFFu + lsb) >> 16;
  return static_cast<uint16_t>(rounded);
}

namespace {

using Shape = std::vector<int64_t>;

static bool isFiniteF32Bits(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(uint32_t));
  return (u & 0x7F800000u) != 0x7F800000u;
}

static float float16ToFloat32(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t frac = h & 0x03FFu;
  uint32_t out = 0;
  if(exp == 0) {
    if(frac == 0) {
      out = sign;
    } else {
      uint32_t f = frac;
      int32_t e = -14;
      while((f & 0x0400u) == 0) {
        f <<= 1;
        --e;
      }
      f &= 0x03FFu;
      out = sign | (static_cast<uint32_t>(e + 127) << 23) | (f << 13);
    }
  } else if(exp == 31) {
    out = sign | 0x7F800000u | (frac << 13);
    if(frac != 0) out |= 0x00400000u;
  } else {
    out = sign | ((exp + 112u) << 23) | (frac << 13);
  }
  float res = 0.0f;
  std::memcpy(&res, &out, sizeof(float));
  return res;
}

static const char* dtypeStr(PjrtDType dt) {
  return dt == PjrtDType::BF16 ? "bf16" : "f32";
}

static std::string tensorType(const Shape& sh, PjrtDType dt) {
  if(sh.empty()) {
    return std::string("tensor<") + dtypeStr(dt) + ">";
  }
  std::string s = "tensor<";
  for(int64_t d : sh) {
    s += std::to_string(d);
    s += 'x';
  }
  s += dtypeStr(dt);
  s += '>';
  return s;
}

static std::string fmtF32Scalar(float val) {
  if(std::isnan(val)) return "0x7FC00000";
  if(std::isinf(val)) return (val < 0.0f) ? "0xFF800000" : "0x7F800000";
  std::ostringstream oss;
  oss.imbue(std::locale::classic());
  oss << std::scientific << std::setprecision(9) << val;
  return oss.str();
}

static std::string joinInts(const std::vector<int64_t>& vals) {
  std::string s;
  for(size_t i = 0; i < vals.size(); ++i) {
    if(i > 0) s += ", ";
    s += std::to_string(vals[i]);
  }
  return s;
}

static Shape broadcastShape(const Shape& sa, const Shape& sb) {
  const size_t ra = sa.size();
  const size_t rb = sb.size();
  const size_t r = std::max(ra, rb);
  Shape out(r, 1);
  for(size_t i = 0; i < r; ++i) {
    const int64_t da = (i + ra >= r) ? sa[i + ra - r] : 1;
    const int64_t db = (i + rb >= r) ? sb[i + rb - r] : 1;
    if(da == db) out[i] = da;
    else if(da == 1) out[i] = db;
    else if(db == 1) out[i] = da;
    else {
      throw std::runtime_error(
        "onnx2stablehlo: incompatible broadcast shapes [" + joinInts(sa) + "] vs [" + joinInts(sb) + "]"
      );
    }
  }
  return out;
}

struct ParsedInit {
  Shape dims;
  bool isFloat = false;
  std::vector<float> f32;
  std::vector<int64_t> i64;

  size_t numElements() const {
    size_t n = 1;
    for(int64_t d : dims) n *= static_cast<size_t>(d);
    return n;
  }
};

static ParsedInit parseInitializer(const onnx::TensorProto& tp) {
  ParsedInit out;
  out.dims.reserve(static_cast<size_t>(tp.dims_size()));
  for(int i = 0; i < tp.dims_size(); ++i) {
    if(tp.dims(i) < 0) throw std::runtime_error("onnx2stablehlo: negative dim in initializer " + tp.name());
    out.dims.push_back(tp.dims(i));
  }
  const size_t n = out.numElements();
  const int dt = tp.data_type();
  const std::string& raw = tp.raw_data();

  if(dt == onnx::TensorProto::FLOAT) {
    out.isFloat = true;
    out.f32.resize(n);
    if(!raw.empty()) {
      if(raw.size() != n * sizeof(float))
        throw std::runtime_error("onnx2stablehlo: FLOAT raw_data size mismatch for " + tp.name());
      if(n > 0) std::memcpy(out.f32.data(), raw.data(), raw.size());
    } else {
      if(static_cast<size_t>(tp.float_data_size()) != n)
        throw std::runtime_error("onnx2stablehlo: FLOAT float_data size mismatch for " + tp.name());
      for(size_t i = 0; i < n; ++i) out.f32[i] = tp.float_data(static_cast<int>(i));
    }
  } else if(dt == onnx::TensorProto::DOUBLE) {
    out.isFloat = true;
    out.f32.resize(n);
    if(!raw.empty()) {
      if(raw.size() != n * sizeof(double))
        throw std::runtime_error("onnx2stablehlo: DOUBLE raw_data size mismatch for " + tp.name());
      for(size_t i = 0; i < n; ++i) {
        double v = 0.0;
        std::memcpy(&v, raw.data() + i * sizeof(double), sizeof(double));
        out.f32[i] = static_cast<float>(v);
      }
    } else {
      if(static_cast<size_t>(tp.double_data_size()) != n)
        throw std::runtime_error("onnx2stablehlo: DOUBLE double_data size mismatch for " + tp.name());
      for(size_t i = 0; i < n; ++i) out.f32[i] = static_cast<float>(tp.double_data(static_cast<int>(i)));
    }
  } else if(dt == onnx::TensorProto::FLOAT16) {
    out.isFloat = true;
    out.f32.resize(n);
    if(!raw.empty()) {
      if(raw.size() != n * sizeof(uint16_t))
        throw std::runtime_error("onnx2stablehlo: FLOAT16 raw_data size mismatch for " + tp.name());
      for(size_t i = 0; i < n; ++i) {
        uint16_t h = 0;
        std::memcpy(&h, raw.data() + i * sizeof(uint16_t), sizeof(uint16_t));
        out.f32[i] = float16ToFloat32(h);
      }
    } else {
      if(static_cast<size_t>(tp.int32_data_size()) != n)
        throw std::runtime_error("onnx2stablehlo: FLOAT16 int32_data size mismatch for " + tp.name());
      for(size_t i = 0; i < n; ++i)
        out.f32[i] = float16ToFloat32(static_cast<uint16_t>(tp.int32_data(static_cast<int>(i))));
    }
  } else if(dt == onnx::TensorProto::BFLOAT16) {
    out.isFloat = true;
    out.f32.resize(n);
    if(!raw.empty()) {
      if(raw.size() != n * sizeof(uint16_t))
        throw std::runtime_error("onnx2stablehlo: BFLOAT16 raw_data size mismatch for " + tp.name());
      for(size_t i = 0; i < n; ++i) {
        uint16_t h = 0;
        std::memcpy(&h, raw.data() + i * sizeof(uint16_t), sizeof(uint16_t));
        uint32_t u = static_cast<uint32_t>(h) << 16;
        std::memcpy(&out.f32[i], &u, sizeof(float));
      }
    } else {
      if(static_cast<size_t>(tp.int32_data_size()) != n)
        throw std::runtime_error("onnx2stablehlo: BFLOAT16 int32_data size mismatch for " + tp.name());
      for(size_t i = 0; i < n; ++i) {
        uint32_t u = static_cast<uint32_t>(tp.int32_data(static_cast<int>(i)) & 0xFFFF) << 16;
        std::memcpy(&out.f32[i], &u, sizeof(float));
      }
    }
  } else if(dt == onnx::TensorProto::INT64) {
    out.isFloat = false;
    out.i64.resize(n);
    if(!raw.empty()) {
      if(raw.size() != n * sizeof(int64_t))
        throw std::runtime_error("onnx2stablehlo: INT64 raw_data size mismatch for " + tp.name());
      if(n > 0) std::memcpy(out.i64.data(), raw.data(), raw.size());
    } else {
      if(static_cast<size_t>(tp.int64_data_size()) != n)
        throw std::runtime_error("onnx2stablehlo: INT64 int64_data size mismatch for " + tp.name());
      for(size_t i = 0; i < n; ++i) out.i64[i] = tp.int64_data(static_cast<int>(i));
    }
  } else if(dt == onnx::TensorProto::INT32) {
    out.isFloat = false;
    out.i64.resize(n);
    if(!raw.empty()) {
      if(raw.size() != n * sizeof(int32_t))
        throw std::runtime_error("onnx2stablehlo: INT32 raw_data size mismatch for " + tp.name());
      for(size_t i = 0; i < n; ++i) {
        int32_t v = 0;
        std::memcpy(&v, raw.data() + i * sizeof(int32_t), sizeof(int32_t));
        out.i64[i] = static_cast<int64_t>(v);
      }
    } else {
      if(static_cast<size_t>(tp.int32_data_size()) != n)
        throw std::runtime_error("onnx2stablehlo: INT32 int32_data size mismatch for " + tp.name());
      for(size_t i = 0; i < n; ++i) out.i64[i] = static_cast<int64_t>(tp.int32_data(static_cast<int>(i)));
    }
  } else {
    throw std::runtime_error("onnx2stablehlo: unsupported initializer data_type=" + std::to_string(dt) + " for " + tp.name());
  }
  return out;
}

static int64_t getAttrInt(const onnx::NodeProto& node, const char* name, int64_t defVal) {
  for(int i = 0; i < node.attribute_size(); ++i) {
    const auto& a = node.attribute(i);
    if(a.name() == name && a.type() == onnx::AttributeProto::INT) return a.i();
  }
  return defVal;
}

static std::vector<int64_t> getAttrInts(const onnx::NodeProto& node, const char* name, const std::vector<int64_t>& defVal) {
  for(int i = 0; i < node.attribute_size(); ++i) {
    const auto& a = node.attribute(i);
    if(a.name() == name && a.type() == onnx::AttributeProto::INTS) {
      std::vector<int64_t> v;
      v.reserve(static_cast<size_t>(a.ints_size()));
      for(int j = 0; j < a.ints_size(); ++j) v.push_back(a.ints(j));
      return v;
    }
  }
  return defVal;
}

static std::string getAttrString(const onnx::NodeProto& node, const char* name, const std::string& defVal = "") {
  for(int i = 0; i < node.attribute_size(); ++i) {
    const auto& a = node.attribute(i);
    if(a.name() == name && a.type() == onnx::AttributeProto::STRING) return a.s();
  }
  return defVal;
}

static void parseLineSet(const std::string& text, std::unordered_set<std::string>& out) {
  size_t start = 0;
  while(start < text.size()) {
    size_t end = text.find_first_of("\r\n,; \t", start);
    if(end == std::string::npos) end = text.size();
    if(end > start) out.insert(text.substr(start, end - start));
    start = end + 1;
  }
}

static bool isElementwiseInheritOp(const std::string& op) {
  return op == "Add" || op == "Mul" || op == "Div" || op == "Sqrt" || op == "Pow" || op == "Concat";
}
static bool isDataMoveOp(const std::string& op) {
  return op == "Identity" || op == "Reshape" || op == "Transpose" || op == "Gather";
}
static bool isReduceOp(const std::string& op) {
  return op == "ReduceSum" || op == "ReduceMean" || op == "ReduceMax";
}
static bool isActivationOp(const std::string& op) {
  return op == "Relu" || op == "Sigmoid" || op == "Softplus" || op == "Tanh";
}

struct AttnSubgraph {
  std::string qName;
  std::string kName;
  std::string vName;
  std::string maskName;
  std::string outName;
  bool kIsTransposed = true;
  bool hasScale = false;
  float scaleVal = 1.0f;
  // Native Sink-BSHD: when sinkBshd == true, qName/kName/vName are pre-reshape channel-last
  // tensors and outName is post-Transpose[0,2,1,3] [B, S, H, Dv], eliminating outer 4D transposes.
  bool sinkBshd = false;
  int64_t sinkB = 0;
  int64_t sinkH = 0;
  int64_t sinkS = 0;
  int64_t sinkDqk = 0;
  int64_t sinkDv = 0;
  bool qHasRope = false;
  std::string qCosName;
  std::string qSinName;
  bool kHasRope = false;
  std::string kCosName;
  std::string kSinName;
};

static bool isPairSwapIndices(const std::vector<int64_t>& arr) {
  const int64_t n = static_cast<int64_t>(arr.size());
  if(n < 4 || (n % 2) != 0) return false;
  for(int64_t k = 0; k < n; ++k) {
    if(arr[static_cast<size_t>(k)] != (k ^ 1)) return false;
  }
  return true;
}

static bool isHalfSwapIndices(const std::vector<int64_t>& arr, int64_t D) {
  if(D < 2 || (D % 2) != 0 || static_cast<int64_t>(arr.size()) != D) return false;
  const int64_t half = D / 2;
  for(int64_t k = 0; k < D; ++k) {
    if(arr[static_cast<size_t>(k)] != ((k + half) % D)) return false;
  }
  return true;
}

// Shared matcher for RoPE Add(Mul(x, cos), Mul(Gather(x, idx, axis=3|-1), sin)).
struct MatchedRopeAdd {
  int addIdx = -1;
  int mulCosIdx = -1;
  int mulCosInitSlot = -1;
  int mulSinIdx = -1;
  int mulSinInitSlot = -1;
  int gatherIdx = -1;
  int64_t D = 0;
  std::string xName;
  std::string cosInitName;
  std::string sinInitName;
};

static bool matchRopeAddPattern(
  const std::string& outTensor,
  bool wantHalfSwap,
  int64_t expectedD,
  const std::vector<onnx::NodeProto>& nodes,
  const std::unordered_map<std::string, ParsedInit>& inits,
  const std::unordered_map<std::string, int>& prodOf,
  const std::unordered_map<std::string, std::vector<int>>& consOf,
  const std::unordered_set<std::string>& graphOutputSet,
  MatchedRopeAdd& out
) {
  auto singleConsumer = [&](const std::string& nm) -> bool {
    if(graphOutputSet.count(nm)) return false;
    auto it = consOf.find(nm);
    return it != consOf.end() && it->second.size() == 1;
  };
  auto addIt = prodOf.find(outTensor);
  if(addIt == prodOf.end() || !singleConsumer(outTensor)) return false;
  const auto& addN = nodes[static_cast<size_t>(addIt->second)];
  if(addN.op_type() != "Add" || addN.input_size() < 2) return false;

  int mIdx[2] = {-1, -1};
  int initSlot[2] = {-1, -1};
  std::string nonInit[2];
  std::string initNm[2];
  for(int s = 0; s < 2; ++s) {
    const std::string& inp = addN.input(s);
    auto it = prodOf.find(inp);
    if(it == prodOf.end() || !singleConsumer(inp)) return false;
    const auto& mn = nodes[static_cast<size_t>(it->second)];
    if(mn.op_type() != "Mul" || mn.input_size() < 2) return false;
    const bool i0 = inits.count(mn.input(0)) > 0;
    const bool i1 = inits.count(mn.input(1)) > 0;
    if(i0 == i1) return false;
    mIdx[s] = it->second;
    initSlot[s] = i0 ? 0 : 1;
    initNm[s] = i0 ? mn.input(0) : mn.input(1);
    nonInit[s] = i0 ? mn.input(1) : mn.input(0);
  }

  auto isSwapGather = [&](const std::string& tname, std::string& xIn, int& gIdx, int64_t& D) -> bool {
    auto it = prodOf.find(tname);
    if(it == prodOf.end() || !singleConsumer(tname)) return false;
    const auto& gn = nodes[static_cast<size_t>(it->second)];
    if(gn.op_type() != "Gather" || gn.input_size() < 2) return false;
    const int64_t ax = getAttrInt(gn, "axis", 0);
    if(ax != 3 && ax != -1) return false;
    auto ii = inits.find(gn.input(1));
    if(ii == inits.end() || ii->second.isFloat || ii->second.dims.size() != 1) return false;
    const int64_t candD = static_cast<int64_t>(ii->second.i64.size());
    if(expectedD > 0 && candD != expectedD) return false;
    if(wantHalfSwap ? !isHalfSwapIndices(ii->second.i64, candD) : !isPairSwapIndices(ii->second.i64))
      return false;
    xIn = gn.input(0);
    gIdx = it->second;
    D = candD;
    return true;
  };

  std::string xIn;
  int gIdx = -1;
  int cosSide = -1;
  int64_t D = 0;
  if(isSwapGather(nonInit[1], xIn, gIdx, D) && xIn == nonInit[0]) cosSide = 0;
  else if(isSwapGather(nonInit[0], xIn, gIdx, D) && xIn == nonInit[1]) cosSide = 1;
  else return false;
  const int sinSide = 1 - cosSide;

  if(graphOutputSet.count(xIn)) return false;
  auto xConsIt = consOf.find(xIn);
  if(xConsIt == consOf.end() || xConsIt->second.size() != 2) return false;
  const ParsedInit& cosPi = inits.at(initNm[cosSide]);
  const ParsedInit& sinPi = inits.at(initNm[sinSide]);
  if(!cosPi.isFloat || cosPi.dims.empty() || cosPi.dims.back() != D) return false;
  if(!sinPi.isFloat || sinPi.dims.empty() || sinPi.dims.back() != D) return false;

  out.addIdx = addIt->second;
  out.mulCosIdx = mIdx[cosSide];
  out.mulCosInitSlot = initSlot[cosSide];
  out.mulSinIdx = mIdx[sinSide];
  out.mulSinInitSlot = initSlot[sinSide];
  out.gatherIdx = gIdx;
  out.D = D;
  out.xName = xIn;
  out.cosInitName = initNm[cosSide];
  out.sinInitName = initNm[sinSide];
  return true;
}

// Offline even-odd permutation along the last D elements: [x0,x1,x2,x3,...] -> [x0,x2,...,x1,x3,...].
static bool permuteInitEvenOddLastBlocks(const ParsedInit& src, int64_t D, ParsedInit& dst) {
  if(!src.isFloat || D < 2 || (D % 2) != 0) return false;
  const int64_t total = static_cast<int64_t>(src.f32.size());
  if(total <= 0 || (total % D) != 0) return false;
  const int64_t outer = total / D;
  const int64_t half = D / 2;
  dst.dims = src.dims;
  dst.isFloat = true;
  dst.i64.clear();
  dst.f32.resize(src.f32.size());
  for(int64_t o = 0; o < outer; ++o) {
    const int64_t base = o * D;
    for(int64_t i = 0; i < half; ++i) {
      dst.f32[static_cast<size_t>(base + i)] = src.f32[static_cast<size_t>(base + 2 * i)];
      dst.f32[static_cast<size_t>(base + half + i)] = src.f32[static_cast<size_t>(base + 2 * i + 1)];
    }
  }
  return true;
}

// Rewrite NHWC interleaved pair-swap RoPE into mathematically equivalent half-swap RoPE
// by permuting W_Q, W_K, optional per-channel Q/K bias, and cos/sin tables in-memory.
static void rewriteInterleavedRopeToHalfSwap(
  std::vector<onnx::NodeProto>& nodes,
  std::unordered_map<std::string, ParsedInit>& inits,
  std::vector<std::string>& initOrder,
  const std::unordered_set<std::string>& graphOutputSet,
  const std::unordered_set<std::string>& fp32Whitelist
) {
  const int nNodes = static_cast<int>(nodes.size());
  std::unordered_map<std::string, int> prodOf;
  std::unordered_map<std::string, std::vector<int>> consOf;
  for(int i = 0; i < nNodes; ++i) {
    const auto& n = nodes[static_cast<size_t>(i)];
    for(int j = 0; j < n.output_size(); ++j) {
      if(!n.output(j).empty()) prodOf[n.output(j)] = i;
    }
    for(int j = 0; j < n.input_size(); ++j) {
      if(!n.input(j).empty()) consOf[n.input(j)].push_back(i);
    }
  }
  auto isPinnedF32 = [&](const onnx::NodeProto& n) -> bool {
    return fp32Whitelist.count(n.name()) > 0 || (n.output_size() > 0 && fp32Whitelist.count(n.output(0)) > 0);
  };
  auto isStrictScalar = [&](const std::string& nm) -> bool {
    auto it = inits.find(nm);
    return it != inits.end() && it->second.isFloat && it->second.f32.size() == 1;
  };

  struct RopeBranch {
    MatchedRopeAdd rope;
    int mmIdx = -1;
    int biasIdx = -1;
    int biasInitSlot = -1;
    std::string wInitName;
    std::string biasInitName;
  };

  // For K (requireTransposeK == true), exactly one Transpose(0,1,3,2) is required so D moves
  // from axis 3 to axis 2 (MatMul rhs contracting axis), preventing mismatch when S == D.
  auto matchRopeBranch = [&](std::string curName, bool requireTransposeK, RopeBranch& br) -> bool {
    bool sawTransposeK = false;
    for(int step = 0; step < 4; ++step) {
      auto pIt = prodOf.find(curName);
      if(pIt == prodOf.end()) return false;
      const auto& nd = nodes[static_cast<size_t>(pIt->second)];
      if(nd.op_type() == "Add") break;
      if(consOf[curName].size() != 1 || graphOutputSet.count(curName)) return false;
      if(requireTransposeK && !sawTransposeK && nd.op_type() == "Transpose") {
        if(getAttrInts(nd, "perm", {}) == std::vector<int64_t>({0, 1, 3, 2})) {
          sawTransposeK = true;
          curName = nd.input(0);
          continue;
        }
        return false;
      }
      if(nd.op_type() == "Gather" && getAttrInt(nd, "axis", 0) == 1 && nd.input_size() >= 2) {
        auto gIdxIt = inits.find(nd.input(1));
        if(gIdxIt != inits.end() && !gIdxIt->second.isFloat && gIdxIt->second.dims.size() == 1) {
          curName = nd.input(0);
          continue;
        }
        return false;
      }
      if((nd.op_type() == "Mul" || nd.op_type() == "Div") && nd.input_size() >= 2) {
        if(isStrictScalar(nd.input(1))) { curName = nd.input(0); continue; }
        if(nd.op_type() == "Mul" && isStrictScalar(nd.input(0))) { curName = nd.input(1); continue; }
      }
      return false;
    }
    if(requireTransposeK && !sawTransposeK) return false;

    if(!matchRopeAddPattern(curName, false, 0, nodes, inits, prodOf, consOf, graphOutputSet, br.rope))
      return false;

    auto trIt = prodOf.find(br.rope.xName);
    if(trIt == prodOf.end()) return false;
    const auto& trN = nodes[static_cast<size_t>(trIt->second)];
    if(trN.op_type() != "Transpose" || getAttrInts(trN, "perm", {}) != std::vector<int64_t>({0, 2, 1, 3}))
      return false;

    const std::string& rsOut = trN.input(0);
    if(consOf[rsOut].size() != 1 || graphOutputSet.count(rsOut)) return false;
    auto rsIt = prodOf.find(rsOut);
    if(rsIt == prodOf.end()) return false;
    const auto& rsN = nodes[static_cast<size_t>(rsIt->second)];
    if(rsN.op_type() != "Reshape" || rsN.input_size() < 2) return false;
    auto shIt = inits.find(rsN.input(1));
    if(shIt == inits.end() || shIt->second.isFloat || shIt->second.i64.size() != 4) return false;
    const auto& rsh = shIt->second.i64;
    if(rsh[2] <= 0 || rsh[3] != br.rope.D) return false;

    std::string projOut = rsN.input(0);
    if(consOf[projOut].size() != 1 || graphOutputSet.count(projOut)) return false;
    auto pIt = prodOf.find(projOut);
    if(pIt == prodOf.end()) return false;
    if(nodes[static_cast<size_t>(pIt->second)].op_type() == "Add") {
      const auto& bn = nodes[static_cast<size_t>(pIt->second)];
      if(bn.input_size() < 2) return false;
      const bool b0 = inits.count(bn.input(0)) > 0;
      const bool b1 = inits.count(bn.input(1)) > 0;
      if(b0 == b1) return false;
      br.biasIdx = pIt->second;
      br.biasInitSlot = b0 ? 0 : 1;
      br.biasInitName = b0 ? bn.input(0) : bn.input(1);
      projOut = b0 ? bn.input(1) : bn.input(0);
      if(consOf[projOut].size() != 1 || graphOutputSet.count(projOut)) return false;
      pIt = prodOf.find(projOut);
      if(pIt == prodOf.end()) return false;
    }

    const auto& mmN = nodes[static_cast<size_t>(pIt->second)];
    if(mmN.op_type() != "MatMul" || mmN.input_size() < 2 || isPinnedF32(mmN)) return false;
    auto wIt = inits.find(mmN.input(1));
    if(wIt == inits.end() || !wIt->second.isFloat || wIt->second.dims.size() != 2) return false;
    if(wIt->second.dims[1] != rsh[2] * br.rope.D) return false;
    if(br.biasIdx >= 0) {
      const ParsedInit& bPi = inits.at(br.biasInitName);
      if(!bPi.isFloat || bPi.dims.empty() || bPi.dims.back() != wIt->second.dims[1]) return false;
    }
    br.mmIdx = pIt->second;
    br.wInitName = mmN.input(1);
    return true;
  };

  std::unordered_map<int64_t, std::string> halfIdxCache;
  auto getHalfSwapIdxName = [&](int64_t D) -> std::string {
    auto it = halfIdxCache.find(D);
    if(it != halfIdxCache.end()) return it->second;
    std::string nm = "__pjrt_halfswap_idx_" + std::to_string(D);
    ParsedInit pi;
    pi.dims = {D};
    pi.isFloat = false;
    pi.i64.resize(static_cast<size_t>(D));
    for(int64_t i = 0; i < D; ++i) pi.i64[static_cast<size_t>(i)] = (i + D / 2) % D;
    inits.emplace(nm, std::move(pi));
    initOrder.push_back(nm);
    halfIdxCache[D] = nm;
    return nm;
  };

  int seq = 0;
  std::unordered_map<std::string, std::string> permCache;
  auto getPermutedInitName = [&](const std::string& origName, int64_t D) -> std::string {
    const std::string key = origName + "#" + std::to_string(D);
    auto it = permCache.find(key);
    if(it != permCache.end()) return it->second;
    ParsedInit permPi;
    if(!permuteInitEvenOddLastBlocks(inits.at(origName), D, permPi)) return std::string();
    std::string newName = origName + "__pjrt_eo" + std::to_string(D) + "_" + std::to_string(seq++);
    inits.emplace(newName, std::move(permPi));
    initOrder.push_back(newName);
    permCache[key] = newName;
    return newName;
  };

  std::unordered_set<int> rewrittenGathers;
  for(int smIdx = 0; smIdx < nNodes; ++smIdx) {
    const auto& smN = nodes[static_cast<size_t>(smIdx)];
    if(smN.op_type() != "Softmax" || isPinnedF32(smN)) continue;
    const int64_t smAx = getAttrInt(smN, "axis", -1);
    if(smAx != 3 && smAx != -1) continue;

    std::string cur = smN.input(0);
    for(int step = 0; step < 3; ++step) {
      auto pIt = prodOf.find(cur);
      if(pIt == prodOf.end()) { cur.clear(); break; }
      const auto& pn = nodes[static_cast<size_t>(pIt->second)];
      if(pn.op_type() == "MatMul") break;
      if(consOf[cur].size() != 1) { cur.clear(); break; }
      if(pn.op_type() == "Add" && pn.input_size() >= 2) {
        auto p0 = prodOf.find(pn.input(0));
        auto p1 = prodOf.find(pn.input(1));
        auto isScoreOp = [&](int idx) {
          const std::string& o = nodes[static_cast<size_t>(idx)].op_type();
          return o == "MatMul" || o == "Mul" || o == "Div";
        };
        if(p0 != prodOf.end() && isScoreOp(p0->second)) { cur = pn.input(0); continue; }
        if(p1 != prodOf.end() && isScoreOp(p1->second)) { cur = pn.input(1); continue; }
        cur.clear();
        break;
      }
      if((pn.op_type() == "Mul" || pn.op_type() == "Div") && pn.input_size() >= 2) {
        if(inits.count(pn.input(1))) { cur = pn.input(0); continue; }
        if(pn.op_type() == "Mul" && inits.count(pn.input(0))) { cur = pn.input(1); continue; }
      }
      cur.clear();
      break;
    }
    if(cur.empty()) continue;

    auto qkIt = prodOf.find(cur);
    if(qkIt == prodOf.end()) continue;
    const auto& qkN = nodes[static_cast<size_t>(qkIt->second)];
    if(qkN.op_type() != "MatMul" || qkN.input_size() < 2 || isPinnedF32(qkN)) continue;

    RopeBranch qBr, kBr;
    if(!matchRopeBranch(qkN.input(0), false, qBr) ||
       !matchRopeBranch(qkN.input(1), true, kBr) ||
       qBr.rope.D != kBr.rope.D)
      continue;
    if(qBr.rope.gatherIdx == kBr.rope.gatherIdx ||
       rewrittenGathers.count(qBr.rope.gatherIdx) || rewrittenGathers.count(kBr.rope.gatherIdx))
      continue;

    const int64_t D = qBr.rope.D;
    std::string qwN = getPermutedInitName(qBr.wInitName, D);
    std::string qcN = getPermutedInitName(qBr.rope.cosInitName, D);
    std::string qsN = getPermutedInitName(qBr.rope.sinInitName, D);
    std::string qbN = (qBr.biasIdx >= 0) ? getPermutedInitName(qBr.biasInitName, D) : "ok";
    std::string kwN = getPermutedInitName(kBr.wInitName, D);
    std::string kcN = getPermutedInitName(kBr.rope.cosInitName, D);
    std::string ksN = getPermutedInitName(kBr.rope.sinInitName, D);
    std::string kbN = (kBr.biasIdx >= 0) ? getPermutedInitName(kBr.biasInitName, D) : "ok";
    if(qwN.empty() || qcN.empty() || qsN.empty() || qbN.empty() ||
       kwN.empty() || kcN.empty() || ksN.empty() || kbN.empty())
      continue;

    const std::string hsIdx = getHalfSwapIdxName(D);
    auto applyBranch = [&](const RopeBranch& b, const std::string& wN, const std::string& bN,
                           const std::string& cN, const std::string& sN) {
      nodes[static_cast<size_t>(b.mmIdx)].set_input(1, wN);
      if(b.biasIdx >= 0) nodes[static_cast<size_t>(b.biasIdx)].set_input(b.biasInitSlot, bN);
      nodes[static_cast<size_t>(b.rope.mulCosIdx)].set_input(b.rope.mulCosInitSlot, cN);
      nodes[static_cast<size_t>(b.rope.mulSinIdx)].set_input(b.rope.mulSinInitSlot, sN);
      nodes[static_cast<size_t>(b.rope.gatherIdx)].set_input(1, hsIdx);
    };
    applyBranch(qBr, qwN, qbN, qcN, qsN);
    applyBranch(kBr, kwN, kbN, kcN, ksN);

    rewrittenGathers.insert(qBr.rope.gatherIdx);
    rewrittenGathers.insert(kBr.rope.gatherIdx);
  }
}

static Shape computeReshapeShape(const Shape& xsh, const std::vector<int64_t>& raw) {
  int64_t total = 1;
  for(int64_t d : xsh) total *= d;
  Shape out;
  out.reserve(raw.size());
  int negIdx = -1;
  int64_t known = 1;
  for(size_t i = 0; i < raw.size(); ++i) {
    const int64_t d = raw[i];
    if(d == 0) {
      if(i >= xsh.size()) throw std::runtime_error("onnx2stablehlo: Reshape dim 0 out of range");
      out.push_back(xsh[i]);
      known *= xsh[i];
    } else if(d == -1) {
      if(negIdx >= 0) throw std::runtime_error("onnx2stablehlo: Reshape multiple -1 dims");
      negIdx = static_cast<int>(i);
      out.push_back(-1);
    } else {
      out.push_back(d);
      known *= d;
    }
  }
  if(negIdx >= 0) {
    if(known <= 0 || (total % known) != 0)
      throw std::runtime_error("onnx2stablehlo: Reshape incompatible total size");
    out[static_cast<size_t>(negIdx)] = total / known;
  }
  return out;
}

static void computeConvParams(
  const onnx::NodeProto& node,
  const Shape& xsh,
  const Shape& wsh,
  std::vector<int64_t>& strides,
  std::vector<int64_t>& dilations,
  std::vector<int64_t>& pads,
  int64_t& group,
  Shape& osh
) {
  if(xsh.size() != 4 || wsh.size() != 4)
    throw std::runtime_error("onnx2stablehlo: only 2D Conv (4D tensors) supported");
  strides = getAttrInts(node, "strides", {1, 1});
  dilations = getAttrInts(node, "dilations", {1, 1});
  if(strides.size() != 2 || dilations.size() != 2)
    throw std::runtime_error("onnx2stablehlo: Conv strides and dilations must each have 2 elements");
  group = getAttrInt(node, "group", 1);
  const std::string autoPad = getAttrString(node, "auto_pad", "NOTSET");

  const int64_t N = xsh[0], H = xsh[2], W = xsh[3];
  const int64_t outC = wsh[0], kY = wsh[2], kX = wsh[3];
  const int64_t sY = strides[0], sX = strides[1];
  const int64_t dY = dilations[0], dX = dilations[1];
  const int64_t effKY = dY * (kY - 1) + 1;
  const int64_t effKX = dX * (kX - 1) + 1;

  if(autoPad == "SAME_UPPER" || autoPad == "SAME_LOWER") {
    const int64_t outH = (H + sY - 1) / sY;
    const int64_t outW = (W + sX - 1) / sX;
    const int64_t padH = std::max<int64_t>(0, (outH - 1) * sY + effKY - H);
    const int64_t padW = std::max<int64_t>(0, (outW - 1) * sX + effKX - W);
    const int64_t pT = (autoPad == "SAME_UPPER") ? (padH / 2) : ((padH + 1) / 2);
    const int64_t pB = padH - pT;
    const int64_t pL = (autoPad == "SAME_UPPER") ? (padW / 2) : ((padW + 1) / 2);
    const int64_t pR = padW - pL;
    pads = {pT, pL, pB, pR};
    osh = {N, outC, outH, outW};
  } else if(autoPad == "VALID") {
    pads = {0, 0, 0, 0};
    osh = {N, outC, (H - effKY) / sY + 1, (W - effKX) / sX + 1};
  } else {
    pads = getAttrInts(node, "pads", {0, 0, 0, 0});
    if(pads.size() != 4) throw std::runtime_error("onnx2stablehlo: Conv pads must have 4 elements");
    const int64_t outH = (H + pads[0] + pads[2] - effKY) / sY + 1;
    const int64_t outW = (W + pads[1] + pads[3] - effKX) / sX + 1;
    osh = {N, outC, outH, outW};
  }
}

static std::vector<int64_t> getReduceAxes(
  const onnx::NodeProto& node,
  const Shape& xsh,
  const std::unordered_map<std::string, ParsedInit>& inits,
  bool& noop
) {
  noop = false;
  const int64_t rank = static_cast<int64_t>(xsh.size());
  const int64_t noopFlag = getAttrInt(node, "noop_with_empty_axes", 0);
  std::vector<int64_t> raw;
  bool hasAxes = false;
  if(node.input_size() >= 2 && !node.input(1).empty()) {
    auto it = inits.find(node.input(1));
    if(it == inits.end()) throw std::runtime_error("onnx2stablehlo: Reduce axes must be constant initializer");
    raw = it->second.i64;
    hasAxes = true;
  } else {
    raw = getAttrInts(node, "axes", {});
    if(!raw.empty()) hasAxes = true;
  }
  if(!hasAxes || raw.empty()) {
    if(noopFlag != 0) {
      noop = true;
      return {};
    }
    raw.resize(static_cast<size_t>(rank));
    for(int64_t i = 0; i < rank; ++i) raw[static_cast<size_t>(i)] = i;
  }
  std::vector<int64_t> norm;
  norm.reserve(raw.size());
  for(int64_t a : raw) {
    int64_t na = (a < 0) ? (a + rank) : a;
    if(na < 0 || na >= rank) throw std::runtime_error("onnx2stablehlo: Reduce axis out of range");
    norm.push_back(na);
  }
  std::sort(norm.begin(), norm.end());
  norm.erase(std::unique(norm.begin(), norm.end()), norm.end());
  return norm;
}

}  // namespace

StableHloConvertResult convertOnnxToStableHloText(
  const onnx::ModelProto& model,
  const StableHloConvertOptions& opts
) {
  if(opts.batchSize <= 0)
    throw std::runtime_error("onnx2stablehlo: batchSize must be > 0");

  const onnx::GraphProto& graph = model.graph();

  // Parse KataGo FP32 metadata whitelists (optional; external ONNX still protected semantically)
  std::unordered_set<std::string> fp32Whitelist;
  for(int i = 0; i < model.metadata_props_size(); ++i) {
    const auto& kv = model.metadata_props(i);
    if(kv.key().rfind("katago.fp32Nodes", 0) == 0) {
      parseLineSet(kv.value(), fp32Whitelist);
    }
  }

  // Parse all initializers preserving natural order
  std::unordered_map<std::string, ParsedInit> inits;
  std::vector<std::string> initOrder;
  initOrder.reserve(static_cast<size_t>(graph.initializer_size()));
  for(int i = 0; i < graph.initializer_size(); ++i) {
    const auto& init = graph.initializer(i);
    inits.emplace(init.name(), parseInitializer(init));
    initOrder.push_back(init.name());
  }

  std::unordered_set<std::string> graphOutputSet;
  for(int i = 0; i < graph.output_size(); ++i) {
    if(!graph.output(i).name().empty()) graphOutputSet.insert(graph.output(i).name());
  }

  // Shallow copy of node list only (~150 KB, never copies 250+ MB ModelProto initializers).
  std::vector<onnx::NodeProto> nodes;
  const int numNodes = graph.node_size();
  nodes.reserve(static_cast<size_t>(numNodes));
  for(int i = 0; i < numNodes; ++i) nodes.push_back(graph.node(i));
  if(opts.useFP16) {
    rewriteInterleavedRopeToHalfSwap(nodes, inits, initOrder, graphOutputSet, fp32Whitelist);
  }

  // Build consumer/producer maps
  std::unordered_set<std::string> origConsumed;
  std::unordered_map<std::string, std::vector<int>> consumersOf;
  std::unordered_map<std::string, int> producerOf;
  for(int idx = 0; idx < numNodes; ++idx) {
    const auto& node = nodes[static_cast<size_t>(idx)];
    for(int j = 0; j < node.input_size(); ++j) {
      const std::string& inp = node.input(j);
      if(!inp.empty()) {
        origConsumed.insert(inp);
        consumersOf[inp].push_back(idx);
      }
    }
    for(int j = 0; j < node.output_size(); ++j) {
      const std::string& out = node.output(j);
      if(!out.empty()) producerOf[out] = idx;
    }
  }

  // Extract active graph inputs (filter out initializers listed in graph.input; drop unused InputMask)
  StableHloConvertResult result;
  std::unordered_map<std::string, Shape> inferredShape;
  for(const auto& kv : inits) {
    inferredShape[kv.first] = kv.second.dims;
  }

  for(int i = 0; i < graph.input_size(); ++i) {
    const auto& vi = graph.input(i);
    if(inits.count(vi.name())) continue;
    if(vi.name() == "InputMask" && !origConsumed.count(vi.name())) continue;
    if(vi.name() == "InputMask") result.usesInputMask = true;

    Shape dims;
    const auto& shapeProto = vi.type().tensor_type().shape();
    dims.reserve(static_cast<size_t>(shapeProto.dim_size()));
    for(int d = 0; d < shapeProto.dim_size(); ++d) {
      const auto& dim = shapeProto.dim(d);
      if(d == 0) {
        if(!dim.has_dim_value()) {
          dims.push_back(opts.batchSize);
        } else if(dim.dim_value() == opts.batchSize) {
          dims.push_back(dim.dim_value());
        } else {
          throw std::runtime_error(
            "onnx2stablehlo: static batch dim mismatch in graph input " + vi.name() +
            " (got " + std::to_string(dim.dim_value()) + ", expected " + std::to_string(opts.batchSize) + ")"
          );
        }
      } else if(dim.has_dim_value() && dim.dim_value() > 0) {
        dims.push_back(dim.dim_value());
      } else {
        throw std::runtime_error("onnx2stablehlo: dynamic non-batch dim in graph input " + vi.name());
      }
    }
    result.graphInputs.push_back({vi.name(), dims, PjrtDType::F32});
    inferredShape[vi.name()] = dims;
  }

  // =========================================================================
  // Pass 1: Semantic FP32/BF16 Dtype Rules (f32 masks/reductions/softmax/Sqrt->Div + residual spine)
  // =========================================================================
  std::unordered_map<std::string, PjrtDType> tensorDType;
  for(const auto& gi : result.graphInputs) {
    tensorDType[gi.name] = PjrtDType::F32;
  }

  std::unordered_set<std::string> f32SqrtOutputs;
  std::unordered_set<std::string> initNeedsF32;
  std::vector<PjrtDType> nodeComputeDType(static_cast<size_t>(numNodes), PjrtDType::F32);
  std::vector<PjrtDType> nodeOutDType(static_cast<size_t>(numNodes), PjrtDType::F32);
  std::unordered_set<std::string> resSpineF32Tensors;
  std::unordered_set<std::string> maskDerivedTensors;
  maskDerivedTensors.insert("InputMask");
  for(int i = 0; i < numNodes; ++i) {
    const auto& nd = nodes[static_cast<size_t>(i)];
    if(isDataMoveOp(nd.op_type()) && nd.input_size() > 0 && nd.output_size() > 0 &&
       !nd.output(0).empty() && maskDerivedTensors.count(nd.input(0)) > 0) {
      maskDerivedTensors.insert(nd.output(0));
    }
  }

  for(int idx = 0; idx < numNodes; ++idx) {
    const auto& node = nodes[static_cast<size_t>(idx)];
    const std::string& op = node.op_type();
    std::vector<std::string> inps;
    std::vector<std::string> nonInitInps;
    for(int j = 0; j < node.input_size(); ++j) {
      if(!node.input(j).empty()) {
        inps.push_back(node.input(j));
        if(!inits.count(node.input(j))) nonInitInps.push_back(node.input(j));
      }
    }

    auto getTdt = [&](const std::string& nm) -> PjrtDType {
      auto it = tensorDType.find(nm);
      return (it != tensorDType.end()) ? it->second : PjrtDType::BF16;
    };

    PjrtDType cd = PjrtDType::BF16;
    PjrtDType od = PjrtDType::BF16;
    if(!opts.useFP16) {
      cd = PjrtDType::F32;
      od = PjrtDType::F32;
    } else if(isReduceOp(op) || op == "Softmax" || fp32Whitelist.count(node.name()) || (node.output_size() > 0 && fp32Whitelist.count(node.output(0))) || ((op == "Pow" || (op == "Mul" && inps.size() >= 2 && inps[0] == inps[1])) && node.output_size() > 0 && [&]() { auto it = consumersOf.find(node.output(0)); if(it == consumersOf.end()) return false; for(int ci : it->second) { if(isReduceOp(nodes[static_cast<size_t>(ci)].op_type())) return true; } return false; }())) {
      cd = PjrtDType::F32;
      od = PjrtDType::F32;
    } else if(op == "Div" && inps.size() >= 2 && f32SqrtOutputs.count(inps[1])) {
      cd = PjrtDType::F32;
      od = PjrtDType::F32;
    } else if(isDataMoveOp(op)) {
      cd = inps.empty() ? PjrtDType::BF16 : getTdt(inps[0]);
      od = cd;
      if(!inps.empty() && resSpineF32Tensors.count(inps[0]) > 0 &&
         node.output_size() > 0 && !node.output(0).empty()) {
        resSpineF32Tensors.insert(node.output(0));
      }
    } else if(isElementwiseInheritOp(op)) {
      bool allF32 = !nonInitInps.empty();
      bool anyResSpineF32 = false;
      for(const auto& x : nonInitInps) {
        if(getTdt(x) != PjrtDType::F32) allF32 = false;
        if(resSpineF32Tensors.count(x) > 0) anyResSpineF32 = true;
      }
      const bool useF32 = allF32 || anyResSpineF32;
      cd = useF32 ? PjrtDType::F32 : PjrtDType::BF16;
      od = cd;
      if(anyResSpineF32 && node.output_size() > 0 && !node.output(0).empty()) {
        resSpineF32Tensors.insert(node.output(0));
      }
    } else if(isActivationOp(op) && nonInitInps.size() == 1 && getTdt(nonInitInps[0]) == PjrtDType::F32) {
      cd = PjrtDType::F32;
      od = PjrtDType::F32;
    } else {
      cd = PjrtDType::BF16;
      od = PjrtDType::BF16;
      // Keep transformer residual-spine MatMul outputs and downstream residual adds in FP32
      // (tracked via resSpineF32Tensors so FP32 never leaks from InputMask or into Conv layers).
      if(op == "MatMul" && node.output_size() > 0 && !node.output(0).empty() &&
         node.input_size() >= 2 && inits.count(node.input(1)) > 0) {
        auto feedsResidualAdd = [&](const std::string& startName) -> bool {
          std::string cur = startName;
          for(int hop = 0; hop < 3; ++hop) {
            auto it = consumersOf.find(cur);
            if(it == consumersOf.end() || it->second.empty()) return false;
            for(int ci : it->second) {
              const auto& cn = nodes[static_cast<size_t>(ci)];
              if(cn.op_type() == "Add" && cn.input_size() >= 2) {
                const bool i0 = inits.count(cn.input(0)) > 0;
                const bool i1 = inits.count(cn.input(1)) > 0;
                if(!i0 && !i1) return true;
              }
            }
            if(it->second.size() != 1) return false;
            const auto& cn = nodes[static_cast<size_t>(it->second[0])];
            if(cn.output_size() == 0 || cn.output(0).empty()) return false;
            if((cn.op_type() == "Add" || cn.op_type() == "Mul") && cn.input_size() >= 2) {
              const bool hasConstOrMask =
                inits.count(cn.input(0)) > 0 || inits.count(cn.input(1)) > 0 ||
                cn.input(0) == "InputMask" || cn.input(1) == "InputMask" ||
                (opts.isTpuV6 && (maskDerivedTensors.count(cn.input(0)) > 0 || maskDerivedTensors.count(cn.input(1)) > 0));
              if(hasConstOrMask) {
                cur = cn.output(0);
                continue;
              }
            }
            return false;
          }
          return false;
        };
        if(feedsResidualAdd(node.output(0))) {
          bool skipOuterExpand = false;
          if(opts.outerResidualBF16) {
            auto wIt = inits.find(node.input(1));
            if(wIt != inits.end() && wIt->second.isFloat && wIt->second.dims.size() == 2 &&
               wIt->second.dims[0] < wIt->second.dims[1]) {
              bool fromAttnDataMove = false;
              auto pIt = producerOf.find(node.input(0));
              if(pIt != producerOf.end()) {
                const std::string& pOp = nodes[static_cast<size_t>(pIt->second)].op_type();
                if(pOp == "Reshape" || pOp == "Transpose") fromAttnDataMove = true;
              }
              if(!fromAttnDataMove) skipOuterExpand = true;
            }
          }
          if(!skipOuterExpand) {
            od = PjrtDType::F32;
            resSpineF32Tensors.insert(node.output(0));
          }
        }
      }
    }

    nodeComputeDType[static_cast<size_t>(idx)] = cd;
    nodeOutDType[static_cast<size_t>(idx)] = od;
    if(op == "Sqrt" && od == PjrtDType::F32 && node.output_size() > 0 && !node.output(0).empty()) {
      f32SqrtOutputs.insert(node.output(0));
    }
    for(int j = 0; j < node.output_size(); ++j) {
      if(!node.output(j).empty()) tensorDType[node.output(j)] = od;
    }
    if(cd == PjrtDType::F32) {
      for(const auto& x : inps) {
        if(inits.count(x)) initNeedsF32.insert(x);
      }
    }
  }

  // Native FP32 RMSNorm rsqrt fusion (useFP16 == true only, preserving FP32 reference bit-for-bit):
  // Any F32 Sqrt whose consumers are ALL F32 Div nodes using it strictly as denominator (input 1)
  // is emitted as stablehlo.rsqrt + stablehlo.multiply, avoiding wide FP32 divisions.
  std::unordered_set<int> rsqrtSqrtNodes;
  std::unordered_set<int> rsqrtDivNodes;
  if(opts.useFP16) {
    for(int idx = 0; idx < numNodes; ++idx) {
      const auto& node = nodes[static_cast<size_t>(idx)];
      if(node.op_type() != "Sqrt") continue;
      if(nodeComputeDType[static_cast<size_t>(idx)] != PjrtDType::F32 ||
         nodeOutDType[static_cast<size_t>(idx)] != PjrtDType::F32)
        continue;
      if(node.output_size() == 0 || node.output(0).empty()) continue;
      const std::string& sOut = node.output(0);
      if(graphOutputSet.count(sOut)) continue;
      auto cIt = consumersOf.find(sOut);
      if(cIt == consumersOf.end() || cIt->second.empty()) continue;
      bool allDenomDiv = true;
      for(int cIdx : cIt->second) {
        const auto& cn = nodes[static_cast<size_t>(cIdx)];
        if(cn.op_type() != "Div" ||
           nodeComputeDType[static_cast<size_t>(cIdx)] != PjrtDType::F32 ||
           nodeOutDType[static_cast<size_t>(cIdx)] != PjrtDType::F32 ||
           cn.input_size() < 2 || cn.input(1) != sOut || cn.input(0) == sOut) {
          allDenomDiv = false;
          break;
        }
      }
      if(allDenomDiv) {
        rsqrtSqrtNodes.insert(idx);
        for(int cIdx : cIt->second) rsqrtDivNodes.insert(cIdx);
      }
    }
  }

  // =========================================================================
  // Pass 1.5: Static Shape Inference (enables exact 4D/GQA guards in Pass 2)
  // =========================================================================
  auto getShape = [&](const std::string& nm) -> const Shape& {
    auto it = inferredShape.find(nm);
    if(it == inferredShape.end())
      throw std::runtime_error("onnx2stablehlo: missing shape for tensor " + nm);
    return it->second;
  };

  for(int idx = 0; idx < numNodes; ++idx) {
    const auto& node = nodes[static_cast<size_t>(idx)];
    const std::string& op = node.op_type();
    const std::string& outName = node.output(0);
    Shape osh;

    if(op == "Conv") {
      std::vector<int64_t> st, dl, pd;
      int64_t grp = 1;
      computeConvParams(node, getShape(node.input(0)), getShape(node.input(1)), st, dl, pd, grp, osh);
    } else if(op == "MatMul") {
      const Shape& ash = getShape(node.input(0));
      const Shape& bsh = getShape(node.input(1));
      const size_t ra = ash.size(), rb = bsh.size();
      if(ra < 2 || rb < 2) throw std::runtime_error("onnx2stablehlo: MatMul requires rank >= 2");
      if(rb == 2) {
        osh.assign(ash.begin(), ash.end() - 1);
        osh.push_back(bsh[1]);
      } else {
        const size_t r = std::max(ra, rb);
        Shape ba(r - 2, 1), bb(r - 2, 1);
        for(size_t i = 0; i < ra - 2; ++i) ba[i + (r - ra)] = ash[i];
        for(size_t i = 0; i < rb - 2; ++i) bb[i + (r - rb)] = bsh[i];
        osh = broadcastShape(ba, bb);
        osh.push_back(ash[ra - 2]);
        osh.push_back(bsh[rb - 1]);
      }
    } else if(op == "Add" || op == "Mul" || op == "Div" || op == "Pow") {
      osh = broadcastShape(getShape(node.input(0)), getShape(node.input(1)));
    } else if(op == "Sqrt" || isActivationOp(op) || op == "Identity" || op == "Softmax") {
      osh = getShape(node.input(0));
    } else if(isReduceOp(op)) {
      const Shape& xsh = getShape(node.input(0));
      bool noop = false;
      auto axes = getReduceAxes(node, xsh, inits, noop);
      const int64_t keepdims = getAttrInt(node, "keepdims", 1);
      if(noop) {
        osh = xsh;
      } else {
        std::unordered_set<int64_t> aset(axes.begin(), axes.end());
        for(size_t i = 0; i < xsh.size(); ++i) {
          if(aset.count(static_cast<int64_t>(i))) {
            if(keepdims) osh.push_back(1);
          } else {
            osh.push_back(xsh[i]);
          }
        }
      }
    } else if(op == "Reshape") {
      const auto& xsh = getShape(node.input(0));
      auto it = inits.find(node.input(1));
      if(it == inits.end()) throw std::runtime_error("onnx2stablehlo: Reshape shape must be constant");
      osh = computeReshapeShape(xsh, it->second.i64);
    } else if(op == "Transpose") {
      const auto& xsh = getShape(node.input(0));
      std::vector<int64_t> defPerm(xsh.size());
      for(size_t i = 0; i < xsh.size(); ++i) defPerm[i] = static_cast<int64_t>(xsh.size() - 1 - i);
      auto perm = getAttrInts(node, "perm", defPerm);
      osh.resize(perm.size());
      for(size_t i = 0; i < perm.size(); ++i) osh[i] = xsh[static_cast<size_t>(perm[i])];
    } else if(op == "Concat") {
      const auto& sh0 = getShape(node.input(0));
      int64_t axis = getAttrInt(node, "axis", 0);
      if(axis < 0) axis += static_cast<int64_t>(sh0.size());
      osh = sh0;
      int64_t sumD = 0;
      for(int j = 0; j < node.input_size(); ++j) sumD += getShape(node.input(j))[static_cast<size_t>(axis)];
      osh[static_cast<size_t>(axis)] = sumD;
    } else if(op == "Gather") {
      const auto& xsh = getShape(node.input(0));
      int64_t axis = getAttrInt(node, "axis", 0);
      if(axis < 0) axis += static_cast<int64_t>(xsh.size());
      auto it = inits.find(node.input(1));
      if(it == inits.end()) throw std::runtime_error("onnx2stablehlo: Gather indices must be constant");
      const auto& ish = it->second.dims;
      for(int64_t i = 0; i < axis; ++i) osh.push_back(xsh[static_cast<size_t>(i)]);
      for(int64_t d : ish) osh.push_back(d);
      for(size_t i = static_cast<size_t>(axis) + 1; i < xsh.size(); ++i) osh.push_back(xsh[i]);
    } else {
      throw std::runtime_error("onnx2stablehlo: unsupported ONNX op_type: " + op);
    }
    inferredShape[outName] = std::move(osh);
  }

  // =========================================================================
  // Pass 2: Guarded VMEM-Chunked F32 Attention Detection (useFP16 == true)
  // =========================================================================
  std::unordered_set<int> attnSkipNodes;
  std::unordered_map<int, AttnSubgraph> attnEmitAt;

  if(opts.useFP16) {
    for(int smIdx = 0; smIdx < numNodes; ++smIdx) {
      const auto& smNode = nodes[static_cast<size_t>(smIdx)];
      if(smNode.op_type() != "Softmax") continue;
      const int64_t smAxis = getAttrInt(smNode, "axis", -1);
      if(smAxis != 3 && smAxis != -1) continue;

      const std::string& smOut = smNode.output(0);
      auto cIt = consumersOf.find(smOut);
      if(cIt == consumersOf.end() || cIt->second.size() != 1) continue;
      const int pvIdx = cIt->second[0];
      const auto& pvNode = nodes[static_cast<size_t>(pvIdx)];
      if(pvNode.op_type() != "MatMul" || pvNode.input(0) != smOut) continue;

      std::string vName = pvNode.input(1);
      std::string curT = smNode.input(0);
      std::vector<int> subNodes = {smIdx, pvIdx};
      std::string maskName;
      bool hasScale = false;
      float scaleVal = 1.0f;

      // Optional Add(scores, maskBias)
      auto pIt = producerOf.find(curT);
      if(pIt != producerOf.end() && nodes[static_cast<size_t>(pIt->second)].op_type() == "Add" && consumersOf[curT].size() == 1) {
        const auto& addN = nodes[static_cast<size_t>(pIt->second)];
        const std::string& a0 = addN.input(0);
        const std::string& a1 = addN.input(1);
        auto p0 = producerOf.find(a0);
        auto p1 = producerOf.find(a1);
        if(p0 != producerOf.end() && (nodes[static_cast<size_t>(p0->second)].op_type() == "Mul" || nodes[static_cast<size_t>(p0->second)].op_type() == "MatMul")) {
          subNodes.push_back(pIt->second);
          curT = a0;
          maskName = a1;
        } else if(p1 != producerOf.end() && (nodes[static_cast<size_t>(p1->second)].op_type() == "Mul" || nodes[static_cast<size_t>(p1->second)].op_type() == "MatMul")) {
          subNodes.push_back(pIt->second);
          curT = a1;
          maskName = a0;
        }
      }

      // Optional Mul(scores, scalar)
      pIt = producerOf.find(curT);
      if(pIt != producerOf.end() && nodes[static_cast<size_t>(pIt->second)].op_type() == "Mul" && consumersOf[curT].size() == 1) {
        const auto& mulN = nodes[static_cast<size_t>(pIt->second)];
        const std::string& m0 = mulN.input(0);
        const std::string& m1 = mulN.input(1);
        auto i1 = inits.find(m1);
        auto i0 = inits.find(m0);
        if(i1 != inits.end() && i1->second.isFloat && i1->second.f32.size() == 1) {
          hasScale = true;
          scaleVal = i1->second.f32[0];
          subNodes.push_back(pIt->second);
          curT = m0;
        } else if(i0 != inits.end() && i0->second.isFloat && i0->second.f32.size() == 1) {
          hasScale = true;
          scaleVal = i0->second.f32[0];
          subNodes.push_back(pIt->second);
          curT = m1;
        }
      }

      // Required MatMul(Q, K^T)
      pIt = producerOf.find(curT);
      if(pIt == producerOf.end() || nodes[static_cast<size_t>(pIt->second)].op_type() != "MatMul" || consumersOf[curT].size() != 1)
        continue;
      const int qkIdx = pIt->second;
      if(nodeComputeDType[static_cast<size_t>(qkIdx)] == PjrtDType::F32 ||
         nodeComputeDType[static_cast<size_t>(pvIdx)] == PjrtDType::F32)
        continue;
      const auto& qkNode = nodes[static_cast<size_t>(qkIdx)];
      subNodes.push_back(qkIdx);
      std::string qName = qkNode.input(0);
      std::string kName = qkNode.input(1);
      bool kIsTransposed = true;

      // Absorb K^T Transpose(0,1,3,2) if single consumer
      auto ktIt = producerOf.find(kName);
      if(ktIt != producerOf.end() && nodes[static_cast<size_t>(ktIt->second)].op_type() == "Transpose" && consumersOf[kName].size() == 1) {
        auto perm = getAttrInts(nodes[static_cast<size_t>(ktIt->second)], "perm", {});
        if(perm == std::vector<int64_t>({0, 1, 3, 2})) {
          subNodes.push_back(ktIt->second);
          kName = nodes[static_cast<size_t>(ktIt->second)].input(0);
          kIsTransposed = false;
        }
      }

      // Strict 4D & Asymmetric GQA Shape Guard (handles both kIsTransposed == true and false)
      const Shape& qsh = getShape(qName);
      const Shape& ksh = getShape(kName);
      const Shape& vsh = getShape(vName);
      if(qsh.size() != 4 || ksh.size() != 4 || vsh.size() != 4) continue;
      const int64_t B = qsh[0], H = qsh[1], S = qsh[2], Dqk = qsh[3];
      if(vsh[0] != B || vsh[1] != H || vsh[2] != S) continue;
      if(kIsTransposed) {
        if(ksh[0] != B || ksh[1] != H || ksh[2] != Dqk || ksh[3] != S) continue;
      } else {
        if(ksh[0] != B || ksh[1] != H || ksh[2] != S || ksh[3] != Dqk) continue;
      }
      if(!maskName.empty()) {
        const Shape& msh = getShape(maskName);
        if(msh.size() != 4) continue;
        if(msh[0] != 1 && msh[0] != B) continue;
        if(msh[1] != 1 && msh[1] != H) continue;
        if(msh[2] != 1 && msh[2] != S) continue;
        if(msh[3] != 1 && msh[3] != S) continue;
      }

      bool overlap = false;
      for(int nIdx : subNodes) {
        if(attnSkipNodes.count(nIdx)) { overlap = true; break; }
        if(nIdx != pvIdx && nodes[static_cast<size_t>(nIdx)].output_size() > 0 &&
           graphOutputSet.count(nodes[static_cast<size_t>(nIdx)].output(0))) { overlap = true; break; }
      }
      if(overlap) continue;

      AttnSubgraph blk;
      blk.qName = qName; blk.kName = kName; blk.vName = vName;
      blk.maskName = maskName; blk.outName = pvNode.output(0);
      blk.kIsTransposed = kIsTransposed; blk.hasScale = hasScale; blk.scaleVal = scaleVal;
      int emitIdx = pvIdx;

      if(!kIsTransposed) {
        auto validRopeTable = [&](const Shape& sh, int64_t expD) -> bool {
          return sh.size() == 4 && sh[0] == 1 && (sh[1] == 1 || sh[1] == H) &&
                 (sh[2] == 1 || sh[2] == S) && sh[3] == expD;
        };
        auto matchBshdBranch = [&](
          const std::string& startTensor, int64_t expD, bool allowRope,
          std::string& preName, bool& hasRope, std::string& cosNm, std::string& sinNm,
          std::vector<int>& extraNodes
        ) -> bool {
          hasRope = false; cosNm.clear(); sinNm.clear();
          if(graphOutputSet.count(startTensor)) return false;
          std::string trTensor = startTensor;
          if(allowRope) {
            MatchedRopeAdd rp;
            if(matchRopeAddPattern(startTensor, true, expD, nodes, inits, producerOf, consumersOf, graphOutputSet, rp) &&
               nodeComputeDType[static_cast<size_t>(rp.addIdx)] == PjrtDType::BF16 &&
               nodeComputeDType[static_cast<size_t>(rp.mulCosIdx)] == PjrtDType::BF16 &&
               nodeComputeDType[static_cast<size_t>(rp.mulSinIdx)] == PjrtDType::BF16 &&
               nodeComputeDType[static_cast<size_t>(rp.gatherIdx)] == PjrtDType::BF16 &&
               validRopeTable(getShape(rp.cosInitName), expD) &&
               validRopeTable(getShape(rp.sinInitName), expD)) {
              hasRope = true; cosNm = rp.cosInitName; sinNm = rp.sinInitName; trTensor = rp.xName;
              extraNodes.insert(extraNodes.end(), {rp.addIdx, rp.mulCosIdx, rp.mulSinIdx, rp.gatherIdx});
            }
          }
          if(!hasRope && consumersOf[trTensor].size() != 1) return false;
          auto trIt = producerOf.find(trTensor);
          if(trIt == producerOf.end()) return false;
          const auto& trN = nodes[static_cast<size_t>(trIt->second)];
          if(trN.op_type() != "Transpose" ||
             nodeComputeDType[static_cast<size_t>(trIt->second)] != PjrtDType::BF16 ||
             getAttrInts(trN, "perm", {}) != std::vector<int64_t>({0, 2, 1, 3}))
            return false;
          const std::string& rsTensor = trN.input(0);
          if(consumersOf[rsTensor].size() != 1 || graphOutputSet.count(rsTensor)) return false;
          auto rsIt = producerOf.find(rsTensor);
          if(rsIt == producerOf.end()) return false;
          const auto& rsN = nodes[static_cast<size_t>(rsIt->second)];
          if(rsN.op_type() != "Reshape" ||
             nodeComputeDType[static_cast<size_t>(rsIt->second)] != PjrtDType::BF16 ||
             getShape(rsTensor) != Shape({B, S, H, expD}))
            return false;
          preName = rsN.input(0);
          extraNodes.push_back(trIt->second);
          extraNodes.push_back(rsIt->second);
          return true;
        };

        std::string qPre, kPre, vPre, qCos, qSin, kCos, kSin, vCosDummy, vSinDummy;
        bool qRope = false, kRope = false, vRopeDummy = false;
        std::vector<int> sinkExtra;
        const std::string& pvOut = pvNode.output(0);
        auto outConsIt = consumersOf.find(pvOut);
        if(!graphOutputSet.count(pvOut) && outConsIt != consumersOf.end() && outConsIt->second.size() == 1) {
          const int trOutIdx = outConsIt->second[0];
          const auto& trOutN = nodes[static_cast<size_t>(trOutIdx)];
          if(trOutN.op_type() == "Transpose" &&
             nodeComputeDType[static_cast<size_t>(trOutIdx)] == PjrtDType::BF16 &&
             getAttrInts(trOutN, "perm", {}) == std::vector<int64_t>({0, 2, 1, 3}) &&
             matchBshdBranch(qName, Dqk, true, qPre, qRope, qCos, qSin, sinkExtra) &&
             matchBshdBranch(kName, Dqk, true, kPre, kRope, kCos, kSin, sinkExtra) &&
             matchBshdBranch(vName, vsh[3], false, vPre, vRopeDummy, vCosDummy, vSinDummy, sinkExtra)) {
            sinkExtra.push_back(trOutIdx);
            std::unordered_set<int> seenSub(subNodes.begin(), subNodes.end());
            bool sinkOk = true;
            for(int nIdx : sinkExtra) {
              if(attnSkipNodes.count(nIdx) || !seenSub.insert(nIdx).second) { sinkOk = false; break; }
            }
            if(sinkOk) {
              subNodes.insert(subNodes.end(), sinkExtra.begin(), sinkExtra.end());
              blk.sinkBshd = true;
              blk.qName = qPre; blk.kName = kPre; blk.vName = vPre;
              blk.outName = trOutN.output(0);
              blk.sinkB = B; blk.sinkH = H; blk.sinkS = S; blk.sinkDqk = Dqk; blk.sinkDv = vsh[3];
              blk.qHasRope = qRope; blk.qCosName = qCos; blk.qSinName = qSin;
              blk.kHasRope = kRope; blk.kCosName = kCos; blk.kSinName = kSin;
              emitIdx = trOutIdx;
            }
          }
        }
      }

      for(int nIdx : subNodes) attnSkipNodes.insert(nIdx);
      attnEmitAt[emitIdx] = std::move(blk);
      if(!maskName.empty() && inits.count(maskName)) initNeedsF32.insert(maskName);
      result.matchedAttnBlocks++;
    }
  }

  std::unordered_set<int> zeroBiasMaskedKVBlocks;
  {
    auto isZeroBiasMaskedMatMul = [&](const std::string& tname) -> bool {
      auto pIt = producerOf.find(tname);
      if(pIt == producerOf.end()) return false;
      const auto& mmN = nodes[static_cast<size_t>(pIt->second)];
      if(mmN.op_type() != "MatMul" || mmN.input_size() < 2) return false;
      std::string cur = mmN.input(0);
      for(int hop = 0; hop < 3; ++hop) {
        auto mIt = producerOf.find(cur);
        if(mIt == producerOf.end()) return false;
        const auto& pn = nodes[static_cast<size_t>(mIt->second)];
        if(pn.op_type() == "Mul" && pn.input_size() >= 2) {
          if(maskDerivedTensors.count(pn.input(0)) > 0 || maskDerivedTensors.count(pn.input(1)) > 0) return true;
        }
        if(isDataMoveOp(pn.op_type()) && pn.input_size() > 0) { cur = pn.input(0); continue; }
        break;
      }
      return false;
    };
    for(const auto& kv : attnEmitAt) {
      const auto& blk = kv.second;
      if(!blk.maskName.empty() && isZeroBiasMaskedMatMul(blk.kName) && isZeroBiasMaskedMatMul(blk.vName)) {
        zeroBiasMaskedKVBlocks.insert(kv.first);
      }
    }
  }

  // Count initializer references across active nodes and matched attention subgraphs.
  std::unordered_map<std::string, int> initUseCount;
  if(opts.useFP16) {
    for(int idx = 0; idx < numNodes; ++idx) {
      if(attnSkipNodes.count(idx)) continue;
      for(int j = 0; j < nodes[static_cast<size_t>(idx)].input_size(); ++j) {
        const std::string& nm = nodes[static_cast<size_t>(idx)].input(j);
        if(inits.count(nm)) initUseCount[nm]++;
      }
    }
    for(const auto& kv : attnEmitAt) {
      for(const std::string& nm : {kv.second.qName, kv.second.kName, kv.second.vName, kv.second.maskName,
                                   kv.second.qCosName, kv.second.qSinName, kv.second.kCosName, kv.second.kSinName}) {
        if(!nm.empty() && inits.count(nm)) initUseCount[nm]++;
      }
    }
  }

  // Strict NHWC board-mask aliases: Transpose(InputMask, perm=[0,2,3,1]) (+ Identity chains).
  std::unordered_set<std::string> nhwcMaskTensors;
  const bool enableV6GraphOpts = opts.useFP16 && (opts.isTpuV6 || opts.fastSoftmax);
  if(enableV6GraphOpts) {
    std::unordered_set<std::string> inputMaskAliases;
    inputMaskAliases.insert("InputMask");
    for(int idx = 0; idx < numNodes; ++idx) {
      const auto& nd = nodes[static_cast<size_t>(idx)];
      if(nd.input_size() < 1 || nd.output_size() < 1 || nd.output(0).empty()) continue;
      if(nd.op_type() == "Identity") {
        if(inputMaskAliases.count(nd.input(0)) > 0) inputMaskAliases.insert(nd.output(0));
        if(nhwcMaskTensors.count(nd.input(0)) > 0) nhwcMaskTensors.insert(nd.output(0));
      } else if(nd.op_type() == "Transpose" && inputMaskAliases.count(nd.input(0)) > 0 &&
                getAttrInts(nd, "perm", {}) == std::vector<int64_t>({0, 2, 3, 1})) {
        const Shape& msh = getShape(nd.output(0));
        if(msh.size() == 4 && msh[3] == 1 && (msh[1] > 1 || msh[2] > 1)) {
          nhwcMaskTensors.insert(nd.output(0));
        }
      }
    }
  }

  // Pass 2b: Fold 1/sqrt(d) query scale into dedicated single-consumer Q RoPE tables (TPU v6 only).
  if(opts.useFP16 && opts.isTpuV6) {
    for(auto& kv : attnEmitAt) {
      AttnSubgraph& blk = kv.second;
      if(!blk.sinkBshd || !blk.qHasRope || !blk.hasScale) continue;
      if(!isFiniteF32Bits(blk.scaleVal)) continue;
      if(blk.qCosName.empty() || blk.qSinName.empty()) continue;
      if(!inits.count(blk.qCosName) || !inits.count(blk.qSinName)) continue;
      if(initUseCount[blk.qCosName] != 1 || initUseCount[blk.qSinName] != 1) continue;
      if(graphOutputSet.count(blk.qCosName) || graphOutputSet.count(blk.qSinName)) continue;
      ParsedInit& cosPi = inits.at(blk.qCosName);
      ParsedInit& sinPi = inits.at(blk.qSinName);
      if(!cosPi.isFloat || !sinPi.isFloat || cosPi.f32.empty() || sinPi.f32.empty()) continue;
      std::vector<float> cosScaled(cosPi.f32.size());
      std::vector<float> sinScaled(sinPi.f32.size());
      bool allFinite = true;
      for(size_t k = 0; k < cosPi.f32.size(); ++k) {
        const float v = cosPi.f32[k] * blk.scaleVal;
        if(!isFiniteF32Bits(cosPi.f32[k]) || !isFiniteF32Bits(v)) { allFinite = false; break; }
        cosScaled[k] = v;
      }
      for(size_t k = 0; allFinite && k < sinPi.f32.size(); ++k) {
        const float v = sinPi.f32[k] * blk.scaleVal;
        if(!isFiniteF32Bits(sinPi.f32[k]) || !isFiniteF32Bits(v)) { allFinite = false; break; }
        sinScaled[k] = v;
      }
      if(allFinite) {
        cosPi.f32.swap(cosScaled);
        sinPi.f32.swap(sinScaled);
        blk.hasScale = false;
      }
    }
  }

  // Nodes bypassed in Pass 3 (node index -> upstream tensor name with identical shape).
  std::unordered_map<int, std::string> pass2BypassNode;

  // Pass 2c: Offline RMSNorm gamma folding into downstream single-consumer BF16 2D MatMul weights.
  if(enableV6GraphOpts) {
    for(int gIdx = 0; gIdx < numNodes; ++gIdx) {
      if(attnSkipNodes.count(gIdx)) continue;
      const auto& gNode = nodes[static_cast<size_t>(gIdx)];
      if(gNode.op_type() != "Mul" || gNode.input_size() < 2 || gNode.output_size() < 1) continue;
      const std::string& gOut = gNode.output(0);
      if(gOut.empty() || graphOutputSet.count(gOut)) continue;
      if(fp32Whitelist.count(gNode.name()) || fp32Whitelist.count(gOut)) continue;
      const bool i0Init = inits.count(gNode.input(0)) > 0;
      const bool i1Init = inits.count(gNode.input(1)) > 0;
      if(i0Init == i1Init) continue;
      const std::string& normedName = i0Init ? gNode.input(1) : gNode.input(0);
      const std::string& gammaName = i0Init ? gNode.input(0) : gNode.input(1);
      auto pIt = producerOf.find(normedName);
      if(pIt == producerOf.end() || pIt->second >= gIdx) continue;
      if(attnSkipNodes.count(pIt->second) && !attnEmitAt.count(pIt->second)) continue;
      const auto& pNode = nodes[static_cast<size_t>(pIt->second)];
      if(pNode.op_type() != "Div" || pNode.input_size() < 2 || !f32SqrtOutputs.count(pNode.input(1))) continue;
      const Shape& nsh = getShape(normedName);
      if(nsh.size() < 2 || nsh.back() <= 1 || getShape(gOut) != nsh) continue;
      const int64_t C = nsh.back();
      const ParsedInit& gPi = inits.at(gammaName);
      if(!gPi.isFloat || gPi.dims.empty() || gPi.dims.back() != C || gPi.f32.size() != static_cast<size_t>(C)) continue;
      bool gammaFinite = true;
      for(float gv : gPi.f32) {
        if(!isFiniteF32Bits(gv)) { gammaFinite = false; break; }
      }
      if(!gammaFinite) continue;
      std::string fanoutTensor = gOut;
      auto cIt = consumersOf.find(fanoutTensor);
      if(cIt == consumersOf.end() || cIt->second.empty()) continue;
      if(cIt->second.size() == 1) {
        const int mIdx = cIt->second[0];
        if(!attnSkipNodes.count(mIdx)) {
          const auto& mNode = nodes[static_cast<size_t>(mIdx)];
          if(mNode.op_type() == "Mul" && mNode.input_size() >= 2 && mNode.output_size() >= 1 &&
             !mNode.output(0).empty() && !graphOutputSet.count(mNode.output(0)) &&
             !fp32Whitelist.count(mNode.name()) && !fp32Whitelist.count(mNode.output(0))) {
            const bool m0IsMask = nhwcMaskTensors.count(mNode.input(0)) > 0;
            const bool m1IsMask = nhwcMaskTensors.count(mNode.input(1)) > 0;
            if(m0IsMask != m1IsMask) {
              const std::string& dataIn = m0IsMask ? mNode.input(1) : mNode.input(0);
              if(dataIn == gOut && getShape(mNode.output(0)) == nsh) {
                fanoutTensor = mNode.output(0);
                cIt = consumersOf.find(fanoutTensor);
                if(cIt == consumersOf.end() || cIt->second.empty()) continue;
              }
            }
          }
        }
      }
      std::vector<std::string> targetWNames;
      std::unordered_set<std::string> seenW;
      bool allValid = true;
      for(int mmIdx : cIt->second) {
        if(attnSkipNodes.count(mmIdx)) { allValid = false; break; }
        const auto& mmN = nodes[static_cast<size_t>(mmIdx)];
        if(mmN.op_type() != "MatMul" || mmN.input_size() < 2) { allValid = false; break; }
        if(nodeComputeDType[static_cast<size_t>(mmIdx)] != PjrtDType::BF16) { allValid = false; break; }
        if(fp32Whitelist.count(mmN.name()) || (mmN.output_size() > 0 && fp32Whitelist.count(mmN.output(0)))) {
          allValid = false; break;
        }
        if(mmN.input(0) != fanoutTensor || mmN.input(1) == fanoutTensor) { allValid = false; break; }
        const std::string& wn = mmN.input(1);
        if(!inits.count(wn) || initNeedsF32.count(wn) || graphOutputSet.count(wn)) { allValid = false; break; }
        if(initUseCount[wn] != 1 || !seenW.insert(wn).second) { allValid = false; break; }
        const ParsedInit& wPi = inits.at(wn);
        if(!wPi.isFloat || wPi.dims.size() != 2 || wPi.dims[0] != C || wPi.dims[1] <= 0 ||
           wPi.f32.size() != static_cast<size_t>(C) * static_cast<size_t>(wPi.dims[1])) {
          allValid = false; break;
        }
        targetWNames.push_back(wn);
      }
      if(!allValid || targetWNames.empty()) continue;
      std::vector<std::vector<float>> foldedWeights(targetWNames.size());
      bool allFinite = true;
      for(size_t wiIdx = 0; wiIdx < targetWNames.size() && allFinite; ++wiIdx) {
        const ParsedInit& wPi = inits.at(targetWNames[wiIdx]);
        const int64_t N = wPi.dims[1];
        auto& dst = foldedWeights[wiIdx];
        dst.resize(wPi.f32.size());
        for(int64_t r = 0; r < C && allFinite; ++r) {
          const float gVal = gPi.f32[static_cast<size_t>(r)];
          const size_t rowOff = static_cast<size_t>(r) * static_cast<size_t>(N);
          for(int64_t c = 0; c < N; ++c) {
            const float prod = wPi.f32[rowOff + static_cast<size_t>(c)] * gVal;
            if(!isFiniteF32Bits(prod)) { allFinite = false; break; }
            dst[rowOff + static_cast<size_t>(c)] = prod;
          }
        }
      }
      if(allFinite) {
        for(size_t wiIdx = 0; wiIdx < targetWNames.size(); ++wiIdx) {
          inits.at(targetWNames[wiIdx]).f32.swap(foldedWeights[wiIdx]);
        }
        pass2BypassNode[gIdx] = normedName;
      }
    }
  }

  // Pass 2d: Reverse-topological elimination of redundant interior NHWC transformer masks.
  if(enableV6GraphOpts && !nhwcMaskTensors.empty()) {
    std::unordered_set<int> allNhwcMasks;
    std::unordered_map<int, std::string> maskDataInput;
    std::vector<int> candidateMasks;
    for(int idx = 0; idx < numNodes; ++idx) {
      if(attnSkipNodes.count(idx) || pass2BypassNode.count(idx)) continue;
      const auto& nd = nodes[static_cast<size_t>(idx)];
      if(nd.op_type() != "Mul" || nd.input_size() < 2 || nd.output_size() < 1 || nd.output(0).empty()) continue;
      const bool m0 = nhwcMaskTensors.count(nd.input(0)) > 0;
      const bool m1 = nhwcMaskTensors.count(nd.input(1)) > 0;
      if(m0 == m1) continue;
      const std::string& dataIn = m0 ? nd.input(1) : nd.input(0);
      const Shape& dsh = getShape(dataIn);
      if(dsh.size() != 4 || dsh[3] <= 1 || getShape(nd.output(0)) != dsh) continue;
      allNhwcMasks.insert(idx);
      maskDataInput[idx] = dataIn;
      if(graphOutputSet.count(nd.output(0)) || fp32Whitelist.count(nd.name()) || fp32Whitelist.count(nd.output(0))) continue;
      auto pIt = producerOf.find(dataIn);
      if(pIt == producerOf.end() || pIt->second >= idx) continue;
      if(attnSkipNodes.count(pIt->second) && !attnEmitAt.count(pIt->second)) continue;
      // Trace through Pass 2c bypassed nodes (e.g. folded RMSNorm gamma Mul) to check candidate origin.
      int effProdIdx = pIt->second;
      for(int hop = 0; hop < 8; ++hop) {
        auto bpIt = pass2BypassNode.find(effProdIdx);
        if(bpIt == pass2BypassNode.end()) break;
        auto upIt = producerOf.find(bpIt->second);
        if(upIt == producerOf.end() || upIt->second >= effProdIdx) { effProdIdx = -1; break; }
        effProdIdx = upIt->second;
      }
      if(effProdIdx < 0) continue;
      const auto& pNode = nodes[static_cast<size_t>(effProdIdx)];
      const bool fromRmsNorm = (pNode.op_type() == "Div" && pNode.input_size() >= 2 && f32SqrtOutputs.count(pNode.input(1)) > 0);
      bool fromResidualMatMul = false;
      if(pNode.op_type() == "MatMul") {
        auto cIt = consumersOf.find(nd.output(0));
        if(cIt != consumersOf.end() && cIt->second.size() == 1) {
          const auto& cn = nodes[static_cast<size_t>(cIt->second[0])];
          if(cn.op_type() == "Add" && cn.input_size() >= 2 &&
             inits.count(cn.input(0)) == 0 && inits.count(cn.input(1)) == 0) {
            fromResidualMatMul = true;
          }
        }
      }
      if(fromRmsNorm || fromResidualMatMul) {
        candidateMasks.push_back(idx);
      }
    }
    std::unordered_set<int> droppedMasks;
    for(auto rIt = candidateMasks.rbegin(); rIt != candidateMasks.rend(); ++rIt) {
      const int candIdx = *rIt;
      const Shape& candSh = getShape(nodes[static_cast<size_t>(candIdx)].output(0));
      const int64_t mB = candSh[0], mH = candSh[1], mW = candSh[2];
      std::unordered_map<int, int> memo;
      std::function<bool(int)> dfsSafe = [&](int nIdx) -> bool {
        auto mIt = memo.find(nIdx);
        if(mIt != memo.end()) return mIt->second != 0;
        memo[nIdx] = 1;
        const auto& nNode = nodes[static_cast<size_t>(nIdx)];
        if(nNode.output_size() != 1 || nNode.output(0).empty()) { memo[nIdx] = 0; return false; }
        const std::string& curOut = nNode.output(0);
        if(graphOutputSet.count(curOut)) { memo[nIdx] = 0; return false; }
        auto cIt = consumersOf.find(curOut);
        if(cIt == consumersOf.end()) return true;
        for(int ci : cIt->second) {
          if(ci <= nIdx) { memo[nIdx] = 0; return false; }
          if(allNhwcMasks.count(ci) > 0 && ci != candIdx && droppedMasks.count(ci) == 0) continue;
          if(attnSkipNodes.count(ci) > 0) { memo[nIdx] = 0; return false; }
          const auto& cn = nodes[static_cast<size_t>(ci)];
          if(cn.output_size() != 1 || cn.output(0).empty()) { memo[nIdx] = 0; return false; }
          const Shape& cosh = getShape(cn.output(0));
          if(cosh.size() != 4 || cosh[0] != mB || cosh[1] != mH || cosh[2] != mW) { memo[nIdx] = 0; return false; }
          const std::string& cop = cn.op_type();
          bool opSafe = false;
          if(cop == "Add" || cop == "Mul" || cop == "Identity" || isActivationOp(cop)) {
            opSafe = true;
          } else if(cop == "Div") {
            opSafe = (cn.input_size() >= 2 && f32SqrtOutputs.count(cn.input(1)) > 0);
          } else if(cop == "Pow") {
            if(cn.input_size() >= 2 && cn.input(0) == curOut) {
              auto eIt = inits.find(cn.input(1));
              opSafe = (eIt != inits.end() && eIt->second.isFloat && eIt->second.f32.size() == 1 && eIt->second.f32[0] == 2.0f);
            }
          } else if(cop == "Sqrt") {
            opSafe = (f32SqrtOutputs.count(cn.output(0)) > 0);
          } else if(cop == "MatMul") {
            opSafe = (cn.input_size() >= 2 && cn.input(0) == curOut && inits.count(cn.input(1)) > 0 &&
                      inits.at(cn.input(1)).dims.size() == 2);
          } else if(isReduceOp(cop)) {
            if(getAttrInt(cn, "keepdims", 1) != 0 && cn.input_size() >= 1) {
              bool noop = false;
              auto axes = getReduceAxes(cn, getShape(cn.input(0)), inits, noop);
              opSafe = (!noop && axes.size() == 1 && axes[0] == 3);
            }
          }
          if(!opSafe || !dfsSafe(ci)) { memo[nIdx] = 0; return false; }
        }
        return true;
      };
      if(dfsSafe(candIdx)) {
        droppedMasks.insert(candIdx);
        pass2BypassNode[candIdx] = maskDataInput.at(candIdx);
      }
    }
  }

  // Pass 2e: Offline transpose [K, N] -> [N, K] for single-consumer BF16 2D MatMuls:
  //   - TPU v6: square weights (K == N) at B <= 24.
  //   - Non-v6 (e.g. TPU v5e): all shapes across all batches.
  std::unordered_set<std::string> transposedWeights;
  if(opts.useFP16 && opts.collapseMatMul2D && (!opts.isTpuV6 || opts.batchSize <= 24)) {
    for(int idx = 0; idx < numNodes; ++idx) {
      if(attnSkipNodes.count(idx) || pass2BypassNode.count(idx)) continue;
      const auto& nd = nodes[static_cast<size_t>(idx)];
      if(nd.op_type() != "MatMul" || nd.input_size() < 2) continue;
      if(nodeComputeDType[static_cast<size_t>(idx)] != PjrtDType::BF16) continue;
      const std::string& wn = nd.input(1);
      if(!inits.count(wn) || initUseCount[wn] != 1 || graphOutputSet.count(wn)) continue;
      if(getShape(nd.input(0)).size() < 3) continue;
      auto& wi = inits.at(wn);
      if(!wi.isFloat || wi.dims.size() != 2 || wi.f32.size() <= 1) continue;
      const int64_t K = wi.dims[0], N = wi.dims[1];
      if(K <= 0 || N <= 0 || wi.f32.size() != static_cast<size_t>(K) * static_cast<size_t>(N)) continue;
      if(opts.isTpuV6 && K != N) continue;
      std::vector<float> tr(wi.f32.size());
      for(int64_t r = 0; r < K; ++r) {
        for(int64_t c = 0; c < N; ++c) tr[static_cast<size_t>(c * K + r)] = wi.f32[static_cast<size_t>(r * N + c)];
      }
      wi.f32.swap(tr);
      wi.dims = {N, K};
      transposedWeights.insert(wn);
    }
  }

  // Recompute consumed set after Pass 2 (keeps only genuinely referenced >1 float weights, no dedup!)
  std::unordered_set<std::string> activeConsumed;
  for(int idx = 0; idx < numNodes; ++idx) {
    if(attnSkipNodes.count(idx) || pass2BypassNode.count(idx)) continue;
    const auto& node = nodes[static_cast<size_t>(idx)];
    for(int j = 0; j < node.input_size(); ++j) {
      if(!node.input(j).empty()) activeConsumed.insert(node.input(j));
    }
  }
  for(const auto& kv : attnEmitAt) {
    activeConsumed.insert(kv.second.qName);
    activeConsumed.insert(kv.second.kName);
    activeConsumed.insert(kv.second.vName);
    if(!kv.second.maskName.empty()) activeConsumed.insert(kv.second.maskName);
    if(!kv.second.qCosName.empty()) activeConsumed.insert(kv.second.qCosName);
    if(!kv.second.qSinName.empty()) activeConsumed.insert(kv.second.qSinName);
    if(!kv.second.kCosName.empty()) activeConsumed.insert(kv.second.kCosName);
    if(!kv.second.kSinName.empty()) activeConsumed.insert(kv.second.kSinName);
  }

  // Build external weight parameter table in natural initializer order
  std::unordered_map<std::string, std::string> weightArgName;
  size_t argIdx = result.graphInputs.size();
  for(const std::string& name : initOrder) {
    if(!activeConsumed.count(name)) continue;
    const ParsedInit& pi = inits.at(name);
    if(pi.isFloat && pi.f32.size() > 1) {
      const PjrtDType wdt = (!opts.useFP16 || initNeedsF32.count(name)) ? PjrtDType::F32 : PjrtDType::BF16;
      StableHloWeightParam wp;
      wp.name = name;
      wp.dims = pi.dims;
      wp.dtype = wdt;
      if(wdt == PjrtDType::BF16) {
        wp.bf16Data.resize(pi.f32.size());
        for(size_t k = 0; k < pi.f32.size(); ++k) wp.bf16Data[k] = float32ToBf16RNE(pi.f32[k]);
      } else {
        wp.f32Data = pi.f32;
      }
      weightArgName[name] = "%arg" + std::to_string(argIdx++);
      result.weightParams.push_back(std::move(wp));
    }
  }

  // =========================================================================
  // Pass 3: Emit StableHLO MLIR Text
  // =========================================================================
  std::unordered_map<std::string, std::string> ssaVal;
  std::unordered_map<std::string, Shape> ssaShape;
  std::unordered_map<std::string, PjrtDType> ssaDType;
  std::ostringstream body;
  body.imbue(std::locale::classic());
  int tmpCnt = 0;

  auto newTmp = [&](const char* pfx) -> std::string {
    return std::string("%") + pfx + "_" + std::to_string(tmpCnt++);
  };

  std::vector<std::string> argDecls;
  argDecls.reserve(result.graphInputs.size() + result.weightParams.size());
  for(size_t i = 0; i < result.graphInputs.size(); ++i) {
    const auto& gi = result.graphInputs[i];
    std::string a = "%arg" + std::to_string(i);
    ssaVal[gi.name] = a;
    ssaShape[gi.name] = gi.dims;
    ssaDType[gi.name] = PjrtDType::F32;
    argDecls.push_back(a + ": " + tensorType(gi.dims, PjrtDType::F32));
  }
  for(const auto& wp : result.weightParams) {
    const std::string& a = weightArgName.at(wp.name);
    ssaVal[wp.name] = a;
    ssaShape[wp.name] = wp.dims;
    ssaDType[wp.name] = wp.dtype;
    argDecls.push_back(a + ": " + tensorType(wp.dims, wp.dtype));
  }

  auto emitScalarConst = [&](float val, const Shape& sh, PjrtDType dt, const char* ind) -> std::string {
    std::string t = newTmp("c");
    body << ind << t << " = stablehlo.constant dense<" << fmtF32Scalar(val) << "> : " << tensorType(sh, dt) << "\n";
    return t;
  };

  auto getOperand = [&](const std::string& name, PjrtDType reqDt, const char* ind) -> std::pair<std::string, Shape> {
    auto it = ssaVal.find(name);
    if(it != ssaVal.end()) {
      const std::string& v = it->second;
      const Shape& sh = ssaShape.at(name);
      const PjrtDType dt = ssaDType.at(name);
      if(dt != reqDt) {
        std::string cv = newTmp("cvt");
        body << ind << cv << " = stablehlo.convert " << v << " : (" << tensorType(sh, dt) << ") -> " << tensorType(sh, reqDt) << "\n";
        return {cv, sh};
      }
      return {v, sh};
    }
    auto iIt = inits.find(name);
    if(iIt == inits.end() || !iIt->second.isFloat || iIt->second.f32.size() != 1)
      throw std::runtime_error("onnx2stablehlo: missing SSA operand or non-scalar inline init: " + name);
    std::string v = emitScalarConst(iIt->second.f32[0], iIt->second.dims, reqDt, ind);
    return {v, iIt->second.dims};
  };

  auto ensureBroadcast = [&](const std::string& v, const Shape& inSh, const Shape& outSh, PjrtDType dt, const char* ind) -> std::string {
    if(inSh == outSh) return v;
    std::string b = newTmp("bc");
    const size_t off = outSh.size() - inSh.size();
    std::vector<int64_t> dims;
    dims.reserve(inSh.size());
    for(size_t d = off; d < outSh.size(); ++d) dims.push_back(static_cast<int64_t>(d));
    body << ind << b << " = stablehlo.broadcast_in_dim " << v << ", dims = [" << joinInts(dims)
         << "] : (" << tensorType(inSh, dt) << ") -> " << tensorType(outSh, dt) << "\n";
    return b;
  };

  auto emitReduce = [&](
    const std::string& xv, const Shape& xsh, const std::vector<int64_t>& axes,
    int64_t keepdims, const char* kind, const char* ind
  ) -> std::pair<std::string, Shape> {
    std::unordered_set<int64_t> aset(axes.begin(), axes.end());
    Shape redSh;
    for(size_t i = 0; i < xsh.size(); ++i) {
      if(!aset.count(static_cast<int64_t>(i))) redSh.push_back(xsh[i]);
    }
    std::string initV;
    const char* redOp = "stablehlo.add";
    if(std::strcmp(kind, "max") == 0) {
      initV = newTmp("ninf");
      body << ind << initV << " = stablehlo.constant dense<0xFF800000> : tensor<f32>\n";
      redOp = "stablehlo.maximum";
    } else {
      initV = emitScalarConst(0.0f, {}, PjrtDType::F32, ind);
    }
    std::string r = newTmp("red");
    body << ind << r << " = stablehlo.reduce(" << xv << " init: " << initV << ") applies " << redOp
         << " across dimensions = [" << joinInts(axes) << "] : (" << tensorType(xsh, PjrtDType::F32)
         << ", tensor<f32>) -> " << tensorType(redSh, PjrtDType::F32) << "\n";

    std::string curV = r;
    Shape curSh = redSh;
    if(keepdims != 0) {
      Shape keptSh = xsh;
      for(int64_t a : axes) keptSh[static_cast<size_t>(a)] = 1;
      std::string rs = newTmp("rk");
      body << ind << rs << " = stablehlo.reshape " << curV << " : (" << tensorType(curSh, PjrtDType::F32)
           << ") -> " << tensorType(keptSh, PjrtDType::F32) << "\n";
      curV = rs;
      curSh = std::move(keptSh);
    }
    if(std::strcmp(kind, "mean") == 0) {
      double denom = 1.0;
      for(int64_t a : axes) denom *= static_cast<double>(xsh[static_cast<size_t>(a)]);
      std::string dc = emitScalarConst(static_cast<float>(denom), curSh, PjrtDType::F32, ind);
      std::string mv = newTmp("mean");
      body << ind << mv << " = stablehlo.divide " << curV << ", " << dc << " : " << tensorType(curSh, PjrtDType::F32) << "\n";
      curV = mv;
    }
    return {curV, curSh};
  };

  auto emitMaskedSoftmaxF32ToBf16 = [&](
    std::string scV, const Shape& scSh,
    const std::string& maskv, const Shape& masksh, const char* ind, bool postMaxBias = false
  ) -> std::string {
    const std::string tt = tensorType(scSh, PjrtDType::F32);
    std::string subV;
    if(opts.useFP16 && opts.fastSoftmax) {
      result.usedStaticAnchorSoftmax = true;
      if(!maskv.empty()) {
        std::string mb = ensureBroadcast(maskv, masksh, scSh, PjrtDType::F32, ind);
        std::string pm = newTmp("att_pm");
        body << ind << pm << " = stablehlo.add " << scV << ", " << mb << " : " << tt << "\n";
        subV = pm;
      } else {
        subV = scV;
      }
    } else {
      if(!maskv.empty() && !postMaxBias) {
        std::string mb = ensureBroadcast(maskv, masksh, scSh, PjrtDType::F32, ind);
        std::string scM = newTmp("att_m");
        body << ind << scM << " = stablehlo.add " << scV << ", " << mb << " : " << tt << "\n";
        scV = scM;
      }
      auto mx = emitReduce(scV, scSh, {3}, 1, "max", ind);
      std::string mxb = ensureBroadcast(mx.first, mx.second, scSh, PjrtDType::F32, ind);
      subV = newTmp("att_sub");
      body << ind << subV << " = stablehlo.subtract " << scV << ", " << mxb << " : " << tt << "\n";
      if(!maskv.empty() && postMaxBias) {
        std::string mb = ensureBroadcast(maskv, masksh, scSh, PjrtDType::F32, ind);
        std::string pm = newTmp("att_pm");
        body << ind << pm << " = stablehlo.add " << subV << ", " << mb << " : " << tt << "\n";
        subV = pm;
      }
    }
    std::string expV = newTmp("att_exp");
    body << ind << expV << " = stablehlo.exponential " << subV << " : " << tt << "\n";
    auto sm = emitReduce(expV, scSh, {3}, 1, "sum", ind);
    std::string smb = ensureBroadcast(sm.first, sm.second, scSh, PjrtDType::F32, ind);
    std::string prV = newTmp("att_pr"), pcV = newTmp("att_pc");
    body << ind << prV << " = stablehlo.divide " << expV << ", " << smb << " : " << tt << "\n";
    body << ind << pcV << " = stablehlo.convert " << prV << " : (" << tt << ") -> " << tensorType(scSh, PjrtDType::BF16) << "\n";
    return pcV;
  };

  auto emitHalfSwapRopeBshd = [&](
    const std::string& xV, const Shape& xSh,
    const std::string& cosTV, const Shape& cosTSh,
    const std::string& sinTV, const Shape& sinTSh, const char* ind
  ) -> std::string {
    const int64_t D = xSh[3], half = D / 2;
    const Shape hSh = {xSh[0], xSh[1], xSh[2], half};
    const std::string tFull = tensorType(xSh, PjrtDType::BF16);
    const std::string tHalf = tensorType(hSh, PjrtDType::BF16);
    std::string hi = newTmp("rh"), lo = newTmp("rl"), sw = newTmp("rsw");
    body << ind << hi << " = stablehlo.slice " << xV << " [0:" << xSh[0] << ", 0:" << xSh[1]
         << ", 0:" << xSh[2] << ", " << half << ":" << D << "] : (" << tFull << ") -> " << tHalf << "\n";
    body << ind << lo << " = stablehlo.slice " << xV << " [0:" << xSh[0] << ", 0:" << xSh[1]
         << ", 0:" << xSh[2] << ", 0:" << half << "] : (" << tFull << ") -> " << tHalf << "\n";
    body << ind << sw << " = stablehlo.concatenate " << hi << ", " << lo << ", dim = 3 : ("
         << tHalf << ", " << tHalf << ") -> " << tFull << "\n";
    std::string cbV = ensureBroadcast(cosTV, cosTSh, xSh, PjrtDType::BF16, ind);
    std::string sbV = ensureBroadcast(sinTV, sinTSh, xSh, PjrtDType::BF16, ind);
    std::string m1 = newTmp("rm1"), m2 = newTmp("rm2"), ad = newTmp("rad");
    body << ind << m1 << " = stablehlo.multiply " << xV << ", " << cbV << " : " << tFull << "\n";
    body << ind << m2 << " = stablehlo.multiply " << sw << ", " << sbV << " : " << tFull << "\n";
    body << ind << ad << " = stablehlo.add " << m1 << ", " << m2 << " : " << tFull << "\n";
    return ad;
  };

  auto emitDynSlice0 = [&](
    const std::string& src, const Shape& srcSh, const Shape& dstSh, PjrtDType dt,
    const std::string& itV, const std::string& c0V, const char* p1, const char* p2
  ) -> std::string {
    Shape s1Sh = srcSh;
    s1Sh[0] = 1;
    std::string t1 = newTmp(p1), t2 = newTmp(p2);
    body << "      " << t1 << " = stablehlo.dynamic_slice " << src << ", " << itV;
    for(size_t d = 1; d < srcSh.size(); ++d) body << ", " << c0V;
    body << ", sizes = [" << joinInts(s1Sh) << "] : (" << tensorType(srcSh, dt);
    for(size_t d = 0; d < srcSh.size(); ++d) body << ", tensor<i32>";
    body << ") -> " << tensorType(s1Sh, dt) << "\n";
    body << "      " << t2 << " = stablehlo.reshape " << t1 << " : (" << tensorType(s1Sh, dt)
         << ") -> " << tensorType(dstSh, dt) << "\n";
    return t2;
  };

  for(int idx = 0; idx < numNodes; ++idx) {
    if(attnSkipNodes.count(idx)) {
      auto eIt = attnEmitAt.find(idx);
      if(eIt != attnEmitAt.end()) {
        const AttnSubgraph& blk = eIt->second;
        auto qOp = getOperand(blk.qName, PjrtDType::BF16, "    ");
        auto kOp = getOperand(blk.kName, PjrtDType::BF16, "    ");
        auto vOp = getOperand(blk.vName, PjrtDType::BF16, "    ");
        std::string maskV;
        Shape maskSh;
        if(!blk.maskName.empty()) {
          auto mOp = getOperand(blk.maskName, PjrtDType::F32, "    ");
          maskV = mOp.first;
          maskSh = mOp.second;
        }

        std::string qCosT, qSinT, kCosT, kSinT;
        Shape qCosTSh, qSinTSh, kCosTSh, kSinTSh;
        if(blk.sinkBshd) {
          auto trRope = [&](const std::string& nm, std::string& outV, Shape& outSh) {
            auto op = getOperand(nm, PjrtDType::BF16, "    ");
            outSh = {op.second[0], op.second[2], op.second[1], op.second[3]};
            outV = newTmp("rt");
            body << "    " << outV << " = stablehlo.transpose " << op.first
                 << ", dims = [0, 2, 1, 3] : (" << tensorType(op.second, PjrtDType::BF16)
                 << ") -> " << tensorType(outSh, PjrtDType::BF16) << "\n";
          };
          if(blk.qHasRope) {
            trRope(blk.qCosName, qCosT, qCosTSh);
            trRope(blk.qSinName, qSinT, qSinTSh);
          }
          if(blk.kHasRope) {
            if(blk.qHasRope && blk.kCosName == blk.qCosName) { kCosT = qCosT; kCosTSh = qCosTSh; }
            else trRope(blk.kCosName, kCosT, kCosTSh);
            if(blk.qHasRope && blk.kSinName == blk.qSinName) { kSinT = qSinT; kSinTSh = qSinTSh; }
            else trRope(blk.kSinName, kSinT, kSinTSh);
          }
        } else if(blk.hasScale) {
          std::string scC = emitScalarConst(blk.scaleVal, qOp.second, PjrtDType::BF16, "    ");
          std::string qs = newTmp("qs");
          body << "    " << qs << " = stablehlo.multiply " << qOp.first << ", " << scC
               << " : " << tensorType(qOp.second, PjrtDType::BF16) << "\n";
          qOp.first = qs;
        }

        const int64_t Btot = blk.sinkBshd ? blk.sinkB : qOp.second[0];
        const int64_t H = blk.sinkBshd ? blk.sinkH : qOp.second[1];
        const int64_t S = blk.sinkBshd ? blk.sinkS : qOp.second[2];
        const int64_t Dqk = blk.sinkBshd ? blk.sinkDqk : qOp.second[3];
        const int64_t Dv = blk.sinkBshd ? blk.sinkDv : vOp.second[3];
        const Shape outSh = blk.sinkBshd ? Shape({Btot, S, H, Dv}) : Shape({Btot, H, S, Dv});
        // Move key-padding mask bias after reduce_max/subtract (preserves XLA dot->reduce_max fusion).
        // Safe when off-board K/V are zero-masked (score=0) and on-board scores stay well above -88.
        const bool isKeyPadMask = (maskSh.size() == 4 && maskSh[1] == 1 && maskSh[2] == 1);
        const bool usePostMax = (opts.useFP16 && zeroBiasMaskedKVBlocks.count(idx) > 0 && !maskV.empty() && isKeyPadMask);

        auto emitCore = [&](
          std::string qv, const Shape& qcSh, std::string kv, const Shape& kcSh,
          const std::string& vv, const Shape& vcSh,
          const std::string& mv, const Shape& mcSh, const char* ind
        ) -> std::string {
          const Shape scSh = {qcSh[0], H, S, S};
          std::string scV = newTmp("att_sc");
          if(blk.sinkBshd) {
            if(blk.qHasRope) qv = emitHalfSwapRopeBshd(qv, qcSh, qCosT, qCosTSh, qSinT, qSinTSh, ind);
            if(blk.hasScale) {
              std::string scC = emitScalarConst(blk.scaleVal, qcSh, PjrtDType::BF16, ind);
              std::string qs = newTmp("qs");
              body << ind << qs << " = stablehlo.multiply " << qv << ", " << scC
                   << " : " << tensorType(qcSh, PjrtDType::BF16) << "\n";
              qv = qs;
            }
            if(blk.kHasRope) kv = emitHalfSwapRopeBshd(kv, kcSh, kCosT, kCosTSh, kSinT, kSinTSh, ind);
            body << ind << scV << " = stablehlo.dot_general " << qv << ", " << kv
                 << ", batching_dims = [0, 2] x [0, 2], contracting_dims = [3] x [3] : ("
                 << tensorType(qcSh, PjrtDType::BF16) << ", " << tensorType(kcSh, PjrtDType::BF16)
                 << ") -> " << tensorType(scSh, PjrtDType::F32) << "\n";
            std::string pcV = emitMaskedSoftmaxF32ToBf16(scV, scSh, mv, mcSh, ind, usePostMax);
            const Shape oBhsd = {qcSh[0], H, S, Dv}, oBshd = {qcSh[0], S, H, Dv};
            std::string obh = newTmp("att_obh"), obs = newTmp("att_obs");
            body << ind << obh << " = stablehlo.dot_general " << pcV << ", " << vv
                 << ", batching_dims = [0, 1] x [0, 2], contracting_dims = [3] x [1] : ("
                 << tensorType(scSh, PjrtDType::BF16) << ", " << tensorType(vcSh, PjrtDType::BF16)
                 << ") -> " << tensorType(oBhsd, PjrtDType::BF16) << "\n";
            body << ind << obs << " = stablehlo.transpose " << obh << ", dims = [0, 2, 1, 3] : ("
                 << tensorType(oBhsd, PjrtDType::BF16) << ") -> " << tensorType(oBshd, PjrtDType::BF16) << "\n";
            return obs;
          }
          const int64_t ck = blk.kIsTransposed ? 2 : 3;
          body << ind << scV << " = stablehlo.dot_general " << qv << ", " << kv
               << ", batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [" << ck << "] : ("
               << tensorType(qcSh, PjrtDType::BF16) << ", " << tensorType(kcSh, PjrtDType::BF16)
               << ") -> " << tensorType(scSh, PjrtDType::F32) << "\n";
          std::string pcV = emitMaskedSoftmaxF32ToBf16(scV, scSh, mv, mcSh, ind, usePostMax);
          const Shape oSh = {qcSh[0], H, S, Dv};
          std::string outV = newTmp("att_out");
          body << ind << outV << " = stablehlo.dot_general " << pcV << ", " << vv
               << ", batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : ("
               << tensorType(scSh, PjrtDType::BF16) << ", " << tensorType(vcSh, PjrtDType::BF16)
               << ") -> " << tensorType(oSh, PjrtDType::BF16) << "\n";
          return outV;
        };

        // Adaptive VMEM chunking rule (keeps loop-local RoPE + F32 scores within 128 MiB VMEM):
        //   - TPU v6: cb = 4 for all multiples of 4 > 4 (avoids 256-lane padding spill).
        //   - Non-v6 (e.g. TPU v5e): cb = 1 (B=2), 2 (B=4/6/8), 6 (B=12); for other B > 8, cap at
        //     maxCb = 8 (Sink-BSHD or collapseMatMul2D) or 16 (fallback BHSD without collapseMatMul2D).
        const int64_t maxCb = (blk.sinkBshd || opts.collapseMatMul2D) ? 8 : 16;
        int64_t cb = 0;
        if(opts.isTpuV6 && Btot > 4 && (Btot % 4 == 0)) {
          cb = 4;
        } else if(!opts.isTpuV6 && Btot == 2) {
          cb = 1;
        } else if(!opts.isTpuV6 && (Btot == 4 || Btot == 6 || Btot == 8)) {
          cb = 2;
        } else if(!opts.isTpuV6 && Btot == 12) {
          cb = 6;
        } else if(Btot > 8) {
          const int64_t cands[5] = {maxCb, 8, 4, 2, 1};
          for(int64_t cand : cands) {
            if(cand <= maxCb && cand < Btot && (Btot % cand == 0)) { cb = cand; break; }
          }
        }
        if(cb > 0 && cb < Btot) {
          if(result.minAttnChunkSize == 0 || cb < result.minAttnChunkSize)
            result.minAttnChunkSize = static_cast<int>(cb);
          const int64_t nChunks = Btot / cb;
          const Shape qLSh = blk.sinkBshd ? Shape({nChunks, cb, S, H * Dqk}) : Shape({nChunks, cb, H, S, Dqk});
          const Shape kLSh = blk.sinkBshd ? Shape({nChunks, cb, S, H * Dqk}) : Shape({nChunks, cb, kOp.second[1], kOp.second[2], kOp.second[3]});
          const Shape vLSh = blk.sinkBshd ? Shape({nChunks, cb, S, H * Dv}) : Shape({nChunks, cb, H, S, Dv});
          const Shape qcSh = blk.sinkBshd ? Shape({cb, S, H, Dqk}) : Shape({cb, H, S, Dqk});
          const Shape kcSh = blk.sinkBshd ? Shape({cb, S, H, Dqk}) : Shape({cb, kOp.second[1], kOp.second[2], kOp.second[3]});
          const Shape vcSh = blk.sinkBshd ? Shape({cb, S, H, Dv}) : Shape({cb, H, S, Dv});
          Shape o1Sh = vLSh;
          o1Sh[0] = 1;

          std::string qL = newTmp("ql"), kL = newTmp("kl"), vL = newTmp("vl");
          body << "    " << qL << " = stablehlo.reshape " << qOp.first << " : (" << tensorType(qOp.second, PjrtDType::BF16) << ") -> " << tensorType(qLSh, PjrtDType::BF16) << "\n";
          body << "    " << kL << " = stablehlo.reshape " << kOp.first << " : (" << tensorType(kOp.second, PjrtDType::BF16) << ") -> " << tensorType(kLSh, PjrtDType::BF16) << "\n";
          body << "    " << vL << " = stablehlo.reshape " << vOp.first << " : (" << tensorType(vOp.second, PjrtDType::BF16) << ") -> " << tensorType(vLSh, PjrtDType::BF16) << "\n";

          const bool sliceMask = (!maskV.empty() && maskSh[0] == Btot);
          std::string m5;
          Shape m5Sh;
          if(sliceMask) {
            m5Sh = {nChunks, cb, maskSh[1], maskSh[2], maskSh[3]};
            m5 = newTmp("m5");
            body << "    " << m5 << " = stablehlo.reshape " << maskV << " : (" << tensorType(maskSh, PjrtDType::F32) << ") -> " << tensorType(m5Sh, PjrtDType::F32) << "\n";
          }

          std::string c0 = newTmp("w0"), c1 = newTmp("w1"), clim = newTmp("wlim");
          std::string acc0 = newTmp("wacc0"), wres = newTmp("wres"), itA = newTmp("wit"), accA = newTmp("wacc"), cmpV = newTmp("wcmp");
          body << "    " << c0 << " = stablehlo.constant dense<0> : tensor<i32>\n";
          body << "    " << c1 << " = stablehlo.constant dense<1> : tensor<i32>\n";
          body << "    " << clim << " = stablehlo.constant dense<" << nChunks << "> : tensor<i32>\n";
          body << "    " << acc0 << " = stablehlo.constant dense<0.000000000e+00> : " << tensorType(vLSh, PjrtDType::BF16) << "\n";
          body << "    " << wres << ":2 = stablehlo.while(" << itA << " = " << c0 << ", " << accA << " = " << acc0
               << ") : tensor<i32>, " << tensorType(vLSh, PjrtDType::BF16) << "\n";
          body << "    cond {\n";
          body << "      " << cmpV << " = stablehlo.compare LT, " << itA << ", " << clim << ", SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>\n";
          body << "      stablehlo.return " << cmpV << " : tensor<i1>\n";
          body << "    } do {\n";

          std::string qc = emitDynSlice0(qL, qLSh, qcSh, PjrtDType::BF16, itA, c0, "q1", "qc");
          std::string kc = emitDynSlice0(kL, kLSh, kcSh, PjrtDType::BF16, itA, c0, "k1", "kc");
          std::string vc = emitDynSlice0(vL, vLSh, vcSh, PjrtDType::BF16, itA, c0, "v1", "vc");
          std::string mc = maskV;
          Shape mcSh = maskSh;
          if(sliceMask) {
            mcSh = {cb, maskSh[1], maskSh[2], maskSh[3]};
            mc = emitDynSlice0(m5, m5Sh, mcSh, PjrtDType::F32, itA, c0, "m1", "mc");
          }

          std::string ocV = emitCore(qc, qcSh, kc, kcSh, vc, vcSh, mc, mcSh, "      ");
          std::string o1 = newTmp("o1"), accN = newTmp("waccn"), itN = newTmp("witn");
          body << "      " << o1 << " = stablehlo.reshape " << ocV << " : (" << tensorType(vcSh, PjrtDType::BF16) << ") -> " << tensorType(o1Sh, PjrtDType::BF16) << "\n";
          body << "      " << accN << " = stablehlo.dynamic_update_slice " << accA << ", " << o1 << ", " << itA;
          for(size_t d = 1; d < vLSh.size(); ++d) body << ", " << c0;
          body << " : (" << tensorType(vLSh, PjrtDType::BF16) << ", " << tensorType(o1Sh, PjrtDType::BF16);
          for(size_t d = 0; d < vLSh.size(); ++d) body << ", tensor<i32>";
          body << ") -> " << tensorType(vLSh, PjrtDType::BF16) << "\n";
          body << "      " << itN << " = stablehlo.add " << itA << ", " << c1 << " : tensor<i32>\n";
          body << "      stablehlo.return " << itN << ", " << accN << " : tensor<i32>, " << tensorType(vLSh, PjrtDType::BF16) << "\n";
          body << "    }\n";

          std::string ofin = newTmp("att_fin");
          body << "    " << ofin << " = stablehlo.reshape " << wres << "#1 : (" << tensorType(vLSh, PjrtDType::BF16) << ") -> " << tensorType(outSh, PjrtDType::BF16) << "\n";
          ssaVal[blk.outName] = ofin;
        } else {
          std::string qv = qOp.first, kv = kOp.first, vv = vOp.first;
          Shape qcSh = qOp.second, kcSh = kOp.second, vcSh = vOp.second;
          if(blk.sinkBshd) {
            qcSh = {Btot, S, H, Dqk}; kcSh = {Btot, S, H, Dqk}; vcSh = {Btot, S, H, Dv};
            qv = newTmp("qc"); kv = newTmp("kc"); vv = newTmp("vc");
            body << "    " << qv << " = stablehlo.reshape " << qOp.first << " : (" << tensorType(qOp.second, PjrtDType::BF16) << ") -> " << tensorType(qcSh, PjrtDType::BF16) << "\n";
            body << "    " << kv << " = stablehlo.reshape " << kOp.first << " : (" << tensorType(kOp.second, PjrtDType::BF16) << ") -> " << tensorType(kcSh, PjrtDType::BF16) << "\n";
            body << "    " << vv << " = stablehlo.reshape " << vOp.first << " : (" << tensorType(vOp.second, PjrtDType::BF16) << ") -> " << tensorType(vcSh, PjrtDType::BF16) << "\n";
          }
          ssaVal[blk.outName] = emitCore(qv, qcSh, kv, kcSh, vv, vcSh, maskV, maskSh, "    ");
        }
        ssaShape[blk.outName] = outSh;
        ssaDType[blk.outName] = PjrtDType::BF16;
      }
      continue;
    }

    const auto& node = nodes[static_cast<size_t>(idx)];
    const std::string& outName = node.output(0);
    auto bpIt = pass2BypassNode.find(idx);
    if(bpIt != pass2BypassNode.end()) {
      const std::string& srcName = bpIt->second;
      ssaVal[outName] = ssaVal.at(srcName);
      ssaShape[outName] = ssaShape.at(srcName);
      ssaDType[outName] = ssaDType.at(srcName);
      continue;
    }
    const std::string& op = node.op_type();
    const PjrtDType cd = nodeComputeDType[static_cast<size_t>(idx)];
    const PjrtDType od = nodeOutDType[static_cast<size_t>(idx)];

    if(op == "Conv") {
      auto xOp = getOperand(node.input(0), cd, "    ");
      auto wOp = getOperand(node.input(1), cd, "    ");
      std::vector<int64_t> st, dl, pd;
      int64_t grp = 1;
      Shape osh;
      computeConvParams(node, xOp.second, wOp.second, st, dl, pd, grp, osh);
      // On non-v6 TPUs (e.g. TPU v5e), HIGHEST precision on large-batch (B >= 96) BF16 Conv avoids
      // an XLA/libtpu lowering cliff on ResNet/HumanSL while leaving transformers unaffected.
      const bool useHighestConvPrec =
        (cd == PjrtDType::F32) || (!opts.isTpuV6 && !xOp.second.empty() && xOp.second[0] >= 96);
      const char* prec = useHighestConvPrec
        ? ", precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]"
        : "";
      std::string cv = newTmp("conv");
      body << "    " << cv << " = stablehlo.convolution(" << xOp.first << ", " << wOp.first
           << ") dim_numbers = [b, f, 0, 1]x[o, i, 0, 1]->[b, f, 0, 1], "
           << "window = {stride = [" << st[0] << ", " << st[1] << "], pad = [[" << pd[0] << ", " << pd[2]
           << "], [" << pd[1] << ", " << pd[3] << "]], rhs_dilate = [" << dl[0] << ", " << dl[1] << "]} "
           << "{batch_group_count = 1 : i64, feature_group_count = " << grp << " : i64" << prec << "} : ("
           << tensorType(xOp.second, cd) << ", " << tensorType(wOp.second, cd) << ") -> " << tensorType(osh, od) << "\n";
      if(node.input_size() >= 3 && !node.input(2).empty()) {
        auto bOp = getOperand(node.input(2), od, "    ");
        std::string bbc = newTmp("cbias");
        std::string cv2 = newTmp("cadd");
        body << "    " << bbc << " = stablehlo.broadcast_in_dim " << bOp.first << ", dims = [1] : ("
             << tensorType(bOp.second, od) << ") -> " << tensorType(osh, od) << "\n";
        body << "    " << cv2 << " = stablehlo.add " << cv << ", " << bbc << " : " << tensorType(osh, od) << "\n";
        cv = cv2;
      }
      ssaVal[outName] = cv;
      ssaShape[outName] = std::move(osh);
      ssaDType[outName] = od;
    } else if(op == "MatMul") {
      auto aOp = getOperand(node.input(0), cd, "    ");
      auto bOp = getOperand(node.input(1), cd, "    ");
      const size_t ra = aOp.second.size(), rb = bOp.second.size();
      const char* prec = (cd == PjrtDType::F32) ? ", precision = [HIGHEST, HIGHEST]" : "";
      if(rb == 2 && ra >= 2) {
        const bool isWTrans = (transposedWeights.count(node.input(1)) > 0);
        const int64_t outDim = isWTrans ? bOp.second[0] : bOp.second[1];
        Shape osh(aOp.second.begin(), aOp.second.end() - 1);
        osh.push_back(outDim);
        std::string dv;
        if(opts.collapseMatMul2D && ra >= 3 && cd == PjrtDType::BF16) {
          int64_t M = 1;
          for(size_t i = 0; i + 1 < ra; ++i) M *= aOp.second[i];
          const Shape sh2In = {M, aOp.second.back()};
          const Shape sh2Out = {M, outDim};
          std::string a2 = newTmp("m2a"), d2 = newTmp("m2d");
          dv = newTmp("m2o");
          body << "    " << a2 << " = stablehlo.reshape " << aOp.first << " : (" << tensorType(aOp.second, cd) << ") -> " << tensorType(sh2In, cd) << "\n";
          body << "    " << d2 << " = stablehlo.dot_general " << a2 << ", " << bOp.first
               << ", contracting_dims = [1] x [" << (isWTrans ? 1 : 0) << "] : (" << tensorType(sh2In, cd) << ", " << tensorType(bOp.second, cd)
               << ") -> " << tensorType(sh2Out, od) << "\n";
          body << "    " << dv << " = stablehlo.reshape " << d2 << " : (" << tensorType(sh2Out, od) << ") -> " << tensorType(osh, od) << "\n";
        } else {
          dv = newTmp("dot");
          body << "    " << dv << " = stablehlo.dot_general " << aOp.first << ", " << bOp.first
               << ", contracting_dims = [" << (ra - 1) << "] x [" << (isWTrans ? 1 : 0) << "]" << prec << " : ("
               << tensorType(aOp.second, cd) << ", " << tensorType(bOp.second, cd) << ") -> " << tensorType(osh, od) << "\n";
        }
        ssaVal[outName] = dv;
        ssaShape[outName] = std::move(osh);
        ssaDType[outName] = od;
      } else {
        // Generalized batched MatMul for any ra >= 2, rb >= 2 (including heterogeneous ranks)
        const size_t r = std::max(ra, rb);
        std::string av = aOp.first, bv = bOp.first;
        Shape ash = aOp.second, bsh = bOp.second;
        if(ra < r) {
          Shape padA(r - ra, 1);
          padA.insert(padA.end(), ash.begin(), ash.end());
          std::string raV = newTmp("mra");
          body << "    " << raV << " = stablehlo.reshape " << av << " : (" << tensorType(ash, cd) << ") -> " << tensorType(padA, cd) << "\n";
          av = raV;
          ash = std::move(padA);
        }
        if(rb < r) {
          Shape padB(r - rb, 1);
          padB.insert(padB.end(), bsh.begin(), bsh.end());
          std::string rbV = newTmp("mrb");
          body << "    " << rbV << " = stablehlo.reshape " << bv << " : (" << tensorType(bsh, cd) << ") -> " << tensorType(padB, cd) << "\n";
          bv = rbV;
          bsh = std::move(padB);
        }
        Shape leadA(ash.begin(), ash.end() - 2);
        Shape leadB(bsh.begin(), bsh.end() - 2);
        Shape bdims = broadcastShape(leadA, leadB);
        Shape targetA = bdims; targetA.push_back(ash[r - 2]); targetA.push_back(ash[r - 1]);
        Shape targetB = bdims; targetB.push_back(bsh[r - 2]); targetB.push_back(bsh[r - 1]);
        av = ensureBroadcast(av, ash, targetA, cd, "    ");
        bv = ensureBroadcast(bv, bsh, targetB, cd, "    ");
        Shape osh = bdims; osh.push_back(targetA[r - 2]); osh.push_back(targetB[r - 1]);

        std::vector<int64_t> bidx;
        for(size_t i = 0; i + 2 < r; ++i) bidx.push_back(static_cast<int64_t>(i));
        std::string bstr = joinInts(bidx);
        std::string dv = newTmp("dot");
        body << "    " << dv << " = stablehlo.dot_general " << av << ", " << bv
             << ", batching_dims = [" << bstr << "] x [" << bstr << "], contracting_dims = ["
             << (r - 1) << "] x [" << (r - 2) << "]" << prec << " : ("
             << tensorType(targetA, cd) << ", " << tensorType(targetB, cd) << ") -> " << tensorType(osh, od) << "\n";
        ssaVal[outName] = dv;
        ssaShape[outName] = std::move(osh);
        ssaDType[outName] = od;
      }
    } else if(op == "Add" || op == "Mul" || op == "Div" || op == "Pow") {
      auto aOp = getOperand(node.input(0), cd, "    ");
      auto pIt = inits.find(node.input(1));
      if(op == "Pow" && pIt != inits.end() && pIt->second.isFloat && pIt->second.f32.size() == 1 && pIt->second.f32[0] == 2.0f) {
        std::string ov = newTmp("sq");
        body << "    " << ov << " = stablehlo.multiply " << aOp.first << ", " << aOp.first << " : " << tensorType(aOp.second, cd) << "\n";
        ssaVal[outName] = ov;
        ssaShape[outName] = aOp.second;
        ssaDType[outName] = od;
      } else {
        auto bOp = getOperand(node.input(1), cd, "    ");
        Shape osh = broadcastShape(aOp.second, bOp.second);
        std::string av = ensureBroadcast(aOp.first, aOp.second, osh, cd, "    ");
        std::string bv = ensureBroadcast(bOp.first, bOp.second, osh, cd, "    ");
        const char* shloOp = (op == "Add") ? "stablehlo.add"
                           : (op == "Mul") ? "stablehlo.multiply"
                           : (op == "Div") ? (rsqrtDivNodes.count(idx) ? "stablehlo.multiply" : "stablehlo.divide")
                                           : "stablehlo.power";
        std::string ov = newTmp("ew");
        body << "    " << ov << " = " << shloOp << " " << av << ", " << bv << " : " << tensorType(osh, cd) << "\n";
        ssaVal[outName] = ov;
        ssaShape[outName] = std::move(osh);
        ssaDType[outName] = od;
      }
    } else if(op == "Sqrt") {
      auto xOp = getOperand(node.input(0), cd, "    ");
      const bool useRsqrt = rsqrtSqrtNodes.count(idx) > 0;
      std::string ov = newTmp(useRsqrt ? "rsqrt" : "sqrt");
      body << "    " << ov << " = " << (useRsqrt ? "stablehlo.rsqrt " : "stablehlo.sqrt ") << xOp.first << " : " << tensorType(xOp.second, cd) << "\n";
      ssaVal[outName] = ov;
      ssaShape[outName] = xOp.second;
      ssaDType[outName] = od;
    } else if(op == "Relu") {
      auto xOp = getOperand(node.input(0), cd, "    ");
      std::string zv = emitScalarConst(0.0f, xOp.second, cd, "    ");
      std::string ov = newTmp("relu");
      body << "    " << ov << " = stablehlo.maximum " << xOp.first << ", " << zv << " : " << tensorType(xOp.second, cd) << "\n";
      ssaVal[outName] = ov;
      ssaShape[outName] = xOp.second;
      ssaDType[outName] = od;
    } else if(op == "Sigmoid") {
      auto xOp = getOperand(node.input(0), cd, "    ");
      std::string ov = newTmp("sig");
      body << "    " << ov << " = stablehlo.logistic " << xOp.first << " : " << tensorType(xOp.second, cd) << "\n";
      ssaVal[outName] = ov;
      ssaShape[outName] = xOp.second;
      ssaDType[outName] = od;
    } else if(op == "Tanh") {
      auto xOp = getOperand(node.input(0), cd, "    ");
      std::string ov = newTmp("tanh");
      body << "    " << ov << " = stablehlo.tanh " << xOp.first << " : " << tensorType(xOp.second, cd) << "\n";
      ssaVal[outName] = ov;
      ssaShape[outName] = xOp.second;
      ssaDType[outName] = od;
    } else if(op == "Softplus") {
      auto xOp = getOperand(node.input(0), cd, "    ");
      const std::string tt = tensorType(xOp.second, cd);
      std::string a1 = newTmp("sp1"), a2 = newTmp("sp2"), a3 = newTmp("sp3"), a4 = newTmp("sp4");
      std::string z0 = emitScalarConst(0.0f, xOp.second, cd, "    ");
      std::string a5 = newTmp("sp5"), ov = newTmp("sp");
      body << "    " << a1 << " = stablehlo.abs " << xOp.first << " : " << tt << "\n";
      body << "    " << a2 << " = stablehlo.negate " << a1 << " : " << tt << "\n";
      body << "    " << a3 << " = stablehlo.exponential " << a2 << " : " << tt << "\n";
      body << "    " << a4 << " = stablehlo.log_plus_one " << a3 << " : " << tt << "\n";
      body << "    " << a5 << " = stablehlo.maximum " << xOp.first << ", " << z0 << " : " << tt << "\n";
      body << "    " << ov << " = stablehlo.add " << a4 << ", " << a5 << " : " << tt << "\n";
      ssaVal[outName] = ov;
      ssaShape[outName] = xOp.second;
      ssaDType[outName] = od;
    } else if(op == "Identity") {
      auto xOp = getOperand(node.input(0), cd, "    ");
      ssaVal[outName] = xOp.first;
      ssaShape[outName] = xOp.second;
      ssaDType[outName] = od;
    } else if(isReduceOp(op)) {
      auto xOp = getOperand(node.input(0), PjrtDType::F32, "    ");
      bool noop = false;
      auto axes = getReduceAxes(node, xOp.second, inits, noop);
      if(noop) {
        ssaVal[outName] = xOp.first;
        ssaShape[outName] = xOp.second;
        ssaDType[outName] = PjrtDType::F32;
      } else {
        const char* kind = (op == "ReduceSum") ? "sum" : (op == "ReduceMean" ? "mean" : "max");
        auto res = emitReduce(xOp.first, xOp.second, axes, getAttrInt(node, "keepdims", 1), kind, "    ");
        ssaVal[outName] = res.first;
        ssaShape[outName] = std::move(res.second);
        ssaDType[outName] = PjrtDType::F32;
      }
    } else if(op == "Softmax") {
      auto xOp = getOperand(node.input(0), PjrtDType::F32, "    ");
      int64_t axis = getAttrInt(node, "axis", -1);
      if(axis < 0) axis += static_cast<int64_t>(xOp.second.size());
      auto mv = emitReduce(xOp.first, xOp.second, {axis}, 1, "max", "    ");
      std::string mvb = ensureBroadcast(mv.first, mv.second, xOp.second, PjrtDType::F32, "    ");
      const std::string tt = tensorType(xOp.second, PjrtDType::F32);
      std::string shV = newTmp("sm1"), exV = newTmp("sm2");
      body << "    " << shV << " = stablehlo.subtract " << xOp.first << ", " << mvb << " : " << tt << "\n";
      body << "    " << exV << " = stablehlo.exponential " << shV << " : " << tt << "\n";
      auto sv = emitReduce(exV, xOp.second, {axis}, 1, "sum", "    ");
      std::string svb = ensureBroadcast(sv.first, sv.second, xOp.second, PjrtDType::F32, "    ");
      std::string ov = newTmp("sm");
      body << "    " << ov << " = stablehlo.divide " << exV << ", " << svb << " : " << tt << "\n";
      ssaVal[outName] = ov;
      ssaShape[outName] = xOp.second;
      ssaDType[outName] = PjrtDType::F32;
    } else if(op == "Reshape") {
      auto xOp = getOperand(node.input(0), cd, "    ");
      const Shape osh = computeReshapeShape(xOp.second, inits.at(node.input(1)).i64);
      std::string ov = xOp.first;
      if(osh != xOp.second) {
        ov = newTmp("rs");
        body << "    " << ov << " = stablehlo.reshape " << xOp.first << " : (" << tensorType(xOp.second, cd)
             << ") -> " << tensorType(osh, cd) << "\n";
      }
      ssaVal[outName] = ov;
      ssaShape[outName] = osh;
      ssaDType[outName] = od;
    } else if(op == "Transpose") {
      auto xOp = getOperand(node.input(0), cd, "    ");
      std::vector<int64_t> defPerm(xOp.second.size());
      for(size_t i = 0; i < xOp.second.size(); ++i) defPerm[i] = static_cast<int64_t>(xOp.second.size() - 1 - i);
      auto perm = getAttrInts(node, "perm", defPerm);
      Shape osh(perm.size());
      for(size_t i = 0; i < perm.size(); ++i) osh[i] = xOp.second[static_cast<size_t>(perm[i])];
      std::string ov = newTmp("tr");
      body << "    " << ov << " = stablehlo.transpose " << xOp.first << ", dims = [" << joinInts(perm) << "] : ("
           << tensorType(xOp.second, cd) << ") -> " << tensorType(osh, cd) << "\n";
      ssaVal[outName] = ov;
      ssaShape[outName] = std::move(osh);
      ssaDType[outName] = od;
    } else if(op == "Concat") {
      std::vector<std::string> vals;
      std::vector<Shape> shs;
      for(int j = 0; j < node.input_size(); ++j) {
        auto opJ = getOperand(node.input(j), cd, "    ");
        vals.push_back(opJ.first);
        shs.push_back(opJ.second);
      }
      int64_t axis = getAttrInt(node, "axis", 0);
      if(axis < 0) axis += static_cast<int64_t>(shs[0].size());
      Shape osh = shs[0];
      int64_t sumD = 0;
      for(const auto& s : shs) sumD += s[static_cast<size_t>(axis)];
      osh[static_cast<size_t>(axis)] = sumD;
      std::string ov = newTmp("cat");
      body << "    " << ov << " = stablehlo.concatenate ";
      for(size_t j = 0; j < vals.size(); ++j) {
        if(j > 0) body << ", ";
        body << vals[j];
      }
      body << ", dim = " << axis << " : (";
      for(size_t j = 0; j < shs.size(); ++j) {
        if(j > 0) body << ", ";
        body << tensorType(shs[j], cd);
      }
      body << ") -> " << tensorType(osh, cd) << "\n";
      ssaVal[outName] = ov;
      ssaShape[outName] = std::move(osh);
      ssaDType[outName] = od;
    } else if(op == "Gather") {
      auto xOp = getOperand(node.input(0), cd, "    ");
      const Shape& xsh = xOp.second;
      const int64_t rank = static_cast<int64_t>(xsh.size());
      int64_t axis = getAttrInt(node, "axis", 0);
      if(axis < 0) axis += rank;
      const ParsedInit& idxInit = inits.at(node.input(1));
      const auto& idxArr = idxInit.i64;
      const int64_t D = xsh[static_cast<size_t>(axis)];

      bool isRopeSwap = (idxInit.dims.size() == 1 && static_cast<int64_t>(idxArr.size()) == D && (D % 2 == 0));
      if(isRopeSwap) {
        for(int64_t p = 0; p < D / 2; ++p) {
          if(idxArr[static_cast<size_t>(2 * p)] != 2 * p + 1 || idxArr[static_cast<size_t>(2 * p + 1)] != 2 * p) {
            isRopeSwap = false;
            break;
          }
        }
      }
      bool isGqaRep = (idxInit.dims.size() == 1 && static_cast<int64_t>(idxArr.size()) >= D && (static_cast<int64_t>(idxArr.size()) % D == 0));
      if(isGqaRep) {
        const int64_t nRep = static_cast<int64_t>(idxArr.size()) / D;
        for(int64_t h = 0; h < static_cast<int64_t>(idxArr.size()); ++h) {
          if(idxArr[static_cast<size_t>(h)] != h / nRep) {
            isGqaRep = false;
            break;
          }
        }
      }

      if(isRopeSwap) {
        Shape shSplit;
        for(int64_t i = 0; i < axis; ++i) shSplit.push_back(xsh[static_cast<size_t>(i)]);
        shSplit.push_back(D / 2);
        shSplit.push_back(2);
        for(int64_t i = axis + 1; i < rank; ++i) shSplit.push_back(xsh[static_cast<size_t>(i)]);
        std::string r0 = newTmp("rp0"), r1 = newTmp("rp1"), ov = newTmp("rp2");
        body << "    " << r0 << " = stablehlo.reshape " << xOp.first << " : (" << tensorType(xsh, cd) << ") -> " << tensorType(shSplit, cd) << "\n";
        body << "    " << r1 << " = stablehlo.reverse " << r0 << ", dims = [" << (axis + 1) << "] : " << tensorType(shSplit, cd) << "\n";
        body << "    " << ov << " = stablehlo.reshape " << r1 << " : (" << tensorType(shSplit, cd) << ") -> " << tensorType(xsh, cd) << "\n";
        ssaVal[outName] = ov;
        ssaShape[outName] = xsh;
        ssaDType[outName] = od;
      } else if(idxInit.dims.size() == 1 && isHalfSwapIndices(idxArr, D)) {
        const int64_t half = D / 2;
        Shape shHalf = xsh;
        shHalf[static_cast<size_t>(axis)] = half;
        auto emitHalfSlice = [&](int64_t s0, int64_t s1) -> std::string {
          std::string sv = newTmp("hs");
          body << "    " << sv << " = stablehlo.slice " << xOp.first << " [";
          for(int64_t i = 0; i < rank; ++i) {
            if(i > 0) body << ", ";
            if(i == axis) body << s0 << ":" << s1;
            else body << "0:" << xsh[static_cast<size_t>(i)];
          }
          body << "] : (" << tensorType(xsh, cd) << ") -> " << tensorType(shHalf, cd) << "\n";
          return sv;
        };
        std::string hiV = emitHalfSlice(half, D);
        std::string loV = emitHalfSlice(0, half);
        std::string ov = newTmp("hsw");
        body << "    " << ov << " = stablehlo.concatenate " << hiV << ", " << loV << ", dim = " << axis
             << " : (" << tensorType(shHalf, cd) << ", " << tensorType(shHalf, cd) << ") -> " << tensorType(xsh, cd) << "\n";
        ssaVal[outName] = ov;
        ssaShape[outName] = xsh;
        ssaDType[outName] = od;
      } else if(isGqaRep) {
        const int64_t L = static_cast<int64_t>(idxArr.size());
        const int64_t nRep = L / D;
        Shape shIns, shRep, osh;
        for(int64_t i = 0; i <= axis; ++i) { shIns.push_back(xsh[static_cast<size_t>(i)]); shRep.push_back(xsh[static_cast<size_t>(i)]); }
        shIns.push_back(1);
        shRep.push_back(nRep);
        for(int64_t i = axis + 1; i < rank; ++i) { shIns.push_back(xsh[static_cast<size_t>(i)]); shRep.push_back(xsh[static_cast<size_t>(i)]); }
        osh = xsh;
        osh[static_cast<size_t>(axis)] = L;
        std::vector<int64_t> bdims(static_cast<size_t>(rank + 1));
        for(int64_t i = 0; i <= rank; ++i) bdims[static_cast<size_t>(i)] = i;
        std::string r0 = newTmp("gq0"), r1 = newTmp("gq1"), ov = newTmp("gq2");
        body << "    " << r0 << " = stablehlo.reshape " << xOp.first << " : (" << tensorType(xsh, cd) << ") -> " << tensorType(shIns, cd) << "\n";
        body << "    " << r1 << " = stablehlo.broadcast_in_dim " << r0 << ", dims = [" << joinInts(bdims) << "] : ("
             << tensorType(shIns, cd) << ") -> " << tensorType(shRep, cd) << "\n";
        body << "    " << ov << " = stablehlo.reshape " << r1 << " : (" << tensorType(shRep, cd) << ") -> " << tensorType(osh, cd) << "\n";
        ssaVal[outName] = ov;
        ssaShape[outName] = std::move(osh);
        ssaDType[outName] = od;
      } else {
        // General fallback via stablehlo.gather for any constant indices
        const int64_t L = static_cast<int64_t>(idxArr.size());
        std::string idxV = newTmp("gidx");
        body << "    " << idxV << " = stablehlo.constant dense<[";
        for(size_t i = 0; i < idxArr.size(); ++i) {
          if(i > 0) body << ", ";
          int64_t v = idxArr[i];
          if(v < 0) v += D;
          body << "[" << v << "]";
        }
        body << "]> : tensor<" << L << "x1xi32>\n";

        Shape gOutSh;
        std::vector<int64_t> offsetDims;
        Shape sliceSizes = xsh;
        sliceSizes[static_cast<size_t>(axis)] = 1;
        for(int64_t i = 0; i < rank; ++i) {
          if(i == axis) {
            gOutSh.push_back(L);
          } else {
            gOutSh.push_back(xsh[static_cast<size_t>(i)]);
            offsetDims.push_back(i);
          }
        }
        std::string gv = newTmp("gath");
        body << "    " << gv << " = \"stablehlo.gather\"(" << xOp.first << ", " << idxV << ") "
             << "{dimension_numbers = #stablehlo.gather<offset_dims = [" << joinInts(offsetDims)
             << "], collapsed_slice_dims = [" << axis << "], start_index_map = [" << axis
             << "], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: "
             << joinInts(sliceSizes) << ">} : (" << tensorType(xsh, cd) << ", tensor<" << L
             << "x1xi32>) -> " << tensorType(gOutSh, cd) << "\n";

        Shape finalSh;
        for(int64_t i = 0; i < axis; ++i) finalSh.push_back(xsh[static_cast<size_t>(i)]);
        for(int64_t d : idxInit.dims) finalSh.push_back(d);
        for(int64_t i = axis + 1; i < rank; ++i) finalSh.push_back(xsh[static_cast<size_t>(i)]);
        std::string ov = gv;
        if(finalSh != gOutSh) {
          ov = newTmp("grs");
          body << "    " << ov << " = stablehlo.reshape " << gv << " : (" << tensorType(gOutSh, cd) << ") -> " << tensorType(finalSh, cd) << "\n";
        }
        ssaVal[outName] = ov;
        ssaShape[outName] = std::move(finalSh);
        ssaDType[outName] = od;
      }
    } else {
      throw std::runtime_error("onnx2stablehlo: unsupported ONNX op_type: " + op);
    }
  }

  // Emit graph outputs (always F32 raw logits)
  std::vector<std::string> outVals;
  std::vector<std::string> outTypes;
  for(int i = 0; i < graph.output_size(); ++i) {
    const std::string& oname = graph.output(i).name();
    auto oOp = getOperand(oname, PjrtDType::F32, "    ");
    outVals.push_back(oOp.first);
    outTypes.push_back(tensorType(oOp.second, PjrtDType::F32));
    result.graphOutputs.push_back({oname, oOp.second, PjrtDType::F32});
  }

  body << "    return ";
  for(size_t i = 0; i < outVals.size(); ++i) {
    if(i > 0) body << ", ";
    body << outVals[i];
  }
  body << " : ";
  for(size_t i = 0; i < outTypes.size(); ++i) {
    if(i > 0) body << ", ";
    body << outTypes[i];
  }
  body << "\n";

  // Assemble complete StableHLO MLIR module
  std::ostringstream full;
  full.imbue(std::locale::classic());
  full << "module @katago_pjrt {\n"
       << "  func.func public @main(";
  for(size_t i = 0; i < argDecls.size(); ++i) {
    if(i > 0) full << ", ";
    full << argDecls[i];
  }
  full << ") -> ";
  if(outTypes.size() == 1) {
    full << outTypes[0];
  } else {
    full << "(";
    for(size_t i = 0; i < outTypes.size(); ++i) {
      if(i > 0) full << ", ";
      full << outTypes[i];
    }
    full << ")";
  }
  full << " {\n" << body.str() << "  }\n}\n";
  result.mlirText = full.str();
  return result;
}

}  // namespace NeuralNet
