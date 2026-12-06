#include "onnx2stablehlo_text.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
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
};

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

  // Build consumer/producer maps
  std::unordered_set<std::string> origConsumed;
  std::unordered_map<std::string, std::vector<int>> consumersOf;
  std::unordered_map<std::string, int> producerOf;
  for(int idx = 0; idx < graph.node_size(); ++idx) {
    const auto& node = graph.node(idx);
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
  // Pass 1: 5 Pure Semantic Dtype Rules (zero-metadata f32 Sqrt->Div guard)
  // =========================================================================
  std::unordered_map<std::string, PjrtDType> tensorDType;
  for(const auto& gi : result.graphInputs) {
    tensorDType[gi.name] = PjrtDType::F32;
  }

  std::unordered_set<std::string> f32SqrtOutputs;
  std::unordered_set<std::string> initNeedsF32;
  std::vector<PjrtDType> nodeComputeDType(static_cast<size_t>(graph.node_size()), PjrtDType::F32);
  std::vector<PjrtDType> nodeOutDType(static_cast<size_t>(graph.node_size()), PjrtDType::F32);

  for(int idx = 0; idx < graph.node_size(); ++idx) {
    const auto& node = graph.node(idx);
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
    } else if(isReduceOp(op) || op == "Softmax" || fp32Whitelist.count(node.name()) || (node.output_size() > 0 && fp32Whitelist.count(node.output(0))) || ((op == "Pow" || (op == "Mul" && inps.size() >= 2 && inps[0] == inps[1])) && node.output_size() > 0 && [&]() { auto it = consumersOf.find(node.output(0)); if(it == consumersOf.end()) return false; for(int ci : it->second) { if(isReduceOp(graph.node(ci).op_type())) return true; } return false; }())) {
      cd = PjrtDType::F32;
      od = PjrtDType::F32;
    } else if(op == "Div" && inps.size() >= 2 && f32SqrtOutputs.count(inps[1])) {
      cd = PjrtDType::F32;
      od = PjrtDType::F32;
    } else if(isDataMoveOp(op)) {
      cd = inps.empty() ? PjrtDType::BF16 : getTdt(inps[0]);
      od = cd;
    } else if(isElementwiseInheritOp(op)) {
      bool allF32 = !nonInitInps.empty();
      for(const auto& x : nonInitInps) {
        if(getTdt(x) != PjrtDType::F32) {
          allF32 = false;
          break;
        }
      }
      cd = allF32 ? PjrtDType::F32 : PjrtDType::BF16;
      od = cd;
    } else if(isActivationOp(op) && nonInitInps.size() == 1 && getTdt(nonInitInps[0]) == PjrtDType::F32) {
      cd = PjrtDType::F32;
      od = PjrtDType::F32;
    } else {
      cd = PjrtDType::BF16;
      od = PjrtDType::BF16;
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

  // =========================================================================
  // Pass 1.5: Static Shape Inference (enables exact 4D/GQA guards in Pass 2)
  // =========================================================================
  auto getShape = [&](const std::string& nm) -> const Shape& {
    auto it = inferredShape.find(nm);
    if(it == inferredShape.end())
      throw std::runtime_error("onnx2stablehlo: missing shape for tensor " + nm);
    return it->second;
  };

  for(int idx = 0; idx < graph.node_size(); ++idx) {
    const auto& node = graph.node(idx);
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
    for(int smIdx = 0; smIdx < graph.node_size(); ++smIdx) {
      const auto& smNode = graph.node(smIdx);
      if(smNode.op_type() != "Softmax") continue;
      const int64_t smAxis = getAttrInt(smNode, "axis", -1);
      if(smAxis != 3 && smAxis != -1) continue;

      const std::string& smOut = smNode.output(0);
      auto cIt = consumersOf.find(smOut);
      if(cIt == consumersOf.end() || cIt->second.size() != 1) continue;
      const int pvIdx = cIt->second[0];
      const auto& pvNode = graph.node(pvIdx);
      if(pvNode.op_type() != "MatMul" || pvNode.input(0) != smOut) continue;

      std::string vName = pvNode.input(1);
      std::string curT = smNode.input(0);
      std::vector<int> subNodes = {smIdx, pvIdx};
      std::string maskName;
      bool hasScale = false;
      float scaleVal = 1.0f;

      // Optional Add(scores, maskBias)
      auto pIt = producerOf.find(curT);
      if(pIt != producerOf.end() && graph.node(pIt->second).op_type() == "Add" && consumersOf[curT].size() == 1) {
        const auto& addN = graph.node(pIt->second);
        const std::string& a0 = addN.input(0);
        const std::string& a1 = addN.input(1);
        auto p0 = producerOf.find(a0);
        auto p1 = producerOf.find(a1);
        if(p0 != producerOf.end() && (graph.node(p0->second).op_type() == "Mul" || graph.node(p0->second).op_type() == "MatMul")) {
          subNodes.push_back(pIt->second);
          curT = a0;
          maskName = a1;
        } else if(p1 != producerOf.end() && (graph.node(p1->second).op_type() == "Mul" || graph.node(p1->second).op_type() == "MatMul")) {
          subNodes.push_back(pIt->second);
          curT = a1;
          maskName = a0;
        }
      }

      // Optional Mul(scores, scalar)
      pIt = producerOf.find(curT);
      if(pIt != producerOf.end() && graph.node(pIt->second).op_type() == "Mul" && consumersOf[curT].size() == 1) {
        const auto& mulN = graph.node(pIt->second);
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
      if(pIt == producerOf.end() || graph.node(pIt->second).op_type() != "MatMul" || consumersOf[curT].size() != 1)
        continue;
      const int qkIdx = pIt->second;
      if(nodeComputeDType[static_cast<size_t>(qkIdx)] == PjrtDType::F32 ||
         nodeComputeDType[static_cast<size_t>(pvIdx)] == PjrtDType::F32)
        continue;
      const auto& qkNode = graph.node(qkIdx);
      subNodes.push_back(qkIdx);
      std::string qName = qkNode.input(0);
      std::string kName = qkNode.input(1);
      bool kIsTransposed = true;

      // Absorb K^T Transpose(0,1,3,2) if single consumer
      auto ktIt = producerOf.find(kName);
      if(ktIt != producerOf.end() && graph.node(ktIt->second).op_type() == "Transpose" && consumersOf[kName].size() == 1) {
        auto perm = getAttrInts(graph.node(ktIt->second), "perm", {});
        if(perm == std::vector<int64_t>({0, 1, 3, 2})) {
          subNodes.push_back(ktIt->second);
          kName = graph.node(ktIt->second).input(0);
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

      // Ensure no overlap with previously matched subgraph
      bool overlap = false;
      for(int nIdx : subNodes) {
        if(attnSkipNodes.count(nIdx)) {
          overlap = true;
          break;
        }
      }
      if(overlap) continue;

      for(int nIdx : subNodes) attnSkipNodes.insert(nIdx);
      attnEmitAt[pvIdx] = AttnSubgraph{
        qName, kName, vName, maskName, pvNode.output(0), kIsTransposed, hasScale, scaleVal
      };
      if(!maskName.empty() && inits.count(maskName)) initNeedsF32.insert(maskName);
      result.matchedAttnBlocks++;
    }
  }

  // Recompute consumed set after Pass 2 (keeps only genuinely referenced >1 float weights, no dedup!)
  std::unordered_set<std::string> activeConsumed;
  for(int idx = 0; idx < graph.node_size(); ++idx) {
    if(attnSkipNodes.count(idx)) continue;
    const auto& node = graph.node(idx);
    for(int j = 0; j < node.input_size(); ++j) {
      if(!node.input(j).empty()) activeConsumed.insert(node.input(j));
    }
  }
  for(const auto& kv : attnEmitAt) {
    activeConsumed.insert(kv.second.qName);
    activeConsumed.insert(kv.second.kName);
    activeConsumed.insert(kv.second.vName);
    if(!kv.second.maskName.empty()) activeConsumed.insert(kv.second.maskName);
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

  auto emitAttnCore = [&](
    const std::string& qv, const Shape& qsh,
    const std::string& kv, const Shape& ksh, bool kIsTransposed,
    const std::string& vv, const Shape& vsh,
    const std::string& maskv, const Shape& masksh,
    const char* ind
  ) -> std::pair<std::string, Shape> {
    const int64_t Bc = qsh[0], H = qsh[1], S = qsh[2], Dv = vsh[3];
    const Shape scSh = {Bc, H, S, S};
    const int64_t ck = kIsTransposed ? 2 : 3;
    std::string scV = newTmp("att_sc");
    body << ind << scV << " = stablehlo.dot_general " << qv << ", " << kv
         << ", batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [" << ck << "] : ("
         << tensorType(qsh, PjrtDType::BF16) << ", " << tensorType(ksh, PjrtDType::BF16)
         << ") -> " << tensorType(scSh, PjrtDType::F32) << "\n";

    if(!maskv.empty()) {
      std::string mb = ensureBroadcast(maskv, masksh, scSh, PjrtDType::F32, ind);
      std::string scM = newTmp("att_m");
      body << ind << scM << " = stablehlo.add " << scV << ", " << mb << " : " << tensorType(scSh, PjrtDType::F32) << "\n";
      scV = scM;
    }

    auto mx = emitReduce(scV, scSh, {3}, 1, "max", ind);
    std::string mxb = ensureBroadcast(mx.first, mx.second, scSh, PjrtDType::F32, ind);
    const std::string tt = tensorType(scSh, PjrtDType::F32);
    std::string subV = newTmp("att_sub");
    std::string expV = newTmp("att_exp");
    body << ind << subV << " = stablehlo.subtract " << scV << ", " << mxb << " : " << tt << "\n";
    body << ind << expV << " = stablehlo.exponential " << subV << " : " << tt << "\n";
    auto sm = emitReduce(expV, scSh, {3}, 1, "sum", ind);
    std::string smb = ensureBroadcast(sm.first, sm.second, scSh, PjrtDType::F32, ind);
    std::string prV = newTmp("att_pr");
    std::string pcV = newTmp("att_pc");
    body << ind << prV << " = stablehlo.divide " << expV << ", " << smb << " : " << tt << "\n";
    body << ind << pcV << " = stablehlo.convert " << prV << " : (" << tt << ") -> " << tensorType(scSh, PjrtDType::BF16) << "\n";

    const Shape oSh = {Bc, H, S, Dv};
    std::string outV = newTmp("att_out");
    body << ind << outV << " = stablehlo.dot_general " << pcV << ", " << vv
         << ", batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : ("
         << tensorType(scSh, PjrtDType::BF16) << ", " << tensorType(vsh, PjrtDType::BF16)
         << ") -> " << tensorType(oSh, PjrtDType::BF16) << "\n";
    return {outV, oSh};
  };

  for(int idx = 0; idx < graph.node_size(); ++idx) {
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
        if(blk.hasScale) {
          std::string scC = emitScalarConst(blk.scaleVal, qOp.second, PjrtDType::BF16, "    ");
          std::string qs = newTmp("qs");
          body << "    " << qs << " = stablehlo.multiply " << qOp.first << ", " << scC
               << " : " << tensorType(qOp.second, PjrtDType::BF16) << "\n";
          qOp.first = qs;
        }

        const Shape& qsh = qOp.second;
        const Shape& ksh = kOp.second;
        const Shape& vsh = vOp.second;
        const int64_t Btot = qsh[0], H = qsh[1], S = qsh[2], Dqk = qsh[3], Dv = vsh[3];
        const Shape outSh = {Btot, H, S, Dv};

        // Frozen Stage 0B-2e Adaptive Chunking Rule:
        //   B <= 8  -> no while loop
        //   B == 16 -> cb = 8 (fixes B=16 VMEM dip & locks col2d accuracy)
        //   B > 16  -> largest divisor in {maxCb, 8, 4, 2, 1} with maxCb = (collapseMatMul2D ? 8 : 16)
        const int64_t maxCb = opts.collapseMatMul2D ? 8 : 16;
        int64_t cb = 0;
        if(Btot == 16) {
          cb = 8;
        } else if(Btot > 8) {
          const int64_t cands[5] = {maxCb, 8, 4, 2, 1};
          for(int64_t cand : cands) {
            if(cand <= maxCb && cand < Btot && (Btot % cand == 0)) {
              cb = cand;
              break;
            }
          }
        }

        if(cb > 0 && cb < Btot) {
          if(result.minAttnChunkSize == 0 || cb < result.minAttnChunkSize)
            result.minAttnChunkSize = static_cast<int>(cb);
          const int64_t nChunks = Btot / cb;
          const Shape q5Sh = {nChunks, cb, H, S, Dqk};
          const Shape k5Sh = {nChunks, cb, ksh[1], ksh[2], ksh[3]};
          const Shape v5Sh = {nChunks, cb, H, S, Dv};
          const Shape o5Sh = {nChunks, cb, H, S, Dv};
          std::string q5 = newTmp("q5"), k5 = newTmp("k5"), v5 = newTmp("v5");
          body << "    " << q5 << " = stablehlo.reshape " << qOp.first << " : (" << tensorType(qsh, PjrtDType::BF16) << ") -> " << tensorType(q5Sh, PjrtDType::BF16) << "\n";
          body << "    " << k5 << " = stablehlo.reshape " << kOp.first << " : (" << tensorType(ksh, PjrtDType::BF16) << ") -> " << tensorType(k5Sh, PjrtDType::BF16) << "\n";
          body << "    " << v5 << " = stablehlo.reshape " << vOp.first << " : (" << tensorType(vsh, PjrtDType::BF16) << ") -> " << tensorType(v5Sh, PjrtDType::BF16) << "\n";

          const bool sliceMask = (!maskV.empty() && maskSh[0] == Btot);
          std::string m5;
          Shape m5Sh;
          if(sliceMask) {
            m5Sh = {nChunks, cb, maskSh[1], maskSh[2], maskSh[3]};
            m5 = newTmp("m5");
            body << "    " << m5 << " = stablehlo.reshape " << maskV << " : (" << tensorType(maskSh, PjrtDType::F32) << ") -> " << tensorType(m5Sh, PjrtDType::F32) << "\n";
          }

          std::string c0 = newTmp("w0"), c1 = newTmp("w1"), clim = newTmp("wlim");
          std::string acc0 = newTmp("wacc0"), wres = newTmp("wres"), itA = newTmp("wit"), accA = newTmp("wacc");
          std::string cmpV = newTmp("wcmp");
          body << "    " << c0 << " = stablehlo.constant dense<0> : tensor<i32>\n";
          body << "    " << c1 << " = stablehlo.constant dense<1> : tensor<i32>\n";
          body << "    " << clim << " = stablehlo.constant dense<" << nChunks << "> : tensor<i32>\n";
          body << "    " << acc0 << " = stablehlo.constant dense<0.000000000e+00> : " << tensorType(o5Sh, PjrtDType::BF16) << "\n";
          body << "    " << wres << ":2 = stablehlo.while(" << itA << " = " << c0 << ", " << accA << " = " << acc0
               << ") : tensor<i32>, " << tensorType(o5Sh, PjrtDType::BF16) << "\n";
          body << "    cond {\n";
          body << "      " << cmpV << " = stablehlo.compare LT, " << itA << ", " << clim << ", SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>\n";
          body << "      stablehlo.return " << cmpV << " : tensor<i1>\n";
          body << "    } do {\n";

          const Shape qc1Sh = {1, cb, H, S, Dqk}, qcSh = {cb, H, S, Dqk};
          const Shape kc1Sh = {1, cb, ksh[1], ksh[2], ksh[3]}, kcSh = {cb, ksh[1], ksh[2], ksh[3]};
          const Shape vc1Sh = {1, cb, H, S, Dv}, vcSh = {cb, H, S, Dv};
          const Shape oc1Sh = {1, cb, H, S, Dv};
          std::string q1 = newTmp("q1"), qc = newTmp("qc");
          std::string k1 = newTmp("k1"), kc = newTmp("kc");
          std::string v1 = newTmp("v1"), vc = newTmp("vc");

          body << "      " << q1 << " = stablehlo.dynamic_slice " << q5 << ", " << itA << ", " << c0 << ", " << c0 << ", " << c0 << ", " << c0
               << ", sizes = [1, " << cb << ", " << H << ", " << S << ", " << Dqk << "] : (" << tensorType(q5Sh, PjrtDType::BF16)
               << ", tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> " << tensorType(qc1Sh, PjrtDType::BF16) << "\n";
          body << "      " << qc << " = stablehlo.reshape " << q1 << " : (" << tensorType(qc1Sh, PjrtDType::BF16) << ") -> " << tensorType(qcSh, PjrtDType::BF16) << "\n";

          body << "      " << k1 << " = stablehlo.dynamic_slice " << k5 << ", " << itA << ", " << c0 << ", " << c0 << ", " << c0 << ", " << c0
               << ", sizes = [1, " << cb << ", " << ksh[1] << ", " << ksh[2] << ", " << ksh[3] << "] : (" << tensorType(k5Sh, PjrtDType::BF16)
               << ", tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> " << tensorType(kc1Sh, PjrtDType::BF16) << "\n";
          body << "      " << kc << " = stablehlo.reshape " << k1 << " : (" << tensorType(kc1Sh, PjrtDType::BF16) << ") -> " << tensorType(kcSh, PjrtDType::BF16) << "\n";

          body << "      " << v1 << " = stablehlo.dynamic_slice " << v5 << ", " << itA << ", " << c0 << ", " << c0 << ", " << c0 << ", " << c0
               << ", sizes = [1, " << cb << ", " << H << ", " << S << ", " << Dv << "] : (" << tensorType(v5Sh, PjrtDType::BF16)
               << ", tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> " << tensorType(vc1Sh, PjrtDType::BF16) << "\n";
          body << "      " << vc << " = stablehlo.reshape " << v1 << " : (" << tensorType(vc1Sh, PjrtDType::BF16) << ") -> " << tensorType(vcSh, PjrtDType::BF16) << "\n";

          std::string mc = maskV;
          Shape mcSh = maskSh;
          if(sliceMask) {
            const Shape mc1Sh = {1, cb, maskSh[1], maskSh[2], maskSh[3]};
            mcSh = {cb, maskSh[1], maskSh[2], maskSh[3]};
            std::string m1 = newTmp("m1");
            mc = newTmp("mc");
            body << "      " << m1 << " = stablehlo.dynamic_slice " << m5 << ", " << itA << ", " << c0 << ", " << c0 << ", " << c0 << ", " << c0
                 << ", sizes = [1, " << cb << ", " << maskSh[1] << ", " << maskSh[2] << ", " << maskSh[3] << "] : (" << tensorType(m5Sh, PjrtDType::F32)
                 << ", tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> " << tensorType(mc1Sh, PjrtDType::F32) << "\n";
            body << "      " << mc << " = stablehlo.reshape " << m1 << " : (" << tensorType(mc1Sh, PjrtDType::F32) << ") -> " << tensorType(mcSh, PjrtDType::F32) << "\n";
          }

          auto oc = emitAttnCore(qc, qcSh, kc, kcSh, blk.kIsTransposed, vc, vcSh, mc, mcSh, "      ");
          std::string o1 = newTmp("o1"), accN = newTmp("waccn"), itN = newTmp("witn");
          body << "      " << o1 << " = stablehlo.reshape " << oc.first << " : (" << tensorType(oc.second, PjrtDType::BF16) << ") -> " << tensorType(oc1Sh, PjrtDType::BF16) << "\n";
          body << "      " << accN << " = stablehlo.dynamic_update_slice " << accA << ", " << o1 << ", " << itA << ", " << c0 << ", " << c0 << ", " << c0 << ", " << c0
               << " : (" << tensorType(o5Sh, PjrtDType::BF16) << ", " << tensorType(oc1Sh, PjrtDType::BF16)
               << ", tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> " << tensorType(o5Sh, PjrtDType::BF16) << "\n";
          body << "      " << itN << " = stablehlo.add " << itA << ", " << c1 << " : tensor<i32>\n";
          body << "      stablehlo.return " << itN << ", " << accN << " : tensor<i32>, " << tensorType(o5Sh, PjrtDType::BF16) << "\n";
          body << "    }\n";

          std::string ofin = newTmp("att_fin");
          body << "    " << ofin << " = stablehlo.reshape " << wres << "#1 : (" << tensorType(o5Sh, PjrtDType::BF16) << ") -> " << tensorType(outSh, PjrtDType::BF16) << "\n";
          ssaVal[blk.outName] = ofin;
          ssaShape[blk.outName] = outSh;
          ssaDType[blk.outName] = PjrtDType::BF16;
        } else {
          auto ov = emitAttnCore(qOp.first, qsh, kOp.first, ksh, blk.kIsTransposed, vOp.first, vsh, maskV, maskSh, "    ");
          ssaVal[blk.outName] = ov.first;
          ssaShape[blk.outName] = ov.second;
          ssaDType[blk.outName] = PjrtDType::BF16;
        }
      }
      continue;
    }

    const auto& node = graph.node(idx);
    const std::string& op = node.op_type();
    const PjrtDType cd = nodeComputeDType[static_cast<size_t>(idx)];
    const PjrtDType od = nodeOutDType[static_cast<size_t>(idx)];
    const std::string& outName = node.output(0);

    if(op == "Conv") {
      auto xOp = getOperand(node.input(0), cd, "    ");
      auto wOp = getOperand(node.input(1), cd, "    ");
      std::vector<int64_t> st, dl, pd;
      int64_t grp = 1;
      Shape osh;
      computeConvParams(node, xOp.second, wOp.second, st, dl, pd, grp, osh);
      const char* prec = (cd == PjrtDType::F32)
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
        Shape osh(aOp.second.begin(), aOp.second.end() - 1);
        osh.push_back(bOp.second[1]);
        std::string dv;
        if(opts.collapseMatMul2D && ra >= 3 && cd == PjrtDType::BF16) {
          int64_t M = 1;
          for(size_t i = 0; i + 1 < ra; ++i) M *= aOp.second[i];
          const Shape sh2In = {M, aOp.second.back()};
          const Shape sh2Out = {M, bOp.second[1]};
          std::string a2 = newTmp("m2a"), d2 = newTmp("m2d");
          dv = newTmp("m2o");
          body << "    " << a2 << " = stablehlo.reshape " << aOp.first << " : (" << tensorType(aOp.second, cd) << ") -> " << tensorType(sh2In, cd) << "\n";
          body << "    " << d2 << " = stablehlo.dot_general " << a2 << ", " << bOp.first
               << ", contracting_dims = [1] x [0] : (" << tensorType(sh2In, cd) << ", " << tensorType(bOp.second, cd)
               << ") -> " << tensorType(sh2Out, od) << "\n";
          body << "    " << dv << " = stablehlo.reshape " << d2 << " : (" << tensorType(sh2Out, od) << ") -> " << tensorType(osh, od) << "\n";
        } else {
          dv = newTmp("dot");
          body << "    " << dv << " = stablehlo.dot_general " << aOp.first << ", " << bOp.first
               << ", contracting_dims = [" << (ra - 1) << "] x [0]" << prec << " : ("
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
                           : (op == "Div") ? "stablehlo.divide"
                                           : "stablehlo.power";
        std::string ov = newTmp("ew");
        body << "    " << ov << " = " << shloOp << " " << av << ", " << bv << " : " << tensorType(osh, cd) << "\n";
        ssaVal[outName] = ov;
        ssaShape[outName] = std::move(osh);
        ssaDType[outName] = od;
      }
    } else if(op == "Sqrt") {
      auto xOp = getOperand(node.input(0), cd, "    ");
      std::string ov = newTmp("sqrt");
      body << "    " << ov << " = stablehlo.sqrt " << xOp.first << " : " << tensorType(xOp.second, cd) << "\n";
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
