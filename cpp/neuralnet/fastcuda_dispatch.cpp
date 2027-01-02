#include "../neuralnet/fastcuda_dispatch.h"
#include "../neuralnet/fastcuda_calibrate.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <mutex>
#include <tuple>

namespace fc {

bool supportsFastKernels(int majorComputeCapability) {
  return majorComputeCapability >= 8 && currentDeviceHasKernels();
}

Mode getMode(ConfigParser& cfg) {
  const bool useInt8 = cfg.contains("cudaUseInt8") ? cfg.getBool("cudaUseInt8") : false;
  const bool calibrate = cfg.contains("cudaInt8Calibration") ? cfg.getBool("cudaInt8Calibration") : true;
  if(!useInt8)
    return Mode::Off;
  return calibrate ? Mode::Calibrated : Mode::Generic;
}

// The structured bindings below name every field of the descriptors. If a field is added to one of them, this stops
// compiling. Before adding the field here, make sure that the INT8 kernels support it, or return false if it is used.
bool matchesPair(const TransformerAttentionDesc& attn, const TransformerFFNDesc& ffn) {
  const auto isMatMul = [](const MatMulLayerDesc& desc, int inC, int outC) {
    const auto& [name,inChannels,outChannels,weights] = desc;
    return inChannels == inC && outChannels == outC;
  };
  const auto isNorm = [](const TransformerRMSNormDesc& desc, int channels) {
    const auto& [name,numChannels,epsilon,weight] = desc;
    return numChannels == channels;
  };
  const auto& [
    attnName,numHeads,numKVHeads,qHeadDim,vHeadDim,useRope,learnableRope,attnNorm,qProj,kProj,vProj,outProj,
    ropeNumKVHeads,ropeNumPairs,ropeFreqs,ropeTheta
  ] = attn;
  const auto& [ffnName,C,F,useSwiGLU,ffnNorm,linear1,linearGate,linear2] = ffn;

  return numHeads*32 == C && numKVHeads == numHeads && qHeadDim == 32 && vHeadDim == 32 &&
    (!useRope || !learnableRope || (ropeNumKVHeads == numHeads && ropeNumPairs == 16)) &&
    isNorm(attnNorm,C) && isMatMul(qProj,C,C) && isMatMul(kProj,C,C) && isMatMul(vProj,C,C) && isMatMul(outProj,C,C) &&
    useSwiGLU &&
    isNorm(ffnNorm,C) && isMatMul(linear1,C,F) && isMatMul(linearGate,C,F) && isMatMul(linear2,F,C) &&
    stackFfnWidth(C,F) > 0;
}

namespace {

// Writes the transposed weights of mm to the rows of dst from firstRow on, each stride long.
void transposeWeights(const MatMulLayerDesc& mm, std::vector<float>& dst, size_t firstRow, size_t stride) {
  const size_t inC = mm.inChannels;
  const size_t outC = mm.outChannels;
  testAssert(stride >= inC && mm.weights.size() == inC * outC);
  for(size_t oc = 0; oc < outC; oc++)
    for(size_t ic = 0; ic < inC; ic++)
      dst[(firstRow + oc) * stride + ic] = mm.weights[ic * outC + oc];
}

// Fixed signs break correlations among neighboring channels. Keep
// packing independent of the model filename, device and thread order.
std::vector<float> rotationDiagonal(int channels) {
  std::vector<float> diagonal(channels);
  uint32_t state = 0x9e3779b9u;
  constexpr float scale = 0.3535533905932738f;
  for(int i = 0; i < channels; i++) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    diagonal[i] = (state >> 31) ? -scale : scale;
  }
  return diagonal;
}

// Insert the same orthogonal change of basis on both sides of the dot
// product. For a row x after RMS normalization and a projection row w,
// (x D H) (w D H)^T = x w^T, since H H^T = 8 I and D^2 = I / 8.
// Fold D into gamma, so the only runtime work before INT8 quantization
// is the 8-point Hadamard transform in rmsNormKernel. Nothing is
// changed in the residual stream or the attention head layout.
void rotateInputs(std::vector<float>& w, std::vector<float>& gamma) {
  rotateRows(w,(int)gamma.size());
  const std::vector<float> diagonal = rotationDiagonal((int)gamma.size());
  for(size_t i = 0; i < gamma.size(); i++)
    gamma[i] *= diagonal[i];
}

// The rotation angles of 2D RoPE as [heads, nnXLen * nnYLen, 16, 2], or of no rotation if the block has no RoPE.
std::vector<float> packRope(const TransformerAttentionDesc& attn, int nnXLen, int nnYLen) {
  const size_t S = (size_t)nnXLen * nnYLen;
  const size_t heads = attn.numHeads;
  std::vector<float> cosTab, sinTab;
  if(attn.useRope)
    attn.computeRopeCosSin(nnXLen, nnYLen, (int)S, cosTab, sinTab);
  else {
    cosTab.assign(S * 16,1.0f);
    sinTab.assign(S * 16,0.0f);
  }
  const bool perHead = attn.useRope && attn.learnableRope;
  std::vector<float> table(heads * S * 16 * 2);
  for(size_t h = 0; h < heads; h++) {
    for(size_t row = 0; row < S; row++) {
      for(size_t p = 0; p < 16; p++) {
        const size_t src = ((perHead ? h * 16 : 0) + p) * S + row;
        const size_t dst = ((h * S + row) * 16 + p) * 2;
        table[dst] = cosTab[src];
        table[dst+1] = sinTab[src];
      }
    }
  }
  return table;
}
} // namespace

void rotateRows(std::vector<float>& w, int channelsInt) {
  const size_t channels = channelsInt;
  testAssert(channels > 0 && channels % 8 == 0 && w.size() % channels == 0);
  const std::vector<float> diagonal = rotationDiagonal(channelsInt);
  for(size_t row = 0; row < w.size(); row += channels) {
    float* x = w.data() + row;
    for(size_t i = 0; i < channels; i++)
      x[i] *= diagonal[i];
    for(size_t step = 1; step < 8; step *= 2) {
      for(size_t block = 0; block < channels; block += step * 2) {
        for(size_t i = block; i < block + step; i++) {
          const float a = x[i];
          const float b = x[i+step];
          x[i] = a+b;
          x[i+step] = a-b;
        }
      }
    }
  }
}

HostPair packPair(const TransformerAttentionDesc& attn, const TransformerFFNDesc& ffn, int paddedFfn) {
  const size_t C = ffn.numChannels;
  const size_t F = paddedFfn;
  testAssert(paddedFfn >= ffn.ffnChannels);
  HostPair pair(HostNorm(attn.preLN.weight,attn.preLN.epsilon),HostNorm(ffn.preLN.weight,ffn.preLN.epsilon));

  pair.wQkv.resize(3 * C * C);
  transposeWeights(attn.qProj,pair.wQkv,0,C);
  transposeWeights(attn.kProj,pair.wQkv,C,C);
  transposeWeights(attn.vProj,pair.wQkv,2 * C,C);
  pair.wOut.resize(C * C);
  transposeWeights(attn.outProj,pair.wOut,0,C);
  pair.wUg.resize(2 * F * C);
  transposeWeights(ffn.linear1,pair.wUg,0,C);
  transposeWeights(ffn.linearGate,pair.wUg,F,C);
  pair.wDown.resize(C * F);
  transposeWeights(ffn.linear2,pair.wDown,0,F);
  return pair;
}

void rotatePair(HostPair& pair) {
  const size_t C = pair.norm1.gamma.size();
  const size_t F = pair.wDown.size() / C;
  if(!usesHadamard((int)C))
    return;
  rotateInputs(pair.wQkv,pair.norm1.gamma);
  rotateInputs(pair.wUg,pair.norm2.gamma);
  // Rotate the input of linear2 as well. The gate, which SwiGLU multiplies by, applies the diagonal, and ffnUpKernel
  // applies the Hadamard transform.
  rotateRows(pair.wDown,(int)F);
  const std::vector<float> diagonal = rotationDiagonal((int)F);
  for(size_t f = 0; f < F; f++)
    for(size_t c = 0; c < C; c++)
      pair.wUg[(F + f) * C + c] *= diagonal[f];
}

std::vector<float> balanceValues(HostPair& pair, int channelsInt) {
  const size_t C = channelsInt;
  const float maxFactor = 4.0f;
  std::vector<float> factors(C);
  for(size_t c = 0; c < C; c++) {
    float* v = &pair.wQkv[(2 * C + c) * C];
    double vSum = 0.0;
    double outSum = 0.0;
    for(size_t i = 0; i < C; i++) {
      vSum += (double)v[i] * v[i];
      outSum += (double)pair.wOut[i * C + c] * pair.wOut[i * C + c];
    }
    const float vNorm = std::sqrt((float)(vSum / C) + 1e-12f);
    const float outNorm = std::sqrt((float)(outSum / C) + 1e-12f);
    const float factor = std::min(std::max(std::sqrt(outNorm / vNorm),1.0f / maxFactor),maxFactor);
    const float inverse = 1.0f / factor;
    for(size_t i = 0; i < C; i++) {
      v[i] *= factor;
      pair.wOut[i * C + c] *= inverse;
    }
    factors[c] = factor;
  }
  return factors;
}

std::shared_ptr<Stack> makeStack(
  int sm, int channels, int nnXLen, int nnYLen, const std::vector<std::pair<int,unique_ptr_void>>& blocks,
  int start, int& consumed, cudaStream_t stream, const Calibration* calibration
) {
  consumed = 0;
  std::vector<std::pair<const TransformerAttentionDesc*,const TransformerFFNDesc*>> pairs;
  int paddedFfn = 0;
  for(size_t i = start; i + 1 < blocks.size(); i += 2) {
    if(blocks[i].first != TRANSFORMER_ATTENTION_BLOCK_KIND || blocks[i+1].first != TRANSFORMER_FFN_BLOCK_KIND)
      break;
    const auto* attn = static_cast<const TransformerAttentionDesc*>(blocks[i].second.get());
    const auto* ffn = static_cast<const TransformerFFNDesc*>(blocks[i+1].second.get());
    if(ffn->numChannels != channels || !matchesPair(*attn,*ffn))
      break;
    // All pairs of a stack have the same padded FFN width.
    const int width = stackFfnWidth(channels,ffn->ffnChannels);
    if(pairs.empty())
      paddedFfn = width;
    else if(width != paddedFfn)
      break;
    pairs.emplace_back(attn,ffn);
  }
  if(pairs.empty())
    return {};
  consumed = (int)pairs.size() * 2;

  // Server threads on the same GPU share the weights. The descriptors outlive their compute handles.
  static std::mutex mutex;
  static std::map<std::tuple<int,int,int,const void*,const Calibration*>,std::weak_ptr<Stack>> cache;
  std::lock_guard<std::mutex> lock(mutex);
  int gpu = 0;
  if(cudaGetDevice(&gpu) != cudaSuccess)
    throw StringError("FastCUDA could not determine the current device");
  for(auto i = cache.begin(); i != cache.end(); ) {
    if(i->second.expired()) i = cache.erase(i);
    else ++i;
  }
  auto& entry = cache[std::make_tuple(gpu,nnXLen,nnYLen,(const void*)pairs[0].first,calibration)];
  if(auto existing = entry.lock())
    return existing;

  std::vector<HostPair> data;
  for(const auto& pair : pairs) {
    if(calibration)
      data.push_back(calibration->layers.at(pair.first));
    else {
      data.push_back(packPair(*pair.first,*pair.second,paddedFfn));
      rotatePair(data.back());
      balanceValues(data.back(),channels);
    }
    data.back().ropeCosSin = packRope(*pair.first,nnXLen,nnYLen);
  }
  auto result = uploadStack(sm,channels,paddedFfn,nnXLen * nnYLen,data,stream);
  entry = result;
  return result;
}

} // namespace fc
