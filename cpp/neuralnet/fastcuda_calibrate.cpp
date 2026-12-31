#include "../neuralnet/fastcuda_calibrate.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <mutex>
#include <numeric>
#include <optional>
#include <thread>

namespace fc {
namespace {

using Blocks = std::vector<std::pair<int,unique_ptr_void>>;

struct Pair {
  const TransformerAttentionDesc* attn;
  const TransformerFFNDesc* ffn;
  int paddedFfn; // 0 if the INT8 kernels cannot run this pair
};

void collectPairs(const Blocks& blocks, std::vector<Pair>& pairs) {
  for(size_t i = 0; i < blocks.size(); i++) {
    if(blocks[i].first == NESTED_BOTTLENECK_BLOCK_KIND)
      collectPairs(static_cast<const NestedBottleneckResidualBlockDesc*>(blocks[i].second.get())->blocks,pairs);
    else if(blocks[i].first == TRANSFORMER_ATTENTION_BLOCK_KIND && i + 1 < blocks.size() &&
            blocks[i+1].first == TRANSFORMER_FFN_BLOCK_KIND) {
      const auto* attn = static_cast<const TransformerAttentionDesc*>(blocks[i].second.get());
      const auto* ffn = static_cast<const TransformerFFNDesc*>(blocks[i+1].second.get());
      pairs.push_back({attn,ffn,matchesPair(*attn,*ffn) ? stackFfnWidth(ffn->numChannels,ffn->ffnChannels) : 0});
      i++;
    }
  }
}

// Returns the upper triangular U with unit diagonal such that U^T D U is the inverse of H for some
// diagonal D. H is damped as needed to be positive definite.
std::vector<float> inverseFactor(const std::vector<float>& H, int n) {
  const size_t N = n;
  double meanDiag = 0.0;
  for(size_t i = 0; i < N; i++)
    meanDiag += H[i*N+i] / (double)n;
  if(!(meanDiag > 0.0) || !std::isfinite(meanDiag))
    throw StringError("FastCUDA calibration: bad input statistics");

  // With the row and column order reversed, H = R^T R for an upper triangular R, and U is the inverse
  // of R^T in the original order. The loops run along rows so that compilers can vectorize them.
  std::vector<double> R(N*N);
  for(double damping = 0.01; ; damping *= 3.0) {
    for(size_t i = 0; i < N; i++)
      for(size_t j = i; j < N; j++)
        R[i*N+j] = H[(N-1-i)*N+(N-1-j)] + (i == j ? damping * meanDiag : 0.0);
    bool positive = true;
    for(size_t k = 0; k < N && positive; k++) {
      double* rowK = &R[k*N];
      positive = rowK[k] > 0.0;
      if(!positive)
        break;
      const double inv = 1.0 / std::sqrt(rowK[k]);
      for(size_t j = k; j < N; j++)
        rowK[j] *= inv;
      for(size_t i = k+1; i < N; i++) {
        double* rowI = &R[i*N];
        const double c = rowK[i];
        for(size_t j = i; j < N; j++)
          rowI[j] -= c * rowK[j];
      }
    }
    if(positive)
      break;
    if(damping > 1e6)
      throw StringError("FastCUDA calibration: could not factor the input statistics");
  }

  std::vector<double> inverse(N*N,0.0);
  for(size_t i = 0; i < N; i++) {
    double* rowI = &inverse[i*N];
    for(size_t k = 0; k < i; k++) {
      const double c = R[k*N+i];
      const double* rowK = &inverse[k*N];
      for(size_t j = 0; j <= k; j++)
        rowI[j] -= c * rowK[j];
    }
    const double inv = 1.0 / R[i*N+i];
    rowI[i] = 1.0;
    for(size_t j = 0; j <= i; j++)
      rowI[j] *= inv;
  }

  std::vector<float> U(N*N,0.0f);
  for(size_t i = 0; i < N; i++) {
    const double* src = &inverse[(N-1-i)*N];
    const double inv = 1.0 / src[N-1-i];
    for(size_t j = i; j < N; j++)
      U[i*N+j] = (float)(src[N-1-j] * inv);
  }
  return U;
}

// Rounds each row of w [rows][n] to multiples of its largest magnitude / 127, the scale that the
// weight upload derives again from the rounded row. After each weight is rounded, the weights that
// are not rounded yet are adjusted to compensate for its error on inputs with second moments H.
void roundRows(std::vector<float>& w, int n, const std::vector<float>& H) {
  testAssert(H.size() == (size_t)n * n && w.size() % n == 0);
  // Without any nonzero input there is no error to compensate for, and the upload rounds the row by itself.
  if(std::all_of(H.begin(),H.end(),[](float h) { return h == 0.0f; }))
    return;
  // Round the weights with the largest inputs first. The errors of the weights that are rounded last are compensated
  // least, so those should have the smallest inputs.
  std::vector<int> order(n);
  std::iota(order.begin(),order.end(),0);
  std::stable_sort(order.begin(),order.end(),[&](int a, int b) { return H[(size_t)a*n+a] > H[(size_t)b*n+b]; });
  std::vector<float> orderedH(H.size());
  for(int i = 0; i < n; i++)
    for(int j = 0; j < n; j++)
      orderedH[(size_t)i*n+j] = H[(size_t)order[i]*n+order[j]];
  const std::vector<float> U = inverseFactor(orderedH,n);
  std::vector<float> row(n);
  for(size_t start = 0; start < w.size(); start += n) {
    for(int i = 0; i < n; i++)
      row[i] = w[start+order[i]];
    int largest = 0;
    for(int i = 1; i < n; i++)
      if(std::fabs(row[i]) > std::fabs(row[largest]))
        largest = i;
    const float maxAbs = std::fabs(row[largest]);
    // Padding rows
    if(maxAbs <= 0.0f)
      continue;
    const float scale = maxAbs / 127.0f;
    // The largest weight keeps its value, so that the upload finds the same scale.
    const float largestValue = row[largest];
    for(int i = 0; i < n; i++) {
      const float rounded = i == largest ? largestValue :
        std::max(-127.0f,std::min(127.0f,std::nearbyint(row[i] / scale))) * scale;
      const float error = row[i] - rounded;
      row[i] = rounded;
      const float* u = &U[(size_t)i*n];
      for(int j = i+1; j < n; j++)
        row[j] -= error * u[j];
    }
    for(int i = 0; i < n; i++)
      w[start+order[i]] = row[i];
  }
}

// Second moments of x' for x' = the rotated x, see rotateRows.
void rotateMoments(std::vector<float>& H, int n) {
  for(int pass = 0; pass < 2; pass++) {
    rotateRows(H,n);
    for(int i = 0; i < n; i++)
      for(int j = 0; j < i; j++)
        std::swap(H[(size_t)i*n+j],H[(size_t)j*n+i]);
  }
}

// Scales the input channels of w [rows][channels] and divides its columns by the same factors, which leaves the product
// unchanged. gamma has the factors that the RMS norm applies to the inputs, so this costs nothing at run time. The
// factors minimize the product of the total second moment of the inputs and the squared norm of w. After the rotation
// has spread the inputs over the channels, the error from rounding the inputs is roughly proportional to that product.
// H has the second moments of the inputs and is scaled to match.
void balanceInputs(std::vector<float>& w, std::vector<float>& gamma, std::vector<float>& H) {
  const double maxFactor = 8.0;
  const size_t n = gamma.size();
  std::vector<double> logs(n,0.0);
  double logSum = 0.0;
  int count = 0;
  for(size_t i = 0; i < n; i++) {
    double weightSum = 0.0;
    for(size_t start = 0; start < w.size(); start += n)
      weightSum += (double)w[start+i] * w[start+i];
    const double moment = H[i*n+i];
    if(weightSum > 0.0 && moment > 0.0) {
      logs[i] = 0.25 * (std::log(weightSum) - std::log(moment));
      logSum += logs[i];
      count++;
    }
  }
  std::vector<float> factors(n,1.0f);
  for(size_t i = 0; i < n; i++) {
    // Channels without any input or weight keep their scale.
    if(logs[i] != 0.0)
      factors[i] = (float)std::min(maxFactor,std::max(1.0 / maxFactor,std::exp(logs[i] - logSum / count)));
  }
  for(size_t start = 0; start < w.size(); start += n)
    for(size_t i = 0; i < n; i++)
      w[start+i] /= factors[i];
  for(size_t i = 0; i < n; i++)
    for(size_t j = 0; j < n; j++)
      H[i*n+j] *= factors[i] * factors[j];
  for(size_t i = 0; i < n; i++)
    gamma[i] *= factors[i];
}

HostPair solvePair(const Pair& pair, const ProjectionMoments& moments, bool isFirst) {
  const int C = pair.ffn->numChannels;
  const int F = pair.paddedFfn;
  HostPair layer = packPair(*pair.attn,*pair.ffn,F);
  std::vector<float> attnIn = moments.in.at(pair.attn->name);
  std::vector<float> ffnIn = moments.in.at(pair.ffn->name);
  // In the first pair of the net, balancing does not lower the policy error and can raise the winrate error.
  if(usesHadamard(C) && !isFirst) {
    balanceInputs(layer.wQkv,layer.norm1.gamma,attnIn);
    balanceInputs(layer.wUg,layer.norm2.gamma,ffnIn);
  }
  rotatePair(layer);
  const std::vector<float> balance = balanceValues(layer,C);

  if(usesHadamard(C)) {
    rotateMoments(attnIn,C);
    rotateMoments(ffnIn,C);
  }
  std::vector<float> attnOut = moments.out.at(pair.attn->name);
  for(int i = 0; i < C; i++)
    for(int j = 0; j < C; j++)
      attnOut[(size_t)i*C+j] *= balance[i] * balance[j];
  const std::vector<float>& ffnOut = moments.out.at(pair.ffn->name);
  const int unpaddedF = pair.ffn->ffnChannels;
  testAssert(ffnOut.size() == (size_t)unpaddedF * unpaddedF);
  std::vector<float> paddedOut((size_t)F * F,0.0f);
  for(int i = 0; i < unpaddedF; i++)
    std::copy_n(&ffnOut[(size_t)i*unpaddedF],unpaddedF,&paddedOut[(size_t)i*F]);
  if(usesHadamard(C))
    rotateMoments(paddedOut,F);

  roundRows(layer.wQkv,C,attnIn);
  roundRows(layer.wOut,C,attnOut);
  roundRows(layer.wUg,C,ffnIn);
  roundRows(layer.wDown,F,paddedOut);
  return layer;
}

double sigmoid(double x) {
  return 1.0 / (1.0 + std::exp(-x));
}

} // namespace

bool canCalibrate(const ModelDesc& desc) {
  std::vector<Pair> pairs;
  collectPairs(desc.trunk.blocks,pairs);
  return std::any_of(pairs.begin(),pairs.end(),[](const Pair& pair) { return pair.paddedFfn != 0; });
}

std::shared_ptr<Calibration> solveRounding(const ModelDesc& desc, const ProjectionMoments& moments, int numThreads) {
  std::vector<Pair> pairs;
  collectPairs(desc.trunk.blocks,pairs);
  auto result = std::make_shared<Calibration>();
  std::vector<std::optional<HostPair>> layers(pairs.size());
  std::atomic<size_t> next(0);
  std::mutex errorMutex;
  std::exception_ptr error;
  auto work = [&]() {
    try {
      for(size_t i; (i = next++) < pairs.size(); )
        if(pairs[i].paddedFfn)
          layers[i] = solvePair(pairs[i],moments,i == 0);
    }
    catch(...) {
      std::lock_guard<std::mutex> lock(errorMutex);
      error = std::current_exception();
    }
  };
  std::vector<std::thread> threads;
  for(int t = 1; t < numThreads; t++)
    threads.emplace_back(work);
  work();
  for(auto& thread : threads)
    thread.join();
  if(error)
    std::rethrow_exception(error);
  for(size_t i = 0; i < pairs.size(); i++)
    if(layers[i])
      result->layers.emplace(pairs[i].attn,std::move(*layers[i]));
  return result;
}

// Each offset is the mean error weighted by the derivative of the postprocessed output with respect
// to the raw one, so that it cancels the mean error of the postprocessed output to first order.
OutputOffsets fitOffsets(
  const ModelPostProcessParams& params, const std::vector<RawOutputs>& reference, const std::vector<RawOutputs>& quantized
) {
  testAssert(reference.size() == quantized.size() && reference.size() > 0);
  const double mult = params.outputScaleMultiplier;
  auto fit = [&](auto&& value, auto&& weight) {
    double sum = 0.0, weightSum = 0.0;
    for(size_t i = 0; i < reference.size(); i++) {
      const double w = weight(reference[i]);
      sum += w * ((double)value(quantized[i]) - (double)value(reference[i]));
      weightSum += w;
    }
    const double offset = sum / weightSum;
    if(!std::isfinite(offset))
      throw StringError("FastCUDA calibration: non-finite outputs");
    return (float)offset;
  };
  auto one = [](const RawOutputs&) { return 1.0; };

  OutputOffsets offsets;
  offsets.winMinusLoss = fit(
    [](const RawOutputs& o) { return o.win - o.loss; },
    [&](const RawOutputs& o) {
      const double top = std::max(o.win,std::max(o.loss,o.noResult));
      const double win = std::exp((o.win - top) * mult);
      const double loss = std::exp((o.loss - top) * mult);
      const double total = win + loss + std::exp((o.noResult - top) * mult);
      return win * loss / (total * total);
    });
  offsets.scoreMean = fit([](const RawOutputs& o) { return o.scoreMean; },one);
  offsets.lead = fit([](const RawOutputs& o) { return o.lead; },one);
  offsets.scoreStdev = fit(
    [](const RawOutputs& o) { return o.scoreStdev; },
    [&](const RawOutputs& o) { return sigmoid(o.scoreStdev * mult); });
  offsets.varTimeLeft = fit(
    [](const RawOutputs& o) { return o.varTimeLeft; },
    [&](const RawOutputs& o) { return sigmoid(o.varTimeLeft * mult); });
  offsets.shorttermWinlossError = fit(
    [](const RawOutputs& o) { return o.shorttermWinlossError; },
    [&](const RawOutputs& o) { return sigmoid(o.shorttermWinlossError * mult * 0.5); });
  offsets.shorttermScoreError = fit(
    [](const RawOutputs& o) { return o.shorttermScoreError; },
    [&](const RawOutputs& o) { return sigmoid(o.shorttermScoreError * mult * 0.5); });
  return offsets;
}

RawOutputs getRawOutputs(const NNOutput& o) {
  return {
    o.whiteWinProb, o.whiteLossProb, o.whiteNoResultProb,
    o.whiteScoreMean, o.whiteScoreMeanSq, o.whiteLead, o.varTimeLeft,
    o.shorttermWinlossError, o.shorttermScoreError
  };
}

void subtractOffsets(const OutputOffsets& offsets, NNOutput& o) {
  o.whiteWinProb -= 0.5f * offsets.winMinusLoss;
  o.whiteLossProb += 0.5f * offsets.winMinusLoss;
  o.whiteScoreMean -= offsets.scoreMean;
  o.whiteScoreMeanSq -= offsets.scoreStdev;
  o.whiteLead -= offsets.lead;
  o.varTimeLeft -= offsets.varTimeLeft;
  o.shorttermWinlossError -= offsets.shorttermWinlossError;
  o.shorttermScoreError -= offsets.shorttermScoreError;
}

} // namespace fc
