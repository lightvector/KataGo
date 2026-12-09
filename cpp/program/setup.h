#ifndef PROGRAM_SETUP_H_
#define PROGRAM_SETUP_H_

#include "../core/config_parser.h"
#include "../core/global.h"
#include "../core/logger.h"
#include "../core/rand.h"
#include "../dataio/sgf.h"
#include "../search/asyncbot.h"
#include "../search/searchprint.h"

//Some bits of initialization and main function logic shared between various programs
namespace Setup {

  void initializeSession(ConfigParser& cfg);

  //How much of the search tree gets written to the log after each move when logSearchInfo is enabled.
  //The default is one level deep, showing the ten best moves. Loading reads the "logTree*" config keys.
  PrintTreeOptions defaultLogSearchTreeOptions();
  PrintTreeOptions loadLogSearchTreeOptions(ConfigParser& cfg);

  enum setup_for_t {
    SETUP_FOR_GTP,
    SETUP_FOR_BENCHMARK,
    SETUP_FOR_MATCH,
    SETUP_FOR_ANALYSIS,
    SETUP_FOR_OTHER,
    SETUP_FOR_DISTRIBUTED,
    // Pure NN forward benchmark - does not spawn NN server threads, the benchmark drives
    // compute handles itself. See NNEvaluator::benchmarkPureForward.
    SETUP_FOR_BENCHMARKNN
  };

  // How a caller wants nnMaxBatchSize decided. The caller says what it knows about the work it
  // is about to do, and the backend's NeuralNet::BatchPolicy decides how that turns into a batch
  // size, since the right answer differs between GPU backends, fixed-shape backends and CPU
  // backends.
  // A user-specified nnMaxBatchSize wins over the concurrency-based kinds, except where setupFor
  // forces the caller's value (benchmarks sweeping thread counts, and distributed). It never
  // applies under EXPLICIT_SIZE, nor for CpuLocal backends, which ignore it entirely.
  struct MaxBatchSizeRequest {
    enum Kind {
      // Size it for expectedConcurrentEvals, with room to spare: this is a search whose threads all
      // want evaluations at once, and a batch a little larger than strictly needed costs nothing on
      // a GPU. The overwhelmingly common case.
      FROM_CONCURRENCY,
      // Size it for exactly expectedConcurrentEvals, with no rounding up or floor. For callers
      // that already know their true concurrency and mean it exactly, rather than a search whose
      // thread count is only an upper bound on how many evals are really in flight.
      FROM_CONCURRENCY_STRICT,
      // No default at all: nnMaxBatchSize must come from the config, and it is an error if absent.
      // For the long-running multi-game tools whose configs are expected to set it.
      REQUIRE_FROM_CONFIG,
      // Use exactly this batch size, overriding every policy including CpuLocal's fixed size and
      // any config value. For benchmarking and testing tools whose number is already a batch size
      // rather than a concurrency, so no policy transform may be applied to it.
      EXPLICIT_SIZE,
    };
    Kind kind;
    int size; // Only meaningful for EXPLICIT_SIZE

    static MaxBatchSizeRequest fromConcurrency() { return {FROM_CONCURRENCY,-1}; }
    static MaxBatchSizeRequest fromConcurrencyStrict() { return {FROM_CONCURRENCY_STRICT,-1}; }
    static MaxBatchSizeRequest requireFromConfig() { return {REQUIRE_FROM_CONFIG,-1}; }
    static MaxBatchSizeRequest explicitSize(int size) { return {EXPLICIT_SIZE,size}; }
  };

  // The default nnMaxBatchSize for backends whose BatchPolicy is FixedShape: per-device evals
  // divided by (threadsPerDevice + 1), rounded up, so each server thread on a device can keep
  // a full batch in flight while one extra batch queues on the host. Exposed so that the
  // benchmark can compute the same per-thread-count batch sizes this policy would pick.
  int computeFixedShapeMaxBatchSize(int expectedConcurrentEvals, int numDevices, int threadsPerDevice = 1);

  NNEvaluator* initializeNNEvaluator(
    const std::string& nnModelNames,
    const std::string& nnModelFiles,
    const std::string& expectedSha256,
    ConfigParser& cfg,
    Logger& logger,
    Rand& seedRand,
    int expectedConcurrentEvals,
    int defaultNNXLen,
    int defaultNNYLen,
    MaxBatchSizeRequest maxBatchSizeRequest,
    bool defaultRequireExactNNLen,
    bool disableFP16,
    setup_for_t setupFor,
    // See NNEvaluator::setWarmupForTiming.
    bool warmupForTiming = false
  );

  //Throws if the neural net's buffer cannot fit the largest board size the run uses (from bSizes, start positions,
  //and hint positions), which can happen if maxBoardSizeForNNBuffer is set too small.
  void checkNNBufferFitsBoardSize(const NNEvaluator* nnEval, int maxBoardXSizeUsed, int maxBoardYSizeUsed);

  struct LoadedNNEvaluators {
    //One evaluator per distinct model file, in order of first use. The caller must delete each of these once.
    std::vector<NNEvaluator*> distinct;
    //For each config index, its evaluator from distinct, or NULL if that index has an empty model file.
    std::vector<NNEvaluator*> byIdx;
  };

  //Loads neural nets for a list of config indices, such as the bots of a match. An index with an empty model file is
  //unused. Indices with the same model file share one evaluator, so that the model is loaded once and its evaluations
  //are batched together.
  //Per-model config keys such as cudaGpuToUseModel<i>Thread<j> or maxBoardSizeForNNBuffer<i> refer to config index i.
  //Such a key must be set for all used indices or none, with the same value for indices that share a model file.
  LoadedNNEvaluators initializeNNEvaluators(
    const std::vector<std::string>& nnModelNames,
    const std::vector<std::string>& nnModelFiles,
    const std::vector<std::string>& expectedSha256s,
    ConfigParser& cfg,
    Logger& logger,
    Rand& seedRand,
    int expectedConcurrentEvals,
    int defaultNNXLen,
    int defaultNNYLen,
    MaxBatchSizeRequest maxBatchSizeRequest,
    bool defaultRequireExactNNLen,
    bool disableFP16,
    setup_for_t setupFor,
    // See NNEvaluator::setWarmupForTiming.
    bool warmupForTiming = false
  );

  constexpr int MAX_BOT_PARAMS_FROM_CFG = 4096;

  constexpr double DEFAULT_ANALYSIS_WIDE_ROOT_NOISE = 0.04;
  constexpr bool DEFAULT_ANALYSIS_IGNORE_PRE_ROOT_HISTORY = true;

  int computeDefaultEigenBackendThreads(int expectedConcurrentEvals, Logger& logger);

  //Loads search parameters for bot from config, by bot idx.
  //Fails if no parameters are found.
  std::vector<SearchParams> loadParams(
    ConfigParser& cfg,
    setup_for_t setupFor
  );
  SearchParams loadSingleParams(
    ConfigParser& cfg,
    setup_for_t setupFor
  );
  std::vector<SearchParams> loadParams(
    ConfigParser& cfg,
    setup_for_t setupFor,
    bool hasHumanModel
  );
  SearchParams loadSingleParams(
    ConfigParser& cfg,
    setup_for_t setupFor,
    bool hasHumanModel
  );
  std::vector<SearchParams> loadParams(
    ConfigParser& cfg,
    setup_for_t setupFor,
    bool hasHumanModel,
    bool loadSingleConfigOnly
  );

  bool maybeWarnHumanSLParams(
    const SearchParams& params,
    const NNEvaluator* nnEval,
    const NNEvaluator* humanEval,
    std::ostream& out,
    Logger* logger
  );

  Player parseReportAnalysisWinrates(
    ConfigParser& cfg, Player defaultPerspective
  );

  //Komi is just set to 7.5 and is not read in from cfg
  Rules loadSingleRules(
    ConfigParser& cfg,
    bool loadKomi
  );

  //Returns true if the user's config specified the size, false if it did not. If false, does not set defaultBoardXSizeRet or defaultBoardYSizeRet.
  bool loadDefaultBoardXYSize(
    ConfigParser& cfg,
    Logger& logger,
    int& defaultBoardXSizeRet,
    int& defaultBoardYSizeRet
  );

  std::string loadHomeDataDirOverride(
    ConfigParser& cfg
  );

  //Return config prefixes for GPU backends.
  std::vector<std::string> getBackendPrefixes();

  //Get sets of options that are mutually exclusive. Intended for use in configParser
  std::vector<std::pair<std::set<std::string>,std::set<std::string>>> getMutexKeySets();

  //Load pattern bonus tables that avoid repeating moves that the user supplied in external sgfs
  std::vector<std::unique_ptr<PatternBonusTable>> loadAvoidSgfPatternBonusTables(ConfigParser& cfg, Logger& logger);
  //Save patterns to avoid repeating in the future. Returns whether saving was successful or not.
  bool saveAutoPatternBonusData(const std::vector<Sgf::PositionSample>& genmoveSamples, ConfigParser& cfg, Logger& logger, Rand& rand);

  std::unique_ptr<PatternBonusTable> loadAndPruneAutoPatternBonusTables(ConfigParser& cfg, Logger& logger);
}

#endif  // PROGRAM_SETUP_H_
