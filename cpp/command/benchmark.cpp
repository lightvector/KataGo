#include "../core/global.h"
#include "../core/config_parser.h"
#include "../core/fileutils.h"
#include "../core/timer.h"
#include "../dataio/sgf.h"
#include "../search/asyncbot.h"
#include "../program/setup.h"
#include "../program/playutils.h"
#include "../program/gtpconfig.h"
#include "../tests/tests.h"
#include "../command/commandline.h"
#include "../main.h"

#include <chrono>
#include <map>
#include <set>
#include <sstream>
#include <fstream>

using namespace std;

static NNEvaluator* createNNEval(int maxNumThreads, Setup::MaxBatchSizeRequest maxBatchSizeRequest, const CompactSgf& sgf, const string& modelFile, Logger& logger, ConfigParser& cfg, const SearchParams& params, bool warmupForTiming);

static void respawnEigenServerThreadsForNumThreads(NNEvaluator* nnEval, Logger& logger, const SearchParams& params, const CompactSgf& sgf, NeuralNet::BatchPolicy backendPolicy, int numThreads);

static vector<PlayUtils::BenchmarkResults> doFixedTuneThreads(
  const SearchParams& params,
  const CompactSgf& sgf,
  int numPositionsPerGame,
  NNEvaluator*& nnEval,
  double secondsPerGameMove,
  const vector<int>& numThreadsToTest,
  bool printElo,
  const std::function<void(int)>& prepareNNEvalForNumThreads
);
static vector<PlayUtils::BenchmarkResults> doAutoTuneThreads(
  const SearchParams& params,
  const CompactSgf& sgf,
  int numPositionsPerGame,
  NNEvaluator*& nnEval,
  double secondsPerGameMove,
  const std::function<void(int)>& reallocateNNEvalWithEnoughBatchSize,
  const std::function<void(int)>& prepareNNEvalForNumThreads
);

// How the benchmark chooses the batch size to test at each thread count. Without a batch size
// flag it mirrors what the backend's own policy would derive, so that measurements match what a
// user gets by only setting numSearchThreads in their config, and additionally tests half batch
// size at the final recommended thread count on backends with dynamic batching (the AND_HALF
// variant). BACKEND_DEFAULT is the same sweep without that extra test.
enum class BatchSizeScheme { BACKEND_DEFAULT_AND_HALF, BACKEND_DEFAULT, EXACT, HALF_THREADS };

static bool usesBackendDefaultSizing(BatchSizeScheme scheme) {
  return scheme == BatchSizeScheme::BACKEND_DEFAULT || scheme == BatchSizeScheme::BACKEND_DEFAULT_AND_HALF;
}

// Outcome of the extra tests run at the final recommended thread count: whether 2 NN server
// threads per GPU (CUDA and ROCm backends only) and/or half batch size (any backend with
// dynamic batching) measured enough faster to recommend.
struct ExtraGpuTuneResult {
  bool recommendTwoServerThreadsPerGpu = false;
  bool recommendHalfBatchSize = false;
  int halfBatchSize = -1;
  std::vector<int> origGpuIdxByServerThread;
};

static ExtraGpuTuneResult doExtraGpuTuning(
  const SearchParams& params,
  const CompactSgf& sgf,
  int numPositionsPerGame,
  NNEvaluator*& nnEval,
  Logger& logger,
  double secondsPerGameMove,
  int bestThreads,
  bool testServerThreads,
  bool testHalfBatch,
  NeuralNet::BatchPolicy backendPolicy,
  const std::function<void(int)>& prepareNNEvalForNumThreads
);
static void printExtraGpuTuningAdvice(ConfigParser& cfg, const ExtraGpuTuneResult& extra);

// -half-batch-size means half the search threads, rounding up. On fixed-shape backends this goes
// through computeFixedShapeMaxBatchSize, so it gets the same floor, which on ONNX keeps the flag
// from requesting batch size 1.
static int computeHalfBatchSize(NeuralNet::BatchPolicy backendPolicy, int numThreads) {
  if(backendPolicy == NeuralNet::BatchPolicy::FixedShape)
    return Setup::computeFixedShapeMaxBatchSize(numThreads, 1);
  return (numThreads+1)/2;
}

static int computeThreadsPerDevice(const NNEvaluator* nnEval) {
  const int numDevices = std::max(1, nnEval->getNumGpus());
  return std::max(1, (nnEval->getNumServerThreads() + numDevices - 1) / numDevices);
}

static int computeDesiredBatchSize(
  BatchSizeScheme scheme,
  int fixedBatchSize,
  NeuralNet::BatchPolicy backendPolicy,
  const NNEvaluator* nnEval,
  int numThreads
) {
  if(scheme == BatchSizeScheme::EXACT)
    return fixedBatchSize;
  if(scheme == BatchSizeScheme::HALF_THREADS)
    return computeHalfBatchSize(backendPolicy, numThreads);
  // BACKEND_DEFAULT: mirror what the backend's policy would derive for this thread count.
  // For a fixed-shape backend this is the batch size to rebuild the evaluator with (see
  // prepareNNEvalForNumThreads), so that low thread counts are not measured paying for
  // full-size padded batches that a normal run would never allocate.
  if(backendPolicy == NeuralNet::BatchPolicy::FixedShape)
    return Setup::computeFixedShapeMaxBatchSize(numThreads, nnEval->getNumGpus(), computeThreadsPerDevice(nnEval));
  // Dynamic and CpuLocal backends just run with the allocated max as a cap and actual batch
  // sizes float below it, so there is nothing to vary per thread count.
  return nnEval->getMaxBatchSize();
}

// On Metal, unless metalPadBatch is set, whether the config sets nnMaxBatchSize also decides whether
// GPU batches are padded, so following the nnMaxBatchSize advice could change that as well.
static void printMetalPadBatchNote(ConfigParser& cfg, NeuralNet::BatchPolicy backendPolicy) {
#ifdef USE_METAL_BACKEND
  if(cfg.contains("metalPadBatch"))
    return;
  const bool padded = backendPolicy == NeuralNet::BatchPolicy::FixedShape;
  cout << "NOTE: On Metal, adding or removing nnMaxBatchSize in your config also turns GPU batch padding on or off. "
       << "This benchmark ran with padding " << (padded ? "on" : "off")
       << ", so if you change nnMaxBatchSize, also set metalPadBatch = " << (padded ? "true" : "false")
       << " to keep it that way." << endl;
#else
  (void)cfg;
  (void)backendPolicy;
#endif
}

// Printed at the end of the benchmark: how to make normal runs use the batch sizing that was
// actually measured.
static void printBatchSizeAdvice(
  ConfigParser& cfg,
  const NNEvaluator* nnEval,
  NeuralNet::BatchPolicy backendPolicy,
  BatchSizeScheme scheme,
  int fixedBatchSize,
  int exampleNumThreads
) {
  const bool configHasBatchSize = cfg.contains("nnMaxBatchSize");
  const string configBatchSizeStr = configHasBatchSize ? cfg.getString("nnMaxBatchSize") : string();

  if(backendPolicy == NeuralNet::BatchPolicy::CpuLocal) {
    // This backend ignores nnMaxBatchSize in configs entirely, so no config edit can match a flag.
    if(!usesBackendDefaultSizing(scheme))
      cout << "NOTE: You overrode the batch size for this benchmark, but this CPU backend ignores nnMaxBatchSize in configs, so normal runs cannot be configured to match what was measured." << endl;
    if(configHasBatchSize)
      cout << "NOTE: Your config sets nnMaxBatchSize = " << configBatchSizeStr << ", but this CPU backend ignores it. You can delete it." << endl;
    return;
  }

  // -half-batch-size coincides with the fixed-shape default when there is one device and one
  // server thread per device (the floor is shared), so treat it as the default rather than as
  // an override.
  const bool matchesBackendDefault =
    usesBackendDefaultSizing(scheme) ||
    (scheme == BatchSizeScheme::HALF_THREADS && backendPolicy == NeuralNet::BatchPolicy::FixedShape &&
     computeHalfBatchSize(backendPolicy, exampleNumThreads) == Setup::computeFixedShapeMaxBatchSize(exampleNumThreads, nnEval->getNumGpus(), computeThreadsPerDevice(nnEval)));

  if(!matchesBackendDefault) {
    if(scheme == BatchSizeScheme::EXACT)
      cout << "NOTE: You overrode this benchmark's batch sizing with -fixed-batch-size. To make normal runs match what was measured, set nnMaxBatchSize = "
           << fixedBatchSize << " in your config." << endl;
    else
      cout << "NOTE: You overrode this benchmark's batch sizing with -half-batch-size. To make normal runs match what was measured, set nnMaxBatchSize in your config to half the numSearchThreads you choose, rounding up (e.g. "
           << computeHalfBatchSize(backendPolicy, exampleNumThreads) << " if you use " << exampleNumThreads << " threads)." << endl;
    if(configHasBatchSize)
      cout << "(Your config currently sets nnMaxBatchSize = " << configBatchSizeStr << ".)" << endl;
    else
      cout << "(Your config does not currently set nnMaxBatchSize.)" << endl;
    printMetalPadBatchNote(cfg, backendPolicy);
  }
  else if(configHasBatchSize) {
    cout << "WARNING: Your config hardcodes nnMaxBatchSize = " << configBatchSizeStr
         << ", but this benchmark used the batch size this backend derives from the number of threads." << endl;
    if(backendPolicy == NeuralNet::BatchPolicy::FixedShape) {
      const int tpd = computeThreadsPerDevice(nnEval);
      cout << "To make normal runs match what was measured, delete nnMaxBatchSize from your config (recommended), or set it to "
           << (tpd <= 1 ? string("half") : ("1/" + Global::intToString(tpd + 1) + " of"))
           << " the numSearchThreads each device serves, rounding up (e.g. "
           << Setup::computeFixedShapeMaxBatchSize(exampleNumThreads, nnEval->getNumGpus(), tpd) << " if you use " << exampleNumThreads << " threads)." << endl;
    }
    else
      cout << "To make normal runs match what was measured, delete nnMaxBatchSize from your config (recommended), or set it to at least the numSearchThreads you choose." << endl;
    printMetalPadBatchNote(cfg, backendPolicy);
  }
}

#ifdef USE_EIGEN_BACKEND
static const int64_t defaultMaxVisits = 80;
#else
static const int64_t defaultMaxVisits = 800;
#endif

static constexpr double defaultSecondsPerGameMove = 5.0;
static const int ternarySearchInitialMax = 32;

int MainCmds::benchmark(const vector<string>& args) {
  Board::initHash();
  ScoreValue::initTables();

  ConfigParser cfg;
  string modelFile;
  string sgfFile;
  int boardSize;
  int64_t maxVisits;
  vector<int> numThreadsToTest;
  int numPositionsPerGame;
  bool autoTuneThreads;
  int fixedBatchSize;
  bool useHalfBatchSize;
  bool noServerThreadTest;
  bool noHalfBatchSizeTest;
  //A backend may do one-time work the first few times it sees a batch size. For example, the CUDA
  //backend builds a CUDA graph for each batch size. Having that work done at startup keeps it out of
  //the timings.
  bool warmupForTiming;
  double secondsPerGameMove;
  try {
    KataGoCommandLine cmd("Benchmark with gtp config to test speed with different numbers of threads.");
    cmd.addConfigFileArg(KataGoCommandLine::defaultGtpConfigFileName(),"gtp_example.cfg");
    cmd.addModelFileArg();
    TCLAP::ValueArg<long> visitsArg("v","visits","How many visits to use per search (default " + Global::int64ToString(defaultMaxVisits) + ")",false,(long)defaultMaxVisits,"VISITS");
    TCLAP::ValueArg<string> threadsArg("t","threads","Test these many threads, comma-separated, e.g. '4,8,12,16' ",false,"","THREADS");
    TCLAP::ValueArg<int> numPositionsPerGameArg("n","numpositions","How many positions to sample from a game (default 10)",false,10,"NUM");
    TCLAP::ValueArg<string> sgfFileArg("","sgf", "Optional game to sample positions from (default: uses a built-in-set of positions)",false,string(),"FILE");
    TCLAP::ValueArg<int> boardSizeArg(
      "","boardsize",
      "Size of board to benchmark on (" +
      Global::intToString(TestCommon::MIN_BENCHMARK_SGF_DATA_SIZE) + "-" +
      Global::intToString(TestCommon::MAX_BENCHMARK_SGF_DATA_SIZE) + "), default " +
      Global::intToString(TestCommon::DEFAULT_BENCHMARK_SGF_DATA_SIZE),
      false,-1,"SIZE"
    );
    TCLAP::SwitchArg autoTuneThreadsArg("s","tune","Automatically search for the optimal number of threads (default if not specifying specific numbers of threads)");
    TCLAP::ValueArg<int> fixedBatchSizeArg("","fixed-batch-size","Set max batch size to this fixed value",false,-1,"NUM");
    TCLAP::SwitchArg halfBatchSizeArg("","half-batch-size","Set max batch size to half of the number of threads");
    TCLAP::SwitchArg noServerThreadTestArg("","no-server-thread-test","Skip the extra test of 2 NN server threads per GPU at the recommended number of threads");
    TCLAP::SwitchArg noHalfBatchSizeTestArg("","no-half-batch-size-test","Skip the extra test of half batch size at the recommended number of threads");
    TCLAP::SwitchArg noTimingWarmupArg("","no-timing-warmup","Skip the extra neural net warmup at startup that makes the timings more accurate on some backends");
    TCLAP::ValueArg<double> secondsPerGameMoveArg(
      "i","time",
      "Typical amount of time per move spent while playing, in seconds (default " +
      Global::doubleToString(defaultSecondsPerGameMove) + ")",
      false,defaultSecondsPerGameMove,"SECONDS"
    );
    cmd.add(visitsArg);
    cmd.add(threadsArg);
    cmd.add(numPositionsPerGameArg);

    cmd.setShortUsageArgLimit();

    cmd.addOverrideConfigArg();

    cmd.add(sgfFileArg);
    cmd.add(boardSizeArg);
    cmd.add(autoTuneThreadsArg);
    cmd.add(fixedBatchSizeArg);
    cmd.add(halfBatchSizeArg);
    cmd.add(noServerThreadTestArg);
    cmd.add(noHalfBatchSizeTestArg);
    cmd.add(noTimingWarmupArg);
    cmd.add(secondsPerGameMoveArg);
    cmd.parseArgs(args);

    modelFile = cmd.getModelFile();
    sgfFile = sgfFileArg.getValue();
    boardSize = boardSizeArg.getValue();
    maxVisits = (int64_t)visitsArg.getValue();
    string desiredThreadsStr = threadsArg.getValue();
    numPositionsPerGame = numPositionsPerGameArg.getValue();
    autoTuneThreads = autoTuneThreadsArg.getValue();
    fixedBatchSize = fixedBatchSizeArg.getValue();
    useHalfBatchSize = halfBatchSizeArg.getValue();
    noServerThreadTest = noServerThreadTestArg.getValue();
    noHalfBatchSizeTest = noHalfBatchSizeTestArg.getValue();
    warmupForTiming = !noTimingWarmupArg.getValue();
    secondsPerGameMove = secondsPerGameMoveArg.getValue();

    if(boardSize != -1 && sgfFile != "")
      throw StringError("Cannot specify both -sgf and -boardsize at the same time");
    if(boardSize != -1 && (boardSize < TestCommon::MIN_BENCHMARK_SGF_DATA_SIZE || boardSize > TestCommon::MAX_BENCHMARK_SGF_DATA_SIZE))
      throw StringError("Board size to test: invalid value " + Global::intToString(boardSize));
    if(maxVisits <= 1 || maxVisits >= 1000000000)
      throw StringError("Number of visits to use: invalid value " + Global::int64ToString(maxVisits));
    if(numPositionsPerGame <= 0 || numPositionsPerGame > 100000)
      throw StringError("Number of positions per game to use: invalid value " + Global::intToString(numPositionsPerGame));
    if(secondsPerGameMove <= 0 || secondsPerGameMove > 1000000)
      throw StringError("Number of seconds per game move to assume: invalid value " + Global::doubleToString(secondsPerGameMove));
    if(desiredThreadsStr != "" && autoTuneThreads)
      throw StringError("Cannot both automatically tune threads and specify fixed exact numbers of threads to test");
    if(fixedBatchSize != -1 && (fixedBatchSize <= 0 || fixedBatchSize > 65535))
      throw StringError("Invalid value for fixed batch size");
    if(fixedBatchSize != -1 && useHalfBatchSize)
      throw StringError("Cannot specify both fixed batch size and use half batch size");

    //Apply default
    if(desiredThreadsStr == "")
      autoTuneThreads = true;

    if(!autoTuneThreads) {
      vector<string> desiredThreadsPieces = Global::split(desiredThreadsStr,',');
      for(int i = 0; i<desiredThreadsPieces.size(); i++) {
        string s = Global::trim(desiredThreadsPieces[i]);
        if(s == "")
          continue;
        int desiredThreads;
        bool suc = Global::tryStringToInt(s,desiredThreads);
        if(!suc || desiredThreads <= 0 || desiredThreads > 4096)
          throw StringError("Number of threads to use: invalid value: " + s);
        numThreadsToTest.push_back(desiredThreads);
      }

      if(numThreadsToTest.size() <= 0) {
        throw StringError("Must specify at least one valid value for -threads");
      }
    }

    cmd.getConfig(cfg);
  }
  catch (TCLAP::ArgException &e) {
    cerr << "Error: " << e.error() << " for argument " << e.argId() << endl;
    return 1;
  }

  const bool logToStdoutDefault = true;
  Logger logger(&cfg, logToStdoutDefault);
  logger.write("Loading model and initializing benchmark...");

  std::unique_ptr<CompactSgf> sgf;
  if(sgfFile != "") {
    sgf = CompactSgf::loadFile(sgfFile);
  }
  else {
    if(boardSize == -1) {
      int defaultBoardXSize = TestCommon::DEFAULT_BENCHMARK_SGF_DATA_SIZE;
      int defaultBoardYSize = TestCommon::DEFAULT_BENCHMARK_SGF_DATA_SIZE;
      Setup::loadDefaultBoardXYSize(cfg,logger,defaultBoardXSize,defaultBoardYSize);
      boardSize = std::max(defaultBoardXSize,defaultBoardYSize);
    }
    logger.write("Testing with default positions for board size: " + Global::intToString(boardSize));
    string sgfData = TestCommon::getBenchmarkSGFData(boardSize);
    sgf = CompactSgf::parse(sgfData);
  }

  SearchParams params = Setup::loadSingleParams(cfg,Setup::SETUP_FOR_BENCHMARK);
  params.maxVisits = maxVisits;
  params.maxPlayouts = maxVisits;
  params.maxTime = 1e20;
  params.searchFactorAfterOnePass = 1.0;
  params.searchFactorAfterTwoPass = 1.0;

  Setup::initializeSession(cfg);

  const NeuralNet::BatchPolicy backendPolicy = NeuralNet::getBatchPolicy(cfg);
  const BatchSizeScheme batchSizeScheme =
    fixedBatchSize != -1 ? BatchSizeScheme::EXACT :
    useHalfBatchSize ? BatchSizeScheme::HALF_THREADS :
    noHalfBatchSizeTest ? BatchSizeScheme::BACKEND_DEFAULT :
    BatchSizeScheme::BACKEND_DEFAULT_AND_HALF;

  // Like numSearchThreads, any nnMaxBatchSize in the config is ignored while sweeping.
  if(cfg.contains("nnMaxBatchSize"))
    cout << "NOTE: Your config hardcodes nnMaxBatchSize = " + cfg.getString("nnMaxBatchSize") + ". This benchmark ignores it, and the notes at the end say how to keep it consistent with what was measured." << endl;
  if(batchSizeScheme == BatchSizeScheme::EXACT)
    cout << "Batch sizing: testing with exact batch size " << fixedBatchSize << "." << endl;
  else if(batchSizeScheme == BatchSizeScheme::HALF_THREADS)
    cout << "Batch sizing: testing with max batch size = half the number of search threads, rounded up." << endl;

  int maxNumThreadsForCurrentNNEval = -1;
  NNEvaluator* nnEval = NULL;
  auto reallocateNNEvalWithEnoughBatchSize = [&](int maxNumThreads) {
    // On a fixed-shape backend prepareNNEvalForNumThreads rebuilds per tested thread count anyway,
    // so growing the allocation up front would only build an evaluator that is thrown away.
    if(backendPolicy == NeuralNet::BatchPolicy::FixedShape && nnEval != NULL)
      return;
    // An evaluator built for more threads already serves fewer, as within each round of the thread search.
    if(nnEval != NULL && maxNumThreads <= maxNumThreadsForCurrentNNEval)
      return;
    if(nnEval != NULL)
      delete nnEval;
    Setup::MaxBatchSizeRequest request =
      batchSizeScheme == BatchSizeScheme::EXACT ? Setup::MaxBatchSizeRequest::explicitSize(fixedBatchSize) :
      batchSizeScheme == BatchSizeScheme::HALF_THREADS ? Setup::MaxBatchSizeRequest::explicitSize(computeHalfBatchSize(backendPolicy, maxNumThreads)) :
      Setup::MaxBatchSizeRequest::fromConcurrency();
    nnEval = createNNEval(maxNumThreads, request, *sgf, modelFile, logger, cfg, params, warmupForTiming);
    maxNumThreadsForCurrentNNEval = maxNumThreads;
  };
  auto getDesiredBatchSize = [&](int currentNumThreads) {
    testAssert(nnEval != NULL);
    return computeDesiredBatchSize(batchSizeScheme, fixedBatchSize, backendPolicy, nnEval, currentNumThreads);
  };
  // Put the evaluator in the state a fresh run at this thread count would have. How much must be
  // recreated depends on the backend:
  //  - FixedShape: rebuild the whole evaluator. Its session is only ever fast at the first batch
  //    shape it runs, so per-thread-count batch sizes cannot be applied to a live evaluator.
  //  - Eigen: kill and respawn the server threads, since they are the CPU workers and their count
  //    normally derives from the concurrency at creation. This is a no-op on other backends.
  //  - Dynamic: nothing to recreate, and rebuilding can be very expensive, e.g. TensorRT. The row
  //    cap below is the only per-thread-count state, and is a no-op right after a rebuild.
  auto prepareNNEvalForNumThreads = [&](int numThreads) {
    testAssert(nnEval != NULL);
    const int desiredBatchSize = getDesiredBatchSize(numThreads);
    if(backendPolicy == NeuralNet::BatchPolicy::FixedShape && nnEval->getMaxBatchSize() != desiredBatchSize) {
      cout << "(Rebuilding neural net evaluator for " << numThreads << " threads, batch size " << desiredBatchSize << ")" << endl;
      Setup::MaxBatchSizeRequest request =
        usesBackendDefaultSizing(batchSizeScheme) ? Setup::MaxBatchSizeRequest::fromConcurrency() :
        Setup::MaxBatchSizeRequest::explicitSize(desiredBatchSize);
      delete nnEval;
      nnEval = NULL;
      nnEval = createNNEval(numThreads, request, *sgf, modelFile, logger, cfg, params, warmupForTiming);
      maxNumThreadsForCurrentNNEval = numThreads;
    }
    respawnEigenServerThreadsForNumThreads(nnEval,logger,params,*sgf,backendPolicy,numThreads);
    nnEval->setMaxRowsToSendPerBatch(desiredBatchSize);
  };

  if(!autoTuneThreads) {
    int maxThreads = 1;
    for(int i = 0; i<numThreadsToTest.size(); i++) {
      maxThreads = std::max(maxThreads,numThreadsToTest[i]);
    }
    reallocateNNEvalWithEnoughBatchSize(maxThreads);
  }
  else
    reallocateNNEvalWithEnoughBatchSize(ternarySearchInitialMax);

  logger.write("Loaded config " + cfg.getFileName());
  logger.write("Loaded model "+ modelFile);

  cout << endl;
  cout << "Testing using " << maxVisits << " visits." << endl;
  if(maxVisits == defaultMaxVisits) {
    cout << "  If you have a good GPU, you might increase this using \"-visits N\" to get more accurate results." << endl;
    cout << "  If you have a weak GPU and this is taking forever, you can decrease it instead to finish the benchmark faster." << endl;
  }

  cout << endl;

#ifdef USE_CUDA_BACKEND
  cout << "Your GTP config is currently set to cudaUseFP16 = " << nnEval->getUsingFP16Mode().toString() << endl;
  if(nnEval->getUsingFP16Mode() == enabled_t::False)
    cout << "If you have a strong GPU capable of FP16 tensor cores (e.g. RTX2080) setting this to true may give a large performance boost." << endl;
#endif
#ifdef USE_TENSORRT_BACKEND
  cout << "Your GTP config is currently set to trtUseFP16 = " << nnEval->getUsingFP16Mode().toString() << endl;
  if(nnEval->getUsingFP16Mode() == enabled_t::False)
    cout << "If you have a strong GPU capable of FP16 tensor cores (e.g. RTX2080) setting this to true may give a large performance boost." << endl;
#endif
#ifdef USE_METAL_BACKEND
  cout << "You are currently using the Metal version of KataGo." << endl;
#endif
#ifdef USE_OPENCL_BACKEND
  cout << "You are currently using the OpenCL version of KataGo." << endl;
  cout << "If you have a strong GPU capable of FP16 tensor cores (e.g. RTX2080), "
       << "using the Cuda version of KataGo instead may give a mild performance boost." << endl;
#endif
#ifdef USE_ROCM_BACKEND
  cout << "You are currently using the ROCm version of KataGo." << endl;
  cout << "Your GTP config is currently set to rocmUseFP16 = " << nnEval->getUsingFP16Mode().toString() << endl;
  if(nnEval->getUsingFP16Mode() == enabled_t::False)
    cout << "If you have a strong GPU capable of FP16 setting this to true may give a large performance boost." << endl;
#endif
#ifdef USE_EIGEN_BACKEND
  cout << "You are currently using the Eigen (CPU) version of KataGo. Due to having no GPU, it may be slow." << endl;
#endif
  cout << endl;
  cout << "Your GTP config is currently set to use numSearchThreads = " << params.numThreads << endl;

  vector<PlayUtils::BenchmarkResults> results;
  if(!autoTuneThreads) {
    results = doFixedTuneThreads(params,*sgf,numPositionsPerGame,nnEval,secondsPerGameMove,numThreadsToTest,true,prepareNNEvalForNumThreads);
  }
  else {
    results = doAutoTuneThreads(params,*sgf,numPositionsPerGame,nnEval,secondsPerGameMove,reallocateNNEvalWithEnoughBatchSize,prepareNNEvalForNumThreads);
  }

  int bestThreads = results.size() > 0 ? results[0].numThreads : 1;
  {
    double bestElo = -1e100;
    for(int i = 0; i<results.size(); i++) {
      double elo = results[i].computeEloEffect(secondsPerGameMove);
      if(elo > bestElo) {
        bestElo = elo;
        bestThreads = results[i].numThreads;
      }
    }
  }

  if(numThreadsToTest.size() > 1 || autoTuneThreads) {
    PlayUtils::BenchmarkResults::printEloComparison(results,secondsPerGameMove);

    cout << "If you care about performance, you may want to edit numSearchThreads in " << cfg.getFileName() << " based on the above results!" << endl;
    printBatchSizeAdvice(cfg,nnEval,backendPolicy,batchSizeScheme,fixedBatchSize,bestThreads);
#ifdef USE_EIGEN_BACKEND
    if(cfg.contains("numEigenThreadsPerModel")) {
      cout << "Note: Your numEigenThreadsPerModel is hardcoded to " + cfg.getString("numEigenThreadsPerModel") + ", this benchmark ignores it assumes that it is always set equal to the smaller of the number of search threads and the number of CPU cores on your computer when computing its performance stats." << endl;
    }
#endif

    cout << "If you intend to do much longer searches, configure the seconds per game move you expect with the '-time' flag and benchmark again." << endl;
    cout << "If you intend to do short or fixed-visit searches, use lower numSearchThreads for better strength, high threads will weaken strength." << endl;

    cout << "If interested see also other notes about performance and mem usage in the top of " << cfg.getFileName() << endl;
    cout << endl;
  }
  else {
    printBatchSizeAdvice(cfg,nnEval,backendPolicy,batchSizeScheme,fixedBatchSize,bestThreads);
  }

  {
    ExtraGpuTuneResult extra = doExtraGpuTuning(
      params,*sgf,numPositionsPerGame,nnEval,logger,secondsPerGameMove,bestThreads,
      !noServerThreadTest,
      batchSizeScheme == BatchSizeScheme::BACKEND_DEFAULT_AND_HALF,
      backendPolicy,prepareNNEvalForNumThreads
    );
    printExtraGpuTuningAdvice(cfg,extra);
  }

  delete nnEval;
  NeuralNet::globalCleanup();
  ScoreValue::freeTables();

  return 0;
}

static void warmStartNNEval(const CompactSgf& sgf, Logger& logger, const SearchParams& params, NNEvaluator* nnEval, Rand& seedRand) {
  Board board(sgf.xSize,sgf.ySize);
  Player nextPla = P_BLACK;
  BoardHistory hist(board,nextPla,Rules(),0,BoardHistoryModes());
  SearchParams thisParams = params;
  thisParams.numThreads = 1;
  thisParams.maxVisits = 5;
  thisParams.maxPlayouts = 5;
  thisParams.maxTime = 1e20;
  AsyncBot* bot = new AsyncBot(thisParams, nnEval, &logger, Global::uint64ToString(seedRand.nextUInt64()));
  bot->setPosition(nextPla,board,hist);
  bot->genMoveSynchronous(nextPla,TimeControls());
  delete bot;
}

static NNEvaluator* createNNEval(int maxNumThreads, Setup::MaxBatchSizeRequest maxBatchSizeRequest, const CompactSgf& sgf, const string& modelFile, Logger& logger, ConfigParser& cfg, const SearchParams& params, bool warmupForTiming) {
  int expectedConcurrentEvals = maxNumThreads;

  Rand seedRand;

  //For warm-starting the eigen backend (BatchPolicy::CpuLocal), we really don't need all that many
  //backend threads, which are determined via expectedConcurrentEvals. The real count for each tested
  //thread count is set afterward by respawnEigenServerThreadsForNumThreads.
  if(NeuralNet::getBatchPolicy(cfg) == NeuralNet::BatchPolicy::CpuLocal && expectedConcurrentEvals > 2)
    expectedConcurrentEvals = 2;

  const bool defaultRequireExactNNLen = true;
  const bool disableFP16 = false;
  const string expectedSha256 = "";
  NNEvaluator* nnEval = Setup::initializeNNEvaluator(
    modelFile,modelFile,expectedSha256,cfg,logger,seedRand,expectedConcurrentEvals,
    sgf.xSize,sgf.ySize,maxBatchSizeRequest,defaultRequireExactNNLen,disableFP16,
    Setup::SETUP_FOR_BENCHMARK,
    warmupForTiming
  );

  //Run on a sample position just to get any initialization and logs out of the way
  warmStartNNEval(sgf,logger,params,nnEval,seedRand);

  cout.flush();
  cerr.flush();
  //Sleep a bit to allow for nneval thread logs to finish
  std::this_thread::sleep_for(std::chrono::duration<double>(0.2));
  cout.flush();
  cerr.flush();
  cout << endl;

  return nnEval;
}

static void respawnEigenServerThreadsForNumThreads(NNEvaluator* nnEval, Logger& logger, const SearchParams& params, const CompactSgf& sgf, NeuralNet::BatchPolicy backendPolicy, int numThreads) {
  //CpuLocal currently exactly identifies the eigen backend, where by default numNNServerThreadsPerModel
  //is based on numSearchThreads, because the server threads are themselves the CPU workers doing the
  //compute. So reset the number of threads in the nnEval each time we change the search numthreads.
  if(backendPolicy != NeuralNet::BatchPolicy::CpuLocal)
    return;
  //Disable the logger to suppress the kill and respawn messages.
  logger.setDisabled(true);
  nnEval->killServerThreads();
  nnEval->setNumThreads(vector<int>(Setup::computeDefaultEigenBackendThreads(numThreads,logger),-1));
  nnEval->spawnServerThreads();
  //Also since we killed and respawned all the threads, re-warm them
  Rand seedRand;
  warmStartNNEval(sgf,logger,params,nnEval,seedRand);
  logger.setDisabled(false);
}

#if defined(USE_CUDA_BACKEND) || defined(USE_ROCM_BACKEND)
static void respawnServerThreadsWithGpuIdxs(
  NNEvaluator* nnEval, Logger& logger, const SearchParams& params, const CompactSgf& sgf, const vector<int>& gpuIdxByServerThread
) {
  //Disable the logger to suppress the kill and respawn and GPU startup messages.
  logger.setDisabled(true);
  nnEval->killServerThreads();
  nnEval->setNumThreads(gpuIdxByServerThread);
  nnEval->spawnServerThreads();
  //Re-warm the freshly spawned threads
  Rand seedRand;
  warmStartNNEval(sgf,logger,params,nnEval,seedRand);
  logger.setDisabled(false);
}
#endif

// Require at least this much speedup before recommending a more complex configuration over a
// simpler one, so that run-to-run noise doesn't flip the recommendation between runs.
static constexpr double extraTuneMinSpeedupFactor = 1.03;

static double visitsPerSecond(const PlayUtils::BenchmarkResults& result) {
  return result.totalVisits / (result.totalSeconds + 0.00001);
}

// Extra tests at the final recommended thread count: 2 NN server threads per GPU (CUDA and
// ROCm backends only), and half batch size on whichever server thread setup was faster (any
// backend with dynamic batching). Each variant is recommended only if it beats what it is
// compared against by extraTuneMinSpeedupFactor. When any test runs, leaves nnEval running
// the winning configuration.
static ExtraGpuTuneResult doExtraGpuTuning(
  const SearchParams& params,
  const CompactSgf& sgf,
  int numPositionsPerGame,
  NNEvaluator*& nnEval,
  Logger& logger,
  double secondsPerGameMove,
  int bestThreads,
  bool testServerThreads,
  bool testHalfBatch,
  NeuralNet::BatchPolicy backendPolicy,
  const std::function<void(int)>& prepareNNEvalForNumThreads
) {
  ExtraGpuTuneResult out;
  out.origGpuIdxByServerThread = nnEval->getGpuIdxByServerThread();

#if !(defined(USE_CUDA_BACKEND) || defined(USE_ROCM_BACKEND))
  // The server thread test is only supported and measured for the CUDA and ROCm backends.
  testServerThreads = false;
  (void)logger;
#endif
  // Capping the batch size below the search thread count only makes sense with dynamic
  // batching. Fixed-shape backends pad every batch to the allocated size, and CpuLocal
  // ignores batch size entirely.
  if(backendPolicy != NeuralNet::BatchPolicy::Dynamic)
    testHalfBatch = false;

  // Only test doubling when the current configuration runs one server thread per GPU. If some
  // GPU already has multiple threads, the user chose that deliberately and doubling further is
  // not a tradeoff this test covers.
  {
    std::set<int> distinctGpus(out.origGpuIdxByServerThread.begin(), out.origGpuIdxByServerThread.end());
    if(distinctGpus.size() != out.origGpuIdxByServerThread.size())
      testServerThreads = false;
  }
  // With 1 search thread there is at most one query in flight, so neither variant can help.
  const int halfBatchSize = computeHalfBatchSize(backendPolicy, bestThreads);
  if(halfBatchSize >= bestThreads)
    testHalfBatch = false;
  if(bestThreads < 2)
    testServerThreads = false;
  if(!testServerThreads && !testHalfBatch)
    return out;

  cout << "Running additional tests of a few other settings at numSearchThreads = " << bestThreads << "." << endl;

  SearchParams thisParams = params;
  thisParams.numThreads = bestThreads;
  prepareNNEvalForNumThreads(bestThreads);

  cout << "Re-measuring the current recommendation as a baseline:" << endl;
  PlayUtils::BenchmarkResults baseline = PlayUtils::benchmarkSearchOnPositionsAndPrint(
    thisParams,sgf,numPositionsPerGame,nnEval,NULL,secondsPerGameMove,false
  );

  PlayUtils::BenchmarkResults doubledResult;
  bool usingDoubled = false;
#if defined(USE_CUDA_BACKEND) || defined(USE_ROCM_BACKEND)
  if(testServerThreads) {
    cout << "Testing 2 NN server threads per GPU. This also uses more GPU memory, since each server thread keeps its own copy of the neural net:" << endl;
    vector<int> doubledGpuIdxs;
    for(int gpuIdx: out.origGpuIdxByServerThread) {
      doubledGpuIdxs.push_back(gpuIdx);
      doubledGpuIdxs.push_back(gpuIdx);
    }
    respawnServerThreadsWithGpuIdxs(nnEval,logger,params,sgf,doubledGpuIdxs);
    doubledResult = PlayUtils::benchmarkSearchOnPositionsAndPrint(
      thisParams,sgf,numPositionsPerGame,nnEval,&baseline,secondsPerGameMove,true
    );
    double speedup = visitsPerSecond(doubledResult) / (visitsPerSecond(baseline) + 0.00001);
    if(speedup >= extraTuneMinSpeedupFactor) {
      cout << Global::strprintf("2 NN server threads per GPU was %.1f%% faster, will recommend it.", 100.0*(speedup-1.0)) << endl;
      out.recommendTwoServerThreadsPerGpu = true;
      usingDoubled = true;
    }
    else {
      cout << Global::strprintf(
        "2 NN server threads per GPU was not at least %.0f%% faster (measured %+.1f%%), keeping 1.",
        100.0*(extraTuneMinSpeedupFactor-1.0), 100.0*(speedup-1.0)) << endl;
      respawnServerThreadsWithGpuIdxs(nnEval,logger,params,sgf,out.origGpuIdxByServerThread);
    }
  }
#endif

  if(testHalfBatch) {
    const PlayUtils::BenchmarkResults& compareTo = usingDoubled ? doubledResult : baseline;
    cout << "Testing a max batch size of " << halfBatchSize << ", half the search threads, which can pipeline better on some GPUs:" << endl;
    nnEval->setMaxRowsToSendPerBatch(halfBatchSize);
    PlayUtils::BenchmarkResults halfResult = PlayUtils::benchmarkSearchOnPositionsAndPrint(
      thisParams,sgf,numPositionsPerGame,nnEval,&compareTo,secondsPerGameMove,true
    );
    double speedup = visitsPerSecond(halfResult) / (visitsPerSecond(compareTo) + 0.00001);
    if(speedup >= extraTuneMinSpeedupFactor) {
      cout << Global::strprintf("Half batch size was %.1f%% faster, will recommend it.", 100.0*(speedup-1.0)) << endl;
      out.recommendHalfBatchSize = true;
      out.halfBatchSize = halfBatchSize;
    }
    else {
      cout << Global::strprintf(
        "Half batch size was not at least %.0f%% faster (measured %+.1f%%), keeping the default.",
        100.0*(extraTuneMinSpeedupFactor-1.0), 100.0*(speedup-1.0)) << endl;
      nnEval->setMaxRowsToSendPerBatch(nnEval->getMaxBatchSize());
    }
  }
  cout << endl;
  return out;
}

// Printed by the benchmark command after the extra tests, telling the user the config edits
// that reproduce any variant that measured faster.
static void printExtraGpuTuningAdvice(ConfigParser& cfg, const ExtraGpuTuneResult& extra) {
  // Only used for the server thread advice, which only triggers on the CUDA and ROCm backends.
#if defined(USE_CUDA_BACKEND)
  const string deviceKeyPrefix = "cuda";
#elif defined(USE_ROCM_BACKEND)
  const string deviceKeyPrefix = "rocm";
#else
  const string deviceKeyPrefix = "";
#endif
  if(extra.recommendTwoServerThreadsPerGpu) {
    const std::vector<int>& origGpuIdxs = extra.origGpuIdxByServerThread;
    bool anyExplicitDevice = false;
    for(int gpuIdx: origGpuIdxs)
      if(gpuIdx >= 0)
        anyExplicitDevice = true;
    if(!anyExplicitDevice) {
      // All threads use the backend's default device selection, so doubling the count alone
      // reproduces the tested configuration.
      cout << "ADDITIONAL RECOMMENDATION: 2 NN server threads per GPU measured faster. To use this, set numNNServerThreadsPerModel = "
           << (2 * origGpuIdxs.size()) << " in your config. Note that it also increases GPU memory usage." << endl;
    }
    else {
      // Emit explicit per-thread device keys for every device that was explicitly selected.
      // Doubling the thread count alone would be wrong here, since threads beyond the ones the
      // config's per-thread keys cover would fall through to the backend's default device.
      cout << "ADDITIONAL RECOMMENDATION: 2 NN server threads per GPU measured faster. To use this, set the following in your config (note that it also increases GPU memory usage):" << endl;
      cout << "  numNNServerThreadsPerModel = " << (2 * origGpuIdxs.size()) << endl;
      int threadIdx = 0;
      for(int gpuIdx: origGpuIdxs) {
        for(int j = 0; j<2; j++) {
          if(gpuIdx >= 0)
            cout << "  " << deviceKeyPrefix << "DeviceToUseThread" << threadIdx << " = " << gpuIdx << endl;
          threadIdx += 1;
        }
      }
      // The thread numbering changes when the count doubles, so any per-thread key the user
      // leaves in place under a name or index not overwritten by the block above would bind to
      // the wrong thread.
      cout << "Also remove any per-thread device settings your config currently has, if any, other than the ones above." << endl;
      // Model-scoped device keys like cudaDeviceToUseModel0Thread1 take priority over the plain
      // per-thread keys advised above, so a config using them would only half-apply the advice.
      // Rare, so only mention it when such keys are present. The benchmark only ever runs one
      // model, so Model0 is the only index that can matter here.
      if(cfg.containsAnyKeyContaining("ToUseModel0"))
        cout << "Note: your config selects devices using keys with \"Model0\" in the name. Those take priority over the keys above, so update or remove those too." << endl;
    }
  }
  if(extra.recommendHalfBatchSize) {
    cout << "ADDITIONAL RECOMMENDATION: a smaller batch size measured faster. To use this, set nnMaxBatchSize = " << extra.halfBatchSize
         << " in your config. This is half of numSearchThreads rounded up, so update it if you change numSearchThreads." << endl;
    if(cfg.contains("nnMaxBatchSize"))
      cout << "Your config currently sets nnMaxBatchSize = " << cfg.getString("nnMaxBatchSize")
           << ". Replace it with " << extra.halfBatchSize << ". This supersedes any earlier note in this output about deleting it." << endl;
  }
}

static vector<PlayUtils::BenchmarkResults> doFixedTuneThreads(
  const SearchParams& params,
  const CompactSgf& sgf,
  int numPositionsPerGame,
  NNEvaluator*& nnEval,
  double secondsPerGameMove,
  const vector<int>& numThreadsToTest,
  bool printElo,
  const std::function<void(int)>& prepareNNEvalForNumThreads
) {
  vector<PlayUtils::BenchmarkResults> results;

  if(numThreadsToTest.size() > 1)
    cout << "Testing different numbers of threads (board size " << sgf.xSize << "x" << sgf.ySize << "): " << endl;
  else
    cout << "Testing (board size " << sgf.xSize << "x" << sgf.ySize << "): " << endl;

  for(int i = 0; i<numThreadsToTest.size(); i++) {
    const PlayUtils::BenchmarkResults* baseline = (i == 0) ? NULL : &results[0];
    SearchParams thisParams = params;
    prepareNNEvalForNumThreads(numThreadsToTest[i]);
    thisParams.numThreads = numThreadsToTest[i];
    PlayUtils::BenchmarkResults result = PlayUtils::benchmarkSearchOnPositionsAndPrint(
      thisParams,
      sgf,
      numPositionsPerGame,
      nnEval,
      baseline,
      secondsPerGameMove,
      printElo
    );
    results.push_back(result);
  }
  cout << endl;
  return results;
}

static vector<PlayUtils::BenchmarkResults> doAutoTuneThreads(
  const SearchParams& params,
  const CompactSgf& sgf,
  int numPositionsPerGame,
  NNEvaluator*& nnEval,
  double secondsPerGameMove,
  const std::function<void(int)>& reallocateNNEvalWithEnoughBatchSize,
  const std::function<void(int)>& prepareNNEvalForNumThreads
) {
  vector<PlayUtils::BenchmarkResults> results;

  cout << "Automatically trying different numbers of threads to home in on the best (board size " << sgf.xSize << "x" << sgf.ySize << "): " << endl;
  cout << endl;

  map<int, PlayUtils::BenchmarkResults> resultCache; // key is threads

  auto getResult = [&](int numThreads) {
    if(resultCache.find(numThreads) == resultCache.end()) {
      const PlayUtils::BenchmarkResults* baseline = NULL;
      bool printElo = false;
      SearchParams thisParams = params;
      prepareNNEvalForNumThreads(numThreads);
      thisParams.numThreads = numThreads;
      PlayUtils::BenchmarkResults result = PlayUtils::benchmarkSearchOnPositionsAndPrint(
        thisParams,
        sgf,
        numPositionsPerGame,
        nnEval,
        baseline,
        secondsPerGameMove,
        printElo
      );
      resultCache[numThreads] = result;
    }
    return resultCache[numThreads];
  };

  // There is a special ternary search on the integers that converges faster,
  // but since the function of threads -> elo is not perfectly convex (too noisy)
  // we will use the traditional ternary search.

  // Restrict to thread counts that are {1,2,3,4,5} * power of 2
  vector<int> possibleNumbersOfThreads;
  int twopow = 1;
  for(int i = 0; i < 20; i++) {
    // 5 * (2 ** 17) is way more than enough; 17 because we only add odd multiples to the vector, evens are just other powers of two.
    possibleNumbersOfThreads.push_back(twopow);
    possibleNumbersOfThreads.push_back(twopow * 3);
    possibleNumbersOfThreads.push_back(twopow * 5);
    twopow *= 2;
  }

  sort(possibleNumbersOfThreads.begin(), possibleNumbersOfThreads.end());

  //Adjusted for number of GPUs - it makes no sense to test low values if you have lots of GPUs
  int ternarySearchMin = nnEval->getNumGpus();
  int ternarySearchMax = (int)round(ternarySearchInitialMax * 0.5 * (1 + nnEval->getNumGpus()));
  if(ternarySearchMax < ternarySearchMin * 4)
    ternarySearchMax = ternarySearchMin * 4;

  while(true) {
    reallocateNNEvalWithEnoughBatchSize(ternarySearchMax);
    cout << endl;

    int start = 0;
    int end = (int)possibleNumbersOfThreads.size()-1;
    for(int i = 0; i < possibleNumbersOfThreads.size(); i++) {
      if(possibleNumbersOfThreads[i] < ternarySearchMin) {
        start = i + 1;
      }
      if(possibleNumbersOfThreads[i] > ternarySearchMax) {
        end = i - 1;
        break;
      }
    }
    if(start > end)
      start = end;

    cout << "Possible numbers of threads to test: ";
    for(int i = start; i <= end; i++) {
      cout << possibleNumbersOfThreads[i] << ", ";
    }
    cout << endl;
    cout << endl;

    while(start <= end) {
      int firstMid = start + (end - start) / 3;
      int secondMid = end - (end - start) / 3;

      double effect1 = getResult(possibleNumbersOfThreads[firstMid]).computeEloEffect(secondsPerGameMove);
      double effect2 = getResult(possibleNumbersOfThreads[secondMid]).computeEloEffect(secondsPerGameMove);
      if(effect1 < effect2)
        start = firstMid + 1;
      else
        end = secondMid - 1;
    }

    double bestElo = 0;
    int bestThreads = 0;

    results.clear();
    for(auto it : resultCache) {
      PlayUtils::BenchmarkResults result = it.second;
      double elo = result.computeEloEffect(secondsPerGameMove);
      results.push_back(result);

      if(elo > bestElo) {
        bestThreads = result.numThreads;
        bestElo = elo;
      }
    }

    //If our optimal thread count is in the top 2/3 of the maximum search limit, increase the search limit and repeat.
    if(3 * bestThreads > 2 * ternarySearchMax && ternarySearchMax < 5000) {
      ternarySearchMin = ternarySearchMax / 2;
      ternarySearchMax = ternarySearchMax * 2 + 32;
      cout << endl << endl << "Optimal number of threads is fairly high, increasing the search limit and trying again." << endl << endl;
      continue;
    }
    else {
      cout << endl << endl << "Ordered summary of results: " << endl << endl;
      for(int i = 0; i<results.size(); i++) {
        cout << results[i].toStringWithElo(i == 0 ? NULL : &results[0], secondsPerGameMove) << endl;
      }
      cout << endl;
      break;
    }
  }

  return results;
}

//The settings that genconfig's performance tuning chooses.
struct TunedSettings {
  int numSearchThreads = -1;
  int serverThreadsPerDevice = 1;
  int nnMaxBatchSize = -1;
};

//Read the tuned settings back from a config written earlier by genconfig.
//Returns false if the config has no numSearchThreads or could not be parsed.
static bool loadTunedSettings(const string& configFile, TunedSettings& ret) {
  try {
    ConfigParser cfg(configFile);
    ret.numSearchThreads = cfg.getInt("numSearchThreads",1,4096);
    if(cfg.contains("nnMaxBatchSize"))
      ret.nnMaxBatchSize = cfg.getInt("nnMaxBatchSize",1,65535);
    //genconfig writes numNNServerThreadsPerModel = (number of devices) * (server threads per device), with a
    //device key for each server thread when devices were selected explicitly.
    int numServerThreads = cfg.contains("numNNServerThreadsPerModel") ? cfg.getInt("numNNServerThreadsPerModel",1,1024) : 1;
    std::set<int> devices;
    for(int i = 0; i<numServerThreads; i++) {
      for(const string& prefix: Setup::getBackendPrefixes()) {
        string key = prefix + "DeviceToUseThread" + Global::intToString(i);
        if(cfg.contains(key))
          devices.insert(cfg.getInt(key,0,1023));
      }
    }
    ret.serverThreadsPerDevice = std::max(1, numServerThreads / std::max(1, (int)devices.size()));
    return true;
  }
  catch(const StringError&) {
    return false;
  }
}

int MainCmds::genconfig(const vector<string>& args, const string& firstCommand) {
  Board::initHash();
  ScoreValue::initTables();

  string outputFile;
  string modelFile;
  bool modelFileIsDefault;
  try {
    KataGoCommandLine cmd("Automatically generate and tune a new GTP config.");
    cmd.addModelFileArg();

    TCLAP::ValueArg<string> outputFileArg("","output","Path to write new config (default gtp.cfg)",false,string("gtp.cfg"),"FILE");
    cmd.add(outputFileArg);
    cmd.parseArgs(args);

    outputFile = outputFileArg.getValue();
    modelFile = cmd.getModelFile();
    modelFileIsDefault = cmd.modelFileIsDefault();
  }
  catch (TCLAP::ArgException &e) {
    cerr << "Error: " << e.error() << " for argument " << e.argId() << endl;
    return 1;
  }

  auto promptAndParseInput = [](const string& prompt, const std::function<void(const string&)>& parse) {
    while(true) {
      try {
        cout << prompt << std::flush;
        string line;
        if(std::getline(std::cin, line)) {
          parse(Global::trim(line));
          break;
        }
        else {
          break;
        }
      }
      catch(const StringError& err) {
        string what = err.what();
        what = Global::trim(what);
        if(what.length() > 0)
          cout << err.what() << endl;
      }
    }
    if(!std::cin) {
      throw StringError("Stdin was closed - failing and not generating a config");
    }
  };

  auto parseYN = [](const string& line, bool& b) {
    string s = Global::toLower(Global::trim(line));
    if(s == "yes" || s == "y")
      b = true;
    else if(s == "no" || s == "n")
      b = false;
    else
      throw StringError("Please answer y or n");
  };

  if(FileUtils::exists(outputFile)) {
    bool b = false;
    promptAndParseInput("File " + outputFile + " already exists, okay to overwrite it with an entirely new config (y/n)?\n", [&](const string& line) { parseYN(line,b); });
    if(!b) {
      cout << "Please provide an alternate file path to output the generated config to via '-output NEWFILEPATH'" << endl;
      return 0;
    }
  }

  int boardSize = TestCommon::DEFAULT_BENCHMARK_SGF_DATA_SIZE;
  string sgfData = TestCommon::getBenchmarkSGFData(boardSize);
  std::unique_ptr<CompactSgf> sgf = CompactSgf::parse(sgfData);

  Rules configRules;
  int64_t configMaxVisits = ((int64_t)1) << 50;
  int64_t configMaxPlayouts = ((int64_t)1) << 50;
  double configMaxTime = 1e20;
  double configMaxPonderTime = -1.0;
  vector<int> configDeviceIdxs;
  int configNNCacheSizePowerOfTwo = 20;
  int configNNMutexPoolSizePowerOfTwo = 16;
  int configNumSearchThreads = 6;
  int configServerThreadsPerDevice = 1;
  int configNNMaxBatchSize = -1;

  cout << endl;
  cout << "=========================================================================" << endl;
  cout << "RULES" << endl;

  {
    cout << endl;
    string prompt =
      "What rules should KataGo use by default for play and analysis?\n"
      "(chinese, japanese, korean, tromp-taylor, aga, chinese-ogs, new-zealand, bga, stone-scoring, aga-button):\n";
    promptAndParseInput(prompt, [&](const string& line) { configRules = Rules::parseRules(line); });
  }

  cout << endl;
  cout << "=========================================================================" << endl;
  cout << "SEARCH LIMITS" << endl;

  bool useSearchLimit = false;
  {
    cout << endl;
    string prompt =
      "When playing games, KataGo will always obey the time controls given by the GUI/tournament/match/online server.\n"
      "But you can specify an additional limit to make KataGo move much faster. This does NOT affect analysis/review,\n"
      "only affects playing games. Add a limit? (y/n) (default n):\n";
    promptAndParseInput(prompt, [&](const string& line) {
        if(line == "") useSearchLimit = false;
        else parseYN(line,useSearchLimit);
      });
  }

  if(!useSearchLimit) {
    cout << endl;
    string prompt =
      "NOTE: No limits configured for KataGo. KataGo will obey time controls provided by the GUI or server or match script\n"
      "but if they don't specify any, when playing games KataGo may think forever without moving. (press enter to continue)\n";
    promptAndParseInput(prompt, [&](const string& line) noexcept {
        (void)line;
      });
  }

  else {
    string whatLimit = "";
    {
      cout << endl;
      string prompt =
        "What to limit per move? Visits, playouts, or seconds?:\n";
      promptAndParseInput(prompt, [&](const string& line) {
          string s = Global::toLower(line);
          if(s == "visits" || s == "playouts" || s == "seconds") whatLimit = s;
          else if(s == "visit") whatLimit = "visits";
          else if(s == "playout") whatLimit = "playouts";
          else if(s == "second") whatLimit = "seconds";
          else throw StringError("Please specify one of \"visits\" or \"playouts\" or '\"seconds\"");
        });
    }

    if(whatLimit == "visits") {
      cout << endl;
      string prompt =
        "Specify max number of visits/move when playing games (doesn't affect analysis), leave blank for default (500):\n";
      promptAndParseInput(prompt, [&](const string& line) {
          if(line == "") configMaxVisits = 500;
          else {
            configMaxVisits = Global::stringToInt64(line);
            if(configMaxVisits < 1 || configMaxVisits > 1000000000)
              throw StringError("Must be between 1 and 1000000000");
          }
        });
    }
    else if(whatLimit == "playouts") {
      cout << endl;
      string prompt =
        "Specify max number of playouts/move when playing games (doesn't affect analysis), leave blank for default (300):\n";
      promptAndParseInput(prompt, [&](const string& line) {
          if(line == "") configMaxPlayouts = 300;
          else {
            configMaxPlayouts = Global::stringToInt64(line);
            if(configMaxPlayouts < 1 || configMaxPlayouts > 1000000000)
              throw StringError("Must be between 1 and 1000000000");
          }
        });
    }
    else if(whatLimit == "seconds") {
      cout << endl;
      string prompt =
        "Specify max time/move in seconds when playing games (doesn't affect analysis). Leave blank for default (10):\n";
      promptAndParseInput(prompt, [&](const string& line) {
          if(line == "") configMaxTime = 10.0;
          else {
            configMaxTime = Global::stringToDouble(line);
            if(isnan(configMaxTime) || configMaxTime <= 0 || configMaxTime >= 1.0e20)
              throw StringError("Must positive and less than 1e20");
          }
        });
    }
  }

  bool usePonder = false;
  {
    cout << endl;
    string prompt =
      "When playing games, KataGo can optionally ponder during the opponent's turn. This gives faster/stronger play\n"
      "in real games but should NOT be enabled if you are running tests with fixed limits (pondering may exceed those\n"
      "limits), or to avoid stealing the opponent's compute time when testing two bots on the same machine.\n"
      "Enable pondering? (y/n, default n):";
    promptAndParseInput(prompt, [&](const string& line) {
        if(line == "") usePonder = false;
        else parseYN(line,usePonder);
      });
  }

  if(usePonder) {
    cout << endl;
    string prompt =
      "Specify max num seconds KataGo should ponder during the opponent's turn. Leave blank for no limit:\n";
    promptAndParseInput(prompt, [&](const string& line) {
        if(line == "") configMaxPonderTime = 1.0e20;
        else {
          configMaxPonderTime = Global::stringToDouble(line);
          if(isnan(configMaxPonderTime) || configMaxPonderTime <= 0 || configMaxPonderTime >= 1.0e20)
            throw StringError("Must positive and less than 1e20");
        }
      });
  }

  cout << endl;
  cout << "=========================================================================" << endl;
  cout << "GPUS AND RAM" << endl;

#ifndef USE_EIGEN_BACKEND
  {
    cout << endl;
    cout << "Finding available GPU-like devices..." << endl;
    NeuralNet::printDevices();
    cout << endl;

    string prompt =
      "Specify devices/GPUs to use (for example \"0,1,2\" to use devices 0, 1, and 2). Leave blank for a default SINGLE-GPU config:\n";
    promptAndParseInput(prompt, [&](const string& line) {
        vector<string> pieces = Global::split(line,',');
        configDeviceIdxs.clear();
        for(size_t i = 0; i<pieces.size(); i++) {
          string piece = Global::trim(pieces[i]);
          int idx = Global::stringToInt(piece);
          if(idx < 0 || idx > 1023)
            throw StringError("Invalid device idx, must be from 0 to 1023: " + Global::intToString(idx));
          configDeviceIdxs.push_back(idx);
        }
      });
  }
#endif

  {
    cout << endl;
    string prompt =
      "By default, KataGo will cache up to about 3GB of positions in memory (RAM), in addition to\n"
      "whatever the current search is using. Specify a different max in GB or leave blank for default:\n";
    promptAndParseInput(prompt, [&](const string& line) {
        string s = Global::toLower(line);
        if(Global::isSuffix(s,"gb"))
          s = s.substr(0,s.length()-2);
        s = Global::trim(s);
        double approxGBLimit;
        if(s == "") approxGBLimit = 3.0;
        else {
          approxGBLimit = Global::stringToDouble(s);
          if(isnan(approxGBLimit) || approxGBLimit <= 0 || approxGBLimit >= 1000000.0)
            throw StringError("Must positive and less than 1000000");
        }
        approxGBLimit *= 1.00001;
        configNNCacheSizePowerOfTwo = 10; //Never set below this size
        while(configNNCacheSizePowerOfTwo < 48) {
          double memUsage = pow(2.0, configNNCacheSizePowerOfTwo) * 3000.0;
          if(memUsage * 2.0 > approxGBLimit * 1073741824.0)
            break;
          configNNCacheSizePowerOfTwo += 1;
        }
        configNNMutexPoolSizePowerOfTwo = configNNCacheSizePowerOfTwo - 4;
        if(configNNMutexPoolSizePowerOfTwo < 10)
          configNNMutexPoolSizePowerOfTwo = 10;
        if(configNNMutexPoolSizePowerOfTwo > 24)
          configNNMutexPoolSizePowerOfTwo = 24;
      });
  }

  cout << endl;
  cout << "=========================================================================" << endl;
  cout << "PERFORMANCE TUNING" << endl;

  bool skipThreadTuning = false;
  if(FileUtils::exists(outputFile)) {
    TunedSettings oldTuned;
    if(!loadTunedSettings(outputFile, oldTuned)) {
      cout << "NOTE: Overwritten config does not specify numSearchThreads or otherwise could not be parsed." << endl;
      cout << "Beginning performance tuning to set this." << endl;
    }
    else {
      promptAndParseInput(
        "Actually " + outputFile + " already exists, can skip performance tuning if desired and just use\nthe number of threads (" +
        Global::intToString(oldTuned.numSearchThreads) + "), NN server threads per GPU, and nnMaxBatchSize "
        "already in that config (all other settings will still be overwritten).\nSkip performance tuning (y/n)?\n",
        [&](const string& line) { parseYN(line,skipThreadTuning); }
      );
      if(skipThreadTuning) {
        configNumSearchThreads = oldTuned.numSearchThreads;
        configServerThreadsPerDevice = oldTuned.serverThreadsPerDevice;
        configNNMaxBatchSize = oldTuned.nnMaxBatchSize;
      }
    }
  }

  string configFileContents;
  auto updateConfigContents = [&]() {
    configFileContents = GTPConfig::makeConfig(
      configRules,
      configMaxVisits,
      configMaxPlayouts,
      configMaxTime,
      configMaxPonderTime,
      configDeviceIdxs,
      configServerThreadsPerDevice,
      configNNMaxBatchSize,
      configNNCacheSizePowerOfTwo,
      configNNMutexPoolSizePowerOfTwo,
      configNumSearchThreads
    );
  };
  updateConfigContents();
  auto writeConfigFile = [&]() {
    ofstream out;
    FileUtils::open(out, outputFile, ofstream::out | ofstream::trunc);
    out << configFileContents;
    out.close();
  };

  if(!skipThreadTuning) {
    int64_t maxVisitsFromUser = -1;
    double secondsPerGameMove = defaultSecondsPerGameMove;
    {
      cout << endl;
      string prompt =
        "Specify number of visits to use test/tune performance with, leave blank for default based on GPU speed.\n"
        "Use large number for more accurate results, small if your GPU is old and this is taking forever:\n";
      promptAndParseInput(prompt, [&](const string& line) {
          if(line == "") maxVisitsFromUser = -1;
          else {
            maxVisitsFromUser = Global::stringToInt64(line);
            if(maxVisitsFromUser < 1 || maxVisitsFromUser > 1000000000)
              throw StringError("Must be between 1 and 1000000000");
          }
        });
    }

    {
      cout << endl;
      string prompt =
        "Specify number of seconds/move to optimize performance for (default " + Global::doubleToString(defaultSecondsPerGameMove) + "), leave blank for default:\n";
      promptAndParseInput(prompt, [&](const string& line) {
          if(line == "") secondsPerGameMove = defaultSecondsPerGameMove;
          else {
            secondsPerGameMove = Global::stringToDouble(line);
            if(isnan(secondsPerGameMove) || secondsPerGameMove <= 0 || secondsPerGameMove > 1000000)
              throw StringError("Must be between 0 and 1000000");
          }
        });
    }

    bool testServerThreads = true;
#if defined(USE_CUDA_BACKEND) || defined(USE_ROCM_BACKEND)
    {
      cout << endl;
      string prompt =
        "After tuning the number of threads, the tuning can also test whether running 2 NN server threads\n"
        "per GPU performs better. This uses more GPU memory, since each server thread keeps its own copy\n"
        "of the neural net, and if GPU memory is tight the test itself may fail. Run this test? (y/n, default y):\n";
      promptAndParseInput(prompt, [&](const string& line) {
          if(line == "") testServerThreads = true;
          else parseYN(line,testServerThreads);
        });
    }
#endif

    istringstream inConfig(configFileContents);
    ConfigParser cfg(inConfig);

    const bool logToStdOut = true;
    Logger logger(&cfg, logToStdOut);
    logger.write("Loading model and initializing benchmark...");

    SearchParams params = Setup::loadSingleParams(cfg,Setup::SETUP_FOR_BENCHMARK);
    params.maxVisits = defaultMaxVisits;
    params.maxPlayouts = defaultMaxVisits;
    params.maxTime = 1e20;
    params.searchFactorAfterOnePass = 1.0;
    params.searchFactorAfterTwoPass = 1.0;

    Setup::initializeSession(cfg);

    // Tune with the batch sizing the backend derives on its own per thread count. The generated
    // config deliberately omits nnMaxBatchSize: at runtime the engine rederives the same batch
    // size from the numSearchThreads this tuning writes into the config, so what was measured for
    // the chosen thread count is exactly what a run of the config gets.
    const NeuralNet::BatchPolicy backendPolicy = NeuralNet::getBatchPolicy(cfg);

    int maxNumThreadsForCurrentNNEval = -1;
    NNEvaluator* nnEval = NULL;
    //Same as in MainCmds::benchmark, keeps one-time backend work out of the timings.
    const bool warmupForTiming = true;
    auto reallocateNNEvalWithEnoughBatchSize = [&](int maxNumThreads) {
      // See the note in MainCmds::benchmark: fixed-shape evaluators get rebuilt per tested thread
      // count anyway, so only the initial build is needed here.
      if(backendPolicy == NeuralNet::BatchPolicy::FixedShape && nnEval != NULL)
        return;
      if(nnEval != NULL && maxNumThreads <= maxNumThreadsForCurrentNNEval)
        return;
      if(nnEval != NULL)
        delete nnEval;
      nnEval = createNNEval(maxNumThreads, Setup::MaxBatchSizeRequest::fromConcurrency(), *sgf, modelFile, logger, cfg, params, warmupForTiming);
      maxNumThreadsForCurrentNNEval = maxNumThreads;
    };
    auto getDesiredBatchSize = [&](int currentNumThreads) {
      testAssert(nnEval != NULL);
      return computeDesiredBatchSize(BatchSizeScheme::BACKEND_DEFAULT, -1, backendPolicy, nnEval, currentNumThreads);
    };
    // See the comment on the closure of the same name in MainCmds::benchmark: this puts the
    // evaluator in the state a fresh run at this thread count would have.
    auto prepareNNEvalForNumThreads = [&](int numThreads) {
      testAssert(nnEval != NULL);
      const int desiredBatchSize = getDesiredBatchSize(numThreads);
      if(backendPolicy == NeuralNet::BatchPolicy::FixedShape && nnEval->getMaxBatchSize() != desiredBatchSize) {
        cout << "(Rebuilding neural net evaluator for " << numThreads << " threads, batch size " << desiredBatchSize << ")" << endl;
        delete nnEval;
        nnEval = NULL;
        nnEval = createNNEval(numThreads, Setup::MaxBatchSizeRequest::fromConcurrency(), *sgf, modelFile, logger, cfg, params, warmupForTiming);
        maxNumThreadsForCurrentNNEval = numThreads;
      }
      respawnEigenServerThreadsForNumThreads(nnEval,logger,params,*sgf,backendPolicy,numThreads);
      nnEval->setMaxRowsToSendPerBatch(desiredBatchSize);
    };

    cout << endl;

    int64_t maxVisits;
    if(maxVisitsFromUser > 0) {
      maxVisits = maxVisitsFromUser;
      //Make sure we have an nneval that isn't null
      reallocateNNEvalWithEnoughBatchSize(ternarySearchInitialMax);
    }
    else {
      cout << "Running quick initial benchmark at 16 threads!" << endl;
      vector<int> numThreads = {16};
      reallocateNNEvalWithEnoughBatchSize(std::max(16,ternarySearchInitialMax));
      vector<PlayUtils::BenchmarkResults> results = doFixedTuneThreads(params,*sgf,3,nnEval,secondsPerGameMove,numThreads,false,prepareNNEvalForNumThreads);
      double visitsPerSecond = results[0].totalVisits / (results[0].totalSeconds + 0.00001);
      //Make tests use about 2 seconds each
      maxVisits = (int64_t)round(2.0 * visitsPerSecond/100.0) * 100;
      if(maxVisits < 200) maxVisits = 200;
      if(maxVisits > 10000) maxVisits = 10000;
    }

    params.maxVisits = maxVisits;
    params.maxPlayouts = maxVisits;

    const int numPositionsPerGame = 10;

    cout << "=========================================================================" << endl;
    cout << "TUNING NOW" << endl;
    cout << "Tuning using " << maxVisits << " visits." << endl;

    vector<PlayUtils::BenchmarkResults> results;
    results = doAutoTuneThreads(params,*sgf,numPositionsPerGame,nnEval,secondsPerGameMove,reallocateNNEvalWithEnoughBatchSize,prepareNNEvalForNumThreads);

    PlayUtils::BenchmarkResults::printEloComparison(results,secondsPerGameMove);
    int bestIdx = 0;
    for(int i = 1; i<results.size(); i++) {
      if(results[i].computeEloEffect(secondsPerGameMove) > results[bestIdx].computeEloEffect(secondsPerGameMove))
        bestIdx = i;
    }
    cout << "Using " << results[bestIdx].numThreads << " numSearchThreads!" << endl;

    configNumSearchThreads = results[bestIdx].numThreads;

    // Write the config as tuned so far, so that the interactive answers are not lost if the
    // additional tests below die, e.g. running out of GPU memory spawning a second server
    // thread per GPU. The final write below overwrites this with the completed config.
    updateConfigContents();
    writeConfigFile();

    {
      cout << endl;
      const bool testHalfBatch = true;
      ExtraGpuTuneResult extra = doExtraGpuTuning(
        params,*sgf,numPositionsPerGame,nnEval,logger,secondsPerGameMove,configNumSearchThreads,
        testServerThreads,testHalfBatch,backendPolicy,prepareNNEvalForNumThreads
      );
      if(extra.recommendTwoServerThreadsPerGpu) {
        configServerThreadsPerDevice = 2;
        cout << "Using 2 NN server threads per GPU in the generated config since it measured faster." << endl;
      }
      if(extra.recommendHalfBatchSize) {
        configNNMaxBatchSize = extra.halfBatchSize;
        cout << "Using nnMaxBatchSize = " << extra.halfBatchSize << " in the generated config since it measured faster." << endl;
      }
    }

    delete nnEval;
  }

  updateConfigContents();

  cout << endl;
  cout << "=========================================================================" << endl;
  cout << "DONE" << endl;
  cout << endl;
  cout << "Writing new config file to " << outputFile << endl;
  writeConfigFile();

  cout << "You should be now able to run KataGo with this config via something like:" << endl;
  if(modelFileIsDefault)
    cout << firstCommand << " gtp -config '" << outputFile << "'" << endl;
  else
    cout << firstCommand << " gtp -model '" << modelFile << "' -config '" << outputFile << "'" << endl;
  cout << endl;

  cout << "Feel free to look at and edit the above config file further by hand in a txt editor." << endl;
  cout << "For more detailed notes about performance and what options in the config do, see:" << endl;
  cout << "https://github.com/lightvector/KataGo/blob/master/cpp/configs/gtp_example.cfg" << endl;
  cout << endl;

  NeuralNet::globalCleanup();
  ScoreValue::freeTables();

  return 0;
}
