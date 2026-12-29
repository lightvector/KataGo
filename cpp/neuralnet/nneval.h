#ifndef NEURALNET_NNEVAL_H_
#define NEURALNET_NNEVAL_H_

#include <functional>
#include <memory>
#include <optional>

#include "../core/global.h"
#include "../core/commontypes.h"
#include "../core/logger.h"
#include "../core/multithread.h"
#include "../core/threadsafequeue.h"
#include "../game/board.h"
#include "../game/boardhistory.h"
#include "../neuralnet/nninputs.h"
#include "../neuralnet/sgfmetadata.h"
#include "../neuralnet/nninterface.h"
#include "../search/mutexpool.h"

class NNEvaluator;
class ComputeHandleStartupLatch;

// Set-associative cache of neural net outputs. The table is split into buckets of BUCKET_SIZE slots and a position
// may occupy any slot of the bucket chosen by its hash. When a bucket is full, the least recently used slot (by get
// hits and sets) is replaced. Compared to a direct-mapped table, this keeps recently used entries that would otherwise
// be overwritten by unrelated positions that happen to share their slot.
class NNCacheTable {
 public:
  static constexpr int BUCKET_SIZE = 8;

 private:
  struct Bucket {
    // Low 32 bits of hash1 of each occupied slot, so that a lookup only dereferences an entry whose tag matches.
    uint32_t tags[BUCKET_SIZE];
    // Value of the bucket's clock at the slot's last use. Ages are unsigned differences from the clock, so wraparound
    // can only matter for a slot unused for 2^32 uses of its bucket, and then only affects which slot is replaced.
    uint32_t lastUsed[BUCKET_SIZE];
    uint32_t clock;
    std::shared_ptr<NNOutput> ptrs[BUCKET_SIZE];
    Bucket();
    ~Bucket();
  };

  Bucket* buckets;
  MutexPool* mutexPool;
  uint64_t numBuckets;
  uint64_t bucketMask;
  uint32_t mutexPoolMask;

 public:
  // The table holds 2^sizePowerOfTwo entries in total, rounded up to at least one bucket.
  NNCacheTable(int sizePowerOfTwo, int mutexPoolSizePowerOfTwo);
  ~NNCacheTable();

  NNCacheTable(const NNCacheTable& other) = delete;
  NNCacheTable& operator=(const NNCacheTable& other) = delete;

  // These are thread-safe. For get, ret will be set to nullptr upon a failure to find.
  bool get(Hash128 nnHash, std::shared_ptr<NNOutput>& ret);
  void set(const std::shared_ptr<NNOutput>& p);
  void clear();
};

// Each thread should allocate and re-use one of these
struct NNResultBuf {
  std::condition_variable clientWaitingForResult;
  std::mutex resultMutex;
  bool hasResult;
  bool includeOwnerMap;
  int boardXSizeForServer;
  int boardYSizeForServer;
  std::vector<float> rowSpatialBuf;
  std::vector<float> rowGlobalBuf;
  std::vector<float> rowMetaBuf;
  bool hasRowMeta;
  std::shared_ptr<NNOutput> result;
  bool errorLogLockout; // error flag to restrict log to 1 error to prevent spam
  int symmetry; // The symmetry to use for this eval
  double policyOptimism; // The policy optimism to use for this eval

  NNResultBuf();
  ~NNResultBuf();
  NNResultBuf(const NNResultBuf& other) = delete;
  NNResultBuf& operator=(const NNResultBuf& other) = delete;
};

// Result of NNEvaluator::benchmarkPureForward
struct NNEvalBenchmarkResult {
  int batchSize;
  int numThreads;
  int numIterations;
  // Per thread, the wall time of each timed getOutput call, in order.
  std::vector<std::vector<double>> perThreadIterationSeconds;
  std::vector<double> perThreadMedianSeconds;
  std::vector<double> perThreadNNEvalsPerSec;
  // Sum over threads of batchSize / medianSeconds.
  double sumMedianNNEvalsPerSec;
  // Wall time of the timed region: all threads started together, ending at the last thread's
  // final iteration (warmups and compute handle teardown excluded), and
  // numThreads * batchSize * numIterations / that wall time. This is the primary
  // throughput metric since it accounts for real concurrency between threads.
  double actualWallSeconds;
  double actualWallNNEvalsPerSec;
};

// Each server thread should allocate and re-use one of these
struct NNServerBuf {
  InputBuffers* inputBuffers;

  NNServerBuf(const NNEvaluator& nneval, const LoadedModel* model);
  ~NNServerBuf();
  NNServerBuf(const NNServerBuf& other) = delete;
  NNServerBuf& operator=(const NNServerBuf& other) = delete;
};

class NNEvaluator {
 public:
  NNEvaluator(
    const std::string& modelName,
    const std::string& modelFileName,
    const std::string& expectedSha256,
    Logger* logger,
    int maxBatchSize,
    int nnXLen,
    int nnYLen,
    bool requireExactNNLen,
    bool inputsUseNHWC,
    int nnCacheSizePowerOfTwo,
    int nnMutexPoolSizePowerofTwo,
    bool debugSkipNeuralNet,
    const std::string& homeDataDirOverride,
    enabled_t useFP16Mode,
    int numThreads,
    const std::vector<int>& gpuIdxByServerThread,
    const std::string& randSeed,
    bool doRandomize,
    int defaultSymmetry,
    // Consulted by the compute backend for its own custom options; not stored.
    ConfigParser& cfg
  );
  ~NNEvaluator();

  NNEvaluator(const NNEvaluator& other) = delete;
  NNEvaluator& operator=(const NNEvaluator& other) = delete;

  std::string getModelName() const;
  std::string getModelFileName() const;
  std::string getInternalModelName() const;
  std::string getAbbrevInternalModelName() const;
  Logger* getLogger();
  bool isNeuralNetLess() const;
  // The build-time max batch size: backend buffers are allocated for this many rows, and
  // fixed-shape backends (NeuralNet::BatchPolicy::FixedShape) pad every inference up to exactly
  // this many rows, so it is also the one input shape their sessions get compiled for.
  int getMaxBatchSize() const;
  // An additional cap, at most maxBatchSize, on how many queued queries the server threads will
  // actually send in each batch. On fixed-shape backends lowering this below maxBatchSize only
  // wastes padding rows, since the batch still runs maxBatchSize rows of compute. To genuinely
  // run smaller batches there, recreate the NNEvaluator with a smaller maxBatchSize, as the
  // benchmark does.
  int getMaxRowsToSendPerBatch() const;
  void setMaxRowsToSendPerBatch(int maxRows);
  bool requiresSGFMetadata() const;

  int getNumGpus() const;
  int getNumServerThreads() const;
  std::set<int> getGpuIdxs() const;
  // One entry per server thread, in thread order, -1 meaning the backend's default device.
  const std::vector<int>& getGpuIdxByServerThread() const;
  int getNNXLen() const;
  int getNNYLen() const;
  bool getRequireExactNNLen() const;
  int getModelVersion() const;
  double getTrunkSpatialConvDepth() const;
  int64_t getNumModelParameters() const;
  bool modelHasAnyTransformerBlocks() const;
  bool modelHasAnyNestedBottleneckBlocks() const;
  enabled_t getUsingFP16Mode() const;

  // Check if the loaded neural net supports shorttermError fields
  bool supportsShorttermError() const;

  // Whether the loaded model declares that it expects pass-alive area input features to be
  // computed as if multi-stone suicide were always legal, regardless of the actual suicide rule.
  // True if there is no loaded model (e.g. debugSkipNeuralNet), so that runs without a net, such as
  // bootstrapping self-play from scratch, use the current rules behavior.
  bool modelPreferPassAliveUnderSuicideRules() const;

  // Whether the loaded model declares that it expects territory scoring with TaxRule NONE to
  // exclude empty points adjacent to chains in atari (rules version 3), both for adjudication and
  // for its territory input features. True if there is no loaded model (e.g. debugSkipNeuralNet),
  // for the same reason as above.
  bool modelPreferExcludeTerritoryAdjacentToAtari() const;

  // Return the "nearest" supported ruleset to desiredRules by this model.
  // Fills supported with true if desiredRules itself was exactly supported, false if some modifications had to be made.
  Rules getSupportedRules(const Rules& desiredRules, bool& supported) const;

  // Clear all entires cached in the table
  void clearCache();

  // Queue a position for the next neural net batch evaluation and wait for it. Upon evaluation, result
  // will be supplied in NNResultBuf& buf, the shared_ptr there can grabbed via std::move if desired.
  // logStream is for some error logging, can be NULL.
  // This function is threadsafe.
  void evaluate(
    const Board& board,
    const BoardHistory& history,
    Player nextPlayer,
    const MiscNNInputParams& nnInputParams,
    NNResultBuf& buf,
    bool skipCache,
    bool includeOwnerMap
  );
  void evaluate(
    const Board& board,
    const BoardHistory& history,
    Player nextPlayer,
    const SGFMetadata* sgfMeta,
    const MiscNNInputParams& nnInputParams,
    NNResultBuf& buf,
    bool skipCache,
    bool includeOwnerMap
  );
  std::shared_ptr<NNOutput>* averageMultipleSymmetries(
    const Board& board,
    const BoardHistory& history,
    Player nextPlayer,
    const SGFMetadata* sgfMeta,
    const MiscNNInputParams& baseNNInputParams,
    NNResultBuf& buf,
    bool includeOwnerMap,
    Rand& rand,
    int numSymmetriesToSample
  );

  // If there is at least one evaluate ongoing, wait until at least one finishes.
  // Returns immediately if there isn't one ongoing right now.
  void waitForNextNNEvalIfAny();

  // Actually spawn threads to handle evaluations.
  // If doRandomize, uses randSeed as a seed, further randomized per-thread
  // If not doRandomize, uses defaultSymmetry for all nn evaluations, unless a symmetry is requested in MiscNNInputParams.
  // This function itself is not threadsafe.
  void spawnServerThreads();

  // Kill spawned server threads and join and free them. This function is not threadsafe, and along with spawnServerThreads
  // should have calls to it and spawnServerThreads singlethreaded.
  void killServerThreads();

  // Set the number of threads and what gpus they use. Only call this if threads are not spawned yet, or have been killed.
  void setNumThreads(const std::vector<int>& gpuIdxByServerThr);

  // If true, each server thread runs the fuller startup warmup that its backend asks for when
  // accurate timing is wanted (see NeuralNet::WarmupConfig). One-time backend work for each batch
  // size is then done at startup and not during later queries. On the CUDA and ROCm backends this
  // captures the graphs of small and medium batch sizes up front, at a cost in GPU memory, and on
  // ROCm it also starts the timing-based GEMM kernel selection. Backends with no such work ignore
  // this setting.
  // Only call this if threads are not spawned yet, or have been killed.
  void setWarmupForTiming(bool b);

  // After spawnServerThreads has returned, check if is was using FP16.
  bool isAnyThreadUsingFP16() const;
  // The same for INT8, which is only used for some parts of the neural net, in combination with FP16.
  bool isAnyThreadUsingInt8() const;

  // These are thread-safe. Setting them in the middle of operation might only affect future
  // neural net evals, rather than any in-flight.
  bool getDoRandomize() const;
  int getDefaultSymmetry() const;
  void setDoRandomize(bool b);
  void setDefaultSymmetry(int s);

  struct OutputError {
    enum class Kind {
      // Evaluating the same batch twice gave different outputs.
      Inconsistent,
      // Some outputs are NaN or infinite.
      Nonfinite,
      // Some outputs are far beyond anything that a neural net gives on boards of up to 19x19.
      OutOfRange,
    };
    Kind kind;
    // Whether evaluating the same batch again gave exactly the same outputs, which can help to find the cause.
    // Not set if the backend cannot tell, see NeuralNet::isLastOutputRepeatable.
    std::optional<bool> isRepeatable;
  };

  // From now on, check the raw outputs of every batch for values that are not finite or out of range, and evaluate each
  // batch a second time with some probability to compare the outputs. getRepeatProbability returns that probability given
  // the number of batches checked so far, and must be threadsafe. onError is called for the first error, at most once per
  // NNEvaluator. It is called from a server thread, before any thread receives the outputs of that batch.
  // Outputs that are not finite or out of range get replaced by zeros, so that searches can continue until they stop.
  // This is threadsafe, but should be called at most once. The ranges are not meant for boards larger than 19x19, where
  // neural nets that were not trained on such boards can give huge values.
  void startOutputChecks(
    std::function<double(int64_t numBatchesChecked)> getRepeatProbability,
    std::function<void(const OutputError&)> onError
  );

  // Benchmark raw NN forward throughput, bypassing the query queue and search.
  // Spins up one thread per configured NN server thread, each with its own compute handle,
  // fills a full batch once (cycling through boardSizes across the rows of the batch), then
  // times numIterations calls of NeuralNet::getOutput per thread after numWarmups untimed
  // calls, with all threads released simultaneously. Includes H2D/D2H transfer and host-side
  // output postprocessing, excludes feature generation and search.
  // Requires that server threads are NOT spawned (or have been killed).
  // This function is not threadsafe.
  NNEvalBenchmarkResult benchmarkPureForward(
    int numWarmups,
    int numIterations,
    const std::vector<int>& boardSizes
  );

  // Some stats
  uint64_t numRowsProcessed() const;
  uint64_t numBatchesProcessed() const;
  double averageProcessedBatchSize() const;
  uint64_t numCacheHits() const;

  void clearStats();

 private:
  const std::string modelName;
  const std::string modelFileName;
  const int nnXLen;
  const int nnYLen;
  const bool requireExactNNLen;
  const int policySize;
  const bool inputsUseNHWC;
  const enabled_t usingFP16Mode;
  int numThreads;
  std::vector<int> gpuIdxByServerThread;
  const std::string randSeed;
  const bool debugSkipNeuralNet;
  bool warmupForTiming;

  ComputeContext* computeContext;
  LoadedModel* loadedModel;
  NNCacheTable* nnCacheTable;
  Logger* logger;

  std::string internalModelName;
  int modelVersion;
  int inputsVersion;
  int numInputMetaChannels;

  ModelPostProcessParams postProcessParams;

  int numServerThreadsEverSpawned;
  std::vector<std::thread*> serverThreads;

  const int maxBatchSize;
  // NeuralNet::getNumEffectiveDevices at construction, see getNumGpus()
  const int numEffectiveDevices;

  // Counters for statistics
  std::atomic<uint64_t> m_numRowsProcessed;
  std::atomic<uint64_t> m_numBatchesProcessed;
  std::atomic<uint64_t> m_numCacheHits;

  mutable std::mutex bufferMutex;

  // Everything in this section is protected under bufferMutex--------------------------------------------

  bool isKilled; // Flag used for killing server threads
  int numServerThreadsStartingUp; // Counter for waiting until server threads are spawned
  std::condition_variable mainThreadWaitingForSpawn; // Condvar for waiting until server threads are spawned

  std::vector<int> serverThreadsIsUsingFP16;
  std::vector<int> serverThreadsIsUsingInt8;

  int numOngoingEvals; // Current number of ongoing evals.
  int numWaitingEvals; // Current number of things waiting for finish.
  int numEvalsToAwaken; // Current number of things waitingForFinish that should be woken up. Used to avoid spurious wakeups.
  std::condition_variable waitingForFinish; // Condvar for waiting for at least one ongoing eval to finish.

  //-------------------------------------------------------------------------------------------------

  // Randomization settings for symmetries
  std::atomic<bool> currentDoRandomize;
  std::atomic<int> currentDefaultSymmetry;
  // See setMaxRowsToSendPerBatch
  std::atomic<int> maxRowsToSendPerBatch;

  // See startOutputChecks. The two functions are set before the checks are turned on.
  std::atomic<bool> outputChecksEnabled;
  std::atomic<bool> outputErrorFound;
  std::atomic<int64_t> numOutputBatchesChecked;
  std::function<double(int64_t)> getOutputRepeatProbability;
  std::function<void(const OutputError&)> onOutputError;

  // Queued up requests
  ThreadSafeQueue<NNResultBuf*> queryQueue;

  // Makes one server thread build and warm up its compute handle before the others start theirs.
  // Recreated on each spawnServerThreads. See ComputeHandleStartupLatch in nneval.cpp.
  std::unique_ptr<ComputeHandleStartupLatch> handleStartupLatch;

  // Fill buf.row{Spatial,Global,Meta}Buf from a position. Shared by evaluate() and warmup.
  void fillRowBufs(
    const Board& board,
    const BoardHistory& history,
    Player nextPlayer,
    const SGFMetadata* sgfMeta,
    const MiscNNInputParams& nnInputParams,
    NNResultBuf& buf
  ) const;

  // Run the warmup forward passes that the backend asks for (see NeuralNet::getWarmupConfig) with an
  // empty board on this freshly-created handle, so that libraries do any setup they defer to the first
  // run, such as building cuDNN SDPA execution plans, before real searches.
  // gpuHandle may be NULL (neural-net-less), in which case this is a no-op.
  void maybeWarmupComputeHandle(ComputeHandle* gpuHandle, int serverThreadIdx);

  // Called by each server thread with the outputs of the batch it just evaluated. See startOutputChecks.
  void maybeCheckOutputs(
    ComputeHandle* gpuHandle, InputBuffers* inputBuffers, std::vector<NNResultBuf*>& resultBufs,
    const std::vector<NNOutput*>& outputs, Rand& rand
  );
  // Returns nothing if the raw outputs for one position are finite and in range.
  std::optional<OutputError::Kind> findInvalidOutput(const NNResultBuf& resultBuf, const NNOutput& output) const;

 public:
  // Helper, for internal use only
  void serve(Rand& rand, int gpuIdxForThisThread, int serverThreadIdx);
};

#endif  // NEURALNET_NNEVAL_H_
