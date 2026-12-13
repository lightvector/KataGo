#include "../neuralnet/nneval.h"
#include "../neuralnet/modelversion.h"
#include "../core/test.h"

#include <algorithm>
#include <chrono>

using namespace std;

//-------------------------------------------------------------------------------------

// GPU libraries do process-global setup the first time they see a model's shapes, such as filling
// algorithm heuristic caches or compiling and caching kernels, and that setup is not always safe
// to run from several threads at once (see gpuLibraryPlanningMutex in the CUDA/ROCm backend for a
// real case). Instead of trusting every library, the first server thread to arrive builds and warms
// up its compute handle alone while the rest wait, and then the rest proceed concurrently. By then
// the one-time setup for this model is done, so the later handles mostly only read it.
// This does not cover setup that a backend defers past warmup, or handles on different kinds of
// GPU that need setup the first handle never triggered.
class ComputeHandleStartupLatch {
 public:
  // Held by one server thread while it builds and warms up its handle. The constructor blocks
  // until it is this thread's turn. finish() (or destruction, including during exception
  // unwinding) lets the waiting threads go.
  class Turn {
   public:
    explicit Turn(ComputeHandleStartupLatch& l) : latch(l), isLeader(l.arrive()) {}
    ~Turn() { finish(); }
    void finish() {
      if(isLeader)
        latch.leaderFinished();
      isLeader = false;
    }
    Turn(const Turn&) = delete;
    Turn& operator=(const Turn&) = delete;
   private:
    ComputeHandleStartupLatch& latch;
    bool isLeader;
  };

  ComputeHandleStartupLatch() : mutex(), leaderDoneCV(), leaderClaimed(false), leaderDone(false) {}
  ComputeHandleStartupLatch(const ComputeHandleStartupLatch&) = delete;
  ComputeHandleStartupLatch& operator=(const ComputeHandleStartupLatch&) = delete;

 private:
  // Returns true for the first caller, who must later call leaderFinished(). Later callers block
  // until that happens and return false.
  bool arrive() {
    std::unique_lock<std::mutex> lock(mutex);
    if(!leaderClaimed) {
      leaderClaimed = true;
      return true;
    }
    while(!leaderDone)
      leaderDoneCV.wait(lock);
    return false;
  }
  void leaderFinished() {
    std::lock_guard<std::mutex> lock(mutex);
    leaderDone = true;
    leaderDoneCV.notify_all();
  }

  std::mutex mutex;
  std::condition_variable leaderDoneCV;
  bool leaderClaimed;
  bool leaderDone;
};

//-------------------------------------------------------------------------------------

NNResultBuf::NNResultBuf()
  : clientWaitingForResult(),
    resultMutex(),
    hasResult(false),
    includeOwnerMap(false),
    boardXSizeForServer(0),
    boardYSizeForServer(0),
    rowSpatialBuf(),
    rowGlobalBuf(),
    rowMetaBuf(),
    hasRowMeta(false),
    result(nullptr),
    errorLogLockout(false),
    // If no symmetry is specified, it will use default or random based on config.
    symmetry(NNInputs::SYMMETRY_NOTSPECIFIED),
    policyOptimism(0.0)
{}

NNResultBuf::~NNResultBuf() {
}

//-------------------------------------------------------------------------------------

NNServerBuf::NNServerBuf(const NNEvaluator& nnEval, const LoadedModel* model)
  :inputBuffers(NULL)
{
  int maxBatchSize = nnEval.getMaxBatchSize();
  if(model != NULL)
    inputBuffers = NeuralNet::createInputBuffers(model,maxBatchSize,nnEval.getNNXLen(),nnEval.getNNYLen());
}

NNServerBuf::~NNServerBuf() {
  if(inputBuffers != NULL)
    NeuralNet::freeInputBuffers(inputBuffers);
  inputBuffers = NULL;
}

//-------------------------------------------------------------------------------------

NNEvaluator::NNEvaluator(
  const string& mName,
  const string& mFileName,
  const string& expectedSha256,
  Logger* lg,
  int maxBatchSz,
  int xLen,
  int yLen,
  bool rExactNNLen,
  bool iUseNHWC,
  int nnCacheSizePowerOfTwo,
  int nnMutexPoolSizePowerofTwo,
  bool skipNeuralNet,
  const string& homeDataDirOverride,
  enabled_t useFP16Mode,
  int numThr,
  const vector<int>& gpuIdxByServerThr,
  const string& rSeed,
  bool doRandomize,
  int defaultSymmetry,
  ConfigParser& cfg,
  const RemoteNNConfig& remoteConfig
)
  :modelName(mName),
   modelFileName(mFileName),
   nnXLen(xLen),
   nnYLen(yLen),
   requireExactNNLen(rExactNNLen),
   policySize(NNPos::getPolicySize(xLen,yLen)),
   inputsUseNHWC(iUseNHWC),
   usingFP16Mode(useFP16Mode),
   numThreads(numThr),
   gpuIdxByServerThread(gpuIdxByServerThr),
   randSeed(rSeed),
   debugSkipNeuralNet(skipNeuralNet),
   warmupForTiming(false),
   computeContext(NULL),
   loadedModel(NULL),
   nnCacheTable(NULL),
   logger(lg),
   internalModelName(),
   modelVersion(-1),
   inputsVersion(-1),
   numInputMetaChannels(0),
   postProcessParams(),
   numServerThreadsEverSpawned(0),
   serverThreads(),
   maxBatchSize(maxBatchSz),
   numEffectiveDevices((!skipNeuralNet && remoteConfig.remoteOnly) ? 0 : NeuralNet::getNumEffectiveDevices(cfg, gpuIdxByServerThr)),
   m_numRowsProcessed(0),
   m_numBatchesProcessed(0),
   m_numCacheHits(0),
   bufferMutex(),
   isKilled(false),
   isKilledAtomic(false),
   numServerThreadsStartingUp(0),
   mainThreadWaitingForSpawn(),
   numOngoingEvals(0),
   numWaitingEvals(0),
   numEvalsToAwaken(0),
   waitingForFinish(),
   currentDoRandomize(doRandomize),
   currentDefaultSymmetry(defaultSymmetry),
   maxRowsToSendPerBatch(maxBatchSz),
   queryQueue(),
   handleStartupLatch(),
   remoteOnly(!skipNeuralNet && remoteConfig.remoteOnly),
   remoteTimeoutSeconds(remoteConfig.timeoutSeconds),
   remoteModelDesc(),
   remoteServers(),
   remoteClientsMutex(),
   killCV()
{
  if(nnXLen > NNPos::MAX_BOARD_LEN)
    throw StringError("Maximum supported nnEval board size is " + Global::intToString(NNPos::MAX_BOARD_LEN));
  if(nnYLen > NNPos::MAX_BOARD_LEN)
    throw StringError("Maximum supported nnEval board size is " + Global::intToString(NNPos::MAX_BOARD_LEN));
  if(maxBatchSize <= 0)
    throw StringError("maxBatchSize is negative: " + Global::intToString(maxBatchSize));
  if(gpuIdxByServerThread.size() != numThreads)
    throw StringError("gpuIdxByServerThread.size() != numThreads");

  if(logger != NULL) {
    logger->write(
      "Initializing neural net buffer to be size " +
      Global::intToString(nnXLen) + " * " + Global::intToString(nnYLen) +
      (requireExactNNLen ? " exactly" : " allowing smaller boards")
    );
  }

  if(nnCacheSizePowerOfTwo >= 0)
    nnCacheTable = new NNCacheTable(nnCacheSizePowerOfTwo, nnMutexPoolSizePowerofTwo);

  try {
    if(!debugSkipNeuralNet) {
      string referenceSha256 = expectedSha256;
      if(!remoteOnly) {
        vector<int> gpuIdxs = gpuIdxByServerThread;
        std::sort(gpuIdxs.begin(), gpuIdxs.end());
        auto last = std::unique(gpuIdxs.begin(), gpuIdxs.end());
        gpuIdxs.erase(last,gpuIdxs.end());
        loadedModel = NeuralNet::loadModelFile(modelFileName,expectedSha256);
        const ModelDesc& desc = NeuralNet::getModelDesc(loadedModel);
        internalModelName = desc.name;
        modelVersion = desc.modelVersion;
        inputsVersion = NNModelVersion::getInputsVersion(modelVersion);
        numInputMetaChannels = desc.numInputMetaChannels;
        referenceSha256 = desc.sha256;
        computeContext = NeuralNet::createComputeContext(
          gpuIdxs,logger,nnXLen,nnYLen,
          homeDataDirOverride,
          usingFP16Mode,loadedModel,cfg
        );
        // Snapshot postProcessParams only after createComputeContext: backends may apply
        // config-dependent transforms to the model desc there (e.g. the ONNX backend's
        // scale8 workaround multiplies outputScaleMultiplier by 8).
        postProcessParams = desc.postProcessParams;
      }

      if(remoteOnly && remoteConfig.serverAddresses.empty())
        throw StringError("Remote-only NNEvaluator requires at least one remote NN server address");

      for(const string& addr : remoteConfig.serverAddresses) {
        auto client = std::make_unique<RemoteNNClient>(addr, remoteTimeoutSeconds, &isKilledAtomic);
        RemoteNNServerInfo info = client->connectAndHandshake(nnXLen, nnYLen, requireExactNNLen, referenceSha256);

        const string remoteModelName = info.modelDesc.name;
        if(remoteOnly && remoteModelDesc == nullptr) {
          referenceSha256 = info.modelDesc.sha256;
          internalModelName = info.modelDesc.name;
          modelVersion = info.modelDesc.modelVersion;
          inputsVersion = NNModelVersion::getInputsVersion(modelVersion);
          numInputMetaChannels = info.modelDesc.numInputMetaChannels;
          postProcessParams = info.modelDesc.postProcessParams;
          remoteModelDesc = std::make_unique<ModelDesc>(std::move(info.modelDesc));
        }
        else {
          const ModelDesc* refDesc = getModelDesc();
          testAssert(refDesc != NULL);
          if(
            info.modelDesc.modelVersion != refDesc->modelVersion ||
            info.modelDesc.numInputChannels != refDesc->numInputChannels ||
            info.modelDesc.numInputGlobalChannels != refDesc->numInputGlobalChannels ||
            info.modelDesc.numInputMetaChannels != refDesc->numInputMetaChannels
          ) {
            throw StringError("Remote NN server '" + addr + "' model metadata does not match local/primary model");
          }
        }

        int clientThreads =
          remoteConfig.threadsPerServer > 0 ? remoteConfig.threadsPerServer :
          std::max(2, info.numServerThreads);

        numEffectiveDevices += info.numGpus;

        if(logger != NULL) {
          logger->write(
            "Connected remote NN server " + addr +
            ": model=" + remoteModelName +
            " gpus=" + Global::intToString(info.numGpus) +
            " serverThreads=" + Global::intToString(info.numServerThreads) +
            " clientStreams=" + Global::intToString(clientThreads) +
            " maxBatch=" + Global::intToString(info.maxBatchSize) +
            " fp16=" + (info.usingFP16 ? "true" : "false")
          );
        }

        RemoteServerState state;
        state.address = addr;
        state.maxBatchSize = info.maxBatchSize;
        state.numGpus = info.numGpus;
        state.numServerThreads = info.numServerThreads;
        state.usingFP16 = info.usingFP16;
        state.numClientThreads = clientThreads;
        state.initialClient = std::move(client);
        remoteServers.push_back(std::move(state));
      }
    }
    else {
      internalModelName = "random";
      modelVersion = NNModelVersion::defaultModelVersion;
      inputsVersion = NNModelVersion::getInputsVersion(modelVersion);
    }
  }
  catch(...) {
    if(computeContext != NULL)
      NeuralNet::freeComputeContext(computeContext);
    computeContext = NULL;
    if(loadedModel != NULL)
      NeuralNet::freeLoadedModel(loadedModel);
    loadedModel = NULL;
    delete nnCacheTable;
    nnCacheTable = NULL;
    throw;
  }

  // Reserve a decent amount above the batch size so that allocation is unlikely.
  queryQueue.reserve(maxBatchSize * 4 * std::max(1, getNumServerThreads()));
  // Starts readonly. Becomes writable once we spawn server threads
  queryQueue.setReadOnly();
}

NNEvaluator::~NNEvaluator() {
  killServerThreads();

  if(computeContext != NULL)
    NeuralNet::freeComputeContext(computeContext);
  computeContext = NULL;

  if(loadedModel != NULL)
    NeuralNet::freeLoadedModel(loadedModel);
  loadedModel = NULL;

  delete nnCacheTable;
}

string NNEvaluator::getModelName() const {
  return modelName;
}
string NNEvaluator::getModelFileName() const {
  return modelFileName;
}
string NNEvaluator::getInternalModelName() const {
  return internalModelName;
}

static bool tryAbbreviateStepString(const string& input, string& buf) {
  size_t i = 0;
  while(i < input.length() && !Global::isDigit(input[i]))
    i++;
  if(i > 1)
    return false;

  string prefix = input.substr(0, i);
  int64_t number;
  bool suc = Global::tryStringToInt64(input.substr(i),number);
  if(!suc)
    return false;

  if(number >= 10000000)
    buf = prefix + std::to_string(number / 1000000) + "M";
  else if(number >= 10000)
    buf = prefix + std::to_string(number / 1000) + "K";
  else
    buf = input;
  return true;
}

string NNEvaluator::getAbbrevInternalModelName() const {
  string name = getInternalModelName();
  std::vector<string> pieces = Global::split(name,'-');
  std::vector<string> newPieces;
  for(const string& piece: pieces) {
    string buf;
    if(piece == "kata1") {
      // skip
    }
    else if(piece.size() > 1 && piece[0] == 's' && tryAbbreviateStepString(piece,buf)) {
      newPieces.push_back(buf);
    }
    else if(piece.size() > 1 && piece[0] == 'd' && tryAbbreviateStepString(piece,buf)) {
      // skip
    }
    else {
      newPieces.push_back(piece);
    }
  }
  return Global::concat(newPieces,"-");
}

Logger* NNEvaluator::getLogger() {
  return logger;
}
bool NNEvaluator::isNeuralNetLess() const {
  return debugSkipNeuralNet;
}
bool NNEvaluator::isRemoteOnly() const {
  return remoteOnly;
}
bool NNEvaluator::hasRemoteServers() const {
  return !remoteServers.empty();
}
bool NNEvaluator::getInputsUseNHWC() const {
  return inputsUseNHWC;
}
const ModelPostProcessParams& NNEvaluator::getPostProcessParams() const {
  return postProcessParams;
}
const ModelDesc* NNEvaluator::getModelDesc() const {
  if(loadedModel != NULL)
    return &NeuralNet::getModelDesc(loadedModel);
  return remoteModelDesc.get();
}
int NNEvaluator::getMaxBatchSize() const {
  return maxBatchSize;
}
int NNEvaluator::getMaxRowsToSendPerBatch() const {
  return maxRowsToSendPerBatch.load(std::memory_order_acquire);
}
void NNEvaluator::setMaxRowsToSendPerBatch(int maxRows) {
  if(maxRows <= 0 || maxRows > maxBatchSize)
    throw StringError("Invalid setting for max rows to send per batch");
  maxRowsToSendPerBatch.store(maxRows,std::memory_order_release);
}
bool NNEvaluator::requiresSGFMetadata() const {
  return numInputMetaChannels > 0;
}

int NNEvaluator::getNumGpus() const {
  return numEffectiveDevices;
}
int NNEvaluator::getNumServerThreads() const {
  int total = (int)gpuIdxByServerThread.size();
  for(const RemoteServerState& s : remoteServers)
    total += s.numClientThreads;
  return total;
}
const std::vector<int>& NNEvaluator::getGpuIdxByServerThread() const {
  return gpuIdxByServerThread;
}
std::set<int> NNEvaluator::getGpuIdxs() const {
  std::set<int> gpuIdxs;
#ifdef USE_EIGEN_BACKEND
  if(!remoteOnly)
    gpuIdxs.insert(0);
#else
  for(int i = 0; i<gpuIdxByServerThread.size(); i++) {
    gpuIdxs.insert(gpuIdxByServerThread[i]);
  }
#endif
  return gpuIdxs;
}

int NNEvaluator::getNNXLen() const {
  return nnXLen;
}
int NNEvaluator::getNNYLen() const {
  return nnYLen;
}
bool NNEvaluator::getRequireExactNNLen() const {
  return requireExactNNLen;
}
int NNEvaluator::getModelVersion() const {
  return modelVersion;
}
double NNEvaluator::getTrunkSpatialConvDepth() const {
  const ModelDesc* desc = getModelDesc();
  return desc != NULL ? desc->getTrunkSpatialConvDepth() : 0.0;
}

int64_t NNEvaluator::getNumModelParameters() const {
  const ModelDesc* desc = getModelDesc();
  return desc != NULL ? desc->getNumParameters() : 0;
}

bool NNEvaluator::modelHasAnyTransformerBlocks() const {
  const ModelDesc* desc = getModelDesc();
  return desc != NULL ? desc->hasAnyTransformerBlocks() : false;
}

bool NNEvaluator::modelHasAnyNestedBottleneckBlocks() const {
  const ModelDesc* desc = getModelDesc();
  return desc != NULL ? desc->hasAnyNestedBottleneckBlocks() : false;
}

enabled_t NNEvaluator::getUsingFP16Mode() const {
  return usingFP16Mode;
}

bool NNEvaluator::supportsShorttermError() const {
  return modelVersion >= 9;
}

bool NNEvaluator::modelPreferPassAliveUnderSuicideRules() const {
  const ModelDesc* desc = getModelDesc();
  if(desc == NULL)
    return false;
  return desc->preferPassAliveUnderSuicideRules;
}

bool NNEvaluator::modelPreferExcludeTerritoryAdjacentToAtari() const {
  const ModelDesc* desc = getModelDesc();
  if(desc == NULL)
    return false;
  return desc->preferExcludeTerritoryAdjacentToAtari;
}

bool NNEvaluator::getDoRandomize() const {
  return currentDoRandomize.load(std::memory_order_acquire);
}
int NNEvaluator::getDefaultSymmetry() const {
  return currentDefaultSymmetry.load(std::memory_order_acquire);
}
void NNEvaluator::setDoRandomize(bool b) {
  currentDoRandomize.store(b, std::memory_order_release);
}
void NNEvaluator::setDefaultSymmetry(int s) {
  currentDefaultSymmetry.store(s, std::memory_order_release);
}

Rules NNEvaluator::getSupportedRules(const Rules& desiredRules, bool& supported) const {
  const ModelDesc* desc = getModelDesc();
  if(desc == NULL) {
    supported = true;
    return desiredRules;
  }
  return desc->getSupportedRules(desiredRules, supported);
}

uint64_t NNEvaluator::numRowsProcessed() const {
  return m_numRowsProcessed.load(std::memory_order_relaxed);
}
uint64_t NNEvaluator::numBatchesProcessed() const {
  return m_numBatchesProcessed.load(std::memory_order_relaxed);
}
double NNEvaluator::averageProcessedBatchSize() const {
  uint64_t numBatches = numBatchesProcessed();
  if(numBatches == 0)
    return 0.0;
  return (double)numRowsProcessed() / (double)numBatches;
}
uint64_t NNEvaluator::numCacheHits() const {
  return m_numCacheHits.load(std::memory_order_relaxed);
}

void NNEvaluator::clearStats() {
  m_numRowsProcessed.store(0);
  m_numBatchesProcessed.store(0);
  m_numCacheHits.store(0);
}

void NNEvaluator::clearCache() {
  if(nnCacheTable != NULL)
    nnCacheTable->clear();
}


bool NNEvaluator::isAnyThreadUsingFP16() const {
  lock_guard<std::mutex> lock(bufferMutex);
  for(const int& isUsingFP16: serverThreadsIsUsingFP16) {
    if(isUsingFP16)
      return true;
  }
  return false;
}

static void serveEvals(
  string randSeedThisThread,
  NNEvaluator* nnEval,
  int idxForThisThread,
  int serverThreadIdx,
  bool isRemote
) {
  Rand rand(randSeedThisThread);

  // We're in big trouble if this raises an exception (e.g. out of GPU memory) and causes possibly
  // the only nnEval thread to die, so let the exception escape and terminate the process. But log
  // and print the error first, since on some platforms an exception escaping a thread aborts
  // without printing anything. cerr is used unconditionally rather than only when there is no
  // logger, since the logger may be temporarily disabled (e.g. the benchmark suppresses logging
  // while respawning server threads).
  try {
    if(isRemote)
      nnEval->serveRemote(rand,idxForThisThread,serverThreadIdx);
    else
      nnEval->serve(rand,idxForThisThread,serverThreadIdx);
  }
  catch(const std::exception& e) {
    Logger* logger = nnEval->getLogger();
    if(logger != NULL)
      logger->write(string("ERROR: NN server thread failed: ") + e.what());
    cerr << (string("ERROR: NN server thread failed: ") + e.what()) << endl;
    throw;
  }
  catch(...) {
    Logger* logger = nnEval->getLogger();
    if(logger != NULL)
      logger->write("ERROR: NN server thread failed with an exception that is not a std::exception");
    cerr << "ERROR: NN server thread failed with an exception that is not a std::exception" << endl;
    throw;
  }
}

void NNEvaluator::setNumThreads(const vector<int>& gpuIdxByServerThr) {
  if(serverThreads.size() != 0)
    throw StringError("NNEvaluator::setNumThreads called when threads were already running!");
  if(remoteOnly && !gpuIdxByServerThr.empty())
    throw StringError("NNEvaluator::setNumThreads cannot add local GPU threads to a remote-only evaluator");
  numThreads = (int)gpuIdxByServerThr.size();
  gpuIdxByServerThread = gpuIdxByServerThr;
}

void NNEvaluator::setWarmupForTiming(bool b) {
  if(serverThreads.size() != 0)
    throw StringError("NNEvaluator::setWarmupForTiming called when threads were already running!");
  warmupForTiming = b;
}

void NNEvaluator::spawnServerThreads() {
  if(serverThreads.size() != 0)
    throw StringError("NNEvaluator::spawnServerThreads called when threads were already running!");

  const int totalThreads = getNumServerThreads();
  {
    lock_guard<std::mutex> lock(bufferMutex);
    serverThreadsIsUsingFP16.resize(totalThreads,0);
  }

  queryQueue.unsetReadOnly();

  // Fresh each spawn, since a respawn may be for different batch sizes or settings that need
  // their own one-time library setup.
  handleStartupLatch = std::make_unique<ComputeHandleStartupLatch>();

  numServerThreadsStartingUp = totalThreads;
  int threadIdx = 0;
  for(int i = 0; i<numThreads; i++) {
    int gpuIdxForThisThread = gpuIdxByServerThread[i];
    string randSeedThisThread = randSeed + ":NNEvalServerThread:" + Global::intToString(numServerThreadsEverSpawned);
    numServerThreadsEverSpawned++;
    std::thread* thread = new std::thread(
      &serveEvals,randSeedThisThread,this,gpuIdxForThisThread,threadIdx,false
    );
    serverThreads.push_back(thread);
    threadIdx++;
  }

  for(int sIdx = 0; sIdx < (int)remoteServers.size(); sIdx++) {
    for(int c = 0; c < remoteServers[sIdx].numClientThreads; c++) {
      string randSeedThisThread = randSeed + ":NNEvalRemoteThread:" + Global::intToString(numServerThreadsEverSpawned);
      numServerThreadsEverSpawned++;
      std::thread* thread = new std::thread(
        &serveEvals,randSeedThisThread,this,sIdx,threadIdx,true
      );
      serverThreads.push_back(thread);
      threadIdx++;
    }
  }

  unique_lock<std::mutex> lock(bufferMutex);
  while(numServerThreadsStartingUp > 0)
    mainThreadWaitingForSpawn.wait(lock);
}

void NNEvaluator::killServerThreads() {
  unique_lock<std::mutex> lock(bufferMutex);
  isKilled = true;
  isKilledAtomic.store(true, std::memory_order_release);
  lock.unlock();
  killCV.notify_all();
  queryQueue.setReadOnly();

  waitingForFinish.notify_all();

  for(size_t i = 0; i<serverThreads.size(); i++)
    serverThreads[i]->join();
  for(size_t i = 0; i<serverThreads.size(); i++)
    delete serverThreads[i];
  serverThreads.clear();
  serverThreadsIsUsingFP16.clear();

  // Can unset now that threads are dead
  isKilled = false;
  isKilledAtomic.store(false, std::memory_order_release);

  testAssert(numOngoingEvals == 0);
  testAssert(numWaitingEvals == 0);
  testAssert(numEvalsToAwaken == 0);
}

void NNEvaluator::fillRowBufs(
  const Board& board,
  const BoardHistory& history,
  Player nextPlayer,
  const SGFMetadata* sgfMeta,
  const MiscNNInputParams& nnInputParams,
  NNResultBuf& buf
) const {
  const int rowSpatialLen = NNModelVersion::getNumSpatialFeatures(modelVersion) * nnXLen * nnYLen;
  if(buf.rowSpatialBuf.size() < rowSpatialLen)
    buf.rowSpatialBuf.resize(rowSpatialLen);
  const int rowGlobalLen = NNModelVersion::getNumGlobalFeatures(modelVersion);
  if(buf.rowGlobalBuf.size() < rowGlobalLen)
    buf.rowGlobalBuf.resize(rowGlobalLen);
  const int rowMetaLen = numInputMetaChannels;
  if(buf.rowMetaBuf.size() < rowMetaLen)
    buf.rowMetaBuf.resize(rowMetaLen);

  NNInputs::fillRow(
    inputsVersion, board, history, nextPlayer, nnInputParams, nnXLen, nnYLen, inputsUseNHWC,
    buf.rowSpatialBuf.data(), buf.rowGlobalBuf.data());

  if(rowMetaLen > 0) {
    if(sgfMeta == NULL)
      Global::fatalError("SGFMetadata is required for " + modelName + " but was not provided");
    if(!sgfMeta->initialized)
      Global::fatalError("SGFMetadata is required for " + modelName + " but was not initialized. Did you specify humanSLProfile=... in katago's config or via overrides?");
    SGFMetadata::fillMetadataRow(
      sgfMeta,
      buf.rowMetaBuf.data(),
      nextPlayer,
      board.x_size*board.y_size
    );
    buf.hasRowMeta = true;
  }
  else {
    buf.hasRowMeta = false;
  }
}

void NNEvaluator::maybeWarmupComputeHandle(ComputeHandle* gpuHandle, int serverThreadIdx) {
  if(gpuHandle == NULL || debugSkipNeuralNet || loadedModel == NULL)
    return;

  // The backend reports which warmup it needs (see NeuralNet::WarmupConfig). Every backend gets at
  // least one forward pass at batch size 1. GPU libraries defer some one-time setup to the first
  // run, and this pass makes that setup happen while this thread still holds its
  // ComputeHandleStartupLatch turn.
  const NeuralNet::WarmupConfig warmupConfig = NeuralNet::getWarmupConfig(gpuHandle);
  const NeuralNet::WarmupConfig::Passes& passes = warmupForTiming ? warmupConfig.forTiming : warmupConfig.normal;
  const int warmupModeMaxBatchSize = std::max(1, std::min(passes.warmupModeMaxBatchSize, maxBatchSize));
  const int ordinaryMaxBatchSize = std::max(0, std::min(passes.ordinaryMaxBatchSize, maxBatchSize));
  const int warmupMaxBatchSize = std::max(warmupModeMaxBatchSize, ordinaryMaxBatchSize);
  if(warmupMaxBatchSize > 1 && logger != NULL) {
    logger->write(
      "NN server thread " + Global::intToString(serverThreadIdx) +
      ": warming up batch sizes 1.." + Global::intToString(warmupModeMaxBatchSize) +
      (ordinaryMaxBatchSize > 0 ? ", then a second pass over 1.." + Global::intToString(ordinaryMaxBatchSize) : "")
    );
  }

  // Empty board of the configured size, default rules/params. Outputs are discarded, only the
  // forward passes matter.
  Board board(nnXLen, nnYLen);
  //Featurize the way this model expects (a no-op under Tromp-Taylorish rules, but robust if the
  //warmup rules ever change).
  BoardHistory history(
    board, P_BLACK, Rules::getTrompTaylorish(), 0,
    BoardHistoryModes(modelPreferPassAliveUnderSuicideRules(), modelPreferExcludeTerritoryAdjacentToAtari())
  );
  MiscNNInputParams nnInputParams;
  SGFMetadata sgfMeta;
  const SGFMetadata* sgfMetaPtr = NULL;
  if(numInputMetaChannels > 0) {
    sgfMeta = SGFMetadata::makeDummyWarmupProfile();
    sgfMetaPtr = &sgfMeta;
  }

  // Mark the handle as warming up so the backend treats lazy-graph-compilation failures (e.g. cudnn
  // SDPA) leniently, falling back to a custom kernel instead of failing hard. Restored when done.
  bool prevIsWarmup = NeuralNet::setIsWarmup(gpuHandle, true);

  InputBuffers* inputBuffers = NeuralNet::createInputBuffers(loadedModel, maxBatchSize, nnXLen, nnYLen);

  // Reusable per-row input; identical for every row since it's an empty board.
  std::vector<std::unique_ptr<NNResultBuf>> ownedBufs;
  std::vector<NNResultBuf*> resultBufs;
  ownedBufs.reserve(warmupMaxBatchSize);
  resultBufs.reserve(warmupMaxBatchSize);
  for(int i = 0; i < warmupMaxBatchSize; i++) {
    ownedBufs.push_back(std::make_unique<NNResultBuf>());
    NNResultBuf* buf = ownedBufs.back().get();
    fillRowBufs(board, history, P_BLACK, sgfMetaPtr, nnInputParams, *buf);
    buf->symmetry = 0;
    buf->policyOptimism = nnInputParams.policyOptimism;
    resultBufs.push_back(buf);
  }

  auto runBatch = [&](int batchSize) {
    std::vector<NNOutput*> outputs;
    outputs.reserve(batchSize);
    for(int row = 0; row < batchSize; row++) {
      NNOutput* out = new NNOutput();
      out->nnXLen = nnXLen;
      out->nnYLen = nnYLen;
      out->whiteOwnerMap = NULL;
      outputs.push_back(out);
    }
    NeuralNet::getOutput(gpuHandle, inputBuffers, batchSize, resultBufs.data(), outputs);
    for(NNOutput* out : outputs)
      delete out;
  };

  for(int batchSize = 1; batchSize <= warmupModeMaxBatchSize; batchSize++)
    runBatch(batchSize);

  NeuralNet::setIsWarmup(gpuHandle, prevIsWarmup);

  for(int batchSize = 1; batchSize <= ordinaryMaxBatchSize; batchSize++)
    runBatch(batchSize);

  NeuralNet::freeInputBuffers(inputBuffers);
}

NNEvalBenchmarkResult NNEvaluator::benchmarkPureForward(
  int numWarmups,
  int numIterations,
  const std::vector<int>& boardSizes
) {
  if(numIterations <= 0)
    throw StringError("benchmarkPureForward: numIterations must be positive");
  if(numWarmups < 0)
    throw StringError("benchmarkPureForward: numWarmups must be nonnegative");
  if(boardSizes.size() <= 0)
    throw StringError("benchmarkPureForward: no board sizes specified");
  if(debugSkipNeuralNet || (!remoteOnly && (loadedModel == NULL || computeContext == NULL)))
    throw StringError("benchmarkPureForward requires a real neural net model");
  if(serverThreads.size() > 0)
    throw StringError("benchmarkPureForward: server threads must not be spawned");
  for(int bSize: boardSizes) {
    if(bSize < 2 || bSize > nnXLen || bSize > nnYLen)
      throw StringError("benchmarkPureForward: board size " + Global::intToString(bSize) + " out of range for NN buffer size");
    if(requireExactNNLen && (bSize != nnXLen || bSize != nnYLen))
      throw StringError("benchmarkPureForward: requireExactNNLen is set but board size " + Global::intToString(bSize) + " does not fill the NN buffer");
  }

  const int numLocalThreads = (int)gpuIdxByServerThread.size();
  const int numThreadsToUse = getNumServerThreads();
  const int batchSize = maxBatchSize;
  testAssert(numThreadsToUse > 0);

  vector<int> remoteServerIdxByThread;
  remoteServerIdxByThread.reserve(numThreadsToUse);
  for(int i = 0; i < numLocalThreads; i++)
    remoteServerIdxByThread.push_back(-1);
  for(int sIdx = 0; sIdx < (int)remoteServers.size(); sIdx++) {
    for(int c = 0; c < remoteServers[sIdx].numClientThreads; c++)
      remoteServerIdxByThread.push_back(sIdx);
  }
  testAssert((int)remoteServerIdxByThread.size() == numThreadsToUse);

  // Left populated after the benchmark returns, deliberately: callers query
  // isAnyThreadUsingFP16() afterward to report what precision was measured.
  {
    std::lock_guard<std::mutex> lock(bufferMutex);
    if(serverThreadsIsUsingFP16.size() < (size_t)numThreadsToUse)
      serverThreadsIsUsingFP16.resize(numThreadsToUse,0);
  }

  NNEvalBenchmarkResult result;
  result.batchSize = batchSize;
  result.numThreads = numThreadsToUse;
  result.numIterations = numIterations;
  result.perThreadIterationSeconds.resize(numThreadsToUse);
  result.perThreadMedianSeconds.assign(numThreadsToUse, 0.0);
  result.perThreadNNEvalsPerSec.assign(numThreadsToUse, 0.0);
  result.sumMedianNNEvalsPerSec = 0.0;
  result.actualWallSeconds = 0.0;
  result.actualWallNNEvalsPerSec = 0.0;

  std::atomic<int> readyCount(0);
  std::atomic<bool> startFlag(false);
  std::atomic<bool> anyError(false);
  std::mutex errorMutex;
  std::exception_ptr firstError;

  // Per-thread end-of-timed-loop timestamps, so that wall time excludes compute handle
  // teardown (freeing the model is slow and an early finisher's frees can also perturb
  // other threads' tail iterations, but that perturbation is at least visible in samples).
  std::vector<std::chrono::steady_clock::time_point> threadEndTimes(numThreadsToUse);

  ComputeHandleStartupLatch startupLatch;

  std::vector<std::thread> threads;
  threads.reserve(numThreadsToUse);
  for(int threadIdx = 0; threadIdx < numThreadsToUse; threadIdx++) {
    threads.emplace_back([&,threadIdx]() {
      try {
        const int remoteServerIdx = remoteServerIdxByThread[threadIdx];
        ComputeHandle* gpuHandle = NULL;
        std::unique_ptr<NNServerBuf> serverBuf;
        std::unique_ptr<RemoteNNClient> remoteClient;
        const ModelDesc* desc = getModelDesc();
        testAssert(desc != NULL);
        const float outputRescale =
          postProcessParams.outputScaleMultiplier != 1.0f ? (1.0f / postProcessParams.outputScaleMultiplier) : 1.0f;

        if(remoteServerIdx >= 0) {
          RemoteServerState& srv = remoteServers[remoteServerIdx];
          remoteClient = acquireRemoteClient(remoteServerIdx);
          std::lock_guard<std::mutex> lock(bufferMutex);
          if((size_t)threadIdx < serverThreadsIsUsingFP16.size())
            serverThreadsIsUsingFP16[threadIdx] = srv.usingFP16 ? 1 : 0;
        }
        else {
          // Same startup ordering as serve().
          ComputeHandleStartupLatch::Turn startupTurn(startupLatch);
          gpuHandle = NeuralNet::createComputeHandle(
            computeContext,
            loadedModel,
            logger,
            maxBatchSize,
            requireExactNNLen,
            inputsUseNHWC,
            gpuIdxByServerThread[threadIdx],
            threadIdx
          );
          try {
            serverBuf = std::make_unique<NNServerBuf>(*this, loadedModel);
            maybeWarmupComputeHandle(gpuHandle, threadIdx);
          }
          catch(...) {
            serverBuf.reset();
            NeuralNet::freeComputeHandle(gpuHandle);
            throw;
          }
          startupTurn.finish();
          std::lock_guard<std::mutex> lock(bufferMutex);
          if((size_t)threadIdx < serverThreadsIsUsingFP16.size())
            serverThreadsIsUsingFP16[threadIdx] = NeuralNet::isUsingFP16(gpuHandle) ? 1 : 0;
        }

        try {
          MiscNNInputParams nnInputParams;
          SGFMetadata sgfMeta;
          const SGFMetadata* sgfMetaPtr = NULL;
          if(numInputMetaChannels > 0) {
            sgfMeta = SGFMetadata::makeDummyWarmupProfile();
            sgfMetaPtr = &sgfMeta;
          }

          // Empty boards, cycling through the requested sizes across the rows of the batch.
          // Position content doesn't affect speed, but board size does when masking is active.
          std::vector<std::unique_ptr<NNResultBuf>> ownedBufs;
          std::vector<NNResultBuf*> resultBufs;
          ownedBufs.reserve(batchSize);
          resultBufs.reserve(batchSize);
          for(int row = 0; row < batchSize; row++) {
            int bSize = boardSizes[row % boardSizes.size()];
            Board board(bSize, bSize);
            BoardHistory history(
              board, P_BLACK, Rules::getTrompTaylorish(), 0,
              BoardHistoryModes(modelPreferPassAliveUnderSuicideRules(), modelPreferExcludeTerritoryAdjacentToAtari())
            );
            ownedBufs.push_back(std::make_unique<NNResultBuf>());
            NNResultBuf* buf = ownedBufs.back().get();
            fillRowBufs(board, history, P_BLACK, sgfMetaPtr, nnInputParams, *buf);
            buf->symmetry = 0;
            buf->policyOptimism = nnInputParams.policyOptimism;
            resultBufs.push_back(buf);
          }

          std::vector<std::unique_ptr<NNOutput>> ownedOutputs;
          std::vector<NNOutput*> outputs;
          ownedOutputs.reserve(batchSize);
          outputs.reserve(batchSize);
          for(int row = 0; row < batchSize; row++) {
            ownedOutputs.push_back(std::make_unique<NNOutput>());
            NNOutput* out = ownedOutputs.back().get();
            out->nnXLen = nnXLen;
            out->nnYLen = nnYLen;
            out->whiteOwnerMap = NULL;
            outputs.push_back(out);
          }

          auto runOne = [&]() {
            if(remoteClient != nullptr)
              remoteClient->evalBatch(
                batchSize, nnXLen, nnYLen, inputsUseNHWC,
                desc->numInputChannels, desc->numInputGlobalChannels, numInputMetaChannels,
                outputRescale, resultBufs.data(), outputs
              );
            else
              NeuralNet::getOutput(gpuHandle, serverBuf->inputBuffers, batchSize, resultBufs.data(), outputs);
          };

          for(int i = 0; i < numWarmups; i++)
            runOne();

          readyCount.fetch_add(1);
          while(!startFlag.load(std::memory_order_acquire))
            std::this_thread::yield();

          std::vector<double>& times = result.perThreadIterationSeconds[threadIdx];
          times.reserve(numIterations);
          for(int i = 0; i < numIterations; i++) {
            std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
            runOne();
            std::chrono::steady_clock::time_point t1 = std::chrono::steady_clock::now();
            times.push_back(std::chrono::duration<double>(t1-t0).count());
          }
          threadEndTimes[threadIdx] = std::chrono::steady_clock::now();
        }
        catch(...) {
          serverBuf.reset();
          if(gpuHandle != NULL)
            NeuralNet::freeComputeHandle(gpuHandle);
          throw;
        }
        serverBuf.reset();
        if(gpuHandle != NULL)
          NeuralNet::freeComputeHandle(gpuHandle);
      }
      catch(...) {
        anyError.store(true);
        std::lock_guard<std::mutex> lock(errorMutex);
        if(firstError == nullptr)
          firstError = std::current_exception();
      }
    });
  }

  while(readyCount.load() < numThreadsToUse && !anyError.load())
    std::this_thread::yield();
  std::chrono::steady_clock::time_point wallStart = std::chrono::steady_clock::now();
  startFlag.store(true, std::memory_order_release);
  for(std::thread& t: threads)
    t.join();

  if(firstError != nullptr)
    std::rethrow_exception(firstError);

  std::chrono::steady_clock::time_point wallEnd = wallStart;
  for(int threadIdx = 0; threadIdx < numThreadsToUse; threadIdx++)
    wallEnd = std::max(wallEnd, threadEndTimes[threadIdx]);

  for(int threadIdx = 0; threadIdx < numThreadsToUse; threadIdx++) {
    std::vector<double> sorted = result.perThreadIterationSeconds[threadIdx];
    std::sort(sorted.begin(), sorted.end());
    double median =
      sorted.size() % 2 == 1 ? sorted[sorted.size()/2] :
      0.5 * (sorted[sorted.size()/2-1] + sorted[sorted.size()/2]);
    result.perThreadMedianSeconds[threadIdx] = median;
    result.perThreadNNEvalsPerSec[threadIdx] = median > 0.0 ? (double)batchSize / median : 0.0;
    result.sumMedianNNEvalsPerSec += result.perThreadNNEvalsPerSec[threadIdx];
  }
  result.actualWallSeconds = std::chrono::duration<double>(wallEnd - wallStart).count();
  if(result.actualWallSeconds > 0.0)
    result.actualWallNNEvalsPerSec =
      (double)numThreadsToUse * (double)batchSize * (double)numIterations / result.actualWallSeconds;
  return result;
}

std::unique_ptr<RemoteNNClient> NNEvaluator::acquireRemoteClient(int remoteServerIdx, int* serverMaxBatchOut) {
  RemoteServerState& srv = remoteServers[remoteServerIdx];
  std::unique_ptr<RemoteNNClient> client;
  {
    std::lock_guard<std::mutex> lock(remoteClientsMutex);
    if(srv.initialClient != nullptr)
      client = std::move(srv.initialClient);
  }
  if(client != nullptr) {
    if(serverMaxBatchOut != NULL)
      *serverMaxBatchOut = srv.maxBatchSize;
    return client;
  }
  const ModelDesc* desc = getModelDesc();
  testAssert(desc != NULL);
  client = std::make_unique<RemoteNNClient>(srv.address, remoteTimeoutSeconds, &isKilledAtomic);
  RemoteNNServerInfo info = client->connectAndHandshake(nnXLen, nnYLen, requireExactNNLen, desc->sha256);
  if(serverMaxBatchOut != NULL)
    *serverMaxBatchOut = info.maxBatchSize;
  return client;
}

void NNEvaluator::prepareBatchOutputs(
  const vector<NNResultBuf*>& resultBufs,
  vector<NNOutput*>& outputBuf,
  Rand& rand
) const {
  const bool doRandomize = currentDoRandomize.load(std::memory_order_acquire);
  const int defaultSymmetry = currentDefaultSymmetry.load(std::memory_order_acquire);
  const int numRows = (int)resultBufs.size();
  outputBuf.clear();
  outputBuf.reserve(numRows);
  for(int row = 0; row < numRows; row++) {
    NNOutput* emptyOutput = new NNOutput();
    testAssert(resultBufs[row] != NULL);
    emptyOutput->whiteWinProb = 0.0f;
    emptyOutput->whiteLossProb = 0.0f;
    emptyOutput->whiteNoResultProb = 0.0f;
    emptyOutput->whiteScoreMean = 0.0f;
    emptyOutput->whiteScoreMeanSq = 0.0f;
    emptyOutput->whiteLead = 0.0f;
    emptyOutput->varTimeLeft = 0.0f;
    emptyOutput->shorttermWinlossError = 0.0f;
    emptyOutput->shorttermScoreError = 0.0f;
    emptyOutput->nnXLen = nnXLen;
    emptyOutput->nnYLen = nnYLen;
    emptyOutput->whiteOwnerMap = resultBufs[row]->includeOwnerMap ? new float[nnXLen * nnYLen] : NULL;
    outputBuf.push_back(emptyOutput);

    if(resultBufs[row]->symmetry == NNInputs::SYMMETRY_NOTSPECIFIED) {
      if(doRandomize)
        resultBufs[row]->symmetry = rand.nextUInt(SymmetryHelpers::NUM_SYMMETRIES);
      else {
        testAssert(defaultSymmetry >= 0 && defaultSymmetry <= SymmetryHelpers::NUM_SYMMETRIES - 1);
        resultBufs[row]->symmetry = defaultSymmetry;
      }
    }
  }
}

void NNEvaluator::completeBatchAndNotify(
  vector<NNResultBuf*>& resultBufs,
  const vector<NNOutput*>& outputBuf,
  int64_t& numRowsHandledThisThread,
  int64_t& numBatchesHandledThisThread
) {
  const int numRows = (int)resultBufs.size();
  testAssert((int)outputBuf.size() == numRows);

  m_numRowsProcessed.fetch_add(numRows, std::memory_order_relaxed);
  m_numBatchesProcessed.fetch_add(1, std::memory_order_relaxed);
  numRowsHandledThisThread += numRows;
  numBatchesHandledThisThread += 1;

  for(int row = 0; row < numRows; row++) {
    testAssert(resultBufs[row] != NULL);
    NNResultBuf* resultBuf = resultBufs[row];
    resultBufs[row] = NULL;

    unique_lock<std::mutex> resultLock(resultBuf->resultMutex);
    testAssert(resultBuf->hasResult == false);
    resultBuf->result = std::shared_ptr<NNOutput>(outputBuf[row]);
    resultBuf->hasResult = true;
    resultBuf->clientWaitingForResult.notify_all();
    resultLock.unlock();
  }
}

void NNEvaluator::finishOngoingEvals(int numRows) {
  unique_lock<std::mutex> lock(bufferMutex);
  numOngoingEvals -= numRows;
  if(numWaitingEvals > 0) {
    numEvalsToAwaken += numWaitingEvals;
    numWaitingEvals = 0;
    waitingForFinish.notify_all();
  }
}

void NNEvaluator::serve(
  Rand& rand,
  int gpuIdxForThisThread,
  int serverThreadIdx
) {
  int64_t numBatchesHandledThisThread = 0;
  int64_t numRowsHandledThisThread = 0;

  ComputeHandle* gpuHandle = NULL;
  if(loadedModel != NULL) {
    ComputeHandleStartupLatch::Turn startupTurn(*handleStartupLatch);
    gpuHandle = NeuralNet::createComputeHandle(
      computeContext,
      loadedModel,
      logger,
      maxBatchSize,
      requireExactNNLen,
      inputsUseNHWC,
      gpuIdxForThisThread,
      serverThreadIdx
    );

    // Warm up lazily-compiled backend graphs before reporting this thread as started.
    maybeWarmupComputeHandle(gpuHandle, serverThreadIdx);
  }

  // Allocate input buffers only after createComputeHandle, which binds this thread to its GPU.
  // On the CUDA backend the pinned host allocation in the buffers initializes a context on the
  // thread's current device, so doing it before the GPU binding would leave a stray context
  // (and some wasted VRAM) on GPU 0 even when only other GPUs are configured.
  NNServerBuf buf(*this, loadedModel);

  {
    lock_guard<std::mutex> lock(bufferMutex);
    testAssert(serverThreadIdx < serverThreadsIsUsingFP16.size());
    serverThreadsIsUsingFP16[serverThreadIdx] = gpuHandle == NULL ? 0 : NeuralNet::isUsingFP16(gpuHandle) ? 1 : 0;
    numServerThreadsStartingUp--;
    if(numServerThreadsStartingUp <= 0)
      mainThreadWaitingForSpawn.notify_all();
  }

  vector<NNResultBuf*> resultBufs;
  resultBufs.reserve(maxBatchSize);

  vector<NNOutput*> outputBuf;

  while(true) {
    resultBufs.clear();
    int desiredBatchSize = std::min(maxBatchSize, maxRowsToSendPerBatch.load(std::memory_order_acquire));
    bool gotAnything = queryQueue.waitPopUpToN(resultBufs,desiredBatchSize);
    // Queue being closed is a signal that we're done.
    if(!gotAnything)
      break;

    int numRows = (int)resultBufs.size();
    testAssert(numRows > 0);

    if(debugSkipNeuralNet) {
      for(int row = 0; row < numRows; row++) {
        testAssert(resultBufs[row] != NULL);
        NNResultBuf* resultBuf = resultBufs[row];
        resultBufs[row] = NULL;

        int boardXSize = resultBuf->boardXSizeForServer;
        int boardYSize = resultBuf->boardYSizeForServer;

        unique_lock<std::mutex> resultLock(resultBuf->resultMutex);
        testAssert(resultBuf->hasResult == false);
        resultBuf->result = std::make_shared<NNOutput>();

        float* policyProbs = resultBuf->result->policyProbs;
        for(int i = 0; i<NNPos::MAX_NN_POLICY_SIZE; i++)
          policyProbs[i] = 0;

        // At this point, these aren't probabilities, since this is before the postprocessing
        // that happens for each result. These just need to be unnormalized log probabilities.
        // Illegal move filtering happens later.
        for(int y = 0; y<boardYSize; y++) {
          for(int x = 0; x<boardXSize; x++) {
            int pos = NNPos::xyToPos(x,y,nnXLen);
            policyProbs[pos] = (float)rand.nextGaussian();
          }
        }
        policyProbs[NNPos::locToPos(Board::PASS_LOC,boardXSize,nnXLen,nnYLen)] = (float)rand.nextGaussian();

        resultBuf->result->nnXLen = nnXLen;
        resultBuf->result->nnYLen = nnYLen;
        if(resultBuf->includeOwnerMap) {
          float* whiteOwnerMap = new float[nnXLen*nnYLen];
          for(int i = 0; i<nnXLen*nnYLen; i++)
            whiteOwnerMap[i] = 0.0;
          for(int y = 0; y<boardYSize; y++) {
            for(int x = 0; x<boardXSize; x++) {
              int pos = NNPos::xyToPos(x,y,nnXLen);
              whiteOwnerMap[pos] = (float)rand.nextGaussian() * 0.20f;
            }
          }
          resultBuf->result->whiteOwnerMap = whiteOwnerMap;
        }
        else {
          resultBuf->result->whiteOwnerMap = NULL;
        }

        // These aren't really probabilities. Win/Loss/NoResult will get softmaxed later
        double whiteWinProb = 0.0 + rand.nextGaussian() * 0.20;
        double whiteLossProb = 0.0 + rand.nextGaussian() * 0.20;
        double whiteScoreMean = 0.0 + rand.nextGaussian() * 0.20;
        double whiteScoreMeanSq = 0.0 + rand.nextGaussian() * 0.20;
        double whiteNoResultProb = 0.0 + rand.nextGaussian() * 0.20;
        double varTimeLeft = 0.5 * boardXSize * boardYSize;
        resultBuf->result->whiteWinProb = (float)whiteWinProb;
        resultBuf->result->whiteLossProb = (float)whiteLossProb;
        resultBuf->result->whiteNoResultProb = (float)whiteNoResultProb;
        resultBuf->result->whiteScoreMean = (float)whiteScoreMean;
        resultBuf->result->whiteScoreMeanSq = (float)whiteScoreMeanSq;
        resultBuf->result->whiteLead = (float)whiteScoreMean;
        resultBuf->result->varTimeLeft = (float)varTimeLeft;
        resultBuf->result->shorttermWinlossError = 0.0f;
        resultBuf->result->shorttermScoreError = 0.0f;
        resultBuf->result->policyOptimismUsed = (float)resultBuf->policyOptimism;
        resultBuf->hasResult = true;
        resultBuf->clientWaitingForResult.notify_all();
        resultLock.unlock();
      }
    }
    else {
      prepareBatchOutputs(resultBufs, outputBuf, rand);
      NeuralNet::getOutput(gpuHandle, buf.inputBuffers, numRows, resultBufs.data(), outputBuf);
      completeBatchAndNotify(resultBufs, outputBuf, numRowsHandledThisThread, numBatchesHandledThisThread);
    }

    finishOngoingEvals(numRows);
  }

  NeuralNet::freeComputeHandle(gpuHandle);
  if(logger != NULL) {
    logger->write(
      "GPU " + Global::intToString(gpuIdxForThisThread) + " finishing, processed " +
      Global::int64ToString(numRowsHandledThisThread) + " rows " +
      Global::int64ToString(numBatchesHandledThisThread) + " batches"
    );
  }
}

void NNEvaluator::serveRemote(
  Rand& rand,
  int remoteServerIdx,
  int serverThreadIdx
) {
  int64_t numBatchesHandledThisThread = 0;
  int64_t numRowsHandledThisThread = 0;

  RemoteServerState& srv = remoteServers[remoteServerIdx];
  const ModelDesc* desc = getModelDesc();
  testAssert(desc != NULL);
  const string expectedSha = desc->sha256;
  const int numSpatialCh = desc->numInputChannels;
  const int numGlobalCh = desc->numInputGlobalChannels;
  const float outputRescale =
    postProcessParams.outputScaleMultiplier != 1.0f ? (1.0f / postProcessParams.outputScaleMultiplier) : 1.0f;

  int serverMaxBatch = srv.maxBatchSize;
  std::unique_ptr<RemoteNNClient> client = acquireRemoteClient(remoteServerIdx, &serverMaxBatch);

  {
    lock_guard<std::mutex> lock(bufferMutex);
    testAssert(serverThreadIdx < (int)serverThreadsIsUsingFP16.size());
    serverThreadsIsUsingFP16[serverThreadIdx] = srv.usingFP16 ? 1 : 0;
    numServerThreadsStartingUp--;
    if(numServerThreadsStartingUp <= 0)
      mainThreadWaitingForSpawn.notify_all();
  }

  vector<NNResultBuf*> resultBufs;
  resultBufs.reserve(std::min(maxBatchSize, serverMaxBatch));
  vector<NNOutput*> outputBuf;

  while(true) {
    resultBufs.clear();
    int desiredBatchSize = std::min(
      std::min(maxBatchSize, maxRowsToSendPerBatch.load(std::memory_order_acquire)),
      serverMaxBatch
    );
    bool gotAnything = queryQueue.waitPopUpToN(resultBufs, desiredBatchSize);
    if(!gotAnything)
      break;

    int numRows = (int)resultBufs.size();
    testAssert(numRows > 0);

    prepareBatchOutputs(resultBufs, outputBuf, rand);

    try {
      client->evalBatch(
        numRows,
        nnXLen,
        nnYLen,
        inputsUseNHWC,
        numSpatialCh,
        numGlobalCh,
        numInputMetaChannels,
        outputRescale,
        resultBufs.data(),
        outputBuf
      );
    }
    catch(const std::exception& e) {
      for(NNOutput* out : outputBuf)
        delete out;
      outputBuf.clear();
      client->close();

      if(logger != NULL) {
        logger->write(
          "WARNING: Remote NN server " + srv.address + " failed (" + e.what() +
          "); re-queuing " + Global::intToString(numRows) + " eval(s) and reconnecting"
        );
      }

      // Re-queue unfinished work so healthy local or remote threads can complete it immediately.
      bool requeued = queryQueue.forcePushAll(resultBufs);
      if(!requeued || isKilledAtomic.load(std::memory_order_acquire))
        break;

      // Reconnect with bounded exponential backoff before pulling new work.
      int backoffMs = 200;
      bool reconnected = false;
      while(true) {
        {
          unique_lock<std::mutex> killLock(bufferMutex);
          if(killCV.wait_for(killLock, std::chrono::milliseconds(backoffMs), [&]() { return isKilled; }))
            break;
        }
        try {
          RemoteNNServerInfo reInfo = client->connectAndHandshake(nnXLen, nnYLen, requireExactNNLen, expectedSha);
          serverMaxBatch = reInfo.maxBatchSize;
          reconnected = true;
          if(logger != NULL)
            logger->write("Reconnected to remote NN server " + srv.address);
          break;
        }
        catch(const std::exception& reconnectErr) {
          if(isKilledAtomic.load(std::memory_order_acquire))
            break;
          if(logger != NULL)
            logger->write("WARNING: Reconnect to " + srv.address + " failed: " + reconnectErr.what());
          backoffMs = std::min(backoffMs * 2, 5000);
        }
      }
      if(!reconnected)
        break;
      continue;
    }

    completeBatchAndNotify(resultBufs, outputBuf, numRowsHandledThisThread, numBatchesHandledThisThread);
    finishOngoingEvals(numRows);
  }

  client->close();
  if(logger != NULL) {
    logger->write(
      "Remote " + srv.address + " (thread " + Global::intToString(serverThreadIdx) + ") finishing, processed " +
      Global::int64ToString(numRowsHandledThisThread) + " rows " +
      Global::int64ToString(numBatchesHandledThisThread) + " batches"
    );
  }
}

void NNEvaluator::evaluateRawBatch(vector<NNResultBuf*>& bufs) {
  testAssert(!isKilled);
  if(bufs.empty())
    return;
  for(NNResultBuf* buf : bufs) {
    testAssert(buf != NULL);
    buf->hasResult = false;
  }

  {
    unique_lock<std::mutex> lock(bufferMutex);
    numOngoingEvals += (int)bufs.size();
  }

  bool suc = queryQueue.forcePushAll(bufs);
  testAssert(suc);

  for(NNResultBuf* buf : bufs) {
    unique_lock<std::mutex> resultLock(buf->resultMutex);
    while(!buf->hasResult)
      buf->clientWaitingForResult.wait(resultLock);
  }
}

void NNEvaluator::waitForNextNNEvalIfAny() {
  unique_lock<std::mutex> lock(bufferMutex);
  if(numOngoingEvals <= 0)
    return;

  numWaitingEvals++;
  while(numEvalsToAwaken <= 0 && !isKilled)
    waitingForFinish.wait(lock);
  numEvalsToAwaken--;
}


static double softPlus(double x) {
  // Avoid blowup
  if(x > 40.0)
    return x;
  else
    return log(1.0 + exp(x));
}

static const int daggerPattern[9][8] = {
  {0,0,0,0,0,0,0,0},
  {0,0,0,0,0,0,0,0},
  {0,0,2,1,0,0,0,0},
  {0,0,2,1,0,0,0,0},
  {0,0,0,0,0,0,0,0},
  {0,2,1,0,0,0,0,0},
  {0,3,0,0,0,0,0,0},
  {0,0,0,0,0,0,0,0},
  {0,0,0,0,0,0,0,0},
};
static bool daggerMatch(const Board& board, Player nextPla, Loc& banned, int symmetry) {
  for(int yi = 0; yi < 9; yi++) {
    for(int xi = 0; xi < 8; xi++) {
      int y = yi;
      int x = xi;
      if((symmetry & 0x1) != 0)
        std::swap(x,y);
      if((symmetry & 0x2) != 0)
        x = board.x_size-1-x;
      if((symmetry & 0x4) != 0)
        y = board.y_size-1-y;
      Loc loc = Location::getLoc(x,y,board.x_size);
      int m = daggerPattern[yi][xi];
      if(m == 0 && board.colors[loc] != C_EMPTY)
        return false;
      if(m == 1 && board.colors[loc] != nextPla)
        return false;
      if(m == 2 && board.colors[loc] != getOpp(nextPla))
        return false;
      if(m == 3)
        banned = loc;
    }
  }
  return true;
}

std::shared_ptr<NNOutput>* NNEvaluator::averageMultipleSymmetries(
  const Board& board,
  const BoardHistory& history,
  Player nextPlayer,
  const SGFMetadata* sgfMeta,
  const MiscNNInputParams& baseNNInputParams,
  NNResultBuf& buf,
  bool includeOwnerMap,
  Rand& rand,
  int numSymmetriesToSample
) {
  MiscNNInputParams nnInputParams = baseNNInputParams;
  vector<std::shared_ptr<NNOutput>> ptrs;
  std::array<int, SymmetryHelpers::NUM_SYMMETRIES> symmetryIndexes;
  std::iota(symmetryIndexes.begin(), symmetryIndexes.end(), 0);
  for(int i = 0; i<numSymmetriesToSample; i++) {
    std::swap(symmetryIndexes[i], symmetryIndexes[rand.nextInt(i,SymmetryHelpers::NUM_SYMMETRIES-1)]);
    nnInputParams.symmetry = symmetryIndexes[i];
    bool skipCacheThisIteration = true; // Skip cache since there's no guarantee which symmetry is in the cache
    evaluate(
      board, history, nextPlayer, sgfMeta,
      nnInputParams,
      buf, skipCacheThisIteration, includeOwnerMap
    );
    ptrs.push_back(std::move(buf.result));
  }
  return new std::shared_ptr<NNOutput>(new NNOutput(ptrs));
}

void NNEvaluator::evaluate(
  const Board& board,
  const BoardHistory& history,
  Player nextPlayer,
  const MiscNNInputParams& nnInputParams,
  NNResultBuf& buf,
  bool skipCache,
  bool includeOwnerMap
) {
  evaluate(
    board,
    history,
    nextPlayer,
    NULL,
    nnInputParams,
    buf,
    skipCache,
    includeOwnerMap
  );
}

void NNEvaluator::evaluate(
  const Board& board,
  const BoardHistory& history,
  Player nextPlayer,
  const SGFMetadata* sgfMeta,
  const MiscNNInputParams& nnInputParamsArg,
  NNResultBuf& buf,
  bool skipCache,
  bool includeOwnerMap
) {
  testAssert(!isKilled);
  buf.hasResult = false;

  if(board.x_size > nnXLen || board.y_size > nnYLen)
    throw StringError("NNEvaluator was configured with nnXLen = " + Global::intToString(nnXLen) +
                      " nnYLen = " + Global::intToString(nnYLen) +
                      " but was asked to evaluate board with larger x or y size");
  if(requireExactNNLen) {
    if(board.x_size != nnXLen || board.y_size != nnYLen)
      throw StringError("NNEvaluator was configured with nnXLen = " + Global::intToString(nnXLen) +
                        " nnYLen = " + Global::intToString(nnYLen) +
                        " and requireExactNNLen, but was asked to evaluate board with different x or y size");
  }

  // Avoid using policy optimism for humanSL
  MiscNNInputParams nnInputParams = nnInputParamsArg;
  if(numInputMetaChannels > 0)
    nnInputParams.policyOptimism = 0.0;

  Hash128 nnHash = NNInputs::getHash(board, history, nextPlayer, nnInputParams);
  if(numInputMetaChannels > 0) {
    if(sgfMeta == NULL)
      Global::fatalError("SGFMetadata is required for " + modelName + " but was not provided");
    if(!sgfMeta->initialized)
      Global::fatalError("SGFMetadata is required for " + modelName + " but was not initialized. Did you specify humanSLProfile=... in katago's config or via overrides?");
    nnHash ^= sgfMeta->getHash(nextPlayer);
  }

  bool hadResultWithoutOwnerMap = false;
  shared_ptr<NNOutput> resultWithoutOwnerMap;
  if(nnCacheTable != NULL && !skipCache && nnCacheTable->get(nnHash,buf.result)) {
    if(!(includeOwnerMap && buf.result->whiteOwnerMap == NULL))
    {
      m_numCacheHits.fetch_add(1, std::memory_order_relaxed);
      buf.hasResult = true;
      return;
    }
    else {
      hadResultWithoutOwnerMap = true;
      resultWithoutOwnerMap = std::move(buf.result);
      buf.result = nullptr;
    }
  }
  buf.includeOwnerMap = includeOwnerMap;

  buf.boardXSizeForServer = board.x_size;
  buf.boardYSizeForServer = board.y_size;

  if(!debugSkipNeuralNet) {
    fillRowBufs(board, history, nextPlayer, sgfMeta, nnInputParams, buf);
  }

  buf.symmetry = nnInputParams.symmetry;
  buf.policyOptimism = nnInputParams.policyOptimism;

  unique_lock<std::mutex> lock(bufferMutex);
  numOngoingEvals += 1;
  lock.unlock();

  bool suc = queryQueue.forcePush(&buf);
  testAssert(suc);

  unique_lock<std::mutex> resultLock(buf.resultMutex);
  while(!buf.hasResult)
    buf.clientWaitingForResult.wait(resultLock);
  resultLock.unlock();

  // Perform postprocessing on the result - turn the nn output into probabilities
  // As a hack though, if the only thing we were missing was the ownermap, just grab the old policy and values
  // and use those. This avoids recomputing in a randomly different orientation when we just need the ownermap
  // and causing policy weights to be different, which would reduce performance of successive searches in a game
  // by making the successive searches distribute their playouts less coherently and using the cache more poorly.
  if(hadResultWithoutOwnerMap) {
    buf.result->whiteWinProb = resultWithoutOwnerMap->whiteWinProb;
    buf.result->whiteLossProb = resultWithoutOwnerMap->whiteLossProb;
    buf.result->whiteNoResultProb = resultWithoutOwnerMap->whiteNoResultProb;
    buf.result->whiteScoreMean = resultWithoutOwnerMap->whiteScoreMean;
    buf.result->whiteScoreMeanSq = resultWithoutOwnerMap->whiteScoreMeanSq;
    buf.result->whiteLead = resultWithoutOwnerMap->whiteLead;
    buf.result->varTimeLeft = resultWithoutOwnerMap->varTimeLeft;
    buf.result->shorttermWinlossError = resultWithoutOwnerMap->shorttermWinlossError;
    buf.result->shorttermScoreError = resultWithoutOwnerMap->shorttermScoreError;
    std::copy(resultWithoutOwnerMap->policyProbs, resultWithoutOwnerMap->policyProbs + NNPos::MAX_NN_POLICY_SIZE, buf.result->policyProbs);
    buf.result->policyOptimismUsed = (float)resultWithoutOwnerMap->policyOptimismUsed;
    buf.result->nnXLen = resultWithoutOwnerMap->nnXLen;
    buf.result->nnYLen = resultWithoutOwnerMap->nnYLen;
    testAssert(buf.result->whiteOwnerMap != NULL);
  }
  else {
    float* policy = buf.result->policyProbs;

    float policyOutputScaling = postProcessParams.outputScaleMultiplier / nnInputParams.nnPolicyTemperature;

    int xSize = board.x_size;
    int ySize = board.y_size;

    float maxPolicy = -1e25f;
    bool isLegal[NNPos::MAX_NN_POLICY_SIZE];
    int legalCount = 0;
    testAssert(nextPlayer == history.presumedNextMovePla);
    for(int i = 0; i<policySize; i++) {
      Loc loc = NNPos::posToLoc(i,xSize,ySize,nnXLen,nnYLen);
      isLegal[i] = history.isLegal(board,loc,nextPlayer);
    }

    if(nnInputParams.avoidMYTDaggerHack && xSize >= 13 && ySize >= 13) {
      for(int symmetry = 0; symmetry < 8; symmetry++) {
        Loc banned = Board::NULL_LOC;
        if(daggerMatch(board, nextPlayer, banned, symmetry)) {
          if(banned != Board::NULL_LOC) {
            isLegal[NNPos::locToPos(banned,xSize,nnXLen,nnYLen)] = false;
          }
        }
      }
    }

    for(int i = 0; i<policySize; i++) {
      float policyValue;
      if(isLegal[i]) {
        legalCount += 1;
        policyValue = policy[i] * policyOutputScaling;
        // Checked per move because the passing hack below clamps the pass term, which would hide a
        // nonfinite pass logit from the policy sum check.
        if(!isfinite(policyValue)) {
          cerr << "Got nonfinite for policy" << endl;
          history.printDebugInfo(cerr,board);
          throw StringError("Got nonfinite for policy");
        }
      }
      else
        policyValue = -1e30f;

      policy[i] = policyValue;
      if(policyValue > maxPolicy)
        maxPolicy = policyValue;
    }

    testAssert(legalCount > 0);

    float policySum = 0.0f;

    if(nnInputParams.enablePassingHacks) {
      //Cap passing prior policy at 95% (19x other moves)
      float maxPassPolicySumFactor = 19.0f;

      for(int i = 0; i<policySize-1; i++) {
        policy[i] = exp(policy[i] - maxPolicy);
        policySum += policy[i];
      }
      int passPos = NNPos::locToPos(Board::PASS_LOC, xSize, nnXLen, nnYLen);
      testAssert(passPos == policySize-1);
      int i = passPos;
      policy[i] = std::max(1e-20f, std::min(exp(policy[i] - maxPolicy), policySum * maxPassPolicySumFactor));
      policySum += policy[i];
    }
    else {
      for(int i = 0; i<policySize; i++) {
        policy[i] = exp(policy[i] - maxPolicy);
        policySum += policy[i];
      }
    }

    if(!isfinite(policySum)) {
      cerr << "Got nonfinite for policy sum" << endl;
      history.printDebugInfo(cerr,board);
      throw StringError("Got nonfinite for policy sum");
    }

    // Somehow all legal moves rounded to 0 probability
    if(policySum <= 0.0) {
      if(!buf.errorLogLockout && logger != NULL) {
        buf.errorLogLockout = true;
        logger->write("Warning: all legal moves rounded to 0 probability for " + string(modelFileName));
      }
      float uniform = 1.0f / legalCount;
      for(int i = 0; i<policySize; i++) {
        policy[i] = isLegal[i] ? uniform : -1.0f;
      }
    }
    // Normal case
    else {
      for(int i = 0; i<policySize; i++)
        policy[i] = isLegal[i] ? (policy[i] / policySum) : -1.0f;
    }

    // Fill everything out-of-bounds too, for robustness.
    for(int i = policySize; i<NNPos::MAX_NN_POLICY_SIZE; i++)
      policy[i] = -1.0f;

    buf.result->policyOptimismUsed = (float)nnInputParams.policyOptimism;

    // Fix up the value as well. Note that the neural net gives us back the value from the perspective
    // of the player so we need to negate that to make it the white value.
    if(modelVersion == 3) {
      const double twoOverPi = 0.63661977236758134308;

      double winProb;
      double lossProb;
      double noResultProb;
      // Version 3 neural nets just pack the pre-arctanned scoreValue into the whiteScoreMean field
      double scoreValue = atan(buf.result->whiteScoreMean * postProcessParams.outputScaleMultiplier) * twoOverPi;
      {
        double winLogits = buf.result->whiteWinProb * postProcessParams.outputScaleMultiplier;
        double lossLogits = buf.result->whiteLossProb * postProcessParams.outputScaleMultiplier;
        double noResultLogits = buf.result->whiteNoResultProb * postProcessParams.outputScaleMultiplier;

        // Softmax
        double maxLogits = std::max(std::max(winLogits,lossLogits),noResultLogits);
        winProb = exp(winLogits - maxLogits);
        lossProb = exp(lossLogits - maxLogits);
        noResultProb = exp(noResultLogits - maxLogits);

        double probSum = winProb + lossProb + noResultProb;
        winProb /= probSum;
        lossProb /= probSum;
        noResultProb /= probSum;

        if(!isfinite(probSum) || !isfinite(scoreValue)) {
          cerr << "Got nonfinite for nneval value" << endl;
          cerr << winLogits << " " << lossLogits << " " << noResultLogits << " " << scoreValue << endl;
          throw StringError("Got nonfinite for nneval value");
        }
      }

      if(nextPlayer == P_WHITE) {
        buf.result->whiteWinProb = (float)winProb;
        buf.result->whiteLossProb = (float)lossProb;
        buf.result->whiteNoResultProb = (float)noResultProb;
        buf.result->whiteScoreMean = (float)ScoreValue::approxWhiteScoreOfScoreValueSmooth(scoreValue,0.0,2.0,board.sqrtBoardArea());
        buf.result->whiteScoreMeanSq = buf.result->whiteScoreMean * buf.result->whiteScoreMean;
        buf.result->whiteLead = buf.result->whiteScoreMean;
        buf.result->varTimeLeft = -1;
        buf.result->shorttermWinlossError = -1;
        buf.result->shorttermScoreError = -1;
      }
      else {
        buf.result->whiteWinProb = (float)lossProb;
        buf.result->whiteLossProb = (float)winProb;
        buf.result->whiteNoResultProb = (float)noResultProb;
        buf.result->whiteScoreMean = -(float)ScoreValue::approxWhiteScoreOfScoreValueSmooth(scoreValue,0.0,2.0,board.sqrtBoardArea());
        buf.result->whiteScoreMeanSq = buf.result->whiteScoreMean * buf.result->whiteScoreMean;
        buf.result->whiteLead = buf.result->whiteScoreMean;
        buf.result->varTimeLeft = -1;
        buf.result->shorttermWinlossError = -1;
        buf.result->shorttermScoreError = -1;
      }

    }
    else if(modelVersion >= 4) {
      double winProb;
      double lossProb;
      double noResultProb;
      double scoreMean;
      double scoreMeanSq;
      double lead;
      double varTimeLeft;
      double shorttermWinlossError;
      double shorttermScoreError;
      {
        double winLogits = buf.result->whiteWinProb * postProcessParams.outputScaleMultiplier;
        double lossLogits = buf.result->whiteLossProb * postProcessParams.outputScaleMultiplier;
        double noResultLogits = buf.result->whiteNoResultProb * postProcessParams.outputScaleMultiplier;
        double scoreMeanPreScaled = buf.result->whiteScoreMean * postProcessParams.outputScaleMultiplier;
        double scoreStdevPreSoftplus = buf.result->whiteScoreMeanSq * postProcessParams.outputScaleMultiplier;
        double leadPreScaled = buf.result->whiteLead * postProcessParams.outputScaleMultiplier;
        double varTimeLeftPreSoftplus = buf.result->varTimeLeft * postProcessParams.outputScaleMultiplier;
        double shorttermWinlossErrorPreSoftplus = buf.result->shorttermWinlossError * postProcessParams.outputScaleMultiplier;
        double shorttermScoreErrorPreSoftplus = buf.result->shorttermScoreError * postProcessParams.outputScaleMultiplier;

        if(history.rules.koRule != Rules::KO_SIMPLE && history.rules.scoringRule != Rules::SCORING_TERRITORY)
          noResultLogits -= 100000.0;

        // Softmax
        double maxLogits = std::max(std::max(winLogits,lossLogits),noResultLogits);
        winProb = exp(winLogits - maxLogits);
        lossProb = exp(lossLogits - maxLogits);
        noResultProb = exp(noResultLogits - maxLogits);

        if(history.rules.koRule != Rules::KO_SIMPLE && history.rules.scoringRule != Rules::SCORING_TERRITORY)
          noResultProb = 0.0;

        double probSum = winProb + lossProb + noResultProb;
        winProb /= probSum;
        lossProb /= probSum;
        noResultProb /= probSum;

        scoreMean = scoreMeanPreScaled * postProcessParams.scoreMeanMultiplier;
        double scoreStdev = softPlus(scoreStdevPreSoftplus) * postProcessParams.scoreStdevMultiplier;
        scoreMeanSq = scoreMean * scoreMean + scoreStdev * scoreStdev;
        lead = leadPreScaled * postProcessParams.leadMultiplier;
        varTimeLeft = softPlus(varTimeLeftPreSoftplus) * postProcessParams.varianceTimeMultiplier;

        // scoreMean and scoreMeanSq are still conditional on having a result, we need to make them unconditional now
        // noResult counts as 0 score for scorevalue purposes.
        scoreMean = scoreMean * (1.0-noResultProb);
        scoreMeanSq = scoreMeanSq * (1.0-noResultProb);
        lead = lead * (1.0-noResultProb);

        if(modelVersion >= 14) {
          {
            double s = softPlus(shorttermWinlossErrorPreSoftplus * 0.5);
            shorttermWinlossError = sqrt(s * s * postProcessParams.shorttermValueErrorMultiplier);
          }
          {
            double s = softPlus(shorttermScoreErrorPreSoftplus * 0.5);
            shorttermScoreError = sqrt(s * s * postProcessParams.shorttermScoreErrorMultiplier);
          }
        }
        else if(modelVersion >= 10) {
          shorttermWinlossError = sqrt(softPlus(shorttermWinlossErrorPreSoftplus) * postProcessParams.shorttermValueErrorMultiplier);
          shorttermScoreError = sqrt(softPlus(shorttermScoreErrorPreSoftplus) * postProcessParams.shorttermScoreErrorMultiplier);
        }
        else {
          shorttermWinlossError = softPlus(shorttermWinlossErrorPreSoftplus);
          shorttermScoreError = softPlus(shorttermScoreErrorPreSoftplus) * 10.0;
        }

        if(
          !isfinite(probSum) ||
          !isfinite(scoreMean) ||
          !isfinite(scoreMeanSq) ||
          !isfinite(lead) ||
          !isfinite(varTimeLeft) ||
          !isfinite(shorttermWinlossError) ||
          !isfinite(shorttermScoreError)
        ) {
          cerr << "Got nonfinite for nneval value" << endl;
          cerr << winLogits << " " << lossLogits << " " << noResultLogits
               << " " << scoreMean << " " << scoreMeanSq
               << " " << lead << " " << varTimeLeft
               << " " << shorttermWinlossError << " " << shorttermScoreError
               << endl;
          throw StringError("Got nonfinite for nneval value");
        }
      }

      if(nextPlayer == P_WHITE) {
        buf.result->whiteWinProb = (float)winProb;
        buf.result->whiteLossProb = (float)lossProb;
        buf.result->whiteNoResultProb = (float)noResultProb;
        buf.result->whiteScoreMean = (float)scoreMean;
        buf.result->whiteScoreMeanSq = (float)scoreMeanSq;
        buf.result->whiteLead = (float)lead;
      }
      else {
        buf.result->whiteWinProb = (float)lossProb;
        buf.result->whiteLossProb = (float)winProb;
        buf.result->whiteNoResultProb = (float)noResultProb;
        buf.result->whiteScoreMean = -(float)scoreMean;
        buf.result->whiteScoreMeanSq = (float)scoreMeanSq;
        buf.result->whiteLead = -(float)lead;
      }

      if(modelVersion >= 9) {
        buf.result->varTimeLeft = (float)varTimeLeft;
        buf.result->shorttermWinlossError = (float)shorttermWinlossError;
        buf.result->shorttermScoreError = (float)shorttermScoreError;
      }
      else {
        buf.result->varTimeLeft = -1;
        buf.result->shorttermWinlossError = -1;
        buf.result->shorttermScoreError = -1;
      }
    }
    else {
      throw StringError("NNEval value postprocessing not implemented for model version");
    }
  }

  // Postprocess ownermap
  if(buf.result->whiteOwnerMap != NULL) {
    if(modelVersion >= 3) {
      for(int pos = 0; pos<nnXLen*nnYLen; pos++) {
        int y = pos / nnXLen;
        int x = pos % nnXLen;
        if(y >= board.y_size || x >= board.x_size)
          buf.result->whiteOwnerMap[pos] = 0.0f;
        else {
          if(!isfinite(buf.result->whiteOwnerMap[pos])) {
            cerr << "Got nonfinite for ownership" << endl;
            history.printDebugInfo(cerr,board);
            throw StringError("Got nonfinite for ownership");
          }
          // Similarly as mentioned above, the result we get back from the net is actually not from white's perspective,
          // but from the player to move, so we need to flip it to make it white at the same time as we tanh it.
          if(nextPlayer == P_WHITE)
            buf.result->whiteOwnerMap[pos] = tanh(buf.result->whiteOwnerMap[pos] * postProcessParams.outputScaleMultiplier);
          else
            buf.result->whiteOwnerMap[pos] = -tanh(buf.result->whiteOwnerMap[pos] * postProcessParams.outputScaleMultiplier);
        }
      }
    }
    else {
      throw StringError("NNEval value postprocessing not implemented for model version");
    }
  }


  // And record the nnHash in the result and put it into the table
  buf.result->nnHash = nnHash;
  if(nnCacheTable != NULL)
    nnCacheTable->set(buf.result);

}

// Uncomment this to lower the effective hash size down to one where we get true collisions
// #define SIMULATE_TRUE_HASH_COLLISIONS

NNCacheTable::Bucket::Bucket()
  :clock(0)
{
  for(int i = 0; i<BUCKET_SIZE; i++) {
    tags[i] = 0;
    lastUsed[i] = 0;
  }
}
NNCacheTable::Bucket::~Bucket()
{}

static inline uint32_t nnCacheTag(Hash128 nnHash) {
#if defined(SIMULATE_TRUE_HASH_COLLISIONS)
  return (uint32_t)(nnHash.hash0 & 0xFFF);
#else
  return (uint32_t)nnHash.hash1;
#endif
}
static inline bool nnCacheSameKey(const NNOutput& output, Hash128 nnHash) {
#if defined(SIMULATE_TRUE_HASH_COLLISIONS)
  return ((output.nnHash.hash0 ^ nnHash.hash0) & 0xFFF) == 0;
#else
  return output.nnHash == nnHash;
#endif
}

NNCacheTable::NNCacheTable(int sizePowerOfTwo, int mutexPoolSizePowerOfTwo) {
  if(sizePowerOfTwo < 0 || sizePowerOfTwo > 63)
    throw StringError("NNCacheTable: Invalid sizePowerOfTwo: " + Global::intToString(sizePowerOfTwo));
  if(mutexPoolSizePowerOfTwo < 0 || mutexPoolSizePowerOfTwo > 31)
    throw StringError("NNCacheTable: Invalid mutexPoolSizePowerOfTwo: " + Global::intToString(mutexPoolSizePowerOfTwo));
#if defined(SIMULATE_TRUE_HASH_COLLISIONS)
  sizePowerOfTwo = sizePowerOfTwo > 12 ? 12 : sizePowerOfTwo;
#endif
  static_assert((BUCKET_SIZE & (BUCKET_SIZE-1)) == 0, "BUCKET_SIZE must be a power of two");
  int bucketSizePowerOfTwo = 0;
  while((1 << bucketSizePowerOfTwo) < BUCKET_SIZE)
    bucketSizePowerOfTwo++;
  int numBucketsPowerOfTwo = sizePowerOfTwo > bucketSizePowerOfTwo ? sizePowerOfTwo - bucketSizePowerOfTwo : 0;
  if(mutexPoolSizePowerOfTwo > numBucketsPowerOfTwo)
    mutexPoolSizePowerOfTwo = numBucketsPowerOfTwo;

  numBuckets = ((uint64_t)1) << numBucketsPowerOfTwo;
  bucketMask = numBuckets-1;
  buckets = new Bucket[numBuckets];
  uint32_t mutexPoolSize = ((uint32_t)1) << mutexPoolSizePowerOfTwo;
  mutexPoolMask = mutexPoolSize-1;
  mutexPool = new MutexPool(mutexPoolSize);
}
NNCacheTable::~NNCacheTable() {
  delete[] buckets;
  delete mutexPool;
}

bool NNCacheTable::get(Hash128 nnHash, shared_ptr<NNOutput>& ret) {
  // Free ret BEFORE locking, to avoid any expensive operations while locked.
  if(ret != nullptr)
    ret.reset();

  uint64_t bucketIdx = nnHash.hash0 & bucketMask;
  uint32_t mutexIdx = (uint32_t)bucketIdx & mutexPoolMask;
  Bucket& bucket = buckets[bucketIdx];
  const uint32_t tag = nnCacheTag(nnHash);
  std::mutex& mutex = mutexPool->getMutex(mutexIdx);

  std::lock_guard<std::mutex> lock(mutex);

  for(int i = 0; i<BUCKET_SIZE; i++) {
    if(bucket.tags[i] != tag || bucket.ptrs[i] == nullptr)
      continue;
    if(nnCacheSameKey(*bucket.ptrs[i], nnHash)) {
      ret = bucket.ptrs[i];
      bucket.lastUsed[i] = ++bucket.clock;
      return true;
    }
  }
  return false;
}

void NNCacheTable::set(const shared_ptr<NNOutput>& p) {
  // Immediately copy p right now, before locking, to avoid any expensive operations while locked.
  shared_ptr<NNOutput> buf(p);

  const Hash128 nnHash = p->nnHash;
  uint64_t bucketIdx = nnHash.hash0 & bucketMask;
  uint32_t mutexIdx = (uint32_t)bucketIdx & mutexPoolMask;
  Bucket& bucket = buckets[bucketIdx];
  const uint32_t tag = nnCacheTag(nnHash);
  std::mutex& mutex = mutexPool->getMutex(mutexIdx);

  {
    std::lock_guard<std::mutex> lock(mutex);
    // Reuse the slot already holding this position if there is one, else the first empty slot, else the least
    // recently used slot.
    int target = -1;
    int empty = -1;
    int oldest = 0;
    uint32_t oldestAge = 0;
    for(int i = 0; i<BUCKET_SIZE; i++) {
      if(bucket.ptrs[i] == nullptr) {
        if(empty < 0)
          empty = i;
        continue;
      }
      if(bucket.tags[i] == tag && nnCacheSameKey(*bucket.ptrs[i], nnHash)) {
        target = i;
        break;
      }
      uint32_t age = bucket.clock - bucket.lastUsed[i];
      if(age >= oldestAge) {
        oldestAge = age;
        oldest = i;
      }
    }
    if(target < 0)
      target = empty >= 0 ? empty : oldest;

    // Perform a swap, to avoid any expensive free under the mutex.
    bucket.ptrs[target].swap(buf);
    bucket.tags[target] = tag;
    bucket.lastUsed[target] = ++bucket.clock;
  }

  // No longer locked, allow buf to fall out of scope now, will free whatever used to be present in the table.
}

void NNCacheTable::clear() {
  shared_ptr<NNOutput> bufs[BUCKET_SIZE];
  for(uint64_t bucketIdx = 0; bucketIdx<numBuckets; bucketIdx++) {
    Bucket& bucket = buckets[bucketIdx];
    uint32_t mutexIdx = (uint32_t)bucketIdx & mutexPoolMask;
    std::mutex& mutex = mutexPool->getMutex(mutexIdx);
    {
      std::lock_guard<std::mutex> lock(mutex);
      for(int i = 0; i<BUCKET_SIZE; i++) {
        bucket.ptrs[i].swap(bufs[i]);
        bucket.tags[i] = 0;
        bucket.lastUsed[i] = 0;
      }
    }
    // Free the old entries outside the lock.
    for(int i = 0; i<BUCKET_SIZE; i++)
      bufs[i].reset();
  }
}
