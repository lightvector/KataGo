#include "../core/global.h"
#include "../core/os.h"
#include "../core/config_parser.h"
#include "../core/logger.h"
#include "../core/rand.h"
#include "../game/board.h"
#include "../neuralnet/nneval.h"
#include "../neuralnet/nnremote.h"
#include "../program/setup.h"
#include "../command/commandline.h"
#include "../main.h"

#include <csignal>

using namespace std;

namespace {
volatile std::sig_atomic_t g_nnserverStopSignal = 0;

void handleStopSignal(int) {
  g_nnserverStopSignal = 1;
}
}  // namespace

int MainCmds::nnserver(const vector<string>& args) {
  Board::initHash();
  ScoreValue::initTables();
  Rand seedRand;

  ConfigParser cfg;
  string modelFile;
  string listenAddr;
  int boardSize;
  int maxBatchSizeOverride;
  bool requireExactNNLen;
  double clientTimeoutSec;

  try {
    KataGoCommandLine cmd(
      "Runs a network neural-net inference server for distributed inference. "
      "Clients connect via -model remote://host:port[,host2:port] (remote-only) "
      "or remoteNNServers = host:port (hybrid local + remote)."
    );
    cmd.addConfigFileArg("", "gtp_example.cfg", false);
    cmd.addModelFileArg();
    TCLAP::ValueArg<string> listenArg(
      "", "listen",
      "Address to bind and listen on, e.g. 127.0.0.1:9001, 0.0.0.0:9001, or [::]:9001 (default 127.0.0.1:9001)",
      false, "127.0.0.1:9001", "HOST:PORT"
    );
    TCLAP::ValueArg<int> boardSizeArg(
      "", "boardsize",
      "Maximum board size to allocate NN buffers for (default 19, max " + Global::intToString(NNPos::MAX_BOARD_LEN) + ")",
      false, 19, "N"
    );
    TCLAP::ValueArg<int> maxBatchArg(
      "", "max-batch",
      "Maximum batch size per GPU server thread (default: nnMaxBatchSize from config, or 64)",
      false, -1, "N"
    );
    TCLAP::SwitchArg requireExactArg(
      "", "require-exact-nnlen",
      "Require exact board size match (allows skipping board masks for faster inference on some backends)"
    );
    TCLAP::ValueArg<double> timeoutArg(
      "", "client-timeout",
      "Per-connection idle/IO timeout in seconds (default 120)",
      false, 120.0, "SECONDS"
    );
    cmd.add(listenArg);
    cmd.add(boardSizeArg);
    cmd.add(maxBatchArg);
    cmd.add(requireExactArg);
    cmd.add(timeoutArg);
    cmd.setShortUsageArgLimit();
    cmd.addOverrideConfigArg();

    cmd.parseArgs(args);

    modelFile = cmd.getModelFile();
    listenAddr = listenArg.getValue();
    boardSize = boardSizeArg.getValue();
    maxBatchSizeOverride = maxBatchArg.getValue();
    requireExactNNLen = requireExactArg.getValue();
    clientTimeoutSec = timeoutArg.getValue();
    cmd.getConfigAllowEmpty(cfg);

    if(RemoteNN::isRemoteModelUrl(modelFile))
      throw StringError("nnserver requires a local model file, not a remote:// URL");
    if(cfg.contains("remoteNNServers") || cfg.containsAnyKeyContaining("remoteNNServers"))
      throw StringError("nnserver cannot chain remoteNNServers");
    if(boardSize < 2 || boardSize > NNPos::MAX_BOARD_LEN)
      throw StringError("boardsize must be between 2 and " + Global::intToString(NNPos::MAX_BOARD_LEN));
    if(maxBatchSizeOverride != -1 && (maxBatchSizeOverride < 1 || maxBatchSizeOverride > 65535))
      throw StringError("max-batch must be between 1 and 65535");
    if(clientTimeoutSec <= 0.0 || clientTimeoutSec > 86400.0)
      throw StringError("client-timeout must be between 0 and 86400");
  }
  catch(TCLAP::ArgException& e) {
    cerr << "Error: " << e.error() << " for argument " << e.argId() << endl;
    return 1;
  }

  Logger logger(&cfg, true, false, false, false);
  logger.write("Version " + Version::getGitRevisionWithBackend());

  // Server evaluates raw batches directly (clients maintain their own NNCacheTable), so
  // always disable the server-side cache to avoid wasting RAM when reusing a GTP/analysis config.
  cfg.overrideKey("nnCacheSizePowerOfTwo", "-1");
  cfg.overrideKey("nnMutexPoolSizePowerOfTwo", "12");

  const int maxBatchSize =
    maxBatchSizeOverride > 0 ? maxBatchSizeOverride :
    cfg.contains("nnMaxBatchSize") ? cfg.getInt("nnMaxBatchSize", 1, 65535) :
    64;

  Setup::initializeSession(cfg);

  NNEvaluator* nnEval = NULL;
  try {
    nnEval = Setup::initializeNNEvaluator(
      modelFile,
      modelFile,
      string(),
      cfg,
      logger,
      seedRand,
      maxBatchSize,
      boardSize,
      boardSize,
      Setup::MaxBatchSizeRequest::explicitSize(maxBatchSize),
      requireExactNNLen,
      false,
      Setup::SETUP_FOR_OTHER
    );

    if(nnEval->isNeuralNetLess() || nnEval->getModelDesc() == NULL)
      throw StringError("nnserver requires a real neural net model (not /dev/null or debugSkipNeuralNet)");
    if(nnEval->hasRemoteServers())
      throw StringError("nnserver cannot chain remoteNNServers");

    RemoteNNServer server(nnEval, listenAddr, &logger, clientTimeoutSec);
    server.start();

    g_nnserverStopSignal = 0;
#ifdef OS_IS_UNIX_OR_APPLE
    std::signal(SIGPIPE, SIG_IGN);
#endif
    std::signal(SIGINT, handleStopSignal);
    std::signal(SIGTERM, handleStopSignal);

    const ModelDesc* desc = nnEval->getModelDesc();
    logger.write(
      "nnserver listening on " + listenAddr +
      " (port " + Global::intToString(server.getBoundPort()) + ")" +
      " model=" + nnEval->getInternalModelName() +
      " sha256=" + (desc != NULL ? desc->sha256 : string()) +
      " buffer=" + Global::intToString(nnEval->getNNXLen()) + "x" + Global::intToString(nnEval->getNNYLen()) +
      (nnEval->getRequireExactNNLen() ? " (exact)" : "") +
      " maxBatch=" + Global::intToString(nnEval->getMaxBatchSize()) +
      " gpus=" + Global::intToString(nnEval->getNumGpus()) +
      " threads=" + Global::intToString(nnEval->getNumServerThreads()) +
      " fp16=" + (nnEval->isAnyThreadUsingFP16() ? "true" : "false")
    );

    server.serve(&g_nnserverStopSignal);
    logger.write("nnserver shutting down cleanly");
  }
  catch(...) {
    delete nnEval;
    NeuralNet::globalCleanup();
    ScoreValue::freeTables();
    throw;
  }

  delete nnEval;
  NeuralNet::globalCleanup();
  ScoreValue::freeTables();
  return 0;
}
