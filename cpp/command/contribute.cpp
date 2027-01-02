#include "../core/global.h"
#include "../core/commandloop.h"
#include "../core/config_parser.h"
#include "../core/datetime.h"
#include "../core/fileutils.h"
#include "../core/timer.h"
#include "../core/makedir.h"
#include "../core/os.h"
#include "../core/prioritymutex.h"
#include "../dataio/loadmodel.h"
#include "../dataio/homedata.h"
#include "../external/nlohmann_json/json.hpp"
#include "../neuralnet/modelversion.h"
#include "../neuralnet/nninterface.h"
#include "../search/asyncbot.h"
#include "../program/play.h"
#include "../program/setup.h"
#include "../program/selfplaymanager.h"
#include "../tests/tinymodel.h"
#include "../tests/tests.h"
#include "../core/test.h"
#include "../command/commandline.h"
#include "../main.h"

#ifndef BUILD_DISTRIBUTED

int MainCmds::contribute(const std::vector<std::string>& args) {
  (void)args;
  std::cout << "This version of KataGo was NOT compiled with support for distributed training." << std::endl;
  std::cout << "Compile with -DBUILD_DISTRIBUTED=1 in CMake, and/or see notes at https://github.com/lightvector/KataGo#compiling-katago" << std::endl;
  return 0;
}

#else
#if defined(CACHE_TENSORRT_PLAN) && defined(USE_TENSORRT_BACKEND)

int MainCmds::contribute(const std::vector<std::string>& args) {
  (void)args;
  std::cout << "This version of KataGo was compiled with CACHE_TENSORRT_PLAN enabled, which does not support contribute due to excessive disk space usage and possible performance issues." << std::endl;
  std::cout << "Compile with CACHE_TENSORRT_PLAN=0 (-DUSE_CACHE_TENSORRT_PLAN=0 in CMake) instead." << std::endl;
  return 0;
}

#else

#include "../distributed/client.h"

#ifdef OS_IS_WINDOWS
#include <stdio.h>
#include <fileapi.h>
#endif

#include <sstream>
#include <chrono>
#include <csignal>

#ifdef USE_OPENCL_BACKEND
#include "../neuralnet/opencltuner.h"
#endif

using json = nlohmann::json;
using namespace std;

static std::atomic<bool> sigReceived(false);
static std::atomic<bool> shouldStopGracefully(false);
static std::atomic<bool> shouldStop(false);
static void signalHandler(int signal)
{
  if(signal == SIGINT || signal == SIGTERM) {
    sigReceived.store(true);
    //First signal, stop gracefully
    if(!shouldStopGracefully.load())
      shouldStopGracefully.store(true);
    //Second signal, stop more quickly
    else
      shouldStop.store(true);
  }
}
static std::atomic<bool> shouldStopGracefullyPrinted(false);
static std::atomic<bool> shouldStopPrinted(false);

static std::mutex controlMutex;


// Some OSes, like windows, don't have SIGPIPE
#ifdef SIGPIPE
static std::atomic<int> sigPipeReceivedCount(0);
static void sigPipeHandler(int signal)
{
  if(signal == SIGPIPE) {
    sigPipeReceivedCount.fetch_add(1);
  }
}

static void sigPipeHandlerDoNothing(int signal)
{
  (void)signal;
}
#endif

//-----------------------------------------------------------------------------------------

static const string defaultBaseDir = "katago_contribute";
static const double defaultDeleteUnusedModelsAfterDays = 30;

namespace {
  struct GameTask {
    Client::Task task;
    int repIdx; //0 to taskRepFactor-1
    SelfplayManager* blackManager;
    SelfplayManager* whiteManager;
    NNEvaluator* nnEvalBlack;
    NNEvaluator* nnEvalWhite;
  };
}

static void runAndUploadSingleGame(
  Client::Connection* connection, GameTask gameTask, int64_t gameIdx,
  Logger& logger, const string& seed, ForkData* forkData, string sgfsDir, Rand& rand,
  std::atomic<int64_t>& numMovesPlayed,
  std::unique_ptr<ostream>& outputEachMove, std::function<void()> flushOutputEachMove,
  const std::function<bool()>& shouldStopFunc,
  const WaitableFlag* shouldPause,
  bool logGamesAsJson,
  bool alwaysIncludeOwnership,
  bool warnTaskUnusedKeys
) {
  if(gameTask.task.isRatingGame) {
    logger.write(
      "Starting game " + Global::int64ToString(gameIdx) + " (rating) (" + (
        (gameTask.nnEvalBlack->getModelName() + " vs " + gameTask.nnEvalWhite->getModelName())
      ) + ")"
    );
  }
  else {
    logger.write(
      "Starting game " + Global::int64ToString(gameIdx) + " (training) (" + (
        gameTask.nnEvalBlack == gameTask.nnEvalWhite ?
        gameTask.nnEvalBlack->getModelName() :
        (gameTask.nnEvalBlack->getModelName() + " vs " + gameTask.nnEvalWhite->getModelName())
      ) + ")"
    );
  }

  //Make sure not to fork games in the middle for rating games!
  if(gameTask.task.isRatingGame)
    forkData = NULL;

  istringstream taskCfgIn(gameTask.task.config);
  const bool allowIncludes = false; //Task configs come from the server
  ConfigParser taskCfg(taskCfgIn, false, true, allowIncludes);
  //Consumed at model load time by the backend reference output check rather than here, so just
  //suppress the unused key warning.
  taskCfg.markKeyUsed("backendRefTestLenienceFactor");
  const bool isDistributed = true;

  //Choose the fork to play, if any, here rather than in runGame, using only the task-level config.
  //A locally queued fork takes priority over the server's start position for this game, and forks
  //are always played with the task-level config, without this game's per-rep overrides.
  const InitialPosition* chosenFork = NULL;
  if(forkData != NULL) {
    const PlaySettings taskPlaySettings = PlaySettings::loadForSelfplay(taskCfg, isDistributed);
    chosenFork = forkData->get(rand);
    if(chosenFork == NULL && taskPlaySettings.sekiForkHackProb > 0 && rand.nextBool(taskPlaySettings.sekiForkHackProb))
      chosenFork = forkData->getSeki(rand);
  }

  const std::string overrides =
    chosenFork != NULL ? std::string() :
    gameTask.repIdx < gameTask.task.overrides.size() ? gameTask.task.overrides[gameTask.repIdx] :
    std::string();
  try {
    if(overrides.size() > 0) {
      map<string,string> newkvs = ConfigParser::parseCommaSeparated(overrides);
      taskCfg.overrideKeys(newkvs);
    }
  }
  catch(StringError& e) {
    cerr << "Error applying overrides " << overrides << endl;
    cerr << e.what() << endl;
    throw;
  }

  NNEvaluator* nnEvalBlack = gameTask.nnEvalBlack;
  NNEvaluator* nnEvalWhite = gameTask.nnEvalWhite;

  SearchParams baseParams;
  PlaySettings playSettings;
  try {
    baseParams = Setup::loadSingleParams(taskCfg,Setup::SETUP_FOR_DISTRIBUTED);
    if(gameTask.task.isRatingGame)
      playSettings = PlaySettings::loadForGatekeeper(taskCfg);
    else
      playSettings = PlaySettings::loadForSelfplay(taskCfg, isDistributed);
  }
  catch(StringError& e) {
    cerr << "Error parsing task config" << endl;
    cerr << e.what() << endl;
    throw;
  }

  ClockTimer timer;

  MatchPairer::BotSpec botSpecB;
  MatchPairer::BotSpec botSpecW;
  botSpecB.botIdx = 0;
  botSpecB.botName = nnEvalBlack->getModelName();
  botSpecB.nnEval = nnEvalBlack;
  botSpecB.baseParams = baseParams;
  if(nnEvalWhite == nnEvalBlack)
    botSpecW = botSpecB;
  else {
    botSpecW.botIdx = 1;
    botSpecW.botName = nnEvalWhite->getModelName();
    botSpecW.nnEval = nnEvalWhite;
    botSpecW.baseParams = baseParams;
  }

  GameRunner* gameRunner = new GameRunner(taskCfg, playSettings, logger);

  //Check for unused config keys
  if(warnTaskUnusedKeys)
    taskCfg.warnUnusedKeys(cerr,&logger);

  const string gameIdString = Global::uint64ToHexString(rand.nextUInt64());

  std::function<void(const Board&, const BoardHistory&, Player, Loc, const std::vector<double>&, const std::vector<double>&, const std::vector<double>&, const Search*)>
    onEachMove = [&numMovesPlayed, &outputEachMove, &flushOutputEachMove, &logGamesAsJson, &alwaysIncludeOwnership, &gameIdString, &botSpecB, &botSpecW](
      const Board& board, const BoardHistory& hist, Player pla, Loc moveLoc,
      const std::vector<double>& winLossHist, const std::vector<double>& leadHist, const std::vector<double>& scoreStdevHist, const Search* search) {
    numMovesPlayed.fetch_add(1,std::memory_order_relaxed);
    if(outputEachMove != nullptr) {
      ostringstream out;
      Board::printBoard(out, board, moveLoc, &(hist.moveHistory));
      if(botSpecB.botName == botSpecW.botName) {
        out << "Network: " << botSpecB.botName << "\n";
      }
      else {
        out << "Match: " << botSpecB.botName << " (black) vs " << botSpecW.botName << " (white)" << "\n";
      }
      out << "Rules: " << hist.rules.toJsonString() << "\n";
      out << "Player: " << PlayerIO::playerToString(pla) << "\n";
      out << "Move: " << Location::toString(moveLoc,board) << "\n";
      out << "Num Visits: " << search->getRootVisits() << "\n";
      if(winLossHist.size() > 0)
        out << "Black Winrate: " << 100.0*(0.5*(1.0 - winLossHist[winLossHist.size()-1])) << "%\n";
      if(leadHist.size() > 0)
        out << "Black Lead: " << -leadHist[leadHist.size()-1] << "\n";
      (void)scoreStdevHist;
      (void)search;
      out << "\n";
      (*outputEachMove) << out.str() << std::flush;
      if(flushOutputEachMove)
        flushOutputEachMove();
    }

    if(logGamesAsJson and hist.encorePhase == 0) { // If anyone wants to support encorePhase > 0 note passForKo is a thing
      int analysisPVLen = 15;
      const Player perspective = P_BLACK;
      bool preventEncore = true;

      // output format is a mix between an analysis query and response
      json ret;
      // unique to this output
      ret["gameId"] = gameIdString;
      ret["move"] = json::array({PlayerIO::playerToStringShort(pla), Location::toString(moveLoc, board)});
      ret["blackPlayer"] = botSpecB.botName;
      ret["whitePlayer"] = botSpecW.botName;

      // Usual query fields
      ret["rules"] = hist.rules.toJson();
      ret["boardXSize"] = board.x_size;
      ret["boardYSize"] = board.y_size;

      json moves = json::array();
      for(auto move: hist.moveHistory) {
        moves.push_back(json::array({PlayerIO::playerToStringShort(move.pla), Location::toString(move.loc, board)}));
      }
      ret["moves"] = moves;

      json initialStones = json::array();
      const Board& initialBoard = hist.initialBoard;
      for(int y = 0; y < initialBoard.y_size; y++) {
        for(int x = 0; x < initialBoard.x_size; x++) {
          Loc loc = Location::getLoc(x, y, initialBoard.x_size);
          Player locOwner = initialBoard.colors[loc];
          if(locOwner != C_EMPTY)
            initialStones.push_back(json::array({PlayerIO::playerToStringShort(locOwner), Location::toString(loc, initialBoard)}));
        }
      }
      ret["initialStones"] = initialStones;
      ret["initialPlayer"] = PlayerIO::playerToStringShort(hist.initialPla);
      ret["initialTurnNumber"] = hist.initialTurnNumber;

      // Usual analysis response fields
      ret["turnNumber"] = hist.moveHistory.size();
      search->getAnalysisJson(perspective,analysisPVLen,preventEncore,true,alwaysIncludeOwnership,false,false,false,false,false,ret);
      std::cout << ret.dump() + "\n" << std::flush; // no endl due to race conditions
    }

  };

  const Sgf::PositionSample* posSample =
    chosenFork != NULL ? NULL :
    gameTask.repIdx < gameTask.task.startPoses.size() ? &(gameTask.task.startPoses[gameTask.repIdx]) :
    NULL;
  std::function<void(const MatchPairer::BotSpec&, Search*)> afterInitialization = [alwaysIncludeOwnership](const MatchPairer::BotSpec& spec, Search* search) {
    (void)spec;
    if(alwaysIncludeOwnership)
      search->setAlwaysIncludeOwnerMap(true);
  };
  FinishedGameData* gameData = gameRunner->runGame(
    seed, botSpecB, botSpecW, forkData, posSample,
    logger, shouldStopFunc, shouldPause, nullptr, afterInitialization, onEachMove,
    true, chosenFork
  );

  if(gameData != NULL && !shouldStopFunc()) {
    string sgfOutputDir;
    if(gameTask.task.isRatingGame)
      sgfOutputDir = sgfsDir + "/" + gameTask.task.taskGroup;
    else
      sgfOutputDir = sgfsDir + "/" + nnEvalBlack->getModelName();
    string sgfFile = sgfOutputDir + "/" + gameIdString + ".sgf";

    ofstream out;
    try {
      FileUtils::open(out,sgfFile);
    }
    catch(const StringError& e) {
      logger.write("WARNING: Terminating game " + Global::int64ToString(gameIdx) + ", error writing SGF file, skipping and not uploading this game, " + e.what());
      out.close();
      delete gameData;
      delete gameRunner;
      return;
    }

    WriteSgf::writeSgf(out,gameData->bName,gameData->wName,gameData->endHist,gameData,false,true);
    out.close();
    if(outputEachMove != nullptr) {
      (*outputEachMove) << "Game finished, sgf is " << sgfFile << endl;
      if(flushOutputEachMove)
        flushOutputEachMove();
    }

    //If game is somehow extremely old due to a long pause, discard it
    double gameTimeTaken = timer.getSeconds();
    if(gameTimeTaken > 86400 * 4) {
      logger.write("Skipping uploading stale game");
    }
    else {
      static constexpr bool retryOnFailure = true;
      if(gameTask.task.doWriteTrainingData) {
        //Pre-upload, verify that the GPU is okay.
        Tests::runCanaryTests(nnEvalBlack, NNInputs::SYMMETRY_NOTSPECIFIED, false);

        string resultingFilename;
        int64_t numDataRows = 0;
        bool producedFile = false;
        gameTask.blackManager->withDataWriters(
          nnEvalBlack,
          [gameData,&resultingFilename,&numDataRows,&producedFile](
            TrainingDataWriter* tdataWriter, std::ofstream* sgfOut
          ) {
            (void)sgfOut;
            testAssert(tdataWriter->isEmpty());
            tdataWriter->writeGame(*gameData);
            numDataRows = tdataWriter->numRowsInBuffer();
            producedFile = tdataWriter->flushIfNonempty(resultingFilename);
          }
        );

        //It's possible we'll have zero data if the game started in a nearly finished position and cheap search never
        //gave us a real turn of search, in which case just ignore that game.
        if(producedFile) {
          bool suc = false;
          try {
            suc = connection->uploadTrainingGameAndData(gameTask.task,gameData,posSample,sgfFile,resultingFilename,numDataRows,retryOnFailure,shouldStopFunc);
          }
          catch(StringError& e) {
            logger.write(string("Giving up uploading training game and data due to error:\n") + e.what());
            suc = false;
          }
          if(suc)
            logger.write(
              "Finished game " + Global::int64ToString(gameIdx)  + " (training), uploaded sgf " + sgfFile + " and training data " + resultingFilename
              + " (" + Global::int64ToString(numDataRows) + " rows)"
            );
        }
        else {
          logger.write("Finished game " + Global::int64ToString(gameIdx) + " (training), skipping uploading sgf " + sgfFile + " since it's an empty game");
        }
      }
      else {
        bool suc = false;
        try {
          suc = connection->uploadRatingGame(gameTask.task,gameData,sgfFile,retryOnFailure,shouldStopFunc);
        }
        catch(StringError& e) {
          logger.write(string("Giving up uploading rating game due to error:\n") + e.what());
          suc = false;
        }
        if(suc)
          logger.write("Finished game " + Global::int64ToString(gameIdx) + " (rating), uploaded sgf " + sgfFile);
      }
    }
  }
  else {
    logger.write("Terminating game " + Global::int64ToString(gameIdx));
  }

  delete gameData;
  delete gameRunner;
}


static string getOutputErrorKind(const NNEvaluator::OutputError& error) {
  if(error.kind == NNEvaluator::OutputError::Kind::Inconsistent)
    return "inconsistent_outputs";
  if(error.kind == NNEvaluator::OutputError::Kind::Nonfinite)
    return "nonfinite_outputs";
  return "out_of_range_outputs";
}

static string getOutputErrorMessage(const NNEvaluator::OutputError& error, const string& modelName) {
  string message;
  if(error.kind == NNEvaluator::OutputError::Kind::Inconsistent)
    message = "Error: the GPU gave different results for the same positions.";
  else if(error.kind == NNEvaluator::OutputError::Kind::Nonfinite)
    message = "Error: the GPU gave results that are NaN or infinite.";
  else
    message = "Error: the GPU gave results that are far outside of the normal range.";
  if(error.kind != NNEvaluator::OutputError::Kind::Inconsistent && error.isRepeatable.has_value()) {
    message += error.isRepeatable.value() ?
      " Evaluating the same positions again gave the same results." :
      " Evaluating the same positions again gave different results.";
  }
  message += " Is the GPU overclocked, overheated, or unstable, or is there a bug in a GPU driver or the KataGo code?";
  message += " Stopping. The neural net was " + modelName + ".";
  return message;
}

int MainCmds::contribute(const vector<string>& args) {
  Board::initHash();
  ScoreValue::initTables();
  Rand seedRand;

  string baseDir;
  double deleteUnusedModelsAfterDays;
  string userConfigFile;
  string overrideUserConfig;
  string caCertsFile;
  try {
    KataGoCommandLine cmd("Run KataGo to generate training data for distributed training");
    TCLAP::ValueArg<string> baseDirArg(
      "","base-dir","Directory to download models, write game results, etc. (default ./katago_contribute)",
      false,defaultBaseDir,"DIR"
    );
    TCLAP::ValueArg<double> deleteUnusedModelsAfterDaysArg(
      "","delete-unused-models-after","After a model is unused for this many days, delete it from disk (default "+ Global::doubleToString(defaultDeleteUnusedModelsAfterDays)+")",
      false,defaultDeleteUnusedModelsAfterDays,"DAYS"
    );
    TCLAP::ValueArg<string> userConfigFileArg("","config","Config file to use for server connection and/or GPU settings",false,string(),"FILE");
    TCLAP::ValueArg<string> overrideUserConfigArg("","override-config","Override config parameters. Format: \"key=value, key=value,...\"",false,string(),"KEYVALUEPAIRS");
    TCLAP::ValueArg<string> caCertsFileArg("","cacerts","CA certificates file for SSL (cacerts.pem, ca-bundle.crt)",false,string(),"FILE");
    cmd.add(baseDirArg);
    cmd.add(deleteUnusedModelsAfterDaysArg);
    cmd.add(userConfigFileArg);
    cmd.add(overrideUserConfigArg);
    cmd.add(caCertsFileArg);
    cmd.parseArgs(args);
    baseDir = baseDirArg.getValue();
    deleteUnusedModelsAfterDays = deleteUnusedModelsAfterDaysArg.getValue();
    userConfigFile = userConfigFileArg.getValue();
    overrideUserConfig = overrideUserConfigArg.getValue();
    caCertsFile = caCertsFileArg.getValue();

    if(!std::isfinite(deleteUnusedModelsAfterDays) || deleteUnusedModelsAfterDays < 0 || deleteUnusedModelsAfterDays > 20000)
      throw StringError("-delete-unused-models-after: invalid value");
  }
  catch (TCLAP::ArgException &e) {
    cerr << "Error: " << e.error() << " for argument " << e.argId() << endl;
    return 1;
  }

  ConfigParser* userCfg;
  if(userConfigFile == "") {
    istringstream userCfgIn("");
    userCfg = new ConfigParser(userCfgIn);
  }
  else {
    userCfg = new ConfigParser(userConfigFile);
  }
  if(overrideUserConfig != "") {
    map<string,string> newkvs = ConfigParser::parseCommaSeparated(overrideUserConfig);
    //HACK to avoid a common possible conflict - if we specify some of the rules options on one side, the other side should be erased.
    vector<pair<set<string>,set<string>>> mutexKeySets = Setup::getMutexKeySets();
    userCfg->overrideKeys(newkvs,mutexKeySets);
  }
  // CUDA and ROCm graphs are always off for contribute, whatever the user config says. On CUDA,
  // graph replays can crash the process on compute capability 8.6 GPUs when the GPU is shared
  // (see cudaGraphsOnByDefault in the CUDA backend). ROCm has not been tested for similar bugs
  // or instability. Marked as used so backends that never read these keys don't warn about them.
  userCfg->overrideKey("cudaUseCudaGraphs","false");
  userCfg->overrideKey("rocmUseGraphs","false");
  userCfg->markAllKeysUsedWithPrefix("cudaUseCudaGraphs");
  userCfg->markAllKeysUsedWithPrefix("rocmUseGraphs");
  // If the user config enables INT8, always use its more accurate options, to keep the errors in the training data small.
  userCfg->overrideKey("cudaInt8Calibration","true");
  userCfg->overrideKey("cudaInt8FirstPairFP16","true");
  userCfg->markAllKeysUsedWithPrefix("cudaInt8Calibration");
  userCfg->markAllKeysUsedWithPrefix("cudaInt8FirstPairFP16");

  if(caCertsFile == "") {
    vector<string> defaultFilesDirs = HomeData::getDefaultFilesDirs();
    vector<string> cacertSearchDirs = defaultFilesDirs;

    //Also look for some system locations
#ifdef OS_IS_UNIX_OR_APPLE
    cacertSearchDirs.push_back("/etc/ssl");
    cacertSearchDirs.push_back("/etc/ssl/certs");
    cacertSearchDirs.push_back("/etc/pki/ca-trust/extracted/pem");
    cacertSearchDirs.push_back("/etc/pki/tls");
    cacertSearchDirs.push_back("/etc/pki/tls/certs");
    cacertSearchDirs.push_back("/etc/certs");
#endif

    vector<string> possiblePaths;
    for(const string& dir: cacertSearchDirs) {
      possiblePaths.push_back(dir + "/cacert.pem");
      possiblePaths.push_back(dir + "/cacert.crt");
      possiblePaths.push_back(dir + "/ca-bundle.pem");
      possiblePaths.push_back(dir + "/ca-bundle.crt");
      possiblePaths.push_back(dir + "/ca-certificates.crt");
      possiblePaths.push_back(dir + "/cert.pem");
      possiblePaths.push_back(dir + "/tls-ca-bundle.pem");
    }
    //In case someone's trying to run katago right out of the compiled github repo
    for(const string& dir: defaultFilesDirs) {
      possiblePaths.push_back(dir + "/external/mozilla-cacerts/cacert.pem");
    }

    bool foundCaCerts = false;
    for(const string& path: possiblePaths) {
      std::ifstream infile;
      bool couldOpen = FileUtils::tryOpen(infile,path);
      if(couldOpen) {
        foundCaCerts = true;
        caCertsFile = path;
        break;
      }
    }
    if(!foundCaCerts) {
      throw StringError(
        "Could not find CA certs (cacert.pem or ca-bundle.crt) at default location " +
        HomeData::getDefaultFilesDirForHelpMessage() +
        " or other default locations, please specify where this file is via '-cacerts' command " +
        " line argument and/or download them from https://curl.haxx.se/docs/caextract.html"
      );
    }
  }
  else {
    if(caCertsFile != "/dev/null") {
      std::ifstream infile;
      bool couldOpen = FileUtils::tryOpen(infile,caCertsFile);
      if(!couldOpen) {
        throw StringError("cacerts file was not found or could not be opened: " + caCertsFile);
      }
    }
  }

  const bool logToStdoutDefault = true;
  const bool logToStderrDefault = false;
  const bool logTime = true;
  // Explicitly avoid logging config contents, this contains the user's password.
  const bool logConfigContents = false;
  Logger logger(userCfg, logToStdoutDefault, logToStderrDefault, logTime, logConfigContents);

  logger.write("Distributed Self Play Engine starting...");

  string serverUrl = userCfg->getString("serverUrl");
  string username = userCfg->getString("username");
  string password = userCfg->getString("password");
  Url proxyUrl;
  if(userCfg->contains("proxyHost")) {
    proxyUrl.host = userCfg->getString("proxyHost");
    proxyUrl.port = userCfg->getInt("proxyPort",0,1000000);
    if(userCfg->contains("proxyBasicAuthUsername")) {
      proxyUrl.username = userCfg->getString("proxyBasicAuthUsername");
      if(userCfg->contains("proxyBasicAuthPassword"))
        proxyUrl.password = userCfg->getString("proxyBasicAuthPassword");
    }
  }
  else {
    //The proxy value can contain a password, so neither log it nor include it in errors. The connection setup logs
    //the parsed proxy host, port, and username.
    const char* proxy = NULL;
    string proxyEnvVar;
    for(const char* envVar: {"https_proxy", "http_proxy"}) {
      proxy = std::getenv(envVar);
      if(proxy != NULL) {
        proxyEnvVar = envVar;
        break;
      }
    }
    if(proxy != NULL) {
      logger.write("Using proxy from environment variable " + proxyEnvVar);
      try {
        proxyUrl = Url::parse(proxy,true);
      }
      catch(const StringError&) {
        throw StringError(
          "Could not parse the proxy in environment variable " + proxyEnvVar +
          ", expected the form http://host:port or http://username:password@host:port"
        );
      }
    }
  }

  int maxSimultaneousGames;
  if(!userCfg->contains("maxSimultaneousGames")) {
    logger.write("maxSimultaneousGames was NOT specified in config, defaulting to 16");
    maxSimultaneousGames = 16;
  }
  else {
    maxSimultaneousGames = userCfg->getInt("maxSimultaneousGames", 1, 16000);
  }
  bool onlyPlayRatingMatches = false;
  if(userCfg->contains("onlyPlayRatingMatches")) {
    onlyPlayRatingMatches = userCfg->getBool("onlyPlayRatingMatches");
    logger.write("Setting onlyPlayRatingMatches to " + Global::boolToString(onlyPlayRatingMatches));
  }

  int maxRatingMatches;
  if(onlyPlayRatingMatches) {
    maxRatingMatches = 100000000;
  }
  else if(!userCfg->contains("maxRatingMatches")) {
    maxRatingMatches = 1;
  }
  else {
    maxRatingMatches = userCfg->getInt("maxRatingMatches", 0, 100000);
    logger.write("Setting maxRatingMatches to " + Global::intToString(maxRatingMatches));
  }
  bool disablePredownloadLoop = false;
  if(userCfg->contains("disablePredownloadLoop")) {
    disablePredownloadLoop = userCfg->getBool("disablePredownloadLoop");
    logger.write("Setting disablePredownloadLoop to " + Global::boolToString(disablePredownloadLoop));
  }
  string modelDownloadMirrorBaseUrl;
  bool mirrorUseProxy = true;
  if(userCfg->contains("modelDownloadMirrorBaseUrl")) {
    modelDownloadMirrorBaseUrl = userCfg->getString("modelDownloadMirrorBaseUrl");
    logger.write("Setting modelDownloadMirrorBaseUrl to " + modelDownloadMirrorBaseUrl);
    if(userCfg->contains("mirrorUseProxy")) {
      mirrorUseProxy = userCfg->getBool("mirrorUseProxy");
      logger.write("Setting mirrorUseProxy to " + Global::boolToString(mirrorUseProxy));
    }
  }

  //Play selfplay games and rating games in chunks of this many at a time. Each server query
  //gets fanned out into this many games. Having this value be larger helps ensure batching for
  //rating games (since we will have multiple games sharing the same network) while also reducing
  //query load on the server. It shouldn't be too large though, so as to remain responsive to the
  //changes in the next best network to selfplay or rate from the server.
  int taskRepFactor;
  if(!userCfg->contains("taskRepFactor")) {
    taskRepFactor = 4;
  }
  else {
    taskRepFactor = userCfg->getInt("taskRepFactor", 2, 16);
  }

  const double reportPerformanceEvery = userCfg->contains("reportPerformanceEvery") ? userCfg->getDouble("reportPerformanceEvery", 1, 21600) : 120;
  const bool watchOngoingGameInFile = userCfg->contains("watchOngoingGameInFile") ? userCfg->getBool("watchOngoingGameInFile") : false;
  string watchOngoingGameInFileName = userCfg->contains("watchOngoingGameInFileName") ? userCfg->getString("watchOngoingGameInFileName") : "";
  const bool logGamesAsJson = userCfg->contains("logGamesAsJson") ? userCfg->getBool("logGamesAsJson") : false;
  const bool alwaysIncludeOwnership = userCfg->contains("includeOwnership") ? userCfg->getBool("includeOwnership") : false;
  const bool warnTaskUnusedKeys = userCfg->contains("warnTaskUnusedKeys") ? userCfg->getBool("warnTaskUnusedKeys") : false;

  if(watchOngoingGameInFileName == "")
    watchOngoingGameInFileName = "watchgame.txt";

  //Connect to server and get global parameters for the run.
  //Report any runtime backend detail (e.g. which ONNX execution provider the config
  //selects) along with the compile-time backend, so the server can distinguish them.
  Client::Connection* connection = new Client::Connection(
    serverUrl,username,password,caCertsFile,
    proxyUrl,
    modelDownloadMirrorBaseUrl,
    mirrorUseProxy,
    NeuralNet::getRuntimeBackendDetail(*userCfg),
    &logger
  );
  connection->testConnection();
  logger.write("Connected to " + serverUrl);
  const Client::RunParameters runParams = connection->getRunParameters();
  logger.write("Found active training run: " + runParams.runName);

  MakeDir::make(baseDir);
  baseDir = baseDir + "/" + runParams.runName;
  MakeDir::make(baseDir);

  const string modelsDir = baseDir + "/models";
  const string sgfsDir = baseDir + "/sgfs";
  const string tdataDir = baseDir + "/tdata";
  const string logsDir = baseDir + "/logs";

  MakeDir::make(modelsDir);
  MakeDir::make(sgfsDir);
  MakeDir::make(tdataDir);
  MakeDir::make(logsDir);

  //Log to random file name to better support starting/stopping as well as multiple parallel runs
  logger.addFile(logsDir + "/log" + DateTime::getCompactDateTimeString() + "-" + Global::uint64ToHexString(seedRand.nextUInt64()) + ".log");

  //Write out versions now that the logger is all set up
  logger.write(Version::getKataGoVersionForHelp());
  logger.write(string("Git revision: ") + Version::getGitRevision());

  {
    const bool randFileName = true;
    const double errorTolFactor = 1.0;
    NNEvaluator* tinyNNEval = TinyModelTest::runTinyModelTest(baseDir, logger, *userCfg, randFileName, errorTolFactor);
    //Before we delete the tinyNNEval, it conveniently has all the info about what gpuidxs the user wants from the config, so
    //use it to tune everything.
#ifdef USE_OPENCL_BACKEND
    std::set<int> gpuIdxs = tinyNNEval->getGpuIdxs();
    enabled_t usingFP16Mode = tinyNNEval->getUsingFP16Mode();
    delete tinyNNEval;

    bool full = false;
    for(int gpuIdx: gpuIdxs) {
      OpenCLTuner::autoTuneEverything(
        Setup::loadHomeDataDirOverride(*userCfg),
        gpuIdx,
        &logger,
        usingFP16Mode,
        full
      );
    }
#else
    delete tinyNNEval;
#endif
  }

  WaitableFlag* shouldPause = new WaitableFlag();

  //Set up signal handlers
  if(!std::atomic_is_lock_free(&shouldStop))
    throw StringError("shouldStop is not lock free, signal-quitting mechanism for terminating matches will NOT work!");
  std::signal(SIGINT, signalHandler);
  std::signal(SIGTERM, signalHandler);

  auto shouldStopFunc = [&logger,&shouldPause]() {
    if(shouldStop.load()) {
      if(!shouldStopPrinted.exchange(true)) {
        //At the point where we just want to stop ASAP, we never want to pause again.
        shouldPause->setPermanently(false);
        logger.write("Signal to stop (e.g. forcequit or ctrl-c) detected, interrupting current games.");
      }
      return true;
    }
    return false;
  };
  auto shouldStopGracefullyFunc = [&logger,&shouldStopFunc,&shouldPause]() {
    if(shouldStopFunc())
      return true;
    if(shouldStopGracefully.load()) {
      if(!shouldStopGracefullyPrinted.exchange(true)) {
        logger.write("Signal to stop (e.g. quit or ctrl-c) detected, KataGo will shut down once all current games are finished. This may take quite a long time. Use forcequit or repeat ctrl-c again to stop without finishing current games.");
        if(shouldPause->get())
          logger.write("Also, KataGo is currently paused. In order to finish current games to shutdown, please resume.");
      }
      return true;
    }
    return false;
  };

#ifdef SIGPIPE
  //We want to make sure sigpipe doesn't kill us, since sigpipe is hard to avoid with network connections if internet is flickery
  if(!std::atomic_is_lock_free(&sigPipeReceivedCount)) {
    logger.write("sigPipeReceivedCount is not lock free, we will just ignore sigpipe outright");
    std::signal(SIGPIPE, sigPipeHandlerDoNothing);
  }
  else {
    std::signal(SIGPIPE, sigPipeHandler);
  }
#endif

  const int maxSimultaneousRatingGamesPossible = std::min(taskRepFactor * maxRatingMatches, maxSimultaneousGames);

  //If we ever get more than this many games behind on writing data, something is weird.
  const int maxSelfplayDataQueueSize = maxSimultaneousGames * 4;
  const int maxRatingDataQueueSize = maxSimultaneousRatingGamesPossible * 4;
  const int logGamesEvery = 1;

  const string gameSeedBase = Global::uint64ToHexString(seedRand.nextUInt64());

  Setup::initializeSession(*userCfg);

  //-----------------------------------------------------------------------------------------------------------------

  //Shared across all game threads
  ThreadSafeQueue<GameTask> gameTaskQueue(1);
  ForkData* forkData = new ForkData();
  std::atomic<int64_t> numGamesStarted(0);
  std::atomic<int64_t> numRatingGamesActive(0);
  std::atomic<int64_t> numMovesPlayed(0);

  auto allocateGameTask = [&numRatingGamesActive](
    const Client::Task& task,
    SelfplayManager* blackManager,
    SelfplayManager* whiteManager,
    int repIdx,
    Rand& taskRand
  ) {
    NNEvaluator* nnEvalBlack = blackManager->acquireModel(task.modelBlack.name);
    NNEvaluator* nnEvalWhite = whiteManager->acquireModel(task.modelWhite.name);

    //Randomly swap black and white per each game in the rep
    GameTask gameTask;
    gameTask.task = task;
    gameTask.repIdx = repIdx;

    if(taskRand.nextBool(0.5)) {
      gameTask.blackManager = blackManager;
      gameTask.whiteManager = whiteManager;
      gameTask.nnEvalBlack = nnEvalBlack;
      gameTask.nnEvalWhite = nnEvalWhite;
    }
    else {
      //Swap everything
      gameTask.blackManager = whiteManager;
      gameTask.whiteManager = blackManager;
      gameTask.nnEvalBlack = nnEvalWhite;
      gameTask.nnEvalWhite = nnEvalBlack;
      //Also swap the model within the task, which is used for data writing
      gameTask.task.modelBlack = task.modelWhite;
      gameTask.task.modelWhite = task.modelBlack;
    }

    if(task.isRatingGame)
      numRatingGamesActive.fetch_add(1,std::memory_order_acq_rel);
    return gameTask;
  };

  //Should be called any time we finish with game task (i.e. we're done with the game task)
  auto freeGameTask = [&numRatingGamesActive](GameTask& gameTask) {
    gameTask.blackManager->release(gameTask.nnEvalBlack);
    gameTask.whiteManager->release(gameTask.nnEvalWhite);
    gameTask.blackManager->clearUnusedModelCaches();
    if(gameTask.whiteManager != gameTask.blackManager)
      gameTask.whiteManager->clearUnusedModelCaches();

    if(gameTask.task.isRatingGame)
      numRatingGamesActive.fetch_add(-1,std::memory_order_acq_rel);
  };

  auto runGameLoop = [
    &logger,forkData,&gameSeedBase,&gameTaskQueue,&numGamesStarted,&sgfsDir,&connection,
    &numMovesPlayed,&watchOngoingGameInFile,&watchOngoingGameInFileName,
    &shouldStopFunc,&shouldStopGracefullyFunc,
    &shouldPause,
    &logGamesAsJson, &alwaysIncludeOwnership, &warnTaskUnusedKeys,
    &freeGameTask
  ] (
    int gameLoopThreadIdx
  ) {
    std::unique_ptr<std::ostream> outputEachMove = nullptr;
    std::function<void()> flushOutputEachMove = nullptr;
    if(gameLoopThreadIdx == 0 && watchOngoingGameInFile) {
#ifdef OS_IS_WINDOWS
      // Open as a C file so that we can reach the underlying handle and flush it, since otherwise
      // Windows may not make the writes visible to other programs watching the file.
      FILE* file = NULL;
      FileUtils::open(file, watchOngoingGameInFileName, "a");
      outputEachMove = std::make_unique<std::ofstream>(file);
      flushOutputEachMove = [file]() {
        FlushFileBuffers((HANDLE) _get_osfhandle(_fileno(file)));
      };
#else
      std::unique_ptr<std::ofstream> out = std::make_unique<std::ofstream>();
      FileUtils::open(*out, watchOngoingGameInFileName, ofstream::app);
      outputEachMove = std::move(out);
#endif
    }

    Rand thisLoopSeedRand;
    while(true) {
      GameTask gameTask;
      bool success = gameTaskQueue.waitPop(gameTask);
      if(!success)
        break;
      shouldPause->waitUntilFalse();
      if(!shouldStopGracefullyFunc()) {
        string seed = gameSeedBase + ":" + Global::uint64ToHexString(thisLoopSeedRand.nextUInt64());
        int64_t gameIdx = numGamesStarted.fetch_add(1,std::memory_order_acq_rel);
        runAndUploadSingleGame(
          connection,gameTask,gameIdx,logger,seed,forkData,sgfsDir,thisLoopSeedRand,numMovesPlayed,outputEachMove,flushOutputEachMove,
          shouldStopFunc,shouldPause,logGamesAsJson,alwaysIncludeOwnership,warnTaskUnusedKeys
        );
      }
      freeGameTask(gameTask);
    }
  };
  auto runGameLoopProtected = [&logger,&runGameLoop](int gameLoopThreadIdx) {
    Logger::logThreadUncaught("game loop", &logger, [&](){ runGameLoop(gameLoopThreadIdx); });
  };

  //-----------------------------------------------------------------------------------------------------------------

  bool userCfgWarnedYet = false;

  ClockTimer invalidModelErrorTimer;
  double invalidModelErrorEwms = 0.0;
  double lastInvalidModelErrorTime = invalidModelErrorTimer.getSeconds();
  std::mutex invalidModelErrorMutex;

  //Set if the output checks of a neural net find a problem. Printed again at the end, where the user is more likely to see it.
  std::mutex outputErrorMessageMutex;
  string outputErrorMessage;

  auto loadNeuralNetIntoManager =
    [&outputErrorMessageMutex,&outputErrorMessage,&connection,&runParams,&tdataDir,&sgfsDir,&logger,&userCfg,maxSimultaneousGames,maxSimultaneousRatingGamesPossible,&userCfgWarnedYet,
     &invalidModelErrorTimer,&invalidModelErrorEwms,&lastInvalidModelErrorTime,&invalidModelErrorMutex,&shouldPause](
      SelfplayManager* manager, const Client::ModelInfo modelInfo, const string& modelFile, bool isRatingManager,
      double backendRefLenienceFactor
    ) {
    const string& modelName = modelInfo.name;
    if(manager->hasModel(modelName))
      return true;

    logger.write("Found new neural net " + modelName);

    //At load time, check the sha256 again to make sure we have the right thing.
    try {
      modelInfo.failIfSha256Mismatch(modelFile);
    }
    catch(const StringError& e) {
      (void)e;
      //If it's wrong, fail (it means someone modified the file on disk, or there was harddrive corruption, or something, since that file
      //must have been valid at download time), but also rename the file out of the way so that if we restart the program, the next try
      //will do a fresh download.
      string newName = modelFile + ".invalid";
      logger.write("Model file modified or corrupted on disk, sha256 no longer matches? Moving it to " + newName + " and trying again later.");
      FileUtils::rename(modelFile,newName);

      {
        std::lock_guard<std::mutex> lock(invalidModelErrorMutex);
        double now = invalidModelErrorTimer.getSeconds();
        double elapsed = std::max(0.0, now - lastInvalidModelErrorTime);
        // Ignore errors happening consecutively in a short time due to one corruption
        if(elapsed > 10.0) {
          //Tolerate a mis-download rate of 5 over about 24 hours. Tolerance here ensures we don't hammer the server with repeated downloads
          //if there is a true mismatch between hash and file, or some other issue that reliably corrupts the file on disk.
          invalidModelErrorEwms *= exp(-elapsed / (60 * 60 * 24));
          invalidModelErrorEwms += 1.0;
          lastInvalidModelErrorTime = now;

          if(invalidModelErrorEwms > 5.0) {
            throw;
          }
        }
      }
      // Wait a little and try again.
      std::this_thread::sleep_for(std::chrono::duration<double>(10));
      return false;
    }

    const int maxSimultaneousGamesThisNet = isRatingManager ? maxSimultaneousRatingGamesPossible : maxSimultaneousGames;
    //Games here are each effectively single-threaded, so the number of simultaneous games is the
    //real number of evaluations in flight. Multiplying by maxSearchThreadsAllowed would only
    //inflate the batch size, and the eigen backend's thread count, past anything that gets used.
    const int expectedConcurrentEvals = maxSimultaneousGamesThisNet;
    const bool defaultRequireExactNNLen = false;

    //Unlike local self-play, which waits to accumulate a fixed number of rows before writing, distributed selfplay writes
    //training data game by game. So we set a buffer size here large enough to always hold all the rows of a game.
    //These values should be vastly more than enough, yet still not use too much memory.
    double firstFileRandMinProp = 1.0;
    int maxRowsPerTrainFile = 20000;

    Rand rand;

    NNEvaluator* nnEval;

    {
      const bool disableFP16 = false;
      nnEval = Setup::initializeNNEvaluator(
        modelName,modelFile,modelInfo.sha256,*userCfg,logger,rand,expectedConcurrentEvals,
        NNPos::MAX_BOARD_LEN,NNPos::MAX_BOARD_LEN,Setup::MaxBatchSizeRequest::fromConcurrencyStrict(),defaultRequireExactNNLen,disableFP16,
        Setup::SETUP_FOR_DISTRIBUTED
      );
      testAssert(!nnEval->isNeuralNetLess() || modelFile == "/dev/null");
      logger.write("Loaded latest neural net " + modelName + " from: " + modelFile);
    }

    if(!nnEval->isNeuralNetLess()) {
      NNEvaluator* nnEval32;

      if(nnEval->isAnyThreadUsingFP16()) {
        const bool disableFP16 = true;
        nnEval32 = Setup::initializeNNEvaluator(
          modelName,modelFile,modelInfo.sha256,*userCfg,logger,rand,expectedConcurrentEvals,
          NNPos::MAX_BOARD_LEN,NNPos::MAX_BOARD_LEN,Setup::MaxBatchSizeRequest::fromConcurrencyStrict(),defaultRequireExactNNLen,disableFP16,
          Setup::SETUP_FOR_DISTRIBUTED
        );
      }
      else {
        nnEval32 = nnEval;
      }
      logger.write("Testing loaded net");

      const bool verbose = false;
      const bool quickTest = true;
      // Cap test to avoid spawning too many threads when many selfplay games are running
      const int maxBatchSizeCap = std::min(7, 1 + nnEval->getMaxBatchSize()/2);
      bool fp32BatchSuccessBuf;
      const string referenceFileName = "";
      const bool saveReference = false;
      const string positionsFileName = "";
      const double fp32ToleranceFactor = 1.0;
      const double fp16ToleranceFactor = 1.0;
      const double policyOptimismForTest = 0.25;
      const double pdaForTest = 0.0;
      const double nnPolicyTemperatureForTest = 1.0;

      auto runErrorTests = [&]() {
        bool success = true;
        fp32BatchSuccessBuf = true;
        try {
          for(const char* boardSizeDataset: {"19","rectangle"}) {
            bool fp32Success = true;
            bool datasetSuccess = Tests::runBackendErrorTest(
              nnEval,nnEval32,logger,boardSizeDataset,maxBatchSizeCap,verbose,quickTest,
              policyOptimismForTest,pdaForTest,nnPolicyTemperatureForTest,
              fp32Success,referenceFileName,saveReference,positionsFileName,fp32ToleranceFactor,fp16ToleranceFactor
            );
            fp32BatchSuccessBuf = fp32BatchSuccessBuf && fp32Success;
            success = success && datasetSuccess;
          }
        }
        catch(const StringError& e) {
          //For example, nonfinite neural net outputs. Stop in this case, without falling back to another precision.
          logger.write(string("Error running GPU error test: ") + e.what());
          fp32BatchSuccessBuf = false;
          success = false;
        }
        return success;
      };

      //Absolute-output check against compiled-in reference data blended across nets from the run.
      auto runReferenceTest = [&]() {
        try {
          const bool refVerbose = false;
          const string referenceDataFileOverride = "";
          const string dumpCandidateFileName = "";
          //Product of the task-config factor and the per-network factor from the server.
          const double refLenienceFactor = backendRefLenienceFactor * modelInfo.backendRefTestLenienceFactor;
          return Tests::runBackendReferenceTest(
            nnEval,logger,refVerbose,
            policyOptimismForTest,pdaForTest,nnPolicyTemperatureForTest,
            refLenienceFactor,
            referenceDataFileOverride,dumpCandidateFileName
          );
        }
        catch(const StringError& e) {
          //For example, nonfinite neural net outputs.
          logger.write(string("Error running backend reference test: ") + e.what());
          return false;
        }
      };

      bool success = runErrorTests();
      //INT8 must pass both tests, or else FP16 is used and tested instead. The error test matters more for INT8, since
      //INT8 is calibrated on the positions of the reference test.
      bool passedReferenceTest = success && nnEval->isAnyThreadUsingInt8() && runReferenceTest();
      if(!passedReferenceTest && fp32BatchSuccessBuf && nnEval->isAnyThreadUsingInt8()) {
        logger.write("Warning: large INT8 errors on model " + modelName + ", using FP16 instead");
        delete nnEval;
        ConfigParser cfgWithoutInt8(*userCfg);
        cfgWithoutInt8.overrideKey("cudaUseInt8","false");
        const bool disableFP16 = false;
        nnEval = Setup::initializeNNEvaluator(
          modelName,modelFile,modelInfo.sha256,cfgWithoutInt8,logger,rand,expectedConcurrentEvals,
          NNPos::MAX_BOARD_LEN,NNPos::MAX_BOARD_LEN,Setup::MaxBatchSizeRequest::fromConcurrencyStrict(),defaultRequireExactNNLen,disableFP16,
          Setup::SETUP_FOR_DISTRIBUTED
        );
        success = runErrorTests();
      }

      if(!fp32BatchSuccessBuf) {
        logger.write("Error: large GPU numerical errors testing model " + modelName + ", unable to continue");
        shouldStop.store(true);
        shouldStopGracefully.store(true);
        shouldPause->setPermanently(false);
        const bool usedInt8 = nnEval->isAnyThreadUsingInt8();
        if(nnEval32 != nnEval)
          delete nnEval32;
        delete nnEval;
        connection->reportBackendError(runParams,modelInfo,usedInt8,"backend_error_test_failed",std::nullopt);
        return false;
      }
      if(!success) {
        logger.write("Warning: large FP16 errors on model " + modelName + ", using FP32 instead");
        testAssert(nnEval32 != nnEval);
        delete nnEval;
        nnEval = nnEval32;
      }
      else {
        logger.write("Testing loaded net okay");
        if(nnEval32 != nnEval)
          delete nnEval32;
      }

      if(!passedReferenceTest && !runReferenceTest()) {
        logger.write("Error: model " + modelName + " outputs deviate from expected reference outputs beyond calibrated bounds, likely a GPU/backend numerical problem, unable to continue");
        shouldStop.store(true);
        shouldStopGracefully.store(true);
        shouldPause->setPermanently(false);
        const bool usedInt8 = nnEval->isAnyThreadUsingInt8();
        delete nnEval;
        connection->reportBackendError(runParams,modelInfo,usedInt8,"backend_reference_test_failed",std::nullopt);
        return false;
      }
    }

    //Problems that only happen now and then can get past the tests above, so keep checking. Unlike for large FP16 or
    //INT8 errors, stop instead of falling back to another precision, since the cause may not be the precision.
    //For selfplay, evaluate more batches twice at first, to notice an unstable GPU sooner.
    auto getOutputRepeatProbability = [isRatingManager](int64_t numBatchesChecked) noexcept {
      const double extraProbability = isRatingManager ? 0.0 : 0.008 * exp(-(double)numBatchesChecked / 1000000.0);
      return 0.002 + extraProbability;
    };
    const bool usedInt8 = nnEval->isAnyThreadUsingInt8();
    nnEval->startOutputChecks(
      getOutputRepeatProbability,
      [&outputErrorMessageMutex,&outputErrorMessage,&connection,&runParams,&logger,&shouldPause,modelInfo,usedInt8](
        const NNEvaluator::OutputError& error
      ) {
        //Stop before the outputs are used, so that no game that used them gets uploaded.
        shouldStop.store(true);
        shouldStopGracefully.store(true);
        shouldPause->setPermanently(false);

        const string message = getOutputErrorMessage(error,modelInfo.name);
        {
          std::lock_guard<std::mutex> lock(outputErrorMessageMutex);
          outputErrorMessage = message;
        }
        logger.write(message);
        //Report now instead of when exiting, in case the process does not get to exit normally.
        connection->reportBackendError(runParams,modelInfo,usedInt8,getOutputErrorKind(error),error.isRepeatable);
      }
    );

    if(!userCfgWarnedYet) {
      userCfgWarnedYet = true;
      userCfg->warnUnusedKeys(cerr,&logger);
    }

    string sgfOutputDir = sgfsDir + "/" + modelName;
    string tdataOutputDir = tdataDir + "/" + modelName;
    MakeDir::make(sgfOutputDir);
    MakeDir::make(tdataOutputDir);

    //Note that this inputsVersion passed here is NOT necessarily the same as the one used in the neural net self play, it
    //simply controls the input feature version for the written data
    const int inputsVersion = runParams.inputsVersion;
    const int dataBoardLen = runParams.dataBoardLen;
    TrainingDataWriter* tdataWriter = new TrainingDataWriter(
      tdataOutputDir, inputsVersion, maxRowsPerTrainFile, firstFileRandMinProp, dataBoardLen, dataBoardLen, Global::uint64ToHexString(rand.nextUInt64()));
    ofstream* sgfOut = NULL;

    logger.write("Loaded new neural net " + nnEval->getModelName());
    manager->loadModelNoDataWritingLoop(nnEval, tdataWriter, sgfOut);
    return true;
  };

  //-----------------------------------------------------------------------------------------------------------------

  //For distributed selfplay, we have a single thread primarily in charge of the manager, so we turn this off
  //to ensure there is no asynchronous removal of models.
  bool autoCleanupAllButLatestIfUnused = false;
  SelfplayManager* selfplayManager = new SelfplayManager(maxSelfplayDataQueueSize, &logger, logGamesEvery, autoCleanupAllButLatestIfUnused);
  SelfplayManager* ratingManager = new SelfplayManager(maxRatingDataQueueSize, &logger, logGamesEvery, autoCleanupAllButLatestIfUnused);

  //Start game loop threads! Yay!
  //Just start based on selfplay games, rating games will poke in as needed
  vector<std::thread> gameThreads;
  for(int i = 0; i<maxSimultaneousGames; i++) {
    gameThreads.emplace_back(runGameLoopProtected,i);
  }

  //-----------------------------------------------------------------------------------------------------------------

  ClockTimer timer;
  double lastPerformanceTime = timer.getSeconds();
  int64_t lastPerformanceNumMoves = numMovesPlayed.load(std::memory_order_relaxed);
  int64_t lastPerformanceNumNNEvals = (int64_t)(selfplayManager->getTotalNumRowsProcessed() + ratingManager->getTotalNumRowsProcessed());
  auto maybePrintPerformanceUnsynchronized = [&]() {
    double now = timer.getSeconds();
    //At most every minute, report performance
    if(now >= lastPerformanceTime + reportPerformanceEvery) {
      int64_t newNumMoves = numMovesPlayed.load(std::memory_order_relaxed);
      int64_t newNumNNEvals = (int64_t)(selfplayManager->getTotalNumRowsProcessed() + ratingManager->getTotalNumRowsProcessed());

      double timeDiff = now - lastPerformanceTime;
      double movesDiff = (double)(newNumMoves - lastPerformanceNumMoves);
      double numNNEvalsDiff = (double)(newNumNNEvals - lastPerformanceNumNNEvals);

      logger.write(
        Global::strprintf(
          "Performance: in the last %.1f seconds, played %.0f moves (%.1f/sec) and %.0f nn evals (%f/sec)",
          timeDiff, movesDiff, movesDiff/timeDiff, numNNEvalsDiff, numNNEvalsDiff/timeDiff
        )
      );

      lastPerformanceTime = now;
      lastPerformanceNumMoves = newNumMoves;
      lastPerformanceNumNNEvals = newNumNNEvals;
    }
  };

  //-----------------------------------------------------------------------------------------------------------------

  //Loop at a random wide interval downloading the latest net if we're going to need it.
  //Randomize a bit so that the server sees download requests as being well-spaced out.
  auto preDownloadLoop = [&]() {
    if(disablePredownloadLoop)
      return;
    //Wait a while before starting the download loop, so that it doesn't get confusing with other attempts to
    //form the initial connection.
    std::this_thread::sleep_for(std::chrono::duration<double>(30));
    Rand preDownloadLoopRand;
    while(true) {
      shouldPause->waitUntilFalse();
      if(shouldStopGracefullyFunc())
        return;

      logger.write("Maybe predownloading model...");
      connection->maybeDownloadNewestModel(modelsDir,shouldStopGracefullyFunc);
      //20 to 25 minutes
      double sleepTimeTotal = preDownloadLoopRand.nextDouble(1200,1500);
      constexpr double stopPollFrequency = 5.0;
      while(sleepTimeTotal > 0.0) {
        double sleepTime = std::min(sleepTimeTotal, stopPollFrequency);
        shouldPause->waitUntilFalse();
        if(shouldStopGracefullyFunc())
          return;
        std::this_thread::sleep_for(std::chrono::duration<double>(sleepTime));
        sleepTimeTotal -= stopPollFrequency;
      }
    }
  };
  auto preDownloadLoopProtected = [&logger,&preDownloadLoop]() {
    Logger::logThreadUncaught("pre download loop", &logger, preDownloadLoop);
  };
  std::thread preDownloadThread(preDownloadLoopProtected);

  //-----------------------------------------------------------------------------------------------------------------

  PriorityMutex taskLoopMutex;
  double lastTaskQueryTime = timer.getSeconds();
  bool anyTaskSuccessfullyParsedYet = false;
  constexpr double taskLoopSleepTime = 1.0;

  //Multiple of these may be running!
  //Loop acquiring tasks and feeding them to game threads
  auto taskLoop = [&]() {
    Rand taskRand;
    while(true) {
      if(shouldStopGracefullyFunc())
        break;
      std::this_thread::sleep_for(std::chrono::duration<double>(taskRand.nextDouble(taskLoopSleepTime,taskLoopSleepTime*2)));
      shouldPause->waitUntilFalse();

      PriorityLock taskLock(taskLoopMutex);
      taskLock.lockLowPriority();

      maybePrintPerformanceUnsynchronized();
      if(shouldStopGracefullyFunc())
        break;

      //Make sure that among multiple task loops, that we can't loop or query too fast.
      {
        double now = timer.getSeconds();
        if(now < lastTaskQueryTime + taskLoopSleepTime)
          continue;
      }

#ifdef SIGPIPE
      while(sigPipeReceivedCount.load() > 0) {
        sigPipeReceivedCount.fetch_add(-1);
        logger.write("Note: SIGPIPE received at some point, it's possible this is from bad internet rather than a broken shell pipe, so ignoring rather than killing the program.");
      }
#endif

      //Make sure we register if rating games are done so that we can know if we can accept more.
      ratingManager->cleanupUnusedModelsOlderThan(0);

      bool retryOnFailure = anyTaskSuccessfullyParsedYet;
      //Only allow rating tasks when we can handle a whole new chunk of games
      bool allowRatingTask = (
        maxRatingMatches > 0 &&
        numRatingGamesActive.load(std::memory_order_acquire) <= (maxRatingMatches - 1) * taskRepFactor &&
        (int64_t)ratingManager->numModels() <= maxRatingMatches * 2 - 2
      );
      bool allowSelfplayTask = !onlyPlayRatingMatches;

      Client::Task task;
      bool suc = connection->getNextTask(task,baseDir,retryOnFailure,allowSelfplayTask,allowRatingTask,taskRepFactor,runParams.dataBoardLen,shouldStopGracefullyFunc);
      if(!suc)
        continue;
      lastTaskQueryTime = timer.getSeconds();

      if(task.runName != runParams.runName) {
        throw StringError(
          "This self-play client was started with the run \"" + runParams.runName +
          "\" but the server now appears to be hosting a new run \"" + task.runName +
          "\", you may need to re-start this client."
        );
      }
      //Selfplay with a randomly initialized network is not supported, since the client checks the net with
      //tests before uploading training data, and netless clients would also greatly outrun the server training loop.
      //Rating games may still use such a network.
      if(task.doWriteTrainingData && (task.modelBlack.isRandom || task.modelWhite.isRandom)) {
        throw StringError(
          "The server sent a selfplay task that uses a randomly initialized network (" +
          (task.modelBlack.isRandom ? task.modelBlack.name : task.modelWhite.name) +
          "), but this client only supports selfplay with trained networks."
        );
      }

      logger.write(
        "Number of nets loaded: selfplay " + Global::uint64ToString(selfplayManager->numModels())
        + " rating " + Global::uint64ToString(ratingManager->numModels())
      );

      if(task.isRatingGame) {
        string sgfOutputDir = sgfsDir + "/" + task.taskGroup;
        MakeDir::make(sgfOutputDir);
      }

      //Attempt model file download!
      {
        bool givingUpOnTask = false;
        //This loop is so that if somehow a model gets removed in between our download and re-picking up the lock,
        //we'll download it again, so long as the download itself didn't seem to have any errors.
        while(
          !connection->isModelPresent(task.modelBlack,modelsDir) ||
          !connection->isModelPresent(task.modelWhite,modelsDir)
        ) {
          //Drop the lock while we download, so that other task loops can proceed
          taskLock.unlock();

          bool suc1;
          bool suc2;
          try {
            suc1 = connection->downloadModelIfNotPresent(task.modelBlack,modelsDir,shouldStopGracefullyFunc);
            suc2 = connection->downloadModelIfNotPresent(task.modelWhite,modelsDir,shouldStopGracefullyFunc);
          }
          catch(StringError& e) {
            logger.write(string("Giving up on task due to downloading model error:\n") + e.what());
            suc1 = false;
            suc2 = false;
          }
          //Pick up the lock again after download
          taskLock.lockHighPriority();

          if(shouldStopGracefullyFunc())
            break;
          //If the download itself had errors, we give up
          if(!suc1 || !suc2) {
            givingUpOnTask = true;
            break;
          }

          //No apparent errors, hit the while loop condition again to make sure we have the models
          continue;
        }
        if(shouldStopGracefullyFunc())
          break;
        if(givingUpOnTask)
          continue;
      }

      //Update model file modified times as a way to track which ones we've used recently or not
      string modelFileBlack = Client::Connection::getModelPath(task.modelBlack,modelsDir);
      string modelFileWhite = Client::Connection::getModelPath(task.modelWhite,modelsDir);
      if(!task.modelBlack.isRandom) {
        LoadModel::setLastModifiedTimeToNow(modelFileBlack,logger);
      }
      if(!task.modelWhite.isRandom && task.modelWhite.name != task.modelBlack.name) {
        LoadModel::setLastModifiedTimeToNow(modelFileWhite,logger);
      }

      //For selfplay, unload after 20 seconds, so that if we're playing only one game at a time,
      //we don't repeatedly load and unload - we leave time to get the next task which will probably use the same model.
      //For rating, just always unload, we're often not going to be playing the same model the next time around, or not right away.
      selfplayManager->cleanupUnusedModelsOlderThan(20);
      ratingManager->cleanupUnusedModelsOlderThan(0);

      SelfplayManager* blackManager;
      SelfplayManager* whiteManager;

      //If we happen to be rating the same net as for selfplay, then just load it from the selfplay manager
      if(task.isRatingGame) {
        if(selfplayManager->hasModel(task.modelBlack.name))
          blackManager = selfplayManager;
        else
          blackManager = ratingManager;
        if(selfplayManager->hasModel(task.modelWhite.name))
          whiteManager = selfplayManager;
        else
          whiteManager = ratingManager;
      }
      else {
        blackManager = selfplayManager;
        whiteManager = selfplayManager;
      }

      //Optional lenience factor for the backend reference output check, carried on the task
      //config the server distributes. Default 1.0 when absent or unparseable, since a bad
      //value here should not stop the client from playing the game.
      double backendRefLenienceFactor = 1.0;
      try {
        istringstream taskCfgIn(task.config);
        const bool allowIncludes = false; //Task configs come from the server
        ConfigParser taskCfg(taskCfgIn, false, true, allowIncludes);
        if(taskCfg.contains("backendRefTestLenienceFactor"))
          backendRefLenienceFactor = taskCfg.getDouble("backendRefTestLenienceFactor", 0.01, 10000.0);
      }
      catch(const StringError& e) {
        (void)e;
      }

      suc = loadNeuralNetIntoManager(blackManager,task.modelBlack,modelFileBlack,task.isRatingGame,backendRefLenienceFactor);
      if(!suc)
        continue;
      suc = loadNeuralNetIntoManager(whiteManager,task.modelWhite,modelFileWhite,task.isRatingGame,backendRefLenienceFactor);
      if(!suc)
        continue;
      if(shouldStopGracefullyFunc())
        break;

      //Clean up old models, after we've definitely loaded what we needed
      time_t modelFileAgeLimit = time(NULL) - (time_t)(deleteUnusedModelsAfterDays * 86400);
      LoadModel::deleteModelsOlderThan(modelsDir,logger,modelFileAgeLimit);

      for(int rep = 0; rep < taskRepFactor; rep++) {
        //Game loop threads are responsible for releasing when done, unless
        //we fail to push it into the queue.
        GameTask gameTask = allocateGameTask(task,blackManager,whiteManager,rep,taskRand);
        suc = gameTaskQueue.waitPush(gameTask);
        //Stop loop exited and we closed the queue in prep for a shutdown.
        if(!suc) {
          freeGameTask(gameTask);
          break;
        }
        maybePrintPerformanceUnsynchronized();
      }

      anyTaskSuccessfullyParsedYet = true;
    }
  };
  auto taskLoopProtected = [&logger,&taskLoop]() {
    Logger::logThreadUncaught("task loop", &logger, taskLoop);
  };

  //Loop whose purpose is to query shouldStopGracefullyFunc() so that
  //the user more readily gets a log message when ctrl-c is received, and to quit as soon as
  //a stop is detected trigger everything else to quit.
  auto stopGracefullyLoop = [&]() {
    while(true) {
      if(shouldStopGracefullyFunc())
        break;
      std::this_thread::sleep_for(std::chrono::duration<double>(2.0));
    }
  };
  //This one likewise watches the stricter shouldStop after we should stop gracefully.
  auto stopLoop = [&]() {
    while(true) {
      if(shouldStopFunc())
        break;
      std::this_thread::sleep_for(std::chrono::duration<double>(2.0));
    }
  };

  auto controlLoop = [&]() {
    string line;
    // When we interact with logger or other resources, we check under controlMutex whether we should stop.
    // This mutex ensures that we can't race with someone trying to ensure that we're stopped
    // and freeing resources like shouldPause or logger.

    while(true) {
      {
        std::lock_guard<std::mutex> lock(controlMutex);
        if(shouldStop.load())
          break;
        if(shouldStopGracefully.load()) {
          if(shouldPause->get()) {
            logger.write("--------");
            logger.write("Currently in the process of quitting after current games are done, but paused.");
            logger.write("Type 'resume' and hit enter to resume contribute and CPU and GPU usage.");
            logger.write("Type 'forcequit' and hit enter to begin shutdown and quit more quickly, but lose all unfinished game data.");
            logger.write("--------");
          }
          else {
            logger.write("--------");
            logger.write("Currently in the process of quitting after current games are done.");
            logger.write("Type 'pause' and hit enter to pause contribute and CPU and GPU usage.");
            logger.write("Type 'forcequit' and hit enter to begin shutdown and quit more quickly, but lose all unfinished game data.");
            logger.write("--------");
          }
        }
        else {
          if(shouldPause->get()) {
            logger.write("--------");
            logger.write("Currently pausing or paused.");
            logger.write("Type 'resume' and hit enter to resume contribute and CPU and GPU usage.");
            logger.write("Type 'quit' and hit enter to begin shutdown, quitting after all current games are done (may take a long while, also need to resume first).");
            logger.write("Type 'forcequit' and hit enter to shutdown and quit more quickly, but lose all unfinished game data.");
            logger.write("--------");
          }
          else {
            logger.write("--------");
            logger.write("Type 'pause' and hit enter to pause contribute and CPU and GPU usage.");
            logger.write("Type 'quit' and hit enter to begin shutdown, quitting after all current games are done (may take a long while).");
            logger.write("Type 'forcequit' and hit enter to shutdown and quit more quickly, but lose all unfinished game data.");
            logger.write("--------");
          }
        }
      }

      getline(cin,line);
      if(!cin) {
        std::lock_guard<std::mutex> lock(controlMutex);
        if(shouldStop.load())
          break;
        logger.write("Stdin closed, no longer listening for commands...");
        break;
      }

      if(shouldStop.load())
        break;
      line = CommandLoop::processSingleCommandLine(line);
      string lowerline = Global::toLower(line);

      std::lock_guard<std::mutex> lock(controlMutex);
      if(shouldStop.load())
        break;

      if(lowerline == "pause") {
        shouldPause->set(true);
        if(shouldStopGracefully.load()) {
          logger.write("Pausing contribute. (Note: this may take a minute)");
          logger.write("(Note: KataGo is currently set to stop after current games, but this cannot happen without resuming)");
        }
        else
          logger.write("Pausing contribute (note: this may take a minute).");
      }
      else if(lowerline == "resume") {
        shouldPause->set(false);
        if(shouldStopGracefully.load())
          logger.write("Resuming contribute (stopping after current games)...");
        else
          logger.write("Resuming contribute...");
      }
      else if(lowerline == "quit") {
        shouldStopGracefully.store(true);
      }
      else if(lowerline == "forcequit" || lowerline == "force_quit") {
        shouldStop.store(true);
        shouldStopGracefully.store(true);
        shouldPause->setPermanently(false);
      }
      else {
        logger.write("Warning: unknown command: " + string(line));
      }
    }
  };

  auto controlLoopProtected = [&logger, &controlLoop]() {
    Logger::logThreadUncaught("control loop", &logger, controlLoop);
  };

  int numTaskLoopThreads = 4;
  vector<std::thread> taskLoopThreads;
  for(int i = 0; i<numTaskLoopThreads; i++) {
    taskLoopThreads.emplace_back(taskLoopProtected);
  }

  //Allocate thread using new to make sure its memory lasts beyond main(), and just let it leak as we exit.
  new std::thread(controlLoopProtected);

  //Start loop and wait for it to quit. When it quits, we know we need to stop everything else,
  //possibly gracefully, possibly immediately.
  std::thread stopGracefullyThread(stopGracefullyLoop);
  stopGracefullyThread.join();

  //Start second loop to be responsive to stop immediately indications, while we have stuff exit
  std::thread stopThread(stopLoop);

  maybePrintPerformanceUnsynchronized();
  if(shouldPause->get())
    logger.write("Beginning shutdown (paused)");
  else
    logger.write("Beginning shutdown");

  //This should trigger game threads to quit
  gameTaskQueue.setReadOnly();

  //Make sure we have a true in here just in case
  shouldStopGracefully.store(true);

  //Wait for all task loop threads to stop
  //Don't join the control loop, that one will potentially just keep waiting for stdin as we exit out.
  for(int i = 0; i<taskLoopThreads.size(); i++)
    taskLoopThreads[i].join();

  //Wait for download thread to stop
  preDownloadThread.join();

  //Wait for all game threads to stop
  for(int i = 0; i<gameThreads.size(); i++)
    gameThreads[i].join();

  //Make sure we have a true in here. Set it under the control mutex. This guarantees that we can't race with the control loop.
  //By the time we exit the block, the control loop will no longer be touching any resources, and can only wait on cin or exit.
  {
    std::lock_guard<std::mutex> lock(controlMutex);
    shouldStop.store(true);
  }
  //This should make sure stuff stops pausing
  shouldPause->setPermanently(false);

  stopThread.join();

  //At this point, nothing else except possibly data write loops are running, within the selfplay manager.
  delete selfplayManager;
  delete ratingManager;

  //Now we can close the connection since all data is written
  delete connection;

  //Delete and clean up everything else
  NeuralNet::globalCleanup();
  delete forkData;
  ScoreValue::freeTables();
  delete userCfg;

  delete shouldPause;

  if(sigReceived.load())
    logger.write("Exited cleanly after signal");
  //The server threads of all neural nets are gone by now, so this needs no lock
  if(outputErrorMessage != "")
    logger.write(outputErrorMessage);
  logger.write("All cleaned up, quitting");
  return 0;
}

#endif //CACHE_TENSORRT_PLAN
#endif //BUILD_DISTRIBUTED

