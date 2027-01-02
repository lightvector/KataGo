#include "../core/global.h"
#include "../core/makedir.h"
#include "../core/config_parser.h"
#include "../core/fileutils.h"
#include "../core/timer.h"
#include "../core/threadsafequeue.h"
#include "../core/parallel.h"
#include "../dataio/poswriter.h"
#include "../dataio/sgf.h"
#include "../dataio/files.h"
#include "../book/book.h"
#include "../search/searchnode.h"
#include "../search/asyncbot.h"
#include "../program/setup.h"
#include "../program/playutils.h"
#include "../program/play.h"
#include "../command/commandline.h"
#include "../core/test.h"
#include "../main.h"
#include "../external/nlohmann_json/json.hpp"

#include <chrono>
#include <csignal>

//------------------------
#include "../core/using.h"
//------------------------

static std::atomic<bool> sigReceived(false);
static std::atomic<bool> shouldStop(false);
static void signalHandler(int signal)
{
  if(signal == SIGINT || signal == SIGTERM) {
    sigReceived.store(true);
    shouldStop.store(true);
  }
}

static double getMaxPolicy(float policyProbs[NNPos::MAX_NN_POLICY_SIZE]) {
  double maxPolicy = 0.0;
  for(int i = 0; i<NNPos::MAX_NN_POLICY_SIZE; i++)
    if(policyProbs[i] > maxPolicy)
      maxPolicy = policyProbs[i];
  return maxPolicy;
}

// The book parameters that a preexisting book must share with the config, as (name, (config value, book value)).
static std::vector<std::pair<string,std::pair<double,double>>> compareBookParams(const BookParams& c, const BookParams& b) {
  return {
    {"errorFactor", {c.errorFactor, b.errorFactor}},
    {"costPerMove", {c.costPerMove, b.costPerMove}},
    {"costPerUCBWinLossLoss", {c.costPerUCBWinLossLoss, b.costPerUCBWinLossLoss}},
    {"costPerUCBWinLossLossPow3", {c.costPerUCBWinLossLossPow3, b.costPerUCBWinLossLossPow3}},
    {"costPerUCBWinLossLossPow7", {c.costPerUCBWinLossLossPow7, b.costPerUCBWinLossLossPow7}},
    {"costPerUCBScoreLoss", {c.costPerUCBScoreLoss, b.costPerUCBScoreLoss}},
    {"costPerLogPolicy", {c.costPerLogPolicy, b.costPerLogPolicy}},
    {"costPerMovesExpanded", {c.costPerMovesExpanded, b.costPerMovesExpanded}},
    {"costPerSquaredMovesExpanded", {c.costPerSquaredMovesExpanded, b.costPerSquaredMovesExpanded}},
    {"costWhenPassFavored", {c.costWhenPassFavored, b.costWhenPassFavored}},
    {"bonusPerWinLossError", {c.bonusPerWinLossError, b.bonusPerWinLossError}},
    {"bonusPerScoreError", {c.bonusPerScoreError, b.bonusPerScoreError}},
    {"bonusPerSharpScoreDiscrepancy", {c.bonusPerSharpScoreDiscrepancy, b.bonusPerSharpScoreDiscrepancy}},
    {"bonusPerExcessUnexpandedPolicy", {c.bonusPerExcessUnexpandedPolicy, b.bonusPerExcessUnexpandedPolicy}},
    {"bonusPerUnexpandedBestWinLoss", {c.bonusPerUnexpandedBestWinLoss, b.bonusPerUnexpandedBestWinLoss}},
    {"bonusForWLPV1", {c.bonusForWLPV1, b.bonusForWLPV1}},
    {"bonusForWLPV2", {c.bonusForWLPV2, b.bonusForWLPV2}},
    {"bonusForWLPVFinalProp", {c.bonusForWLPVFinalProp, b.bonusForWLPVFinalProp}},
    {"bonusForBiggestWLCost", {c.bonusForBiggestWLCost, b.bonusForBiggestWLCost}},
    {"bonusBehindInVisitsScale", {c.bonusBehindInVisitsScale, b.bonusBehindInVisitsScale}},
    {"scoreLossCap", {c.scoreLossCap, b.scoreLossCap}},
    {"earlyBookCostReductionFactor", {c.earlyBookCostReductionFactor, b.earlyBookCostReductionFactor}},
    {"earlyBookCostReductionLambda", {c.earlyBookCostReductionLambda, b.earlyBookCostReductionLambda}},
    {"utilityPerScore", {c.utilityPerScore, b.utilityPerScore}},
    {"policyBoostSoftUtilityScale", {c.policyBoostSoftUtilityScale, b.policyBoostSoftUtilityScale}},
    {"utilityPerPolicyForSorting", {c.utilityPerPolicyForSorting, b.utilityPerPolicyForSorting}},
    {"adjustedVisitsWLScale", {c.adjustedVisitsWLScale, b.adjustedVisitsWLScale}},
    {"maxVisitsForReExpansion", {c.maxVisitsForReExpansion, b.maxVisitsForReExpansion}},
    {"visitsScale", {c.visitsScale, b.visitsScale}},
    {"visitsScaleLeaves", {c.visitsScaleLeaves, b.visitsScaleLeaves}},
    {"sharpScoreOutlierCap", {c.sharpScoreOutlierCap, b.sharpScoreOutlierCap}},
  };
}

static std::map<string,string> parseKeyValLines(const string& s) {
  std::map<string,string> ret;
  for(const string& line: Global::split(s, '\n')) {
    size_t pos = line.find(" = ");
    if(pos != string::npos)
      ret[line.substr(0,pos)] = line.substr(pos+3);
  }
  return ret;
}

// Log every config key that differs between this run's config and the config saved next to the book, other than
// the book cost parameters and settings that only affect hardware, logging or how many nodes run at once.
// The -override-config arguments saved next to the book, if present, are applied to the saved config first.
static void logConfigDifferencesFromBookCfg(ConfigParser& cfg, const string& bookCfgFile, const string& bookOverridesFile, Logger& logger) {
  if(!FileUtils::exists(bookCfgFile)) {
    logger.write("No " + bookCfgFile + " to compare the search settings against");
    return;
  }
  std::map<string,string> runKvs = parseKeyValLines(cfg.getAllKeyVals());
  std::map<string,string> bookKvs;
  string bookCfgDesc = bookCfgFile;
  try {
    ConfigParser bookCfg(bookCfgFile);
    if(FileUtils::exists(bookOverridesFile)) {
      KataGoCommandLine::applyOverrideConfigArgsFile(bookCfg, bookOverridesFile);
      bookCfgDesc = bookCfgFile + " with " + bookOverridesFile;
    }
    else {
      logger.write("No " + bookOverridesFile + ", comparing against " + bookCfgFile + " without any -override-config arguments the book was built with");
    }
    bookKvs = parseKeyValLines(bookCfg.getAllKeyVals());
  }
  catch(const StringError& e) {
    logger.write("WARNING: could not parse " + bookCfgFile + " or " + bookOverridesFile + " to compare search settings: " + e.what());
    return;
  }
  std::set<string> ignored;
  for(const auto& d: compareBookParams(BookParams(), BookParams()))
    ignored.insert(d.first);
  for(const char* key: {
      "bonusFileScale", "numGameThreads", "numToExpandPerIteration", "logSearchInfo", "logDir", "logFile",
      "logAllGTPCommunication", "logToStderr", "rulesLabel", "rulesLink", "minTreeVisitsToRecord", "maxDepthToRecord",
      "wideRootNoiseBookExplore", "cpuctExplorationLogBookExplore", "nnMaxBatchSize", "nnCacheSizePowerOfTwo",
      "nnMutexPoolSizePowerOfTwo", "nnRandomize", "nnRandSeed", "numNNServerThreadsPerModel", "homeDataDir"})
    ignored.insert(key);
  const std::vector<string> ignoredPrefixes = {"cuda", "trt", "opencl", "rocm", "metal", "onnx", "eigen", "coreml"};
  auto isIgnored = [&](const string& key) {
    if(ignored.count(key) > 0)
      return true;
    for(const string& prefix: ignoredPrefixes)
      if(Global::isPrefix(key, prefix))
        return true;
    return false;
  };
  int numDiffs = 0;
  std::set<string> allKeys;
  for(const auto& kv: runKvs) allKeys.insert(kv.first);
  for(const auto& kv: bookKvs) allKeys.insert(kv.first);
  for(const string& key: allKeys) {
    if(isIgnored(key))
      continue;
    string runVal = runKvs.count(key) ? runKvs[key] : "(unset)";
    string bookVal = bookKvs.count(key) ? bookKvs[key] : "(unset)";
    if(runVal != bookVal) {
      logger.write("WARNING: config key " + key + " is " + runVal + " in this run but " + bookVal + " in " + bookCfgDesc);
      numDiffs += 1;
    }
  }
  if(numDiffs == 0)
    logger.write("Search-related config keys match " + bookCfgDesc);
}

// Book re-evaluation chunk files start with a header line "# bookreeval key=value ...". These are the keys that
// identify the run a chunk belongs to; all chunks of a run must agree on them.
static const std::vector<string> REEVAL_RUN_KEYS = {
  "chunksize", "numnodes", "model", "humanmodel", "maxvisitsforleaves", "maxvisits", "numsearchthreads", "priornumsearchthreads"
};

static std::map<string,string> parseReevalHeader(const string& line) {
  std::map<string,string> ret;
  if(!Global::isPrefix(line, "# bookreeval "))
    return ret;
  for(const string& piece: Global::split(Global::trim(line.substr(13)), ' ')) {
    size_t pos = piece.find('=');
    if(pos != string::npos)
      ret[piece.substr(0,pos)] = piece.substr(pos+1);
  }
  return ret;
}

// Reads a chunk file and checks that it is complete. Returns an empty string if it is, otherwise a description of
// the problem. On success, fills header and the node lines. A complete chunk may still lack some of
// REEVAL_RUN_KEYS if it was written by an older version, see checkReevalRunKeysPresent.
static string readReevalChunkFile(const string& file, std::map<string,string>& header, std::vector<string>& nodeLines) {
  std::vector<string> lines = FileUtils::readFileLines(file, '\n');
  while(lines.size() > 0 && Global::trim(lines.back()) == "")
    lines.pop_back();
  if(lines.size() < 2)
    return "too short";
  header = parseReevalHeader(lines[0]);
  for(const char* key: {"chunk", "begin", "end"})
    if(header.count(key) == 0)
      return "header lacks " + string(key);
  if(!Global::isPrefix(lines.back(), "# end "))
    return "missing footer";
  int64_t count;
  if(!Global::tryStringToInt64(Global::trim(lines.back().substr(6)), count) || count != (int64_t)lines.size() - 2)
    return "footer count does not match the number of node lines";
  int64_t begin, end;
  if(!Global::tryStringToInt64(header["begin"], begin) || !Global::tryStringToInt64(header["end"], end) || end - begin != count)
    return "header node range does not match the number of node lines";
  nodeLines.assign(lines.begin()+1, lines.end()-1);
  return "";
}

// A complete chunk without one of REEVAL_RUN_KEYS was written by a different version of genbook. It is an error
// rather than something to redo, since its results may still be valid and worth keeping.
static void checkReevalRunKeysPresent(const string& file, const std::map<string,string>& header) {
  for(const string& key: REEVAL_RUN_KEYS) {
    if(header.count(key) == 0)
      throw StringError(
        file + " has no " + key + " in its header, so it was written by a different version of genbook; "
        "add the value it was made with to the header, or use a different directory"
      );
  }
}

static void optimizeSymmetriesInplace(std::vector<SymBookNode>& nodes, Rand* rand, Logger& logger) {
  std::vector<std::unique_ptr<Board>> boards;
  {
    BoardHistory histBuf;
    std::vector<Loc> moveHistoryBuf;
    for(SymBookNode& node: nodes) {
      if(node.getBoardHistoryReachingHere(histBuf,moveHistoryBuf)) {
        boards.push_back(std::make_unique<Board>(histBuf.getRecentBoard(0)));
      }
      else {
        logger.write("WARNING: Failed to get board history reaching node, probably there is some bug");
        logger.write("BookHash of node optimizing symmetries: " + node.hash().toString());
        throw StringError("Terminating");
      }
    }
  }

  testAssert(nodes.size() < 0x7FFFFFFFU);
  std::vector<uint32_t> perm(nodes.size());
  if(rand != nullptr)
    rand->fillShuffledUIntRange(perm.size(), perm.data());
  else {
    for(size_t i = 0; i<perm.size(); i++)
      perm[i] = (uint32_t)i;
  }

  double diffBuf[SymmetryHelpers::NUM_SYMMETRIES];
  double similaritySumBuf[SymmetryHelpers::NUM_SYMMETRIES];
  const double maxDifferenceToReport = 12;

  // Iterate through all nodes in random order and for each one find its best symmetry
  std::vector<int> bestSymmetries(nodes.size());
  for(size_t i = 0; i<perm.size(); i++) {
    const Board& nodeBoard = *(boards[perm[i]]);

    std::fill(similaritySumBuf, similaritySumBuf+SymmetryHelpers::NUM_SYMMETRIES, 0.0);

    // Iterate over all previously symmetrized nodes, up to at most 100, and accumulate similarity
    for(size_t j = 0; j<i && j < 100; j++) {
      const Board& otherBoard = *(boards[perm[j]]);
      int otherBoardBestSymmetry = bestSymmetries[perm[j]];
      SymmetryHelpers::getSymmetryDifferences(nodeBoard, otherBoard, maxDifferenceToReport, diffBuf);
      for(int symmetry = 0; symmetry < SymmetryHelpers::NUM_SYMMETRIES; symmetry++) {
        // diffBuff[symmetry] has the similarity between nodeBoard * symmetry  and otherBoard.
        // Which is the same as the similarity between nodeboard * compose(symmetry,otherBoardBestSymmetry) and otherBoard * otherBoardBestSymmetry.
        // The latter is what we want, since that's what otherBoard will actually end up as after this whole function is done.
        // For similarity, use quadratic harmonic
        similaritySumBuf[SymmetryHelpers::compose(symmetry, otherBoardBestSymmetry)] += 1.0 / ((0.01 + diffBuf[symmetry]) * (0.01 + diffBuf[symmetry]));
      }
    }

    double bestSimilarity = similaritySumBuf[0];
    int bestSymmetry = 0;
    for(int symmetry = 1; symmetry < SymmetryHelpers::NUM_SYMMETRIES; symmetry++) {
      if(similaritySumBuf[symmetry] > bestSimilarity) {
        bestSimilarity = similaritySumBuf[symmetry];
        bestSymmetry = symmetry;
      }
    }
    bestSymmetries[perm[i]] = bestSymmetry;
  }

  for(size_t i = 0; i<nodes.size(); i++) {
    nodes[i] = nodes[i].applySymmetry(bestSymmetries[i]);
  }
}

static void maybeParseHashBonusFile(
  const std::string& hashBonusFile,
  double bonusFileScale,
  Logger& logger,
  std::map<BookHash,double>& bonusByHash,
  std::map<BookHash,double>& expandBonusByHash,
  std::map<BookHash,double>& visitsRequiredByHash,
  std::map<BookHash,int>& branchRequiredByHash
) {
  if(hashBonusFile == "")
    return;
  std::vector<std::string> lines = FileUtils::readFileLines(hashBonusFile, '\n');
  for(const std::string& line: lines) {
    std::vector<std::string> pieces = Global::split(Global::trim(line));
    if(pieces.size() > 2 && (
         pieces[1] == "BONUS" ||
         pieces[1] == "EXPAND" ||
         pieces[1] == "VISITS" ||
         pieces[1] == "BRANCH"
       )
    ) {
      double ret = Global::stringToDouble(pieces[2]);
      BookHash hashRet = BookHash::ofString(pieces[0]);
      if(pieces[1] == "BONUS") {
        if(!std::isfinite(ret) || ret < -10000 || ret > 10000)
          throw StringError("Invalid BONUS: " + Global::doubleToString(ret));
        if(bonusByHash.find(hashRet) != bonusByHash.end())
          bonusByHash[hashRet] = std::max(bonusByHash[hashRet], ret * bonusFileScale);
        else
          bonusByHash[hashRet] = ret * bonusFileScale;
        bonusByHash[hashRet] = std::max(bonusByHash[hashRet], ret * bonusFileScale);
        logger.write("Adding bonus " + Global::doubleToString(ret * bonusFileScale) + " to hash " + hashRet.toString());
      }
      else if(pieces[1] == "EXPAND") {
        if(!std::isfinite(ret) || ret < 0 || ret > 10000)
          throw StringError("Invalid EXPAND: " + Global::doubleToString(ret));
        if(expandBonusByHash.find(hashRet) != expandBonusByHash.end())
          expandBonusByHash[hashRet] = std::max(expandBonusByHash[hashRet], ret * bonusFileScale);
        else
          expandBonusByHash[hashRet] = ret * bonusFileScale;
        logger.write("Adding expand bonus " + Global::doubleToString(ret * bonusFileScale) + " to hash " + hashRet.toString());
      }
      else if(pieces[1] == "VISITS") {
        if(!std::isfinite(ret) || ret < 0)
          throw StringError("Invalid VISITS: " + Global::doubleToString(ret));
        if(visitsRequiredByHash.find(hashRet) != visitsRequiredByHash.end())
          visitsRequiredByHash[hashRet] = std::max(visitsRequiredByHash[hashRet], ret * bonusFileScale);
        else
          visitsRequiredByHash[hashRet] = ret * bonusFileScale;
        logger.write("Adding required visits " + Global::doubleToString(ret * bonusFileScale) + " to hash " + hashRet.toString());
      }
      else if(pieces[1] == "BRANCH") {
        if(!std::isfinite(ret) || ret < 0 || ret > 200)
          throw StringError("Invalid BRANCH: " + Global::doubleToString(ret));
        if(branchRequiredByHash.find(hashRet) != branchRequiredByHash.end())
          branchRequiredByHash[hashRet] = std::max(branchRequiredByHash[hashRet], (int)ret);
        else
          branchRequiredByHash[hashRet] = (int)ret;
        logger.write("Adding required branching factor " + Global::intToString((int)ret) + " to hash " + hashRet.toString());
      }
    }
  }
}

static void maybeParseBonusFile(
  const std::string& bonusFile,
  int boardSizeX,
  int boardSizeY,
  const Rules& rules,
  int repBound,
  const BoardHistoryModes& bookHistoryModes,
  double bonusFileScale,
  Logger& logger,
  std::map<BookHash,double>& bonusByHash,
  std::map<BookHash,double>& expandBonusByHash,
  std::map<BookHash,double>& visitsRequiredByHash,
  std::map<BookHash,int>& branchRequiredByHash,
  Board& bonusInitialBoard,
  Player& bonusInitialPla
) {
  if(bonusFile != "") {
    std::unique_ptr<Sgf> sgf = Sgf::loadFile(bonusFile);
    bool flipIfPassOrWFirst = false;
    bool allowGameOver = false;
    Rand seedRand("bonusByHash");
    sgf->iterAllPositions(
      flipIfPassOrWFirst, allowGameOver, &seedRand, [&](const Sgf::PositionSample& unusedSample, const BoardHistory& sgfHist, const string& comments) {
        (void)unusedSample;
        if(comments.size() > 0 && (
             comments.find("BONUS") != string::npos ||
             comments.find("EXPAND") != string::npos ||
             comments.find("VISITS") != string::npos ||
             comments.find("BRANCH") != string::npos
           )
        ) {
          //Replay and hash under the book's BoardHistoryModes so hashes match book nodes.
          BoardHistory hist(sgfHist.initialBoard, sgfHist.initialPla, rules, sgfHist.initialEncorePhase, bookHistoryModes);
          Board board = hist.initialBoard;
          for(size_t i = 0; i<sgfHist.moveHistory.size(); i++) {
            bool suc = hist.makeBoardMoveTolerant(board, sgfHist.moveHistory[i].loc, sgfHist.moveHistory[i].pla);
            if(!suc)
              return;
          }

          auto parseCommand = [&comments,&board](const char* commandName, double& ret) {
            if(comments.find(commandName) != string::npos) {
              double bonus;
              try {
                vector<string> nextWords = Global::split(Global::trim(comments.substr(comments.find(commandName)+std::strlen(commandName))));
                if(nextWords.size() <= 0)
                  throw StringError("Could not parse " + string(commandName) + " value");
                bonus = Global::stringToDouble(nextWords[0]);
              }
              catch(const StringError& e) {
                cerr << board << endl;
                throw e;
              }
              ret = bonus;
              return true;
            }
            return false;
          };

          double ret = 0.0;
          BookHash hashRet;
          int symmetryToAlignRet;
          vector<int> symmetriesRet;
          if(parseCommand("BONUS",ret)) {
            if(!std::isfinite(ret) || ret < -10000 || ret > 10000)
              throw StringError("Invalid BONUS: " + Global::doubleToString(ret));
            for(int bookVersion = 1; bookVersion <= Book::LATEST_BOOK_VERSION; bookVersion++) {
              BookHash::getHashAndSymmetry(hist, repBound, hashRet, symmetryToAlignRet, symmetriesRet, bookVersion);
              if(bonusByHash.find(hashRet) != bonusByHash.end())
                bonusByHash[hashRet] = std::max(bonusByHash[hashRet], ret * bonusFileScale);
              else
                bonusByHash[hashRet] = ret * bonusFileScale;
              logger.write("Adding bonus " + Global::doubleToString(ret * bonusFileScale) + " to hash " + hashRet.toString());
            }
          }

          if(parseCommand("EXPAND",ret)) {
            if(!std::isfinite(ret) || ret < 0 || ret > 10000)
              throw StringError("Invalid EXPAND: " + Global::doubleToString(ret));
            for(int bookVersion = 1; bookVersion <= Book::LATEST_BOOK_VERSION; bookVersion++) {
              BookHash::getHashAndSymmetry(hist, repBound, hashRet, symmetryToAlignRet, symmetriesRet, bookVersion);
              if(expandBonusByHash.find(hashRet) != expandBonusByHash.end())
                expandBonusByHash[hashRet] = std::max(expandBonusByHash[hashRet], ret * bonusFileScale);
              else
                expandBonusByHash[hashRet] = ret * bonusFileScale;
              logger.write("Adding expand bonus " + Global::doubleToString(ret * bonusFileScale) + " to hash " + hashRet.toString());
            }
          }

          if(parseCommand("VISITS",ret)) {
            if(!std::isfinite(ret) || ret < 0)
              throw StringError("Invalid VISITS: " + Global::doubleToString(ret));
            for(int bookVersion = 1; bookVersion <= Book::LATEST_BOOK_VERSION; bookVersion++) {
              BookHash::getHashAndSymmetry(hist, repBound, hashRet, symmetryToAlignRet, symmetriesRet, bookVersion);
              if(visitsRequiredByHash.find(hashRet) != visitsRequiredByHash.end())
                visitsRequiredByHash[hashRet] = std::max(visitsRequiredByHash[hashRet], ret * bonusFileScale);
              else
                visitsRequiredByHash[hashRet] = ret * bonusFileScale;
              logger.write("Adding required visits " + Global::doubleToString(ret * bonusFileScale) + " to hash " + hashRet.toString());
            }
          }

          if(parseCommand("BRANCH",ret)) {
            if(!std::isfinite(ret) || ret < 0 || ret > 200)
              throw StringError("Invalid BRANCH: " + Global::doubleToString(ret));
            for(int bookVersion = 1; bookVersion <= Book::LATEST_BOOK_VERSION; bookVersion++) {
              BookHash::getHashAndSymmetry(hist, repBound, hashRet, symmetryToAlignRet, symmetriesRet, bookVersion);
              if(branchRequiredByHash.find(hashRet) != branchRequiredByHash.end())
                branchRequiredByHash[hashRet] = std::max(branchRequiredByHash[hashRet], (int)ret);
              else
                branchRequiredByHash[hashRet] = (int)ret;
              logger.write("Adding required branching factor " + Global::intToString((int)ret) + " to hash " + hashRet.toString());
            }
          }

        }
      },
      &logger
    );

    XYSize xySize = sgf->getXYSize();
    if(boardSizeX != xySize.x || boardSizeY != xySize.y)
      throw StringError("Board size in config does not match the board size of the bonus file");
    vector<Move> placements;
    sgf->getPlacements(placements,boardSizeX,boardSizeY);
    bool suc = bonusInitialBoard.setStonesFailIfNoLibs(placements);
    if(!suc)
      throw StringError("Invalid placements in sgf");
    bonusInitialPla = sgf->getFirstPlayerColor();
  }
}

//Throws if the config's board size, repBound, or rules do not match the book, or if a bonus sgf was given and its
//initial position does not match the book's. Bonus hashes include these, so with a mismatch no bonus would apply.
static void checkBookMatchesConfig(
  const Book* book,
  int boardSizeX,
  int boardSizeY,
  int repBound,
  const Rules& rules,
  bool hasBonusSgf,
  const Board& bonusInitialBoard,
  Player bonusInitialPla
) {
  const BoardHistory bookHist = book->getInitialHist();
  const Board& bookBoard = bookHist.getRecentBoard(0);
  if(boardSizeX != bookBoard.x_size || boardSizeY != bookBoard.y_size)
    throw StringError(
      "Book parameters do not match: board size is " + Global::intToString(boardSizeX) + "x" + Global::intToString(boardSizeY) +
      " in this config but " + Global::intToString(bookBoard.x_size) + "x" + Global::intToString(bookBoard.y_size) + " in the book"
    );
  if(repBound != book->repBound)
    throw StringError(
      "Book parameters do not match: repBound is " + Global::intToString(repBound) + " in this config but " +
      Global::intToString(book->repBound) + " in the book"
    );
  if(rules != book->getInitialHist().rules)
    throw StringError(
      "Book parameters do not match: rules are " + rules.toJsonString() + " in this config but " +
      book->getInitialHist().rules.toJsonString() + " in the book"
    );
  if(hasBonusSgf) {
    if(!bonusInitialBoard.isEqualForTesting(book->getInitialHist().getRecentBoard(0), false, false))
      throw StringError(
        "Book initial board and initial board in bonus sgf file do not match\n" +
        Board::toStringSimple(book->getInitialHist().getRecentBoard(0)) + "\n" +
        Board::toStringSimple(bonusInitialBoard)
      );
    if(bonusInitialPla != book->initialPla)
      throw StringError(
        "Book initial player and initial player in bonus sgf file do not match\n" +
        PlayerIO::playerToString(book->initialPla) + " book \n" +
        PlayerIO::playerToString(bonusInitialPla) + " bonus"
      );
  }
}

int MainCmds::genbook(const vector<string>& args) {
  Board::initHash();
  ScoreValue::initTables();

  ConfigParser cfg;
  vector<string> overrideConfigArgs;
  string modelFile;
  string humanModelFile;
  string htmlDir;
  string bookFile;
  string traceBookFile;
  string traceSgfFile;
  string logFile;
  std::vector<string> bonusFiles;
  std::vector<string> hashBonusFiles;
  int numIterations;
  int saveEveryIterations;
  double traceBookMinVisits;
  bool allowChangingBookParams;
  bool htmlDevMode;
  double htmlMinVisits;
  int numBookThreads;
  string reevalOutDir;
  int64_t reevalChunkSize;
  int64_t reevalChunkStart;
  int64_t reevalChunkEnd;
  int reevalPriorNumSearchThreads;
  bool anyReevalSubOptionSet;

  try {
    KataGoCommandLine cmd("Generate opening book");
    cmd.addConfigFileArg("","",true);
    cmd.addModelFileArg();
    cmd.addHumanModelFileArg();
    cmd.addOverrideConfigArg();

    TCLAP::ValueArg<string> htmlDirArg("","html-dir","HTML directory to export to, at the end of -num-iters",false,string(),"DIR");
    TCLAP::ValueArg<string> bookFileArg("","book-file","Book file to write to or continue expanding",true,string(),"FILE");
    TCLAP::ValueArg<string> traceBookFileArg("","trace-book-file","Other book file we should copy all the lines from",false,string(),"FILE");
    TCLAP::ValueArg<string> traceSgfFileArg("","trace-sgf-file","Other sgf file we should copy all the lines from",false,string(),"FILE");
    TCLAP::ValueArg<string> logFileArg("","log-file","Log file to write to",true,string(),"DIR");
    TCLAP::MultiArg<string> bonusFileArg("","bonus-file","SGF of bonuses marked",false,"DIR");
    TCLAP::MultiArg<string> hashBonusFileArg("","hash-bonus-file","File of bookhashes and bonuses, one hash per line",false,"DIR");
    TCLAP::ValueArg<int> numIterationsArg("","num-iters","Number of iterations to expand book",true,0,"N");
    TCLAP::ValueArg<int> saveEveryIterationsArg("","save-every","Number of iterations per save to book file, required if -num-iters is greater than 0",false,0,"N");
    TCLAP::ValueArg<double> traceBookMinVisitsArg("","trace-book-min-visits","Require >= this many visits for copying from traceBookFile",false,0.0,"N");
    TCLAP::SwitchArg allowChangingBookParamsArg("","allow-changing-book-params","Allow changing book params");
    TCLAP::SwitchArg htmlDevModeArg("","html-dev-mode","Denser debug output for html");
    TCLAP::ValueArg<double> htmlMinVisitsArg("","html-min-visits","Require >= this many visits to export a position to html",false,0.0,"N");
    TCLAP::ValueArg<int> numBookThreadsArg("","num-book-threads","Use this many threads to parallelize book operations",false,1,"N");
    TCLAP::ValueArg<string> reevalOutDirArg(
      "","reeval-out-dir",
      "Instead of expanding the book, redo with the given model the search of every existing node over the moves not "
      "in the book, the same search that genbook runs when it updates a node (maxVisitsForLeaves visits, or for a leaf "
      "whose values came from a larger search at its parent, as many visits as it has, up to maxVisits; see "
      "-reeval-prior-num-search-threads), and the raw policy of each book move. Results are written in chunks to "
      "this directory, and an interrupted run resumes by skipping completed chunks. The book file is not modified. "
      "Apply the results with the mergebookreeval command. Requires -num-iters 0 and -reeval-prior-num-search-threads.",
      false,string(),"DIR"
    );
    TCLAP::ValueArg<int64_t> reevalChunkSizeArg("","reeval-chunk-size","Number of nodes per chunk for -reeval-out-dir (default 10000)",false,10000,"N");
    TCLAP::ValueArg<int64_t> reevalChunkStartArg("","reeval-chunk-start","First chunk index to process for -reeval-out-dir (default 0)",false,0,"N");
    TCLAP::ValueArg<int64_t> reevalChunkEndArg("","reeval-chunk-end","One past the last chunk index to process for -reeval-out-dir (default: all chunks)",false,-1,"N");
    TCLAP::ValueArg<int> reevalPriorNumSearchThreadsArg(
      "","reeval-prior-num-search-threads",
      "Required with -reeval-out-dir: numSearchThreads of the searches that produced the book's stored values. A search "
      "stopped at a visit limit ends with up to this many minus 1 extra visits from the other threads, so that many are "
      "subtracted from a leaf's stored visits when setting its visit limit. Then only leaves whose values came from a "
      "larger search at their parent get more than maxVisitsForLeaves.",
      false,0,"N"
    );
    cmd.add(htmlDirArg);
    cmd.add(bookFileArg);
    cmd.add(traceBookFileArg);
    cmd.add(traceSgfFileArg);
    cmd.add(logFileArg);
    cmd.add(bonusFileArg);
    cmd.add(hashBonusFileArg);
    cmd.add(numIterationsArg);
    cmd.add(saveEveryIterationsArg);
    cmd.add(traceBookMinVisitsArg);
    cmd.add(allowChangingBookParamsArg);
    cmd.add(htmlDevModeArg);
    cmd.add(htmlMinVisitsArg);
    cmd.add(numBookThreadsArg);
    cmd.add(reevalOutDirArg);
    cmd.add(reevalChunkSizeArg);
    cmd.add(reevalChunkStartArg);
    cmd.add(reevalChunkEndArg);
    cmd.add(reevalPriorNumSearchThreadsArg);

    cmd.parseArgs(args);

    cmd.getConfig(cfg);
    overrideConfigArgs = cmd.getOverrideConfigArgs();
    modelFile = cmd.getModelFile();
    humanModelFile = cmd.getHumanModelFile();
    htmlDir = htmlDirArg.getValue();
    bookFile = bookFileArg.getValue();
    traceBookFile = traceBookFileArg.getValue();
    traceSgfFile = traceSgfFileArg.getValue();
    logFile = logFileArg.getValue();
    bonusFiles = bonusFileArg.getValue();
    hashBonusFiles = hashBonusFileArg.getValue();
    numIterations = numIterationsArg.getValue();
    saveEveryIterations = saveEveryIterationsArg.getValue();
    traceBookMinVisits = traceBookMinVisitsArg.getValue();
    allowChangingBookParams = allowChangingBookParamsArg.getValue();
    htmlDevMode = htmlDevModeArg.getValue();
    htmlMinVisits = htmlMinVisitsArg.getValue();
    numBookThreads = numBookThreadsArg.getValue();
    reevalOutDir = reevalOutDirArg.getValue();
    reevalChunkSize = reevalChunkSizeArg.getValue();
    reevalChunkStart = reevalChunkStartArg.getValue();
    reevalChunkEnd = reevalChunkEndArg.getValue();
    reevalPriorNumSearchThreads = reevalPriorNumSearchThreadsArg.getValue();
    anyReevalSubOptionSet =
      reevalChunkSizeArg.isSet() || reevalChunkStartArg.isSet() || reevalChunkEndArg.isSet() || reevalPriorNumSearchThreadsArg.isSet();
  }
  catch (TCLAP::ArgException &e) {
    cerr << "Error: " << e.error() << " for argument " << e.argId() << endl;
    return 1;
  }
  if(numIterations < 0) {
    cerr << "Error: -num-iters must be at least 0" << endl;
    return 1;
  }
  if(numIterations > 0 && saveEveryIterations < 1) {
    cerr << "Error: -save-every must be at least 1 when -num-iters is greater than 0" << endl;
    return 1;
  }
  if(reevalOutDir == "" && anyReevalSubOptionSet) {
    cerr << "Error: -reeval-chunk-size, -reeval-chunk-start, -reeval-chunk-end and -reeval-prior-num-search-threads require -reeval-out-dir" << endl;
    return 1;
  }
  if(reevalOutDir != "") {
    if(!FileUtils::exists(bookFile)) {
      cerr << "Error: -reeval-out-dir requires an existing book, but " << bookFile << " does not exist" << endl;
      return 1;
    }
    if(numIterations != 0) {
      cerr << "Error: -reeval-out-dir requires -num-iters 0" << endl;
      return 1;
    }
    if(traceBookFile != "" || traceSgfFile != "" || htmlDir != "") {
      cerr << "Error: -reeval-out-dir cannot be combined with -trace-book-file, -trace-sgf-file or -html-dir" << endl;
      return 1;
    }
    if(reevalChunkSize < 1 || reevalChunkStart < 0) {
      cerr << "Error: -reeval-chunk-size must be positive and -reeval-chunk-start nonnegative" << endl;
      return 1;
    }
    if(reevalPriorNumSearchThreads < 1) {
      cerr << "Error: -reeval-out-dir requires -reeval-prior-num-search-threads, at least 1" << endl;
      return 1;
    }
  }

  Rand rand;
  const bool logToStdoutDefault = true;
  Logger logger(&cfg, logToStdoutDefault);
  logger.addFile(logFile);
  KataGoCommandLine::logCommandLine(logger, args);

  const bool loadKomiFromCfg = true;
  Rules rules = Setup::loadSingleRules(cfg,loadKomiFromCfg);

  const bool hasHumanModel = humanModelFile != "";
  //Not const - the history mode params are forced below to match the book.
  SearchParams params = Setup::loadSingleParams(cfg,Setup::SETUP_FOR_GTP,hasHumanModel);

  const int boardSizeX = cfg.getInt("boardSizeX",2,Board::MAX_LEN);
  const int boardSizeY = cfg.getInt("boardSizeY",2,Board::MAX_LEN);
  const int repBound = cfg.getInt("repBound",3,1000);

  const double bonusFileScale = cfg.contains("bonusFileScale") ? cfg.getDouble("bonusFileScale",0.0,1000000.0) : 1.0;

  const double randomizeParamsStdev = cfg.contains("randomizeParamsStdev") ? cfg.getDouble("randomizeParamsStdev",0.0,2.0) : 0.0;

  const bool logSearchInfo = cfg.getBool("logSearchInfo");
  const string rulesLabel = cfg.getString("rulesLabel");
  const string rulesLink = cfg.getString("rulesLink");

  const int64_t minTreeVisitsToRecord =
    cfg.contains("minTreeVisitsToRecord") ? cfg.getInt64("minTreeVisitsToRecord", (int64_t)1, (int64_t)1 << 50) : params.maxVisits;
  const int maxDepthToRecord =
    cfg.contains("maxDepthToRecord") ? cfg.getInt("maxDepthToRecord", 1, 100) : 1;
  const int64_t maxVisitsForLeaves =
    cfg.contains("maxVisitsForLeaves") ? cfg.getInt64("maxVisitsForLeaves", (int64_t)1, (int64_t)1 << 50) : (params.maxVisits+1) / 2;

  BookParams cfgParams = BookParams::loadFromCfg(cfg, params.maxVisits, maxVisitsForLeaves);

  const int numGameThreads = cfg.getInt("numGameThreads",1,1000);
  const int numToExpandPerIteration = cfg.getInt("numToExpandPerIteration",1,10000000);

  std::map<BookHash,double> bonusByHash;
  std::map<BookHash,double> expandBonusByHash;
  std::map<BookHash,double> visitsRequiredByHash;
  std::map<BookHash,int> branchRequiredByHash;
  Board bonusInitialBoard;
  Player bonusInitialPla;
  bonusInitialBoard = Board(boardSizeX,boardSizeY);
  bonusInitialPla = P_BLACK;

  //Bonus sgf files are parsed further below, after the BoardHistoryModes for this run are
  //known, since the book hashes they produce depend on them.
  for(const std::string& hashBonusFile: hashBonusFiles) {
    maybeParseHashBonusFile(
      hashBonusFile,
      bonusFileScale,
      logger,
      bonusByHash,
      expandBonusByHash,
      visitsRequiredByHash,
      branchRequiredByHash
    );
  }

  const double wideRootNoiseBookExplore = cfg.contains("wideRootNoiseBookExplore") ? cfg.getDouble("wideRootNoiseBookExplore",0.0,5.0) : params.wideRootNoise;
  const double cpuctExplorationLogBookExplore = cfg.contains("cpuctExplorationLogBookExplore") ? cfg.getDouble("cpuctExplorationLogBookExplore",0.0,10.0) : params.cpuctExplorationLog;
  NNEvaluator* nnEval;
  NNEvaluator* humanEval = NULL;
  {
    Setup::initializeSession(cfg);
    const int expectedConcurrentEvals = numGameThreads * params.numThreads;
    const bool defaultRequireExactNNLen = true;
    const bool disableFP16 = false;
    const string expectedSha256 = "";
    nnEval = Setup::initializeNNEvaluator(
      modelFile,modelFile,expectedSha256,cfg,logger,rand,expectedConcurrentEvals,
      boardSizeX,boardSizeY,Setup::MaxBatchSizeRequest::fromConcurrency(),defaultRequireExactNNLen,disableFP16,
      Setup::SETUP_FOR_ANALYSIS
    );
    logger.write("Loaded neural net");
    if(humanModelFile != "") {
      humanEval = Setup::initializeNNEvaluator(
        humanModelFile,humanModelFile,expectedSha256,cfg,logger,rand,expectedConcurrentEvals,
        boardSizeX,boardSizeY,Setup::MaxBatchSizeRequest::fromConcurrency(),defaultRequireExactNNLen,disableFP16,
        Setup::SETUP_FOR_ANALYSIS
      );
      logger.write("Loaded human SL net with nnXLen " + Global::intToString(humanEval->getNNXLen()) + " nnYLen " + Global::intToString(humanEval->getNNYLen()));
    }
  }
  NNEvaluator* policyEvaluator = nnEval;
  if(humanEval != NULL)
    policyEvaluator = humanEval;

  //Determine the BoardHistoryModes governing this run. A preexisting book's recorded values
  //take precedence; a new book records the resolution of the config params against the model. All
  //searches, evals, and book hashes in this run are then forced to be consistent with them.
  bool bookFileExists;
  {
    std::ifstream infile;
    bookFileExists = FileUtils::tryOpen(infile,bookFile);
  }
  if(reevalOutDir != "" && !bookFileExists)
    throw StringError("-reeval-out-dir requires an existing book, but could not open " + bookFile);
  const BoardHistoryModes bookHistoryModes =
    bookFileExists ?
    Book::readHistoryModesOfFileHeader(bookFile) :
    Search::resolveHistoryModes(params, nnEval);
  if(Search::resolveHistoryModes(params, nnEval) != bookHistoryModes)
    logger.write(
      "Note: preexisting book was made with alwaysComputePassAliveUnderSuicideRules=" +
      Global::boolToString(bookHistoryModes.alwaysComputePassAliveUnderSuicideRules) +
      " excludeTerritoryAdjacentToAtari=" +
      Global::boolToString(bookHistoryModes.excludeTerritoryAdjacentToAtari) +
      ", forcing those values for all searches in this run"
    );
  params.alwaysComputePassAliveUnderSuicideRules = bookHistoryModes.alwaysComputePassAliveUnderSuicideRules ? enabled_t::True : enabled_t::False;
  params.excludeTerritoryAdjacentToAtari = bookHistoryModes.excludeTerritoryAdjacentToAtari ? enabled_t::True : enabled_t::False;

  //Each bonus file is parsed onto its own board. All of them must start from the same position, which is then
  //checked against the book.
  for(size_t i = 0; i<bonusFiles.size(); i++) {
    Board fileInitialBoard(boardSizeX,boardSizeY);
    Player fileInitialPla = P_BLACK;
    maybeParseBonusFile(
      bonusFiles[i],
      boardSizeX,
      boardSizeY,
      rules,
      repBound,
      bookHistoryModes,
      bonusFileScale,
      logger,
      bonusByHash,
      expandBonusByHash,
      visitsRequiredByHash,
      branchRequiredByHash,
      fileInitialBoard,
      fileInitialPla
    );
    if(i == 0) {
      bonusInitialBoard = fileInitialBoard;
      bonusInitialPla = fileInitialPla;
    }
    else if(!fileInitialBoard.isEqualForTesting(bonusInitialBoard, false, false) || fileInitialPla != bonusInitialPla) {
      throw StringError("Bonus sgf file " + bonusFiles[i] + " starts from a different position than " + bonusFiles[0]);
    }
  }

  vector<Search*> searches;
  for(int i = 0; i<numGameThreads; i++) {
    string searchRandSeed = Global::uint64ToString(rand.nextUInt64());
    searches.push_back(new Search(params, nnEval, &logger, searchRandSeed));
  }

  // Check for unused config keys
  cfg.warnUnusedKeys(cerr,&logger);
  Setup::maybeWarnHumanSLParams(params,nnEval,NULL,cerr,&logger);
  Setup::maybeWarnHumanSLParams(params,humanEval,NULL,cerr,&logger);

  if(htmlDir != "")
    MakeDir::make(htmlDir);

  Book* book;
  if(bookFileExists) {
    book = Book::loadFromFile(bookFile,numBookThreads);
    testAssert(book->historyModes == bookHistoryModes);
    checkBookMatchesConfig(book, boardSizeX, boardSizeY, repBound, rules, bonusFiles.size() > 0, bonusInitialBoard, bonusInitialPla);

    if(reevalOutDir != "") {
      // Re-evaluation redoes each node's own search and the raw policy of its book moves. Those do not use the
      // book's cost parameters, except that the move history leading to each node follows its lowest-cost parent,
      // so the cost parameters may differ from the config and the book keeps its own, which is what was used to
      // choose those parents. The search settings come from the config, so check them against the book's config.
      for(const auto& d: compareBookParams(cfgParams, book->getParams())) {
        if(d.second.first != d.second.second)
          logger.write(
            "Note: book parameter " + d.first + " is " + Global::doubleToString(d.second.second) + " in the book and " +
            Global::doubleToString(d.second.first) + " in this config; keeping the book's value"
          );
      }
      logConfigDifferencesFromBookCfg(cfg, bookFile + ".cfg", bookFile + ".overrides.txt", logger);
    }
    else if(!allowChangingBookParams) {
      for(const auto& d: compareBookParams(cfgParams, book->getParams())) {
        if(d.second.first != d.second.second) {
          string msg =
            "Book parameters do not match: " + d.first + " is " + Global::doubleToString(d.second.first) +
            " in this config but " + Global::doubleToString(d.second.second) + " in the book. " +
            "Use -allow-changing-book-params to replace the book's parameters with the config's.";
          if(d.first == "visitsScale" || d.first == "visitsScaleLeaves")
            msg += " If not set in the config, visitsScale defaults to (maxVisits+1)/2 and visitsScaleLeaves to maxVisitsForLeaves.";
          throw StringError(msg);
        }
      }
    }
    else {
      book->setParams(cfgParams);
    }
    logger.write("Loaded preexisting book with " + Global::uint64ToString(book->size()) + " nodes from " + bookFile);
    logger.write("Book version = " + Global::intToString(book->bookVersion));
  }
  else {
    {
      ostringstream bout;
      Board::printBoard(bout, bonusInitialBoard, Board::NULL_LOC, NULL);
      logger.write("Initializing new book with starting position:\n" + bout.str());
    }
    book = new Book(
      Book::LATEST_BOOK_VERSION,
      bonusInitialBoard,
      rules,
      bonusInitialPla,
      repBound,
      bookHistoryModes,
      cfgParams
    );
    logger.write("Creating new book at " + bookFile);
    book->saveToFile(bookFile);
    ofstream out;
    FileUtils::open(out,bookFile + ".cfg");
    out << cfg.getContents() << endl;
    out.close();
    KataGoCommandLine::writeOverrideConfigArgsFile(bookFile + ".overrides.txt", overrideConfigArgs);
  }

  if(traceBookFile.size() > 0 && traceSgfFile.size() > 0)
    throw StringError("Cannot trace book and sgf at the same time");

  MutexPool mutexPool(1 << 17);

  Book* traceBook = NULL;
  if(traceBookFile.size() > 0) {
    if(numIterations > 0)
      throw StringError("Cannot specify iterations and trace book at the same time");
    traceBook = Book::loadFromFile(traceBookFile);
    traceBook->recomputeEverythingMultiThreaded(mutexPool, numBookThreads);
    logger.write("Loaded trace book with " + Global::uint64ToString(traceBook->size()) + " nodes from " + traceBookFile);
    logger.write("traceBookMinVisits = " + Global::doubleToString(traceBookMinVisits));
  }

  book->setBonusByHash(bonusByHash);
  book->setExpandBonusByHash(expandBonusByHash);
  book->setVisitsRequiredByHash(visitsRequiredByHash);
  book->setBranchRequiredByHash(branchRequiredByHash);
  book->recomputeEverythingMultiThreaded(mutexPool, numBookThreads);

  if(!std::atomic_is_lock_free(&shouldStop))
    throw StringError("shouldStop is not lock free, signal-quitting mechanism for terminating matches will NOT work!");
  std::signal(SIGINT, signalHandler);
  std::signal(SIGTERM, signalHandler);

  const PrintTreeOptions options;
  const Player perspective = P_WHITE;

  // ClockTimer timer;
  std::mutex bookMutex;

  // Avoid all moves that are currently in the book on this node,
  // unless allowReExpansion is true and this node qualifies for the visit threshold for allowReExpansion and
  // to re-search already searched moves freshly.
  // Mark avoidMoveUntilByLoc to be passed to search so that we only search new stuff.
  auto findNewMovesAlreadyLocked = [&](
    const BoardHistory& hist,
    ConstSymBookNode constNode,
    bool allowReExpansion,
    std::vector<int>& avoidMoveUntilByLoc,
    bool& isReExpansion
  ) {
    avoidMoveUntilByLoc = std::vector<int>(Board::MAX_ARR_SIZE,0);
    isReExpansion = allowReExpansion && constNode.canReExpand() && constNode.recursiveValues().visits <= book->getParams().maxVisitsForReExpansion;
    Player pla = hist.presumedNextMovePla;
    const Board& board = hist.getRecentBoard(0);
    bool hasAtLeastOneLegalNewMove = false;
    for(Loc moveLoc = 0; moveLoc < Board::MAX_ARR_SIZE; moveLoc++) {
      if(hist.isLegal(board,moveLoc,pla)) {
        if(!isReExpansion && constNode.isMoveInBook(moveLoc))
          avoidMoveUntilByLoc[moveLoc] = 1;
        else
          hasAtLeastOneLegalNewMove = true;
      }
    }
    return hasAtLeastOneLegalNewMove;
  };

  auto setParamsAndAvoidMoves = [&](Search* search, SearchParams thisParams, const std::vector<int>& avoidMoveUntilByLoc) {
    thisParams.enableMorePassingHacks = false;
    search->setParams(thisParams);
    search->setAvoidMoveUntilByLoc(avoidMoveUntilByLoc, avoidMoveUntilByLoc);
    search->setAvoidMoveUntilRescaleRoot(true);
  };

  auto setNodeThisValuesNoMoves = [&](SymBookNode node) {
    std::lock_guard<std::mutex> lock(bookMutex);
    BookValues& nodeValues = node.thisValuesNotInBook();
    if(node.pla() == P_WHITE) {
      nodeValues.winLossValue = -1e20;
      nodeValues.scoreMean = -1e20;
      nodeValues.sharpScoreMeanRaw = -1e20;
      nodeValues.sharpScoreMeanClamped = -1e20;
    }
    else {
      nodeValues.winLossValue = 1e20;
      nodeValues.scoreMean = 1e20;
      nodeValues.sharpScoreMeanRaw = 1e20;
      nodeValues.sharpScoreMeanClamped = 1e20;
    }
    nodeValues.winLossError = 0.0;
    nodeValues.scoreError = 0.0;
    nodeValues.scoreStdev = 0.0;
    nodeValues.maxPolicy = 0.0;
    nodeValues.weight = 0.0;
    nodeValues.visits = 0.0;

    node.canExpand() = false;
  };

  auto setNodeThisValuesTerminal = [&](SymBookNode node, const BoardHistory& hist) {
    testAssert(hist.isGameFinished);

    std::lock_guard<std::mutex> lock(bookMutex);
    BookValues& nodeValues = node.thisValuesNotInBook();
    if(hist.isNoResult) {
      nodeValues.winLossValue = 0.0;
      nodeValues.scoreMean = 0.0;
      nodeValues.sharpScoreMeanRaw = 0.0;
      nodeValues.sharpScoreMeanClamped = 0.0;
    }
    else {
      if(hist.winner == P_WHITE) {
        testAssert(hist.finalWhiteMinusBlackScore > 0.0);
        nodeValues.winLossValue = 1.0;
      }
      else if(hist.winner == P_BLACK) {
        testAssert(hist.finalWhiteMinusBlackScore < 0.0);
        nodeValues.winLossValue = -1.0;
      }
      else {
        testAssert(hist.finalWhiteMinusBlackScore == 0.0);
        nodeValues.winLossValue = 0.0;
      }
      nodeValues.scoreMean = hist.finalWhiteMinusBlackScore;
      nodeValues.sharpScoreMeanRaw = hist.finalWhiteMinusBlackScore;
      nodeValues.sharpScoreMeanClamped = hist.finalWhiteMinusBlackScore;
    }

    nodeValues.winLossError = 0.0;
    nodeValues.scoreError = 0.0;
    nodeValues.scoreStdev = 0.0;
    nodeValues.maxPolicy = 1.0;
    double visits = maxVisitsForLeaves;
    nodeValues.weight = visits;
    nodeValues.visits = visits;

    node.canExpand() = false;
  };

  auto setNodeThisValuesFromFinishedSearch = [&](
    SymBookNode node,
    Search* search,
    const SearchNode* searchNode,
    const Board& board,
    const BoardHistory& hist,
    const std::vector<int>& avoidMoveUntilByLoc
  ) {
    // Get root values
    ReportedSearchValues remainingSearchValues;
    bool getSuc = search->getPrunedNodeValues(searchNode,remainingSearchValues);
    // Something is bad if this is false, since we should be searching with positive visits
    // or otherwise this searchNode must be a terminal node with visits from a deeper search.
    testAssert(getSuc);

    double sharpScore = 0.0;
    // cout << "Calling sharpscore " << timer.getSeconds() << endl;
    getSuc = search->getSharpScore(searchNode,sharpScore);
    // cout << "Done sharpscore " << timer.getSeconds() << endl;
    testAssert(getSuc);

    // cout << "Calling shallowAvg " << timer.getSeconds() << endl;
    std::pair<double,double> errors = search->getShallowAverageShorttermWLAndScoreError(searchNode);
    // cout << "Done shallowAvg " << timer.getSeconds() << endl;

    // Use full symmetry for the policy for nodes we record for the book
    bool includeOwnerMap = false;
    // cout << "Calling full nn " << timer.getSeconds() << endl;
    std::shared_ptr<NNOutput> fullSymNNOutput = PlayUtils::getFullSymmetryNNOutput(board, hist, node.pla(), includeOwnerMap, &params.humanSLProfile, policyEvaluator);
    float policyProbs[NNPos::MAX_NN_POLICY_SIZE];
    std::copy(fullSymNNOutput->policyProbs, fullSymNNOutput->policyProbs+NNPos::MAX_NN_POLICY_SIZE, policyProbs);
    // cout << "Done full nn " << timer.getSeconds() << endl;

    // Zero out all the policies for moves we already have, we want the max *remaining* policy
    if(avoidMoveUntilByLoc.size() > 0) {
      testAssert(avoidMoveUntilByLoc.size() == Board::MAX_ARR_SIZE);
      for(Loc loc = 0; loc<Board::MAX_ARR_SIZE; loc++) {
        if(avoidMoveUntilByLoc[loc] > 0) {
          int pos = search->getPos(loc);
          testAssert(pos >= 0 && pos < NNPos::MAX_NN_POLICY_SIZE);
          policyProbs[pos] = -1;
        }
      }
    }
    double maxPolicy = getMaxPolicy(policyProbs);
    testAssert(maxPolicy >= 0.0);

    // LOCK BOOK AND UPDATE -------------------------------------------------------
    std::lock_guard<std::mutex> lock(bookMutex);

    // Record those values to the book
    BookValues& nodeValues = node.thisValuesNotInBook();
    nodeValues.winLossValue = remainingSearchValues.winLossValue;
    nodeValues.scoreMean = remainingSearchValues.expectedScore;
    nodeValues.sharpScoreMeanRaw = sharpScore;
    nodeValues.sharpScoreMeanClamped = sharpScore;
    nodeValues.winLossError = errors.first;
    nodeValues.scoreError = errors.second;
    nodeValues.scoreStdev = remainingSearchValues.expectedScoreStdev;

    nodeValues.maxPolicy = maxPolicy;
    nodeValues.weight = remainingSearchValues.weight;
    nodeValues.visits = (double)remainingSearchValues.visits;
  };


  // Perform a short search and update thisValuesNotInBook for a node. The search uses at most maxVisitsCap visits
  // (and at most maxVisits). This is maxVisitsForLeaves, except for leaves whose earlier values came from a larger
  // search, which get as many visits as that search gave them.
  auto searchAndUpdateNodeThisValues = [&](Search* search, SymBookNode node, int64_t maxVisitsCap) {
    ConstSymBookNode constNode(node);
    BoardHistory hist;
    std::vector<int> symmetries;
    {
      std::lock_guard<std::mutex> lock(bookMutex);
      std::vector<Loc> moveHistory;
      bool suc = node.getBoardHistoryReachingHere(hist,moveHistory);
      if(!suc) {
        logger.write("WARNING: Failed to get board history reaching node when trying to export to trace book, probably there is some bug");
        logger.write("or else some hash collision or something else is wrong.");
        logger.write("BookHash of node unable to expand: " + node.hash().toString());
        throw StringError("Terminating since there's not a good way to put the book back into a good state with this node unupdated");
      }
      symmetries = constNode.getSymmetries();
    }

    Player pla = hist.presumedNextMovePla;
    const Board& board = hist.getRecentBoard(0);
    search->setPosition(pla,board,hist);
    search->setRootSymmetryPruningOnly(symmetries);

    // Directly set the values for a terminal position
    if(hist.isGameFinished) {
      setNodeThisValuesTerminal(node,hist);
      return;
    }

    std::vector<int> avoidMoveUntilByLoc;
    bool foundNewMoves;
    {
      const bool allowReExpansion = false;
      bool isReExpansion;
      std::lock_guard<std::mutex> lock(bookMutex);
      foundNewMoves = findNewMovesAlreadyLocked(hist,constNode,allowReExpansion,avoidMoveUntilByLoc,isReExpansion);
    }

    if(!foundNewMoves) {
      setNodeThisValuesNoMoves(node);
    }
    else {
      {
        SearchParams thisParams = params;
        thisParams.maxVisits = std::min(params.maxVisits, maxVisitsCap);
        setParamsAndAvoidMoves(search,thisParams,avoidMoveUntilByLoc);
        // cout << "Search and update" << timer.getSeconds() << endl;
        search->runWholeSearch(search->rootPla);
        // cout << "Search and update done" << timer.getSeconds() << endl;
      }

      if(logSearchInfo) {
        std::lock_guard<std::mutex> lock(bookMutex);
        logger.write("Quick search on remaining moves");
        ostringstream out;
        search->printTree(out, search->rootNode, options, perspective);
        logger.write(out.str());
      }

      // Stick all the new values into the book node
      setNodeThisValuesFromFinishedSearch(node, search, search->getRootNode(), search->getRootBoard(), search->getRootHist(), avoidMoveUntilByLoc);
    }
  };

  auto addVariationToBookWithoutUpdate = [&](int gameThreadIdx, const BoardHistory& targetHist, std::set<BookHash>& nodesHashesToUpdate) {
    std::unique_lock<std::mutex> lock(bookMutex);

    Search* search = searches[gameThreadIdx];
    SymBookNode node = book->getRoot();
    BoardHistory hist = book->getInitialHist();
    Player pla = hist.presumedNextMovePla;
    Board board = hist.getRecentBoard(0);
    search->setPosition(pla,board,hist);

    // Run some basic error checking
    if(
      targetHist.initialBoard.pos_hash != board.pos_hash ||
      targetHist.initialBoard.ko_loc != board.ko_loc ||
      targetHist.initialPla != pla ||
      targetHist.initialEncorePhase != hist.initialEncorePhase
    ) {
      throw StringError("Target board history to add to book doesn't start from the same position");
    }
    testAssert(hist.moveHistory.size() == 0);

    for(auto& move: targetHist.moveHistory) {
      // Make sure we don't walk off the edge under this ruleset.
      if(hist.isGameFinished || hist.isPastNormalPhaseEnd) {
        logger.write("Skipping trace variation at this book hash " + node.hash().toString() + " since game over");
        node.canExpand() = false;
        break;
      }

      Loc moveLoc = move.loc;
      Player movePla = move.pla;
      if(movePla != pla)
        throw StringError("Target board history to add player got out of sync");
      if(movePla != node.pla())
        throw StringError("Target board history to add player got out of sync with node");
      if(movePla != hist.presumedNextMovePla)
        throw StringError("Target board history to add player got out of sync with hist");

      // Illegal move, possibly due to rules mismatch between the books. In that case, we just stop where we are.
      if(!hist.isLegal(board,moveLoc,movePla)) {
        logger.write("Skipping trace variation at this book hash " + node.hash().toString() + " since illegal");
        break;
      }

      if(!node.isMoveInBook(moveLoc)) {
        // If this node in this book or under this ruleset is nonexpandable, then although we can
        // follow existing moves, we can't add any moves.
        if(!node.canExpand()) {
          logger.write("Skipping trace variation at this book hash " + node.hash().toString() + " since nonexpandable");
          break;
        }

        // UNLOCK for performing expensive symmetry computations
        lock.unlock();

        // To avoid oddities in positions where the rules mismatch, expand every move with a noticeably higher raw policy
        // Average all 8 symmetries
        const bool includeOwnerMap = false;
        std::shared_ptr<NNOutput> result = PlayUtils::getFullSymmetryNNOutput(board, hist, pla, includeOwnerMap, &params.humanSLProfile, policyEvaluator);
        const float* policyProbs = result->policyProbs;
        float moveLocPolicy = policyProbs[search->getPos(moveLoc)];
        testAssert(moveLocPolicy >= 0);
        vector<std::pair<Loc,float>> extraMoveLocsToExpand;
        for(int pos = 0; pos<NNPos::MAX_NN_POLICY_SIZE; pos++) {
          Loc loc = NNPos::posToLoc(pos, board.x_size, board.y_size, result->nnXLen, result->nnYLen);
          if(loc == Board::NULL_LOC || loc == moveLoc)
            continue;
          if(policyProbs[pos] > 0.0 && policyProbs[pos] > 1.5 * moveLocPolicy + 0.05f)
            extraMoveLocsToExpand.emplace_back(loc,policyProbs[pos]);
        }
        std::sort(
          extraMoveLocsToExpand.begin(),
          extraMoveLocsToExpand.end(),
          [](const std::pair<Loc,float>& p0, const std::pair<Loc,float>& p1) {
            return p0.second > p1.second;
          }
        );

        // LOCK for going back to modifying the book and other shared state
        lock.lock();

        // We're adding moves to this node, so it needs update
        nodesHashesToUpdate.insert(node.hash());

        {
          // Possibly another thread added it, so we need to check again.
          if(!node.isMoveInBook(moveLoc)) {
            Board boardCopy = board;
            BoardHistory histCopy = hist;
            bool childIsTransposing;
            SymBookNode child = node.playAndAddMove(boardCopy,histCopy,moveLoc,moveLocPolicy,childIsTransposing);
            if(!child.isNull() && !childIsTransposing)
              nodesHashesToUpdate.insert(child.hash());
          }
        }
        for(std::pair<Loc,float>& extraMoveLocToExpand: extraMoveLocsToExpand) {
          // Possibly we added it via symmetry, or maybe even another thread, so we need to check again.
          if(!node.isMoveInBook(extraMoveLocToExpand.first)) {
            Board boardCopy = board;
            BoardHistory histCopy = hist;
            bool childIsTransposing;
            SymBookNode child = node.playAndAddMove(boardCopy,histCopy,extraMoveLocToExpand.first,extraMoveLocToExpand.second,childIsTransposing);
            if(!child.isNull() && !childIsTransposing)
              nodesHashesToUpdate.insert(child.hash());
          }
        }
      }

      testAssert(node.isMoveInBook(moveLoc));
      node = node.playMove(board,hist,moveLoc);
      testAssert(!node.isNull());
      pla = getOpp(pla);
    }
  };

  // Returns true if any child was added directly to this node (doesn't count recursive stuff).
  // A child whose values are taken from its subtree of this search is also added to nodesHashesToSearch, and its
  // subtree visit count recorded in subtreeVisitsByHash. The subtree was searched with the book exploration
  // settings and not as a root, so if the child is still a leaf afterwards, it is re-searched normally with that
  // many visits (at least maxVisitsForLeaves).
  std::function<bool(
    Search*, const SearchNode*, SymBookNode,
    const Board&, const BoardHistory&, int,
    std::set<BookHash>&, std::map<BookHash,int64_t>&, std::set<BookHash>&,
    std::set<const SearchNode*>&
  )> expandFromSearchResultRecursively;
  expandFromSearchResultRecursively = [&](
    Search* search, const SearchNode* searchNode, SymBookNode node,
    const Board& board, const BoardHistory& hist, int maxDepth,
    std::set<BookHash>& nodesHashesToSearch, std::map<BookHash,int64_t>& subtreeVisitsByHash,
    std::set<BookHash>& nodesHashesToUpdate,
    std::set<const SearchNode*>& searchNodesRecursedOn
  ) {
    auto recordSubtreeValuesUsed = [&](SymBookNode child, int64_t childSearchVisits) {
      nodesHashesToSearch.insert(child.hash());
      int64_t& visits = subtreeVisitsByHash[child.hash()];
      visits = std::max(visits, childSearchVisits);
    };
    // cout << "Entering expandFromSearchResultRecursively " << timer.getSeconds() << endl;

    if(maxDepth <= 0)
      return false;
    // Quit out immediately when handling transpositions in graph search
    if(searchNodesRecursedOn.find(searchNode) != searchNodesRecursedOn.end())
      return false;
    searchNodesRecursedOn.insert(searchNode);

    testAssert(searchNode != NULL);
    testAssert(searchNode->nextPla == node.pla());

    vector<Loc> locs;
    vector<double> playSelectionValues;
    const double scaleMaxToAtLeast = 0.0;
    const bool allowDirectPolicyMoves = false;
    bool suc = search->getPlaySelectionValues(*searchNode, locs, playSelectionValues, NULL, scaleMaxToAtLeast, allowDirectPolicyMoves);
    // Possible if this was a terminal node
    if(!suc)
      return false;

    // Find best move
    double bestValue = playSelectionValues[0];
    int bestIdx = 0;
    for(int i = 1; i<playSelectionValues.size(); i++) {
      if(playSelectionValues[i] > bestValue) {
        bestValue = playSelectionValues[i];
        bestIdx = i;
      }
    }
    Loc bestLoc = locs[bestIdx];

    ConstSearchNodeChildrenReference children = searchNode->getChildren();
    int numChildren = children.iterateAndCountChildren();

    const NNOutput* nnOutput = searchNode->getNNOutput();
    if(numChildren <= 0 || nnOutput == nullptr)
      return false;

    // Use full symmetry for the policy for nodes we record for the book
    bool includeOwnerMap = false;
    std::shared_ptr<NNOutput> fullSymNNOutput = PlayUtils::getFullSymmetryNNOutput(board, hist, node.pla(), includeOwnerMap, &params.humanSLProfile, policyEvaluator);
    const float* policyProbs = fullSymNNOutput->policyProbs;

    bool anyRecursion = false;
    bool anythingAdded = false;
    // cout << "expandFromSearchResultRecursively begin loop over children " << timer.getSeconds() << endl;
    for(int i = 0; i<numChildren; i++) {
      const SearchNode* childSearchNode = children[i].getIfAllocated();
      Loc moveLoc = children[i].getMoveLoc();
      double rawPolicy = policyProbs[search->getPos(moveLoc)];
      int64_t childSearchVisits = childSearchNode->stats.visits.load(std::memory_order_acquire);

      // Add any child nodes that have enough visits or are the best move, if present.
      if(moveLoc == bestLoc || childSearchVisits >= maxVisitsForLeaves) {
        SymBookNode child;
        Board nextBoard = board;
        BoardHistory nextHist = hist;

        {
          std::unique_lock<std::mutex> lock(bookMutex);

          if(node.isMoveInBook(moveLoc)) {
            child = node.follow(moveLoc);
            if(!nextHist.isLegal(nextBoard,moveLoc,node.pla())) {
              logger.write("WARNING: Illegal move " + Location::toString(moveLoc, nextBoard));
              ostringstream debugOut;
              nextHist.printDebugInfo(debugOut,nextBoard);
              logger.write(debugOut.str());
              logger.write("BookHash of parent: " + node.hash().toString());
              logger.write("Marking node as done so we don't try to expand it again, but something is probably wrong.");
              node.canExpand() = false;
            }
            nextHist.makeBoardMoveAssumeLegal(nextBoard,moveLoc,node.pla(),nullptr);
            // Overwrite the child if has no moves yet and we searched it deeper
            if(child.numUniqueMovesInBook() == 0 && child.recursiveValues().visits < childSearchVisits) {
              // No longer need lock here, setNodeThisValuesFromFinishedSearch will lock on its own.
              lock.unlock();
              // Carefully use an empty vector for the avoidMoveUntilByLoc, since the child didn't avoid any moves.
              std::vector<int> childAvoidMoveUntilByLoc;
              setNodeThisValuesFromFinishedSearch(child, search, childSearchNode, nextBoard, nextHist, childAvoidMoveUntilByLoc);
              recordSubtreeValuesUsed(child, childSearchVisits);
            }

            // Top off the child with a new search if as a leaf it doesn't have enough and our search also doesn't have enough.
            if(child.numUniqueMovesInBook() == 0 && child.recursiveValues().visits < maxVisitsForLeaves)
              nodesHashesToSearch.insert(child.hash());
          }
          else {
            // Lock book to add the best child to the book
            bool childIsTransposing;
            {
              testAssert(!node.isMoveInBook(moveLoc));
              child = node.playAndAddMove(nextBoard, nextHist, moveLoc, rawPolicy, childIsTransposing);
              // Somehow child was illegal?
              if(child.isNull()) {
                logger.write("WARNING: Illegal move " + Location::toString(moveLoc, nextBoard));
                ostringstream debugOut;
                nextHist.printDebugInfo(debugOut,nextBoard);
                logger.write(debugOut.str());
                logger.write("BookHash of parent: " + node.hash().toString());
                logger.write("Marking node as done so we don't try to expand it again, but something is probably wrong.");
                node.canExpand() = false;
              }
              nodesHashesToUpdate.insert(child.hash());
              string moveHistoryStr;
              for(size_t j = search->rootHistory.moveHistory.size(); j<nextHist.moveHistory.size(); j++) {
                moveHistoryStr += Location::toString(nextHist.moveHistory[j].loc,board);
                moveHistoryStr += " ";
              }
              logger.write("Adding " + node.hash().toString() + " -> " + child.hash().toString() + " moves " + moveHistoryStr);
              // cout << "Adding " << timer.getSeconds() << endl;
              anythingAdded = true;
            }

            // Stick all the new values into the child node, UNLESS the child already had its own search (i.e. we're just transposing)
            // Unless the child is a leaf and we have more visits than it.
            if(!childIsTransposing || (child.numUniqueMovesInBook() == 0 && child.recursiveValues().visits < childSearchVisits)) {
              // No longer need lock here, setNodeThisValuesFromFinishedSearch will lock on its own.
              lock.unlock();
              // Carefully use an empty vector for the avoidMoveUntilByLoc, since the child didn't avoid any moves.
              std::vector<int> childAvoidMoveUntilByLoc;
              // cout << "Calling setNodeThisValuesFromFinishedSearch " << timer.getSeconds() << endl;
              setNodeThisValuesFromFinishedSearch(child, search, childSearchNode, nextBoard, nextHist, childAvoidMoveUntilByLoc);
              // cout << "Returned from setNodeThisValuesFromFinishedSearch " << timer.getSeconds() << endl;
              recordSubtreeValuesUsed(child, childSearchVisits);
            }

            // Top off the child with a new search if as a leaf it doesn't have enough and our search also doesn't have enough.
            if(child.numUniqueMovesInBook() == 0 && child.recursiveValues().visits < maxVisitsForLeaves)
              nodesHashesToSearch.insert(child.hash());
          }
        } // Release lock

        // Recursively record children with enough visits
        if(maxDepth > 0 && childSearchVisits >= minTreeVisitsToRecord && !nextHist.isGameFinished) {
          anyRecursion = true;
          // cout << "Calling expandFromSearchResultRecursively " << maxDepth << " " << childSearchVisits << " " << timer.getSeconds() << endl;
          expandFromSearchResultRecursively(
            search, childSearchNode, child, nextBoard, nextHist, maxDepth-1,
            nodesHashesToSearch, subtreeVisitsByHash, nodesHashesToUpdate, searchNodesRecursedOn
          );
          // cout << "Returned from expandFromSearchResultRecursively " << maxDepth << " " << childSearchVisits << " " << timer.getSeconds() << endl;
        }
      }
    }

    // This node's values need to be recomputed at the end if it changed or anything under it changed.
    if(anythingAdded || anyRecursion)
      nodesHashesToUpdate.insert(node.hash());

    // This node needs to be searched with its new avoid moves if any move was added to update its thisnodevalues.
    if(anythingAdded)
      nodesHashesToSearch.insert(node.hash());

    return anythingAdded;
  };

  auto expandNode = [&](int gameThreadIdx, SymBookNode node, std::vector<SymBookNode>& newAndChangedNodes) {
    ConstSymBookNode constNode(node);

    BoardHistory hist;
    std::vector<Loc> moveHistory;
    std::vector<int> symmetries;
    std::vector<double> winlossHistory;
    bool suc;
    {
      std::lock_guard<std::mutex> lock(bookMutex);
      suc = constNode.getBoardHistoryReachingHere(hist,moveHistory,winlossHistory);
      symmetries = constNode.getSymmetries();
    }

    if(!suc) {
      std::lock_guard<std::mutex> lock(bookMutex);
      logger.write("WARNING: Failed to get board history reaching node when trying to expand book, probably there is some bug");
      logger.write("or else some hash collision or something else is wrong.");
      logger.write("BookHash of node unable to expand: " + constNode.hash().toString());
      ostringstream movesOut;
      for(Loc move: moveHistory)
        movesOut << Location::toString(move,book->initialBoard) << " ";
      logger.write("Moves:");
      logger.write(movesOut.str());
      logger.write("Marking node as done so we don't try to expand it again, but something is probably wrong.");
      node.canExpand() = false;
      return;
    }

    // Book integrity check, only for later versions since older versions had a bug that gets them permanently with
    // hashes stuck to be bad.
    if(book->bookVersion >= 2) {
      BookHash hashRet;
      int symmetryToAlignRet;
      vector<int> symmetriesRet;
      BookHash::getHashAndSymmetry(hist, book->repBound, hashRet, symmetryToAlignRet, symmetriesRet, book->bookVersion);
      if(hashRet != node.hash()) {
        ostringstream out;
        const Board& board = hist.getRecentBoard(0);
        Board::printBoard(out, board, Board::NULL_LOC, NULL);
        for(Loc move: moveHistory)
          out << Location::toString(move,book->initialBoard) << " ";
        logger.write("Moves:");
        logger.write(out.str());
        throw StringError("Book failed integrity check, the node with hash " + node.hash().toString() + " when walked to has hash " + hashRet.toString());
      }
    }

    // Terminal node!
    // We ALLOW walking past the main phase of the game under this ruleset, to give the book the ability to
    // solve tactics in the cleanup phase of japanese rules if needed. So we only check isGameFinished instead of isPastNormalPhaseEnd.
    if(hist.isGameFinished) {
      std::lock_guard<std::mutex> lock(bookMutex);
      node.canExpand() = false;
      return;
    }

    Search* search = searches[gameThreadIdx];
    Player pla = hist.presumedNextMovePla;
    const Board& board = hist.getRecentBoard(0);
    search->setPosition(pla,board,hist);
    search->setRootSymmetryPruningOnly(symmetries);

    {
      ostringstream out;
      for(Move m: hist.moveHistory)
        out << Location::toString(m.loc,board) << " ";
      out << endl;
      for(double winLoss: winlossHistory)
        out << Global::strprintf("%2.0f", 100.0*(0.5 * (winLoss + 1.0))) << " ";
      out << endl;
      Board::printBoard(out, board, Board::NULL_LOC, &(hist.moveHistory));
      std::lock_guard<std::mutex> lock(bookMutex);
      logger.write("Expanding " + node.hash().toString() + " cost " + Global::doubleToString(node.totalExpansionCost()));
      logger.write(out.str());
    }

    std::vector<int> avoidMoveUntilByLoc;
    bool foundNewMoves;
    bool isReExpansion;
    {
      const bool allowReExpansion = true;
      std::lock_guard<std::mutex> lock(bookMutex);
      foundNewMoves = findNewMovesAlreadyLocked(hist,constNode,allowReExpansion,avoidMoveUntilByLoc,isReExpansion);
    }
    if(!foundNewMoves) {
      std::lock_guard<std::mutex> lock(bookMutex);
      node.canExpand() = false;
      return;
    }

    SearchParams thisParams = params;
    thisParams.wideRootNoise = wideRootNoiseBookExplore;
    thisParams.cpuctExplorationLog = cpuctExplorationLogBookExplore;
    setParamsAndAvoidMoves(search,thisParams,avoidMoveUntilByLoc);

    std::function<bool()> shouldStopEarly = []() noexcept {
      return shouldStop.load(std::memory_order_acquire);
    };
    search->runWholeSearch(search->rootPla,&shouldStopEarly);

    if(shouldStop.load(std::memory_order_acquire))
      return;

    if(logSearchInfo) {
      std::lock_guard<std::mutex> lock(bookMutex);
      ostringstream out;
      search->printTree(out, search->rootNode, options, perspective);
      logger.write("Search result");
      logger.write(out.str());
    }

    // cout << "Beginning recurison " << timer.getSeconds() << endl;

    std::set<BookHash> nodesHashesToSearch;
    std::map<BookHash,int64_t> subtreeVisitsByHash;
    std::set<BookHash> nodesHashesToUpdate;
    std::set<const SearchNode*> searchNodesRecursedOn;
    bool anythingAdded = expandFromSearchResultRecursively(
      search, search->rootNode, node, board, hist, maxDepthToRecord,
      nodesHashesToSearch, subtreeVisitsByHash, nodesHashesToUpdate, searchNodesRecursedOn
    );

    // cout << "Ending recursion " << timer.getSeconds() << endl;

    // And immediately do a search to update each node we need to.
    {
      std::vector<SymBookNode> nodesToSearch;
      // Try to make all of the nodes be consistent in symmetry so that they can share cache.
      // Append the original position itself to the start so that it anchors the symmetries
      nodesToSearch.push_back(node);
      {
        std::lock_guard<std::mutex> lock(bookMutex);
        for(const BookHash& hash: nodesHashesToSearch) {
          SymBookNode nodeToSearch;
          nodeToSearch = book->getByHash(hash);
          nodesToSearch.push_back(nodeToSearch);
        }
      }
      optimizeSymmetriesInplace(nodesToSearch, NULL, logger);

      // Pop off the original position itself
      nodesToSearch.erase(nodesToSearch.begin());

      // cout << "Doing searches to update " << timer.getSeconds() << endl;
      for(SymBookNode nodeToSearch: nodesToSearch) {
        // A node that got values from its subtree of the expansion search and is still a leaf gets as many visits
        // as that subtree had. Any node with moves in the book gets the usual maxVisitsForLeaves.
        int64_t maxVisitsCap = maxVisitsForLeaves;
        {
          std::lock_guard<std::mutex> lock(bookMutex);
          auto iter = subtreeVisitsByHash.find(nodeToSearch.hash());
          if(iter != subtreeVisitsByHash.end() && nodeToSearch.numUniqueMovesInBook() == 0)
            maxVisitsCap = std::max(maxVisitsForLeaves, iter->second);
        }
        searchAndUpdateNodeThisValues(search,nodeToSearch,maxVisitsCap);
      }
      // cout << "Done searches to update " << timer.getSeconds() << endl;
    }

    {
      std::lock_guard<std::mutex> lock(bookMutex);
      for(const BookHash& hash: nodesHashesToUpdate) {
        SymBookNode nodeToUpdate;
        nodeToUpdate = book->getByHash(hash);
        newAndChangedNodes.push_back(nodeToUpdate);
      }
    }

    // Only nodes that have never been expanded on their own (were added from another node's search) are allowed for reexpansion.
    node.canReExpand() = false;
    newAndChangedNodes.push_back(node);

    // Make sure to process the nodes to search and updates so the book is in a consistent state, before we do any quitting out.
    // On non-reexpansions, we expect to always add at least one new move to the book for this node.
    if(!anythingAdded && !isReExpansion) {
      std::lock_guard<std::mutex> lock(bookMutex);
      logger.write("WARNING: Could not expand since search obtained no new moves, despite earlier checks about legal moves existing not yet in book");
      logger.write("BookHash of node unable to expand: " + constNode.hash().toString());
      ostringstream debugOut;
      hist.printDebugInfo(debugOut,board);
      logger.write(debugOut.str());
      logger.write("Possibly this was simply due to a multi-step expansion of another search getting there first, so logging this but proceeding as normal");
      // logger.write("Marking node as done so we don't try to expand it again, but something is probably wrong.");
      // node.canExpand() = false;
    }

  };

  if(reevalOutDir != "") {
    MakeDir::make(reevalOutDir);

    // Depth-first preorder from the root, following each node's book moves in their stored order, so that every run
    // on the same book splits it into the same chunks.
    std::vector<BookHash> nodeOrder;
    {
      std::set<BookHash> seen;
      std::vector<BookHash> stack;
      stack.push_back(book->getRoot().hash());
      while(!stack.empty()) {
        BookHash hash = stack.back();
        stack.pop_back();
        if(seen.find(hash) != seen.end())
          continue;
        seen.insert(hash);
        nodeOrder.push_back(hash);
        std::vector<BookMove> moves = book->getByHash(hash).getUniqueMovesInBook();
        for(auto iter = moves.rbegin(); iter != moves.rend(); ++iter) {
          if(seen.find(iter->hash) == seen.end())
            stack.push_back(iter->hash);
        }
      }
      if(nodeOrder.size() != book->size())
        throw StringError(
          "Depth-first traversal from the root reached " + Global::uint64ToString(nodeOrder.size()) +
          " nodes but the book has " + Global::uint64ToString(book->size())
        );
    }

    const int64_t numNodes = (int64_t)nodeOrder.size();
    const int64_t numChunks = (numNodes + reevalChunkSize - 1) / reevalChunkSize;
    const int64_t chunkEnd = reevalChunkEnd < 0 ? numChunks : std::min(reevalChunkEnd, numChunks);
    const Board initialBoard = book->getInitialHist().getRecentBoard(0);
    if(reevalChunkStart >= chunkEnd) {
      logger.write(
        "Nothing to do: the book has " + Global::int64ToString(numChunks) + " chunks of " + Global::int64ToString(reevalChunkSize) +
        " nodes and the requested chunk range starts at " + Global::int64ToString(reevalChunkStart)
      );
    }
    else {
      logger.write(
        "Re-evaluating book nodes: " + Global::int64ToString(numNodes) + " nodes in " + Global::int64ToString(numChunks) +
        " chunks of " + Global::int64ToString(reevalChunkSize) + ", processing chunks " + Global::int64ToString(reevalChunkStart) +
        " to " + Global::int64ToString(chunkEnd - 1) + " into " + reevalOutDir
      );
    }

    // Everything that must be the same for all chunks of one re-evaluation, recorded in every chunk header.
    std::map<string,string> runIdentity = {
      {"chunksize", Global::int64ToString(reevalChunkSize)},
      {"numnodes", Global::int64ToString(numNodes)},
      {"model", nnEval->getInternalModelName()},
      {"humanmodel", humanEval != NULL ? humanEval->getInternalModelName() : "none"},
      {"maxvisitsforleaves", Global::int64ToString(maxVisitsForLeaves)},
      {"maxvisits", Global::int64ToString(params.maxVisits)},
      {"numsearchthreads", Global::intToString(params.numThreads)},
      {"priornumsearchthreads", Global::intToString(reevalPriorNumSearchThreads)},
    };
    testAssert(runIdentity.size() == REEVAL_RUN_KEYS.size());

    // One line per node: hash, kind (T terminal, X no moves outside the book, S searched), the saved fields of
    // thisValuesNotInBook, then the number of book moves and each move with its new raw policy.
    auto formatNodeResult = [&](SymBookNode node, char kind, const BookValues& v, const std::vector<std::pair<Loc,double>>& movePolicies) {
      string s = node.hash().toString() + " " + kind;
      for(double x: {v.winLossValue, v.scoreMean, v.sharpScoreMeanRaw, v.winLossError, v.scoreError, v.scoreStdev, v.maxPolicy, v.weight, v.visits})
        s += Global::strprintf(" %.17g", x);
      s += " " + Global::intToString((int)movePolicies.size());
      for(const std::pair<Loc,double>& mp: movePolicies)
        s += " " + Location::toString(mp.first, initialBoard) + Global::strprintf(":%.17g", mp.second);
      return s;
    };

    int64_t numChunksDone = 0;
    int64_t numChunksAlreadyDone = 0;
    for(int64_t chunkIdx = reevalChunkStart; chunkIdx < chunkEnd; chunkIdx++) {
      if(shouldStop.load(std::memory_order_acquire))
        break;
      const string chunkFile = reevalOutDir + "/" + Global::strprintf("chunk%07lld.txt", (long long)chunkIdx);
      const int64_t begin = chunkIdx * reevalChunkSize;
      const int64_t end = std::min(numNodes, begin + reevalChunkSize);

      // Skip a chunk that is already complete. A chunk from a different run configuration is an error, since
      // silently redoing or mixing it would leave the directory inconsistent. A damaged chunk is redone.
      if(FileUtils::exists(chunkFile)) {
        std::map<string,string> header;
        std::vector<string> nodeLines;
        string problem = readReevalChunkFile(chunkFile, header, nodeLines);
        if(problem == "") {
          checkReevalRunKeysPresent(chunkFile, header);
          for(const string& key: REEVAL_RUN_KEYS) {
            if(header[key] != runIdentity[key])
              throw StringError(
                chunkFile + " was written with " + key + "=" + header[key] + " but this run has " + key + "=" + runIdentity[key] +
                "; use a different -reeval-out-dir or the same settings"
              );
          }
          if(header["chunk"] != Global::int64ToString(chunkIdx) || header["begin"] != Global::int64ToString(begin) || header["end"] != Global::int64ToString(end))
            throw StringError(chunkFile + " covers a different chunk or node range than expected");
          numChunksAlreadyDone += 1;
          continue;
        }
        logger.write("WARNING: redoing " + chunkFile + " since it is incomplete or damaged: " + problem);
      }

      std::vector<string> lines(end - begin);
      std::atomic<int64_t> nextIdx(begin);
      std::atomic<bool> nodeFailed(false);
      std::mutex failureMutex;
      string failureMessage;
      ClockTimer timer;

      auto reevalLoop = [&](int gameThreadIdx) {
        Search* search = searches[gameThreadIdx];
        while(true) {
          if(shouldStop.load(std::memory_order_acquire) || nodeFailed.load(std::memory_order_acquire))
            return;
          const int64_t idx = nextIdx.fetch_add(1);
          if(idx >= end)
            return;
          try {
            SymBookNode node = book->getByHash(nodeOrder[idx]);
            if(node.isNull())
              throw StringError("Node " + nodeOrder[idx].toString() + " not found in the book");

            // A leaf whose own values came from the subtree of a larger search at its parent, as genbook does when it
            // adds a child with enough visits, gets that many visits here (still capped by maxVisits), but in an
            // ordinary search of its own like every other node. Stored visit counts include the playouts that other
            // search threads finished after the visit limit was reached, so subtract up to that many and never go
            // below maxVisitsForLeaves.
            int64_t maxVisitsCap = maxVisitsForLeaves;
            {
              std::lock_guard<std::mutex> lock(bookMutex);
              if(node.numUniqueMovesInBook() == 0) {
                const int64_t storedVisits = (int64_t)std::ceil(node.thisValuesNotInBook().visits);
                maxVisitsCap = std::max(maxVisitsForLeaves, storedVisits - (reevalPriorNumSearchThreads - 1));
              }
            }

            // The same update that genbook applies to a node after expanding it.
            searchAndUpdateNodeThisValues(search, node, maxVisitsCap);

            BoardHistory hist;
            std::vector<Loc> moveHistory;
            std::vector<BookMove> moves;
            BookValues values;
            {
              std::lock_guard<std::mutex> lock(bookMutex);
              if(!node.getBoardHistoryReachingHere(hist,moveHistory))
                throw StringError("Failed to get the board history reaching node " + node.hash().toString());
              moves = node.getUniqueMovesInBook();
              values = node.thisValuesNotInBook();
            }
            // The same integrity check that genbook does before expanding a node.
            if(book->bookVersion >= 2) {
              BookHash hashRet;
              int symmetryToAlignRet;
              vector<int> symmetriesRet;
              BookHash::getHashAndSymmetry(hist, book->repBound, hashRet, symmetryToAlignRet, symmetriesRet, book->bookVersion);
              if(hashRet != node.hash())
                throw StringError("Book failed integrity check, the node with hash " + node.hash().toString() + " when walked to has hash " + hashRet.toString());
            }
            char kind = hist.isGameFinished ? 'T' : (values.visits == 0.0 && values.weight == 0.0) ? 'X' : 'S';

            // The raw policy of each book move, computed the same way as when moves are added to the book.
            std::vector<std::pair<Loc,double>> movePolicies;
            if(moves.size() > 0) {
              const Board& board = hist.getRecentBoard(0);
              bool includeOwnerMap = false;
              std::shared_ptr<NNOutput> fullSymNNOutput = PlayUtils::getFullSymmetryNNOutput(board, hist, node.pla(), includeOwnerMap, &params.humanSLProfile, policyEvaluator);
              for(const BookMove& move: moves)
                movePolicies.push_back(std::make_pair(move.move, (double)fullSymNNOutput->policyProbs[search->getPos(move.move)]));
            }
            lines[idx - begin] = formatNodeResult(node, kind, values, movePolicies);
          }
          catch(const std::exception& e) {
            std::lock_guard<std::mutex> lock(failureMutex);
            if(!nodeFailed.load(std::memory_order_acquire))
              failureMessage = "Re-evaluation of node " + nodeOrder[idx].toString() + " in chunk " + Global::int64ToString(chunkIdx) + " failed: " + e.what();
            nodeFailed.store(true, std::memory_order_release);
            return;
          }
        }
      };

      vector<std::thread> threads;
      for(int gameThreadIdx = 0; gameThreadIdx<numGameThreads; gameThreadIdx++)
        threads.push_back(std::thread(reevalLoop, gameThreadIdx));
      for(int gameThreadIdx = 0; gameThreadIdx<numGameThreads; gameThreadIdx++)
        threads[gameThreadIdx].join();

      if(nodeFailed.load(std::memory_order_acquire))
        throw StringError(failureMessage);
      // Never write a partial chunk, so that an interrupted chunk is simply redone by the next run.
      if(shouldStop.load(std::memory_order_acquire))
        break;

      string contents = "# bookreeval chunk=" + Global::int64ToString(chunkIdx) + " begin=" + Global::int64ToString(begin) +
        " end=" + Global::int64ToString(end);
      for(const string& key: REEVAL_RUN_KEYS)
        contents += " " + key + "=" + runIdentity[key];
      contents += "\n";
      for(const string& line: lines)
        contents += line + "\n";
      contents += "# end " + Global::int64ToString(end - begin) + "\n";
      FileUtils::writeFileAtomically(chunkFile, contents);
      numChunksDone += 1;
      double seconds = timer.getSeconds();
      logger.write(
        "Finished chunk " + Global::int64ToString(chunkIdx) + " (" + Global::int64ToString(end - begin) + " nodes) in " +
        Global::doubleToString(seconds) + " s, " + Global::doubleToString((end - begin) / seconds) + " nodes/s"
      );
    }
    const bool stoppedBySignal = shouldStop.load(std::memory_order_acquire);
    const int64_t numChunksInRange = std::max((int64_t)0, chunkEnd - reevalChunkStart);
    const int64_t numChunksRemaining = numChunksInRange - numChunksDone - numChunksAlreadyDone;
    logger.write(
      "Chunks in range: " + Global::int64ToString(numChunksInRange) + ", already complete: " + Global::int64ToString(numChunksAlreadyDone) +
      ", completed by this run: " + Global::int64ToString(numChunksDone) + ", remaining: " + Global::int64ToString(numChunksRemaining)
    );
    if(stoppedBySignal)
      logger.write("Stopped by signal, the chunk in progress was not written");

    for(int i = 0; i<numGameThreads; i++)
      delete searches[i];
    delete nnEval;
    if(humanEval != NULL)
      delete humanEval;
    delete book;
    ScoreValue::freeTables();
    logger.write("DONE");
    // Nonzero when stopped early, so that a wrapper script can tell an interrupted run from a finished one.
    return stoppedBySignal ? 1 : 0;
  }

  if(traceBook != NULL || traceSgfFile.size() > 0) {
    std::set<BookHash> nodesHashesToUpdate;

    if(traceBook != NULL) {
      ThreadSafeQueue<SymBookNode> positionsToTrace;
      std::vector<SymBookNode> allNodes = traceBook->getAllLeaves(traceBookMinVisits);
      std::atomic<int64_t> variationsAdded(0);
      auto loopAddingVariations = [&](int gameThreadIdx) {
        while(true) {
          if(shouldStop.load(std::memory_order_acquire))
            return;
          SymBookNode node;
          bool suc = positionsToTrace.tryPop(node);
          if(!suc)
            return;
          BoardHistory hist;
          std::vector<Loc> moveHistory;
          suc = node.getBoardHistoryReachingHere(hist, moveHistory);
          if(!suc)
            throw StringError("Failed to get board history reaching node in book, book may be corrupted");
          addVariationToBookWithoutUpdate(gameThreadIdx, hist, nodesHashesToUpdate);
          int64_t currentVariationsAdded = variationsAdded.fetch_add(1) + 1;
          if(currentVariationsAdded % 400 == 0) {
            logger.write(
              "Tracing book, currentVariationsAdded " +
              Global::int64ToString(currentVariationsAdded) + "/" + Global::uint64ToString(allNodes.size())
            );
          }
        }
      };

      for(SymBookNode node: allNodes)
        positionsToTrace.forcePush(node);
      vector<std::thread> threads;
      threads.reserve(numGameThreads);
      for(int gameThreadIdx = 0; gameThreadIdx<numGameThreads; gameThreadIdx++) {
        threads.emplace_back(loopAddingVariations, gameThreadIdx);
      }
      for(int gameThreadIdx = 0; gameThreadIdx<numGameThreads; gameThreadIdx++) {
        threads[gameThreadIdx].join();
      }
      int64_t currentVariationsAdded = variationsAdded.load();
      logger.write(
        "Tracing book, currentVariationsAdded " +
        Global::int64ToString(currentVariationsAdded) + "/" + Global::uint64ToString(allNodes.size())
      );
    }
    else {
      testAssert(traceSgfFile.size() > 0);
      std::unique_ptr<Sgf> sgf = Sgf::loadFile(traceSgfFile);
      bool flipIfPassOrWFirst = false;
      bool allowGameOver = false;
      Rand seedRand("bonusByHash");
      int64_t variationsAdded = 0;
      sgf->iterAllPositions(
        flipIfPassOrWFirst, allowGameOver, &seedRand, [&](const Sgf::PositionSample& unusedSample, const BoardHistory& sgfHist, const string& comments) {
          (void)unusedSample;
          (void)comments;
          int gameThreadIdx = 0;
          addVariationToBookWithoutUpdate(gameThreadIdx, sgfHist, nodesHashesToUpdate);
          variationsAdded += 1;
          if(variationsAdded % 400 == 0) {
            logger.write(
              "Tracing sgf, variationsAdded " +
              Global::int64ToString(variationsAdded)
            );
          }
        },
        &logger
      );
      logger.write(
        "Tracing sgf, variationsAdded " +
        Global::int64ToString(variationsAdded)
      );
    }

    {
      ThreadSafeQueue<BookHash> hashesToUpdate;
      std::atomic<int64_t> hashesUpdated(0);
      auto loopUpdatingHashes = [&](int gameThreadIdx) {
        while(true) {
          if(shouldStop.load(std::memory_order_acquire))
            return;
          BookHash hash;
          bool suc = hashesToUpdate.tryPop(hash);
          if(!suc)
            return;
          SymBookNode node;
          {
            std::lock_guard<std::mutex> lock(bookMutex);
            node = book->getByHash(hash);
            if(node.isNull())
              throw StringError("Book node not found for hash that should exist, book may be corrupted");
          }
          Search* search = searches[gameThreadIdx];
          searchAndUpdateNodeThisValues(search, node, maxVisitsForLeaves);
          int64_t currentHashesUpdated = hashesUpdated.fetch_add(1) + 1;
          if(currentHashesUpdated % 100 == 0) {
            logger.write(
              "Updating book, currentHashesUpdated " +
              Global::int64ToString(currentHashesUpdated) + "/" + Global::uint64ToString(nodesHashesToUpdate.size())
            );
          }
        }
      };

      for(BookHash hash: nodesHashesToUpdate)
        hashesToUpdate.forcePush(hash);
      vector<std::thread> threads;
      threads.reserve(numGameThreads);
      for(int gameThreadIdx = 0; gameThreadIdx<numGameThreads; gameThreadIdx++) {
        threads.emplace_back(loopUpdatingHashes, gameThreadIdx);
      }
      for(int gameThreadIdx = 0; gameThreadIdx<numGameThreads; gameThreadIdx++) {
        threads[gameThreadIdx].join();
      }
      int64_t currentHashesUpdated = hashesUpdated.load();
      logger.write(
        "Tracing book, currentHashesUpdated " +
        Global::int64ToString(currentHashesUpdated) + "/" + Global::uint64ToString(nodesHashesToUpdate.size())
      );
    }

    if(shouldStop.load(std::memory_order_acquire)) {
      logger.write("Trace book incomplete, exiting without saving");
      throw StringError("Trace book incomplete, exiting without saving");
    }

    logger.write("Recomputing recursive values for entire book");
    book->recomputeEverythingMultiThreaded(mutexPool, numBookThreads);
  }
  else {
    ThreadSafeQueue<SymBookNode> positionsToSearch;

    for(int iteration = 0; iteration < numIterations; iteration++) {
      if(shouldStop.load(std::memory_order_acquire))
        break;

      if(iteration % saveEveryIterations == 0 && iteration != 0) {
        logger.write("SAVING TO FILE " + bookFile);
        book->setParams(cfgParams);
        book->saveToFile(bookFile);
        ofstream out;
        FileUtils::open(out, bookFile + ".cfg");
        out << cfg.getContents() << endl;
        out.close();
        KataGoCommandLine::writeOverrideConfigArgsFile(bookFile + ".overrides.txt", overrideConfigArgs);
      }

      logger.write("BEGINNING BOOK EXPANSION ITERATION " + Global::intToString(iteration));

      if(randomizeParamsStdev > 0.0) {
        BookParams paramsCopy = cfgParams;
        paramsCopy.randomizeParams(rand, randomizeParamsStdev);
        book->setParams(paramsCopy);
        book->recomputeEverythingMultiThreaded(mutexPool, numBookThreads);
        logger.write("Randomized params and recomputed costs");
      }

      std::vector<SymBookNode> nodesToExpand = book->getNextNToExpand(
        std::min(
          1 + iteration*2 + (iteration*iteration / 25),
          numToExpandPerIteration
        )
      );
      // Try to make all of the expanded nodes be consistent in symmetry so that they can share cache, in case
      // many of them are for related board positions.
      optimizeSymmetriesInplace(nodesToExpand, &rand, logger);

      for(SymBookNode node: nodesToExpand) {
        bool suc = positionsToSearch.forcePush(node);
        testAssert(suc);
      }

      std::vector<SymBookNode> newAndChangedNodes = nodesToExpand;

      auto loopExpandingNodes = [&](int gameThreadIdx) {
        while(true) {
          if(shouldStop.load(std::memory_order_acquire))
            return;
          SymBookNode node;
          bool suc = positionsToSearch.tryPop(node);
          if(!suc)
            return;
          expandNode(gameThreadIdx, node, newAndChangedNodes);
        }
      };

      vector<std::thread> threads;
      threads.reserve(numGameThreads);
      for(int gameThreadIdx = 0; gameThreadIdx<numGameThreads; gameThreadIdx++) {
        threads.emplace_back(loopExpandingNodes, gameThreadIdx);
      }
      for(int gameThreadIdx = 0; gameThreadIdx<numGameThreads; gameThreadIdx++) {
        threads[gameThreadIdx].join();
      }

      book->recomputeMultiThreaded(newAndChangedNodes, mutexPool, numBookThreads);
      if(shouldStop.load(std::memory_order_acquire))
        break;
    }
  }

  if(traceBook != NULL || traceSgfFile.size() > 0 || numIterations > 0) {
    logger.write("SAVING TO FILE " + bookFile);
    book->setParams(cfgParams);
    book->saveToFile(bookFile);
    ofstream out;
    FileUtils::open(out, bookFile + ".cfg");
    out << cfg.getContents() << endl;
    out.close();
    KataGoCommandLine::writeOverrideConfigArgsFile(bookFile + ".overrides.txt", overrideConfigArgs);
  }

  if(htmlDir != "") {
    logger.write("EXPORTING HTML TO " + htmlDir);
    int64_t numFilesWritten = book->exportToHtmlDir(htmlDir,rulesLabel,rulesLink,htmlDevMode,htmlMinVisits,logger);
    logger.write("Done exporting, exported " + Global::int64ToString(numFilesWritten) + " files");
  }

  for(int i = 0; i<numGameThreads; i++)
    delete searches[i];
  delete nnEval;
  if(humanEval != NULL)
    delete humanEval;
  delete book;
  delete traceBook;
  ScoreValue::freeTables();
  logger.write("DONE");
  return 0;
}

int MainCmds::writebook(const vector<string>& args) {
  Board::initHash();
  ScoreValue::initTables();

  ConfigParser cfg;
  string htmlDir;
  string bookFile;
  string bonusFile;
  bool htmlDevMode;
  double htmlMinVisits;
  try {
    KataGoCommandLine cmd("Generate opening book");
    cmd.addConfigFileArg("","",false);
    cmd.addOverrideConfigArg();

    TCLAP::ValueArg<string> htmlDirArg("","html-dir","HTML directory to export to, at the end of -num-iters",true,string(),"DIR");
    TCLAP::ValueArg<string> bookFileArg("","book-file","Book file to write to or continue expanding",true,string(),"FILE");
    TCLAP::ValueArg<string> bonusFileArg("","bonus-file","SGF of bonuses marked",false,string(),"DIR");
    TCLAP::SwitchArg htmlDevModeArg("","html-dev-mode","Denser debug output for html");
    TCLAP::ValueArg<double> htmlMinVisitsArg("","html-min-visits","Require >= this many visits to export a position to html",false,0.0,"N");
    cmd.add(htmlDirArg);
    cmd.add(bookFileArg);
    cmd.add(bonusFileArg);
    cmd.add(htmlDevModeArg);
    cmd.add(htmlMinVisitsArg);

    cmd.parseArgs(args);

    cmd.getConfigAllowEmpty(cfg);
    htmlDir = htmlDirArg.getValue();
    bookFile = bookFileArg.getValue();
    bonusFile = bonusFileArg.getValue();
    htmlDevMode = htmlDevModeArg.getValue();
    htmlMinVisits = htmlMinVisitsArg.getValue();
  }
  catch (TCLAP::ArgException &e) {
    cerr << "Error: " << e.error() << " for argument " << e.argId() << endl;
    return 1;
  }


  Rand rand;
  const bool logToStdoutDefault = true;
  Logger logger(&cfg, logToStdoutDefault);

  const string rulesLabel = cfg.getString("rulesLabel");
  const string rulesLink = cfg.getString("rulesLink");
  const double bonusFileScale = cfg.contains("bonusFileScale") ? cfg.getDouble("bonusFileScale",0.0,1000000.0) : 1.0;
  const SearchParams params = Setup::loadSingleParams(cfg,Setup::SETUP_FOR_GTP);

  const int64_t maxVisitsForLeaves =
    cfg.contains("maxVisitsForLeaves") ? cfg.getInt64("maxVisitsForLeaves", (int64_t)1, (int64_t)1 << 50) : (params.maxVisits+1) / 2;

  BookParams cfgParams = BookParams::loadFromCfg(cfg, params.maxVisits, maxVisitsForLeaves);

  const bool loadKomiFromCfg = true;
  Rules rules = Setup::loadSingleRules(cfg,loadKomiFromCfg);
  const int boardSizeX = cfg.getInt("boardSizeX",2,Board::MAX_LEN);
  const int boardSizeY = cfg.getInt("boardSizeY",2,Board::MAX_LEN);
  const int repBound = cfg.getInt("repBound",3,1000);

  std::map<BookHash,double> bonusByHash;
  std::map<BookHash,double> expandBonusByHash;
  std::map<BookHash,double> visitsRequiredByHash;
  std::map<BookHash,int> branchRequiredByHash;
  Board bonusInitialBoard(boardSizeX,boardSizeY);
  Player bonusInitialPla = C_EMPTY;

  maybeParseBonusFile(
    bonusFile,
    boardSizeX,
    boardSizeY,
    rules,
    repBound,
    //Bonus hashes must be computed under the book's recorded BoardHistoryModes.
    Book::readHistoryModesOfFileHeader(bookFile),
    bonusFileScale,
    logger,
    bonusByHash,
    expandBonusByHash,
    visitsRequiredByHash,
    branchRequiredByHash,
    bonusInitialBoard,
    bonusInitialPla
  );

  // Check for unused config keys
  cfg.warnUnusedKeys(cerr,&logger);

  MakeDir::make(htmlDir);

  Book* book = Book::loadFromFile(bookFile);
  checkBookMatchesConfig(book, boardSizeX, boardSizeY, repBound, rules, bonusFile != "", bonusInitialBoard, bonusInitialPla);
  book->setParams(cfgParams);
  book->setBonusByHash(bonusByHash);
  book->setExpandBonusByHash(expandBonusByHash);
  book->setVisitsRequiredByHash(visitsRequiredByHash);
  book->setBranchRequiredByHash(branchRequiredByHash);
  book->recomputeEverything();

  logger.write("EXPORTING HTML TO " + htmlDir);
  int64_t numFilesWritten = book->exportToHtmlDir(htmlDir,rulesLabel,rulesLink,htmlDevMode,htmlMinVisits,logger);
  logger.write("Done exporting, exported " + Global::int64ToString(numFilesWritten) + " files");

  delete book;
  ScoreValue::freeTables();
  logger.write("DONE");
  return 0;
}

int MainCmds::checkbook(const vector<string>& args) {
  Board::initHash();
  ScoreValue::initTables();

  string bookFile;
  try {
    KataGoCommandLine cmd("Check integrity of opening book");

    TCLAP::ValueArg<string> bookFileArg("","book-file","Book file to write to or continue expanding",true,string(),"FILE");
    cmd.add(bookFileArg);

    cmd.parseArgs(args);

    bookFile = bookFileArg.getValue();
  }
  catch (TCLAP::ArgException &e) {
    cerr << "Error: " << e.error() << " for argument " << e.argId() << endl;
    return 1;
  }

  Rand rand;
  const bool logToStdout = true;
  const bool logToStderr = false;
  const bool logTime = false;
  Logger logger(nullptr, logToStdout, logToStderr, logTime);

  Book* book;
  {
    book = Book::loadFromFile(bookFile);
    logger.write("Loaded preexisting book with " + Global::uint64ToString(book->size()) + " nodes from " + bookFile);
    logger.write("Book version = " + Global::intToString(book->bookVersion));
  }

  const PrintTreeOptions options;

  auto testNode = [&](SymBookNode node) {
    ConstSymBookNode constNode(node);

    BoardHistory hist;
    std::vector<Loc> moveHistory;
    std::vector<int> symmetries;
    bool suc;
    {
      suc = constNode.getBoardHistoryReachingHere(hist,moveHistory);
      symmetries = constNode.getSymmetries();
    }

    if(!suc) {
      logger.write("WARNING: Failed to get board history reaching node, probably there is some bug");
      logger.write("or else some hash collision or something else is wrong.");
      logger.write("BookHash of node unable to expand: " + constNode.hash().toString());
      ostringstream out;
      const Board& board = hist.getRecentBoard(0);
      Board::printBoard(out, board, Board::NULL_LOC, NULL);
      for(Loc move: moveHistory)
        out << Location::toString(move,book->initialBoard) << " ";
      logger.write("Moves:");
      logger.write(out.str());
    }

    // Book integrity check
    {
      BookHash hashRet;
      int symmetryToAlignRet;
      vector<int> symmetriesRet;
      BookHash::getHashAndSymmetry(hist, book->repBound, hashRet, symmetryToAlignRet, symmetriesRet, book->bookVersion);
      if(hashRet != node.hash()) {
        logger.write("Book failed integrity check, the node with hash " + node.hash().toString() + " when walked to has hash " + hashRet.toString());
        ostringstream out;
        const Board& board = hist.getRecentBoard(0);
        Board::printBoard(out, board, Board::NULL_LOC, NULL);
        for(Loc move: moveHistory)
          out << Location::toString(move,book->initialBoard) << " ";
        logger.write("Moves:");
        logger.write(out.str());
      }
    }
  };

  std::vector<SymBookNode> allNodes = book->getAllNodes();
  logger.write("Checking book...");
  int64_t numNodesChecked = 0;
  for(SymBookNode node: allNodes) {
    testNode(node);
    numNodesChecked += 1;
    if(numNodesChecked % 10000 == 0)
      logger.write("Checked " + Global::int64ToString(numNodesChecked) + "/" + Global::int64ToString((int64_t)allNodes.size()) + " nodes");
  }

  delete book;
  ScoreValue::freeTables();
  logger.write("DONE");
  return 0;
}

int MainCmds::booktoposes(const vector<string>& args) {
  Board::initHash();
  ScoreValue::initTables();
  Rand seedRand;

  ConfigParser cfg;
  string modelFile;

  string outDir;
  string bookFile;
  int numThreads;
  int includeDepth;
  double includeVisits;
  int maxDepth;
  double minVisits;
  bool enableHints;
  double constantWeight;
  double depthWeight;
  double depthWeightScale;
  double policySurpriseWeight;
  double valueSurpriseWeight;
  double minWeight;
  try {
    KataGoCommandLine cmd("Dump startposes out of book");
    cmd.addConfigFileArg("","");
    cmd.addModelFileArg();

    cmd.addOverrideConfigArg();

    TCLAP::ValueArg<string> outDirArg("","out-dir","Directory to write poses",true,string(),"DIR");
    TCLAP::ValueArg<string> bookFileArg("","book-file","Book file to write to or continue expanding",true,string(),"FILE");
    TCLAP::ValueArg<int> numThreadsArg("","num-threads","Number of threads to use for processing",false,1,"N");
    TCLAP::ValueArg<int> includeDepthArg("","include-depth","Include positions up to this depth",false,-1,"DEPTH");
    TCLAP::ValueArg<double> includeVisitsArg("","include-visits","Include positions this many visits or more",false,1e300,"VISITS");
    TCLAP::ValueArg<int> maxDepthArg("","max-depth","Only include positions up to this depth",false,100000000,"DEPTH");
    TCLAP::ValueArg<double> minVisitsArg("","min-visits","Only include positions with this many visits or more",false,-1.0,"VISITS");
    TCLAP::SwitchArg enableHintsArg("","enable-hints","Hint the top book move");
    TCLAP::ValueArg<double> constantWeightArg("","constant-weight","How much weight to give each position as a fixed baseline",false,0.0,"FLOAT");
    TCLAP::ValueArg<double> depthWeightArg("","depth-weight","How much extra weight to give based on depth",false,0.0,"FLOAT");
    TCLAP::ValueArg<double> depthWeightScaleArg("","depth-weight-scale","Depth scale over which depth weight decays by a factor of e",false,1.0,"FLOAT");
    TCLAP::ValueArg<double> policySurpriseWeightArg("","policy-surprise-weight","How much weight to give each position per logit of policy surprise",false,0.0,"FLOAT");
    TCLAP::ValueArg<double> valueSurpriseWeightArg("","value-surprise-weight","How much weight to give each position per logit of value surprise",false,0.0,"FLOAT");
    TCLAP::ValueArg<double> minWeightArg("","min-weight","Only finally include positions with this much weight",false,0.0,"FLOAT");

    cmd.add(outDirArg);
    cmd.add(bookFileArg);
    cmd.add(numThreadsArg);
    cmd.add(includeDepthArg);
    cmd.add(includeVisitsArg);
    cmd.add(maxDepthArg);
    cmd.add(minVisitsArg);
    cmd.add(enableHintsArg);
    cmd.add(constantWeightArg);
    cmd.add(depthWeightArg);
    cmd.add(depthWeightScaleArg);
    cmd.add(policySurpriseWeightArg);
    cmd.add(valueSurpriseWeightArg);
    cmd.add(minWeightArg);

    cmd.parseArgs(args);

    modelFile = cmd.getModelFile();
    outDir = outDirArg.getValue();
    bookFile = bookFileArg.getValue();
    numThreads = numThreadsArg.getValue();
    includeDepth = includeDepthArg.getValue();
    includeVisits = includeVisitsArg.getValue();
    maxDepth = maxDepthArg.getValue();
    minVisits = minVisitsArg.getValue();
    enableHints = enableHintsArg.getValue();
    constantWeight = constantWeightArg.getValue();
    depthWeight = depthWeightArg.getValue();
    depthWeightScale = depthWeightScaleArg.getValue();
    policySurpriseWeight = policySurpriseWeightArg.getValue();
    valueSurpriseWeight = valueSurpriseWeightArg.getValue();
    minWeight = minWeightArg.getValue();

    cmd.getConfig(cfg);
  }
  catch (TCLAP::ArgException &e) {
    cerr << "Error: " << e.error() << " for argument " << e.argId() << endl;
    return 1;
  }

  const bool logToStdout = true;
  const bool logToStderr = false;
  const bool logTime = false;
  Logger logger(nullptr, logToStdout, logToStderr, logTime);

  Book* book;
  {
    book = Book::loadFromFile(bookFile);
    logger.write("Loaded preexisting book with " + Global::uint64ToString(book->size()) + " nodes from " + bookFile);
    logger.write("Book version = " + Global::intToString(book->bookVersion));
  }

  NNEvaluator* nnEval;
  {
    Setup::initializeSession(cfg);
    int expectedConcurrentEvals = numThreads;
    bool defaultRequireExactNNLen = true;
    bool disableFP16 = false;
    string expectedSha256 = "";
    nnEval = Setup::initializeNNEvaluator(
      modelFile,modelFile,expectedSha256,cfg,logger,seedRand,expectedConcurrentEvals,
      book->initialBoard.x_size,book->initialBoard.y_size,Setup::MaxBatchSizeRequest::fromConcurrency(),defaultRequireExactNNLen,disableFP16,
      Setup::SETUP_FOR_GTP
    );
  }
  logger.write("Loaded neural net");

  cfg.warnUnusedKeys(cerr,&logger);

  std::map<BookHash,int> depthByHash;

  std::vector<ConstSymBookNode> nodesToExplore;
  std::vector<int> depthsToExplore;
  nodesToExplore.emplace_back(book->getRoot());
  depthsToExplore.push_back(0);

  logger.write("Beginning book sweep");
  int numNodesExplored = 0;
  while(nodesToExplore.size() > 0) {
    ConstSymBookNode node = nodesToExplore[nodesToExplore.size()-1];
    int depth = depthsToExplore[depthsToExplore.size()-1];
    nodesToExplore.pop_back();
    depthsToExplore.pop_back();

    if(depth > maxDepth)
      continue;
    if(node.recursiveValues().visits < minVisits)
      continue;
    if(depth > includeDepth && node.recursiveValues().visits < includeVisits)
      continue;

    BookHash hash = node.hash();
    {
      auto iter = depthByHash.find(hash);
      if(iter != depthByHash.end())
        if(depth >= iter->second)
          continue;
      depthByHash[hash] = depth;
    }

    std::vector<BookMove> moves = node.getUniqueMovesInBook();
    for(int i = (int)moves.size()-1; i >= 0; i--) {
      nodesToExplore.push_back(node.follow(moves[i].move));
      depthsToExplore.push_back(depth+1);
    }
    numNodesExplored += 1;
    if(numNodesExplored % 100000 == 0)
      logger.write("Num nodes explored: " + Global::intToString(numNodesExplored));
  }

  logger.write("Collected " + Global::intToString(depthByHash.size()) + " many positions in book to potentially use");

  PosWriter posWriter("bookposes.txt", outDir, 1, 0, 100000);
  posWriter.start();

  std::mutex statsLock;
  int numPositionsProcessed = 0;
  int numPositionsWritten = 0;
  double totalWeightFromConstant = 0.0;
  double totalWeightFromDepth = 0.0;
  double totalWeightFromPolicySurprise = 0.0;
  double totalWeightFromValueSurpriseIrreducible = 0.0;
  double totalWeightFromValueSurpriseDivergence = 0.0;

  auto processPoses = [&](int threadIdx) {
    Rand rand;
    int counter = 0;
    for(auto iter = depthByHash.begin(); iter != depthByHash.end(); ++iter) {
      if(counter % numThreads != threadIdx) {
        counter += 1;
        continue;
      }
      counter += 1;

      BookHash hash = iter->first;
      int depth = iter->second;
      ConstSymBookNode node = book->getByHash(hash).applySymmetry(rand.nextInt(0,7));

      Player pla = node.pla();
      BoardHistory hist;
      std::vector<Loc> moveHistory;
      bool suc = node.getBoardHistoryReachingHere(hist,moveHistory);
      if(!suc) {
        logger.write("WARNING: Failed to get board history reaching node, probably there is some bug");
        logger.write("or else some hash collision or something else is wrong.");
        logger.write("BookHash of node unable to expand: " + node.hash().toString());

        ostringstream out;
        const Board& board = hist.getRecentBoard(0);
        Board::printBoard(out, board, Board::NULL_LOC, NULL);
        for(Loc move: moveHistory)
          out << Location::toString(move,book->initialBoard) << " ";
        logger.write("Moves:");
        logger.write(out.str());
        continue;
      }

      Sgf::PositionSample sample;
      sample.board = hist.getRecentBoard(5);
      for(int i = std::max(0,(int)hist.moveHistory.size()-5); i<hist.moveHistory.size(); i++)
        sample.moves.push_back(hist.moveHistory[i]);
      sample.nextPla = sample.moves.size() > 0 ? sample.moves[0].pla : pla;
      sample.initialTurnNumber = depth - (int)sample.moves.size();
      testAssert(sample.initialTurnNumber >= 0);
      sample.hintLoc = Board::NULL_LOC;

      std::vector<double> sortingValue;
      std::vector<BookMove> moves = node.getUniqueMovesInBook();
      for(int i = 0; i<moves.size(); i++) {
        ConstSymBookNode child = node.follow(moves[i].move);
        RecursiveBookValues values = child.recursiveValues();
        double plaFactor = pla == P_WHITE ? 1.0 : -1.0;
        double value = book->getSortingValue(plaFactor,values.winLossValue,values.scoreMean,values.sharpScoreMean,values.scoreLCB,values.scoreUCB,moves[i].rawPolicy);
        sortingValue.push_back(value);
      }

      Loc bestMove = Board::NULL_LOC;
      if(sortingValue.size() > 0) {
        double bestSortingValue = -1e100;
        for(int i = 0; i<sortingValue.size(); i++) {
          if(sortingValue[i] > bestSortingValue) {
            bestSortingValue = sortingValue[i];
            bestMove = moves[i].move;
          }
        }
      }

      if(enableHints)
        sample.hintLoc = bestMove;

      double bookWLValue = node.recursiveValues().winLossValue;
      double bookWinChance = std::max(0.0, std::min(1.0, 0.5 * (bookWLValue + 1.0)));
      double bookLossChance = std::max(0.0, std::min(1.0, 0.5 * (-bookWLValue + 1.0)));

      double policySurprise = 0.0;
      double valueSurpriseIrreducible = 0.0;
      double valueSurpriseTotal = 0.0;
      const Board& board = hist.getRecentBoard(0);
      for(int sym = 0; sym<SymmetryHelpers::NUM_SYMMETRIES; sym++) {
        MiscNNInputParams nnInputParams;
        nnInputParams.symmetry = sym;
        NNResultBuf buf;
        bool skipCache = true; //Always ignore cache so that we use the desired symmetry
        bool includeOwnerMap = false;
        if(policySurpriseWeight > 0 || valueSurpriseWeight > 0)
          nnEval->evaluate(board,hist,pla,nnInputParams,buf,skipCache,includeOwnerMap);

        if(policySurpriseWeight > 0) {
          if(bestMove != Board::NULL_LOC) {
            double policyProb = buf.result->policyProbs[NNPos::locToPos(bestMove,board.x_size,nnEval->getNNXLen(),nnEval->getNNYLen())];
            testAssert(policyProb >= 0.0 && policyProb <= 1.0);
            policySurprise += -1.0 / (double)SymmetryHelpers::NUM_SYMMETRIES * log(policyProb + 1e-30);
          }
        }

        if(valueSurpriseWeight > 0) {
          double wlValue = (double)buf.result->whiteWinProb - (double)buf.result->whiteLossProb;
          double winChance = std::max(0.0, std::min(1.0, 0.5 * (wlValue + 1.0)));
          double lossChance = std::max(0.0, std::min(1.0, 0.5 * (-wlValue + 1.0)));

          valueSurpriseIrreducible += -1.0 / (double)SymmetryHelpers::NUM_SYMMETRIES * (
            bookWinChance * log(bookWinChance + 1e-30) + bookLossChance * log(bookLossChance + 1e-30)
          );
          valueSurpriseTotal += -1.0 / (double)SymmetryHelpers::NUM_SYMMETRIES * (
            bookWinChance * log(winChance + 1e-30) + bookLossChance * log(lossChance + 1e-30)
          );
        }
      }

      double weightFromConstant = constantWeight;
      double weightFromDepth = exp(-(double)depth / depthWeightScale) * depthWeight;
      double weightFromPolicySurprise = policySurprise * policySurpriseWeight;
      double weightFromValueSurpriseIrreducible = valueSurpriseIrreducible * valueSurpriseWeight;
      double weightFromValueSurpriseDivergence = (valueSurpriseTotal - valueSurpriseIrreducible) * valueSurpriseWeight;

      double weight = weightFromConstant + weightFromDepth + weightFromPolicySurprise + weightFromValueSurpriseIrreducible + weightFromValueSurpriseDivergence;
      sample.weight = weight;

      std::lock_guard<std::mutex> lock(statsLock);

      if(sample.weight >= minWeight) {
        posWriter.writePos(sample);

        totalWeightFromConstant += weightFromConstant;
        totalWeightFromDepth += weightFromDepth;
        totalWeightFromPolicySurprise += weightFromPolicySurprise;
        totalWeightFromValueSurpriseIrreducible += weightFromValueSurpriseIrreducible;
        totalWeightFromValueSurpriseDivergence += weightFromValueSurpriseDivergence;

        numPositionsWritten += 1;
      }

      numPositionsProcessed += 1;
      if(numPositionsProcessed % 20000 == 0)
        logger.write(
          "Num positions processed: " +
          Global::intToString(numPositionsProcessed) + "/" + Global::intToString(depthByHash.size()) + ", written " + Global::intToString(numPositionsWritten)
        );
    }
  };

  vector<std::thread> threads;
  threads.reserve(numThreads);
  for(int threadIdx = 0; threadIdx<numThreads; threadIdx++) {
    threads.emplace_back(processPoses, threadIdx);
  }
  for(int threadIdx = 0; threadIdx<numThreads; threadIdx++) {
    threads[threadIdx].join();
  }
  threads.clear();

  posWriter.flushAndStop();

  logger.write("totalWeightFromConstant " + Global::doubleToString(totalWeightFromConstant));
  logger.write("totalWeightFromDepth " + Global::doubleToString(totalWeightFromDepth));
  logger.write("totalWeightFromPolicySurprise " + Global::doubleToString(totalWeightFromPolicySurprise));
  logger.write("totalWeightFromValueSurpriseIrreducible " + Global::doubleToString(totalWeightFromValueSurpriseIrreducible));
  logger.write("totalWeightFromValueSurpriseDivergence " + Global::doubleToString(totalWeightFromValueSurpriseDivergence));
  logger.write("numPositionsWritten " + Global::intToString(numPositionsWritten));

  delete book;
  ScoreValue::freeTables();
  logger.write("DONE");
  return 0;
}

int MainCmds::comparebooks(const vector<string>& args) {
  Board::initHash();
  ScoreValue::initTables();

  string bookFile1;
  string bookFile2;
  double winLossThreshold;
  double scoreThreshold;
  try {
    KataGoCommandLine cmd("Compare two books and find positions with significant value differences");

    TCLAP::ValueArg<string> bookFile1Arg("","book1","First book file to compare",true,string(),"FILE");
    TCLAP::ValueArg<string> bookFile2Arg("","book2","Second book file to compare",true,string(),"FILE");
    TCLAP::ValueArg<double> winLossThresholdArg("","winloss-threshold","Minimum winLossValue difference to report",false,0.1,"THRESHOLD");
    TCLAP::ValueArg<double> scoreThresholdArg("","score-threshold","Minimum scoreMean difference to report",false,1.0,"THRESHOLD");
    cmd.add(bookFile1Arg);
    cmd.add(bookFile2Arg);
    cmd.add(winLossThresholdArg);
    cmd.add(scoreThresholdArg);

    cmd.parseArgs(args);

    bookFile1 = bookFile1Arg.getValue();
    bookFile2 = bookFile2Arg.getValue();
    winLossThreshold = winLossThresholdArg.getValue();
    scoreThreshold = scoreThresholdArg.getValue();
  }
  catch (TCLAP::ArgException &e) {
    cerr << "Error: " << e.error() << " for argument " << e.argId() << endl;
    return 1;
  }

  const bool logToStdout = false;
  const bool logToStderr = true;
  const bool logTime = false;
  Logger logger(nullptr, logToStdout, logToStderr, logTime);

  Book* book1;
  Book* book2;
  {
    logger.write("Loading first book");
    book1 = Book::loadFromFile(bookFile1);
    logger.write("Loaded first book with " + Global::uint64ToString(book1->size()) + " nodes from " + bookFile1);
    logger.write("Book1 version = " + Global::intToString(book1->bookVersion));

    logger.write("Loading second book");
    book2 = Book::loadFromFile(bookFile2);
    logger.write("Loaded second book with " + Global::uint64ToString(book2->size()) + " nodes from " + bookFile2);
    logger.write("Book2 version = " + Global::intToString(book2->bookVersion));
  }

  if(
    book1->initialBoard.x_size != book2->initialBoard.x_size ||
    book1->initialBoard.y_size != book2->initialBoard.y_size ||
    book1->repBound != book2->repBound ||
    book1->initialRules != book2->initialRules ||
    book1->historyModes != book2->historyModes
  ) {
    logger.write("ERROR: Books have different board sizes, rep bounds, rules, or BoardHistoryModes");
    delete book1;
    delete book2;
    return 1;
  }

  book1->recomputeEverything();
  book2->recomputeEverything();

  if(book1->size() > book2->size()) {
    std::swap(book1,book2);
  }


  // CSV header
  cout << "hash,winLossDelta,scoreDelta,winLoss1,winLoss2,score1,score2,moveDepth,moveHistory" << endl;

  std::vector<SymBookNode> allNodes1 = book1->getAllNodes();
  logger.write("Comparing positions...");
  int64_t numCommonPositions = 0;
  int64_t numReported = 0;

  for(SymBookNode node1: allNodes1) {
    ConstSymBookNode constNode1(node1);
    BookHash hash = constNode1.hash();

    ConstSymBookNode constNode2 = book2->getByHash(hash);
    if(constNode2.isNull()) {
      continue;
    }

    numCommonPositions++;

    const RecursiveBookValues& values1 = constNode1.recursiveValues();
    const RecursiveBookValues& values2 = constNode2.recursiveValues();

    double winLossDelta = std::abs(values1.winLossValue - values2.winLossValue);
    double scoreDelta = std::abs(values1.scoreMean - values2.scoreMean);

    if(winLossDelta >= winLossThreshold || scoreDelta >= scoreThreshold) {
      BoardHistory hist;
      std::vector<Loc> moveHistory;
      bool suc = constNode1.getBoardHistoryReachingHere(hist, moveHistory);

      if(!suc) {
        logger.write("WARNING: Failed to get board history for hash " + hash.toString());
        continue;
      }

      std::ostringstream moveHistoryStream;
      for(size_t i = 0; i < moveHistory.size(); i++) {
        if(i > 0) moveHistoryStream << " ";
        moveHistoryStream << Location::toString(moveHistory[i], book1->initialBoard);
      }

      cout << hash.toString() << ","
           << winLossDelta << ","
           << scoreDelta << ","
           << values1.winLossValue << ","
           << values2.winLossValue << ","
           << values1.scoreMean << ","
           << values2.scoreMean << ","
           << hist.moveHistory.size() << ","
           << moveHistoryStream.str() << endl;

      numReported++;
    }

    if(numCommonPositions % 10000 == 0) {
      logger.write("Processed " + Global::int64ToString(numCommonPositions) + " common positions, reported " + Global::int64ToString(numReported));
    }
  }

  logger.write("Total common positions: " + Global::int64ToString(numCommonPositions));
  logger.write("Positions reported: " + Global::int64ToString(numReported));

  delete book1;
  delete book2;
  ScoreValue::freeTables();
  logger.write("DONE");
  return 0;
}

int MainCmds::findbookbottlenecks(const vector<string>& args) {
  Board::initHash();
  ScoreValue::initTables();

  string bookFile;
  string outputJsonlFile;
  double maxDepth;
  double minVisits;
  double addWLChangeToDepthFactor;
  double winLossDelta;
  double discretizationIncrement;
  int numThreads;

  try {
    KataGoCommandLine cmd("Find points where book values depend on few leaves");

    TCLAP::ValueArg<string> bookFileArg("","book-file","Book file to analyze",true,string(),"FILE");
    TCLAP::ValueArg<string> outputJsonlFileArg("","output-jsonl","Output JSONL file path",true,string(),"FILE");
    TCLAP::ValueArg<double> maxDepthArg("","max-depth","Maximum depth from root to analyze",true,0.0,"N");
    TCLAP::ValueArg<double> minVisitsArg("","min-visits","Min visits for nodes to analyze",true,0.0,"N");
    TCLAP::ValueArg<double> addWLChangeToDepthFactorArg("","add-wlchange-to-depth-factor","Count a change of this much WL (double for two-sided mistakes) as this much depth",true,0.0,"N");
    TCLAP::ValueArg<double> winLossDeltaArg("","winloss-delta","Winloss delta to analyze",true,0.0,"DELTA");
    TCLAP::ValueArg<double> discretizationIncrementArg("","discretization-increment","Discretization increment for thresholds",true,0.0,"INCREMENT");
    TCLAP::ValueArg<int> numThreadsArg("","num-threads","Number of threads to use",false,1,"N");

    cmd.add(bookFileArg);
    cmd.add(outputJsonlFileArg);
    cmd.add(maxDepthArg);
    cmd.add(minVisitsArg);
    cmd.add(addWLChangeToDepthFactorArg);
    cmd.add(winLossDeltaArg);
    cmd.add(discretizationIncrementArg);
    cmd.add(numThreadsArg);

    cmd.parseArgs(args);

    bookFile = bookFileArg.getValue();
    outputJsonlFile = outputJsonlFileArg.getValue();
    maxDepth = maxDepthArg.getValue();
    minVisits = minVisitsArg.getValue();
    addWLChangeToDepthFactor = addWLChangeToDepthFactorArg.getValue();
    winLossDelta = winLossDeltaArg.getValue();
    discretizationIncrement = discretizationIncrementArg.getValue();
    numThreads = numThreadsArg.getValue();
  }
  catch (TCLAP::ArgException &e) {
    cerr << "Error: " << e.error() << " for argument " << e.argId() << endl;
    return 1;
  }
  if(!(discretizationIncrement > 0.0) || !std::isfinite(discretizationIncrement)) {
    cerr << "Error: -discretization-increment must be greater than 0" << endl;
    return 1;
  }

  const bool logToStdout = true;
  const bool logToStderr = false;
  const bool logTime = false;
  Logger logger(nullptr, logToStdout, logToStderr, logTime);

  MutexPool mutexPool(1 << 17);

  Book* book;
  {
    logger.write("Loading book");
    book = Book::loadFromFile(bookFile, numThreads);
    logger.write("Loaded book with " + Global::uint64ToString(book->size()) + " nodes from " + bookFile);
    logger.write("Book version = " + Global::intToString(book->bookVersion));
  }

  book->recomputeEverythingMultiThreaded(mutexPool,numThreads);

  struct NodeAndDepthInfo {
    ConstSymBookNode node;
    int depth;
    double wlIncrease;
    double wlDecrease;
    double effectiveDepth;
    NodeAndDepthInfo() = default;
    NodeAndDepthInfo(ConstSymBookNode n, int d, double wli, double wld, double ed): node(n), depth(d), wlIncrease(wli), wlDecrease(wld), effectiveDepth(ed) {}
  };

  struct ThresholdGroup {
    double threshold;
    bool increasing;
    std::vector<NodeAndDepthInfo> nodesToCheck;
    ThresholdGroup() = default;
    ThresholdGroup(double t, bool inc): threshold(t), increasing(inc) {}
  };

  logger.write("Collecting nodes up to depth " + Global::doubleToString(maxDepth));

  std::map<double, ThresholdGroup> groupsByThresholdIncreasing;
  std::map<double, ThresholdGroup> groupsByThresholdDecreasing;

  int64_t numNodesCollected = 0;
  {
    std::vector<NodeAndDepthInfo> nodesToExplore;
    std::set<BookHash> visited;
    nodesToExplore.emplace_back(book->getRoot(), 0, 0.0, 0.0, 0.0);

    for(size_t i = 0; i<nodesToExplore.size(); i++) {
      NodeAndDepthInfo info = nodesToExplore[i];
      if(info.effectiveDepth > maxDepth)
        continue;

      ConstSymBookNode node = info.node;
      if(node.recursiveValues().visits < minVisits)
        continue;

      BookHash hash = node.hash();
      if(contains(visited,hash))
        continue;
      visited.insert(hash);

      // Calculate thresholds for this node, rounding to nearest increment
      double currentWinLoss = node.recursiveValues().winLossValue;
      double targetIncreasing = currentWinLoss + winLossDelta;
      double roundedIncreasing = std::ceil(targetIncreasing / discretizationIncrement) * discretizationIncrement;
      double targetDecreasing = currentWinLoss - winLossDelta;
      double roundedDecreasing = std::floor(targetDecreasing / discretizationIncrement) * discretizationIncrement;
      // Accumulate for processing
      if(roundedIncreasing < 1.0) {
        auto iter = groupsByThresholdIncreasing.find(roundedIncreasing);
        if(iter == groupsByThresholdIncreasing.end()) {
          groupsByThresholdIncreasing[roundedIncreasing] = ThresholdGroup(roundedIncreasing, true);
          iter = groupsByThresholdIncreasing.find(roundedIncreasing);
        }
        iter->second.nodesToCheck.push_back(info);
      }
      if(roundedDecreasing > -1.0) {
        auto iter = groupsByThresholdDecreasing.find(roundedDecreasing);
        if(iter == groupsByThresholdDecreasing.end()) {
          groupsByThresholdDecreasing[roundedDecreasing] = ThresholdGroup(roundedDecreasing, false);
          iter = groupsByThresholdDecreasing.find(roundedDecreasing);
        }
        iter->second.nodesToCheck.push_back(info);
      }

      std::vector<BookMove> moves = node.getUniqueMovesInBook();
      for(size_t j = 0; j < moves.size(); j++) {
        NodeAndDepthInfo newInfo;
        newInfo.node = node.follow(moves[j].move);
        newInfo.depth = info.depth+1;
        newInfo.wlIncrease = info.wlIncrease;
        newInfo.wlDecrease = info.wlDecrease;
        double newWinLoss = newInfo.node.recursiveValues().winLossValue;
        if(newWinLoss > currentWinLoss)
          newInfo.wlIncrease += newWinLoss - currentWinLoss;
        else
          newInfo.wlDecrease += currentWinLoss - newWinLoss;
        newInfo.effectiveDepth = newInfo.depth + addWLChangeToDepthFactor * (newInfo.wlIncrease + newInfo.wlDecrease + std::min(newInfo.wlIncrease, newInfo.wlDecrease));

        nodesToExplore.push_back(newInfo);
      }

      numNodesCollected += 1;
      if(numNodesCollected % 10000 == 0)
        logger.write("Num nodes collected: " + Global::intToString(numNodesCollected));
    }
  }

  logger.write("Collected " + Global::int64ToString(numNodesCollected) + " book nodes");
  logger.write("Created " + Global::intToString(groupsByThresholdIncreasing.size()) + " increasing threshold groups");
  logger.write("Created " + Global::intToString(groupsByThresholdDecreasing.size()) + " decreasing threshold groups");

  // Combine all groups into a single vector
  std::vector<ThresholdGroup> allGroups;
  allGroups.reserve(groupsByThresholdIncreasing.size());
  for(auto& pair : groupsByThresholdIncreasing) {
    allGroups.push_back(pair.second);
  }
  for(auto& pair : groupsByThresholdDecreasing) {
    allGroups.push_back(pair.second);
  }

  // Open output file
  std::ofstream outputFile;
  FileUtils::open(outputFile, outputJsonlFile);
  std::mutex outputMutex;
  std::atomic<int64_t> entriesWritten(0);

  // Processes a whole group
  auto processGroup = [&](int threadIdx, size_t groupIdx) {
    (void)threadIdx;

    const ThresholdGroup& group = allGroups[groupIdx];

    // Sharing caches for this entire group is safe because the whole group has the same threshold and
    // is all increasing or all decreasing.
    std::map<BookHash, double> costCache;
    std::map<BookHash, Book::MinCostResult> resultCache;

    // Ignore if the total cost to prove the new value is more than this.
    const double pruneOverCost = 1000.0;
    auto costFunc = [&book,&group,winLossDelta](ConstSymBookNode node) -> double {
      double cost = node.totalExpansionCost() * 1.2 - node.minCostFromRoot() * 0.2;
      if(cost > 1.0)
        cost = std::pow(cost,1.30);

      double thisWL = node.thisValuesNotInBook().winLossValue;
      if(node.canReExpand() && node.recursiveValues().visits <= book->getParams().maxVisitsForReExpansion)
        thisWL = node.recursiveValues().winLossValue;

      auto transformWL = [](double wl) {
        return wl * wl * wl * wl * wl + wl;
      };

      // Augment the cost based on how far the value is away from the threshold, in transformed space.
      double transformedWLDifference;
      if(group.increasing)
        transformedWLDifference = transformWL(group.threshold) - transformWL(thisWL);
      else
        transformedWLDifference = transformWL(thisWL) - transformWL(group.threshold);
      cost *= 0.5 + std::max(0.0, 0.5 * transformedWLDifference / winLossDelta);

      return cost;
    };
    auto edgeCost = [](ConstSymBookNode node, const BookMove& edgeMove) noexcept -> double {
      (void)node;
      (void)edgeMove;
      return 0.0;
    };

    for(const NodeAndDepthInfo& info : group.nodesToCheck) {
      ConstSymBookNode node = info.node;
      BookHash nodeHash = node.hash();
      if(node.isNull())
        throw StringError("Book node not found for hash that should exist, book may be corrupted");

      Book::MinCostResult result = book->computeMinCostToChangeWinLoss(
        node,
        costFunc,
        edgeCost,
        group.threshold,
        group.increasing,
        pruneOverCost,
        costCache,
        resultCache
      );
      if(result.totalCost > pruneOverCost) {
        logger.write("Not writing node with cost " + Global::doubleToString(result.totalCost));
        continue;
      }

      // Optimize symmetries so that the output and logging all ends up using
      // a symmetry where the node and the nodes to change overlap well.
      std::vector<SymBookNode> nodesToOptimize;
      nodesToOptimize.push_back(book->getByHash(nodeHash));
      for(const BookHash& hashToChange: result.nodes) {
        nodesToOptimize.push_back(book->getByHash(hashToChange));
      }
      optimizeSymmetriesInplace(nodesToOptimize, NULL, logger);

      // Use the optimized node for the rest of the processing
      SymBookNode optimizedNode = nodesToOptimize[0];

      BoardHistory hist;
      std::vector<Loc> moveHistory;
      bool suc = optimizedNode.getBoardHistoryReachingHere(hist, moveHistory);
      if(!suc)
        throw StringError("Failed to get board history reaching node in book, book may be corrupted");

      nlohmann::json jsonEntry;
      jsonEntry["hash"] = nodeHash.toString();
      jsonEntry["bookCost"] = optimizedNode.minCostFromRoot();
      jsonEntry["visits"] = optimizedNode.recursiveValues().visits;
      jsonEntry["adjustedVisits"] = optimizedNode.recursiveValues().adjustedVisits;
      jsonEntry["depth"] = info.depth;
      jsonEntry["effectiveDepth"] = info.effectiveDepth;
      jsonEntry["wlIncrease"] = info.wlIncrease;
      jsonEntry["wlDecrease"] = info.wlDecrease;
      jsonEntry["minCost"] = result.totalCost;
      jsonEntry["currentWL"] = optimizedNode.recursiveValues().winLossValue;
      jsonEntry["threshold"] = group.threshold;
      jsonEntry["increasing"] = group.increasing;

      std::vector<std::string> nodesToChangeList;
      nodesToChangeList.reserve(result.nodes.size());
      for(const BookHash& h: result.nodes)
        nodesToChangeList.push_back(h.toString());
      jsonEntry["minSetToChange"] = nodesToChangeList;
      std::vector<int> nodesToChangeBranchCountsList;
      nodesToChangeBranchCountsList.reserve(result.nodes.size());
      for(const BookHash& h: result.nodes)
        nodesToChangeBranchCountsList.push_back(book->getByHash(h).numUniqueMovesInBook());
      jsonEntry["minSetToChangeBranchCounts"] = nodesToChangeBranchCountsList;

      std::vector<std::string> moveHistoryStrings;
      moveHistoryStrings.reserve(moveHistory.size());
      for(Loc move: moveHistory)
        moveHistoryStrings.push_back(Location::toString(move, book->initialBoard));
      jsonEntry["moveHistory"] = moveHistoryStrings;

      std::vector<std::vector<std::string>> moveHistoryToChangeStringss;
      for(size_t i = 0; i < result.nodes.size(); i++) {
        // Use the optimized version from nodesToOptimize[i+1] (offset by 1 since [0] is the main node)
        SymBookNode optimizedNodeToChange = nodesToOptimize[i + 1];
        BoardHistory histToChange;
        std::vector<Loc> moveHistoryToChange;
        bool suc2 = optimizedNodeToChange.getBoardHistoryReachingHere(histToChange, moveHistoryToChange);
        if(!suc2)
          throw StringError("Failed to get board history reaching node in book, book may be corrupted");

        std::vector<std::string> moveHistoryToChangeStrings;
        moveHistoryToChangeStrings.reserve(moveHistoryToChange.size());
        for(Loc move : moveHistoryToChange)
          moveHistoryToChangeStrings.push_back(Location::toString(move, book->initialBoard));
        moveHistoryToChangeStringss.push_back(moveHistoryToChangeStrings);
      }
      jsonEntry["moveHistoryToChangeStrings"] = moveHistoryToChangeStringss;

      {
        std::lock_guard<std::mutex> lock(outputMutex);
        outputFile << jsonEntry.dump() << "\n";
      }

      // Logging output
      {
        std::ostringstream out;

        out << ("\n========================================") << endl;
        out << "Node: " << nodeHash.toString() << endl;
        out << "BookCost: " << optimizedNode.minCostFromRoot() << endl;
        out << "Visits: " << optimizedNode.recursiveValues().visits << endl;
        out << "AdjustedVisits: " << optimizedNode.recursiveValues().adjustedVisits << endl;
        out << "Current WinLoss: " << optimizedNode.recursiveValues().winLossValue << endl;
        out << ("Threshold: " + Global::doubleToString(group.threshold) + " (" + (group.increasing ? "increasing" : "decreasing") + ")") << endl;
        out << "Min Cost: " << result.totalCost << endl;
        for(Loc move : moveHistory)
          out << Location::toString(move, book->initialBoard) << " ";
        out << "\n";

        const Board& board = hist.getRecentBoard(0);
        Board::printBoard(out, board, Board::NULL_LOC, &(hist.moveHistory));

        out << ("Num nodes to change: " + Global::intToString((int)result.nodes.size())) << endl;
        for(size_t i = 0; i < result.nodes.size(); i++) {
          // Use the optimized version from nodesToOptimize[i+1] (offset by 1 since [0] is the main node)
          SymBookNode optimizedNodeToChange = nodesToOptimize[i + 1];
          BoardHistory histToChange;
          std::vector<Loc> moveHistoryToChange;
          bool suc2 = optimizedNodeToChange.getBoardHistoryReachingHere(histToChange, moveHistoryToChange);
          if(!suc2)
            throw StringError("Failed to get board history reaching node in book, book may be corrupted");

          for(Loc move : moveHistoryToChange)
            out << Location::toString(move, book->initialBoard) << " ";
          out << "\n";
        }

        logger.write(out.str());
      }

      int64_t currentEntries = entriesWritten.fetch_add(1) + 1;
      if(currentEntries % 100 == 0) {
        logger.write("Entries written: " + Global::int64ToString(currentEntries));
      }
    }
  };

  logger.write("Starting parallel processing with " + Global::intToString(numThreads) + " threads");
  Parallel::iterRange(numThreads, allGroups.size(), logger, processGroup);

  outputFile.close();
  logger.write("Total entries written: " + Global::int64ToString(entriesWritten.load()));

  delete book;
  ScoreValue::freeTables();
  logger.write("DONE");
  return 0;
}

int MainCmds::mergebookreeval(const vector<string>& args) {
  Board::initHash();
  ScoreValue::initTables();

  string bookFile;
  string reevalDir;
  string outputBookFile;
  int numThreads;
  bool reportOnly;
  try {
    KataGoCommandLine cmd(
      "Apply the results of genbook -reeval-out-dir to a book: replace every node's own values and the raw policy of "
      "every book move, recompute the book, and save it to a new file"
    );
    TCLAP::ValueArg<string> bookFileArg("","book-file","Book that was re-evaluated",true,string(),"FILE");
    TCLAP::ValueArg<string> reevalDirArg("","reeval-dir","Directory of chunk files written by genbook -reeval-out-dir",true,string(),"DIR");
    TCLAP::ValueArg<string> outputBookFileArg("","output-book-file","Book file to write, must differ from -book-file",false,string(),"FILE");
    TCLAP::ValueArg<int> numThreadsArg("","num-threads","Number of threads for loading and recomputing the book",false,1,"N");
    TCLAP::SwitchArg reportOnlyArg(
      "","report-only",
      "Only compare the chunk files present so far against the book's current values and report the differences, "
      "without requiring all nodes to be covered and without saving"
    );
    cmd.add(bookFileArg);
    cmd.add(reevalDirArg);
    cmd.add(outputBookFileArg);
    cmd.add(numThreadsArg);
    cmd.add(reportOnlyArg);
    cmd.parseArgs(args);
    bookFile = bookFileArg.getValue();
    reevalDir = reevalDirArg.getValue();
    outputBookFile = outputBookFileArg.getValue();
    numThreads = numThreadsArg.getValue();
    reportOnly = reportOnlyArg.getValue();
  }
  catch (TCLAP::ArgException &e) {
    cerr << "Error: " << e.error() << " for argument " << e.argId() << endl;
    return 1;
  }
  if(!reportOnly && outputBookFile == "") {
    cerr << "Error: -output-book-file is required unless -report-only is given" << endl;
    return 1;
  }
  if(!reportOnly && FileUtils::weaklyCanonical(bookFile) == FileUtils::weaklyCanonical(outputBookFile)) {
    cerr << "Error: -output-book-file must differ from -book-file" << endl;
    return 1;
  }

  const bool logToStdout = true;
  const bool logToStderr = false;
  const bool logTime = true;
  Logger logger(nullptr, logToStdout, logToStderr, logTime);

  logger.write("Loading book");
  Book* book = Book::loadFromFile(bookFile, numThreads);
  logger.write("Loaded book with " + Global::uint64ToString(book->size()) + " nodes from " + bookFile);
  const Board initialBoard = book->getInitialHist().getRecentBoard(0);
  const double rootWinLossBefore = book->getRoot().recursiveValues().winLossValue;
  const double rootScoreBefore = book->getRoot().recursiveValues().scoreMean;

  std::vector<string> chunkFiles;
  for(const string& name: FileUtils::listFiles(reevalDir)) {
    if(Global::isPrefix(name,"chunk") && Global::isSuffix(name,".txt"))
      chunkFiles.push_back(reevalDir + "/" + name);
  }
  std::sort(chunkFiles.begin(), chunkFiles.end());
  logger.write("Found " + Global::uint64ToString(chunkFiles.size()) + " chunk files in " + reevalDir);

  // Differences between the new values and the book's current ones, for logging.
  struct DiffStat {
    int64_t count = 0;
    double sum = 0.0;
    double max = 0.0;
    void add(double newValue, double oldValue) {
      double d = std::fabs(newValue - oldValue);
      count += 1;
      sum += d;
      max = std::max(max, d);
    }
    string toString() const {
      return "mean " + Global::strprintf("%.6g", sum / std::max((int64_t)1,count)) + " max " + Global::strprintf("%.6g", max) +
        " (n=" + Global::int64ToString(count) + ")";
    }
  };
  DiffStat winLossDiff, scoreDiff, sharpScoreDiff, winLossErrorDiff, maxPolicyDiff, visitsDiff, weightDiff, rawPolicyDiff;
  std::map<string,int64_t> countByKind;

  std::set<BookHash> applied;
  std::map<string,string> runIdentity;
  for(const string& chunkFile: chunkFiles) {
    std::map<string,string> header;
    std::vector<string> nodeLines;
    string problem = readReevalChunkFile(chunkFile, header, nodeLines);
    if(problem != "")
      throw IOError("Chunk file " + chunkFile + " is incomplete or damaged: " + problem);
    checkReevalRunKeysPresent(chunkFile, header);
    // All chunks must come from the same re-evaluation run of this book.
    if(runIdentity.size() == 0) {
      for(const string& key: REEVAL_RUN_KEYS)
        runIdentity[key] = header[key];
      if(runIdentity["numnodes"] != Global::uint64ToString(book->size()))
        throw IOError(chunkFile + " was made from a book with " + runIdentity["numnodes"] + " nodes, but this book has " + Global::uint64ToString(book->size()));
      logger.write(
        "Chunks are from model " + runIdentity["model"] + ", human model " + runIdentity["humanmodel"] + ", maxVisitsForLeaves " +
        runIdentity["maxvisitsforleaves"] + ", maxVisits " + runIdentity["maxvisits"] + ", numSearchThreads " +
        runIdentity["numsearchthreads"] + " (prior " + runIdentity["priornumsearchthreads"] + "), chunk size " + runIdentity["chunksize"]
      );
    }
    for(const string& key: REEVAL_RUN_KEYS) {
      if(header[key] != runIdentity[key])
        throw IOError(chunkFile + " has " + key + "=" + header[key] + " but earlier chunk files have " + key + "=" + runIdentity[key]);
    }

    for(const string& nodeLine: nodeLines) {
      std::vector<string> pieces = Global::split(nodeLine, ' ');
      if(pieces.size() < 12)
        throw IOError("Malformed line in " + chunkFile + ": " + nodeLine);
      if(pieces[1] != "S" && pieces[1] != "X" && pieces[1] != "T")
        throw IOError("Unknown node kind " + pieces[1] + " in " + chunkFile + ": " + nodeLine);
      BookHash hash = BookHash::ofString(pieces[0]);
      SymBookNode node = book->getByHash(hash);
      if(node.isNull())
        throw IOError("Node " + pieces[0] + " in " + chunkFile + " is not in the book");
      if(applied.find(hash) != applied.end())
        throw IOError("Node " + pieces[0] + " appears more than once in the chunk files");
      applied.insert(hash);

      BookValues& v = node.thisValuesNotInBook();
      countByKind[pieces[1]] += 1;
      if(pieces[1] == "S") {
        winLossDiff.add(Global::stringToDouble(pieces[2]), v.winLossValue);
        scoreDiff.add(Global::stringToDouble(pieces[3]), v.scoreMean);
        sharpScoreDiff.add(Global::stringToDouble(pieces[4]), v.sharpScoreMeanRaw);
        winLossErrorDiff.add(Global::stringToDouble(pieces[5]), v.winLossError);
        maxPolicyDiff.add(Global::stringToDouble(pieces[8]), v.maxPolicy);
        weightDiff.add(Global::stringToDouble(pieces[9]), v.weight);
        visitsDiff.add(Global::stringToDouble(pieces[10]), v.visits);
      }
      std::map<Loc,double> oldRawPolicyByLoc;
      for(const BookMove& move: node.getUniqueMovesInBook())
        oldRawPolicyByLoc[move.move] = move.rawPolicy;
      v.winLossValue = Global::stringToDouble(pieces[2]);
      v.scoreMean = Global::stringToDouble(pieces[3]);
      v.sharpScoreMeanRaw = Global::stringToDouble(pieces[4]);
      v.sharpScoreMeanClamped = v.sharpScoreMeanRaw;
      v.winLossError = Global::stringToDouble(pieces[5]);
      v.scoreError = Global::stringToDouble(pieces[6]);
      v.scoreStdev = Global::stringToDouble(pieces[7]);
      v.maxPolicy = Global::stringToDouble(pieces[8]);
      v.weight = Global::stringToDouble(pieces[9]);
      v.visits = Global::stringToDouble(pieces[10]);

      const int numMoves = Global::stringToInt(pieces[11]);
      if((int)pieces.size() != 12 + numMoves || numMoves != node.numUniqueMovesInBook())
        throw IOError("Move count mismatch for node " + pieces[0] + " in " + chunkFile);
      std::set<Loc> locsSeen;
      for(int m = 0; m < numMoves; m++) {
        std::vector<string> locAndPolicy = Global::split(pieces[12+m], ':');
        if(locAndPolicy.size() != 2)
          throw IOError("Malformed move entry for node " + pieces[0] + " in " + chunkFile);
        Loc loc;
        if(!Location::tryOfString(locAndPolicy[0], initialBoard, loc))
          throw IOError("Could not parse move " + locAndPolicy[0] + " for node " + pieces[0] + " in " + chunkFile);
        // Every book move of the node must appear exactly once, so that none keeps its old policy.
        if(!contains(oldRawPolicyByLoc, loc) || locsSeen.count(loc) > 0)
          throw IOError("Move " + locAndPolicy[0] + " is missing from the book or listed twice for node " + pieces[0] + " in " + chunkFile);
        locsSeen.insert(loc);
        const double rawPolicy = Global::stringToDouble(locAndPolicy[1]);
        rawPolicyDiff.add(rawPolicy, oldRawPolicyByLoc[loc]);
        if(!node.setRawPolicyOfMoveInBook(loc, rawPolicy))
          throw IOError("Move " + locAndPolicy[0] + " is not in the book at node " + pieces[0]);
      }
    }
  }

  logger.write("Read " + Global::uint64ToString(applied.size()) + " of " + Global::uint64ToString(book->size()) + " nodes");
  for(const auto& kv: countByKind)
    logger.write("  kind " + kv.first + ": " + Global::int64ToString(kv.second) + " nodes");
  logger.write("Absolute change from the book's current values, searched nodes only:");
  logger.write("  winloss " + winLossDiff.toString());
  logger.write("  score " + scoreDiff.toString());
  logger.write("  sharp score " + sharpScoreDiff.toString());
  logger.write("  winloss error " + winLossErrorDiff.toString());
  logger.write("  max remaining policy " + maxPolicyDiff.toString());
  logger.write("  visits " + visitsDiff.toString());
  logger.write("  weight " + weightDiff.toString());
  logger.write("Absolute change of book moves' raw policy, all nodes: " + rawPolicyDiff.toString());
  if(reportOnly) {
    delete book;
    ScoreValue::freeTables();
    logger.write("DONE (report only, nothing saved)");
    return 0;
  }
  if(applied.size() != book->size())
    throw StringError(
      "Chunk files cover " + Global::uint64ToString(applied.size()) + " of " + Global::uint64ToString(book->size()) +
      " book nodes; finish the missing chunks before merging"
    );

  MutexPool mutexPool(1 << 17);
  book->recomputeEverythingMultiThreaded(mutexPool, numThreads);
  logger.write(
    "Root recursive values (white's perspective): winloss " + Global::doubleToString(rootWinLossBefore) + " -> " +
    Global::doubleToString(book->getRoot().recursiveValues().winLossValue) + ", score " + Global::doubleToString(rootScoreBefore) +
    " -> " + Global::doubleToString(book->getRoot().recursiveValues().scoreMean)
  );

  logger.write("Saving to " + outputBookFile);
  book->saveToFile(outputBookFile);
  // Keep the config and -override-config arguments that genbook saved next to the input book with the output book
  // too, so that later re-evaluation runs on the merged book can check against them. The re-evaluation is expected to
  // use the same search settings, but only warns if it does not.
  if(FileUtils::exists(bookFile + ".cfg")) {
    std::ofstream out;
    FileUtils::open(out, outputBookFile + ".cfg");
    out << FileUtils::readFile(bookFile + ".cfg");
    out.close();
  }
  if(FileUtils::exists(bookFile + ".overrides.txt")) {
    std::ofstream out;
    FileUtils::open(out, outputBookFile + ".overrides.txt");
    out << FileUtils::readFile(bookFile + ".overrides.txt");
    out.close();
  }
  else {
    FileUtils::tryRemoveFile(outputBookFile + ".overrides.txt");
  }
  delete book;
  ScoreValue::freeTables();
  logger.write("DONE");
  return 0;
}
