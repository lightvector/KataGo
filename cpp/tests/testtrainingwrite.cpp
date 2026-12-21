#include "../tests/tests.h"

#include "../dataio/trainingwrite.h"
#include "../dataio/sgf.h"
#include "../neuralnet/nneval.h"
#include "../program/playutils.h"
#include "../program/play.h"
#include "../main.h"

using namespace std;
using namespace TestCommon;

static NNEvaluator* startNNEval(
  const string& modelFile, const string& seed, Logger& logger,
  int defaultSymmetry, bool inputsUseNHWC, bool useNHWC, bool useFP16
) {
  const string& modelName = modelFile;
  vector<int> gpuIdxByServerThread = {0};
  int maxBatchSize = 16;
  int nnXLen = NNPos::MAX_BOARD_LEN;
  int nnYLen = NNPos::MAX_BOARD_LEN;
  bool requireExactNNLen = false;
  int nnCacheSizePowerOfTwo = 16;
  int nnMutexPoolSizePowerOfTwo = 12;
  bool debugSkipNeuralNet = modelFile == "/dev/null";
  const string homeDataDirOverride = "";
  ConfigParser cfg;
#if defined(USE_EIGEN_BACKEND)
  //The Eigen backend only implements the NHWC float32 path and hard-errors on NCHW
  //(see eigenbackend.cpp). These tests default to useNHWC=false, which the GPU backends accept
  //but Eigen does not, so normalize here at the one choke point they all go through.
  if(!inputsUseNHWC) {
    cout << "Backend is Eigen, ignoring args and forcing inputsUseNHWC=true" << endl;
    inputsUseNHWC = true;
  }
  if(!useNHWC) {
    cout << "Backend is Eigen, ignoring args and forcing useNHWC=true" << endl;
    useNHWC = true;
  }
#endif
  //NHWC layout is no longer a generic NNEvaluator option; only the CUDA backend reads it (off cfg).
  //Route the test's useNHWC param into a cudaUseNHWC override so it still drives the CUDA layout.
  cfg.overrideKey("cudaUseNHWC", useNHWC ? "true" : "false");
  //The ONNX backend requires an explicit provider choice in real configs, so tests set cpu.
  cfg.overrideKey("onnxProvider", "cpu");
  int numNNServerThreadsPerModel = 1;
  bool nnRandomize = false;

  string expectedSha256 = "";
  NNEvaluator* nnEval = new NNEvaluator(
    modelName,
    modelFile,
    expectedSha256,
    &logger,
    maxBatchSize,
    nnXLen,
    nnYLen,
    requireExactNNLen,
    inputsUseNHWC,
    nnCacheSizePowerOfTwo,
    nnMutexPoolSizePowerOfTwo,
    debugSkipNeuralNet,
    homeDataDirOverride,
    useFP16 ? enabled_t::True : enabled_t::False,
    numNNServerThreadsPerModel,
    gpuIdxByServerThread,
    seed,
    nnRandomize,
    defaultSymmetry,
    cfg
  );

  nnEval->spawnServerThreads();
  return nnEval;
}

//Directly test that addRow records the reanalysis info in the expected global target channels.
static void runReanalysisRowChannelsTest() {
  cout << "Running reanalysis row channels test" << endl;

  int inputsVersion = 3;
  int maxRows = 4;
  int nnXLen = 5;
  int nnYLen = 5;
  TrainingWriteBuffers buffers(
    inputsVersion, maxRows, NNInputs::NUM_FEATURES_SPATIAL_V3, NNInputs::NUM_FEATURES_GLOBAL_V3, nnXLen, nnYLen, false
  );

  Board board(5,5);
  Player nextPla = P_BLACK;
  Rules rules = Rules::getTrompTaylorish();
  BoardHistory hist(board,nextPla,rules,0,BoardHistoryModes(false,false));

  vector<PolicyTargetMove> policyTarget;
  policyTarget.push_back(PolicyTargetMove(Board::PASS_LOC,1));
  vector<ValueTargets> whiteValueTargets(1);
  vector<QValueTargets> whiteQValueTargets(1);
  NNRawStats nnRawStats;
  nnRawStats.whiteWinLoss = 0.0;
  nnRawStats.whiteScoreMean = 0.0;
  nnRawStats.policyEntropy = 0.0;
  Rand rand("runReanalysisRowChannelsTest");

  auto addRowWith = [&](const ReanalysisData& reanalysisData) {
    buffers.addRow(
      board,hist,nextPla,
      hist,hist,
      0,
      1.0f,
      100,
      &policyTarget,
      NULL,
      0.5, 1.0, 1.0,
      whiteValueTargets,
      whiteQValueTargets,
      0,
      1.0f,
      1.0f,
      1.0f,
      nnRawStats,
      NULL,NULL,NULL,NULL,NULL,
      false,
      0,
      0.5,
      C_EMPTY,
      0.0,
      Hash128(),
      vector<ChangedNeuralNet*>(),
      false,
      0,
      FinishedGameData::MODE_NORMAL,
      NULL,
      rand,
      reanalysisData
    );
  };

  //Row 0: an ordinary row, not reanalyzed
  addRowWith(ReanalysisData());
  //Row 1: a reanalyzed row
  ReanalysisData reanalysisData;
  reanalysisData.wasReanalyzed = true;
  reanalysisData.usedOutcomeTargets = false;
  reanalysisData.selectionPolicySurprise = 0.25f;
  reanalysisData.selectionValueSurprise = 0.125f;
  reanalysisData.originalNumVisits = 137;
  addRowWith(reanalysisData);

  int numGlobalChannels = 80;
  const float* row0 = buffers.globalTargetsNC.data + 0 * numGlobalChannels;
  const float* row1 = buffers.globalTargetsNC.data + 1 * numGlobalChannels;
  testAssert(buffers.globalTargetsNC.getActualDataLen(2) == 2 * numGlobalChannels);

  testAssert(row0[63] == 3.0f);
  testAssert(row0[64] == 0.0f);
  testAssert(row0[65] == 0.0f);
  testAssert(row0[66] == 0.0f);
  testAssert(row0[67] == 0.0f);

  testAssert(row1[63] == 3.0f);
  testAssert(row1[64] == 1.0f);
  testAssert(row1[65] == 0.25f);
  testAssert(row1[66] == 0.125f);
  testAssert(row1[67] == 137.0f);

  for(int c = 68; c<70; c++) {
    testAssert(row0[c] == 0.0f);
    testAssert(row1[c] == 0.0f);
  }
  const float versionNumber = (float)Version::getKataGoVersionNumberForTrainingData();
  const float backendCode = (float)Version::getBackendCodeForTrainingData();
  testAssert(versionNumber >= 11900.0f);
  testAssert(backendCode >= 1.0f && backendCode <= 8.0f);
  testAssert(row0[70] == versionNumber);
  testAssert(row1[70] == versionNumber);
  testAssert(row0[71] == backendCode);
  testAssert(row1[71] == backendCode);
  for(int c = 72; c<80; c++) {
    testAssert(row0[c] == 0.0f);
    testAssert(row1[c] == 0.0f);
  }

  cout << "Reanalysis row channels test passed" << endl;
}

//C61, the bonus points still to come for the player to move, must agree with how the game's final score was computed,
//including an untaken button awarded when a game that hit the turn limit is scored.
static void runBonusPointsButtonTest() {
  cout << "Running bonus points button test" << endl;

  Rules rules = Rules::getTrompTaylorish();
  rules.hasButton = true;
  const Loc pass = Board::PASS_LOC;
  const Loc c3 = Location::getLoc(2,2,5);
  const Loc c2 = Location::getLoc(2,1,5);
  const Loc b3 = Location::getLoc(1,2,5);

  //Plays the moves from an empty board and returns the C61 values written for the rows at the start of the game
  //(black to move) and after the first move (white to move). Also returns the final white bonus score that self-play
  //would use for the score target, which for a game that is not finished comes from endAndScoreGameNow.
  auto run = [&](const vector<Loc>& moves, bool hitTurnLimit, float& c61AtStart, float& c61AfterFirst, float& finalWhiteBonus) {
    TrainingWriteBuffers buffers(3, 4, NNInputs::NUM_FEATURES_SPATIAL_V3, NNInputs::NUM_FEATURES_GLOBAL_V3, 5, 5, false);
    Board board(5,5);
    BoardHistory hist(board,P_BLACK,rules,0,BoardHistoryModes(false,false));
    vector<Board> boards;
    vector<BoardHistory> hists;
    Player pla = P_BLACK;
    for(Loc loc: moves) {
      boards.push_back(board);
      hists.push_back(hist);
      testAssert(hist.isLegal(board,loc,pla));
      hist.makeBoardMoveAssumeLegal(board,loc,pla,NULL);
      pla = getOpp(pla);
    }
    const BoardHistory endHist = hist;
    testAssert(endHist.isGameFinished == !hitTurnLimit);
    BoardHistory scoredHist = endHist;
    if(!scoredHist.isGameFinished)
      scoredHist.endAndScoreGameNow(board);
    finalWhiteBonus = scoredHist.scoringState.whiteBonusScore;

    vector<PolicyTargetMove> policyTarget;
    policyTarget.push_back(PolicyTargetMove(Board::PASS_LOC,1));
    vector<ValueTargets> whiteValueTargets(moves.size()+1);
    vector<QValueTargets> whiteQValueTargets(moves.size()+1);
    NNRawStats nnRawStats;
    nnRawStats.whiteWinLoss = 0.0;
    nnRawStats.whiteScoreMean = 0.0;
    nnRawStats.policyEntropy = 0.0;
    Rand rand("runBonusPointsButtonTest");
    for(int turn = 0; turn < 2; turn++) {
      buffers.addRow(
        boards[turn],hists[turn],hists[turn].presumedNextMovePla,
        hists[0],endHist,
        turn,
        1.0f,
        100,
        &policyTarget,
        NULL,
        0.5, 1.0, 1.0,
        whiteValueTargets,
        whiteQValueTargets,
        turn,
        1.0f,
        1.0f,
        1.0f,
        nnRawStats,
        NULL,NULL,NULL,NULL,NULL,
        false,
        0,
        0.5,
        C_EMPTY,
        0.0,
        Hash128(),
        vector<ChangedNeuralNet*>(),
        hitTurnLimit,
        0,
        FinishedGameData::MODE_NORMAL,
        NULL,
        rand,
        ReanalysisData()
      );
    }
    const int numGlobalChannels = 80;
    c61AtStart = buffers.globalTargetsNC.data[0 * numGlobalChannels + 61];
    c61AfterFirst = buffers.globalTargetsNC.data[1 * numGlobalChannels + 61];
  };

  float c61AtStart, c61AfterFirst, finalWhiteBonus;

  //Turn limit with the button untaken and white to move: white gets the button.
  run({c3,c2,b3}, true, c61AtStart, c61AfterFirst, finalWhiteBonus);
  testAssert(finalWhiteBonus == 0.5f);
  testAssert(c61AtStart == -0.5f);
  testAssert(c61AfterFirst == 0.5f);

  //Turn limit with the button untaken and black to move: black gets the button.
  run({c3,c2}, true, c61AtStart, c61AfterFirst, finalWhiteBonus);
  testAssert(finalWhiteBonus == -0.5f);
  testAssert(c61AtStart == 0.5f);
  testAssert(c61AfterFirst == -0.5f);

  //Turn limit after white took the button by passing first: already counted, nothing added.
  run({c3,pass,b3}, true, c61AtStart, c61AfterFirst, finalWhiteBonus);
  testAssert(finalWhiteBonus == 0.5f);
  testAssert(c61AtStart == -0.5f);
  testAssert(c61AfterFirst == 0.5f);

  //A finished game: white took the button with the first pass, then both passed to end the game.
  run({c3,pass,pass,pass}, false, c61AtStart, c61AfterFirst, finalWhiteBonus);
  testAssert(finalWhiteBonus == 0.5f);
  testAssert(c61AtStart == -0.5f);
  testAssert(c61AfterFirst == 0.5f);

  cout << "Bonus points button test passed" << endl;
}

//Training data rows record the KataGo version as a number, so the version string must always parse. A version
//string this cannot parse would otherwise only fail once the first training row is written.
void Tests::runTrainingDataVersionTests() {
  cout << "Running training data version tests" << endl;
  testAssert(Version::parseVersionNumberForTrainingData("1.19.0") == 11900);
  testAssert(Version::parseVersionNumberForTrainingData("0.0.1") == 1);
  testAssert(Version::parseVersionNumberForTrainingData("2.0.0") == 20000);
  testAssert(Version::parseVersionNumberForTrainingData("12.34.56") == 123456);
  testAssert(Version::parseVersionNumberForTrainingData("1.99.99") == 19999);

  const vector<string> badVersions = {
    "", "1", "1.19", "1.19.0.1", "1.19.0-rc1", "v1.19.0", "1.19.x", "1..0", "1.100.0", "1.19.100", "-1.19.0", "1.-1.0"
  };
  for(const string& version: badVersions) {
    bool threw = false;
    try {
      Version::parseVersionNumberForTrainingData(version);
    }
    catch(const StringError&) {
      threw = true;
    }
    if(!threw)
      throw StringError("Expected version to fail to parse: " + version);
  }

  testAssert(
    Version::getKataGoVersionNumberForTrainingData() ==
    Version::parseVersionNumberForTrainingData(Version::getKataGoVersion())
  );
  testAssert(Version::getKataGoVersionNumberForTrainingData() >= 11900);
  const int backendCode = Version::getBackendCodeForTrainingData();
  testAssert(backendCode >= 1 && backendCode <= 8);
  cout << "Training data version tests passed" << endl;
}

void Tests::runTrainingWriteTests() {
  bool inputsNHWC = true;
  bool useNHWC = false;
  TestCommon::overrideForBackends(inputsNHWC, useNHWC);

  cout << "Running training write tests" << endl;
  NeuralNet::globalInitialize();

  {
    const int versionNumber = Version::getKataGoVersionNumberForTrainingData();
    testAssert(versionNumber == Version::parseVersionNumberForTrainingData(Version::getKataGoVersion()));
    testAssert(versionNumber >= 11900);
    const int backendCode = Version::getBackendCodeForTrainingData();
    testAssert(backendCode >= 1 && backendCode <= 8);
  }

  runReanalysisRowChannelsTest();
  runBonusPointsButtonTest();

  int maxRows = 256;
  double firstFileMinRandProp = 1.0;
  int debugOnlyWriteEvery = 5;

  const bool logToStdout = true;
  const bool logToStderr = false;
  const bool logTime = false;
  Logger logger(nullptr, logToStdout, logToStderr, logTime);

  auto run = [&](
    const string& seedBase, const Rules& rules,
    double drawEquivalentWinsForWhite, int inputsVersion,
    int nnXLen, int nnYLen,
    int boardXLen, int boardYLen,
    bool cheapLongSgf
  ) {
    TrainingDataWriter dataWriter(&cout,true,inputsVersion, maxRows, firstFileMinRandProp, nnXLen, nnYLen, debugOnlyWriteEvery, seedBase+"dwriter");

    NNEvaluator* nnEval = startNNEval("/dev/null",seedBase+"nneval",logger,0,inputsNHWC,useNHWC,false);

    SearchParams params;
    params.maxVisits = cheapLongSgf ? 2 : 100;
    params.drawEquivalentWinsForWhite = drawEquivalentWinsForWhite;

    MatchPairer::BotSpec botSpec;
    botSpec.botIdx = 0;
    botSpec.botName = string("test");
    botSpec.nnEval = nnEval;
    botSpec.baseParams = params;

    Board initialBoard(boardXLen,boardYLen);
    Player initialPla = P_BLACK;
    int initialEncorePhase = 0;
    BoardHistory initialHist(initialBoard,initialPla,rules,initialEncorePhase,BoardHistoryModes(false,false));

    ExtraBlackAndKomi extraBlackAndKomi;
    extraBlackAndKomi.extraBlack = 0;
    extraBlackAndKomi.komiMean = rules.komi;
    extraBlackAndKomi.komiStdev = 0;
    bool doEndGameIfAllPassAlive = cheapLongSgf ? false : true;
    bool clearBotAfterSearch = true;
    int maxMovesPerGame = cheapLongSgf ? 200 : 40;
    auto shouldStop = []() noexcept { return false; };
    WaitableFlag* shouldPause = nullptr;
    PlaySettings playSettings;
    playSettings.initGamesWithPolicy = true;
    playSettings.policyInitAreaProp = 0.04;
    playSettings.sidePositionProb = 0.10;
    playSettings.forSelfPlay = true;
    Rand rand(seedBase+"play");
    OtherGameProperties otherGameProps;
    FinishedGameData* gameData = Play::runGame(
      initialBoard,initialPla,initialHist,extraBlackAndKomi,
      botSpec,botSpec,
      seedBase+"search",
      doEndGameIfAllPassAlive, clearBotAfterSearch,
      logger, false, false,
      maxMovesPerGame, shouldStop,
      shouldPause,
      playSettings, otherGameProps,
      rand,
      nullptr,
      nullptr
    );

    cout << "seedBase: " << seedBase << endl;
    cout << gameData->startHist.getRecentBoard(0) << endl;
    gameData->endHist.printDebugInfo(cout,gameData->endHist.getRecentBoard(0));
    cout << "Num captured black stones " << gameData->endHist.getRecentBoard(0).numBlackCaptures << endl;
    cout << "Num captured white stones " << gameData->endHist.getRecentBoard(0).numWhiteCaptures << endl;

    if(cheapLongSgf) {
      WriteSgf::writeSgf(cout,"Black","White",gameData->endHist,gameData,false,false);
    }
    else {
      dataWriter.writeGame(*gameData);
      dataWriter.flushIfNonempty();
    }

    delete gameData;
    delete nnEval;
    cout << endl;
  };

  int inputsVersion = 3;

  run("testtrainingwrite-tt",Rules::getTrompTaylorish(),0.5,inputsVersion,5,5,5,5,false);

  Rules rules;
  rules.koRule = Rules::KO_SIMPLE;
  rules.scoringRule = Rules::SCORING_TERRITORY;
  rules.multiStoneSuicideLegal = false;
  rules.taxRule = Rules::TAX_SEKI;
  rules.komi = 5;
  run("testtrainingwrite-jp",rules,0.5,inputsVersion,5,5,5,5,false);

  rules = Rules::getTrompTaylorish();
  rules.komi = 7;
  run("testtrainingwrite-gooddraws",rules,0.7,inputsVersion,5,5,5,5,false);

  inputsVersion = 5;
  run("testtrainingwrite-tt-v5",Rules::getTrompTaylorish(),0.5,inputsVersion,5,5,5,5,false);

  //Non-square v4
  inputsVersion = 4;
  run("testtrainingwrite-rect-v4",Rules::getTrompTaylorish(),0.5,inputsVersion,9,3,7,3,false);

  //V3 group taxing
  inputsVersion = 3;
  rules = Rules::getTrompTaylorish();
  rules.taxRule = Rules::TAX_ALL;
  run("testtrainingwrite-taxall-v3",rules,0.5,inputsVersion,5,5,5,5,false);
  run("testtrainingwrite-taxall-v3-a",rules,0.5,inputsVersion,5,5,5,5,false);
  run("testtrainingwrite-taxall-v3-c",rules,0.5,inputsVersion,5,5,5,5,false);

  //JP 9x1 game
  inputsVersion = 3;
  rules = Rules::getSimpleTerritory();
  run("testtrainingwrite-simpleterritory-sgf-c",rules,0.5,inputsVersion,9,1,9,1,true);

  //Reanalysis of cheap-search positions
  //(reanalysis with reduceVisits is tested in runMoreSelfplayTestsWithNN instead, since with the neural-netless
  //random evals here the winrate never gets extreme enough for reduceVisits to trigger)
  auto runReanalyze = [&](
    const string& seedBase,
    bool useOutcomeTargets,
    double policySurpriseDataWeight,
    double valueSurpriseDataWeight,
    bool useSearchValueSurprise
  ) {
    int inputsVsn = 3;
    int nnXLen = 5;
    int nnYLen = 5;
    //Write every row rather than every 5th, so that the reanalyzed rows all show up in the test output.
    TrainingDataWriter dataWriter(&cout,true,inputsVsn, maxRows, firstFileMinRandProp, nnXLen, nnYLen, 1, seedBase+"dwriter");

    NNEvaluator* nnEval = startNNEval("/dev/null",seedBase+"nneval",logger,0,inputsNHWC,useNHWC,false);

    SearchParams params;
    params.maxVisits = 80;
    params.drawEquivalentWinsForWhite = 0.5;

    MatchPairer::BotSpec botSpec;
    botSpec.botIdx = 0;
    botSpec.botName = string("test");
    botSpec.nnEval = nnEval;
    botSpec.baseParams = params;

    Rules gameRules = Rules::getTrompTaylorish();
    Board initialBoard(5,5);
    Player initialPla = P_BLACK;
    int initialEncorePhase = 0;
    BoardHistory initialHist(initialBoard,initialPla,gameRules,initialEncorePhase,BoardHistoryModes(false,false));

    ExtraBlackAndKomi extraBlackAndKomi;
    extraBlackAndKomi.extraBlack = 0;
    extraBlackAndKomi.komiMean = gameRules.komi;
    extraBlackAndKomi.komiStdev = 0;
    bool doEndGameIfAllPassAlive = true;
    bool clearBotBeforeSearch = true;
    int maxMovesPerGame = 40;
    auto shouldStop = []() noexcept { return false; };
    WaitableFlag* shouldPause = nullptr;
    PlaySettings playSettings;
    playSettings.initGamesWithPolicy = true;
    playSettings.policyInitAreaProp = 0.04;
    playSettings.sidePositionProb = 0.10;
    playSettings.forSelfPlay = true;
    playSettings.cheapSearchProb = 0.6;
    playSettings.cheapSearchVisits = 20;
    playSettings.cheapSearchTargetWeight = 0.0f;
    playSettings.policySurpriseDataWeight = policySurpriseDataWeight;
    playSettings.valueSurpriseDataWeight = valueSurpriseDataWeight;
    playSettings.useSearchValueSurprise = useSearchValueSurprise;
    playSettings.useReanalyze = true;
    playSettings.reanalyzeProp = 0.5;
    playSettings.reanalyzePolicySurpriseWeight = 1.0;
    playSettings.reanalyzeValueSurpriseWeight = 1.0;
    playSettings.reanalyzeSurpriseExponent = 1.0;
    playSettings.reanalyzeUseOutcomeTargets = useOutcomeTargets;
    //Lead estimation should apply to reanalyzed positions regardless of whether they use outcome targets
    playSettings.estimateLeadProb = 0.5;
    playSettings.estimateLeadVisits = 5;

    Rand rand(seedBase+"play");
    OtherGameProperties otherGameProps;
    FinishedGameData* gameData = Play::runGame(
      initialBoard,initialPla,initialHist,extraBlackAndKomi,
      botSpec,botSpec,
      seedBase+"search",
      doEndGameIfAllPassAlive, clearBotBeforeSearch,
      logger, false, false,
      maxMovesPerGame, shouldStop,
      shouldPause,
      playSettings, otherGameProps,
      rand,
      nullptr,
      nullptr
    );

    cout << "seedBase: " << seedBase << endl;
    cout << gameData->startHist.getRecentBoard(0) << endl;
    gameData->endHist.printDebugInfo(cout,gameData->endHist.getRecentBoard(0));

    //Verify the reanalysis bookkeeping is consistent
    size_t numMoves = gameData->targetWeightByTurn.size();
    testAssert(gameData->reanalysisByTurn.size() == numMoves);
    int numReanalyzed = 0;
    for(size_t i = 0; i<numMoves; i++) {
      const ReanalysisData& reanalysisData = gameData->reanalysisByTurn[i];
      if(reanalysisData.wasReanalyzed) {
        numReanalyzed += 1;
        testAssert(reanalysisData.usedOutcomeTargets == useOutcomeTargets);
        //Reanalyzed positions redo the search from scratch with full visits
        testAssert(gameData->policyTargetsByTurn[i].unreducedNumVisits == params.maxVisits);
        //And get recorded with the weight a full-search turn would get
        if(policySurpriseDataWeight == 0.0 && valueSurpriseDataWeight == 0.0)
          testAssert(gameData->targetWeightByTurnUnrounded[i] == 1.0f);
        else
          testAssert(gameData->targetWeightByTurnUnrounded[i] > 0.0f);
      }
    }
    cout << "Reanalyzed " << numReanalyzed << " of " << numMoves << " turns" << endl;
    for(size_t i = 0; i<numMoves; i++) {
      const ReanalysisData& reanalysisData = gameData->reanalysisByTurn[i];
      cout << "turn " << i
           << " weight " << gameData->targetWeightByTurnUnrounded[i]
           << " visits " << gameData->policyTargetsByTurn[i].unreducedNumVisits;
      if(reanalysisData.wasReanalyzed) {
        cout << " reanalyzed selectionPolicySurprise " << reanalysisData.selectionPolicySurprise
             << " selectionValueSurprise " << reanalysisData.selectionValueSurprise
             << " originalNumVisits " << reanalysisData.originalNumVisits;
        testAssert(reanalysisData.originalNumVisits > 0);
        //Sanity bound: cheap searches don't clear the tree, so they can inherit a subtree of up to just
        //under maxVisits visits from the preceding full search, and their maxPlayouts cap can add at most
        //cheapSearchVisits new playouts on top of whatever was inherited.
        testAssert(reanalysisData.originalNumVisits <= params.maxVisits + playSettings.cheapSearchVisits);
      }
      cout << endl;
    }

    //Also exercise the SGF output, which should show v=<original visits> rv=<reanalysis visits> on reanalyzed moves
    WriteSgf::writeSgf(cout,"Black","White",gameData->endHist,gameData,false,false);
    cout << endl;

    dataWriter.writeGame(*gameData);
    dataWriter.flushIfNonempty();

    delete gameData;
    delete nnEval;
    cout << endl;
  };

  runReanalyze("testtrainingwrite-reanalyze-outcome",true,0.0,0.0,false);
  runReanalyze("testtrainingwrite-reanalyze-searchonly",false,0.5,0.1,false);
  //Same as the previous but with value surprise computed from each turn's own search rather than the
  //smoothed future game result, for both the data weighting and the reanalyze selection.
  runReanalyze("testtrainingwrite-reanalyze-searchvaluesurprise",false,0.5,0.1,true);

  NeuralNet::globalCleanup();
}


void Tests::runSelfplayInitTestsWithNN(const string& modelFile) {
  bool inputsNHWC = true;
  bool useNHWC = false;
  TestCommon::overrideForBackends(inputsNHWC, useNHWC);

  cout << "Running test for selfplay initialization with NN" << endl;
  NeuralNet::globalInitialize();

  const bool logToStdout = true;
  const bool logToStderr = false;
  const bool logTime = false;
  Logger logger(nullptr, logToStdout, logToStderr, logTime);

  NNEvaluator* nnEval = startNNEval(modelFile,"nneval",logger,0,inputsNHWC,useNHWC,false);

  auto run = [&](
    const string& seedBase,
    const Rules& rules,
    double drawEquivalentWinsForWhite,
    int numExtraBlack,
    bool makeGameFairForEmptyBoard
  ) {
    nnEval->clearCache();
    nnEval->clearStats();

    SearchParams params;
    params.maxVisits = 100;
    params.drawEquivalentWinsForWhite = drawEquivalentWinsForWhite;

    MatchPairer::BotSpec botSpec;
    botSpec.botIdx = 0;
    botSpec.botName = string("test");
    botSpec.nnEval = nnEval;
    botSpec.baseParams = params;

    Board initialBoard(11,11);
    Player initialPla = P_BLACK;
    int initialEncorePhase = 0;
    BoardHistory initialHist(initialBoard,initialPla,rules,initialEncorePhase,BoardHistoryModes(false,false));

    ExtraBlackAndKomi extraBlackAndKomi;
    extraBlackAndKomi.extraBlack = numExtraBlack;
    extraBlackAndKomi.komiMean = rules.komi;
    extraBlackAndKomi.komiStdev = 0;
    extraBlackAndKomi.makeGameFair = numExtraBlack > 0 && !makeGameFairForEmptyBoard;
    extraBlackAndKomi.makeGameFairForEmptyBoard = makeGameFairForEmptyBoard;

    bool doEndGameIfAllPassAlive = true;
    bool clearBotAfterSearch = true;
    int maxMovesPerGame = 1;
    auto shouldStop = []() noexcept { return false; };
    WaitableFlag* shouldPause = nullptr;
    PlaySettings playSettings;
    playSettings.initGamesWithPolicy = true;
    playSettings.policyInitAreaProp = 0.04;
    playSettings.sidePositionProb = 0.40;
    playSettings.cheapSearchProb = 0.5;
    playSettings.cheapSearchVisits = 20;
    playSettings.cheapSearchTargetWeight = 0.123f;
    playSettings.earlyForkGameProb = 0.5;
    playSettings.earlyForkGameExpectedMoveProp = 0.05;
    playSettings.forkGameMinChoices = 2;
    playSettings.earlyForkGameMaxChoices = 2;
    playSettings.compensateKomiVisits = 5;
    playSettings.forSelfPlay = true;

    string searchRandSeed = seedBase+"search";
    Search* bot = new Search(botSpec.baseParams, botSpec.nnEval, &logger, searchRandSeed);

    Rand rand(seedBase+"play");
    OtherGameProperties otherGameProps;
    FinishedGameData* gameData = Play::runGame(
      initialBoard,initialPla,initialHist,extraBlackAndKomi,
      botSpec,botSpec,
      bot,bot,
      doEndGameIfAllPassAlive, clearBotAfterSearch,
      logger, false, false,
      maxMovesPerGame, shouldStop,
      shouldPause,
      playSettings, otherGameProps,
      rand,
      nullptr,
      nullptr
    );

    ForkData forkData;
    Play::maybeForkGame(gameData,&forkData,playSettings,rand,bot);

    cout << "====================================================================================================" << endl;
    cout << "====================================================================================================" << endl;
    cout << "====================================================================================================" << endl;
    cout << "seedBase: " << seedBase << endl;
    gameData->printDebug(cout);
    if(forkData.forks.size() > 0) {
      cout << "Forking to initial position " << PlayerIO::colorToChar(forkData.forks[0]->pla) << endl;
      cout << "Pre-fair komi " << forkData.forks[0]->hist.rules.komi << endl;
      Board board = forkData.forks[0]->board;
      BoardHistory hist = forkData.forks[0]->hist;
      Player pla = forkData.forks[0]->pla;
      PlayUtils::adjustKomiToEven(
        bot, bot, board, hist, pla,
        playSettings.cheapSearchVisits, OtherGameProperties(), rand
      );
      BoardHistory hist2 = forkData.forks[0]->hist;
      float oldKomi = hist2.rules.komi;
      double lead = PlayUtils::computeLead(
        bot, bot, board, hist2, pla,
        playSettings.cheapSearchVisits, OtherGameProperties()
      );
      cout << "Lead: " << lead << endl;
      hist.printDebugInfo(cout,board);
      testAssert(hist2.rules.komi == oldKomi);
    }
    delete gameData;
    delete bot;
    cout << endl;
  };


  run("testselfplayinit0",Rules::getTrompTaylorish(),0.5,0,false);
  run("testselfplayinit1",Rules::getTrompTaylorish(),0.5,0,false);
  run("testselfplayinit2",Rules::getTrompTaylorish(),0.5,0,false);
  run("testselfplayinit3",Rules::getTrompTaylorish(),0.5,0,false);
  run("testselfplayinit4",Rules::getTrompTaylorish(),0.5,0,false);
  run("testselfplayinit5",Rules::getTrompTaylorish(),0.5,0,false);
  run("testselfplayinit6",Rules::getTrompTaylorish(),0.5,0,false);
  run("testselfplayinit7",Rules::getTrompTaylorish(),0.5,0,false);
  run("testselfplayinit8",Rules::getTrompTaylorish(),0.5,0,false);
  run("testselfplayinit9",Rules::getTrompTaylorish(),0.5,0,false);

  run("testselfplayinith1-0",Rules::getTrompTaylorish(),0.5,1,false);
  run("testselfplayinith1-1",Rules::getTrompTaylorish(),0.5,1,false);
  run("testselfplayinith1-2",Rules::getTrompTaylorish(),0.5,1,false);
  run("testselfplayinith1-3",Rules::getTrompTaylorish(),0.5,1,false);
  run("testselfplayinith1-4",Rules::getTrompTaylorish(),0.5,1,false);
  run("testselfplayinith1-5",Rules::getTrompTaylorish(),0.5,1,false);
  run("testselfplayinith1-6",Rules::getTrompTaylorish(),0.5,1,false);
  run("testselfplayinith1-7",Rules::getTrompTaylorish(),0.5,1,false);
  run("testselfplayinith1-8",Rules::getTrompTaylorish(),0.5,1,false);
  run("testselfplayinith1-9",Rules::getTrompTaylorish(),0.5,1,false);

  run("testselfplayinith2-0",Rules::getTrompTaylorish(),0.5,2,false);
  run("testselfplayinith2-1",Rules::getTrompTaylorish(),0.5,2,false);
  run("testselfplayinith2-2",Rules::getTrompTaylorish(),0.5,2,false);
  run("testselfplayinith2-3",Rules::getTrompTaylorish(),0.5,2,false);
  run("testselfplayinith2-4",Rules::getTrompTaylorish(),0.5,2,false);
  run("testselfplayinith2-5",Rules::getTrompTaylorish(),0.5,2,false);
  run("testselfplayinith2-6",Rules::getTrompTaylorish(),0.5,2,false);
  run("testselfplayinith2-7",Rules::getTrompTaylorish(),0.5,2,false);
  run("testselfplayinith2-8",Rules::getTrompTaylorish(),0.5,2,false);
  run("testselfplayinith2-9",Rules::getTrompTaylorish(),0.5,2,false);

  run("testselfplayinithE0",Rules::getTrompTaylorish(),0.5,0,true);
  run("testselfplayinithE1",Rules::getTrompTaylorish(),0.5,1,true);
  run("testselfplayinithE2",Rules::getTrompTaylorish(),0.5,2,true);

  Rules r = Rules::getTrompTaylorish();
  r.hasButton = true;
  run("testselfplayinit0button",r,0.5,0,false);
  run("testselfplayinit1button",r,0.5,0,false);
  run("testselfplayinith1-0button",r,0.5,1,false);
  run("testselfplayinith1-1button",r,0.5,1,false);
  run("testselfplayinith2-0button",r,0.5,2,false);
  run("testselfplayinith2-1button",r,0.5,2,false);

  delete nnEval;
  NeuralNet::globalCleanup();
}

void Tests::runMoreSelfplayTestsWithNN(const string& modelFile) {
  bool inputsNHWC = true;
  bool useNHWC = false;
  TestCommon::overrideForBackends(inputsNHWC, useNHWC);

  cout << "Running more tests for selfplay" << endl;
  NeuralNet::globalInitialize();

  const bool logToStdout = true;
  const bool logToStderr = false;
  const bool logTime = false;
  Logger logger(nullptr, logToStdout, logToStderr, logTime);

  NNEvaluator* nnEval = startNNEval(modelFile,"nneval",logger,0,inputsNHWC,useNHWC,false);

  auto run = [&](
    const string& seedBase,
    const Rules& rules,
    bool testAsym,
    bool testLead,
    bool testPolicySurpriseWeight,
    bool testValueSurpriseWeight,
    bool testHint,
    bool testResign,
    bool testScaleDataWeight,
    bool testSearchValueSurprise
  ) {
    nnEval->clearCache();
    nnEval->clearStats();

    SearchParams params;
    params.maxVisits = testResign ? 10 : 100;
    params.drawEquivalentWinsForWhite = 0.5;
    if(testLead) {
      params.chosenMoveTemperature = 1.0;
      params.chosenMoveTemperatureEarly = 1.0;
    }
    if(testHint) {
      //Triggers an old buggy codepath that has since been fixed, but left here as part of test
      params.rootPolicyTemperature = 1.000000000001;
    }

    MatchPairer::BotSpec botSpec;
    botSpec.botIdx = 0;
    botSpec.botName = string("test");
    botSpec.nnEval = nnEval;
    botSpec.baseParams = params;

    Board initialBoard(11,11);
    Player initialPla = P_BLACK;
    int initialEncorePhase = 0;
    if(testHint) {
      initialBoard = Board::parseBoard(11,11,R"%%(
...........
...........
..x...x....
........o..
...........
...........
...........
.......oo..
......oxx..
.....ox....
...........
)%%");

    }

    BoardHistory initialHist(initialBoard,initialPla,rules,initialEncorePhase,BoardHistoryModes(false,false));
    if(testHint)
      initialHist.setInitialTurnNumber(10);

    ExtraBlackAndKomi extraBlackAndKomi;
    extraBlackAndKomi.extraBlack = 0;
    extraBlackAndKomi.komiMean = rules.komi;
    extraBlackAndKomi.komiStdev = 0;
    extraBlackAndKomi.makeGameFair = false;
    extraBlackAndKomi.makeGameFairForEmptyBoard = false;

    bool doEndGameIfAllPassAlive = true;
    bool clearBotAfterSearch = true;
    int maxMovesPerGame = testResign ? 10000 : (testLead || testPolicySurpriseWeight || testValueSurpriseWeight) ? 30 : 15;
    auto shouldStop = []() noexcept { return false; };
    WaitableFlag* shouldPause = nullptr;
    PlaySettings playSettings;
    playSettings.initGamesWithPolicy = true;
    playSettings.policyInitAreaProp = 0.04;
    playSettings.sidePositionProb = testScaleDataWeight ? 0.2 : 0.0;
    playSettings.cheapSearchProb = 0.5;
    playSettings.cheapSearchVisits = testResign ? 5 : 50;
    playSettings.cheapSearchTargetWeight = 0.456f;
    playSettings.compensateKomiVisits = 10;
    playSettings.minAsymmetricCompensateKomiProb = 0.5;
    if(testLead)
      playSettings.estimateLeadProb = 0.7;
    if(testPolicySurpriseWeight)
      playSettings.policySurpriseDataWeight = 0.8;
    if(testValueSurpriseWeight) {
      playSettings.valueSurpriseDataWeight = 0.15;
      playSettings.noResolveTargetWeights = true;
    }
    playSettings.useSearchValueSurprise = testSearchValueSurprise;
    if(testResign) {
      playSettings.allowResignation = true;
      playSettings.resignThreshold = -0.9;
      playSettings.resignConsecTurns = 3;
    }
    if(testScaleDataWeight) {
      playSettings.scaleDataWeight = 4.0;
    }

    playSettings.forSelfPlay = !testResign;

    string searchRandSeed = seedBase+"search";
    Search* bot = new Search(botSpec.baseParams, botSpec.nnEval, &logger, searchRandSeed);

    cout << "====================================================================================================" << endl;
    cout << "====================================================================================================" << endl;
    cout << "====================================================================================================" << endl;
    cout << "seedBase: " << seedBase << endl;
    if(testSearchValueSurprise)
      cout << "Rerunning the same game with useSearchValueSurprise=true - only the data weights should differ" << endl;

    Rand rand(seedBase+"play");
    OtherGameProperties otherGameProps;
    if(testAsym) {
      otherGameProps.playoutDoublingAdvantage = log(3.0) / log(2.0);
      otherGameProps.playoutDoublingAdvantagePla = P_WHITE;
    }
    if(testHint) {
      otherGameProps.isHintPos = true;
      otherGameProps.hintTurn = (int)initialHist.moveHistory.size();
      otherGameProps.hintPosHash = initialBoard.pos_hash;
      otherGameProps.hintLoc = Location::ofString("A1",initialBoard);
      otherGameProps.allowPolicyInit = false;
    }
    bool logSearchInfo = testPolicySurpriseWeight || testHint;
    FinishedGameData* gameData = Play::runGame(
      initialBoard,initialPla,initialHist,extraBlackAndKomi,
      botSpec,botSpec,
      bot,bot,
      doEndGameIfAllPassAlive, clearBotAfterSearch,
      logger, logSearchInfo, false,
      maxMovesPerGame, shouldStop,
      shouldPause,
      playSettings, otherGameProps,
      rand,
      nullptr,
      nullptr
    );
    if(testHint) {
      ForkData forkData;
      Play::maybeHintForkGame(gameData, &forkData, otherGameProps);
      cout << " Forkstuff " << forkData.forks.size() << " " << forkData.sekiForks.size() << endl;
      for(int i = 0; i<forkData.forks.size(); i++)
        cout << forkData.forks[i]->board << endl;
    }

    gameData->printDebug(cout);
    if(testResign) {
      WriteSgf::writeSgf(cout,"Black","White",gameData->endHist,gameData,false,false);
      cout << endl;
      WriteSgf::writeSgf(cout,"Black","White",gameData->endHist,gameData,false,true);
      cout << endl;
    }

    delete gameData;
    delete bot;
    cout << endl;
  };

  run("testasym!",Rules::getTrompTaylorish(),true,false,false,false,false,false,false,false);
  run("test lead!",Rules::getTrompTaylorish(),false,true,false,false,false,false,false,false);
  Rules r = Rules::getTrompTaylorish();
  r.hasButton = true;
  run("test lead int button!",r,false,true,false,false,false,false,false,false);
  run("test surprise!",Rules::getTrompTaylorish(),false,false,true,false,false,false,false,false);
  run("test value surprise!",Rules::getTrompTaylorish(),false,false,false,true,false,false,false,false);
  //Same seeds and settings as the previous, so it replays the identical game, but with value surprise for
  //the data weighting computed from each turn's own search rather than the smoothed future game result.
  //The recorded rows should be identical except for the row weights.
  run("test value surprise!",Rules::getTrompTaylorish(),false,false,false,true,false,false,false,true);
  run("test hint!",Rules::getTrompTaylorish(),false,false,false,false,true,false,false,false);
  run("test resign!",Rules::getTrompTaylorish(),false,false,false,false,false,true,false,false);
  run("test scale data weight!",Rules::getTrompTaylorish(),false,false,false,false,false,false,true,false);

  //Test reanalysis of cheap-search positions interacting with reduceVisits. Requires a real neural net so that
  //the winrate actually gets extreme enough for reduceVisits to trigger - we play with an absurd komi so that
  //the game is lopsided from the start. With policySurpriseDataWeight > 0, also exercises that reanalyzed rows
  //whose weight was reduced are still eligible for the excess-policy-surprise inclusion.
  auto runReanalyzeReduceVisits = [&](const string& seedBase, double policySurpriseDataWeight) {
    nnEval->clearCache();
    nnEval->clearStats();

    SearchParams params;
    params.maxVisits = 100;
    params.drawEquivalentWinsForWhite = 0.5;

    MatchPairer::BotSpec botSpec;
    botSpec.botIdx = 0;
    botSpec.botName = string("test");
    botSpec.nnEval = nnEval;
    botSpec.baseParams = params;

    Rules rules = Rules::getTrompTaylorish();
    rules.komi = 60.0f;
    Board initialBoard(11,11);
    Player initialPla = P_BLACK;
    int initialEncorePhase = 0;
    BoardHistory initialHist(initialBoard,initialPla,rules,initialEncorePhase,BoardHistoryModes(false,false));

    ExtraBlackAndKomi extraBlackAndKomi;
    extraBlackAndKomi.extraBlack = 0;
    extraBlackAndKomi.komiMean = rules.komi;
    extraBlackAndKomi.komiStdev = 0;

    bool doEndGameIfAllPassAlive = true;
    bool clearBotBeforeSearch = true;
    int maxMovesPerGame = 25;
    auto shouldStop = []() noexcept { return false; };
    WaitableFlag* shouldPause = nullptr;
    PlaySettings playSettings;
    playSettings.initGamesWithPolicy = true;
    playSettings.policyInitAreaProp = 0.04;
    playSettings.forSelfPlay = true;
    playSettings.cheapSearchProb = 0.6;
    playSettings.cheapSearchVisits = 20;
    playSettings.cheapSearchTargetWeight = 0.0f;
    playSettings.reduceVisits = true;
    playSettings.reduceVisitsThreshold = 0.8;
    playSettings.reduceVisitsThresholdLookback = 3;
    playSettings.reducedVisitsMin = 10;
    playSettings.reducedVisitsWeight = 0.1f;
    playSettings.policySurpriseDataWeight = policySurpriseDataWeight;
    playSettings.useReanalyze = true;
    playSettings.reanalyzeProp = 0.5;
    playSettings.reanalyzePolicySurpriseWeight = 1.0;
    playSettings.reanalyzeValueSurpriseWeight = 1.0;
    playSettings.reanalyzeSurpriseExponent = 1.0;
    playSettings.reanalyzeUseOutcomeTargets = true;

    string searchRandSeed = seedBase+"search";
    Search* bot = new Search(botSpec.baseParams, botSpec.nnEval, &logger, searchRandSeed);

    cout << "====================================================================================================" << endl;
    cout << "seedBase: " << seedBase << endl;

    Rand rand(seedBase+"play");
    OtherGameProperties otherGameProps;
    FinishedGameData* gameData = Play::runGame(
      initialBoard,initialPla,initialHist,extraBlackAndKomi,
      botSpec,botSpec,
      bot,bot,
      doEndGameIfAllPassAlive, clearBotBeforeSearch,
      logger, false, false,
      maxMovesPerGame, shouldStop,
      shouldPause,
      playSettings, otherGameProps,
      rand,
      nullptr,
      nullptr
    );

    gameData->endHist.printDebugInfo(cout,gameData->endHist.getRecentBoard(0));

    size_t numMoves = gameData->targetWeightByTurn.size();
    testAssert(gameData->reanalysisByTurn.size() == numMoves);
    int numReanalyzed = 0;
    int numReanalyzedWithReducedVisits = 0;
    int numReanalyzedWithStrongReduction = 0;
    for(size_t i = 0; i<numMoves; i++) {
      const ReanalysisData& reanalysisData = gameData->reanalysisByTurn[i];
      if(reanalysisData.wasReanalyzed) {
        numReanalyzed += 1;
        int64_t visits = gameData->policyTargetsByTurn[i].unreducedNumVisits;
        float weight = gameData->targetWeightByTurnUnrounded[i];
        //Reanalyzed positions get the same reduceVisits treatment a full-search turn would have gotten,
        //never dropping below the configured minimums.
        testAssert(visits >= playSettings.reducedVisitsMin && visits <= params.maxVisits);
        if(policySurpriseDataWeight == 0.0) {
          //Without surprise-based redistribution, the weight is exactly the reduceVisits-attenuated weight
          testAssert(weight >= playSettings.reducedVisitsWeight - 0.0001f && weight <= 1.0f);
          if(visits < params.maxVisits) {
            numReanalyzedWithReducedVisits += 1;
            testAssert(weight < 1.0f);
          }
          if(visits <= params.maxVisits * 3 / 4 && weight <= 0.75f)
            numReanalyzedWithStrongReduction += 1;
        }
        else {
          //Surprise-based redistribution can move weight in either direction, including above 1, but the
          //non-redistributed share of the reduceVisits-attenuated weight is always retained.
          testAssert(weight >= (1.0 - policySurpriseDataWeight) * playSettings.reducedVisitsWeight - 0.0001);
          if(visits < params.maxVisits)
            numReanalyzedWithReducedVisits += 1;
          if(visits <= params.maxVisits * 3 / 4)
            numReanalyzedWithStrongReduction += 1;
        }
      }
    }
    //The game is lopsided from the start, so reduceVisits should actually trigger on some reanalyzed turns,
    //including substantially and not just marginally.
    testAssert(numReanalyzed > 0);
    testAssert(numReanalyzedWithReducedVisits > 0);
    testAssert(numReanalyzedWithStrongReduction > 0);

    //The surprise-based redistribution should exactly preserve the total weight of the game's turns.
    //Every weighted turn here was searched with a freshly cleared tree, so its pre-redistribution weight can
    //be reconstructed by inverting the reduceVisits interpolation from its visit count; cheap non-reanalyzed
    //turns have zero weight both before and after.
    {
      double sumFinalWeights = 0.0;
      double sumPreWeights = 0.0;
      for(size_t i = 0; i<numMoves; i++) {
        double weight = gameData->targetWeightByTurnUnrounded[i];
        sumFinalWeights += weight;
        if(weight > 0.0) {
          double visits = (double)gameData->policyTargetsByTurn[i].unreducedNumVisits;
          double visitReductionProp = ((double)params.maxVisits - visits) / ((double)params.maxVisits - (double)playSettings.reducedVisitsMin);
          sumPreWeights += 1.0 + visitReductionProp * ((double)playSettings.reducedVisitsWeight - 1.0);
        }
      }
      //Tolerance accounts for inverting through the integer rounding of the reduced visit counts
      testAssert(std::abs(sumFinalWeights - sumPreWeights) < 0.01 * (double)numMoves + 0.01);
    }

    cout << "Reanalyzed " << numReanalyzed << " of " << numMoves << " turns, "
         << numReanalyzedWithReducedVisits << " with reduced visits, "
         << numReanalyzedWithStrongReduction << " strongly reduced" << endl;
    for(size_t i = 0; i<numMoves; i++) {
      const ReanalysisData& reanalysisData = gameData->reanalysisByTurn[i];
      cout << "turn " << i
           << " weight " << gameData->targetWeightByTurnUnrounded[i]
           << " visits " << gameData->policyTargetsByTurn[i].unreducedNumVisits;
      if(reanalysisData.wasReanalyzed)
        cout << " reanalyzed selectionPolicySurprise " << reanalysisData.selectionPolicySurprise
             << " selectionValueSurprise " << reanalysisData.selectionValueSurprise
             << " originalNumVisits " << reanalysisData.originalNumVisits;
      cout << endl;
    }

    delete gameData;
    delete bot;
    cout << endl;
  };

  runReanalyzeReduceVisits("test reanalyze reducevisits!",0.0);
  runReanalyzeReduceVisits("test reanalyze reducevisits surprise!",0.5);

  //Test lead specifically on a final position
  auto testLeadOnBoard = [&](
    const string& seedBase,
    const Board& board,
    Rules rules,
    float komi
  ) {
    nnEval->clearCache();
    nnEval->clearStats();

    SearchParams params;
    string searchRandSeed = seedBase+"search";
    Search* bot = new Search(params, nnEval, &logger, searchRandSeed);

    rules.komi = komi;
    Player pla = P_BLACK;
    BoardHistory hist(board,pla,rules,0,BoardHistoryModes(false,false));
    int compensateKomiVisits = 50;
    OtherGameProperties otherGameProps;
    double lead = PlayUtils::computeLead(bot,bot,board,hist,pla,compensateKomiVisits,otherGameProps);
    testAssert(hist.rules.komi == komi);
    cout << board << endl;
    cout << "LEAD: " << lead << endl;
    delete bot;
  };

  //MORE TESTING ----------------------------------------------------------------

  auto runMore = [&](
    const string& seedBase,
    const Rules& rules,
    bool testPolicySurpriseWeight,
    bool testValueSurpriseWeight,
    bool testScaleDataWeight,
    bool testSgf
  ) {
    nnEval->clearCache();
    nnEval->clearStats();

    SearchParams params;
    params.maxVisits = 100;
    params.drawEquivalentWinsForWhite = 0.5;

    MatchPairer::BotSpec botSpec;
    botSpec.botIdx = 0;
    botSpec.botName = string("test");
    botSpec.nnEval = nnEval;
    botSpec.baseParams = params;

    Board initialBoard(11,11);
    Player initialPla = P_BLACK;
    int initialEncorePhase = 0;
    BoardHistory initialHist(initialBoard,initialPla,rules,initialEncorePhase,BoardHistoryModes(false,false));

    ExtraBlackAndKomi extraBlackAndKomi;
    extraBlackAndKomi.extraBlack = 0;
    extraBlackAndKomi.komiMean = rules.komi;
    extraBlackAndKomi.komiStdev = 0;
    extraBlackAndKomi.makeGameFair = false;
    extraBlackAndKomi.makeGameFairForEmptyBoard = false;

    bool doEndGameIfAllPassAlive = true;
    bool clearBotAfterSearch = true;
    int maxMovesPerGame = 20;
    auto shouldStop = []() noexcept { return false; };
    WaitableFlag* shouldPause = nullptr;
    PlaySettings playSettings;
    playSettings.initGamesWithPolicy = true;
    playSettings.policyInitAreaProp = 0;
    playSettings.sidePositionProb = 0.2;
    playSettings.cheapSearchProb = 0.5;
    playSettings.cheapSearchVisits = 50;
    playSettings.cheapSearchTargetWeight = 0.0;
    playSettings.compensateKomiVisits = 10;
    playSettings.minAsymmetricCompensateKomiProb = 0.5;
    if(testPolicySurpriseWeight)
      playSettings.policySurpriseDataWeight = 0.5;
    if(testValueSurpriseWeight)
      playSettings.valueSurpriseDataWeight = 0.1;
    if(testScaleDataWeight)
      playSettings.scaleDataWeight = 1.5;

    playSettings.forSelfPlay = true;

    string searchRandSeed = seedBase+"search";
    Search* bot = new Search(botSpec.baseParams, botSpec.nnEval, &logger, searchRandSeed);

    cout << "====================================================================================================" << endl;
    cout << "====================================================================================================" << endl;
    cout << "====================================================================================================" << endl;
    cout << "seedBase: " << seedBase << endl;

    bool logSearchInfo = false;
    Rand rand(seedBase+"play");
    OtherGameProperties otherGameProps;
    FinishedGameData* gameData = Play::runGame(
      initialBoard,initialPla,initialHist,extraBlackAndKomi,
      botSpec,botSpec,
      bot,bot,
      doEndGameIfAllPassAlive, clearBotAfterSearch,
      logger, logSearchInfo, false,
      maxMovesPerGame, shouldStop,
      shouldPause,
      playSettings, otherGameProps,
      rand,
      nullptr,
      nullptr
    );
    gameData->printDebug(cout);
    if(testSgf) {
      WriteSgf::writeSgf(cout,"Black","White",gameData->endHist,gameData,false,false);
      cout << endl;
    }
    delete gameData;
    delete bot;
    cout << endl;
  };

  runMore("test policy surprise and scale together!",Rules::getTrompTaylorish(),true,false,true,false);
  runMore("test value surprise and scale together!",Rules::getTrompTaylorish(),false,true,true,false);
  runMore("test all three together!",Rules::getTrompTaylorish(),true,true,true,true);

  Rules rules = Rules::getTrompTaylorish();
  {
    Board board = Board::parseBoard(9,9,R"%%(
.........
.o...o...
.........
oooooooo.
xxxxxxxx.
.........
....x..x.
..x......
.........
)%%");
    testLeadOnBoard("basic9x9 lead", board, rules, 7.5f);
  }
  {
    Board board = Board::parseBoard(9,9,R"%%(
.........
.o...o...
.........
oooooooo.
xxxxxxxx.
.........
....x..x.
..x......
.........
)%%");
    testLeadOnBoard("basic9x9 lead komi + 0.5", board, rules, 8.0f);
  }
  {
    Board board = Board::parseBoard(9,9,R"%%(
.........
.o...o...
.........
oooooooo.
xxxxxxxx.
.........
....x..x.
..x......
.........
)%%");
    testLeadOnBoard("basic9x9 lead komi + 1", board, rules, 8.5f);
  }
  {
    Board board = Board::parseBoard(9,9,R"%%(
.........
.o...o...
.........
oooooooo.
xxxxxxxx.
.........
....x..x.
..x......
.........
)%%");
    testLeadOnBoard("basic9x9 lead komi + 1.5", board, rules, 9.0f);
  }
  {
    Board board = Board::parseBoard(9,9,R"%%(
.........
.o...o...
.........
oooooooo.
xxxxxxxx.
.........
....x..x.
..x......
.........
)%%");
    testLeadOnBoard("basic9x9 lead komi + 2.0", board, rules, 9.5f);
  }

  {
    Board board = Board::parseBoard(9,9,R"%%(
.x.......
ooooooooo
xxxxxxxxx
.........
.x..o.xo.
.ox.oxx..
.x.xxo.x.
.oxo.xxo.
.x.....x.
)%%");
    testLeadOnBoard("black crushing lead", board, rules, 7.5f);
  }
  {
    Board board = Board::parseBoard(9,9,R"%%(
.x.......
ooooooooo
xxxxxxxxx
.........
.x..o.xo.
.ox.oxx..
.x.xxo.x.
.oxo.xxo.
.x.....x.
)%%");
    testLeadOnBoard("black crushing lead komi + 0.5", board, rules, 8.0f);
  }
  {
    Board board = Board::parseBoard(9,9,R"%%(
.x.......
ooooooooo
xxxxxxxxx
.........
.x..o.xo.
.ox.oxx..
.x.xxo.x.
.oxo.xxo.
.x.....x.
)%%");
    testLeadOnBoard("black crushing lead komi + 1.0", board, rules, 8.5f);
  }
  {
    Board board = Board::parseBoard(9,9,R"%%(
.x.......
ooooooooo
xxxxxxxxx
.........
.x..o.xo.
.ox.oxx..
.x.xxo.x.
.oxo.xxo.
.x.....x.
)%%");
    testLeadOnBoard("black crushing lead komi + 1.5", board, rules, 9.0f);
  }
  {
    Board board = Board::parseBoard(9,9,R"%%(
.x.......
ooooooooo
xxxxxxxxx
.........
.x..o.xo.
.ox.oxx..
.x.xxo.x.
.oxo.xxo.
.x.....x.
)%%");
    testLeadOnBoard("black crushing lead komi + 2.0", board, rules, 9.5f);
  }

  Rules buttonRules = Rules::getTrompTaylorish();
  buttonRules.hasButton = true;
  {
    Board board = Board::parseBoard(9,9,R"%%(
.........
.o...o...
.........
oooooooo.
xxxxxxxx.
.........
....x..x.
..x......
.........
)%%");
    testLeadOnBoard("basic9x9 lead button", board, buttonRules, 7.5f);
  }
  {
    Board board = Board::parseBoard(9,9,R"%%(
.........
.o...o...
.........
oooooooo.
xxxxxxxx.
.........
....x..x.
..x......
.........
)%%");
    testLeadOnBoard("basic9x9 lead button komi + 0.5", board, buttonRules,  8.0f);
  }
  {
    Board board = Board::parseBoard(9,9,R"%%(
.........
.o...o...
.........
oooooooo.
xxxxxxxx.
.........
....x..x.
..x......
.........
)%%");
    testLeadOnBoard("basic9x9 lead button komi + 1", board, buttonRules,  8.5f);
  }
  {
    Board board = Board::parseBoard(9,9,R"%%(
.........
.o...o...
.........
oooooooo.
xxxxxxxx.
.........
....x..x.
..x......
.........
)%%");
    testLeadOnBoard("basic9x9 lead button komi + 1.5", board, buttonRules,  9.0f);
  }
  {
    Board board = Board::parseBoard(9,9,R"%%(
.........
.o...o...
.........
oooooooo.
xxxxxxxx.
.........
....x..x.
..x......
.........
)%%");
    testLeadOnBoard("basic9x9 lead button komi + 2.0", board, buttonRules,  9.5f);
  }

  {
    //Big giant test of certain playSettings parts and game initialization
    PlaySettings playSettings;
    //Not testing these - covered by other tests
    playSettings.initGamesWithPolicy = false;
    playSettings.sidePositionProb = 0;

    playSettings.compensateKomiVisits = 20;
    playSettings.fancyKomiVarying = true;

    playSettings.sekiForkHackProb = 0.04;
    playSettings.forSelfPlay = true;

    nnEval->clearCache();
    nnEval->clearStats();

    std::map<string,string> cfgParams({
        std::make_pair("maxMovesPerGame","5"),
        std::make_pair("logSearchInfo","false"),
        std::make_pair("logMoves","false"),
        std::make_pair("komiAuto","true"),
        std::make_pair("komiStdev","3.0"),
        std::make_pair("handicapProb","0.2"),
        std::make_pair("handicapCompensateKomiProb","1.0"),
        std::make_pair("forkCompensateKomiProb","1.0"),
        std::make_pair("komiBigStdevProb","0.15"),
        std::make_pair("komiBigStdev","40.0"),
        std::make_pair("drawRandRadius","0.5"),
        std::make_pair("noResultStdev","0.16"),

        std::make_pair("bSizes","10,11,12,13"),
        std::make_pair("bSizeRelProbs","1,2,2,1"),
        std::make_pair("koRules","SIMPLE,POSITIONAL,SITUATIONAL"),
        std::make_pair("scoringRules","AREA,TERRITORY"),
        std::make_pair("taxRules","NONE,NONE,SEKI,SEKI,ALL"),
        std::make_pair("multiStoneSuicideLegals","false,true"),
        std::make_pair("hasButtons","false,false,true"),
        std::make_pair("allowRectangleProb","0.2"),
    });

    ConfigParser cfg(cfgParams);
    MatchPairer::BotSpec botSpec;
    botSpec.botIdx = 0;
    botSpec.botName = modelFile;
    botSpec.nnEval = nnEval;
    botSpec.baseParams = SearchParams();
    botSpec.baseParams.maxVisits = 10;
    ForkData* forkData = new ForkData();

    GameRunner* gameRunner = new GameRunner(cfg, "game init test game seed", playSettings, logger);
    auto shouldStop = []() noexcept { return false; };
    WaitableFlag* shouldPause = nullptr;
    for(int i = 0; i<100; i++) {
      string seed = "game init test search seed:" + Global::int64ToString(i);
      FinishedGameData* data = gameRunner->runGame(seed, botSpec, botSpec, forkData, NULL, logger, shouldStop, shouldPause, nullptr, nullptr, nullptr);
      cout << data->startHist.rules << endl;
      cout << "Start moves size " << data->startHist.moveHistory.size()
           << " Start pla " << PlayerIO::playerToString(data->startPla)
           << " XY " << data->startBoard.x_size << " " << data->startBoard.y_size
           << " Extra black " << data->numExtraBlack
           << " Draw equiv " << data->drawEquivalentWinsForWhite
           << " Mode " << data->mode
           << " BeganInEncorePhase " << data->beganInEncorePhase
           << " UsedInitialPosition " << data->usedInitialPosition
           << " Forkstuff " << forkData->forks.size() << " " << forkData->sekiForks.size()
           << endl;
      delete data;
    }
    delete gameRunner;
    delete forkData;
  }


  {
    cout << "====================================================================================================" << endl;
    cout << "====================================================================================================" << endl;
    cout << "====================================================================================================" << endl;
    cout << "Running a 13x13 game in 5-move bursts with realistic visits and parameters to see training targets" << endl;

    nnEval->clearCache();
    nnEval->clearStats();

    string sgfData = TestCommon::getBenchmarkSGFData(13);
    std::unique_ptr<CompactSgf> sgf = CompactSgf::parse(sgfData);

    SearchParams params = SearchParams::forTestsV1();
    params.rootNoiseEnabled = true;
    params.rootPolicyTemperatureEarly = 1.5;
    params.rootPolicyTemperature = 1.1;
    params.rootDesiredPerChildVisitsCoeff = 2.0;
    params.maxVisits = 800;
    params.drawEquivalentWinsForWhite = 0.5;

    MatchPairer::BotSpec botSpec;
    botSpec.botIdx = 0;
    botSpec.botName = string("test");
    botSpec.nnEval = nnEval;
    botSpec.baseParams = params;

    PlaySettings playSettings;
    playSettings.initGamesWithPolicy = false;
    playSettings.sidePositionProb = 0.0;
    playSettings.cheapSearchProb = 0.5;
    playSettings.cheapSearchVisits = 200;
    playSettings.cheapSearchTargetWeight = 0;
    playSettings.minAsymmetricCompensateKomiProb = 0.0;
    playSettings.compensateAfterPolicyInitProb = 0.0;
    playSettings.estimateLeadProb = 1.0;
    playSettings.earlyForkGameProb = 0.0;
    playSettings.forkGameProb = 0.0;

    playSettings.policySurpriseDataWeight = 0.5;
    playSettings.valueSurpriseDataWeight = 0.15;
    playSettings.noResolveTargetWeights = true;
    playSettings.allowResignation = false;
    playSettings.reduceVisits = false;
    playSettings.handicapAsymmetricPlayoutProb = 0;
    playSettings.normalAsymmetricPlayoutProb = 0;
    playSettings.sekiForkHackProb = 0;
    playSettings.fancyKomiVarying = false;

    playSettings.forSelfPlay = true;

    ExtraBlackAndKomi extraBlackAndKomi;
    extraBlackAndKomi.extraBlack = 0;
    extraBlackAndKomi.komiMean = rules.komi;
    extraBlackAndKomi.komiStdev = 0;
    extraBlackAndKomi.makeGameFair = false;
    extraBlackAndKomi.makeGameFairForEmptyBoard = false;

    vector<Move> moves = sgf->moves;

    Rules initialRules = Rules::parseRules("chinese");
    Board board;
    Player nextPla;
    BoardHistory hist;
    sgf->setupInitialBoardAndHist(initialRules, board, nextPla, hist,BoardHistoryModes(false,false),false);
    for(size_t i = 0; i<moves.size(); i++) {
      if(i % 10 == 0) {
        bool doEndGameIfAllPassAlive = true;
        bool clearBotAfterSearch = true;
        int maxMovesPerGame = 5;
        auto shouldStop = []() noexcept { return false; };
        WaitableFlag* shouldPause = nullptr;

        string searchRandSeed = "target testing" + Global::intToString((int)i);
        Search* bot = new Search(botSpec.baseParams, botSpec.nnEval, &logger, searchRandSeed);

        Rand rand(searchRandSeed + "rand");
        OtherGameProperties otherGameProps;
        bool logSearchInfo = false;
        FinishedGameData* gameData = Play::runGame(
          board,nextPla,hist,extraBlackAndKomi,
          botSpec,botSpec,
          bot,bot,
          doEndGameIfAllPassAlive, clearBotAfterSearch,
          logger, logSearchInfo, false,
          maxMovesPerGame, shouldStop,
          shouldPause,
          playSettings, otherGameProps,
          rand,
          nullptr,
          nullptr
        );
        gameData->printDebug(cout);
        delete gameData;
        delete bot;
      }

      bool suc = hist.makeBoardMoveTolerant(board,moves[i].loc,moves[i].pla);
      testAssert(suc);
      nextPla = getOpp(nextPla);
    }
  }

  {
    cout << "====================================================================================================" << endl;
    cout << "====================================================================================================" << endl;
    cout << "====================================================================================================" << endl;
    cout << "Testing turnnumber and early temperatures" << endl;

    int maxRows = 256;
    double firstFileMinRandProp = 1.0;
    int debugOnlyWriteEvery = 1;
    int inputsVersion = 7;

    SearchParams params = SearchParams::forTestsV2();
    params.rootNoiseEnabled = true;
    params.cpuctExploration = 6.0;
    params.useLcbForSelection = false;
    params.rootPolicyTemperatureEarly = 4.0;
    params.chosenMoveTemperatureEarly = 8.0;
    params.rootPolicyTemperature = 1.1;
    params.chosenMoveTemperature = 0.1;
    params.chosenMoveTemperatureHalflife = 20.0;
    params.maxVisits = 50;
    params.drawEquivalentWinsForWhite = 0.5;

    PlaySettings playSettings;
    playSettings.initGamesWithPolicy = false;
    playSettings.sidePositionProb = 0.0;
    playSettings.cheapSearchProb = 0.5;
    playSettings.cheapSearchVisits = 20;
    playSettings.cheapSearchTargetWeight = 0;
    playSettings.minAsymmetricCompensateKomiProb = 0.0;
    playSettings.compensateAfterPolicyInitProb = 0.0;
    playSettings.estimateLeadProb = 1.0;
    playSettings.earlyForkGameProb = 0.0;
    playSettings.forkGameProb = 0.0;

    playSettings.policySurpriseDataWeight = 0.0;
    playSettings.valueSurpriseDataWeight = 0.0;
    playSettings.noResolveTargetWeights = false;
    playSettings.allowResignation = false;
    playSettings.reduceVisits = false;
    playSettings.handicapAsymmetricPlayoutProb = 0;
    playSettings.normalAsymmetricPlayoutProb = 0;
    playSettings.sekiForkHackProb = 0;
    playSettings.fancyKomiVarying = false;

    playSettings.scaleDataWeight = 1.5;

    playSettings.forSelfPlay = true;

    std::map<string,string> cfgParams({
        std::make_pair("maxMovesPerGame","20"),
        std::make_pair("logSearchInfo","true"),
        std::make_pair("logMoves","false"),
        std::make_pair("komiAuto","true"),
        std::make_pair("komiStdev","2.0"),
        std::make_pair("handicapProb","0.0"),
        std::make_pair("handicapCompensateKomiProb","1.0"),
        std::make_pair("sgfCompensateKomiProb","1.0"),
        std::make_pair("forkCompensateKomiProb","1.0"),
        std::make_pair("komiBigStdevProb","0.0"),
        std::make_pair("komiBigStdev","20.0"),
        std::make_pair("drawRandRadius","0.5"),
        std::make_pair("noResultStdev","0.16"),

        std::make_pair("bSizes","9"),
        std::make_pair("bSizeRelProbs","1"),
        std::make_pair("koRules","SIMPLE"),
        std::make_pair("scoringRules","TERRITORY"),
        std::make_pair("taxRules","NONE"),
        std::make_pair("multiStoneSuicideLegals","false"),
        std::make_pair("hasButtons","false"),
        std::make_pair("allowRectangleProb","0.0"),
    });

    MatchPairer::BotSpec botSpec;
    botSpec.botIdx = 0;
    botSpec.botName = "testbot";
    botSpec.nnEval = nnEval;
    botSpec.baseParams = params;

    string seed = "seed-testing-temperature";

    {
      cout << "Turn number initial 0 selfplay with high temperatures" << endl;
      nnEval->clearCache();
      nnEval->clearStats();

      ConfigParser cfg(cfgParams);
      ForkData* forkData = new ForkData();
      GameRunner* gameRunner = new GameRunner(cfg, seed, playSettings, logger);
      auto shouldStop = []() noexcept { return false; };
      WaitableFlag* shouldPause = nullptr;
      TrainingDataWriter dataWriter(&cout,true,inputsVersion, maxRows, firstFileMinRandProp, 9, 9, debugOnlyWriteEvery, seed);

      Sgf::PositionSample startPosSample;
      startPosSample.board = Board(9,9);
      startPosSample.nextPla = P_BLACK;
      startPosSample.moves = std::vector<Move>();
      startPosSample.initialTurnNumber = 0;
      startPosSample.hintLoc = Board::NULL_LOC;
      startPosSample.weight = 10.0;
      startPosSample.trainingWeight = 0.35;

      FinishedGameData* data = gameRunner->runGame(seed, botSpec, botSpec, forkData, &startPosSample, logger, shouldStop, shouldPause, nullptr, nullptr, nullptr);
      data->printDebug(cout);

      dataWriter.writeGame(*data);
      dataWriter.flushIfNonempty();

      delete data;
      delete gameRunner;
      delete forkData;
    }
    {
      cout << "Turn number initial 40 selfplay with high early temperatures" << endl;
      nnEval->clearCache();
      nnEval->clearStats();

      ConfigParser cfg(cfgParams);
      ForkData* forkData = new ForkData();
      GameRunner* gameRunner = new GameRunner(cfg, seed, playSettings, logger);
      auto shouldStop = []() noexcept { return false; };
      WaitableFlag* shouldPause = nullptr;
      TrainingDataWriter dataWriter(&cout,true,inputsVersion, maxRows, firstFileMinRandProp, 9, 9, debugOnlyWriteEvery, seed);

      Sgf::PositionSample startPosSample;
      startPosSample.board = Board(9,9);
      startPosSample.nextPla = P_BLACK;
      startPosSample.moves = std::vector<Move>();
      startPosSample.initialTurnNumber = 40;
      startPosSample.hintLoc = Board::NULL_LOC;
      startPosSample.weight = 10.0;
      startPosSample.trainingWeight = 0.35;

      FinishedGameData* data = gameRunner->runGame(seed, botSpec, botSpec, forkData, &startPosSample, logger, shouldStop, shouldPause, nullptr, nullptr, nullptr);
      data->printDebug(cout);

      dataWriter.writeGame(*data);
      dataWriter.flushIfNonempty();

      //A fork of this game continues its turn numbering from the game's own start rather than from 0.
      {
        testAssert(data->startHist.initialTurnNumber == 40);
        PlaySettings forkPlaySettings = playSettings;
        forkPlaySettings.forkGameProb = 1.0;
        Rand forkRand(seed + "-fork");
        Search* forkBot = new Search(params, nnEval, &logger, seed + "-fork");
        ForkData forkTestData;
        Play::maybeForkGame(data, &forkTestData, forkPlaySettings, forkRand, forkBot);
        const InitialPosition* fork = forkTestData.get(forkRand);
        testAssert(fork != NULL);
        testAssert(fork->hist.initialTurnNumber == 40);
        testAssert(fork->hist.moveHistory.size() >= 1);
        cout << "Fork turn number " << fork->hist.getCurrentTurnNumber() << " after " << fork->hist.moveHistory.size() << " moves" << endl;
        delete fork;
        delete forkBot;
      }

      delete data;
      delete gameRunner;
      delete forkData;
    }
  }


  {
    cout << "====================================================================================================" << endl;
    cout << "====================================================================================================" << endl;
    cout << "====================================================================================================" << endl;
    cout << "Testing no result" << endl;

    int maxRows = 256;
    double firstFileMinRandProp = 1.0;
    int debugOnlyWriteEvery = 1;
    int inputsVersion = 7;

    SearchParams params = SearchParams::forTestsV2();
    params.rootNoiseEnabled = true;
    params.chosenMoveTemperatureEarly = 0.1;
    params.chosenMoveTemperature = 0.1;
    params.maxVisits = 100;
    params.drawEquivalentWinsForWhite = 0.5;

    PlaySettings playSettings;
    playSettings.initGamesWithPolicy = false;
    playSettings.sidePositionProb = 0.3;
    playSettings.cheapSearchProb = 0.5;
    playSettings.cheapSearchVisits = 40;
    playSettings.cheapSearchTargetWeight = 0;
    playSettings.minAsymmetricCompensateKomiProb = 0.0;
    playSettings.compensateAfterPolicyInitProb = 0.0;
    playSettings.estimateLeadProb = 1.0;
    playSettings.earlyForkGameProb = 0.0;
    playSettings.forkGameProb = 0.0;

    playSettings.policySurpriseDataWeight = 0.0;
    playSettings.valueSurpriseDataWeight = 0.0;
    playSettings.noResolveTargetWeights = false;
    playSettings.allowResignation = false;
    playSettings.reduceVisits = false;
    playSettings.handicapAsymmetricPlayoutProb = 0;
    playSettings.normalAsymmetricPlayoutProb = 0;
    playSettings.sekiForkHackProb = 0;
    playSettings.fancyKomiVarying = false;

    playSettings.scaleDataWeight = 1.5;

    playSettings.forSelfPlay = true;

    std::map<string,string> cfgParams({
        std::make_pair("maxMovesPerGame","200"),
        std::make_pair("logSearchInfo","true"),
        std::make_pair("logMoves","false"),
        std::make_pair("komiAuto","true"),
        std::make_pair("komiStdev","3.0"),
        std::make_pair("handicapProb","0.0"),
        std::make_pair("handicapCompensateKomiProb","1.0"),
        std::make_pair("sgfCompensateKomiProb","1.0"),
        std::make_pair("forkCompensateKomiProb","1.0"),
        std::make_pair("komiBigStdevProb","0.0"),
        std::make_pair("komiBigStdev","20.0"),
        std::make_pair("drawRandRadius","0.5"),
        std::make_pair("noResultStdev","0.16"),

        std::make_pair("bSizes","9"),
        std::make_pair("bSizeRelProbs","1"),
        std::make_pair("koRules","SIMPLE"),
        std::make_pair("scoringRules","AREA"),
        std::make_pair("taxRules","SEKI"),
        std::make_pair("multiStoneSuicideLegals","false"),
        std::make_pair("hasButtons","false"),
        std::make_pair("allowRectangleProb","0.0"),
    });

    MatchPairer::BotSpec botSpec;
    botSpec.botIdx = 0;
    botSpec.botName = "testbot";
    botSpec.nnEval = nnEval;
    botSpec.baseParams = params;

    string seed = "seed-testing-temperature";

    {
      cout << "Turn number initial 0 selfplay with high temperatures" << endl;
      nnEval->clearCache();
      nnEval->clearStats();

      ConfigParser cfg(cfgParams);
      ForkData* forkData = new ForkData();
      GameRunner* gameRunner = new GameRunner(cfg, seed, playSettings, logger);
      auto shouldStop = []() noexcept { return false; };
      WaitableFlag* shouldPause = nullptr;
      TrainingDataWriter dataWriter(&cout,true,inputsVersion, maxRows, firstFileMinRandProp, 9, 9, debugOnlyWriteEvery, seed);

      Sgf::PositionSample startPosSample;
      startPosSample.board = Board::parseBoard(9,9,R"%%(
.........
......o..
xxxxxxx..
oooooox..
xo.o.oxx.
.xoxoxoo.
xxxxxxo..
.oooooox.
.........
)%%");
      startPosSample.nextPla = P_WHITE;
      startPosSample.moves = std::vector<Move>();
      startPosSample.initialTurnNumber = 0;
      startPosSample.hintLoc = Board::NULL_LOC;
      startPosSample.weight = 10.0;
      startPosSample.trainingWeight = 0.72;

      FinishedGameData* data = gameRunner->runGame(seed, botSpec, botSpec, forkData, &startPosSample, logger, shouldStop, shouldPause, nullptr, nullptr, nullptr);
      data->printDebug(cout);

      dataWriter.writeGame(*data);
      dataWriter.flushIfNonempty();

      delete data;
      delete gameRunner;
      delete forkData;
    }
  }

  delete nnEval;
  NeuralNet::globalCleanup();
}


void Tests::runSelfplayStatTestsWithNN(const string& modelFile) {
  bool inputsNHWC = true;
  bool useNHWC = false;
  TestCommon::overrideForBackends(inputsNHWC, useNHWC);

  cout << "Running 10b tests for selfplay" << endl;
  NeuralNet::globalInitialize();

  const bool logToStdout = true;
  const bool logToStderr = false;
  const bool logTime = false;
  Logger logger(nullptr, logToStdout, logToStderr, logTime);

  NNEvaluator* nnEval = startNNEval(modelFile,"nneval",logger,0,inputsNHWC,useNHWC,false);

  auto runStatTest = [&](const std::map<string,string>& cfgParams, const PlaySettings& playSettings, const Sgf::PositionSample* startPosSample, const string& name, int numSamples) {
    cout << "--------------------------------------------------------------------------------------" << endl;
    cout << name << endl;
    nnEval->clearCache();
    nnEval->clearStats();

    MatchPairer::BotSpec botSpec;
    botSpec.botIdx = 0;
    botSpec.botName = modelFile;
    botSpec.nnEval = nnEval;
    botSpec.baseParams = SearchParams();
    botSpec.baseParams.maxVisits = 10;

    ConfigParser cfg(cfgParams);
    ForkData* forkData = new ForkData();
    GameRunner* gameRunner = new GameRunner(cfg, "game init stattest1", playSettings, logger);
    auto shouldStop = []() noexcept { return false; };
    WaitableFlag* shouldPause = nullptr;

    std::map<float,int> komiDistribution;
    std::map<int,int> bStoneDistribution;
    std::map<int,int> wStoneDistribution;
    std::map<string,int> bSizeDistribution;
    std::map<int,int> turnDistribution;
    for(int i = 0; i<numSamples; i++) {
      string seed = name + Global::int64ToString(i);
      FinishedGameData* data = gameRunner->runGame(seed, botSpec, botSpec, forkData, startPosSample, logger, shouldStop, shouldPause, nullptr, nullptr, nullptr);
      komiDistribution[data->startHist.rules.komi] += 1;
      bStoneDistribution[data->startBoard.numPlaStonesOnBoard(P_BLACK)] += 1;
      wStoneDistribution[data->startBoard.numPlaStonesOnBoard(P_WHITE)] += 1;
      bSizeDistribution[Global::intToString(data->startBoard.x_size) + "x" + Global::intToString(data->startBoard.y_size)] += 1;
      turnDistribution[data->startHist.getCurrentTurnNumber()] += 1;
      delete data;
    }
    cout << "komiDistribution" << endl;
    for(auto iter = komiDistribution.begin(); iter != komiDistribution.end(); ++iter) {
      cout << Global::strprintf("%+5.1f",iter->first) << " " << iter->second << endl;
    }
    cout << "bStoneDistribution" << endl;
    for(auto iter = bStoneDistribution.begin(); iter != bStoneDistribution.end(); ++iter) {
      cout << Global::strprintf("%3d",iter->first) << " " << iter->second << endl;
    }
    cout << "wStoneDistribution" << endl;
    for(auto iter = wStoneDistribution.begin(); iter != wStoneDistribution.end(); ++iter) {
      cout << Global::strprintf("%3d",iter->first) << " " << iter->second << endl;
    }
    cout << "bSizeDistribution" << endl;
    for(auto iter = bSizeDistribution.begin(); iter != bSizeDistribution.end(); ++iter) {
      cout << iter->first << " " << iter->second << endl;
    }
    cout << "turnDistribution" << endl;
    for(auto iter = turnDistribution.begin(); iter != turnDistribution.end(); ++iter) {
      cout << iter->first << " " << iter->second << endl;
    }
    delete gameRunner;
    delete forkData;
  };

  {
    string name = "Game init test 19x19 mostly vanilla";
    //Statistical test of game initialization
    PlaySettings playSettings;
    playSettings.initGamesWithPolicy = true;
    playSettings.policyInitAreaProp = 0.0;
    playSettings.compensateAfterPolicyInitProb = 1.0;
    playSettings.sidePositionProb = 0;
    playSettings.compensateKomiVisits = 4;
    playSettings.estimateLeadProb = 0.0;
    playSettings.fancyKomiVarying = true;
    playSettings.sekiForkHackProb = 0.0;
    playSettings.earlyForkGameProb = 0.0;
    playSettings.forkGameMinChoices = 2;
    playSettings.earlyForkGameMaxChoices = 3;
    playSettings.forSelfPlay = true;

    std::map<string,string> cfgParams({
        std::make_pair("maxMovesPerGame","0"),
        std::make_pair("logSearchInfo","false"),
        std::make_pair("logMoves","false"),
        std::make_pair("komiAuto","true"),
        std::make_pair("komiStdev","2.0"),
        std::make_pair("handicapProb","0.0"),
        std::make_pair("handicapCompensateKomiProb","1.0"),
        std::make_pair("forkCompensateKomiProb","1.0"),
        std::make_pair("komiBigStdevProb","0.0"),
        std::make_pair("komiBigStdev","20.0"),
        std::make_pair("drawRandRadius","0.5"),
        std::make_pair("noResultStdev","0.16"),

        std::make_pair("bSizes","19"),
        std::make_pair("bSizeRelProbs","1"),
        std::make_pair("koRules","SIMPLE,POSITIONAL,SITUATIONAL"),
        std::make_pair("scoringRules","AREA"),
        std::make_pair("taxRules","NONE,NONE,SEKI,SEKI,ALL"),
        std::make_pair("multiStoneSuicideLegals","false,true"),
        std::make_pair("hasButtons","false,false,true"),
        std::make_pair("allowRectangleProb","0.0"),
    });
    runStatTest(cfgParams,playSettings,NULL,name,100);
  }

  {
    string name = "Game init test 19x19 mostly with territory rules";
    //Statistical test of game initialization
    PlaySettings playSettings;
    playSettings.initGamesWithPolicy = true;
    playSettings.policyInitAreaProp = 0.0;
    playSettings.compensateAfterPolicyInitProb = 1.0;
    playSettings.sidePositionProb = 0;
    playSettings.compensateKomiVisits = 4;
    playSettings.estimateLeadProb = 0.0;
    playSettings.fancyKomiVarying = true;
    playSettings.sekiForkHackProb = 0.0;
    playSettings.earlyForkGameProb = 0.0;
    playSettings.forkGameMinChoices = 2;
    playSettings.earlyForkGameMaxChoices = 3;
    playSettings.forSelfPlay = true;

    std::map<string,string> cfgParams({
        std::make_pair("maxMovesPerGame","0"),
        std::make_pair("logSearchInfo","false"),
        std::make_pair("logMoves","false"),
        std::make_pair("komiAuto","true"),
        std::make_pair("komiStdev","2.0"),
        std::make_pair("handicapProb","0.0"),
        std::make_pair("handicapCompensateKomiProb","1.0"),
        std::make_pair("forkCompensateKomiProb","1.0"),
        std::make_pair("komiBigStdevProb","0.0"),
        std::make_pair("komiBigStdev","20.0"),
        std::make_pair("drawRandRadius","0.5"),
        std::make_pair("noResultStdev","0.16"),

        std::make_pair("bSizes","19"),
        std::make_pair("bSizeRelProbs","1"),
        std::make_pair("koRules","SIMPLE,POSITIONAL,SITUATIONAL"),
        std::make_pair("scoringRules","AREA,TERRITORY"),
        std::make_pair("taxRules","NONE,NONE,SEKI,SEKI,ALL"),
        std::make_pair("multiStoneSuicideLegals","false,true"),
        std::make_pair("hasButtons","false,false,true"),
        std::make_pair("allowRectangleProb","0.0"),
    });
    runStatTest(cfgParams,playSettings,NULL,name,100);
  }

  {
    string name = "Game init test 19x19 komiBigStdev";
    //Statistical test of game initialization
    PlaySettings playSettings;
    playSettings.initGamesWithPolicy = true;
    playSettings.policyInitAreaProp = 0.0;
    playSettings.compensateAfterPolicyInitProb = 1.0;
    playSettings.sidePositionProb = 0;
    playSettings.compensateKomiVisits = 4;
    playSettings.estimateLeadProb = 0.0;
    playSettings.fancyKomiVarying = true;
    playSettings.sekiForkHackProb = 0.0;
    playSettings.earlyForkGameProb = 0.0;
    playSettings.forkGameMinChoices = 2;
    playSettings.earlyForkGameMaxChoices = 3;
    playSettings.forSelfPlay = true;

    std::map<string,string> cfgParams({
        std::make_pair("maxMovesPerGame","0"),
        std::make_pair("logSearchInfo","false"),
        std::make_pair("logMoves","false"),
        std::make_pair("komiAuto","true"),
        std::make_pair("komiStdev","2.0"),
        std::make_pair("handicapProb","0.0"),
        std::make_pair("handicapCompensateKomiProb","1.0"),
        std::make_pair("forkCompensateKomiProb","1.0"),
        std::make_pair("komiBigStdevProb","0.3"),
        std::make_pair("komiBigStdev","20.0"),
        std::make_pair("drawRandRadius","0.5"),
        std::make_pair("noResultStdev","0.16"),

        std::make_pair("bSizes","19"),
        std::make_pair("bSizeRelProbs","1"),
        std::make_pair("koRules","SIMPLE,POSITIONAL,SITUATIONAL"),
        std::make_pair("scoringRules","AREA"),
        std::make_pair("taxRules","NONE,NONE,SEKI,SEKI,ALL"),
        std::make_pair("multiStoneSuicideLegals","false,true"),
        std::make_pair("hasButtons","false,false,true"),
        std::make_pair("allowRectangleProb","0.0"),
    });
    runStatTest(cfgParams,playSettings,NULL,name,100);
  }

  {
    string name = "Game init test 9x9 komiBigStdev";
    //Statistical test of game initialization
    PlaySettings playSettings;
    playSettings.initGamesWithPolicy = true;
    playSettings.policyInitAreaProp = 0.0;
    playSettings.compensateAfterPolicyInitProb = 1.0;
    playSettings.sidePositionProb = 0;
    playSettings.compensateKomiVisits = 4;
    playSettings.estimateLeadProb = 0.0;
    playSettings.fancyKomiVarying = true;
    playSettings.sekiForkHackProb = 0.0;
    playSettings.earlyForkGameProb = 0.0;
    playSettings.forkGameMinChoices = 2;
    playSettings.earlyForkGameMaxChoices = 3;
    playSettings.forSelfPlay = true;

    std::map<string,string> cfgParams({
        std::make_pair("maxMovesPerGame","0"),
        std::make_pair("logSearchInfo","false"),
        std::make_pair("logMoves","false"),
        std::make_pair("komiAuto","true"),
        std::make_pair("komiStdev","2.0"),
        std::make_pair("handicapProb","0.0"),
        std::make_pair("handicapCompensateKomiProb","1.0"),
        std::make_pair("forkCompensateKomiProb","1.0"),
        std::make_pair("komiBigStdevProb","0.3"),
        std::make_pair("komiBigStdev","20.0"),
        std::make_pair("drawRandRadius","0.5"),
        std::make_pair("noResultStdev","0.16"),

        std::make_pair("bSizes","9"),
        std::make_pair("bSizeRelProbs","1"),
        std::make_pair("koRules","SIMPLE,POSITIONAL,SITUATIONAL"),
        std::make_pair("scoringRules","AREA"),
        std::make_pair("taxRules","NONE,NONE,SEKI,SEKI,ALL"),
        std::make_pair("multiStoneSuicideLegals","false,true"),
        std::make_pair("hasButtons","false,false,true"),
        std::make_pair("allowRectangleProb","0.0"),
    });
    runStatTest(cfgParams,playSettings,NULL,name,100);
  }

  {
    string name = "Game init test 19x19 policy init and make fair low temp";
    //Statistical test of game initialization
    PlaySettings playSettings;
    playSettings.initGamesWithPolicy = true;
    playSettings.policyInitAreaProp = 0.05;
    playSettings.policyInitAreaTemperature = 0.3;
    playSettings.compensateAfterPolicyInitProb = 1.0;
    playSettings.sidePositionProb = 0;
    playSettings.compensateKomiVisits = 4;
    playSettings.estimateLeadProb = 0.0;
    playSettings.fancyKomiVarying = true;
    playSettings.sekiForkHackProb = 0.0;
    playSettings.earlyForkGameProb = 0.0;
    playSettings.forkGameMinChoices = 2;
    playSettings.earlyForkGameMaxChoices = 3;
    playSettings.forSelfPlay = true;

    std::map<string,string> cfgParams({
        std::make_pair("maxMovesPerGame","0"),
        std::make_pair("logSearchInfo","false"),
        std::make_pair("logMoves","false"),
        std::make_pair("komiAuto","true"),
        std::make_pair("komiStdev","2.0"),
        std::make_pair("handicapProb","0.0"),
        std::make_pair("handicapCompensateKomiProb","1.0"),
        std::make_pair("forkCompensateKomiProb","1.0"),
        std::make_pair("komiBigStdevProb","0.0"),
        std::make_pair("komiBigStdev","20.0"),
        std::make_pair("drawRandRadius","0.5"),
        std::make_pair("noResultStdev","0.16"),

        std::make_pair("bSizes","19"),
        std::make_pair("bSizeRelProbs","1"),
        std::make_pair("koRules","SIMPLE,POSITIONAL,SITUATIONAL"),
        std::make_pair("scoringRules","AREA"),
        std::make_pair("taxRules","NONE,NONE,SEKI,SEKI,ALL"),
        std::make_pair("multiStoneSuicideLegals","false,true"),
        std::make_pair("hasButtons","false,false,true"),
        std::make_pair("allowRectangleProb","0.0"),
    });
    runStatTest(cfgParams,playSettings,NULL,name,100);
  }
  {
    string name = "Game init test 19x19 policy init and make fair low temp gamma shape 2";
    //Statistical test of game initialization
    PlaySettings playSettings;
    playSettings.initGamesWithPolicy = true;
    playSettings.policyInitAreaProp = 0.05;
    playSettings.policyInitAreaTemperature = 0.3;
    playSettings.policyInitGammaShape = 2.0;
    playSettings.compensateAfterPolicyInitProb = 1.0;
    playSettings.sidePositionProb = 0;
    playSettings.compensateKomiVisits = 4;
    playSettings.estimateLeadProb = 0.0;
    playSettings.fancyKomiVarying = true;
    playSettings.sekiForkHackProb = 0.0;
    playSettings.earlyForkGameProb = 0.0;
    playSettings.forkGameMinChoices = 2;
    playSettings.earlyForkGameMaxChoices = 3;
    playSettings.forSelfPlay = true;

    std::map<string,string> cfgParams({
        std::make_pair("maxMovesPerGame","0"),
        std::make_pair("logSearchInfo","false"),
        std::make_pair("logMoves","false"),
        std::make_pair("komiAuto","true"),
        std::make_pair("komiStdev","2.0"),
        std::make_pair("handicapProb","0.0"),
        std::make_pair("handicapCompensateKomiProb","1.0"),
        std::make_pair("forkCompensateKomiProb","1.0"),
        std::make_pair("komiBigStdevProb","0.0"),
        std::make_pair("komiBigStdev","20.0"),
        std::make_pair("drawRandRadius","0.5"),
        std::make_pair("noResultStdev","0.16"),

        std::make_pair("bSizes","19"),
        std::make_pair("bSizeRelProbs","1"),
        std::make_pair("koRules","SIMPLE,POSITIONAL,SITUATIONAL"),
        std::make_pair("scoringRules","AREA"),
        std::make_pair("taxRules","NONE,NONE,SEKI,SEKI,ALL"),
        std::make_pair("multiStoneSuicideLegals","false,true"),
        std::make_pair("hasButtons","false,false,true"),
        std::make_pair("allowRectangleProb","0.0"),
    });
    runStatTest(cfgParams,playSettings,NULL,name,100);
  }
  {
    string name = "Game init test 19x19 policy init and make fair low temp gamma shape 30";
    //Statistical test of game initialization
    PlaySettings playSettings;
    playSettings.initGamesWithPolicy = true;
    playSettings.policyInitAreaProp = 0.05;
    playSettings.policyInitGammaShape = 30.0;
    playSettings.policyInitAreaTemperature = 0.3;
    playSettings.compensateAfterPolicyInitProb = 1.0;
    playSettings.sidePositionProb = 0;
    playSettings.compensateKomiVisits = 4;
    playSettings.estimateLeadProb = 0.0;
    playSettings.fancyKomiVarying = true;
    playSettings.sekiForkHackProb = 0.0;
    playSettings.earlyForkGameProb = 0.0;
    playSettings.forkGameMinChoices = 2;
    playSettings.earlyForkGameMaxChoices = 3;
    playSettings.forSelfPlay = true;

    std::map<string,string> cfgParams({
        std::make_pair("maxMovesPerGame","0"),
        std::make_pair("logSearchInfo","false"),
        std::make_pair("logMoves","false"),
        std::make_pair("komiAuto","true"),
        std::make_pair("komiStdev","2.0"),
        std::make_pair("handicapProb","0.0"),
        std::make_pair("handicapCompensateKomiProb","1.0"),
        std::make_pair("forkCompensateKomiProb","1.0"),
        std::make_pair("komiBigStdevProb","0.0"),
        std::make_pair("komiBigStdev","20.0"),
        std::make_pair("drawRandRadius","0.5"),
        std::make_pair("noResultStdev","0.16"),

        std::make_pair("bSizes","19"),
        std::make_pair("bSizeRelProbs","1"),
        std::make_pair("koRules","SIMPLE,POSITIONAL,SITUATIONAL"),
        std::make_pair("scoringRules","AREA"),
        std::make_pair("taxRules","NONE,NONE,SEKI,SEKI,ALL"),
        std::make_pair("multiStoneSuicideLegals","false,true"),
        std::make_pair("hasButtons","false,false,true"),
        std::make_pair("allowRectangleProb","0.0"),
    });
    runStatTest(cfgParams,playSettings,NULL,name,100);
  }

  {
    string name = "Game init test 19x19 policy init and make fair";
    //Statistical test of game initialization
    PlaySettings playSettings;
    playSettings.initGamesWithPolicy = true;
    playSettings.policyInitAreaProp = 0.05;
    playSettings.compensateAfterPolicyInitProb = 1.0;
    playSettings.sidePositionProb = 0;
    playSettings.compensateKomiVisits = 4;
    playSettings.estimateLeadProb = 0.0;
    playSettings.fancyKomiVarying = true;
    playSettings.sekiForkHackProb = 0.0;
    playSettings.earlyForkGameProb = 0.0;
    playSettings.forkGameMinChoices = 2;
    playSettings.earlyForkGameMaxChoices = 3;
    playSettings.forSelfPlay = true;

    std::map<string,string> cfgParams({
        std::make_pair("maxMovesPerGame","0"),
        std::make_pair("logSearchInfo","false"),
        std::make_pair("logMoves","false"),
        std::make_pair("komiAuto","true"),
        std::make_pair("komiStdev","2.0"),
        std::make_pair("handicapProb","0.0"),
        std::make_pair("handicapCompensateKomiProb","1.0"),
        std::make_pair("forkCompensateKomiProb","1.0"),
        std::make_pair("komiBigStdevProb","0.0"),
        std::make_pair("komiBigStdev","20.0"),
        std::make_pair("drawRandRadius","0.5"),
        std::make_pair("noResultStdev","0.16"),

        std::make_pair("bSizes","19"),
        std::make_pair("bSizeRelProbs","1"),
        std::make_pair("koRules","SIMPLE,POSITIONAL,SITUATIONAL"),
        std::make_pair("scoringRules","AREA"),
        std::make_pair("taxRules","NONE,NONE,SEKI,SEKI,ALL"),
        std::make_pair("multiStoneSuicideLegals","false,true"),
        std::make_pair("hasButtons","false,false,true"),
        std::make_pair("allowRectangleProb","0.0"),
    });
    runStatTest(cfgParams,playSettings,NULL,name,100);
  }

  {
    string name = "Game init test 19x19 policy init and half make fair";
    //Statistical test of game initialization
    PlaySettings playSettings;
    playSettings.initGamesWithPolicy = true;
    playSettings.policyInitAreaProp = 0.05;
    playSettings.compensateAfterPolicyInitProb = 0.5;
    playSettings.sidePositionProb = 0;
    playSettings.compensateKomiVisits = 4;
    playSettings.estimateLeadProb = 0.0;
    playSettings.fancyKomiVarying = true;
    playSettings.sekiForkHackProb = 0.0;
    playSettings.earlyForkGameProb = 0.0;
    playSettings.forkGameMinChoices = 2;
    playSettings.earlyForkGameMaxChoices = 3;
    playSettings.forSelfPlay = true;

    std::map<string,string> cfgParams({
        std::make_pair("maxMovesPerGame","0"),
        std::make_pair("logSearchInfo","false"),
        std::make_pair("logMoves","false"),
        std::make_pair("komiAuto","true"),
        std::make_pair("komiStdev","2.0"),
        std::make_pair("handicapProb","0.0"),
        std::make_pair("handicapCompensateKomiProb","1.0"),
        std::make_pair("forkCompensateKomiProb","1.0"),
        std::make_pair("komiBigStdevProb","0.0"),
        std::make_pair("komiBigStdev","20.0"),
        std::make_pair("drawRandRadius","0.5"),
        std::make_pair("noResultStdev","0.16"),

        std::make_pair("bSizes","19"),
        std::make_pair("bSizeRelProbs","1"),
        std::make_pair("koRules","SIMPLE,POSITIONAL,SITUATIONAL"),
        std::make_pair("scoringRules","AREA"),
        std::make_pair("taxRules","NONE,NONE,SEKI,SEKI,ALL"),
        std::make_pair("multiStoneSuicideLegals","false,true"),
        std::make_pair("hasButtons","false,false,true"),
        std::make_pair("allowRectangleProb","0.0"),
    });
    runStatTest(cfgParams,playSettings,NULL,name,100);
  }

  {
    string name = "Game handcap bigger stdev";
    //Statistical test of game initialization
    PlaySettings playSettings;
    playSettings.initGamesWithPolicy = false;
    playSettings.policyInitAreaProp = 0.00;
    playSettings.compensateAfterPolicyInitProb = 0.0;
    playSettings.sidePositionProb = 0;
    playSettings.compensateKomiVisits = 4;
    playSettings.estimateLeadProb = 0.0;
    playSettings.fancyKomiVarying = true;
    playSettings.sekiForkHackProb = 0.0;
    playSettings.earlyForkGameProb = 0.0;
    playSettings.forkGameMinChoices = 2;
    playSettings.earlyForkGameMaxChoices = 3;
    playSettings.forSelfPlay = true;

    std::map<string,string> cfgParams({
        std::make_pair("maxMovesPerGame","0"),
        std::make_pair("logSearchInfo","false"),
        std::make_pair("logMoves","false"),
        std::make_pair("komiAuto","true"),
        std::make_pair("komiStdev","0.5"),
        std::make_pair("handicapProb","1.0"),
        std::make_pair("handicapCompensateKomiProb","0.5"),
        std::make_pair("forkCompensateKomiProb","1.0"),
        std::make_pair("komiBigStdevProb","0.50"),
        std::make_pair("komiBigStdev","5.0"),
        std::make_pair("komiBiggerStdevProb","0.10"),
        std::make_pair("komiBiggerStdev","100.0"),
        std::make_pair("drawRandRadius","0.5"),
        std::make_pair("noResultStdev","0.16"),

        std::make_pair("bSizes","14"),
        std::make_pair("bSizeRelProbs","1"),
        std::make_pair("koRules","SIMPLE,POSITIONAL,SITUATIONAL"),
        std::make_pair("scoringRules","AREA"),
        std::make_pair("taxRules","NONE,NONE,SEKI,SEKI,ALL"),
        std::make_pair("multiStoneSuicideLegals","false,true"),
        std::make_pair("hasButtons","false,false,true"),
        std::make_pair("allowRectangleProb","0.0"),
    });
    runStatTest(cfgParams,playSettings,NULL,name,100);
  }

  {
    string name = "Game handcap consistent";
    //Statistical test of game initialization
    PlaySettings playSettings;
    playSettings.initGamesWithPolicy = false;
    playSettings.policyInitAreaProp = 0.00;
    playSettings.compensateAfterPolicyInitProb = 0.0;
    playSettings.sidePositionProb = 0;
    playSettings.compensateKomiVisits = 4;
    playSettings.estimateLeadProb = 0.0;
    playSettings.fancyKomiVarying = true;
    playSettings.sekiForkHackProb = 0.0;
    playSettings.earlyForkGameProb = 0.0;
    playSettings.forkGameMinChoices = 2;
    playSettings.earlyForkGameMaxChoices = 3;
    playSettings.forSelfPlay = true;

    std::map<string,string> cfgParams({
        std::make_pair("maxMovesPerGame","0"),
        std::make_pair("logSearchInfo","false"),
        std::make_pair("logMoves","false"),
        std::make_pair("komiAuto","true"),
        std::make_pair("komiStdev","0.1"),
        std::make_pair("handicapProb","0.5"),
        std::make_pair("handicapCompensateKomiProb","1.0"),
        std::make_pair("forkCompensateKomiProb","1.0"),
        std::make_pair("komiBigStdevProb","0.0"),
        std::make_pair("komiBigStdev","5.0"),
        std::make_pair("komiBiggerStdevProb","0.0"),
        std::make_pair("komiBiggerStdev","100.0"),
        std::make_pair("sgfKomiInterpZeroProb","0.0"),
        std::make_pair("handicapKomiInterpZeroProb","0.0"),
        std::make_pair("drawRandRadius","0.5"),
        std::make_pair("noResultStdev","0.16"),

        std::make_pair("bSizes","14"),
        std::make_pair("bSizeRelProbs","1"),
        std::make_pair("koRules","SIMPLE,POSITIONAL,SITUATIONAL"),
        std::make_pair("scoringRules","AREA"),
        std::make_pair("taxRules","NONE,NONE,SEKI,SEKI,ALL"),
        std::make_pair("multiStoneSuicideLegals","false,true"),
        std::make_pair("hasButtons","false,false,true"),
        std::make_pair("allowRectangleProb","0.0"),
    });
    runStatTest(cfgParams,playSettings,NULL,name,100);
  }

  {
    string name = "Game handcap consistent interpZero";
    //Statistical test of game initialization
    PlaySettings playSettings;
    playSettings.initGamesWithPolicy = false;
    playSettings.policyInitAreaProp = 0.00;
    playSettings.compensateAfterPolicyInitProb = 0.0;
    playSettings.sidePositionProb = 0;
    playSettings.compensateKomiVisits = 4;
    playSettings.estimateLeadProb = 0.0;
    playSettings.fancyKomiVarying = true;
    playSettings.sekiForkHackProb = 0.0;
    playSettings.earlyForkGameProb = 0.0;
    playSettings.forkGameMinChoices = 2;
    playSettings.earlyForkGameMaxChoices = 3;
    playSettings.forSelfPlay = true;

    std::map<string,string> cfgParams({
        std::make_pair("maxMovesPerGame","0"),
        std::make_pair("logSearchInfo","false"),
        std::make_pair("logMoves","false"),
        std::make_pair("komiAuto","true"),
        std::make_pair("komiStdev","0.1"),
        std::make_pair("handicapProb","0.5"),
        std::make_pair("handicapCompensateKomiProb","1.0"),
        std::make_pair("forkCompensateKomiProb","1.0"),
        std::make_pair("komiBigStdevProb","0.0"),
        std::make_pair("komiBigStdev","5.0"),
        std::make_pair("komiBiggerStdevProb","0.0"),
        std::make_pair("komiBiggerStdev","100.0"),
        std::make_pair("sgfKomiInterpZeroProb","0.0"),
        std::make_pair("handicapKomiInterpZeroProb","0.5"),
        std::make_pair("drawRandRadius","0.5"),
        std::make_pair("noResultStdev","0.16"),

        std::make_pair("bSizes","14"),
        std::make_pair("bSizeRelProbs","1"),
        std::make_pair("koRules","SIMPLE,POSITIONAL,SITUATIONAL"),
        std::make_pair("scoringRules","AREA"),
        std::make_pair("taxRules","NONE,NONE,SEKI,SEKI,ALL"),
        std::make_pair("multiStoneSuicideLegals","false,true"),
        std::make_pair("hasButtons","false,false,true"),
        std::make_pair("allowRectangleProb","0.0"),
    });
    runStatTest(cfgParams,playSettings,NULL,name,100);
  }

  {
    string name = "Game init test 19x19 policy init and not make fair, low komi stdev";
    //Statistical test of game initialization
    PlaySettings playSettings;
    playSettings.initGamesWithPolicy = true;
    playSettings.policyInitAreaProp = 0.05;
    playSettings.compensateAfterPolicyInitProb = 0.0;
    playSettings.sidePositionProb = 0;
    playSettings.compensateKomiVisits = 4;
    playSettings.estimateLeadProb = 0.0;
    playSettings.fancyKomiVarying = false;
    playSettings.sekiForkHackProb = 0.0;
    playSettings.earlyForkGameProb = 0.0;
    playSettings.forkGameMinChoices = 2;
    playSettings.earlyForkGameMaxChoices = 3;
    playSettings.forSelfPlay = true;

    std::map<string,string> cfgParams({
        std::make_pair("maxMovesPerGame","0"),
        std::make_pair("logSearchInfo","false"),
        std::make_pair("logMoves","false"),
        std::make_pair("komiAuto","true"),
        std::make_pair("komiStdev","0.5"),
        std::make_pair("handicapProb","0.0"),
        std::make_pair("handicapCompensateKomiProb","1.0"),
        std::make_pair("forkCompensateKomiProb","1.0"),
        std::make_pair("komiBigStdevProb","0.0"),
        std::make_pair("komiBigStdev","20.0"),
        std::make_pair("drawRandRadius","0.5"),
        std::make_pair("noResultStdev","0.16"),

        std::make_pair("bSizes","19"),
        std::make_pair("bSizeRelProbs","1"),
        std::make_pair("koRules","SIMPLE,POSITIONAL,SITUATIONAL"),
        std::make_pair("scoringRules","AREA"),
        std::make_pair("taxRules","NONE,NONE,SEKI,SEKI,ALL"),
        std::make_pair("multiStoneSuicideLegals","false,true"),
        std::make_pair("hasButtons","false,false,true"),
        std::make_pair("allowRectangleProb","0.0"),
    });
    runStatTest(cfgParams,playSettings,NULL,name,100);
  }

  {
    string name = "Game init test 19x19 fork and half make fair, policy init not make fair, low komi stdev";
    //Statistical test of game initialization
    PlaySettings playSettings;
    playSettings.initGamesWithPolicy = true;
    playSettings.policyInitAreaProp = 0.05;
    playSettings.compensateAfterPolicyInitProb = 0.0;
    playSettings.sidePositionProb = 0;
    playSettings.compensateKomiVisits = 4;
    playSettings.estimateLeadProb = 0.0;
    playSettings.fancyKomiVarying = false;
    playSettings.sekiForkHackProb = 0.0;
    playSettings.earlyForkGameProb = 0.75;
    playSettings.earlyForkGameExpectedMoveProp = 0.01;
    playSettings.forkGameMinChoices = 2;
    playSettings.earlyForkGameMaxChoices = 3;
    playSettings.forSelfPlay = true;

    std::map<string,string> cfgParams({
        std::make_pair("maxMovesPerGame","0"),
        std::make_pair("logSearchInfo","false"),
        std::make_pair("logMoves","false"),
        std::make_pair("komiAuto","true"),
        std::make_pair("komiStdev","0.5"),
        std::make_pair("handicapProb","0.0"),
        std::make_pair("handicapCompensateKomiProb","1.0"),
        std::make_pair("forkCompensateKomiProb","0.5"),
        std::make_pair("komiBigStdevProb","0.0"),
        std::make_pair("komiBigStdev","20.0"),
        std::make_pair("drawRandRadius","0.5"),
        std::make_pair("noResultStdev","0.16"),

        std::make_pair("bSizes","19"),
        std::make_pair("bSizeRelProbs","1"),
        std::make_pair("koRules","SIMPLE,POSITIONAL,SITUATIONAL"),
        std::make_pair("scoringRules","AREA"),
        std::make_pair("taxRules","NONE,NONE,SEKI,SEKI,ALL"),
        std::make_pair("multiStoneSuicideLegals","false,true"),
        std::make_pair("hasButtons","false,false,true"),
        std::make_pair("allowRectangleProb","0.0"),
    });
    runStatTest(cfgParams,playSettings,NULL,name,100);
  }

  {
    string name = "Game init test 19x19 fork many choices and half make fair, policy init not make fair, low komi stdev";
    //Statistical test of game initialization
    PlaySettings playSettings;
    playSettings.initGamesWithPolicy = true;
    playSettings.policyInitAreaProp = 0.05;
    playSettings.compensateAfterPolicyInitProb = 0.0;
    playSettings.sidePositionProb = 0;
    playSettings.compensateKomiVisits = 4;
    playSettings.estimateLeadProb = 0.0;
    playSettings.fancyKomiVarying = false;
    playSettings.sekiForkHackProb = 0.0;
    playSettings.earlyForkGameProb = 0.75;
    playSettings.earlyForkGameExpectedMoveProp = 0.01;
    playSettings.forkGameMinChoices = 16;
    playSettings.earlyForkGameMaxChoices = 20;
    playSettings.forSelfPlay = true;

    std::map<string,string> cfgParams({
        std::make_pair("maxMovesPerGame","0"),
        std::make_pair("logSearchInfo","false"),
        std::make_pair("logMoves","false"),
        std::make_pair("komiAuto","true"),
        std::make_pair("komiStdev","0.5"),
        std::make_pair("handicapProb","0.0"),
        std::make_pair("handicapCompensateKomiProb","1.0"),
        std::make_pair("forkCompensateKomiProb","0.5"),
        std::make_pair("komiBigStdevProb","0.0"),
        std::make_pair("komiBigStdev","20.0"),
        std::make_pair("drawRandRadius","0.5"),
        std::make_pair("noResultStdev","0.16"),

        std::make_pair("bSizes","19"),
        std::make_pair("bSizeRelProbs","1"),
        std::make_pair("koRules","SIMPLE,POSITIONAL,SITUATIONAL"),
        std::make_pair("scoringRules","AREA"),
        std::make_pair("taxRules","NONE,NONE,SEKI,SEKI,ALL"),
        std::make_pair("multiStoneSuicideLegals","false,true"),
        std::make_pair("hasButtons","false,false,true"),
        std::make_pair("allowRectangleProb","0.0"),
    });
    runStatTest(cfgParams,playSettings,NULL,name,100);
  }

  {
    string name = "Game init test 19x19 fork many choices and half make fair, policy init not make fair, low komi stdev, fancy";
    //Statistical test of game initialization
    PlaySettings playSettings;
    playSettings.initGamesWithPolicy = true;
    playSettings.policyInitAreaProp = 0.05;
    playSettings.compensateAfterPolicyInitProb = 0.0;
    playSettings.sidePositionProb = 0;
    playSettings.compensateKomiVisits = 4;
    playSettings.estimateLeadProb = 0.0;
    playSettings.fancyKomiVarying = true;
    playSettings.sekiForkHackProb = 0.0;
    playSettings.earlyForkGameProb = 0.75;
    playSettings.earlyForkGameExpectedMoveProp = 0.01;
    playSettings.forkGameMinChoices = 16;
    playSettings.earlyForkGameMaxChoices = 20;
    playSettings.forSelfPlay = true;

    std::map<string,string> cfgParams({
        std::make_pair("maxMovesPerGame","0"),
        std::make_pair("logSearchInfo","false"),
        std::make_pair("logMoves","false"),
        std::make_pair("komiAuto","true"),
        std::make_pair("komiStdev","0.5"),
        std::make_pair("handicapProb","0.0"),
        std::make_pair("handicapCompensateKomiProb","1.0"),
        std::make_pair("forkCompensateKomiProb","0.5"),
        std::make_pair("komiBigStdevProb","0.0"),
        std::make_pair("komiBigStdev","20.0"),
        std::make_pair("drawRandRadius","0.5"),
        std::make_pair("noResultStdev","0.16"),

        std::make_pair("bSizes","19"),
        std::make_pair("bSizeRelProbs","1"),
        std::make_pair("koRules","SIMPLE,POSITIONAL,SITUATIONAL"),
        std::make_pair("scoringRules","AREA"),
        std::make_pair("taxRules","NONE,NONE,SEKI,SEKI,ALL"),
        std::make_pair("multiStoneSuicideLegals","false,true"),
        std::make_pair("hasButtons","false,false,true"),
        std::make_pair("allowRectangleProb","0.0"),
    });
    runStatTest(cfgParams,playSettings,NULL,name,100);
  }

  {
    string name = "Game init test 19x19 handicap";
    //Statistical test of game initialization
    PlaySettings playSettings;
    playSettings.initGamesWithPolicy = true;
    playSettings.policyInitAreaProp = 0.0;
    playSettings.compensateAfterPolicyInitProb = 0.0;
    playSettings.sidePositionProb = 0;
    playSettings.compensateKomiVisits = 4;
    playSettings.estimateLeadProb = 0.0;
    playSettings.fancyKomiVarying = false;
    playSettings.sekiForkHackProb = 0.0;
    playSettings.earlyForkGameProb = 0.0;
    playSettings.forkGameMinChoices = 2;
    playSettings.earlyForkGameMaxChoices = 3;
    playSettings.forSelfPlay = true;

    std::map<string,string> cfgParams({
        std::make_pair("maxMovesPerGame","0"),
        std::make_pair("logSearchInfo","false"),
        std::make_pair("logMoves","false"),
        std::make_pair("komiAuto","true"),
        std::make_pair("komiStdev","0.5"),
        std::make_pair("handicapProb","1.0"),
        std::make_pair("handicapCompensateKomiProb","0.5"),
        std::make_pair("forkCompensateKomiProb","1.0"),
        std::make_pair("komiBigStdevProb","0.0"),
        std::make_pair("komiBigStdev","20.0"),
        std::make_pair("drawRandRadius","0.5"),
        std::make_pair("noResultStdev","0.16"),

        std::make_pair("bSizes","19"),
        std::make_pair("bSizeRelProbs","1"),
        std::make_pair("koRules","SIMPLE,POSITIONAL,SITUATIONAL"),
        std::make_pair("scoringRules","AREA"),
        std::make_pair("taxRules","NONE,NONE,SEKI,SEKI,ALL"),
        std::make_pair("multiStoneSuicideLegals","false,true"),
        std::make_pair("hasButtons","false,false,true"),
        std::make_pair("allowRectangleProb","0.0"),
    });
    runStatTest(cfgParams,playSettings,NULL,name,100);
  }

  {
    string name = "Game init test 19x19 handicap low temp";
    //Statistical test of game initialization
    PlaySettings playSettings;
    playSettings.initGamesWithPolicy = true;
    playSettings.policyInitAreaProp = 0.0;
    playSettings.handicapTemperature = 0.5;
    playSettings.compensateAfterPolicyInitProb = 0.0;
    playSettings.sidePositionProb = 0;
    playSettings.compensateKomiVisits = 4;
    playSettings.estimateLeadProb = 0.0;
    playSettings.fancyKomiVarying = false;
    playSettings.sekiForkHackProb = 0.0;
    playSettings.earlyForkGameProb = 0.0;
    playSettings.forkGameMinChoices = 2;
    playSettings.earlyForkGameMaxChoices = 3;
    playSettings.forSelfPlay = true;

    std::map<string,string> cfgParams({
        std::make_pair("maxMovesPerGame","0"),
        std::make_pair("logSearchInfo","false"),
        std::make_pair("logMoves","false"),
        std::make_pair("komiAuto","true"),
        std::make_pair("komiStdev","0.5"),
        std::make_pair("handicapProb","1.0"),
        std::make_pair("handicapCompensateKomiProb","0.5"),
        std::make_pair("forkCompensateKomiProb","1.0"),
        std::make_pair("komiBigStdevProb","0.0"),
        std::make_pair("komiBigStdev","20.0"),
        std::make_pair("drawRandRadius","0.5"),
        std::make_pair("noResultStdev","0.16"),

        std::make_pair("bSizes","19"),
        std::make_pair("bSizeRelProbs","1"),
        std::make_pair("koRules","SIMPLE,POSITIONAL,SITUATIONAL"),
        std::make_pair("scoringRules","AREA"),
        std::make_pair("taxRules","NONE,NONE,SEKI,SEKI,ALL"),
        std::make_pair("multiStoneSuicideLegals","false,true"),
        std::make_pair("hasButtons","false,false,true"),
        std::make_pair("allowRectangleProb","0.0"),
    });
    runStatTest(cfgParams,playSettings,NULL,name,100);
  }

  {
    string name = "Game init test 19x19 handicap low temp fancy";
    //Statistical test of game initialization
    PlaySettings playSettings;
    playSettings.initGamesWithPolicy = true;
    playSettings.policyInitAreaProp = 0.0;
    playSettings.handicapTemperature = 0.5;
    playSettings.compensateAfterPolicyInitProb = 0.0;
    playSettings.sidePositionProb = 0;
    playSettings.compensateKomiVisits = 4;
    playSettings.estimateLeadProb = 0.0;
    playSettings.fancyKomiVarying = true;
    playSettings.sekiForkHackProb = 0.0;
    playSettings.earlyForkGameProb = 0.0;
    playSettings.forkGameMinChoices = 2;
    playSettings.earlyForkGameMaxChoices = 3;
    playSettings.forSelfPlay = true;

    std::map<string,string> cfgParams({
        std::make_pair("maxMovesPerGame","0"),
        std::make_pair("logSearchInfo","false"),
        std::make_pair("logMoves","false"),
        std::make_pair("komiAuto","true"),
        std::make_pair("komiStdev","0.5"),
        std::make_pair("handicapProb","1.0"),
        std::make_pair("handicapCompensateKomiProb","0.5"),
        std::make_pair("forkCompensateKomiProb","1.0"),
        std::make_pair("komiBigStdevProb","0.0"),
        std::make_pair("komiBigStdev","20.0"),
        std::make_pair("drawRandRadius","0.5"),
        std::make_pair("noResultStdev","0.16"),

        std::make_pair("bSizes","19"),
        std::make_pair("bSizeRelProbs","1"),
        std::make_pair("koRules","SIMPLE,POSITIONAL,SITUATIONAL"),
        std::make_pair("scoringRules","AREA"),
        std::make_pair("taxRules","NONE,NONE,SEKI,SEKI,ALL"),
        std::make_pair("multiStoneSuicideLegals","false,true"),
        std::make_pair("hasButtons","false,false,true"),
        std::make_pair("allowRectangleProb","0.0"),
    });
    runStatTest(cfgParams,playSettings,NULL,name,100);
  }

  {
    string name = "Game init test sgfpos empty board";
    //Statistical test of game initialization
    PlaySettings playSettings;
    playSettings.initGamesWithPolicy = true;
    playSettings.policyInitAreaProp = 0.05;
    playSettings.compensateAfterPolicyInitProb = 0.0;
    playSettings.sidePositionProb = 0;
    playSettings.compensateKomiVisits = 4;
    playSettings.estimateLeadProb = 0.0;
    playSettings.fancyKomiVarying = true;
    playSettings.sekiForkHackProb = 0.0;
    playSettings.earlyForkGameProb = 0.0;
    playSettings.forkGameMinChoices = 2;
    playSettings.earlyForkGameMaxChoices = 3;
    playSettings.forSelfPlay = true;

    Sgf::PositionSample startPosSample;
    startPosSample.board = Board(19,19);
    startPosSample.nextPla = P_BLACK;
    startPosSample.moves = std::vector<Move>();
    startPosSample.initialTurnNumber = 0;
    startPosSample.hintLoc = Board::NULL_LOC;
    startPosSample.weight = 1.0;

    std::map<string,string> cfgParams({
        std::make_pair("maxMovesPerGame","0"),
        std::make_pair("logSearchInfo","false"),
        std::make_pair("logMoves","false"),
        std::make_pair("komiAuto","true"),
        std::make_pair("komiStdev","2.0"),
        std::make_pair("handicapProb","0.0"),
        std::make_pair("handicapCompensateKomiProb","1.0"),
        std::make_pair("forkCompensateKomiProb","1.0"),
        std::make_pair("komiBigStdevProb","0.0"),
        std::make_pair("komiBigStdev","20.0"),
        std::make_pair("drawRandRadius","0.5"),
        std::make_pair("noResultStdev","0.16"),

        std::make_pair("bSizes","19"),
        std::make_pair("bSizeRelProbs","1"),
        std::make_pair("koRules","SIMPLE,POSITIONAL,SITUATIONAL"),
        std::make_pair("scoringRules","AREA"),
        std::make_pair("taxRules","NONE,NONE,SEKI,SEKI,ALL"),
        std::make_pair("multiStoneSuicideLegals","false,true"),
        std::make_pair("hasButtons","false,false,true"),
        std::make_pair("allowRectangleProb","0.0"),
    });
    runStatTest(cfgParams,playSettings,&startPosSample,name,100);
  }

  {
    string name = "Game init test sgfpos empty board with init";
    //Statistical test of game initialization
    PlaySettings playSettings;
    playSettings.initGamesWithPolicy = true;
    playSettings.policyInitAreaProp = 0.0;
    playSettings.startPosesPolicyInitAreaProp = 0.05;
    playSettings.compensateAfterPolicyInitProb = 0.0;
    playSettings.sidePositionProb = 0;
    playSettings.compensateKomiVisits = 4;
    playSettings.estimateLeadProb = 0.0;
    playSettings.fancyKomiVarying = true;
    playSettings.sekiForkHackProb = 0.0;
    playSettings.earlyForkGameProb = 0.0;
    playSettings.forkGameMinChoices = 2;
    playSettings.earlyForkGameMaxChoices = 3;
    playSettings.forSelfPlay = true;

    Sgf::PositionSample startPosSample;
    startPosSample.board = Board(19,19);
    startPosSample.nextPla = P_BLACK;
    startPosSample.moves = std::vector<Move>();
    startPosSample.initialTurnNumber = 0;
    startPosSample.hintLoc = Board::NULL_LOC;
    startPosSample.weight = 1.0;

    std::map<string,string> cfgParams({
        std::make_pair("maxMovesPerGame","0"),
        std::make_pair("logSearchInfo","false"),
        std::make_pair("logMoves","false"),
        std::make_pair("komiAuto","true"),
        std::make_pair("komiStdev","2.0"),
        std::make_pair("handicapProb","0.0"),
        std::make_pair("handicapCompensateKomiProb","1.0"),
        std::make_pair("forkCompensateKomiProb","1.0"),
        std::make_pair("komiBigStdevProb","0.0"),
        std::make_pair("komiBigStdev","20.0"),
        std::make_pair("drawRandRadius","0.5"),
        std::make_pair("noResultStdev","0.16"),

        std::make_pair("bSizes","19"),
        std::make_pair("bSizeRelProbs","1"),
        std::make_pair("koRules","SIMPLE,POSITIONAL,SITUATIONAL"),
        std::make_pair("scoringRules","AREA"),
        std::make_pair("taxRules","NONE,NONE,SEKI,SEKI,ALL"),
        std::make_pair("multiStoneSuicideLegals","false,true"),
        std::make_pair("hasButtons","false,false,true"),
        std::make_pair("allowRectangleProb","0.0"),
    });
    runStatTest(cfgParams,playSettings,&startPosSample,name,100);
  }

  {
    string name = "Game init test sgfpos nonempty board with init and different turn number";
    //Statistical test of game initialization
    PlaySettings playSettings;
    playSettings.initGamesWithPolicy = true;
    playSettings.policyInitAreaProp = 0.0;
    playSettings.startPosesPolicyInitAreaProp = 0.20;
    playSettings.compensateAfterPolicyInitProb = 0.0;
    playSettings.sidePositionProb = 0;
    playSettings.compensateKomiVisits = 4;
    playSettings.estimateLeadProb = 0.0;
    playSettings.fancyKomiVarying = true;
    playSettings.sekiForkHackProb = 0.0;
    playSettings.earlyForkGameProb = 0.0;
    playSettings.forkGameMinChoices = 2;
    playSettings.earlyForkGameMaxChoices = 3;
    playSettings.forSelfPlay = true;

    Sgf::PositionSample startPosSample;
    startPosSample.board = Board::parseBoard(9,9,R"%%(
.........
.o...o...
..x......
oooooooo.
xxxxxxxx.
ox.......
.ox.x..x.
oox.x....
.o.......
)%%");
    startPosSample.nextPla = P_BLACK;
    startPosSample.moves = std::vector<Move>({
        Move(Location::getLoc(8,3,9),P_BLACK),
      });
    startPosSample.initialTurnNumber = 50;
    startPosSample.hintLoc = Board::NULL_LOC;
    startPosSample.weight = 10.0;

    std::map<string,string> cfgParams({
        std::make_pair("maxMovesPerGame","0"),
        std::make_pair("logSearchInfo","false"),
        std::make_pair("logMoves","false"),
        std::make_pair("komiAuto","true"),
        std::make_pair("komiStdev","2.0"),
        std::make_pair("handicapProb","0.0"),
        std::make_pair("handicapCompensateKomiProb","1.0"),
        std::make_pair("forkCompensateKomiProb","1.0"),
        std::make_pair("komiBigStdevProb","0.0"),
        std::make_pair("komiBigStdev","20.0"),
        std::make_pair("drawRandRadius","0.5"),
        std::make_pair("noResultStdev","0.16"),

        std::make_pair("bSizes","9"),
        std::make_pair("bSizeRelProbs","1"),
        std::make_pair("koRules","SIMPLE,POSITIONAL,SITUATIONAL"),
        std::make_pair("scoringRules","AREA"),
        std::make_pair("taxRules","NONE,NONE,SEKI,SEKI,ALL"),
        std::make_pair("multiStoneSuicideLegals","false,true"),
        std::make_pair("hasButtons","false,false,true"),
        std::make_pair("allowRectangleProb","0.0"),
    });
    runStatTest(cfgParams,playSettings,&startPosSample,name,100);
  }

  {
    string name = "Game init test rectangles";
    //Statistical test of game initialization
    PlaySettings playSettings;
    playSettings.initGamesWithPolicy = true;
    playSettings.policyInitAreaProp = 0.0;
    playSettings.compensateAfterPolicyInitProb = 0.0;
    playSettings.sidePositionProb = 0;
    playSettings.compensateKomiVisits = 4;
    playSettings.estimateLeadProb = 0.0;
    playSettings.fancyKomiVarying = true;
    playSettings.sekiForkHackProb = 0.0;
    playSettings.earlyForkGameProb = 0.0;
    playSettings.forkGameMinChoices = 2;
    playSettings.earlyForkGameMaxChoices = 3;
    playSettings.forSelfPlay = true;

    std::map<string,string> cfgParams({
        std::make_pair("maxMovesPerGame","0"),
        std::make_pair("logSearchInfo","false"),
        std::make_pair("logMoves","false"),
        std::make_pair("komiAuto","true"),
        std::make_pair("komiStdev","2.0"),
        std::make_pair("handicapProb","0.0"),
        std::make_pair("handicapCompensateKomiProb","1.0"),
        std::make_pair("forkCompensateKomiProb","1.0"),
        std::make_pair("komiBigStdevProb","0.0"),
        std::make_pair("komiBigStdev","20.0"),
        std::make_pair("drawRandRadius","0.5"),
        std::make_pair("noResultStdev","0.16"),

        std::make_pair("bSizes","9,13,19"),
        std::make_pair("bSizeRelProbs","1,1,1"),
        std::make_pair("koRules","SIMPLE,POSITIONAL,SITUATIONAL"),
        std::make_pair("scoringRules","AREA"),
        std::make_pair("taxRules","NONE,NONE,SEKI,SEKI,ALL"),
        std::make_pair("multiStoneSuicideLegals","false,true"),
        std::make_pair("hasButtons","false,false,true"),
        std::make_pair("allowRectangleProb","0.1"),
    });
    runStatTest(cfgParams,playSettings,NULL,name,100);
  }
  {
    string name = "Game init test sgfpos black first with big black handicap, flipKomiProbWhenNoCompensate 0";
    //Statistical test of game initialization
    PlaySettings playSettings;
    playSettings.initGamesWithPolicy = false;
    playSettings.sidePositionProb = 0;
    playSettings.compensateKomiVisits = 4;
    playSettings.flipKomiProbWhenNoCompensate = 0.0;
    playSettings.estimateLeadProb = 0.0;
    playSettings.fancyKomiVarying = true;
    playSettings.sekiForkHackProb = 0.0;
    playSettings.earlyForkGameProb = 0.0;
    playSettings.forSelfPlay = true;

    Sgf::PositionSample startPosSample;
    startPosSample.board = Board(19,19);
    startPosSample.nextPla = P_BLACK;
    startPosSample.moves = std::vector<Move>({
        Move(Location::getLoc(3,3,19),P_BLACK),
        Move(Board::PASS_LOC,P_WHITE),
        Move(Location::getLoc(16,16,19),P_BLACK),
        Move(Board::PASS_LOC,P_WHITE),
        Move(Location::getLoc(3,16,19),P_BLACK),
        Move(Location::getLoc(16,3,19),P_WHITE),
      });
    startPosSample.initialTurnNumber = 0;
    startPosSample.hintLoc = Board::NULL_LOC;
    startPosSample.weight = 1.0;

    std::map<string,string> cfgParams({
        std::make_pair("maxMovesPerGame","0"),
        std::make_pair("logSearchInfo","false"),
        std::make_pair("logMoves","false"),
        std::make_pair("komiAuto","true"),
        std::make_pair("komiStdev","1.0"),
        std::make_pair("handicapProb","0.0"),
        std::make_pair("handicapCompensateKomiProb","1.0"),
        std::make_pair("forkCompensateKomiProb","1.0"),
        std::make_pair("sgfCompensateKomiProb","0.5"),
        std::make_pair("komiBigStdevProb","0.0"),
        std::make_pair("komiBigStdev","20.0"),
        std::make_pair("drawRandRadius","0.5"),
        std::make_pair("noResultStdev","0.16"),

        std::make_pair("bSizes","19"),
        std::make_pair("bSizeRelProbs","1"),
        std::make_pair("koRules","SIMPLE,POSITIONAL,SITUATIONAL"),
        std::make_pair("scoringRules","AREA"),
        std::make_pair("taxRules","NONE,NONE,SEKI,SEKI,ALL"),
        std::make_pair("multiStoneSuicideLegals","false,true"),
        std::make_pair("hasButtons","false,false,true"),
        std::make_pair("allowRectangleProb","0.0"),
    });
    runStatTest(cfgParams,playSettings,&startPosSample,name,100);
  }
  {
    string name = "Game init test sgfpos white first with big black handicap, flipKomiProbWhenNoCompensate 0";
    //Statistical test of game initialization
    PlaySettings playSettings;
    playSettings.initGamesWithPolicy = false;
    playSettings.sidePositionProb = 0;
    playSettings.compensateKomiVisits = 4;
    playSettings.flipKomiProbWhenNoCompensate = 0.0;
    playSettings.estimateLeadProb = 0.0;
    playSettings.fancyKomiVarying = true;
    playSettings.sekiForkHackProb = 0.0;
    playSettings.earlyForkGameProb = 0.0;
    playSettings.forSelfPlay = true;

    Sgf::PositionSample startPosSample;
    startPosSample.board = Board(19,19);
    startPosSample.nextPla = P_BLACK;
    startPosSample.moves = std::vector<Move>({
        Move(Location::getLoc(3,3,19),P_BLACK),
        Move(Board::PASS_LOC,P_WHITE),
        Move(Location::getLoc(16,16,19),P_BLACK),
        Move(Board::PASS_LOC,P_WHITE),
        Move(Location::getLoc(3,16,19),P_BLACK),
      });
    startPosSample.initialTurnNumber = 0;
    startPosSample.hintLoc = Board::NULL_LOC;
    startPosSample.weight = 1.0;

    std::map<string,string> cfgParams({
        std::make_pair("maxMovesPerGame","0"),
        std::make_pair("logSearchInfo","false"),
        std::make_pair("logMoves","false"),
        std::make_pair("komiAuto","true"),
        std::make_pair("komiStdev","1.0"),
        std::make_pair("handicapProb","0.0"),
        std::make_pair("handicapCompensateKomiProb","1.0"),
        std::make_pair("forkCompensateKomiProb","1.0"),
        std::make_pair("sgfCompensateKomiProb","0.5"),
        std::make_pair("komiBigStdevProb","0.0"),
        std::make_pair("komiBigStdev","20.0"),
        std::make_pair("drawRandRadius","0.5"),
        std::make_pair("noResultStdev","0.16"),

        std::make_pair("bSizes","19"),
        std::make_pair("bSizeRelProbs","1"),
        std::make_pair("koRules","SIMPLE,POSITIONAL,SITUATIONAL"),
        std::make_pair("scoringRules","AREA"),
        std::make_pair("taxRules","NONE,NONE,SEKI,SEKI,ALL"),
        std::make_pair("multiStoneSuicideLegals","false,true"),
        std::make_pair("hasButtons","false,false,true"),
        std::make_pair("allowRectangleProb","0.0"),
    });
    runStatTest(cfgParams,playSettings,&startPosSample,name,100);
  }
  {
    string name = "Game init test sgfpos black first with big black handicap, flipKomiProbWhenNoCompensate 0.25";
    //Statistical test of game initialization
    PlaySettings playSettings;
    playSettings.initGamesWithPolicy = false;
    playSettings.sidePositionProb = 0;
    playSettings.compensateKomiVisits = 4;
    playSettings.flipKomiProbWhenNoCompensate = 0.25;
    playSettings.estimateLeadProb = 0.0;
    playSettings.fancyKomiVarying = true;
    playSettings.sekiForkHackProb = 0.0;
    playSettings.earlyForkGameProb = 0.0;
    playSettings.forSelfPlay = true;

    Sgf::PositionSample startPosSample;
    startPosSample.board = Board(19,19);
    startPosSample.nextPla = P_BLACK;
    startPosSample.moves = std::vector<Move>({
        Move(Location::getLoc(3,3,19),P_BLACK),
        Move(Board::PASS_LOC,P_WHITE),
        Move(Location::getLoc(16,16,19),P_BLACK),
        Move(Board::PASS_LOC,P_WHITE),
        Move(Location::getLoc(3,16,19),P_BLACK),
        Move(Location::getLoc(16,3,19),P_WHITE),
      });
    startPosSample.initialTurnNumber = 0;
    startPosSample.hintLoc = Board::NULL_LOC;
    startPosSample.weight = 1.0;

    std::map<string,string> cfgParams({
        std::make_pair("maxMovesPerGame","0"),
        std::make_pair("logSearchInfo","false"),
        std::make_pair("logMoves","false"),
        std::make_pair("komiAuto","true"),
        std::make_pair("komiStdev","1.0"),
        std::make_pair("handicapProb","0.0"),
        std::make_pair("handicapCompensateKomiProb","1.0"),
        std::make_pair("forkCompensateKomiProb","1.0"),
        std::make_pair("sgfCompensateKomiProb","0.5"),
        std::make_pair("komiBigStdevProb","0.0"),
        std::make_pair("komiBigStdev","20.0"),
        std::make_pair("drawRandRadius","0.5"),
        std::make_pair("noResultStdev","0.16"),

        std::make_pair("bSizes","19"),
        std::make_pair("bSizeRelProbs","1"),
        std::make_pair("koRules","SIMPLE,POSITIONAL,SITUATIONAL"),
        std::make_pair("scoringRules","AREA"),
        std::make_pair("taxRules","NONE,NONE,SEKI,SEKI,ALL"),
        std::make_pair("multiStoneSuicideLegals","false,true"),
        std::make_pair("hasButtons","false,false,true"),
        std::make_pair("allowRectangleProb","0.0"),
    });
    runStatTest(cfgParams,playSettings,&startPosSample,name,100);
  }
  {
    string name = "Game init test sgfpos white first with big black handicap, flipKomiProbWhenNoCompensate 0.25";
    //Statistical test of game initialization
    PlaySettings playSettings;
    playSettings.initGamesWithPolicy = false;
    playSettings.sidePositionProb = 0;
    playSettings.compensateKomiVisits = 4;
    playSettings.flipKomiProbWhenNoCompensate = 0.25;
    playSettings.estimateLeadProb = 0.0;
    playSettings.fancyKomiVarying = true;
    playSettings.sekiForkHackProb = 0.0;
    playSettings.earlyForkGameProb = 0.0;
    playSettings.forSelfPlay = true;

    Sgf::PositionSample startPosSample;
    startPosSample.board = Board(19,19);
    startPosSample.nextPla = P_BLACK;
    startPosSample.moves = std::vector<Move>({
        Move(Location::getLoc(3,3,19),P_BLACK),
        Move(Board::PASS_LOC,P_WHITE),
        Move(Location::getLoc(16,16,19),P_BLACK),
        Move(Board::PASS_LOC,P_WHITE),
        Move(Location::getLoc(3,16,19),P_BLACK),
      });
    startPosSample.initialTurnNumber = 0;
    startPosSample.hintLoc = Board::NULL_LOC;
    startPosSample.weight = 1.0;

    std::map<string,string> cfgParams({
        std::make_pair("maxMovesPerGame","0"),
        std::make_pair("logSearchInfo","false"),
        std::make_pair("logMoves","false"),
        std::make_pair("komiAuto","true"),
        std::make_pair("komiStdev","1.0"),
        std::make_pair("handicapProb","0.0"),
        std::make_pair("handicapCompensateKomiProb","1.0"),
        std::make_pair("forkCompensateKomiProb","1.0"),
        std::make_pair("sgfCompensateKomiProb","0.5"),
        std::make_pair("komiBigStdevProb","0.0"),
        std::make_pair("komiBigStdev","20.0"),
        std::make_pair("drawRandRadius","0.5"),
        std::make_pair("noResultStdev","0.16"),

        std::make_pair("bSizes","19"),
        std::make_pair("bSizeRelProbs","1"),
        std::make_pair("koRules","SIMPLE,POSITIONAL,SITUATIONAL"),
        std::make_pair("scoringRules","AREA"),
        std::make_pair("taxRules","NONE,NONE,SEKI,SEKI,ALL"),
        std::make_pair("multiStoneSuicideLegals","false,true"),
        std::make_pair("hasButtons","false,false,true"),
        std::make_pair("allowRectangleProb","0.0"),
    });
    runStatTest(cfgParams,playSettings,&startPosSample,name,100);
  }

  {
    string name = "Game interpZero with whole board ownership";
    //Statistical test of game initialization
    PlaySettings playSettings;
    playSettings.initGamesWithPolicy = false;
    playSettings.policyInitAreaProp = 0.00;
    playSettings.compensateAfterPolicyInitProb = 0.0;
    playSettings.sidePositionProb = 0;
    playSettings.compensateKomiVisits = 4;
    playSettings.estimateLeadProb = 0.0;
    playSettings.fancyKomiVarying = true;
    playSettings.sekiForkHackProb = 0.0;
    playSettings.earlyForkGameProb = 0.0;
    playSettings.forkGameMinChoices = 2;
    playSettings.earlyForkGameMaxChoices = 3;
    playSettings.forSelfPlay = true;

    Sgf::PositionSample startPosSample;
    startPosSample.board = Board(19,19);
    startPosSample.nextPla = P_BLACK;
    startPosSample.moves = std::vector<Move>();
    startPosSample.initialTurnNumber = 0;
    startPosSample.hintLoc = Board::NULL_LOC;
    startPosSample.weight = 1.0;
    for(int y = 0; y<19; y++) {
      for(int x = 0; x<19; x++) {
        if((x + (y/5)) % 2 == 0) {
          startPosSample.board.setStone(Location::getLoc(x,y,startPosSample.board.x_size), C_BLACK);
        }
      }
    }

    std::map<string,string> cfgParams({
        std::make_pair("maxMovesPerGame","0"),
        std::make_pair("logSearchInfo","false"),
        std::make_pair("logMoves","false"),
        std::make_pair("komiAuto","true"),
        std::make_pair("komiStdev","0.1"),
        std::make_pair("handicapProb","0.5"),
        std::make_pair("handicapCompensateKomiProb","1.0"),
        std::make_pair("forkCompensateKomiProb","1.0"),
        std::make_pair("komiBigStdevProb","0.0"),
        std::make_pair("komiBigStdev","5.0"),
        std::make_pair("komiBiggerStdevProb","0.0"),
        std::make_pair("komiBiggerStdev","100.0"),
        std::make_pair("sgfKomiInterpZeroProb","0.5"),
        std::make_pair("drawRandRadius","0.5"),
        std::make_pair("noResultStdev","0.16"),

        std::make_pair("bSizes","19"),
        std::make_pair("bSizeRelProbs","1"),
        std::make_pair("koRules","SIMPLE,POSITIONAL,SITUATIONAL"),
        std::make_pair("scoringRules","AREA"),
        std::make_pair("taxRules","NONE,NONE,SEKI,SEKI,ALL"),
        std::make_pair("multiStoneSuicideLegals","false,true"),
        std::make_pair("hasButtons","false,false,true"),
        std::make_pair("allowRectangleProb","0.0"),
    });
    runStatTest(cfgParams,playSettings,&startPosSample,name,100);
  }

  delete nnEval;
  NeuralNet::globalCleanup();
}


void Tests::runSekiTrainWriteTests(const string& modelFile) {
  bool inputsNHWC = true;
  bool useNHWC = false;
  TestCommon::overrideForBackends(inputsNHWC, useNHWC);

  cout << "Running test for how a seki gets recorded" << endl;
  NeuralNet::globalInitialize();

  int nnXLen = 13;
  int nnYLen = 13;

  const bool logToStdout = true;
  const bool logToStderr = false;
  const bool logTime = false;
  Logger logger(nullptr, logToStdout, logToStderr, logTime);

  NNEvaluator* nnEval = startNNEval(modelFile,"nneval",logger,0,inputsNHWC,useNHWC,false);

  auto run = [&](const string& sgfStr, const string& seedBase, const Rules& rules) {
    int inputsVersion = 6;
    int maxRows = 256;
    double firstFileMinRandProp = 1.0;
    int debugOnlyWriteEvery = 1000;
    TrainingDataWriter dataWriter(&cout,true,inputsVersion, maxRows, firstFileMinRandProp, nnXLen, nnYLen, debugOnlyWriteEvery, seedBase+"dwriter");

    nnEval->clearCache();
    nnEval->clearStats();

    SearchParams params;
    params.maxVisits = 30;
    params.drawEquivalentWinsForWhite = 0.5;

    MatchPairer::BotSpec botSpec;
    botSpec.botIdx = 0;
    botSpec.botName = string("test");
    botSpec.nnEval = nnEval;
    botSpec.baseParams = params;

    std::unique_ptr<CompactSgf> sgf = CompactSgf::parse(sgfStr);
    Board initialBoard;
    Player initialPla;
    BoardHistory initialHist;

    ExtraBlackAndKomi extraBlackAndKomi;
    extraBlackAndKomi.extraBlack = 0;
    extraBlackAndKomi.komiMean = rules.komi;
    extraBlackAndKomi.komiStdev = 0;
    int turnIdx = (int)sgf->moves.size();
    sgf->setupBoardAndHistAssumeLegal(rules,initialBoard,initialPla,initialHist,turnIdx,BoardHistoryModes(false,false));

    bool doEndGameIfAllPassAlive = true;
    bool clearBotAfterSearch = true;
    int maxMovesPerGame = 1;
    auto shouldStop = []() noexcept { return false; };
    WaitableFlag* shouldPause = nullptr;
    PlaySettings playSettings;
    playSettings.initGamesWithPolicy = false;
    playSettings.sidePositionProb = 0;
    playSettings.cheapSearchProb = 0;
    playSettings.cheapSearchVisits = 0;
    playSettings.cheapSearchTargetWeight = 0;
    playSettings.earlyForkGameProb = 0;
    playSettings.earlyForkGameExpectedMoveProp = 0;
    playSettings.forkGameMinChoices = 2;
    playSettings.earlyForkGameMaxChoices = 2;
    playSettings.compensateKomiVisits = 5;
    playSettings.forSelfPlay = true;

    string searchRandSeed = seedBase+"search";
    Search* bot = new Search(botSpec.baseParams, botSpec.nnEval, &logger, searchRandSeed);

    Rand rand(seedBase+"play");
    OtherGameProperties otherGameProps;
    FinishedGameData* gameData = Play::runGame(
      initialBoard,initialPla,initialHist,extraBlackAndKomi,
      botSpec,botSpec,
      bot,bot,
      doEndGameIfAllPassAlive, clearBotAfterSearch,
      logger, false, false,
      maxMovesPerGame, shouldStop,
      shouldPause,
      playSettings, otherGameProps,
      rand,
      nullptr,
      nullptr
    );

    cout << "seedBase: " << seedBase << endl;
    gameData->endHist.printDebugInfo(cout,gameData->endHist.getRecentBoard(0));
    dataWriter.writeGame(*gameData);
    dataWriter.flushIfNonempty();
    delete gameData;
    delete bot;
    cout << endl;
  };

  vector<Rules> ruless = {
    Rules(Rules::KO_SIMPLE, Rules::SCORING_AREA, Rules::TAX_NONE, false, false, Rules::WHB_ZERO, false, 0.0f),
    Rules(Rules::KO_SIMPLE, Rules::SCORING_TERRITORY, Rules::TAX_NONE, false, false, Rules::WHB_ZERO, false, 0.0f),
    Rules(Rules::KO_SIMPLE, Rules::SCORING_AREA, Rules::TAX_SEKI, false, false, Rules::WHB_ZERO, false, 0.0f),
    Rules(Rules::KO_SIMPLE, Rules::SCORING_TERRITORY, Rules::TAX_SEKI, false, false, Rules::WHB_ZERO, false, 0.0f),
    Rules(Rules::KO_SIMPLE, Rules::SCORING_AREA, Rules::TAX_ALL, false, false, Rules::WHB_ZERO, false, 0.0f),
    Rules(Rules::KO_SIMPLE, Rules::SCORING_TERRITORY, Rules::TAX_ALL, false, false, Rules::WHB_ZERO, false, 0.0f),
  };

  string sgfStr = "(;KM[0.0]PB[]SZ[13]PW[]AP[Sabaki:0.43.3]CA[UTF-8];B[aj];W[bi];B[bk];W[cj];B[cl];W[dk];B[dm];W[el];B[dl];W[ek];B[ck];W[dj];B[bj];W[ci];B[al];W[bm];B[fm];W[em];B[fl];W[ai];B[fk];W[dh];B[fj];W[bl];B[gi];W[eg];B[hh];W[ff];B[ig];W[ge];B[jf];W[hd];B[fi];W[di];B[gh];W[dg];B[hg];W[fe];B[ke];W[ic];B[ld];W[jb];B[fh];W[he];B[je];W[jc];B[kd];W[ja];B[md];W[la];B[mb];W[ka];B[mc];W[gc];B[jh];W[cc];B[kk];W[cf];B[jk];W[dc];B[ej];W[ei];B[eh];W[fg];B[gg];W[gf];B[hf];W[ie];B[if];W[id];B[jd];W[kc];B[lb];W[kb];B[lc])";

  for(int r = 0; r<ruless.size(); r++) {
    run(sgfStr,"abc",ruless[r]);
  }

  sgfStr = "(;FF[4]CA[UTF-8]AP[GoGui:1.4.9]SZ[13]KM[0];B[jj];W[kd];B[lc];W[kc];B[ld];W[ke];B[lb];W[kb];B[la];W[mb];B[le];W[kf];B[lf];W[lg];B[kg];W[lh];B[jg];W[mc];B[mf];W[md];B[ji];W[kk];B[jk];W[kj];B[jl];W[kl];B[ki];W[li];B[ie];W[hd];B[id];W[hc];B[he];W[ic];B[ge];W[fc];B[fk];W[ee];B[fh];W[dg];B[dk];W[ci];B[cb];W[cc];B[bc];W[cd];B[bd];W[db];B[bb];W[ce];B[aa];W[ck];B[dj];W[cj];B[ka];W[jb];B[ja];W[ia];B[mg];W[mh];B[kh];W[lk];B[be];W[bf];B[cf];W[bg];B[ca];W[da];B[dc];W[ec];B[dd];W[de];B[ei];W[ff];B[ml];W[mk];B[lm];W[km];B[mj];W[lj];B[jm];W[dl];B[el];W[cl];B[gf];W[mi];B[fg];W[eg];B[fe];W[ef];B[fd];W[ed];B[af];W[ag];B[ae];W[jf];B[if];W[em];B[fm];W[dm];B[di];W[dh];B[gd];W[gc];B[jd];W[jc];B[eh];W[je];B[df];W[cg];B[ib])";

  for(int r = 0; r<ruless.size(); r++) {
    run(sgfStr,"def",ruless[r]);
  }

  {
    cout << "==============================================================" << endl;
    cout << "Also testing status logic inference!" << endl;
    SearchParams params;
    string searchRandSeed = "test statuses";
    Search* bot = new Search(params, nnEval, &logger, searchRandSeed);

    auto testStatuses = [&bot](const Board& board, const BoardHistory& hist, Player pla) {
      int numVisits = 50;
      vector<double> ownership = PlayUtils::computeOwnership(bot,board,hist,pla,numVisits);
      vector<double> buf;
      vector<bool> isAlive = PlayUtils::computeAnticipatedStatusesWithOwnership(bot,board,hist,pla,numVisits,buf);
      testAssert(bot->alwaysIncludeOwnerMap == false);
      cout << "Search assumes " << PlayerIO::playerToString(pla) << " first" << endl;
      cout << "Rules " << hist.rules << endl;
      cout << board << endl;
      for(int y = 0; y<board.y_size; y++) {
        for(int x = 0; x<board.x_size; x++) {
          Loc loc = Location::getLoc(x,y,board.x_size);
          if(board.colors[loc] == C_EMPTY)
            cout << ".";
          else
            cout << (isAlive[loc] ? "a" : "d");
        }
        cout << endl;
      }
      cout << endl;
      for(int y = 0; y<board.y_size; y++) {
        for(int x = 0; x<board.x_size; x++) {
          int pos = NNPos::xyToPos(x,y,bot->nnXLen);
          int ownershipValue = (int)round(100*ownership[pos]);
          string s;
          if(ownershipValue >= 99)
            s = "    W";
          else if(ownershipValue <= -99)
            s = "    B";
          else
            s = Global::strprintf(" %+4d", ownershipValue);
          cout << s;
        }
        cout << endl;
      }
      cout << endl;
    };

    {
      Board board = Board::parseBoard(9,9,R"%%(
.........
.o...o...
..x......
oooooooo.
xxxxxxxx.
ox.......
.ox.x..x.
oox.x....
.o.......
)%%");
      BoardHistory hist(board,P_BLACK,Rules::parseRules("tromp-taylor"),0,BoardHistoryModes(false,false));
      testStatuses(board,hist,P_BLACK);
      BoardHistory hist2(board,P_WHITE,Rules::parseRules("tromp-taylor"),0,BoardHistoryModes(false,false));
      testStatuses(board,hist2,P_WHITE);
    }
    //The neural net that we're using for this test actually produces a lot of nonsense because it doesn't
    //understand the seki. But that's okay, we'll just leave this test here anyways
    {
      Board board = Board::parseBoard(9,9,R"%%(
o.o.xxo.x
oooooxxxx
xxxxxoooo
....x....
xxx..o.o.
ooxxx.o..
.ooox.o..
xo.ox.xoo
.xxox.xx.
)%%");
      BoardHistory hist(board,P_WHITE,Rules::parseRules("tromp-taylor"),0,BoardHistoryModes(false,false));
      testStatuses(board,hist,P_WHITE);
      BoardHistory hist2(board,P_WHITE,Rules::parseRules("japanese"),0,BoardHistoryModes(false,false));
      testStatuses(board,hist2,P_WHITE);

    }

    delete bot;
    cout << "==============================================================" << endl;
  }

  delete nnEval;
  NeuralNet::globalCleanup();
  cout << "Done" << endl;
}

void Tests::runPassAliveSuicideGameTests() {
  bool inputsNHWC = true;
  bool useNHWC = false;
  TestCommon::overrideForBackends(inputsNHWC, useNHWC);

  cout << "Running pass-alive-under-suicide-rules game and training write tests" << endl;
  NeuralNet::globalInitialize();

  const bool logToStdout = true;
  const bool logToStderr = false;
  const bool logTime = false;
  Logger logger(nullptr, logToStdout, logToStderr, logTime);

  Rules rules = Rules::parseRules("chinese");
  testAssert(!rules.multiStoneSuicideLegal);

  //Runs a full game with the given per-bot alwaysComputePassAliveUnderSuicideRules settings.
  //The nnEval is a debugSkipNeuralNet eval, which counts as declaring support, so Auto resolves to
  //true. excludeTerritoryAdjacentToAtari is pinned off so that these games exercise only the
  //pass-alive mode.
  auto runGameWithModes = [&](const string& seedBase, enabled_t modeB, enabled_t modeW, bool forSelfPlay, const Rules& gameRules) {
    NNEvaluator* nnEval = startNNEval("/dev/null",seedBase+"nneval",logger,0,inputsNHWC,useNHWC,false);

    SearchParams paramsB;
    paramsB.maxVisits = 100;
    paramsB.drawEquivalentWinsForWhite = 0.5;
    paramsB.excludeTerritoryAdjacentToAtari = enabled_t::False;
    paramsB.alwaysComputePassAliveUnderSuicideRules = modeB;
    SearchParams paramsW = paramsB;
    paramsW.alwaysComputePassAliveUnderSuicideRules = modeW;

    MatchPairer::BotSpec botSpecB;
    botSpecB.botIdx = 0;
    botSpecB.botName = string("botB");
    botSpecB.nnEval = nnEval;
    botSpecB.baseParams = paramsB;
    MatchPairer::BotSpec botSpecW;
    botSpecW.botIdx = forSelfPlay ? 0 : 1;
    botSpecW.botName = forSelfPlay ? string("botB") : string("botW");
    botSpecW.nnEval = nnEval;
    botSpecW.baseParams = paramsW;

    Board initialBoard(7,7);
    Player initialPla = P_BLACK;
    int initialEncorePhase = 0;
    BoardHistory initialHist(initialBoard,initialPla,gameRules,initialEncorePhase,BoardHistoryModes(false,false));

    ExtraBlackAndKomi extraBlackAndKomi;
    extraBlackAndKomi.extraBlack = 0;
    extraBlackAndKomi.komiMean = gameRules.komi;
    extraBlackAndKomi.komiStdev = 0;
    bool doEndGameIfAllPassAlive = true;
    bool clearBotBeforeSearch = true;
    int maxMovesPerGame = 60;
    auto shouldStop = []() noexcept { return false; };
    WaitableFlag* shouldPause = nullptr;
    PlaySettings playSettings;
    if(forSelfPlay) {
      playSettings.initGamesWithPolicy = true;
      playSettings.policyInitAreaProp = 0.04;
      playSettings.sidePositionProb = 0.10;
      playSettings.forSelfPlay = true;
    }
    Rand rand(seedBase+"play");
    OtherGameProperties otherGameProps;
    FinishedGameData* gameData = Play::runGame(
      initialBoard,initialPla,initialHist,extraBlackAndKomi,
      botSpecB,botSpecW,
      seedBase+"search",
      doEndGameIfAllPassAlive, clearBotBeforeSearch,
      logger, false, false,
      maxMovesPerGame, shouldStop,
      shouldPause,
      playSettings, otherGameProps,
      rand,
      nullptr,
      nullptr
    );
    delete nnEval;
    return gameData;
  };

  //Selfplay game with the mode forced on for both bots. The game-level history records the mode,
  //adjudication and featurization run under suicide-mode pass-alive computation, and every training
  //row records it in globalTargetsNC channel 68.
  {
    int maxRows = 256;
    double firstFileMinRandProp = 1.0;
    int debugOnlyWriteEvery = 5;
    int inputsVersion = 7;
    TrainingDataWriter dataWriter(&cout,true,inputsVersion, maxRows, firstFileMinRandProp, 7, 7, debugOnlyWriteEvery, "passalivesuicidedwriter");
    FinishedGameData* gameData = runGameWithModes("passalive-forcedtrue", enabled_t::True, enabled_t::True, true, rules);
    cout << "seedBase: passalive-forcedtrue" << endl;
    cout << "Game-level alwaysComputePassAliveUnderSuicideRules: " << gameData->endHist.modes.alwaysComputePassAliveUnderSuicideRules << endl;
    testAssert(gameData->startHist.modes.alwaysComputePassAliveUnderSuicideRules);
    testAssert(gameData->endHist.modes.alwaysComputePassAliveUnderSuicideRules);
    gameData->endHist.printDebugInfo(cout,gameData->endHist.getRecentBoard(0));
    dataWriter.writeGame(*gameData);
    dataWriter.flushIfNonempty();
    delete gameData;
  }

  //Territory-scoring (japanese) game with the mode forced on. The game may be truncated by the
  //move cap before reaching game-level territory scoring - in-search territory/encore logic still
  //runs under the mode, and the direct scoring difference is unit-tested in testpassalivesuicide.cpp.
  {
    Rules japRules = Rules::parseRules("japanese");
    testAssert(!japRules.multiStoneSuicideLegal);
    FinishedGameData* gameData = runGameWithModes("passalive-territory", enabled_t::True, enabled_t::True, true, japRules);
    cout << "seedBase: passalive-territory" << endl;
    cout << "Game-level alwaysComputePassAliveUnderSuicideRules: " << gameData->endHist.modes.alwaysComputePassAliveUnderSuicideRules << endl;
    testAssert(gameData->startHist.modes.alwaysComputePassAliveUnderSuicideRules);
    testAssert(gameData->endHist.modes.alwaysComputePassAliveUnderSuicideRules);
    gameData->endHist.printDebugInfo(cout,gameData->endHist.getRecentBoard(0));
    delete gameData;
  }

  //Match-style game where only one bot uses the mode: game-level adjudication uses the AND of the
  //two bots' resolutions, so it stays off even though botB's own searches use the mode.
  {
    FinishedGameData* gameData = runGameWithModes("passalive-mixed", enabled_t::True, enabled_t::False, false, rules);
    cout << "seedBase: passalive-mixed" << endl;
    cout << "Game-level alwaysComputePassAliveUnderSuicideRules: " << gameData->endHist.modes.alwaysComputePassAliveUnderSuicideRules << endl;
    testAssert(!gameData->startHist.modes.alwaysComputePassAliveUnderSuicideRules);
    testAssert(!gameData->endHist.modes.alwaysComputePassAliveUnderSuicideRules);
    gameData->endHist.printDebugInfo(cout,gameData->endHist.getRecentBoard(0));
    delete gameData;
  }

  //With a net that declares support (here the debugSkipNeuralNet eval), Auto must be behaviorally
  //identical to explicit True.
  {
    FinishedGameData* gameDataAuto = runGameWithModes("passalive-identity", enabled_t::Auto, enabled_t::Auto, true, rules);
    FinishedGameData* gameDataTrue = runGameWithModes("passalive-identity", enabled_t::True, enabled_t::True, true, rules);
    testAssert(gameDataAuto->endHist.modes.alwaysComputePassAliveUnderSuicideRules);
    testAssert(gameDataTrue->endHist.modes.alwaysComputePassAliveUnderSuicideRules);
    testAssert(gameDataAuto->endHist.moveHistory.size() == gameDataTrue->endHist.moveHistory.size());
    for(size_t i = 0; i<gameDataAuto->endHist.moveHistory.size(); i++) {
      testAssert(gameDataAuto->endHist.moveHistory[i].loc == gameDataTrue->endHist.moveHistory[i].loc);
      testAssert(gameDataAuto->endHist.moveHistory[i].pla == gameDataTrue->endHist.moveHistory[i].pla);
    }
    testAssert(gameDataAuto->endHist.getRecentBoard(0).pos_hash == gameDataTrue->endHist.getRecentBoard(0).pos_hash);
    testAssert(gameDataAuto->endHist.winner == gameDataTrue->endHist.winner);
    testAssert(gameDataAuto->endHist.finalWhiteMinusBlackScore == gameDataTrue->endHist.finalWhiteMinusBlackScore);
    cout << "Auto with a declaring net produced a game identical to explicit True" << endl;
    delete gameDataAuto;
    delete gameDataTrue;
  }

  NeuralNet::globalCleanup();
  cout << "Done" << endl;
}

void Tests::runStartPosRulesTests() {
  cout << "Running start position rules tests" << endl;
  Logger logger(nullptr, false, false, false);

  auto makeSample = [](const vector<Move>& moves, const string& rules, int encorePhase) {
    Sgf::PositionSample sample;
    sample.board = Board(9,9);
    sample.nextPla = P_BLACK;
    sample.moves = moves;
    sample.initialTurnNumber = 0;
    sample.hintLoc = Board::NULL_LOC;
    sample.weight = 1.0;
    sample.rules = rules;
    sample.encorePhase = encorePhase;
    return sample;
  };
  const Loc e5 = Location::getLoc(4,4,9);
  const Loc pass = Board::PASS_LOC;

  //Json round trip, lines without rules or encorePhase, and tolerance of bad values for them
  {
    Sgf::PositionSample sample = makeSample({Move(e5,P_BLACK),Move(pass,P_WHITE)}, "japanese", 1);
    string line = Sgf::PositionSample::toJsonLine(sample);
    testAssert(line.find("\"rules\":\"japanese\"") != string::npos);
    testAssert(line.find("\"encorePhase\":1") != string::npos);
    testAssert(sample.isEqualForTesting(Sgf::PositionSample::ofJsonLine(line),true,true));

    Sgf::PositionSample plain = makeSample({Move(e5,P_BLACK)}, "", 0);
    string plainLine = Sgf::PositionSample::toJsonLine(plain);
    testAssert(plainLine.find("rules") == string::npos);
    testAssert(plainLine.find("encorePhase") == string::npos);
    Sgf::PositionSample plainReloaded = Sgf::PositionSample::ofJsonLine(plainLine);
    testAssert(plainReloaded.rules == "");
    testAssert(plainReloaded.encorePhase == 0);

    nlohmann::json data = nlohmann::json::parse(plainLine);
    data["rules"] = nlohmann::json::parse(Rules::parseRules("japanese").toJsonString());
    data["encorePhase"] = "one";
    Sgf::PositionSample odd = Sgf::PositionSample::ofJsonLine(data.dump());
    testAssert(odd.rules.size() > 0 && odd.rules[0] == '{');
    testAssert(odd.encorePhase == -1);
    {
      Player nextPlaBuf;
      BoardHistory histBuf;
      testAssert(!odd.tryGetCurrentBoardHistory(Rules::parseRules("japanese"), nextPlaBuf, histBuf, BoardHistoryModes()));
    }
    data["encorePhase"] = 3;
    testAssert(Sgf::PositionSample::ofJsonLine(data.dump()).encorePhase == -1);
    data["rules"] = nullptr;
    data["encorePhase"] = 2;
    Sgf::PositionSample odd2 = Sgf::PositionSample::ofJsonLine(data.dump());
    testAssert(odd2.rules == "");
    testAssert(odd2.encorePhase == 2);

    Sgf::PositionSample exact = makeSample({Move(e5,P_BLACK)}, "", 0);
    exact.exactStart = 1;
    string exactLine = Sgf::PositionSample::toJsonLine(exact);
    testAssert(exactLine.find("\"exactStart\":true") != string::npos);
    testAssert(Sgf::PositionSample::ofJsonLine(exactLine).exactStart == 1);
    Rules rulesBuf;
    int encorePhaseBuf;
    string errorMessage;
    testAssert(exact.tryGetRulesAndEncorePhase(Rules(), rulesBuf, encorePhaseBuf, errorMessage));
    nlohmann::json exactData = nlohmann::json::parse(exactLine);
    exactData["exactStart"] = "yes";
    Sgf::PositionSample badExact = Sgf::PositionSample::ofJsonLine(exactData.dump());
    testAssert(badExact.exactStart == -1);
    testAssert(!badExact.tryGetRulesAndEncorePhase(Rules(), rulesBuf, encorePhaseBuf, errorMessage));
    exactData["exactStart"] = nullptr;
    testAssert(Sgf::PositionSample::ofJsonLine(exactData.dump()).exactStart == 0);
  }

  std::map<string,string> cfgParams = {
    {"koRules","SIMPLE,POSITIONAL,SITUATIONAL"},
    {"scoringRules","AREA,TERRITORY"},
    {"taxRules","NONE,SEKI,ALL"},
    {"multiStoneSuicideLegals","false,true"},
    {"hasButtons","false,true"},
    {"bSizes","9"},
    {"bSizeRelProbs","1"},
    {"komiMean","7"},
  };
  ConfigParser cfg(cfgParams);
  GameInitializer gameInit(cfg, logger, "startposrulestest");

  auto createGame = [&](GameInitializer& init, const Sgf::PositionSample& sample, BoardHistory& hist) {
    Board board;
    Player pla;
    ExtraBlackAndKomi extraBlackAndKomi;
    PlaySettings playSettings;
    OtherGameProperties otherGameProps;
    init.createGame(board,pla,hist,extraBlackAndKomi,NULL,playSettings,otherGameProps,&sample,BoardHistoryModes());
  };

  //Specified rules and encore phase are used every time
  {
    const Rules japanese = Rules::parseRules("japanese");
    for(int i = 0; i<20; i++) {
      BoardHistory hist;
      createGame(gameInit, makeSample({Move(e5,P_BLACK)}, "japanese", 1), hist);
      testAssert(hist.rules.equalsIgnoringKomi(japanese));
      testAssert(hist.encorePhase == 1);
      testAssert(!hist.isGameFinished);
      testAssert(hist.moveHistory.size() == 1);
    }
  }
  //Passes in the history advance the encore under territory scoring, and end the game in the last phase
  {
    BoardHistory hist;
    createGame(gameInit, makeSample({Move(pass,P_BLACK),Move(pass,P_WHITE)}, "japanese", 1), hist);
    testAssert(hist.encorePhase == 2);
    testAssert(!hist.isGameFinished);
    createGame(gameInit, makeSample({Move(pass,P_BLACK),Move(pass,P_WHITE)}, "japanese", 2), hist);
    testAssert(hist.isGameFinished);
    createGame(gameInit, makeSample({Move(pass,P_BLACK),Move(pass,P_WHITE)}, "tromp-taylor", 0), hist);
    testAssert(hist.rules.scoringRule == Rules::SCORING_AREA);
    testAssert(hist.isGameFinished);
  }
  //Compact and json rules formats, with any komi in them ignored
  {
    Rules r(Rules::KO_SITUATIONAL, Rules::SCORING_AREA, Rules::TAX_ALL, true, true, Rules::WHB_ZERO, false, 100.0f);
    for(const string& rulesStr: {r.toStringNoKomi(), r.toString(), r.toJsonString()}) {
      BoardHistory hist;
      createGame(gameInit, makeSample({Move(e5,P_BLACK)}, rulesStr, 0), hist);
      testAssert(hist.rules.equalsIgnoringKomi(r));
      testAssert(hist.rules.komi != 100.0f);
    }
  }
  //friendlyPassOk and the white handicap bonus in specified rules are replaced by the run's values
  {
    Rules expected(Rules::KO_SIMPLE, Rules::SCORING_AREA, Rules::TAX_NONE, false, false, Rules::WHB_ZERO, false, 7.0f);
    vector<string> rulesStrs = {"chinese", "koSIMPLEscoreAREAtaxNONEsui0whbNfpok1", "{\"ko\":\"SIMPLE\",\"suicide\":false,\"friendlyPassOk\":true}"};
    for(const string& rulesStr: rulesStrs) {
      BoardHistory hist;
      createGame(gameInit, makeSample({Move(e5,P_BLACK)}, rulesStr, 0), hist);
      testAssert(hist.rules.equalsIgnoringKomi(expected));
    }
    Rules aga = Rules::parseRules("aga");
    aga.whiteHandicapBonusRule = Rules::WHB_ZERO;
    aga.friendlyPassOk = false;
    BoardHistory hist;
    createGame(gameInit, makeSample({Move(e5,P_BLACK)}, "aga", 0), hist);
    testAssert(hist.rules.equalsIgnoringKomi(aga));
  }
  //Bad or unsupported specifications fall back to the run's own random rules and encore phase 0
  {
    vector<Sgf::PositionSample> badSamples = {
      makeSample({Move(e5,P_BLACK)}, "notarules", 1),
      makeSample({Move(e5,P_BLACK)}, "koSPIGHTscoreAREAtaxNONEsui1", 0),
      makeSample({Move(e5,P_BLACK)}, "koSIMPLEscoreTERRITORYtaxSEKIsui1button1", 0),
      makeSample({Move(e5,P_BLACK)}, "tromp-taylor", 1),
      makeSample({Move(e5,P_BLACK)}, "japanese", -1),
    };
    Rules rulesBuf;
    int encorePhaseBuf;
    string errorMessage;
    for(const Sgf::PositionSample& sample: badSamples) {
      testAssert(!gameInit.tryGetStartPosRules(sample, Rules(), rulesBuf, encorePhaseBuf, errorMessage));
      bool sawArea = false;
      bool sawTerritory = false;
      for(int i = 0; i<40; i++) {
        BoardHistory hist;
        createGame(gameInit, sample, hist);
        testAssert(hist.encorePhase == 0);
        testAssert(!hist.rules.friendlyPassOk);
        testAssert(hist.moveHistory.size() == 1);
        sawArea = sawArea || hist.rules.scoringRule == Rules::SCORING_AREA;
        sawTerritory = sawTerritory || hist.rules.scoringRule == Rules::SCORING_TERRITORY;
      }
      testAssert(sawArea && sawTerritory);
    }
  }
  //Without rules, the encore phase applies only when the run picks territory scoring
  {
    bool sawArea = false;
    bool sawTerritory = false;
    for(int i = 0; i<40; i++) {
      BoardHistory hist;
      createGame(gameInit, makeSample({Move(e5,P_BLACK)}, "", 2), hist);
      if(hist.rules.scoringRule == Rules::SCORING_TERRITORY) {
        sawTerritory = true;
        testAssert(hist.encorePhase == 2);
      }
      else {
        sawArea = true;
        testAssert(hist.encorePhase == 0);
      }
    }
    testAssert(sawArea && sawTerritory);
  }
  //Rules outside the run's configured choices are rejected
  {
    std::map<string,string> narrowParams = cfgParams;
    narrowParams["koRules"] = "POSITIONAL";
    narrowParams["scoringRules"] = "AREA";
    narrowParams["hasButtons"] = "false";
    ConfigParser narrowCfg(narrowParams);
    GameInitializer narrowInit(narrowCfg, logger, "startposrulestestnarrow");
    string errorMessage;
    testAssert(narrowInit.isAllowedRules(Rules::parseRules("tromp-taylor"), errorMessage));
    testAssert(!narrowInit.isAllowedRules(Rules::parseRules("japanese"), errorMessage));
    testAssert(!narrowInit.isAllowedRules(Rules::parseRules("aga-button"), errorMessage));
    BoardHistory hist;
    createGame(narrowInit, makeSample({Move(e5,P_BLACK)}, "japanese", 1), hist);
    testAssert(hist.rules.scoringRule == Rules::SCORING_AREA);
    testAssert(hist.rules.koRule == Rules::KO_POSITIONAL);
    testAssert(hist.encorePhase == 0);
  }
  //Locally loaded positions are validated at load time
  {
    auto loadHintPoses = [&](const string& dir) {
      std::map<string,string> params = cfgParams;
      params["hintPosesDir"] = dir;
      params["hintPosesProb"] = "1.0";
      ConfigParser hintCfg(params);
      GameInitializer init(hintCfg, logger, "startposrulestesthint");
    };
    loadHintPoses("tests/data/startposrules/good");
    for(const string& dir: {string("tests/data/startposrules/badrules"), string("tests/data/startposrules/badencore"), string("tests/data/startposrules/badexactstart")}) {
      bool threw = false;
      try {
        loadHintPoses(dir);
      }
      catch(const StringError& e) {
        threw = true;
        cout << "Expected error: " << e.what() << endl;
      }
      testAssert(threw);
    }
  }
  //A start position whose history already ends the game gives a game with no moves and no training rows
  {
    bool inputsNHWC = true;
    bool useNHWC = false;
    TestCommon::overrideForBackends(inputsNHWC, useNHWC);
    NeuralNet::globalInitialize();
    NNEvaluator* nnEval = startNNEval("/dev/null","startposrulesnneval",logger,0,inputsNHWC,useNHWC,false);

    SearchParams params;
    params.maxVisits = 20;
    params.drawEquivalentWinsForWhite = 0.5;
    MatchPairer::BotSpec botSpec;
    botSpec.botIdx = 0;
    botSpec.botName = "testbot";
    botSpec.nnEval = nnEval;
    botSpec.baseParams = params;

    PlaySettings playSettings;
    playSettings.initGamesWithPolicy = true;
    playSettings.policyInitAreaProp = 0.04;
    playSettings.startPosesPolicyInitAreaProp = 0.04;
    playSettings.compensateAfterPolicyInitProb = 1.0;
    playSettings.sidePositionProb = 0.1;
    playSettings.earlyForkGameProb = 0.1;
    playSettings.forkGameProb = 0.1;
    playSettings.sekiForkHackProb = 0.1;
    playSettings.forSelfPlay = true;

    for(bool komiAuto: {false, true}) {
      std::map<string,string> gameParams = cfgParams;
      gameParams["maxMovesPerGame"] = "20";
      gameParams["logSearchInfo"] = "false";
      gameParams["logMoves"] = "false";
      gameParams["sgfCompensateKomiProb"] = "1.0";
      if(komiAuto) {
        gameParams.erase("komiMean");
        gameParams["komiAuto"] = "true";
      }
      ConfigParser gameCfg(gameParams);
      vector<Sgf::PositionSample> finishedSamples = {
        makeSample({Move(e5,P_BLACK),Move(pass,P_WHITE),Move(pass,P_BLACK)}, "tromp-taylor", 0),
        makeSample({Move(pass,P_BLACK),Move(pass,P_WHITE)}, "japanese", 2),
      };
      for(const Sgf::PositionSample& sample: finishedSamples) {
        string seed = "startposrulesfinished" + Global::boolToString(komiAuto) + sample.rules;
        ForkData forkData;
        GameRunner gameRunner(gameCfg, seed, playSettings, logger);
        auto shouldStop = []() noexcept { return false; };
        FinishedGameData* data = gameRunner.runGame(seed, botSpec, botSpec, &forkData, &sample, logger, shouldStop, nullptr, nullptr, nullptr, nullptr);
        testAssert(data != nullptr);
        testAssert(data->endHist.isGameFinished);
        testAssert(data->endHist.moveHistory.size() == sample.moves.size());
        testAssert(data->startHist.moveHistory.size() == sample.moves.size());

        TrainingDataWriter dataWriter(nullptr, false, 7, 256, 1.0, 9, 9, 1, seed);
        dataWriter.writeGame(*data);
        testAssert(dataWriter.isEmpty());
        std::ostringstream sgfOut;
        WriteSgf::writeSgf(sgfOut, data->bName, data->wName, data->endHist, data, false, true);
        testAssert(sgfOut.str().find("RE[") != string::npos);
        delete data;
      }
    }
    //A start position in an encore phase, with komiAuto fairing on the empty board, and a hint fork from it
    {
      PlaySettings noForkSettings = playSettings;
      noForkSettings.startPosesPolicyInitAreaProp = 0.0;
      noForkSettings.sidePositionProb = 0.0;
      noForkSettings.earlyForkGameProb = 0.0;
      noForkSettings.forkGameProb = 0.0;
      noForkSettings.sekiForkHackProb = 0.0;
      std::map<string,string> gameParams = cfgParams;
      gameParams["maxMovesPerGame"] = "6";
      gameParams["logSearchInfo"] = "false";
      gameParams["logMoves"] = "false";
      gameParams.erase("komiMean");
      gameParams["komiAuto"] = "true";
      gameParams["sgfCompensateKomiProb"] = "0.0";
      ConfigParser gameCfg(gameParams);
      Sgf::PositionSample sample = makeSample({Move(e5,P_BLACK)}, "japanese", 1);
      string seed = "startposrulesencorestart";
      ForkData forkData;
      GameRunner gameRunner(gameCfg, seed, noForkSettings, logger);
      auto shouldStop = []() noexcept { return false; };
      FinishedGameData* data = gameRunner.runGame(seed, botSpec, botSpec, &forkData, &sample, logger, shouldStop, nullptr, nullptr, nullptr, nullptr);
      testAssert(data != nullptr);
      testAssert(data->beganInEncorePhase == 1);
      testAssert(data->startHist.initialEncorePhase == 1);
      testAssert(data->startHist.moveHistory.size() == 1);
      testAssert(data->endHist.moveHistory.size() > 1);
      testAssert(forkData.forks.size() == 0);

      //Use a hint that differs from the move actually played, so that a hint fork is made
      Loc played = data->endHist.moveHistory[1].loc;
      Loc hintLoc = Board::NULL_LOC;
      for(int y = 0; y<9 && hintLoc == Board::NULL_LOC; y++) {
        for(int x = 0; x<9 && hintLoc == Board::NULL_LOC; x++) {
          Loc loc = Location::getLoc(x,y,9);
          if(loc != played && data->startHist.isLegal(data->startBoard,loc,P_WHITE))
            hintLoc = loc;
        }
      }
      OtherGameProperties hintProps;
      hintProps.isHintPos = true;
      hintProps.hintLoc = hintLoc;
      hintProps.hintTurn = (int)data->startHist.moveHistory.size();
      hintProps.hintPosHash = data->startBoard.pos_hash;
      Play::maybeHintForkGame(data, &forkData, hintProps);
      testAssert(forkData.forks.size() == 1);
      const InitialPosition* fork = forkData.forks[0];
      testAssert(fork->isHintFork);
      testAssert(fork->hist.initialEncorePhase == 1);
      testAssert(fork->hist.encorePhase == 1);
      testAssert(fork->hist.moveHistory.size() == 2);
      testAssert(fork->hist.moveHistory[1].loc == hintLoc);
      delete data;
    }
    //exactStart skips the random policy moves and the cleanup-training start, which otherwise change the start
    {
      PlaySettings initSettings = playSettings;
      initSettings.startPosesPolicyInitAreaProp = 1.0;
      std::map<string,string> gameParams = cfgParams;
      gameParams["maxMovesPerGame"] = "2";
      gameParams["logSearchInfo"] = "false";
      gameParams["logMoves"] = "false";
      ConfigParser gameCfg(gameParams);
      Sgf::PositionSample plainSample = makeSample({Move(e5,P_BLACK),Move(pass,P_WHITE)}, "japanese", 0);
      Sgf::PositionSample exactSample = plainSample;
      exactSample.exactStart = 1;
      int numPlainChanged = 0;
      for(int i = 0; i<60; i++) {
        string seed = "startposrulesexactstart" + Global::intToString(i);
        for(bool isExact: {false, true}) {
          ForkData forkData;
          GameRunner gameRunner(gameCfg, seed, initSettings, logger);
          auto shouldStop = []() noexcept { return false; };
          const Sgf::PositionSample& sample = isExact ? exactSample : plainSample;
          FinishedGameData* data = gameRunner.runGame(seed, botSpec, botSpec, &forkData, &sample, logger, shouldStop, nullptr, nullptr, nullptr, nullptr);
          testAssert(data != nullptr);
          bool unchanged =
            data->mode == FinishedGameData::MODE_SGFPOS &&
            data->startHist.moveHistory.size() == sample.moves.size() &&
            data->startHist.encorePhase == 0;
          if(isExact)
            testAssert(unchanged);
          else if(!unchanged)
            numPlainChanged += 1;
          delete data;
        }
      }
      testAssert(numPlainChanged > 0);
    }
    delete nnEval;
    NeuralNet::globalCleanup();
  }
  cout << "Done" << endl;
}
