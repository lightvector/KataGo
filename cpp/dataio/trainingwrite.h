#ifndef DATAIO_TRAINING_WRITE_H_
#define DATAIO_TRAINING_WRITE_H_

#include <atomic>

#include "../dataio/numpywrite.h"
#include "../neuralnet/nninputs.h"
#include "../neuralnet/sgfmetadata.h"
#include "../neuralnet/nninterface.h"

STRUCT_NAMED_PAIR(Loc,loc,int16_t,policyTarget,PolicyTargetMove);
STRUCT_NAMED_PAIR(std::vector<PolicyTargetMove>*,policyTargets,int64_t,unreducedNumVisits,PolicyTarget);

STRUCT_NAMED_QUAD(Loc,loc,float,winLoss,float,score,int64_t,visits,QValueTargetMove);

struct QValueTargets {
  std::vector<QValueTargetMove> targets;
  QValueTargets() = default;
  ~QValueTargets() = default;
};

//Summary of value-head-related training targets for outputted data.
struct ValueTargets {
  //As usual, these are from the perspective of white.
  float win;
  float loss;
  float noResult;
  float score;
  bool hasLead;
  float lead;

  ValueTargets();
  ~ValueTargets();
};

//Some basic extra stats to record outputted data about the neural net's raw evaluation on the position.
struct NNRawStats {
  double whiteWinLoss;
  double whiteScoreMean;
  double policyEntropy;
  bool usedInt8 = false; //Whether the neural net evaluation used INT8 for some parts of the net
};

//Info about the post-game reanalysis (full re-search) of a position that originally got only a cheap search.
struct ReanalysisData {
  bool wasReanalyzed = false;
  //If false, the targets derived from the final board and the actual game continuation (ownership, final
  //score, future board positions, and the next-move policy target) are not recorded for this row. The value
  //targets always come from the game's value target array, whose entry at this turn is the reanalysis
  //search's values but whose later entries and final outcome still reflect the actual game.
  bool usedOutcomeTargets = true;
  //The policy surprise and value surprise of the original cheap search on this turn, which are the stats
  //that drove the probability of this position being selected for reanalysis. The value surprise is computed
  //by whichever definition was configured (see PlaySettings::useSearchValueSurprise).
  float selectionPolicySurprise = 0.0f;
  float selectionValueSurprise = 0.0f;
  //The number of visits of the original cheap search, whose recorded targets were replaced.
  int64_t originalNumVisits = 0;
  //Number of neural net changes this game before this reanalysis search was performed.
  int numNeuralNetChangesSoFar = 0;
};

//A side position that was searched off the main line of the game, to give some data about an alternative move.
struct SidePosition {
  Board board;
  BoardHistory hist;
  Player pla;
  int64_t unreducedNumVisits;
  std::vector<PolicyTargetMove> policyTarget;
  double policySurprise;
  double policyEntropy;
  double searchEntropy;
  ValueTargets whiteValueTargets;
  QValueTargets whiteQValueTargets;
  NNRawStats nnRawStats;
  float targetWeight;
  float targetWeightUnrounded;
  int numNeuralNetChangesSoFar; //Number of neural net changes this game before the creation of this side position
  Player playoutDoublingAdvantagePla;
  double playoutDoublingAdvantage;

  SidePosition();
  SidePosition(const Board& board, const BoardHistory& hist, Player pla, int numNeuralNetChangesSoFar);
  ~SidePosition();
};

STRUCT_NAMED_PAIR(std::string,name,int,turnIdx,ChangedNeuralNet);

struct FinishedGameData {
  std::string bName;
  std::string wName;
  int bIdx;
  int wIdx;

  Board startBoard; //Board as of the end of startHist, beginning of training period
  BoardHistory startHist; //Board history as of start of training period
  BoardHistory endHist; //Board history as of end of training period
  Player startPla; //Player to move as of end of startHist.
  Hash128 gameHash;

  double drawEquivalentWinsForWhite;
  Player playoutDoublingAdvantagePla;
  double playoutDoublingAdvantage;
  bool hitTurnLimit;

  //Metadata about how the game was initialized
  int numExtraBlack;
  int mode;
  int beganInEncorePhase;
  //1 if the game was started from a fork (an InitialPosition from ForkData), including a fork that then became a
  //cleanup-training game.
  int usedInitialPosition;
  //This differs from numExtraBlack in that numExtraBlack is the number of extra black stones this game was
  //set up with, which is 0 for forks and start positions, whereas handicapForSgf counts from startBoard.
  //So on things like forked handicap games this one will be larger. Also this one does the
  //whole +1 thing, skipping 1H.
  int handicapForSgf;

  //If false, then we don't have these below vectors and ownership information
  bool hasFullData;
  std::vector<float> targetWeightByTurn;
  std::vector<float> targetWeightByTurnUnrounded;
  std::vector<PolicyTarget> policyTargetsByTurn;
  std::vector<double> policySurpriseByTurn;
  std::vector<double> policyEntropyByTurn;
  std::vector<double> searchEntropyByTurn;
  std::vector<ValueTargets> whiteValueTargetsByTurn; //Except this one, we may have some of
  std::vector<QValueTargets> whiteQValueTargetsByTurn;
  std::vector<NNRawStats> nnRawStatsByTurn;
  //One entry per turn saying whether that turn was reanalyzed. Self-play fills it for every game with full data,
  //even if reanalysis is not configured. Empty means that no turn was reanalyzed.
  std::vector<ReanalysisData> reanalysisByTurn;
  //Statistical info, not used for training targets. The value surprise of each turn as used for surprise-based
  //data weighting (if reanalysis happened, recomputed afterward, so reanalyzed turns reflect the reanalysis
  //search rather than the value surprise that drove their selection), and whether each turn's search during
  //the game was a cheap search.
  std::vector<double> valueSurpriseByTurn;
  std::vector<bool> wasCheapSearchByTurn;

  Color* finalFullArea;
  Color* finalOwnership;
  bool* finalSekiAreas;
  float* finalWhiteScoring;

  double trainingWeight;

  std::vector<SidePosition*> sidePositions;
  std::vector<ChangedNeuralNet*> changedNeuralNets;

  double bTimeUsed;
  double wTimeUsed;
  int bMoveCount;
  int wMoveCount;

  static constexpr int NUM_MODES = 8;
  static constexpr int MODE_NORMAL = 0;
  static constexpr int MODE_CLEANUP_TRAINING = 1;
  static constexpr int MODE_FORK = 2;
  static constexpr int MODE_HANDICAP = 3;
  static constexpr int MODE_SGFPOS = 4;
  static constexpr int MODE_HINTPOS = 5;
  static constexpr int MODE_HINTFORK = 6;
  static constexpr int MODE_ASYM = 7;

  FinishedGameData();
  ~FinishedGameData();

  void printDebug(std::ostream& out) const;
};

struct TrainingWriteBuffers {
  int inputsVersion;
  int maxRows;
  int numBinaryChannels;
  int numGlobalChannels;
  int dataXLen;
  int dataYLen;
  int packedBoardArea;

  bool hasMetadataInput;

  int curRows;
  float* binaryInputNCHWUnpacked;

  //Input feature planes that have spatial extent, all of which happen to be binary.
  //Packed bitwise, with each (HW) zero-padded to a round byte.
  //Within each byte, bits are packed bigendianwise, since that's what numpy's unpackbits will expect.
  NumpyBuffer<uint8_t> binaryInputNCHWPacked;
  //Input features that are global.
  NumpyBuffer<float> globalInputNC;

  //Policy targets
  //Shape is [N,C,Pos]. Almost NCHW, except we have a Pos of length, e.g. 362, due to the pass input, instead of 19x19.
  //Contains number of visits, possibly with a subtraction.
  //Channel i will still be a dummy probability distribution (not all zero) if weight 0
  //C0: Policy target this turn.
  //C1: Policy target next turn.
  NumpyBuffer<int16_t> policyTargetsNCMove;

  //Value targets and other metadata, from the perspective of the player to move
  //C0-3: Categorial game result, win,loss,noresult, and also score. Draw is encoded as some blend of win and loss based on drawEquivalentWinsForWhite.
  //C4-7: MCTS win-loss-noresult estimate td-like target, lambda = 1 - 1/(1 + boardArea * 0.176)
  //C8-11: MCTS win-loss-noresult estimate td-like target, lambda = 1 - 1/(1 + boardArea * 0.056)
  //C12-15: MCTS win-loss-noresult estimate td-like target, lambda = 1 - 1/(1 + boardArea * 0.016)
  //C16-19: MCTS win-loss-noresult estimate td-like target, lambda = 0 (so, actually just the immediate MCTS result).

  //C20: Actual final score, from the perspective of the player to move, adjusted for draw utility, zero if C27 is zero.
  //C21: Lead in points, number of points to make the game fair, zero if C29 is zero.
  //C22: Expected arrival time of WL variance.
  //C23: Unused
  //C24: 1.0 minus weight assigned to td value targets

  //C25 Weight multiplier for row as a whole

  //C26: Weight assigned to the policy target
  //C27: Weight assigned to the final board ownership target and score distr targets. Most training rows will have this be 1, some will be 0.
  //C28: Weight assigned to the next move policy target
  //C29: Weight assigned to the lead target
  //C30: Policy Surprise (for statistical purposes), KL divergence of the policy target from the root policy after root noise and temperature
  //C31: Policy Entropy (for statistical purposes), of the root policy after root noise and temperature (see C59 for the raw policy)
  //C32: Search Entropy (for statistical purposes)
  //C33: Weight assigned to the future position targets valueTargetsNCHW C1-C2
  //C34: Weight assigned to the area/territory target valueTargetsNCHW C4
  //C35: 1.0 minus weight assigned to value targets

  //C36-40: Precomputed mask values indicating if we should use historical moves 1-5, if we desire random history masking.
  //1 means use, 0 means don't use.

  //C41-46: 128-bit hash identifying the game, different rows from the same game share the same value.
  //Split into chunks of 22, 22, 20, 22, 22, 20 bits, little-endian style (since floats have > 22 bits of precision).

  //C47: Komi, adjusted for draw utility and points costed or paid so far, from the perspective of the player to move.
  //C48: 1 if we're in an area-scoring-like phase of the game (area scoring or second encore territory scoring)

  //C49: 1 if an earlier neural net started this game, compared to the latest in this data file.
  //C50: If positive, an earlier neural net was playing this specific move, compared to the latest in this data file.

  //C51: Turn idx of the game right now, zero-indexed. Starts at 0 even for sgfposes.
  //C52: Did this game end via hitting turn limit?
  //C53: First turn of this game that was selfplay for training rather than initialization (e.g. handicap stones, random init of the starting board pos)
  //C54: Number of extra moves black got at the start (i.e. handicap games)

  //C55: Game type, how the game was initialized
  //0 = normal self-play game.
  //1 = cleanup-phase-training game.
  //2 = fork from another self-play game.
  //3 = handicap game
  //4 = sampled from an external SGF position (e.g. human data or other bots).
  //5 = sampled from a hint position (e.g. blindspot training).
  //6 = forked from a hint position (e.g. blindspot training).
  //7 = asymmetric playouts game (nonzero "PDA"). Note that this might actually get overwritten by modes 2,4,5,6.

  //C56: Initial turn number - the turn number that corresponds to turn idx 0, such as for sgfposes.
  //C57: Raw winloss from neural net
  //C58: Raw scoremean from neural net
  //C59: Policy prior entropy
  //C60: Number of visits in the search generating this row, prior to any reduction.
  //C61: Number of bonus points the player to move will get onward from this point in the game. Reliable only if C27 and/or C62 (V2 and later), otherwise may make no sense.
  //Data from before about Jan 2027 omits the button's half point in games that hit the turn limit with the button untaken.
  //C62: V1: unused. V2 and later: 1 if the game was finished and not a side position.
  //C63: Data format version, currently always equals 3. Version 2 data had only 64 channels, ending here.

  //C64: 1 if this position originally got only a cheap search during the game and was reanalyzed with a full search
  //after the game ended, generating this row. 0 for ordinary full-search rows and side position rows.
  //C65: If C64, the policy surprise of the original cheap search (the reanalysis search's own policy surprise is in C30).
  //C66: If C64, the value surprise of the original cheap search, by whichever value surprise definition was
  //configured (see PlaySettings::useSearchValueSurprise). Both C65 and C66 are the stats that drove the
  //probability of this position being selected for reanalysis, recorded for statistical purposes.
  //C67: If C64, the number of visits of the original cheap search (the reanalysis search's visits are in C60).
  //C68: 1 if pass-alive areas for this game's adjudication and featurization were computed as if multi-stone suicide
  //were always legal, regardless of the actual suicide rule (BoardHistoryModes::alwaysComputePassAliveUnderSuicideRules).
  //C69: 1 if territory scoring with TaxRule NONE for this game's adjudication and featurization excluded empty points
  //adjacent to chains in atari (BoardHistoryModes::excludeTerritoryAdjacentToAtari).
  //C70: KataGo version that wrote this row, as major * 10000 + minor * 100 + patch (11900 for 1.19.0).
  //C71: Backend of the KataGo that wrote this row: 1 = CUDA, 2 = TensorRT, 3 = ROCm, 4 = Metal, 5 = OpenCL,
  //6 = Eigen, 7 = ONNX, 8 = no neural net backend.
  //C70 and C71 are zero in data from versions before 1.19.0, which left them unused.
  //C72: 1 if the neural net evaluations for this row used INT8 for some parts of the net. Zero in data from versions
  //that did not support INT8, which left this channel unused.
  //C73-79: Unused, zero-filled.

  NumpyBuffer<float> globalTargetsNC;

  //Score target
  //Indices correspond to scores, from (-dataXLen*dataYLen-EXTRA_SCORE_DISTR_RADIUS)-0.5 to (dataXLen*dataYLen+EXTRA_SCORE_DISTR_RADIUS)+0.5,
  //making 2*dataXLen*dataYLen+2*EXTRA_SCORE_DISTR_RADIUS indices in total.
  //Index of the actual score is labeled with 100, the rest labeled with 0, from the perspective of the player to move.
  //Except in case of integer komi, the value can be split between two adjacent labels based on value of draw.
  //Arbitrary if C27 has weight 0.
  NumpyBuffer<int8_t> scoreDistrN;

  //Spatial value-related targets
  //C0: Final board ownership [-1,1], from the perspective of the player to move. All 0 if C27 has weight 0.
  //C1: Difference between ownership and naive area (such as due to seki). All 0 if C27 has weight 0.
  //C2-3: Future board position a certain number of turns in the future. All 0 if C33 has weight 0.
  //C4: Final board area/territory [-120,120]. All 0 if C34 has weight 0. Unlike ownership, takes into account group tax and scoring rules.
  NumpyBuffer<int8_t> valueTargetsNCHW;

  //Spatial q-value targets, from the perspective of the player to move.
  //C0: winloss * 32000
  //C1: score * 60
  //C2: visits
  NumpyBuffer<int16_t> qValueTargetsNCMove;

  NumpyBuffer<float> metadataInputNC;

  TrainingWriteBuffers(
    int inputsVersion,
    int maxRows,
    int numBinaryChannels,
    int numGlobalChannels,
    int dataXLen,
    int dataYLen,
    bool hasMetadataInput
  );
  ~TrainingWriteBuffers();

  TrainingWriteBuffers(const TrainingWriteBuffers&) = delete;
  TrainingWriteBuffers& operator=(const TrainingWriteBuffers&) = delete;

  void clear();

  void addRow(
    const Board& board, const BoardHistory& hist, Player nextPlayer,
    const BoardHistory& startHist,
    const BoardHistory& actualGameEndHist,
    int turnAfterStart,
    float targetWeight,
    int64_t unreducedNumVisits,
    const std::vector<PolicyTargetMove>* policyTarget0, //can be null
    const std::vector<PolicyTargetMove>* policyTarget1, //can be null
    double policySurprise,
    double policyEntropy,
    double searchEntropy,
    const std::vector<ValueTargets>& whiteValueTargets,
    const std::vector<QValueTargets>& whiteQValueTargets,
    int whiteValueTargetsIdx, //index in whiteValueTargets corresponding to this turn.
    float valueTargetWeight,
    float tdValueTargetWeight,
    float leadTargetWeightFactor,
    const NNRawStats& nnRawStats,
    const Board* finalBoard,
    Color* finalFullArea,
    Color* finalOwnership,
    float* finalWhiteScoring,
    const std::vector<Board>* posHistForFutureBoards, //can be null
    bool isSidePosition,
    int numNeuralNetsBehindLatest,
    double drawEquivalentWinsForWhite,
    Player playoutDoublingAdvantagePla,
    double playoutDoublingAdvantage,
    Hash128 gameHash,
    const std::vector<ChangedNeuralNet*>& changedNeuralNets,
    bool hitTurnLimit,
    int numExtraBlack,
    int mode,
    SGFMetadata* sgfMeta,
    Rand& rand,
    const ReanalysisData& reanalysisData = ReanalysisData()
  );

  void writeToZipFile(const std::string& fileName);
  //Human-readable dump of the rows. If maskBackendCode, the backend code in globalTargetsNC channel 71 is printed
  //as "*", so that the output is the same for every backend, as needed by tests that compare against expected output.
  void writeToTextOstream(std::ostream& out, bool maskBackendCode);

};

class TrainingDataWriter {
 public:
  TrainingDataWriter(const std::string& outputDir, int inputsVersion, int maxRowsPerFile, double firstFileMinRandProp, int dataXLen, int dataYLen, const std::string& randSeed);
  //If debugOut is not NULL, rows are written to it as text instead of to npz files. debugMaskBackendCode is passed
  //to TrainingWriteBuffers::writeToTextOstream.
  TrainingDataWriter(std::ostream* debugOut, bool debugMaskBackendCode, int inputsVersion, int maxRowsPerFile, double firstFileMinRandProp, int dataXLen, int dataYLen, int onlyWriteEvery, const std::string& randSeed);
  TrainingDataWriter(const std::string& outputDir, std::ostream* debugOut, bool debugMaskBackendCode, int inputsVersion, int maxRowsPerFile, double firstFileMinRandProp, int dataXLen, int dataYLen, int onlyWriteEvery, const std::string& randSeed);
  ~TrainingDataWriter();

  void writeGame(const FinishedGameData& data);
  void flushIfNonempty();
  bool flushIfNonempty(std::string& resultingFilename);

  bool isEmpty() const;
  int64_t numRowsInBuffer() const;
  // Cumulative training rows added by this writer, including rows still in the buffer not yet flushed to file.
  // Safe to call concurrently from other threads (e.g. for stats logging).
  int64_t numRowsWritten() const;

 private:
  std::string outputDir;
  int inputsVersion;
  Rand rand;
  TrainingWriteBuffers* writeBuffers;

  std::ostream* debugOut;
  bool debugMaskBackendCode;
  int debugOnlyWriteEvery;
  // Atomic only so that numRowsWritten() can be read for stats from other threads;
  // all mutation happens on the single thread using this writer.
  std::atomic<int64_t> rowCount;

  bool isFirstFile;
  int firstFileMaxRows;

  void writeAndClearIfFull();

};


#endif  // DATAIO_TRAININGWRITE_H_
