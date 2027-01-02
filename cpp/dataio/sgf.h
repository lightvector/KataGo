#ifndef DATAIO_SGF_H_
#define DATAIO_SGF_H_

#include "../core/global.h"
#include "../core/hash.h"
#include "../core/logger.h"
#include "../core/rand.h"
#include "../dataio/trainingwrite.h"
#include "../game/board.h"
#include "../game/boardhistory.h"

STRUCT_NAMED_TRIPLE(uint8_t,x,uint8_t,y,Player,pla,MoveNoBSize);
STRUCT_NAMED_PAIR(int,x,int,y,XYSize);

struct SgfNode {
  std::unique_ptr<std::map<std::string,std::vector<std::string>>> props;
  MoveNoBSize move;

  SgfNode();
  ~SgfNode();

  SgfNode(const SgfNode& other);
  SgfNode(SgfNode&& other) noexcept;

  SgfNode& operator=(const SgfNode&);
  SgfNode& operator=(SgfNode&&) noexcept;

  bool hasProperty(const char* key) const;
  bool hasProperty(const std::string& key) const;
  std::string getSingleProperty(const char* key) const;
  std::string getSingleProperty(const std::string& key) const;
  const std::vector<std::string> getProperties(const char* key) const;
  const std::vector<std::string> getProperties(const std::string& key) const;

  void addProperty(const std::string& key, const std::string& value);
  void appendComment(const std::string& value);

  bool hasPlacements() const;
  void accumPlacements(std::vector<Move>& moves, int xSize, int ySize) const;
  //If passForKoLocs is provided, it is extended in parallel with moves: the location marked on a pass written the way
  //KataGo writes a pass for ko in the cleanup phases, or Board::NULL_LOC for every other move.
  void accumMoves(std::vector<Move>& moves, int xSize, int ySize, std::vector<Loc>* passForKoLocs = nullptr) const;

  Color getPLSpecifiedColor() const;
  Rules getRulesFromRUTagOrFail() const;
  Player getSgfWinner() const;
  float getKomiOrFail() const;
  float getKomiOrDefault(float defaultKomi) const;

  std::string getPlayerName(Player pla) const;
};

struct Sgf {
  static constexpr int RANK_UNKNOWN = -100000;

  std::string fileName;
  std::vector<std::unique_ptr<SgfNode>> nodes;
  std::vector<std::unique_ptr<Sgf>> children;
  Hash128 hash;

  Sgf();
  ~Sgf();

  Sgf(const Sgf&) = delete;
  Sgf& operator=(const Sgf&) = delete;

  static std::unique_ptr<Sgf> parse(const std::string& str);
  static std::unique_ptr<Sgf> loadFile(const std::string& file);
  static std::vector<std::unique_ptr<Sgf>> loadFiles(const std::vector<std::string>& files);
  static std::vector<std::unique_ptr<Sgf>> loadSgfsFile(const std::string& file);
  static std::vector<std::unique_ptr<Sgf>> loadSgfsFiles(const std::vector<std::string>& files);

  static std::vector<std::unique_ptr<Sgf>> loadSgfOrSgfsLogAndIgnoreErrors(const std::string& file, Logger& logger);

  XYSize getXYSize() const;
  float getKomiOrFail() const;
  float getKomiOrDefault(float defaultKomi) const;
  bool hasRules() const;
  Rules getRulesOrFail() const;
  int getHandicapValue() const;
  Player getSgfWinner() const;
  Color getFirstPlayerColor() const;

  int getRank(Player pla) const; //dan ranks are 1d=0, 2d=1,... 9d=8. Kyu ranks are negative.
  int getRating(Player pla) const;
  std::string getPlayerName(Player pla) const;

  bool hasRootProperty(const std::string& property) const;
  std::string getRootPropertyWithDefault(const std::string& property, const std::string& defaultRet) const;
  std::vector<std::string> getRootProperties(const std::string& property) const;

  void addRootProperty(const std::string& key, const std::string& value);

  void getPlacements(std::vector<Move>& moves, int xSize, int ySize) const;
  void getMoves(std::vector<Move>& moves, int xSize, int ySize, std::vector<Loc>* passForKoLocs = nullptr) const;

  template<typename T>
  T traverse(
    T initialValue,
    const std::function<T(T, T)>& reduce,
    const std::function<T(const Sgf*, T)>& transform
  ) const;

  //Maximum depth of sgf tree in nodes
  int64_t depth() const;
  //Total number of sgf nodes
  int64_t nodeCount() const;
  //Total number of sgf branches (0 for a linear sgf, 1 if there is 1 fork, etc)
  int64_t branchCount() const;

  struct PositionSample {
    Board board;
    Player nextPla;
    //Prior to using the sample, play these moves on to the board.
    //This provides a little bit of history and context, which can also be relevant for setting up ko prohibitions.
    std::vector<Move> moves;
    //Turn number as of the start of board.
    int64_t initialTurnNumber;
    //Hinted move that may be good at the end of position sample, or Board::NULL_LOC
    Loc hintLoc;
    //The weight of this sample, for random selection
    double weight;
    //Arbitrary label or metadata
    std::string metadata;
    //Scaling of training weight in the training data
    double trainingWeight = 1.0;
    //Optional rules for games started from this sample, in any format Rules::parseRules accepts. Empty means
    //unspecified. Kept unparsed so that each user of the sample decides how to handle rules it cannot parse
    //or does not support. Any komi in the rules is ignored by self-play, which chooses komi itself.
    std::string rules;
    //Encore phase (0, 1, or 2) in effect at board, before any of the moves are played. Only meaningful with
    //territory scoring. -1 if the json value was not one of those, which users of the sample should reject.
    int encorePhase = 0;
    //1 if games should start exactly at this sample, without the random policy moves and other randomization that
    //self-play may otherwise apply to a start position without a hint. 0 by default. -1 if the json value was not
    //a bool, which users of the sample should reject.
    int exactStart = 0;

    static std::string toJsonLine(const PositionSample& sample);
    static PositionSample ofJsonLine(const std::string& s);

    //Return a copy of this sample with all player stones and moves flipped to the opposite color
    Sgf::PositionSample getColorFlipped() const;

    //Return a copy of this sample except one move earlier
    Sgf::PositionSample previousPosition(double newWeight) const;
    bool hasPreviousPositions(int numPrevious) const;

    //Determine the rules and initial encore phase for replaying this sample, where defaultRules are the rules
    //that would otherwise be used. Rules in the sample replace defaultRules, except that komi, friendlyPassOk,
    //and whiteHandicapBonusRule are kept from defaultRules, since self-play chooses komi itself and never varies
    //the other two. encorePhase is used if the resulting rules have territory scoring and ignored otherwise.
    //Returns false and sets errorMessage if the rules fail to parse, encorePhase is invalid, or a nonzero
    //encorePhase comes with rules that use area scoring. In that case, the outputs are defaultRules and 0.
    //Since all users of the optional fields run this check, it also returns false if exactStart is invalid.
    bool tryGetRulesAndEncorePhase(const Rules& defaultRules, Rules& rulesOut, int& encorePhaseOut, std::string& errorMessage) const;

    //Self-play requires the trainingWeight of every game it plays to be finite and strictly between 0 and 5.
    static bool isValidTrainingWeight(double trainingWeight);
    //Returns false and sets errorMessage unless weight is finite and nonnegative and isValidTrainingWeight(trainingWeight).
    bool hasValidWeights(std::string& errorMessage) const;

    //Replays the moves under histRules, starting from encorePhase if histRules has territory scoring.
    //Returns false if a move is illegal or encorePhase is invalid.
    bool tryGetCurrentBoardHistory(const Rules& histRules, Player& nextPlaToMove, BoardHistory& hist, const BoardHistoryModes& modes) const;

    int64_t getCurrentTurnNumber() const;

    //For the moment, only used in testing since it does extra consistency checks.
    //If we need a version to be used in "prod", we could make an efficient version maybe as operator==.
    bool isEqualForTesting(const PositionSample& other, bool checkNumCaptures, bool checkSimpleKo) const;

    static void writePosOfHist(PositionSample& sampleBuf, const BoardHistory& hist, Player nextPla);
  };

  //Loads SGF all unique positions in ALL branches of that SGF.
  //Hashes are used to filter out "identical" positions when loading many files from different SGFs that may have overlapping openings, etc.
  //The hashes are not guaranteed to correspond to position hashes, or anything else external to this function itself.
  //If tolerateIllegalMoves is false, may raise an exception on illegal moves or other SGF issues, only partially appending
  //things on to the boards and hists. If tolerateIllegalMoves is true, illegal moves are instead warned about and
  //tolerated - see iterAllPositionsHelper in sgf.cpp for the precise handling.
  //Setup stones are always tolerated, with a warning if they are not legal. See Board::setStonesTolerant.
  //Warnings go to logger if it is not NULL, and to stderr unless logger already prints to stdout or stderr.
  //If rand is provided, will randomize order of iteration through the SGF.
  //If hashParent is true, will determine uniqueness by the combination of parent hash and own hash.
  void loadAllUniquePositions(
    std::set<Hash128>& uniqueHashes,
    bool hashComments,
    bool hashParent,
    bool flipIfPassOrWFirst,
    bool allowGameOver,
    Rand* rand,
    std::vector<PositionSample>& samples,
    bool tolerateIllegalMoves = false
  ) const;
  //f is allowed to mutate and consume sample.
  void iterAllUniquePositions(
    std::set<Hash128>& uniqueHashes,
    bool hashComments,
    bool hashParent,
    bool flipIfPassOrWFirst,
    bool allowGameOver,
    Rand* rand,
    const std::function<void(PositionSample&,const BoardHistory&,const std::string&)>& f,
    Logger* logger = NULL,
    bool tolerateIllegalMoves = false
  ) const;

  //Same as iterAllUniquePositions, but without the uniqueness. Will re-traverse same positions if they
  //occur multiple times in the SGF.
  //f is allowed to mutate and consume sample.
  void iterAllPositions(
    bool flipIfPassOrWFirst,
    bool allowGameOver,
    Rand* rand,
    const std::function<void(PositionSample&,const BoardHistory&,const std::string&)>& f,
    Logger* logger = NULL,
    bool tolerateIllegalMoves = false
  ) const;

  static std::set<Hash128> readExcludes(const std::vector<std::string>& files);

  private:
  void getMovesHelper(std::vector<Move>& moves, int xSize, int ySize, std::vector<Loc>* passForKoLocs) const;


  void iterAllPositionsHelper(
    Board& board, BoardHistory& hist, Player nextPla,
    const Rules& rules, int xSize, int ySize,
    PositionSample& sampleBuf,
    std::set<Hash128>& uniqueHashes,
    bool requireUnique,
    bool hashComments,
    bool hashParent,
    bool flipIfPassOrWFirst,
    bool allowGameOver,
    Logger* logger,
    bool tolerateIllegalMoves,
    bool isRoot,
    const std::string& rootFileName,
    Rand* rand,
    std::vector<std::pair<int64_t,int64_t>>& variationTraceNodesBranch,
    const std::function<void(PositionSample&,const BoardHistory&,const std::string&)>& f
  ) const;
  void samplePositionHelper(
    const Board& board, const BoardHistory& hist, Player nextPla,
    PositionSample& sampleBuf,
    std::set<Hash128>& uniqueHashes,
    bool requireUnique,
    bool hashComments,
    bool hashParent,
    bool flipIfPassOrWFirst,
    bool allowGameOver,
    const std::string& comments,
    const std::function<void(PositionSample&,const BoardHistory&,const std::string&)>& f
  ) const;
};

struct CompactSgf {
  std::string fileName;
  SgfNode rootNode;
  std::vector<Move> placements;
  std::vector<Move> moves;
  //Parallel to moves. For a pass marked as a pass for ko, the marked location, else Board::NULL_LOC.
  //The setup and playMoves functions below replay such a pass as a move at that location, which is how BoardHistory
  //represents a pass for ko, but only if it is a legal pass for ko in the replayed position.
  std::vector<Loc> passForKoLocs;
  int xSize;
  int ySize;
  int64_t depth;
  Player sgfWinner;
  Hash128 hash;

  CompactSgf(const Sgf& sgf);
  CompactSgf(Sgf&& sgf);
  ~CompactSgf();

  CompactSgf(const CompactSgf&) = delete;
  CompactSgf& operator=(const CompactSgf&) = delete;

  static std::unique_ptr<CompactSgf> parse(const std::string& str);
  static std::unique_ptr<CompactSgf> loadFile(const std::string& file);
  static std::vector<std::unique_ptr<CompactSgf>> loadFiles(const std::vector<std::string>& files);

  bool hasRules() const;
  Rules getRulesOrFail() const;
  Rules getRulesOrFailAllowUnspecified(const Rules& defaultRules) const;
  Rules getRulesOrWarn(const Rules& defaultRules, const std::function<void(const std::string& msg)>& f) const;

  //The cleanup phase (1 or 2) that the game began in, as recorded by "beganInEncorePhase" in the root comment.
  //KataGo records this for self-play games that start directly in a cleanup phase, and for GTP games whose history
  //starts in one. Returns 0 if there is no such record.
  int getBeganInEncorePhase() const;

  //If useBeganInEncorePhase is true and the rules use territory scoring, starts in the cleanup phase given by
  //getBeganInEncorePhase(). Otherwise starts in the main phase. Callers that never enter cleanup phases, or that
  //treat sgfs only as a source of ordinary positions, should pass false.
  //Prisoners captured before the recorded start position are not in the SGF, so territory scores of games
  //that start mid-game can differ from the original game's result.
  //Setup stones that are not legal are accepted as in Board::setStonesTolerant, without reporting it. Callers should
  //report getInitialSetupWarnings() to the user.
  void setupInitialBoardAndHist(
    const Rules& initialRules, Board& board, Player& nextPla, BoardHistory& hist, const BoardHistoryModes& modes, bool useBeganInEncorePhase
  ) const;
  //Messages suitable for users about setup stones in the root node that setupInitialBoardAndHist will not place as
  //specified. Empty if the setup is legal. See Board::setStonesTolerantWithWarnings.
  std::vector<std::string> getInitialSetupWarnings() const;
  //Returns the location to play for moves[turnIdx] in the given position, resolving marked passes for ko.
  Loc getReplayLoc(const Board& board, const BoardHistory& hist, int64_t turnIdx) const;
  void playMovesAssumeLegal(Board& board, Player& nextPla, BoardHistory& hist, int64_t turnIdx) const;
  //Replays without preventing cleanup phases, so it also starts in the recorded cleanup phase.
  void setupBoardAndHistAssumeLegal(const Rules& initialRules, Board& board, Player& nextPla, BoardHistory& hist, int64_t turnIdx, const BoardHistoryModes& modes) const;
  //These throw a StringError upon illegal move.
  void playMovesTolerant(Board& board, Player& nextPla, BoardHistory& hist, int64_t turnIdx, bool preventEncore) const;
  //Starts in the recorded cleanup phase only if preventEncore is false.
  void setupBoardAndHistTolerant(const Rules& initialRules, Board& board, Player& nextPla, BoardHistory& hist, int64_t turnIdx, bool preventEncore, const BoardHistoryModes& modes) const;
};

namespace WriteSgf {
  //Write an SGF with no newlines to the given ostream.
  //If startTurnIdx >= 0, write a comment in the SGF root node indicating startTurnIdx, so as to
  //indicate the index of the first turn that should be used for training data. (0 means the whole SGF, 1 means skipping black's first move, etc).
  //If valueTargets is not NULL, also write down after each move the MCTS values following that search move.
  //If overideFinishedScore is not NAN and the game is finished and the result is a score (rather than noresult or resign), set this score instead, from white's perspective.
  void writeSgf(
    std::ostream& out, const std::string& bName, const std::string& wName,
    const BoardHistory& endHist,
    const FinishedGameData* gameData,
    bool tryNicerRulesString,
    bool omitResignPlayerMove
  );
  void writeSgf(
    std::ostream& out, const std::string& bName, const std::string& wName,
    const BoardHistory& endHist,
    const FinishedGameData* gameData,
    bool tryNicerRulesString,
    bool omitResignPlayerMove,
    double overrideFinishedWhiteScore
  );
  void writeSgf(
    std::ostream& out, const std::string& bName, const std::string& wName,
    const BoardHistory& endHist,
    const std::vector<std::string>& extraComments
  );
  void writeSgf(
    std::ostream& out, const std::string& bName, const std::string& wName,
    const BoardHistory& endHist,
    const FinishedGameData* gameData,
    bool tryNicerRulesString,
    bool omitResignPlayerMove,
    double overrideFinishedWhiteScore,
    const std::vector<std::string>& extraComments
  );

  //Write an SGF of a game given by its starting position and its moves, rather than by the history it was played
  //with, for example when the moves include consecutive moves by the same player that restarted that history.
  //passForKoLocs is parallel to moves. For a move made as a pass for ko, the move is a pass and the entry is the
  //location of the pass for ko, which is marked the way KataGo marks passes for ko. Board::NULL_LOC for other moves.
  //The rules and the result are taken from endHist, which must be the history at the end of the same game.
  void writeSgfForMoves(
    std::ostream& out, const std::string& bName, const std::string& wName,
    const BoardHistory& endHist,
    const Board& initialBoard, Player initialPla, int initialEncorePhase,
    const std::vector<Move>& moves, const std::vector<Loc>& passForKoLocs,
    bool tryNicerRulesString,
    double overrideFinishedWhiteScore
  );

  //If hist is a finished game, print the result to out along with SGF tag, else do nothing
  void printGameResult(std::ostream& out, const BoardHistory& hist);
  void printGameResult(std::ostream& out, const BoardHistory& hist, double overrideFinishedWhiteScore);
  //Get the game result without a surrounding sgf tag
  std::string gameResultNoSgfTag(const BoardHistory& hist);
  std::string gameResultNoSgfTag(const BoardHistory& hist, double overrideFinishedWhiteScore);
}

#endif  // DATAIO_SGF_H_
