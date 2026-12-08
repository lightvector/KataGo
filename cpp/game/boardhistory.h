#ifndef GAME_BOARDHISTORY_H_
#define GAME_BOARDHISTORY_H_

#include "../core/global.h"
#include "../core/hash.h"
#include "../game/board.h"
#include "../game/rules.h"

struct KoHashTable;

//Bundles the flags that control how certain computations are performed.
//These exist to support migrations of KataGo's rules implementation - each mode selects between a
//legacy behavior (false) and a new behavior (true), with neural nets declaring which behavior they
//were trained with.
//They are PRESERVED by BoardHistory::clear() - they apply to the whole session of usage of a history
//object rather than being per-game state.
//Use BoardHistoryModes() for plain all-legacy behavior, or an appropriately resolved value
//(e.g. from Search::resolveHistoryModes or a governing history/book/game).
struct BoardHistoryModes {
  //If true, all computations of pass-alive area (for game-ending, final scoring, and nn features)
  //are performed as if multi-stone suicide were legal, regardless of rules.multiStoneSuicideLegal.
  //Actual move legality is NOT affected.
  bool alwaysComputePassAliveUnderSuicideRules;

  //If true, under territory scoring with TaxRule NONE, empty points adjacent to a chain of the territory
  //owner's own color in atari (e.g. unfilled ko mouths in seki) do not count as territory, per rules
  //version 3, avoiding pass fights over kos in seki. Dead opposing stones in atari within pass-alive
  //territory do not block it. If false, such points count as under rules version 2. Also applies to
  //nn featurization of the territory. No effect under any other scoring/tax rules combination.
  bool excludeTerritoryAdjacentToAtari;

  BoardHistoryModes();
  BoardHistoryModes(bool alwaysComputePassAliveUnderSuicideRules, bool excludeTerritoryAdjacentToAtari);

  bool operator==(const BoardHistoryModes& other) const;
  bool operator!=(const BoardHistoryModes& other) const;
};

//A data structure enabling checking of move legality, including optionally superko,
//and implements scoring and support for various rulesets (see rules.h)
struct BoardHistory {
  //Game state that scoring depends on, apart from the board, the ko state and the cleanup phase, and that moves change.
  //BoardHistory keeps one as of the start of its history and one as of now. clear() computes it from the board for a
  //new game, and restartWithPlayerToMove carries the current one over unchanged since the game continues.
  struct ScoringState {
    //Points added to komi for white from play: under territory scoring, a point per stone played in the main phase
    //and first cleanup phase, starting from the stones and captures on the initial board, and the half point for
    //taking the button.
    float whiteBonusScore;
    //Is there a button to take?
    bool hasButton;
    //Under territory scoring, the board as of the start of the second cleanup phase, else empty.
    Color secondEncoreStartColors[Board::MAX_ARR_SIZE];

    //Handicap counting. Black stones on the board the game was set up on are handicap stones, unless it also has
    //white stones. If assumeMultipleStartingBlackMovesAreHandicap, so are black's non-pass moves before white's first
    //non-pass move, ignoring single white passes in between, since handicap is often given by black moving several
    //times in a row. If white moves twice in a row before black answers white's first non-pass move, the position
    //is presumably being set up by hand and black's opening moves are not handicap.
    enum HandicapStage : uint8_t {
      HANDICAP_OPENING,
      HANDICAP_AFTER_WHITE_PASS,
      HANDICAP_AFTER_WHITE_MOVE,
      HANDICAP_FINAL
    };
    int setupBlackStones;
    int openingBlackMoves;
    HandicapStage handicapStage;

    //The state for an empty board with no button and no moves.
    ScoringState();

    //True once no further move can change the handicap count.
    bool handicapCountIsFinal() const;
    void updateHandicapCountAfterMove(Loc moveLoc, Player movePla);
  };

  Rules rules;

  //Chronological history of moves
  std::vector<Move> moveHistory;
  //Chronological history of preventEncore, for ability to replay a board history
  std::vector<bool> preventEncoreHistory;
  //Chronological history of hashes, including the latest board's hash.
  //Theses are the hashes that determine whether a board is the "same" or not given the rules
  //(e.g. they include the player if situational superko, and not if positional)
  //Cleared on a pass if passes clear ko bans
  std::vector<Hash128> koHashHistory;
  //The index of the first turn for which we have a koHashHistory (since depending on rules, passes may clear it).
  //Index 0 = starting state, index 1 = state after move 0, index 2 = state after move 1, etc...
  size_t firstTurnIdxWithKoHistory;

  //The board and player to move as of the very start, before moveHistory.
  Board initialBoard;
  Player initialPla;
  int initialEncorePhase;
  //The "turn number" as of the initial board. Does not affect any rules, but possibly uses may
  //care about this number, for cases where we set up a position from midgame.
  int64_t initialTurnNumber;
  //The scoring state as of the start of the history, before moveHistory.
  ScoringState initialScoringState;
  //How we count handicap at the start of the game. Set manually by some close-to-user-level apps or subcommands
  bool assumeMultipleStartingBlackMovesAreHandicap;
  int overrideNumHandicapStones;

  //Modes controlling how derived computations are performed (see BoardHistoryModes).
  //Deliberately preserved by clear() - these are modes applying to the whole session of usage of
  //this history object rather than per-game state, set only via setModes.
  BoardHistoryModes modes;

  static const int NUM_RECENT_BOARDS = 6;
  Board recentBoards[NUM_RECENT_BOARDS];
  int currentRecentBoardIdx;
  Player presumedNextMovePla;

  //Did this board location ever have a stone there before, or was it ever played?
  //(Also includes locations of suicides)
  bool wasEverOccupiedOrPlayed[Board::MAX_ARR_SIZE];
  //Locations where the next player is not allowed to play due to superko
  bool superKoBanned[Board::MAX_ARR_SIZE];

  //Number of consecutive passes made that count for ending the game or phase
  int consecutiveEndingPasses;
  //All ko hashes from which a player passed
  std::vector<Hash128> hashesBeforeBlackPass;
  std::vector<Hash128> hashesBeforeWhitePass;

  //Encore phase 0,1,2 for territory scoring
  int encorePhase;
  //How many turns of history do we have in the current main or encore phase?
  int numTurnsThisPhase;
  //What's the longest suffix of the history we can include that still probably obey the rules
  //for this phase? Checks for if the game continued past passes that should have ended the game
  //but does not check self-capture rules or ko/superko violations
  //that were tolerated in a game record.
  int numApproxValidTurnsThisPhase;
  //Similar to numApproxValidTurnsThisPhase but resets to 0 upon a rules violation rather than game phase change.
  int numConsecValidTurnsThisGame;

  //Ko-recapture-block locations for territory scoring in encore
  bool koRecapBlocked[Board::MAX_ARR_SIZE];
  Hash128 koRecapBlockHash; //Hash contribution from ko-recap-block locations in encore.

  //Used to implement once-only rules for ko captures in encore
  STRUCT_NAMED_TRIPLE(Hash128,posHashBeforeMove,Loc,moveLoc,Player,movePla,EncoreKoCapture);
  std::vector<EncoreKoCapture> koCapturesInEncore;

  //The scoring state as of now.
  ScoringState scoringState;
  //Amount that should be added to komi for handicap, from computeWhiteHandicapBonus.
  float whiteHandicapBonusScore;

  //Is the game been prolonged to stay in a given phase without proceeding to the next?
  bool isPastNormalPhaseEnd;

  //Is the game supposed to be ended now?
  bool isGameFinished;
  //Winner of the game if the game is supposed to have ended now, C_EMPTY if it is a draw or isNoResult.
  Player winner;
  //Score difference of the game if the game is supposed to have ended now, does NOT take into account whiteKomiAdjustmentForDrawUtility
  //Always an integer or half-integer.
  float finalWhiteMinusBlackScore;
  //True if this game is supposed to be ended with a score
  bool isScored;
  //True if this game is supposed to be ended but there is no result
  bool isNoResult;
  //True if this game is supposed to be ended but it was by resignation rather than an actual end position
  bool isResignation;

  BoardHistory();
  ~BoardHistory();

  //The modes argument is deliberately required, so that every construction site makes an explicit
  //choice of the BoardHistoryModes. Pass BoardHistoryModes() for plain all-legacy behavior,
  //or an appropriately resolved value (e.g. from Search::resolveHistoryModes or a governing history/book/game).
  BoardHistory(const Board& board, Player pla, const Rules& rules, int encorePhase, const BoardHistoryModes& modes);

  BoardHistory(const BoardHistory& other);
  BoardHistory& operator=(const BoardHistory& other);

  BoardHistory(BoardHistory&& other) noexcept;
  BoardHistory& operator=(BoardHistory&& other) noexcept;

  //Clears all history and status and bonus points, sets encore phase and rules
  void clear(const Board& board, Player pla, const Rules& rules, int encorePhase);
  //Restarts the history at the current position with pla to move. pla must not be the player to move, as for
  //consecutive moves by the same player. Like clear(), this removes the move history and with it ko recapture blocks,
  //superko history and consecutive passes. Unlike clear(), the game otherwise continues: it keeps the rules, the
  //cleanup phase, the turn number, the scoring state, and the handicap settings. Also clears the simple ko location
  //on board, since that ko ban was for the other player.
  void restartWithPlayerToMove(Board& board, Player pla);
  //Set only the komi field of the rules, does not clear history, does recompute game score if game is over.
  void setKomi(float newKomi);
  //Set the initial turn number. Affects nothing else.
  void setInitialTurnNumber(int64_t n);
  //Set assumeMultipleStartingBlackMovesAreHandicap and update bonus points accordingly
  void setAssumeMultipleStartingBlackMovesAreHandicap(bool b);
  //Set overrideNumHandicapStones and update bonus points accordingly
  void setOverrideNumHandicapStones(int n);
  //Set the BoardHistoryModes. Does not re-adjudicate a game that is already ended and scored.
  //Changes the result of getSituationRulesAndKoHash - callers responsible for invalidating
  //anything cached based on that hash (e.g. clearing search).
  void setModes(const BoardHistoryModes& modes);
  //The suicide legality that should be passed to Board::calculateArea and calculateIndependentLifeArea
  //for all pass-alive area computations, taking modes.alwaysComputePassAliveUnderSuicideRules into account.
  bool suicideLegalForPassAlive() const;

  //Returns a copy of this board history rewound to the initial board, pla, scoring state, etc, with other fields
  //(such as setInitialTurnNumber, setAssumeMultipleStartingBlackMovesAreHandicap) set identically.
  BoardHistory copyToInitial() const;

  float whiteKomiAdjustmentForDraws(double drawEquivalentWinsForWhite) const;
  float currentSelfKomi(Player pla, double drawEquivalentWinsForWhite) const;

  //Returns a reference a recent board state, where 0 is the current board, 1 is 1 move ago, etc.
  //Requires that numMovesAgo < NUM_RECENT_BOARDS
  const Board& getRecentBoard(int numMovesAgo) const;

  //Check if a move on the board is legal, taking into account the full game state and superko
  bool isLegal(const Board& board, Loc moveLoc, Player movePla) const;
  //Check if passing right now would end the current phase of play, or the entire game
  bool passWouldEndPhase(const Board& board, Player movePla) const;
  bool passWouldEndGame(const Board& board, Player movePla) const;

  //If friendly pass is okay in area scoring rules, we require a "third" pass to end the game during search, unless it ends
  //via spightlike rule. This function returns true when passing would end the game, but we shouldn't accept it because it's
  //a second pass and not a third pass.
  bool shouldSuppressEndGameFromFriendlyPass(const Board& board, Player movePla) const;

  //Check if this is the final phase of the game, such that ending it moves to scoring.
  bool isFinalPhase() const;
  //Check if the specified move is a pass-for-ko encore move.
  bool isPassForKo(const Board& board, Loc moveLoc, Player movePla) const;

  //Current turn number, based on initial turn number
  int64_t getCurrentTurnNumber() const;

  //For all of the below, rootKoHashTable is optional and if provided will slightly speedup superko searches
  //This function should behave gracefully so long as it is pseudolegal (board.isLegal, but also still ok if the move is on board.ko_loc)
  //even if the move violates superko or encore ko recapture prohibitions, or is past when the game is ended.
  //This allows for robustness when this code is being used for analysis or with external data sources.
  //preventEncore artifically prevents any move from entering or advancing the encore phase when using territory scoring.
  void makeBoardMoveAssumeLegal(Board& board, Loc moveLoc, Player movePla, const KoHashTable* rootKoHashTable, bool preventEncore = false);
  //Make a move with legality checking, but be mostly tolerant and allow moves that can still be handled but that may not technically
  //be legal. This is intended for reading moves from SGFs and such where maybe we're getting moves that were played in a different
  //ruleset than ours. Returns true if successful, false if was illegal even unter tolerant rules.
  bool makeBoardMoveTolerant(Board& board, Loc moveLoc, Player movePla);
  bool makeBoardMoveTolerant(Board& board, Loc moveLoc, Player movePla, bool preventEncore);
  bool isLegalTolerant(const Board& board, Loc moveLoc, Player movePla) const;

  //Slightly expensive, check if the entire game is all pass-alive-territory, and if so, declare the game finished
  void endGameIfAllPassAlive(const Board& board);
  //Score the board as-is. If the game is already finished, and is NOT a no-result, then this should be idempotent.
  void endAndScoreGameNow(const Board& board);
  void endAndScoreGameNow(const Board& board, Color area[Board::MAX_ARR_SIZE]);
  void getAreaNow(const Board& board, Color area[Board::MAX_ARR_SIZE]) const;

  void setWinnerByResignation(Player pla);

  void printBasicInfo(std::ostream& out, const Board& board) const;
  void printDebugInfo(std::ostream& out, const Board& board) const;
  int numberOfKoHashOccurrencesInHistory(Hash128 koHash, const KoHashTable* rootKoHashTable) const;

  //Does not do anything like assumeMultipleStartingBlackMovesAreHandicap, computes based on board alone
  static int numHandicapStonesOnBoard(const Board& b);
  //Takes into account assumeMultipleStartingBlackMovesAreHandicap and/or overrideNumHandicapStones
  int computeNumHandicapStones() const;
  int computeWhiteHandicapBonus() const;

  //Heuristically check if this history looks like an sgf variation where black passed to effectively
  //turn into white, or similar.
  bool hasBlackPassOrWhiteFirst() const;

  //Compute a hash that takes into account the full situation and simple ko prohibition. Does NOT include rules or history.
  static Hash128 getSituationAndSimpleKoHash(const Board& board, Player nextPlayer);
  //Compute a hash that takes into account the full situation, simple ko prohibition, and the previous turn's position. (Does NOT include rules).
  static Hash128 getSituationAndSimpleKoAndPrevPosHash(const Board& board, const BoardHistory& hist, Player nextPlayer);
  //Compute a hash that takes into account the full situation, the rules, discretized komi, and any immediate ko prohibitions.
  static Hash128 getSituationRulesAndKoHash(const Board& board, const BoardHistory& hist, Player nextPlayer, double drawEquivalentWinsForWhite);
  //Same, but hashing as if hist.modes had the given value, for callers
  //(e.g. nn featurization with a per-query override) that use a different value than the history's own.
  static Hash128 getSituationRulesAndKoHash(const Board& board, const BoardHistory& hist, Player nextPlayer, double drawEquivalentWinsForWhite, const BoardHistoryModes& modes);

private:
  bool koHashOccursInHistory(Hash128 koHash, const KoHashTable* rootKoHashTable) const;
  void setKoRecapBlocked(Loc loc, bool b);
  int countAreaScoreWhiteMinusBlack(const Board& board, Color area[Board::MAX_ARR_SIZE]) const;
  int countTerritoryAreaScoreWhiteMinusBlack(const Board& board, Color area[Board::MAX_ARR_SIZE]) const;
  void setFinalScoreAndWinner(float score);
  int newConsecutiveEndingPassesAfterPass() const;
  bool phaseHasSpightlikeEndingAndPassHistoryClearing() const;
  bool wouldBeSpightlikeEndingPass(Player movePla, Hash128 koHashBeforeMove) const;
};

struct KoHashTable {
  uint32_t* idxTable;
  std::vector<Hash128> koHashHistorySortedByLowBits;
  size_t firstTurnIdxWithKoHistory;

  static const int TABLE_SIZE = 1 << 10;
  static const uint64_t TABLE_MASK = TABLE_SIZE-1;

  KoHashTable();
  ~KoHashTable();

  KoHashTable(const KoHashTable& other) = delete;
  KoHashTable& operator=(const KoHashTable& other) = delete;

  size_t size() const;

  void recompute(const BoardHistory& history);
  //Same as recompute, but faster when the table was computed for history without its latest move and that move
  //only appended one ko hash, since then that hash can be inserted without sorting everything again.
  void updateAfterMove(const BoardHistory& history);
  bool containsHash(Hash128 hash) const;
  int numberOfOccurrencesOfHash(Hash128 hash) const;

};


#endif  // GAME_BOARDHISTORY_H_
