#ifndef SEARCH_SUBTREEVALUEBIASTABLE_H
#define SEARCH_SUBTREEVALUEBIASTABLE_H

#include "../core/global.h"
#include "../core/hash.h"
#include "../core/multithread.h"
#include "../game/board.h"
#include "../search/mutexpool.h"

struct Search;
struct MoreNodeStats;
struct SubtreePolicyEntry;

//One handle per participating node. Access both the shared sums and this node's
//last contribution under the entry mutex, including during parallel pruning.
struct SubtreePolicyBias {
  struct Reply {
    Loc loc = Board::NULL_LOC;
    double delta = 0.0;
    uint64_t generation = 0;
  };

  SubtreePolicyBias(Loc prevMoveLoc, std::shared_ptr<SubtreePolicyEntry> entry);
  SubtreePolicyBias(const SubtreePolicyBias&) = delete;
  SubtreePolicyBias& operator=(const SubtreePolicyBias&) = delete;

  void update(const Search& search, const float* policy, const std::vector<MoreNodeStats>& children, int count);
  const float* adjust(const Search& search, const float* policy, float* scratch) const;
  void remove(double proportion);

private:
  static constexpr int MAX_REPLIES = 4;
  Loc center;
  std::shared_ptr<SubtreePolicyEntry> entry;
  Reply last[MAX_REPLIES];
  int numLast = 0;
  double lastWeight = 0.0;

  void subtractLocked(double proportion);
  void replace(const Reply* replies, int count, double weight);
};

struct SubtreeValueBiasEntry {
  double deltaUtilitySum = 0.0;
  double weightSum = 0.0;
  mutable std::atomic_flag entryLock = ATOMIC_FLAG_INIT;
};

struct SubtreeValueBiasTable {
  std::vector<std::map<Hash128,std::shared_ptr<SubtreeValueBiasEntry>>> entries;
  std::vector<std::map<Hash128,std::shared_ptr<SubtreePolicyEntry>>> policyBiasEntries;
  MutexPool* mutexPool;

  SubtreeValueBiasTable(int32_t numShards);
  ~SubtreeValueBiasTable();

  // ASSUMES there is no concurrent multithreading of this table or any of its entries,
  // and that all past mutations on this table or any of its entries are now visible to this thread.
  void clearUnusedSynchronous();
  void enablePolicyBias();

  //The board immediately AFTER playing loc, with pla to move.
  std::unique_ptr<SubtreePolicyBias> getPolicyBias(Player pla, Loc loc, const Board& board);

  // The board specified here is expected to be the board BEFORE the move is played.
  std::shared_ptr<SubtreeValueBiasEntry> get(Player pla, Loc parentPrevMoveLoc, Loc prevMoveLoc, const Board& prevBoard);
};

#endif


