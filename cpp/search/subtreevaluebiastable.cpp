#include "../search/subtreevaluebiastable.h"

#include "../core/rand.h"
#include "../search/localpattern.h"
#include "../search/search.h"
#include "../search/searchnode.h"

static std::mutex initMutex;
static std::atomic<bool> isInited(false);
static LocalPatternHasher patternHasher;
static Hash128 ZOBRIST_MOVE_LOCS[Board::MAX_ARR_SIZE][2];
static Hash128 ZOBRIST_KO_BAN[Board::MAX_ARR_SIZE];

static void initIfNeeded() {
  if(isInited)
    return;
  std::lock_guard<std::mutex> lock(initMutex);
  if(isInited)
    return;
  Rand rand("ValueBiasTable ZOBRIST STUFF");
  patternHasher.init(5,5,rand);

  for(int i = 0; i<Board::MAX_ARR_SIZE; i++) {
    for(int j = 0; j<2; j++) {
      uint64_t h0 = rand.nextUInt64();
      uint64_t h1 = rand.nextUInt64();
      ZOBRIST_MOVE_LOCS[i][j] = Hash128(h0,h1);
    }
  }

  rand.init("Reseed ValueBiasTable zobrist so that zobrists don't change when Board::MAX_ARR_SIZE changes");
  for(int i = 0; i<Board::MAX_ARR_SIZE; i++) {
    uint64_t h0 = rand.nextUInt64();
    uint64_t h1 = rand.nextUInt64();
    ZOBRIST_KO_BAN[i] = Hash128(h0,h1);
  }
  isInited = true;
}

SubtreeValueBiasTable::SubtreeValueBiasTable(int32_t numShards) {
  initIfNeeded();
  mutexPool = new MutexPool(numShards);
  entries.resize(numShards);
}
SubtreeValueBiasTable::~SubtreeValueBiasTable() {
  delete mutexPool;
}

void SubtreeValueBiasTable::clearUnusedSynchronous() {
  for(auto& submap: policyBiasEntries) {
    for(auto it = submap.begin(); it != submap.end();) {
      if(it->second.use_count() <= 1)
        it = submap.erase(it);
      else
        ++it;
    }
  }
  for(size_t i = 0; i<entries.size(); i++) {
    std::map<Hash128,std::shared_ptr<SubtreeValueBiasEntry>>& submap = entries[i];
    for(auto iter = submap.begin(); iter != submap.end(); /* no incr */) {
      // Anything in this map NOT used by anyone else - clear
      if(iter->second.use_count() <= 1) {
        iter = submap.erase(iter);
      }
      else {
        ++iter;
      }
    }
  }
}

std::shared_ptr<SubtreeValueBiasEntry> SubtreeValueBiasTable::get(Player pla, Loc parentPrevMoveLoc, Loc prevMoveLoc, const Board& prevBoard) {
  Hash128 hash = ZOBRIST_MOVE_LOCS[parentPrevMoveLoc][0] ^ ZOBRIST_MOVE_LOCS[prevMoveLoc][1];

  hash ^= patternHasher.getHash(prevBoard,prevMoveLoc,pla);
  if(prevBoard.ko_loc != Board::NULL_LOC) {
    hash ^= ZOBRIST_KO_BAN[prevBoard.ko_loc];
  }

  uint32_t subMapIdx = (uint32_t)(hash.hash0 % entries.size());

  std::mutex& mutex = mutexPool->getMutex(subMapIdx);
  std::lock_guard<std::mutex> lock(mutex);
  std::shared_ptr<SubtreeValueBiasEntry>& slot = entries[subMapIdx][hash];
  if(slot == nullptr)
    slot = std::make_shared<SubtreeValueBiasEntry>();
  return slot;
}

//A position can contribute several signed corrections. Keep only those with
//the largest magnitudes and distinguish replacements from prior occupants.
struct SubtreePolicyEntry {
  static constexpr int CAPACITY = 16;
  std::mutex mutex;
  double totalWeight = 0.0;
  SubtreePolicyBias::Reply slots[CAPACITY];
  int size = 0;
  uint64_t generation = 0;

  int find(Loc loc) const {
    for(int i = 0; i<size; i++)
      if(slots[i].loc == loc)
        return i;
    return -1;
  }

  int insert(const SubtreePolicyBias::Reply& reply) {
    int i = find(reply.loc);
    if(i >= 0)
      return i;
    if(size < CAPACITY)
      i = size++;
    else {
      i = 0;
      for(int j = 1; j<size; j++)
        if(std::abs(slots[j].delta) < std::abs(slots[i].delta))
          i = j;
      if(std::abs(reply.delta) <= std::abs(slots[i].delta))
        return -1;
    }
    slots[i].loc = reply.loc;
    slots[i].delta = 0.0;
    //An evicted move can reappear in a different slot. Identifiers must span the whole entry.
    slots[i].generation = ++generation;
    return i;
  }
};

void SubtreeValueBiasTable::enablePolicyBias() {
  if(policyBiasEntries.empty())
    policyBiasEntries.resize(entries.size());
}

std::unique_ptr<SubtreePolicyBias> SubtreeValueBiasTable::getPolicyBias(Player pla, Loc loc, const Board& board) {
  //Post-move 5x5 pattern at the previous move. The absolute point keeps
  //edge distances and the coordinates of all replies consistent.
  Hash128 hash = ZOBRIST_MOVE_LOCS[loc][1] ^ patternHasher.getHash(board,loc,pla);
  if(board.ko_loc != Board::NULL_LOC)
    hash ^= ZOBRIST_KO_BAN[board.ko_loc];
  uint32_t shard = (uint32_t)(hash.hash0 % policyBiasEntries.size());
  std::lock_guard<std::mutex> lock(mutexPool->getMutex(shard));
  auto& entry = policyBiasEntries[shard][hash];
  if(!entry)
    entry = std::make_shared<SubtreePolicyEntry>();
  return std::make_unique<SubtreePolicyBias>(loc,entry);
}

SubtreePolicyBias::SubtreePolicyBias(Loc loc, std::shared_ptr<SubtreePolicyEntry> e)
  :center(loc), entry(std::move(e))
{}

void SubtreePolicyBias::subtractLocked(double proportion) {
  entry->totalWeight = std::max(0.0,entry->totalWeight - proportion * lastWeight);
  for(int i = 0; i<numLast; i++) {
    int s = entry->find(last[i].loc);
    if(s >= 0 && entry->slots[s].generation == last[i].generation)
      entry->slots[s].delta -= proportion * last[i].delta;
  }
  numLast = 0;
  lastWeight = 0.0;
}

void SubtreePolicyBias::remove(double proportion) {
  std::lock_guard<std::mutex> lock(entry->mutex);
  subtractLocked(proportion);
}

void SubtreePolicyBias::replace(const Reply* replies, int count, double weight) {
  std::lock_guard<std::mutex> lock(entry->mutex);
  subtractLocked(1.0);
  for(int i = 0; i<count; i++) {
    int s = entry->insert(replies[i]);
    if(s < 0)
      continue;
    entry->slots[s].delta += replies[i].delta;
    last[numLast] = replies[i];
    last[numLast++].generation = entry->slots[s].generation;
  }
  if(numLast > 0) {
    lastWeight = weight;
    entry->totalWeight += weight;
  }
}

namespace {
//Replies are tracked within this many points of the previous move, in both x and y.
constexpr int POLICY_WINDOW_RADIUS = 4;
//Pseudo-weight of zero correction, shrinking corrections based on little child weight or few contributions.
constexpr double POLICY_PRIOR_WEIGHT = 6.0;
//Skip windows whose total prior policy is at most this.
constexpr double MIN_LOCAL_MASS = 0.05;
//A node contributes only once its local children have at least this much weight.
constexpr double MIN_CHILD_WEIGHT = 5.0;
//A node reads corrections only once other nodes have contributed at least this much weight.
constexpr double MIN_OTHER_WEIGHT = 4.0;

struct ReplyWindow {
  int xSize, x0, x1, y0, y1;

  ReplyWindow(const Board& board, Loc loc) : xSize(board.x_size) {
    int x = Location::getX(loc,xSize);
    int y = Location::getY(loc,xSize);
    x0 = std::max(0,x-POLICY_WINDOW_RADIUS);
    x1 = std::min(xSize-1,x+POLICY_WINDOW_RADIUS);
    y0 = std::max(0,y-POLICY_WINDOW_RADIUS);
    y1 = std::min(board.y_size-1,y+POLICY_WINDOW_RADIUS);
  }

  bool contains(Loc loc) const {
    if(loc == Board::PASS_LOC || loc == Board::NULL_LOC)
      return false;
    int x = Location::getX(loc,xSize);
    int y = Location::getY(loc,xSize);
    return x >= x0 && x <= x1 && y >= y0 && y <= y1;
  }

  template<typename F>
  void each(const Search& search, F f) const {
    for(int y = y0; y<=y1; y++)
      for(int x = x0; x<=x1; x++)
        f(search.getPos(Location::getLoc(x,y,xSize)));
  }

  double mass(const Search& search, const float* policy) const {
    double sum = 0.0;
    each(search,[&](int pos) { if(policy[pos] > 0) sum += policy[pos]; });
    return sum;
  }
};
}

void SubtreePolicyBias::update(
  const Search& search, const float* policy, const std::vector<MoreNodeStats>& children, int count
) {
  ReplyWindow window(search.rootBoard,center);
  double localWeight = 0.0;
  int numLocal = 0;
  for(int i = 0; i<count; i++) {
    if(children[i].weightAdjusted > 0 && window.contains(children[i].prevMoveLoc)) {
      localWeight += children[i].weightAdjusted;
      numLocal++;
    }
  }
  if(localWeight < MIN_CHILD_WEIGHT || numLocal < 2)
    return remove(1.0);
  double mass = window.mass(search,policy);
  if(mass <= MIN_LOCAL_MASS)
    return remove(1.0);

  //Compare the search distribution with the whole local prior, including
  //unvisited replies. The reader restores total mass after clipping.
  const double weight = std::pow(localWeight,search.searchParams.subtreeValueBiasWeightExponent);
  Reply replies[MAX_REPLIES];
  int n = 0;
  for(int i = 0; i<count; i++) {
    Loc loc = children[i].prevMoveLoc;
    double w = children[i].weightAdjusted;
    if(w <= 0 || !window.contains(loc))
      continue;
    double p = std::max(0.0f,policy[search.getPos(loc)]) / mass;
    double delta = weight * ((w - localWeight * p) / (localWeight + POLICY_PRIOR_WEIGHT));
    int k = n;
    if(n == MAX_REPLIES) {
      k = 0;
      for(int j = 1; j<n; j++)
        if(std::abs(replies[j].delta) < std::abs(replies[k].delta))
          k = j;
      if(std::abs(delta) <= std::abs(replies[k].delta))
        continue;
    }
    else
      n++;
    replies[k].loc = loc;
    replies[k].delta = delta;
  }
  replace(replies,n,weight);
}

const float* SubtreePolicyBias::adjust(const Search& search, const float* policy, float* scratch) const {
  //Read a consistent snapshot excluding this node. Do the policy work outside the lock.
  Reply other[SubtreePolicyEntry::CAPACITY];
  int n;
  double weight;
  {
    std::lock_guard<std::mutex> lock(entry->mutex);
    weight = entry->totalWeight - lastWeight;
    if(weight < MIN_OTHER_WEIGHT)
      return policy;
    n = entry->size;
    std::copy_n(entry->slots,n,other);
    for(int i = 0; i<numLast; i++) {
      int s = entry->find(last[i].loc);
      if(s >= 0 && other[s].generation == last[i].generation)
        other[s].delta -= last[i].delta;
    }
  }
  ReplyWindow window(search.rootBoard,center);
  double mass = window.mass(search,policy);
  if(mass <= MIN_LOCAL_MASS)
    return policy;
  const double scale = search.searchParams.subtreePolicyBiasFactor / (weight + POLICY_PRIOR_WEIGHT);
  std::copy_n(policy,NNPos::getPolicySize(search.nnXLen,search.nnYLen),scratch);
  bool anyChange = false;
  for(int i = 0; i<n; i++) {
    if(std::abs(other[i].delta) < 1e-6 || !window.contains(other[i].loc))
      continue;
    int pos = search.getPos(other[i].loc);
    if(policy[pos] >= 0) {
      scratch[pos] = (float)std::max(1e-6,policy[pos] + scale * mass * other[i].delta);
      anyChange = true;
    }
  }
  if(!anyChange)
    return policy;
  //Keep the window's total policy mass unchanged.
  double renorm = mass / window.mass(search,scratch);
  window.each(search,[&](int pos) {
    if(scratch[pos] > 0)
      scratch[pos] = (float)(scratch[pos] * renorm);
  });
  return scratch;
}
