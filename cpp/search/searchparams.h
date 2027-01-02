#ifndef SEARCH_SEARCHPARAMS_H_
#define SEARCH_SEARCHPARAMS_H_

#include "../core/global.h"
#include "../core/commontypes.h"
#include "../game/board.h"
#include "../neuralnet/sgfmetadata.h"

#include "../external/nlohmann_json/json.hpp"

struct SearchParams {
  //Utility function parameters
  double winLossUtilityFactor;     //Scaling for [-1,1] value for winning/losing
  double staticScoreUtilityFactor; //Scaling for a [-1,1] "scoreValue" for having more/fewer points, centered at 0.
  double dynamicScoreUtilityFactor; //Scaling for a [-1,1] "scoreValue" for having more/fewer points, centered at recent estimated expected score.
  double dynamicScoreCenterZeroWeight; //Adjust dynamic score center this proportion of the way towards zero, capped at a reasonable amount.
  double dynamicScoreCenterScale; //Adjust dynamic score scale. 1.0 indicates that score is cared about roughly up to board sizeish.
  double noResultUtilityForWhite; //Utility of having a no-result game (simple ko rules or nonterminating territory encore)
  double drawEquivalentWinsForWhite; //Consider a draw to be this many wins and one minus this many losses.

  //Search tree exploration parameters
  double cpuctExploration;  //Constant factor on exploration, should also scale up linearly with magnitude of utility
  double cpuctExplorationLog; //Constant factor on log-scaling exploration, should also scale up linearly with magnitude of utility
  double cpuctExplorationBase; //Scale of number of visits at which log behavior starts having an effect

  double cpuctUtilityStdevPrior;
  double cpuctUtilityStdevPriorWeight;
  double cpuctUtilityStdevScale;

  double fpuReductionMax;   //Max amount to reduce fpu value for unexplore children
  double fpuLossProp; //Scale fpu this proportion of the way towards assuming a move is a loss.

  bool fpuParentWeightByVisitedPolicy; //For fpu, blend between parent average and parent nn value based on proportion of policy visited.
  double fpuParentWeightByVisitedPolicyPow; //If fpuParentWeightByVisitedPolicy, what power to raise the proportion of policy visited for blending.
  double fpuParentWeight; //For fpu, 0 = use parent average, 1 = use parent nn value, interpolates between.

  double policyOptimism; //Interpolate geometrically between raw policy and optimistic policy

  //Tree value aggregation parameters
  double valueWeightExponent; //Amount to apply a downweighting of children with very bad values relative to good ones
  bool useNoisePruning; //For computation of value, prune out weight that greatly exceeds what is justified by policy prior
  double noisePruneUtilityScale; //The scale of the utility difference at which useNoisePruning has effect
  double noisePruningCap; //Maximum amount of weight that noisePruning can remove

  //Uncertainty weighting
  bool useUncertainty; //Weight visits by uncertainty
  double uncertaintyCoeff; //The amount of visits weight that an uncertainty of 1 utility is.
  double uncertaintyExponent; //Visits weight scales inversely with this power of the uncertainty
  double uncertaintyMaxWeight; //Add minimum uncertainty so that the most weight a node can have is this

  //Graph search
  bool useGraphSearch; //Enable graph search instead of tree search?
  int graphSearchRepBound; //Rep bound to use for graph search transposition safety. Higher will reduce transpositions but be more safe.
  double graphSearchCatchUpLeakProb; //Chance to perform a visit to deepen a branch anyways despite being behind on visit count.
  //double graphSearchCatchUpProp; //When sufficiently far behind on visits on a transposition, catch up extra by adding up to this fraction of parents visits at once.

  //Root parameters
  bool rootNoiseEnabled;
  double rootDirichletNoiseTotalConcentration; //Same as alpha * board size, to match alphazero this might be 0.03 * 361, total number of balls in the urn
  double rootDirichletNoiseWeight; //Policy at root is this weight * noise + (1 - this weight) * nn policy

  double rootPolicyTemperature; //At the root node, scale policy probs by this power
  double rootPolicyTemperatureEarly; //At the root node, scale policy probs by this power, early in the game
  double rootFpuReductionMax; //Same as fpuReductionMax, but at root
  double rootFpuLossProp; //Same as fpuLossProp, but at root
  int rootNumSymmetriesToSample; //For the root node, sample this many random symmetries (WITHOUT replacement) and average the results together.
  bool rootSymmetryPruning; //For the root node, search only one copy of each symmetrically equivalent move.
  //We use the min of these two together, and also excess visits get pruned if the value turns out bad.
  double rootDesiredPerChildVisitsCoeff; //Funnel sqrt(this * policy prob * total visits) down any given child that receives any visits at all at the root

  double rootPolicyOptimism; //Interpolate geometrically between raw policy and optimistic policy

  //Parameters for choosing the move to play
  double chosenMoveTemperature; //Make move roughly proportional to visit count ** (1/chosenMoveTemperature)
  double chosenMoveTemperatureEarly; //Temperature at start of game
  double chosenMoveTemperatureHalflife; //Halflife of decay from early temperature to temperature for the rest of the game, scales for board sizes other than 19.
  double chosenMoveTemperatureOnlyBelowProb; //chosenMoveTemperature only begins dampening moves that pre-temperature are less likely than this.
  double chosenMoveSubtract; //Try to subtract this many visits from every move prior to applying temperature
  double chosenMovePrune; //Outright prune moves that have fewer than this many visits

  bool useLcbForSelection; //Using LCB for move selection?
  double lcbStdevs; //How many stdevs a move needs to be better than another for LCB selection
  double minVisitPropForLCB; //Only use LCB override when a move has this proportion of visits as the top move
  bool useNonBuggyLcb; //LCB was very minorly buggy as of pre-v1.8. Set to true to fix.

  //Mild behavior hackery
  double rootEndingBonusPoints; //Extra bonus (or penalty) to encourage good passing behavior at the end of the game.
  bool rootPruneUselessMoves; //Prune moves that are entirely useless moves that prolong the game.
  bool conservativePass; //Never assume one's own pass will end the game.
  bool fillDameBeforePass; //When territory scoring, heuristically discourage passing before filling the dame.
  Player avoidMYTDaggerHackPla; //Hacky hack to avoid a particular pattern that gives some KG nets some trouble. Should become unnecessary in the future.
  double wideRootNoise; //Explore at the root more widely
  bool enablePassingHacks; //Enable some hacks that mitigate rare instances when passing messes up deeper searches.
  bool enableMorePassingHacks; //Always weightless search passing and non passing moves when a pass would end the phase after a few visits.
  //Whether to compute pass-alive areas as if multi-stone suicide were always legal regardless of the actual suicide
  //rule, for game end/scoring within the search tree and for nn input featurization.
  //Auto = do so if and only if the neural net declares that it expects this. See BoardHistoryModes.
  enabled_t alwaysComputePassAliveUnderSuicideRules;
  //Whether territory scoring with TaxRule NONE excludes empty points adjacent to chains in atari (rules version 3),
  //for game end/scoring within the search tree and for nn input featurization.
  //Auto = do so if and only if the neural net declares that it expects this. See BoardHistoryModes.
  enabled_t excludeTerritoryAdjacentToAtari;

  double playoutDoublingAdvantage; //Play as if we have this many doublings of playouts vs the opponent
  Player playoutDoublingAdvantagePla; //Negate playoutDoublingAdvantage when making a move for the opponent of this player. If empty, opponent of the root player.

  //Opponent modeling. One player in the search is modeled as searching with only this many visits per node.
  //Once a node where the capped player is to move reaches this many visits, we take a snapshot of the child weight distribution
  //and all further visits at that node are allocated to keep the child weight distribution as close as possible to the snapshot
  //rather than following PUCT.
  //The snapshot fixes how visits are distributed, but not how the node's value is computed from its children.
  //useNoisePruning and valueWeightExponent still reweight the children by their current values, so for strict modeling,
  //disabling those features for the whole search may be preferred.
  //Equals 0 when there is no cap. 1 is not allowed, since a node with 1 visit has no child visits to take a distribution from.
  int64_t visitCapContempt;
  //The player capped by visitCapContempt, or the opponent of Search::plaThatSearchIsFor if empty.
  Player visitCapContemptPla;

  double avoidRepeatedPatternUtility; //Have the root player avoid repeating similar shapes, penalizing this much utility per instance.

  float nnPolicyTemperature; //Scale neural net policy probabilities by this temperature, applies everywhere in the tree
  bool antiMirror; //Enable anti-mirroring logic

  //Ignore history prior to the root of the search. This is enforced strictly only for the root node of the
  //search. Deeper nodes may see history prior to the root of the search if searches were performed from earlier positions
  //and those gamestates were also reached by those earlier searches with the nn evals cached.
  //This is true even without tree reuse.
  bool ignorePreRootHistory;
  bool ignoreAllHistory; //Always ignore history entirely

  double subtreeValueBiasFactor; //Dynamically adjust neural net utilties based on empirical stats about their errors in search
  int32_t subtreeValueBiasTableNumShards; //Number of shards for subtreeValueBiasFactor for initial hash lookup and mutexing
  double subtreeValueBiasFreeProp; //When a node is no longer part of the relevant search tree, only decay this proportion of the weight.
  double subtreeValueBiasWeightExponent; //When computing empiricial bias, weight subtree results by childvisits to this power.

  bool useEvalCache;
  int64_t evalCacheMinVisits;

  //Threading-related
  int nodeTableShardsPowerOfTwo; //Controls number of shards of node table for graph search transposition lookup
  double numVirtualLossesPerThread; //Number of virtual losses for one thread to add

  //Asyncbot
  int numThreads; //Number of threads
  double minPlayoutsPerThread; //If the number of playouts to perform per thread is smaller than this, cap the number of threads used.
  int64_t maxVisits; //Max number of playouts from the root to think for, counting earlier playouts from tree reuse
  int64_t maxPlayouts; //Max number of playouts from the root to think for, not counting earlier playouts from tree reuse
  double maxTime; //Max number of seconds to think for

  //Same caps but when pondering
  int64_t maxVisitsPondering;
  int64_t maxPlayoutsPondering;
  double maxTimePondering;

  //Amount of time to reserve for lag when using a time control
  double lagBuffer;

  //Human-friendliness
  double searchFactorAfterOnePass; //Multiply playouts and visits and time by this much after a pass by the opponent
  double searchFactorAfterTwoPass; //Multiply playouts and visits and time by this after two passes by the opponent

  //Time control
  double treeReuseCarryOverTimeFactor; //Assume we gain this much "time" on the next move purely from % tree preserved * time spend on that tree.
  double overallocateTimeFactor; //Prefer to think this factor longer than recommended by base level time control
  double midgameTimeFactor; //Think this factor longer in the midgame, proportional to midgame weight
  double midgameTurnPeakTime; //The turn considered to have midgame weight 1.0, rising up from 0.0 in the opening, for 19x19
  double endgameTurnTimeDecay; //The scale of exponential decay of midgame weight back to 1.0, for 19x19
  double obviousMovesTimeFactor; //Think up to this factor longer on obvious moves, weighted by obviousness
  double obviousMovesPolicyEntropyTolerance; //What entropy does the policy need to be at most to be (1/e) obvious?
  double obviousMovesPolicySurpriseTolerance; //What logits of surprise does the search result need to be at most to be (1/e) obvious?

  double futileVisitsThreshold; //If a move would not be able to match this proportion of the max visits move in the time or visit or playout cap remaining, prune it.

  //Human SL network
  SGFMetadata humanSLProfile;  //For any human SL model, make the net predict this rank / source / profile of player.
  double humanSLCpuctExploration;  //Use this cpuct for -human-model. This divided by sqrt(visits) is the utility diff to majorly affect the posterior.
  double humanSLCpuctPermanent;    //Same, but multiplied by sqrt(visits). This is the utility diff to majorly affect the posterior.

  //Probability that a playout selects a move using the human SL net instead of the main net.
  //Weightless - search the move to better judge it but do NOT weight that playout for the parent's value.
  //Weightful - search the move and DO weight that playout for the parent's value. (Note: consider disabling useNoisePruning, which uses katago's policy).
  double humanSLRootExploreProbWeightless;
  double humanSLRootExploreProbWeightful;
  double humanSLPlaExploreProbWeightless;
  double humanSLPlaExploreProbWeightful;
  double humanSLOppExploreProbWeightless;
  double humanSLOppExploreProbWeightful;

  //These three are PRIOR to the normal chosenMoveTemperature.
  double humanSLChosenMoveProp; //Proportion of final move selection probability using human SL policy
  bool humanSLChosenMoveIgnorePass; //If true, ignore human SL pass probability and use KataGo's passing logic
  double humanSLChosenMovePiklLambda; //Shift the final move selection significantly in response to utility differences this large.
  //Shift the final move selection significantly in response to losing this many points of lead compared to the move that
  //the search would choose. Multiplies with the shift by utility. Unlike utility, it doesn't saturate when the game is decided.
  //By the square of the loss, so that small human-like losses are hardly affected, e.g. exp(-1/4), exp(-1), exp(-4) for
  //losing 1/2, 1, 2 times this many points.
  //Exactly disabled when >= DISABLED_PIKL_LEAD_LAMBDA.
  static constexpr double DISABLED_PIKL_LEAD_LAMBDA = 1000000000.0;
  double humanSLChosenMovePiklLeadLambda;

  SearchParams();
  ~SearchParams();

  bool operator==(const SearchParams& other) const;
  bool operator!=(const SearchParams& other) const;

  // Hash of all parameters, such that params that compare unequal hash differently (with high probability).
  Hash128 getHash() const;

  nlohmann::json changeableParametersToJson() const;
  void printParams(std::ostream& out) const;

  //Params to use for testing, with some more recent values representative of more real use (as of Jan 2019)
  static SearchParams forTestsV1();
  //Params to use for testing, with some more recent values representative of more real use (as of Mar 2022)
  static SearchParams forTestsV2();

  static SearchParams basicDecentParams();

  static void failIfParamsDifferOnUnchangeableParameter(const SearchParams& initial, const SearchParams& dynamic);
};

#endif  // SEARCH_SEARCHPARAMS_H_
