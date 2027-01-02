#include "../tests/tests.h"

#include "../core/fileutils.h"
#include "../neuralnet/nneval.h"
#include "../dataio/sgf.h"

#include "../external/nlohmann_json/json.hpp"

#include <exception>
#include <thread>

//------------------------
#include "../core/using.h"
//------------------------
using json = nlohmann::json;

void Tests::runCanaryTests(NNEvaluator* nnEval, int symmetry, bool print) {
  // Be lenient on smaller models or special runs
  double policyLenience = 0;
  double winrateLenience = 0;
  double leadLenience = 0;
  double scoreLenience = 0;

  const string& internalModelName = nnEval->getInternalModelName();
  if(print) {
    cout << "nnEval->getTrunkSpatialConvDepth() " << nnEval->getTrunkSpatialConvDepth() << endl;
    cout << "internalModelName " << internalModelName << endl;
  }

  if(nnEval->getTrunkSpatialConvDepth() <= 21) {
    policyLenience = 0.05;
    winrateLenience = 0.12;
    leadLenience = 2.0;
    scoreLenience = 3.0;
  }
  else if(nnEval->getTrunkSpatialConvDepth() <= 31 ||
          Global::isPrefix(internalModelName,"rect15") ||
          Global::isPrefix(internalModelName,"special")
  ) {
    policyLenience = 0.15;
    winrateLenience = 0.05;
    leadLenience = 1.0;
    scoreLenience = 1.5;
  }

  {
    string sgfStr = "(;GM[1]FF[4]CA[UTF-8]AP[CGoban:3]ST[2]RU[Chinese]SZ[19]KM[7]PW[White]PB[Black];B[pd];W[pp];B[dd];W[dp];B[qn];W[nq];B[cq];W[dq];B[cp];W[do];B[bn];W[cc];B[cd];W[dc];B[ec];W[eb];B[fb];W[fc];B[ed];W[gb];B[db];W[fa];B[cb];W[qo];B[pn];W[nc];B[qj];W[qc];B[qd];W[pc];B[od];W[nd];B[ne];W[me];B[mf];W[nf])";
    std::unique_ptr<CompactSgf> sgf = CompactSgf::parse(sgfStr);

    Board board;
    Player nextPla;
    BoardHistory hist;
    Rules initialRules = sgf->getRulesOrFail();
    int turnIdx = 18;
    //Featurize per the model's own declared BoardHistoryModes preferences.
    sgf->setupBoardAndHistAssumeLegal(initialRules, board, nextPla, hist, turnIdx, BoardHistoryModes(nnEval->modelPreferPassAliveUnderSuicideRules(), nnEval->modelPreferExcludeTerritoryAdjacentToAtari()));

    MiscNNInputParams nnInputParams;
    NNResultBuf buf;
    bool skipCache = true;
    bool includeOwnerMap = true;
    nnInputParams.symmetry = symmetry;
    nnEval->evaluate(board,hist,nextPla,nnInputParams,buf,skipCache,includeOwnerMap);

    if(print) {
      cout << board << endl;
      cout << endl;
      buf.result->debugPrint(cout,board);
    }

    testAssert(buf.result->policyProbs[buf.result->getPos(Location::ofString("E16",board),board)] >= 0.95);
    testAssert(buf.result->policyProbs[buf.result->getPos(Location::ofString("Pass",board),board)] <= 0.005);
    testAssert(buf.result->whiteWinProb > 0.30 - winrateLenience);
    testAssert(buf.result->whiteWinProb < 0.70 + winrateLenience);
    testAssert(buf.result->whiteNoResultProb < 0.03);
    testAssert(buf.result->whiteLead > -2.5 - leadLenience);
    testAssert(buf.result->whiteLead < 2.5 + leadLenience);
    testAssert(buf.result->whiteScoreMean > -3.5 - scoreLenience);
    testAssert(buf.result->whiteScoreMean < 3.5 + scoreLenience);
  }

  {
    string sgfStr = "(;GM[1]FF[4]CA[UTF-8]AP[CGoban:3]ST[2]RU[Chinese]SZ[19]KM[7]PW[White]PB[Black];B[pd];W[pp];B[dd];W[dp];B[qn];W[nq];B[cq];W[dq];B[cp];W[do];B[bn];W[cc];B[cd];W[dc];B[ec];W[eb];B[fb];W[fc];B[ed];W[gb];B[db];W[fa];B[cb];W[qo];B[pn];W[nc];B[qj];W[qc];B[qd];W[pc];B[od];W[nd];B[ne];W[me];B[mf];W[nf])";
    std::unique_ptr<CompactSgf> sgf = CompactSgf::parse(sgfStr);

    Board board;
    Player nextPla;
    BoardHistory hist;
    Rules initialRules = sgf->getRulesOrFail();
    int turnIdx = 36;
    //Featurize per the model's own declared BoardHistoryModes preferences.
    sgf->setupBoardAndHistAssumeLegal(initialRules, board, nextPla, hist, turnIdx, BoardHistoryModes(nnEval->modelPreferPassAliveUnderSuicideRules(), nnEval->modelPreferExcludeTerritoryAdjacentToAtari()));

    MiscNNInputParams nnInputParams;
    NNResultBuf buf;
    bool skipCache = true;
    bool includeOwnerMap = true;
    nnInputParams.symmetry = symmetry;
    nnEval->evaluate(board,hist,nextPla,nnInputParams,buf,skipCache,includeOwnerMap);

    if(print) {
      cout << board << endl;
      cout << endl;
      buf.result->debugPrint(cout,board);
    }

    testAssert(buf.result->policyProbs[buf.result->getPos(Location::ofString("P15",board),board)] >= 0.85 - policyLenience);
    testAssert(buf.result->policyProbs[buf.result->getPos(Location::ofString("Pass",board),board)] <= 0.005);
    testAssert(buf.result->whiteWinProb > 0.30 - winrateLenience);
    testAssert(buf.result->whiteWinProb < 0.70 + winrateLenience);
    testAssert(buf.result->whiteNoResultProb < 0.03);
    testAssert(buf.result->whiteLead > -2.5 - leadLenience);
    testAssert(buf.result->whiteLead < 2.5 + leadLenience);
    testAssert(buf.result->whiteScoreMean > -3.5 - scoreLenience);
    testAssert(buf.result->whiteScoreMean < 3.5 + scoreLenience);
  }
  {
    string sgfStr = "(;GM[1]FF[4]CA[UTF-8]AP[CGoban:3]ST[2]RU[Chinese]SZ[19]KM[7]PW[White]PB[Black];B[qd];W[dd];B[pp];W[dp];B[cf];W[fc];B[nd];W[nq];B[cq];W[dq];B[cp];W[cn];B[co];W[do];B[bn];W[cm];B[bm];W[cl];B[qn];W[pq];B[qq];W[qr];B[oq])";
    std::unique_ptr<CompactSgf> sgf = CompactSgf::parse(sgfStr);

    Board board;
    Player nextPla;
    BoardHistory hist;
    Rules initialRules = sgf->getRulesOrFail();
    int turnIdx = 23;
    //Featurize per the model's own declared BoardHistoryModes preferences.
    sgf->setupBoardAndHistAssumeLegal(initialRules, board, nextPla, hist, turnIdx, BoardHistoryModes(nnEval->modelPreferPassAliveUnderSuicideRules(), nnEval->modelPreferExcludeTerritoryAdjacentToAtari()));

    MiscNNInputParams nnInputParams;
    NNResultBuf buf;
    bool skipCache = true;
    bool includeOwnerMap = true;
    nnInputParams.symmetry = symmetry;
    nnEval->evaluate(board,hist,nextPla,nnInputParams,buf,skipCache,includeOwnerMap);

    if(print) {
      cout << board << endl;
      cout << endl;
      buf.result->debugPrint(cout,board);
    }

    testAssert(buf.result->policyProbs[buf.result->getPos(Location::ofString("Q2",board),board)] >= 0.95);
    testAssert(buf.result->policyProbs[buf.result->getPos(Location::ofString("Pass",board),board)] <= 0.005);
    testAssert(buf.result->whiteWinProb > 0.30 - winrateLenience);
    testAssert(buf.result->whiteWinProb < 0.70 + winrateLenience);
    testAssert(buf.result->whiteNoResultProb < 0.03);
    testAssert(buf.result->whiteLead > -2.5 - leadLenience);
    testAssert(buf.result->whiteLead < 2.5 + leadLenience);
    testAssert(buf.result->whiteScoreMean > -3.5 - scoreLenience);
    testAssert(buf.result->whiteScoreMean < 3.5 + scoreLenience);
  }

  {
    string sgfStr = "(;GM[1]FF[4]CA[UTF-8]AP[CGoban:3]ST[2]RU[Chinese]SZ[19]KM[7]PW[White]PB[Black];B[qd];W[dd];B[pp];W[dp];B[cf];W[fc];B[nd];W[nq];B[cq];W[dq];B[cp];W[cn];B[co];W[do];B[bn];W[cm];B[bm];W[cl];B[qn];W[pq];B[qq];W[qr];B[oq])";
    std::unique_ptr<CompactSgf> sgf = CompactSgf::parse(sgfStr);

    Board board;
    Player nextPla;
    BoardHistory hist;
    Rules initialRules = sgf->getRulesOrFail();
    int turnIdx = 23;
    //Featurize per the model's own declared BoardHistoryModes preferences.
    sgf->setupBoardAndHistAssumeLegal(initialRules, board, nextPla, hist, turnIdx, BoardHistoryModes(nnEval->modelPreferPassAliveUnderSuicideRules(), nnEval->modelPreferExcludeTerritoryAdjacentToAtari()));
    hist.setKomi(-7);

    MiscNNInputParams nnInputParams;
    NNResultBuf buf;
    bool skipCache = true;
    bool includeOwnerMap = true;
    nnInputParams.symmetry = symmetry;
    nnEval->evaluate(board,hist,nextPla,nnInputParams,buf,skipCache,includeOwnerMap);

    if(print) {
      cout << board << endl;
      cout << endl;
      buf.result->debugPrint(cout,board);
    }

    testAssert(buf.result->whiteWinProb < 0.1 + winrateLenience);
    testAssert(buf.result->whiteLead < -9.0 + leadLenience);
    testAssert(buf.result->whiteLead > -19.0 - leadLenience);
    testAssert(buf.result->whiteScoreMean < -8.0 + scoreLenience);
    testAssert(buf.result->whiteScoreMean > -22.0 - scoreLenience);
  }

  {
    string sgfStr = "(;GM[1]FF[4]CA[UTF-8]AP[CGoban:3]ST[2]RU[Chinese]SZ[19]KM[7]PW[White]PB[Black];B[qd];W[dd];B[pp];W[dp];B[cf];W[fc];B[nd];W[nq];B[cq];W[dq];B[cp];W[cn];B[co];W[do];B[bn];W[cm];B[bm];W[cl];B[qn];W[pq];B[qq];W[qr];B[oq])";
    std::unique_ptr<CompactSgf> sgf = CompactSgf::parse(sgfStr);

    Board board;
    Player nextPla;
    BoardHistory hist;
    Rules initialRules = sgf->getRulesOrFail();
    int turnIdx = 23;
    //Featurize per the model's own declared BoardHistoryModes preferences.
    sgf->setupBoardAndHistAssumeLegal(initialRules, board, nextPla, hist, turnIdx, BoardHistoryModes(nnEval->modelPreferPassAliveUnderSuicideRules(), nnEval->modelPreferExcludeTerritoryAdjacentToAtari()));
    hist.setKomi(21);

    MiscNNInputParams nnInputParams;
    NNResultBuf buf;
    bool skipCache = true;
    bool includeOwnerMap = true;
    nnInputParams.symmetry = symmetry;
    nnEval->evaluate(board,hist,nextPla,nnInputParams,buf,skipCache,includeOwnerMap);

    if(print) {
      cout << board << endl;
      cout << endl;
      buf.result->debugPrint(cout,board);
    }

    testAssert(buf.result->whiteWinProb > 0.9 - winrateLenience);
    testAssert(buf.result->whiteLead > 9.0 - leadLenience);
    testAssert(buf.result->whiteLead < 19.0 + leadLenience);
    testAssert(buf.result->whiteScoreMean > 8.0 - scoreLenience);
    testAssert(buf.result->whiteScoreMean < 22.0 + scoreLenience);
  }

  // 16x11 rectangular board. Skip when the evaluator requires the exact (max) NN length, since it is
  // locked to the configured max board size and would throw on a smaller board. This lets the canary
  // be run under requireMaxBoardSize=true to exercise exact-NNLen-only behavior on the 19x19 positions.
  if(!nnEval->getRequireExactNNLen()) {
    string sgfStr = "(;FF[4]GM[1]CA[UTF-8]RU[Japanese]KM[6]SZ[16:11];B[md];W[nh];B[dh];W[cd];B[lh];W[li];B[ki])";
    std::unique_ptr<CompactSgf> sgf = CompactSgf::parse(sgfStr);

    Board board;
    Player nextPla;
    BoardHistory hist;
    Rules initialRules = sgf->getRulesOrFail();
    int turnIdx = 7;
    //Featurize per the model's own declared BoardHistoryModes preferences.
    sgf->setupBoardAndHistAssumeLegal(initialRules, board, nextPla, hist, turnIdx, BoardHistoryModes(nnEval->modelPreferPassAliveUnderSuicideRules(), nnEval->modelPreferExcludeTerritoryAdjacentToAtari()));

    MiscNNInputParams nnInputParams;
    NNResultBuf buf;
    bool skipCache = true;
    bool includeOwnerMap = true;
    nnInputParams.symmetry = symmetry;
    nnEval->evaluate(board,hist,nextPla,nnInputParams,buf,skipCache,includeOwnerMap);

    if(print) {
      cout << board << endl;
      cout << endl;
      buf.result->debugPrint(cout,board);
    }

    testAssert(buf.result->policyProbs[buf.result->getPos(Location::ofString("N3",board),board)] >= 0.80 - policyLenience);
    testAssert(buf.result->whiteWinProb > 0.20 - winrateLenience);
    testAssert(buf.result->whiteWinProb < 0.80 + winrateLenience);
    testAssert(buf.result->whiteNoResultProb < 0.06);
    testAssert(buf.result->whiteLead > -2.5 - leadLenience);
    testAssert(buf.result->whiteLead < 2.5 + leadLenience);
    testAssert(buf.result->whiteScoreMean > -3.5 - scoreLenience);
    testAssert(buf.result->whiteScoreMean < 3.5 + scoreLenience);
  }
}

//Limits for the average, 99th percentile, or maximum of the errors in GpuErrorStats.
//Winrates, policy, shortterm winloss error and ownership are in percent.
struct GpuErrorLimits {
  double winrate;
  double lead;
  double scoreMean;
  double scoreStdev;
  double topPolicy;
  double policyKLDiv;
  double shorttermWinlossError;
  double shorttermScoreError;
  double ownership;

  //Derives the limits for the other metrics from a few of them.
  static constexpr GpuErrorLimits make(double wr, double score, double tpd, double pkld, double ownershipMult) {
    return GpuErrorLimits{wr, score, score, score*0.6, tpd, pkld, wr*1.8, score*0.75, wr*ownershipMult};
  }

  GpuErrorLimits scaled(double f) const {
    return GpuErrorLimits{
      winrate*f, lead*f, scoreMean*f, scoreStdev*f, topPolicy*f, policyKLDiv*f,
      shorttermWinlossError*f, shorttermScoreError*f, ownership*f
    };
  }
};

struct GpuErrorStats {
  std::vector<double> winrateError;
  std::vector<double> leadError;
  std::vector<double> scoreMeanError;
  std::vector<double> scoreStdevError;
  std::vector<double> topPolicyDiff;
  std::vector<double> policyKLDiv;
  std::vector<double> shorttermWinlossErrorError;
  std::vector<double> shorttermScoreErrorError;
  std::vector<double> ownershipError;
  //Signed differences from the perspective of the player to move. Their averages are the errors that search cannot
  //average out over many positions.
  std::vector<double> winrateShift;
  std::vector<double> leadShift;
  void appendStats(
    const std::shared_ptr<NNOutput>& base, const std::shared_ptr<NNOutput>& other, int boardXSize, int boardYSize, Player nextPla
  ) {
    const double plaSign = nextPla == P_WHITE ? 1.0 : -1.0;
    winrateShift.push_back(
      plaSign * 0.5 * ((other->whiteWinProb - other->whiteLossProb) - (base->whiteWinProb - base->whiteLossProb))
    );
    leadShift.push_back(plaSign * (other->whiteLead - base->whiteLead));
    winrateError.push_back(
      std::abs(0.5*(base->whiteWinProb - base->whiteLossProb) - 0.5*(other->whiteWinProb - other->whiteLossProb))
      + std::abs(base->whiteNoResultProb - other->whiteNoResultProb)
    );
    leadError.push_back(std::abs(base->whiteLead - other->whiteLead));
    scoreMeanError.push_back(std::abs(base->whiteScoreMean - other->whiteScoreMean));
    scoreStdevError.push_back(
      std::abs(
        sqrt(std::max(0.0, (double)base->whiteScoreMeanSq - base->whiteScoreMean*base->whiteScoreMean)) -
        sqrt(std::max(0.0, (double)other->whiteScoreMeanSq - other->whiteScoreMean*other->whiteScoreMean))
      )
    );

    int topPolicyIdx = 0;
    double topPolicyProb = -1;
    for(int i = 0; i<NNPos::MAX_NN_POLICY_SIZE; i++) {
      if(base->policyProbs[i] > topPolicyProb) {
        topPolicyIdx = i;
        topPolicyProb = base->policyProbs[i];
      }
    }
    topPolicyDiff.push_back(std::abs(topPolicyProb - other->policyProbs[topPolicyIdx]));

    double klDivSum = 0;
    for(int i = 0; i<NNPos::MAX_NN_POLICY_SIZE; i++) {
      if(base->policyProbs[i] > 1e-30) {
        klDivSum += base->policyProbs[i] * (log(base->policyProbs[i]) - log(other->policyProbs[i]));
      }
    }
    policyKLDiv.push_back(klDivSum);

    //A metric indicating the "typical" error in the winloss value or the score that the net expects, relative to the
    //short-term future MCTS value.

    shorttermWinlossErrorError.push_back(std::abs(base->shorttermWinlossError - other->shorttermWinlossError));
    shorttermScoreErrorError.push_back(std::abs(base->shorttermScoreError - other->shorttermScoreError));

    testAssert(base->whiteOwnerMap != NULL);
    testAssert(other->whiteOwnerMap != NULL);
    testAssert(base->nnXLen == other->nnXLen);
    testAssert(base->nnYLen == other->nnYLen);
    testAssert(boardXSize <= base->nnXLen && boardYSize <= base->nnYLen);
    //Only on-board cells. Off-board ownership is always exactly 0 and would dilute the percentiles.
    for(int y = 0; y<boardYSize; y++) {
      for(int x = 0; x<boardXSize; x++) {
        int pos = NNPos::xyToPos(x,y,base->nnXLen);
        ownershipError.push_back(std::abs(base->whiteOwnerMap[pos] - other->whiteOwnerMap[pos]));
      }
    }
  }

  static double getAverage(const std::vector<double>& vec) {
    double sum = 0;
    for(const double& x: vec)
      sum += x;
    return sum / vec.size();
  }

  double get90Percentile(const std::vector<double>& sortedVec) {
    return sortedVec[(sortedVec.size()-1) * 9 / 10];
  }

  static double get99Percentile(const std::vector<double>& sortedVec) {
    return sortedVec[(sortedVec.size()-1) * 99 / 100];
  }
  static double getMaxPercentile(const std::vector<double>& sortedVec) {
    return sortedVec[sortedVec.size()-1];
  }

  void sortErrors() {
    std::sort(winrateError.begin(),winrateError.end());
    std::sort(leadError.begin(),leadError.end());
    std::sort(scoreMeanError.begin(),scoreMeanError.end());
    std::sort(scoreStdevError.begin(),scoreStdevError.end());
    std::sort(topPolicyDiff.begin(),topPolicyDiff.end());
    std::sort(policyKLDiv.begin(),policyKLDiv.end());
    std::sort(shorttermWinlossErrorError.begin(),shorttermWinlossErrorError.end());
    std::sort(shorttermScoreErrorError.begin(),shorttermScoreErrorError.end());
    std::sort(ownershipError.begin(),ownershipError.end());
  }

  typedef double (*Statistic)(const std::vector<double>& sortedVec);

  // The ratio of the given statistic of each error to its limit.
  std::vector<std::pair<const char*,double>> ratiosVsLimits(Statistic stat, const GpuErrorLimits& limits) {
    sortErrors();
    return {
      {"winrateError", 100*stat(winrateError) / limits.winrate},
      {"leadError", stat(leadError) / limits.lead},
      {"scoreMeanError", stat(scoreMeanError) / limits.scoreMean},
      {"scoreStdevError", stat(scoreStdevError) / limits.scoreStdev},
      {"topPolicyDelta", 100*stat(topPolicyDiff) / limits.topPolicy},
      {"policyKLDiv", stat(policyKLDiv) / limits.policyKLDiv},
      {"stWLErrorError", 100*stat(shorttermWinlossErrorError) / limits.shorttermWinlossError},
      {"stScErrorError", stat(shorttermScoreErrorError) / limits.shorttermScoreError},
      {"ownershipError", 100*stat(ownershipError) / limits.ownership},
    };
  }

  std::pair<const char*,double> worstRatioVsLimits(Statistic stat, const GpuErrorLimits& limits) {
    auto ratios = ratiosVsLimits(stat, limits);
    return *std::max_element(ratios.begin(), ratios.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
  }

  bool isWithinLimits(Statistic stat, const GpuErrorLimits& limits) {
    for(const auto& ratio: ratiosVsLimits(stat, limits)) {
      // Written so that NaN fails.
      if(!(ratio.second <= 1.0))
        return false;
    }
    return true;
  }

  bool checkStats(const GpuErrorLimits& limits99, const GpuErrorLimits& limitsMax) {
    return isWithinLimits(get99Percentile, limits99) && isWithinLimits(getMaxPercentile, limitsMax);
  }

  bool checkAverages(const GpuErrorLimits& limitsAvg, double wrShiftLimit, double leadShiftLimit) {
    return isWithinLimits(getAverage, limitsAvg) &&
      std::abs(100*getAverage(winrateShift)) <= wrShiftLimit && std::abs(getAverage(leadShift)) <= leadShiftLimit;
  }

  void reportAverageMargins(
    const string& name, Logger& logger, const GpuErrorLimits& limitsAvg, double wrShiftLimit, double leadShiftLimit
  ) {
    const auto worst = worstRatioVsLimits(getAverage, limitsAvg);
    logger.write(
      name + " averages: " +
      Global::strprintf(
        "%.3gx of limit (%s), %.3gx of limit (winrate shift), %.3gx of limit (lead shift)",
        worst.second, worst.first,
        std::abs(100*getAverage(winrateShift)) / wrShiftLimit, std::abs(getAverage(leadShift)) / leadShiftLimit)
    );
  }

  void reportClosestMargin(
    const string& name, Logger& logger,
    const GpuErrorLimits& limits99, const GpuErrorLimits& limitsMax
  ) {
    auto rpad = [](const string& s, int n) {
      if(s.size() < n)
        return s + std::string(n - s.size(),' ');
      return s;
    };
    const auto worst99 = worstRatioVsLimits(get99Percentile, limits99);
    const auto worstMax = worstRatioVsLimits(getMaxPercentile, limitsMax);
    logger.write(
      rpad(name + " closest margin: ", 60) +
      Global::strprintf(
        " %.3gx of limit (%s 99%%), %.3gx of limit (%s max)",
        worst99.second, worst99.first, worstMax.second, worstMax.first)
    );
  }


  void reportStats(const string& name, Logger& logger) {
    sortErrors();
    auto rpad = [](const string& s, int n) {
      if(s.size() < n)
        return s + std::string(n - s.size(),' ');
      return s;
    };

    logger.write(
      rpad(name + " winrateError:   ", 60) +
      Global::strprintf(
        " %7.5f%%  %7.5f%%  %7.5f%%  %7.5f%%",
        100*getAverage(winrateError), 100*get90Percentile(winrateError), 100*get99Percentile(winrateError), 100*getMaxPercentile(winrateError)
      )
    );
    logger.write(
      rpad(name + " leadError:      ", 60) +
      Global::strprintf(
        " %7.5f   %7.5f   %7.5f   %7.5f",
        getAverage(leadError), get90Percentile(leadError), get99Percentile(leadError), getMaxPercentile(leadError))
    );
    logger.write(
      rpad(name + " scoreMeanError: ", 60) +
      Global::strprintf(
        " %7.5f   %7.5f   %7.5f   %7.5f",
        getAverage(scoreMeanError), get90Percentile(scoreMeanError), get99Percentile(scoreMeanError), getMaxPercentile(scoreMeanError))
    );
    logger.write(
      rpad(name + " scoreStdevError:", 60) +
      Global::strprintf(
        " %7.5f   %7.5f   %7.5f   %7.5f",
        getAverage(scoreStdevError), get90Percentile(scoreStdevError), get99Percentile(scoreStdevError), getMaxPercentile(scoreStdevError))
    );
    logger.write(
      rpad(name + " topPolicyDelta: ", 60) +
      Global::strprintf(
        " %7.5f%%  %7.5f%%  %7.5f%%  %7.5f%%",
        100*getAverage(topPolicyDiff), 100*get90Percentile(topPolicyDiff), 100*get99Percentile(topPolicyDiff), 100*getMaxPercentile(topPolicyDiff))
    );
    logger.write(
      rpad(name + " policyKLDiv:    ", 60) +
      Global::strprintf(
        " %8.6f  %8.6f  %8.6f  %8.6f",
        getAverage(policyKLDiv), get90Percentile(policyKLDiv), get99Percentile(policyKLDiv), getMaxPercentile(policyKLDiv))
    );
    logger.write(
      rpad(name + " stWLErrorError:", 60) +
      Global::strprintf(
        " %7.5fc  %7.5fc  %7.5fc  %7.5fc",
        100*getAverage(shorttermWinlossErrorError), 100*get90Percentile(shorttermWinlossErrorError), 100*get99Percentile(shorttermWinlossErrorError), 100*getMaxPercentile(shorttermWinlossErrorError))
    );
    logger.write(
      rpad(name + " stScErrorError:", 60) +
      Global::strprintf(
        " %7.5f   %7.5f   %7.5f   %7.5f",
        getAverage(shorttermScoreErrorError), get90Percentile(shorttermScoreErrorError), get99Percentile(shorttermScoreErrorError), getMaxPercentile(shorttermScoreErrorError))
    );
    logger.write(
      rpad(name + " ownershipError:", 60) +
      Global::strprintf(
        " %7.5fc  %7.5fc  %7.5fc  %7.5fc",
        100*getAverage(ownershipError), 100*get90Percentile(ownershipError), 100*get99Percentile(ownershipError), 100*getMaxPercentile(ownershipError))
    );
    logger.write(
      rpad(name + " average shift for the player to move:", 60) +
      Global::strprintf(" winrate %+.5f%%  lead %+.5f", 100*getAverage(winrateShift), getAverage(leadShift))
    );
  }
};

static std::string nnOutputToJson(const std::shared_ptr<NNOutput>& nnOutput) {
  json ret;
  ret["nnHash"] = nnOutput->nnHash.toString();
  ret["whiteWinProb"] = nnOutput->whiteWinProb;
  ret["whiteLossProb"] = nnOutput->whiteLossProb;
  ret["whiteNoResultProb"] = nnOutput->whiteNoResultProb;
  ret["whiteScoreMean"] = nnOutput->whiteScoreMean;
  ret["whiteScoreMeanSq"] = nnOutput->whiteScoreMeanSq;
  ret["whiteLead"] = nnOutput->whiteLead;
  ret["varTimeLeft"] = nnOutput->varTimeLeft;
  ret["shorttermWinlossError"] = nnOutput->shorttermWinlossError;
  ret["shorttermScoreError"] = nnOutput->shorttermScoreError;
  ret["policyProbs"] = std::vector<float>(&(nnOutput->policyProbs[0]), &(nnOutput->policyProbs[0]) + NNPos::MAX_NN_POLICY_SIZE);
  ret["policyOptimismUsed"] = nnOutput->policyOptimismUsed;
  ret["nnXLen"] = nnOutput->nnXLen;
  ret["nnYLen"] = nnOutput->nnYLen;
  testAssert(nnOutput->whiteOwnerMap != NULL);
  ret["whiteOwnerMap"] = std::vector<float>(nnOutput->whiteOwnerMap, nnOutput->whiteOwnerMap + nnOutput->nnXLen*nnOutput->nnYLen);
  return std::string(ret.dump());
}

static std::shared_ptr<NNOutput> nnOutputOfJson(const std::string& s) {
  std::shared_ptr<NNOutput> nnOutput = std::make_shared<NNOutput>();
  json input = json::parse(s);
  nnOutput->nnHash = Hash128::ofString(input["nnHash"].get<string>());
  nnOutput->whiteWinProb = input["whiteWinProb"].get<float>();
  nnOutput->whiteLossProb = input["whiteLossProb"].get<float>();
  nnOutput->whiteNoResultProb = input["whiteNoResultProb"].get<float>();
  nnOutput->whiteScoreMean = input["whiteScoreMean"].get<float>();
  nnOutput->whiteScoreMeanSq = input["whiteScoreMeanSq"].get<float>();
  nnOutput->whiteLead = input["whiteLead"].get<float>();
  nnOutput->varTimeLeft = input["varTimeLeft"].get<float>();
  nnOutput->shorttermWinlossError = input["shorttermWinlossError"].get<float>();
  nnOutput->shorttermScoreError = input["shorttermScoreError"].get<float>();
  std::vector<float> policyProbs = input["policyProbs"].get<std::vector<float>>();
  testAssert(policyProbs.size() == NNPos::MAX_NN_POLICY_SIZE);
  std::copy(policyProbs.begin(),policyProbs.end(),nnOutput->policyProbs);
  nnOutput->policyOptimismUsed = input["policyOptimismUsed"].get<float>();
  nnOutput->nnXLen = input["nnXLen"].get<int>();
  nnOutput->nnYLen = input["nnYLen"].get<int>();
  testAssert(nnOutput->nnXLen >= 2 && nnOutput->nnXLen <= NNPos::MAX_BOARD_LEN);
  testAssert(nnOutput->nnYLen >= 2 && nnOutput->nnYLen <= NNPos::MAX_BOARD_LEN);
  std::vector<float> whiteOwnerMap = input["whiteOwnerMap"].get<std::vector<float>>();
  testAssert(whiteOwnerMap.size() == nnOutput->nnXLen*nnOutput->nnYLen);
  nnOutput->whiteOwnerMap = new float[nnOutput->nnXLen*nnOutput->nnYLen];
  std::copy(whiteOwnerMap.begin(),whiteOwnerMap.end(),nnOutput->whiteOwnerMap);
  nnOutput->noisedPolicyProbs = nullptr;
  return nnOutput;
}

static void saveReferenceValuesToFile(const std::vector<std::shared_ptr<NNOutput>>& referenceValues, const string& referenceFileName, Logger& logger, bool verbose) {
  testAssert(referenceFileName != "");
  std::ofstream outFile;
  FileUtils::open(outFile,referenceFileName);
  if(!outFile)
    throw StringError("Unable to save reference values to: " + referenceFileName);

  for(const std::shared_ptr<NNOutput>& nnOutput : referenceValues) {
    testAssert(nnOutput != nullptr);
    outFile << nnOutputToJson(nnOutput) << "\n";
  }
  if(verbose)
    logger.write("Saved reference values for " + Global::uint64ToString((uint64_t)referenceValues.size()) + " positions to: " + referenceFileName);

  outFile.close();
}

static void loadReferenceValuesFromFile(std::vector<std::shared_ptr<NNOutput>>& referenceValues, const string& referenceFileName, Logger& logger, bool verbose) {
  testAssert(referenceFileName != "");
  referenceValues.clear();
  std::vector<std::string> lines;
  if(Global::isSuffix(referenceFileName,".gz")) {
    std::string contents;
    FileUtils::uncompressAndLoadFileIntoString(referenceFileName, "", contents);
    lines = Global::split(contents,'\n');
  }
  else
    lines = FileUtils::readFileLines(referenceFileName,'\n');

  for(const string& line: lines) {
    if(Global::trim(line) != "") {
      referenceValues.push_back(nnOutputOfJson(line));
    }
  }
  if(verbose)
    logger.write("Loaded reference values for " + Global::uint64ToString((uint64_t)referenceValues.size()) + " positions from: " + referenceFileName);
}

//Limits for runBackendErrorTest.
//For FP32, the 99% score limit is looser than max/4 would give: leadError/scoreMeanError run a touch noisier on some
//backends on rectangle boards. On NVIDIA Ampere and newer, "fp32" in the CUDA and TensorRT backends and ONNX's CUDA and
//TensorRT providers uses TF32 unless NVIDIA_TF32_OVERRIDE=0 is set, and its errors use a large part of these limits.
//The ownership multiplier is larger for the maximum since ownership maxes over more stuff.
static constexpr GpuErrorLimits FP32_LIMITS_99 = GpuErrorLimits::make(0.45, 0.34, 0.45, 0.0006, 2.0);
static constexpr GpuErrorLimits FP32_LIMITS_MAX = GpuErrorLimits::make(1.35, 0.90, 1.35, 0.0012, 4.0);
static constexpr GpuErrorLimits FP16_LIMITS_99 = GpuErrorLimits::make(2.0, 1.00, 2.50, 0.0020, 2.0);
static constexpr GpuErrorLimits FP16_LIMITS_MAX = GpuErrorLimits::make(5.0, 3.00, 6.00, 0.0040, 4.0);
//INT8 has larger errors than FP16. Its largest errors vary a lot between similar nets and between GPUs, so the limits
//for the 99th percentile and maximum are loose, and only catch severe problems. The average errors vary much less, so
//they have tighter limits, as does the average shift of the winrate and lead for the player to move.
//                                                  wr    lead  mean  stdev policy KL      stWL  stSc  own
static constexpr GpuErrorLimits INT8_LIMITS_AVG = { 1.5,  0.3,  0.3,  0.1,  1.0, 0.0015,  0.8, 0.07,  0.7};
static constexpr GpuErrorLimits INT8_LIMITS_99 =  { 7.0,  8.0,  8.0,  1.4,  7.0, 0.0150,  5.2, 2.7,   5.0};
static constexpr GpuErrorLimits INT8_LIMITS_MAX = {25.0, 15.0, 15.0,  6.3, 30.0, 0.1300, 35.0, 3.7,  45.0};
static constexpr double INT8_WINRATE_SHIFT_LIMIT = 0.75;
static constexpr double INT8_LEAD_SHIFT_LIMIT = 0.15;

bool Tests::runBackendErrorTest(
  NNEvaluator* nnEval,
  NNEvaluator* nnEval32,
  Logger& logger,
  const string& boardSizeDataset,
  int maxBatchSizeCap,
  bool verbose,
  bool quickTest,
  double policyOptimismForTest,
  double pdaForTest,
  double nnPolicyTemperatureForTest,
  bool& fp32BatchSuccessBuf,
  const string& referenceFileName,
  bool saveReference,
  const string& positionsFileName,
  double fp32ToleranceFactor,
  double fp16ToleranceFactor
) {

  int maxBatchSize = nnEval->getMaxBatchSize();
  if(maxBatchSize != nnEval32->getMaxBatchSize())
    throw StringError("Inconsistent max batch size for fp16 test");
  if(maxBatchSizeCap > 0)
    maxBatchSize = std::min(maxBatchSize,maxBatchSizeCap);
  if(maxBatchSize <= 0)
    throw StringError("Invalid max batch size for fp16 test");

  Rand filterRand("Tests::runFP16Test filter rand");
  auto loadHists = [&](const std::vector<string>& sgfStrs) {
    std::vector<BoardHistory> hists;
    for(const string& sgfStr: sgfStrs) {
      std::unique_ptr<Sgf> sgf = Sgf::parse(sgfStr);
      std::set<Hash128> uniqueHashes;
      const bool hashComments = false;
      const bool hashParent = false;
      const bool flipIfPassOrWFirst = false;
      const bool allowGameOver = false;
      sgf->iterAllUniquePositions(
        uniqueHashes,
        hashComments,
        hashParent,
        flipIfPassOrWFirst,
        allowGameOver,
        NULL,
        [&](const Sgf::PositionSample& sample, const BoardHistory& hist, const string& comments) {
          (void)sample;
          (void)comments;
          if(!quickTest || filterRand.nextBool(0.3))
            hists.push_back(hist);
        }
      );
    }
    return hists;
  };

  auto loadPositionsFile = [&]() {
    std::vector<BoardHistory> hists;
    const int nnXLen = nnEval->getNNXLen();
    const int nnYLen = nnEval->getNNYLen();
    int numSkipped = 0;
    std::vector<string> lines = FileUtils::readFileLines(positionsFileName,'\n');
    for(size_t i = 0; i<lines.size(); i++) {
      if(Global::trim(lines[i]) == "")
        continue;
      const string where = positionsFileName + " line " + Global::uint64ToString((uint64_t)(i+1));
      Sgf::PositionSample sample = Sgf::PositionSample::ofJsonLine(lines[i]);
      if(sample.board.x_size > nnXLen || sample.board.y_size > nnYLen) {
        numSkipped++;
        continue;
      }
      Rules rules;
      if(sample.rules == "" || !Rules::tryParseRules(sample.rules,rules))
        throw StringError(where + ": missing or invalid rules");
      BoardHistory hist;
      Player nextPla;
      if(!sample.tryGetCurrentBoardHistory(rules,nextPla,hist,BoardHistoryModes()))
        throw StringError(where + ": illegal move or invalid encore phase");
      hists.push_back(hist);
    }
    if(verbose)
      logger.write(
        "Loaded " + Global::uint64ToString((uint64_t)hists.size()) + " positions from " + positionsFileName +
        ", skipped " + Global::intToString(numSkipped) + " on boards larger than the neural net size"
      );
    return hists;
  };

  std::vector<BoardHistory> hists;
  if(positionsFileName != "") {
    if(quickTest)
      throw StringError("Quick test is not supported with a positions file");
    hists = loadPositionsFile();
  }
  else if(boardSizeDataset == "9")
    hists = loadHists(TestCommon::getMultiGameSize9Data());
  else if(boardSizeDataset == "13")
    hists = loadHists(TestCommon::getMultiGameSize13Data());
  else if(boardSizeDataset == "19")
    hists = loadHists(TestCommon::getMultiGameSize19Data());
  else if(boardSizeDataset == "10x14")
    hists = loadHists(TestCommon::getMultiGameSize10x14Data());
  else if(boardSizeDataset == "rectangle")
    hists = loadHists(TestCommon::getMultiGameRectangleData());
  else
    throw StringError("Unknown dataset to test gpu error on: " + boardSizeDataset);

  // DEBUG (kept commented out): KATAGO_TEST_ONLY_POS=<index> restricts the test to a single position and
  // forces batch size 1 (no batched runs), so per-layer activation dumps (see the TRT backend's
  // maybeDumpDebugActivations) come from exactly one fp32 and one fp16 eval. Used with KATAGO_TEST_PER_POS
  // below to localize the trunk-tip RMSNorm FP16 overflow. Uncomment to re-enable (needs <cstdlib>).
  // {
  //   const char* onlyPosStr = std::getenv("KATAGO_TEST_ONLY_POS");
  //   if(onlyPosStr != nullptr) {
  //     size_t idx = (size_t)std::atoi(onlyPosStr);
  //     if(idx >= hists.size())
  //       throw StringError("KATAGO_TEST_ONLY_POS out of range");
  //     BoardHistory only = hists[idx];
  //     hists.clear();
  //     hists.push_back(only);
  //     maxBatchSize = 1;
  //     logger.write("DEBUG: restricted to single position index " + Global::uint64ToString((uint64_t)idx));
  //   }
  // }

  auto evalBoard = [&](NNEvaluator* nnE, const BoardHistory& hist) {
    const Board& board = hist.getRecentBoard(0);
    MiscNNInputParams nnInputParams;
    nnInputParams.symmetry = (int)(BoardHistory::getSituationRulesAndKoHash(board,hist,hist.presumedNextMovePla,0.5).hash0 & 7);
    nnInputParams.policyOptimism = policyOptimismForTest;
    nnInputParams.playoutDoublingAdvantage = pdaForTest;
    nnInputParams.nnPolicyTemperature = (float)nnPolicyTemperatureForTest;
    //Featurize per the model's own declared BoardHistoryModes preferences.
    nnInputParams.passAliveSuicideRulesOverride = nnE->modelPreferPassAliveUnderSuicideRules() ? 1 : 0;
    nnInputParams.excludeTerritoryAdjAtariOverride = nnE->modelPreferExcludeTerritoryAdjacentToAtari() ? 1 : 0;

    NNResultBuf buf;
    bool skipCache = true;
    bool includeOwnerMap = true;
    SGFMetadata sgfMeta = SGFMetadata::getProfile("preaz_5k");
    nnE->evaluate(board,hist,hist.presumedNextMovePla,&sgfMeta,nnInputParams,buf,skipCache,includeOwnerMap);
    return buf.result;
  };

  std::vector<std::shared_ptr<NNOutput>> referenceValues;
  bool loadedReferenceValuesFromFile = false;
  if(referenceFileName != "" && !saveReference) {
    loadReferenceValuesFromFile(referenceValues, referenceFileName, logger, verbose);
    loadedReferenceValuesFromFile = true;
    // Check that the reference file matches this run before spending time on all the evaluations.
    if(referenceValues.size() != hists.size())
      throw StringError(
        "Reference file " + referenceFileName + " has " + Global::uint64ToString(referenceValues.size()) +
        " positions but this run has " + Global::uint64ToString(hists.size()) +
        ", probably made with a different dataset or -quick setting");
    for(const std::shared_ptr<NNOutput>& ref: referenceValues) {
      if(ref->nnXLen != nnEval->getNNXLen() || ref->nnYLen != nnEval->getNNYLen())
        throw StringError(
          "Reference file " + referenceFileName + " was made with neural net size " +
          Global::intToString(ref->nnXLen) + "x" + Global::intToString(ref->nnYLen) + " but this run uses " +
          Global::intToString(nnEval->getNNXLen()) + "x" + Global::intToString(nnEval->getNNYLen()));
    }
  }

  std::vector<std::shared_ptr<NNOutput>> fp32;
  std::vector<std::shared_ptr<NNOutput>> fp32Batched(hists.size());
  std::vector<std::shared_ptr<NNOutput>> current;
  std::vector<std::shared_ptr<NNOutput>> currentBatched(hists.size());

  if(verbose)
    logger.write("Beginning evaluations! These may take a long time on pure CPU, or on a weak GPU, but on a decent GPU shouldn't take too long.");

  //Evaluate every position one at a time (batch size 1), then again from maxBatchSize threads so
  //that the evaluations get batched together.
  auto runUnbatchedAndBatched = [&](
    NNEvaluator* nnE,
    const string& verboseLabel,
    std::vector<std::shared_ptr<NNOutput>>& unbatched,
    std::vector<std::shared_ptr<NNOutput>>& batched,
    uint64_t seed
  ) {
    if(verbose)
      logger.write("Running evaluations " + verboseLabel);
    unbatched.resize(hists.size());
    for(size_t i = 0; i<hists.size(); i++)
      unbatched[i] = evalBoard(nnE,hists[i]);

    if(maxBatchSize <= 1) {
      batched = unbatched;
      return;
    }
    if(verbose)
      logger.write("Running batched evaluations " + verboseLabel);
    std::vector<std::exception_ptr> exceptions(maxBatchSize,nullptr);
    auto runThread = [&](int threadIdx) {
      try {
        for(size_t i = threadIdx; i<hists.size(); i += maxBatchSize)
          batched[i] = evalBoard(nnE,hists[i]);
      }
      catch(...) {
        exceptions[threadIdx] = std::current_exception();
      }
    };
    Rand rand(seed);
    std::vector<uint32_t> permutation(maxBatchSize);
    rand.fillShuffledUIntRange(maxBatchSize, permutation.data());
    vector<std::thread> threads;
    threads.reserve(maxBatchSize);
    for(int i = 0; i<maxBatchSize; i++)
      threads.emplace_back(runThread,permutation[i]);
    for(int i = 0; i<maxBatchSize; i++)
      threads[i].join();
    for(const std::exception_ptr& e: exceptions) {
      if(e != nullptr)
        std::rethrow_exception(e);
    }
  };

  //When the backend has no separate fp32 evaluator, the "fp32" pass is the current config itself.
  const string refEvalDesc = (nnEval32 != nnEval) ? "fp32" : "current cfg";

  Rand seedRand;
  const uint64_t fp32Seed = seedRand.nextUInt64();
  const uint64_t currentSeed = seedRand.nextUInt64();
  if(nnEval32 == nnEval) {
    runUnbatchedAndBatched(nnEval32,"using current config",fp32,fp32Batched,fp32Seed);
  }
  else {
    //The two configurations are separate evaluators, so running them concurrently still leaves each
    //one seeing only batch-1 requests during its unbatched pass. The test's wall time is mostly spent
    //waiting on serial batch-1 evaluations, so this shortens it, especially when other work such as
    //selfplay games shares the GPU.
    std::exception_ptr fp32Exception = nullptr;
    std::thread fp32Thread([&]() {
      try {
        runUnbatchedAndBatched(nnEval32,"in fp32",fp32,fp32Batched,fp32Seed);
      }
      catch(...) {
        fp32Exception = std::current_exception();
      }
    });
    std::exception_ptr currentException = nullptr;
    try {
      runUnbatchedAndBatched(nnEval,"using current config",current,currentBatched,currentSeed);
    }
    catch(...) {
      currentException = std::current_exception();
    }
    fp32Thread.join();
    if(fp32Exception != nullptr)
      std::rethrow_exception(fp32Exception);
    if(currentException != nullptr)
      std::rethrow_exception(currentException);
  }

  if(loadedReferenceValuesFromFile) {
    if(referenceValues.size() != fp32.size())
      throw StringError(
        "Number of reference values loaded from file does not match number of positions "
        + Global::uint64ToString(referenceValues.size()) + " " + Global::uint64ToString(fp32.size()));
    //The hash of the neural net inputs catches reference values that are for different positions or a different
    //featurization. Only checked for positions files, since the reference files for the built-in datasets are not
    //kept in the repo and may predate changes to how the hash is computed.
    if(positionsFileName != "") {
      for(size_t i = 0; i<referenceValues.size(); i++) {
        if(referenceValues[i]->nnHash != fp32[i]->nnHash)
          throw StringError(
            "Reference value " + Global::uint64ToString((uint64_t)i) + " in " + referenceFileName +
            " is for different neural net inputs than position " + Global::uint64ToString((uint64_t)i) +
            " of " + positionsFileName + ", the reference file may need to be regenerated");
      }
    }
  }
  else {
    logger.write("Using unbatched " + refEvalDesc + " as the reference values");
    referenceValues = fp32;
  }

  if(verbose) {
    logger.write("Computed stats on " + Global::uint64ToString((uint64_t)referenceValues.size()) + " positions");
    logger.write("Reporting the average, 90%, 99%, and max abs error between the following configurations: ");
  }

  // DEBUG (kept commented out): KATAGO_TEST_PER_POS prints per-position fp16-vs-reference winrate error to
  // find the worst position to isolate via KATAGO_TEST_ONLY_POS above. Uncomment to re-enable (needs <cmath>).
  // if(std::getenv("KATAGO_TEST_PER_POS") != nullptr && nnEval32 != nnEval && current.size() == referenceValues.size()) {
  //   for(size_t i = 0; i < referenceValues.size(); i++) {
  //     double we = std::fabs((double)current[i]->whiteWinProb - (double)referenceValues[i]->whiteWinProb)
  //               + std::fabs((double)current[i]->whiteLossProb - (double)referenceValues[i]->whiteLossProb);
  //     logger.write("PERPOS " + Global::uint64ToString((uint64_t)i) + " winrateErr " + Global::doubleToString(we));
  //   }
  // }

  auto computeStats = [&](const string& name, const std::vector<std::shared_ptr<NNOutput>>& candidateValues, GpuErrorStats& stats) {
    for(size_t i = 0; i<referenceValues.size(); i++) {
      const Board& board = hists[i].getRecentBoard(0);
      stats.appendStats(referenceValues[i], candidateValues[i], board.x_size, board.y_size, hists[i].presumedNextMovePla);
    }
    if(verbose)
      stats.reportStats(name, logger);
  };

  //Without a reference file, the first comparison below is the reference against itself and is zero by
  //construction, and the second only measures batched vs unbatched consistency.
  const string fp32Label = loadedReferenceValuesFromFile ?
    (refEvalDesc + " error vs reference file") : (refEvalDesc + " vs itself, no external reference");
  const string batchedFp32Label = loadedReferenceValuesFromFile ?
    ("batched " + refEvalDesc + " error vs reference file") : ("batched vs unbatched " + refEvalDesc);

  fp32BatchSuccessBuf = true;
  bool success = true;

  auto checkFp32 = [&](const string& name, const std::vector<std::shared_ptr<NNOutput>>& values) {
    GpuErrorStats stats;
    computeStats(name, values, stats);
    const GpuErrorLimits limits99 = FP32_LIMITS_99.scaled(fp32ToleranceFactor);
    const GpuErrorLimits limitsMax = FP32_LIMITS_MAX.scaled(fp32ToleranceFactor);
    fp32BatchSuccessBuf = fp32BatchSuccessBuf && stats.checkStats(limits99, limitsMax);
    if(verbose)
      stats.reportClosestMargin(name, logger, limits99, limitsMax);
  };
  checkFp32(fp32Label, fp32);
  checkFp32(batchedFp32Label, fp32Batched);

  if(nnEval32 != nnEval) {
    const bool usingInt8 = nnEval->isAnyThreadUsingInt8();
    const GpuErrorLimits limits99 = (usingInt8 ? INT8_LIMITS_99 : FP16_LIMITS_99).scaled(fp16ToleranceFactor);
    const GpuErrorLimits limitsMax = (usingInt8 ? INT8_LIMITS_MAX : FP16_LIMITS_MAX).scaled(fp16ToleranceFactor);
    if(verbose && usingInt8)
      logger.write("Using the error limits for INT8");
    auto checkCurrent = [&](const string& name, const std::vector<std::shared_ptr<NNOutput>>& values) {
      GpuErrorStats stats;
      computeStats(name, values, stats);
      success = success && stats.checkStats(limits99, limitsMax);
      if(verbose)
        stats.reportClosestMargin(name, logger, limits99, limitsMax);
      if(usingInt8) {
        const GpuErrorLimits limitsAvg = INT8_LIMITS_AVG.scaled(fp16ToleranceFactor);
        const double wrShift = INT8_WINRATE_SHIFT_LIMIT * fp16ToleranceFactor;
        const double leadShift = INT8_LEAD_SHIFT_LIMIT * fp16ToleranceFactor;
        success = success && stats.checkAverages(limitsAvg, wrShift, leadShift);
        if(verbose)
          stats.reportAverageMargins(name, logger, limitsAvg, wrShift, leadShift);
      }
    };
    checkCurrent("current cfg error vs reference", current);
    checkCurrent("batched current cfg error vs reference", currentBatched);
  }

  if(referenceFileName != "" && saveReference)
    saveReferenceValuesToFile(referenceValues, referenceFileName, logger, verbose);

  return success && fp32BatchSuccessBuf;

}
