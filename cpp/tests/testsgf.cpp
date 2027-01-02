#include "../tests/tests.h"

#include <algorithm>
#include <iterator>

#include "../dataio/sgf.h"
#include "../search/asyncbot.h"

using namespace std;
using namespace TestCommon;

void Tests::runSgfTests() {
  cout << "Running sgf tests" << endl;
  ostringstream out;

  auto parseAndPrintSgfLinear = [&out](const string& sgfStr) {
    std::unique_ptr<CompactSgf> sgf = CompactSgf::parse(sgfStr);

    out << "xSize " << sgf->xSize << endl;
    out << "ySize " << sgf->ySize << endl;
    out << "depth " << sgf->depth << endl;
    out << "komi " << sgf->getRulesOrFailAllowUnspecified(Rules()).komi << endl;

    Board board;
    BoardHistory hist;
    Rules rules;
    Player pla;
    rules = sgf->getRulesOrFailAllowUnspecified(rules);
    sgf->setupInitialBoardAndHist(rules,board,pla,hist,BoardHistoryModes(false,false),false);

    out << "placements" << endl;
    for(int i = 0; i < sgf->placements.size(); i++) {
      Move move = sgf->placements[i];
      out << PlayerIO::colorToChar(move.pla) << " " << Location::toString(move.loc,board) << endl;
    }
    out << "moves" << endl;
    for(int i = 0; i < sgf->moves.size(); i++) {
      Move move = sgf->moves[i];
      out << PlayerIO::colorToChar(move.pla) << " " << Location::toString(move.loc,board) << endl;
    }

    out << "Initial board hist " << endl;
    out << "pla " << PlayerIO::playerToString(pla) << endl;
    hist.printDebugInfo(out,board);

    sgf->setupBoardAndHistAssumeLegal(rules,board,pla,hist,sgf->moves.size(),BoardHistoryModes(false,false));
    out << "Final board hist " << endl;
    out << "pla " << PlayerIO::playerToString(pla) << endl;
    hist.printDebugInfo(out,board);

    {
      //Test SGF writing roundtrip.
      //This is not exactly holding if there is pass for ko, but should be good in all other cases
      ostringstream out2;
      WriteSgf::writeSgf(out2,"foo","bar",hist,NULL,false,false);
      std::unique_ptr<CompactSgf> sgf2 = CompactSgf::parse(out2.str());
      Board board2;
      BoardHistory hist2;
      Rules rules2;
      Player pla2;
      rules2 = sgf2->getRulesOrFail();
      sgf->setupBoardAndHistAssumeLegal(rules2,board2,pla2,hist2,sgf2->moves.size(),BoardHistoryModes(false,false));
      testAssert(rules2 == rules);
      testAssert(board2.pos_hash == board.pos_hash);
      testAssert(hist2.moveHistory.size() == hist.moveHistory.size());
    }
  };

  auto parseAndPrintSgf = [&out](const string& sgfStr) {
    std::unique_ptr<Sgf> sgf = Sgf::parse(sgfStr);

    // Print SGF metadata
    XYSize xySize = sgf->getXYSize();
    out << "xSize " << xySize.x << endl;
    out << "ySize " << xySize.y << endl;

    out << "komi " << sgf->getKomiOrDefault(NAN) << endl;
    out << "hasRules " << Global::boolToString(sgf->hasRules()) << endl;
    out << "rules ";
    try {
      out << sgf->getRulesOrFail().toString() << endl;
    }
    catch(...) {
      out << "not found" << endl;
    }

    out << "handicapValue " << sgf->getHandicapValue() << endl;
    out << "sgfWinner " << PlayerIO::playerToString(sgf->getSgfWinner()) << endl;
    out << "firstPlayerColor " << PlayerIO::colorToChar(sgf->getFirstPlayerColor()) << endl;

    out << "black rank " << sgf->getRank(P_BLACK) << endl;
    out << "white rank " << sgf->getRank(P_WHITE) << endl;
    out << "black name " << sgf->getPlayerName(P_BLACK) << endl;
    out << "white name " << sgf->getPlayerName(P_WHITE) << endl;

    out << "hasRootProperty(GN) " << Global::boolToString(sgf->hasRootProperty("GN")) << endl;
    out << "root property (GN) " << sgf->getRootPropertyWithDefault("GN", "") << endl;
    out << "hasRootProperty(SZ) " << Global::boolToString(sgf->hasRootProperty("SZ")) << endl;
    out << "root property (SZ) " << sgf->getRootPropertyWithDefault("SZ", "") << endl;

    if(sgf->hasRootProperty("AW")) {
      std::vector<std::string> props = sgf->getRootProperties("AW");
      out << "getRootProperties(AW) size=" << props.size();
      for(const std::string& prop : props) {
        out << " [" << prop << "]";
      }
    }
    out << endl;
    if(sgf->hasRootProperty("AB")) {
      std::vector<std::string> props = sgf->getRootProperties("AB");
      out << "getRootProperties(AB) size=" << props.size();
      for(const std::string& prop : props) {
        out << " [" << prop << "]";
      }
      out << endl;
    }

    std::vector<Move> placements;
    sgf->getPlacements(placements, xySize.x, xySize.y);
    out << "placements " << placements.size() << endl;
    for(const Move& move: placements) {
      out << PlayerIO::playerToString(move.pla) << " " << Location::toString(move.loc, xySize.x, xySize.y) << " ";
    }
    out << endl;

    std::vector<Move> moves;
    sgf->getMoves(moves, xySize.x, xySize.y);
    out << "moves " << moves.size() << endl;
    for(const Move& move: moves) {
      out << PlayerIO::playerToString(move.pla) << " " << Location::toString(move.loc, xySize.x, xySize.y) << " ";
    }
    out << endl;

    out << "depth " << sgf->depth() << endl;
    out << "nodeCount " << sgf->nodeCount() << endl;
    out << "branchCount " << sgf->branchCount() << endl;

    std::set<Hash128> uniqueHashes;
    sgf->iterAllUniquePositions(
      uniqueHashes,
      true,
      false,
      false,
      false,
      NULL,
      [&out](const Sgf::PositionSample& sample, const BoardHistory& hist, const std::string& comments) {
        out << sample.board.pos_hash << endl;
        out << "Comments: " << comments << endl;
        Board::printBoard(out, hist.getRecentBoard(0), Board::NULL_LOC, &(hist.moveHistory));
      }
    );
  };

  //============================================================================
  {
    const char* name = "Basic Sgf parse test";
    string sgfStr = "(;GM[1]FF[4]CA[UTF-8]AP[CGoban:3]ST[2]RU[Tromp-Taylor]SZ[19]KM[5.00]PW[White]PB[Black]AB[dd][pd][dp][pp]PL[W];W[qf];W[md];B[pf];W[pg];B[of];W[];B[tt])";
    parseAndPrintSgfLinear(sgfStr);
    string expected = R"%%(
xSize 19
ySize 19
depth 8
komi 5
placements
X D16
X Q16
X D4
X Q4
moves
O R14
O N16
X Q14
O Q13
X P14
O pass
X pass
Initial board hist
pla White
HASH: 0483785A1D3D994549631CC1DE3E1CCE
   A B C D E F G H J K L M N O P Q R S T
19 . . . . . . . . . . . . . . . . . . .
18 . . . . . . . . . . . . . . . . . . .
17 . . . . . . . . . . . . . . . . . . .
16 . . . X . . . . . . . . . . . X . . .
15 . . . . . . . . . . . . . . . . . . .
14 . . . . . . . . . . . . . . . . . . .
13 . . . . . . . . . . . . . . . . . . .
12 . . . . . . . . . . . . . . . . . . .
11 . . . . . . . . . . . . . . . . . . .
10 . . . . . . . . . . . . . . . . . . .
 9 . . . . . . . . . . . . . . . . . . .
 8 . . . . . . . . . . . . . . . . . . .
 7 . . . . . . . . . . . . . . . . . . .
 6 . . . . . . . . . . . . . . . . . . .
 5 . . . . . . . . . . . . . . . . . . .
 4 . . . X . . . . . . . . . . . X . . .
 3 . . . . . . . . . . . . . . . . . . .
 2 . . . . . . . . . . . . . . . . . . .
 1 . . . . . . . . . . . . . . . . . . .


Initial pla White
Encore phase 0
Turns this phase 0
Approx valid turns this phase 0
Approx consec valid turns this game 0
Rules koPOSITIONALscoreAREAtaxNONEsui1komi5
Ko recap block hash 00000000000000000000000000000000
White bonus score 0
White handicap bonus score 0
Has button 0
Presumed next pla White
Past normal phase end 0
Game result 0 Empty 0 0 0 0
Last moves
Final board hist
pla White
HASH: D2679AE98871290D03776F89C5C34607
   A B C D E F G H J K L M N O P Q R S T
19 . . . . . . . . . . . . . . . . . . .
18 . . . . . . . . . . . . . . . . . . .
17 . . . . . . . . . . . . . . . . . . .
16 . . . X . . . . . . . . O . . X . . .
15 . . . . . . . . . . . . . . . . . . .
14 . . . . . . . . . . . . . . X X O . .
13 . . . . . . . . . . . . . . . O . . .
12 . . . . . . . . . . . . . . . . . . .
11 . . . . . . . . . . . . . . . . . . .
10 . . . . . . . . . . . . . . . . . . .
 9 . . . . . . . . . . . . . . . . . . .
 8 . . . . . . . . . . . . . . . . . . .
 7 . . . . . . . . . . . . . . . . . . .
 6 . . . . . . . . . . . . . . . . . . .
 5 . . . . . . . . . . . . . . . . . . .
 4 . . . X . . . . . . . . . . . X . . .
 3 . . . . . . . . . . . . . . . . . . .
 2 . . . . . . . . . . . . . . . . . . .
 1 . . . . . . . . . . . . . . . . . . .


Initial pla White
Encore phase 0
Turns this phase 7
Approx valid turns this phase 7
Approx consec valid turns this game 5
Rules koPOSITIONALscoreAREAtaxNONEsui1komi5
Ko recap block hash 00000000000000000000000000000000
White bonus score 0
White handicap bonus score 0
Has button 0
Presumed next pla White
Past normal phase end 0
Game result 1 White 2 1 0 0
Last moves R14 N16 Q14 Q13 P14 pass pass

)%%";
    expect(name,out,expected);
  }

  {
    const char* name = "Japanese Sgf parse test";
    string sgfStr = "(;GM[1]FF[4]CA[UTF-8]AP[CGoban:3]ST[2]RU[Japanese]SZ[19]KM[5.00]PW[White]PB[Black]AB[dd][pd][dp][pp]PL[W];W[qf];W[md];B[pf];W[pg];B[of];W[];B[tt])";
    parseAndPrintSgfLinear(sgfStr);
    string expected = R"%%(
xSize 19
ySize 19
depth 8
komi 5
placements
X D16
X Q16
X D4
X Q4
moves
O R14
O N16
X Q14
O Q13
X P14
O pass
X pass
Initial board hist
pla White
HASH: 0483785A1D3D994549631CC1DE3E1CCE
   A B C D E F G H J K L M N O P Q R S T
19 . . . . . . . . . . . . . . . . . . .
18 . . . . . . . . . . . . . . . . . . .
17 . . . . . . . . . . . . . . . . . . .
16 . . . X . . . . . . . . . . . X . . .
15 . . . . . . . . . . . . . . . . . . .
14 . . . . . . . . . . . . . . . . . . .
13 . . . . . . . . . . . . . . . . . . .
12 . . . . . . . . . . . . . . . . . . .
11 . . . . . . . . . . . . . . . . . . .
10 . . . . . . . . . . . . . . . . . . .
 9 . . . . . . . . . . . . . . . . . . .
 8 . . . . . . . . . . . . . . . . . . .
 7 . . . . . . . . . . . . . . . . . . .
 6 . . . . . . . . . . . . . . . . . . .
 5 . . . . . . . . . . . . . . . . . . .
 4 . . . X . . . . . . . . . . . X . . .
 3 . . . . . . . . . . . . . . . . . . .
 2 . . . . . . . . . . . . . . . . . . .
 1 . . . . . . . . . . . . . . . . . . .


Initial pla White
Encore phase 0
Turns this phase 0
Approx valid turns this phase 0
Approx consec valid turns this game 0
Rules koSIMPLEscoreTERRITORYtaxSEKIsui0komi5
Ko recap block hash 00000000000000000000000000000000
White bonus score 4
White handicap bonus score 0
Has button 0
Presumed next pla White
Past normal phase end 0
Game result 0 Empty 0 0 0 0
Last moves
Final board hist
pla White
HASH: D2679AE98871290D03776F89C5C34607
   A B C D E F G H J K L M N O P Q R S T
19 . . . . . . . . . . . . . . . . . . .
18 . . . . . . . . . . . . . . . . . . .
17 . . . . . . . . . . . . . . . . . . .
16 . . . X . . . . . . . . O . . X . . .
15 . . . . . . . . . . . . . . . . . . .
14 . . . . . . . . . . . . . . X X O . .
13 . . . . . . . . . . . . . . . O . . .
12 . . . . . . . . . . . . . . . . . . .
11 . . . . . . . . . . . . . . . . . . .
10 . . . . . . . . . . . . . . . . . . .
 9 . . . . . . . . . . . . . . . . . . .
 8 . . . . . . . . . . . . . . . . . . .
 7 . . . . . . . . . . . . . . . . . . .
 6 . . . . . . . . . . . . . . . . . . .
 5 . . . . . . . . . . . . . . . . . . .
 4 . . . X . . . . . . . . . . . X . . .
 3 . . . . . . . . . . . . . . . . . . .
 2 . . . . . . . . . . . . . . . . . . .
 1 . . . . . . . . . . . . . . . . . . .


Initial pla White
Encore phase 1
Turns this phase 0
Approx valid turns this phase 0
Approx consec valid turns this game 5
Rules koSIMPLEscoreTERRITORYtaxSEKIsui0komi5
Ko recap block hash 00000000000000000000000000000000
White bonus score 3
White handicap bonus score 0
Has button 0
Presumed next pla White
Past normal phase end 0
Game result 0 Empty 0 0 0 0
Last moves R14 N16 Q14 Q13 P14 pass pass

)%%";
    expect(name,out,expected);
  }

  {
    const char* name = "Chinese Sgf parse test";
    string sgfStr = "(;GM[1]FF[4]CA[UTF-8]AP[CGoban:3]ST[2]RU[Chinese]SZ[19]KM[5.00]PW[White]PB[Black]AB[dd][pd][dp][pp]PL[W];W[qf];W[md];B[pf];W[pg];B[of];W[];B[tt])";
    parseAndPrintSgfLinear(sgfStr);
    string expected = R"%%(
xSize 19
ySize 19
depth 8
komi 5
placements
X D16
X Q16
X D4
X Q4
moves
O R14
O N16
X Q14
O Q13
X P14
O pass
X pass
Initial board hist
pla White
HASH: 0483785A1D3D994549631CC1DE3E1CCE
   A B C D E F G H J K L M N O P Q R S T
19 . . . . . . . . . . . . . . . . . . .
18 . . . . . . . . . . . . . . . . . . .
17 . . . . . . . . . . . . . . . . . . .
16 . . . X . . . . . . . . . . . X . . .
15 . . . . . . . . . . . . . . . . . . .
14 . . . . . . . . . . . . . . . . . . .
13 . . . . . . . . . . . . . . . . . . .
12 . . . . . . . . . . . . . . . . . . .
11 . . . . . . . . . . . . . . . . . . .
10 . . . . . . . . . . . . . . . . . . .
 9 . . . . . . . . . . . . . . . . . . .
 8 . . . . . . . . . . . . . . . . . . .
 7 . . . . . . . . . . . . . . . . . . .
 6 . . . . . . . . . . . . . . . . . . .
 5 . . . . . . . . . . . . . . . . . . .
 4 . . . X . . . . . . . . . . . X . . .
 3 . . . . . . . . . . . . . . . . . . .
 2 . . . . . . . . . . . . . . . . . . .
 1 . . . . . . . . . . . . . . . . . . .


Initial pla White
Encore phase 0
Turns this phase 0
Approx valid turns this phase 0
Approx consec valid turns this game 0
Rules koSIMPLEscoreAREAtaxNONEsui0whbNfpok1komi5
Ko recap block hash 00000000000000000000000000000000
White bonus score 0
White handicap bonus score 4
Has button 0
Presumed next pla White
Past normal phase end 0
Game result 0 Empty 0 0 0 0
Last moves
Final board hist
pla White
HASH: D2679AE98871290D03776F89C5C34607
   A B C D E F G H J K L M N O P Q R S T
19 . . . . . . . . . . . . . . . . . . .
18 . . . . . . . . . . . . . . . . . . .
17 . . . . . . . . . . . . . . . . . . .
16 . . . X . . . . . . . . O . . X . . .
15 . . . . . . . . . . . . . . . . . . .
14 . . . . . . . . . . . . . . X X O . .
13 . . . . . . . . . . . . . . . O . . .
12 . . . . . . . . . . . . . . . . . . .
11 . . . . . . . . . . . . . . . . . . .
10 . . . . . . . . . . . . . . . . . . .
 9 . . . . . . . . . . . . . . . . . . .
 8 . . . . . . . . . . . . . . . . . . .
 7 . . . . . . . . . . . . . . . . . . .
 6 . . . . . . . . . . . . . . . . . . .
 5 . . . . . . . . . . . . . . . . . . .
 4 . . . X . . . . . . . . . . . X . . .
 3 . . . . . . . . . . . . . . . . . . .
 2 . . . . . . . . . . . . . . . . . . .
 1 . . . . . . . . . . . . . . . . . . .


Initial pla White
Encore phase 0
Turns this phase 7
Approx valid turns this phase 7
Approx consec valid turns this game 5
Rules koSIMPLEscoreAREAtaxNONEsui0whbNfpok1komi5
Ko recap block hash 00000000000000000000000000000000
White bonus score 0
White handicap bonus score 4
Has button 0
Presumed next pla White
Past normal phase end 0
Game result 1 White 6 1 0 0
Last moves R14 N16 Q14 Q13 P14 pass pass

)%%";
    expect(name,out,expected);
  }

  {
    const char* name = "AGA Sgf parse test";
    string sgfStr = "(;GM[1]FF[4]CA[UTF-8]AP[CGoban:3]ST[2]RU[AGA]SZ[19]KM[5.00]PW[White]PB[Black]AB[dd][pd][dp][pp]PL[W];W[qf];W[md];B[pf];W[pg];B[of];W[];B[tt])";
    parseAndPrintSgfLinear(sgfStr);
    string expected = R"%%(
xSize 19
ySize 19
depth 8
komi 5
placements
X D16
X Q16
X D4
X Q4
moves
O R14
O N16
X Q14
O Q13
X P14
O pass
X pass
Initial board hist
pla White
HASH: 0483785A1D3D994549631CC1DE3E1CCE
   A B C D E F G H J K L M N O P Q R S T
19 . . . . . . . . . . . . . . . . . . .
18 . . . . . . . . . . . . . . . . . . .
17 . . . . . . . . . . . . . . . . . . .
16 . . . X . . . . . . . . . . . X . . .
15 . . . . . . . . . . . . . . . . . . .
14 . . . . . . . . . . . . . . . . . . .
13 . . . . . . . . . . . . . . . . . . .
12 . . . . . . . . . . . . . . . . . . .
11 . . . . . . . . . . . . . . . . . . .
10 . . . . . . . . . . . . . . . . . . .
 9 . . . . . . . . . . . . . . . . . . .
 8 . . . . . . . . . . . . . . . . . . .
 7 . . . . . . . . . . . . . . . . . . .
 6 . . . . . . . . . . . . . . . . . . .
 5 . . . . . . . . . . . . . . . . . . .
 4 . . . X . . . . . . . . . . . X . . .
 3 . . . . . . . . . . . . . . . . . . .
 2 . . . . . . . . . . . . . . . . . . .
 1 . . . . . . . . . . . . . . . . . . .


Initial pla White
Encore phase 0
Turns this phase 0
Approx valid turns this phase 0
Approx consec valid turns this game 0
Rules koSITUATIONALscoreAREAtaxNONEsui0whbN-1fpok1komi5
Ko recap block hash 00000000000000000000000000000000
White bonus score 0
White handicap bonus score 3
Has button 0
Presumed next pla White
Past normal phase end 0
Game result 0 Empty 0 0 0 0
Last moves
Final board hist
pla White
HASH: D2679AE98871290D03776F89C5C34607
   A B C D E F G H J K L M N O P Q R S T
19 . . . . . . . . . . . . . . . . . . .
18 . . . . . . . . . . . . . . . . . . .
17 . . . . . . . . . . . . . . . . . . .
16 . . . X . . . . . . . . O . . X . . .
15 . . . . . . . . . . . . . . . . . . .
14 . . . . . . . . . . . . . . X X O . .
13 . . . . . . . . . . . . . . . O . . .
12 . . . . . . . . . . . . . . . . . . .
11 . . . . . . . . . . . . . . . . . . .
10 . . . . . . . . . . . . . . . . . . .
 9 . . . . . . . . . . . . . . . . . . .
 8 . . . . . . . . . . . . . . . . . . .
 7 . . . . . . . . . . . . . . . . . . .
 6 . . . . . . . . . . . . . . . . . . .
 5 . . . . . . . . . . . . . . . . . . .
 4 . . . X . . . . . . . . . . . X . . .
 3 . . . . . . . . . . . . . . . . . . .
 2 . . . . . . . . . . . . . . . . . . .
 1 . . . . . . . . . . . . . . . . . . .


Initial pla White
Encore phase 0
Turns this phase 7
Approx valid turns this phase 7
Approx consec valid turns this game 5
Rules koSITUATIONALscoreAREAtaxNONEsui0whbN-1fpok1komi5
Ko recap block hash 00000000000000000000000000000000
White bonus score 0
White handicap bonus score 3
Has button 0
Presumed next pla White
Past normal phase end 0
Game result 1 White 5 1 0 0
Last moves R14 N16 Q14 Q13 P14 pass pass

)%%";
    expect(name,out,expected);
  }

  //============================================================================
  {
    const char* name = "Rectangle Sgf parse test";
    string sgfStr = "(;GM[1]FF[4]SZ[17:3]KM[-6.5];B[fc];W[cc];B[la];)";
    parseAndPrintSgfLinear(sgfStr);
    string expected = R"%%(
xSize 17
ySize 3
depth 5
komi -6.5
placements
moves
X F1
O C1
X M3
Initial board hist
pla Black
HASH: 07791CF7FCA8A7E67538A413A98483AB
   A B C D E F G H J K L M N O P Q R
 3 . . . . . . . . . . . . . . . . .
 2 . . . . . . . . . . . . . . . . .
 1 . . . . . . . . . . . . . . . . .


Initial pla Black
Encore phase 0
Turns this phase 0
Approx valid turns this phase 0
Approx consec valid turns this game 0
Rules koPOSITIONALscoreAREAtaxNONEsui1komi-6.5
Ko recap block hash 00000000000000000000000000000000
White bonus score 0
White handicap bonus score 0
Has button 0
Presumed next pla Black
Past normal phase end 0
Game result 0 Empty 0 0 0 0
Last moves
Final board hist
pla White
HASH: 52376CECFC43AC1A05655FF3DAF26336
   A B C D E F G H J K L M N O P Q R
 3 . . . . . . . . . . . X . . . . .
 2 . . . . . . . . . . . . . . . . .
 1 . . O . . X . . . . . . . . . . .


Initial pla Black
Encore phase 0
Turns this phase 3
Approx valid turns this phase 3
Approx consec valid turns this game 3
Rules koPOSITIONALscoreAREAtaxNONEsui1komi-6.5
Ko recap block hash 00000000000000000000000000000000
White bonus score 0
White handicap bonus score 0
Has button 0
Presumed next pla White
Past normal phase end 0
Game result 0 Empty 0 0 0 0
Last moves F1 C1 M3
)%%";
    expect(name,out,expected);
  }

  //============================================================================
  {
    const char* name = "Sgf board edit range (rectangle) placement test";
    string sgfStr = "(;GM[1]FF[4]SZ[19]PL[B]AB[ja:jd][ke][ld][lf:of][pe:qe][rc:sc][rd][rf]AW[ka:kd][le:oe][mc][pd][qc][rb:sb])";
    parseAndPrintSgfLinear(sgfStr);
    string expected = R"%%(
xSize 19
ySize 19
depth 1
komi 7.5
placements
X K19
X K18
X K17
X K16
X L15
X M16
X M14
X N14
X O14
X P14
X Q15
X R15
X S17
X T17
X S16
X S14
O L19
O L18
O L17
O L16
O M15
O N15
O O15
O P15
O N17
O Q16
O R17
O S18
O T18
moves
Initial board hist
pla Black
HASH: 43E8F2D6F5D808841E17E40EBE44889D
   A B C D E F G H J K L M N O P Q R S T
19 . . . . . . . . . X O . . . . . . . .
18 . . . . . . . . . X O . . . . . . O O
17 . . . . . . . . . X O . O . . . O X X
16 . . . . . . . . . X O X . . . O . X .
15 . . . . . . . . . . X O O O O X X . .
14 . . . . . . . . . . . X X X X . . X .
13 . . . . . . . . . . . . . . . . . . .
12 . . . . . . . . . . . . . . . . . . .
11 . . . . . . . . . . . . . . . . . . .
10 . . . . . . . . . . . . . . . . . . .
 9 . . . . . . . . . . . . . . . . . . .
 8 . . . . . . . . . . . . . . . . . . .
 7 . . . . . . . . . . . . . . . . . . .
 6 . . . . . . . . . . . . . . . . . . .
 5 . . . . . . . . . . . . . . . . . . .
 4 . . . . . . . . . . . . . . . . . . .
 3 . . . . . . . . . . . . . . . . . . .
 2 . . . . . . . . . . . . . . . . . . .
 1 . . . . . . . . . . . . . . . . . . .


Initial pla Black
Encore phase 0
Turns this phase 0
Approx valid turns this phase 0
Approx consec valid turns this game 0
Rules koPOSITIONALscoreAREAtaxNONEsui1komi7.5
Ko recap block hash 00000000000000000000000000000000
White bonus score 0
White handicap bonus score 0
Has button 0
Presumed next pla Black
Past normal phase end 0
Game result 0 Empty 0 0 0 0
Last moves
Final board hist
pla Black
HASH: 43E8F2D6F5D808841E17E40EBE44889D
   A B C D E F G H J K L M N O P Q R S T
19 . . . . . . . . . X O . . . . . . . .
18 . . . . . . . . . X O . . . . . . O O
17 . . . . . . . . . X O . O . . . O X X
16 . . . . . . . . . X O X . . . O . X .
15 . . . . . . . . . . X O O O O X X . .
14 . . . . . . . . . . . X X X X . . X .
13 . . . . . . . . . . . . . . . . . . .
12 . . . . . . . . . . . . . . . . . . .
11 . . . . . . . . . . . . . . . . . . .
10 . . . . . . . . . . . . . . . . . . .
 9 . . . . . . . . . . . . . . . . . . .
 8 . . . . . . . . . . . . . . . . . . .
 7 . . . . . . . . . . . . . . . . . . .
 6 . . . . . . . . . . . . . . . . . . .
 5 . . . . . . . . . . . . . . . . . . .
 4 . . . . . . . . . . . . . . . . . . .
 3 . . . . . . . . . . . . . . . . . . .
 2 . . . . . . . . . . . . . . . . . . .
 1 . . . . . . . . . . . . . . . . . . .


Initial pla Black
Encore phase 0
Turns this phase 0
Approx valid turns this phase 0
Approx consec valid turns this game 0
Rules koPOSITIONALscoreAREAtaxNONEsui1komi7.5
Ko recap block hash 00000000000000000000000000000000
White bonus score 0
White handicap bonus score 0
Has button 0
Presumed next pla Black
Past normal phase end 0
Game result 0 Empty 0 0 0 0
Last moves
)%%";
    expect(name,out,expected);
  }

  //============================================================================
  {
    const char* name = "Sgf parsing with whitespace and placements and comments";
    string sgfStr = R"%%((;GM[1]FF[4]SZ[9]
GN[]
C[Diagram

]
PL[W]

AB[bc][dc][fc]
AW[ac][cc]AW[ec]


;
))%%";
    parseAndPrintSgfLinear(sgfStr);
    string expected = R"%%(
xSize 9
ySize 9
depth 2
komi 7.5
placements
X B7
X D7
X F7
O A7
O C7
O E7
moves
Initial board hist
pla White
HASH: AB9059CC6FB63D2E54306382320C0E8D
   A B C D E F G H J
 9 . . . . . . . . .
 8 . . . . . . . . .
 7 O X O X O X . . .
 6 . . . . . . . . .
 5 . . . . . . . . .
 4 . . . . . . . . .
 3 . . . . . . . . .
 2 . . . . . . . . .
 1 . . . . . . . . .


Initial pla White
Encore phase 0
Turns this phase 0
Approx valid turns this phase 0
Approx consec valid turns this game 0
Rules koPOSITIONALscoreAREAtaxNONEsui1komi7.5
Ko recap block hash 00000000000000000000000000000000
White bonus score 0
White handicap bonus score 0
Has button 0
Presumed next pla White
Past normal phase end 0
Game result 0 Empty 0 0 0 0
Last moves
Final board hist
pla White
HASH: AB9059CC6FB63D2E54306382320C0E8D
   A B C D E F G H J
 9 . . . . . . . . .
 8 . . . . . . . . .
 7 O X O X O X . . .
 6 . . . . . . . . .
 5 . . . . . . . . .
 4 . . . . . . . . .
 3 . . . . . . . . .
 2 . . . . . . . . .
 1 . . . . . . . . .


Initial pla White
Encore phase 0
Turns this phase 0
Approx valid turns this phase 0
Approx consec valid turns this game 0
Rules koPOSITIONALscoreAREAtaxNONEsui1komi7.5
Ko recap block hash 00000000000000000000000000000000
White bonus score 0
White handicap bonus score 0
Has button 0
Presumed next pla White
Past normal phase end 0
Game result 0 Empty 0 0 0 0
Last moves
)%%";
    expect(name,out,expected);
  }

  //============================================================================
  {
    const char* name = "Sgf parsing with moveless and multimove nodes";
    string sgfStr = "(;GM[1]FF[4]SZ[5]KM[24];B[cc]W[cb];;B[bb];C[test];C[test2];W[dc];B[db];W[cd];;;B[bc];C[test3])";
    parseAndPrintSgfLinear(sgfStr);
    {
      std::unique_ptr<Sgf> sgf = Sgf::parse(sgfStr);
      std::set<Hash128> uniqueHashes;
      vector<Sgf::PositionSample> samples;
      sgf->loadAllUniquePositions(uniqueHashes, false, false, false, false, NULL, samples);
      for(int i = 0; i<samples.size(); i++) {
        out << Sgf::PositionSample::toJsonLine(samples[i]) << endl;
        Sgf::PositionSample reloaded = Sgf::PositionSample::ofJsonLine(Sgf::PositionSample::toJsonLine(samples[i]));
        bool checkNumCaptures = false;
        bool checkSimpleKo = false;
        testAssert(samples[i].isEqualForTesting(reloaded,checkNumCaptures,checkSimpleKo));
      }
    }

    string expected = R"%%(
xSize 5
ySize 5
depth 13
komi 24
placements
moves
X C3
O C4
X B4
O D3
X D4
O C2
X B3
Initial board hist
pla Black
HASH: FBE16917FFBF22C1CD6D3A1EEB1FC363
   A B C D E
 5 . . . . .
 4 . . . . .
 3 . . . . .
 2 . . . . .
 1 . . . . .


Initial pla Black
Encore phase 0
Turns this phase 0
Approx valid turns this phase 0
Approx consec valid turns this game 0
Rules koPOSITIONALscoreAREAtaxNONEsui1komi24
Ko recap block hash 00000000000000000000000000000000
White bonus score 0
White handicap bonus score 0
Has button 0
Presumed next pla Black
Past normal phase end 0
Game result 0 Empty 0 0 0 0
Last moves
Final board hist
pla White
HASH: F319D79992F6E6C1ABF52DB6631D470B
   A B C D E
 5 . . . . .
 4 . X O X .
 3 . X X O .
 2 . . O . .
 1 . . . . .


Initial pla Black
Encore phase 0
Turns this phase 7
Approx valid turns this phase 7
Approx consec valid turns this game 7
Rules koPOSITIONALscoreAREAtaxNONEsui1komi24
Ko recap block hash 00000000000000000000000000000000
White bonus score 0
White handicap bonus score 0
Has button 0
Presumed next pla White
Past normal phase end 0
Game result 0 Empty 0 0 0 0
Last moves C3 C4 B4 D3 D4 C2 B3
{"board":"...../...../...../...../...../","hintLoc":"null","initialTurnNumber":0,"moveLocs":[],"movePlas":[],"nextPla":"B","weight":1.0,"xSize":5,"ySize":5}
{"board":"...../...../...../...../...../","hintLoc":"null","initialTurnNumber":0,"moveLocs":["C3"],"movePlas":["B"],"nextPla":"B","weight":1.0,"xSize":5,"ySize":5}
{"board":"...../...../...../...../...../","hintLoc":"null","initialTurnNumber":0,"moveLocs":["C3","C4"],"movePlas":["B","W"],"nextPla":"B","weight":1.0,"xSize":5,"ySize":5}
{"board":"...../...../...../...../...../","hintLoc":"null","initialTurnNumber":0,"moveLocs":["C3","C4","B4"],"movePlas":["B","W","B"],"nextPla":"B","weight":1.0,"xSize":5,"ySize":5}
{"board":"...../...../...../...../...../","hintLoc":"null","initialTurnNumber":0,"moveLocs":["C3","C4","B4","D3"],"movePlas":["B","W","B","W"],"nextPla":"B","weight":1.0,"xSize":5,"ySize":5}
{"board":"...../...../...../...../...../","hintLoc":"null","initialTurnNumber":0,"moveLocs":["C3","C4","B4","D3","D4"],"movePlas":["B","W","B","W","B"],"nextPla":"B","weight":1.0,"xSize":5,"ySize":5}
{"board":"...../...../..X../...../...../","hintLoc":"null","initialTurnNumber":1,"moveLocs":["C4","B4","D3","D4","C2"],"movePlas":["W","B","W","B","W"],"nextPla":"W","weight":1.0,"xSize":5,"ySize":5}
{"board":"...../..O../..X../...../...../","hintLoc":"null","initialTurnNumber":2,"moveLocs":["B4","D3","D4","C2","B3"],"movePlas":["B","W","B","W","B"],"nextPla":"B","weight":1.0,"xSize":5,"ySize":5}
)%%";
    expect(name,out,expected);
  }

  //============================================================================
  {
    const char* name = "Sgf parsing with more multimove nodes, katago doesn't handle ordering but that's okay since this is not actually valid sgf";
    string sgfStr = "(;GM[1]FF[4]SZ[5]KM[24];B[cc]W[cb]B[bb];W[dc]B[db];W[cd];;;B[bc])";
    parseAndPrintSgfLinear(sgfStr);
    {
      std::unique_ptr<Sgf> sgf = Sgf::parse(sgfStr);
      std::set<Hash128> uniqueHashes;
      vector<Sgf::PositionSample> samples;
      sgf->loadAllUniquePositions(uniqueHashes, false, false, false, false, NULL, samples);
      for(int i = 0; i<samples.size(); i++) {
        out << Sgf::PositionSample::toJsonLine(samples[i]) << endl;
        Sgf::PositionSample reloaded = Sgf::PositionSample::ofJsonLine(Sgf::PositionSample::toJsonLine(samples[i]));
        bool checkNumCaptures = false;
        bool checkSimpleKo = false;
        testAssert(samples[i].isEqualForTesting(reloaded,checkNumCaptures,checkSimpleKo));
      }
    }

    string expected = R"%%(
xSize 5
ySize 5
depth 7
komi 24
placements
moves
X C3
X B4
O C4
X D4
O D3
O C2
X B3
Initial board hist
pla Black
HASH: FBE16917FFBF22C1CD6D3A1EEB1FC363
   A B C D E
 5 . . . . .
 4 . . . . .
 3 . . . . .
 2 . . . . .
 1 . . . . .


Initial pla Black
Encore phase 0
Turns this phase 0
Approx valid turns this phase 0
Approx consec valid turns this game 0
Rules koPOSITIONALscoreAREAtaxNONEsui1komi24
Ko recap block hash 00000000000000000000000000000000
White bonus score 0
White handicap bonus score 0
Has button 0
Presumed next pla Black
Past normal phase end 0
Game result 0 Empty 0 0 0 0
Last moves
Final board hist
pla White
HASH: F319D79992F6E6C1ABF52DB6631D470B
   A B C D E
 5 . . . . .
 4 . X O X .
 3 . X X O .
 2 . . O . .
 1 . . . . .


Initial pla Black
Encore phase 0
Turns this phase 7
Approx valid turns this phase 7
Approx consec valid turns this game 1
Rules koPOSITIONALscoreAREAtaxNONEsui1komi24
Ko recap block hash 00000000000000000000000000000000
White bonus score 0
White handicap bonus score 0
Has button 0
Presumed next pla White
Past normal phase end 0
Game result 0 Empty 0 0 0 0
Last moves C3 B4 C4 D4 D3 C2 B3
{"board":"...../...../...../...../...../","hintLoc":"null","initialTurnNumber":0,"moveLocs":[],"movePlas":[],"nextPla":"B","weight":1.0,"xSize":5,"ySize":5}
{"board":"...../...../...../...../...../","hintLoc":"null","initialTurnNumber":0,"moveLocs":["C3"],"movePlas":["B"],"nextPla":"B","weight":1.0,"xSize":5,"ySize":5}
{"board":"...../...../..X../...../...../","hintLoc":"null","initialTurnNumber":1,"moveLocs":["B4"],"movePlas":["B"],"nextPla":"B","weight":1.0,"xSize":5,"ySize":5}
{"board":"...../...../..X../...../...../","hintLoc":"null","initialTurnNumber":1,"moveLocs":["B4","C4"],"movePlas":["B","W"],"nextPla":"B","weight":1.0,"xSize":5,"ySize":5}
{"board":"...../...../..X../...../...../","hintLoc":"null","initialTurnNumber":1,"moveLocs":["B4","C4","D4"],"movePlas":["B","W","B"],"nextPla":"B","weight":1.0,"xSize":5,"ySize":5}
{"board":"...../...../..X../...../...../","hintLoc":"null","initialTurnNumber":1,"moveLocs":["B4","C4","D4","D3"],"movePlas":["B","W","B","W"],"nextPla":"B","weight":1.0,"xSize":5,"ySize":5}
{"board":"...../.XOX./..XO./...../...../","hintLoc":"null","initialTurnNumber":5,"moveLocs":["C2"],"movePlas":["W"],"nextPla":"W","weight":1.0,"xSize":5,"ySize":5}
{"board":"...../.XOX./..XO./...../...../","hintLoc":"null","initialTurnNumber":5,"moveLocs":["C2","B3"],"movePlas":["W","B"],"nextPla":"W","weight":1.0,"xSize":5,"ySize":5})%%";
    expect(name,out,expected);
  }


  //============================================================================
  if(Board::MAX_LEN >= 37)
  {
    const char* name = "Giant Sgf parse test";
    string sgfStr = "(;GM[1]FF[4]CA[UTF-8]ST[2]RU[Chinese]SZ[37]KM[0.00];B[dd];W[Hd];B[HH];W[dH];B[dG];W[eG];B[eF];W[Gd];B[Ge];W[He];B[ee];W[GG];B[ss])";

    parseAndPrintSgfLinear(sgfStr);
    string expected = R"%%(
xSize 37
ySize 37
depth 14
komi 0
placements
moves
X D34
O AJ34
X AJ4
O D4
X D5
O E5
X E6
O AH34
X AH33
O AJ33
X E33
O AH5
X T19
Initial board hist
pla Black
HASH: 09D2EA49BF2F78E5B210AEA0C9838C85
   A B C D E F G H J K L M N O P Q R S T U V W X Y ZAAABACADAEAFAGAHAJAKALAM
37 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
36 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
35 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
34 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
33 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
32 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
31 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
30 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
29 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
28 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
27 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
26 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
25 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
24 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
23 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
22 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
21 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
20 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
19 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
18 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
17 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
16 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
15 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
14 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
13 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
12 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
11 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
10 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
 9 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
 8 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
 7 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
 6 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
 5 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
 4 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
 3 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
 2 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
 1 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .


Initial pla Black
Encore phase 0
Turns this phase 0
Approx valid turns this phase 0
Approx consec valid turns this game 0
Rules koSIMPLEscoreAREAtaxNONEsui0whbNkomi0
Ko recap block hash 00000000000000000000000000000000
White bonus score 0
White handicap bonus score 0
Has button 0
Presumed next pla Black
Past normal phase end 0
Game result 0 Empty 0 0 0 0
Last moves
Final board hist
pla White
HASH: BEECF0ED5AC11C8DBA6C50AAF871843D
   A B C D E F G H J K L M N O P Q R S T U V W X Y ZAAABACADAEAFAGAHAJAKALAM
37 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
36 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
35 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
34 . . . X . . . . . . . . . . . . . . . . . . . . . . . . . . . . O O . . .
33 . . . . X . . . . . . . . . . . . . . . . . . . . . . . . . . . X O . . .
32 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
31 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
30 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
29 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
28 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
27 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
26 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
25 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
24 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
23 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
22 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
21 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
20 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
19 . . . . . . . . . . . . . . . . . . X . . . . . . . . . . . . . . . . . .
18 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
17 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
16 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
15 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
14 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
13 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
12 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
11 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
10 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
 9 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
 8 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
 7 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
 6 . . . . X . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
 5 . . . X O . . . . . . . . . . . . . . . . . . . . . . . . . . . O . . . .
 4 . . . O . . . . . . . . . . . . . . . . . . . . . . . . . . . . . X . . .
 3 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
 2 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
 1 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .


Initial pla Black
Encore phase 0
Turns this phase 13
Approx valid turns this phase 13
Approx consec valid turns this game 13
Rules koSIMPLEscoreAREAtaxNONEsui0whbNkomi0
Ko recap block hash 00000000000000000000000000000000
White bonus score 0
White handicap bonus score 0
Has button 0
Presumed next pla White
Past normal phase end 0
Game result 0 Empty 0 0 0 0
Last moves D34 AJ34 AJ4 D4 D5 E5 E6 AH34 AH33 AJ33 E33 AH5 T19

)%%";
    expect(name,out,expected);
  }

  {
    const char* name = "Branching sgf parse test";
    string sgfStr = R"%%(
(;GM[1]FF[4]CA[UTF-8]AP[CGoban:3] ST[2]
RU[Japanese]SZ[5]KM[12.50]
PW[WhitePlayer]PB[BlackPlayer]HA[5]RE [B+1]AW[aa][ab]PL[B]
(;B[cc]C[Center move!]
(;W[dc]
;B[dd]
((( ;W[cb])))
(;W[db]
;B[cb]) )
(;W[cd])
(;W[dd] ))
(; B[cd])
(;B [dd]
(;W[cc]
(;B[dc]
;W[cb]C[Other branch])))
(;W[cc] C[White first]
;B[cd]
;B[dc]C[Black twice in a row.]))

)%%";
    parseAndPrintSgf(sgfStr);
    string expected = R"%%(
xSize 5
ySize 5
komi 12.5
hasRules true
rules koSIMPLEscoreTERRITORYtaxSEKIsui0komi12.5
handicapValue 5
sgfWinner Black
firstPlayerColor X
black rank -100000
white rank -100000
black name BlackPlayer
white name WhitePlayer
hasRootProperty(GN) false
root property (GN)
hasRootProperty(SZ) true
root property (SZ) 5
getRootProperties(AW) size=2 [aa] [ab]
placements 2
White A5 White A4
moves 5
Black C3 White D3 Black D2 White D4 Black C4
depth 6
nodeCount 17
branchCount 7
8FF4DE5FEC9AA30E0B7F337FA8338312
Comments:
MoveNum: 0 HASH: 8FF4DE5FEC9AA30E0B7F337FA8338312
   A B C D E
 5 O . . . .
 4 O . . . .
 3 . . . . .
 2 . . . . .
 1 . . . . .

8FF4DE5FEC9AA30E0B7F337FA8338312
Comments: Center move!
MoveNum: 1 HASH: 00561C44119943C7F15A3C0CD562853B
   A B C D E
 5 O . . . .
 4 O . . . .
 3 . . X1. .
 2 . . . . .
 1 . . . . .

8FF4DE5FEC9AA30E0B7F337FA8338312
Comments:
MoveNum: 2 HASH: 7BCDC59BC772FCC1C5AB0862270835D7
   A B C D E
 5 O . . . .
 4 O . . . .
 3 . . X1O2.
 2 . . . . .
 1 . . . . .

8FF4DE5FEC9AA30E0B7F337FA8338312
Comments:
MoveNum: 3 HASH: E70BD738FD88F770A568E8748B76B5FD
   A B C D E
 5 O . . . .
 4 O . . . .
 3 . . X1O2.
 2 . . . X3.
 1 . . . . .

8FF4DE5FEC9AA30E0B7F337FA8338312
Comments:
MoveNum: 4 HASH: 371F469509A1716324722FE39C903FBB
   A B C D E
 5 O . . . .
 4 O . O3. .
 3 . . X O1.
 2 . . . X2.
 1 . . . . .

8FF4DE5FEC9AA30E0B7F337FA8338312
Comments:
MoveNum: 4 HASH: 00B639564F40F72FB4ABE14152825E76
   A B C D E
 5 O . . . .
 4 O . . O3.
 3 . . X O1.
 2 . . . X2.
 1 . . . . .

8FF4DE5FEC9AA30E0B7F337FA8338312
Comments:
MoveNum: 5 HASH: D55A7372F7BBBC040B311E0FC7F1A5CC
   A B C D E
 5 O . . . .
 4 O . X3O2.
 3 . . X O .
 2 . . . X1.
 1 . . . . .

8FF4DE5FEC9AA30E0B7F337FA8338312
Comments:
MoveNum: 2 HASH: 386B5D6A7B4B96619EFE2C5D2C34E0B8
   A B C D E
 5 O . . . .
 4 O . . . .
 3 . . X1. .
 2 . . O2. .
 1 . . . . .

8FF4DE5FEC9AA30E0B7F337FA8338312
Comments:
MoveNum: 2 HASH: E258247ABC08E3A7312A3BFDF7AE8D4C
   A B C D E
 5 O . . . .
 4 O . . . .
 3 . . X1. .
 2 . . . O2.
 1 . . . . .

8FF4DE5FEC9AA30E0B7F337FA8338312
Comments:
MoveNum: 1 HASH: D22F053328FE381595D4608CE97B2763
   A B C D E
 5 O . . . .
 4 O . . . .
 3 . . . . .
 2 . . X1. .
 1 . . . . .

8FF4DE5FEC9AA30E0B7F337FA8338312
Comments:
MoveNum: 1 HASH: 1332CCFCD660A8BF6BBCD369044D0338
   A B C D E
 5 O . . . .
 4 O . . . .
 3 . . . . .
 2 . . . X1.
 1 . . . . .

8FF4DE5FEC9AA30E0B7F337FA8338312
Comments:
MoveNum: 2 HASH: 63F5B4E07ED10D48C9079BCE9915632E
   A B C D E
 5 O . . . .
 4 O . . . .
 3 . . O2. .
 2 . . . X1.
 1 . . . . .

8FF4DE5FEC9AA30E0B7F337FA8338312
Comments:
MoveNum: 3 HASH: AC22251861209D892A038B0A22B88F36
   A B C D E
 5 O . . . .
 4 O . . . .
 3 . . O2X3.
 2 . . . X1.
 1 . . . . .

8FF4DE5FEC9AA30E0B7F337FA8338312
Comments: Other branch
MoveNum: 4 HASH: 7C36B4B595091B9AAB194C9D355E0570
   A B C D E
 5 O . . . .
 4 O . O3. .
 3 . . O1X2.
 2 . . . X .
 1 . . . . .

8FF4DE5FEC9AA30E0B7F337FA8338312
Comments: White first
MoveNum: 1 HASH: FF33A643442B06F9A9C47BD8356BE304
   A B C D E
 5 O . . . .
 4 O . . . .
 3 . . O1. .
 2 . . . . .
 1 . . . . .

8FF4DE5FEC9AA30E0B7F337FA8338312
Comments:
MoveNum: 2 HASH: A2E87D2F804F9DE2376F282B74234775
   A B C D E
 5 O . . . .
 4 O . . . .
 3 . . O1. .
 2 . . X2. .
 1 . . . . .

A2E87D2F804F9DE2376F282B74234775
Comments: Black twice in a row.
MoveNum: 1 HASH: 6D3FECD79FBE0D23D46B38EFCF8EAB6D
   A B C D E
 5 O . . . .
 4 O . . . .
 3 . . O X1.
 2 . . X . .
 1 . . . . .

)%%";
    expect(name,out,expected);
  }

  {
    const char* name = "More rigorous test of positionsample parsing";
    (void)name;
    string sgfStr = "(;FF[4]GM[1]SZ[9:17]HA[0]KM[7.5]RU[koSIMPLEscoreAREAtaxSEKIsui0]RE[W+32.5];B[fo];W[dd];B[fc];W[fd];B[ec];W[ed];B[dc];W[cd];B[gd];W[ge];B[hd];W[dn];B[fm];W[eo];B[fp];W[el];B[ck];W[di];B[bn];W[fl];B[gm];W[gl];B[ci];W[ch];B[dh];W[ei];B[em];W[dm];B[dl];W[bm];B[ek];W[hm];B[hn];W[cj];B[bk];W[hl];B[cm];W[cn];B[bo];W[cl];B[dk];W[ep];B[hp];W[cp];B[fj];W[gi];B[am];W[al];B[fi];W[gh];B[bl];W[an];B[cm];W[in];B[ho];W[cl];B[gj];W[hj];B[cm];W[gc];B[fh];W[gg];B[gb];W[cl];B[hk];W[gk];B[cm];W[fn];B[gn];W[cl];B[ik];W[ij];B[cm];W[hc];B[hb];W[cl];B[hi];W[il];B[cm];W[bp];B[bi];W[eh];B[am];W[bh];B[dg];W[bm];B[fg];W[he];B[am];W[ap];B[cf];W[bj];B[eg];W[id];B[cc];W[bm];B[bc];W[bd];B[bf];W[cl];B[ak];W[cm];B[ff];W[gf];B[ac];W[ae];B[af];W[ai];B[ib];W[df];B[ef];W[cg];B[de];W[ee];B[df];W[be];B[aj];W[fe];B[ej];W[ci];B[ah];W[ag];B[bg];W[ce];B[am];W[fk];B[ah];W[fq];B[bi];W[gp];B[go];W[ai];B[en];W[ag];B[co];W[al];B[ah];W[am];B[bi];W[hq];B[gq];W[ai];B[do];W[ao];B[bi];W[gp];B[ii];W[gq];B[ic];W[ad];B[dj];W[hh];B[bh];W[dp];B[fb];W[ih];B[];W[hd];B[];W[ip];B[];W[io];B[];W[fn];B[];W[])";
    {
      std::unique_ptr<Sgf> sgf = Sgf::parse(sgfStr);
      std::set<Hash128> uniqueHashes;
      vector<Sgf::PositionSample> samples;
      sgf->loadAllUniquePositions(uniqueHashes, false, false, false, false, NULL, samples);
      for(int i = 0; i<samples.size(); i++) {
        samples[i].weight = i * 0.5;
        Sgf::PositionSample reloaded = Sgf::PositionSample::ofJsonLine(Sgf::PositionSample::toJsonLine(samples[i]));
        bool checkNumCaptures = false;
        bool checkSimpleKo = false;
        testAssert(samples[i].isEqualForTesting(reloaded,checkNumCaptures,checkSimpleKo));
      }
    }
  }


  //============================================================================
  {
    const char* name = "Sgf parsing with white first, and flip";
    string sgfStr = "(;GM[1]FF[4]SZ[5]KM[24];W[cc];B[cb];W[bb];B[dc];W[db];B[cd];W[bc];B[dd];W[bd])";
    {
      std::unique_ptr<Sgf> sgf = Sgf::parse(sgfStr);
      std::set<Hash128> uniqueHashes;
      vector<Sgf::PositionSample> samples;
      sgf->loadAllUniquePositions(uniqueHashes, false, false, true, false, NULL, samples);
      for(int i = 0; i<samples.size(); i++) {
        out << Sgf::PositionSample::toJsonLine(samples[i]) << endl;
        Sgf::PositionSample reloaded = Sgf::PositionSample::ofJsonLine(Sgf::PositionSample::toJsonLine(samples[i]));
        bool checkNumCaptures = false;
        bool checkSimpleKo = false;
        testAssert(samples[i].isEqualForTesting(reloaded,checkNumCaptures,checkSimpleKo));
      }
    }

    string expected = R"%%(
{"board":"...../...../...../...../...../","hintLoc":"null","initialTurnNumber":0,"moveLocs":[],"movePlas":[],"nextPla":"B","weight":1.0,"xSize":5,"ySize":5}
{"board":"...../...../...../...../...../","hintLoc":"null","initialTurnNumber":0,"moveLocs":["C3"],"movePlas":["B"],"nextPla":"B","weight":1.0,"xSize":5,"ySize":5}
{"board":"...../...../...../...../...../","hintLoc":"null","initialTurnNumber":0,"moveLocs":["C3","C4"],"movePlas":["B","W"],"nextPla":"B","weight":1.0,"xSize":5,"ySize":5}
{"board":"...../...../...../...../...../","hintLoc":"null","initialTurnNumber":0,"moveLocs":["C3","C4","B4"],"movePlas":["B","W","B"],"nextPla":"B","weight":1.0,"xSize":5,"ySize":5}
{"board":"...../...../...../...../...../","hintLoc":"null","initialTurnNumber":0,"moveLocs":["C3","C4","B4","D3"],"movePlas":["B","W","B","W"],"nextPla":"B","weight":1.0,"xSize":5,"ySize":5}
{"board":"...../...../...../...../...../","hintLoc":"null","initialTurnNumber":0,"moveLocs":["C3","C4","B4","D3","D4"],"movePlas":["B","W","B","W","B"],"nextPla":"B","weight":1.0,"xSize":5,"ySize":5}
{"board":"...../...../..X../...../...../","hintLoc":"null","initialTurnNumber":1,"moveLocs":["C4","B4","D3","D4","C2"],"movePlas":["W","B","W","B","W"],"nextPla":"W","weight":1.0,"xSize":5,"ySize":5}
{"board":"...../..O../..X../...../...../","hintLoc":"null","initialTurnNumber":2,"moveLocs":["B4","D3","D4","C2","B3"],"movePlas":["B","W","B","W","B"],"nextPla":"B","weight":1.0,"xSize":5,"ySize":5}
{"board":"...../.XO../..X../...../...../","hintLoc":"null","initialTurnNumber":3,"moveLocs":["D3","D4","C2","B3","D2"],"movePlas":["W","B","W","B","W"],"nextPla":"W","weight":1.0,"xSize":5,"ySize":5}
{"board":"...../.XO../..XO./...../...../","hintLoc":"null","initialTurnNumber":4,"moveLocs":["D4","C2","B3","D2","B2"],"movePlas":["B","W","B","W","B"],"nextPla":"B","weight":1.0,"xSize":5,"ySize":5}
)%%";
    expect(name,out,expected);
  }

  //============================================================================
  {
    const char* name = "Sgf parsing with black pass, and flip";
    string sgfStr = "(;GM[1]FF[4]SZ[5]KM[24];B[cb];W[cc];B[];W[bb];B[dc];W[db];B[cd];W[bc];B[dd];W[bd];B[])";
    {
      std::unique_ptr<Sgf> sgf = Sgf::parse(sgfStr);
      std::set<Hash128> uniqueHashes;
      vector<Sgf::PositionSample> samples;
      sgf->loadAllUniquePositions(uniqueHashes, false, false, true, false, NULL, samples);
      for(int i = 0; i<samples.size(); i++) {
        out << Sgf::PositionSample::toJsonLine(samples[i]) << endl;
        Sgf::PositionSample reloaded = Sgf::PositionSample::ofJsonLine(Sgf::PositionSample::toJsonLine(samples[i]));
        bool checkNumCaptures = false;
        bool checkSimpleKo = false;
        testAssert(samples[i].isEqualForTesting(reloaded,checkNumCaptures,checkSimpleKo));
      }
    }

    string expected = R"%%(
{"board":"...../...../...../...../...../","hintLoc":"null","initialTurnNumber":0,"moveLocs":[],"movePlas":[],"nextPla":"B","weight":1.0,"xSize":5,"ySize":5}
{"board":"...../...../...../...../...../","hintLoc":"null","initialTurnNumber":0,"moveLocs":["C4"],"movePlas":["B"],"nextPla":"B","weight":1.0,"xSize":5,"ySize":5}
{"board":"...../...../...../...../...../","hintLoc":"null","initialTurnNumber":0,"moveLocs":["C4","C3"],"movePlas":["B","W"],"nextPla":"B","weight":1.0,"xSize":5,"ySize":5}
{"board":"...../...../...../...../...../","hintLoc":"null","initialTurnNumber":0,"moveLocs":["C4","C3","pass"],"movePlas":["W","B","W"],"nextPla":"W","weight":1.0,"xSize":5,"ySize":5}
{"board":"...../...../...../...../...../","hintLoc":"null","initialTurnNumber":0,"moveLocs":["C4","C3","pass","B4"],"movePlas":["W","B","W","B"],"nextPla":"W","weight":1.0,"xSize":5,"ySize":5}
{"board":"...../...../...../...../...../","hintLoc":"null","initialTurnNumber":0,"moveLocs":["C4","C3","pass","B4","D3"],"movePlas":["W","B","W","B","W"],"nextPla":"W","weight":1.0,"xSize":5,"ySize":5}
{"board":"...../..O../...../...../...../","hintLoc":"null","initialTurnNumber":1,"moveLocs":["C3","pass","B4","D3","D4"],"movePlas":["B","W","B","W","B"],"nextPla":"B","weight":1.0,"xSize":5,"ySize":5}
{"board":"...../..O../..X../...../...../","hintLoc":"null","initialTurnNumber":2,"moveLocs":["pass","B4","D3","D4","C2"],"movePlas":["W","B","W","B","W"],"nextPla":"W","weight":1.0,"xSize":5,"ySize":5}
{"board":"...../..O../..X../...../...../","hintLoc":"null","initialTurnNumber":3,"moveLocs":["B4","D3","D4","C2","B3"],"movePlas":["B","W","B","W","B"],"nextPla":"B","weight":1.0,"xSize":5,"ySize":5}
{"board":"...../.XO../..X../...../...../","hintLoc":"null","initialTurnNumber":4,"moveLocs":["D3","D4","C2","B3","D2"],"movePlas":["W","B","W","B","W"],"nextPla":"W","weight":1.0,"xSize":5,"ySize":5}
{"board":"...../.XO../..XO./...../...../","hintLoc":"null","initialTurnNumber":5,"moveLocs":["D4","C2","B3","D2","B2"],"movePlas":["B","W","B","W","B"],"nextPla":"B","weight":1.0,"xSize":5,"ySize":5}
{"board":"...../.OXO./..OX./...../...../","hintLoc":"null","initialTurnNumber":6,"moveLocs":["C2","B3","D2","B2","pass"],"movePlas":["B","W","B","W","B"],"nextPla":"B","weight":1.0,"xSize":5,"ySize":5}
)%%";
    expect(name,out,expected);
  }

  //============================================================================
  {
    const char* name = "Sgf parsing with black white double move, and flip";
    string sgfStr = "(;GM[1]FF[4]SZ[5]KM[24];B[cb];W[cc];W[bb];B[dc];W[db];B[cd];W[bc];B[dd];W[bd];B[])";
    {
      std::unique_ptr<Sgf> sgf = Sgf::parse(sgfStr);
      std::set<Hash128> uniqueHashes;
      vector<Sgf::PositionSample> samples;
      sgf->loadAllUniquePositions(uniqueHashes, false, false, true, false, NULL, samples);
      for(int i = 0; i<samples.size(); i++) {
        out << Sgf::PositionSample::toJsonLine(samples[i]) << endl;
        Sgf::PositionSample reloaded = Sgf::PositionSample::ofJsonLine(Sgf::PositionSample::toJsonLine(samples[i]));
        bool checkNumCaptures = false;
        bool checkSimpleKo = false;
        testAssert(samples[i].isEqualForTesting(reloaded,checkNumCaptures,checkSimpleKo));
      }
    }

    string expected = R"%%(
{"board":"...../...../...../...../...../","hintLoc":"null","initialTurnNumber":0,"moveLocs":[],"movePlas":[],"nextPla":"B","weight":1.0,"xSize":5,"ySize":5}
{"board":"...../...../...../...../...../","hintLoc":"null","initialTurnNumber":0,"moveLocs":["C4"],"movePlas":["B"],"nextPla":"B","weight":1.0,"xSize":5,"ySize":5}
{"board":"...../...../...../...../...../","hintLoc":"null","initialTurnNumber":0,"moveLocs":["C4","C3"],"movePlas":["B","W"],"nextPla":"B","weight":1.0,"xSize":5,"ySize":5}
{"board":"...../..X../..O../...../...../","hintLoc":"null","initialTurnNumber":2,"moveLocs":["B4"],"movePlas":["W"],"nextPla":"W","weight":1.0,"xSize":5,"ySize":5}
{"board":"...../..X../..O../...../...../","hintLoc":"null","initialTurnNumber":2,"moveLocs":["B4","D3"],"movePlas":["W","B"],"nextPla":"W","weight":1.0,"xSize":5,"ySize":5}
{"board":"...../..X../..O../...../...../","hintLoc":"null","initialTurnNumber":2,"moveLocs":["B4","D3","D4"],"movePlas":["W","B","W"],"nextPla":"W","weight":1.0,"xSize":5,"ySize":5}
{"board":"...../..X../..O../...../...../","hintLoc":"null","initialTurnNumber":2,"moveLocs":["B4","D3","D4","C2"],"movePlas":["W","B","W","B"],"nextPla":"W","weight":1.0,"xSize":5,"ySize":5}
{"board":"...../..X../..O../...../...../","hintLoc":"null","initialTurnNumber":2,"moveLocs":["B4","D3","D4","C2","B3"],"movePlas":["W","B","W","B","W"],"nextPla":"W","weight":1.0,"xSize":5,"ySize":5}
{"board":"...../.OX../..O../...../...../","hintLoc":"null","initialTurnNumber":3,"moveLocs":["D3","D4","C2","B3","D2"],"movePlas":["B","W","B","W","B"],"nextPla":"B","weight":1.0,"xSize":5,"ySize":5}
{"board":"...../.OX../..OX./...../...../","hintLoc":"null","initialTurnNumber":4,"moveLocs":["D4","C2","B3","D2","B2"],"movePlas":["W","B","W","B","W"],"nextPla":"W","weight":1.0,"xSize":5,"ySize":5}
{"board":"...../.XOX./..XO./...../...../","hintLoc":"null","initialTurnNumber":5,"moveLocs":["C2","B3","D2","B2","pass"],"movePlas":["W","B","W","B","W"],"nextPla":"W","weight":1.0,"xSize":5,"ySize":5}
)%%";
    expect(name,out,expected);
  }

  //============================================================================
  //Tests for the tolerateIllegalMoves option of iterAllPositions/iterAllUniquePositions.
  //
  //Note: the SGF traversal always runs under hardcoded rules with multiStoneSuicideLegal=true and KO_SITUATIONAL,
  //so the "multi-stone self-capture when multi-stone-suicide is illegal" sub-case is not reachable through these
  //entry points (such a move is always fully legal under the rules in force). The fullyLegal classification still
  //handles it via ruleSuicideIllegal, this test just doesn't cover it. Superko (which IS in force) is exercised instead.
  {
    const char* name = "Sgf tolerateIllegalMoves option";
    (void)name;

    auto countColor = [](const Board& b, Color c) {
      int n = 0;
      for(int y = 0; y<b.y_size; y++)
        for(int x = 0; x<b.x_size; x++)
          if(b.colors[Location::getLoc(x,y,b.x_size)] == c)
            n++;
      return n;
    };
    auto hasSub = [](const string& haystack, const string& needle) {
      return haystack.find(needle) != string::npos;
    };

    //Run a traversal, capturing samples, the final (current) board at the last sampled node, any warnings printed to
    //stderr, and whether a StringError was thrown.
    auto runTol = [](
      const string& sgfStr, bool tolerate,
      vector<Sgf::PositionSample>& samples, Board& finalBoard, string& warnings, bool& threw
    ) {
      samples.clear();
      threw = false;
      finalBoard = Board();
      std::unique_ptr<Sgf> sgf = Sgf::parse(sgfStr);
      ostringstream errcap;
      std::streambuf* old = cerr.rdbuf(errcap.rdbuf());
      try {
        bool allowGameOver = true;
        bool flipIfPassOrWFirst = false;
        //Use the non-uniqueness traversal so that every node is observable, including moves that recreate an
        //earlier position (e.g. a ko/superko recapture), which the uniqueness filter would otherwise drop.
        sgf->iterAllPositions(
          flipIfPassOrWFirst, allowGameOver, NULL,
          [&](Sgf::PositionSample& s, const BoardHistory& h, const string& c) {
            (void)c;
            samples.push_back(s);
            finalBoard = h.getRecentBoard(0);
          },
          NULL,
          tolerate
        );
      }
      catch(const StringError&) {
        threw = true;
      }
      cerr.rdbuf(old);
      warnings = errcap.str();
    };

    //---- Board::setStonesTolerant low-level correctness ----

    //A legal configuration set via setStonesTolerant must match a normally-built board exactly (hash + liberties),
    //validating the from-scratch chain/hash rebuild.
    {
      Board a(5,5);
      vector<Move> pl;
      pl.push_back(Move(Location::getLoc(2,2,5),P_BLACK));
      pl.push_back(Move(Location::getLoc(2,3,5),P_BLACK));
      pl.push_back(Move(Location::getLoc(3,2,5),P_WHITE));
      int removed = a.setStonesTolerant(pl);
      testAssert(removed == 0);
      Board b(5,5);
      b.setStone(Location::getLoc(2,2,5),P_BLACK);
      b.setStone(Location::getLoc(2,3,5),P_BLACK);
      b.setStone(Location::getLoc(3,2,5),P_WHITE);
      testAssert(a.pos_hash == b.pos_hash);
      testAssert(a.getNumLiberties(Location::getLoc(2,2,5)) == b.getNumLiberties(Location::getLoc(2,2,5)));
      testAssert(a.getNumLiberties(Location::getLoc(3,2,5)) == b.getNumLiberties(Location::getLoc(3,2,5)));
    }
    //After simultaneously removing a zero-liberty stone, the board must match one built from just the survivors.
    {
      Board a(5,5);
      vector<Move> pl;
      pl.push_back(Move(Location::getLoc(2,2,5),P_WHITE)); //C3 (will be captured)
      pl.push_back(Move(Location::getLoc(1,2,5),P_BLACK)); //B3
      pl.push_back(Move(Location::getLoc(3,2,5),P_BLACK)); //D3
      pl.push_back(Move(Location::getLoc(2,1,5),P_BLACK)); //C4
      pl.push_back(Move(Location::getLoc(2,3,5),P_BLACK)); //C2
      int removed = a.setStonesTolerant(pl);
      testAssert(removed == 1);
      Board b(5,5);
      b.setStone(Location::getLoc(1,2,5),P_BLACK);
      b.setStone(Location::getLoc(3,2,5),P_BLACK);
      b.setStone(Location::getLoc(2,1,5),P_BLACK);
      b.setStone(Location::getLoc(2,3,5),P_BLACK);
      testAssert(a.pos_hash == b.pos_hash);
      testAssert(a.colors[Location::getLoc(2,2,5)] == C_EMPTY);
    }

    vector<Sgf::PositionSample> samples;
    Board finalBoard;
    string warnings;
    bool threw;

    //---- Setup stones, which are tolerated regardless of tolerateIllegalMoves ----
    for(bool tolerate: {false,true}) {
      //A single opponent stone with zero liberties is removed, and a warning is issued.
      //White C3 fully surrounded by black B3,C4,C2,D3 -> white removed.
      {
        string sgf = "(;GM[1]FF[4]SZ[5]KM[7]AW[cc]AB[bc][cb][cd][dc])";
        runTol(sgf, tolerate, samples, finalBoard, warnings, threw);
        testAssert(!threw);
        testAssert(hasSub(warnings, "Removed stones that have no liberties: C3\n"));
        testAssert(countColor(finalBoard, P_WHITE) == 0);
        testAssert(countColor(finalBoard, P_BLACK) == 4);
      }

      //Two touching opposing groups that both have zero liberties are both removed simultaneously.
      //On a 2x2 board, black A1,A2 and white B1,B2 mutually enclose each other -> all four removed.
      {
        string sgf = "(;GM[1]FF[4]SZ[2]KM[7]AB[aa][ab]AW[ba][bb])";
        runTol(sgf, tolerate, samples, finalBoard, warnings, threw);
        testAssert(!threw);
        testAssert(hasSub(warnings, "Removed stones that have no liberties: A2 B2 A1 B1\n"));
        testAssert(countColor(finalBoard, P_WHITE) == 0);
        testAssert(countColor(finalBoard, P_BLACK) == 0);
      }

      //A legal setup removes nothing and warns nothing, even if it repeats a stone.
      {
        string sgf = "(;GM[1]FF[4]SZ[5]KM[7]AW[cc]AB[bc][cb][cb])";
        runTol(sgf, tolerate, samples, finalBoard, warnings, threw);
        testAssert(!threw);
        testAssert(warnings.size() == 0);
        testAssert(countColor(finalBoard, P_WHITE) == 1);
        testAssert(countColor(finalBoard, P_BLACK) == 2);
      }

      //Different colors at one location: warns, and the last one applies, in the order AB, AW, AE.
      {
        string sgf = "(;GM[1]FF[4]SZ[5]KM[7]AB[aa][bb][cc]AW[bb][cc]AE[cc])";
        runTol(sgf, tolerate, samples, finalBoard, warnings, threw);
        testAssert(!threw);
        testAssert(hasSub(warnings, "using the last one for each of: B4 C3\n"));
        testAssert(!hasSub(warnings, "Removed"));
        testAssert(countColor(finalBoard, P_WHITE) == 1);
        testAssert(countColor(finalBoard, P_BLACK) == 1);
      }

      //An edit partway through a game can remove stones that were already on the board, and the game continues.
      {
        string sgf = "(;GM[1]FF[4]SZ[5]KM[7];B[ee];W[cc];B[];W[];B[];W[];AB[bc][cb][cd][dc][ea];W[aa])";
        runTol(sgf, tolerate, samples, finalBoard, warnings, threw);
        testAssert(!threw);
        testAssert(hasSub(warnings, "forward 7: Removed stones that have no liberties: C3\n"));
        testAssert(samples.size() == 9);
        testAssert(samples.back().moves.size() == 1);
        //Six moves, plus half of the net change of four stones from adding five and removing one.
        testAssert(samples.back().initialTurnNumber == 8);
        testAssert(countColor(finalBoard, P_WHITE) == 1);
        testAssert(countColor(finalBoard, P_BLACK) == 6);
      }
    }

    //---- CompactSgf ----
    {
      std::unique_ptr<CompactSgf> sgf = CompactSgf::parse("(;GM[1]FF[4]SZ[5]KM[7]AW[cc][aa]AB[bc][cb][cd][dc][aa];B[cc])");
      const vector<string> setupWarnings = sgf->getInitialSetupWarnings();
      testAssert(setupWarnings.size() == 2);
      testAssert(hasSub(setupWarnings[0], ": A5"));
      testAssert(hasSub(setupWarnings[1], ": C3"));
      Board board;
      Player nextPla;
      BoardHistory hist;
      sgf->setupInitialBoardAndHist(Rules::getTrompTaylorish(),board,nextPla,hist,BoardHistoryModes(),false);
      testAssert(countColor(board, P_WHITE) == 1);
      testAssert(countColor(board, P_BLACK) == 4);
      testAssert(nextPla == P_BLACK);
    }
    testAssert(CompactSgf::parse("(;GM[1]FF[4]SZ[5]KM[7]AW[cc]AB[bc][cb][cb])")->getInitialSetupWarnings().size() == 0);

    //---- tolerateIllegalMoves==true, played moves ----

    //Fully legal moves: played, no warnings, history carried through.
    {
      string sgf = "(;GM[1]FF[4]SZ[5]KM[7];B[cc];W[dc];B[cd];W[dd])";
      runTol(sgf, true, samples, finalBoard, warnings, threw);
      testAssert(!threw);
      testAssert(warnings.size() == 0);
      testAssert(samples.size() == 5); //empty root + 4 moves
      testAssert(samples.back().moves.size() == 4); //history carried through, never interrupted
      testAssert(samples.back().initialTurnNumber == 0);
      testAssert(countColor(finalBoard, P_BLACK) == 2 && countColor(finalBoard, P_WHITE) == 2);
    }

    //Illegal even under tolerance (single-stone suicide): skipped, warns, board unchanged.
    //White surrounds C3, then black plays C3 (single-stone self-capture).
    {
      string sgf = "(;GM[1]FF[4]SZ[5]KM[7]AW[bc][cb][cd][dc];B[cc])";
      runTol(sgf, true, samples, finalBoard, warnings, threw);
      testAssert(!threw);
      testAssert(hasSub(warnings, "Skipping illegal move"));
      //Move was skipped: board still just the four surrounding white stones, no black stone.
      testAssert(countColor(finalBoard, P_WHITE) == 4);
      testAssert(countColor(finalBoard, P_BLACK) == 0);
    }

    //Simple ko violation (tolerant-legal): played, warns, history interrupted.
    //White captures at B2 making a ko, then black immediately recaptures B2.
    {
      string sgf = "(;GM[1]FF[4]SZ[5]KM[7]PL[W]AW[bc][ad][be]AB[cc][bd][dd][ce];W[cd];B[bd])";
      runTol(sgf, true, samples, finalBoard, warnings, threw);
      testAssert(!threw);
      testAssert(hasSub(warnings, "Tolerating simple ko violation"));
      testAssert(!hasSub(warnings, "Skipping illegal move"));
      //History is interrupted *before* the ko-violating move, which is then replayed as the sole move of fresh history.
      testAssert(samples.back().moves.size() == 1);
    }

    //Superko violation that is NOT a simple ko (tolerant-legal): played, NO warning, history interrupted.
    //White captures at B2 (ko), both pass (clearing the simple ko ban), then black recaptures B2, which recreates
    //an earlier whole-board position with the same player to move -> situational superko, but not simple ko.
    {
      string sgf = "(;GM[1]FF[4]SZ[5]KM[7]PL[W]AW[bc][ad][be]AB[cc][bd][dd][ce];W[cd];B[];W[];B[bd])";
      runTol(sgf, true, samples, finalBoard, warnings, threw);
      testAssert(!threw);
      testAssert(warnings.size() == 0); //tolerated superko is silent
      //History interrupted *before* the recapture, which is then replayed as the sole move of fresh history.
      testAssert(samples.back().moves.size() == 1);
      //The recapture restores the original setup position: black C3,B2,D2,C1 and white B3,A2,B1.
      testAssert(countColor(finalBoard, P_BLACK) == 4 && countColor(finalBoard, P_WHITE) == 3);
    }

    //---- tolerateIllegalMoves==false, played moves ----

    //Fully legal moves: handled normally (no throw, history carried through).
    {
      string sgf = "(;GM[1]FF[4]SZ[5]KM[7];B[cc];W[dc];B[cd];W[dd])";
      runTol(sgf, false, samples, finalBoard, warnings, threw);
      testAssert(!threw);
      testAssert(samples.back().moves.size() == 4);
      testAssert(samples.back().initialTurnNumber == 0);
    }

    //Illegal under tolerance (single-stone suicide): throws.
    {
      string sgf = "(;GM[1]FF[4]SZ[5]KM[7]AW[bc][cb][cd][dc];B[cc])";
      runTol(sgf, false, samples, finalBoard, warnings, threw);
      testAssert(threw);
    }

    //Simple ko violation: throws.
    {
      string sgf = "(;GM[1]FF[4]SZ[5]KM[7]PL[W]AW[bc][ad][be]AB[cc][bd][dd][ce];W[cd];B[bd])";
      runTol(sgf, false, samples, finalBoard, warnings, threw);
      testAssert(threw);
    }

    //Superko (not simple ko) violation: does NOT throw, the move is played but interrupts history.
    {
      string sgf = "(;GM[1]FF[4]SZ[5]KM[7]PL[W]AW[bc][ad][be]AB[cc][bd][dd][ce];W[cd];B[];W[];B[bd])";
      runTol(sgf, false, samples, finalBoard, warnings, threw);
      testAssert(!threw);
      testAssert(warnings.size() == 0);
      //History interrupted *before* the recapture, which is then replayed as the sole move of fresh history.
      testAssert(samples.back().moves.size() == 1);
      testAssert(countColor(finalBoard, P_BLACK) == 4 && countColor(finalBoard, P_WHITE) == 3);
    }

    //---- Discrimination: how a superko violation vs a suicide violation each reset history differ ----
    //
    //Both a superko violation and a self-capture are "illegal but tolerated", and both reset history. But the
    //handling differs by design (see iterAllPositionsHelper):
    //  * A superko (or simple-ko, or out-of-turn) violation is a normal board transition that is only illegal due
    //    to history/turn-order, so the move IS played and recorded as the sole move of a freshly-reset history
    //    (interrupt BEFORE): the violating move shows up in the emitted sample.
    //  * A self-capture's board transition is degenerate (the played group vanishes), so we do not want to record
    //    a move whose own stone disappears. Single-stone self-capture (the only self-capture reachable here, since
    //    the traversal runs with multiStoneSuicideLegal=true) is illegal-under-tolerance and is therefore SKIPPED
    //    entirely: the move is NOT played and NOT emitted, the board is left unchanged, and history is reset.
    //
    //So the discriminating observable is whether the violating move appears in the output at all.
    {
      //Superko violation: the recapture B[bd] is emitted as a played move on fresh history.
      string superkoSgf = "(;GM[1]FF[4]SZ[5]KM[7]PL[W]AW[bc][ad][be]AB[cc][bd][dd][ce];W[cd];B[];W[];B[bd])";
      runTol(superkoSgf, true, samples, finalBoard, warnings, threw);
      testAssert(!threw);
      Loc bd = Location::ofString("B2", finalBoard); //SGF "bd": col b(=B), row index d(=3) -> display row 5-3=2 -> B2
      bool superkoMoveEmitted = false;
      for(const Sgf::PositionSample& s : samples)
        if(s.moves.size() == 1 && s.moves[0].loc == bd)
          superkoMoveEmitted = true;
      testAssert(superkoMoveEmitted);                 //superko violation: move played + recorded
      testAssert(countColor(finalBoard, P_BLACK) == 4 && countColor(finalBoard, P_WHITE) == 3);

      //Single-stone self-capture: the suicide move C3 is skipped, never played, never emitted; board unchanged.
      string suicideSgf = "(;GM[1]FF[4]SZ[5]KM[7]AW[bc][cb][cd][dc];B[cc])";
      runTol(suicideSgf, true, samples, finalBoard, warnings, threw);
      testAssert(!threw);
      Loc cc = Location::ofString("C3", finalBoard);
      bool suicideMoveEmitted = false;
      for(const Sgf::PositionSample& s : samples)
        for(const Move& m : s.moves)
          if(m.loc == cc)
            suicideMoveEmitted = true;
      testAssert(!suicideMoveEmitted);                //suicide violation: move skipped, never recorded
      testAssert(finalBoard.colors[cc] == C_EMPTY);   //board unchanged - no stone at the self-capture point
      testAssert(countColor(finalBoard, P_WHITE) == 4 && countColor(finalBoard, P_BLACK) == 0);
    }

    cout << "Sgf tolerateIllegalMoves tests passed" << endl;
  }

  {
    //Passes marked with a single triangle and "Pass for ko" in the comment record the marked location, case-insensitively.
    //Other marks on passes are ignored.
    std::unique_ptr<CompactSgf> sgf = CompactSgf::parse(
      "(;FF[4]GM[1]SZ[9];B[cc];W[]TR[dd]C[Pass for ko 0.50 0.50 0.00 0.0 v=100];B[]TR[ee]C[some PASS FOR KO text]"
      ";W[]TR[dd]C[just a comment];B[]TR[dd][ee]C[Pass for ko];W[]TR[dd];B[]C[Pass for ko];W[]TR[zz]C[Pass for ko])"
    );
    testAssert(sgf->moves.size() == 8 && sgf->passForKoLocs.size() == 8);
    testAssert(sgf->moves[0].loc == Location::getLoc(2,2,9) && sgf->passForKoLocs[0] == Board::NULL_LOC);
    testAssert(sgf->moves[1].loc == Board::PASS_LOC && sgf->passForKoLocs[1] == Location::getLoc(3,3,9));
    testAssert(sgf->moves[2].loc == Board::PASS_LOC && sgf->passForKoLocs[2] == Location::getLoc(4,4,9));
    for(int i = 3; i<8; i++)
      testAssert(sgf->moves[i].loc == Board::PASS_LOC && sgf->passForKoLocs[i] == Board::NULL_LOC);

    //A marked location that is not a legal pass for ko in the replayed position is replayed as a pass, not as a stone.
    sgf = CompactSgf::parse("(;FF[4]GM[1]SZ[9]RU[Japanese]KM[6.5];B[cc];W[]TR[ee]C[Pass for ko];B[dd])");
    Board board;
    Player nextPla;
    BoardHistory hist;
    sgf->setupBoardAndHistTolerant(sgf->getRulesOrFail(),board,nextPla,hist,sgf->moves.size(),false,BoardHistoryModes());
    testAssert(hist.moveHistory.size() == 3);
    testAssert(hist.moveHistory[1].loc == Board::PASS_LOC);
    testAssert(board.colors[Location::getLoc(4,4,9)] == C_EMPTY);
  }

  {
    //A real pass for ko in the cleanup phase round-trips through writing and reading an SGF.
    Board board = Board::parseBoard(5,5,R"%%(
.xo..
xo.o.
.xo..
.....
.....
)%%");
    Rules rules = Rules::parseRules("japanese");
    BoardHistory hist(board,P_BLACK,rules,0,BoardHistoryModes());
    Loc koCapture = Location::getLoc(2,1,5);
    Loc koRecapture = Location::getLoc(1,1,5);
    hist.makeBoardMoveAssumeLegal(board,Board::PASS_LOC,P_BLACK,NULL);
    hist.makeBoardMoveAssumeLegal(board,Board::PASS_LOC,P_WHITE,NULL);
    testAssert(hist.encorePhase == 1);
    testAssert(hist.isLegal(board,koCapture,P_BLACK));
    hist.makeBoardMoveAssumeLegal(board,koCapture,P_BLACK,NULL);
    testAssert(hist.isPassForKo(board,koRecapture,P_WHITE));
    hist.makeBoardMoveAssumeLegal(board,koRecapture,P_WHITE,NULL);
    hist.makeBoardMoveAssumeLegal(board,Board::PASS_LOC,P_BLACK,NULL);

    ostringstream sgfOut;
    WriteSgf::writeSgf(sgfOut,"foo","bar",hist,NULL,false,false);
    std::unique_ptr<CompactSgf> sgf = CompactSgf::parse(sgfOut.str());
    testAssert(sgf->moves.size() == 5);
    testAssert(sgf->moves[3].loc == Board::PASS_LOC && sgf->passForKoLocs[3] == koRecapture);

    Board board2;
    Player nextPla2;
    BoardHistory hist2;
    sgf->setupBoardAndHistTolerant(sgf->getRulesOrFail(),board2,nextPla2,hist2,sgf->moves.size(),false,BoardHistoryModes());
    testAssert(hist2.moveHistory.size() == hist.moveHistory.size());
    for(size_t i = 0; i<hist.moveHistory.size(); i++)
      testAssert(hist2.moveHistory[i].loc == hist.moveHistory[i].loc && hist2.moveHistory[i].pla == hist.moveHistory[i].pla);
    testAssert(board2.pos_hash == board.pos_hash);
    testAssert(hist2.encorePhase == hist.encorePhase);
  }

  {
    //A game that self-play started directly in a cleanup phase replays starting in that phase.
    std::unique_ptr<CompactSgf> sgf = CompactSgf::parse(
      "(;FF[4]GM[1]SZ[5]RU[Japanese]KM[0.5]AB[ba][ab][bc]AW[ca][bb][db][cc]C[startTurnIdx=0,gtype=cleanuptraining,beganInEncorePhase=2];B[cb])"
    );
    testAssert(sgf->getBeganInEncorePhase() == 2);
    Board board;
    Player nextPla;
    BoardHistory hist;
    sgf->setupInitialBoardAndHist(sgf->getRulesOrFail(),board,nextPla,hist,BoardHistoryModes(),true);
    testAssert(hist.encorePhase == 2 && hist.initialEncorePhase == 2);
    sgf->setupInitialBoardAndHist(sgf->getRulesOrFail(),board,nextPla,hist,BoardHistoryModes(),false);
    testAssert(hist.encorePhase == 0);
    sgf->setupInitialBoardAndHist(Rules::parseRules("chinese"),board,nextPla,hist,BoardHistoryModes(),true);
    testAssert(hist.encorePhase == 0);
  }

  {
    //Replaying while preventing cleanup phases also ignores a recorded starting cleanup phase, and a marked pass
    //for ko is then an ordinary pass.
    std::unique_ptr<CompactSgf> sgf = CompactSgf::parse(
      "(;FF[4]GM[1]SZ[9]KM[6.5]RU[Japanese]AB[ce][dd][df]AW[fe][ed][ef][de]C[beganInEncorePhase=1];B[ee];W[]TR[de]C[Pass for ko];B[ia])"
    );
    Loc koLoc = Location::getLoc(3,4,9);
    Board board;
    Player nextPla;
    BoardHistory hist;
    sgf->setupBoardAndHistTolerant(sgf->getRulesOrFail(),board,nextPla,hist,sgf->moves.size(),false,BoardHistoryModes());
    testAssert(hist.initialEncorePhase == 1 && hist.encorePhase == 1);
    testAssert(hist.moveHistory[1].loc == koLoc);
    sgf->setupBoardAndHistTolerant(sgf->getRulesOrFail(),board,nextPla,hist,sgf->moves.size(),true,BoardHistoryModes());
    testAssert(hist.initialEncorePhase == 0 && hist.encorePhase == 0);
    testAssert(hist.moveHistory[1].loc == Board::PASS_LOC);
    testAssert(board.colors[koLoc] == C_EMPTY);
    cout << "Sgf pass for ko and cleanup phase tests passed" << endl;
  }

  {
    //Start position weights must be in the ranges self-play requires.
    auto isValid = [](const string& extraFields) {
      Sgf::PositionSample sample = Sgf::PositionSample::ofJsonLine(
        "{\"xSize\":9,\"ySize\":9,\"board\":\"" + Board::toStringSimple(Board(9,9),'/') + "\",\"nextPla\":\"B\",\"moveLocs\":[],\"movePlas\":[],"
        "\"initialTurnNumber\":0,\"hintLoc\":\"\"" + extraFields + "}"
      );
      string errorMessage;
      return sample.hasValidWeights(errorMessage);
    };
    testAssert(isValid(""));
    testAssert(isValid(",\"weight\":0,\"trainingWeight\":4.99"));
    testAssert(!isValid(",\"weight\":-1"));
    testAssert(!isValid(",\"trainingWeight\":0"));
    testAssert(!isValid(",\"trainingWeight\":5"));
    testAssert(!isValid(",\"trainingWeight\":-0.5"));
    cout << "Sgf position sample weight validation tests passed" << endl;
  }

  {
    //Unique position sampling: a node that changes nothing still gets a sample (normally dropped as a duplicate),
    //and a position seen only in %NOSAMPLE% nodes does not count as seen for later nodes.
    auto sampledComments = [](const string& sgfStr, bool hashComments) {
      std::unique_ptr<Sgf> sgf = Sgf::parse(sgfStr);
      std::set<Hash128> uniqueHashes;
      vector<string> comments;
      sgf->iterAllUniquePositions(
        uniqueHashes, hashComments, false, false, false, NULL,
        [&comments](Sgf::PositionSample&, const BoardHistory&, const string& c) { comments.push_back(c); }
      );
      return comments;
    };
    //Setup marked %NOSAMPLE%, then a node that only repeats PL[B] with a marker: the marked node is sampled.
    string pastNoSample = "(;GM[1]FF[4]SZ[9]AB[cc]C[%NOSAMPLE%];C[%SAMPLELIGHT%]PL[B])";
    testAssert((sampledComments(pastNoSample,false) == vector<string>{"%NOSAMPLE%","%SAMPLELIGHT%"}));
    testAssert((sampledComments(pastNoSample,true) == vector<string>{"%NOSAMPLE%","%SAMPLELIGHT%"}));
    //Without %NOSAMPLE%, the node that changes nothing duplicates the setup's sample unless comments are hashed.
    string plainSetup = "(;GM[1]FF[4]SZ[9]AB[cc];C[%SAMPLE%]PL[B])";
    testAssert((sampledComments(plainSetup,false) == vector<string>{""}));
    testAssert((sampledComments(plainSetup,true) == vector<string>{"","%SAMPLE%"}));
    //The same position reached in two branches, first in a %NOSAMPLE% node: the second branch is still sampled.
    string twoBranches = "(;GM[1]FF[4]SZ[9](;B[cc]C[%NOSAMPLE%])(;B[cc]))";
    testAssert((sampledComments(twoBranches,false) == vector<string>{"","%NOSAMPLE%",""}));
    //A node that changes nothing and has neither PL nor a %MARKER% (here a result comment after a resignation) is
    //not sampled, even with comments hashed.
    string trailingComment = "(;GM[1]FF[4]SZ[9];B[cc]C[0.6 v=100];C[0.6 v=100 result=B+R])";
    testAssert((sampledComments(trailingComment,true) == vector<string>{"","0.6 v=100"}));
    string markerOnly = "(;GM[1]FF[4]SZ[9];B[cc]C[0.6 v=100];C[50% chance %SAMPLE%])";
    testAssert((sampledComments(markerOnly,true) == vector<string>{"","0.6 v=100","50% chance %SAMPLE%"}));
    //A %NOSAMPLE% position is itself still delivered only once.
    string noSampleTwice = "(;GM[1]FF[4]SZ[9](;B[cc]C[%NOSAMPLE%])(;B[cc]C[%NOSAMPLE%]))";
    testAssert((sampledComments(noSampleTwice,false) == vector<string>{"","%NOSAMPLE%"}));
    cout << "Sgf unique sampling of unchanged nodes and %NOSAMPLE% positions tests passed" << endl;
  }

  {
    //Komi outside the range accepted elsewhere is a parse error rather than undefined behavior.
    auto komiFails = [](const string& km) {
      std::unique_ptr<CompactSgf> sgf = CompactSgf::parse("(;FF[4]GM[1]SZ[9]KM[" + km + "])");
      try {
        sgf->getRulesOrFailAllowUnspecified(Rules());
      }
      catch(const StringError&) {
        return true;
      }
      return false;
    };
    testAssert(!komiFails("6.5"));
    testAssert(!komiFails("-400"));
    testAssert(komiFails("1e20"));
    testAssert(komiFails("-500"));
    testAssert(komiFails("nan"));

    //foxwq and SGFC files write komi such as 7.5 as KM[750]. The range is that of the decoded komi.
    auto foxKomi = [](const string& km) {
      std::unique_ptr<CompactSgf> sgf = CompactSgf::parse("(;FF[4]GM[1]SZ[9]AP[foxwq]KM[" + km + "])");
      return sgf->getRulesOrFailAllowUnspecified(Rules()).komi;
    };
    testAssert(foxKomi("175") == 3.5f);
    testAssert(foxKomi("225") == 4.5f);
    testAssert(foxKomi("450") == 4.5f);
    testAssert(foxKomi("275") == 5.5f);
    testAssert(foxKomi("375") == 7.5f);
    testAssert(foxKomi("550") == 5.5f);
    testAssert(foxKomi("650") == 6.5f);
    testAssert(foxKomi("700") == 7.0f);
    testAssert(foxKomi("750") == 7.5f);
    testAssert(foxKomi("7.5") == 7.5f);
    //They may also write an ordinary komi, which is used as is.
    testAssert(foxKomi("5.5") == 5.5f);
    testAssert(foxKomi("0.5") == 0.5f);
    testAssert(foxKomi("6") == 6.0f);
    testAssert(foxKomi("0") == 0.0f);
    testAssert(foxKomi("-5.5") == -5.5f);
    cout << "Sgf komi range tests passed" << endl;
  }

  {
    //SGFs written without self-play game data still read back with the right first player and starting phase.
    auto roundTrip = [](const BoardHistory& hist, string& sgfStr) {
      ostringstream out2;
      WriteSgf::writeSgf(out2,"foo","bar",hist,NULL,false,false);
      sgfStr = out2.str();
      std::unique_ptr<CompactSgf> sgf = CompactSgf::parse(sgfStr);
      Board board;
      Player nextPla;
      BoardHistory hist2;
      sgf->setupBoardAndHistTolerant(sgf->getRulesOrFail(),board,nextPla,hist2,sgf->moves.size(),false,BoardHistoryModes());
      return hist2;
    };
    string sgfStr;

    //White to move, no moves, and setup stones of both colors.
    Board board = Board::parseBoard(5,5,R"%%(
.x...
.o...
.....
.....
.....
)%%");
    BoardHistory hist(board,P_WHITE,Rules::parseRules("chinese"),0,BoardHistoryModes());
    BoardHistory hist2 = roundTrip(hist,sgfStr);
    testAssert(sgfStr.find("PL[W]") != string::npos);
    testAssert(hist2.initialPla == P_WHITE);

    //An ordinary game needs no PL.
    Board emptyBoard(5,5);
    BoardHistory normalHist(emptyBoard,P_BLACK,Rules::parseRules("chinese"),0,BoardHistoryModes());
    normalHist.makeBoardMoveAssumeLegal(emptyBoard,Location::getLoc(2,2,5),P_BLACK,NULL);
    roundTrip(normalHist,sgfStr);
    testAssert(sgfStr.find("PL[") == string::npos);

    //A history that starts in a cleanup phase.
    Board encoreBoard = board;
    BoardHistory encoreHist(encoreBoard,P_BLACK,Rules::parseRules("japanese"),1,BoardHistoryModes());
    encoreHist.makeBoardMoveAssumeLegal(encoreBoard,Location::getLoc(3,3,5),P_BLACK,NULL);
    hist2 = roundTrip(encoreHist,sgfStr);
    testAssert(sgfStr.find("beganInEncorePhase=1") != string::npos);
    testAssert(hist2.initialEncorePhase == 1);
    testAssert(hist2.encorePhase == encoreHist.encorePhase);
    cout << "Sgf first player and starting phase round trip tests passed" << endl;
  }

  {
    //Writing a game given by its moves rather than by one history, as GTP does for its game record.
    Board board = Board::parseBoard(9,9,R"%%(
.........
.........
.........
.........
....x....
.........
..o......
.........
.........
)%%");
    auto loc = [](int x, int y) { return Location::getLoc(x,y,9); };
    //White moves first although black was to move, and black later moves twice in a row.
    vector<Move> moves = {
      Move(loc(6,2),P_WHITE), Move(loc(6,6),P_BLACK), Move(loc(3,5),P_BLACK), Move(Board::PASS_LOC,P_WHITE), Move(loc(2,2),P_BLACK)
    };
    vector<Loc> passForKoLocs = {Board::NULL_LOC, Board::NULL_LOC, Board::NULL_LOC, loc(3,4), Board::NULL_LOC};
    //Only the rules, the result and how handicap is counted come from endHist.
    BoardHistory endHist(board,P_BLACK,Rules::parseRules("japanese"),0,BoardHistoryModes());
    endHist.setAssumeMultipleStartingBlackMovesAreHandicap(true);

    ostringstream sgfOut;
    WriteSgf::writeSgfForMoves(sgfOut,"","",endHist,board,P_BLACK,1,moves,passForKoLocs,false,std::numeric_limits<double>::quiet_NaN());
    string sgfStr = sgfOut.str();
    testAssert(sgfStr.find("PL[B]") != string::npos);
    testAssert(sgfStr.find("HA[0]") != string::npos);
    testAssert(sgfStr.find("beganInEncorePhase=1") != string::npos);
    testAssert(sgfStr.find(";B[gg];B[df];W[]TR[de]") != string::npos);

    std::unique_ptr<CompactSgf> sgf = CompactSgf::parse(sgfStr);
    testAssert(sgf->getBeganInEncorePhase() == 1);
    testAssert(sgf->moves.size() == moves.size());
    for(size_t i = 0; i<moves.size(); i++) {
      testAssert(sgf->moves[i].loc == moves[i].loc && sgf->moves[i].pla == moves[i].pla);
      testAssert(sgf->passForKoLocs[i] == passForKoLocs[i]);
    }

    //Handicap stones played as consecutive black moves are counted from the moves, even if endHist has none.
    Board emptyBoard(9,9);
    vector<Move> handicapMoves = {
      Move(loc(2,2),P_BLACK), Move(loc(6,6),P_BLACK), Move(loc(2,6),P_BLACK), Move(loc(6,2),P_WHITE)
    };
    vector<Loc> noPassForKoLocs(handicapMoves.size(),Board::NULL_LOC);
    ostringstream handicapSgfOut;
    WriteSgf::writeSgfForMoves(
      handicapSgfOut,"","",endHist,emptyBoard,P_BLACK,0,handicapMoves,noPassForKoLocs,false,std::numeric_limits<double>::quiet_NaN()
    );
    testAssert(handicapSgfOut.str().find("HA[3]") != string::npos);
    testAssert(handicapSgfOut.str().find("PL[") == string::npos);
    testAssert(handicapSgfOut.str().find("TR[") == string::npos);
    testAssert(handicapSgfOut.str().find("beganInEncorePhase") == string::npos);

    //If endHist does not count black's opening moves as handicap, neither does the sgf.
    endHist.setAssumeMultipleStartingBlackMovesAreHandicap(false);
    ostringstream noHandicapSgfOut;
    WriteSgf::writeSgfForMoves(
      noHandicapSgfOut,"","",endHist,emptyBoard,P_BLACK,0,handicapMoves,noPassForKoLocs,false,std::numeric_limits<double>::quiet_NaN()
    );
    testAssert(noHandicapSgfOut.str().find("HA[0]") != string::npos);
    cout << "Sgf writing a game from its moves tests passed" << endl;
  }

}


// Some tests that depend on files on disk in the repo.
void Tests::runSgfFileTests() {
  std::unique_ptr<Sgf> sgf = Sgf::loadFile("tests/data/foxlike.sgf");
  testAssert(sgf->getXYSize().x == 19);
  testAssert(sgf->getXYSize().y == 19);
  testAssert(sgf->getKomiOrFail() == 6.5f);
  testAssert(sgf->hasRules() == true);
  testAssert(sgf->getRulesOrFail().equalsIgnoringKomi(Rules::parseRules("chinese")));
  testAssert(sgf->getHandicapValue() == 2);
  testAssert(sgf->getSgfWinner() == C_EMPTY);
  testAssert(sgf->getPlayerName(P_BLACK) == "testname1");
  testAssert(sgf->getPlayerName(P_WHITE) == "testname2");
  testAssert(sgf->getRank(P_BLACK) == 2);
  testAssert(sgf->getRank(P_WHITE) == 4);
  cout << "SgfFileTests ok" << endl;
}

