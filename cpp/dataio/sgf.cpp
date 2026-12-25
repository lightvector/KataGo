#include "../dataio/sgf.h"

#include "../core/fileutils.h"
#include "../core/test.h"
#include "../core/sha2.h"
#include "../dataio/files.h"
#include "../program/playutils.h"

#include "../external/nlohmann_json/json.hpp"

#include "../core/using.h"
using json = nlohmann::json;

SgfNode::SgfNode()
  :props(nullptr),move(0,0,C_EMPTY)
{}
SgfNode::SgfNode(const SgfNode& other)
  :props(nullptr),move(0,0,C_EMPTY)
{
  if(other.props != nullptr)
    props = std::make_unique<std::map<string,vector<string>>>(*(other.props));
  move = other.move;
}
SgfNode::SgfNode(SgfNode&& other) noexcept
  :props(nullptr),move(0,0,C_EMPTY)
{
  props = std::move(other.props);
  other.props = nullptr;
  move = other.move;
}
SgfNode::~SgfNode()
{
}

SgfNode& SgfNode::operator=(const SgfNode& other) {
  if(this == &other)
    return *this;
  if(other.props != nullptr)
    props = std::make_unique<std::map<string,vector<string>>>(*(other.props));
  else
    props = nullptr;
  move = other.move;
  return *this;
}
SgfNode& SgfNode::operator=(SgfNode&& other) noexcept {
  props = std::move(other.props);
  other.props = nullptr;
  move = other.move;
  return *this;
}


static void propertyFail(const string& msg) {
  throw IOError(msg);
}
static void propertyFail(const char* msg) {
  propertyFail(string(msg));
}

static int parseSgfCoord(char c) {
  if(c >= 'a' && c <= 'z')
    return (int)c - (int)'a';
  if(c >= 'A' && c <= 'Z')
    return (int)c - (int)'A' + 26;
  return -1;
}

//MoveNoBSize uses only single bytes
//If both coords are COORD_MAX, that indicates pass
static const int COORD_MAX = 128;

static MoveNoBSize parseSgfLocOrPassNoSize(const string& s, Player pla) {
  if(s.length() == 0)
    return MoveNoBSize(COORD_MAX,COORD_MAX,pla);
  if(s.length() != 2)
    propertyFail("Invalid location: " + s);

  int x = parseSgfCoord(s[0]);
  int y = parseSgfCoord(s[1]);

  if(x < 0 || y < 0 || x >= COORD_MAX || y >= COORD_MAX)
    propertyFail("Invalid location: " + s);
  return MoveNoBSize(x,y,pla);
}

static Loc parseSgfLoc(const string& s, int xSize, int ySize) {
  if(s.length() != 2)
    propertyFail("Invalid location: " + s);

  int x = parseSgfCoord(s[0]);
  int y = parseSgfCoord(s[1]);

  if(x < 0 || x >= xSize || y < 0 || y >= ySize)
    propertyFail("Invalid location: " + s);
  return Location::getLoc(x,y,xSize);
}

static void parseSgfLocRectangle(const string& s, int xSize, int ySize, int& x1, int& y1, int& x2, int& y2) {
  if(contains(s,':')) {
    if(s.length() != 5 || s[2] != ':')
      propertyFail("Invalid location rect: " + s);
    x1 = parseSgfCoord(s[0]);
    y1 = parseSgfCoord(s[1]);
    x2 = parseSgfCoord(s[3]);
    y2 = parseSgfCoord(s[4]);
  }
  else {
    if(s.length() != 2)
      propertyFail("Invalid location: " + s);

    x1 = parseSgfCoord(s[0]);
    y1 = parseSgfCoord(s[1]);
    x2 = x1;
    y2 = y1;
  }
  if(x1 < 0 || x1 >= xSize || y1 < 0 || y1 >= ySize ||
     x2 < 0 || x2 >= xSize || y2 < 0 || y2 >= ySize ||
     x1 > x2 || y1 > y2)
    propertyFail("Invalid location or location rect: " + s);
}

static Loc parseSgfLocOrPass(const string& s, int xSize, int ySize) {
  if(s.length() == 0 || (s == "tt" && (xSize <= 19 || ySize <= 19)))
    return Board::PASS_LOC;
  return parseSgfLoc(s,xSize,ySize);
}

static void writeSgfLoc(ostream& out, Loc loc, int xSize, int ySize) {
  if(xSize >= 53 || ySize >= 53)
    throw StringError("Writing coordinates for SGF files for board sizes >= 53 is not implemented");
  if(loc == Board::PASS_LOC || loc == Board::NULL_LOC)
    return;
  int x = Location::getX(loc,xSize);
  int y = Location::getY(loc,xSize);
  const char* chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
  out << chars[x];
  out << chars[y];
}

bool SgfNode::hasProperty(const char* key) const {
  if(props == nullptr)
    return false;
  return contains(*props,key);
}
bool SgfNode::hasProperty(const string& key) const {
  return hasProperty(key.c_str());
}

string SgfNode::getSingleProperty(const char* key) const {
  if(props == nullptr)
    propertyFail("SGF does not contain property: " + string(key));
  if(!contains(*props,key))
    propertyFail("SGF does not contain property: " + string(key));
  const vector<string>& prop = map_get(*props,key);
  if(prop.size() != 1)
    propertyFail("SGF property is not a singleton: " + string(key));
  return prop[0];
}
string SgfNode::getSingleProperty(const string& key) const {
  return getSingleProperty(key.c_str());
}

const vector<string> SgfNode::getProperties(const char* key) const {
  if(props == nullptr)
    propertyFail("SGF does not contain property: " + string(key));
  if(!contains(*props,key))
    propertyFail("SGF does not contain property: " + string(key));
  return map_get(*props,key);
}
const vector<string> SgfNode::getProperties(const string& key) const {
  return getProperties(key.c_str());
}

void SgfNode::addProperty(const string& key, const string& value) {
  if(props == nullptr)
    props = std::make_unique<std::map<string,vector<string>>>();
  vector<string>& contents = (*props)[key];
  contents.push_back(value);
}

void SgfNode::appendComment(const string& value) {
  if(props == nullptr)
    props = std::make_unique<std::map<string,vector<string>>>();
  vector<string>& contents = (*props)["C"];
  if(contents.size() == 0)
    contents.push_back(value);
  else {
    contents[contents.size()-1] = contents[contents.size()-1] + value;
  }
}

bool SgfNode::hasPlacements() const {
  return props != nullptr && (contains(*props,"AB") || contains(*props,"AW") || contains(*props,"AE"));
}

void SgfNode::accumPlacements(vector<Move>& moves, int xSize, int ySize) const {
  if(props == nullptr)
    return;

  auto handleRectangleList = [&](const vector<string>& elts, Player color) {
    size_t len = elts.size();
    for(size_t i = 0; i<len; i++) {
      int x1; int y1;
      int x2; int y2;
      parseSgfLocRectangle(elts[i],xSize,ySize,x1,y1,x2,y2);
      for(int x = x1; x <= x2; x++) {
        for(int y = y1; y <= y2; y++) {
          Loc loc = Location::getLoc(x,y,xSize);
          moves.emplace_back(loc,color);
        }
      }
    }
  };

  if(contains(*props,"AB")) {
    const vector<string>& ab = map_get(*props,"AB");
    handleRectangleList(ab,P_BLACK);
  }
  if(contains(*props,"AW")) {
    const vector<string>& aw = map_get(*props,"AW");
    handleRectangleList(aw,P_WHITE);
  }
  if(contains(*props,"AE")) {
    const vector<string>& ae = map_get(*props,"AE");
    handleRectangleList(ae,C_EMPTY);
  }
}

//SGF has no notation for a pass for ko in the cleanup phases, so KataGo writes one as a pass, marks the ko location
//with a single triangle (TR), and puts "Pass for ko" in the comment. Returns the marked location if the node has both.
//Whether a comment contains a marker such as %SAMPLE% or %HINT%: a run of uppercase letters between two '%'.
static bool hasPercentMarker(const string& comments) {
  size_t start = comments.find('%');
  while(start != string::npos) {
    size_t end = start + 1;
    while(end < comments.size() && comments[end] >= 'A' && comments[end] <= 'Z')
      end++;
    if(end > start + 1 && end < comments.size() && comments[end] == '%')
      return true;
    start = comments.find('%', end);
  }
  return false;
}

static bool tryGetPassForKoLoc(const std::map<string,vector<string>>* props, int xSize, int ySize, Loc& loc) {
  if(props == nullptr || !contains(*props,"TR") || !contains(*props,"C"))
    return false;
  const vector<string>& triangles = map_get(*props,"TR");
  if(triangles.size() != 1 || triangles[0].length() != 2)
    return false;
  bool commentSaysPassForKo = false;
  for(const string& comment: map_get(*props,"C")) {
    if(Global::toLower(comment).find("pass for ko") != string::npos)
      commentSaysPassForKo = true;
  }
  if(!commentSaysPassForKo)
    return false;
  int x = parseSgfCoord(triangles[0][0]);
  int y = parseSgfCoord(triangles[0][1]);
  if(x < 0 || x >= xSize || y < 0 || y >= ySize)
    return false;
  loc = Location::getLoc(x,y,xSize);
  return true;
}

void SgfNode::accumMoves(vector<Move>& moves, int xSize, int ySize, vector<Loc>* passForKoLocs) const {
  size_t markedPassIdx = SIZE_MAX;
  if(move.pla == C_BLACK) {
    if((move.x == COORD_MAX && move.y == COORD_MAX) ||
       (move.x == 19 && move.y == 19 && (xSize <= 19 || ySize <= 19))) { //handle "tt"
      markedPassIdx = moves.size();
      moves.emplace_back(Board::PASS_LOC,move.pla);
    }
    else {
      if(move.x >= xSize || move.y >= ySize) propertyFail("Move out of bounds: " + Global::intToString(move.x) + "," + Global::intToString(move.y));
      moves.emplace_back(Location::getLoc(move.x,move.y,xSize),move.pla);
    }
  }
  if(props != nullptr && contains(*props,"B")) {
    const vector<string>& b = map_get(*props,"B");
    size_t len = b.size();
    for(size_t i = 0; i<len; i++) {
      Loc loc = parseSgfLocOrPass(b[i],xSize,ySize);
      moves.emplace_back(loc,P_BLACK);
    }
  }
  if(move.pla == C_WHITE) {
    if((move.x == COORD_MAX && move.y == COORD_MAX) ||
       (move.x == 19 && move.y == 19 && (xSize <= 19 || ySize <= 19))) { //handle "tt"
      markedPassIdx = moves.size();
      moves.emplace_back(Board::PASS_LOC,move.pla);
    }
    else {
      if(move.x >= xSize || move.y >= ySize) propertyFail("Move out of bounds: " + Global::intToString(move.x) + "," + Global::intToString(move.y));
      moves.emplace_back(Location::getLoc(move.x,move.y,xSize),move.pla);
    }
  }
  if(props != nullptr && contains(*props,"W")) {
    const vector<string>& w = map_get(*props,"W");
    size_t len = w.size();
    for(size_t i = 0; i<len; i++) {
      Loc loc = parseSgfLocOrPass(w[i],xSize,ySize);
      moves.emplace_back(loc,P_WHITE);
    }
  }
  if(passForKoLocs != nullptr) {
    passForKoLocs->resize(moves.size(),Board::NULL_LOC);
    Loc passForKoLoc;
    if(markedPassIdx != SIZE_MAX && tryGetPassForKoLoc(props.get(),xSize,ySize,passForKoLoc))
      (*passForKoLocs)[markedPassIdx] = passForKoLoc;
  }
}

Color SgfNode::getPLSpecifiedColor() const {
  if(!hasProperty("PL"))
    return C_EMPTY;
  string s = Global::toLower(getSingleProperty("PL"));
  if(s == "b" || s == "black")
    return C_BLACK;
  if(s == "w" || s == "white")
    return C_WHITE;
  return C_EMPTY;
}

Rules SgfNode::getRulesFromRUTagOrFail() const {
  if(!hasProperty("RU"))
    throw StringError("SGF file does not specify rules");
  string s = getSingleProperty("RU");

  Rules parsed;
  bool suc = Rules::tryParseRules(s,parsed);
  if(!suc)
    throw StringError("Could not parse rules in sgf: " + s);
  return parsed;
}

Player SgfNode::getSgfWinner() const {
  if(!hasProperty("RE"))
    return C_EMPTY;
  string s = Global::toLower(getSingleProperty("RE"));
  if(Global::isPrefix(s,"b+") || Global::isPrefix(s,"black+"))
    return P_BLACK;
  if(Global::isPrefix(s,"w+") || Global::isPrefix(s,"white+"))
    return P_WHITE;
  return C_EMPTY;
}

string SgfNode::getPlayerName(Player pla) const {
  if(pla == P_BLACK) {
    if(!hasProperty("PB"))
      return "";
    return getSingleProperty("PB");
  }
  else if(pla == P_WHITE) {
    if(!hasProperty("PW"))
      return "";
    return getSingleProperty("PW");
  }
  return "";
}

Sgf::Sgf()
{}
Sgf::~Sgf()
{}

// General SGF tree traversal with custom reduction and transform operations
template<typename T>
T Sgf::traverse(
  T initialValue,
  const std::function<T(T, T)>& reduce,
  const std::function<T(const Sgf*, T)>& transform
) const {
  std::vector<const Sgf*> stack;
  std::vector<size_t> nextChildIdxStack;
  std::vector<T> valueStack;

  stack.push_back(this);
  nextChildIdxStack.push_back(0);
  valueStack.push_back(initialValue);

  while(true) {
    const Sgf* sgf = stack.back();
    size_t nextChildIdx = nextChildIdxStack.back();

    if(nextChildIdx >= sgf->children.size()) {
      // All children processed, transform the value prior to returning up a level
      T value = transform(sgf, valueStack.back());

      stack.pop_back();
      nextChildIdxStack.pop_back();
      valueStack.pop_back();

      if(stack.size() == 0)
        return value;
      else
        // Reduce the child's value into the parent's accumulated value
        valueStack.back() = reduce(valueStack.back(), value);
    }
    else {
      // Process next child
      nextChildIdxStack.back() += 1;
      stack.push_back(sgf->children[nextChildIdx].get());
      nextChildIdxStack.push_back(0);
      valueStack.push_back(initialValue);
    }
  }
}

int64_t Sgf::depth() const {
  return traverse<int64_t>(
    0,
    [] (int64_t maxChildDepth, int64_t childValue) noexcept {
      return std::max(maxChildDepth, childValue);
    },
    [] (const Sgf* sgf, int64_t maxChildDepth) noexcept {
      return maxChildDepth + (int64_t)(sgf->nodes.size());
    }
  );
}

int64_t Sgf::nodeCount() const {
  return traverse<int64_t>(
    0,
    [] (int64_t count, int64_t childValue) noexcept {
      return count + childValue;
    },
    [] (const Sgf* sgf, int64_t count) noexcept {
      return count + (int64_t)(sgf->nodes.size());
    }
  );
}

int64_t Sgf::branchCount() const {
  return 1 + traverse<int64_t>(
    0,
    [] (int64_t count, int64_t childValue) noexcept {
      return count + childValue;
    },
    [] (const Sgf* sgf, int64_t count) noexcept {
      return count + std::max((int64_t)0, (int64_t)sgf->children.size() - 1);
    }
  );
}

static void checkNonEmpty(const vector<std::unique_ptr<SgfNode>>& nodes) {
  if(nodes.size() <= 0)
    throw StringError("Empty sgf");
}

XYSize Sgf::getXYSize() const {
  checkNonEmpty(nodes);
  int xSize = 0; //Initialize to 0 to suppress spurious clang compiler warning.
  int ySize = 0; //Initialize to 0 to suppress spurious clang compiler warning.
  if(!nodes[0]->hasProperty("SZ"))
    return XYSize(19,19); //Some SGF files don't specify, in that case assume 19

  const string& s = nodes[0]->getSingleProperty("SZ");
  if(contains(s,':')) {
    vector<string> pieces = Global::split(s,':');
    if(pieces.size() != 2)
      propertyFail("Could not parse board size in sgf: " + s);
    bool suc = Global::tryStringToInt(pieces[0], xSize) && Global::tryStringToInt(pieces[1], ySize);
    if(!suc)
      propertyFail("Could not parse board size in sgf: " + s);
  }
  else {
    bool suc = Global::tryStringToInt(s, xSize);
    if(!suc)
      propertyFail("Could not parse board size in sgf: " + s);
    ySize = xSize;
  }

  if(xSize <= 1 || ySize <= 1)
    propertyFail("Board size in sgf is <= 1: " + s);
  if(xSize > Board::MAX_LEN || ySize > Board::MAX_LEN)
    propertyFail(
      "Board size in sgf is > Board::MAX_LEN = " + Global::intToString((int)Board::MAX_LEN) +
      ", if larger sizes are desired, consider increasing and recompiling: " + s
    );
  return XYSize(xSize,ySize);
}
float Sgf::getKomiOrFail() const {
  checkNonEmpty(nodes);
  return nodes[0]->getKomiOrFail();
}

float Sgf::getKomiOrDefault(float defaultKomi) const {
  checkNonEmpty(nodes);
  return nodes[0]->getKomiOrDefault(defaultKomi);
}

float SgfNode::getKomiOrFail() const {
  if(!hasProperty("KM"))
    propertyFail("Sgf does not specify komi");
  return getKomiOrDefault(0.0f);
}

float SgfNode::getKomiOrDefault(float defaultKomi) const {
   //Default, if SGF doesn't specify
  if(!hasProperty("KM"))
    return defaultKomi;

  float komi;
  bool suc = Global::tryStringToFloat(getSingleProperty("KM"), komi);
  if(!suc)
    propertyFail("Could not parse komi in sgf");
  //Also rejects NaN. Checked before anything converts komi to an integer, which would be undefined for huge values.
  //Only a coarse bound here: foxwq and SGFC files write komi such as 7.5 as KM[750], which is decoded below, so the
  //range accepted elsewhere is checked at the end, on the decoded komi.
  if(!(komi >= -1e6f && komi <= 1e6f))
    propertyFail("Komi in sgf is out of range: " + getSingleProperty("KM"));

  if(!Rules::komiIsIntOrHalfInt(komi)) {
    //Hack - if the komi is a quarter integer and it looks like a Chinese GoGoD file, then double komi and accept
    if(Rules::komiIsIntOrHalfInt(komi*2.0f) && hasProperty("US") && hasProperty("RU") &&
       Global::isPrefix(getSingleProperty("US"),"GoGoD") &&
       (
         Global::toLower(getSingleProperty("RU")) == "chinese" ||
         Global::toLower(getSingleProperty("RU")) == "chinese, pair go"
       )
    )
      komi *= 2.0f;
    else
      propertyFail("Komi in sgf is not integer or half-integer");
  }

  //Hack - check for foxwq or SGFC sgfs with weird komis
  if(hasProperty("AP")) {
    auto ap = getProperties("AP");
    if (contains(ap,"foxwq") || contains(ap, "SGFC:2.0")) {
      if(komi == 175)
        komi = 3.5f;
      else if(komi == 450 || komi == 225)
        komi = 4.5f;
      else if(komi == 550 || komi == 275)
        komi = 5.5f;
      else if(komi == 325 || komi == 650)
        komi = 6.5f;
      else if(komi == 375 || komi == 750)
        komi = 7.5f;
      else if(komi == 350 || komi == 700)
        komi = 7.0f;
      else if(komi >= -20.0f && komi <= 20.0f) {
        //Already an ordinary komi, use it as is
      }
      else
        propertyFail("Currently no case implemented for foxwq or SGFC komi: " + Global::floatToString(komi));
    }
  }

  if(!(komi >= Rules::MIN_USER_KOMI && komi <= Rules::MAX_USER_KOMI))
    propertyFail("Komi in sgf is out of range: " + getSingleProperty("KM"));

  return komi;
}

int Sgf::getHandicapValue() const {
  checkNonEmpty(nodes);
  //Default, if SGF doesn't specify
  if(!nodes[0]->hasProperty("HA"))
    return 0;

  int handicapValue = 0;
  bool suc = Global::tryStringToInt(nodes[0]->getSingleProperty("HA"), handicapValue);
  if(!suc)
    propertyFail("Could not parse handicap value in sgf");
  return handicapValue;
}

bool Sgf::hasRules() const {
  checkNonEmpty(nodes);
  return nodes[0]->hasProperty("RU");
}

Rules Sgf::getRulesOrFail() const {
  checkNonEmpty(nodes);
  Rules rules = nodes[0]->getRulesFromRUTagOrFail();
  rules.komi = getKomiOrFail();
  return rules;
}

Player Sgf::getSgfWinner() const {
  checkNonEmpty(nodes);
  return nodes[0]->getSgfWinner();
}

Color Sgf::getFirstPlayerColor() const {
  checkNonEmpty(nodes);
  Color plColor = nodes[0]->getPLSpecifiedColor();
  if(plColor == C_BLACK || plColor == C_WHITE)
    return plColor;
  XYSize size = getXYSize();
  int xSize = size.x;
  int ySize = size.y;
  vector<Move> moves;
  getMoves(moves,xSize,ySize);
  if(moves.size() > 0)
    return moves[0].pla;
  return C_BLACK;
}

int Sgf::getRank(Player pla) const {
  checkNonEmpty(nodes);
  string rankStr;
  if(pla == P_BLACK) {
    if(!nodes[0]->hasProperty("BR"))
      return Sgf::RANK_UNKNOWN;
    rankStr = nodes[0]->getSingleProperty("BR");
  }
  else if(pla == P_WHITE) {
    if(!nodes[0]->hasProperty("WR"))
      return Sgf::RANK_UNKNOWN;
    rankStr = nodes[0]->getSingleProperty("WR");
  }
  else {
    ASSERT_UNREACHABLE;
  }
  int rank;
  static constexpr int TOP_DAN = 13;
  static constexpr int BOTTOM_KYU = 50;
  string rankStrLower = Global::toLower(rankStr);

  if(Global::isSuffix(rankStrLower,"d")) {
    bool suc = Global::tryStringToInt(Global::chopSuffix(rankStrLower,"d"),rank);
    if(suc && rank >= 1 && rank <= TOP_DAN)
      return rank-1;
  }
  if(Global::isSuffix(rankStrLower," d")) {
    bool suc = Global::tryStringToInt(Global::chopSuffix(rankStrLower," d"),rank);
    if(suc && rank >= 1 && rank <= TOP_DAN)
      return rank-1;
  }
  if(Global::isSuffix(rankStrLower,"dan")) {
    bool suc = Global::tryStringToInt(Global::chopSuffix(rankStrLower,"dan"),rank);
    if(suc && rank >= 1 && rank <= TOP_DAN)
      return rank-1;
  }
  if(Global::isSuffix(rankStrLower," dan")) {
    bool suc = Global::tryStringToInt(Global::chopSuffix(rankStrLower," dan"),rank);
    if(suc && rank >= 1 && rank <= TOP_DAN)
      return rank-1;
  }
  // \346\256\265 is UTF8 for the chinese "duan" character.
  if(Global::isSuffix(rankStr,"\346\256\265")) {
    bool suc = Global::tryStringToInt(Global::chopSuffix(rankStr,"\346\256\265"),rank);
    if(suc && rank >= 1 && rank <= TOP_DAN)
      return rank-1;
  }
  if(Global::isSuffix(rankStrLower,"p")) {
    bool suc = Global::tryStringToInt(Global::chopSuffix(rankStrLower,"p"),rank);
    if(suc && rank >= 1 && rank <= TOP_DAN)
      return std::max(rank,9)-1;
  }
  if(Global::isSuffix(rankStrLower," p")) {
    bool suc = Global::tryStringToInt(Global::chopSuffix(rankStrLower," p"),rank);
    if(suc && rank >= 1 && rank <= TOP_DAN)
      return std::max(rank,9)-1;
  }
  if(Global::isSuffix(rankStrLower,"pro")) {
    bool suc = Global::tryStringToInt(Global::chopSuffix(rankStrLower,"pro"),rank);
    if(suc && rank >= 1 && rank <= TOP_DAN)
      return std::max(rank,9)-1;
  }
  if(Global::isSuffix(rankStrLower," pro")) {
    bool suc = Global::tryStringToInt(Global::chopSuffix(rankStrLower," pro"),rank);
    if(suc && rank >= 1 && rank <= TOP_DAN)
      return std::max(rank,9)-1;
  }
  if(Global::isPrefix(rankStr,"P") && Global::isSuffix(rankStr,"\346\256\265")) {
    bool suc = Global::tryStringToInt(Global::chopSuffix(Global::chopPrefix(rankStr,"P"),"\346\256\265"),rank);
    if(suc && rank >= 1 && rank <= TOP_DAN)
      return std::max(rank,9)-1;
  }
  if(Global::isSuffix(rankStrLower,"k")) {
    bool suc = Global::tryStringToInt(Global::chopSuffix(rankStrLower,"k"),rank);
    if(suc && rank >= 1 && rank <= BOTTOM_KYU)
      return -rank;
  }
  if(Global::isSuffix(rankStrLower," k")) {
    bool suc = Global::tryStringToInt(Global::chopSuffix(rankStrLower," k"),rank);
    if(suc && rank >= 1 && rank <= BOTTOM_KYU)
      return -rank;
  }
  if(Global::isSuffix(rankStrLower,"kyu")) {
    bool suc = Global::tryStringToInt(Global::chopSuffix(rankStrLower,"kyu"),rank);
    if(suc && rank >= 1 && rank <= BOTTOM_KYU)
      return -rank;
  }
  if(Global::isSuffix(rankStrLower," kyu")) {
    bool suc = Global::tryStringToInt(Global::chopSuffix(rankStrLower," kyu"),rank);
    if(suc && rank >= 1 && rank <= BOTTOM_KYU)
      return -rank;
  }
  propertyFail("Could not parse rank in sgf: " + rankStr);
  return Sgf::RANK_UNKNOWN;
}

int Sgf::getRating(Player pla) const {
  checkNonEmpty(nodes);
  string ratingStr;
  if(pla == P_BLACK) {
    if(!nodes[0]->hasProperty("BR"))
      propertyFail("Could not parse rating in sgf");
    ratingStr = nodes[0]->getSingleProperty("BR");
  }
  else if(pla == P_WHITE) {
    if(!nodes[0]->hasProperty("WR"))
      propertyFail("Could not find rating in sgf");
    ratingStr = nodes[0]->getSingleProperty("WR");
  }
  else {
    ASSERT_UNREACHABLE;
  }

  int rating;
  bool suc = Global::tryStringToInt(ratingStr,rating);
  if(!suc)
    propertyFail("Could not parse rating in sgf: " + ratingStr);
  return rating;
}


string Sgf::getPlayerName(Player pla) const {
  if(pla == P_BLACK) {
    if(!nodes[0]->hasProperty("PB"))
      return "";
    return nodes[0]->getSingleProperty("PB");
  }
  else if(pla == P_WHITE) {
    if(!nodes[0]->hasProperty("PW"))
      return "";
    return nodes[0]->getSingleProperty("PW");
  }
  else {
    ASSERT_UNREACHABLE;
  }
}

bool Sgf::hasRootProperty(const std::string& property) const {
  if(nodes.size() <= 0)
    return false;
  return nodes[0]->hasProperty(property);
}

std::string Sgf::getRootPropertyWithDefault(const std::string& property, const std::string& defaultRet) const {
  if(nodes.size() <= 0)
    return defaultRet;
  if(!nodes[0]->hasProperty(property))
    return defaultRet;
  return nodes[0]->getSingleProperty(property);
}

std::vector<std::string> Sgf::getRootProperties(const std::string& property) const {
  if(nodes.size() <= 0)
    return std::vector<std::string>();
  return nodes[0]->getProperties(property);
}

void Sgf::addRootProperty(const std::string& key, const std::string& value) {
  checkNonEmpty(nodes);
  nodes[0]->addProperty(key,value);
}

void Sgf::getPlacements(vector<Move>& moves, int xSize, int ySize) const {
  moves.clear();
  checkNonEmpty(nodes);
  nodes[0]->accumPlacements(moves,xSize,ySize);
}

//Gets the longest child if the sgf has branches
void Sgf::getMoves(vector<Move>& moves, int xSize, int ySize, vector<Loc>* passForKoLocs) const {
  moves.clear();
  if(passForKoLocs != nullptr)
    passForKoLocs->clear();
  getMovesHelper(moves,xSize,ySize,passForKoLocs);
}

void Sgf::getMovesHelper(vector<Move>& moves, int xSize, int ySize, vector<Loc>* passForKoLocs) const {
  const Sgf* sgf = this;
  while(true) {
    checkNonEmpty(sgf->nodes);
    for(size_t i = 0; i<sgf->nodes.size(); i++) {
      if(i > 0 && sgf->nodes[i]->hasPlacements())
        propertyFail("Found stone placements after the root, game records that are not simply ordinary play not currently supported");
      sgf->nodes[i]->accumMoves(moves,xSize,ySize,passForKoLocs);
    }

    if(sgf->children.size() == 0)
      return;
    if(sgf->children.size() == 1) {
      sgf = sgf->children[0].get();
      continue;
    }

    int64_t maxChildDepth = sgf->children[0]->depth();
    size_t maxIndex = 0;
    for(size_t i = 1; i<sgf->children.size(); i++) {
      int64_t childDepth = sgf->children[i]->depth();
      if(childDepth > maxChildDepth) {
        maxChildDepth = childDepth;
        maxIndex = i;
      }
    }
    sgf = sgf->children[maxIndex].get();
  }
}


void Sgf::loadAllUniquePositions(
  std::set<Hash128>& uniqueHashes,
  bool hashComments,
  bool hashParent,
  bool flipIfPassOrWFirst,
  bool allowGameOver,
  Rand* rand,
  vector<PositionSample>& samples,
  bool tolerateIllegalMoves
) const {
  std::function<void(PositionSample&, const BoardHistory&, const string&)> f = [&samples](const PositionSample& sample, const BoardHistory& hist, const string& comments) {
    (void)hist;
    (void)comments;
    samples.push_back(sample);
  };

  iterAllUniquePositions(uniqueHashes,hashComments,hashParent,flipIfPassOrWFirst,allowGameOver,rand,f,tolerateIllegalMoves);
}

void Sgf::iterAllUniquePositions(
  std::set<Hash128>& uniqueHashes,
  bool hashComments,
  bool hashParent,
  bool flipIfPassOrWFirst,
  bool allowGameOver,
  Rand* rand,
  const std::function<void(PositionSample&,const BoardHistory&,const std::string&)>& f,
  bool tolerateIllegalMoves
) const {
  XYSize size = getXYSize();
  int xSize = size.x;
  int ySize = size.y;

  Board board(xSize,ySize);
  Player nextPla = nodes.size() > 0 ? nodes[0]->getPLSpecifiedColor() : C_EMPTY;
  if(nextPla == C_EMPTY)
    nextPla = C_BLACK;
  Rules rules = Rules::getTrompTaylorish();
  rules.koRule = Rules::KO_SITUATIONAL;
  rules.multiStoneSuicideLegal = true;
  BoardHistory hist(board,nextPla,rules,0,BoardHistoryModes());

  PositionSample sampleBuf;
  std::vector<std::pair<int64_t,int64_t>> variationTraceNodesBranch;
  bool isRoot = true;
  bool requireUnique = true;
  iterAllPositionsHelper(
    board,hist,nextPla,rules,xSize,ySize,sampleBuf,uniqueHashes,requireUnique,hashComments,hashParent,flipIfPassOrWFirst,allowGameOver,tolerateIllegalMoves,isRoot,fileName,rand,variationTraceNodesBranch,f
  );
}
void Sgf::iterAllPositions(
  bool flipIfPassOrWFirst,
  bool allowGameOver,
  Rand* rand,
  const std::function<void(PositionSample&,const BoardHistory&,const std::string&)>& f,
  bool tolerateIllegalMoves
) const {
  XYSize size = getXYSize();
  int xSize = size.x;
  int ySize = size.y;

  Board board(xSize,ySize);
  Player nextPla = nodes.size() > 0 ? nodes[0]->getPLSpecifiedColor() : C_EMPTY;
  if(nextPla == C_EMPTY)
    nextPla = C_BLACK;
  Rules rules = Rules::getTrompTaylorish();
  rules.koRule = Rules::KO_SITUATIONAL;
  rules.multiStoneSuicideLegal = true;
  BoardHistory hist(board,nextPla,rules,0,BoardHistoryModes());

  PositionSample sampleBuf;
  std::vector<std::pair<int64_t,int64_t>> variationTraceNodesBranch;
  std::set<Hash128> uniqueHashes;
  bool isRoot = true;
  bool requireUnique = false;
  bool hashComments = false;
  bool hashParent = false;
  iterAllPositionsHelper(
    board,hist,nextPla,rules,xSize,ySize,sampleBuf,uniqueHashes,requireUnique,hashComments,hashParent,flipIfPassOrWFirst,allowGameOver,tolerateIllegalMoves,isRoot,fileName,rand,variationTraceNodesBranch,f
  );
}

void Sgf::iterAllPositionsHelper(
  Board& board, BoardHistory& hist, Player nextPla,
  const Rules& rules, int xSize, int ySize,
  PositionSample& sampleBuf,
  std::set<Hash128>& uniqueHashes,
  bool requireUnique,
  bool hashComments,
  bool hashParent,
  bool flipIfPassOrWFirst,
  bool allowGameOver,
  bool tolerateIllegalMoves,
  bool isRoot,
  const std::string& rootFileName,
  Rand* rand,
  std::vector<std::pair<int64_t,int64_t>>& variationTraceNodesBranch,
  const std::function<void(PositionSample&,const BoardHistory&,const std::string&)>& f
) const {
  // Build a human-readable trace describing how to navigate to the given node, for error/warning messages.
  auto buildTrace = [&](size_t nodeIdx) {
    ostringstream trace;
    for(size_t s = 0; s < variationTraceNodesBranch.size(); s++) {
      trace << "forward " << variationTraceNodesBranch[s].first << " ";
      trace << "branch " << variationTraceNodesBranch[s].second << " ";
    }
    trace << "forward " << nodeIdx;
    return trace.str();
  };

  // Interrupt and reset the board history, treating the current board as a fresh setup position, exactly the way
  // a setup (placement/player-change) node does. Keeps an approximate initial turn number for downstream uses.
  auto interruptHistoryLikeSetup = [&]() {
    board.clearSimpleKoLoc();
    int64_t initialTurnNumber = hist.initialTurnNumber + (int64_t)hist.moveHistory.size();
    if(board.numStonesOnBoard() > initialTurnNumber)
      initialTurnNumber = board.numStonesOnBoard();
    hist.clear(board,nextPla,rules,0);
    hist.setInitialTurnNumber(initialTurnNumber);
  };

  vector<Move> buf;
  for(size_t i = 0; i<nodes.size(); i++) {
    string comments;
    if(nodes[i]->hasProperty("C"))
      comments = nodes[i]->getSingleProperty("C");

    //Do the root node even if it has no placements since nothing else will do it.
    if(isRoot && i == 0 && !nodes[i]->hasPlacements()) {
      samplePositionHelper(board,hist,nextPla,sampleBuf,uniqueHashes,requireUnique,hashComments,hashParent,flipIfPassOrWFirst,allowGameOver,comments,f);
    }

    Color plColor = nodes[i]->getPLSpecifiedColor();

    //Handle placements
    if(nodes[i]->hasPlacements() || (plColor != C_EMPTY && plColor != nextPla)) {
      buf.clear();
      nodes[i]->accumPlacements(buf,xSize,ySize);
      int netStonesAdded = 0;
      if(buf.size() > 0) {
        for(size_t j = 0; j<buf.size(); j++) {
          if(board.colors[buf[j].loc] != C_EMPTY && buf[j].pla == C_EMPTY)
            netStonesAdded--;
          if(board.colors[buf[j].loc] == C_EMPTY && buf[j].pla != C_EMPTY)
            netStonesAdded++;
        }
        if(tolerateIllegalMoves) {
          // Apply the setup faithfully, then simultaneously remove any zero-liberty stones, warning if any were removed.
          int numRemoved = board.setStonesTolerant(buf);
          if(numRemoved > 0) {
            cerr << "WARNING: Removed " << numRemoved << " zero-liberty stone(s) from illegal setup in " << rootFileName
                 << " SGF trace (branches 0-indexed): " << buildTrace(i) << endl;
          }
        }
        else {
          bool suc = board.setStonesFailIfNoLibs(buf);
          if(!suc) {
            throw StringError(
              "Illegal placements in " + rootFileName + " SGF trace (branches 0-indexed): " + buildTrace(i)
            );
          }
        }
      }

      if(buf.size() > 0 || (plColor != C_EMPTY && plColor != nextPla)) {
        board.clearSimpleKoLoc();

        //Clear history any time placements or player change happen, but make sure we track the initial turn number.
        int64_t initialTurnNumber = hist.initialTurnNumber;
        initialTurnNumber += (int64_t)hist.moveHistory.size();

        //If stones were net added, count each such stone as half of an initial turn.
        //Sort of hacky, but improves the correlation between initial turn and how full the board is compared
        //to not doing it.
        if(netStonesAdded > 0)
          initialTurnNumber += (netStonesAdded+1)/2;
        //Also make sure the turn number is at least as large as the number of stones in the board
        if(board.numStonesOnBoard() > initialTurnNumber)
          initialTurnNumber = board.numStonesOnBoard();

        if(plColor != C_EMPTY && plColor != nextPla) {
          nextPla = plColor;
        }
        hist.clear(board,nextPla,rules,0);
        hist.setInitialTurnNumber(initialTurnNumber);
      }
      samplePositionHelper(board,hist,nextPla,sampleBuf,uniqueHashes,requireUnique,hashComments,hashParent,flipIfPassOrWFirst,allowGameOver,comments,f);
    }
    //A node that changes nothing but has a PL (naming the side already to move) or a %MARKER% in its comment is
    //sampled too, so that the marker is seen. Usually this is a duplicate of the previous sample and gets dropped,
    //but not if that sample was %NOSAMPLE% or if hashComments makes this node's comment count. Plain comments, such
    //as the result comment on the last node of a resigned game, do not count. Only when requiring uniqueness:
    //otherwise it would simply repeat the previous sample.
    else if(requireUnique && !(isRoot && i == 0) && nodes[i]->move.pla == C_EMPTY &&
            (nodes[i]->hasProperty("PL") || hasPercentMarker(comments))) {
      samplePositionHelper(board,hist,nextPla,sampleBuf,uniqueHashes,requireUnique,hashComments,hashParent,flipIfPassOrWFirst,allowGameOver,comments,f);
    }

    //Handle actual moves
    buf.clear();
    nodes[i]->accumMoves(buf,xSize,ySize);

    for(size_t j = 0; j<buf.size(); j++) {
      Loc moveLoc = buf[j].loc;
      Player movePla = buf[j].pla;

      // Classify the move's legality at several levels:
      // tolerantLegal - playable at all under tolerant rules
      //   * Rejects single-stone suicide, occupied/oob, requires the player is actually one of the two players
      //   * Tolerates violations of simple ko, superko, and multi-stone suicide, and whose turn is supposed to be next
      // simpleKoBanned - violates the simple ko
      // superKoIllegal - violates superko (if the rules in force do have superko)
      // ruleSuicideIllegal - a multi-stone self-capture that the rules in force forbid
      bool tolerantLegal = hist.isLegalTolerant(board,moveLoc,movePla);
      bool simpleKoBanned = board.isKoBanned(moveLoc);
      bool superKoIllegal = hist.superKoBanned[moveLoc];
      bool ruleSuicideIllegal = moveLoc != Board::PASS_LOC && board.isIllegalSuicide(moveLoc,movePla,rules.multiStoneSuicideLegal);

      // Ko/superko/out-of-turn are history-or-turn-order violations of an otherwise-normal board transition, so we
      // play the move but reset history first, recording it as the sole move of fresh history (interrupt BEFORE).
      // A self-capture is a degenerate transition (the played group vanishes), so we play it and then reset, folding
      // the result into a setup position with no recorded move (interrupt AFTER).
      // NOTE: interruptHistoryAfterMove is currently unreachable via iterAllPositions/iterAllUniquePositions, which
      // hardcode multiStoneSuicideLegal=true: under that flag the only isIllegalSuicide is single-stone suicide,
      // which is already !tolerantLegal and thus skipped above. It would fire only if these were ever run with
      // multiStoneSuicideLegal=false (a multi-stone self-capture). Kept for that case and as defensive logic.
      bool interruptHistoryBeforeMove = simpleKoBanned || superKoIllegal || movePla != hist.presumedNextMovePla;
      bool interruptHistoryAfterMove = ruleSuicideIllegal;

      // Strict mode: throw on any move that is illegal under tolerance or that violates simple ko
      if(!tolerateIllegalMoves && (!tolerantLegal || simpleKoBanned)) {
        throw StringError(
          "Illegal move in " + rootFileName + " effective turn " + Global::int64ToString((int64_t)(hist.moveHistory.size())+hist.initialTurnNumber) + " move " +
          Location::toString(moveLoc, board.x_size, board.y_size) + " SGF trace (branches 0-indexed): " + buildTrace(i)
        );
      }

      // Tolerant mode, but illegal even under tolerance: skip the move entirely, treating the node like a setup node
      // that did nothing - leave the board unchanged but interrupt/reset history. Warn, and do not sample (the
      // position is unchanged from the prior node).
      if(tolerateIllegalMoves && !tolerantLegal) {
        cerr << "WARNING: Skipping illegal move in " << rootFileName << " effective turn "
             << ((int64_t)(hist.moveHistory.size())+hist.initialTurnNumber) << " move "
             << Location::toString(moveLoc, board.x_size, board.y_size)
             << " SGF trace (branches 0-indexed): " << buildTrace(i) << endl;
        interruptHistoryLikeSetup();
        continue;
      }

      // We will play the move (it is at least tolerant-legal). In tolerant mode, warn for simple ko violations only;
      // tolerated superko or multi-stone-suicide violations are played silently.
      if(tolerateIllegalMoves && simpleKoBanned) {
        cerr << "WARNING: Tolerating simple ko violation in " << rootFileName << " effective turn "
             << ((int64_t)(hist.moveHistory.size())+hist.initialTurnNumber) << " move "
             << Location::toString(moveLoc, board.x_size, board.y_size)
             << " SGF trace (branches 0-indexed): " << buildTrace(i) << endl;
      }

      // Any move that isn't fully legal under the rules in force interrupts history like a setup node would,
      // even though we played it. Some cases interrupt before, some interrupt after.
      if(interruptHistoryBeforeMove)
        interruptHistoryLikeSetup();

      bool suc = hist.makeBoardMoveTolerant(board,moveLoc,movePla);
      testAssert(suc);
      (void)suc;
      if(hist.moveHistory.size() > 0x3FFFFFFF)
        throw StringError("too many moves in sgf");
      nextPla = getOpp(movePla);

      // Any move that isn't fully legal under the rules in force interrupts history like a setup node would,
      // even though we played it.
      if(interruptHistoryAfterMove)
        interruptHistoryLikeSetup();

      samplePositionHelper(board,hist,nextPla,sampleBuf,uniqueHashes,requireUnique,hashComments,hashParent,flipIfPassOrWFirst,allowGameOver,comments,f);
    }
  }


  std::vector<size_t> permutation(children.size());
  for(size_t i = 0; i<children.size(); i++)
    permutation[i] = i;
  if(rand != NULL) {
    rand->shuffle(permutation);
  }

  for(size_t c = 0; c<children.size(); c++) {
    size_t i = permutation[c];
    std::unique_ptr<Board> copy = std::make_unique<Board>(board);
    std::unique_ptr<BoardHistory> histCopy = std::make_unique<BoardHistory>(hist);
    variationTraceNodesBranch.emplace_back((int64_t)nodes.size(),(int64_t)i);
    children[i]->iterAllPositionsHelper(
      *copy,*histCopy,nextPla,rules,xSize,ySize,sampleBuf,uniqueHashes,requireUnique,hashComments,hashParent,flipIfPassOrWFirst,allowGameOver,tolerateIllegalMoves,false,rootFileName,rand,variationTraceNodesBranch,f
    );
    testAssert(variationTraceNodesBranch.size() > 0);
    variationTraceNodesBranch.erase(variationTraceNodesBranch.begin()+(variationTraceNodesBranch.size()-1));
  }
}

void Sgf::PositionSample::writePosOfHist(PositionSample& sampleBuf, const BoardHistory& hist, Player nextPla) {
  //Snap the position 5 turns ago so as to include 5 moves of history.
  static_assert(BoardHistory::NUM_RECENT_BOARDS > 5, "");
  int turnsAgoToSnap = 0;
  while(turnsAgoToSnap < 5) {
    if(turnsAgoToSnap >= hist.moveHistory.size())
      break;
    //If a player played twice in a row, then instead snap so as not to have a move history
    //with a double move by the same player.
    if(turnsAgoToSnap > 0 && hist.moveHistory[hist.moveHistory.size() - turnsAgoToSnap - 1].pla == hist.moveHistory[hist.moveHistory.size() - turnsAgoToSnap].pla)
      break;
    if(turnsAgoToSnap == 0 && hist.moveHistory[hist.moveHistory.size() - turnsAgoToSnap - 1].pla == nextPla)
      break;
    turnsAgoToSnap++;
  }
  if(hist.moveHistory.size() > 0x3FFFFFFF)
    throw StringError("hist has too many moves");
  int64_t startTurnIdx = (int64_t)hist.moveHistory.size() - turnsAgoToSnap;

  sampleBuf.board = hist.getRecentBoard(turnsAgoToSnap);
  if(startTurnIdx < hist.moveHistory.size())
    sampleBuf.nextPla = hist.moveHistory[startTurnIdx].pla;
  else
    sampleBuf.nextPla = nextPla;
  sampleBuf.moves.clear();
  for(int64_t i = startTurnIdx; i<(int64_t)hist.moveHistory.size(); i++)
    sampleBuf.moves.push_back(hist.moveHistory[i]);
  sampleBuf.initialTurnNumber = hist.initialTurnNumber + startTurnIdx;
  sampleBuf.hintLoc = Board::NULL_LOC;
  sampleBuf.weight = 1.0;
}

void Sgf::samplePositionHelper(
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
) const {
  //If the game is over or there were two consecutive passes, skip
  if(!allowGameOver) {
    if(hist.isGameFinished || (
         hist.moveHistory.size() >= 2
         && hist.moveHistory[hist.moveHistory.size()-1].loc == Board::PASS_LOC
         && hist.moveHistory[hist.moveHistory.size()-2].loc == Board::PASS_LOC
       ))
      return;
  }

  //Hash based on position, player, and simple ko
  Hash128 situationHash = board.pos_hash;
  situationHash ^= Board::ZOBRIST_PLAYER_HASH[nextPla];
  if(hist.encorePhase != 0)
    throw StringError("Unexpected encore phase when sampling position from SGF: " + Global::intToString(hist.encorePhase));
  if(board.ko_loc != Board::NULL_LOC)
    situationHash ^= Board::ZOBRIST_KO_LOC_HASH[board.ko_loc];

  if(hashComments)
    situationHash.hash0 += Hash::simpleHash(comments.c_str());

  if(hashParent) {
    Hash128 parentHash = Hash128();
    if(hist.moveHistory.size() > 0) {
      const Board& prevBoard = hist.getRecentBoard(1);
      parentHash = prevBoard.pos_hash;
      if(prevBoard.ko_loc != Board::NULL_LOC)
        parentHash ^= Board::ZOBRIST_KO_LOC_HASH[prevBoard.ko_loc];
    }
    //Mix in a blended up hash of the previous board state to avoid zobrist cancellation, also swapping halves
    Hash128 mixed = Hash128(Hash::murmurMix(parentHash.hash1),Hash::splitMix64(parentHash.hash0));
    situationHash ^= mixed;
  }

  //Track %NOSAMPLE% positions apart from the rest: each is still delivered only once, but does not count as an
  //occurrence of its position for a later node that is not %NOSAMPLE%.
  if(comments.find("%NOSAMPLE%") != string::npos)
    situationHash.hash1 ^= 0x5bd1e9955bd1e995ULL;

  if(requireUnique && contains(uniqueHashes,situationHash))
    return;
  uniqueHashes.insert(situationHash);

  Sgf::PositionSample::writePosOfHist(sampleBuf, hist, nextPla);

  if(flipIfPassOrWFirst) {
    if(hist.hasBlackPassOrWhiteFirst())
      sampleBuf = sampleBuf.getColorFlipped();
  }

  f(sampleBuf,hist,comments);
}

static uint64_t parseHex64(const string& str) {
  if(str.length() != 16)
    throw IOError("Could not parse hex string, expected length 16: " + str);
  uint64_t x = 0;
  for(int i = 0; i<16; i++) {
    x *= 16;
    if(str[i] >= '0' && str[i] <= '9')
      x += str[i] - '0';
    else if(str[i] >= 'a' && str[i] <= 'f')
      x += str[i] - 'a' + 10;
    else if(str[i] >= 'A' && str[i] <= 'F')
      x += str[i] - 'A' + 10;
    else
      throw IOError("Could not parse hex string, invalid hex character: " + str);
  }
  return x;
}

std::set<Hash128> Sgf::readExcludes(const vector<string>& files) {
  std::set<Hash128> excludeHashes;
  for(const string& file: files) {
    string excludeHashesFile = Global::trim(file);
    if(excludeHashesFile.size() <= 0)
      continue;
    vector<string> hashes = FileUtils::readFileLines(excludeHashesFile,'\n');
    for(const string& hashStr: hashes) {
      string hash128 = Global::trim(Global::stripComments(hashStr));
      if(hash128.length() <= 0)
        continue;
      if(hash128.length() != 32)
        throw IOError("Could not parse hashpair in exclude hashes file: " + hash128);

      uint64_t hash0 = parseHex64(hash128.substr(0,16));
      uint64_t hash1 = parseHex64(hash128.substr(16,16));
      excludeHashes.insert(Hash128(hash0,hash1));
    }
  }
  return excludeHashes;
}

string Sgf::PositionSample::toJsonLine(const Sgf::PositionSample& sample) {
  json data;
  data["xSize"] = sample.board.x_size;
  data["ySize"] = sample.board.y_size;
  data["board"] = Board::toStringSimple(sample.board,'/');
  data["nextPla"] = PlayerIO::playerToStringShort(sample.nextPla);
  vector<string> moveLocs;
  vector<string> movePlas;
  moveLocs.reserve(sample.moves.size());
  for(size_t i = 0; i<sample.moves.size(); i++)
    moveLocs.push_back(Location::toString(sample.moves[i].loc,sample.board));
  movePlas.reserve(sample.moves.size());
  for(size_t i = 0; i<sample.moves.size(); i++)
    movePlas.push_back(PlayerIO::playerToStringShort(sample.moves[i].pla));

  data["moveLocs"] = moveLocs;
  data["movePlas"] = movePlas;
  data["initialTurnNumber"] = sample.initialTurnNumber;
  data["hintLoc"] = Location::toString(sample.hintLoc,sample.board);
  data["weight"] = sample.weight;
  if(sample.metadata.size() > 0)
    data["metadata"] = sample.metadata;
  if(sample.trainingWeight != 1.0)
    data["trainingWeight"] = sample.trainingWeight;
  if(sample.rules.size() > 0)
    data["rules"] = sample.rules;
  if(sample.encorePhase != 0)
    data["encorePhase"] = sample.encorePhase;
  if(sample.exactStart == 1)
    data["exactStart"] = true;
  else if(sample.exactStart != 0)
    data["exactStart"] = sample.exactStart;
  return data.dump();
}

Sgf::PositionSample Sgf::PositionSample::ofJsonLine(const string& s) {
  PositionSample sample;
  try {
    json data = json::parse(s);
    int xSize = data["xSize"].get<int>();
    int ySize = data["ySize"].get<int>();
    sample.board = Board::parseBoard(xSize,ySize,data["board"].get<string>(),'/');
    sample.nextPla = PlayerIO::parsePlayer(data["nextPla"].get<string>());
    vector<string> moveLocs = data["moveLocs"].get<vector<string>>();
    vector<string> movePlas = data["movePlas"].get<vector<string>>();
    if(moveLocs.size() != movePlas.size())
      throw StringError("moveLocs.size() != movePlas.size()");
    for(size_t i = 0; i<moveLocs.size(); i++) {
      Loc moveLoc = Location::ofString(moveLocs[i],sample.board);
      Player movePla = PlayerIO::parsePlayer(movePlas[i]);
      sample.moves.emplace_back(moveLoc,movePla);
    }
    sample.initialTurnNumber = data["initialTurnNumber"].get<int64_t>();
    string hintLocStr = Global::toLower(Global::trim(data["hintLoc"].get<string>()));
    if(hintLocStr == "" || hintLocStr == "''" || hintLocStr == "\"\"" ||
       hintLocStr == "null" || hintLocStr == "'null'" || hintLocStr == "\"null\"")
      sample.hintLoc = Board::NULL_LOC;
    else
      sample.hintLoc = Location::ofString(data["hintLoc"].get<string>(),sample.board);

    if(data.find("weight") != data.end())
      sample.weight = data["weight"].get<double>();
    else
      sample.weight = 1.0;

    if(data.find("metadata") != data.end())
      sample.metadata = data["metadata"].get<string>();
    else
      sample.metadata = string();

    if(data.find("trainingWeight") != data.end())
      sample.trainingWeight = data["trainingWeight"].get<double>();
    else
      sample.trainingWeight = 1.0;

    //rules and encorePhase are not validated here, and a value of the wrong type does not fail the whole line,
    //since a contribute client parses start positions in bulk from the server. Users of the sample validate them.
    sample.rules = string();
    if(data.find("rules") != data.end() && !data["rules"].is_null())
      sample.rules = data["rules"].is_string() ? data["rules"].get<string>() : data["rules"].dump();
    sample.encorePhase = 0;
    if(data.find("encorePhase") != data.end() && !data["encorePhase"].is_null()) {
      sample.encorePhase = -1;
      if(data["encorePhase"].is_number_integer()) {
        int64_t encorePhase = data["encorePhase"].get<int64_t>();
        if(encorePhase >= 0 && encorePhase <= 2)
          sample.encorePhase = (int)encorePhase;
      }
    }
    sample.exactStart = 0;
    if(data.find("exactStart") != data.end() && !data["exactStart"].is_null()) {
      if(data["exactStart"].is_boolean())
        sample.exactStart = data["exactStart"].get<bool>() ? 1 : 0;
      else
        sample.exactStart = -1;
    }
  }
  catch(nlohmann::detail::exception& e) {
    throw StringError("Error parsing position sample json\n" + s + "\n" + e.what());
  }
  return sample;
}

Sgf::PositionSample Sgf::PositionSample::getColorFlipped() const {
  Sgf::PositionSample other = *this;
  Board newBoard(other.board.x_size,other.board.y_size);
  for(int y = 0; y < other.board.y_size; y++) {
    for(int x = 0; x < other.board.x_size; x++) {
      Loc loc = Location::getLoc(x,y,other.board.x_size);
      if(other.board.colors[loc] == C_BLACK || other.board.colors[loc] == C_WHITE) {
        bool suc = newBoard.setStoneFailIfNoLibs(loc, getOpp(other.board.colors[loc]));
        if(!suc)
          throw StringError("Color-flipped position from SGF has a stone with no liberties");
      }
    }
  }
  other.board = newBoard;
  other.nextPla = getOpp(other.nextPla);
  for(int i = 0; i<other.moves.size(); i++)
    other.moves[i].pla = getOpp(other.moves[i].pla);

  return other;
}

bool Sgf::PositionSample::hasPreviousPositions(int numPrevious) const {
  return moves.size() >= numPrevious;
}

Sgf::PositionSample Sgf::PositionSample::previousPosition(double newWeight) const {
  Sgf::PositionSample other = *this;
  if(other.moves.size() > 0) {
    other.moves.pop_back();
    other.hintLoc = Board::NULL_LOC;
    other.weight = newWeight;
  }
  return other;
}

bool Sgf::PositionSample::isValidTrainingWeight(double trainingWeight) {
  return std::isfinite(trainingWeight) && trainingWeight > 0.0 && trainingWeight < 5.0;
}

bool Sgf::PositionSample::hasValidWeights(string& errorMessage) const {
  if(!std::isfinite(weight) || weight < 0.0) {
    errorMessage = "weight must be finite and nonnegative, got " + Global::doubleToString(weight);
    return false;
  }
  if(!isValidTrainingWeight(trainingWeight)) {
    errorMessage = "trainingWeight must be greater than 0 and less than 5, got " + Global::doubleToString(trainingWeight);
    return false;
  }
  return true;
}

bool Sgf::PositionSample::tryGetRulesAndEncorePhase(
  const Rules& defaultRules, Rules& rulesOut, int& encorePhaseOut, string& errorMessage
) const {
  rulesOut = defaultRules;
  encorePhaseOut = 0;

  Rules parsedRules = defaultRules;
  if(rules.size() > 0) {
    if(!Rules::tryParseRules(rules, parsedRules)) {
      errorMessage = "could not parse rules: " + rules;
      return false;
    }
    parsedRules.komi = defaultRules.komi;
    parsedRules.friendlyPassOk = defaultRules.friendlyPassOk;
    parsedRules.whiteHandicapBonusRule = defaultRules.whiteHandicapBonusRule;
  }

  if(encorePhase < 0 || encorePhase > 2) {
    errorMessage = "encorePhase must be 0, 1, or 2";
    return false;
  }
  if(exactStart < 0 || exactStart > 1) {
    errorMessage = "exactStart must be true or false";
    return false;
  }
  int initialEncorePhase = 0;
  if(encorePhase > 0) {
    if(parsedRules.scoringRule == Rules::SCORING_TERRITORY)
      initialEncorePhase = encorePhase;
    else if(rules.size() > 0) {
      errorMessage = "encorePhase " + Global::intToString(encorePhase) + " requires territory scoring, but rules are " + rules;
      return false;
    }
  }

  rulesOut = parsedRules;
  encorePhaseOut = initialEncorePhase;
  return true;
}

bool Sgf::PositionSample::tryGetCurrentBoardHistory(const Rules& histRules, Player& nextPlaToMove, BoardHistory& hist, const BoardHistoryModes& modes) const {
  if(encorePhase < 0 || encorePhase > 2)
    return false;
  int initialEncorePhase = histRules.scoringRule == Rules::SCORING_TERRITORY ? encorePhase : 0;
  Player pla = nextPla;
  Board boardCopy = board;
  hist.setModes(modes);
  hist.clear(boardCopy,pla,histRules,initialEncorePhase);
  int numSampleMoves = (int)moves.size();
  for(int i = 0; i<numSampleMoves; i++) {
    if(!hist.isLegal(boardCopy,moves[i].loc,moves[i].pla))
      return false;
    testAssert(moves[i].pla == pla);
    hist.makeBoardMoveAssumeLegal(boardCopy,moves[i].loc,moves[i].pla,NULL);
    pla = getOpp(pla);
  }
  nextPlaToMove = pla;
  return true;
}

int64_t Sgf::PositionSample::getCurrentTurnNumber() const {
  return std::max((int64_t)0, initialTurnNumber + (int64_t)moves.size());
}

bool Sgf::PositionSample::isEqualForTesting(const Sgf::PositionSample& other, bool checkNumCaptures, bool checkSimpleKo) const {
  if(!board.isEqualForTesting(other.board,checkNumCaptures,checkSimpleKo))
    return false;
  if(nextPla != other.nextPla)
    return false;
  if(moves.size() != other.moves.size())
    return false;
  for(size_t i = 0; i<moves.size(); i++) {
    if(moves[i].pla != other.moves[i].pla)
      return false;
    if(moves[i].loc != other.moves[i].loc)
      return false;
  }
  if(initialTurnNumber != other.initialTurnNumber)
    return false;
  if(hintLoc != other.hintLoc)
    return false;
  if(weight != other.weight)
    return false;
  if(rules != other.rules)
    return false;
  if(encorePhase != other.encorePhase)
    return false;
  if(exactStart != other.exactStart)
    return false;
  return true;
}


//PARSING---------------------------------------------------------------------

static void sgfFail(const string& msg, const string& str, size_t pos) {
  throw IOError(msg + " (pos " + Global::sizeToString(pos) + "):\n" + str);
}
static void sgfFail(const char* msg, const string& str, size_t pos) {
  sgfFail(string(msg),str,pos);
}
static void sgfFail(const string& msg, const string& str, size_t entryPos, size_t pos) {
  throw IOError(msg + " (entryPos " + Global::sizeToString(entryPos) + "):" + " (pos " + Global::sizeToString(pos) + "):\n" + str);
}
static void sgfFail(const char* msg, const string& str, size_t entryPos, size_t pos) {
  sgfFail(string(msg),str,entryPos,pos);
}

static void consume(const string& str, size_t& pos, size_t& newPos) {
  (void)str;
  pos = newPos;
  //cout << "CHAR: " << str[newPos-1] << endl;
}

static char peekSgfTextChar(const string& str, size_t& pos, size_t& newPos) {
  newPos = pos;
  if(newPos >= str.length()) sgfFail("Unexpected end of str", str,newPos);
  return str[newPos++];
}
static char peekSgfChar(const string& str, size_t& pos, size_t& newPos) {
  newPos = pos;
  while(true) {
    if(newPos >= str.length()) sgfFail("Unexpected end of str", str,newPos);
    //Skip any BOM at the start of the file
    if(newPos == 0 && (str.length() >= 3 && str[0] == (char)0xEF && str[1] == (char)0xBB && str[2] == (char)0xBF)) {
      newPos += 3;
      continue;
    }

    char c = str[newPos++];

    //Skip whitespace
    if(Global::isWhitespace(c))
      continue;
    return c;
  }
}

static string parseTextValue(const string& str, size_t& pos) {
  string acc;
  bool escaping = false;
  size_t newPos;
  while(true) {
    char c = peekSgfTextChar(str,pos,newPos);
    if(!escaping && c == ']') {
      break;
    }
    consume(str,pos,newPos);

    if(!escaping && c == '\\') {
      escaping = true;
      continue;
    }
    if(c == '\n' || c == '\r') {
      while(true) {
        c = peekSgfTextChar(str,pos,newPos);
        if(c == '\n' || c == '\r')
          consume(str,pos,newPos);
        else
          break;
      }
      if(!escaping)
        acc += '\n';
      escaping = false;
      continue;
    }
    if(c == '\t' || c == '\v' || c == '\f') {
      escaping = false;
      acc += ' ';
      continue;
    }
    escaping = false;
    acc += c;
  }
  return acc;
}

static bool maybeParseProperty(std::unique_ptr<SgfNode>& node, const string& str, size_t& pos) {
  string key;
  while(true) {
    size_t newPos;
    char c = peekSgfChar(str,pos,newPos);
    if(Global::isAlpha(c)) {
      key += c;
      consume(str,pos,newPos);
    }
    else
      break;
  }
  if(key.length() <= 0)
    return false;

  bool parsedAtLeastOne = false;
  while(true) {
    size_t newPos;
    if(peekSgfChar(str,pos,newPos) != '[')
      break;
    consume(str,pos,newPos);

    if(node->move.pla == C_EMPTY && key == "B") {
      node->move = parseSgfLocOrPassNoSize(parseTextValue(str,pos),P_BLACK);
    }
    else if(node->move.pla == C_EMPTY && key == "W") {
      node->move = parseSgfLocOrPassNoSize(parseTextValue(str,pos),P_WHITE);
    }
    else {
      node->addProperty(key,parseTextValue(str,pos));
    }
    if(peekSgfChar(str,pos,newPos) != ']')
      sgfFail("Expected closing bracket",str,pos);
    consume(str,pos,newPos);

    parsedAtLeastOne = true;
  }
  if(!parsedAtLeastOne)
    sgfFail("No property values for property " + key,str,pos);

  return true;
}

static std::unique_ptr<SgfNode> maybeParseNode(const string& str, size_t& pos) {
  size_t newPos;
  if(peekSgfChar(str,pos,newPos) != ';')
    return nullptr;
  consume(str,pos,newPos);

  std::unique_ptr<SgfNode> node = std::make_unique<SgfNode>();
  while(true) {
    bool suc = maybeParseProperty(node,str,pos);
    if(!suc)
      break;
  }
  return node;
}

static std::unique_ptr<Sgf> maybeParseSgf(const string& str, size_t& pos) {
  if(pos >= str.length())
    return nullptr;

  size_t newPos;
  char c = peekSgfChar(str,pos,newPos);
  if(c != '(')
    return nullptr;
  consume(str,pos,newPos);

  std::unique_ptr<Sgf> rootSgf = nullptr;
  {
    // Stack-based recursion
    std::vector<std::unique_ptr<Sgf>> stack;
    std::vector<size_t> entryPosStack;
    std::unique_ptr<Sgf> returnedChild = nullptr;

    stack.push_back(std::make_unique<Sgf>());
    entryPosStack.push_back(pos);

    while(!stack.empty()) {
      std::unique_ptr<Sgf>& sgf = stack.back();

      if(returnedChild == nullptr) {
        while(true) {
          std::unique_ptr<SgfNode> node = maybeParseNode(str,pos);
          if(node == nullptr)
            break;
          sgf->nodes.push_back(std::move(node));
        }
      }
      else {
        sgf->children.push_back(std::move(returnedChild));
      }

      c = peekSgfChar(str,pos,newPos);

      if(c == '(') {
        consume(str,pos,newPos);
        stack.push_back(std::make_unique<Sgf>());
        entryPosStack.push_back(pos);
      }
      else if (c == ')') {
        consume(str, pos, newPos);
        returnedChild = std::move(stack.back());
        stack.pop_back();
        entryPosStack.pop_back();
      }
      else {
        sgfFail("Expected closing paren for sgf tree",str,entryPosStack.back(),pos);
      }
    }

    rootSgf = std::move(returnedChild);
  }

  // Hack for missing handicap placements in fox
  int handicap = 0;
  if(rootSgf->nodes.size() > 1
     && rootSgf->nodes[0]->hasProperty("AP")
     && (
       contains(rootSgf->nodes[0]->getProperties("AP"),"foxwq")
       || (
         contains(rootSgf->nodes[0]->getProperties("AP"),"GNU Go:3.8") // Some older fox games are labeled as gnugo only
         && rootSgf->getRootPropertyWithDefault("GN","-") == "" // But also have this identifying characteristic
       )
     )
     && rootSgf->getRootPropertyWithDefault("SZ","") == "19"
     && !rootSgf->nodes[0]->hasPlacements()
     && rootSgf->nodes[0]->move.pla == C_EMPTY
     && rootSgf->nodes[1]->move.pla == C_WHITE
     && Global::tryStringToInt(rootSgf->getRootPropertyWithDefault("HA",""),handicap)
     && handicap >= 2
     && handicap <= 9
  ) {
    Board board(19,19);
    PlayUtils::placeFixedHandicap(board, handicap);
    // Older fox sgfs used handicaps with side stones on the north and south rather than east and west
    if(handicap == 6 || handicap == 7) {
      if(rootSgf->hasRootProperty("DT")) {
        bool suc = false;
        SimpleDate date;
        try {
          date = SimpleDate(rootSgf->getRootPropertyWithDefault("DT",""));
          suc = true;
        }
        catch(const StringError&) {}
        if(suc && date < SimpleDate(2018,1,1)) {
          board = SymmetryHelpers::getSymBoard(board,4);
        }
      }
    }

    for(int y = 0; y<board.y_size; y++) {
      for(int x = 0; x<board.x_size; x++) {
        Loc loc = Location::getLoc(x,y,board.x_size);
        if(board.colors[loc] == C_BLACK) {
          ostringstream out;
          writeSgfLoc(out, Location::getLoc(x,y,board.x_size), board.x_size, board.y_size);
          rootSgf->addRootProperty("AB",out.str());
        }
      }
    }
  }
  return rootSgf;
}


std::unique_ptr<Sgf> Sgf::parse(const string& str) {
  size_t pos = 0;
  std::unique_ptr<Sgf> sgf = maybeParseSgf(str,pos);
  uint64_t hash[4];
  SHA2::get256(str.c_str(),hash);
  if(sgf == nullptr || sgf->nodes.size() == 0)
    sgfFail("Empty or invalid sgf (is the opening parenthesis missing?)",str,0);
  sgf->hash = Hash128(hash[0],hash[1]);
  return sgf;
}

std::unique_ptr<Sgf> Sgf::loadFile(const string& file) {
  std::unique_ptr<Sgf> sgf = parse(FileUtils::readFile(file));
  if(sgf != nullptr)
    sgf->fileName = file;
  return sgf;
}

vector<std::unique_ptr<Sgf>> Sgf::loadFiles(const vector<string>& files) {
  vector<std::unique_ptr<Sgf>> sgfs;
  for(int i = 0; i<files.size(); i++) {
    if(i % 10000 == 0)
      cout << "Loaded " << i << "/" << files.size() << " files" << endl;
    try {
      std::unique_ptr<Sgf> sgf = loadFile(files[i]);
      sgfs.push_back(std::move(sgf));
    }
    catch(const IOError& e) {
      cout << "Skipping sgf file: " << files[i] << ": " << e.message << endl;
    }
  }
  return sgfs;
}

vector<std::unique_ptr<Sgf>> Sgf::loadSgfsFile(const string& file) {
  vector<std::unique_ptr<Sgf>> sgfs;
  vector<string> lines = FileUtils::readFileLines(file,'\n');

  for(size_t i = 0; i<lines.size(); i++) {
    string line = Global::trim(lines[i]);
    if(line.length() <= 0)
      continue;
    std::unique_ptr<Sgf> sgf = parse(line);
    sgf->fileName = file;
    sgfs.push_back(std::move(sgf));
  }
  return sgfs;
}


vector<std::unique_ptr<Sgf>> Sgf::loadSgfsFiles(const vector<string>& files) {
  vector<std::unique_ptr<Sgf>> sgfs;
  for(int i = 0; i<files.size(); i++) {
    if(i % 500 == 0)
      cout << "Loaded " << i << "/" << files.size() << " files" << endl;
    try {
      vector<std::unique_ptr<Sgf>> s = loadSgfsFile(files[i]);
      sgfs.insert(sgfs.end(),std::make_move_iterator(s.begin()),std::make_move_iterator(s.end()));
    }
    catch(const IOError& e) {
      cout << "Skipping sgf file: " << files[i] << ": " << e.message << endl;
    }
  }
  return sgfs;
}

std::vector<std::unique_ptr<Sgf>> Sgf::loadSgfOrSgfsLogAndIgnoreErrors(const string& fileName, Logger& logger) {
  if(FileHelpers::isMultiSgfs(fileName)) {
    try {
      return Sgf::loadSgfsFile(fileName);
    }
    catch(const StringError& e) {
      logger.write("Invalid SGFS " + fileName + ": " + e.what());
      return std::vector<std::unique_ptr<Sgf>>();
    }
  }
  else {
    std::unique_ptr<Sgf> sgf = nullptr;
    try {
      sgf = Sgf::loadFile(fileName);
    }
    catch(const StringError& e) {
      logger.write("Invalid SGF " + fileName + ": " + e.what());
      return std::vector<std::unique_ptr<Sgf>>();
    }
    std::vector<std::unique_ptr<Sgf>> ret;
    ret.push_back(std::move(sgf));
    return ret;
  }
}



CompactSgf::CompactSgf(const Sgf& sgf)
  :fileName(sgf.fileName),
   rootNode(),
   placements(),
   moves(),
   passForKoLocs(),
   xSize(),
   ySize(),
   depth(),
   sgfWinner(),
   hash(sgf.hash)
{
  XYSize size = sgf.getXYSize();
  xSize = size.x;
  ySize = size.y;
  depth = sgf.depth();

  sgf.getPlacements(placements, xSize, ySize);
  sgf.getMoves(moves, xSize, ySize, &passForKoLocs);

  checkNonEmpty(sgf.nodes);
  rootNode = *(sgf.nodes[0]);

  sgfWinner = rootNode.getSgfWinner();
}

CompactSgf::CompactSgf(Sgf&& sgf)
  :fileName(std::move(sgf.fileName)),
   rootNode(),
   placements(),
   moves(),
   passForKoLocs(),
   xSize(),
   ySize(),
   depth(),
   sgfWinner(),
   hash(sgf.hash)
{
  XYSize size = sgf.getXYSize();
  xSize = size.x;
  ySize = size.y;
  depth = sgf.depth();

  sgf.getPlacements(placements, xSize, ySize);
  sgf.getMoves(moves, xSize, ySize, &passForKoLocs);

  checkNonEmpty(sgf.nodes);
  rootNode = std::move(*sgf.nodes[0]);
  sgf.nodes.clear();
  sgf.children.clear();
  sgfWinner = rootNode.getSgfWinner();
}

CompactSgf::~CompactSgf() {
}


std::unique_ptr<CompactSgf> CompactSgf::parse(const string& str) {
  std::unique_ptr<Sgf> sgf = Sgf::parse(str);
  return std::make_unique<CompactSgf>(std::move(*sgf));
}

std::unique_ptr<CompactSgf> CompactSgf::loadFile(const string& file) {
  std::unique_ptr<Sgf> sgf = Sgf::loadFile(file);
  return std::make_unique<CompactSgf>(std::move(*sgf));
}

vector<std::unique_ptr<CompactSgf>> CompactSgf::loadFiles(const vector<string>& files) {
  vector<std::unique_ptr<CompactSgf>> sgfs;
  for(size_t i = 0; i<files.size(); i++) {
    if(i % 10000 == 0)
      cout << "Loaded " << i << "/" << files.size() << " files" << endl;
    try {
      std::unique_ptr<CompactSgf> sgf = loadFile(files[i]);
      sgfs.push_back(std::move(sgf));
    }
    catch(const IOError& e) {
      cout << "Skipping sgf file: " << files[i] << ": " << e.message << endl;
    }
  }
  return sgfs;
}

bool CompactSgf::hasRules() const {
  return rootNode.hasProperty("RU");
}

Rules CompactSgf::getRulesOrFail() const {
  Rules rules = rootNode.getRulesFromRUTagOrFail();
  rules.komi = rootNode.getKomiOrFail();
  return rules;
}

Rules CompactSgf::getRulesOrFailAllowUnspecified(const Rules& defaultRules) const {
  Rules rules;
  if(!hasRules())
    rules = defaultRules;
  else
    rules = rootNode.getRulesFromRUTagOrFail();

  if(rootNode.hasProperty("KM"))
    rules.komi = rootNode.getKomiOrFail();
  return rules;
}

Rules CompactSgf::getRulesOrWarn(const Rules& defaultRules, const std::function<void(const string& msg)>& f) const {
  if(!hasRules()) {
    Rules rules = defaultRules;
    if(rootNode.hasProperty("KM")) {
      try {
        rules.komi = rootNode.getKomiOrFail();
      }
      catch(const std::exception& e) {
        f("Sgf has no rules, also there was an error parsing komi, using default rules: " + rules.toString());
        return rules;
      }
      f("Sgf has no rules, using default rules with SGF-specified komi: " + rules.toString());
      return rules;
    }
    else {
      f("Sgf has no rules or komi, using default rules: " + rules.toString());
      return rules;
    }
  }

  Rules rules;
  try {
    rules = rootNode.getRulesFromRUTagOrFail();
  }
  catch(const std::exception& e) {
    rules = defaultRules;
    if(rootNode.hasProperty("KM")) {
      try {
        rules.komi = rootNode.getKomiOrFail();
      }
      catch(const std::exception&) {}
    }
    f("WARNING: using default rules " + rules.toString() + " because could not parse sgf rules: " + e.what());
    return rules;
  }

  if(rootNode.hasProperty("KM")) {
    try {
      rules.komi = rootNode.getKomiOrFail();
    }
    catch(const std::exception& e) {
      f("There was an error parsing komi, using default komi with rules: " + rules.toString());
    }
  }
  return rules;
}


int CompactSgf::getBeganInEncorePhase() const {
  if(!rootNode.hasProperty("C"))
    return 0;
  const string key = "beganInEncorePhase=";
  for(const string& comment: rootNode.getProperties("C")) {
    size_t pos = comment.find(key);
    if(pos == string::npos)
      continue;
    pos += key.size();
    if(pos < comment.size() && (comment[pos] == '1' || comment[pos] == '2'))
      return comment[pos] - '0';
  }
  return 0;
}

void CompactSgf::setupInitialBoardAndHist(
  const Rules& initialRules, Board& board, Player& nextPla, BoardHistory& hist, const BoardHistoryModes& modes, bool useBeganInEncorePhase
) const {
  Color plPlayer = rootNode.getPLSpecifiedColor();
  if(plPlayer == P_BLACK || plPlayer == P_WHITE)
    nextPla = plPlayer;
  else {
    bool hasBlack = false;
    bool allBlack = true;
    for(int i = 0; i<placements.size(); i++) {
      if(placements[i].pla == P_BLACK)
        hasBlack = true;
      else
        allBlack = false;
    }
    if(hasBlack && allBlack)
      nextPla = P_WHITE;
    else
      nextPla = P_BLACK;
  }

  // Override with the actual color of the move, if it exists
  if(moves.size() > 0)
    nextPla = moves[0].pla;

  board = Board(xSize,ySize);
  bool suc = board.setStonesFailIfNoLibs(placements);
  if(!suc)
    throw StringError("setupInitialBoardAndHist: initial board position contains invalid stones or zero-liberty stones");
  //The cleanup phases exist only under territory scoring. If the caller chose other rules, start in the main phase.
  int encorePhase = (useBeganInEncorePhase && initialRules.scoringRule == Rules::SCORING_TERRITORY) ? getBeganInEncorePhase() : 0;
  hist = BoardHistory(board,nextPla,initialRules,encorePhase,modes);
  if(hist.initialTurnNumber < board.numStonesOnBoard())
    hist.initialTurnNumber = board.numStonesOnBoard();
}

Loc CompactSgf::getReplayLoc(const Board& board, const BoardHistory& hist, int64_t turnIdx) const {
  Loc passForKoLoc = passForKoLocs[turnIdx];
  if(moves[turnIdx].loc == Board::PASS_LOC && passForKoLoc != Board::NULL_LOC && hist.isPassForKo(board,passForKoLoc,moves[turnIdx].pla))
    return passForKoLoc;
  return moves[turnIdx].loc;
}

void CompactSgf::playMovesAssumeLegal(Board& board, Player& nextPla, BoardHistory& hist, int64_t turnIdx) const {
  if(turnIdx < 0 || turnIdx > (int64_t)moves.size())
    throw StringError(
      Global::strprintf(
        "Attempting to set up position from SGF for invalid turn idx %lld, valid values are %lld to %lld",
        (long long)turnIdx, (long long)0, (long long)moves.size()
      )
    );

  for(int64_t i = 0; i<turnIdx; i++) {
    hist.makeBoardMoveAssumeLegal(board,getReplayLoc(board,hist,i),moves[i].pla,NULL);
    nextPla = getOpp(moves[i].pla);
  }
}

void CompactSgf::playMovesTolerant(Board& board, Player& nextPla, BoardHistory& hist, int64_t turnIdx, bool preventEncore) const {
  if(turnIdx < 0 || turnIdx > (int64_t)moves.size())
    throw StringError(
      Global::strprintf(
        "Attempting to set up position from SGF for invalid turn idx %lld, valid values are %lld to %lld",
        (long long)turnIdx, (long long)0, (long long)moves.size()
      )
    );

  for(int64_t i = 0; i<turnIdx; i++) {
    Loc loc = getReplayLoc(board,hist,i);
    bool suc = hist.makeBoardMoveTolerant(board,loc,moves[i].pla,preventEncore);
    if(!suc)
      throw StringError("Illegal move in " + fileName + " turn " + Global::int64ToString(i) + " move " + Location::toString(loc, board.x_size, board.y_size));
    nextPla = getOpp(moves[i].pla);
  }
}

void CompactSgf::setupBoardAndHistAssumeLegal(const Rules& initialRules, Board& board, Player& nextPla, BoardHistory& hist, int64_t turnIdx, const BoardHistoryModes& modes) const {
  const bool useBeganInEncorePhase = true;
  setupInitialBoardAndHist(initialRules, board, nextPla, hist, modes, useBeganInEncorePhase);
  playMovesAssumeLegal(board, nextPla, hist, turnIdx);
}

void CompactSgf::setupBoardAndHistTolerant(const Rules& initialRules, Board& board, Player& nextPla, BoardHistory& hist, int64_t turnIdx, bool preventEncore, const BoardHistoryModes& modes) const {
  setupInitialBoardAndHist(initialRules, board, nextPla, hist, modes, !preventEncore);
  playMovesTolerant(board, nextPla, hist, turnIdx, preventEncore);
}


void WriteSgf::printGameResult(ostream& out, const BoardHistory& hist)
{
  printGameResult(out,hist,std::numeric_limits<double>::quiet_NaN());
}
void WriteSgf::printGameResult(ostream& out, const BoardHistory& hist, double overrideFinishedWhiteScore) {
  if(hist.isGameFinished) {
    out << "RE[";
    out << WriteSgf::gameResultNoSgfTag(hist, overrideFinishedWhiteScore);
    out << "]";
  }
}

string WriteSgf::gameResultNoSgfTag(const BoardHistory& hist) {
  return gameResultNoSgfTag(hist,std::numeric_limits<double>::quiet_NaN());
}
string WriteSgf::gameResultNoSgfTag(const BoardHistory& hist, double overrideFinishedWhiteScore) {
  if(!hist.isGameFinished)
    return "";
  else if(hist.isNoResult)
    return "Void";
  else if(hist.isResignation && hist.winner == C_BLACK)
    return "B+R";
  else if(hist.isResignation && hist.winner == C_WHITE)
    return "W+R";

  if(!std::isnan(overrideFinishedWhiteScore)) {
    if(overrideFinishedWhiteScore < 0)
      return "B+" + Global::doubleToString(-overrideFinishedWhiteScore);
    else if(overrideFinishedWhiteScore > 0)
      return "W+" + Global::doubleToString(overrideFinishedWhiteScore);
    else
      return "0";
  }
  else {
    if(hist.winner == C_BLACK)
      return "B+" + Global::doubleToString(-hist.finalWhiteMinusBlackScore);
    else if(hist.winner == C_WHITE)
      return "W+" + Global::doubleToString(hist.finalWhiteMinusBlackScore);
    else if(hist.winner == C_EMPTY)
      return "0";
    else
      ASSERT_UNREACHABLE;
  }
  return "";
}
void WriteSgf::writeSgf(
  ostream& out, const string& bName, const string& wName,
  const BoardHistory& endHist,
  const FinishedGameData* gameData,
  bool tryNicerRulesString,
  bool omitResignPlayerMove
) {
  writeSgf(
    out,
    bName,
    wName,
    endHist,
    gameData,
    tryNicerRulesString,
    omitResignPlayerMove,
    std::numeric_limits<double>::quiet_NaN()
  );
}

void WriteSgf::writeSgf(
  ostream& out, const string& bName, const string& wName,
  const BoardHistory& endHist,
  const FinishedGameData* gameData,
  bool tryNicerRulesString,
  bool omitResignPlayerMove,
  double overrideFinishedWhiteScore
) {
  writeSgf(
    out,
    bName,
    wName,
    endHist,
    gameData,
    tryNicerRulesString,
    omitResignPlayerMove,
    overrideFinishedWhiteScore,
    std::vector<std::string>()
  );
}


void WriteSgf::writeSgf(
  ostream& out, const string& bName, const string& wName,
  const BoardHistory& endHist,
  const std::vector<std::string>& extraComments
) {
  writeSgf(
    out,
    bName,
    wName,
    endHist,
    NULL,
    false,
    false,
    std::numeric_limits<double>::quiet_NaN(),
    extraComments
  );
}

//Writes the game given by initialBoard, initialPla, initialEncorePhase and moves, as described for writeSgfForMoves.
static void writeSgfHelper(
  ostream& out, const string& bName, const string& wName,
  const BoardHistory& endHist,
  const Board& initialBoard, Player initialPla, int initialEncorePhase, int handicapForSgf,
  const vector<Move>& moves, const vector<Loc>& passForKoLocs,
  const FinishedGameData* gameData,
  bool tryNicerRulesString,
  bool omitResignPlayerMove,
  double overrideFinishedWhiteScore,
  const std::vector<std::string>& extraComments
) {
  testAssert(moves.size() == passForKoLocs.size());
  const Rules& rules = endHist.rules;

  int xSize = initialBoard.x_size;
  int ySize = initialBoard.y_size;
  out << "(;FF[4]GM[1]";
  if(xSize == ySize)
    out << "SZ[" << xSize << "]";
  else
    out << "SZ[" << xSize << ":" << ySize << "]";
  out << "PB[" << bName << "]";
  out << "PW[" << wName << "]";
  out << "HA[" << handicapForSgf << "]";

  out << "KM[" << rules.komi << "]";
  out << "RU[" << (tryNicerRulesString ? rules.toStringNoKomiMaybeNice() : rules.toStringNoKomi()) << "]";
  WriteSgf::printGameResult(out,endHist,overrideFinishedWhiteScore);

  bool hasAB = false;
  for(int y = 0; y<ySize; y++) {
    for(int x = 0; x<xSize; x++) {
      Loc loc = Location::getLoc(x,y,xSize);
      if(initialBoard.colors[loc] == C_BLACK) {
        if(!hasAB) {
          out << "AB";
          hasAB = true;
        }
        out << "[";
        writeSgfLoc(out,loc,xSize,ySize);
        out << "]";
      }
    }
  }

  bool hasAW = false;
  for(int y = 0; y<ySize; y++) {
    for(int x = 0; x<xSize; x++) {
      Loc loc = Location::getLoc(x,y,xSize);
      if(initialBoard.colors[loc] == C_WHITE) {
        if(!hasAW) {
          out << "AW";
          hasAW = true;
        }
        out << "[";
        writeSgfLoc(out,loc,xSize,ySize);
        out << "]";
      }
    }
  }

  //Readers take the first player from the first move, or if there are no moves, assume white if the setup stones
  //are all black and black otherwise. Record it explicitly only when that would be wrong.
  {
    const bool firstMoveIsOmittedResign =
      omitResignPlayerMove && moves.size() == 1 && endHist.isGameFinished && endHist.isResignation &&
      endHist.winner == getOpp(moves[0].pla);
    Player inferredPla;
    if(moves.size() > 0 && !firstMoveIsOmittedResign)
      inferredPla = moves[0].pla;
    else
      inferredPla = (hasAB && !hasAW) ? P_WHITE : P_BLACK;
    if(inferredPla != initialPla)
      out << "PL[" << (initialPla == P_WHITE ? "W" : "B") << "]";
  }

  size_t startTurnIdx = 0;
  ostringstream commentOut;
  if(gameData != NULL) {
    startTurnIdx = gameData->startHist.moveHistory.size();
    commentOut << "startTurnIdx=" << startTurnIdx;
    commentOut << ",initTurnNum=" << gameData->startHist.initialTurnNumber;
    commentOut << ",gameHash=" << gameData->gameHash;

    static_assert(FinishedGameData::NUM_MODES == 8, "");
    if(gameData->mode == FinishedGameData::MODE_NORMAL)
      commentOut << "," << "gtype=normal";
    else if(gameData->mode == FinishedGameData::MODE_CLEANUP_TRAINING)
      commentOut << "," << "gtype=cleanuptraining";
    else if(gameData->mode == FinishedGameData::MODE_FORK)
      commentOut << "," << "gtype=fork";
    else if(gameData->mode == FinishedGameData::MODE_HANDICAP)
      commentOut << "," << "gtype=handicap";
    else if(gameData->mode == FinishedGameData::MODE_SGFPOS)
      commentOut << "," << "gtype=sgfpos";
    else if(gameData->mode == FinishedGameData::MODE_HINTPOS)
      commentOut << "," << "gtype=hintpos";
    else if(gameData->mode == FinishedGameData::MODE_HINTFORK)
      commentOut << "," << "gtype=hintfork";
    else if(gameData->mode == FinishedGameData::MODE_ASYM)
      commentOut << "," << "gtype=asym";
    else
      commentOut << "," << "gtype=other";

    if(gameData->beganInEncorePhase != 0)
      commentOut << "," << "beganInEncorePhase=" << gameData->beganInEncorePhase;
    if(gameData->usedInitialPosition != 0)
      commentOut << "," << "usedInitialPosition=" << gameData->usedInitialPosition;
    if(gameData->playoutDoublingAdvantage != 0)
      commentOut << "," << "pdaWhite=" << ((gameData->playoutDoublingAdvantagePla == P_WHITE ? 1 : -1) * gameData->playoutDoublingAdvantage);

    for(int j = 0; j<gameData->changedNeuralNets.size(); j++) {
      commentOut << ",newNeuralNetTurn" << gameData->changedNeuralNets[j]->turnIdx
          << "=" << gameData->changedNeuralNets[j]->name;
    }
    if(gameData->bTimeUsed > 0 || gameData->wTimeUsed > 0) {
      commentOut << "," << "bTimeUsed=" << gameData->bTimeUsed;
      commentOut << "," << "wTimeUsed=" << gameData->wTimeUsed;
    }
    testAssert(moves.size() <= startTurnIdx + gameData->whiteValueTargetsByTurn.size());
  }

  //Self-play game data records this above. Otherwise record it here, so that reading the SGF back starts in that phase.
  if(gameData == NULL && initialEncorePhase != 0) {
    if(commentOut.str().length() > 0)
      commentOut << ",";
    commentOut << "beganInEncorePhase=" << initialEncorePhase;
  }

  if(extraComments.size() > 0) {
    if(commentOut.str().length() > 0)
      commentOut << " ";
    commentOut << extraComments[0];
  }

  if(commentOut.str().length() > 0)
    out << "C[" << commentOut.str() << "]";

  string comment;
  for(size_t i = 0; i<moves.size(); i++) {
    comment.clear();
    out << ";";

    Loc loc = moves[i].loc;
    Player pla = moves[i].pla;

    bool isResignMove = endHist.isGameFinished && endHist.isResignation && endHist.winner == getOpp(pla) && i+1 == moves.size();
    if(!(omitResignPlayerMove && isResignMove)) {
      if(pla == P_BLACK)
        out << "B[";
      else
        out << "W[";
      writeSgfLoc(out,loc,xSize,ySize);
      out << "]";

      if(passForKoLocs[i] != Board::NULL_LOC) {
        out << "TR[";
        writeSgfLoc(out,passForKoLocs[i],xSize,ySize);
        out << "]";
        comment += "Pass for ko";
      }
    }

    if(gameData != NULL && i >= startTurnIdx) {
      size_t turnAfterStart = i-startTurnIdx;
      if(turnAfterStart < gameData->whiteValueTargetsByTurn.size()) {
        const ValueTargets& targets = gameData->whiteValueTargetsByTurn[turnAfterStart];
        char winBuf[32];
        char lossBuf[32];
        char noResultBuf[32];
        char scoreBuf[32];
        sprintf(winBuf,"%.2f",targets.win);
        sprintf(lossBuf,"%.2f",targets.loss);
        sprintf(noResultBuf,"%.2f",targets.noResult);
        sprintf(scoreBuf,"%.1f",targets.score);
        if(comment.length() > 0)
          comment += " ";
        comment += winBuf;
        comment += " ";
        comment += lossBuf;
        comment += " ";
        comment += noResultBuf;
        comment += " ";
        comment += scoreBuf;
      }
      if(turnAfterStart < gameData->policyTargetsByTurn.size()) {
        bool wasReanalyzed =
          turnAfterStart < gameData->reanalysisByTurn.size() && gameData->reanalysisByTurn[turnAfterStart].wasReanalyzed;
        char visitsBuf[32];
        if(comment.length() > 0)
          comment += " ";
        if(wasReanalyzed) {
          //The move was chosen by the original cheap search, whose visits we report as v=, but the recorded
          //targets and stats come from the post-game reanalysis search, whose visits we report as rv=.
          sprintf(visitsBuf,"%d",(int)(gameData->reanalysisByTurn[turnAfterStart].originalNumVisits));
          comment += "v=";
          comment += visitsBuf;
          sprintf(visitsBuf,"%d",(int)(gameData->policyTargetsByTurn[turnAfterStart].unreducedNumVisits));
          comment += " rv=";
          comment += visitsBuf;
        }
        else {
          sprintf(visitsBuf,"%d",(int)(gameData->policyTargetsByTurn[turnAfterStart].unreducedNumVisits));
          comment += "v=";
          comment += visitsBuf;
        }
      }
      if(turnAfterStart < gameData->targetWeightByTurnUnrounded.size()) {
        char weightBuf[32];
        sprintf(weightBuf,"%.2f",gameData->targetWeightByTurnUnrounded[turnAfterStart]);
        if(comment.length() > 0)
          comment += " ";
        comment += "weight=";
        comment += weightBuf;
      }
    }

    if(endHist.isGameFinished && i+1 == moves.size()) {
      if(comment.length() > 0)
        comment += " ";
      comment += "result=" + WriteSgf::gameResultNoSgfTag(endHist,overrideFinishedWhiteScore);
    }

    if(extraComments.size() > i+1) {
      if(comment.length() > 0)
        comment += " ";
      comment += extraComments[i+1];
    }

    if(comment.length() > 0)
      out << "C[" << comment << "]";
  }
  out << ")";
}

void WriteSgf::writeSgf(
  ostream& out, const string& bName, const string& wName,
  const BoardHistory& endHist,
  const FinishedGameData* gameData,
  bool tryNicerRulesString,
  bool omitResignPlayerMove,
  double overrideFinishedWhiteScore,
  const std::vector<std::string>& extraComments
) {
  int handicapForSgf;
  if(gameData != NULL)
    handicapForSgf = gameData->handicapForSgf;
  else {
    BoardHistory histCopy(endHist);
    //Always use true for computing the handicap value that goes into an sgf
    histCopy.setAssumeMultipleStartingBlackMovesAreHandicap(true);
    handicapForSgf = histCopy.computeNumHandicapStones();
  }

  //BoardHistory records a pass for ko as a move at the ko. Write it as a marked pass.
  //Replay faithfully from the same initial state the game was played from.
  vector<Move> moves;
  vector<Loc> passForKoLocs;
  Board board(endHist.initialBoard);
  BoardHistory hist = endHist.copyToInitial();
  for(size_t i = 0; i<endHist.moveHistory.size(); i++) {
    Loc loc = endHist.moveHistory[i].loc;
    Player pla = endHist.moveHistory[i].pla;
    if(hist.isPassForKo(board,loc,pla)) {
      moves.push_back(Move(Board::PASS_LOC,pla));
      passForKoLocs.push_back(loc);
    }
    else {
      moves.push_back(Move(loc,pla));
      passForKoLocs.push_back(Board::NULL_LOC);
    }
    hist.makeBoardMoveAssumeLegal(board,loc,pla,NULL);
  }

  writeSgfHelper(
    out,bName,wName,endHist,endHist.initialBoard,endHist.initialPla,endHist.initialEncorePhase,handicapForSgf,
    moves,passForKoLocs,gameData,tryNicerRulesString,omitResignPlayerMove,overrideFinishedWhiteScore,extraComments
  );
}

void WriteSgf::writeSgfForMoves(
  ostream& out, const string& bName, const string& wName,
  const BoardHistory& endHist,
  const Board& initialBoard, Player initialPla, int initialEncorePhase,
  const vector<Move>& moves, const vector<Loc>& passForKoLocs,
  bool tryNicerRulesString,
  double overrideFinishedWhiteScore
) {
  //Count handicap stones from the game being written, which may differ from the one endHist was made from. Count them
  //the way endHist does, so that the handicap agrees with the result.
  int handicapForSgf;
  {
    BoardHistory hist(initialBoard,initialPla,endHist.rules,0,endHist.modes);
    hist.setAssumeMultipleStartingBlackMovesAreHandicap(endHist.assumeMultipleStartingBlackMovesAreHandicap);
    hist.setOverrideNumHandicapStones(endHist.overrideNumHandicapStones);
    for(size_t i = 0; i<moves.size() && !hist.scoringState.handicapCountIsFinal(); i++)
      hist.scoringState.updateHandicapCountAfterMove(moves[i].loc,moves[i].pla);
    handicapForSgf = hist.computeNumHandicapStones();
  }

  writeSgfHelper(
    out,bName,wName,endHist,initialBoard,initialPla,initialEncorePhase,handicapForSgf,
    moves,passForKoLocs,NULL,tryNicerRulesString,false,overrideFinishedWhiteScore,std::vector<std::string>()
  );
}
