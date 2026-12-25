#ifndef CORE_CONFIG_PARSER_H_
#define CORE_CONFIG_PARSER_H_

#include <limits>
#include <mutex>

#include "../core/global.h"
#include "../core/logger.h"
#include "../core/commontypes.h"

/* Parses simple configs like:

#This is a comment
foo = true
bar = 64
baz = yay

*/

class ConfigParser {
 public:
  ConfigParser(bool keysOverride = false, bool keysOverrideFromIncludes = true);
  ConfigParser(const std::string& file, bool keysOverride = false, bool keysOverrideFromIncludes = true);
  ConfigParser(const char *file, bool keysOverride = false, bool keysOverrideFromIncludes = true);
  //allowIncludes: whether @include directives are processed. Pass false for text from an untrusted source, such as
  //a server, so that the text cannot make us read local files.
  ConfigParser(std::istream& in, bool keysOverride = false, bool keysOverrideFromIncludes = true, bool allowIncludes = true);
  ConfigParser(const std::map<std::string, std::string>& kvs);
  ConfigParser(const ConfigParser& source);
  ~ConfigParser();

  ConfigParser& operator=(const ConfigParser& other) = delete;
  ConfigParser(ConfigParser&& other) = delete;
  ConfigParser& operator=(ConfigParser&& other) = delete;

  void initialize(const std::string& file);
  void initialize(std::istream& in);
  void initialize(const std::map<std::string, std::string>& kvs);

  void overrideKey(const std::string& key, const std::string& value);
  void overrideKeys(const std::string& fname);
  void overrideKeys(const std::map<std::string, std::string>& newkvs);
  //mutexKeySets: For each pair of sets (A,B), if newkvs sets anything in A to a non-empty value, erase every existing key that overlaps with B, and vice versa.
  void overrideKeys(const std::map<std::string, std::string>& newkvs, const std::vector<std::pair<std::set<std::string>,std::set<std::string>>>& mutexKeySets);
  //Same, for the keys set by the file fname.
  void overrideKeys(const std::string& fname, const std::vector<std::pair<std::set<std::string>,std::set<std::string>>>& mutexKeySets);
  static std::map<std::string,std::string> parseCommaSeparated(const std::string& commaSeparatedValues);

  void warnUnusedKeys(std::ostream& out, Logger* logger) const;
  void markKeyUsed(const std::string& key);
  void markAllKeysUsedWithPrefix(const std::string& prefix);
  void unsetUsedKey(const std::string& key);
  void applyAlias(const std::string& mapThisKey, const std::string& toThisKey);

  std::vector<std::string> unusedKeys() const;
  //The config file name, followed by a note if overrides were applied, for use in messages.
  std::string getFileName() const;
  std::string getContents() const;
  std::string getAllKeyVals() const;

  bool contains(const std::string& key) const;
  bool containsAny(const std::vector<std::string>& possibleKeys) const;
  bool containsAnyKeyContaining(const std::string& substring) const;
  std::string firstFoundOrFail(const std::vector<std::string>& possibleKeys) const;
  std::string firstFoundOrEmpty(const std::vector<std::string>& possibleKeys) const;

  std::string getString(const std::string& key);
  bool getBool(const std::string& key);
  enabled_t getEnabled(const std::string& key);

  std::string getString(const std::string& key, const std::set<std::string>& possibles);
  int getInt(const std::string& key, int min = std::numeric_limits<int>::lowest(), int max = std::numeric_limits<int>::max());
  int64_t getInt64(const std::string& key, int64_t min = std::numeric_limits<int64_t>::lowest(), int64_t max = std::numeric_limits<int64_t>::max());
  uint64_t getUInt64(const std::string& key, uint64_t min = std::numeric_limits<uint64_t>::lowest(), uint64_t max = std::numeric_limits<uint64_t>::max());
  float getFloat(const std::string& key, float min = std::numeric_limits<float>::lowest(), float max = std::numeric_limits<float>::max());
  double getDouble(const std::string& key, double min = std::numeric_limits<double>::lowest(), double max = std::numeric_limits<double>::max());

  std::vector<std::string> getStrings(const std::string& key);
  std::vector<std::string> getStringsNonEmptyTrim(const std::string& key);
  std::vector<bool> getBools(const std::string& key);

  //Elements are trimmed before checking them against possibles. The version without possibles does not trim, since
  //its elements may be file paths whose leading or trailing spaces matter.
  std::vector<std::string> getStrings(const std::string& key, const std::set<std::string>& possibles);
  std::vector<int> getInts(const std::string& key, int min = std::numeric_limits<int>::lowest(), int max = std::numeric_limits<int>::max());
  std::vector<int64_t> getInt64s(const std::string& key, int64_t min = std::numeric_limits<int64_t>::lowest(), int64_t max = std::numeric_limits<int64_t>::max());
  std::vector<uint64_t> getUInt64s(const std::string& key, uint64_t min = std::numeric_limits<uint64_t>::lowest(), uint64_t max = std::numeric_limits<uint64_t>::max());
  std::vector<float> getFloats(const std::string& key, float min = std::numeric_limits<float>::lowest(), float max = std::numeric_limits<float>::max());
  std::vector<double> getDoubles(const std::string& key, double min = std::numeric_limits<double>::lowest(), double max = std::numeric_limits<double>::max());

  std::vector<std::pair<int,int>> getNonNegativeIntDashedPairs(const std::string& key, int min, int max);

private:
  bool initialized;
  //The config file this was initialized from, or empty if none.
  std::string fileName;
  //Whether overrides such as -override-config or per-query settings were applied on top of the file.
  bool overridesApplied;
  std::string contents;
  std::map<std::string, std::string> keyValues;

  // If true, overriding keys within the same file is possible
  bool keysOverrideEnabled;
  // If true (default), overriding keys from included files is possible
  bool keysOverrideFromIncludes;
  bool allowIncludes;

  // Current reading state variables
  // Current filename being processed (can differ from fileName in case of using @include directive)
  int curLineNum = 0;
  std::string curFilename;
  // Normalized paths of the files currently being read, outermost first, for detecting circular includes.
  std::vector<std::string> openFilePaths;

  // Directories of the files currently being read, outermost first. Relative includes resolve against the last one.
  std::vector<std::string> baseDirs;

  // Currently unused. Messages tracking what overrides occurred.
  std::vector<std::string> logMessages;

  mutable std::mutex usedKeysMutex;
  std::set<std::string> usedKeys;

  void initializeInternal(std::istream& in);
  void processIncludedFile(const std::string& fname);
  void eraseMutexKeyConflicts(
    const std::map<std::string, std::string>& newkvs,
    const std::vector<std::pair<std::set<std::string>,std::set<std::string>>>& mutexKeySets
  );
  void readStreamContent(std::istream& in);
  std::string lineAndFileInfo() const;
  //Where this config came from, for error messages, such as " in config file X", or empty if unknown.
  std::string sourceDescription() const;
  std::string extractBaseDir(const std::string &fname);

  bool parseKeyValue(const std::string& trimmedLine, std::string& key, std::string& value) const;
};



#endif  // CORE_CONFIG_PARSER_H_
