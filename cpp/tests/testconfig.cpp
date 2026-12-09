#include "../tests/tests.h"

#include "../core/config_parser.h"
#include "../core/fileutils.h"
#include "../core/mainargs.h"
#include "../core/test.h"
#include "../command/commandline.h"
#include "../program/setup.h"

#include "../distributed/client.h"

using namespace std;
using namespace TestCommon;

using json = nlohmann::json;

void Tests::runInlineConfigTests() {
  {
    string s = R"%%(
)%%";
    istringstream in(s);
    ConfigParser cfg(in);
    string expected = "";
    testAssert(expected == cfg.getAllKeyVals());
  }
  {
    string s = R"%%(
a1 = k2
#comment
 #comment
  #= == == ayay
  #a = b
  b1 = c5
_c_ = 43
d_= 5
e=6
f =7
abc =    def
bcd    =  g#foo
c-de =  g  #"test's"=== =
_a = "quoted"
_b= "quoted "  #hmm##
 _c =" quoted "
_d =" some # symbols \" yay " # later comment
 _e  = "\"\"\\"  # comment
# _f  = "\"\"\\"  # comment
key =  with spaces
quotes =  i'm a value " with " quotes! # hmmm"!
 test=back\slashes don't \escape \\here\
 test2=back\slashes don't \escape \\here\#comment
)%%";
    istringstream in(s);
    ConfigParser cfg(in);
    string expected =
      "_a = quoted" "\n"
      "_b = quoted " "\n"
      "_c =  quoted " "\n"
      "_c_ = 43" "\n"
      "_d =  some # symbols \" yay " "\n"
      "_e = \"\"\\" "\n"
      "a1 = k2" "\n"
      "abc = def" "\n"
      "b1 = c5" "\n"
      "bcd = g" "\n"
      "c-de = g" "\n"
      "d_ = 5" "\n"
      "e = 6" "\n"
      "f = 7" "\n"
      "key = with spaces" "\n"
      "quotes = i'm a value \" with \" quotes!" "\n"
      "test = back\\slashes don't \\escape \\\\here\\" "\n"
      "test2 = back\\slashes don't \\escape \\\\here\\" "\n"
      ;
    testAssert(expected == cfg.getAllKeyVals());
  }

  auto isCfgFail = [](const string& s) {
    istringstream in(s);
    bool failed = false;
    try {
      ConfigParser cfg(in);
    }
    catch(const StringError&) {
      failed = true;
    }
    return failed;
  };

  {
    string s = R"%%(
abc
)%%";
    testAssert(isCfgFail(s));
  }
  {
    string s = R"%%(
abc =
)%%";
    testAssert(isCfgFail(s));
  }
  {
    string s = R"%%(
abc = # comment
)%%";
    testAssert(isCfgFail(s));
  }
  {
    string s = R"%%(
abc = ""
)%%";
    testAssert(isCfgFail(s));
  }
  {
    string s = R"%%(
abc = ""def
)%%";
    testAssert(isCfgFail(s));
  }
  {
    string s = R"%%(
abc = "data"def
)%%";
    testAssert(isCfgFail(s));
  }
  {
    string s = R"%%(
abc = "data" def
)%%";
    testAssert(isCfgFail(s));
  }
  {
    string s = R"%%(
abc = "data"# def
)%%";
    testAssert(!isCfgFail(s));
  }
  {
    string s = R"%%(
abc = "data" #def
)%%";
    testAssert(!isCfgFail(s));
  }
  {
    string s = R"%%(
 =
)%%";
    testAssert(isCfgFail(s));
  }
  {
    string s = R"%%(
=
)%%";
    testAssert(isCfgFail(s));
  }
  {
    string s = R"%%(
= # foo
)%%";
    testAssert(isCfgFail(s));
  }
  {
    string s = R"%%(
"abc" = def
)%%";
    testAssert(isCfgFail(s));
  }
  {
    string s = R"%%(
a!b = def
)%%";
    testAssert(isCfgFail(s));
  }
  {
    string s = R"%%(
a#b = def
)%%";
    testAssert(isCfgFail(s));
  }
  {
    string s = R"%%(
a$b = def
)%%";
    testAssert(isCfgFail(s));
  }
  {
    string s = R"%%(
a%b = def
)%%";
    testAssert(isCfgFail(s));
  }
  {
    string s = R"%%(
a@b = def
)%%";
    testAssert(isCfgFail(s));
  }
  {
    string s = R"%%(
#ab = def
)%%";
    testAssert(!isCfgFail(s));
  }
  {
    string s = R"%%(
0ab = def
)%%";
    testAssert(!isCfgFail(s));
  }
  {
    string s = R"%%(
!ab = def
)%%";
    testAssert(isCfgFail(s));
  }
  {
    string s = R"%%(
a-x = c-y
)%%";
    testAssert(!isCfgFail(s));
  }
  {
    string s = R"%%(
notrailing = newline is okay)%%";
    testAssert(!isCfgFail(s));
  }

  // Test that getInt/getFloat/getDouble without range args accept the full range of values
  {
    string s = R"%%(
negInt = -42
zeroInt = 0
posInt = 100
bigInt = 2000000000
negInt64 = -9000000000000
zeroInt64 = 0
posUInt64 = 18000000000000
negFloat = -3.5
zeroFloat = 0.0
posFloat = 1.5e20
negDouble = -1.0e100
zeroDouble = 0.0
posDouble = 1.0e100
)%%";
    istringstream in(s);
    ConfigParser cfg(in);

    testAssert(cfg.getInt("negInt") == -42);
    testAssert(cfg.getInt("zeroInt") == 0);
    testAssert(cfg.getInt("posInt") == 100);
    testAssert(cfg.getInt("bigInt") == 2000000000);

    testAssert(cfg.getInt64("negInt64") == -9000000000000LL);
    testAssert(cfg.getInt64("zeroInt64") == 0);

    testAssert(cfg.getUInt64("posUInt64") == 18000000000000ULL);

    testAssert(cfg.getFloat("negFloat") == -3.5f);
    testAssert(cfg.getFloat("zeroFloat") == 0.0f);
    testAssert(cfg.getFloat("posFloat") == 1.5e20f);

    testAssert(cfg.getDouble("negDouble") == -1.0e100);
    testAssert(cfg.getDouble("zeroDouble") == 0.0);
    testAssert(cfg.getDouble("posDouble") == 1.0e100);
  }

  // Test that getInt/getFloat/getDouble with range args reject out-of-range values
  {
    string s = R"%%(
val = 5
fval = 2.5
)%%";
    istringstream in(s);
    ConfigParser cfg(in);

    testAssert(cfg.getInt("val", 0, 10) == 5);
    testAssert(cfg.getFloat("fval", 0.0f, 5.0f) == 2.5f);
    testAssert(cfg.getDouble("fval", 0.0, 5.0) == 2.5);

    bool failed = false;
    try { cfg.getInt("val", 10, 20); } catch(const IOError&) { failed = true; }
    testAssert(failed);

    failed = false;
    try { cfg.getFloat("fval", 5.0f, 10.0f); } catch(const IOError&) { failed = true; }
    testAssert(failed);

    failed = false;
    try { cfg.getDouble("fval", 5.0, 10.0); } catch(const IOError&) { failed = true; }
    testAssert(failed);
  }

  // Test that getInts/getFloats/getDoubles without range args accept the full range
  {
    string s = R"%%(
ints = -100, 0, 100
floats = -1.5, 0.0, 1.5
doubles = -1.0e50, 0.0, 1.0e50
)%%";
    istringstream in(s);
    ConfigParser cfg(in);

    vector<int> ints = cfg.getInts("ints");
    testAssert(ints.size() == 3);
    testAssert(ints[0] == -100);
    testAssert(ints[1] == 0);
    testAssert(ints[2] == 100);

    vector<float> floats = cfg.getFloats("floats");
    testAssert(floats.size() == 3);
    testAssert(floats[0] == -1.5f);
    testAssert(floats[1] == 0.0f);
    testAssert(floats[2] == 1.5f);

    vector<double> doubles = cfg.getDoubles("doubles");
    testAssert(doubles.size() == 3);
    testAssert(doubles[0] == -1.0e50);
    testAssert(doubles[1] == 0.0);
    testAssert(doubles[2] == 1.0e50);
  }
  // Setup::computeFixedShapeMaxBatchSize
  {
#ifdef USE_ONNX_BACKEND
    const int minB = 2;
#else
    const int minB = 1;
#endif
    // Default threadsPerDevice = 1 (2-arg call: ceil(perDevice / 2))
    testAssert(Setup::computeFixedShapeMaxBatchSize(0, 1) == minB);
    testAssert(Setup::computeFixedShapeMaxBatchSize(1, 1) == minB);
    testAssert(Setup::computeFixedShapeMaxBatchSize(2, 1) == minB);
    testAssert(Setup::computeFixedShapeMaxBatchSize(3, 1) == 2);
    testAssert(Setup::computeFixedShapeMaxBatchSize(48, 1) == 24);
    testAssert(Setup::computeFixedShapeMaxBatchSize(64, 1) == 32);
    testAssert(Setup::computeFixedShapeMaxBatchSize(65, 1) == 33);
    testAssert(Setup::computeFixedShapeMaxBatchSize(64, 2) == 16);
    // Multiple server threads per device: ceil(perDevice / (threadsPerDevice + 1))
    testAssert(Setup::computeFixedShapeMaxBatchSize(96, 1, 2) == 32);
    testAssert(Setup::computeFixedShapeMaxBatchSize(72, 1, 2) == 24);
    testAssert(Setup::computeFixedShapeMaxBatchSize(64, 1, 2) == 22);
    testAssert(Setup::computeFixedShapeMaxBatchSize(4, 1, 2) == 2);
    testAssert(Setup::computeFixedShapeMaxBatchSize(1, 1, 2) == minB);
    testAssert(Setup::computeFixedShapeMaxBatchSize(13, 2, 2) == 3);
    testAssert(Setup::computeFixedShapeMaxBatchSize(192, 2, 2) == 32);
    testAssert(Setup::computeFixedShapeMaxBatchSize(128, 1, 3) == 32);
    // Defensive clamping for non-positive device/thread counts
    testAssert(Setup::computeFixedShapeMaxBatchSize(32, 0, 0) == 16);
    testAssert(Setup::computeFixedShapeMaxBatchSize(0, 0, 2) == minB);
  }
}

void Tests::runConfigTests(const vector<string>& args) {

  if (args.size() > 1) {
    // interactive test with passing command-line arguments and printing output
    KataGoCommandLine cmd("Run KataGo configuration file(s) unit-tests.");
    try {
      ConfigParser cfg(false);

      cmd.addConfigFileArg("data/test.cfg","data/analysis_example.cfg");
      cmd.addOverrideConfigArg();

      cmd.parseArgs(args);

      cmd.getConfig(cfg);

      const bool logToStdoutDefault = true;
      Logger logger(&cfg, logToStdoutDefault);
    } catch (TCLAP::ArgException &e) {
      cerr << "Error: " << e.error() << " for argument " << e.argId() << endl;
      Global::fatalError("Wrong command-line parameters");
    }
    return;
  }

  std::string dataPath("cpp/tests/data/configs/");
  if(!FileUtils::exists("cpp/tests/data/configs/"))
    dataPath = "tests/data/configs/";

  cout << "Running config tests" << endl;
  // unit-tests
  {
    ConfigParser cfg(dataPath + "analysis_example.cfg");
    if(cfg.getInt("nnMaxBatchSize") != 64)
      Global::fatalError("nnMaxBatchSize param reading error from data/analysis_example.cfg");
    cout << "Config reading param OK\n";
  }

  {
    try {
      ConfigParser cfg(dataPath + "test-duplicate.cfg");
      Global::fatalError("Duplicate param logDir should trigger a error in data/test-duplicate.cfg");
    } catch (const ConfigParsingError&) {
      // expected behaviour, do nothing here
      cout << "Config duplicate param error triggering OK\n";
    }
  }

  {
    ConfigParser cfg(dataPath + "test-duplicate.cfg", true);
    if(cfg.getString("logDir") != "more_logs")
      Global::fatalError("logDir param overriding in the same file error in data/test-duplicate.cfg");
    cout << "Config param overriding in the same file OK\n";
  }

  {
    try {
      ConfigParser cfg(dataPath + "test.cfg", false, false);
      Global::fatalError("Overriden param should trigger a error "
                         "when key overriding is disabled in data/test.cfg");
    } catch (const ConfigParsingError&) {
      // expected behaviour, do nothing here
      cout << "Config overriding error triggering OK\n";
    }
  }

  {
    ConfigParser cfg(dataPath + "test.cfg");
    if(!cfg.contains("reportAnalysisWinratesAs"))
      Global::fatalError("Config reading error from included file in a subdirectory "
                         "(data/folded/analysis_example.cfg) in data/test.cfg");
    if(cfg.getInt("maxVisits") != 1000)
      Global::fatalError("Config value (maxVisits) overriding error from "
                         "data/test1.cfg in data/test.cfg");
    if(cfg.getString("logDir") != "more_logs")
      Global::fatalError("logDir param overriding error in data/test.cfg");
    if(cfg.getInt("nnMaxBatchSize") != 100500)
      Global::fatalError("nnMaxBatchSize param overriding error in data/test.cfg");
    cout << "Config overriding test OK\n";
  }

  // circular dependency test
  {
    try {
      ConfigParser cfg(dataPath + "test-circular0.cfg");
      Global::fatalError("Config circular inclusion should trigger a error "
                         "in data/test-circular0.cfg");
    } catch (const ConfigParsingError&) {
      // expected behaviour, do nothing here
      cout << "Config circular inclusion error triggering OK\n";
    }
  }

  // config from parent dir inclusion test
  {
    ConfigParser cfg(dataPath + "folded/test-parent.cfg");
    if(cfg.getString("param") != "value")
      Global::fatalError("Config reading error from "
                         "data/folded/test-parent.cfg");
    if(cfg.getString("logDir") != "more_logs")
      Global::fatalError("logDir param reading error in data/test.cfg");
    cout << "Config inclusion from parent dir OK\n";
  }

  // multiple config files from command line
  {
    vector<string> testArgs = {
      "runconfigtests",
      "-config",
      dataPath + "analysis_example.cfg",
      "-config",
      dataPath + "test2.cfg"
    };
    ConfigParser cfg;
    KataGoCommandLine cmd("Run KataGo configuration file(s) unit-tests.");
    try {
      cmd.addConfigFileArg("", dataPath + "analysis_example.cfg");
      cmd.addOverrideConfigArg();

      cmd.parseArgs(testArgs);

      cmd.getConfig(cfg);

    } catch (TCLAP::ArgException &e) {
      cerr << "Error: " << e.error() << " for argument " << e.argId() << endl;
      Global::fatalError("Wrong command-line parameters");
    }

    if(!cfg.contains("logDir"))
      Global::fatalError("logDir param reading error from analysis_example.cfg "
                         "while reading multiple configs from command line "
                         "(data/analysis_example.cfg and data/test2.cfg)");

    if(cfg.getInt("nnMaxBatchSize") != 100)
      Global::fatalError("nnMaxBatchSize param overriding error while reading "
                         "multiple configs from command line "
                         "(data/analysis_example.cfg and data/test2.cfg)");

    cout << "Config overriding from command line OK\n";
  }

  //Loading models for several config indices, such as the bots of a match.
  {
    Logger logger(nullptr,false,false);
    Rand seedRand("testconfig");
    //Indices 0 and 2 share a model file, index 3 is unused.
    const vector<string> files = {"modelA", "modelB", "modelA", ""};
    auto load = [&](ConfigParser& c) {
      return Setup::initializeNNEvaluators(
        files, files, {}, c, logger, seedRand, 1, 19, 19,
        Setup::MaxBatchSizeRequest::fromConcurrency(), false, false, Setup::SETUP_FOR_OTHER
      );
    };
    const std::map<string,string> baseKvs = {
      {"debugSkipNeuralNet","true"}, {"nnCacheSizePowerOfTwo","10"}, {"nnMutexPoolSizePowerOfTwo","4"}
    };
    auto withKvs = [&](const std::map<string,string>& kvs) {
      std::map<string,string> all = baseKvs;
      for(const auto& kv: kvs)
        all[kv.first] = kv.second;
      return all;
    };

    {
      ConfigParser cfg(withKvs({
        {"maxBoardSizeForNNBuffer0","13"}, {"maxBoardSizeForNNBuffer1","9"}, {"maxBoardSizeForNNBuffer2","13"}, {"maxBoardSizeForNNBuffer3","7"}
      }));
      Setup::LoadedNNEvaluators nnEvals = load(cfg);
      testAssert(nnEvals.distinct.size() == 2);
      testAssert(nnEvals.byIdx.size() == 4);
      testAssert(nnEvals.byIdx[0] == nnEvals.distinct[0]);
      testAssert(nnEvals.byIdx[1] == nnEvals.distinct[1]);
      testAssert(nnEvals.byIdx[2] == nnEvals.distinct[0]);
      testAssert(nnEvals.byIdx[3] == NULL);
      testAssert(nnEvals.distinct[0]->getNNXLen() == 13);
      testAssert(nnEvals.distinct[1]->getNNXLen() == 9);
      testAssert(cfg.unusedKeys().size() == 0);
      for(NNEvaluator* nnEval: nnEvals.distinct)
        delete nnEval;
    }

    auto throwsError = [&](const std::map<string,string>& kvs) {
      ConfigParser cfg(withKvs(kvs));
      try {
        Setup::LoadedNNEvaluators nnEvals = load(cfg);
        for(NNEvaluator* nnEval: nnEvals.distinct)
          delete nnEval;
      }
      catch(const StringError&) {
        return true;
      }
      return false;
    };
    //A lower-priority key that is overridden is not checked or read, so it is still reported as unused.
    {
      ConfigParser cfg(withKvs({
        {"deviceToUseModel0","0"}, {"deviceToUseModel1","0"}, {"deviceToUseModel2","0"}, {"gpuToUseModel0","0"}
      }));
      Setup::LoadedNNEvaluators nnEvals = load(cfg);
      testAssert(cfg.unusedKeys() == vector<string>({"gpuToUseModel0"}));
      for(NNEvaluator* nnEval: nnEvals.distinct)
        delete nnEval;
    }

    //Set for some used indices but not all
    testAssert(throwsError({{"nnRandSeed0","a"}, {"nnRandSeed1","b"}}));
    testAssert(throwsError({{"gpuToUseModel0Thread0","0"}, {"gpuToUseModel1Thread0","0"}}));
    //Different values for indices sharing a model file
    testAssert(throwsError({{"nnRandSeed0","a"}, {"nnRandSeed1","b"}, {"nnRandSeed2","c"}}));
    testAssert(!throwsError({{"nnRandSeed0","a"}, {"nnRandSeed1","b"}, {"nnRandSeed2","a"}}));
    //Not set for the unused index is fine
    testAssert(!throwsError({{"useFP16-0","false"}, {"useFP16-1","true"}, {"useFP16-2","false"}}));
    cout << "Config per-model keys for multiple models OK\n";
  }
}

void Tests::runParseAllConfigsTest() {
  std::vector<std::string> collected;
  FileUtils::collectFiles("./configs/", [](const std::string& s) {return Global::isSuffix(s,".cfg");}, collected);
  std::sort(collected.begin(),collected.end());
  for(const string& cfgPath: collected) {
    if(cfgPath.find(string("ringmaster")) != string::npos)
      continue;
    ConfigParser cfg(cfgPath);
    if(!cfg.contains("password")) {
      cout << "======================================================" << endl;
      cout << cfgPath << endl;
      cout << cfg.getAllKeyVals() << endl;
    }
  }
}

void Tests::runTaskParsingTests() {
#ifdef BUILD_DISTRIBUTED
  {
    std::string jsonResponse = R"({
        "kind": "selfplay",
        "network": {
            "name": "test_network",
            "url": "https://example.com/network/info",
            "model_file": "https://example.com/network/download",
            "model_file_bytes": 1024000,
            "model_file_sha256": "abcdefg",
            "is_random": false
        },
        "run": {
            "name": "katatest",
            "url": "https://example.com/run/info"
        },
        "config": "maxVisits = 800\nstartPosesPolicyInitAreaProp=0.0\nkoRules = SIMPLE,POSITIONAL,SITUATIONAL\nscoringRules = AREA,TERRITORY\nnumSearchThreads=1\nearlyForkGameProb = 0.04\nearlyForkGameExpectedMoveProp = 0.025\nforkGameProb = 0.01\nforkGameMinChoices = 3\nearlyForkGameMaxChoices = 12\nforkGameMaxChoices = 36\nsekiForkHackProb = 0.02\n\ninitGamesWithPolicy = true\npolicyInitAreaProp = 0.04\ncompensateAfterPolicyInitProb = 0.2\nsidePositionProb = 0.020\n\ncheapSearchProb = 0.75\ncheapSearchVisits = 100\ncheapSearchTargetWeight = 0.0\n\nreduceVisits = true\nreduceVisitsThreshold = 0.9\nreduceVisitsThresholdLookback = 3\nreducedVisitsMin = 100\nreducedVisitsWeight = 0.1\n\nhandicapAsymmetricPlayoutProb = 0.5\nnormalAsymmetricPlayoutProb = 0.01\nmaxAsymmetricRatio = 8.0\nminAsymmetricCompensateKomiProb = 0.4\n\npolicySurpriseDataWeight = 0.5\nvalueSurpriseDataWeight = 0.1\n\nestimateLeadProb = 0.05\nswitchNetsMidGame = true\nfancyKomiVarying = true\n\nbSizes = 9,19\nbSizeRelProbs = 1,1\nlogSearchInfo = false\nlogMoves = false\nmaxMovesPerGame = 1600\ntaxRules = NONE,SEKI\nmultiStoneSuicideLegals = false,true\nhasButtons = false,true\nkomiAuto = True\n",
        "start_poses": [
            {
                "board": "........./.XX....../..OO.X.O./.O...XX../X.XXXOXX./.XXOOOOO./.OOXXO.../...O...../........./",
                "hintLoc": "null",
                "initialTurnNumber": 29,
                "moveLocs": ["B7", "E7", "D8", "E9", "E6"],
                "movePlas": ["W", "B", "W", "B", "W"],
                "nextPla": "W",
                "weight": 4.5,
                "xSize": 9,
                "ySize": 9
            }
        ],
        "overrides": [
            "startPosesPolicyInitAreaProp=0.25,rules=Japanese",
            ""
        ]
    })";

    json response = json::parse(jsonResponse);

    Client::Task task;
    Client::Connection::parseTask(task, response);

    testAssert(task.taskId == "");
    testAssert(task.taskGroup == "test_network");
    testAssert(task.runName == "katatest");
    testAssert(task.runInfoUrl == "https://example.com/run/info");
    testAssert(task.config == "maxVisits = 800\nstartPosesPolicyInitAreaProp=0.0\nkoRules = SIMPLE,POSITIONAL,SITUATIONAL\nscoringRules = AREA,TERRITORY\nnumSearchThreads=1\nearlyForkGameProb = 0.04\nearlyForkGameExpectedMoveProp = 0.025\nforkGameProb = 0.01\nforkGameMinChoices = 3\nearlyForkGameMaxChoices = 12\nforkGameMaxChoices = 36\nsekiForkHackProb = 0.02\n\ninitGamesWithPolicy = true\npolicyInitAreaProp = 0.04\ncompensateAfterPolicyInitProb = 0.2\nsidePositionProb = 0.020\n\ncheapSearchProb = 0.75\ncheapSearchVisits = 100\ncheapSearchTargetWeight = 0.0\n\nreduceVisits = true\nreduceVisitsThreshold = 0.9\nreduceVisitsThresholdLookback = 3\nreducedVisitsMin = 100\nreducedVisitsWeight = 0.1\n\nhandicapAsymmetricPlayoutProb = 0.5\nnormalAsymmetricPlayoutProb = 0.01\nmaxAsymmetricRatio = 8.0\nminAsymmetricCompensateKomiProb = 0.4\n\npolicySurpriseDataWeight = 0.5\nvalueSurpriseDataWeight = 0.1\n\nestimateLeadProb = 0.05\nswitchNetsMidGame = true\nfancyKomiVarying = true\n\nbSizes = 9,19\nbSizeRelProbs = 1,1\nlogSearchInfo = false\nlogMoves = false\nmaxMovesPerGame = 1600\ntaxRules = NONE,SEKI\nmultiStoneSuicideLegals = false,true\nhasButtons = false,true\nkomiAuto = True\n");

    testAssert(task.modelBlack.name == "test_network");
    testAssert(task.modelBlack.infoUrl == "https://example.com/network/info");
    testAssert(task.modelBlack.downloadUrl == "https://example.com/network/download");
    testAssert(task.modelBlack.bytes == 1024000);
    testAssert(task.modelBlack.sha256 == "abcdefg");
    testAssert(task.modelBlack.isRandom == false);

    testAssert(task.modelWhite.name == task.modelBlack.name);
    testAssert(task.modelWhite.infoUrl == task.modelBlack.infoUrl);
    testAssert(task.modelWhite.downloadUrl == task.modelBlack.downloadUrl);
    testAssert(task.modelWhite.bytes == task.modelBlack.bytes);
    testAssert(task.modelWhite.sha256 == task.modelBlack.sha256);
    testAssert(task.modelWhite.isRandom == task.modelBlack.isRandom);

    testAssert(task.startPoses.size() == 1);

    testAssert(task.overrides.size() == 2);
    testAssert(task.overrides[0] == "startPosesPolicyInitAreaProp=0.25,rules=Japanese");
    testAssert(task.overrides[1] == "");

    testAssert(task.doWriteTrainingData == true);
    testAssert(task.isRatingGame == false);

    {
      istringstream taskCfgIn(task.config);
      ConfigParser taskCfg(taskCfgIn);
      const std::string overrides = task.overrides[0];
      try {
        if(overrides.size() > 0) {
          map<string,string> newkvs = ConfigParser::parseCommaSeparated(overrides);
          taskCfg.overrideKeys(newkvs);
        }
      }
      catch(StringError& e) {
        cerr << "Error applying overrides " << overrides << endl;
        cerr << e.what() << endl;
        throw;
      }
      testAssert(taskCfg.getString("scoringRules") == "AREA,TERRITORY");
      testAssert(taskCfg.getDouble("startPosesPolicyInitAreaProp") == 0.25);
      testAssert(taskCfg.getString("rules") == "Japanese");
      testAssert(taskCfg.getInt("maxVisits") == 800);
    }


    {
      istringstream taskCfgIn(task.config);
      ConfigParser taskCfg(taskCfgIn);
      const std::string overrides = task.overrides[1];
      try {
        if(overrides.size() > 0) {
          map<string,string> newkvs = ConfigParser::parseCommaSeparated(overrides);
          taskCfg.overrideKeys(newkvs);
        }
      }
      catch(StringError& e) {
        cerr << "Error applying overrides " << overrides << endl;
        cerr << e.what() << endl;
        throw;
      }
      testAssert(taskCfg.getString("scoringRules") == "AREA,TERRITORY");
      testAssert(taskCfg.getDouble("startPosesPolicyInitAreaProp") == 0.0);
      testAssert(taskCfg.getInt("maxVisits") == 800);
    }

    //A task with an invalid override or an invalid start position weight fails to parse.
    auto parseFails = [&](const json& badResponse) {
      Client::Task badTask;
      try {
        Client::Connection::parseTask(badTask, badResponse);
      }
      catch(const StringError&) {
        return true;
      }
      return false;
    };
    {
      json badResponse = response;
      badResponse["overrides"][1] = "komiStdev=abc";
      testAssert(parseFails(badResponse));
    }
    {
      json badResponse = response;
      badResponse["start_poses"][0]["trainingWeight"] = 0.0;
      testAssert(parseFails(badResponse));
    }
    {
      json badResponse = response;
      badResponse["start_poses"][0]["weight"] = -1.0;
      testAssert(parseFails(badResponse));
    }

    std::cout << "All task parsing tests passed!" << std::endl;
  }
#endif // BUILD_DISTRIBUTED
}
