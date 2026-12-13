#include "../tests/tests.h"

#include "../core/fileutils.h"
#include "../dataio/files.h"
#include "../dataio/loadmodel.h"
#include "../neuralnet/desc.h"
#include "../neuralnet/nneval.h"
#include "../neuralnet/nnremote.h"

#include <atomic>
#include <chrono>
#include <sstream>
#include <thread>

//------------------------
#include "../core/using.h"
//------------------------
using namespace TestCommon;

void Tests::runCollectFilesTests() {
  {
    vector<string> collected;
    cout << "Collecting sgfs from tests" << endl;
    FileHelpers::collectSgfsFromDir("tests", collected);
    std::sort(collected.begin(),collected.end());
    for(const string& s: collected) {
      cout << s << endl;
    }
  }
  {
    vector<string> collected;
    cout << "Collecting cfgs from tests" << endl;
    FileUtils::collectFiles("tests", [](const std::string& s) {return Global::isSuffix(s,".cfg");}, collected);
    std::sort(collected.begin(),collected.end());
    for(const string& s: collected) {
      cout << s << endl;
    }
  }
}

void Tests::runLoadModelTests() {
  bool logToStdoutDefault = true;
  bool logToStderrDefault = false;
  bool logTimeDefault = false;
  Logger logger(nullptr, logToStdoutDefault, logToStderrDefault, logTimeDefault);

  {
    string modelsDir = "tests/models/findLatestModelTest1";
    string modelName;
    string modelFile;
    string modelDir;
    time_t modelTime;
    bool suc = LoadModel::findLatestModel(modelsDir, logger, modelName, modelFile, modelDir, modelTime);
    testAssert(suc);
    cout << modelsDir << endl;
    cout << modelName << " " << modelFile << " " << modelDir << " " << modelTime << endl;
    testAssert(modelTime == 0);
    testAssert(modelName == "random");
    testAssert(modelDir == "/dev/null");
    testAssert(modelFile == "/dev/null");
  }

  {
    string modelsDir = "tests/models/findLatestModelTest2";
    string modelName;
    string modelFile;
    string modelDir;
    time_t modelTime;
    bool suc = LoadModel::findLatestModel(modelsDir, logger, modelName, modelFile, modelDir, modelTime);
    testAssert(suc);
    cout << modelsDir << endl;
    cout << modelName << " " << modelFile << " " << modelDir << endl;
    testAssert(modelTime > 0);
    testAssert(modelName == "abc.bin.gz");
    testAssert(modelDir == "tests/models/findLatestModelTest2" || modelDir == "tests\\models\\findLatestModelTest2");
    testAssert(modelFile == "tests/models/findLatestModelTest2/abc.bin.gz" || modelFile == "tests\\models\\findLatestModelTest2\\abc.bin.gz");
    testAssert(FileUtils::weaklyCanonical(modelDir) == FileUtils::weaklyCanonical(modelsDir));
    testAssert(Global::isPrefix(FileUtils::weaklyCanonical(modelDir), FileUtils::weaklyCanonical(modelsDir)));
  }


  {
    string modelsDir = "tests/models/findLatestModelTest3";
    string modelName;
    string modelFile;
    string modelDir;
    time_t modelTime;
    bool suc = LoadModel::findLatestModel(modelsDir, logger, modelName, modelFile, modelDir, modelTime);
    testAssert(suc);
    cout << modelsDir << endl;
    cout << modelName << " " << modelFile << " " << modelDir << endl;
    testAssert(modelTime > 0);
    testAssert(modelName == "def");
    testAssert(modelDir == "tests/models/findLatestModelTest3/def" || modelDir == "tests\\models\\findLatestModelTest3\\def");
    testAssert(modelFile == "tests/models/findLatestModelTest3/def/model.bin.gz" || modelFile == "tests\\models\\findLatestModelTest3\\def\\model.bin.gz");
    testAssert(FileUtils::weaklyCanonical(modelDir) != FileUtils::weaklyCanonical(modelsDir));
    testAssert(Global::isPrefix(FileUtils::weaklyCanonical(modelDir), FileUtils::weaklyCanonical(modelsDir)));
  }

  {
    LoadModel::setLastModifiedTimeToNow("tests/models/findLatestModelTest4/abc.bin.gz", logger);

    string modelsDir = "tests/models/findLatestModelTest4";
    string modelName;
    string modelFile;
    string modelDir;
    time_t modelTime;
    bool suc = LoadModel::findLatestModel(modelsDir, logger, modelName, modelFile, modelDir, modelTime);
    testAssert(suc);
    cout << modelsDir << endl;
    cout << modelName << " " << modelFile << " " << modelDir << endl;
    testAssert(modelTime > 0);
    testAssert(modelName == "abc.bin.gz");
    testAssert(modelDir == "tests/models/findLatestModelTest4" || modelDir == "tests\\models\\findLatestModelTest4");
    testAssert(modelFile == "tests/models/findLatestModelTest4/abc.bin.gz" || modelFile == "tests\\models\\findLatestModelTest4\\abc.bin.gz");
    testAssert(FileUtils::weaklyCanonical(modelDir) == FileUtils::weaklyCanonical(modelsDir));
    testAssert(Global::isPrefix(FileUtils::weaklyCanonical(modelDir), FileUtils::weaklyCanonical(modelsDir)));
  }
  std::this_thread::sleep_for(std::chrono::duration<double>(1.5));
  {
    LoadModel::setLastModifiedTimeToNow("tests/models/findLatestModelTest4/def/model.bin.gz", logger);

    string modelsDir = "tests/models/findLatestModelTest4";
    string modelName;
    string modelFile;
    string modelDir;
    time_t modelTime;
    bool suc = LoadModel::findLatestModel(modelsDir, logger, modelName, modelFile, modelDir, modelTime);
    testAssert(suc);
    cout << modelsDir << endl;
    cout << modelName << " " << modelFile << " " << modelDir << endl;
    testAssert(modelTime > 0);
    testAssert(modelName == "def");
    testAssert(modelDir == "tests/models/findLatestModelTest4/def" || modelDir == "tests\\models\\findLatestModelTest4\\def");
    testAssert(modelFile == "tests/models/findLatestModelTest4/def/model.bin.gz" || "tests\\models\\findLatestModelTest4\\def\\model.bin.gz");
    testAssert(FileUtils::weaklyCanonical(modelDir) != FileUtils::weaklyCanonical(modelsDir));
    testAssert(Global::isPrefix(FileUtils::weaklyCanonical(modelDir), FileUtils::weaklyCanonical(modelsDir)));
  }
  std::this_thread::sleep_for(std::chrono::duration<double>(1.5));
  {
    LoadModel::setLastModifiedTimeToNow("tests/models/findLatestModelTest4/def/ghi.bin.gz", logger);

    string modelsDir = "tests/models/findLatestModelTest4";
    string modelName;
    string modelFile;
    string modelDir;
    time_t modelTime;
    bool suc = LoadModel::findLatestModel(modelsDir, logger, modelName, modelFile, modelDir, modelTime);
    testAssert(suc);
    cout << modelsDir << endl;
    cout << modelName << " " << modelFile << " " << modelDir << endl;
    testAssert(modelTime > 0);
    testAssert(modelName == "ghi.bin.gz");
    testAssert(modelDir == "tests/models/findLatestModelTest4/def" || modelDir == "tests\\models\\findLatestModelTest4\\def");
    testAssert(modelFile == "tests/models/findLatestModelTest4/def/ghi.bin.gz" || modelFile == "tests\\models\\findLatestModelTest4\\def\\ghi.bin.gz");
    testAssert(FileUtils::weaklyCanonical(modelDir) != FileUtils::weaklyCanonical(modelsDir));
    testAssert(Global::isPrefix(FileUtils::weaklyCanonical(modelDir), FileUtils::weaklyCanonical(modelsDir)));
  }
  cout << "testloadmodel okay" << endl;

  //A real v17 model file whose header slots after metaEncoderVersion are patched to 1 parse as
  //declaring preferPassAliveUnderSuicideRules and preferExcludeTerritoryAdjacentToAtari - the engine
  //side of the model-declaration handshake that lets the corresponding auto modes turn on. The same
  //slot layout is what export_model_pytorch.py writes.
  {
    const string modelFile = "tests/models/b7c96h6kv3qk32v16tflrs-fson-bnh.bin.gz";
    string uncompressed;
    FileUtils::uncompressAndLoadFileIntoString(modelFile,"",uncompressed);

    size_t binStart = uncompressed.find("@BIN@");
    testAssert(binStart != string::npos);
    const string headerPrefix = uncompressed.substr(0,binStart);
    const string rest = uncompressed.substr(binStart);
    vector<string> tokens = Global::split(headerPrefix);
    //Header layout: name, version, numInputChannels, numInputGlobalChannels, 7 postprocess params,
    //metaEncoderVersion, preferPassAliveUnderSuicideRules, preferExcludeTerritoryAdjacentToAtari,
    //5 unused option slots, then the trunk.
    const size_t passAliveSlot = 12;
    const size_t excludeTerritorySlot = 13;
    testAssert(tokens.size() > 19);
    testAssert(tokens[1] == "17");
    testAssert(tokens[11] == "0");
    testAssert(tokens[passAliveSlot] == "0");
    testAssert(tokens[excludeTerritorySlot] == "0");
    testAssert(tokens[19] == "trunk");

    auto parseWithSlot = [&](size_t slot, const string& slotValue) {
      vector<string> patched = tokens;
      patched[slot] = slotValue;
      string contents = Global::concat(patched," ") + " " + rest;
      std::istringstream in(contents);
      return ModelDesc(in,"",true);
    };
    auto parseThrows = [&](size_t slot, const string& slotValue) {
      bool threw = false;
      try {
        ModelDesc desc = parseWithSlot(slot,slotValue);
      }
      catch(const StringError&) {
        threw = true;
      }
      return threw;
    };

    {
      ModelDesc desc = parseWithSlot(passAliveSlot,"0");
      testAssert(desc.modelVersion == 17);
      testAssert(!desc.preferPassAliveUnderSuicideRules);
      testAssert(!desc.preferExcludeTerritoryAdjacentToAtari);
    }
    {
      ModelDesc desc = parseWithSlot(passAliveSlot,"1");
      testAssert(desc.modelVersion == 17);
      testAssert(desc.preferPassAliveUnderSuicideRules);
      testAssert(!desc.preferExcludeTerritoryAdjacentToAtari);
    }
    {
      ModelDesc desc = parseWithSlot(excludeTerritorySlot,"1");
      testAssert(desc.modelVersion == 17);
      testAssert(!desc.preferPassAliveUnderSuicideRules);
      testAssert(desc.preferExcludeTerritoryAdjacentToAtari);
    }
    testAssert(parseThrows(passAliveSlot,"2"));
    testAssert(parseThrows(excludeTerritorySlot,"2"));
    cout << "model declaration parsing okay" << endl;
  }
}

static std::shared_ptr<NNOutput> makeCacheTestOutput(Hash128 nnHash) {
  std::shared_ptr<NNOutput> output = std::make_shared<NNOutput>();
  output->nnHash = nnHash;
  return output;
}

void Tests::runNNCacheTableTests() {
  cout << "Running NN cache table tests" << endl;
  const int B = NNCacheTable::BUCKET_SIZE;
  std::shared_ptr<NNOutput> ret;

  // Basic set and get, and misses leave ret null
  {
    NNCacheTable table(10, 4);
    Hash128 h(0x1234, 0x5678);
    testAssert(!table.get(h, ret));
    testAssert(ret == nullptr);
    std::shared_ptr<NNOutput> output = makeCacheTestOutput(h);
    table.set(output);
    testAssert(table.get(h, ret));
    testAssert(ret == output);
    testAssert(!table.get(Hash128(0x1234, 0x5679), ret));
    testAssert(ret == nullptr);
    table.clear();
    testAssert(!table.get(h, ret));
  }

  // Positions whose hash0 is a multiple of 2^20 all map to the same bucket (for tables of up to 2^20 buckets), so once
  // that bucket is full the least recently used position is replaced. Size 0 also checks that a table smaller than
  // one bucket is rounded up to one bucket.
  for(int sizePowerOfTwo: {0, 3, 10}) {
    NNCacheTable table(sizePowerOfTwo, 2);
    vector<Hash128> hashes;
    for(int i = 0; i<B+2; i++)
      hashes.push_back(Hash128((uint64_t)(i+1) << 20, 1000 + i));
    for(int i = 0; i<B; i++)
      table.set(makeCacheTestOutput(hashes[i]));
    for(int i = 0; i<B; i++) {
      testAssert(table.get(hashes[i], ret));
      testAssert(ret->nnHash == hashes[i]);
    }
    // Use position 0 again so that position 1 is the least recently used, then insert a new position.
    testAssert(table.get(hashes[0], ret));
    table.set(makeCacheTestOutput(hashes[B]));
    testAssert(table.get(hashes[0], ret));
    testAssert(!table.get(hashes[1], ret));
    testAssert(table.get(hashes[B], ret));
    // Setting a position that is already present replaces it in place without evicting anything else.
    std::shared_ptr<NNOutput> replacement = makeCacheTestOutput(hashes[2]);
    table.set(replacement);
    testAssert(table.get(hashes[2], ret));
    testAssert(ret == replacement);
    for(int i = 0; i<=B; i++)
      testAssert(table.get(hashes[i], ret) == (i != 1));
  }

  // Positions whose tags (low bits of hash1) collide but whose full hashes differ are kept apart.
  {
    NNCacheTable table(3, 0);
    Hash128 h1(0x100, 0x00000001ULL);
    Hash128 h2(0x100, 0xFFFFFFFF00000001ULL);
    Hash128 h3(0x200, 0x00000001ULL);
    std::shared_ptr<NNOutput> o1 = makeCacheTestOutput(h1);
    std::shared_ptr<NNOutput> o2 = makeCacheTestOutput(h2);
    table.set(o1);
    testAssert(!table.get(h2, ret));
    testAssert(!table.get(h3, ret));
    table.set(o2);
    testAssert(table.get(h1, ret) && ret == o1);
    testAssert(table.get(h2, ret) && ret == o2);
  }

  // Concurrent use: every hit must return the output for the requested hash.
  {
    NNCacheTable table(8, 3);
    const int numThreads = 8;
    std::atomic<int64_t> numHits(0);
    std::atomic<int64_t> numBad(0);
    auto run = [&](int threadIdx) {
      Rand rand("nncachetabletest" + Global::intToString(threadIdx));
      std::shared_ptr<NNOutput> r;
      for(int i = 0; i<20000; i++) {
        uint64_t k = rand.nextUInt(2000);
        Hash128 h(k * 0x9E3779B97F4A7C15ULL, k * 0xC2B2AE3D27D4EB4FULL + 1);
        if(table.get(h, r)) {
          numHits.fetch_add(1);
          if(r == nullptr || r->nnHash != h)
            numBad.fetch_add(1);
        }
        else {
          table.set(makeCacheTestOutput(h));
        }
      }
    };
    vector<std::thread> threads;
    for(int t = 0; t<numThreads; t++)
      threads.push_back(std::thread(run, t));
    for(std::thread& t: threads)
      t.join();
    testAssert(numBad.load() == 0);
    testAssert(numHits.load() > 0);
  }
  cout << "Done" << endl;
}

void Tests::runRemoteNNTests() {
  cout << "Running remote NN protocol tests" << endl;

  testAssert(RemoteNN::isRemoteModelUrl("remote://127.0.0.1:9001"));
  testAssert(!RemoteNN::isRemoteModelUrl("model.bin.gz"));
  testAssert(!RemoteNN::isRemoteModelUrl("remote:/bad"));

  auto checkHostPort = [](const string& addr, bool allowEmpty, const string& expHost, const string& expPort) {
    string h, p;
    RemoteNN::parseHostPort(addr, h, p, allowEmpty);
    testAssert(h == expHost && p == expPort);
  };
  auto checkHostPortFails = [](const string& addr, bool allowEmpty) {
    string h, p;
    bool threw = false;
    try { RemoteNN::parseHostPort(addr, h, p, allowEmpty); }
    catch(const StringError&) { threw = true; }
    testAssert(threw);
  };

  checkHostPort("127.0.0.1:9001", false, "127.0.0.1", "9001");
  checkHostPort("gpu-node.local:17731", false, "gpu-node.local", "17731");
  checkHostPort("[::1]:9001", false, "::1", "9001");
  checkHostPort(":9001", true, "", "9001");
  checkHostPort("127.0.0.1:0", true, "127.0.0.1", "0");
  checkHostPortFails(":9001", false);
  checkHostPortFails("127.0.0.1:0", false);
  checkHostPortFails("127.0.0.1", false);
  checkHostPortFails("::1:9001", false);
  checkHostPortFails("[::1]", false);
  checkHostPortFails("127.0.0.1:70000", false);

  {
    vector<string> list = RemoteNN::parseServerList("remote://127.0.0.1:9001, [::1]:9002; host3:9003  host4:9004");
    testAssert(list.size() == 4);
    testAssert(list[0] == "127.0.0.1:9001");
    testAssert(list[1] == "[::1]:9002");
    testAssert(list[2] == "host3:9003");
    testAssert(list[3] == "host4:9004");

    vector<string> list2 = RemoteNN::parseServerList("remote://h1:9001,remote://h2:9002");
    testAssert(list2.size() == 2);
    testAssert(list2[0] == "h1:9001");
    testAssert(list2[1] == "h2:9002");
  }

  // Lossless spatial bitpack/unpack roundtrip across layouts and smaller->larger board sizes.
  Rand rand("remotenn_test");
  for(bool srcNHWC : {false, true}) {
    for(bool dstNHWC : {false, true}) {
      for(pair<int,int> sz : vector<pair<int,int>>{{19, 19}, {9, 9}, {19, 9}}) {
        const int numCh = 22;
        const int srcX = sz.first;
        const int srcY = sz.second;
        const int dstX = 19;
        const int dstY = 19;
        vector<float> src(static_cast<size_t>(numCh * srcX * srcY), 0.0f);
        for(int c = 0; c < numCh; c++) {
          for(int y = 0; y < srcY; y++) {
            for(int x = 0; x < srcX; x++) {
              float v = (rand.nextUInt(5) == 0) ? 1.0f : 0.0f;
              int pos = y * srcX + x;
              src[static_cast<size_t>(srcNHWC ? (pos * numCh + c) : (c * srcX * srcY + pos))] = v;
            }
          }
        }
        vector<uint8_t> packed;
        bool isBitpacked = false;
        RemoteNN::packSpatialRow(src.data(), numCh, srcX, srcY, srcNHWC, packed, isBitpacked);
        testAssert(isBitpacked);
        testAssert(packed.size() == static_cast<size_t>((numCh * srcX * srcY + 7) / 8));

        vector<float> dst(static_cast<size_t>(numCh * dstX * dstY), -99.0f);
        RemoteNN::unpackSpatialRow(packed.data(), packed.size(), isBitpacked, numCh, srcX, srcY, dst.data(), dstX, dstY, dstNHWC);
        for(int c = 0; c < numCh; c++) {
          for(int y = 0; y < dstY; y++) {
            for(int x = 0; x < dstX; x++) {
              int dPos = y * dstX + x;
              float got = dst[static_cast<size_t>(dstNHWC ? (dPos * numCh + c) : (c * dstX * dstY + dPos))];
              if(x < srcX && y < srcY) {
                int sPos = y * srcX + x;
                float expected = src[static_cast<size_t>(srcNHWC ? (sPos * numCh + c) : (c * srcX * srcY + sPos))];
                testAssert(got == expected);
              }
              else {
                testAssert(got == 0.0f);
              }
            }
          }
        }
      }
    }
  }

  // Non-binary spatial fallback roundtrip.
  {
    const int numCh = 3, xLen = 4, yLen = 5;
    vector<float> src(static_cast<size_t>(numCh * xLen * yLen), 0.0f);
    src[0] = 1.0f;
    src[7] = 0.25f;
    src[19] = -1.5f;
    vector<uint8_t> packed;
    bool isBitpacked = true;
    RemoteNN::packSpatialRow(src.data(), numCh, xLen, yLen, true, packed, isBitpacked);
    testAssert(!isBitpacked);
    testAssert(packed.size() == src.size() * sizeof(float));
    vector<float> dst(src.size(), 0.0f);
    RemoteNN::unpackSpatialRow(packed.data(), packed.size(), isBitpacked, numCh, xLen, yLen, dst.data(), xLen, yLen, true);
    testAssert(dst == src);
  }
  cout << "Done" << endl;
}
