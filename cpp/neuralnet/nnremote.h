#ifndef NEURALNET_NNREMOTE_H_
#define NEURALNET_NNREMOTE_H_

#include <atomic>
#include <csignal>
#include <cstdint>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "../core/global.h"
#include "../core/logger.h"
#include "../neuralnet/desc.h"
#include "../neuralnet/nninputs.h"

class NNEvaluator;
struct NNResultBuf;

struct RemoteNNConfig {
  std::vector<std::string> serverAddresses;
  int threadsPerServer = 0;  // 0 = auto from server concurrency
  double timeoutSeconds = 30.0;
  bool remoteOnly = false;
};

struct RemoteNNServerInfo {
  ModelDesc modelDesc;
  int nnXLen = 0;
  int nnYLen = 0;
  bool requireExactNNLen = false;
  int maxBatchSize = 0;
  int numGpus = 1;
  int numServerThreads = 1;
  bool usingFP16 = false;
};

namespace RemoteNN {
  constexpr int PROTOCOL_VERSION = 1;

  bool isRemoteModelUrl(const std::string& modelFile);
  std::vector<std::string> parseServerList(const std::string& spec);
  void parseHostPort(
    const std::string& addr,
    std::string& hostOut,
    std::string& portOut,
    bool allowEmptyHost = false
  );

  void packSpatialRow(
    const float* src, int numChannels, int xLen, int yLen, bool srcUseNHWC,
    std::vector<uint8_t>& outBuf, bool& isBitpackedOut
  );
  void unpackSpatialRow(
    const uint8_t* src, size_t srcLen, bool isBitpacked,
    int numChannels, int srcXLen, int srcYLen,
    float* dst, int dstXLen, int dstYLen, bool dstUseNHWC
  );
}

// Persistent TCP client for one remote evaluation stream (not thread-safe).
class RemoteNNClient {
 public:
  RemoteNNClient(
    const std::string& address,
    double timeoutSeconds,
    const std::atomic<bool>* cancelFlag = NULL
  );
  ~RemoteNNClient();
  RemoteNNClient(const RemoteNNClient&) = delete;
  RemoteNNClient& operator=(const RemoteNNClient&) = delete;

  void setCancelFlag(const std::atomic<bool>* flag) { cancelFlag = flag; }

  RemoteNNServerInfo connectAndHandshake(
    int nnXLen, int nnYLen, bool requireExactNNLen, const std::string& expectedSha256
  );

  void evalBatch(
    int numRows, int clientXLen, int clientYLen, bool clientUseNHWC,
    int numSpatialChannels, int numGlobalChannels, int numMetaChannels,
    float outputRescale,
    NNResultBuf* const* inputBufs,
    std::vector<NNOutput*>& outputs
  );

  void close();

 private:
  static constexpr uintptr_t INVALID_SOCK = ~uintptr_t(0);
  std::string address;
  double timeoutSeconds;
  const std::atomic<bool>* cancelFlag;
  uintptr_t sock;
  std::vector<uint8_t> sendBuf;
  std::vector<uint8_t> recvBuf;
};

// Multi-connection TCP inference server sharing a local NNEvaluator's GPU worker pool.
class RemoteNNServer {
 public:
  RemoteNNServer(
    NNEvaluator* nnEval,
    const std::string& listenAddr,
    Logger* logger,
    double clientTimeoutSeconds = 120.0
  );
  ~RemoteNNServer();
  RemoteNNServer(const RemoteNNServer&) = delete;
  RemoteNNServer& operator=(const RemoteNNServer&) = delete;

  void start();
  int getBoundPort() const { return boundPort; }
  void serve(volatile std::sig_atomic_t* stopSignal = NULL);
  void stop();

 private:
  static constexpr uintptr_t INVALID_SOCK = ~uintptr_t(0);
  void handleClient(uintptr_t clientSock, std::string peerDesc);
  void reapFinishedWorkers();

  NNEvaluator* nnEval;
  std::string listenAddr;
  Logger* logger;
  double clientTimeoutSeconds;
  uintptr_t listenSock;
  int boundPort;
  std::atomic<bool> stopRequested;

  std::mutex connMutex;
  std::set<uintptr_t> activeClientSocks;
  struct WorkerEntry {
    std::thread thread;
    std::shared_ptr<std::atomic<bool>> done;
  };
  std::vector<WorkerEntry> workers;
};

#endif  // NEURALNET_NNREMOTE_H_
