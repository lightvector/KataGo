#ifdef BUILD_DISTRIBUTED

#ifndef DISTRIBUTED_CLIENT_H_
#define DISTRIBUTED_CLIENT_H_

#include "../core/logger.h"
#include "../core/rand.h"
#include "../distributed/httplib_wrapper.h"
#include "../core/multithread.h"
#include "../core/throttle.h"
#include "../dataio/sgf.h"
#include "../dataio/trainingwrite.h"

#include <optional>

#include "../external/nlohmann_json/json.hpp"

struct Url {
  std::string originalString;
  bool isSSL = true;
  std::string host;
  int port = 0;
  std::string path;

  std::string username;
  std::string password;

  static Url parse(const std::string& s, bool checkForUserPass);
  void replacePath(const std::string& newPath);
};

namespace Client {

  struct RunParameters {
    std::string runName;
    std::string infoUrl;
    int dataBoardLen;
    int inputsVersion;
    int maxSearchThreadsAllowed;
  };

  struct ModelInfo {
    std::string name;
    std::string infoUrl;
    std::string downloadUrl;
    size_t bytes;
    std::string sha256;
    bool isRandom;
    //Optional per-network lenience factor for the backend reference output check, from the
    //server's network properties. 1.0 when the server does not provide it.
    double backendRefTestLenienceFactor = 1.0;

    void failIfSha256Mismatch(const std::string& modelPath) const;
  };

  struct DownloadState {
    std::condition_variable downloadingInProgressVar;
    bool downloadingInProgress;
    DownloadState();
    ~DownloadState();
  };

  struct Task {
    std::string taskId;
    std::string taskGroup;
    std::string runName;
    std::string runInfoUrl;

    ModelInfo modelBlack;
    ModelInfo modelWhite;

    std::string config;
    std::vector<Sgf::PositionSample> startPoses;
    std::vector<std::string> overrides;
    bool doWriteTrainingData;
    bool isRatingGame;
  };

  class Connection {
  public:
    Connection(
      const std::string& serverUrl,
      const std::string& username,
      const std::string& password,
      const std::string& caCertsFile,
      const Url& proxyUrl,
      const std::string& modelDownloadMirrorBaseUrl,
      bool mirrorUseProxy,
      // Short runtime detail distinguishing configurations of the same compiled backend (NeuralNet::getRuntimeBackendDetail)
      // Appended to the git revision reported to the server. Empty for most backends.
      const std::string& runtimeBackendDetail,
      Logger* logger
    );
    ~Connection();

    Connection(const Connection&) = delete;
    Connection& operator=(const Connection&) = delete;
    Connection(Connection&&) = delete;
    Connection& operator=(Connection&&) = delete;

    void testConnection();
    RunParameters getRunParameters();

    //Returns true if a task was obtained. Returns false if no task was obtained, but not due to an error (e.g. shouldStop,
    //or the server only has rating tasks and allowRatingTask is false). The caller should then check again later.
    //Raises an exception upon a repeated error that persists long enough.
    bool getNextTask(
      Task& task,
      const std::string& baseDir,
      bool retryOnFailure,
      bool allowSelfplayTask,
      bool allowRatingTask,
      int taskRepFactor,
      int dataBoardLen,
      std::function<bool()> shouldStop
    );

    //Throws if the task is invalid, including if any board size it could use is larger than dataBoardLen.
    static void parseTask(
      Task& task,
      const nlohmann::json& response,
      int dataBoardLen
    );

    static std::string getModelPath(const Client::ModelInfo& modelInfo, const std::string& modelDir);

    //Returns true if a model was downloaded or download was not necessary.
    //Returns false if a model count not be downloaded, but not due to an error (e.g. shouldStop).
    //Raises an exception upon a repeated error that persists long enough, or if the connection to the
    //server is working but somehow there is a mismatch on file length or hash or other model integrity
    bool downloadModelIfNotPresent(
      const Client::ModelInfo& modelInfo, const std::string& modelDir,
      std::function<bool()> shouldStop
    );
    bool isModelPresent(
      const Client::ModelInfo& modelInfo, const std::string& modelDir
    ) const;

    //Query server for newest model and maybe download it, even if it is not being used by tasks yet.
    bool maybeDownloadNewestModel(
      const std::string& modelDir, std::function<bool()> shouldStop
    );

    //Returns true if data was uploaded or upload was not needed.
    //Returns false if it was not, but not due to an error (e.g. shouldStop).
    //Raises an exception upon a repeated error that persists long enough.
    bool uploadTrainingGameAndData(
      const Task& task, const FinishedGameData* gameData, const Sgf::PositionSample* posSample,
      const std::string& sgfFilePath, const std::string& npzFilePath, const int64_t numDataRows,
      bool retryOnFailure, std::function<bool()> shouldStop
    );
    bool uploadRatingGame(
      const Task& task, const FinishedGameData* gameData, const std::string& sgfFilePath,
      bool retryOnFailure, std::function<bool()> shouldStop
    );

    //Tell the server about a problem with the outputs of a neural net. kind is a short name for the problem.
    //isRepeatable is whether evaluating the same positions again gave the same outputs, if that is known.
    //The report and the games uploaded by this run of the client have the same client_instance_id, so that the server can
    //find games that might be affected. The id is private, so do not add it to extra_metadata or SGFs, which are public.
    //Tries for a minute or two. If that fails, logs the error and returns normally.
    void reportBackendError(
      const RunParameters& runParams, const ModelInfo& modelInfo, bool usedInt8,
      const std::string& kind, std::optional<bool> isRepeatable
    );

  private:
    httplib::Result get(const std::string& subPath);
    httplib::Result post(const std::string& subPath, const std::string& data, const std::string& dtype);
    httplib::Result postMulti(const std::string& subPath, const httplib::MultipartFormDataItems& data);

    std::string getTmpModelPath(const Client::ModelInfo& modelInfo, const std::string& modelDir);
    bool retryLoop(const char* errorLabel, int maxTries, std::function<bool()> shouldStop, std::function<void(int&)> f);

    std::unique_ptr<httplib::Client> httpClient;
    std::unique_ptr<httplib::SSLClient> httpsClient;
    bool isSSL;

    std::string serverUrl;
    std::string username;
    std::string password;

    std::string baseResourcePath;
    std::string caCertsFile;
    Url proxyUrl;

    std::string modelDownloadMirrorBaseUrl;
    bool mirrorUseProxy;

    //Git revision + compile-time backend + runtime backend detail, as reported to the server
    std::string gitRevisionWithBackendForServer;

    //Fixed string different on every startup but shared across all requests for this run of the client
    std::string clientInstanceId;

    Logger* logger;
    std::mutex randMutex;
    Rand rand;

    //Mutex to guard downloadStateByUrl, which manages what threads are downloading or waiting on downloads
    std::mutex downloadStateMutex;
    std::map<std::string,std::shared_ptr<DownloadState>> downloadStateByUrl;

    //Limit number of simul downloads to limit network pressure
    Throttle downloadThrottle;
    static constexpr int MAX_SIMUL_DOWNLOADS = 3;

    //General mutex for all http operations besides model download
    std::mutex mutex;

    void recreateClients();

    bool actuallyDownloadModel(
      const Client::ModelInfo& modelInfo, const std::string& modelDir,
      std::function<bool()> shouldStop
    );
  };

}

#endif //DISTRIBUTED_CLIENT_H_

#endif //BUILD_DISTRIBUTED
