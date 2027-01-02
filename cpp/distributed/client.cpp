#ifdef BUILD_DISTRIBUTED

#include "../distributed/client.h"

#include "../core/config_parser.h"
#include "../core/fileutils.h"
#include "../core/sha2.h"
#include "../core/timer.h"
#include "../core/os.h"
#include "../game/board.h"
#include "../neuralnet/modelversion.h"
#include "../neuralnet/desc.h"
#include "../search/searchparams.h"
#include "../program/playsettings.h"
#include "../program/setup.h"
#include "../program/play.h"
#include "../dataio/sgf.h"
#include "../external/nlohmann_json/json.hpp"
#include "../main.h"

#include <cstring>
#include <cmath>
#include <fstream>
#include <sstream>
#include <chrono>

using namespace std;
using json = nlohmann::json;

using Client::Connection;
using Client::Task;
using Client::RunParameters;

static constexpr int MAX_RUN_NAME_LEN = 32;
static constexpr int MAX_NETWORK_NAME_LEN = 128;
static constexpr int MAX_URL_LEN = 4096;
static constexpr int MAX_TIME_LEN = 128;
static constexpr int MAX_CONFIG_NAME_LEN = 32768;
static constexpr int MAX_OVERRIDES_LEN = 1024;

static void debugPrintResponse(ostream& out, const httplib::Result& response) {
  out << "---RESPONSE---------------------" << endl;
  if(response == nullptr)
    out << "Response Error: " << response.error() << endl;
  else {
    out << "Status Code: " << response->status << endl;
    for(auto it = response->headers.begin(); it != response->headers.end(); ++it) {
      out << "Header: " << it->first + ": " + it->second << endl;
    }
    out << "Body:" << endl;
    if(response->body.size() <= 3000)
      out << response->body << endl;
    else {
      out << response->body.substr(0,3000) << endl;
      out << "<TRUNCATED due to length>" << endl;
    }
  }
}

static string getServerErrorMessage(const httplib::Result& response) {
  string errorMessage;
  try {
    json body = json::parse(response->body);
    if(body.contains("detail"))
      errorMessage = body["detail"].get<string>();
    else
      errorMessage = body["error"].get<string>();
  }
  catch(nlohmann::detail::exception& e) {
    (void)e;
    errorMessage = "(details not available)";
  }
  return errorMessage;
}

static json parseJson(const httplib::Result& response) {
  if(response == nullptr)
    throw StringError("No response from server");
  if(response->status != 200) {
    ostringstream outSummary, outDetails;
    debugPrintResponse(outDetails,response);
    outSummary << "Server returned error " << response->status << ": " << getServerErrorMessage(response);

    if((response->status == 400 || response->status == 403) && response->body.find("permission to perform") != string::npos) {
      outDetails << "Did you verify your email address by following the link that was emailed to you during registration?" << endl;
      outSummary << "Did you verify your email address by following the link that was emailed to you during registration?" << endl;
    }
    throw StringError(outSummary.str() + "\n" + outDetails.str());
  }
  try {
    return json::parse(response->body);
  }
  catch(nlohmann::detail::exception& e) {
    (void)e;
    ostringstream out;
    debugPrintResponse(out,response);
    throw StringError("Server gave response with body that did not parse as json\n" + out.str());
  }
}

//Hacky custom URL parsing, probably isn't fully general but should be good enough for now.
//If checkForUserPass is true, also tries to parse username and password in URL if present like curl does
Url Url::parse(const string& s, bool checkForUserPass) {
  if(s.size() > MAX_URL_LEN)
    throw StringError("Invalid URL, too long: " + s);
  Url ret;
  ret.originalString = s;

  string url = s;
  if(Global::isPrefix(url,"http://")) {
    url = Global::chopPrefix(url,"http://");
    ret.isSSL = false;
    ret.port = 80;
  }
  else if(Global::isPrefix(url,"https://")) {
    url = Global::chopPrefix(url,"https://");
    ret.isSSL = true;
    ret.port = 443;
  }
  else {
    throw StringError("Url must start with 'http://' or 'https://', got: " + s);
  }

  string hostAndPort = url.find_first_of("/") == string::npos ? url : url.substr(0, url.find_first_of("/"));
  url = Global::chopPrefix(url,hostAndPort);

  //Check for basic auth
  if(checkForUserPass) {
    size_t atIdx = hostAndPort.find_last_of("@");
    if(atIdx != string::npos) {
      string userPass = hostAndPort.substr(0,atIdx);
      hostAndPort = hostAndPort.substr(atIdx+1);

      size_t colonIdx = userPass.find_first_of(":");
      if(colonIdx == string::npos)
        ret.username = userPass;
      else {
        ret.username = userPass.substr(0,colonIdx);
        ret.password = userPass.substr(colonIdx+1);
      }
    }
  }

  //Split up host and port
  {
    size_t colonIdx = hostAndPort.find_last_of(":");
    if(colonIdx == string::npos) {
      ret.host = hostAndPort;
    }
    else {
      ret.host = hostAndPort.substr(0,colonIdx);
      bool suc = Global::tryStringToInt(hostAndPort.substr(colonIdx+1),ret.port);
      if(!suc)
        throw StringError("Could not parse port in url as int: " + hostAndPort.substr(colonIdx+1));
      if(ret.port < 0)
        throw StringError("Url port was negative: " + hostAndPort.substr(colonIdx+1));
    }
  }

  if(url.size() <= 0)
    ret.path = "/";
  else
    ret.path = url;

  return ret;
}

void Url::replacePath(const string& newPath) {
  originalString = "";
  if(isSSL)
    originalString += "https://";
  else
    originalString += "http://";
  if(username != "") {
    originalString += username;
    if(password != "") {
      originalString += ":";
      originalString += password;
    }
    originalString += "@";
  }
  originalString += host;
  if((isSSL && port != 443) || (!isSSL && port != 80))
    originalString += ":" + Global::intToString(port);
  originalString += newPath;
  path = newPath;
}


static void configureSocketOptions(socket_t sock) {
  constexpr int timeoutSeconds = 20;
#ifdef OS_IS_UNIX_OR_APPLE
  struct timeval tv;
  tv.tv_sec = timeoutSeconds;
  tv.tv_usec = 0;
  setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, (const void*)&tv, sizeof(tv));
#endif
#ifdef OS_IS_WINDOWS
  DWORD timeout = timeoutSeconds * 1000;
  setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, (const char*)&timeout, sizeof(timeout));
#endif
}

static httplib::Result oneShotDownload(
  Logger* logger,
  const Url& url,
  const string& caCertsFile,
  const Url& proxyUrl,
  size_t startByte, //inclusive
  size_t endByte, //inclusive
  httplib::ResponseHandler responseHandler,
  httplib::ContentReceiver contentReceiver
) {
  httplib::Headers headers;
  if(startByte > 0) {
    //Per RFC 7233 the Range header requires an explicit byte-range unit. Servers that
    //receive a Range header without one treat it as malformed and ignore it, replying
    //with 200 and the full content, which corrupts resumed downloads.
    headers.insert(std::make_pair("Range", "bytes=" + Global::uint64ToString(startByte) + "-" + Global::uint64ToString(endByte)));
  }

  if(!url.isSSL) {
    std::unique_ptr<httplib::Client> httpClient = std::make_unique<httplib::Client>(url.host, url.port);
    httpClient->set_socket_options(configureSocketOptions);
    if(proxyUrl.host != "") {
      httpClient->set_proxy(proxyUrl.host.c_str(), proxyUrl.port);
      if(proxyUrl.username != "")
        httpClient->set_proxy_basic_auth(proxyUrl.username.c_str(), proxyUrl.password.c_str());
    }
    //Avoid automatically decompressing .bin.gz files that get sent to us with "content-encoding: gzip"
    httpClient->set_decompress(false);
    return httpClient->Get(url.path.c_str(),headers,responseHandler,contentReceiver);
  }
  else {
    std::unique_ptr<httplib::SSLClient> httpsClient = std::make_unique<httplib::SSLClient>(url.host, url.port);
    httpsClient->set_socket_options(configureSocketOptions);
    if(proxyUrl.host != "") {
      httpsClient->set_proxy(proxyUrl.host.c_str(), proxyUrl.port);
      if(proxyUrl.username != "")
        httpsClient->set_proxy_basic_auth(proxyUrl.username.c_str(), proxyUrl.password.c_str());
    }
    httpsClient->set_ca_cert_path(caCertsFile.c_str());
    httpsClient->enable_server_certificate_verification(true);
    //Avoid automatically decompressing .bin.gz files that get sent to us with "content-encoding: gzip"
    httpsClient->set_decompress(false);
    httplib::Result response = httpsClient->Get(url.path.c_str(),headers,responseHandler,contentReceiver);
    if(response == nullptr) {
      auto result = httpsClient->get_openssl_verify_result();
      if(result) {
        string err = X509_verify_cert_error_string(result);
        logger->write("SSL certificate validation error (X509) - is the website secure?: " + err);
      }
    }
    return response;
  }
}

Connection::Connection(
  const string& sUrl,
  const string& usname,
  const string& pswd,
  const string& caCerts,
  const Url& pUrl,
  const string& mdmbu,
  const bool mup,
  const string& runtimeBackendDetail,
  Logger* lg
)
  :httpClient(),
   httpsClient(),
   isSSL(false),
   serverUrl(sUrl),
   username(usname),
   password(pswd),
   baseResourcePath(),
   caCertsFile(caCerts),
   proxyUrl(pUrl),
   modelDownloadMirrorBaseUrl(mdmbu),
   mirrorUseProxy(mup),
   gitRevisionWithBackendForServer(
     Version::getGitRevisionWithBackend() +
     (runtimeBackendDetail.empty() ? "" : ("-" + runtimeBackendDetail))
   ),
   clientInstanceId(),
   logger(lg),
   rand(),
   downloadStateMutex(),
   downloadStateByUrl(),
   downloadThrottle(Connection::MAX_SIMUL_DOWNLOADS),
   mutex()
{
  Url url;
  try {
    url = Url::parse(serverUrl,false);
  }
  catch(const StringError& e) {
    throw StringError(string("Could not parse serverUrl in config: ") + e.what());
  }
  if(modelDownloadMirrorBaseUrl != "") {
    try {
      Url mirrorUrl = Url::parse(modelDownloadMirrorBaseUrl,false);
      (void)mirrorUrl;
    }
    catch(const StringError& e) {
      throw StringError(string("Could not parse modelDownloadMirrorBaseUrl in config: ") + e.what());
    }
  }

  isSSL = url.isSSL;
  clientInstanceId = Global::uint64ToHexString(rand.nextUInt64());

  baseResourcePath = url.path;
  if(Global::isSuffix(baseResourcePath,"/"))
    baseResourcePath = Global::chopSuffix(baseResourcePath,"/");
  if(baseResourcePath.size() <= 0)
    baseResourcePath = "/";

  logger->write("Attempting to connect to server");
  logger->write("isSSL: " + string(isSSL ? "true" : "false"));
  logger->write("host: " + url.host);
  logger->write("port: " + Global::intToString(url.port));
  logger->write("baseResourcePath: " + baseResourcePath);
  if(proxyUrl.host != "") {
    logger->write("proxyHost: " + proxyUrl.host);
    logger->write("proxyPort: "+ std::to_string(proxyUrl.port));
    if(proxyUrl.username != "")
      logger->write("proxyUsername: "+ proxyUrl.username);
  }

  if(!isSSL) {
    httpClient = std::make_unique<httplib::Client>(url.host, url.port);
    httpClient->set_socket_options(configureSocketOptions);
    if(proxyUrl.host != "") {
      httpClient->set_proxy(proxyUrl.host.c_str(), proxyUrl.port);
      if(proxyUrl.username != "")
        httpClient->set_proxy_basic_auth(proxyUrl.username.c_str(), proxyUrl.password.c_str());
    }
  }
  else {
    if(caCertsFile != "" && caCertsFile != "/dev/null") {
      string contents = FileUtils::readFile(caCertsFile);
      if(contents.find("-----BEGIN CERTIFICATE-----") == string::npos) {
        logger->write("WARNING: " + caCertsFile + " does not seem to contain pem-formatted certs. Are you sure this is the correct file?");
      }
    }

    httpsClient = std::make_unique<httplib::SSLClient>(url.host, url.port);
    httpsClient->set_socket_options(configureSocketOptions);
    if(proxyUrl.host != "") {
      httpsClient->set_proxy(proxyUrl.host.c_str(), proxyUrl.port);
      if(proxyUrl.username != "")
        httpsClient->set_proxy_basic_auth(proxyUrl.username.c_str(), proxyUrl.password.c_str());
    }
    httpsClient->set_ca_cert_path(caCertsFile.c_str());
    httpsClient->enable_server_certificate_verification(true);
  }

  //Now set up auth as specified for any subsequent queries
  if(!isSSL) {
    httpClient->set_basic_auth(username.c_str(), password.c_str());
  }
  else {
    httpsClient->set_basic_auth(username.c_str(), password.c_str());
  }
}

void Connection::testConnection() {
  auto f = [&](int& loopFailMode) {
    (void)loopFailMode;
    auto response = get("/");
    if(response == nullptr) {
      throw StringError("Could not connect to server at " + serverUrl + ", invalid host or port, or SSL error, or some other httplib error, or no response");
    }
    else if(response->status != 200) {
      ostringstream out;
      debugPrintResponse(out,response);
      throw StringError("Server did not give status 200 for initial query, response was:\n" + out.str());
    }
  };
  std::function<bool()> shouldStop = []() noexcept { return false; };
  const int maxTries = 5;
  retryLoop("Initial connection", maxTries, shouldStop, f);
}

void Connection::recreateClients() {
  std::lock_guard<std::mutex> lock(mutex);
  httpClient = nullptr;
  httpsClient = nullptr;

  Url url = Url::parse(serverUrl,false);

  if(!isSSL) {
    httpClient = std::make_unique<httplib::Client>(url.host, url.port);
    httpClient->set_socket_options(configureSocketOptions);
    if(proxyUrl.host != "") {
      httpClient->set_proxy(proxyUrl.host.c_str(), proxyUrl.port);
      if(proxyUrl.username != "")
        httpClient->set_proxy_basic_auth(proxyUrl.username.c_str(), proxyUrl.password.c_str());
    }
    httpClient->set_basic_auth(username.c_str(), password.c_str());
  }
  else {
    httpsClient = std::make_unique<httplib::SSLClient>(url.host, url.port);
    httpsClient->set_socket_options(configureSocketOptions);
    if(proxyUrl.host != "") {
      httpsClient->set_proxy(proxyUrl.host.c_str(), proxyUrl.port);
      if(proxyUrl.username != "")
        httpsClient->set_proxy_basic_auth(proxyUrl.username.c_str(), proxyUrl.password.c_str());
    }
    httpsClient->set_ca_cert_path(caCertsFile.c_str());
    httpsClient->enable_server_certificate_verification(true);
    httpsClient->set_basic_auth(username.c_str(), password.c_str());
  }
}


Connection::~Connection() {
}

static string concatPaths(const string& baseResourcePath, const string& subPath) {
  string queryPath;
  if(Global::isSuffix(baseResourcePath,"/") && Global::isPrefix(subPath,"/"))
    queryPath = Global::chopSuffix(baseResourcePath,"/") + subPath;
  else if(Global::isSuffix(baseResourcePath,"/") || Global::isPrefix(subPath,"/"))
    queryPath = baseResourcePath + subPath;
  else
    queryPath = baseResourcePath + "/" + subPath;
  return queryPath;
}

httplib::Result Connection::get(const string& subPath) {
  string queryPath = concatPaths(baseResourcePath,subPath);

  std::lock_guard<std::mutex> lock(mutex);
  if(isSSL) {
    httplib::Result response = httpsClient->Get(queryPath.c_str());
    if(response == nullptr) {
      auto result = httpsClient->get_openssl_verify_result();
      if(result) {
        string err = X509_verify_cert_error_string(result);
        logger->write("SSL certificate validation error (X509) - is the website secure?: " + err);
      }
    }
    return response;
  }
  else {
    return httpClient->Get(queryPath.c_str());
  }
}

httplib::Result Connection::post(const string& subPath, const string& data, const string& dtype) {
  string queryPath = concatPaths(baseResourcePath,subPath);

  std::lock_guard<std::mutex> lock(mutex);
  if(isSSL) {
    httplib::Result response = httpsClient->Post(queryPath.c_str(),data.c_str(),dtype.c_str());
    if(response == nullptr) {
      auto result = httpsClient->get_openssl_verify_result();
      if(result) {
        string err = X509_verify_cert_error_string(result);
        logger->write("SSL certificate validation error (X509) - is the website secure?: " + err);
      }
    }
    return response;
  }
  else {
    return httpClient->Post(queryPath.c_str(),data.c_str(),dtype.c_str());
  }
}

httplib::Result Connection::postMulti(const string& subPath, const httplib::MultipartFormDataItems& data) {
  string queryPath = concatPaths(baseResourcePath,subPath);
  string boundary;
  {
    std::lock_guard<std::mutex> lock(randMutex);
    boundary = "___" + Global::uint64ToHexString(rand.nextUInt64()) + Global::uint64ToHexString(rand.nextUInt64()) + Global::uint64ToHexString(rand.nextUInt64());
  }

  std::lock_guard<std::mutex> lock(mutex);
  if(isSSL) {
    httplib::Result response = httpsClient->Post(queryPath.c_str(),httplib::Headers(),data,boundary);
    if(response == nullptr) {
      auto result = httpsClient->get_openssl_verify_result();
      if(result) {
        string err = X509_verify_cert_error_string(result);
        logger->write("SSL certificate validation error (X509) - is the website secure?: " + err);
      }
    }
    return response;
  }
  else {
    return httpClient->Post(queryPath.c_str(),httplib::Headers(),data,boundary);
  }
}


static void throwFieldNotFound(const json& response, const char* field) {
  throw StringError(string("Field ") + field + " not found in json response: " + response.dump());
}
static void throwInvalidValue(const json& response, const char* field) {
  throw StringError(string("Field ") + field + " had invalid value in json response: " + response.dump());
}

template <typename T>
static T parse(const json& response, const char* field) {
  if(response.find(field) == response.end())
    throwFieldNotFound(response,field);
  try {
    T x = response[field].get<T>();
    return x;
  }
  catch(nlohmann::detail::exception& e) {
    (void)e;
    throwInvalidValue(response,field);
  }
  throw StringError("BUG, should not reach here");
}

static string parseString(const json& response, const char* field, size_t maxLen) {
  if(response.find(field) == response.end())
    throwFieldNotFound(response,field);
  try {
    string x = response[field].get<string>();
    if(x.size() > maxLen)
      throw StringError(string("Field ") + field + " had invalid response, length too long: " + Global::uint64ToString(x.size()));
    return x;
  }
  catch(nlohmann::detail::exception& e) {
    (void)e;
    throwInvalidValue(response,field);
  }
  throw StringError("BUG, should not reach here");
}

//Names from the server are used as file and directory names, so allow only characters that cannot change which
//directory a path refers to.
static string parseNameForPath(const json& response, const char* field, size_t maxLen) {
  string x = parseString(response,field,maxLen);
  bool valid = x.size() > 0 && x != "." && x != "..";
  for(char c: x) {
    if(!(Global::isAlpha(c) || Global::isDigit(c) || c == '_' || c == '-' || c == '.'))
      valid = false;
  }
  if(!valid)
    throw StringError(string("Field ") + field + " had invalid response, not a valid name: '" + x + "'");
  return x;
}

static string parseStringElt(const json& responseElt, const char* field, size_t maxLen) {
  try {
    string x = responseElt.get<string>();
    if(x.size() > maxLen)
      throw StringError(string("Field ") + field + " had invalid response, length too long: " + Global::uint64ToString(x.size()));
    return x;
  }
  catch(nlohmann::detail::exception& e) {
    (void)e;
    throwInvalidValue(responseElt,field);
  }
  throw StringError("BUG, should not reach here");
}

static string parseStringOrNull(const json& response, const char* field, size_t maxLen) {
  if(response.find(field) == response.end())
    throwFieldNotFound(response,field);
  try {
    json fieldJson = response[field];
    if(fieldJson.is_null())
      return string();
    string x = fieldJson.get<string>();
    if(x.size() > maxLen)
      throw StringError(string("Field ") + field + " had invalid response, length too long: " + Global::uint64ToString(x.size()));
    return x;
  }
  catch(nlohmann::detail::exception& e) {
    (void)e;
    throwInvalidValue(response,field);
  }
  throw StringError("BUG, should not reach here");
}


template <typename T>
static T parseInteger(const json& response, const char* field, T min, T max) {
  if(response.find(field) == response.end())
    throwFieldNotFound(response,field);
  try {
    static_assert(std::is_signed<T>::value && sizeof(T) <= sizeof(int64_t), "parseInteger supports signed types up to 64 bits");
    const json& value = response[field];
    if(!value.is_number_integer())
      throwInvalidValue(response,field);
    //Check the range before converting to T, so that out-of-range values cannot wrap around into range.
    if(value.is_number_unsigned() && value.get<uint64_t>() > (uint64_t)std::numeric_limits<int64_t>::max())
      throwInvalidValue(response,field);
    int64_t x = value.get<int64_t>();
    if(x < (int64_t)min || x > (int64_t)max)
      throwInvalidValue(response,field);
    return (T)x;
  }
  catch(nlohmann::detail::exception& e) {
    (void)e;
    throwInvalidValue(response,field);
  }
  throw StringError("BUG, should not reach here");
}

template <typename T>
static T parseReal(const json& response, const char* field, T min, T max) {
  if(response.find(field) == response.end())
    throwFieldNotFound(response,field);
  try {
    if(!response[field].is_number_float())
      throwInvalidValue(response,field);
    T x = response[field].get<T>();
    if(x < min || x > max || !isfinite(x))
      throwInvalidValue(response,field);
    return x;
  }
  catch(nlohmann::detail::exception& e) {
    (void)e;
    throwInvalidValue(response,field);
  }
  throw StringError("BUG, should not reach here");
}

RunParameters Connection::getRunParameters() {
  bool gotRunParams = false;
  RunParameters runParams;
  auto f = [&](int& loopFailMode) {
    (void)loopFailMode;
    try {
      gotRunParams = false;
      json run = parseJson(get("/api/runs/current_for_client/"));
      runParams = RunParameters();
      runParams.runName = parseNameForPath(run,"name",MAX_RUN_NAME_LEN);
      runParams.infoUrl = parseString(run,"url",MAX_URL_LEN);
      runParams.dataBoardLen = parseInteger<int>(run,"data_board_len",3,Board::MAX_LEN);
      runParams.inputsVersion = parseInteger<int>(run,"inputs_version",NNModelVersion::oldestInputsVersionImplemented,NNModelVersion::latestInputsVersionImplemented);
      runParams.maxSearchThreadsAllowed = parseInteger<int>(run,"max_search_threads_allowed",1,16384);
      gotRunParams = true;
      return;
    }
    catch(const StringError& e) {
      throw StringError(string("Error when requesting initial run parameters from server: ") + e.what());
    }
  };
  std::function<bool()> shouldStop = []() noexcept { return false; };
  const int maxTries = 5;
  retryLoop("Getting run parameters", maxTries, shouldStop, f);
  if(!gotRunParams)
    throw StringError("Unknown bug: did not obtain initial run parameters from server but no exception bubbled up to top level");
  return runParams;
}

static constexpr int DEFAULT_MAX_TRIES = 100;

static constexpr int LOOP_FATAL_FAIL = 0;
static constexpr int LOOP_RETRYABLE_FAIL = 1;
static constexpr int LOOP_PARTIAL_SUCCESS = 2;
static constexpr int LOOP_PARTIAL_SUCCESS_NO_LOG = 3;

bool Connection::retryLoop(const char* errorLabel, int maxTries, std::function<bool()> shouldStop, std::function<void(int&)> f) {
  if(shouldStop())
    return false;
  double stopPollFrequency = 2.0;
  const double initialFailureInterval = 5.0;

  double failureInterval = initialFailureInterval;
  bool anyFailure = false;
  for(int i = 0; i<maxTries; i++) {
    int loopFailMode = LOOP_RETRYABLE_FAIL;
    try {
      f(loopFailMode);
    }
    catch(const StringError& e) {
      if(shouldStop())
        return false;
      anyFailure = true;

      //Reset everything on partial success. The continue below runs the loop increment, so
      //set -1 here for the next try to be counted as try 0 again.
      if(loopFailMode == LOOP_PARTIAL_SUCCESS || loopFailMode == LOOP_PARTIAL_SUCCESS_NO_LOG) {
        i = -1;
        failureInterval = initialFailureInterval;
      }
      else {
        //If something failed in a harder way, let's recreate the http and https clients, since otherwise
        //sometimes it seems like they can get stuck and unrecoverable
        recreateClients();
      }

      if(loopFailMode == LOOP_FATAL_FAIL || i >= maxTries-1)
        throw;

      if(loopFailMode != LOOP_PARTIAL_SUCCESS_NO_LOG) {
        logger->write(string(errorLabel) + ": Attempt failed, waiting about " + Global::doubleToString(failureInterval) + " seconds and trying again. If this keeps happening, it may be an internet blip, or the server may be down or temporarily misconfigured.");
        logger->write(string("Error was:\n") + e.what());
      }

      double intervalRemaining;
      {
        std::lock_guard<std::mutex> lock(randMutex);
        intervalRemaining = failureInterval * (0.95 + rand.nextDouble(0.1));
      }
      while(intervalRemaining > 0.0) {
        double sleepTime = std::min(intervalRemaining, stopPollFrequency);
        if(shouldStop())
          return false;
        std::this_thread::sleep_for(std::chrono::duration<double>(sleepTime));
        intervalRemaining -= stopPollFrequency;
      }
      failureInterval = round(failureInterval * 1.3 + 1.0);
      //Cap at two hours
      if(failureInterval > 7200)
        failureInterval = 7200;
      continue;
    }
    if(anyFailure)
      logger->write(string(errorLabel) + ": Connection to server is back!");
    break;
  }
  return true;
}

static Client::ModelInfo parseModelInfo(const json& networkProperties) {
  Client::ModelInfo model;
  model.name = parseNameForPath(networkProperties,"name",MAX_NETWORK_NAME_LEN);
  model.infoUrl = parseStringOrNull(networkProperties,"url",MAX_URL_LEN);
  model.downloadUrl = parseStringOrNull(networkProperties,"model_file",MAX_URL_LEN);
  model.bytes = (size_t)parseInteger<int64_t>(networkProperties,"model_file_bytes",0,(int64_t)1 << 40);
  model.sha256 = parseString(networkProperties,"model_file_sha256",64);
  model.isRandom = parse<bool>(networkProperties,"is_random");
  //Optional. Ignore bad values rather than failing, so that server-side experimentation with
  //this field can never break clients.
  model.backendRefTestLenienceFactor = 1.0;
  if(networkProperties.find("backend_ref_test_lenience_factor") != networkProperties.end() &&
     networkProperties["backend_ref_test_lenience_factor"].is_number()) {
    double x = networkProperties["backend_ref_test_lenience_factor"].get<double>();
    if(isfinite(x) && x >= 0.01 && x <= 10000.0)
      model.backendRefTestLenienceFactor = x;
  }
  return model;
}

void Connection::parseTask(
  Task& task,
  const json& response,
  int dataBoardLen
) {
  std::vector<Sgf::PositionSample> startPosesList;
  if(response.find("start_poses") != response.end()) {
    json startPoses = parse<json>(response,"start_poses");
    if(!startPoses.is_array())
      throw StringError("start_poses was not array in response: " + response.dump());
    for(auto& elt : startPoses) {
      Sgf::PositionSample sample = Sgf::PositionSample::ofJsonLine(elt.dump());
      string errorMessage;
      if(!sample.hasValidWeights(errorMessage))
        throw StringError("Invalid start position from server: " + errorMessage + "\n" + elt.dump());
      if(sample.board.x_size > dataBoardLen || sample.board.y_size > dataBoardLen)
        throw StringError(
          "Start position from server has board size " + Global::intToString(sample.board.x_size) + "x" +
          Global::intToString(sample.board.y_size) + ", larger than the run's data board length " +
          Global::intToString(dataBoardLen) + "\n" + elt.dump()
        );
      startPosesList.push_back(sample);
    }
  }

  std::vector<std::string> overridesList;
  if(response.find("overrides") != response.end()) {
    json overrides = parse<json>(response,"overrides");
    if(!overrides.is_array())
      throw StringError("overrides was not array in response: " + response.dump());
    for(auto& elt : overrides) {
      overridesList.push_back(parseStringElt(elt,"overrides",MAX_OVERRIDES_LEN));
    }
  }

  string kind = parseString(response,"kind",32);
  if(kind == "selfplay") {
    json networkProperties = parse<json>(response,"network");
    json runProperties = parse<json>(response,"run");

    task.taskId = ""; //Not currently used by server
    task.taskGroup = parseNameForPath(networkProperties,"name",MAX_NETWORK_NAME_LEN);
    task.runName = parseNameForPath(runProperties,"name",MAX_RUN_NAME_LEN);
    task.runInfoUrl = parseString(runProperties,"url",MAX_URL_LEN);
    task.config = parseString(response,"config",MAX_CONFIG_NAME_LEN);
    task.modelBlack = parseModelInfo(networkProperties);
    task.modelWhite = task.modelBlack;
    task.startPoses = startPosesList;
    task.overrides = overridesList;
    task.doWriteTrainingData = true;
    task.isRatingGame = false;
  }
  else if(kind == "rating") {
    json blackNetworkProperties = parse<json>(response,"black_network");
    json whiteNetworkProperties = parse<json>(response,"white_network");
    json runProperties = parse<json>(response,"run");

    string blackCreatedAt = parseString(blackNetworkProperties,"created_at",MAX_TIME_LEN);
    string whiteCreatedAt = parseString(whiteNetworkProperties,"created_at",MAX_TIME_LEN);
    //A bit hacky - we rely on the fact that the server reports these in ISO 8601 and therefore
    //lexicographic compare is correct to determine recency
    string mostRecentName;
    if(std::lexicographical_compare(blackCreatedAt.begin(),blackCreatedAt.end(),whiteCreatedAt.begin(),whiteCreatedAt.end()))
      mostRecentName = parseNameForPath(whiteNetworkProperties,"name",MAX_NETWORK_NAME_LEN);
    else
      mostRecentName = parseNameForPath(blackNetworkProperties,"name",MAX_NETWORK_NAME_LEN);

    task.taskId = ""; //Not currently used by server

    task.taskGroup = "rating_" + mostRecentName;
    task.runName = parseNameForPath(runProperties,"name",MAX_RUN_NAME_LEN);
    task.runInfoUrl = parseString(runProperties,"url",MAX_URL_LEN);
    task.config = parseString(response,"config",MAX_CONFIG_NAME_LEN);
    task.modelBlack = parseModelInfo(blackNetworkProperties);
    task.modelWhite = parseModelInfo(whiteNetworkProperties);
    task.startPoses = startPosesList;
    task.overrides = overridesList;
    task.doWriteTrainingData = false;
    task.isRatingGame = true;
  }
  else {
    throw StringError("kind was neither 'selfplay' or 'rating' in json response: " + response.dump());
  }

  //Go ahead and try to parse most of the normal fields out of the task config, both as is and with each of the
  //per-rep overrides applied, so as to catch errors early
  auto checkTaskConfig = [&](const string& overrides) {
    istringstream taskCfgIn(task.config);
    const bool allowIncludes = false; //Task configs come from the server
    ConfigParser taskCfg(taskCfgIn, false, true, allowIncludes);
    if(overrides.size() > 0)
      taskCfg.overrideKeys(ConfigParser::parseCommaSeparated(overrides));
    //Task configs come from the server, so they must not make the client read local files. These are the keys
    //read from a task config that name local files or directories.
    for(const char* key: {"startPosesFromSgfDir", "startPosesSgfExcludes", "hintPosesDir"}) {
      if(taskCfg.contains(key))
        throw StringError(string("Task configs from the server may not set ") + key + ", since it names local files");
    }
    SearchParams baseParams = Setup::loadSingleParams(taskCfg,Setup::SETUP_FOR_DISTRIBUTED);
    PlaySettings playSettings;
    const bool isDistributed = true;
    if(task.isRatingGame)
      playSettings = PlaySettings::loadForGatekeeper(taskCfg);
    else
      playSettings = PlaySettings::loadForSelfplay(taskCfg, isDistributed);
    //Constructing a GameRunner reads the game-level settings, such as komi, board sizes, and rules. Task configs
    //have no position files, so it has nothing to log.
    Logger silentLogger(nullptr, false, false);
    GameRunner gameRunner(taskCfg, playSettings, silentLogger);
    (void)baseParams;
    //Training data rows are laid out for boards up to the run's data board length.
    const GameInitializer* gameInit = gameRunner.getGameInitializer();
    if(gameInit->getMaxBoardXSize() > dataBoardLen || gameInit->getMaxBoardYSize() > dataBoardLen)
      throw StringError(
        "Largest board size " + Global::intToString(gameInit->getMaxBoardXSize()) + "x" +
        Global::intToString(gameInit->getMaxBoardYSize()) + " is larger than the run's data board length " +
        Global::intToString(dataBoardLen)
      );
  };
  try {
    checkTaskConfig(string());
  }
  catch(StringError& e) {
    throw StringError(string("Error parsing task config from server: ") + e.what() + "\nConfig was:\n" + task.config);
  }
  for(const string& overrides: task.overrides) {
    try {
      checkTaskConfig(overrides);
    }
    catch(StringError& e) {
      throw StringError(
        string("Error parsing task config from server with overrides ") + overrides + ": " + e.what() + "\nConfig was:\n" + task.config
      );
    }
  }
}

bool Connection::getNextTask(
  Task& task,
  const string& baseDir,
  bool retryOnFailure,
  bool allowSelfplayTask,
  bool allowRatingTask,
  int taskRepFactor,
  int dataBoardLen,
  std::function<bool()> shouldStop
) {
  (void)baseDir;

  //Set when the server has no task we can accept right now. Then we return without a task instead of retrying here,
  //so that the caller can release its lock, clean up finished rating games, and recompute allowRatingTask.
  bool noAcceptableTask = false;
  auto f = [&](int& loopFailMode) {
    (void)loopFailMode;
    httplib::MultipartFormDataItems items = {
      { "git_revision", gitRevisionWithBackendForServer, "", "" },
      { "client_instance_id", clientInstanceId, "", "" },
      { "task_rep_factor", Global::intToString(taskRepFactor), "", ""},
      { "allow_selfplay_task", (allowSelfplayTask ? "true" : "false"), "", ""},
      { "allow_rating_task", (allowRatingTask ? "true" : "false"), "", ""},
    };
    httplib::Result postResult = postMulti("/api/tasks/",items);
    if(!allowRatingTask && postResult && postResult->status == 400 && postResult->body.find("server is only serving rating games right now") != string::npos) {
      logger->write("Server is only serving rating games right now but we're full on how many we can accept, so we will sleep a while and then retry.");
      std::this_thread::sleep_for(std::chrono::duration<double>(30.0));
      noAcceptableTask = true;
      return;
    }
    if(!allowSelfplayTask && postResult && postResult->status == 400 && postResult->body.find("server is only serving selfplay games right now") != string::npos) {
      logger->write("Server is only serving selfplay games right now but this client only plays rating games, so we will sleep a while and then retry.");
      std::this_thread::sleep_for(std::chrono::duration<double>(30.0));
      noAcceptableTask = true;
      return;
    }
    json response = parseJson(postResult);
    string kind = parseString(response,"kind",32);
    if(kind == "rating" && !allowRatingTask) {
      std::this_thread::sleep_for(std::chrono::duration<double>(1.0));
      noAcceptableTask = true;
      return;
    }
    //The server may still send a selfplay task when it has no rating game to give.
    if(kind == "selfplay" && !allowSelfplayTask) {
      std::this_thread::sleep_for(std::chrono::duration<double>(30.0));
      noAcceptableTask = true;
      return;
    }
    parseTask(task,response,dataBoardLen);
  };
  bool suc = retryLoop("getNextTask",(retryOnFailure ? DEFAULT_MAX_TRIES : 1),shouldStop,f);
  return suc && !noAcceptableTask;
}

//STATIC method
string Connection::getModelPath(const Client::ModelInfo& modelInfo, const string& modelDir) {
  if(modelInfo.isRandom)
    return "/dev/null";
  if(Global::isSuffix(modelInfo.downloadUrl,".txt.gz"))
    return modelDir + "/" + modelInfo.name + ".txt.gz";
  return modelDir + "/" + modelInfo.name + ".bin.gz";
}
string Connection::getTmpModelPath(const Client::ModelInfo& modelInfo, const string& modelDir) {
  if(modelInfo.isRandom)
    return "/dev/null";
  static const char* chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
  uint32_t len = (uint32_t)std::strlen(chars);
  string randStr;
  {
    std::lock_guard<std::mutex> lock(randMutex);
    for(int i = 0; i<10; i++)
      randStr += chars[rand.nextUInt(len)];
  }
  if(Global::isSuffix(modelInfo.downloadUrl,".txt.gz"))
    return modelDir + "/" + modelInfo.name + ".tmp." + randStr + ".txt.gz";
  return modelDir + "/" + modelInfo.name + ".tmp." + randStr + ".bin.gz";
}

void Client::ModelInfo::failIfSha256Mismatch(const string& modelPath) const {
  if(isRandom)
    return;
  string contents = FileUtils::readFileBinary(modelPath);
  char hashResultBuf[65];
  SHA2::get256((const uint8_t*)contents.data(), contents.size(), hashResultBuf);
  string hashResult(hashResultBuf);
  bool matching = Global::toLower(this->sha256) == Global::toLower(hashResult);
  if(!matching)
    throw StringError("Downloaded " + string(modelPath) + " sha256 was " + hashResult + " which does not match the expected sha256 " + this->sha256);
}

bool Connection::maybeDownloadNewestModel(
  const string& modelDir, std::function<bool()> shouldStop
) {
  try {
    json networkJson = parseJson(get("/api/networks/newest_training/"));
    Client::ModelInfo modelInfo = parseModelInfo(networkJson);
    return downloadModelIfNotPresent(modelInfo,modelDir,shouldStop);
  }
  catch(const StringError& e) {
    logger->write(string("When downloading newest network got error parsing or connecting to server, will try again later: ") + e.what());
  }
  return false;
}

Client::DownloadState::DownloadState()
  : downloadingInProgressVar(),
    downloadingInProgress(false)
{}
Client::DownloadState::~DownloadState()
{}

bool Connection::isModelPresent(
  const Client::ModelInfo& modelInfo, const string& modelDir
) const {
  if(modelInfo.isRandom)
    return true;

  const string path = getModelPath(modelInfo,modelDir);
  //Model already exists
  if(FileUtils::exists(path))
    return true;
  return false;
}

bool Connection::downloadModelIfNotPresent(
  const Client::ModelInfo& modelInfo, const string& modelDir,
  std::function<bool()> shouldStop
) {
  if(modelInfo.isRandom)
    return true;

  const string path = getModelPath(modelInfo,modelDir);

  while(true) {
    //Acquired fresh on every iteration. The cleanup guard below releases it at the end of an
    //iteration in which we downloaded, so the lock must not outlive the iteration.
    std::unique_lock<std::mutex> lock(downloadStateMutex);
    //Model already exists
    if(FileUtils::exists(path))
      return true;
    if(shouldStop())
      return false;

    //Check if some other thread is downloading it
    {
      auto iter = downloadStateByUrl.find(modelInfo.downloadUrl);
      if(iter != downloadStateByUrl.end()) {
        logger->write("Other thread is downloading model already, sleeping");
        std::shared_ptr<DownloadState> downloadState = iter->second;
        //Wait until that thread is done
        while(downloadState->downloadingInProgress) {
          downloadState->downloadingInProgressVar.wait(lock);
        }
        logger->write("Woke up, other thread finished downloading model");
        //Sleep a little while and then try again to see if we still need to download the model.
        //Release the lock first so that other threads are not blocked during the sleep.
        lock.unlock();
        std::this_thread::sleep_for(std::chrono::duration<double>(2.0));
        continue;
      }
    }

    //No other thread is downloading it, so mark that we're downloading it.
    logger->write("Beginning download of model " + modelInfo.name);
    std::shared_ptr<DownloadState> downloadState = std::make_shared<DownloadState>();
    downloadState->downloadingInProgress = true;
    downloadStateByUrl[modelInfo.downloadUrl] = downloadState;
    lock.unlock();

    //Make absolutely sure we don't deadlock - mark that we're done after we're done.
    //And make sure mutexes, unlocks, etc. happen
    std::function<void()> cleanup = [&]() {
      lock.lock();
      downloadState->downloadingInProgress = false;
      downloadState->downloadingInProgressVar.notify_all();
      downloadStateByUrl.erase(modelInfo.downloadUrl);
      // logger->write("DEBUG: Releasing download lock of model " + modelInfo.name);
      lock.unlock();
    };
    Global::CustomScopeGuard<std::function<void()>> guard(std::move(cleanup));

    ThrottleLockGuard throttleLock(downloadThrottle);
    actuallyDownloadModel(modelInfo, modelDir, shouldStop);
  }
}

bool Connection::actuallyDownloadModel(
  const Client::ModelInfo& modelInfo, const string& modelDir,
  std::function<bool()> shouldStop
) {
  if(modelInfo.isRandom)
    return true;
  const string path = getModelPath(modelInfo,modelDir);
  Url urlToActuallyUse;
  try {
    if(modelDownloadMirrorBaseUrl != "") {
      Url urlFromServer = Url::parse(modelInfo.downloadUrl,false);
      urlToActuallyUse = Url::parse(modelDownloadMirrorBaseUrl,false);
      urlToActuallyUse.replacePath(urlFromServer.path);
      logger->write("Attempting to download from mirror server: " + urlToActuallyUse.originalString);
    }
    else {
      urlToActuallyUse = Url::parse(modelInfo.downloadUrl,false);
    }
  }
  catch(const StringError& e) {
    throw StringError(string("Could not parse URL to download model: ") + e.what());
  }

  auto fOuter = [&](int& outerLoopFailMode) {
    (void)outerLoopFailMode;

    const string tmpPath = getTmpModelPath(modelInfo,modelDir);
    ofstream out;
    FileUtils::open(out,tmpPath,ios::binary);

    //Remove the partial or unverified file on any exit other than a successful rename, so that
    //failed attempts do not leave files behind in the model directory.
    bool tmpFileRenamed = false;
    auto removeTmpFile = [&]() {
      if(!tmpFileRenamed) {
        out.close();
        FileUtils::tryRemoveFile(tmpPath);
      }
    };
    Global::CustomScopeGuard<decltype(removeTmpFile)> tmpFileGuard(std::move(removeTmpFile));

    ClockTimer timer;
    double lastTime = timer.getSeconds();

    size_t totalDataSize = 0;
    bool serverIgnoresRange = false;

    //Throw away all partial data so far and begin again from byte 0. Used whenever we cannot
    //trust that the bytes we have so far are a prefix of the true file, e.g. when a retry got
    //a response that was not a valid continuation of the ranged request we made.
    auto restartFromBeginning = [&]() {
      out.close();
      FileUtils::open(out,tmpPath,ios::binary);
      totalDataSize = 0;
    };

    auto fInner = [&](int& innerLoopFailMode) {
      if(totalDataSize > modelInfo.bytes) {
        restartFromBeginning();
        throw StringError(
          "Model download received more bytes than the model contains, discarding partial download and restarting from the beginning"
        );
      }
      if(totalDataSize == modelInfo.bytes)
        return;
      //If we already learned that the server will not honor Range headers, resuming is not
      //possible at all, so any partial data must be thrown away and downloaded in one piece.
      if(serverIgnoresRange && totalDataSize > 0)
        restartFromBeginning();
      const size_t oldTotalDataSize = totalDataSize;
      const size_t startByte = oldTotalDataSize;
      const size_t endByte = modelInfo.bytes-1;
      const bool requestResume = startByte > 0;
      if(requestResume)
        logger->write("Resuming download of model at byte " + Global::uint64ToString(startByte) + " of " + Global::uint64ToString(modelInfo.bytes) + ": " + urlToActuallyUse.originalString);
      const Url proxyToUse = mirrorUseProxy ? proxyUrl : Url();

      //Validate response headers before the content receiver appends any bytes. In particular,
      //cpp-httplib returns a null Result if the content receiver cancels after an overshoot, so
      //waiting until after the body has been streamed would lose the 200 status that tells us
      //the server ignored Range.
      string responseHeaderError;
      bool disableRangeResume = false;
      bool sizeMismatchFatal = false;
      httplib::ResponseHandler responseHandler = [&](const httplib::Response& headerResponse) {
        if(requestResume && headerResponse.status == 416) {
          //We only ever ask for bytes below the size the server told us the file has, so a
          //416 means the file on the server is smaller than that. Resuming again cannot fix
          //this, so stop the inner loop and leave it to the outer loop whether to start over.
          sizeMismatchFatal = true;
          responseHeaderError =
            "Server gave response status code 416 Range Not Satisfiable when resuming at byte " +
            Global::uint64ToString(startByte) + ", the model file on the server is smaller than the expected " +
            Global::uint64ToString(modelInfo.bytes) + " bytes";
          return false;
        }
        if(headerResponse.status != 200 && headerResponse.status != 206) {
          ostringstream outs;
          outs << "Server gave response status code " << headerResponse.status << " instead of 200 OK or 206 Partial Content";
          for(const auto& header : headerResponse.headers)
            outs << "\nHeader: " << header.first << ": " << header.second;
          responseHeaderError = outs.str();
          return false;
        }

        if(requestResume && headerResponse.status == 200) {
          disableRangeResume = true;
          responseHeaderError =
            "Server ignored the Range header on a resumed download and sent the full file, "
            "discarding partial download and restarting from the beginning";
          return false;
        }

        //A 206 must say which bytes it carries, and they must start where we are. This is checked
        //even when we did not ask for a range, in case a broken server or cache sends one anyway.
        if(headerResponse.status == 206) {
          string contentRange;
          for(const auto& header : headerResponse.headers) {
            if(Global::toLower(header.first) == "content-range")
              contentRange = header.second;
          }
          const string expectedPrefix = string("bytes ") + Global::uint64ToString(startByte) + "-";
          if(contentRange == "" || Global::toLower(contentRange).rfind(expectedPrefix,0) != 0) {
            disableRangeResume = requestResume;
            responseHeaderError =
              "Server returned 206 Partial Content with " +
              (contentRange == "" ? string("no Content-Range header") : string("unexpected Content-Range \"") + contentRange + "\"") +
              ", discarding any partial download and restarting from the beginning";
            return false;
          }
        }
        return true;
      };

      httplib::Result response = oneShotDownload(
        logger, urlToActuallyUse, caCertsFile, proxyToUse, startByte, endByte, responseHandler,
        [&out,&totalDataSize,&shouldStop,this,&timer,&lastTime,&urlToActuallyUse,&modelInfo](const char* data, size_t data_length) {
          out.write(data, data_length);
          totalDataSize += data_length;
          double nowTime = timer.getSeconds();
          if(nowTime > lastTime + 1.0) {
            lastTime = nowTime;
            logger->write(
              string("Downloaded ") +
              Global::uint64ToString(totalDataSize) + " / " + Global::uint64ToString(modelInfo.bytes) +
              " bytes for model: " + urlToActuallyUse.originalString
            );
          }
          //Something is wrong if we've downloaded more bytes than exist in the model. Halt the download at that point
          if(totalDataSize > modelInfo.bytes)
            return false;
          return !shouldStop();
        }
      );
      if(shouldStop())
        throw StringError("Stopping because shouldStop is true");

      if(responseHeaderError != "") {
        if(sizeMismatchFatal)
          innerLoopFailMode = LOOP_FATAL_FAIL;
        if(disableRangeResume) {
          serverIgnoresRange = true;
          restartFromBeginning();
        }
        throw StringError(responseHeaderError);
      }

      if(totalDataSize > modelInfo.bytes) {
        if(!requestResume) {
          //A full response with more bytes than the server said the file has means the server's
          //metadata does not match its file. Requesting again within this attempt cannot fix
          //this, so stop the inner loop and leave it to the outer loop whether to start over.
          innerLoopFailMode = LOOP_FATAL_FAIL;
          throw StringError(
            "Model file was larger than expected, got more than " + Global::uint64ToString(modelInfo.bytes) + " bytes"
          );
        }
        restartFromBeginning();
        throw StringError(
          "Model download received more bytes than the model contains, discarding partial download and restarting from the beginning"
        );
      }

      if(totalDataSize > oldTotalDataSize) {
        //Only retained bytes count as partial success. If Range is unavailable, the next retry
        //must discard this incomplete full response, so it must consume the normal retry budget.
        innerLoopFailMode = serverIgnoresRange ? LOOP_RETRYABLE_FAIL : LOOP_PARTIAL_SUCCESS;
      }

      if(response == nullptr)
        throw StringError("No response from server");
      if(response->status != 200 && response->status != 206) {
        ostringstream outs;
        debugPrintResponse(outs,response);
        throw StringError("Server gave response that was not status code 200 OK or 206 Partial Content\n" + outs.str());
      }

      if(totalDataSize < modelInfo.bytes)
        throw StringError(
          "Model file was incompletely downloaded, only got " + Global::int64ToString(totalDataSize) +
          " bytes out of " + Global::uint64ToString(modelInfo.bytes)
        );
    };
    retryLoop("downloadModel",DEFAULT_MAX_TRIES,shouldStop,fInner);
    out.close();

    if(shouldStop())
      throw StringError("Stopping because shouldStop is true");

    if(totalDataSize != modelInfo.bytes)
      throw StringError(
        "Model file was incompletely downloaded, only got " + Global::int64ToString(totalDataSize) +
        " bytes out of " + Global::uint64ToString(modelInfo.bytes)
      );

    //Attempt to load the model file to verify gzip integrity and that we actually support this model format
    {
      ModelDesc descBuf;
      ModelDesc::loadFromFileMaybeGZipped(tmpPath,descBuf,modelInfo.sha256);
    }

    //Done! Rename the file into the right place
    try {
      FileUtils::rename(tmpPath,path);
      tmpFileRenamed = true;
    }
    catch(const IOError& e) {
      //If the file is already there, some other process downloaded it meanwhile, which is as good
      //as our own copy. Our tmp file is removed by the guard above.
      if(!FileUtils::exists(path))
        throw;
      logger->write(string("Model file already exists, keeping the existing file. Rename error was: ") + e.what());
    }

    logger->write(string("Done downloading ") + Global::uint64ToString(totalDataSize) + " bytes for model: " + urlToActuallyUse.originalString);
  };
  const int maxTries = 4;
  return retryLoop("downloadModelIfNotPresent",maxTries,shouldStop,fOuter);
}

static string getGameTypeStr(const FinishedGameData* gameData) {
  static_assert(FinishedGameData::NUM_MODES == 8,"");
  string gametype = (
    gameData->mode == FinishedGameData::MODE_NORMAL ? "normal" :
    gameData->mode == FinishedGameData::MODE_CLEANUP_TRAINING ? "cleanup_training" :
    gameData->mode == FinishedGameData::MODE_FORK ? "fork" :
    gameData->mode == FinishedGameData::MODE_HANDICAP ? "handicap" :
    gameData->mode == FinishedGameData::MODE_SGFPOS ? "sgfpos" :
    gameData->mode == FinishedGameData::MODE_HINTPOS ? "hintpos" :
    gameData->mode == FinishedGameData::MODE_HINTFORK ? "hintfork" :
    gameData->mode == FinishedGameData::MODE_ASYM ? "asym" :
    "unknown"
  );
  return gametype;
}

bool Connection::uploadTrainingGameAndData(
  const Task& task, const FinishedGameData* gameData, const Sgf::PositionSample* posSample,
  const string& sgfFilePath, const string& npzFilePath, const int64_t numDataRows,
  bool retryOnFailure, std::function<bool()> shouldStop
) {
  ifstream sgfIn;
  if(!FileUtils::tryOpen(sgfIn,sgfFilePath))
    throw IOError(string("Error: sgf file was deleted or wasn't written out for upload?") + sgfFilePath);
  string sgfContents((istreambuf_iterator<char>(sgfIn)), istreambuf_iterator<char>());
  sgfIn.close();

  ifstream npzIn;
  if(!FileUtils::tryOpen(npzIn,npzFilePath,ios::in|ios::binary))
    throw IOError(string("Error: npz file was deleted or wasn't written out for upload?") + npzFilePath);
  string npzContents((istreambuf_iterator<char>(npzIn)), istreambuf_iterator<char>());
  npzIn.close();

  auto f = [&](int& loopFailMode) {
    (void)loopFailMode;

    int boardSizeX = gameData->startBoard.x_size;
    int boardSizeY = gameData->startBoard.y_size;
    int handicap = gameData->handicapForSgf;
    double komi = gameData->startHist.rules.komi;
    string rules = gameData->startHist.rules.toJsonStringNoKomiMaybeOmitStuff();
    json extraMetadata;
    extraMetadata["playout_doubling_advantage"] = gameData->playoutDoublingAdvantage;
    extraMetadata["playout_doubling_advantage_pla"] = PlayerIO::playerToString(gameData->playoutDoublingAdvantagePla);
    extraMetadata["draw_equivalent_wins_for_white"] = gameData->drawEquivalentWinsForWhite;
    if(posSample != NULL && posSample->metadata.size() > 0)
      extraMetadata["pos_metadata"] = posSample->metadata;
    string gametype = getGameTypeStr(gameData);
    string winner = gameData->endHist.winner == P_WHITE ? "W" : gameData->endHist.winner == P_BLACK ? "B" : gameData->endHist.isNoResult ? "-" : "0";
    double score = gameData->endHist.finalWhiteMinusBlackScore;
    string hasResigned = gameData->endHist.isResignation ? "true" : "false";
    size_t gameLength = gameData->endHist.moveHistory.size();
    string gameUid;
    {
      ostringstream o;
      o << gameData->gameHash;
      gameUid = o.str();
    }
    string run = task.runInfoUrl;
    string whiteNetwork = task.modelWhite.infoUrl;
    string blackNetwork = task.modelBlack.infoUrl;

    httplib::MultipartFormDataItems items = {
      { "board_size_x", Global::intToString(boardSizeX), "", "" },
      { "board_size_y", Global::intToString(boardSizeY), "", "" },
      { "handicap", Global::intToString(handicap), "", "" },
      { "komi", Global::doubleToString(komi), "", "" },
      { "gametype", gametype, "", "" },
      { "rules", rules, "", "" },
      { "extra_metadata", extraMetadata.dump(), "", "" },
      { "client_instance_id", clientInstanceId, "", "" },
      { "winner", winner, "", "" },
      { "score", Global::doubleToString(score), "", "" },
      { "resigned", hasResigned, "", "" },
      { "game_length", Global::uint64ToString(gameLength), "", "" },
      { "kg_game_uid", gameUid, "", "" },
      { "run", run, "", ""},
      { "white_network", whiteNetwork, "", ""},
      { "black_network", blackNetwork, "", ""},
      { "sgf_file", sgfContents, gameUid + ".sgf", "text/plain" },
      { "training_data_file", npzContents, gameUid + ".npz", "application/octet-stream" },
      { "num_training_rows", Global::int64ToString(numDataRows), "", "" },
    };

    httplib::Result response = postMulti("/api/games/training/",items);

    if(response == nullptr)
      throw StringError("No response from server");

    if(response->status == 400 && response->body.find("already exist") != string::npos) {
      logger->write("Server returned 400 with 'already exist', data is probably uploaded already or has a key conflict, so skipping, response was: " + response->body);
    }
    else if(response->status == 400 && response->body.find("no longer enabled for") != string::npos) {
      logger->write("Server returned 400 with 'no longer enabled for', probably we've moved on from this network, so skipping: " + response->body);
    }
    else if(response->status != 200 && response->status != 201 && response->status != 202) {
      ostringstream outs;
      debugPrintResponse(outs,response);
      throw StringError(
        "When uploading " + sgfFilePath + " " + npzFilePath +
        " server gave response that was not status code 200 OK or 201 Created or 202 Accepted\n" + outs.str()
      );
    }
  };
  return retryLoop("uploadTrainingGameAndData",(retryOnFailure ? DEFAULT_MAX_TRIES : 1),shouldStop,f);
}

bool Connection::uploadRatingGame(
  const Task& task, const FinishedGameData* gameData, const string& sgfFilePath,
  bool retryOnFailure, std::function<bool()> shouldStop
) {
  ifstream sgfIn;
  if(!FileUtils::tryOpen(sgfIn,sgfFilePath))
    throw IOError(string("Error: sgf file was deleted or wasn't written out for upload?") + sgfFilePath);
  string sgfContents((istreambuf_iterator<char>(sgfIn)), istreambuf_iterator<char>());
  sgfIn.close();

  auto f = [&](int& loopFailMode) {
    (void)loopFailMode;

    int boardSizeX = gameData->startBoard.x_size;
    int boardSizeY = gameData->startBoard.y_size;
    int handicap = (gameData->numExtraBlack > 0 ? (gameData->numExtraBlack + 1) : 0);
    double komi = gameData->startHist.rules.komi;
    string rules = gameData->startHist.rules.toJsonStringNoKomiMaybeOmitStuff();
    json extraMetadata = json({});
    string gametype = getGameTypeStr(gameData);
    string winner = gameData->endHist.winner == P_WHITE ? "W" : gameData->endHist.winner == P_BLACK ? "B" : gameData->endHist.isNoResult ? "-" : "0";
    double score = gameData->endHist.finalWhiteMinusBlackScore;
    string hasResigned = gameData->endHist.isResignation ? "true" : "false";
    size_t gameLength = gameData->endHist.moveHistory.size();
    string gameUid;
    {
      ostringstream o;
      o << gameData->gameHash;
      gameUid = o.str();
    }
    string run = task.runInfoUrl;
    string whiteNetwork = task.modelWhite.infoUrl;
    string blackNetwork = task.modelBlack.infoUrl;

    httplib::MultipartFormDataItems items = {
      { "board_size_x", Global::intToString(boardSizeX), "", "" },
      { "board_size_y", Global::intToString(boardSizeY), "", "" },
      { "handicap", Global::intToString(handicap), "", "" },
      { "komi", Global::doubleToString(komi), "", "" },
      { "gametype", gametype, "", "" },
      { "rules", rules, "", "" },
      { "extra_metadata", extraMetadata.dump(), "", "" },
      { "client_instance_id", clientInstanceId, "", "" },
      { "winner", winner, "", "" },
      { "score", Global::doubleToString(score), "", "" },
      { "resigned", hasResigned, "", "" },
      { "game_length", Global::uint64ToString(gameLength), "", "" },
      { "kg_game_uid", gameUid, "", "" },
      { "run", run, "", ""},
      { "white_network", whiteNetwork, "", ""},
      { "black_network", blackNetwork, "", ""},
      { "sgf_file", sgfContents, gameUid + ".sgf", "text/plain" },
    };

    httplib::Result response = postMulti("/api/games/rating/",items);

    if(response == nullptr)
      throw StringError("No response from server");

    if(response->status == 400 && response->body.find("already exist") != string::npos) {
      logger->write("Server returned 400 with 'already exist', data is uploaded already or has a key conflict, so skipping, response was: " + response->body);
    }
    else if(response->status == 400 && response->body.find("no longer enabled for") != string::npos) {
      logger->write("Server returned 400 with 'no longer enabled for', probably we've moved on from this network, so skipping: " + response->body);
    }
    else if(response->status != 200 && response->status != 201 && response->status != 202) {
      ostringstream outs;
      debugPrintResponse(outs,response);
      throw StringError("When uploading " + sgfFilePath + " server gave response that was not status code 200 OK or 201 Created or 202 Accepted\n" + outs.str());
    }
  };
  return retryLoop("uploadRatingGame",(retryOnFailure ? DEFAULT_MAX_TRIES : 1),shouldStop,f);
}

void Connection::reportBackendError(
  const RunParameters& runParams, const ModelInfo& modelInfo, bool usedInt8,
  const string& kind, std::optional<bool> isRepeatable
) {
  auto f = [&](int& loopFailMode) {
    //The version, backend and INT8 values are the same as those in the training data, see TrainingWriteBuffers.
    httplib::MultipartFormDataItems items = {
      { "kind", kind, "", "" },
      { "is_repeatable", (!isRepeatable.has_value() ? "unknown" : isRepeatable.value() ? "true" : "false"), "", "" },
      { "client_instance_id", clientInstanceId, "", "" },
      { "run", runParams.infoUrl, "", "" },
      { "network", modelInfo.infoUrl, "", "" },
      { "katago_version", Global::intToString(Version::getKataGoVersionNumberForTrainingData()), "", "" },
      { "backend", Global::intToString(Version::getBackendCodeForTrainingData()), "", "" },
      { "used_int8", (usedInt8 ? "1" : "0"), "", "" },
    };
    httplib::Result response = postMulti("/api/backend_errors/",items);
    if(response == nullptr)
      throw StringError("No response from server");
    if(response->status != 200 && response->status != 201 && response->status != 202) {
      //Trying again does not help if the server rejects the report, except for 408 Request Timeout and 429 Too Many Requests
      if(response->status >= 400 && response->status < 500 && response->status != 408 && response->status != 429)
        loopFailMode = LOOP_FATAL_FAIL;
      ostringstream outs;
      debugPrintResponse(outs,response);
      throw StringError("Server gave response that was not status code 200 OK or 201 Created or 202 Accepted\n" + outs.str());
    }
  };
  try {
    //Exiting waits for this, so limit the time. Rate limits are often per minute, so try for longer than that.
    const double maxSeconds = 90.0;
    ClockTimer timer;
    bool suc = retryLoop("reportBackendError",DEFAULT_MAX_TRIES,[&]() { return timer.getSeconds() > maxSeconds; },f);
    if(suc)
      logger->write("Reported this error to the server");
    else
      logger->write("Could not report this error to the server, giving up");
  }
  catch(const StringError& e) {
    logger->write(string("Could not report this error to the server: ") + e.what());
  }
}

#endif //BUILD_DISTRIBUTED
