#include "../core/os.h"

#ifdef OS_IS_WINDOWS
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>
#endif

#include "../neuralnet/nnremote.h"
#include "../neuralnet/modelversion.h"
#include "../neuralnet/nneval.h"
#include "../core/test.h"
#include "../external/nlohmann_json/json.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <system_error>

using namespace std;
using json = nlohmann::json;

namespace {

constexpr uint8_t FRAME_HANDSHAKE = 'H';
constexpr uint8_t FRAME_EVAL_REQ = 'E';
constexpr uint8_t FRAME_EVAL_RESP = 'R';
constexpr uint8_t FRAME_ERROR = 'X';
constexpr char WIRE_MAGIC[4] = {'K', 'G', 'R', '1'};
constexpr size_t FRAME_HDR_BYTES = 6;
constexpr size_t MAX_HANDSHAKE_BYTES = 1u << 20;
constexpr size_t MAX_FRAME_BYTES = 64u << 20;

constexpr uint8_t ROW_FLAG_OWNERMAP = 1u << 0;
constexpr uint8_t ROW_FLAG_HAS_META = 1u << 1;
constexpr uint8_t ROW_FLAG_BITPACKED = 1u << 2;

constexpr uintptr_t kInvalidSock = ~uintptr_t(0);

constexpr float NNOutput::* kScalarFields[9] = {
  &NNOutput::whiteWinProb,
  &NNOutput::whiteLossProb,
  &NNOutput::whiteNoResultProb,
  &NNOutput::whiteScoreMean,
  &NNOutput::whiteScoreMeanSq,
  &NNOutput::whiteLead,
  &NNOutput::varTimeLeft,
  &NNOutput::shorttermWinlossError,
  &NNOutput::shorttermScoreError,
};

#ifdef OS_IS_WINDOWS
using NativeSocket = SOCKET;
inline NativeSocket toNative(uintptr_t s) { return static_cast<NativeSocket>(s); }
inline uintptr_t fromNative(NativeSocket s) { return s == INVALID_SOCKET ? kInvalidSock : static_cast<uintptr_t>(s); }
inline int lastSockErr() { return WSAGetLastError(); }
inline string sockErrStr(int err) { return "WSA error " + Global::intToString(err); }
inline string gaiErrStr(int err) { return string(gai_strerrorA(err)); }
inline void closeSock(uintptr_t s) { if(s != kInvalidSock) closesocket(toNative(s)); }
inline void shutdownSock(uintptr_t s) { if(s != kInvalidSock) shutdown(toNative(s), SD_BOTH); }
inline bool isInProgress(int err) { return err == WSAEWOULDBLOCK || err == WSAEINPROGRESS; }
inline bool isEintr(int err) { return err == WSAEINTR; }

void initSockets() {
  static std::once_flag once;
  std::call_once(once, []() {
    WSADATA wsa;
    if(WSAStartup(MAKEWORD(2, 2), &wsa) != 0)
      throw StringError("WSAStartup failed");
  });
}

bool setNonBlocking(uintptr_t s, bool nb) {
  u_long mode = nb ? 1 : 0;
  return ioctlsocket(toNative(s), FIONBIO, &mode) == 0;
}

// On Windows, select() checks exceptfds for failed non-blocking connect() on all OS versions
// (unlike WSAPoll which hangs on pre-Win10-2004) and Windows fd_set is an array of SOCKETs.
int pollOne(uintptr_t s, bool forWrite, int timeoutMs) {
  fd_set rwSet;
  fd_set errSet;
  FD_ZERO(&rwSet);
  FD_ZERO(&errSet);
  FD_SET(toNative(s), &rwSet);
  if(forWrite)
    FD_SET(toNative(s), &errSet);
  struct timeval tv;
  tv.tv_sec = timeoutMs / 1000;
  tv.tv_usec = (timeoutMs % 1000) * 1000;
  return ::select(0, forWrite ? NULL : &rwSet, forWrite ? &rwSet : NULL, forWrite ? &errSet : NULL, &tv);
}
#else
using NativeSocket = int;
inline NativeSocket toNative(uintptr_t s) { return static_cast<NativeSocket>(s); }
inline uintptr_t fromNative(NativeSocket s) { return s < 0 ? kInvalidSock : static_cast<uintptr_t>(s); }
inline int lastSockErr() { return errno; }
inline string sockErrStr(int err) {
  return std::error_code(err, std::system_category()).message() + " (" + Global::intToString(err) + ")";
}
inline string gaiErrStr(int err) { return string(gai_strerror(err)); }
inline void closeSock(uintptr_t s) { if(s != kInvalidSock) ::close(toNative(s)); }
inline void shutdownSock(uintptr_t s) { if(s != kInvalidSock) ::shutdown(toNative(s), SHUT_RDWR); }
inline bool isInProgress(int err) { return err == EINPROGRESS || err == EWOULDBLOCK; }
inline bool isEintr(int err) { return err == EINTR; }
inline void initSockets() {}

bool setNonBlocking(uintptr_t s, bool nb) {
  int flags = fcntl(toNative(s), F_GETFL, 0);
  if(flags < 0) return false;
  return fcntl(toNative(s), F_SETFL, nb ? (flags | O_NONBLOCK) : (flags & ~O_NONBLOCK)) == 0;
}

int pollOne(uintptr_t s, bool forWrite, int timeoutMs) {
  struct pollfd pfd = {toNative(s), static_cast<short>(forWrite ? POLLOUT : POLLIN), 0};
  while(true) {
    int r = ::poll(&pfd, 1, timeoutMs);
    if(r < 0 && errno == EINTR) continue;
    return r;
  }
}
#endif

void configureSocket(uintptr_t s, double timeoutSec) {
  int one = 1;
  (void)setsockopt(toNative(s), IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&one), sizeof(one));
  (void)setsockopt(toNative(s), SOL_SOCKET, SO_KEEPALIVE, reinterpret_cast<const char*>(&one), sizeof(one));
#ifdef SO_NOSIGPIPE
  (void)setsockopt(toNative(s), SOL_SOCKET, SO_NOSIGPIPE, reinterpret_cast<const char*>(&one), sizeof(one));
#endif
  if(timeoutSec > 0.0) {
    double clamped = std::min(timeoutSec, 3600.0);
#ifdef OS_IS_WINDOWS
    DWORD ms = std::max(DWORD(1), static_cast<DWORD>(clamped * 1000.0));
    (void)setsockopt(toNative(s), SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&ms), sizeof(ms));
    (void)setsockopt(toNative(s), SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&ms), sizeof(ms));
#else
    struct timeval tv;
    tv.tv_sec = static_cast<time_t>(clamped);
    tv.tv_usec = static_cast<suseconds_t>((clamped - static_cast<double>(tv.tv_sec)) * 1000000.0);
    if(tv.tv_sec == 0 && tv.tv_usec == 0) tv.tv_usec = 1000;
    (void)setsockopt(toNative(s), SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    (void)setsockopt(toNative(s), SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#endif
  }
}

// Polls until socket is ready, timeout expires (if timeoutSec > 0), or cancelFlag becomes true.
// Returns true if ready, false if cancelled. Throws on timeout or poll error.
bool waitSocketReady(uintptr_t s, bool forWrite, double timeoutSec, const std::atomic<bool>* cancelFlag) {
  const auto deadline = std::chrono::steady_clock::now() +
    std::chrono::milliseconds(static_cast<int64_t>(std::min(timeoutSec, 3600.0) * 1000.0));
  while(true) {
    if(cancelFlag != NULL && cancelFlag->load(std::memory_order_acquire))
      return false;
    int sliceMs = 200;
    if(timeoutSec > 0.0) {
      auto remMs = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now()).count();
      if(remMs <= 0)
        throw StringError("Remote NN operation timed out");
      sliceMs = static_cast<int>(std::min<int64_t>(200, remMs));
    }
    int pr = pollOne(s, forWrite, sliceMs);
    if(pr > 0) return true;
    if(pr < 0) throw StringError("Remote NN poll failed: " + sockErrStr(lastSockErr()));
  }
}

void sendAll(uintptr_t s, const uint8_t* data, size_t len, double timeoutSec, const std::atomic<bool>* cancelFlag) {
  int flags = 0;
#if !defined(OS_IS_WINDOWS) && defined(MSG_NOSIGNAL)
  flags = MSG_NOSIGNAL;
#endif
  size_t sent = 0;
  while(sent < len) {
    if(cancelFlag != NULL) {
      if(!waitSocketReady(s, true, timeoutSec, cancelFlag))
        throw StringError("Remote NN send cancelled");
    }
    size_t chunk = std::min(len - sent, static_cast<size_t>(1u << 24));
#ifdef OS_IS_WINDOWS
    int n = ::send(toNative(s), reinterpret_cast<const char*>(data + sent), static_cast<int>(chunk), flags);
#else
    ssize_t n = ::send(toNative(s), data + sent, chunk, flags);
#endif
    if(n > 0) {
      sent += static_cast<size_t>(n);
    }
    else {
      const int err = lastSockErr();
      if(n < 0 && isEintr(err)) continue;
      throw StringError("Remote NN send failed: " + sockErrStr(err));
    }
  }
}

bool recvAll(uintptr_t s, uint8_t* data, size_t len, double timeoutSec, bool allowCleanEof, const std::atomic<bool>* cancelFlag) {
  size_t got = 0;
  while(got < len) {
    if(cancelFlag != NULL) {
      // Wait for first byte indefinitely when allowCleanEof && timeoutSec <= 0 (idle server wait).
      double waitSec = (got == 0 && allowCleanEof) ? timeoutSec : std::max(timeoutSec, 1.0);
      if(!waitSocketReady(s, false, waitSec, cancelFlag))
        return false;
    }
    size_t chunk = std::min(len - got, static_cast<size_t>(1u << 24));
#ifdef OS_IS_WINDOWS
    int n = ::recv(toNative(s), reinterpret_cast<char*>(data + got), static_cast<int>(chunk), 0);
#else
    ssize_t n = ::recv(toNative(s), data + got, chunk, 0);
#endif
    if(n > 0) {
      got += static_cast<size_t>(n);
    }
    else if(n == 0) {
      if(allowCleanEof && got == 0) return false;
      throw StringError("Remote NN peer closed connection");
    }
    else {
      const int err = lastSockErr();
      if(isEintr(err)) continue;
      throw StringError("Remote NN recv failed: " + sockErrStr(err));
    }
  }
  return true;
}

// Little-endian wire encoding helpers.
inline void putU8(vector<uint8_t>& b, uint8_t v) { b.push_back(v); }
inline void putU16(vector<uint8_t>& b, uint16_t v) {
  b.push_back(static_cast<uint8_t>(v & 0xFFu));
  b.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
}
inline void putU32(vector<uint8_t>& b, uint32_t v) {
  b.push_back(static_cast<uint8_t>(v & 0xFFu));
  b.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
  b.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
  b.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}
inline void setU32(vector<uint8_t>& b, size_t off, uint32_t v) {
  b[off + 0] = static_cast<uint8_t>(v & 0xFFu);
  b[off + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
  b[off + 2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
  b[off + 3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}
inline void putF32(vector<uint8_t>& b, float v) {
  uint32_t bits;
  std::memcpy(&bits, &v, 4);
  putU32(b, bits);
}

inline uint8_t getU8(const uint8_t* d, size_t len, size_t& p) {
  if(p + 1 > len) throw StringError("Remote NN truncated message");
  return d[p++];
}
inline uint16_t getU16(const uint8_t* d, size_t len, size_t& p) {
  if(p + 2 > len) throw StringError("Remote NN truncated message");
  uint16_t v = static_cast<uint16_t>(static_cast<uint16_t>(d[p]) | (static_cast<uint16_t>(d[p + 1]) << 8));
  p += 2;
  return v;
}
inline uint32_t getU32(const uint8_t* d, size_t len, size_t& p) {
  if(p + 4 > len) throw StringError("Remote NN truncated message");
  uint32_t v = static_cast<uint32_t>(d[p]) | (static_cast<uint32_t>(d[p + 1]) << 8) |
               (static_cast<uint32_t>(d[p + 2]) << 16) | (static_cast<uint32_t>(d[p + 3]) << 24);
  p += 4;
  return v;
}
inline float getF32(const uint8_t* d, size_t len, size_t& p) {
  uint32_t bits = getU32(d, len, p);
  float v;
  std::memcpy(&v, &bits, 4);
  return v;
}

void sendPreparedFrame(uintptr_t s, uint8_t frameType, vector<uint8_t>& buf, double timeoutSec, const std::atomic<bool>* cancelFlag) {
  size_t payloadLen = buf.size() - FRAME_HDR_BYTES;
  if(payloadLen > MAX_FRAME_BYTES)
    throw StringError("Remote NN frame exceeds maximum size");
  buf[0] = frameType;
  buf[1] = 0;
  setU32(buf, 2, static_cast<uint32_t>(payloadLen));
  sendAll(s, buf.data(), buf.size(), timeoutSec, cancelFlag);
}

void sendTextFrame(uintptr_t s, uint8_t frameType, const string& text, double timeoutSec, const std::atomic<bool>* cancelFlag) {
  vector<uint8_t> buf;
  buf.reserve(FRAME_HDR_BYTES + text.size());
  buf.resize(FRAME_HDR_BYTES, 0);
  buf.insert(buf.end(), text.begin(), text.end());
  sendPreparedFrame(s, frameType, buf, timeoutSec, cancelFlag);
}

bool recvFrame(
  uintptr_t s, uint8_t& frameTypeOut, vector<uint8_t>& payloadOut,
  size_t maxBytes, double headerTimeoutSec, double bodyTimeoutSec,
  bool allowCleanEof, const std::atomic<bool>* cancelFlag
) {
  uint8_t hdr[FRAME_HDR_BYTES];
  if(!recvAll(s, hdr, sizeof(hdr), headerTimeoutSec, allowCleanEof, cancelFlag))
    return false;
  frameTypeOut = hdr[0];
  size_t pos = 2;
  uint32_t len = getU32(hdr, sizeof(hdr), pos);
  if(len > maxBytes)
    throw StringError("Remote NN frame length out of range: " + Global::uint32ToString(len));
  payloadOut.resize(len);
  if(len > 0) {
    if(!recvAll(s, payloadOut.data(), len, bodyTimeoutSec, false, cancelFlag))
      throw StringError("Remote NN recv cancelled");
  }
  return true;
}

json serializeModelDesc(const ModelDesc& desc) {
  const ModelPostProcessParams& pp = desc.postProcessParams;
  return {
    {"name", desc.name},
    {"sha256", desc.sha256},
    {"modelVersion", desc.modelVersion},
    {"numInputChannels", desc.numInputChannels},
    {"numInputGlobalChannels", desc.numInputGlobalChannels},
    {"numInputMetaChannels", desc.numInputMetaChannels},
    {"numPolicyChannels", desc.numPolicyChannels},
    {"numValueChannels", desc.numValueChannels},
    {"numScoreValueChannels", desc.numScoreValueChannels},
    {"numOwnershipChannels", desc.numOwnershipChannels},
    {"metaEncoderVersion", desc.metaEncoderVersion},
    {"preferPassAliveUnderSuicideRules", desc.preferPassAliveUnderSuicideRules},
    {"preferExcludeTerritoryAdjacentToAtari", desc.preferExcludeTerritoryAdjacentToAtari},
    {"postProcessParams", {
      {"tdScoreMultiplier", pp.tdScoreMultiplier},
      {"scoreMeanMultiplier", pp.scoreMeanMultiplier},
      {"scoreStdevMultiplier", pp.scoreStdevMultiplier},
      {"leadMultiplier", pp.leadMultiplier},
      {"varianceTimeMultiplier", pp.varianceTimeMultiplier},
      {"shorttermValueErrorMultiplier", pp.shorttermValueErrorMultiplier},
      {"shorttermScoreErrorMultiplier", pp.shorttermScoreErrorMultiplier}
    }},
    {"archSummary", {
      {"trunkSpatialConvDepth", desc.getTrunkSpatialConvDepth()},
      {"numParameters", desc.getNumParameters()},
      {"hasAnyTransformerBlocks", desc.hasAnyTransformerBlocks()},
      {"hasAnyNestedBottleneckBlocks", desc.hasAnyNestedBottleneckBlocks()}
    }}
  };
}

ModelDesc parseModelDesc(const json& m) {
  ModelDesc d;
  d.name = m.at("name").get<string>();
  d.sha256 = m.at("sha256").get<string>();
  d.modelVersion = m.at("modelVersion").get<int>();
  d.numInputChannels = m.at("numInputChannels").get<int>();
  d.numInputGlobalChannels = m.at("numInputGlobalChannels").get<int>();
  d.numInputMetaChannels = m.at("numInputMetaChannels").get<int>();
  d.numPolicyChannels = m.at("numPolicyChannels").get<int>();
  d.numValueChannels = m.at("numValueChannels").get<int>();
  d.numScoreValueChannels = m.at("numScoreValueChannels").get<int>();
  d.numOwnershipChannels = m.at("numOwnershipChannels").get<int>();
  d.metaEncoderVersion = m.at("metaEncoderVersion").get<int>();
  d.preferPassAliveUnderSuicideRules = m.at("preferPassAliveUnderSuicideRules").get<bool>();
  d.preferExcludeTerritoryAdjacentToAtari = m.at("preferExcludeTerritoryAdjacentToAtari").get<bool>();

  if(d.numInputChannels != NNModelVersion::getNumSpatialFeatures(d.modelVersion) ||
     d.numInputGlobalChannels != NNModelVersion::getNumGlobalFeatures(d.modelVersion) ||
     d.numInputMetaChannels != NNModelVersion::getNumInputMetaChannels(d.metaEncoderVersion)) {
    throw StringError("Remote NN handshake returned inconsistent model feature counts");
  }

  const json& pp = m.at("postProcessParams");
  d.postProcessParams.tdScoreMultiplier = pp.at("tdScoreMultiplier").get<double>();
  d.postProcessParams.scoreMeanMultiplier = pp.at("scoreMeanMultiplier").get<double>();
  d.postProcessParams.scoreStdevMultiplier = pp.at("scoreStdevMultiplier").get<double>();
  d.postProcessParams.leadMultiplier = pp.at("leadMultiplier").get<double>();
  d.postProcessParams.varianceTimeMultiplier = pp.at("varianceTimeMultiplier").get<double>();
  d.postProcessParams.shorttermValueErrorMultiplier = pp.at("shorttermValueErrorMultiplier").get<double>();
  d.postProcessParams.shorttermScoreErrorMultiplier = pp.at("shorttermScoreErrorMultiplier").get<double>();
  d.postProcessParams.outputScaleMultiplier = 1.0f;  // Server normalizes wire logits to scale 1.0.

  for(double mult : {
    d.postProcessParams.tdScoreMultiplier, d.postProcessParams.scoreMeanMultiplier,
    d.postProcessParams.scoreStdevMultiplier, d.postProcessParams.leadMultiplier,
    d.postProcessParams.varianceTimeMultiplier, d.postProcessParams.shorttermValueErrorMultiplier,
    d.postProcessParams.shorttermScoreErrorMultiplier
  }) {
    if(!std::isfinite(mult) || mult <= 0.0)
      throw StringError("Remote NN handshake returned invalid postProcessParams multiplier");
  }

  const json& as = m.at("archSummary");
  d.archSummary.present = true;
  d.archSummary.trunkSpatialConvDepth = as.at("trunkSpatialConvDepth").get<double>();
  d.archSummary.numParameters = as.at("numParameters").get<int64_t>();
  d.archSummary.hasAnyTransformerBlocks = as.at("hasAnyTransformerBlocks").get<bool>();
  d.archSummary.hasAnyNestedBottleneckBlocks = as.at("hasAnyNestedBottleneckBlocks").get<bool>();
  return d;
}

uintptr_t connectTcp(const string& address, double timeoutSec, const std::atomic<bool>* cancelFlag) {
  initSockets();
  string host, port;
  RemoteNN::parseHostPort(address, host, port, false);

  struct addrinfo hints;
  std::memset(&hints, 0, sizeof(hints));
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;

  struct addrinfo* res = NULL;
  int gaiErr = getaddrinfo(host.c_str(), port.c_str(), &hints, &res);
  if(gaiErr != 0 || res == NULL)
    throw StringError("Could not resolve remote NN server '" + address + "': " + gaiErrStr(gaiErr));

  const auto totalDeadline = std::chrono::steady_clock::now() +
    std::chrono::milliseconds(static_cast<int64_t>(std::max(100.0, std::min(timeoutSec * 1000.0, 3600000.0))));
  string lastErr = "no reachable address";
  uintptr_t connected = kInvalidSock;

  for(struct addrinfo* ai = res; ai != NULL; ai = ai->ai_next) {
    if(cancelFlag != NULL && cancelFlag->load(std::memory_order_acquire)) {
      lastErr = "cancelled";
      break;
    }
    double remSec = std::chrono::duration<double>(totalDeadline - std::chrono::steady_clock::now()).count();
    if(remSec <= 0.0) {
      lastErr = "connection timed out";
      break;
    }

    uintptr_t s = fromNative(::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol));
    if(s == kInvalidSock) { lastErr = sockErrStr(lastSockErr()); continue; }
    if(!setNonBlocking(s, true)) { lastErr = sockErrStr(lastSockErr()); closeSock(s); continue; }

    int rc = ::connect(toNative(s), ai->ai_addr, static_cast<int>(ai->ai_addrlen));
    if(rc != 0) {
      int err = lastSockErr();
      if(!isInProgress(err)) { lastErr = sockErrStr(err); closeSock(s); continue; }
      try {
        if(!waitSocketReady(s, true, remSec, cancelFlag)) {
          lastErr = "cancelled";
          closeSock(s);
          break;
        }
      }
      catch(const std::exception& e) {
        lastErr = e.what();
        closeSock(s);
        continue;
      }
      int soErr = 0;
      socklen_t soLen = static_cast<socklen_t>(sizeof(soErr));
      if(getsockopt(toNative(s), SOL_SOCKET, SO_ERROR, reinterpret_cast<char*>(&soErr), &soLen) != 0 || soErr != 0) {
        lastErr = sockErrStr(soErr != 0 ? soErr : lastSockErr());
        closeSock(s);
        continue;
      }
    }

    if(!setNonBlocking(s, false)) { lastErr = sockErrStr(lastSockErr()); closeSock(s); continue; }
    configureSocket(s, timeoutSec);
    connected = s;
    break;
  }

  freeaddrinfo(res);
  if(connected == kInvalidSock)
    throw StringError("Failed to connect to remote NN server '" + address + "': " + lastErr);
  return connected;
}

string formatPeer(const struct sockaddr_storage& ss, socklen_t ssLen) {
  char host[NI_MAXHOST] = {0};
  char serv[NI_MAXSERV] = {0};
  if(getnameinfo(reinterpret_cast<const struct sockaddr*>(&ss), ssLen, host, sizeof(host), serv, sizeof(serv), NI_NUMERICHOST | NI_NUMERICSERV) == 0) {
    if(ss.ss_family == AF_INET6)
      return "[" + string(host) + "]:" + string(serv);
    return string(host) + ":" + string(serv);
  }
  return "unknown";
}

}  // namespace

// -----------------------------------------------------------------------------
// RemoteNN helpers
// -----------------------------------------------------------------------------

bool RemoteNN::isRemoteModelUrl(const string& modelFile) {
  return modelFile.size() >= 9 && modelFile.compare(0, 9, "remote://") == 0;
}

vector<string> RemoteNN::parseServerList(const string& spec) {
  string s = Global::trim(spec);
  if(isRemoteModelUrl(s))
    s = s.substr(9);

  auto isSep = [](char c) { return c == ',' || c == ';' || c == ' ' || c == '\t' || c == '\r' || c == '\n'; };
  vector<string> out;
  for(size_t i = 0; i < s.size(); ) {
    while(i < s.size() && isSep(s[i])) i++;
    size_t start = i;
    while(i < s.size() && !isSep(s[i])) i++;
    if(i > start) {
      string entry = s.substr(start, i - start);
      if(isRemoteModelUrl(entry))
        entry = entry.substr(9);
      string host, port;
      parseHostPort(entry, host, port, false);
      out.push_back(entry);
    }
  }
  if(out.empty())
    throw StringError("Remote NN server list is empty: '" + spec + "'");
  return out;
}

void RemoteNN::parseHostPort(const string& addr, string& hostOut, string& portOut, bool allowEmptyHost) {
  string t = Global::trim(addr);
  if(t.empty())
    throw StringError("Empty host:port address");

  if(t[0] == '[') {
    size_t rb = t.find(']');
    if(rb == string::npos || rb + 2 > t.size() || t[rb + 1] != ':')
      throw StringError("Invalid bracketed IPv6 address: '" + addr + "'");
    hostOut = t.substr(1, rb - 1);
    portOut = t.substr(rb + 2);
  }
  else {
    size_t colon = t.rfind(':');
    if(colon == string::npos)
      throw StringError("Missing ':port' in address: '" + addr + "'");
    if(t.find(':') != colon)
      throw StringError("IPv6 address must be bracketed as [addr]:port: '" + addr + "'");
    hostOut = t.substr(0, colon);
    portOut = t.substr(colon + 1);
  }

  if(hostOut.empty() && !allowEmptyHost)
    throw StringError("Missing host in address: '" + addr + "'");
  int portNum = -1;
  if(portOut.empty() || !Global::tryStringToInt(portOut, portNum) || portNum < 0 || portNum > 65535 || (!allowEmptyHost && portNum == 0))
    throw StringError("Invalid port in address: '" + addr + "'");
}

void RemoteNN::packSpatialRow(
  const float* src, int numChannels, int xLen, int yLen, bool srcUseNHWC,
  vector<uint8_t>& outBuf, bool& isBitpackedOut
) {
  const int area = xLen * yLen;
  const size_t total = static_cast<size_t>(numChannels) * static_cast<size_t>(area);
  const size_t start = outBuf.size();
  outBuf.resize(start + (total + 7) / 8, 0);
  uint8_t* dst = outBuf.data() + start;

  bool allBinary = true;
  size_t bitIdx = 0;
  for(int c = 0; c < numChannels && allBinary; c++) {
    for(int pos = 0; pos < area; pos++) {
      float v = srcUseNHWC ? src[pos * numChannels + c] : src[c * area + pos];
      if(v == 1.0f)
        dst[bitIdx >> 3] |= static_cast<uint8_t>(1u << (bitIdx & 7));
      else if(v != 0.0f) {
        allBinary = false;
        break;
      }
      bitIdx++;
    }
  }

  if(allBinary) {
    isBitpackedOut = true;
    return;
  }

  isBitpackedOut = false;
  outBuf.resize(start);
  outBuf.reserve(start + total * sizeof(float));
  for(int c = 0; c < numChannels; c++)
    for(int pos = 0; pos < area; pos++)
      putF32(outBuf, srcUseNHWC ? src[pos * numChannels + c] : src[c * area + pos]);
}

void RemoteNN::unpackSpatialRow(
  const uint8_t* src, size_t srcLen, bool isBitpacked,
  int numChannels, int srcXLen, int srcYLen,
  float* dst, int dstXLen, int dstYLen, bool dstUseNHWC
) {
  const int dstArea = dstXLen * dstYLen;
  const size_t totalSrc = static_cast<size_t>(numChannels) * static_cast<size_t>(srcXLen) * static_cast<size_t>(srcYLen);
  if(srcXLen != dstXLen || srcYLen != dstYLen)
    std::fill(dst, dst + static_cast<size_t>(numChannels) * static_cast<size_t>(dstArea), 0.0f);

  const size_t expected = isBitpacked ? ((totalSrc + 7) / 8) : (totalSrc * sizeof(float));
  if(srcLen != expected)
    throw StringError("Remote NN spatial payload size mismatch");

  size_t idx = 0;
  size_t bytePos = 0;
  for(int c = 0; c < numChannels; c++) {
    for(int y = 0; y < srcYLen; y++) {
      for(int x = 0; x < srcXLen; x++) {
        float v = isBitpacked
          ? (((src[idx >> 3] >> (idx & 7)) & 1u) ? 1.0f : 0.0f)
          : getF32(src, srcLen, bytePos);
        int dstPos = y * dstXLen + x;
        dst[dstUseNHWC ? (dstPos * numChannels + c) : (c * dstArea + dstPos)] = v;
        idx++;
      }
    }
  }
}

// -----------------------------------------------------------------------------
// RemoteNNClient
// -----------------------------------------------------------------------------

RemoteNNClient::RemoteNNClient(const string& addr, double timeoutSec, const std::atomic<bool>* cancel)
  : address(addr), timeoutSeconds(timeoutSec), cancelFlag(cancel), sock(INVALID_SOCK), sendBuf(), recvBuf()
{}

RemoteNNClient::~RemoteNNClient() {
  close();
}

void RemoteNNClient::close() {
  if(sock != INVALID_SOCK) {
    closeSock(sock);
    sock = INVALID_SOCK;
  }
}

RemoteNNServerInfo RemoteNNClient::connectAndHandshake(
  int nnXLen, int nnYLen, bool requireExactNNLen, const string& expectedSha256
) {
  close();
  sock = connectTcp(address, timeoutSeconds, cancelFlag);
  try {
    sendAll(sock, reinterpret_cast<const uint8_t*>(WIRE_MAGIC), 4, timeoutSeconds, cancelFlag);
    json req = {
      {"protocol", RemoteNN::PROTOCOL_VERSION},
      {"nnXLen", nnXLen},
      {"nnYLen", nnYLen},
      {"requireExactNNLen", requireExactNNLen},
      {"expectedSha256", expectedSha256}
    };
    sendTextFrame(sock, FRAME_HANDSHAKE, req.dump(), timeoutSeconds, cancelFlag);

    uint8_t respType = 0;
    if(!recvFrame(sock, respType, recvBuf, MAX_HANDSHAKE_BYTES, timeoutSeconds, timeoutSeconds, false, cancelFlag))
      throw StringError("Remote NN handshake cancelled");
    if(respType != FRAME_HANDSHAKE)
      throw StringError("Remote NN server '" + address + "' returned unexpected handshake frame");
    json resp = json::parse(recvBuf.begin(), recvBuf.end());
    if(!resp.value("ok", false))
      throw StringError("Remote NN server '" + address + "' rejected handshake: " + resp.value("error", string("unknown")));
    if(resp.at("protocol").get<int>() != RemoteNN::PROTOCOL_VERSION)
      throw StringError("Remote NN server '" + address + "' protocol mismatch");

    RemoteNNServerInfo info;
    info.modelDesc = parseModelDesc(resp.at("model"));
    info.nnXLen = resp.at("nnXLen").get<int>();
    info.nnYLen = resp.at("nnYLen").get<int>();
    info.requireExactNNLen = resp.at("requireExactNNLen").get<bool>();
    info.maxBatchSize = resp.at("maxBatchSize").get<int>();
    info.numGpus = std::max(1, resp.at("numGpus").get<int>());
    info.numServerThreads = std::max(1, resp.at("numServerThreads").get<int>());
    info.usingFP16 = resp.at("usingFP16").get<bool>();

    if(!expectedSha256.empty() && info.modelDesc.sha256 != expectedSha256)
      throw StringError("Remote NN server '" + address + "' sha256 mismatch: expected " + expectedSha256 + ", got " + info.modelDesc.sha256);
    if(nnXLen > info.nnXLen || nnYLen > info.nnYLen)
      throw StringError("Remote NN server '" + address + "' buffer size too small");
    if(info.requireExactNNLen && (!requireExactNNLen || nnXLen != info.nnXLen || nnYLen != info.nnYLen))
      throw StringError(
        "Remote NN server '" + address + "' requires requireMaxBoardSize=true for exact board size " +
        Global::intToString(info.nnXLen) + "x" + Global::intToString(info.nnYLen)
      );
    if(info.maxBatchSize <= 0)
      throw StringError("Remote NN server '" + address + "' reported invalid maxBatchSize");
    return info;
  }
  catch(...) {
    close();
    throw;
  }
}

void RemoteNNClient::evalBatch(
  int numRows, int clientXLen, int clientYLen, bool clientUseNHWC,
  int numSpatialChannels, int numGlobalChannels, int numMetaChannels,
  float outputRescale,
  NNResultBuf* const* inputBufs,
  vector<NNOutput*>& outputs
) {
  if(sock == INVALID_SOCK)
    throw StringError("Remote NN client is not connected");
  testAssert(numRows > 0 && static_cast<int>(outputs.size()) == numRows);

  const int clientArea = clientXLen * clientYLen;
  const int clientPolicySize = NNPos::getPolicySize(clientXLen, clientYLen);

  sendBuf.clear();
  sendBuf.resize(FRAME_HDR_BYTES, 0);
  putU32(sendBuf, static_cast<uint32_t>(numRows));
  putU16(sendBuf, static_cast<uint16_t>(clientXLen));
  putU16(sendBuf, static_cast<uint16_t>(clientYLen));

  for(int row = 0; row < numRows; row++) {
    const NNResultBuf* buf = inputBufs[row];
    uint8_t flags = (buf->includeOwnerMap ? ROW_FLAG_OWNERMAP : 0) |
                    ((buf->hasRowMeta && numMetaChannels > 0) ? ROW_FLAG_HAS_META : 0);
    putU8(sendBuf, static_cast<uint8_t>(buf->symmetry));
    size_t flagsOff = sendBuf.size();
    putU8(sendBuf, flags);
    putF32(sendBuf, static_cast<float>(buf->policyOptimism));

    bool isBitpacked = false;
    RemoteNN::packSpatialRow(buf->rowSpatialBuf.data(), numSpatialChannels, clientXLen, clientYLen, clientUseNHWC, sendBuf, isBitpacked);
    if(isBitpacked)
      sendBuf[flagsOff] |= ROW_FLAG_BITPACKED;

    for(int g = 0; g < numGlobalChannels; g++)
      putF32(sendBuf, buf->rowGlobalBuf[static_cast<size_t>(g)]);
    if(flags & ROW_FLAG_HAS_META)
      for(int m = 0; m < numMetaChannels; m++)
        putF32(sendBuf, buf->rowMetaBuf[static_cast<size_t>(m)]);
  }

  sendPreparedFrame(sock, FRAME_EVAL_REQ, sendBuf, timeoutSeconds, cancelFlag);

  uint8_t respType = 0;
  if(!recvFrame(sock, respType, recvBuf, MAX_FRAME_BYTES, timeoutSeconds, timeoutSeconds, false, cancelFlag))
    throw StringError("Remote NN eval cancelled");
  if(respType == FRAME_ERROR)
    throw StringError("Remote NN server error: " + string(reinterpret_cast<const char*>(recvBuf.data()), recvBuf.size()));
  if(respType != FRAME_EVAL_RESP)
    throw StringError("Remote NN unexpected response frame type");

  const bool doScale = (outputRescale != 1.0f);
  const uint8_t* data = recvBuf.data();
  const size_t respLen = recvBuf.size();
  size_t pos = 0;
  for(int row = 0; row < numRows; row++) {
    NNOutput* out = outputs[static_cast<size_t>(row)];
    for(auto field : kScalarFields) {
      float v = getF32(data, respLen, pos);
      out->*field = doScale ? (v * outputRescale) : v;
    }
    for(int i = 0; i < clientPolicySize; i++) {
      float v = getF32(data, respLen, pos);
      out->policyProbs[i] = doScale ? (v * outputRescale) : v;
    }
    if(inputBufs[row]->includeOwnerMap) {
      testAssert(out->whiteOwnerMap != NULL);
      for(int i = 0; i < clientArea; i++) {
        float v = getF32(data, respLen, pos);
        out->whiteOwnerMap[i] = doScale ? (v * outputRescale) : v;
      }
    }
  }
  if(pos != respLen)
    throw StringError("Remote NN response has trailing bytes");
}

// -----------------------------------------------------------------------------
// RemoteNNServer
// -----------------------------------------------------------------------------

RemoteNNServer::RemoteNNServer(NNEvaluator* eval, const string& listenAddress, Logger* lg, double clientTimeoutSec)
  : nnEval(eval), listenAddr(listenAddress), logger(lg), clientTimeoutSeconds(clientTimeoutSec),
    listenSock(INVALID_SOCK), boundPort(0), stopRequested(false), connMutex(), activeClientSocks(), workers()
{
  testAssert(nnEval != NULL);
}

RemoteNNServer::~RemoteNNServer() {
  stop();
  for(WorkerEntry& w : workers)
    if(w.thread.joinable()) w.thread.join();
  workers.clear();
  std::lock_guard<std::mutex> lock(connMutex);
  closeSock(listenSock);
  listenSock = INVALID_SOCK;
}

void RemoteNNServer::start() {
  initSockets();
  string host, port;
  RemoteNN::parseHostPort(listenAddr, host, port, true);

  struct addrinfo hints;
  std::memset(&hints, 0, sizeof(hints));
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  hints.ai_flags = AI_PASSIVE;

  struct addrinfo* res = NULL;
  int gaiErr = getaddrinfo(host.empty() ? NULL : host.c_str(), port.c_str(), &hints, &res);
  if(gaiErr != 0 || res == NULL)
    throw StringError("Could not resolve listen address '" + listenAddr + "': " + gaiErrStr(gaiErr));

  // For wildcard binds (":port"), try IPv6 dual-stack first so both IPv4 and IPv6 clients connect.
  vector<struct addrinfo*> candidates;
  for(struct addrinfo* ai = res; ai != NULL; ai = ai->ai_next)
    candidates.push_back(ai);
  if(host.empty()) {
    std::stable_sort(candidates.begin(), candidates.end(), [](const struct addrinfo* a, const struct addrinfo* b) {
      return (a->ai_family == AF_INET6) && (b->ai_family != AF_INET6);
    });
  }

  uintptr_t s = INVALID_SOCK;
  string lastErr = "no bindable address";
  const bool wantDualStack = host.empty() || host == "::";
  for(struct addrinfo* ai : candidates) {
    uintptr_t cand = fromNative(::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol));
    if(cand == INVALID_SOCK) { lastErr = sockErrStr(lastSockErr()); continue; }
    int one = 1;
    (void)setsockopt(toNative(cand), SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&one), sizeof(one));
    if(ai->ai_family == AF_INET6 && wantDualStack) {
      int zero = 0;
      (void)setsockopt(toNative(cand), IPPROTO_IPV6, IPV6_V6ONLY, reinterpret_cast<const char*>(&zero), sizeof(zero));
    }
    if(::bind(toNative(cand), ai->ai_addr, static_cast<int>(ai->ai_addrlen)) != 0 || ::listen(toNative(cand), 128) != 0) {
      lastErr = sockErrStr(lastSockErr());
      closeSock(cand);
      continue;
    }
    s = cand;
    break;
  }
  freeaddrinfo(res);
  if(s == INVALID_SOCK)
    throw StringError("Failed to bind/listen on '" + listenAddr + "': " + lastErr);

  struct sockaddr_storage bound;
  socklen_t boundLen = static_cast<socklen_t>(sizeof(bound));
  if(getsockname(toNative(s), reinterpret_cast<struct sockaddr*>(&bound), &boundLen) == 0) {
    if(bound.ss_family == AF_INET)
      boundPort = ntohs(reinterpret_cast<const struct sockaddr_in*>(&bound)->sin_port);
    else if(bound.ss_family == AF_INET6)
      boundPort = ntohs(reinterpret_cast<const struct sockaddr_in6*>(&bound)->sin6_port);
  }
  std::lock_guard<std::mutex> lock(connMutex);
  listenSock = s;
}

void RemoteNNServer::stop() {
  stopRequested.store(true, std::memory_order_release);
  std::lock_guard<std::mutex> lock(connMutex);
  shutdownSock(listenSock);
  for(uintptr_t cs : activeClientSocks)
    shutdownSock(cs);
}

void RemoteNNServer::reapFinishedWorkers() {
  for(size_t i = 0; i < workers.size(); ) {
    if(workers[i].done->load(std::memory_order_acquire)) {
      if(workers[i].thread.joinable()) workers[i].thread.join();
      workers.erase(workers.begin() + static_cast<ptrdiff_t>(i));
    }
    else {
      i++;
    }
  }
}

void RemoteNNServer::serve(volatile std::sig_atomic_t* stopSignal) {
  if(listenSock == INVALID_SOCK)
    start();

  while(!stopRequested.load(std::memory_order_acquire)) {
    if(stopSignal != NULL && *stopSignal != 0) { stop(); break; }
    int pr = pollOne(listenSock, false, 100);
    if(pr == 0) {
      reapFinishedWorkers();
      continue;
    }
    if(pr < 0) {
      if(!stopRequested.load(std::memory_order_acquire) && logger != NULL)
        logger->write("RemoteNNServer poll error: " + sockErrStr(lastSockErr()));
      break;
    }

    struct sockaddr_storage peerAddr;
    socklen_t peerLen = static_cast<socklen_t>(sizeof(peerAddr));
    uintptr_t cs = fromNative(::accept(toNative(listenSock), reinterpret_cast<struct sockaddr*>(&peerAddr), &peerLen));
    if(cs == INVALID_SOCK) {
      if(stopRequested.load(std::memory_order_acquire) || (stopSignal != NULL && *stopSignal != 0))
        break;
      const int err = lastSockErr();
      if(!isEintr(err) && logger != NULL)
        logger->write("RemoteNNServer accept error: " + sockErrStr(err));
      continue;
    }

    configureSocket(cs, clientTimeoutSeconds);
    string peerDesc = formatPeer(peerAddr, peerLen);
    reapFinishedWorkers();
    {
      std::lock_guard<std::mutex> lock(connMutex);
      activeClientSocks.insert(cs);
    }
    auto doneFlag = std::make_shared<std::atomic<bool>>(false);
    std::thread thr([this, cs, peerDesc, doneFlag]() {
      try {
        handleClient(cs, peerDesc);
      }
      catch(const std::exception& e) {
        if(logger != NULL && !stopRequested.load(std::memory_order_acquire))
          logger->write("RemoteNNServer client " + peerDesc + " error: " + e.what());
      }
      catch(...) {
        if(logger != NULL && !stopRequested.load(std::memory_order_acquire))
          logger->write("RemoteNNServer client " + peerDesc + " unknown error");
      }
      {
        std::lock_guard<std::mutex> lock(connMutex);
        activeClientSocks.erase(cs);
      }
      closeSock(cs);
      doneFlag->store(true, std::memory_order_release);
    });
    workers.push_back(WorkerEntry{std::move(thr), doneFlag});
  }

  stop();
  for(WorkerEntry& w : workers)
    if(w.thread.joinable()) w.thread.join();
  workers.clear();
  std::lock_guard<std::mutex> lock(connMutex);
  closeSock(listenSock);
  listenSock = INVALID_SOCK;
}

void RemoteNNServer::handleClient(uintptr_t clientSock, string peerDesc) {
  const ModelDesc* desc = nnEval->getModelDesc();
  testAssert(desc != NULL);
  const int serverXLen = nnEval->getNNXLen();
  const int serverYLen = nnEval->getNNYLen();
  const bool serverExact = nnEval->getRequireExactNNLen();
  const bool serverUseNHWC = nnEval->getInputsUseNHWC();
  const int numSpatialCh = desc->numInputChannels;
  const int numGlobalCh = desc->numInputGlobalChannels;
  const int numMetaCh = desc->numInputMetaChannels;
  const float serverScale = nnEval->getPostProcessParams().outputScaleMultiplier;
  const bool doScale = (serverScale != 1.0f);
  const uint32_t maxAllowedRows = static_cast<uint32_t>(
    std::max(1024, nnEval->getMaxBatchSize() * std::max(1, nnEval->getNumServerThreads()) * 2)
  );

  uint8_t magic[4];
  if(!recvAll(clientSock, magic, 4, clientTimeoutSeconds, false, &stopRequested))
    return;
  if(std::memcmp(magic, WIRE_MAGIC, 4) != 0)
    throw StringError("protocol magic mismatch");

  uint8_t hsType = 0;
  vector<uint8_t> reqBuf;
  if(!recvFrame(clientSock, hsType, reqBuf, MAX_HANDSHAKE_BYTES, clientTimeoutSeconds, clientTimeoutSeconds, false, &stopRequested))
    return;
  if(hsType != FRAME_HANDSHAKE)
    throw StringError("expected handshake frame");

  json req = json::parse(reqBuf.begin(), reqBuf.end());
  int clientProto = req.value("protocol", -1);
  int reqX = req.value("nnXLen", -1);
  int reqY = req.value("nnYLen", -1);
  bool reqExact = req.value("requireExactNNLen", false);
  string expectedSha = req.value("expectedSha256", string());

  string reject;
  if(clientProto != RemoteNN::PROTOCOL_VERSION)
    reject = "protocol version mismatch";
  else if(reqX < 2 || reqY < 2 || reqX > serverXLen || reqY > serverYLen)
    reject = "requested board size exceeds server buffer " + Global::intToString(serverXLen) + "x" + Global::intToString(serverYLen);
  else if(serverExact && (!reqExact || reqX != serverXLen || reqY != serverYLen))
    reject = "server requires requireMaxBoardSize=true for exact board size " +
             Global::intToString(serverXLen) + "x" + Global::intToString(serverYLen);
  else if(!expectedSha.empty() && expectedSha != desc->sha256)
    reject = "model sha256 mismatch: server=" + desc->sha256 + " expected=" + expectedSha;

  if(!reject.empty()) {
    sendTextFrame(clientSock, FRAME_HANDSHAKE, json({{"ok", false}, {"error", reject}}).dump(), clientTimeoutSeconds, &stopRequested);
    if(logger != NULL)
      logger->write("RemoteNNServer rejected " + peerDesc + ": " + reject);
    return;
  }

  json resp = {
    {"ok", true},
    {"protocol", RemoteNN::PROTOCOL_VERSION},
    {"model", serializeModelDesc(*desc)},
    {"nnXLen", serverXLen},
    {"nnYLen", serverYLen},
    {"requireExactNNLen", serverExact},
    {"maxBatchSize", nnEval->getMaxBatchSize()},
    {"numGpus", nnEval->getNumGpus()},
    {"numServerThreads", nnEval->getNumServerThreads()},
    {"usingFP16", nnEval->isAnyThreadUsingFP16()}
  };
  sendTextFrame(clientSock, FRAME_HANDSHAKE, resp.dump(), clientTimeoutSeconds, &stopRequested);
  if(logger != NULL)
    logger->write("RemoteNNServer connected " + peerDesc + " (buffer " + Global::intToString(reqX) + "x" + Global::intToString(reqY) + ")");

  vector<uint8_t> sendBuf;
  vector<std::unique_ptr<NNResultBuf>> ownedBufs;
  vector<NNResultBuf*> batchPtrs;
  const size_t serverSpatialLen = static_cast<size_t>(numSpatialCh) * static_cast<size_t>(serverXLen) * static_cast<size_t>(serverYLen);
  uint64_t batchesServed = 0;
  uint64_t rowsServed = 0;

  while(!stopRequested.load(std::memory_order_acquire)) {
    uint8_t frameType = 0;
    // Wait indefinitely between eval frames (0.0 header timeout) while polling stopRequested every 200ms,
    // so idle GTP/analysis clients are never dropped and Ctrl+C stops promptly on all platforms.
    if(!recvFrame(clientSock, frameType, reqBuf, MAX_FRAME_BYTES, 0.0, clientTimeoutSeconds, true, &stopRequested))
      break;
    if(frameType != FRAME_EVAL_REQ) {
      try { sendTextFrame(clientSock, FRAME_ERROR, "unsupported frame type", clientTimeoutSeconds, &stopRequested); }
      catch(...) {}
      break;
    }

    int numRows = 0;
    try {
      const uint8_t* data = reqBuf.data();
      const size_t payloadLen = reqBuf.size();
      size_t pos = 0;
      uint32_t numRowsU32 = getU32(data, payloadLen, pos);
      int clientXLen = static_cast<int>(getU16(data, payloadLen, pos));
      int clientYLen = static_cast<int>(getU16(data, payloadLen, pos));
      if(numRowsU32 == 0 || numRowsU32 > maxAllowedRows)
        throw StringError("invalid numRows: " + Global::uint32ToString(numRowsU32));
      if(clientXLen < 2 || clientYLen < 2 || clientXLen > serverXLen || clientYLen > serverYLen)
        throw StringError("invalid client board dimensions");
      if(serverExact && (clientXLen != serverXLen || clientYLen != serverYLen))
        throw StringError("client board dimensions do not match requireExactNNLen");

      numRows = static_cast<int>(numRowsU32);
      const size_t clientSpatialElts = static_cast<size_t>(numSpatialCh) * static_cast<size_t>(clientXLen) * static_cast<size_t>(clientYLen);

      while(static_cast<int>(ownedBufs.size()) < numRows) {
        auto b = std::make_unique<NNResultBuf>();
        b->rowSpatialBuf.resize(serverSpatialLen);
        b->rowGlobalBuf.resize(static_cast<size_t>(numGlobalCh));
        b->rowMetaBuf.resize(static_cast<size_t>(numMetaCh));
        ownedBufs.push_back(std::move(b));
      }

      batchPtrs.clear();
      batchPtrs.reserve(static_cast<size_t>(numRows));
      for(int row = 0; row < numRows; row++) {
        NNResultBuf* buf = ownedBufs[static_cast<size_t>(row)].get();
        uint8_t symmetry = getU8(data, payloadLen, pos);
        uint8_t rowFlags = getU8(data, payloadLen, pos);
        float policyOptimism = getF32(data, payloadLen, pos);
        if(symmetry >= SymmetryHelpers::NUM_SYMMETRIES)
          throw StringError("invalid symmetry index");

        bool includeOwnerMap = (rowFlags & ROW_FLAG_OWNERMAP) != 0;
        bool hasMeta = (rowFlags & ROW_FLAG_HAS_META) != 0;
        bool isBitpacked = (rowFlags & ROW_FLAG_BITPACKED) != 0;
        if(hasMeta != (numMetaCh > 0))
          throw StringError("metadata presence mismatch");

        size_t spatialBytes = isBitpacked ? ((clientSpatialElts + 7) / 8) : (clientSpatialElts * sizeof(float));
        if(pos + spatialBytes > payloadLen)
          throw StringError("truncated spatial payload");

        RemoteNN::unpackSpatialRow(
          data + pos, spatialBytes, isBitpacked,
          numSpatialCh, clientXLen, clientYLen,
          buf->rowSpatialBuf.data(), serverXLen, serverYLen, serverUseNHWC
        );
        pos += spatialBytes;

        for(int g = 0; g < numGlobalCh; g++)
          buf->rowGlobalBuf[static_cast<size_t>(g)] = getF32(data, payloadLen, pos);
        buf->hasRowMeta = hasMeta;
        if(hasMeta)
          for(int m = 0; m < numMetaCh; m++)
            buf->rowMetaBuf[static_cast<size_t>(m)] = getF32(data, payloadLen, pos);

        buf->symmetry = static_cast<int>(symmetry);
        buf->policyOptimism = static_cast<double>(policyOptimism);
        buf->includeOwnerMap = includeOwnerMap;
        buf->boardXSizeForServer = clientXLen;
        buf->boardYSizeForServer = clientYLen;
        batchPtrs.push_back(buf);
      }
      if(pos != payloadLen)
        throw StringError("trailing bytes in eval request");

      nnEval->evaluateRawBatch(batchPtrs);

      sendBuf.clear();
      sendBuf.resize(FRAME_HDR_BYTES, 0);
      const int serverPassPos = serverXLen * serverYLen;
      auto emit = [&](float v) { putF32(sendBuf, doScale ? (v * serverScale) : v); };

      for(int row = 0; row < numRows; row++) {
        const NNResultBuf* buf = batchPtrs[static_cast<size_t>(row)];
        const NNOutput* out = buf->result.get();
        testAssert(out != NULL);

        for(auto field : kScalarFields)
          emit(out->*field);

        for(int y = 0; y < clientYLen; y++)
          for(int x = 0; x < clientXLen; x++)
            emit(out->policyProbs[y * serverXLen + x]);
        emit(out->policyProbs[serverPassPos]);

        if(buf->includeOwnerMap) {
          testAssert(out->whiteOwnerMap != NULL);
          for(int y = 0; y < clientYLen; y++)
            for(int x = 0; x < clientXLen; x++)
              emit(out->whiteOwnerMap[y * serverXLen + x]);
        }
      }
    }
    catch(const std::exception& e) {
      if(!stopRequested.load(std::memory_order_acquire)) {
        try { sendTextFrame(clientSock, FRAME_ERROR, e.what(), clientTimeoutSeconds, &stopRequested); }
        catch(...) {}
      }
      throw;
    }

    // Send response outside try/catch so a client disconnect never attempts a second FRAME_ERROR send.
    sendPreparedFrame(clientSock, FRAME_EVAL_RESP, sendBuf, clientTimeoutSeconds, &stopRequested);
    batchesServed++;
    rowsServed += static_cast<uint64_t>(numRows);
  }

  if(logger != NULL) {
    logger->write(
      "RemoteNNServer disconnected " + peerDesc + " (served " +
      Global::uint64ToString(rowsServed) + " rows in " +
      Global::uint64ToString(batchesServed) + " batches)"
    );
  }
}
