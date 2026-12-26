// Native C++17 PJRT backend (Linux, Cloud TPU / XLA) implementing NeuralNet::*.
//
// Architecture overview:
//   - PjrtGlobalRuntime : Immortal singleton owning the dlopen'd PJRT plugin, PJRT_Client,
//                         addressable devices, process-wide single-flight compile table, and
//                         in-memory LRU + atomic on-disk executable cache.
//   - Compile options   : Encodes minimal portable xla::CompileOptionsProto wire bytes from
//                         plaintext flag names with 3-tier fallback (tuned -> 8B -> 6B).
//   - ComputeContext    : Owns per-(device, batchSize, exact) DeviceProgram single-flight
//                         compilation (OnnxModelBuilder -> convertOnnxToStableHloText -> PJRT).
//   - Execution hotpath : Lock-free per-handle getOutput using copy-row-0 padding, explicit
//                         Tiled row-major D2H transfers, reverse-order RAII guards, and
//                         bit-level host non-finite sentinel with lazy fallback.

#ifdef USE_PJRT_BACKEND

#include "../neuralnet/nninterface.h"

#include <dlfcn.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <list>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "onnx.pb.h"

#include "../core/config_parser.h"
#include "../core/global.h"
#include "../core/logger.h"
#include "../core/sha2.h"
#include "../dataio/homedata.h"
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 13
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wchanges-meaning"
#endif
#include <pjrt_c_api.h>
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 13
#pragma GCC diagnostic pop
#endif
#include "../neuralnet/desc.h"
#include "../neuralnet/modelversion.h"
#include "../neuralnet/nneval.h"
#include "../neuralnet/nninputs.h"
#include "../neuralnet/onnx2stablehlo_text.h"
#include "../neuralnet/pjrt_mosaic_tf3.h"
#include "../neuralnet/onnxmodelbuilder.h"
#include "../neuralnet/sgfmetadata.h"

using namespace std;

namespace {

// Minimal pre-encoded xla::CompileOptionsProto wire bytes so KataGo avoids depending on XLA's
// proto schemas at build time:
//   0x1a 0x04 : field 3 (executable_build_options), length-delimited, 4 bytes:
//     0x20 0x01 : field 4 (num_replicas) = 1
//     0x28 0x01 : field 5 (num_partitions) = 1
//   0x20 0x01 : field 4 (compile_portable_executable) = true
constexpr uint8_t kPortableCompileOpts[8] = {0x1a, 0x04, 0x20, 0x01, 0x28, 0x01, 0x20, 0x01};
constexpr const char* kCacheKeyPrefix = "pjrt_v1\nopt=1a04200128012001\n";
// Non-portable fallback (6B): executable_build_options { num_replicas=1, num_partitions=1 }
constexpr uint8_t kNonPortableCompileOpts[6] = {0x1a, 0x04, 0x20, 0x01, 0x28, 0x01};

// Append a base-128 protobuf varint.
void appendProtoVarint(string& out, size_t val) {
  do {
    uint8_t byte = static_cast<uint8_t>(val & 0x7Fu);
    val >>= 7;
    if(val != 0) byte |= 0x80u;
    out.push_back(static_cast<char>(byte));
  } while(val != 0);
}

// Encode portable xla::CompileOptionsProto with boolean-true field 7 (env_option_overrides)
// entries: tag 0x3a -> map entry { field 1 (key, 0x0a) = flag, field 2 (0x12) = { bool_field(0x10)=1 } }.
string encodePortableCompileOpts(const vector<string>& trueBoolFlags) {
  string out(reinterpret_cast<const char*>(kPortableCompileOpts), sizeof(kPortableCompileOpts));
  for(const string& flag : trueBoolFlags) {
    string entry;
    entry.push_back(static_cast<char>(0x0a));
    appendProtoVarint(entry, flag.size());
    entry.append(flag);
    entry.append("\x12\x02\x10\x01", 4);
    out.push_back(static_cast<char>(0x3a));
    appendProtoVarint(out, entry.size());
    out.append(entry);
  }
  return out;
}

#define PJRT_HAS_FN(apiPtr, fieldName) \
  (((apiPtr) != nullptr) && \
   ((apiPtr)->struct_size >= offsetof(PJRT_Api, fieldName) + sizeof((apiPtr)->fieldName)) && \
   ((apiPtr)->fieldName != nullptr))

constexpr size_t kMaxInMemoryLru = 8;
// Cap on-disk serialized executables (~150 MB each for large transformers -> <= ~2.5 GB).
constexpr size_t kMaxDiskCacheEntries = 16;

string getEnvStr(const char* key) {
  const char* v = std::getenv(key);
  return v ? string(v) : string();
}

string resolvePluginPath(ConfigParser* cfg) {
  if(cfg != nullptr && cfg->contains("pjrtPluginPath")) {
    string p = Global::trim(cfg->getString("pjrtPluginPath"));
    if(!p.empty()) return p;
  }
  for(const char* k : {"KATAGO_PJRT_PLUGIN", "PJRT_PLUGIN_PATH"}) {
    string p = Global::trim(getEnvStr(k));
    if(!p.empty()) return p;
  }
  namespace fs = std::filesystem;
  std::error_code ec;
  auto scanPyRoot = [&](const fs::path& libRoot) -> string {
    if(!fs::is_directory(libRoot, ec)) return string();
    vector<pair<int, string>> pyLibs;
    for(const auto& ent : fs::directory_iterator(libRoot, ec)) {
      const string fn = ent.path().filename().string();
      if(fn.rfind("python3", 0) != 0) continue;
      int minorVer = -1;
      const size_t dot = fn.find('.');
      if(dot != string::npos && dot + 1 < fn.size()) {
        try { minorVer = std::stoi(fn.substr(dot + 1)); } catch(...) { minorVer = -1; }
      }
      for(const char* pkgDir : {"site-packages", "dist-packages"}) {
        fs::path cand = ent.path() / pkgDir / "libtpu" / "libtpu.so";
        if(fs::exists(cand, ec)) pyLibs.emplace_back(minorVer, cand.string());
      }
    }
    sort(pyLibs.begin(), pyLibs.end(), [](const auto& a, const auto& b) {
      if(a.first != b.first) return a.first > b.first;
      return a.second > b.second;
    });
    return pyLibs.empty() ? string() : pyLibs[0].second;
  };
  vector<fs::path> pyRoots;
  for(const char* envKey : {"VIRTUAL_ENV", "CONDA_PREFIX"}) {
    string envRoot = Global::trim(getEnvStr(envKey));
    if(!envRoot.empty()) pyRoots.push_back(fs::path(envRoot) / "lib");
  }
  const string homeEnv = Global::trim(getEnvStr("HOME"));
  if(!homeEnv.empty()) pyRoots.push_back(fs::path(homeEnv) / ".local" / "lib");
  pyRoots.push_back("/usr/local/lib");
  pyRoots.push_back("/usr/lib");
  for(const auto& root : pyRoots) {
    string found = scanPyRoot(root);
    if(!found.empty()) return found;
  }

  const char* fallbacks[] = {
    "/usr/lib/x86_64-linux-gnu/libtpu.so",
    "/usr/local/lib/libtpu.so",
    "/lib/libtpu.so",
    "libtpu.so"
  };
  for(const char* c : fallbacks) {
    if(std::strchr(c, '/') == nullptr || fs::exists(c, ec)) return string(c);
  }
  return "libtpu.so";
}

string resolveCacheDir(ConfigParser* cfg, const string& homeDataDirOverride) {
  auto normalizeVal = [](const string& raw) -> string {
    const string t = Global::trim(raw);
    const string low = Global::toLower(t);
    if(low.empty() || low == "none" || low == "off" || low == "false" || low == "disabled") return string();
    return t;
  };
  if(cfg != nullptr && cfg->contains("pjrtCacheDir")) {
    return normalizeVal(cfg->getString("pjrtCacheDir"));
  }
  const string envDir = Global::trim(getEnvStr("KATAGO_PJRT_CACHE_DIR"));
  if(!envDir.empty()) {
    return normalizeVal(envDir);
  }
  try {
    const string hd = HomeData::getHomeDataDir(true, homeDataDirOverride);
    if(!hd.empty()) return (std::filesystem::path(hd) / "pjrtcache").string();
  } catch(...) {
  }
  return string();
}

string sha256Hex(const string& data) {
  char hex[65];
  SHA2::get256(reinterpret_cast<const uint8_t*>(data.data()), data.size(), hex);
  return string(hex, 64);
}

void destroyErrNoThrow(const PJRT_Api* api, PJRT_Error* err) noexcept {
  if(err != nullptr && PJRT_HAS_FN(api, PJRT_Error_Destroy)) {
    PJRT_Error_Destroy_Args a{};
    a.struct_size = PJRT_Error_Destroy_Args_STRUCT_SIZE;
    a.error = err;
    api->PJRT_Error_Destroy(&a);
  }
}

void checkPjrtError(const PJRT_Api* api, PJRT_Error* err, const char* ctx) {
  if(err == nullptr) return;
  string msg = "unknown PJRT error";
  if(PJRT_HAS_FN(api, PJRT_Error_Message)) {
    PJRT_Error_Message_Args ma{};
    ma.struct_size = PJRT_Error_Message_Args_STRUCT_SIZE;
    ma.error = err;
    api->PJRT_Error_Message(&ma);
    if(ma.message != nullptr && ma.message_size > 0) msg.assign(ma.message, ma.message_size);
  }
  destroyErrNoThrow(api, err);
  throw StringError(string("PJRT error in ") + ctx + ": " + msg);
}

struct PjrtBufferGuard {
  const PJRT_Api* api = nullptr;
  PJRT_Buffer* ptr = nullptr;
  PjrtBufferGuard() = default;
  PjrtBufferGuard(const PJRT_Api* a, PJRT_Buffer* p) : api(a), ptr(p) {}
  PjrtBufferGuard(const PjrtBufferGuard&) = delete;
  PjrtBufferGuard& operator=(const PjrtBufferGuard&) = delete;
  PjrtBufferGuard(PjrtBufferGuard&& o) noexcept : api(o.api), ptr(o.ptr) { o.ptr = nullptr; }
  PjrtBufferGuard& operator=(PjrtBufferGuard&& o) noexcept {
    if(this != &o) { reset(); api = o.api; ptr = o.ptr; o.ptr = nullptr; }
    return *this;
  }
  ~PjrtBufferGuard() { reset(); }
  void reset() noexcept {
    if(ptr != nullptr && PJRT_HAS_FN(api, PJRT_Buffer_Destroy)) {
      PJRT_Buffer_Destroy_Args a{};
      a.struct_size = PJRT_Buffer_Destroy_Args_STRUCT_SIZE;
      a.buffer = ptr;
      destroyErrNoThrow(api, api->PJRT_Buffer_Destroy(&a));
    }
    ptr = nullptr;
  }
};

struct PjrtEventGuard {
  const PJRT_Api* api = nullptr;
  PJRT_Event* ptr = nullptr;
  bool awaited = false;
  PjrtEventGuard() = default;
  PjrtEventGuard(const PJRT_Api* a, PJRT_Event* p) : api(a), ptr(p), awaited(false) {}
  PjrtEventGuard(const PjrtEventGuard&) = delete;
  PjrtEventGuard& operator=(const PjrtEventGuard&) = delete;
  PjrtEventGuard(PjrtEventGuard&& o) noexcept : api(o.api), ptr(o.ptr), awaited(o.awaited) {
    o.ptr = nullptr; o.awaited = true;
  }
  PjrtEventGuard& operator=(PjrtEventGuard&& o) noexcept {
    if(this != &o) { resetNoThrow(); api = o.api; ptr = o.ptr; awaited = o.awaited; o.ptr = nullptr; o.awaited = true; }
    return *this;
  }
  ~PjrtEventGuard() { resetNoThrow(); }
  void awaitOrThrow(const char* ctx) {
    if(ptr == nullptr || awaited) return;
    awaited = true;
    PJRT_Event_Await_Args a{};
    a.struct_size = PJRT_Event_Await_Args_STRUCT_SIZE;
    a.event = ptr;
    checkPjrtError(api, api->PJRT_Event_Await(&a), ctx);
  }
  void resetNoThrow() noexcept {
    if(ptr == nullptr || api == nullptr) return;
    if(!awaited && PJRT_HAS_FN(api, PJRT_Event_Await)) {
      PJRT_Event_Await_Args aw{};
      aw.struct_size = PJRT_Event_Await_Args_STRUCT_SIZE;
      aw.event = ptr;
      destroyErrNoThrow(api, api->PJRT_Event_Await(&aw));
      awaited = true;
    }
    if(PJRT_HAS_FN(api, PJRT_Event_Destroy)) {
      PJRT_Event_Destroy_Args da{};
      da.struct_size = PJRT_Event_Destroy_Args_STRUCT_SIZE;
      da.event = ptr;
      destroyErrNoThrow(api, api->PJRT_Event_Destroy(&da));
    }
    ptr = nullptr;
  }
};

struct SharedLoadedExec {
  const PJRT_Api* api = nullptr;
  PJRT_LoadedExecutable* exec = nullptr;
  bool isPortable = true;
  SharedLoadedExec(const PJRT_Api* a, PJRT_LoadedExecutable* e, bool p) : api(a), exec(e), isPortable(p) {}
  ~SharedLoadedExec() {
    if(exec != nullptr && PJRT_HAS_FN(api, PJRT_LoadedExecutable_Destroy)) {
      PJRT_LoadedExecutable_Destroy_Args a{};
      a.struct_size = PJRT_LoadedExecutable_Destroy_Args_STRUCT_SIZE;
      a.executable = exec;
      destroyErrNoThrow(api, api->PJRT_LoadedExecutable_Destroy(&a));
    }
  }
};

struct PjrtGlobalRuntime {
  mutex initMutex;
  // Intentionally leaked once PJRT_Plugin_Initialize runs: libtpu spawns background runtime
  // threads that may outlive static destructors and segfault if the DSO is unmapped at exit.
  void* dlHandle = nullptr;
  const PJRT_Api* api = nullptr;
  bool pluginInitialized = false;
  string loadedPluginPath;
  PJRT_Client* client = nullptr;
  string platformName;
  string platformVersion;
  string deviceKind;
  bool deviceIsTpuV6Lite = false;
  vector<PJRT_Device*> devices;

  struct InFlightExec {
    condition_variable cv;
    bool done = false;
    shared_ptr<SharedLoadedExec> exec;
    exception_ptr err;
  };
  mutex lruMutex;
  using LruList = list<pair<string, shared_ptr<SharedLoadedExec>>>;
  LruList execLru;
  unordered_map<string, LruList::iterator> execMap;
  unordered_map<string, shared_ptr<InFlightExec>> inFlightExecs;
  atomic<uint64_t> tmpSeq{0};

  static PjrtGlobalRuntime& instance() {
    static PjrtGlobalRuntime* inst = new PjrtGlobalRuntime();
    return *inst;
  }

  void ensureInitialized(const string& pluginPath, Logger* logger) {
    lock_guard<mutex> lk(initMutex);
    if(client != nullptr) {
      if(!pluginPath.empty() && pluginPath != loadedPluginPath && logger != nullptr) {
        logger->write(
          "PJRT: WARNING - ignoring pjrtPluginPath='" + pluginPath +
          "' because plugin '" + loadedPluginPath + "' is already active in this process"
        );
      }
      return;
    }
    if(api == nullptr) {
      const string path = pluginPath.empty() ? resolvePluginPath(nullptr) : pluginPath;
      void* h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
      if(h == nullptr) {
        const char* dlErr = dlerror();
        throw StringError("PJRT: dlopen failed for '" + path + "': " + string(dlErr != nullptr ? dlErr : "unknown"));
      }
      auto failPlugin = [&](const string& msg) {
        dlclose(h);
        throw StringError(msg);
      };
      using GetApiFn = const PJRT_Api* (*)();
      auto fn = reinterpret_cast<GetApiFn>(dlsym(h, "GetPjrtApi"));
      const PJRT_Api* tmpApi = (fn != nullptr) ? fn() : nullptr;
      if(tmpApi == nullptr)
        failPlugin("PJRT: failed to obtain PJRT_Api from '" + path + "'");
      if(tmpApi->struct_size < offsetof(PJRT_Api, pjrt_api_version) + sizeof(tmpApi->pjrt_api_version))
        failPlugin("PJRT: plugin PJRT_Api struct_size too small");
      if(tmpApi->pjrt_api_version.major_version != PJRT_API_MAJOR) {
        failPlugin(
          "PJRT: incompatible plugin API major version " +
          Global::intToString(tmpApi->pjrt_api_version.major_version) +
          " (expected " + Global::intToString(PJRT_API_MAJOR) + ")"
        );
      }
      const bool hasCore =
        PJRT_HAS_FN(tmpApi, PJRT_Client_Create) &&
        PJRT_HAS_FN(tmpApi, PJRT_Client_Compile) &&
        PJRT_HAS_FN(tmpApi, PJRT_Client_AddressableDevices) &&
        PJRT_HAS_FN(tmpApi, PJRT_Client_BufferFromHostBuffer) &&
        PJRT_HAS_FN(tmpApi, PJRT_Buffer_ToHostBuffer) &&
        PJRT_HAS_FN(tmpApi, PJRT_LoadedExecutable_Execute) &&
        PJRT_HAS_FN(tmpApi, PJRT_Event_Await) &&
        PJRT_HAS_FN(tmpApi, PJRT_Event_Destroy) &&
        PJRT_HAS_FN(tmpApi, PJRT_Buffer_Destroy);
      if(!hasCore)
        failPlugin("PJRT: plugin '" + path + "' is missing one or more required core PJRT C API functions");
      dlHandle = h;
      api = tmpApi;
      loadedPluginPath = path;
    }
    if(!pluginInitialized && PJRT_HAS_FN(api, PJRT_Plugin_Initialize)) {
      PJRT_Plugin_Initialize_Args pa{};
      pa.struct_size = PJRT_Plugin_Initialize_Args_STRUCT_SIZE;
      checkPjrtError(api, api->PJRT_Plugin_Initialize(&pa), "PJRT_Plugin_Initialize");
      pluginInitialized = true;
    }

    PJRT_Client_Create_Args ca{};
    ca.struct_size = PJRT_Client_Create_Args_STRUCT_SIZE;
    checkPjrtError(api, api->PJRT_Client_Create(&ca), "PJRT_Client_Create");
    PJRT_Client* tmpClient = ca.client;

    string tmpPlatformName;
    string tmpPlatformVersion;
    string tmpDeviceKind;
    vector<PJRT_Device*> tmpDevices;
    try {
      if(PJRT_HAS_FN(api, PJRT_Client_PlatformName)) {
        PJRT_Client_PlatformName_Args na{};
        na.struct_size = PJRT_Client_PlatformName_Args_STRUCT_SIZE;
        na.client = tmpClient;
        checkPjrtError(api, api->PJRT_Client_PlatformName(&na), "PJRT_Client_PlatformName");
        tmpPlatformName.assign(na.platform_name, na.platform_name_size);
      }
      if(PJRT_HAS_FN(api, PJRT_Client_PlatformVersion)) {
        PJRT_Client_PlatformVersion_Args va{};
        va.struct_size = PJRT_Client_PlatformVersion_Args_STRUCT_SIZE;
        va.client = tmpClient;
        checkPjrtError(api, api->PJRT_Client_PlatformVersion(&va), "PJRT_Client_PlatformVersion");
        tmpPlatformVersion.assign(va.platform_version, va.platform_version_size);
      }
      PJRT_Client_AddressableDevices_Args da{};
      da.struct_size = PJRT_Client_AddressableDevices_Args_STRUCT_SIZE;
      da.client = tmpClient;
      checkPjrtError(api, api->PJRT_Client_AddressableDevices(&da), "PJRT_Client_AddressableDevices");
      tmpDevices.assign(da.addressable_devices, da.addressable_devices + da.num_addressable_devices);
      if(tmpDevices.empty()) throw StringError("PJRT: no addressable devices found");

      // Query hardware device kind (e.g., TPU v5 lite vs TPU v6 lite) so cross-generation disk caches never collide
      if(PJRT_HAS_FN(api, PJRT_Device_GetDescription)) {
        PJRT_Device_GetDescription_Args gda{};
        gda.struct_size = PJRT_Device_GetDescription_Args_STRUCT_SIZE;
        gda.device = tmpDevices[0];
        if(PJRT_Error* ge = api->PJRT_Device_GetDescription(&gda)) {
          destroyErrNoThrow(api, ge);
        } else if(gda.device_description != nullptr) {
          if(PJRT_HAS_FN(api, PJRT_DeviceDescription_Kind)) {
            PJRT_DeviceDescription_Kind_Args ka{};
            ka.struct_size = PJRT_DeviceDescription_Kind_Args_STRUCT_SIZE;
            ka.device_description = gda.device_description;
            if(PJRT_Error* ke = api->PJRT_DeviceDescription_Kind(&ka)) {
              destroyErrNoThrow(api, ke);
            } else if(ka.device_kind != nullptr && ka.device_kind_size > 0) {
              tmpDeviceKind.assign(ka.device_kind, ka.device_kind_size);
            }
          }
          if(tmpDeviceKind.empty() && PJRT_HAS_FN(api, PJRT_DeviceDescription_ToString)) {
            PJRT_DeviceDescription_ToString_Args sa{};
            sa.struct_size = PJRT_DeviceDescription_ToString_Args_STRUCT_SIZE;
            sa.device_description = gda.device_description;
            if(PJRT_Error* se = api->PJRT_DeviceDescription_ToString(&sa)) {
              destroyErrNoThrow(api, se);
            } else if(sa.to_string != nullptr && sa.to_string_size > 0) {
              tmpDeviceKind.assign(sa.to_string, sa.to_string_size);
            }
          }
        }
      }
    } catch(...) {
      if(tmpClient != nullptr && PJRT_HAS_FN(api, PJRT_Client_Destroy)) {
        PJRT_Client_Destroy_Args cda{};
        cda.struct_size = PJRT_Client_Destroy_Args_STRUCT_SIZE;
        cda.client = tmpClient;
        destroyErrNoThrow(api, api->PJRT_Client_Destroy(&cda));
      }
      throw;
    }

    client = tmpClient;
    platformName = std::move(tmpPlatformName);
    platformVersion = std::move(tmpPlatformVersion);
    deviceKind = std::move(tmpDeviceKind);
    deviceIsTpuV6Lite = (deviceKind.find("TPU v6 lite") != string::npos);
    devices = std::move(tmpDevices);
    if(logger != nullptr) {
      logger->write(
        "PJRT initialized: plugin=" + loadedPluginPath +
        " platform=" + platformName +
        (deviceKind.empty() ? "" : (" kind=" + deviceKind)) +
        " devices=" + Global::uint64ToString(devices.size())
      );
    }
  }

  shared_ptr<SharedLoadedExec> tryLoadFromDisk(const string& cacheDir, const string& hexKey) {
    if(cacheDir.empty() || !PJRT_HAS_FN(api, PJRT_Executable_DeserializeAndLoad)) return nullptr;
    namespace fs = std::filesystem;
    const fs::path p = fs::path(cacheDir) / ("pjrt_" + hexKey.substr(0, 32) + ".bin");
    std::error_code ec;
    if(!fs::is_regular_file(p, ec)) return nullptr;
    ifstream ifs(p, ios::binary | ios::ate);
    if(!ifs.is_open()) return nullptr;
    const streamoff sz = static_cast<streamoff>(ifs.tellg());
    if(sz <= 0) return nullptr;
    string bytes(static_cast<size_t>(sz), '\0');
    ifs.seekg(0, ios::beg);
    if(!ifs.read(&bytes[0], static_cast<streamsize>(sz))) return nullptr;

    PJRT_Executable_DeserializeAndLoad_Args a{};
    a.struct_size = PJRT_Executable_DeserializeAndLoad_Args_STRUCT_SIZE;
    a.client = client;
    a.serialized_executable = bytes.data();
    a.serialized_executable_size = bytes.size();
    PJRT_Error* err = api->PJRT_Executable_DeserializeAndLoad(&a);
    if(err != nullptr) { destroyErrNoThrow(api, err); return nullptr; }
    if(a.loaded_executable == nullptr) return nullptr;
    fs::last_write_time(p, fs::file_time_type::clock::now(), ec);
    return make_shared<SharedLoadedExec>(api, a.loaded_executable, true);
  }

  void trySaveToDisk(const string& cacheDir, const string& hexKey, PJRT_LoadedExecutable* loadedExec) {
    if(cacheDir.empty() || loadedExec == nullptr) return;
    if(!PJRT_HAS_FN(api, PJRT_LoadedExecutable_GetExecutable) || !PJRT_HAS_FN(api, PJRT_Executable_Serialize)) return;
    PJRT_LoadedExecutable_GetExecutable_Args ga{};
    ga.struct_size = PJRT_LoadedExecutable_GetExecutable_Args_STRUCT_SIZE;
    ga.loaded_executable = loadedExec;
    PJRT_Error* gerr = api->PJRT_LoadedExecutable_GetExecutable(&ga);
    if(gerr != nullptr) { destroyErrNoThrow(api, gerr); return; }
    if(ga.executable == nullptr) return;

    PJRT_Executable* rawExec = ga.executable;
    PJRT_Executable_Serialize_Args sa{};
    sa.struct_size = PJRT_Executable_Serialize_Args_STRUCT_SIZE;
    sa.executable = rawExec;
    PJRT_Error* serr = api->PJRT_Executable_Serialize(&sa);
    if(serr == nullptr && sa.serialized_bytes != nullptr && sa.serialized_bytes_size > 0) {
      namespace fs = std::filesystem;
      std::error_code ec;
      fs::create_directories(cacheDir, ec);
      const fs::path dst = fs::path(cacheDir) / ("pjrt_" + hexKey.substr(0, 32) + ".bin");
      const fs::path tmp = fs::path(cacheDir) /
        ("pjrt_" + hexKey.substr(0, 32) + ".tmp." + to_string(getpid()) + "." + to_string(tmpSeq.fetch_add(1)));
      bool writeOk = false;
      {
        ofstream ofs(tmp, ios::binary | ios::trunc);
        if(ofs.is_open()) {
          ofs.write(sa.serialized_bytes, static_cast<streamsize>(sa.serialized_bytes_size));
          ofs.flush();
          writeOk = ofs.good();
        }
      }
      bool savedOk = false;
      if(writeOk) {
        fs::rename(tmp, dst, ec);
        if(ec) fs::remove(tmp, ec);
        else savedOk = true;
      } else {
        fs::remove(tmp, ec);
      }

      if(savedOk) {
        vector<pair<fs::file_time_type, fs::path>> files;
        for(const auto& ent : fs::directory_iterator(cacheDir, ec)) {
          if(!ent.is_regular_file(ec)) continue;
          if(ent.path() == dst) continue;
          const string fn = ent.path().filename().string();
          if(fn.rfind("pjrt_", 0) == 0 && fn.size() > 4 && fn.compare(fn.size() - 4, 4, ".bin") == 0) {
            std::error_code tec;
            auto mtime = ent.last_write_time(tec);
            if(!tec) files.emplace_back(mtime, ent.path());
          }
        }
        const size_t maxOthers = (kMaxDiskCacheEntries > 1) ? (kMaxDiskCacheEntries - 1) : 0;
        if(files.size() > maxOthers) {
          sort(files.begin(), files.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
          for(size_t i = 0; i + maxOthers < files.size(); ++i) fs::remove(files[i].second, ec);
        }
      }
    } else {
      destroyErrNoThrow(api, serr);
    }
    if(sa.serialized_executable_deleter != nullptr && sa.serialized_executable != nullptr)
      sa.serialized_executable_deleter(sa.serialized_executable);
    if(rawExec != nullptr && PJRT_HAS_FN(api, PJRT_Executable_Destroy)) {
      PJRT_Executable_Destroy_Args da{};
      da.struct_size = PJRT_Executable_Destroy_Args_STRUCT_SIZE;
      da.executable = rawExec;
      destroyErrNoThrow(api, api->PJRT_Executable_Destroy(&da));
    }
  }

  void evictExecutable(const shared_ptr<SharedLoadedExec>& target) {
    if(!target) return;
    lock_guard<mutex> llk(lruMutex);
    for(auto it = execLru.begin(); it != execLru.end(); ) {
      if(it->second == target) {
        execMap.erase(it->first);
        it = execLru.erase(it);
      } else {
        ++it;
      }
    }
  }

  void shutdown() {
    lock_guard<mutex> lk(initMutex);
    {
      lock_guard<mutex> llk(lruMutex);
      execMap.clear();
      execLru.clear();
    }
    if(client != nullptr && PJRT_HAS_FN(api, PJRT_Client_Destroy)) {
      PJRT_Client_Destroy_Args da{};
      da.struct_size = PJRT_Client_Destroy_Args_STRUCT_SIZE;
      da.client = client;
      destroyErrNoThrow(api, api->PJRT_Client_Destroy(&da));
    }
    client = nullptr;
    platformName.clear();
    platformVersion.clear();
    deviceKind.clear();
    deviceIsTpuV6Lite = false;
    devices.clear();
  }
};

shared_ptr<SharedLoadedExec> compileOrLoadExecutable(
  PjrtGlobalRuntime& rt, string& mlirText, const string& cacheDir, Logger* logger,
  bool useFP16, bool isTransformer, int boardArea,
  bool isMosaic = false, bool allowNonPortable = true
) {
  const bool isV6 = (rt.deviceKind.find("TPU v6") != string::npos);
  const bool isV5 = (rt.deviceKind.find("TPU v5") != string::npos);
  vector<string> optFlags;
  string optKeyTag;
  if(isMosaic) {
    optKeyTag = "mosaic=1\n";
  } else if(useFP16) {
    if(isV6) {
      if(isTransformer && boardArea >= 169) {
        optFlags = {"xla_tpu_enable_bf16_slp_vectorizer", "xla_tpu_enable_experimental_fusion_cost_model"};
        optKeyTag = "v6opt=SC\n";
      } else {
        optFlags = {"xla_tpu_enable_bf16_slp_vectorizer"};
        optKeyTag = "v6opt=S\n";
      }
    } else if(isV5 && isTransformer) {
      optFlags = {"xla_tpu_enable_multi_level_output_dot_dot_fusion"};
      optKeyTag = "v5opt=O\n";
    }
  }
  const string compileOptsBytes = optFlags.empty()
    ? string(reinterpret_cast<const char*>(kPortableCompileOpts), sizeof(kPortableCompileOpts))
    : encodePortableCompileOpts(optFlags);
  const string hexKey = sha256Hex(
    string(kCacheKeyPrefix) + optKeyTag + rt.platformName + "\n" + rt.platformVersion + "\n" + rt.deviceKind + "\n" + mlirText
  );

  const string flightKey = hexKey + (allowNonPortable ? ":np1" : ":np0");

  // Global single-flight by (hexKey, allowNonPortable) prevents multi-chip / multi-context thundering herd
  // without leaking a non-portable fallback executable to a caller requiring portable execution.
  shared_ptr<PjrtGlobalRuntime::InFlightExec> mySlot;
  {
    unique_lock<mutex> lk(rt.lruMutex);
    auto it = rt.execMap.find(hexKey);
    if(it != rt.execMap.end() && (allowNonPortable || it->second->second->isPortable)) {
      rt.execLru.splice(rt.execLru.begin(), rt.execLru, it->second);
      return it->second->second;
    }
    auto fit = rt.inFlightExecs.find(flightKey);
    if(fit != rt.inFlightExecs.end()) {
      auto waitSlot = fit->second;
      waitSlot->cv.wait(lk, [&]() { return waitSlot->done; });
      if(waitSlot->err) rethrow_exception(waitSlot->err);
      return waitSlot->exec;
    }
    mySlot = make_shared<PjrtGlobalRuntime::InFlightExec>();
    rt.inFlightExecs[flightKey] = mySlot;
  }

  shared_ptr<SharedLoadedExec> loaded;
  exception_ptr caught;
  try {
    if(auto dhit = rt.tryLoadFromDisk(cacheDir, hexKey)) {
      loaded = std::move(dhit);
    } else {
      PJRT_Program prog{};
      prog.struct_size = PJRT_Program_STRUCT_SIZE;
      prog.code = mlirText.data();
      prog.code_size = mlirText.size();
      prog.format = "mlir";
      prog.format_size = 4;

      PJRT_Client_Compile_Args ca{};
      ca.struct_size = PJRT_Client_Compile_Args_STRUCT_SIZE;
      ca.client = rt.client;
      ca.program = &prog;
      ca.compile_options = compileOptsBytes.data();
      ca.compile_options_size = compileOptsBytes.size();

      PJRT_Error* err = rt.api->PJRT_Client_Compile(&ca);
      bool isPortable = true;
      if(err != nullptr && !optFlags.empty()) {
        destroyErrNoThrow(rt.api, err);
        if(logger != nullptr) logger->write("PJRT: tuned compile options rejected; retrying vanilla portable options");
        ca = PJRT_Client_Compile_Args{};
        ca.struct_size = PJRT_Client_Compile_Args_STRUCT_SIZE;
        ca.client = rt.client;
        ca.program = &prog;
        ca.compile_options = reinterpret_cast<const char*>(kPortableCompileOpts);
        ca.compile_options_size = sizeof(kPortableCompileOpts);
        err = rt.api->PJRT_Client_Compile(&ca);
      }
      if(err != nullptr) {
        if(!allowNonPortable) {
          checkPjrtError(rt.api, err, "PJRT_Client_Compile(portable-required)");
        }
        destroyErrNoThrow(rt.api, err);
        if(logger != nullptr) logger->write("PJRT: portable compile rejected; retrying non-portable options");
        ca = PJRT_Client_Compile_Args{};
        ca.struct_size = PJRT_Client_Compile_Args_STRUCT_SIZE;
        ca.client = rt.client;
        ca.program = &prog;
        ca.compile_options = reinterpret_cast<const char*>(kNonPortableCompileOpts);
        ca.compile_options_size = sizeof(kNonPortableCompileOpts);
        checkPjrtError(rt.api, rt.api->PJRT_Client_Compile(&ca), "PJRT_Client_Compile(fallback)");
        isPortable = false;
      }

      if(ca.executable == nullptr)
        throw StringError("PJRT: PJRT_Client_Compile returned null executable");
      loaded = make_shared<SharedLoadedExec>(rt.api, ca.executable, isPortable);
      if(isPortable) {
        rt.trySaveToDisk(cacheDir, hexKey, loaded->exec);
      }
    }
  } catch(...) {
    caught = current_exception();
  }

  {
    lock_guard<mutex> lk(rt.lruMutex);
    if(!caught) {
      if(loaded->isPortable) {
        auto it = rt.execMap.find(hexKey);
        if(it != rt.execMap.end()) {
          it->second->second = loaded;
          rt.execLru.splice(rt.execLru.begin(), rt.execLru, it->second);
        } else {
          rt.execLru.emplace_front(hexKey, loaded);
          rt.execMap[hexKey] = rt.execLru.begin();
          while(rt.execLru.size() > kMaxInMemoryLru) {
            rt.execMap.erase(rt.execLru.back().first);
            rt.execLru.pop_back();
          }
        }
      }
      mySlot->exec = loaded;
    } else {
      mySlot->err = caught;
    }
    mySlot->done = true;
    rt.inFlightExecs.erase(flightKey);
  }
  mySlot->cv.notify_all();
  if(caught) rethrow_exception(caught);
  return loaded;
}

PJRT_Buffer_Type pjrtBufferTypeForDType(NeuralNet::PjrtDType dtype) {
  switch(dtype) {
    case NeuralNet::PjrtDType::BF16: return PJRT_Buffer_Type_BF16;
    case NeuralNet::PjrtDType::S8: return PJRT_Buffer_Type_S8;
    case NeuralNet::PjrtDType::F32: return PJRT_Buffer_Type_F32;
    default: return PJRT_Buffer_Type_F32;
  }
}

PjrtBufferGuard uploadBufferToDevice(
  const PJRT_Api* api, PJRT_Client* client, PJRT_Device* device,
  const void* data, const vector<int64_t>& dims, NeuralNet::PjrtDType dtype
) {
  PJRT_Client_BufferFromHostBuffer_Args a{};
  a.struct_size = PJRT_Client_BufferFromHostBuffer_Args_STRUCT_SIZE;
  a.client = client;
  a.data = data;
  a.type = pjrtBufferTypeForDType(dtype);
  a.dims = dims.data();
  a.num_dims = dims.size();
  a.host_buffer_semantics = PJRT_HostBufferSemantics_kImmutableOnlyDuringCall;
  a.device = device;
  checkPjrtError(api, api->PJRT_Client_BufferFromHostBuffer(&a), "PJRT_Client_BufferFromHostBuffer");
  PjrtBufferGuard buf(api, a.buffer);
  if(a.done_with_host_buffer != nullptr) {
    PjrtEventGuard ev(api, a.done_with_host_buffer);
    ev.awaitOrThrow("PJRT_Event_Await(H2D)");
  }
  return buf;
}

// Asynchronous batched H2D weight upload with exception-safe reverse-order event drain.
vector<PjrtBufferGuard> uploadWeightBuffersBatched(
  const PJRT_Api* api, PJRT_Client* client, PJRT_Device* device,
  const vector<NeuralNet::StableHloWeightParam>& weightParams
) {
  vector<PjrtBufferGuard> bufs;
  bufs.reserve(weightParams.size());
  // Declared after bufs and inside this scope so all in-flight DMA completes before caller frees weightParams.
  vector<PjrtEventGuard> h2dEvents;
  h2dEvents.reserve(weightParams.size());
  for(const auto& wp : weightParams) {
    PJRT_Client_BufferFromHostBuffer_Args a{};
    a.struct_size = PJRT_Client_BufferFromHostBuffer_Args_STRUCT_SIZE;
    a.client = client;
    a.data = wp.rawData();
    a.type = pjrtBufferTypeForDType(wp.dtype);
    a.dims = wp.dims.data();
    a.num_dims = wp.dims.size();
    a.host_buffer_semantics = PJRT_HostBufferSemantics_kImmutableUntilTransferCompletes;
    a.device = device;
    checkPjrtError(api, api->PJRT_Client_BufferFromHostBuffer(&a), "PJRT_Client_BufferFromHostBuffer(weight)");
    bufs.emplace_back(api, a.buffer);
    if(a.done_with_host_buffer != nullptr) {
      h2dEvents.emplace_back(api, a.done_with_host_buffer);
    }
  }
  for(auto& ev : h2dEvents) {
    ev.awaitOrThrow("PJRT_Event_Await(WeightH2D)");
  }
  return bufs;
}

// IEEE-754 bit-level non-finite sentinel (safe even under -ffast-math, 8-wide auto-vectorizable).
bool hasNonFiniteF32(const vector<float>& buf, size_t count) {
  const size_t n = std::min(count, buf.size());
  const float* data = buf.data();
  size_t i = 0;
  for(; i + 8 <= n; i += 8) {
    uint32_t u[8];
    std::memcpy(u, data + i, sizeof(u));
    uint32_t anyBad = 0u;
    for(int k = 0; k < 8; ++k) {
      anyBad |= static_cast<uint32_t>((u[k] & 0x7F800000u) == 0x7F800000u);
    }
    if(anyBad != 0u) return true;
  }
  for(; i < n; ++i) {
    uint32_t u = 0;
    std::memcpy(&u, data + i, sizeof(uint32_t));
    if((u & 0x7F800000u) == 0x7F800000u) return true;
  }
  return false;
}

bool resolveFastSoftmax(enabled_t mode, bool isTpuV6) {
  return (mode == enabled_t::True) || (mode == enabled_t::Auto && isTpuV6);
}

PjrtEventGuard launchTiledD2H(
  const PJRT_Api* api, PJRT_Buffer* src, const vector<int64_t>& dims, void* dst, size_t dstBytes
) {
  // Explicit Tiled row-major minor_to_major = {rank-1, ..., 0}; required by libtpu so 4D outputs
  // are not read back in device-tiled order.
  int64_t m2m[8];
  const size_t rank = dims.size();
  if(rank > 8) throw StringError("PJRT: D2H output tensor rank exceeds 8: " + Global::uint64ToString(rank));
  for(size_t i = 0; i < rank; ++i) m2m[i] = static_cast<int64_t>(rank - 1 - i);
  PJRT_Buffer_MemoryLayout layout{};
  layout.struct_size = PJRT_Buffer_MemoryLayout_STRUCT_SIZE;
  layout.type = PJRT_Buffer_MemoryLayout_Type_Tiled;
  layout.tiled.struct_size = PJRT_Buffer_MemoryLayout_Tiled_STRUCT_SIZE;
  layout.tiled.minor_to_major = m2m;
  layout.tiled.minor_to_major_size = rank;
  layout.tiled.num_tiles = 0;

  PJRT_Buffer_ToHostBuffer_Args a{};
  a.struct_size = PJRT_Buffer_ToHostBuffer_Args_STRUCT_SIZE;
  a.src = src;
  a.host_layout = &layout;
  a.dst = dst;
  a.dst_size = dstBytes;
  checkPjrtError(api, api->PJRT_Buffer_ToHostBuffer(&a), "PJRT_Buffer_ToHostBuffer");
  return PjrtEventGuard(api, a.event);
}

// Serialize cross-model Mosaic calibration to prevent concurrent multi-model XLA compile + host RAM spikes.
mutex& mosaicCalibGlobalMutex() {
  static mutex* m = new mutex();
  return *m;
}

// One-shot BF16 TPU activation collector for Mosaic INT8 calibration (never enters execLru/disk cache).
void runMosaicCalibCollectorOnDevice(
  PjrtGlobalRuntime& rt, PJRT_Device* dev, int deviceIdx, bool allowNonPortable,
  Logger* logger, const ModelDesc& md, vector<uint16_t>& outXqBf16, vector<uint16_t>& outXgBf16, int& outTokensPerLayer
) {
  // Caller (LoadedModel::getOrBuildMosaicQuantCache) holds mosaicCalibGlobalMutex().
  constexpr int kCalibBatch = 16;
  constexpr int kNumChunks = 4;
  constexpr int kSubPos = 91;
  constexpr int kLayers = NeuralNet::MosaicQuantCache::kNumLayers;
  constexpr int kCIn = NeuralNet::MosaicQuantCache::kCIn;
  constexpr size_t kChunkTok = static_cast<size_t>(kCalibBatch * kSubPos);
  constexpr size_t kTotalTok = kChunkTok * static_cast<size_t>(kNumChunks);
  outTokensPerLayer = static_cast<int>(kTotalTok);

  vector<float> sp64, gl64;
  NeuralNet::generateMosaicCalibBoards64(sp64, gl64);
  NeuralNet::StableHloConvertResult col = NeuralNet::buildMosaicCalibCollector(md, kCalibBatch);

  PJRT_Program prog{};
  prog.struct_size = PJRT_Program_STRUCT_SIZE;
  prog.code = col.mlirText.data();
  prog.code_size = col.mlirText.size();
  prog.format = "mlir";
  prog.format_size = 4;

  PJRT_Client_Compile_Args ca{};
  ca.struct_size = PJRT_Client_Compile_Args_STRUCT_SIZE;
  ca.client = rt.client;
  ca.program = &prog;
  ca.compile_options = reinterpret_cast<const char*>(kPortableCompileOpts);
  ca.compile_options_size = sizeof(kPortableCompileOpts);
  PJRT_Error* err = rt.api->PJRT_Client_Compile(&ca);
  bool isPortable = true;
  if(err != nullptr) {
    if(!allowNonPortable || deviceIdx != 0) {
      checkPjrtError(rt.api, err, "PJRT_Client_Compile(mosaic_calib_portable)");
    }
    destroyErrNoThrow(rt.api, err);
    if(logger != nullptr) {
      logger->write("PJRT Mosaic: portable calib collector compile rejected; retrying non-portable options");
    }
    ca = PJRT_Client_Compile_Args{};
    ca.struct_size = PJRT_Client_Compile_Args_STRUCT_SIZE;
    ca.client = rt.client;
    ca.program = &prog;
    ca.compile_options = reinterpret_cast<const char*>(kNonPortableCompileOpts);
    ca.compile_options_size = sizeof(kNonPortableCompileOpts);
    checkPjrtError(rt.api, rt.api->PJRT_Client_Compile(&ca), "PJRT_Client_Compile(mosaic_calib_fallback)");
    isPortable = false;
  }
  if(ca.executable == nullptr) throw StringError("PJRT Mosaic: collector compile returned null executable");
  SharedLoadedExec execGuard(rt.api, ca.executable, isPortable);
  string().swap(col.mlirText);

  vector<PjrtBufferGuard> wBufs = uploadWeightBuffersBatched(rt.api, rt.client, dev, col.weightParams);
  col.weightParams.clear();
  col.weightParams.shrink_to_fit();

  outXqBf16.resize(static_cast<size_t>(kLayers) * kTotalTok * static_cast<size_t>(kCIn));
  outXgBf16.resize(static_cast<size_t>(kLayers) * kTotalTok * static_cast<size_t>(kCIn));
  vector<uint16_t> chunkXq(static_cast<size_t>(kLayers) * kChunkTok * static_cast<size_t>(kCIn));
  vector<uint16_t> chunkXg(static_cast<size_t>(kLayers) * kChunkTok * static_cast<size_t>(kCIn));

  const size_t spRowElts = 22ULL * 19ULL * 19ULL;
  const size_t glRowElts = 19ULL;
  const vector<int64_t> spDims = {kCalibBatch, 22, 19, 19};
  const vector<int64_t> glDims = {kCalibBatch, 19};
  const vector<int64_t> outDims = {kLayers, static_cast<int64_t>(kChunkTok), kCIn};

  for(int ci = 0; ci < kNumChunks; ++ci) {
    vector<PjrtBufferGuard> dynIn;
    dynIn.reserve(2);
    dynIn.push_back(uploadBufferToDevice(
      rt.api, rt.client, dev,
      sp64.data() + static_cast<size_t>(ci * kCalibBatch) * spRowElts,
      spDims, NeuralNet::PjrtDType::F32
    ));
    dynIn.push_back(uploadBufferToDevice(
      rt.api, rt.client, dev,
      gl64.data() + static_cast<size_t>(ci * kCalibBatch) * glRowElts,
      glDims, NeuralNet::PjrtDType::F32
    ));

    vector<PJRT_Buffer*> argPtrs;
    argPtrs.reserve(2 + wBufs.size());
    argPtrs.push_back(dynIn[0].ptr);
    argPtrs.push_back(dynIn[1].ptr);
    for(const auto& wb : wBufs) argPtrs.push_back(wb.ptr);

    PJRT_Buffer* rawOuts[2] = {nullptr, nullptr};
    vector<PjrtBufferGuard> outGuards;
    outGuards.reserve(2);
    PJRT_Buffer* const* al[1] = { argPtrs.data() };
    PJRT_Buffer** ol[1] = { rawOuts };
    PJRT_Event* cev = nullptr;

    PJRT_ExecuteOptions opts{};
    opts.struct_size = PJRT_ExecuteOptions_STRUCT_SIZE;
    PJRT_LoadedExecutable_Execute_Args ex{};
    ex.struct_size = PJRT_LoadedExecutable_Execute_Args_STRUCT_SIZE;
    ex.executable = execGuard.exec;
    ex.options = &opts;
    ex.argument_lists = al;
    ex.num_devices = 1;
    ex.num_args = argPtrs.size();
    ex.output_lists = ol;
    ex.device_complete_events = &cev;
    ex.execute_device = execGuard.isPortable ? dev : nullptr;
    checkPjrtError(rt.api, rt.api->PJRT_LoadedExecutable_Execute(&ex), "PJRT_LoadedExecutable_Execute(mosaic_calib)");

    outGuards.emplace_back(rt.api, rawOuts[0]);
    outGuards.emplace_back(rt.api, rawOuts[1]);
    PjrtEventGuard execEv(rt.api, cev);

    PjrtEventGuard ev0 = launchTiledD2H(rt.api, outGuards[0].ptr, outDims, chunkXq.data(), chunkXq.size() * sizeof(uint16_t));
    PjrtEventGuard ev1 = launchTiledD2H(rt.api, outGuards[1].ptr, outDims, chunkXg.data(), chunkXg.size() * sizeof(uint16_t));
    ev0.awaitOrThrow("PJRT_Event_Await(CalibD2H0)");
    ev1.awaitOrThrow("PJRT_Event_Await(CalibD2H1)");
    execEv.awaitOrThrow("PJRT_Event_Await(CalibExec)");

    for(int li = 0; li < kLayers; ++li) {
      size_t srcOff = static_cast<size_t>(li) * kChunkTok * static_cast<size_t>(kCIn);
      size_t dstOff = (static_cast<size_t>(li) * kTotalTok + static_cast<size_t>(ci) * kChunkTok) * static_cast<size_t>(kCIn);
      size_t copyBytes = kChunkTok * static_cast<size_t>(kCIn) * sizeof(uint16_t);
      std::memcpy(outXqBf16.data() + dstOff, chunkXq.data() + srcOff, copyBytes);
      std::memcpy(outXgBf16.data() + dstOff, chunkXg.data() + srcOff, copyBytes);
    }
  }
}

struct DeviceProgram {
  shared_ptr<SharedLoadedExec> exec;
  PJRT_Device* device = nullptr;
  int deviceIdx = 0;
  int batchSize = 0;
  bool usesInputMask = false;
  bool isMosaic = false;
  bool usedFastSoftmax = false;
  vector<PjrtBufferGuard> weightBuffers;
  vector<NeuralNet::StableHloTensorDesc> graphInputs;
  vector<NeuralNet::StableHloTensorDesc> graphOutputs;
  int idxPolicy = -1;
  int idxPolicyPass = -1;
  int idxValue = -1;
  int idxScoreValue = -1;
  int idxOwnership = -1;
};

struct ProgramKey {
  int deviceIdx = 0;
  int batchSize = 0;
  bool requireExactNNLen = false;
  bool forceStandard = false;
  bool safeSoftmaxFallback = false;
  bool operator==(const ProgramKey& o) const noexcept {
    return deviceIdx == o.deviceIdx && batchSize == o.batchSize &&
      requireExactNNLen == o.requireExactNNLen && forceStandard == o.forceStandard &&
      safeSoftmaxFallback == o.safeSoftmaxFallback;
  }
};
struct ProgramKeyHash {
  size_t operator()(const ProgramKey& k) const noexcept {
    size_t h = std::hash<int>{}(k.deviceIdx);
    h ^= std::hash<int>{}(k.batchSize) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<bool>{}(k.requireExactNNLen) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<bool>{}(k.forceStandard) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<bool>{}(k.safeSoftmaxFallback) + 0x9e3779b9 + (h << 6) + (h >> 2);
    return h;
  }
};

}  // namespace

struct LoadedModel {
  string modelFileName;
  mutable ModelDesc modelDesc;
  bool isExternalOnnx = false;
  OnnxModelBuilder::LoadResult externalOnnx;
  mutable mutex scale8Mutex;
  mutable bool scale8Resolved = false;
  mutable atomic<bool> scale8Applied{false};

  // Cached Mosaic tf3-b11c768 whitelist check (invariant across ModelDesc lifetime;
  // PJRT never calls ModelDesc::releaseWeights()).
  // mosaicArchState: 0=unchecked, 1=eligible, -1=ineligible.
  mutable atomic<int> mosaicArchState{0};
  mutable mutex mosaicArchMutex;
  mutable string mosaicArchFailReason;

  bool isMosaicArchEligible(string* failReason = nullptr) const {
    const int st = mosaicArchState.load(memory_order_acquire);
    if(st == 1) return true;
    if(st == -1 && failReason == nullptr) return false;
    lock_guard<mutex> lk(mosaicArchMutex);
    int cur = mosaicArchState.load(memory_order_relaxed);
    if(cur == 0) {
      if(isExternalOnnx) {
        mosaicArchFailReason = "external_onnx";
        cur = -1;
      } else {
        string why;
        if(NeuralNet::matchesMosaicTf3B11C768(modelDesc, &why)) {
          cur = 1;
        } else {
          mosaicArchFailReason = why.empty() ? "model_arch_mismatch" : why;
          cur = -1;
        }
      }
      mosaicArchState.store(cur, memory_order_release);
    }
    if(cur != 1 && failReason != nullptr) *failReason = mosaicArchFailReason;
    return cur == 1;
  }

  mutable mutex mosaicQuantMutex;
  mutable condition_variable mosaicQuantCv;
  mutable bool mosaicQuantInFlight = false;
  mutable shared_ptr<const NeuralNet::MosaicQuantCache> mosaicQuantCache;

  void maybeApplyScale8(Logger* logger) const {
    lock_guard<mutex> lk(scale8Mutex);
    if(scale8Resolved) return;
    scale8Resolved = true;
    if(isExternalOnnx) {
      scale8Applied.store(externalOnnx.buildParams.scale8Applied, memory_order_release);
      return;
    }
    const bool applied = modelDesc.applyScale8ToReduceActivations();
    scale8Applied.store(applied, memory_order_release);
    if(logger != nullptr && applied) {
      logger->write("PJRT: applied scale8 activation reduction");
    }
  }

  shared_ptr<const NeuralNet::MosaicQuantCache> getOrBuildMosaicQuantCache(
    PjrtGlobalRuntime& rt, PJRT_Device* dev, int deviceIdx, bool allowNonPortable,
    const string& cacheDir, Logger* logger
  ) const {
    {
      unique_lock<mutex> lk(mosaicQuantMutex);
      while(mosaicQuantInFlight) {
        mosaicQuantCv.wait(lk);
      }
      if(mosaicQuantCache) return mosaicQuantCache;
      mosaicQuantInFlight = true;
    }

    shared_ptr<NeuralNet::MosaicQuantCache> built;
    exception_ptr caught;
    try {
      auto qc = make_shared<NeuralNet::MosaicQuantCache>();
      if(NeuralNet::tryLoadMosaicQuantCache(cacheDir, modelDesc.sha256, *qc, nullptr)) {
        built = std::move(qc);
      } else {
        // Serialize cross-model TPU collection + 33-thread CPU GPTQ + .qbin write to cap CPU/RAM spikes.
        lock_guard<mutex> calibGlobalLk(mosaicCalibGlobalMutex());
        if(NeuralNet::tryLoadMosaicQuantCache(cacheDir, modelDesc.sha256, *qc, logger)) {
          built = std::move(qc);
        } else {
          vector<uint16_t> xqBf16, xgBf16;
          int nTok = 0;
          runMosaicCalibCollectorOnDevice(rt, dev, deviceIdx, allowNonPortable, logger, modelDesc, xqBf16, xgBf16, nTok);
          *qc = NeuralNet::quantizeMosaicTf3Weights(modelDesc, xqBf16, xgBf16, nTok);
          vector<uint16_t>().swap(xqBf16);
          vector<uint16_t>().swap(xgBf16);
          NeuralNet::trySaveMosaicQuantCache(cacheDir, modelDesc.sha256, *qc, logger);
          built = std::move(qc);
        }
      }
    } catch(...) {
      caught = current_exception();
    }

    {
      lock_guard<mutex> lk(mosaicQuantMutex);
      if(!caught && built) {
        mosaicQuantCache = built;
      }
      mosaicQuantInFlight = false;
    }
    mosaicQuantCv.notify_all();
    if(caught) rethrow_exception(caught);
    return built;
  }
};

struct ComputeContext {
  int nnXLen = 0;
  int nnYLen = 0;
  bool useFP16 = true;
  bool collapseMatMul2D = true;
  bool transformerNHWC = true;
  enabled_t fastSoftmaxMode = enabled_t::Auto;
  bool outerResidualBF16 = false;
  atomic<bool> safeSoftmaxFallback{false};
  NeuralNet::PjrtMosaicMode mosaicMode = NeuralNet::PjrtMosaicMode::Auto;
  bool multiDevice = false;
  // One-shot monotonic Mosaic disable latch (compile failure or runtime non-finite output).
  // Once set, Mosaic programs are evicted immediately so only one backend stays resident.
  atomic<bool> mosaicDisabled{false};
  string pluginPath;
  string cacheDir;
  Logger* logger = nullptr;
  const LoadedModel* loadedModel = nullptr;

  struct InFlightCompile {
    condition_variable cv;
    bool done = false;
    shared_ptr<DeviceProgram> prog;
    exception_ptr err;
  };
  mutex progMutex;
  unordered_map<ProgramKey, shared_ptr<DeviceProgram>, ProgramKeyHash> programs;
  unordered_map<ProgramKey, shared_ptr<InFlightCompile>, ProgramKeyHash> inFlightCompiles;

  mutable atomic<bool> mosaicSkipLogged{false};

  void evictPrograms(
    bool evictMosaic, bool evictFast, const shared_ptr<SharedLoadedExec>& extraExec = nullptr
  ) {
    vector<shared_ptr<DeviceProgram>> evicted;
    {
      lock_guard<mutex> lk(progMutex);
      for(auto it = programs.begin(); it != programs.end(); ) {
        const bool drop = it->second && ((evictMosaic && it->second->isMosaic) || (evictFast && it->second->usedFastSoftmax));
        if(drop) {
          evicted.push_back(std::move(it->second));
          it = programs.erase(it);
        } else {
          ++it;
        }
      }
    }
    PjrtGlobalRuntime& rt = PjrtGlobalRuntime::instance();
    for(const auto& p : evicted) {
      if(p) rt.evictExecutable(p->exec);
    }
    if(extraExec) {
      rt.evictExecutable(extraExec);
    }
  }

  void tripMosaicFallback(
    const char* stage, const string& detail, const shared_ptr<SharedLoadedExec>& failedExec = nullptr
  ) {
    const bool firstTrip = !mosaicDisabled.exchange(true, memory_order_acq_rel);
    evictPrograms(/*evictMosaic=*/true, /*evictFast=*/false, failedExec);
    if(firstTrip && logger != nullptr) {
      logger->write(
        string("PJRT: WARNING - TPU v6 Mosaic (mode=") +
        NeuralNet::pjrtMosaicModeToString(NeuralNet::resolvePjrtMosaicMode(mosaicMode)) +
        ") failed at " + stage + " (" + detail +
        "); disabling Mosaic for this context and falling back seamlessly to standard StableHLO BF16"
      );
    }
  }

  void tripSafeSoftmaxFallback(const shared_ptr<SharedLoadedExec>& failedExec = nullptr) {
    const bool firstFallback = !safeSoftmaxFallback.exchange(true, memory_order_acq_rel);
    evictPrograms(/*evictMosaic=*/false, /*evictFast=*/true, failedExec);
    if(firstFallback && logger != nullptr) {
      logger->write(
        "PJRT: WARNING - non-finite output detected under pjrtFastSoftmax; "
        "falling back to standard max-subtracted softmax and retrying batch"
      );
    }
  }

  // Stateless O(1) static eligibility (does not depend on runtime fallback -> zero double-compile on fallback).
  bool isMosaicStaticEligible(const PjrtGlobalRuntime& rt, int batchSize) const {
    if(mosaicMode == NeuralNet::PjrtMosaicMode::Off || !useFP16) return false;
    const bool wantSkipLog = (logger != nullptr && mosaicMode != NeuralNet::PjrtMosaicMode::Auto &&
                              !mosaicSkipLogged.load(memory_order_relaxed));
    auto logSkipOnce = [&](const string& why) -> bool {
      if(wantSkipLog && !mosaicSkipLogged.exchange(true, memory_order_acq_rel)) {
        logger->write(
          string("PJRT: TPU v6 Mosaic skipped (requested mode=") +
          NeuralNet::pjrtMosaicModeToString(mosaicMode) + ", reason=" + why +
          "); using standard StableHLO BF16"
        );
      }
      return false;
    };
    if(loadedModel == nullptr || loadedModel->isExternalOnnx)
      return logSkipOnce("external_onnx");
    if(!rt.deviceIsTpuV6Lite)
      return logSkipOnce("deviceKind=" + rt.deviceKind);
    if(nnXLen <= 0 || nnYLen <= 0 || nnXLen > 19 || nnYLen > 19)
      return logSkipOnce("board_exceeds_19x19");
    if(nnXLen * nnYLen < 169)
      return logSkipOnce("boardArea<169");
    if(batchSize <= 0 || batchSize > 256)
      return logSkipOnce("batchSize_out_of_range");
    if(!wantSkipLog) {
      if(!loadedModel->isMosaicArchEligible(nullptr)) return false;
    } else {
      string why;
      if(!loadedModel->isMosaicArchEligible(&why))
        return logSkipOnce(why);
    }
    if(loadedModel->scale8Applied.load(memory_order_acquire))
      return logSkipOnce("scale8_applied");
    return true;
  }

  shared_ptr<DeviceProgram> getOrCompileProgram(
    int deviceIdx, int runBatchSize, bool requireExactNNLen,
    bool forceStandard = false, bool forceSafeSoftmax = false
  ) {
    PjrtGlobalRuntime& rt = PjrtGlobalRuntime::instance();
    rt.ensureInitialized(pluginPath, logger);

    const bool effectiveForceStd = forceStandard || this->mosaicDisabled.load(memory_order_acquire);
    const bool effectiveSafe = forceSafeSoftmax || this->safeSoftmaxFallback.load(memory_order_acquire);
    const bool tryMosaic = !effectiveForceStd && ((runBatchSize % 4) == 0) && isMosaicStaticEligible(rt, runBatchSize);
    // Keep requireExactNNLen, forceStandard, and safeSoftmaxFallback distinct in ProgramKey.
    const ProgramKey key{deviceIdx, runBatchSize, requireExactNNLen, effectiveForceStd, effectiveSafe};

    shared_ptr<InFlightCompile> mySlot;
    shared_ptr<DeviceProgram> existingProg;
    bool waitedInFlight = false;
    {
      unique_lock<mutex> lk(progMutex);
      auto pit = programs.find(key);
      if(pit != programs.end()) {
        existingProg = pit->second;
      } else {
        auto fit = inFlightCompiles.find(key);
        if(fit != inFlightCompiles.end()) {
          auto waitSlot = fit->second;
          waitSlot->cv.wait(lk, [&]() { return waitSlot->done; });
          if(waitSlot->err) rethrow_exception(waitSlot->err);
          existingProg = waitSlot->prog;
          waitedInFlight = true;
        } else {
          mySlot = make_shared<InFlightCompile>();
          inFlightCompiles[key] = mySlot;
        }
      }
    }
    if(existingProg || waitedInFlight) {
      const bool staleMosaic = existingProg && existingProg->isMosaic && this->mosaicDisabled.load(memory_order_acquire);
      const bool staleFast = existingProg && existingProg->usedFastSoftmax && this->safeSoftmaxFallback.load(memory_order_acquire);
      if(!existingProg || staleMosaic || staleFast) {
        const bool nextSafe = effectiveSafe || staleFast || this->safeSoftmaxFallback.load(memory_order_acquire);
        if(effectiveForceStd && (!nextSafe || effectiveSafe)) {
          throw StringError("PJRT: internal error - null standard program");
        }
        existingProg.reset();
        return getOrCompileProgram(deviceIdx, runBatchSize, requireExactNNLen, /*forceStandard=*/true, nextSafe);
      }
      return existingProg;
    }

    shared_ptr<DeviceProgram> built;
    exception_ptr caught;
    try {
      if(deviceIdx < 0 || static_cast<size_t>(deviceIdx) >= rt.devices.size())
        throw StringError("PJRT: deviceIdx out of range: " + Global::intToString(deviceIdx));
      PJRT_Device* dev = rt.devices[static_cast<size_t>(deviceIdx)];

      NeuralNet::StableHloConvertResult conv;
      shared_ptr<SharedLoadedExec> exec;
      vector<PjrtBufferGuard> weightBufs;
      bool builtMosaic = false;
      string mosaicQCacheState = "none";
      const NeuralNet::PjrtMosaicMode resolvedTier = NeuralNet::resolvePjrtMosaicMode(mosaicMode);

      if(tryMosaic) {
        try {
          const bool allowNonPortable = (!multiDevice && deviceIdx == 0);
          shared_ptr<const NeuralNet::MosaicQuantCache> qcache;
          if(resolvedTier != NeuralNet::PjrtMosaicMode::Bf16) {
            qcache = loadedModel->getOrBuildMosaicQuantCache(
              rt, dev, deviceIdx, allowNonPortable, cacheDir, logger
            );
            mosaicQCacheState = qcache->fromDisk ? "hit" : "built";
          }
          conv = NeuralNet::buildMosaicTf3Program(
            loadedModel->modelDesc, qcache.get(), resolvedTier, runBatchSize, nnXLen, nnYLen
          );
          exec = compileOrLoadExecutable(
            rt, conv.mlirText, cacheDir, logger, useFP16, true, nnXLen * nnYLen,
            /*isMosaic=*/true, allowNonPortable
          );
          if(!exec->isPortable && (multiDevice || deviceIdx != 0)) {
            throw StringError("PJRT Mosaic: non-portable executable disallowed on multi-device/secondary chip");
          }
          // Upload Mosaic weights (including S8 buffers) inside try/catch so H2D/S8 rejection falls back cleanly.
          weightBufs = uploadWeightBuffersBatched(rt.api, rt.client, dev, conv.weightParams);
          conv.weightParams.clear();
          conv.weightParams.shrink_to_fit();
          builtMosaic = true;
        } catch(const std::exception& me) {
          weightBufs.clear();
          conv = NeuralNet::StableHloConvertResult();
          shared_ptr<SharedLoadedExec> failedExec = std::move(exec);
          builtMosaic = false;
          this->tripMosaicFallback("build/compile/upload", me.what(), failedExec);
          failedExec.reset();
        }
      }

      if(!builtMosaic) {
        onnx::ModelProto proto;
        if(loadedModel->isExternalOnnx) {
          OnnxModelBuilder::checkRuntimeParams(
            loadedModel->externalOnnx, loadedModel->modelFileName, nnXLen, nnYLen, requireExactNNLen
          );
          if(!proto.ParseFromString(loadedModel->externalOnnx.serializedModel))
            throw StringError("PJRT: failed to parse external ONNX ModelProto");
        } else {
          OnnxModelBuilder::BuildParams bp;
          bp.nnXLen = nnXLen;
          bp.nnYLen = nnYLen;
          bp.requireExactNNLen = requireExactNNLen;
          bp.transformerNHWC = transformerNHWC;
          bp.scale8Applied = loadedModel->scale8Applied.load(memory_order_acquire);
          OnnxModelBuilder::Result builtRes = OnnxModelBuilder::build(loadedModel->modelDesc, bp, logger);
          const bool ok = proto.ParseFromString(builtRes.serializedModel);
          string().swap(builtRes.serializedModel);
          if(!ok) throw StringError("PJRT: failed to parse built ONNX ModelProto");
        }

        NeuralNet::StableHloConvertOptions convOpts;
        convOpts.batchSize = runBatchSize;
        convOpts.useFP16 = useFP16;
        convOpts.collapseMatMul2D = collapseMatMul2D;
        convOpts.isTpuV6 = (rt.deviceKind.find("TPU v6") != std::string::npos);
        convOpts.fastSoftmax = useFP16 && !effectiveSafe && resolveFastSoftmax(fastSoftmaxMode, convOpts.isTpuV6);
        convOpts.outerResidualBF16 = useFP16 && outerResidualBF16;
        conv = NeuralNet::convertOnnxToStableHloText(proto, convOpts);
        if(logger != nullptr && runBatchSize > 8 && conv.minAttnChunkSize > 0 && conv.minAttnChunkSize <= 2) {
          logger->write(
            "PJRT: WARNING - batchSize=" + Global::intToString(runBatchSize) +
            " forces tiny attention chunk size cb=" + Global::intToString(conv.minAttnChunkSize) +
            "; use a multiple of 8 (e.g., 8, 16, 24, 32, 64, 128) for optimal TPU throughput"
          );
        }

        exec = compileOrLoadExecutable(
          rt, conv.mlirText, cacheDir, logger, useFP16, conv.matchedAttnBlocks > 0, nnXLen * nnYLen,
          /*isMosaic=*/false, /*allowNonPortable=*/(!multiDevice && deviceIdx == 0)
        );
        if(!exec->isPortable && deviceIdx != 0)
          throw StringError("PJRT: non-portable fallback executable only supports device 0");
        weightBufs = uploadWeightBuffersBatched(rt.api, rt.client, dev, conv.weightParams);
      }

      built = make_shared<DeviceProgram>();
      built->exec = std::move(exec);
      built->device = dev;
      built->deviceIdx = deviceIdx;
      built->batchSize = runBatchSize;
      built->usesInputMask = conv.usesInputMask;
      built->isMosaic = builtMosaic;
      built->usedFastSoftmax = !builtMosaic && conv.usedStaticAnchorSoftmax;
      built->graphInputs = std::move(conv.graphInputs);
      built->graphOutputs = std::move(conv.graphOutputs);
      built->weightBuffers = std::move(weightBufs);
      if(builtMosaic && logger != nullptr) {
        logger->write(
          string("PJRT: TPU v6 Mosaic active (mode=") +
          NeuralNet::pjrtMosaicModeToString(resolvedTier) +
          ", B=" + Global::intToString(runBatchSize) +
          ", board=" + Global::intToString(nnXLen) + "x" + Global::intToString(nnYLen) +
          ", qcache=" + mosaicQCacheState +
          ", portable=" + (built->exec->isPortable ? "true" : "false") + ")"
        );
      }
      for(size_t i = 0; i < built->graphOutputs.size(); ++i) {
        const string& nm = built->graphOutputs[i].name;
        if(nm == "OutputPolicy") built->idxPolicy = static_cast<int>(i);
        else if(nm == "OutputPolicyPass") built->idxPolicyPass = static_cast<int>(i);
        else if(nm == "OutputValue") built->idxValue = static_cast<int>(i);
        else if(nm == "OutputScoreValue") built->idxScoreValue = static_cast<int>(i);
        else if(nm == "OutputOwnership") built->idxOwnership = static_cast<int>(i);
      }
      if(built->idxPolicy < 0 || built->idxPolicyPass < 0 || built->idxValue < 0 || built->idxScoreValue < 0 || built->idxOwnership < 0) {
        throw StringError("PJRT: ONNX graph is missing one or more required outputs (OutputPolicy/OutputPolicyPass/OutputValue/OutputScoreValue/OutputOwnership)");
      }
      const ModelDesc& md = loadedModel->modelDesc;
      const size_t spatialSize = static_cast<size_t>(nnXLen) * static_cast<size_t>(nnYLen);
      if(md.numPolicyChannels < 1 || md.numScoreValueChannels < 0)
        throw StringError("PJRT: invalid output channel counts in ModelDesc");
      auto checkOutElts = [&](int outIdx, size_t singleElts) {
        const auto& od = built->graphOutputs[static_cast<size_t>(outIdx)];
        const size_t expected = static_cast<size_t>(runBatchSize) * singleElts;
        const size_t actual = od.numElements();
        if(actual != expected) {
          throw StringError(
            "PJRT: graph output '" + od.name + "' has " + Global::uint64ToString(actual) +
            " elements, expected " + Global::uint64ToString(expected) +
            " for batch size " + Global::intToString(runBatchSize)
          );
        }
      };
      checkOutElts(built->idxPolicy, static_cast<size_t>(md.numPolicyChannels) * spatialSize);
      checkOutElts(built->idxPolicyPass, static_cast<size_t>(md.numPolicyChannels));
      checkOutElts(built->idxValue, 3);
      checkOutElts(built->idxScoreValue, static_cast<size_t>(md.numScoreValueChannels));
      checkOutElts(built->idxOwnership, spatialSize);
    } catch(const StringError&) {
      caught = current_exception();
    } catch(const std::exception& e) {
      caught = make_exception_ptr(StringError(e.what()));
    } catch(...) {
      caught = current_exception();
    }

    bool discardedStaleMosaic = false;
    bool discardedStaleFast = false;
    vector<shared_ptr<DeviceProgram>> evictedProgs;
    shared_ptr<SharedLoadedExec> staleExec;
    {
      lock_guard<mutex> lk(progMutex);
      if(!caught) {
        const bool disabledNow = this->mosaicDisabled.load(memory_order_acquire);
        const bool safeLatchedNow = this->safeSoftmaxFallback.load(memory_order_acquire);
        if(disabledNow || effectiveSafe || safeLatchedNow) {
          for(auto it = programs.begin(); it != programs.end(); ) {
            const bool evictM = disabledNow && it->second && it->second->isMosaic;
            const bool evictF = (effectiveSafe || safeLatchedNow) && it->second && it->second->usedFastSoftmax;
            if(evictM || evictF) {
              evictedProgs.push_back(std::move(it->second));
              it = programs.erase(it);
            } else {
              ++it;
            }
          }
        }
        if(disabledNow && built->isMosaic) {
          discardedStaleMosaic = true;
          staleExec = built->exec;
        } else if(safeLatchedNow && built->usedFastSoftmax) {
          discardedStaleFast = true;
          staleExec = built->exec;
        } else {
          const ProgramKey storeKey{
            deviceIdx, runBatchSize, requireExactNNLen,
            effectiveForceStd || disabledNow, effectiveSafe || safeLatchedNow
          };
          programs[storeKey] = built;
          mySlot->prog = built;
        }
      } else {
        mySlot->err = caught;
      }
      mySlot->done = true;
      inFlightCompiles.erase(key);
    }
    for(const auto& ep : evictedProgs) {
      if(ep) rt.evictExecutable(ep->exec);
    }
    evictedProgs.clear();
    if(discardedStaleMosaic || discardedStaleFast) {
      rt.evictExecutable(staleExec);
      built.reset();
      staleExec.reset();
    }
    mySlot->cv.notify_all();
    if(caught) rethrow_exception(caught);
    if(discardedStaleMosaic || discardedStaleFast) {
      const bool nextSafe = effectiveSafe || discardedStaleFast || this->safeSoftmaxFallback.load(memory_order_acquire);
      mySlot.reset();
      return getOrCompileProgram(deviceIdx, runBatchSize, requireExactNNLen, /*forceStandard=*/true, nextSafe);
    }
    const bool lateMosaic = built && built->isMosaic && this->mosaicDisabled.load(memory_order_acquire);
    const bool lateFast = built && built->usedFastSoftmax && this->safeSoftmaxFallback.load(memory_order_acquire);
    if(lateMosaic || lateFast) {
      const bool nextSafe = effectiveSafe || lateFast || this->safeSoftmaxFallback.load(memory_order_acquire);
      shared_ptr<SharedLoadedExec> lateExec = built->exec;
      built.reset();
      mySlot.reset();
      evictPrograms(lateMosaic, lateFast, lateExec);
      lateExec.reset();
      return getOrCompileProgram(deviceIdx, runBatchSize, requireExactNNLen, /*forceStandard=*/true, nextSafe);
    }
    return built;
  }
};

struct ComputeHandle {
  ComputeContext* context = nullptr;
  int maxBatchSize = 1;
  int fp16RunBatchSize = 1;
  bool requireExactNNLen = false;
  int deviceIdx = 0;
  mutable bool isWarmup = false;
  shared_ptr<DeviceProgram> lastProg;
  vector<PJRT_Buffer*> argPtrs;
};

struct InputBuffers {
  int maxBatchSize = 1;
  int allocBatchSize = 1;
  int nnXLen = 0;
  int nnYLen = 0;
  int modelVersion = 0;
  int numSpatialChannels = 0;
  int numGlobalChannels = 0;
  int numMetaChannels = 0;
  int numPolicyChannels = 0;
  int numScoreValueChannels = 0;

  size_t singleInputElts = 0;
  size_t singleGlobalElts = 0;
  size_t singleMetaElts = 0;
  size_t singleMaskElts = 0;

  vector<float> spatialInput;
  vector<float> globalInput;
  vector<float> metaInput;
  vector<float> maskInput;

  vector<float> policyOut;
  vector<float> policyPassOut;
  vector<float> valueOut;
  vector<float> scoreValueOut;
  vector<float> ownershipOut;
  vector<float> policySymScratch;
};

void NeuralNet::globalInitialize() {}

void NeuralNet::globalCleanup() {
  PjrtGlobalRuntime::instance().shutdown();
}

void NeuralNet::printDevices() {
  PjrtGlobalRuntime& rt = PjrtGlobalRuntime::instance();
  rt.ensureInitialized(resolvePluginPath(nullptr), nullptr);
  for(size_t i = 0; i < rt.devices.size(); ++i) {
    string desc = "PJRT device " + Global::uint64ToString(i);
    if(PJRT_HAS_FN(rt.api, PJRT_Device_GetDescription) && PJRT_HAS_FN(rt.api, PJRT_DeviceDescription_ToString)) {
      PJRT_Device_GetDescription_Args ga{};
      ga.struct_size = PJRT_Device_GetDescription_Args_STRUCT_SIZE;
      ga.device = rt.devices[i];
      if(PJRT_Error* e = rt.api->PJRT_Device_GetDescription(&ga)) {
        destroyErrNoThrow(rt.api, e);
      } else {
        PJRT_DeviceDescription_ToString_Args sa{};
        sa.struct_size = PJRT_DeviceDescription_ToString_Args_STRUCT_SIZE;
        sa.device_description = ga.device_description;
        if(PJRT_Error* e2 = rt.api->PJRT_DeviceDescription_ToString(&sa)) {
          destroyErrNoThrow(rt.api, e2);
        } else if(sa.to_string != nullptr) {
          desc.assign(sa.to_string, sa.to_string_size);
        }
      }
    }
    cout << "Found PJRT device " << i << ": " << desc << endl;
  }
}

string NeuralNet::getRuntimeBackendDetail(ConfigParser& cfg) {
  const std::filesystem::path fullPath(resolvePluginPath(&cfg));
  auto matchKind = [](const string& s) -> string {
    const string low = Global::toLower(s);
    if(low.find("tpu") != string::npos) return "tpu";
    if(low.find("cuda") != string::npos) return "cuda";
    if(low.find("rocm") != string::npos) return "rocm";
    if(low.find("cpu") != string::npos) return "cpu";
    return string();
  };
  string kind = matchKind(fullPath.filename().string());
  if(kind.empty() && fullPath.has_parent_path())
    kind = matchKind(fullPath.parent_path().filename().string());
  if(kind == "tpu" && cfg.contains("pjrtMosaicMode")) {
    const NeuralNet::PjrtMosaicMode resolved =
      NeuralNet::resolvePjrtMosaicMode(NeuralNet::parsePjrtMosaicMode(cfg.getString("pjrtMosaicMode")));
    const bool fp16ExplicitOff =
      cfg.contains("pjrtUseFP16") && (cfg.getEnabled("pjrtUseFP16") == enabled_t::False);
    if(!fp16ExplicitOff && resolved != NeuralNet::PjrtMosaicMode::Off && resolved != NeuralNet::PjrtMosaicMode::Bf16) {
      kind += NeuralNet::pjrtMosaicModeToString(resolved);
    }
  }
  return kind;
}

NeuralNet::BatchPolicy NeuralNet::getBatchPolicy(ConfigParser& cfg) {
  (void)cfg;
  return NeuralNet::BatchPolicy::FixedShape;
}

int NeuralNet::getNumEffectiveDevices(ConfigParser& cfg, const vector<int>& gpuIdxByServerThread) {
  (void)cfg;
  set<int> uniq;
  for(int idx : gpuIdxByServerThread) uniq.insert(idx < 0 ? 0 : idx);
  return uniq.empty() ? 1 : static_cast<int>(uniq.size());
}

LoadedModel* NeuralNet::loadModelFile(const string& file, const string& expectedSha256) {
  auto m = make_unique<LoadedModel>();
  m->modelFileName = file;
  if(OnnxModelBuilder::isOnnxFileName(file)) {
    m->isExternalOnnx = true;
    m->externalOnnx = OnnxModelBuilder::load(file, expectedSha256, m->modelDesc, nullptr);
  } else {
    m->isExternalOnnx = false;
    ModelDesc::loadFromFileMaybeGZipped(file, m->modelDesc, expectedSha256);
  }
  return m.release();
}

void NeuralNet::freeLoadedModel(LoadedModel* loadedModel) {
  delete loadedModel;
}

const ModelDesc& NeuralNet::getModelDesc(const LoadedModel* loadedModel) {
  return loadedModel->modelDesc;
}

ComputeContext* NeuralNet::createComputeContext(
  const vector<int>& gpuIdxs,
  Logger* logger,
  int nnXLen,
  int nnYLen,
  const string& homeDataDirOverride,
  enabled_t useFP16Mode,
  const LoadedModel* loadedModel,
  ConfigParser& cfg
) {
  auto ctx = make_unique<ComputeContext>();
  ctx->nnXLen = nnXLen;
  ctx->nnYLen = nnYLen;
  ctx->useFP16 = (useFP16Mode != enabled_t::False);
  ctx->collapseMatMul2D = cfg.contains("pjrtCollapseMatMul2D")
    ? cfg.getBool("pjrtCollapseMatMul2D")
    : true;
  ctx->transformerNHWC = cfg.contains("pjrtTransformerNHWC")
    ? cfg.getBool("pjrtTransformerNHWC")
    : true;
  ctx->fastSoftmaxMode = cfg.contains("pjrtFastSoftmax")
    ? cfg.getEnabled("pjrtFastSoftmax")
    : enabled_t::Auto;
  ctx->outerResidualBF16 = cfg.contains("pjrtOuterResidualBF16")
    ? cfg.getBool("pjrtOuterResidualBF16")
    : false;
  ctx->mosaicMode = cfg.contains("pjrtMosaicMode")
    ? NeuralNet::parsePjrtMosaicMode(cfg.getString("pjrtMosaicMode"))
    : NeuralNet::PjrtMosaicMode::Auto;
  {
    set<int> uniqDevs;
    for(int idx : gpuIdxs) {
      int d = (idx < 0) ? 0 : idx;
      uniqDevs.insert(d);
      if(d != 0) ctx->multiDevice = true;
    }
    if(uniqDevs.size() > 1) ctx->multiDevice = true;
  }
  if(loadedModel->isExternalOnnx && logger != nullptr && cfg.contains("pjrtTransformerNHWC") &&
     ctx->transformerNHWC != loadedModel->externalOnnx.buildParams.transformerNHWC &&
     loadedModel->modelDesc.hasAnyTransformerBlocks()) {
    logger->write(
      "PJRT backend: WARNING - pjrtTransformerNHWC = " + Global::boolToString(ctx->transformerNHWC) +
      " has no effect on a model loaded from a .onnx file. The trunk layout is baked into the graph "
      "(transformerNHWC=" + Global::boolToString(loadedModel->externalOnnx.buildParams.transformerNHWC) + ")."
    );
  }
  ctx->pluginPath = resolvePluginPath(&cfg);
  ctx->cacheDir = resolveCacheDir(&cfg, homeDataDirOverride);
  ctx->logger = logger;
  ctx->loadedModel = loadedModel;
  // Must execute before NNEvaluator snapshots outputScaleMultiplier
  loadedModel->maybeApplyScale8(logger);
  return ctx.release();
}

void NeuralNet::freeComputeContext(ComputeContext* computeContext) {
  delete computeContext;
}

static constexpr int kFp32SmallBatchCap = 8;
static constexpr int kFp32SmallBatchMinMaxB = 16;

static int selectRunBatchSize(const ComputeContext* ctx, int maxBatchSize, int numRows) {
  if(ctx != nullptr && !ctx->useFP16 && ctx->loadedModel != nullptr &&
     !ctx->loadedModel->isExternalOnnx &&
     maxBatchSize > kFp32SmallBatchMinMaxB && numRows <= kFp32SmallBatchCap) {
    return kFp32SmallBatchCap;
  }
  if(ctx != nullptr && ctx->useFP16 &&
     ctx->isMosaicStaticEligible(PjrtGlobalRuntime::instance(), maxBatchSize)) {
    return (maxBatchSize + 3) & ~3;
  }
  return maxBatchSize;
}

ComputeHandle* NeuralNet::createComputeHandle(
  ComputeContext* context,
  const LoadedModel* loadedModel,
  Logger* logger,
  int maxBatchSize,
  bool requireExactNNLen,
  bool inputsUseNHWC,
  int gpuIdxForThisThread,
  int serverThreadIdx
) {
  if(inputsUseNHWC) throw StringError("PJRT backend requires inputsUseNHWC == false (NCHW)");
  // Bound activation tensors at nnMaxBatchSize (attention scores are chunked inside a VMEM
  // while-loop with cb <= 8, so only activation width is bounded here; external .onnx models
  // have no layer descriptions and pass trivially).
  // Ensure PJRT runtime is initialized before selectRunBatchSize queries deviceKind.
  PjrtGlobalRuntime::instance().ensureInitialized(context->pluginPath, logger);
  const int boundBatchSize = selectRunBatchSize(context, maxBatchSize, maxBatchSize);
  {
    const ModelDesc& desc = loadedModel->modelDesc;
    const int64_t numPositions = static_cast<int64_t>(context->nnXLen) * context->nnYLen;
    const int maxChannels = desc.maxChannelsPerPosition();
    ModelDesc::checkMaxBatchSizeFits(
      "PJRT", "its widest activation tensor, with " + Global::intToString(maxChannels) + " values per board position,",
      boundBatchSize, numPositions * maxChannels, TensorLimits::MAX_ELEMENTS_INT32_INDEXED);
  }
  if(loadedModel->isExternalOnnx && logger != nullptr && serverThreadIdx <= 0) {
    const OnnxModelBuilder::BuildParams& params = loadedModel->externalOnnx.buildParams;
    logger->write(Global::strprintf(
      "PJRT backend: using the graph from %s as-is (emitted for %dx%d, requireExactNNLen=%s, "
      "transformerNHWC=%s, scale8Applied=%s)",
      loadedModel->modelFileName.c_str(), params.nnXLen, params.nnYLen,
      Global::boolToString(params.requireExactNNLen).c_str(),
      Global::boolToString(params.transformerNHWC).c_str(),
      Global::boolToString(params.scale8Applied).c_str()
    ));
  }
  auto h = make_unique<ComputeHandle>();
  h->context = context;
  h->maxBatchSize = maxBatchSize;
  h->fp16RunBatchSize = boundBatchSize;
  h->requireExactNNLen = requireExactNNLen;
  h->deviceIdx = (gpuIdxForThisThread < 0) ? 0 : gpuIdxForThisThread;
  // For internal FP32 evaluators with maxBatchSize > 16 (e.g. contribute nnEval32 capped at
  // <=7 rows), precompile batch 8 and compile maxBatchSize lazily only if >8 rows arrive.
  const int initBatchSize = selectRunBatchSize(context, maxBatchSize, 1);
  const bool initSafe = context->safeSoftmaxFallback.load(memory_order_acquire);
  h->lastProg = context->getOrCompileProgram(h->deviceIdx, initBatchSize, requireExactNNLen, /*forceStandard=*/false, initSafe);
  return h.release();
}

void NeuralNet::freeComputeHandle(ComputeHandle* computeHandle) {
  delete computeHandle;
}

bool NeuralNet::isUsingFP16(const ComputeHandle* computeHandle) {
  return computeHandle->context->useFP16;
}

bool NeuralNet::setIsWarmup(const ComputeHandle* computeHandle, bool isWarmup) {
  bool prev = computeHandle->isWarmup;
  computeHandle->isWarmup = isWarmup;
  return prev;
}

NeuralNet::WarmupConfig NeuralNet::getWarmupConfig(const ComputeHandle* computeHandle) {
  (void)computeHandle;
  return NeuralNet::WarmupConfig();
}

InputBuffers* NeuralNet::createInputBuffers(
  const LoadedModel* loadedModel, int maxBatchSize, int nnXLen, int nnYLen
) {
  auto b = make_unique<InputBuffers>();
  const ModelDesc& md = loadedModel->modelDesc;
  b->maxBatchSize = maxBatchSize;
  const bool mayPadMosaic = !loadedModel->isExternalOnnx && loadedModel->isMosaicArchEligible() &&
    nnXLen > 0 && nnYLen > 0 && nnXLen <= 19 && nnYLen <= 19 && (nnXLen * nnYLen >= 169) &&
    maxBatchSize > 0 && maxBatchSize <= 256;
  b->allocBatchSize = mayPadMosaic ? ((maxBatchSize + 3) & ~3) : maxBatchSize;
  b->nnXLen = nnXLen;
  b->nnYLen = nnYLen;
  b->modelVersion = md.modelVersion;
  b->numSpatialChannels = NNModelVersion::getNumSpatialFeatures(md.modelVersion);
  b->numGlobalChannels = NNModelVersion::getNumGlobalFeatures(md.modelVersion);
  b->numMetaChannels = (md.metaEncoderVersion > 0) ? NNModelVersion::getNumInputMetaChannels(md.metaEncoderVersion) : 0;
  b->numPolicyChannels = md.numPolicyChannels;
  b->numScoreValueChannels = md.numScoreValueChannels;

  const size_t spatialSize = static_cast<size_t>(nnXLen) * static_cast<size_t>(nnYLen);
  b->singleInputElts = static_cast<size_t>(b->numSpatialChannels) * spatialSize;
  b->singleGlobalElts = static_cast<size_t>(b->numGlobalChannels);
  b->singleMetaElts = static_cast<size_t>(b->numMetaChannels);
  b->singleMaskElts = spatialSize;

  const size_t allocB = static_cast<size_t>(b->allocBatchSize);
  b->spatialInput.resize(allocB * b->singleInputElts, 0.0f);
  b->globalInput.resize(allocB * b->singleGlobalElts, 0.0f);
  if(b->singleMetaElts > 0) b->metaInput.resize(allocB * b->singleMetaElts, 0.0f);
  b->maskInput.resize(allocB * b->singleMaskElts, 0.0f);

  b->policyOut.resize(allocB * static_cast<size_t>(b->numPolicyChannels) * spatialSize, 0.0f);
  b->policyPassOut.resize(allocB * static_cast<size_t>(b->numPolicyChannels), 0.0f);
  b->valueOut.resize(allocB * 3, 0.0f);
  b->scoreValueOut.resize(allocB * static_cast<size_t>(b->numScoreValueChannels), 0.0f);
  b->ownershipOut.resize(allocB * spatialSize, 0.0f);
  b->policySymScratch.resize(spatialSize, 0.0f);
  return b.release();
}

void NeuralNet::freeInputBuffers(InputBuffers* inputBuffers) {
  delete inputBuffers;
}

void NeuralNet::getOutput(
  ComputeHandle* computeHandle,
  InputBuffers* buffers,
  int numBatchEltsFilled,
  NNResultBuf** inputBufs,
  vector<NNOutput*>& outputs
) {
  if(numBatchEltsFilled <= 0) return;
  if(numBatchEltsFilled > computeHandle->maxBatchSize)
    throw StringError("PJRT: numBatchEltsFilled exceeds maxBatchSize");
  ComputeContext* ctx = computeHandle->context;

  // useFP16 == true uses precomputed FixedShape runBatchSize (O(1) hot path);
  // useFP16 == false (nnEval32) lazily caps tiny batches to B=8 when maxBatchSize > 16.
  const int runBatchSize = ctx->useFP16
    ? computeHandle->fp16RunBatchSize
    : selectRunBatchSize(ctx, computeHandle->maxBatchSize, numBatchEltsFilled);
  if(runBatchSize > buffers->allocBatchSize)
    throw StringError("PJRT: runBatchSize exceeds InputBuffers allocBatchSize");
  if(static_cast<size_t>(numBatchEltsFilled) > outputs.size())
    throw StringError("PJRT: outputs vector smaller than numBatchEltsFilled");

  const bool mosaicDisabledNow = ctx->mosaicDisabled.load(memory_order_acquire);
  const bool useSafeSoftmax = ctx->safeSoftmaxFallback.load(memory_order_acquire);
  shared_ptr<DeviceProgram> prog = computeHandle->lastProg;
  if(!prog || prog->batchSize != runBatchSize ||
     (mosaicDisabledNow && prog->isMosaic) ||
     (useSafeSoftmax && prog->usedFastSoftmax)) {
    if((mosaicDisabledNow && prog && prog->isMosaic) || (useSafeSoftmax && prog && prog->usedFastSoftmax)) {
      prog.reset();
      computeHandle->lastProg.reset();
    }
    prog = ctx->getOrCompileProgram(
      computeHandle->deviceIdx, runBatchSize, computeHandle->requireExactNNLen,
      mosaicDisabledNow, useSafeSoftmax
    );
    computeHandle->lastProg = prog;
  }

  const int nnXLen = buffers->nnXLen;
  const int nnYLen = buffers->nnYLen;
  const size_t spatialSize = static_cast<size_t>(nnXLen) * static_cast<size_t>(nnYLen);
  const int numRows = numBatchEltsFilled;

  // Pack valid rows with NCHW symmetry
  for(int row = 0; row < numRows; ++row) {
    const NNResultBuf* inBuf = inputBufs[row];
    SymmetryHelpers::copyInputsWithSymmetry(
      inBuf->rowSpatialBuf.data(),
      buffers->spatialInput.data() + static_cast<size_t>(row) * buffers->singleInputElts,
      1, nnYLen, nnXLen, buffers->numSpatialChannels, false, inBuf->symmetry
    );
    std::memcpy(
      buffers->globalInput.data() + static_cast<size_t>(row) * buffers->singleGlobalElts,
      inBuf->rowGlobalBuf.data(),
      buffers->singleGlobalElts * sizeof(float)
    );
    if(buffers->singleMetaElts > 0) {
      float* dstMeta = buffers->metaInput.data() + static_cast<size_t>(row) * buffers->singleMetaElts;
      if(inBuf->hasRowMeta) {
        std::memcpy(dstMeta, inBuf->rowMetaBuf.data(), buffers->singleMetaElts * sizeof(float));
      } else {
        std::memset(dstMeta, 0, buffers->singleMetaElts * sizeof(float));
      }
    }
  }

  // Copy-Row-0 padding for [numRows, runBatchSize)
  for(int row = numRows; row < runBatchSize; ++row) {
    std::memcpy(
      buffers->spatialInput.data() + static_cast<size_t>(row) * buffers->singleInputElts,
      buffers->spatialInput.data(),
      buffers->singleInputElts * sizeof(float)
    );
    std::memcpy(
      buffers->globalInput.data() + static_cast<size_t>(row) * buffers->singleGlobalElts,
      buffers->globalInput.data(),
      buffers->singleGlobalElts * sizeof(float)
    );
    if(buffers->singleMetaElts > 0) {
      std::memcpy(
        buffers->metaInput.data() + static_cast<size_t>(row) * buffers->singleMetaElts,
        buffers->metaInput.data(),
        buffers->singleMetaElts * sizeof(float)
      );
    }
  }

  bool needOwnership = false;
  for(int row = 0; row < numRows; ++row) {
    if(outputs[row]->whiteOwnerMap != nullptr) { needOwnership = true; break; }
  }

  bool maskFilled = false;
  PjrtGlobalRuntime& rt = PjrtGlobalRuntime::instance();
  auto runDeviceExec = [&](const shared_ptr<DeviceProgram>& activeProg) {
    if(activeProg->usesInputMask && !maskFilled) {
      for(int row = 0; row < runBatchSize; ++row) {
        std::memcpy(
          buffers->maskInput.data() + static_cast<size_t>(row) * spatialSize,
          buffers->spatialInput.data() + static_cast<size_t>(row) * buffers->singleInputElts,
          spatialSize * sizeof(float)
        );
      }
      maskFilled = true;
    }

    // Upload active dynamic inputs (H2D) and assemble execute argument list
    vector<PjrtBufferGuard> dynInputs;
    dynInputs.reserve(activeProg->graphInputs.size());
    for(const auto& gi : activeProg->graphInputs) {
      const vector<float>* srcVec = nullptr;
      if(gi.name == "InputSpatial") srcVec = &buffers->spatialInput;
      else if(gi.name == "InputGlobal") srcVec = &buffers->globalInput;
      else if(gi.name == "InputMeta") srcVec = &buffers->metaInput;
      else if(gi.name == "InputMask") srcVec = &buffers->maskInput;
      else throw StringError("PJRT: unexpected graph input tensor: " + gi.name);
      if(gi.numElements() > srcVec->size()) {
        throw StringError(
          "PJRT: graph input '" + gi.name + "' requires " + Global::uint64ToString(gi.numElements()) +
          " elements, exceeding host buffer size " + Global::uint64ToString(srcVec->size())
        );
      }
      dynInputs.push_back(uploadBufferToDevice(rt.api, rt.client, activeProg->device, srcVec->data(), gi.dims, NeuralNet::PjrtDType::F32));
    }

    auto& argPtrs = computeHandle->argPtrs;
    argPtrs.clear();
    argPtrs.reserve(dynInputs.size() + activeProg->weightBuffers.size());
    for(const auto& b : dynInputs) argPtrs.push_back(b.ptr);
    for(const auto& w : activeProg->weightBuffers) argPtrs.push_back(w.ptr);

    const size_t numOuts = activeProg->graphOutputs.size();
    vector<PJRT_Buffer*> rawOutBufs(numOuts, nullptr);
    // Pre-reserve outGuards before Execute so wrapping rawOutBufs is noexcept and stack unwinding
    // destroys in strict reverse order: d2hEvents -> execCompleteEv -> outGuards -> dynInputs.
    vector<PjrtBufferGuard> outGuards;
    outGuards.reserve(numOuts);
    PJRT_Buffer* const* argListPerDev[1] = { argPtrs.data() };
    PJRT_Buffer** outListPerDev[1] = { rawOutBufs.data() };
    PJRT_Event* execCompleteRaw = nullptr;

    PJRT_ExecuteOptions execOpts{};
    execOpts.struct_size = PJRT_ExecuteOptions_STRUCT_SIZE;

    PJRT_LoadedExecutable_Execute_Args exArgs{};
    exArgs.struct_size = PJRT_LoadedExecutable_Execute_Args_STRUCT_SIZE;
    exArgs.executable = activeProg->exec->exec;
    exArgs.options = &execOpts;
    exArgs.argument_lists = argListPerDev;
    exArgs.num_devices = 1;
    exArgs.num_args = argPtrs.size();
    exArgs.output_lists = outListPerDev;
    exArgs.device_complete_events = &execCompleteRaw;
    exArgs.execute_device = activeProg->exec->isPortable ? activeProg->device : nullptr;
    checkPjrtError(rt.api, rt.api->PJRT_LoadedExecutable_Execute(&exArgs), "PJRT_LoadedExecutable_Execute");

    for(size_t i = 0; i < numOuts; ++i) outGuards.emplace_back(rt.api, rawOutBufs[i]);
    PjrtEventGuard execCompleteEv(rt.api, execCompleteRaw);

    // Launch concurrent explicit Tiled D2H transfers (exact runBatchSize bytes)
    vector<PjrtEventGuard> d2hEvents;
    d2hEvents.reserve(5);
    auto enqueueD2H = [&](int outIdx, vector<float>& dstBuf) {
      if(outIdx < 0) return;
      const auto& desc = activeProg->graphOutputs[static_cast<size_t>(outIdx)];
      const size_t nElts = desc.numElements();
      if(dstBuf.size() < nElts) dstBuf.resize(nElts, 0.0f);
      d2hEvents.push_back(launchTiledD2H(rt.api, outGuards[static_cast<size_t>(outIdx)].ptr, desc.dims, dstBuf.data(), nElts * sizeof(float)));
    };
    enqueueD2H(activeProg->idxPolicy, buffers->policyOut);
    enqueueD2H(activeProg->idxPolicyPass, buffers->policyPassOut);
    enqueueD2H(activeProg->idxValue, buffers->valueOut);
    enqueueD2H(activeProg->idxScoreValue, buffers->scoreValueOut);
    if(needOwnership) enqueueD2H(activeProg->idxOwnership, buffers->ownershipOut);

    for(auto& ev : d2hEvents) ev.awaitOrThrow("PJRT_Event_Await(D2H)");
    execCompleteEv.awaitOrThrow("PJRT_Event_Await(Execute)");
  };

  auto hasAnyNonFiniteOutput = [&]() -> bool {
    const size_t nRowsSz = static_cast<size_t>(numRows);
    const size_t polChSz = static_cast<size_t>(buffers->numPolicyChannels);
    const size_t svChSz = static_cast<size_t>(buffers->numScoreValueChannels);
    return
      hasNonFiniteF32(buffers->valueOut, nRowsSz * 3) ||
      hasNonFiniteF32(buffers->policyPassOut, nRowsSz * polChSz) ||
      hasNonFiniteF32(buffers->scoreValueOut, nRowsSz * svChSz) ||
      hasNonFiniteF32(buffers->policyOut, nRowsSz * polChSz * spatialSize) ||
      (needOwnership && hasNonFiniteF32(buffers->ownershipOut, nRowsSz * spatialSize));
  };

  // Tier 1 -> Tier 2: One-shot monotonic fallback for Mosaic runtime execute/D2H exceptions or non-finite outputs.
  // Releases local and per-handle Mosaic refs BEFORE compiling/uploading standard BF16 (single-backend peak HBM).
  if(prog->isMosaic) {
    string mosaicFailDetail;
    try {
      runDeviceExec(prog);
      if(hasAnyNonFiniteOutput()) {
        mosaicFailDetail = "non-finite output detected";
      }
    } catch(const std::exception& me) {
      mosaicFailDetail = string("runtime execute/D2H error: ") + me.what();
    }
    if(!mosaicFailDetail.empty()) {
      shared_ptr<SharedLoadedExec> failedExec = prog->exec;
      prog.reset();
      computeHandle->lastProg.reset();
      ctx->tripMosaicFallback("runtime", mosaicFailDetail, failedExec);
      failedExec.reset();
      const bool safeNow = ctx->safeSoftmaxFallback.load(memory_order_acquire);
      shared_ptr<DeviceProgram> stdProg = ctx->getOrCompileProgram(
        computeHandle->deviceIdx, runBatchSize, computeHandle->requireExactNNLen,
        /*forceStandard=*/true, safeNow
      );
      computeHandle->lastProg = stdProg;
      runDeviceExec(stdProg);
      prog = stdProg;
    }
  } else {
    runDeviceExec(prog);
  }

  // Tier 2 -> Tier 3: Host-side bit-level non-finite sentinel for unshifted attention softmax.
  // Also covers a Tier-1 Mosaic fallback that landed on a standard fast-softmax program.
  // Releases & evicts fast-softmax HBM buffers BEFORE compiling safe softmax (single-backend peak HBM).
  if(prog->usedFastSoftmax && hasAnyNonFiniteOutput()) {
    shared_ptr<SharedLoadedExec> failedExec = prog->exec;
    prog.reset();
    computeHandle->lastProg.reset();
    ctx->tripSafeSoftmaxFallback(failedExec);
    failedExec.reset();
    prog = ctx->getOrCompileProgram(
      computeHandle->deviceIdx, runBatchSize, computeHandle->requireExactNNLen,
      /*forceStandard=*/true, /*forceSafeSoftmax=*/true
    );
    computeHandle->lastProg = prog;
    runDeviceExec(prog);
  }

  // Decode v3..v16 raw logits into NNOutput
  const int numPolCh = buffers->numPolicyChannels;
  const int numSvCh = buffers->numScoreValueChannels;

  for(int row = 0; row < numRows; ++row) {
    NNOutput* out = outputs[row];
    const int sym = inputBufs[row]->symmetry;
    out->nnXLen = nnXLen;
    out->nnYLen = nnYLen;

    const float* polRow = buffers->policyOut.data() + static_cast<size_t>(row) * static_cast<size_t>(numPolCh) * spatialSize;
    const float* passRow = buffers->policyPassOut.data() + static_cast<size_t>(row) * static_cast<size_t>(numPolCh);
    const bool hasOptimism = (numPolCh == 2 || (numPolCh == 4 && buffers->modelVersion >= 16));
    const float opt = static_cast<float>(inputBufs[row]->policyOptimism);

    const float* polSrc = polRow;
    float passLogit = passRow[0];
    if(hasOptimism && opt != 0.0f) {
      const float* optRow = polRow + spatialSize;
      for(size_t i = 0; i < spatialSize; ++i) {
        buffers->policySymScratch[i] = polRow[i] + (optRow[i] - polRow[i]) * opt;
      }
      polSrc = buffers->policySymScratch.data();
      passLogit = passRow[0] + (passRow[1] - passRow[0]) * opt;
    }
    SymmetryHelpers::copyOutputsWithSymmetry(polSrc, out->policyProbs, 1, nnYLen, nnXLen, sym);
    out->policyProbs[spatialSize] = passLogit;

    const float* valRow = buffers->valueOut.data() + static_cast<size_t>(row) * 3;
    out->whiteWinProb = valRow[0];
    out->whiteLossProb = valRow[1];
    out->whiteNoResultProb = valRow[2];

    const float* svRow = buffers->scoreValueOut.data() + static_cast<size_t>(row) * static_cast<size_t>(numSvCh);
    out->whiteScoreMean = (numSvCh >= 1) ? svRow[0] : 0.0f;
    out->whiteScoreMeanSq = (numSvCh >= 2) ? svRow[1] : 0.0f;
    out->whiteLead = (numSvCh >= 4) ? svRow[2] : 0.0f;
    out->varTimeLeft = (numSvCh >= 4) ? svRow[3] : 0.0f;
    out->shorttermWinlossError = (numSvCh >= 6) ? svRow[4] : 0.0f;
    out->shorttermScoreError = (numSvCh >= 6) ? svRow[5] : 0.0f;

    if(out->whiteOwnerMap != nullptr && prog->idxOwnership >= 0) {
      const float* ownRow = buffers->ownershipOut.data() + static_cast<size_t>(row) * spatialSize;
      SymmetryHelpers::copyOutputsWithSymmetry(ownRow, out->whiteOwnerMap, 1, nnYLen, nnXLen, sym);
    }
  }
}

bool NeuralNet::testEvaluateConv(
  const ConvLayerDesc* desc,
  int batchSize,
  int nnXLen,
  int nnYLen,
  bool useFP16,
  bool useNHWC,
  const std::vector<float>& inputBuffer,
  std::vector<float>& outputBuffer
) {
  (void)desc; (void)batchSize; (void)nnXLen; (void)nnYLen; (void)useFP16; (void)useNHWC; (void)inputBuffer; (void)outputBuffer;
  return false;
}

bool NeuralNet::testEvaluateBatchNorm(
  const BatchNormLayerDesc* desc,
  int batchSize,
  int nnXLen,
  int nnYLen,
  bool useFP16,
  bool useNHWC,
  const std::vector<float>& inputBuffer,
  const std::vector<float>& maskBuffer,
  std::vector<float>& outputBuffer
) {
  (void)desc; (void)batchSize; (void)nnXLen; (void)nnYLen; (void)useFP16; (void)useNHWC; (void)inputBuffer; (void)maskBuffer; (void)outputBuffer;
  return false;
}

bool NeuralNet::testEvaluateResidualBlock(
  const ResidualBlockDesc* desc,
  int batchSize,
  int nnXLen,
  int nnYLen,
  bool useFP16,
  bool useNHWC,
  const std::vector<float>& inputBuffer,
  const std::vector<float>& maskBuffer,
  std::vector<float>& outputBuffer
) {
  (void)desc; (void)batchSize; (void)nnXLen; (void)nnYLen; (void)useFP16; (void)useNHWC; (void)inputBuffer; (void)maskBuffer; (void)outputBuffer;
  return false;
}

bool NeuralNet::testEvaluateGlobalPoolingResidualBlock(
  const GlobalPoolingResidualBlockDesc* desc,
  int batchSize,
  int nnXLen,
  int nnYLen,
  bool useFP16,
  bool useNHWC,
  const std::vector<float>& inputBuffer,
  const std::vector<float>& maskBuffer,
  std::vector<float>& outputBuffer
) {
  (void)desc; (void)batchSize; (void)nnXLen; (void)nnYLen; (void)useFP16; (void)useNHWC; (void)inputBuffer; (void)maskBuffer; (void)outputBuffer;
  return false;
}

#endif  // USE_PJRT_BACKEND
