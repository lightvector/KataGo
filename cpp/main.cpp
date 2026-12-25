#include "main.h"

#include "core/os.h"
#include "core/mainargs.h"

#ifdef NO_GIT_REVISION
#define GIT_REVISION "<omitted>"
#else
// Angle-bracket (not quoted) include so this resolves ONLY via the -I search
// paths, where the build dir's freshly-generated program/gitinfo.h lives. A
// quoted include would search main.cpp's own directory first and pick up a
// stale in-source cpp/program/gitinfo.h left over from an in-source build.
#include <program/gitinfo.h>
#endif

#ifdef USE_ROCM_BACKEND
#include <hip/hip_version.h>
#endif

#include <sstream>

//------------------------
#include "core/using.h"
//------------------------

static void printHelp(const vector<string>& args) {
  cout << endl;
  if(args.size() >= 1)
    cout << "Usage: " << args[0] << " SUBCOMMAND ";
  else
    cout << "Usage: " << "./katago" << " SUBCOMMAND ";
  cout << endl;

  cout << R"%%(
---Common subcommands------------------

gtp : Runs GTP engine that can be plugged into any standard Go GUI for play/analysis.
benchmark : Test speed with different numbers of search threads.
genconfig : User-friendly interface to generate a config with rules and automatic performance tuning.

contribute : Connect to online distributed KataGo training and run perpetually contributing selfplay games.
distserver : (For engines built with a normal backend) serve neural net evals over TCP to engines built with -DUSE_BACKEND=DISTRIBUTED.

match : Run self-play match games based on a config, more efficient than gtp due to batching.
version : Print version and exit.

analysis : Runs an engine designed to analyze entire games in parallel.
tuner : (OpenCL only) Run tuning to find and optimize parameters that work on your GPU.

---Selfplay training subcommands---------

selfplay : Play selfplay games and generate training data.
gatekeeper : Poll directory for new nets and match them against the latest net so far.

---Testing/debugging subcommands-------------
evalsgf : Utility/debug tool, analyze a single position of a game from an SGF file.
searchentropyanalysis : Analyze search entropy across test datasets.
selfplaysurprisedump : Run selfplay games with a fixed model and dump per-position policy/value surprise stats to csv.

benchmarknn : Benchmark raw neural net forward throughput, without search.
testgpuerror : Print the average error of the neural net between current config and fp32 config.
testbackendreference : Test backend absolute outputs against compiled-in blended reference data.
dumponnx : (TensorRT/ONNX only) Write out the ONNX graph KataGo builds for a model.

runtests : Test important board algorithms and datastructures
runnnlayertests : Test a few subcomponents of the current neural net backend
runonnxmodelfiletests : (TensorRT/ONNX only) Test the .onnx model file reader

runnnontinyboardtest : Run neural net on a tiny board and dump result to stdout
runnnsymmetriestest : Run neural net on a hardcoded rectangle board and dump symmetries result
runownershiptests : Run neural net search on some hardcoded positions and print avg ownership

runoutputtests : Run a bunch of things and dump details to stdout
runsearchtests : Run a bunch of things using a neural net and dump details to stdout
runsearchtestsv3 : Run a bunch more things using a neural net and dump details to stdout
runsearchtestsv8 : Run a bunch more things using a neural net and dump details to stdout
runsearchtestsv9 : Run a bunch more things using a neural net and dump details to stdout
runselfplayinittests : Run some tests involving selfplay training init using a neural net and dump details to stdout
runsekitrainwritetests : Run some tests involving seki train output

)%%" << endl;
}

static int handleSubcommand(const string& subcommand, const vector<string>& args) {
  vector<string> subArgs(args.begin()+1,args.end());
  if(subcommand == "analysis")
    return MainCmds::analysis(subArgs);
  else if(subcommand == "benchmark")
    return MainCmds::benchmark(subArgs);
  else if(subcommand == "benchmarknn")
    return MainCmds::benchmarknn(subArgs);
  else if(subcommand == "contribute")
    return MainCmds::contribute(subArgs);
  else if(subcommand == "evalsgf")
    return MainCmds::evalsgf(subArgs);
  else if(subcommand == "gatekeeper")
    return MainCmds::gatekeeper(subArgs);
  else if(subcommand == "genconfig")
    return MainCmds::genconfig(subArgs,args[0]);
  else if(subcommand == "gtp")
    return MainCmds::gtp(subArgs);
  else if(subcommand == "distserver")
    return MainCmds::distserver(subArgs);
  else if(subcommand == "tuner")
    return MainCmds::tuner(subArgs);
  else if(subcommand == "match")
    return MainCmds::match(subArgs);
  else if(subcommand == "selfplay")
    return MainCmds::selfplay(subArgs);
  else if(subcommand == "testgpuerror")
    return MainCmds::testgpuerror(subArgs);
  else if(subcommand == "testbackendreference")
    return MainCmds::testbackendreference(subArgs);
  else if(subcommand == "dumponnx")
    return MainCmds::dumponnx(subArgs);
  else if(subcommand == "runtests")
    return MainCmds::runtests(subArgs);
  else if(subcommand == "runnnlayertests")
    return MainCmds::runnnlayertests(subArgs);
  else if(subcommand == "runnnontinyboardtest")
    return MainCmds::runnnontinyboardtest(subArgs);
  else if(subcommand == "runnnsymmetriestest")
    return MainCmds::runnnsymmetriestest(subArgs);
  else if(subcommand == "runownershiptests")
    return MainCmds::runownershiptests(subArgs);
  else if(subcommand == "runoutputtests")
    return MainCmds::runoutputtests(subArgs);
  else if(subcommand == "runsearchtests")
    return MainCmds::runsearchtests(subArgs);
  else if(subcommand == "runsearchtestsv3")
    return MainCmds::runsearchtestsv3(subArgs);
  else if(subcommand == "runsearchtestsv8")
    return MainCmds::runsearchtestsv8(subArgs);
  else if(subcommand == "runsearchtestsv9")
    return MainCmds::runsearchtestsv9(subArgs);
  else if(subcommand == "runselfplayinittests")
    return MainCmds::runselfplayinittests(subArgs);
  else if(subcommand == "runselfplayinitstattests")
    return MainCmds::runselfplayinitstattests(subArgs);
  else if(subcommand == "runsekitrainwritetests")
    return MainCmds::runsekitrainwritetests(subArgs);
  else if(subcommand == "runnnonmanyposestest")
    return MainCmds::runnnonmanyposestest(subArgs);
  else if(subcommand == "runnnbatchingtest")
    return MainCmds::runnnbatchingtest(subArgs);
  else if(subcommand == "runtinynntests")
    return MainCmds::runtinynntests(subArgs);
  else if(subcommand == "runnnevalcanarytests")
    return MainCmds::runnnevalcanarytests(subArgs);
  else if(subcommand == "runonnxmodelfiletests")
    return MainCmds::runonnxmodelfiletests(subArgs);
  else if(subcommand == "runconfigtests")
    return MainCmds::runconfigtests(subArgs);
  else if(subcommand == "samplesgfs")
    return MainCmds::samplesgfs(subArgs);
  else if(subcommand == "dataminesgfs")
    return MainCmds::dataminesgfs(subArgs);
  else if(subcommand == "genbook")
    return MainCmds::genbook(subArgs);
  else if(subcommand == "writebook")
    return MainCmds::writebook(subArgs);
  else if(subcommand == "checkbook")
    return MainCmds::checkbook(subArgs);
  else if(subcommand == "booktoposes")
    return MainCmds::booktoposes(subArgs);
  else if(subcommand == "comparebooks")
    return MainCmds::comparebooks(subArgs);
  else if(subcommand == "findbookbottlenecks")
    return MainCmds::findbookbottlenecks(subArgs);
  else if(subcommand == "mergebookreeval")
    return MainCmds::mergebookreeval(subArgs);
  else if(subcommand == "trystartposes")
    return MainCmds::trystartposes(subArgs);
  else if(subcommand == "viewstartposes")
    return MainCmds::viewstartposes(subArgs);
  else if(subcommand == "checksgfhintpolicy")
    return MainCmds::checksgfhintpolicy(subArgs);
  else if(subcommand == "genposesfromselfplayinit")
    return MainCmds::genposesfromselfplayinit(subArgs);
  else if(subcommand == "writetrainingdata")
    return MainCmds::writetrainingdata(subArgs);
  else if(subcommand == "sampleinitializations")
    return MainCmds::sampleinitializations(subArgs);
  else if(subcommand == "evalrandominits")
    return MainCmds::evalrandominits(subArgs);
  else if(subcommand == "searchentropyanalysis")
    return MainCmds::searchentropyanalysis(subArgs);
  else if(subcommand == "selfplaysurprisedump")
    return MainCmds::selfplaysurprisedump(subArgs);
  else if(subcommand == "runbeginsearchspeedtest")
    return MainCmds::runbeginsearchspeedtest(subArgs);
  else if(subcommand == "runownershipspeedtest")
    return MainCmds::runownershipspeedtest(subArgs);
  else if(subcommand == "runsleeptest")
    return MainCmds::runsleeptest(subArgs);
  else if(subcommand == "printclockinfo")
    return MainCmds::printclockinfo(subArgs);
  else if(subcommand == "sandbox")
    return MainCmds::sandbox();
  else if(subcommand == "version") {
    cout << Version::getKataGoVersionFullInfo() << std::flush;
    return 0;
  }
  else {
    cout << "Unknown subcommand: " << subcommand << endl;
    printHelp(args);
    return 1;
  }
  return 0;
}


int main(int argc, const char* const* argv) {
  vector<string> args = MainArgs::getCommandLineArgsUTF8(argc,argv);
  MainArgs::makeCoutAndCerrAcceptUTF8();

  if(args.size() < 2) {
    printHelp(args);
    return 0;
  }
  string cmdArg = string(args[1]);
  if(cmdArg == "-h" || cmdArg == "--h" || cmdArg == "-help" || cmdArg == "--help" || cmdArg == "help") {
    printHelp(args);
    return 0;
  }

#if defined(OS_IS_WINDOWS)
  //On windows, uncaught exceptions reaching toplevel don't normally get printed out,
  //so explicitly catch everything and print
  int result;
  try {
    result = handleSubcommand(cmdArg, args);
  }
  catch(std::exception& e) {
    cerr << "Uncaught exception: " << e.what() << endl;
    return 1;
  }
  catch(...) {
    cerr << "Uncaught exception that is not a std::exception... exiting due to unknown error" << endl;
    return 1;
  }
  return result;
#else
  return handleSubcommand(cmdArg, args);
#endif
}


string Version::getKataGoVersion() {
  return string("1.19.0");
}

string Version::getKataGoVersionForHelp() {
  return string("KataGo v1.19.0");
}

int Version::parseVersionNumberForTrainingData(const string& version) {
  vector<string> pieces = Global::split(version,'.');
  int major, minor, patch;
  if(pieces.size() != 3 ||
     !Global::tryStringToInt(pieces[0],major) || !Global::tryStringToInt(pieces[1],minor) || !Global::tryStringToInt(pieces[2],patch) ||
     major < 0 || minor < 0 || minor >= 100 || patch < 0 || patch >= 100)
    throw StringError("Could not parse KataGo version for training data: " + version);
  return major * 10000 + minor * 100 + patch;
}

int Version::getKataGoVersionNumberForTrainingData() {
  static const int versionNumber = Version::parseVersionNumberForTrainingData(Version::getKataGoVersion());
  return versionNumber;
}

//Codes are permanent once released: never reuse or renumber one, only add new ones.
int Version::getBackendCodeForTrainingData() {
#if defined(USE_CUDA_BACKEND)
  return 1;
#elif defined(USE_TENSORRT_BACKEND)
  return 2;
#elif defined(USE_ROCM_BACKEND)
  return 3;
#elif defined(USE_METAL_BACKEND)
  return 4;
#elif defined(USE_OPENCL_BACKEND)
  return 5;
#elif defined(USE_EIGEN_BACKEND)
  return 6;
#elif defined(USE_ONNX_BACKEND)
  return 7;
#elif defined(USE_DUMMY_BACKEND)
  return 8;
#elif defined(USE_DISTRIBUTED_BACKEND)
  return 9;
#else
  #error "No training data backend code for this backend, add one to Version::getBackendCodeForTrainingData"
#endif
}

string Version::getKataGoVersionFullInfo() {
  ostringstream out;
  out << Version::getKataGoVersionForHelp() << endl;
  out << "Git revision: " << Version::getGitRevision() << endl;
  out << "Compile Time: " << __DATE__ << " " << __TIME__ << endl;
#if defined(USE_CUDA_BACKEND)
  out << "Using CUDA backend" << endl;
#if defined(CUDA_TARGET_VERSION)
#define STRINGIFY(x) #x
#define STRINGIFY2(x) STRINGIFY(x)
  out << "Compiled with CUDA version " << STRINGIFY2(CUDA_TARGET_VERSION) << endl;
#endif
#elif defined(USE_TENSORRT_BACKEND)
  out << "Using TensorRT backend" << endl;
#elif defined(USE_METAL_BACKEND)
  out << "Using Metal backend" << endl;
#elif defined(USE_OPENCL_BACKEND)
  out << "Using OpenCL backend" << endl;
#elif defined(USE_ROCM_BACKEND)
  out << "Using ROCm backend" << endl;
#if defined(HIP_VERSION_MAJOR) && defined(HIP_VERSION_MINOR) && defined(HIP_VERSION_PATCH)
  out << "Compiled with HIP version " << HIP_VERSION_MAJOR << "." << HIP_VERSION_MINOR << "." << HIP_VERSION_PATCH << endl;
#endif
#elif defined(USE_EIGEN_BACKEND)
  out << "Using Eigen(CPU) backend" << endl;
#elif defined(USE_ONNX_BACKEND)
  out << "Using ONNX Runtime backend" << endl;
#elif defined(USE_DISTRIBUTED_BACKEND)
  out << "Using distributed inference client backend (no local NN; evals are served by remote katago distserver processes)" << endl;
#else
  out << "Using dummy backend" << endl;
#endif

#if defined(USE_AVX2)
  out << "Compiled with AVX2 and FMA instructions" << endl;
#endif
#if defined(COMPILE_MAX_BOARD_LEN)
  out << "Compiled to allow boards of size up to " << COMPILE_MAX_BOARD_LEN << endl;
#endif
#if defined(CACHE_TENSORRT_PLAN) && defined(USE_TENSORRT_BACKEND)
  out << "Compiled with TensorRT plan cache" << endl;
#elif defined(BUILD_DISTRIBUTED)
  out << "Compiled to support contributing to online distributed selfplay" << endl;
#endif

  return out.str();
}

string Version::getGitRevision() {
  return string(GIT_REVISION);
}

string Version::getGitRevisionWithBackend() {
  string s = string(GIT_REVISION);

#if defined(USE_CUDA_BACKEND)
  s += "-cuda";
#elif defined(USE_TENSORRT_BACKEND)
  s += "-trt";
#elif defined(USE_ROCM_BACKEND)
  s += "-rocm";
#elif defined(USE_METAL_BACKEND)
  s += "-metal";
#elif defined(USE_OPENCL_BACKEND)
  s += "-opencl";
#elif defined(USE_EIGEN_BACKEND)
  s += "-eigen";
#elif defined(USE_ONNX_BACKEND)
  s += "-onnx";
#elif defined(USE_DISTRIBUTED_BACKEND)
  s += "-distributed";
#else
  s += "-dummy";
#endif
  return s;
}
