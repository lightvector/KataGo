"""Exercise parallel ZipFile creation with a Linux linker supporting --wrap."""

import shlex
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest


# Hold the first open long enough for a second writer to try opening its file.
# Check for overlap at the libzip boundary even on versions without the race.
DRIVER = r"""
#include "dataio/numpywrite.h"
#include "core/test.h"
#include <atomic>
#include <chrono>
#include <future>
#include <thread>
#include <zip.h>

static std::promise<void> firstOpen;
static std::atomic<int> calls{0};
static std::atomic<bool> opening{false};

extern "C" zip_t* __real_zip_open_from_source(zip_source_t*, int, zip_error_t*);

extern "C" zip_t* __wrap_zip_open_from_source(zip_source_t* source, int flags, zip_error_t* error) {
  testAssert(!opening.exchange(true));
  if(++calls == 1) {
    firstOpen.set_value();
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
  }
  zip_t* archive = __real_zip_open_from_source(source,flags,error);
  opening = false;
  return archive;
}

static void writeArchive(const char* name, char value) {
  ZipFile file(name);
  file.writeBuffer("value",&value,1);
  file.close();
}

int main() {
  auto started = firstOpen.get_future();
  std::thread writer(writeArchive,"first.zip",'a');
  started.wait();
  writeArchive("second.zip",'b');
  writer.join();
  testAssert(calls == 2);
}
"""


@pytest.mark.skipif(sys.platform != "linux", reason="requires linker --wrap")
def test_parallel_zip_open(tmp_path):
    if not shutil.which("c++") or not shutil.which("pkg-config"):
        pytest.skip("requires c++ and pkg-config")
    if subprocess.run(["pkg-config", "--exists", "libzip"]).returncode:
        pytest.skip("requires libzip development files")

    cpp = Path(__file__).resolve().parents[2] / "cpp"
    flags = subprocess.check_output(["pkg-config", "--cflags", "--libs", "libzip"], text=True)
    exe = tmp_path / "test_zip_open"
    subprocess.run(
        ["c++", "-std=c++17", "-pthread", "-I.", "dataio/numpywrite.cpp", "core/global.cpp",
         "-x", "c++", "-", "-Wl,--wrap=zip_open_from_source", *shlex.split(flags), "-o", exe],
        cwd=cpp, input=DRIVER, text=True, check=True,
    )
    subprocess.run([exe], cwd=tmp_path, check=True, timeout=10)
    for name, expected in [("first.zip", b"a"), ("second.zip", b"b")]:
        with zipfile.ZipFile(tmp_path / name) as archive:
            assert archive.read("value") == expected
