# OpenXLA PJRT C API Header

Vendored verbatim from OpenXLA XLA (`xla/pjrt/c/pjrt_c_api.h`, PJRT C API version `0.120`):
https://github.com/openxla/xla/blob/main/xla/pjrt/c/pjrt_c_api.h

Licensed under the Apache License, Version 2.0 (see `LICENSE` in this directory).

Used by KataGo's native PJRT backend (`-DUSE_BACKEND=PJRT`, `cpp/neuralnet/pjrtbackend.cpp`)
to dynamically load PJRT runtime plugins such as `libtpu.so` via `dlopen` with zero
compile-time dependency on XLA, JAX, or Python.
