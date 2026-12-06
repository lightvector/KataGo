// FP16 GEMM through Composable Kernel's DPP GEMM kernels (rocmckgemm.hip), which on RDNA2
// (gfx103x, no matrix cores) run many transformer projection shapes faster than the rocBLAS /
// Tensile kernels hipBLAS picks, with custom epilogues that fold the surrounding elementwise kernels
// into the GEMM (see RocmGemmOp). Compiled only for the gfx103x archs of the build (see the CK GEMM
// section of CMakeLists.txt), so callers must check rocmCkGemmSupportsArch first.

#ifndef NEURALNET_ROCMCKGEMM_H_
#define NEURALNET_ROCMCKGEMM_H_

// Only the HIP runtime headers: rocmckgemm.hip is compiled as its own object that does not link
// hipBLAS or MIOpen, so their headers may not be on its include path.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include "../neuralnet/rocmgemmepilogue.h"

// Whether this build has CK GEMM kernels for the device architecture (hipDeviceProp_t::gcnArchName).
bool rocmCkGemmSupportsArch(const char* gcnArchName);

// The kernel instances, which perform differently per problem shape, so callers time them.
int rocmCkGemmNumInstances();
// Whether instance (in [0, rocmCkGemmNumInstances())) supports this problem.
bool rocmCkGemmSupports(
  int instance, RocmGemmOp op, int tokens, int outChannels, int inChannels, int inStride, int wStride, int outStride);
// Runs instance on the problem, which it must support. params is for the custom-epilogue ops only,
// and required by ADD_ROWSS, ADD_NORMACT and ATTN_QKV, whose attn.headDim must be a power of two,
// at least 8; rmsRowSumSq needs inChannels % 32 == 0. Pointers must be 16-byte aligned.
void rocmCkGemmRun(
  int instance, RocmGemmOp op,
  const half* in, int inStride, const half* w, int wStride, half* out, int outStride,
  int tokens, int outChannels, int inChannels, hipStream_t stream, const RocmGemmEpilogueParams* params = nullptr);

#endif  // NEURALNET_ROCMCKGEMM_H_
