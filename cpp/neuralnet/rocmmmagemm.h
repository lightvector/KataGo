// FP16 token GEMMs on the matrix cores (MFMA on CDNA, WMMA on RDNA3 and RDNA4), with the same ops and
// custom epilogues as the CK DPP kernels (see RocmGemmOp in rocmgemmepilogue.h): the elementwise
// kernels around the transformer projections and 1x1 convs fold into the GEMM. Hand-written rather
// than built on CK so that they do not depend on CK's internals, which differ between ROCm versions.
// The backend times them against hipBLAS per problem shape, like the CK kernels.

#ifndef NEURALNET_ROCMMMAGEMM_H_
#define NEURALNET_ROCMMMAGEMM_H_

#include "../neuralnet/rocmgemmepilogue.h"

// Which matrix instructions an architecture has, which selects the kernel family.
enum class RocmMmaFamily {
  NONE = 0,
  // CDNA (gfx908, gfx90a, gfx94x, gfx950): v_mfma_f32_16x16x16_f16, wave64.
  MFMA = 1,
  // RDNA3 and RDNA3.5 (gfx11): v_wmma_f32_16x16x16_f16, wave32.
  WMMA_GFX11 = 2,
  // RDNA4 (gfx12): the gfx12 v_wmma_f32_16x16x16_f16, wave32.
  WMMA_GFX12 = 3,
};
// The family of hipDeviceProp_t::gcnArchName (e.g. "gfx942:sramecc+:xnack-").
RocmMmaFamily rocmMmaGemmFamily(const char* gcnArchName);

// The product p[t][o] = sum_i in[t][i] * w[o][i] goes to out as op says, exactly as for
// rocmCkGemmRun (rocmckgemm.h), with the same parameters and requirements. The kernel instances (tile shapes) of a
// family perform differently per problem shape, so callers time them.
int rocmMmaGemmNumInstances(RocmMmaFamily family);
bool rocmMmaGemmSupports(
  RocmMmaFamily family, int instance, RocmGemmOp op,
  int tokens, int outChannels, int inChannels, int inStride, int wStride, int outStride);
void rocmMmaGemmRun(
  RocmMmaFamily family, int instance, RocmGemmOp op,
  const half* in, int inStride, const half* w, int wStride, half* out, int outStride,
  int tokens, int outChannels, int inChannels, hipStream_t stream, const RocmGemmEpilogueParams* params = nullptr);

#endif  // NEURALNET_ROCMMMAGEMM_H_
