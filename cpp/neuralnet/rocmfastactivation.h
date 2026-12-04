// Activations in float with the hardware exp2 and reciprocal, for ROCm CK GEMM epilogues that
// apply a batch norm and activation (ADD_NORMACT in rocmckgemm.hip). Each of v_exp_f32 and
// v_rcp_f32 is within a few float ulps, so the result rounded to half matches applyActivationHalf
// (cudaandrocmhelpers.inc) except within a few float ulps of a rounding boundary: about 1 element in
// 10^5 on random data, by one half ulp.

#ifndef NEURALNET_ROCMFASTACTIVATION_H_
#define NEURALNET_ROCMFASTACTIVATION_H_

#include "../neuralnet/activations.h"
#include "../neuralnet/rocmincludes.h"

template<int ACTIVATION>
__device__ __forceinline__ half rocmFastActivation(half h) {
  constexpr float LOG2E = 1.4426950408889634f;
  if constexpr(ACTIVATION == ACTIVATION_MISH || ACTIVATION == ACTIVATION_MISH_SCALE8) {
    // x * tanh(softplus(S x)) as mishf / mishf_scale8 compute it, (u^2 + 2u) / (u^2 + 2u + 2) with
    // u = exp(S x), with the same cutoffs.
    constexpr float S = ACTIVATION == ACTIVATION_MISH_SCALE8 ? 8.0f : 1.0f;
    const float a = __half2float(h);
    if(!(a < 20.0f / S))
      return h;
    const float u = __builtin_amdgcn_exp2f(a * (S * LOG2E));
    const float t = u * u + 2.0f * u;
    return __float2half(a * t * __builtin_amdgcn_rcpf(t + 2.0f));
  }
  else if constexpr(ACTIVATION == ACTIVATION_SILU) {
    const float a = __half2float(h);
    return __float2half(a * __builtin_amdgcn_rcpf(1.0f + __builtin_amdgcn_exp2f(-a * LOG2E)));
  }
  else if constexpr(ACTIVATION == ACTIVATION_RELU) {
    const half zero = __float2half(0.0f);
    return __hgt(h, zero) ? h : zero;
  }
  else {
    static_assert(ACTIVATION == ACTIVATION_IDENTITY, "unsupported activation");
    return h;
  }
}

#endif  // NEURALNET_ROCMFASTACTIVATION_H_
