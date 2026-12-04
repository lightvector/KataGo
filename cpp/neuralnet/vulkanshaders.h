#ifndef NEURALNET_VULKANSHADERS_H_
#define NEURALNET_VULKANSHADERS_H_

#include "../neuralnet/vulkanhelpers.h"

// The shaders from the vulkanshaders directory. The build compiles them to SPIR-V with glslc, see CMakeLists.txt.
namespace VulkanShaders {
  // Compiled for tensors in FP32 and in FP16
  struct ShaderPair {
    VulkanShader fp32;
    VulkanShader fp16;
    const VulkanShader& get(bool useFP16) const { return useFP16 ? fp16 : fp32; }
  };

  extern const ShaderPair addbias;
  extern const ShaderPair attention;
  extern const ShaderPair convertinput;
  extern const ShaderPair gemm;
  extern const ShaderPair norm;
  extern const ShaderPair outputconv;
  extern const ShaderPair pool;
  extern const ShaderPair rope;
  extern const ShaderPair rowscale;

  // Always FP32
  extern const VulkanShader matmul;
  // Always FP16
  extern const VulkanShader gemm_coop;
  // Always FP16. Only there if VULKAN_NO_COOPMAT2_SHADERS isn't defined.
  extern const VulkanShader attention_coop;
}

#endif  // NEURALNET_VULKANSHADERS_H_
