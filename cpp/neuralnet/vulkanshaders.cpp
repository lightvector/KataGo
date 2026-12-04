#ifdef USE_VULKAN_BACKEND

#include "../neuralnet/vulkanshaders.h"

static const uint32_t addbias_fp32[] =
#include "addbias_fp32.inc"
;
static const uint32_t addbias_fp16[] =
#include "addbias_fp16.inc"
;
static const uint32_t attention_fp32[] =
#include "attention_fp32.inc"
;
static const uint32_t attention_fp16[] =
#include "attention_fp16.inc"
;
static const uint32_t convertinput_fp32[] =
#include "convertinput_fp32.inc"
;
static const uint32_t convertinput_fp16[] =
#include "convertinput_fp16.inc"
;
static const uint32_t gemm_fp32[] =
#include "gemm_fp32.inc"
;
static const uint32_t gemm_fp16[] =
#include "gemm_fp16.inc"
;
static const uint32_t norm_fp32[] =
#include "norm_fp32.inc"
;
static const uint32_t norm_fp16[] =
#include "norm_fp16.inc"
;
static const uint32_t outputconv_fp32[] =
#include "outputconv_fp32.inc"
;
static const uint32_t outputconv_fp16[] =
#include "outputconv_fp16.inc"
;
static const uint32_t pool_fp32[] =
#include "pool_fp32.inc"
;
static const uint32_t pool_fp16[] =
#include "pool_fp16.inc"
;
static const uint32_t rope_fp32[] =
#include "rope_fp32.inc"
;
static const uint32_t rope_fp16[] =
#include "rope_fp16.inc"
;
static const uint32_t rowscale_fp32[] =
#include "rowscale_fp32.inc"
;
static const uint32_t rowscale_fp16[] =
#include "rowscale_fp16.inc"
;
static const uint32_t matmul_fp32[] =
#include "matmul_fp32.inc"
;
static const uint32_t gemm_coop_fp16[] =
#include "gemm_coop_fp16.inc"
;
#ifndef VULKAN_NO_COOPMAT2_SHADERS
static const uint32_t attention_coop_fp16[] =
#include "attention_coop_fp16.inc"
;
#endif

#define SHADER(NAME, NUM_BINDINGS) { #NAME, NAME, sizeof(NAME), NUM_BINDINGS }
#define DEFINE_SHADER_PAIR(NAME, NUM_BINDINGS) \
  const VulkanShaders::ShaderPair VulkanShaders::NAME = { SHADER(NAME##_fp32, NUM_BINDINGS), SHADER(NAME##_fp16, NUM_BINDINGS) }

DEFINE_SHADER_PAIR(addbias, 2);
DEFINE_SHADER_PAIR(attention, 3);
DEFINE_SHADER_PAIR(convertinput, 4);
DEFINE_SHADER_PAIR(gemm, 4);
DEFINE_SHADER_PAIR(norm, 5);
DEFINE_SHADER_PAIR(outputconv, 3);
DEFINE_SHADER_PAIR(pool, 4);
DEFINE_SHADER_PAIR(rope, 2);
DEFINE_SHADER_PAIR(rowscale, 3);

const VulkanShader VulkanShaders::matmul = SHADER(matmul_fp32, 4);
const VulkanShader VulkanShaders::gemm_coop = SHADER(gemm_coop_fp16, 5);
#ifndef VULKAN_NO_COOPMAT2_SHADERS
const VulkanShader VulkanShaders::attention_coop = SHADER(attention_coop_fp16, 3);
#endif

#endif  // USE_VULKAN_BACKEND
