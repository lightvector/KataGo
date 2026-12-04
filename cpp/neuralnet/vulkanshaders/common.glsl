// Shared by all the shaders of the Vulkan backend.
//
// Spatial tensors are token-major: element (n, y, x, c) is at index ((n*Y_LEN + y)*X_LEN + x) * stride + c, where the stride
// is the number of channels rounded up, see Tensor in vulkanbackend.cpp. Every "row" is one board position, and boards simply
// follow each other. They are stored as REAL, which is FP16 or FP32 depending on the precision the backend runs with.
// Padding channels of a tensor are always zero or harmless. Tensors without spatial dimensions and masks are always FP32.
#extension GL_EXT_control_flow_attributes : enable

#ifdef USE_FP16
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#define REAL float16_t
#define REAL4 f16vec4
#else
#define REAL float
#define REAL4 vec4
#endif

// The buffer with the scale of every row for RMSNorm has each of them this many times, as REAL4. Then gemm_coop.comp can load
// cooperative matrices with the scales for the rows that it multiplied.
const uint ROW_SCALE_STRIDE = 4;

// Pushed for every shader
layout(push_constant) uniform PushConstants {
  uint batchSize;
  uint numRows; // batchSize * xLen * yLen
} p;

// Values from activations.h
#define ACTIVATION_IDENTITY 0
#define ACTIVATION_RELU 1
#define ACTIVATION_MISH 2
#define ACTIVATION_SILU 3
#define ACTIVATION_MISH_SCALE8 12

// The argument of exp is clamped such that softplus stays accurate and nothing overflows even if this is compiled for FP16.
vec4 softplus(vec4 x) { return log(1.0 + exp(min(x, 10.0))) + max(x, 10.0) - 10.0; }

vec4 activate(uint activation, vec4 x) {
  if(activation == ACTIVATION_RELU)
    return max(x, 0.0);
  if(activation == ACTIVATION_MISH)
    return x * tanh(softplus(x));
  if(activation == ACTIVATION_SILU)
    return x / (1.0 + exp(-x));
  if(activation == ACTIVATION_MISH_SCALE8)
    return x * tanh(softplus(x * 8.0));
  return x;
}
