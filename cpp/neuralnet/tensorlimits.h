#ifndef NEURALNET_TENSORLIMITS_H_
#define NEURALNET_TENSORLIMITS_H_

// Limits on the element count of a single tensor, which the backends check at load (see
// ModelDesc::checkMaxBatchSizeFits) and some kernels check at run time. Kept free of other includes so
// that separately compiled kernel code can use them.

#include <cstdint>

namespace TensorLimits {
  // Tensors indexed with 32-bit ints. Stays 2^24 below 2^31, so that a flat thread index running up to a
  // block or a grid-stride step past the element count before its bounds test cannot overflow.
  constexpr int64_t MAX_ELEMENTS_INT32_INDEXED = ((int64_t)1 << 31) - ((int64_t)1 << 24);
  // Tensors in libraries that may limit a single buffer to 4 GB. Allows 3 GB at 4 bytes per element,
  // since the exact limit and which tensors such a library keeps in FP32 are unknown.
  constexpr int64_t MAX_ELEMENTS_4GB_BUFFERS = ((int64_t)1 << 30) - ((int64_t)1 << 28);
  // Tensors in libraries that may limit a single buffer to 2 GB and round allocations up to a power of
  // two. Allows 1 GB at 4 bytes per element.
  constexpr int64_t MAX_ELEMENTS_2GB_BUFFERS = (int64_t)1 << 28;
}

#endif  // NEURALNET_TENSORLIMITS_H_
