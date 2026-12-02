// Built with -O2 -fno-tree-vectorize: baseline with no SIMD and no threads.
#include <cstddef>
#include "cpu_kernels.h"
void dense_scalar(const float* X, const float* W, const float* bias, float* Y, int B, int I, int O, bool relu) {
  for (int n = 0; n < B; ++n)
    for (int o = 0; o < O; ++o) {
      float sum = 0.0f;
      for (int i = 0; i < I; ++i) sum += X[std::size_t(n) * I + i] * W[std::size_t(o) * I + i];
      float z = sum + bias[o];
      Y[std::size_t(n) * O + o] = (relu && z < 0.0f) ? 0.0f : z;
    }
}
