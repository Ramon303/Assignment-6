#pragma once
// dense layer variants used in the ablation (all: Y[n][o] = act(sum_i X[n][i]*W[o][i] + bias[o]))
void dense_scalar(const float* X, const float* W, const float* bias, float* Y, int B, int I, int O, bool relu);
void dense_simd(const float* X, const float* W, const float* bias, float* Y, int B, int I, int O, bool relu);
void dense_omp_simd(const float* X, const float* W, const float* bias, float* Y, int B, int I, int O, bool relu);
