// CPU backend: hand-written dense/conv/pool kernels with OpenMP SIMD + OpenMP threads.
// Work decomposition: each thread owns distinct outputs (dense: (n,o); conv: (n,co,y); pool: (n,c,y)),
// so there are no reductions across threads and no synchronization except the join at the end of each loop.
#include <omp.h>
#include "backend.h"
#include "cpu_kernels.h"

int g_dense_variant = 2;  // 0 scalar, 1 single-thread SIMD, 2 OpenMP + SIMD

void dense_simd(const float* X, const float* W, const float* bias, float* Y, int B, int I, int O, bool relu) {
  for (int n = 0; n < B; ++n)
    for (int o = 0; o < O; ++o) {
      float sum = 0.0f;
#pragma omp simd reduction(+ : sum)
      for (int i = 0; i < I; ++i) sum += X[std::size_t(n) * I + i] * W[std::size_t(o) * I + i];
      float z = sum + bias[o];
      Y[std::size_t(n) * O + o] = (relu && z < 0.0f) ? 0.0f : z;
    }
}

void dense_omp_simd(const float* X, const float* W, const float* bias, float* Y, int B, int I, int O, bool relu) {
#pragma omp parallel for collapse(2) schedule(static)
  for (int n = 0; n < B; ++n)
    for (int o = 0; o < O; ++o) {
      float sum = 0.0f;
#pragma omp simd reduction(+ : sum)
      for (int i = 0; i < I; ++i) sum += X[std::size_t(n) * I + i] * W[std::size_t(o) * I + i];
      float z = sum + bias[o];
      Y[std::size_t(n) * O + o] = (relu && z < 0.0f) ? 0.0f : z;
    }
}

// 3x3, stride 1, pad 1, fused bias+ReLU. Vector loop runs along the image row (contiguous, no reduction).
static void conv3x3_relu(const float* X, const float* Wt, const float* bias, float* Y, int B, int Ci, int Co, int H, int W) {
#pragma omp parallel for collapse(3) schedule(static)
  for (int n = 0; n < B; ++n)
    for (int co = 0; co < Co; ++co)
      for (int y = 0; y < H; ++y) {
        float acc[32];
        for (int x = 0; x < W; ++x) acc[x] = bias[co];
        for (int ci = 0; ci < Ci; ++ci)
          for (int ky = 0; ky < 3; ++ky) {
            int iy = y + ky - 1;
            if (iy < 0 || iy >= H) continue;
            const float* in = X + (std::size_t(n) * Ci + ci) * H * W + std::size_t(iy) * W;
            const float* w = Wt + ((std::size_t(co) * Ci + ci) * 3 + ky) * 3;
            for (int kx = 0; kx < 3; ++kx) {
              float wv = w[kx];
              int x0 = std::max(0, 1 - kx), x1 = std::min(W, W + 1 - kx);
#pragma omp simd
              for (int x = x0; x < x1; ++x) acc[x] += wv * in[x + kx - 1];
            }
          }
        float* out = Y + ((std::size_t(n) * Co + co) * H + y) * W;
#pragma omp simd
        for (int x = 0; x < W; ++x) out[x] = acc[x] > 0.0f ? acc[x] : 0.0f;
      }
}

static void maxpool2(const float* X, float* Y, int B, int C, int H, int W) {
  int Ho = H / 2, Wo = W / 2;
#pragma omp parallel for collapse(3) schedule(static)
  for (int n = 0; n < B; ++n)
    for (int c = 0; c < C; ++c)
      for (int y = 0; y < Ho; ++y) {
        const float* r0 = X + ((std::size_t(n) * C + c) * H + 2 * y) * W;
        const float* r1 = r0 + W;
        float* out = Y + ((std::size_t(n) * C + c) * Ho + y) * Wo;
        for (int x = 0; x < Wo; ++x)
          out[x] = std::max(std::max(r0[2 * x], r0[2 * x + 1]), std::max(r1[2 * x], r1[2 * x + 1]));
      }
}

class CpuBackend : public Backend {
  Net nets[NNETS];
  float mean, stdv;
  std::vector<float> X, In, A, Bf;

 public:
  CpuBackend(float m, float s) : mean(m), stdv(s), X(size_t(MAXB) * 784), In(size_t(MAXB) * 784) {}
  const char* name() override { return "cpu"; }
  void load(int net, const std::vector<float>& blob) override {
    nets[net] = build_net(net, blob);
    size_t need = size_t(MAXB) * nets[net].max_act;
    if (A.size() < need) { A.assign(need, 0.f); Bf.assign(need, 0.f); }
  }
  size_t mem_bytes() override {
    size_t s = (X.size() + In.size() + A.size() + Bf.size()) * 4;
    for (auto& n : nets) s += n.blob.size() * 4;
    return s;
  }
  void set_input_u8(const uint8_t* x, int B) override {
    long cnt = long(B) * 784;
#pragma omp parallel for simd schedule(static)
    for (long i = 0; i < cnt; ++i) X[i] = (float(x[i]) / 255.0f - mean) / stdv;
  }
  // returns pointer to logits (n x ncls); optionally copies activations after layer act1_layer
  const float* forward(int id, const float* src, int n, float* act1) {
    Net& net = nets[id];
    const float* cur = src;
    bool toA = true;
    for (size_t li = 0; li < net.L.size(); ++li) {
      const Layer& l = net.L[li];
      float* out = toA ? A.data() : Bf.data();
      const float* W = net.blob.data() + l.woff;
      const float* b = net.blob.data() + l.boff;
      if (l.kind == CONV_RELU) conv3x3_relu(cur, W, b, out, n, l.Ci, l.Co, l.H, l.W);
      else if (l.kind == POOL) maxpool2(cur, out, n, l.Ci, l.H, l.W);
      else {
        bool relu = l.kind == DENSE_RELU;
        if (g_dense_variant == 0) dense_scalar(cur, W, b, out, n, l.I, l.O, relu);
        else if (g_dense_variant == 1) dense_simd(cur, W, b, out, n, l.I, l.O, relu);
        else dense_omp_simd(cur, W, b, out, n, l.I, l.O, relu);
      }
      if (act1 && int(li) == net.act1_layer) memcpy(act1, out, n * l.out_per_sample() * 4);
      cur = out;
      toA = !toA;
    }
    return cur;
  }
  void run(int id, const int* idx, int n, int* labels) override {
    const float* src = X.data();
    if (idx) {
      for (int j = 0; j < n; ++j) memcpy(&In[size_t(j) * 784], &X[size_t(idx[j]) * 784], 784 * 4);
      src = In.data();
    }
    const float* lg = forward(id, src, n, nullptr);
    int C = nets[id].ncls;
    for (int j = 0; j < n; ++j) {
      int best = 0;
      for (int c = 1; c < C; ++c) if (lg[j * C + c] > lg[j * C + best]) best = c;
      labels[j] = best;
    }
  }
  void debug_forward(int id, int B, float* logits, float* act1) override {
    const float* lg = forward(id, X.data(), B, act1);
    memcpy(logits, lg, size_t(B) * nets[id].ncls * 4);
  }
};
std::unique_ptr<Backend> make_cpu_backend(float m, float s) { return std::unique_ptr<Backend>(new CpuBackend(m, s)); }
