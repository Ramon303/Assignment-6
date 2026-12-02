// Shared definitions: network layouts, Backend interface, hierarchy orchestration.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

enum NetId { FLAT = 0, ROUTER = 1, UPPER = 2, LOWER = 3, FOOT = 4, NNETS = 5 };
static const char* NET_FILE[NNETS] = {"flat", "router", "spec_upper", "spec_lower", "spec_foot"};
// disjoint groups covering the ten classes; group 3 (Bag) is a singleton: the router decides
static const int GROUP_NCLS[4] = {4, 2, 3, 1};
static const int GROUP_CLASS[4][4] = {{0, 2, 4, 6}, {1, 3, 0, 0}, {5, 7, 9, 0}, {8, 0, 0, 0}};
static const int GROUP_NET[3] = {UPPER, LOWER, FOOT};
static const int MAXB = 256;

enum LayerKind { DENSE_RELU, DENSE, CONV_RELU, POOL };
struct Layer {
  int kind, Ci, Co, H, W, I, O;
  size_t woff, boff;
  size_t out_per_sample() const {
    return kind == POOL ? size_t(Ci) * (H / 2) * (W / 2) : kind == CONV_RELU ? size_t(Co) * H * W : size_t(O);
  }
};
struct Net {
  std::vector<Layer> L;
  std::vector<float> blob;  // weights in PyTorch state_dict order
  int ncls = 0, act1_layer = 0;
  size_t max_act = 784;
};

inline Net build_net(int id, std::vector<float> blob) {
  Net n;
  size_t off = 0;
  auto dense = [&](int kind, int I, int O) {
    Layer l{kind, 0, 0, 0, 0, I, O, off, off + size_t(O) * I};
    off += size_t(O) * I + O;
    n.L.push_back(l);
  };
  auto conv = [&](int Ci, int Co, int H, int W) {
    Layer l{CONV_RELU, Ci, Co, H, W, 0, 0, off, off + size_t(Co) * Ci * 9};
    off += size_t(Co) * Ci * 9 + Co;
    n.L.push_back(l);
  };
  auto pool = [&](int C, int H, int W) { n.L.push_back(Layer{POOL, C, C, H, W, 0, 0, 0, 0}); };
  if (id == UPPER) {
    conv(1, 16, 28, 28); pool(16, 28, 28); conv(16, 32, 14, 14); pool(32, 14, 14);
    dense(DENSE_RELU, 1568, 64); dense(DENSE, 64, 4);
    n.act1_layer = 1;
  } else {
    std::vector<int> d = id == FLAT ? std::vector<int>{784, 256, 128, 10}
                       : id == ROUTER ? std::vector<int>{784, 64, 4}
                       : id == LOWER ? std::vector<int>{784, 32, 2} : std::vector<int>{784, 64, 3};
    for (size_t i = 0; i + 1 < d.size(); ++i) dense(i + 2 < d.size() ? DENSE_RELU : DENSE, d[i], d[i + 1]);
  }
  if (off != blob.size()) { fprintf(stderr, "weight blob size mismatch for net %d: %zu vs %zu\n", id, off, blob.size()); exit(1); }
  n.ncls = n.L.back().O;
  for (auto& l : n.L) n.max_act = std::max(n.max_act, l.out_per_sample());
  n.blob = std::move(blob);
  return n;
}

struct Backend {
  virtual ~Backend() {}
  virtual const char* name() = 0;
  virtual void load(int net, const std::vector<float>& blob) = 0;       // setup, untimed
  virtual void set_input_u8(const uint8_t* x, int B) = 0;                // preprocess + (H2D) into internal X
  // labels (local class index) for rows idx[0..n) of the stored input, or its first n rows if idx == nullptr
  virtual void run(int net, const int* idx, int n, int* labels) = 0;
  virtual void debug_forward(int net, int B, float* logits, float* act1) = 0;  // verification only
  virtual double take_device_us() { return 0; }                           // device time since last call
  virtual size_t mem_bytes() { return 0; }                                // bytes allocated by this backend
};
std::unique_ptr<Backend> make_cpu_backend(float mean, float stdv);
#ifdef HAVE_GPU
std::unique_ptr<Backend> make_gpu_backend(float mean, float stdv);
#endif

// Image-only hard routing, per-group subsets, label remap, original order. Empty groups are skipped.
struct Hier {
  Backend& be;
  std::vector<int> idx[3], grp, loc;
  explicit Hier(Backend& b) : be(b), grp(MAXB), loc(MAXB) {}
  void predict(const uint8_t* u8, int B, int* out, bool upload = true) {
    if (upload) be.set_input_u8(u8, B);
    be.run(ROUTER, nullptr, B, grp.data());
    for (int k = 0; k < 3; ++k) idx[k].clear();
    for (int i = 0; i < B; ++i) {
      if (grp[i] == 3) out[i] = GROUP_CLASS[3][0];
      else idx[grp[i]].push_back(i);
    }
    for (int k = 0; k < 3; ++k) {
      int n = int(idx[k].size());
      if (n == 0) continue;
      be.run(GROUP_NET[k], n == B ? nullptr : idx[k].data(), n, loc.data());
      for (int j = 0; j < n; ++j) out[idx[k][j]] = GROUP_CLASS[k][loc[j]];
    }
  }
};
