// GPU backend: custom CUDA kernels + cuDNN (conv, pool) + cuBLAS (dense GEMM), all on one stream.
// Setup (untimed): handles, weight upload, pinned buffers, workspace, algorithm choice. Per request: pointer binding,
// async H2D, kernels, async D2H of labels only, one stream sync. FP32 math is forced (no TF32).
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cudnn.h>
#include <map>
#include "backend.h"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)
#define CB(x) do { cublasStatus_t s_ = (x); if (s_ != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "cuBLAS error %d at %s:%d\n", int(s_), __FILE__, __LINE__); exit(1); } } while (0)
#define CD(x) do { cudnnStatus_t s_ = (x); if (s_ != CUDNN_STATUS_SUCCESS) { fprintf(stderr, "cuDNN error %s at %s:%d\n", cudnnGetErrorString(s_), __FILE__, __LINE__); exit(1); } } while (0)

__global__ void preprocess_k(const uint8_t* x, float* y, size_t n, float mean, float stdv) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) y[i] = (float(x[i]) / 255.0f - mean) / stdv;
}
// fused bias (+ReLU) for a B x O matrix produced by GEMM
__global__ void bias_act_k(float* Z, const float* bias, size_t count, int O, bool relu) {
  size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k < count) {
    float z = Z[k] + bias[k % O];
    Z[k] = (relu && z < 0.0f) ? 0.0f : z;
  }
}
// fallback only: per-channel bias + ReLU on NCHW output of cudnnConvolutionForward
__global__ void bias_relu_nchw_k(float* Z, const float* bias, size_t count, int C, int HW) {
  size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k < count) { float z = Z[k] + bias[(k / HW) % C]; Z[k] = z > 0.0f ? z : 0.0f; }
}
__global__ void gather_k(const float* X, const int* idx, float* Y, int n) {
  size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k < size_t(n) * 784) Y[k] = X[size_t(idx[k / 784]) * 784 + k % 784];
}
__global__ void argmax_k(const float* L, int C, int n, int* out) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j < n) {
    int best = 0;
    for (int c = 1; c < C; ++c) if (L[j * C + c] > L[j * C + best]) best = c;
    out[j] = best;
  }
}

struct ConvPlan {
  cudnnTensorDescriptor_t x, y, b, p;  // input, conv output, bias, pooled-output (pool layers only)
};

class GpuBackend : public Backend {
  Net nets[NNETS];
  std::vector<float*> dW[NNETS], dBias[NNETS];
  float mean, stdv;
  cublasHandle_t cb;
  cudnnHandle_t cd;
  cudaStream_t st;
  cudaEvent_t e0, e1;
  uint8_t *hU8, *dU8;
  float *dX, *dIn, *dA, *dB;
  int *dLab, *hLab, *dIdx, *hIdx;
  void* ws = nullptr;
  size_t wsBytes = 0, allocated = 0;
  double dev_us = 0;
  bool fused_ok = true;
  cudnnConvolutionDescriptor_t convD;
  cudnnActivationDescriptor_t actD;
  cudnnPoolingDescriptor_t poolD;
  std::map<long, cudnnFilterDescriptor_t> filt;
  std::map<long, ConvPlan> plans;

  template <class T> T* dalloc(size_t n) { T* p; CK(cudaMalloc(&p, n * sizeof(T))); allocated += n * sizeof(T); return p; }

  ConvPlan& plan(int net, int li, int N) {
    long key = (long(net) * 16 + li) * 1024 + N;
    auto it = plans.find(key);
    if (it != plans.end()) return it->second;
    const Layer& l = nets[net].L[li];
    ConvPlan p{};
    CD(cudnnCreateTensorDescriptor(&p.x)); CD(cudnnCreateTensorDescriptor(&p.y));
    CD(cudnnCreateTensorDescriptor(&p.b)); CD(cudnnCreateTensorDescriptor(&p.p));
    CD(cudnnSetTensor4dDescriptor(p.x, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, N, l.Ci, l.H, l.W));
    CD(cudnnSetTensor4dDescriptor(p.y, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, N, l.Co, l.H, l.W));
    CD(cudnnSetTensor4dDescriptor(p.b, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, 1, l.Co, 1, 1));
    if (l.kind == POOL) CD(cudnnSetTensor4dDescriptor(p.p, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, N, l.Ci, l.H / 2, l.W / 2));
    return plans[key] = p;
  }
  cudnnFilterDescriptor_t& filter(int net, int li) {
    long key = long(net) * 16 + li;
    auto it = filt.find(key);
    if (it != filt.end()) return it->second;
    const Layer& l = nets[net].L[li];
    cudnnFilterDescriptor_t f;
    CD(cudnnCreateFilterDescriptor(&f));
    CD(cudnnSetFilter4dDescriptor(f, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW, l.Co, l.Ci, 3, 3));
    return filt[key] = f;
  }
  static void launch_1d(size_t count, int& blocks) { blocks = int((count + 255) / 256); }

 public:
  GpuBackend(float m, float s) : mean(m), stdv(s) {
    CK(cudaSetDevice(0));
    CK(cudaStreamCreate(&st));
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    CB(cublasCreate(&cb)); CB(cublasSetStream(cb, st));
    CB(cublasSetMathMode(cb, CUBLAS_PEDANTIC_MATH));  // plain FP32
    CD(cudnnCreate(&cd)); CD(cudnnSetStream(cd, st));
    CD(cudnnCreateConvolutionDescriptor(&convD));
    CD(cudnnSetConvolution2dDescriptor(convD, 1, 1, 1, 1, 1, 1, CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT));
    CD(cudnnSetConvolutionMathType(convD, CUDNN_FMA_MATH));  // no TF32
    CD(cudnnCreateActivationDescriptor(&actD));
    CD(cudnnSetActivationDescriptor(actD, CUDNN_ACTIVATION_RELU, CUDNN_NOT_PROPAGATE_NAN, 0.0));
    CD(cudnnCreatePoolingDescriptor(&poolD));
    CD(cudnnSetPooling2dDescriptor(poolD, CUDNN_POOLING_MAX, CUDNN_NOT_PROPAGATE_NAN, 2, 2, 0, 0, 2, 2));
    CK(cudaMallocHost(&hU8, size_t(MAXB) * 784)); CK(cudaMallocHost(&hLab, MAXB * 4)); CK(cudaMallocHost(&hIdx, MAXB * 4));
    dU8 = dalloc<uint8_t>(size_t(MAXB) * 784); dX = dalloc<float>(size_t(MAXB) * 784); dIn = dalloc<float>(size_t(MAXB) * 784);
    dLab = dalloc<int>(MAXB); dIdx = dalloc<int>(MAXB);
    dA = dB = nullptr;
  }
  const char* name() override { return "gpu"; }
  size_t mem_bytes() override { return allocated; }
  double take_device_us() override { double d = dev_us; dev_us = 0; return d; }

  void load(int id, const std::vector<float>& blob) override {
    Net& net = nets[id];
    net = build_net(id, blob);
    for (const Layer& l : net.L) {
      size_t wn = l.kind == CONV_RELU ? size_t(l.Co) * l.Ci * 9 : size_t(l.O) * l.I;
      int bn = l.kind == CONV_RELU ? l.Co : l.O;
      float *w = nullptr, *b = nullptr;
      if (l.kind != POOL) {
        w = dalloc<float>(wn); b = dalloc<float>(bn);
        CK(cudaMemcpy(w, net.blob.data() + l.woff, wn * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(b, net.blob.data() + l.boff, bn * 4, cudaMemcpyHostToDevice));
      }
      dW[id].push_back(w); dBias[id].push_back(b);
    }
    size_t need = size_t(MAXB) * net.max_act;
    static size_t have = 0;
    if (need > have) {
      if (dA) { cudaFree(dA); cudaFree(dB); allocated -= 2 * have * 4; }
      dA = dalloc<float>(need); dB = dalloc<float>(need); have = need;
    }
    // plan: algorithm fixed to IMPLICIT_PRECOMP_GEMM (required by the fused conv+bias+ReLU call);
    // workspace sized for the largest batch; descriptors for N in {1,64,256} are built now, others on first use
    for (size_t li = 0; li < net.L.size(); ++li) {
      if (net.L[li].kind != CONV_RELU) continue;
      for (int N : {1, 64, MAXB}) plan(id, int(li), N);
      size_t b = 0;
      ConvPlan& p = plan(id, int(li), MAXB);
      CD(cudnnGetConvolutionForwardWorkspaceSize(cd, p.x, filter(id, int(li)), convD, p.y,
                                                  CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM, &b));
      if (b > wsBytes) { if (ws) cudaFree(ws); ws = dalloc<char>(b); wsBytes = b; }
    }
  }

  void set_input_u8(const uint8_t* x, int B) override {
    size_t cnt = size_t(B) * 784;
    memcpy(hU8, x, cnt);
    CK(cudaMemcpyAsync(dU8, hU8, cnt, cudaMemcpyHostToDevice, st));
    int blocks; launch_1d(cnt, blocks);
    preprocess_k<<<blocks, 256, 0, st>>>(dU8, dX, cnt, mean, stdv);
  }

  float* forward(int id, const float* src, int n, float* act1_host) {
    Net& net = nets[id];
    const float one = 1.f, zero = 0.f;
    const float* cur = src;
    bool toA = true;
    for (size_t li = 0; li < net.L.size(); ++li) {
      const Layer& l = net.L[li];
      float* out = toA ? dA : dB;
      int blocks;
      if (l.kind == CONV_RELU) {
        ConvPlan& p = plan(id, int(li), n);
        auto algo = CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM;
        if (fused_ok) {
          cudnnStatus_t s = cudnnConvolutionBiasActivationForward(cd, &one, p.x, cur, filter(id, int(li)), dW[id][li], convD, algo,
              ws, wsBytes, &zero, p.y, out, p.b, dBias[id][li], actD, p.y, out);
          if (s != CUDNN_STATUS_SUCCESS) { fprintf(stderr, "fallback: fused conv+bias+ReLU failed (%s); using conv + bias_relu kernel\n", cudnnGetErrorString(s)); fused_ok = false; }
        }
        if (!fused_ok) {
          CD(cudnnConvolutionForward(cd, &one, p.x, cur, filter(id, int(li)), dW[id][li], convD, algo, ws, wsBytes, &zero, p.y, out));
          size_t cnt = size_t(n) * l.Co * l.H * l.W; launch_1d(cnt, blocks);
          bias_relu_nchw_k<<<blocks, 256, 0, st>>>(out, dBias[id][li], cnt, l.Co, l.H * l.W);
        }
      } else if (l.kind == POOL) {
        ConvPlan& p = plan(id, int(li), n);
        CD(cudnnPoolingForward(cd, poolD, &one, p.x, cur, &zero, p.p, out));
      } else {
        // row-major Y[n][O] = X[n][I] * W[O][I]^T  ==  column-major Y^T(O x n) = W^T-view * X^T-view
        CB(cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, l.O, n, l.I, &one, dW[id][li], l.I, cur, l.I, &zero, out, l.O));
        size_t cnt = size_t(n) * l.O; launch_1d(cnt, blocks);
        bias_act_k<<<blocks, 256, 0, st>>>(out, dBias[id][li], cnt, l.O, l.kind == DENSE_RELU);
      }
      if (act1_host && int(li) == net.act1_layer) {
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(act1_host, out, n * l.out_per_sample() * 4, cudaMemcpyDeviceToHost));
      }
      cur = out;
      toA = !toA;
    }
    return const_cast<float*>(cur);
  }

  void run(int id, const int* idx, int n, int* labels) override {
    const float* src = dX;
    CK(cudaEventRecord(e0, st));
    if (idx) {
      memcpy(hIdx, idx, size_t(n) * 4);
      CK(cudaMemcpyAsync(dIdx, hIdx, size_t(n) * 4, cudaMemcpyHostToDevice, st));
      int blocks; launch_1d(size_t(n) * 784, blocks);
      gather_k<<<blocks, 256, 0, st>>>(dX, dIdx, dIn, n);
      src = dIn;
    }
    float* lg = forward(id, src, n, nullptr);
    argmax_k<<<(n + 127) / 128, 128, 0, st>>>(lg, nets[id].ncls, n, dLab);
    CK(cudaEventRecord(e1, st));
    CK(cudaMemcpyAsync(hLab, dLab, size_t(n) * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
    dev_us += ms * 1000.0;
    memcpy(labels, hLab, size_t(n) * 4);
  }

  void debug_forward(int id, int B, float* logits, float* act1) override {
    float* lg = forward(id, dX, B, act1);
    CK(cudaStreamSynchronize(st));
    CK(cudaMemcpy(logits, lg, size_t(B) * nets[id].ncls * 4, cudaMemcpyDeviceToHost));
  }
};
std::unique_ptr<Backend> make_gpu_backend(float m, float s) { return std::unique_ptr<Backend>(new GpuBackend(m, s)); }
