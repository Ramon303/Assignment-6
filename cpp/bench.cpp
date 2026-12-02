// Single-process benchmark / verification / kernel ablation for the custom CPU and GPU backends.
#include <omp.h>
#include <chrono>
#include <map>
#include <sys/stat.h>
#include "common_io.h"
#include "cpu_kernels.h"

extern int g_dense_variant;
using Clock = std::chrono::steady_clock;
static double us(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::micro>(b - a).count(); }

static void write_file(const std::string& p, const void* d, size_t n) {
  FILE* f = fopen(p.c_str(), "wb");
  if (!f) { fprintf(stderr, "cannot write %s\n", p.c_str()); exit(1); }
  fwrite(d, 1, n, f); fclose(f);
}
static size_t peak_rss_bytes() {
  FILE* f = fopen("/proc/self/status", "r");
  char line[256]; size_t kb = 0;
  while (f && fgets(line, sizeof line, f)) if (sscanf(line, "VmHWM: %zu kB", &kb) == 1) break;
  if (f) fclose(f);
  return kb * 1024;
}

static void verify(Backend& be, Dataset& ds, const std::string& out, const std::string& tag) {
  Hier H(be);
  std::vector<float> lg(256 * 10), act(256 * 12544);
  be.set_input_u8(ds.img(0), 256);
  for (int n = 0; n < NNETS; ++n) {
    be.debug_forward(n, 256, lg.data(), act.data());
    int C = n == FLAT ? 10 : n == ROUTER ? 4 : n == UPPER ? 4 : n == LOWER ? 2 : 3;
    write_file(out + "/" + tag + "_logits_" + NET_FILE[n] + ".f32", lg.data(), size_t(256) * C * 4);
    if (n == FLAT) write_file(out + "/" + tag + "_act1_flat.f32", act.data(), size_t(256) * 256 * 4);
    if (n == UPPER) write_file(out + "/" + tag + "_act1_upper.f32", act.data(), size_t(256) * 16 * 14 * 14 * 4);
  }
  std::vector<int> pf(10000), ph(10000), phs(10000);
  for (int i = 0; i < 10000; i += 256) {
    int n = std::min(256, 10000 - i);
    be.set_input_u8(ds.img(i), n);
    be.run(FLAT, nullptr, n, &pf[i]);
  }
  static const int chunks[] = {256, 1, 3, 7, 64, 100, 255, 2, 37, 128};  // partial batches of many sizes
  for (int i = 0, c = 0; i < 10000; ++c) {
    int n = std::min(chunks[c % 10], 10000 - i);
    H.predict(ds.img(i), n, &ph[i]);
    i += n;
  }
  // homogeneous batches (sorted by class): most groups are empty in each batch
  std::vector<int> order(10000);
  for (int i = 0; i < 10000; ++i) order[i] = i;
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return ds.y[a] < ds.y[b]; });
  std::vector<uint8_t> buf(size_t(256) * 784);
  std::vector<int> o(256);
  for (int i = 0; i < 10000; i += 256) {
    int n = std::min(256, 10000 - i);
    for (int j = 0; j < n; ++j) memcpy(&buf[size_t(j) * 784], ds.img(order[i + j]), 784);
    H.predict(buf.data(), n, o.data());
    for (int j = 0; j < n; ++j) phs[order[i + j]] = o[j];
  }
  write_file(out + "/" + tag + "_flat_pred.i32", pf.data(), 40000);
  write_file(out + "/" + tag + "_hier_pred_chunked.i32", ph.data(), 40000);
  write_file(out + "/" + tag + "_hier_pred_sorted.i32", phs.data(), 40000);
  int cf = 0, ch = 0;
  for (int i = 0; i < 10000; ++i) { cf += pf[i] == ds.y[i]; ch += ph[i] == ds.y[i]; }
  printf("%s verify: flat acc %.4f hier acc %.4f\n", tag.c_str(), cf / 1e4, ch / 1e4);
}

// dense-layer kernel ablation: best/median of many repetitions on one substantial layer
static void kernel_ablation(int threads, int B, int I, int O, int variant) {
  std::vector<float> X(size_t(B) * I), W(size_t(O) * I), b(O), Y(size_t(B) * O);
  for (size_t i = 0; i < X.size(); ++i) X[i] = float((i * 2654435761u) % 1000) / 1000.f - .5f;
  for (size_t i = 0; i < W.size(); ++i) W[i] = float((i * 40503u) % 1000) / 1000.f - .5f;
  void (*f)(const float*, const float*, const float*, float*, int, int, int, bool) =
      variant == 0 ? dense_scalar : variant == 1 ? dense_simd : dense_omp_simd;
  omp_set_num_threads(threads);
  std::vector<double> t;
  for (int r = 0; r < 60; ++r) {
    auto a = Clock::now(); f(X.data(), W.data(), b.data(), Y.data(), B, I, O, true); auto e = Clock::now();
    if (r >= 10) t.push_back(us(a, e));
  }
  std::sort(t.begin(), t.end());
  double med = t[t.size() / 2], flops = 2.0 * B * I * O;
  double bytes = 4.0 * (double(O) * I + double(B) * I + double(B) * O);  // compulsory traffic
  printf("%d,%d,%d,%d,%d,%.2f,%.2f,%.3f,%.3f\n", variant, threads, B, I, O, t[0], med, flops / med / 1e3, bytes / med / 1e3);
}

int main(int argc, char** argv) {
  std::map<std::string, std::string> a = {{"backend", "cpu"}, {"model", "flat"}, {"threads", "1"}, {"batch", "1"},
      {"rep", "0"}, {"dir", "export"}, {"out", "results/p3/raw"}, {"action", "bench"}, {"dense", "2"},
      {"B", "256"}, {"I", "784"}, {"O", "256"}};
  for (int i = 1; i + 1 < argc; i += 2) a[std::string(argv[i]).substr(2)] = argv[i + 1];
  int threads = atoi(a["threads"].c_str()), B = atoi(a["batch"].c_str());
  if (a["action"] == "kernel") {
    kernel_ablation(threads, atoi(a["B"].c_str()), atoi(a["I"].c_str()), atoi(a["O"].c_str()), atoi(a["dense"].c_str()));
    return 0;
  }
  omp_set_num_threads(threads);
  g_dense_variant = atoi(a["dense"].c_str());
  Dataset ds(a["dir"]);
  auto t0 = Clock::now();
  std::unique_ptr<Backend> be;
  if (a["backend"] == "gpu") {
#ifdef HAVE_GPU
    be = make_gpu_backend(ds.mean, ds.stdv);
#else
    fprintf(stderr, "built without GPU\n"); return 1;
#endif
  } else be = make_cpu_backend(ds.mean, ds.stdv);
  bool hier = a["model"] == "hier";
  bool vr = a["action"] == "verify";  // verification exercises every network
  load_all(*be, a["dir"], !hier || vr, hier || vr);
  double load_s = us(t0, Clock::now()) / 1e6;
  std::string tag = a["backend"] + "_t" + a["threads"] + "_b" + a["batch"];
  mkdir(a["out"].c_str(), 0777);
  if (a["action"] == "verify") { verify(*be, ds, a["out"], a["backend"]); return 0; }

  const int WARM = 20, N = B == 1 ? 1000 : 100;
  auto seq = read_file(a["dir"] + "/seq_b" + a["batch"] + ".i32");
  const int32_t* sq = (const int32_t*)seq.data();
  if (seq.size() != size_t(WARM + N) * B * 4) { fprintf(stderr, "bad sequence file\n"); return 1; }
  Hier H(*be);
  std::vector<uint8_t> buf(size_t(B) * 784);
  std::vector<int> out(B);
  std::vector<double> e2e, comp, dev;
  double cold_s = 0;
  for (int r = 0; r < WARM + N; ++r) {
    for (int j = 0; j < B; ++j) memcpy(&buf[size_t(j) * 784], ds.img(sq[size_t(r) * B + j]), 784);
    auto s = Clock::now();
    if (hier) H.predict(buf.data(), B, out.data());
    else { be->set_input_u8(buf.data(), B); be->run(FLAT, nullptr, B, out.data()); }
    auto e = Clock::now();
    be->take_device_us();  // device time of the whole request is dropped; compute-only run below measures it
    auto s2 = Clock::now();  // compute-only: input already resident (host-normalized or device)
    if (hier) H.predict(buf.data(), B, out.data(), false);
    else be->run(FLAT, nullptr, B, out.data());
    auto e2 = Clock::now();
    double d = be->take_device_us();
    if (r == 0) cold_s = us(s, e) / 1e6;
    if (r >= WARM) { e2e.push_back(us(s, e)); comp.push_back(us(s2, e2)); dev.push_back(d); }
  }
  std::string f = a["out"] + "/" + a["model"] + "_custom_" + tag + "_r" + a["rep"];
  FILE* fp = fopen((f + ".csv").c_str(), "w");
  fprintf(fp, "req,e2e_us,compute_us,device_us\n");
  for (size_t i = 0; i < e2e.size(); ++i) fprintf(fp, "%zu,%.2f,%.2f,%.2f\n", i, e2e[i], comp[i], dev[i]);
  fclose(fp);
  fp = fopen((f + "_mem.json").c_str(), "w");
  fprintf(fp, "{\"load_s\": %.4f, \"cold_first_request_s\": %.6f, \"peak_rss_bytes_process\": %zu, \"backend_alloc_bytes\": %zu}\n",
          load_s, cold_s, peak_rss_bytes(), be->mem_bytes());
  fclose(fp);
  std::sort(e2e.begin(), e2e.end());
  printf("%s %s r%s median_e2e=%.1fus\n", a["model"].c_str(), tag.c_str(), a["rep"].c_str(), e2e[e2e.size() / 2]);
  return 0;
}
