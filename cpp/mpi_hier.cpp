// MPI hierarchy: rank 0 = preprocess + router + coordinator; ranks 1..P-1 = specialists (model k lives on rank 1+k%(P-1)).
// P == 1: rank 0 runs everything locally with the same Backend code (baseline for scaling).
// Protocol per request, one message each way per busy worker (point-to-point, no collectives in the loop):
//   rank0 -> worker : [int n][int measure][ids n*int][groups n*int][u8 n*784]   (n == 0: empty batch, no reply; n < 0: stop)
//   worker -> rank0 : [ids n*int][global labels n*int]
// The coordinator times each request on its own clock only, from routing to order restoration.
#include <mpi.h>
#include <omp.h>
#include <chrono>
#include <map>
#include <sys/stat.h>
#include "common_io.h"

using Clock = std::chrono::steady_clock;
static double us(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::micro>(b - a).count(); }
static const int TAG = 7;

struct Times { double exec = 0, comm = 0, idle = 0; };

static std::unique_ptr<Backend> make_backend(int gpu, Dataset& ds) {
  if (gpu) {
#ifdef HAVE_GPU
    return make_gpu_backend(ds.mean, ds.stdv);
#else
    fprintf(stderr, "built without GPU\n"); MPI_Abort(MPI_COMM_WORLD, 1);
#endif
  }
  return make_cpu_backend(ds.mean, ds.stdv);
}

static void worker(Backend& be, int rank, const int* owner, Times& T) {
  std::vector<char> in;
  std::vector<int> reply, idx[3], loc(MAXB);
  while (true) {
    auto t0 = Clock::now();
    MPI_Status s;
    MPI_Probe(0, TAG, MPI_COMM_WORLD, &s);  // idle: waiting for work
    int bytes; MPI_Get_count(&s, MPI_BYTE, &bytes);
    in.resize(bytes);
    auto t1 = Clock::now();
    MPI_Recv(in.data(), bytes, MPI_BYTE, 0, TAG, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    auto t2 = Clock::now();
    int n = ((int*)in.data())[0], measure = ((int*)in.data())[1];
    if (measure) { T.idle += us(t0, t1); T.comm += us(t1, t2); }
    if (n < 0) return;
    if (n == 0) continue;
    const int* ids = (int*)in.data() + 2;
    const int* grp = ids + n;
    const uint8_t* data = (const uint8_t*)(grp + n);
    auto e0 = Clock::now();
    be.set_input_u8(data, n);
    reply.assign(size_t(2) * n, 0);
    for (int k = 0; k < 3; ++k) idx[k].clear();
    for (int i = 0; i < n; ++i) idx[grp[i]].push_back(i);
    int pos = 0;
    for (int k = 0; k < 3; ++k) {
      int m = int(idx[k].size());
      if (m == 0) continue;
      if (owner[k] != rank) { fprintf(stderr, "rank %d got group %d it does not host\n", rank, k); MPI_Abort(MPI_COMM_WORLD, 2); }
      be.run(GROUP_NET[k], m == n ? nullptr : idx[k].data(), m, loc.data());
      for (int j = 0; j < m; ++j) { reply[pos] = ids[idx[k][j]]; reply[n + pos] = GROUP_CLASS[k][loc[j]]; ++pos; }
    }
    auto e1 = Clock::now();
    MPI_Send(reply.data(), 2 * n, MPI_INT, 0, TAG, MPI_COMM_WORLD);
    auto e2 = Clock::now();
    if (measure) { T.exec += us(e0, e1); T.comm += us(e1, e2); }
  }
}

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank, P;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &P);
  std::map<std::string, std::string> a = {{"backend", "cpu"}, {"threads", "1"}, {"batch", "1"}, {"rep", "0"},
      {"dir", "export"}, {"out", "results/p3/raw"}, {"action", "bench"}};
  for (int i = 1; i + 1 < argc; i += 2) a[std::string(argv[i]).substr(2)] = argv[i + 1];
  // configuration and model map are distributed from rank 0
  int cfg[4] = {a["backend"] == "gpu", atoi(a["threads"].c_str()), atoi(a["batch"].c_str()), 0};
  int owner[3];
  for (int k = 0; k < 3; ++k) owner[k] = P == 1 ? 0 : 1 + k % (P - 1);
  MPI_Bcast(cfg, 4, MPI_INT, 0, MPI_COMM_WORLD);
  MPI_Bcast(owner, 3, MPI_INT, 0, MPI_COMM_WORLD);
  omp_set_num_threads(cfg[1]);
  Dataset ds(a["dir"]);
  auto t0 = Clock::now();
  auto be = make_backend(cfg[0], ds);
  if (rank == 0) be->load(ROUTER, read_f32(a["dir"] + "/router.bin"));
  for (int k = 0; k < 3; ++k)
    if (owner[k] == rank) be->load(GROUP_NET[k], read_f32(a["dir"] + "/" + NET_FILE[GROUP_NET[k]] + ".bin"));
  double load_s = us(t0, Clock::now()) / 1e6;
  MPI_Barrier(MPI_COMM_WORLD);

  Times T;
  if (rank != 0) {
    worker(*be, rank, owner, T);
  } else {
    const int B = cfg[2];
    const bool verify = a["action"] == "verify";
    const int WARM = 20, N = B == 1 ? 1000 : 100;
    std::vector<int32_t> seq;
    if (!verify) { auto f = read_file(a["dir"] + "/seq_b" + a["batch"] + ".i32"); seq.resize(f.size() / 4); memcpy(seq.data(), f.data(), f.size()); }
    Hier H(*be);
    std::vector<int> grp(MAXB), out(MAXB), seen(MAXB);
    std::vector<std::vector<char>> msg(P);
    std::vector<MPI_Request> req(P);
    std::vector<std::vector<int>> rep(P), pick(P);
    std::vector<uint8_t> buf(size_t(MAXB) * 784);

    // one request of n images (host u8 in buf) -> out[0..n) in input order
    auto request = [&](int n, int measure, Times& t) {
      if (P == 1) { H.predict(buf.data(), n, out.data()); return; }
      auto a0 = Clock::now();
      be->set_input_u8(buf.data(), n);
      be->run(ROUTER, nullptr, n, grp.data());
      auto a1 = Clock::now();
      for (int w = 1; w < P; ++w) pick[w].clear();
      for (int i = 0; i < n; ++i) {
        if (grp[i] == 3) out[i] = GROUP_CLASS[3][0];  // singleton: router decides, no specialist
        else pick[owner[grp[i]]].push_back(i);
      }
      std::fill(seen.begin(), seen.begin() + n, 0);
      for (int w = 1; w < P; ++w) {  // header always sent, even when empty, so workers never block forever
        int m = int(pick[w].size());
        msg[w].resize(8 + size_t(m) * (8 + 784));
        int* h = (int*)msg[w].data();
        h[0] = m; h[1] = measure;
        for (int j = 0; j < m; ++j) {
          h[2 + j] = pick[w][j]; h[2 + m + j] = grp[pick[w][j]];
          memcpy(msg[w].data() + 8 + size_t(m) * 8 + size_t(j) * 784, &buf[size_t(pick[w][j]) * 784], 784);
        }
        MPI_Isend(msg[w].data(), int(msg[w].size()), MPI_BYTE, w, TAG, MPI_COMM_WORLD, &req[w]);
      }
      auto a2 = Clock::now();
      for (int w = 1; w < P; ++w) {
        int m = int(pick[w].size());
        if (m == 0) continue;
        rep[w].resize(size_t(2) * m);
        MPI_Recv(rep[w].data(), 2 * m, MPI_INT, w, TAG, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        for (int j = 0; j < m; ++j) { int id = rep[w][j]; out[id] = rep[w][m + j]; ++seen[id]; }
      }
      for (int w = 1; w < P; ++w) MPI_Wait(&req[w], MPI_STATUS_IGNORE);
      auto a3 = Clock::now();
      for (int i = 0; i < n; ++i) if (grp[i] != 3 && seen[i] != 1) { fprintf(stderr, "sample %d returned %d times\n", i, seen[i]); MPI_Abort(MPI_COMM_WORLD, 3); }
      if (measure) { t.exec += us(a0, a1); t.comm += us(a1, a2); t.idle += us(a2, a3); }
    };

    std::string tag = a["backend"] + "_t" + a["threads"] + "_b" + a["batch"] + "_P" + std::to_string(P);
    mkdir(a["out"].c_str(), 0777);
    if (verify) {
      static const int chunks[] = {256, 1, 3, 7, 64, 100, 255, 2, 37, 128};
      std::vector<int> pred(10000);
      for (int i = 0, c = 0; i < 10000; ++c) {
        int n = std::min(chunks[c % 10], 10000 - i);
        memcpy(buf.data(), ds.img(i), size_t(n) * 784);
        request(n, 0, T);
        memcpy(&pred[i], out.data(), size_t(n) * 4);
        i += n;
      }
      int ok = 0;
      for (int i = 0; i < 10000; ++i) ok += pred[i] == ds.y[i];
      FILE* f = fopen((a["out"] + "/mpi_" + tag + "_hier_pred.i32").c_str(), "wb");
      fwrite(pred.data(), 4, 10000, f); fclose(f);
      printf("mpi %s verify: hier acc %.4f\n", tag.c_str(), ok / 1e4);
    } else {
      std::vector<double> lat;
      Times mine;
      for (int r = 0; r < WARM + N; ++r) {
        for (int j = 0; j < B; ++j) memcpy(&buf[size_t(j) * 784], ds.img(seq[size_t(r) * B + j]), 784);
        int measure = r >= WARM;
        auto s = Clock::now();
        request(B, measure, mine);
        auto e = Clock::now();
        if (measure) lat.push_back(us(s, e));
      }
      T = mine;
      std::string f = a["out"] + "/hier_mpi_" + tag + "_r" + a["rep"];
      FILE* fp = fopen((f + ".csv").c_str(), "w");
      fprintf(fp, "req,e2e_us,compute_us,device_us\n");
      for (size_t i = 0; i < lat.size(); ++i) fprintf(fp, "%zu,%.2f,%.2f,0\n", i, lat[i], lat[i]);
      fclose(fp);
      std::vector<double> l2 = lat; std::sort(l2.begin(), l2.end());
      printf("mpi %s r%s median_e2e=%.1fus load_s=%.2f\n", tag.c_str(), a["rep"].c_str(), l2[l2.size() / 2], load_s);
    }
    // stop workers
    for (int w = 1; w < P; ++w) { int h[2] = {-1, 0}; MPI_Send(h, 2 * 4, MPI_BYTE, w, TAG, MPI_COMM_WORLD); }
  }
  // per-rank metrics (exec / comm / idle, microseconds, measured requests only), coordinated at the end
  double mine[3] = {T.exec, T.comm, T.idle}, all[3 * 64];
  MPI_Gather(mine, 3, MPI_DOUBLE, all, 3, MPI_DOUBLE, 0, MPI_COMM_WORLD);
  if (rank == 0 && a["action"] != "verify") {
    std::string tag = a["backend"] + "_t" + a["threads"] + "_b" + a["batch"] + "_P" + std::to_string(P);
    FILE* fp = fopen((a["out"] + "/hier_mpi_" + tag + "_r" + a["rep"] + "_ranks.csv").c_str(), "w");
    fprintf(fp, "rank,exec_us,comm_us,idle_us\n");
    for (int r = 0; r < P; ++r) fprintf(fp, "%d,%.1f,%.1f,%.1f\n", r, all[3 * r], all[3 * r + 1], all[3 * r + 2]);
    fclose(fp);
  }
  MPI_Finalize();
  return 0;
}
