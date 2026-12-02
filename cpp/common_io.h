#pragma once
#include "backend.h"
#include <fstream>
#include <iterator>
inline std::vector<char> read_file(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) { fprintf(stderr, "cannot open %s\n", p.c_str()); exit(1); }
  return std::vector<char>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}
inline std::vector<float> read_f32(const std::string& p) {
  auto b = read_file(p);
  std::vector<float> v(b.size() / 4);
  memcpy(v.data(), b.data(), v.size() * 4);
  return v;
}
struct Dataset {
  std::vector<char> x, y;
  float mean, stdv;
  std::string dir;
  explicit Dataset(const std::string& d) : dir(d) {
    x = read_file(d + "/test_x.u8");
    y = read_file(d + "/test_y.u8");
    FILE* f = fopen((d + "/meta.txt").c_str(), "r");
    double m, s;
    if (!f || fscanf(f, "%lf %lf", &m, &s) != 2) { fprintf(stderr, "bad meta.txt\n"); exit(1); }
    fclose(f);
    mean = float(m); stdv = float(s);
  }
  const uint8_t* img(int i) const { return (const uint8_t*)x.data() + size_t(i) * 784; }
};
inline void load_all(Backend& be, const std::string& dir, bool flat, bool hier) {
  if (flat) be.load(FLAT, read_f32(dir + "/flat.bin"));
  if (hier) for (int n = ROUTER; n < NNETS; ++n) be.load(n, read_f32(dir + "/" + NET_FILE[n] + ".bin"));
}
