// vhe_score ae  <blob> <features.f32> <n> <group_errors.f32> <recon.f32>
// vhe_score gru <blob> <tokens.txt> <nll.txt>
// Runs the on-device models over exported vectors so the Python side can check parity.
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "vhe/runtime.hpp"

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: vhe_score ae|gru ...\n");
    return 2;
  }
  const std::string mode = argv[1];
  std::string err;
  if (mode == "ae" && argc == 7) {
    vhe::TripAutoencoder ae;
    const auto blob = vhe::read_file(argv[2]);
    if (!ae.load(blob.data(), blob.size(), &err)) {
      std::fprintf(stderr, "load: %s\n", err.c_str());
      return 1;
    }
    const auto raw = vhe::read_file(argv[3]);
    const std::size_t n = std::stoul(argv[4]), d = ae.n_in();
    if (raw.size() != n * d * sizeof(float)) {
      std::fprintf(stderr, "input size mismatch\n");
      return 1;
    }
    std::vector<float> x(n * d), ge(n * ae.n_groups()), z(d), rec(n * d);
    std::memcpy(x.data(), raw.data(), raw.size());
    for (std::size_t i = 0; i < n; ++i) {
      ae.group_errors(&x[i * d], &ge[i * ae.n_groups()]);
      ae.reconstruct(&x[i * d], z.data(), &rec[i * d]);
    }
    std::ofstream(argv[5], std::ios::binary).write(reinterpret_cast<const char*>(ge.data()), static_cast<std::streamsize>(ge.size() * sizeof(float)));
    std::ofstream(argv[6], std::ios::binary).write(reinterpret_cast<const char*>(rec.data()), static_cast<std::streamsize>(rec.size() * sizeof(float)));
    return 0;
  }
  if (mode == "gru" && argc == 5) {
    vhe::LogGRU gru;
    const auto blob = vhe::read_file(argv[2]);
    if (!gru.load(blob.data(), blob.size(), &err)) {
      std::fprintf(stderr, "load: %s\n", err.c_str());
      return 1;
    }
    std::ifstream in(argv[3]);
    std::ofstream out(argv[4]);
    out.precision(9);
    std::string line;
    while (std::getline(in, line)) {
      std::istringstream ss(line);
      std::vector<std::uint32_t> t;
      std::uint32_t v;
      while (ss >> v) t.push_back(v);
      gru.reset();
      for (std::size_t i = 0; i + 1 < t.size(); ++i) out << (i ? " " : "") << gru.step(t[i], t[i + 1]);
      out << "\n";
    }
    return 0;
  }
  std::fprintf(stderr, "bad arguments\n");
  return 2;
}
