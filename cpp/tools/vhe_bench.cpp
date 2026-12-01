// vhe_bench <models_dir>: latency per trip (autoencoders) and per log line (GRU), arena bytes, MACs. Prints JSON.
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

#include "vhe/runtime.hpp"

namespace {
volatile float sink = 0.0f;

template <class F>
double us_per_call(F&& f, int iters) {
  for (int i = 0; i < iters / 10; ++i) f(i);   // warm up
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < iters; ++i) f(i);
  const auto t1 = std::chrono::steady_clock::now();
  return std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
}
}  // namespace

int main(int argc, char** argv) {
  const std::string dir = argc > 1 ? argv[1] : "models";
  std::string err;
  std::printf("{\n \"simd\": \"%s\",\n \"models\": {\n", vhe::simd_path());
  const char* names[] = {"ae", "student"};
  const char* files[] = {"/ae_int8.vhm", "/ae_student_int8.vhm"};
  for (int k = 0; k < 2; ++k) {
    vhe::TripAutoencoder ae;
    const auto blob = vhe::read_file(dir + files[k]);
    if (!ae.load(blob.data(), blob.size(), &err)) {
      std::fprintf(stderr, "%s: %s\n", files[k], err.c_str());
      return 1;
    }
    std::vector<float> x(ae.n_in()), ge(ae.n_groups());
    const double us = us_per_call([&](int i) {
      x[static_cast<std::size_t>(i) % x.size()] = static_cast<float>(i % 7);
      ae.group_errors(x.data(), ge.data());
      sink = sink + ge[0];
    }, 200000);
    std::printf("  \"%s\": {\"us\": %.3f, \"macs\": %zu, \"arena_bytes\": %zu, \"blob_bytes\": %zu},\n", names[k], us, ae.macs(), ae.arena_bytes(), blob.size());
  }
  vhe::LogGRU gru;
  const auto blob = vhe::read_file(dir + "/log_gru_int8.vhm");
  if (!gru.load(blob.data(), blob.size(), &err)) {
    std::fprintf(stderr, "gru: %s\n", err.c_str());
    return 1;
  }
  const std::uint32_t V = gru.vocab();
  const double us = us_per_call([&](int i) {
    const auto t = static_cast<std::uint32_t>(i) % (V - 2);
    sink = sink + gru.step(t, (t + 1) % (V - 2));
  }, 100000);
  std::printf("  \"gru\": {\"us_per_line\": %.3f, \"macs_per_line\": %zu, \"arena_bytes\": %zu, \"blob_bytes\": %zu}\n }\n}\n", us, gru.macs_per_line(),
              gru.arena_bytes(), blob.size());
  return 0;
}
