// Runtime tests: parity with the NumPy reference, blob validation, and no heap allocation while scoring.
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <new>
#include <sstream>
#include <string>
#include <vector>

#include "vhe/runtime.hpp"

static std::atomic<long> g_allocs{0};
void* operator new(std::size_t n) {
  g_allocs.fetch_add(1);
  if (void* p = std::malloc(n ? n : 1)) return p;
  throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

namespace {
int failures = 0;
#define CHECK(cond, ...)                                  \
  do {                                                    \
    if (!(cond)) {                                        \
      ++failures;                                         \
      std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
      std::fprintf(stderr, __VA_ARGS__);                  \
      std::fprintf(stderr, "\n");                         \
    }                                                     \
  } while (0)

const std::string dir = VHE_MODELS_DIR;

std::vector<float> floats(const std::string& path) {
  const auto b = vhe::read_file(path);
  std::vector<float> v(b.size() / 4);
  std::memcpy(v.data(), b.data(), v.size() * 4);
  return v;
}

void test_dot() {
  std::vector<std::int8_t> a(77), b(77);
  std::int32_t ref = 0;
  for (int i = 0; i < 77; ++i) {
    a[static_cast<std::size_t>(i)] = static_cast<std::int8_t>((i * 37) % 255 - 127);
    b[static_cast<std::size_t>(i)] = static_cast<std::int8_t>(127 - (i * 53) % 255);
    ref += a[static_cast<std::size_t>(i)] * b[static_cast<std::size_t>(i)];
  }
  CHECK(vhe::dot_i8(a.data(), b.data(), a.size()) == ref, "dot_i8 (%s) differs from scalar", vhe::simd_path());
  std::vector<std::int8_t> m(64, -127);
  CHECK(vhe::dot_i8(m.data(), m.data(), 64) == 64 * 127 * 127, "dot_i8 saturating case");
}

void test_autoencoder_parity() {
  vhe::TripAutoencoder ae;
  std::string err;
  const auto blob = vhe::read_file(dir + "/ae_int8.vhm");
  CHECK(ae.load(blob.data(), blob.size(), &err), "load: %s", err.c_str());
  const auto x = floats(dir + "/parity/ae_input.f32");
  const auto ref_ge = floats(dir + "/parity/ae_group_errors.f32");
  const auto ref_rec = floats(dir + "/parity/ae_recon.f32");
  const std::size_t d = ae.n_in(), g = ae.n_groups(), n = x.size() / d;
  CHECK(n == 256 && ref_ge.size() == n * g, "parity vectors have %zu rows", n);
  std::vector<float> ge(g), z(d), rec(d);
  std::size_t exact = 0;
  const long before = g_allocs.load();
  for (std::size_t i = 0; i < n; ++i) {
    ae.group_errors(&x[i * d], ge.data());
    ae.reconstruct(&x[i * d], z.data(), rec.data());
    bool same = std::memcmp(ge.data(), &ref_ge[i * g], g * 4) == 0 && std::memcmp(rec.data(), &ref_rec[i * d], d * 4) == 0;
    exact += same;
  }
  CHECK(g_allocs.load() == before, "scoring allocated %ld times", g_allocs.load() - before);
  CHECK(exact == n, "autoencoder bit-exact on %zu of %zu trips", exact, n);
}

void test_gru_parity() {
  vhe::LogGRU gru;
  std::string err;
  const auto blob = vhe::read_file(dir + "/log_gru_int8.vhm");
  CHECK(gru.load(blob.data(), blob.size(), &err), "load: %s", err.c_str());
  std::ifstream toks(dir + "/parity/gru_tokens.txt"), nll(dir + "/parity/gru_nll.txt");
  std::string tl, nl;
  double worst = 0.0;
  std::size_t lines = 0;
  long allocs = 0;
  while (std::getline(toks, tl) && std::getline(nll, nl)) {
    std::istringstream ts(tl), ns(nl);
    std::vector<std::uint32_t> t;
    std::vector<double> ref;
    std::uint32_t v;
    double r;
    while (ts >> v) t.push_back(v);
    while (ns >> r) ref.push_back(r);
    CHECK(ref.size() + 1 == t.size(), "sequence lengths");
    const long before = g_allocs.load();
    gru.reset();
    for (std::size_t i = 0; i + 1 < t.size() && i < ref.size(); ++i) {
      const double got = gru.step(t[i], t[i + 1]);
      worst = std::fmax(worst, std::fabs(got - ref[i]));
      ++lines;
    }
    allocs += g_allocs.load() - before;
  }
  CHECK(lines > 500, "only %zu lines compared", lines);
  CHECK(worst < 1e-3, "GRU NLL differs by %.2e nats", worst);
  CHECK(allocs == 0, "GRU step allocated %ld times", allocs);
  std::printf("gru parity: %zu lines, max |diff| %.2e nats\n", lines, worst);
}

void test_rejects_bad_blobs() {
  auto blob = vhe::read_file(dir + "/ae_int8.vhm");
  std::string err;
  vhe::TripAutoencoder ae;
  auto bad = blob;
  bad[bad.size() / 2] ^= 0x40;
  CHECK(!ae.load(bad.data(), bad.size(), &err) && err == "checksum mismatch", "flipped bit accepted (%s)", err.c_str());
  CHECK(!ae.load(blob.data(), blob.size() / 2, &err), "truncated blob accepted");
  CHECK(!ae.load(blob.data(), 3, &err), "tiny blob accepted");
  vhe::LogGRU gru;
  CHECK(!gru.load(blob.data(), blob.size(), &err), "autoencoder blob accepted as a GRU");
}

void test_missing_signal_is_neutral() {
  vhe::TripAutoencoder ae;
  std::string err;
  const auto blob = vhe::read_file(dir + "/ae_int8.vhm");
  ae.load(blob.data(), blob.size(), &err);
  std::vector<float> x = floats(dir + "/parity/ae_input.f32");
  x.resize(ae.n_in());
  std::vector<float> z(ae.n_in()), rec(ae.n_in());
  x[3] = std::nanf("");
  ae.reconstruct(x.data(), z.data(), rec.data());
  CHECK(z[3] == 0.0f, "NaN feature should standardise to 0, got %f", static_cast<double>(z[3]));
  x[3] = 1e9f;
  ae.reconstruct(x.data(), z.data(), rec.data());
  CHECK(z[3] == 8.0f, "feature should clip at 8, got %f", static_cast<double>(z[3]));
}
}  // namespace

int main() {
  test_dot();
  test_autoencoder_parity();
  test_gru_parity();
  test_rejects_bad_blobs();
  test_missing_signal_is_neutral();
  if (failures) {
    std::fprintf(stderr, "%d check(s) failed\n", failures);
    return 1;
  }
  std::printf("all runtime checks passed (%s)\n", vhe::simd_path());
  return 0;
}
