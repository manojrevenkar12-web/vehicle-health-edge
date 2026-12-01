// vehicle-health-edge on-device runtime: the int8 trip autoencoder and the int8-weight log GRU.
//
// Models load from `.vhm` blobs exported by `vhe train` (format in docs/adr/0003-int8-runtime.md). All memory is
// allocated in load(); scoring a trip or a log line allocates nothing and does not throw.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace vhe {

struct DenseLayer {
  std::uint32_t in = 0, out = 0;
  bool relu = false;
  float s_in = 1.0f;               // input activation scale (symmetric int8)
  std::vector<float> sw;           // per-output-channel weight scale
  std::vector<std::int8_t> w;      // [out][in]
  std::vector<float> b;
};

class TripAutoencoder {
 public:
  // Returns false and fills err on a malformed, truncated or corrupted blob.
  bool load(const std::uint8_t* data, std::size_t size, std::string* err);

  // x: n_in() raw trip features (NaN allowed for a missing signal) -> group_errors: n_groups() floats.
  void group_errors(const float* x, float* group_errors) noexcept;
  // Standardised input and reconstruction, n_in() floats each.
  void reconstruct(const float* x, float* z, float* recon) noexcept;

  std::size_t n_in() const { return mean_.size(); }
  std::size_t n_groups() const { return groups_.size(); }
  std::size_t macs() const;
  std::size_t arena_bytes() const { return (buf_a_.size() + buf_b_.size() + z_.size() + recon_.size()) * sizeof(float) + q_.size(); }

 private:
  std::vector<float> mean_, std_;
  float clip_ = 8.0f;
  std::vector<std::vector<std::uint32_t>> groups_;
  std::vector<DenseLayer> layers_;
  std::vector<float> buf_a_, buf_b_, z_, recon_;   // arena
  std::vector<std::int8_t> q_;
};

struct QMatrix {
  std::uint32_t rows = 0, cols = 0;
  std::vector<float> scale;        // per row
  std::vector<std::int8_t> w;      // [rows][cols]
};

class LogGRU {
 public:
  bool load(const std::uint8_t* data, std::size_t size, std::string* err);
  void reset() noexcept;
  // Feeds `token` and returns the negative log-likelihood (nats) of `next` under the model.
  float step(std::uint32_t token, std::uint32_t next) noexcept;

  std::uint32_t vocab() const { return vocab_; }
  std::uint32_t hidden() const { return hidden_; }
  std::size_t macs_per_line() const { return ih_.w.size() + hh_.w.size() + out_.w.size(); }
  std::size_t arena_bytes() const { return (x_.size() + gi_.size() + gh_.size() + h_.size() + logits_.size()) * sizeof(float); }

 private:
  std::uint32_t vocab_ = 0, embed_ = 0, hidden_ = 0;
  QMatrix emb_, ih_, hh_, out_;
  std::vector<float> b_ih_, b_hh_, b_o_;
  std::vector<float> x_, gi_, gh_, h_, logits_;   // arena
};

// Exposed for tests: int8 dot product (NEON on Arm, scalar elsewhere; identical integer results).
std::int32_t dot_i8(const std::int8_t* a, const std::int8_t* b, std::size_t n) noexcept;
const char* simd_path() noexcept;

std::vector<std::uint8_t> read_file(const std::string& path);

}  // namespace vhe
