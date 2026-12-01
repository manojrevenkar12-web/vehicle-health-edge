#include "vhe/runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace vhe {
namespace {

constexpr std::uint32_t kKindAE = 1, kKindGRU = 2;
constexpr std::uint32_t kMaxDim = 4096;

std::uint32_t crc32(const std::uint8_t* p, std::size_t n) {
  std::uint32_t c = 0xFFFFFFFFu;
  for (std::size_t i = 0; i < n; ++i) {
    c ^= p[i];
    for (int k = 0; k < 8; ++k) c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
  }
  return ~c;
}

// Bounds-checked little-endian reader. Every read fails closed.
class Reader {
 public:
  Reader(const std::uint8_t* d, std::size_t n) : d_(d), n_(n) {}
  bool u32(std::uint32_t* v) {
    if (!need(4)) return false;
    *v = static_cast<std::uint32_t>(d_[o_]) | static_cast<std::uint32_t>(d_[o_ + 1]) << 8 |
         static_cast<std::uint32_t>(d_[o_ + 2]) << 16 | static_cast<std::uint32_t>(d_[o_ + 3]) << 24;
    o_ += 4;
    return true;
  }
  bool f32(float* v, std::size_t count) {
    if (count > (std::numeric_limits<std::size_t>::max)() / 4 || !need(4 * count)) return false;
    for (std::size_t i = 0; i < count; ++i) {
      std::uint32_t u = 0;
      u32(&u);
      std::memcpy(&v[i], &u, 4);
    }
    return true;
  }
  bool i8(std::int8_t* v, std::size_t count) {
    if (!need(count)) return false;
    std::memcpy(v, d_ + o_, count);
    o_ += count;
    return true;
  }
  bool done() const { return o_ == n_; }

 private:
  bool need(std::size_t k) const { return k <= n_ - o_; }
  const std::uint8_t* d_;
  std::size_t n_, o_ = 0;
};

bool header(const std::uint8_t* data, std::size_t size, std::uint32_t kind, Reader* body, std::string* err) {
  if (size < 16 || std::memcmp(data, "VHM1", 4) != 0) {
    if (err) *err = "not a .vhm blob";
    return false;
  }
  std::uint32_t stored = 0;
  Reader tail(data + size - 4, 4);
  tail.u32(&stored);
  if (stored != crc32(data, size - 4)) {
    if (err) *err = "checksum mismatch";
    return false;
  }
  *body = Reader(data + 4, size - 8);
  std::uint32_t version = 0, k = 0;
  if (!body->u32(&version) || !body->u32(&k) || version != 1 || k != kind) {
    if (err) *err = "unsupported version or wrong model kind";
    return false;
  }
  return true;
}

bool fail(std::string* err, const char* msg) {
  if (err) *err = msg;
  return false;
}

bool read_qmatrix(Reader& r, std::uint32_t rows, std::uint32_t cols, QMatrix* m) {
  m->rows = rows;
  m->cols = cols;
  m->scale.resize(rows);
  m->w.resize(static_cast<std::size_t>(rows) * cols);
  return r.f32(m->scale.data(), rows) && r.i8(m->w.data(), m->w.size());
}

// y[o] = scale[o] * sum_i w[o][i] * x[i]  (+ b[o]); float32 accumulation in index order
void matvec(const QMatrix& m, const float* x, const float* b, float* y) noexcept {
  for (std::uint32_t o = 0; o < m.rows; ++o) {
    const std::int8_t* row = m.w.data() + static_cast<std::size_t>(o) * m.cols;
    float acc = 0.0f;
    for (std::uint32_t i = 0; i < m.cols; ++i) acc += static_cast<float>(row[i]) * x[i];
    y[o] = m.scale[o] * acc + (b ? b[o] : 0.0f);
  }
}

inline float sigmoid(float v) { return 1.0f / (1.0f + std::exp(-v)); }

}  // namespace

const char* simd_path() noexcept {
#if defined(__ARM_NEON)
  return "neon";
#else
  return "scalar";
#endif
}

std::int32_t dot_i8(const std::int8_t* a, const std::int8_t* b, std::size_t n) noexcept {
  std::size_t i = 0;
  std::int32_t s = 0;
#if defined(__ARM_NEON)
  int32x4_t acc = vdupq_n_s32(0);
  for (; i + 16 <= n; i += 16) {
    const int8x16_t va = vld1q_s8(a + i), vb = vld1q_s8(b + i);
    acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(va), vget_low_s8(vb)));
    acc = vpadalq_s16(acc, vmull_s8(vget_high_s8(va), vget_high_s8(vb)));
  }
  s = vaddvq_s32(acc);
#endif
  for (; i < n; ++i) s += static_cast<std::int32_t>(a[i]) * static_cast<std::int32_t>(b[i]);
  return s;
}

// ------------------------------------------------------------------------------------------------ autoencoder
bool TripAutoencoder::load(const std::uint8_t* data, std::size_t size, std::string* err) {
  Reader r(nullptr, 0);
  if (!header(data, size, kKindAE, &r, err)) return false;
  std::uint32_t n_in, n_layers, n_groups;
  if (!r.u32(&n_in) || !r.u32(&n_layers) || n_in == 0 || n_in > kMaxDim || n_layers == 0 || n_layers > 32) return fail(err, "bad shape");
  mean_.assign(n_in, 0.0f);
  std_.assign(n_in, 1.0f);
  if (!r.f32(mean_.data(), n_in) || !r.f32(std_.data(), n_in) || !r.f32(&clip_, 1)) return fail(err, "truncated scaler");
  if (!r.u32(&n_groups) || n_groups == 0 || n_groups > n_in) return fail(err, "bad groups");
  groups_.assign(n_groups, {});
  for (auto& g : groups_) {
    std::uint32_t k;
    if (!r.u32(&k) || k == 0 || k > n_in) return fail(err, "bad group size");
    g.resize(k);
    for (auto& idx : g)
      if (!r.u32(&idx) || idx >= n_in) return fail(err, "group index out of range");
  }
  layers_.assign(n_layers, {});
  std::uint32_t prev = n_in, widest = n_in;
  for (auto& L : layers_) {
    std::uint32_t relu;
    if (!r.u32(&L.in) || !r.u32(&L.out) || !r.u32(&relu) || L.in != prev || L.out == 0 || L.out > kMaxDim) return fail(err, "bad layer shape");
    L.relu = relu != 0;
    L.sw.resize(L.out);
    L.b.resize(L.out);
    L.w.resize(static_cast<std::size_t>(L.out) * L.in);
    if (!r.f32(&L.s_in, 1) || !r.f32(L.sw.data(), L.out) || !r.i8(L.w.data(), L.w.size()) || !r.f32(L.b.data(), L.out)) return fail(err, "truncated layer");
    if (!(L.s_in > 0.0f)) return fail(err, "bad activation scale");
    prev = L.out;
    widest = std::max(widest, L.out);
  }
  if (prev != n_in) return fail(err, "output width differs from input width");
  if (!r.done()) return fail(err, "trailing bytes");
  buf_a_.assign(widest, 0.0f);
  buf_b_.assign(widest, 0.0f);
  z_.assign(n_in, 0.0f);
  recon_.assign(n_in, 0.0f);
  q_.assign(widest, 0);
  return true;
}

std::size_t TripAutoencoder::macs() const {
  std::size_t m = 0;
  for (const auto& L : layers_) m += L.w.size();
  return m;
}

void TripAutoencoder::reconstruct(const float* x, float* z, float* recon) noexcept {
  const std::size_t n = n_in();
  for (std::size_t i = 0; i < n; ++i) {
    float v = (x[i] - mean_[i]) / std_[i];
    if (std::isnan(v)) v = 0.0f;
    z[i] = std::min(std::max(v, -clip_), clip_);
  }
  const float* in = z;
  float* out = buf_a_.data();
  for (const auto& L : layers_) {
    for (std::uint32_t i = 0; i < L.in; ++i) {
      const float q = std::nearbyint(in[i] / L.s_in);
      q_[i] = static_cast<std::int8_t>(std::min(std::max(q, -127.0f), 127.0f));
    }
    for (std::uint32_t o = 0; o < L.out; ++o) {
      const std::int32_t acc = dot_i8(L.w.data() + static_cast<std::size_t>(o) * L.in, q_.data(), L.in);
      const float m = L.sw[o] * L.s_in;
      const float y = static_cast<float>(acc) * m + L.b[o];
      out[o] = L.relu ? std::max(y, 0.0f) : y;
    }
    in = out;
    out = (out == buf_a_.data()) ? buf_b_.data() : buf_a_.data();
  }
  std::copy(in, in + n, recon);
}

void TripAutoencoder::group_errors(const float* x, float* ge) noexcept {
  float* recon = recon_.data();
  reconstruct(x, z_.data(), recon);
  for (std::size_t g = 0; g < groups_.size(); ++g) {
    float acc = 0.0f;
    for (std::uint32_t idx : groups_[g]) {
      const float d = z_[idx] - recon[idx];
      const float se = d * d;
      acc = acc + se;
    }
    ge[g] = acc / static_cast<float>(groups_[g].size());
  }
}

// ------------------------------------------------------------------------------------------------ log GRU
bool LogGRU::load(const std::uint8_t* data, std::size_t size, std::string* err) {
  Reader r(nullptr, 0);
  if (!header(data, size, kKindGRU, &r, err)) return false;
  if (!r.u32(&vocab_) || !r.u32(&embed_) || !r.u32(&hidden_) || vocab_ < 2 || vocab_ > kMaxDim || embed_ == 0 || embed_ > kMaxDim ||
      hidden_ == 0 || hidden_ > kMaxDim)
    return fail(err, "bad shape");
  const std::uint32_t H3 = 3 * hidden_;
  b_ih_.resize(H3);
  b_hh_.resize(H3);
  b_o_.resize(vocab_);
  if (!read_qmatrix(r, vocab_, embed_, &emb_) || !read_qmatrix(r, H3, embed_, &ih_) || !r.f32(b_ih_.data(), H3) ||
      !read_qmatrix(r, H3, hidden_, &hh_) || !r.f32(b_hh_.data(), H3) || !read_qmatrix(r, vocab_, hidden_, &out_) || !r.f32(b_o_.data(), vocab_))
    return fail(err, "truncated weights");
  if (!r.done()) return fail(err, "trailing bytes");
  x_.assign(embed_, 0.0f);
  gi_.assign(H3, 0.0f);
  gh_.assign(H3, 0.0f);
  h_.assign(hidden_, 0.0f);
  logits_.assign(vocab_, 0.0f);
  return true;
}

void LogGRU::reset() noexcept { std::fill(h_.begin(), h_.end(), 0.0f); }

float LogGRU::step(std::uint32_t token, std::uint32_t next) noexcept {
  if (token >= vocab_) token = vocab_ - 2;   // unknown template
  if (next >= vocab_) next = vocab_ - 2;
  const std::int8_t* e = emb_.w.data() + static_cast<std::size_t>(token) * embed_;
  for (std::uint32_t j = 0; j < embed_; ++j) x_[j] = static_cast<float>(e[j]) * emb_.scale[token];
  matvec(ih_, x_.data(), b_ih_.data(), gi_.data());
  matvec(hh_, h_.data(), b_hh_.data(), gh_.data());
  const std::uint32_t H = hidden_;
  for (std::uint32_t k = 0; k < H; ++k) {
    const float r = sigmoid(gi_[k] + gh_[k]);
    const float z = sigmoid(gi_[H + k] + gh_[H + k]);
    const float n = std::tanh(gi_[2 * H + k] + r * gh_[2 * H + k]);
    h_[k] = (1.0f - z) * n + z * h_[k];
  }
  matvec(out_, h_.data(), b_o_.data(), logits_.data());
  const float mx = *std::max_element(logits_.begin(), logits_.end());
  float s = 0.0f;
  for (float l : logits_) s += std::exp(l - mx);
  return mx + std::log(s) - logits_[next];
}

std::vector<std::uint8_t> read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  return std::vector<std::uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

}  // namespace vhe
