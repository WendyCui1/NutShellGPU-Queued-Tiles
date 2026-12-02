#include "mnist/io.hpp"
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <json.hpp>
#include <sstream>
#include <stdexcept>
namespace mnist {
using nlohmann::json;
std::vector<uint8_t> read_bytes(const std::string &path, size_t maximum) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f)
    throw std::runtime_error("cannot open " + path);
  auto n = f.tellg();
  if (n < 0 || uint64_t(n) > maximum)
    throw std::runtime_error("invalid file length: " + path);
  std::vector<uint8_t> data(static_cast<size_t>(n));
  f.seekg(0);
  if (n && !f.read(reinterpret_cast<char *>(data.data()), n))
    throw std::runtime_error("short read: " + path);
  return data;
}
void invalidate_previous_report(int argc, char **argv) {
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::string(argv[i]) != "--out") continue;
    std::filesystem::path out(argv[i + 1]);
    if (!std::filesystem::is_regular_file(out)) continue;
    // A model/input file or malformed output is not a prior successful report.
    auto bytes = read_bytes(out.string());
    auto old = json::parse(bytes.begin(), bytes.end(), nullptr, false);
    if (!old.is_object() || !old.contains("status")) continue;
    if (old["status"] == "PASS" || old["status"] == "RUNNING" || old["status"] == "FAIL") {
      if (!std::filesystem::remove(out))
        throw std::runtime_error("cannot invalidate previous report: " + out.string());
    }
  }
}
static uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
std::string sha256_bytes(const std::vector<uint8_t> &data) {
  static constexpr uint32_t k[] = {
      0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1,
      0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
      0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
      0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
      0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
      0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
      0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
      0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
      0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
      0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
      0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
  std::array<uint32_t, 8> h = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                               0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  auto d = data;
  uint64_t bits = uint64_t(d.size()) * 8;
  d.push_back(0x80);
  while (d.size() % 64 != 56)
    d.push_back(0);
  for (int i = 7; i >= 0; --i)
    d.push_back(uint8_t(bits >> (i * 8)));
  for (size_t off = 0; off < d.size(); off += 64) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i)
      w[i] = (uint32_t(d[off + 4 * i]) << 24) |
             (uint32_t(d[off + 4 * i + 1]) << 16) |
             (uint32_t(d[off + 4 * i + 2]) << 8) | d[off + 4 * i + 3];
    for (int i = 16; i < 64; ++i) {
      auto x = w[i - 15], y = w[i - 2];
      w[i] = (rotr(x, 7) ^ rotr(x, 18) ^ (x >> 3)) + w[i - 16] +
             (rotr(y, 17) ^ rotr(y, 19) ^ (y >> 10)) + w[i - 7];
    }
    auto a = h[0], b = h[1], c = h[2], e = h[4], f = h[5], g = h[6], hh = h[7],
         dd = h[3];
    for (int i = 0; i < 64; ++i) {
      uint32_t t1 = hh + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) +
                    ((e & f) ^ (~e & g)) + k[i] + w[i];
      uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) +
                    ((a & b) ^ (a & c) ^ (b & c));
      hh = g;
      g = f;
      f = e;
      e = dd + t1;
      dd = c;
      c = b;
      b = a;
      a = t1 + t2;
    }
    h[0] += a;
    h[1] += b;
    h[2] += c;
    h[3] += dd;
    h[4] += e;
    h[5] += f;
    h[6] += g;
    h[7] += hh;
  }
  std::ostringstream out;
  out << std::hex << std::setfill('0');
  for (auto v : h)
    out << std::setw(8) << v;
  return out.str();
}
static uint32_t be(const std::vector<uint8_t> &a, size_t o) {
  return (uint32_t(a[o]) << 24) | (uint32_t(a[o + 1]) << 16) |
         (uint32_t(a[o + 2]) << 8) | a[o + 3];
}
Dataset load_dataset(const std::string &images, const std::string &labels) {
  auto a = read_bytes(images, 16 + 60000 * 784), b = read_bytes(labels, 60008);
  if (a.size() < 16 || b.size() < 8)
    throw std::runtime_error("truncated IDX header");
  auto n = be(a, 4);
  if (be(a, 0) != 2051 || be(b, 0) != 2049 || n < 1 || n > 60000 ||
      be(b, 4) != n || be(a, 8) != 28 || be(a, 12) != 28 ||
      a.size() != 16 + size_t(n) * 784 || b.size() != 8 + n)
    throw std::runtime_error("invalid IDX header or length");
  for (size_t i = 8; i < b.size(); ++i)
    if (b[i] > 9)
      throw std::runtime_error("label outside 0..9");
  return {int(n), {a.begin() + 16, a.end()}, {b.begin() + 8, b.end()}};
}
void validate_tensor(const Tensor &t) {
  size_t n = 1;
  if (t.shape.empty())
    throw std::runtime_error("empty shape");
  for (int d : t.shape) {
    if (d < 1 || d > 1000000 || n > 100000000 / size_t(d))
      throw std::runtime_error("invalid tensor shape");
    n *= d;
  }
  if (n != t.data.size())
    throw std::runtime_error("tensor size mismatch");
  for (float v : t.data)
    if (!std::isfinite(v))
      throw std::runtime_error("non-finite tensor");
}
Weights load_weights(const std::string &manifest) {
  auto bytes = read_bytes(manifest, 65536);
  auto m = json::parse(bytes);
  if (m.at("version") != 1 || m.at("network") != "lenet-6-16-120-84-10" ||
      m.at("dtype") != "float32-le" || m.at("layout") != "NCHW/OIHW/OI" ||
      m.at("preprocessing") != "uint8/255" || m.at("file") != "model.bin")
    throw std::runtime_error("unsupported model contract");
  auto path = std::filesystem::path(manifest).parent_path() / "model.bin";
  auto raw = read_bytes(path.string(), 177704);
  auto hash = sha256_bytes(raw);
  if (raw.size() != 177704 || hash != m.at("sha256"))
    throw std::runtime_error("weight length or checksum mismatch");
  const std::vector<std::pair<std::string, std::vector<int>>> shapes = {
      {"conv1.weight", {6, 1, 5, 5}},  {"conv1.bias", {6}},
      {"conv2.weight", {16, 6, 5, 5}}, {"conv2.bias", {16}},
      {"fc1.weight", {120, 256}},      {"fc1.bias", {120}},
      {"fc2.weight", {84, 120}},       {"fc2.bias", {84}},
      {"fc3.weight", {10, 84}},        {"fc3.bias", {10}}};
  const auto &layers = m.at("layers");
  if (!layers.is_array() || layers.size() != 10)
    throw std::runtime_error("wrong layer count");
  Weights result;
  result.sha256 = hash;
  size_t off = 0;
  for (size_t i = 0; i < shapes.size(); ++i) {
    const auto &[name, shape] = shapes[i];
    size_t count = 1;
    for (int d : shape)
      count *= d;
    json descriptor = {{"name", name},
                       {"shape", shape},
                       {"offset_bytes", off},
                       {"nbytes", count * 4}};
    if (layers[i] != descriptor)
      throw std::runtime_error("invalid layer descriptor: " + name);
    Tensor t{shape, std::vector<float>(count)};
    for (size_t j = 0; j < count; ++j) {
      size_t k = off + 4 * j;
      uint32_t v = uint32_t(raw[k]) | (uint32_t(raw[k + 1]) << 8) |
                   (uint32_t(raw[k + 2]) << 16) | (uint32_t(raw[k + 3]) << 24);
      std::memcpy(&t.data[j], &v, 4);
    }
    validate_tensor(t);
    result.layers.emplace(name, std::move(t));
    off += count * 4;
  }
  return result;
}
} // namespace mnist
