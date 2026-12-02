#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <vector>
namespace mnist {
struct Tensor {
  std::vector<int> shape;
  std::vector<float> data;
};
struct Dataset {
  int count;
  std::vector<uint8_t> images, labels;
};
struct Weights {
  std::map<std::string, Tensor> layers;
  std::string sha256;
};
std::vector<uint8_t> read_bytes(const std::string &path,
                                size_t maximum = 64 * 1024 * 1024);
std::string sha256_bytes(const std::vector<uint8_t> &data);
Dataset load_dataset(const std::string &images, const std::string &labels);
Weights load_weights(const std::string &manifest);
void validate_tensor(const Tensor &t);
// Remove only a previous machine report, before a new attempt can fail.
void invalidate_previous_report(int argc, char **argv);
} // namespace mnist
