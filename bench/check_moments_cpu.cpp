// CPU moments ABI regression: PRODUCTS deliberately has no mean buffer.
// Clang: -std=c++17 -O1 -g -fsanitize=undefined,pointer-overflow
//        -fno-sanitize-recover=all
// Compile this file together with runtime/cpu/moments.cpp, then run the binary.
// With GCC, add -fopenmp to exercise the two-thread cases.
#include "../runtime/moments.h"

#include <iostream>
#include <vector>

using namespace mrlang_moments;
extern "C" int64_t mrlang_cpu_moments(const Sums *, int32_t, int32_t);

static bool check(int64_t n, int outputs, int stride, int way, int threads) {
  std::vector<std::vector<float>> values(outputs, std::vector<float>(n * stride));
  std::vector<int32_t> pairs;
  for (int i = 0; i < outputs; ++i)
    for (int j = i; j < outputs; ++j) {
      pairs.push_back(i);
      pairs.push_back(j);
    }
  const auto count = pairs.size() / 2;
  std::vector<float> means(outputs * n), sum(count * n), other(count * n);
  for (int i = 0; i < outputs; ++i)
    for (int64_t j = 0; j < n; ++j) {
      values[i][j * stride] = float((j + 7 * i) % 23 - 11) / 4;
      means[i * n + j] = float((j + 5 * i) % 13 - 6) / 8;
    }
  for (size_t p = 0; p < count; ++p)
    for (int64_t j = 0; j < n; ++j) {
      sum[p * n + j] = float((p + j) % 17) / 8;
      other[p * n + j] = float((p + j) % 19) / 8;
    }
  auto expected_sum = sum, expected_mean = means;
  Sums s{};
  s.mean = way == PRODUCTS ? nullptr : means.data();
  s.sum = sum.data();
  s.other = way == MERGE ? other.data() : nullptr;
  s.pairs = pairs.data();
  s.voxels = n;
  s.before = 2;
  s.more = 2;
  s.outputs = outputs;
  s.count = int32_t(count);
  for (int i = 0; i < outputs; ++i) {
    s.v[i] = values[i].data();
    s.step[i] = stride;
  }
  // Independent per-voxel double reference with exactly representable inputs.
  for (int64_t j = 0; j < n; ++j) {
    std::vector<double> d(outputs);
    for (int i = 0; i < outputs; ++i) {
      d[i] = values[i][j * stride];
      if (way != PRODUCTS) {
        d[i] -= expected_mean[i * n + j];
        expected_mean[i * n + j] += d[i] / 2;
      }
    }
    for (size_t p = 0; p < count; ++p)
      expected_sum[p * n + j] +=
          d[pairs[2 * p]] * d[pairs[2 * p + 1]] + (way == MERGE ? other[p * n + j] : 0);
  }
  return mrlang_cpu_moments(&s, way, threads) == 0 && sum == expected_sum &&
         means == expected_mean;
}

int main() {
  int cases = 0;
  for (int64_t n : {1, 1024, 1025, 2049})
    for (int outputs : {1, 2, 32})
      for (int stride : {1, 2, 3})
        for (int way : {PRODUCTS, CENTRED, MERGE})
          for (int threads : {1, 2}) {
            if (!check(n, outputs, stride, way, threads)) {
              std::cerr << "failed: " << n << ' ' << outputs << ' ' << stride << ' ' << way
                        << ' ' << threads << '\n';
              return 1;
            }
            ++cases;
          }
  std::cout << cases << " cases pass\n";
}
