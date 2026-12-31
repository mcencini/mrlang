// Standalone arithmetic diagnostic for #230, not a native ABI test.
#include <cassert>
#include <cstddef>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

struct Existing {
  int n = 0;
  float mean = 0, sum = 0;
  void merge(const Existing &b) {
    float d = b.mean - mean;
    float part = float(double(b.n) / (n + b.n));
    mean += d * part;
    float by = float(double(n) * b.n / (n + b.n));
    sum += by * d * d;
    sum += b.sum;
    n += b.n;
  }
  void add(float x) { merge({1, x, 0}); }
  float variance() const { return sum / (n - 1); }
};

// Diagnostic alternative, not a selected production representation.
struct Normalized {
  int n = 0;
  double mean = 0, population = 0;
  void merge(const Normalized &b) {
    if (!b.n) return;
    if (!n) { *this = b; return; }
    double d = b.mean - mean;
    double wa = double(n) / (n + b.n), wb = double(b.n) / (n + b.n);
    population = wa * population + wb * b.population + wa * wb * d * d;
    mean += wb * d;
    n += b.n;
  }
  void add(float x) { merge({1, x, 0}); }
  float variance() const { return float(population * n / (n - 1)); }
};

long double oracle(const std::vector<float> &v) {
  long double mean = 0, sum = 0;
  for (auto x : v) mean += x;
  mean /= v.size();
  for (auto x : v) {
    long double d = x - mean;
    sum += d * d;
  }
  return sum / (v.size() - 1);
}

template <class State> float variance(const std::vector<float> &v, size_t cut) {
  State a, b;
  for (size_t i = 0; i < cut; ++i) a.add(v[i]);
  for (size_t i = cut; i < v.size(); ++i) b.add(v[i]);
  if (b.n) a.merge(b);
  return a.variance();
}

int main() {
  int checks = 0;
  for (int exponent : {-20, 0, 20}) {
    float x = std::ldexp(1.0f, exponent);
    float y = std::nextafter(x, std::numeric_limits<float>::infinity());
    std::vector<float> v{x, y, y};
    auto ref = oracle(v);
    for (size_t cut = 1; cut <= v.size(); ++cut) {
      auto old = variance<Existing>(v, cut);
      auto fixed = variance<Normalized>(v, cut);
      std::printf("e=%d cut=%zu existing/ref=%.9Lg normalized/ref=%.9Lg\n",
                  exponent, cut, old / ref, fixed / ref);
      assert(std::abs(fixed / ref - 1) < 1e-6L);
      if (cut == 1) assert(std::abs(old / ref - 1) < 1e-6L);
      if (cut == 3) assert(old / ref > 1.7L);
      ++checks;
    }
  }
  std::vector<float> v{1e19f, -1e19f, 1e19f, -1e19f, 1e19f, -1e19f, 1e19f, -1e19f};
  auto ref = oracle(v);
  for (size_t cut = 1; cut <= v.size(); ++cut) {
    auto fixed = variance<Normalized>(v, cut);
    assert(std::isfinite(fixed) && std::abs(fixed / ref - 1) < 1e-6L);
    ++checks;
  }
  std::printf("%d independent scalar controls passed\n", checks);
}
