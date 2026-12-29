// Correspondence check for the actual transform-cancellation guard in
// runtime/common/compose.h. Exact small Gaussian-dyadic operator reference.
// Build and run from root:
// c++ -std=c++17 -O2 -Wall -Wextra -Werror -I runtime verification/diagnostics/check_compose_cancel.cpp -o /tmp/check_cancel
// /tmp/check_cancel [seed] [random chains]
#include "common/compose.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using Shape = std::array<int64_t, 3>;
using mrlang::compose::Factor;
using mrlang::compose::Limits;
using mrlang::compose::detail::Maker;
using mrlang::compose::detail::Token;

// Gaussian dyadics, with a single common implicit denominator. Every input
// basis value is 2^16 and every transform has length 4 or 1. Dividing by 2
// therefore stays exact for the bounded number of transforms used here.
// No floating-point tolerance or FFT implementation is part of the oracle.
struct G {
  int64_t re = 0, im = 0;
  bool operator==(const G &g) const { return re == g.re && im == g.im; }
  G operator+(const G &g) const { return {re + g.re, im + g.im}; }
  G operator*(const G &g) const {
    return {re * g.re - im * g.im, re * g.im + im * g.re};
  }
  G conj() const { return {re, -im}; }
};
using Image = std::vector<G>;

struct Step {
  enum Kind { Fft, Weight, Matrix, Real, Roll, Resize } kind;
  Shape in, out;
  int axis = 0;
  int64_t shift = 0;
  bool adjoint = false, centered = false, corner = false;
  std::array<int64_t, 4> shape{1, 1, 1, 1};
  std::vector<float> data; // interleaved integer-valued complex weights
};
struct Statistics {
  size_t canceled = 0, retained = 0, removed = 0, bases = 0, checks = 0;
  size_t rejected_counterexamples = 0;
};

static size_t size(const Shape &shape) {
  return size_t(shape[0] * shape[1] * shape[2]);
}
static Shape coord(size_t i, const Shape &shape) {
  return {int64_t(i) / (shape[1] * shape[2]),
          int64_t(i) / shape[2] % shape[1], int64_t(i) % shape[2]};
}
static size_t at(const Shape &p, const Shape &shape) {
  return size_t((p[0] * shape[1] + p[1]) * shape[2] + p[2]);
}
static bool contains(const Shape &shape, const Shape &p) {
  for (size_t d = 0; d < shape.size(); ++d)
    if (p[d] < 0 || p[d] >= shape[d])
      return false;
  return true;
}
static int64_t mod(int64_t x, int64_t n) {
  return (x % n + n) % n;
}
static G value(const Step &s, size_t index) {
  return {int64_t(s.data.at(2 * index)), int64_t(s.data.at(2 * index + 1))};
}
static G root(int64_t exponent) {
  // exp(-2 pi i exponent / 4), exactly.
  static constexpr G roots[4] = {{1, 0}, {0, -1}, {-1, 0}, {0, 1}};
  return roots[mod(exponent, 4)];
}

static Factor describe(const Step &s) {
  Factor f{};
  const Shape &plain_in = s.adjoint ? s.out : s.in;
  const Shape &plain_out = s.adjoint ? s.in : s.out;
  f.in_rank = f.out_rank = 3;
  std::copy(plain_in.begin(), plain_in.end(), f.in);
  std::copy(plain_out.begin(), plain_out.end(), f.out);
  f.adjoint = s.adjoint;
  f.axis = s.axis;
  switch (s.kind) {
  case Step::Fft:
    f.kind = Factor::TRANSFORM;
    f.axes[s.axis] = 1;
    f.flags = s.centered ? int64_t(Factor::CENTRED) : 0;
    break;
  case Step::Weight:
    f.kind = Factor::WEIGHTS;
    break;
  case Step::Matrix:
    f.kind = Factor::MATRIX;
    break;
  case Step::Real:
    f.kind = Factor::REAL;
    f.axis = s.shift; // number of leading images made real
    break;
  case Step::Roll:
    f.kind = Factor::ROLL;
    f.type = s.shift;
    break;
  case Step::Resize:
    f.kind = Factor::RESIZE;
    f.flags = s.corner ? int64_t(Factor::CORNER) : 0;
    break;
  }
  if (s.kind == Step::Weight || s.kind == Step::Matrix) {
    f.data = reinterpret_cast<const char *>(s.data.data());
    f.type = mrlang::compose::COMPLEX;
    int64_t stride = 1;
    for (int d = (s.kind == Step::Weight ? 2 : 3); d >= 0; --d) {
      f.strides[d] = s.shape[d] == 1 ? 0 : stride;
      stride *= s.shape[d];
    }
  }
  return f;
}

// Independent direct application from the source logical action, including
// the normalization and centered Fourier exponent rather than whatever
// transform the planner happens to emit.
static Image apply_reference(const Step &s, const Image &x) {
  Image y(size(s.out));
  if (x.size() != size(s.in))
    std::abort();
  if (s.kind == Step::Resize || s.kind == Step::Roll) {
    for (size_t i = 0; i < x.size(); ++i) {
      Shape p = coord(i, s.in);
      if (s.kind == Step::Roll) {
        p[s.axis] = mod(p[s.axis] + (s.adjoint ? -s.shift : s.shift),
                        s.out[s.axis]);
      } else if (!s.corner) {
        for (size_t d = 0; d < p.size(); ++d)
          p[d] += s.out[d] / 2 - s.in[d] / 2;
      }
      if (contains(s.out, p))
        y[at(p, s.out)] = x[i];
    }
    return y;
  }
  for (size_t i = 0; i < y.size(); ++i) {
    const Shape p = coord(i, s.out);
    if (s.kind == Step::Fft) {
      const int64_t n = s.in[s.axis], center = s.centered ? n / 2 : 0;
      if (n == 1) {
        y[i] = x[i];
        continue;
      }
      if (n != 4)
        std::abort();
      for (int64_t v = 0; v < n; ++v) {
        Shape q = p;
        q[s.axis] = v;
        G w = root((p[s.axis] - center) * (v - center));
        if (s.adjoint)
          w = w.conj();
        y[i] = y[i] + w * x[at(q, s.in)];
      }
      if (y[i].re % 2 || y[i].im % 2)
        std::abort(); // no silently truncated exact value
      y[i].re /= 2;
      y[i].im /= 2;
    } else if (s.kind == Step::Weight) {
      const size_t j = size_t((p[0] % s.shape[0] * s.shape[1] +
                               p[1] % s.shape[1]) * s.shape[2] +
                              p[2] % s.shape[2]);
      G w = value(s, j);
      y[i] = (s.adjoint ? w.conj() : w) * x[i];
    } else if (s.kind == Step::Matrix) {
      for (int64_t v = 0; v < s.in[0]; ++v) {
        const int64_t row = s.adjoint ? v : p[0];
        const int64_t col = s.adjoint ? p[0] : v;
        const size_t j =
            size_t(((row * s.shape[1] + col) * s.shape[2] +
                     p[1] % s.shape[2]) * s.shape[3] + p[2] % s.shape[3]);
        G w = value(s, j);
        if (s.adjoint)
          w = w.conj();
        y[i] = y[i] + w * x[at({v, p[1], p[2]}, s.in)];
      }
    } else {
      y[i] = p[0] < s.shift ? G{x[i].re, 0} : x[i];
    }
  }
  return y;
}

[[noreturn]] static void fail(const std::vector<Step> &chain, size_t id,
                              const std::string &why) {
  std::cerr << "chain " << id << ": " << why << "\n";
  for (const Step &s : chain)
    std::cerr << "kind " << s.kind << " axis " << s.axis
              << " shift " << s.shift << " adjoint " << s.adjoint
              << " centered " << s.centered << " corner " << s.corner
              << " " << s.in[0] << "x" << s.in[1] << "x" << s.in[2]
              << " -> " << s.out[0] << "x" << s.out[1] << "x" << s.out[2]
              << " data " << s.shape[0] << "x" << s.shape[1] << "x"
              << s.shape[2] << "x" << s.shape[3] << "\n";
  std::exit(1);
}

static Shape grid(const Shape &n) { return {1, n[1], n[2]}; }

// Match actual retained tokens to the same original source operators in
// order. Skipping is permitted only for a removed LINE. This is not a second
// legality predicate: it observes exactly what the actual matcher removed.
// All descriptor fields exercised by this fixture are compared explicitly.
static bool same(const Token &a, const Token &b) {
  return a.kind == b.kind && a.before == b.before && a.after == b.after &&
         a.shift == b.shift && a.wider == b.wider && a.narrower == b.narrower &&
         a.data == b.data && a.number == b.number && a.s == b.s &&
         a.lead == b.lead && a.steps == b.steps && a.outer == b.outer &&
         a.inner == b.inner && a.to == b.to && a.from == b.from &&
         a.row == b.row && a.column == b.column && a.packed == b.packed &&
         a.kept == b.kept && a.line == b.line && a.moved == b.moved &&
         a.axis == b.axis && a.length == b.length && a.reals == b.reals &&
         a.rolled == b.rolled && a.forward == b.forward &&
         a.centred == b.centred && a.terms.empty() && b.terms.empty();
}

static Image execute(const std::vector<Step> &chain,
                     const std::vector<size_t> &kept, const Image &x) {
  Image y = x;
  for (size_t i : kept)
    y = apply_reference(chain[i], y);
  return y;
}

// An expected line count names explicit positive/negative fixtures but is not
// used to compute reference results. For negative fixtures with an inverse
// pair at the ends, also ensure bypassing the actual refusal would change
// the exact denotation (the "wrongly cancel both" mutant).
static void verify(const std::vector<Step> &chain, size_t id,
                   Statistics &stats, int expected_lines,
                   bool counterexample = false) {
  const size_t n = chain.size();
  std::vector<Factor> factors;
  std::vector<size_t> all, kept, middle;
  size_t lines = 0;
  for (size_t i = 0; i < n; ++i) {
    if (i && chain[i - 1].out != chain[i].in)
      fail(chain, id, "fixture domains");
    factors.push_back(describe(chain[i]));
    all.push_back(i);
    if (i && i + 1 < n)
      middle.push_back(i);
    lines += chain[i].kind == Step::Fft;
  }
  Maker before(Limits{}), after(Limits{});
  before.dims = after.dims = 2;
  before.cancel = false;
  if (!before.read(factors.data(), int64_t(n)) ||
      !after.read(factors.data(), int64_t(n)))
    fail(chain, id, "valid descriptors refused");
  if (before.tokens.size() != n || before.grid.size() != n + 1 ||
      after.grid.size() != after.tokens.size() + 1 ||
      after.grid.front() != grid(chain.front().in) ||
      after.grid.back() != grid(chain.back().out))
    fail(chain, id, "unexpected token/grid mapping");
  for (size_t i = 0; i < n; ++i) {
    if (before.grid[i] != grid(chain[i].in) ||
        before.grid[i + 1] != grid(chain[i].out))
      fail(chain, id, "grid mapping");
    const Token &a = before.tokens[i];
    const Step &s = chain[i];
    const Token::Kind kind =
        s.kind == Step::Fft ? Token::LINE : s.kind == Step::Weight ? Token::POINT :
        s.kind == Step::Matrix ? Token::MIX : s.kind == Step::Real ? Token::REAL :
        s.kind == Step::Resize ? Token::SHIFT :
        s.axis == 0 ? Token::MOVE : Token::ROLL;
    if (a.kind != kind || a.before != s.in[0] || a.after != s.out[0])
      fail(chain, id, "unexpected source token kind/image count");
    if (s.kind == Step::Fft &&
        (a.axis != s.axis || a.forward == s.adjoint ||
         a.centred != s.centered || a.length != s.in[s.axis]))
      fail(chain, id, "source transform descriptor mismatch");
  }

  // The actual matcher replaces the last two LINEs with one identity SCALE
  // if all operations have canceled; there is no corresponding input step.
  const bool identity = after.tokens.size() == 1 &&
                        after.tokens[0].kind == Token::SCALE && lines == n;
  size_t cursor = 0, left = 0;
  if (identity) {
    if (after.tokens[0].before != chain.front().in[0] ||
        after.tokens[0].after != chain.back().out[0])
      fail(chain, id, "identity token image count");
    cursor = n;
  } else {
    for (size_t j = 0; j < after.tokens.size(); ++j) {
      const Token &b = after.tokens[j];
      while (cursor < n && !same(before.tokens[cursor], b)) {
        if (chain[cursor].kind != Step::Fft)
          fail(chain, id, "non-transform source step altered or lost");
        ++cursor;
      }
      if (cursor == n || after.grid[j] != grid(chain[cursor].in) ||
          after.grid[j + 1] != grid(chain[cursor].out))
        fail(chain, id, "surviving token not identifiable");
      kept.push_back(cursor++);
      left += b.kind == Token::LINE;
    }
  }
  for (; cursor < n; ++cursor)
    if (chain[cursor].kind != Step::Fft)
      fail(chain, id, "non-transform suffix lost");
  if ((lines != left) != after.cancel || (lines - left) % 2 || before.cancel)
    fail(chain, id, "inconsistent actual line count/cancellation decision");
  if (left != lines) {
    ++stats.canceled;
    stats.removed += lines - left;
  } else {
    ++stats.retained;
  }

  // All real and imaginary basis vectors, not just random image data.
  bool witness = false;
  for (size_t i = 0; i < 2 * size(chain.front().in); ++i) {
    Image x(size(chain.front().in));
    if (i % 2)
      x[i / 2].im = 65536;
    else
      x[i / 2].re = 65536;
    const Image source = execute(chain, all, x);
    const Image target = execute(chain, kept, x);
    if (source != target)
      fail(chain, id, "exact real-coordinate basis mismatch");
    ++stats.bases;
    stats.checks += source.size() * 2;
    if (counterexample)
      witness |= source != execute(chain, middle, x);
  }
  if (int(left) != expected_lines)
    fail(chain, id, "actual cancellation decision disagrees with guard fixture");
  if (counterexample && !witness)
    fail(chain, id, "negative fixture lacked an exact wrong-cancel witness");
  stats.rejected_counterexamples += counterexample;
}

static Step fft(Shape shape, int axis, bool centered = false,
                bool adjoint = false) {
  Step s{Step::Fft, shape, shape, axis, 0, adjoint, centered, false, {}, {}};
  return s;
}
static Step roll(Shape shape, int axis, int64_t shift, bool adjoint = false) {
  Step s{Step::Roll, shape, shape, axis, shift, adjoint, false, false, {}, {}};
  return s;
}
static Step resize(Shape from, Shape to, bool corner, bool adjoint = false) {
  Step s{Step::Resize, from, to, 0, 0, adjoint, false, corner, {}, {}};
  return s;
}
static Step real(Shape shape, int64_t count) {
  return {Step::Real, shape, shape, 0, count, false, false, false, {}, {}};
}
static Step filled(Step s, std::mt19937_64 &rng, bool deterministic) {
  const size_t n = size_t(s.shape[0] * s.shape[1] * s.shape[2] * s.shape[3]);
  s.data.reserve(2 * n);
  for (size_t k = 0; k < n; ++k) {
    if (deterministic) {
      s.data.push_back(float(1 + k));
      s.data.push_back(float(int(k % 3) - 1));
    } else {
      s.data.push_back(float(int(rng() % 5) - 2));
      s.data.push_back(float(int(rng() % 5) - 2));
    }
  }
  return s;
}
static Step weight(Shape shape, int varying_axis, bool adjoint,
                   std::mt19937_64 &rng, bool deterministic = false) {
  Step s{Step::Weight, shape, shape, 0, 0, adjoint, false, false,
         {shape[0], 1, 1, 1}, {}};
  s.shape[varying_axis] = shape[varying_axis];
  return filled(s, rng, deterministic);
}
static Step matrix(Shape in, Shape out, int varying_axis,
                   bool adjoint, std::mt19937_64 &rng,
                   bool deterministic = false) {
  const Shape &plain_in = adjoint ? out : in;
  const Shape &plain_out = adjoint ? in : out;
  Step s{Step::Matrix, in, out, 0, 0, adjoint, false, false,
         {plain_out[0], plain_in[0], 1, 1}, {}};
  if (varying_axis)
    s.shape[varying_axis + 1] = in[varying_axis];
  return filled(s, rng, deterministic);
}

int main(int argc, char **argv) {
  const uint64_t seed = argc > 1 ? std::stoull(argv[1]) : 72239224;
  const size_t count = argc > 2 ? std::stoull(argv[2]) : 1200;
  std::mt19937_64 rng(seed);
  Statistics stats;
  size_t id = 0;
  const Shape shape{2, 4, 4}, smaller{2, 1, 4}, other{2, 4, 1}, channels{3, 4, 4};
  const Step A = fft(shape, 1), AH = fft(shape, 1, false, true);
  verify({A, AH}, id++, stats, 0);
  verify({AH, A}, id++, stats, 0);
  verify({A, weight(shape, 2, false, rng, true), AH}, id++, stats, 0);
  verify({A, weight(shape, 1, true, rng, true), AH}, id++, stats, 2, true);
  verify({A, matrix(shape, channels, 2, false, rng, true),
          fft(channels, 1, false, true)}, id++, stats, 0);
  verify({A, matrix(shape, shape, 1, true, rng, true), AH}, id++, stats, 2, true);
  verify({A, real(shape, 1), AH}, id++, stats, 2, true);
  verify({A, roll(shape, 1, 1), AH}, id++, stats, 2, true);
  verify({A, roll(shape, 2, -1, true), AH}, id++, stats, 0);
  verify({A, roll(shape, 0, 1), AH}, id++, stats, 0);
  verify({A, resize(shape, smaller, true), resize(smaller, shape, true, true),
          AH}, id++, stats, 2, true);
  verify({A, resize(shape, smaller, false), resize(smaller, shape, false, true),
          AH}, id++, stats, 2, true);
  verify({A, resize(shape, other, false),
          fft(other, 1, false, true)}, id++, stats, 0);
  verify({A, fft(shape, 2, true), AH}, id++, stats, 1);
  verify({A, fft(shape, 2), fft(shape, 2, false, true), AH}, id++, stats, 0);
  verify({A, A}, id++, stats, 2, true);
  verify({A, fft(shape, 1, true, true)}, id++, stats, 2, true);
  verify({fft(other, 2), fft(other, 2, false, true)}, id++, stats, 0);

  const auto pick = [&](int n) { return int(rng() % uint64_t(n)); };
  for (size_t k = 0; k < count; ++k) {
    const int axis = 1 + pick(2), orthogonal = 3 - axis;
    const bool adj = pick(2), center = pick(2);
    Shape a{1 + pick(3), 4, 4}, b = a;
    const Step f = fft(a, axis, center, adj);
    auto back = [&](Shape n) { return fft(n, axis, center, !adj); };
    const int family = pick(9);
    std::vector<Step> chain{f};
    int left = 0;
    if (family == 0) {
      chain.push_back(weight(a, orthogonal, pick(2), rng));
      chain.push_back(weight(a, 0, pick(2), rng));
    } else if (family == 1) {
      chain.push_back(weight(a, axis, pick(2), rng));
      left = 2;
    } else if (family == 2) {
      b[0] = 1 + pick(3);
      chain.push_back(matrix(a, b, orthogonal, pick(2), rng));
    } else if (family == 3) {
      b[0] = 1 + pick(3);
      chain.push_back(matrix(a, b, axis, pick(2), rng));
      left = 2;
    } else if (family == 4) {
      chain.push_back(real(a, 1 + pick(int(a[0]))));
      left = 2;
    } else if (family == 5) {
      const int d = pick(3);
      chain.push_back(roll(a, d, 1 + pick(3), pick(2)));
      left = d == axis ? 2 : 0;
    } else if (family == 6) {
      b[orthogonal] = 1 + pick(3);
      chain.push_back(resize(a, b, pick(2), pick(2)));
    } else if (family == 7) {
      Shape shrunk = a;
      shrunk[axis] = 1 + pick(3);
      chain.push_back(resize(a, shrunk, pick(2), pick(2)));
      chain.push_back(resize(shrunk, a, pick(2), pick(2)));
      left = 2;
    } else {
      chain.push_back(fft(a, orthogonal, pick(2), pick(2)));
      left = 1;
    }
    chain.push_back(back(b));
    verify(chain, id++, stats, left);
  }
  if (!stats.canceled || !stats.retained || stats.rejected_counterexamples < 6)
    return 1;
  std::cout << "seed " << seed << "; " << stats.canceled << " canceled, "
            << stats.retained << " retained, " << stats.removed
            << " LINE tokens removed; " << stats.bases << " exact basis actions, "
            << stats.checks << " quadrature comparisons; "
            << stats.rejected_counterexamples << " wrong-cancel witnesses\n";
}
