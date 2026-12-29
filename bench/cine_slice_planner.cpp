// CPU-only diagnostic of general composed passes; no Torch, MLIR or CUDA.
// From the repo root, compile and run:
// c++ -std=c++17 -O2 -Wall -Wextra -I. bench/cine_slice_planner.cpp -o /tmp/cine_slice_planner
// /tmp/cine_slice_planner
//
// Inspect actual descriptors, then execute a small independent scalar oracle
// for the outer-axis matrix round (not a replacement for the runtime). No
// catalogue or MRI-specific rule is needed: independent columns, a packed
// matrix, and two inverse transforms. Warm timings are NOT measured.
#include "runtime/common/compose.h"

#include <complex>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

namespace {
using namespace mrlang::compose;
using C = std::complex<float>;
using Z = std::complex<double>;
using Shape = std::vector<int64_t>;

void require(bool check, const char *why) {
  if (!check)
    throw std::runtime_error(why);
}

Factor factor(Factor::Kind kind, Shape in, Shape out) {
  Factor f{};
  f.kind = kind;
  f.in_rank = in.size();
  f.out_rank = out.size();
  std::copy(in.begin(), in.end(), f.in);
  std::copy(out.begin(), out.end(), f.out);
  return f;
}

Factor weights(Shape in, Shape out, const char *data, Shape strides,
               Number number = COMPLEX) {
  auto f = factor(Factor::WEIGHTS, in, out);
  f.data = data;
  std::copy(strides.begin(), strides.end(), f.strides);
  f.type = number;
  return f;
}

Factor fft(Shape shape, Shape axes) {
  auto f = factor(Factor::TRANSFORM, shape, shape);
  for (auto a : axes)
    f.axes[a] = 1;
  return f;
}

Factor adj(Factor f) {
  f.adjoint = !f.adjoint;
  return f;
}

Factor packed(Shape shape, int axis, const char *data, Shape strides) {
  auto f = factor(Factor::MATRIX, shape, shape);
  f.flags = Factor::PACKED;
  f.axis = axis;
  f.data = data;
  std::copy(strides.begin(), strides.end(), f.strides);
  return f;
}

template <class T> const char *address(const std::vector<T> &v) {
  return reinterpret_cast<const char *>(v.data());
}

Plan make_plan(std::vector<Factor> factors) {
  const Plan p = plan(factors.data(), factors.size(), {64, 4});
  require(p.good, p.why);
  return p;
}

using Signal = std::vector<Z>;

// Deliberately straightforward unitary DFT; not the production FFT code.
// Each axis is applied in isolation. No change of precision or sampling.
void transform(Signal &v, int K, int P, int X, int axis, bool forward) {
  Signal out(v.size());
  const int N = axis == 1 ? P : X;
  const double sign = forward ? -1.0 : 1.0;
  const double pi = std::acos(-1.0);
  for (int k = 0; k < K; ++k)
    for (int y = 0; y < P; ++y)
      for (int x = 0; x < X; ++x) {
        Z s{};
        for (int t = 0; t < N; ++t) {
          const int f = axis == 1 ? y : x;
          const int from = (k * P + (axis == 1 ? t : y)) * X +
                           (axis == 1 ? x : t);
          s += v[from] * std::polar(1.0, sign * 2 * pi * f * t / N);
        }
        out[(k * P + y) * X + x] = s / std::sqrt(double(N));
      }
  v.swap(out);
}

Z weight_at(const Weight &w, int y, int x) {
  require(w.number == COMPLEX || w.number == conjugate(COMPLEX),
          "unexpected weight number");
  C v;
  std::memcpy(&v, w.data + (y * w.s[1] + x * w.s[2]) * sizeof(C), sizeof(C));
  return w.number == COMPLEX ? Z(v) : std::conj(Z(v));
}

Z matrix_at(const Matrix &m, int i, int j, int y, int x) {
  require(m.packed && m.number == COMPLEX && !m.kept && !m.blend.data,
          "expected a plain complex packed matrix");
  const int lo = std::min(i, j), hi = std::max(i, j);
  C v;
  std::memcpy(&v, m.data + (lo + hi * (hi + 1) / 2) * m.row +
                     (y * m.s[1] + x * m.s[2]) * sizeof(C), sizeof(C));
  return i <= j ? Z(v) : std::conj(Z(v));
}

double relative(const Signal &a, const Signal &b) {
  double err = 0, norm = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    err += std::norm(a[i] - b[i]);
    norm += std::norm(a[i]);
  }
  return std::sqrt(err / std::max(norm, 1.e-30));
}

// Input values and maps are intentionally different along all axes: sharing
// a neighbouring set's maps accidentally changes the answer.
C value(int n) {
  return C(float(std::sin(n * 0.31)), float(std::cos(n * 0.23)));
}

void cine(int coils, int frames, int P, int X, bool shared) {
  const int N = P * X;
  std::vector<C> maps(coils * (shared ? 1 : frames) * N);
  std::vector<float> sample(frames * P, 1.f);
  const Shape in{frames, P, X}, out{coils, frames, P, X};
  auto w = weights(in, out, address(maps),
                   {shared ? N : frames * N, shared ? 0 : N, X, 1});
  auto t = fft(out, {2, 3});
  auto d = weights(out, out, address(sample), {0, P, 1, 0}, REALS);
  const Plan p = make_plan({w, t, d, adj(d), adj(t), adj(w)});
  // This is a lower bound/change detector, not an assertion about GPU timing.
  require(p.work == 0, "cine acquired global intermediate storage");
  for (const Part &part : p.parts)
    for (const Pass &pass : part.passes)
      require(pass.kind == Pass::ROUND, "unexpected plain cine schedule");
  std::cout << "cine " << (shared ? "shared" : "unique") << " maps; parts="
            << p.parts.size() << " work=" << p.work << " moved=" << moved(p) << '\n';
}

void sms(int coils, int sets, int rank, int P, int X, bool expanded) {
  const int K = sets * rank, N = P * X;
  const int held = expanded ? K : sets;
  std::vector<C> maps(coils * held * N), matrix(K * (K + 1) / 2 * P);
  for (int c = 0; c < coils; ++c)
    for (int j = 0; j < held; ++j)
      for (int q = 0; q < N; ++q)
        maps[(c * held + j) * N + q] =
            value((c * sets + (expanded ? j / rank : j)) * N + q);
  for (int j = 0; j < K; ++j)
    for (int i = 0; i <= j; ++i)
      for (int y = 0; y < P; ++y) {
        const int at = (i + j * (j + 1) / 2) * P + y;
        matrix[at] = i == j ? C(2.f + j * 0.1f + y * 0.03f, 0) :
                              0.1f * value(at);
      }
  const Shape in{sets, rank, P, X}, out{coils, sets, rank, P, X};
  const Shape flat{coils, K, P, X};
  // This is the Served record with the shared coefficient axis explicit.
  // _composed._records presents FFT/Mix with the flattened coefficient axis.
  const auto w = weights(in, out, address(maps),
                         {held * N, (expanded ? rank : 1) * N,
                          expanded ? N : 0, X, 1});
  const auto t = fft(flat, {2, 3});
  const auto m = packed(flat, 1, address(matrix), {P, 0, 1, 0});
  const Plan p = make_plan({w, t, m, adj(t), adj(w)});

  Signal x(K * N), expected(K * N), observed(K * N), negative(K * N);
  for (size_t i = 0; i < x.size(); ++i)
    x[i] = Z(value(int(i) + 71));
  int pass_count = 0;
  // Baseline descriptors: line, matrix, reverse line. A future general fusion
  // should update this baseline, keeping the oracle and negative control.
  require(p.axes == 2 && p.parts.size() == size_t(coils), "SMS plan shape");
  require(p.inputs == K && p.outputs == K, "SMS images");
  for (int c = 0; c < coils; ++c) {
    const auto &part = p.parts[c];
    pass_count += int(part.passes.size());
    require(part.passes.size() == size_t(2 * K + 1), "SMS baseline pass structure");
    const auto &mid = part.passes[K];
    require(mid.kind == Pass::MATRIX && mid.matrices.size() == 1 &&
                mid.rows == K && mid.count == K, "SMS matrix descriptor");
    const auto &table = mid.matrices.front();
    require(table.s[2] == 0, "readout-independent matrix");
    Signal full(x), by_plan(x);
    for (int k = 0; k < K; ++k) {
      const auto &first = part.passes[k], &last = part.passes[K + 1 + k];
      require(first.kind == Pass::LINE && last.kind == Pass::LINE &&
                  first.axis == 1 && last.axis == 1 &&
                  first.load.weights.size() == 1 && last.store.weights.size() == 1 &&
                  first.load.image == k && last.store.image == k &&
                  last.store.adds == (c != 0), "SMS line descriptor");
      const auto off = (c * held + (expanded ? k : k / rank)) * N;
      require(first.load.weights[0].data == address(maps) + off * sizeof(C) &&
                  last.store.weights[0].data == address(maps) + off * sizeof(C),
              "sharing changed which maps the coefficient uses");
      for (int y = 0; y < P; ++y)
        for (int q = 0; q < X; ++q) {
          const int i = (k * P + y) * X + q;
          full[i] *= Z(maps[off + y * X + q]);
          by_plan[i] *= weight_at(first.load.weights[0], y, q);
        }
    }

    auto mix = [&](Signal &v, bool descriptor, bool varying) {
      Signal out(v.size());
      for (int i = 0; i < K; ++i)
        for (int j = 0; j < K; ++j)
          for (int y = 0; y < P; ++y)
            for (int q = 0; q < X; ++q) {
              Z z;
              if (descriptor)
                z = matrix_at(table, i, j, y, q);
              else {
                const int lo = std::min(i, j), hi = std::max(i, j);
                z = Z(matrix[(lo + hi * (hi + 1) / 2) * P + y]);
                if (i > j) z = std::conj(z);
                if (varying) z *= 1.0 + double(q) / X;
              }
              out[(i * P + y) * X + q] += z * v[(j * P + y) * X + q];
            }
      v.swap(out);
    };

    // Reference: full 2-D Fourier transform, explicit matrix, inverse 2-D FFT.
    transform(full, K, P, X, 1, true);
    Signal wrong = full;
    transform(full, K, P, X, 2, true);
    Signal varying = full;
    mix(full, false, false);
    transform(full, K, P, X, 2, false);
    transform(full, K, P, X, 1, false);
    // Exact readout cancellation: the descriptor reads one line at a time.
    // These scalar operations are not executing the native scheduler.
    transform(by_plan, K, P, X, 1, true);
    mix(by_plan, true, false);
    transform(by_plan, K, P, X, 1, false);
    // Negative control: readout-dependent weights cannot cancel that axis.
    mix(wrong, false, true);
    mix(varying, false, true);
    transform(wrong, K, P, X, 1, false);
    transform(varying, K, P, X, 2, false);
    transform(varying, K, P, X, 1, false);

    for (int k = 0; k < K; ++k) {
      const auto off = (c * held + (expanded ? k : k / rank)) * N;
      const auto &last = part.passes[K + 1 + k];
      for (int y = 0; y < P; ++y)
        for (int q = 0; q < X; ++q) {
          const int i = (k * P + y) * X + q;
          const Z map = std::conj(Z(maps[off + y * X + q]));
          expected[i] += full[i] * map;
          observed[i] += by_plan[i] * weight_at(last.store.weights[0], y, q);
          negative[i] += (wrong[i] - varying[i]) * map;
        }
    }
  }
  require(p.work == K * N, "SMS baseline scratch changed");
  require(detail::unmixed(p, 1) == 0 && detail::unmixed(p, 2) == X,
          "outer axis must mix; readout can strip");
  const auto stages_here = stages(p.parts.front(),
                                  [](int d, int64_t n) { return d == 2 && n > 1; });
  require(stages_here.size() == 1 && stages_here[0].axis == 2,
          "SMS independent-readout stage changed");
  const double rel = relative(expected, observed);
  require(rel < 1.e-12, "matrix round disagrees with full 2-D DFT reference");
  // Compute an actual norm of the negative residual, normalized to reference.
  double neg = 0, den = 0;
  for (size_t i = 0; i < negative.size(); ++i) {
    neg += std::norm(negative[i]); den += std::norm(expected[i]);
  }
  require(std::sqrt(neg / den) > 0.01, "varying readout cancellation appeared valid");

  // Check that the actual planner retains the readout transform where the
  // matrix varies along it, independent of the mathematical negative control.
  std::vector<C> varying_weights(K * (K + 1) / 2 * P * X);
  for (size_t i = 0; i < varying_weights.size(); ++i)
    varying_weights[i] = matrix[i / X] * (1.f + float(i % X) / X);
  const auto varying_m = packed(flat, 1, address(varying_weights),
                                {P * X, 0, X, 1});
  const Plan varying_plan = make_plan({w, t, varying_m, adj(t), adj(w)});
  require(detail::unmixed(varying_plan, 2) == 0,
          "planner cancelled a readout with varying matrix weights");

  const auto grouped = groups(p, 32768);
  int launches = 0;
  for (const auto &g : grouped)
    launches += p.parts[g.first].passes.size();
  std::cout << "SMS sets=" << sets << " rank=" << rank << " grid=" << P << "x"
            << X << " " << (expanded ? "expanded" : "compact")
            << " passes=" << pass_count << " grouped=" << launches
            << " scratch=" << p.work << " moved=" << moved(p)
            << " rel=" << rel << " varying-readout residual=" << std::sqrt(neg / den)
            << '\n';
}
} // namespace

int main() {
  try {
    cine(4, 8, 16, 24, true);
    cine(4, 8, 16, 24, false);
    for (bool expanded : {false, true}) {
      sms(3, 3, 2, 7, 9, expanded);
      sms(2, 1, 4, 8, 6, expanded);
      sms(4, 3, 4, 16, 24, expanded);
    }
  } catch (const std::exception &e) {
    std::cerr << "cine/slice planner: " << e.what() << '\n';
    return EXIT_FAILURE;
  }
}
