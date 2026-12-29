// Standalone developer-side correspondence check for Passes.lean::only_the_window
// and weights_through_a_shift, on a restricted subset of valid Factor chains.
// Build from root, in a shell:
// c++ -std=c++17 -O2 -Wall -Wextra -Werror -I runtime verification/diagnostics/check_compose_windows.cpp -o /tmp/check_windows
// Then /tmp/check_windows [unsigned seed] [number of chains].
// No runtime or generated kernel is invoked; no floating-point guarantee.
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
using Mask = std::vector<unsigned char>;
using mrlang::compose::Factor;
using mrlang::compose::Limits;
using mrlang::compose::detail::Maker;

struct Edge {
  size_t from, to;
};
struct Step {
  // Independent logical description, in application order.
  enum Kind { Resize, Fourier, Roll, Weight } kind;
  Shape in, out;
  int axis = 0;
  bool corner = false, centered = false, adjoint = false;
  int64_t shift = 0;
};
struct Statistics {
  size_t admitted = 0, rejected_empty = 0, rejected_roll = 0;
  size_t positions_checked = 0, windows_checked = 0;
  size_t conservative_extra = 0, extra_windows = 0;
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

// Enumerate nonzero structural dependencies of each logical source operation.
// Every DFT coefficient is nonzero. We use Boolean graph reachability, not
// actual values; cancellations cannot make this structural support unsound.
static std::vector<Edge> edges(const Step &s) {
  std::vector<Edge> result;
  for (size_t i = 0; i < size(s.in); ++i) {
    Shape p = coord(i, s.in);
    if (s.kind == Step::Resize) {
      // Source and destination use floor(n/2) as the center. A corner-aligned
      // operator uses the origin instead. Out-of-domain samples are discarded.
      if (!s.corner)
        for (size_t d = 0; d < p.size(); ++d)
          p[d] += s.out[d] / 2 - s.in[d] / 2;
      if (contains(s.out, p))
        result.push_back({i, at(p, s.out)});
    } else if (s.kind == Step::Fourier) {
      for (int64_t j = 0; j < s.out[s.axis]; ++j) {
        p[s.axis] = j;
        result.push_back({i, at(p, s.out)});
      }
    } else {
      if (s.kind == Step::Roll)
        p[s.axis] =
            mod(p[s.axis] + (s.adjoint ? -s.shift : s.shift), s.out[s.axis]);
      result.push_back({i, at(p, s.out)});
    }
  }
  return result;
}

static Factor describe(const Step &s) {
  Factor f{};
  // Factor describes the plain operator even when it is applied adjoint.
  const Shape &plain_in = s.adjoint ? s.out : s.in;
  const Shape &plain_out = s.adjoint ? s.in : s.out;
  f.in_rank = f.out_rank = 3;
  std::copy(plain_in.begin(), plain_in.end(), f.in);
  std::copy(plain_out.begin(), plain_out.end(), f.out);
  f.adjoint = s.adjoint;
  switch (s.kind) {
  case Step::Resize:
    f.kind = Factor::RESIZE;
    f.flags = s.corner ? int64_t(Factor::CORNER) : 0;
    break;
  case Step::Fourier:
    f.kind = Factor::TRANSFORM;
    f.axes[s.axis] = 1;
    f.flags = s.centered ? int64_t(Factor::CENTRED) : 0;
    break;
  case Step::Roll:
    f.kind = Factor::ROLL;
    f.axis = s.axis;
    f.type = s.shift;
    break;
  case Step::Weight: {
    // All values are finite and nonzero. windows() only examines descriptors,
    // but give the descriptor a real backing array of adequate size anyway.
    static const std::array<float, 125> values = [] {
      std::array<float, 125> x{};
      x.fill(2);
      return x;
    }();
    f.kind = Factor::WEIGHTS;
    f.type = mrlang::compose::REALS;
    f.data = reinterpret_cast<const char *>(values.data());
    f.strides[2] = 1;
    f.strides[1] = plain_out[2];
    f.strides[0] = plain_out[1] * plain_out[2];
    break;
  }
  }
  return f;
}

[[noreturn]] static void fail(const std::vector<Step> &chain, size_t id,
                              const std::string &why) {
  std::cerr << "chain " << id << ": " << why << "\n";
  for (const Step &s : chain) {
    std::cerr << "kind " << s.kind << " axis " << s.axis
              << " shift " << s.shift << " adjoint " << s.adjoint
              << " corner " << s.corner << " centered " << s.centered << " "
              << s.in[0] << "x" << s.in[1] << "x" << s.in[2] << " -> "
              << s.out[0] << "x" << s.out[1] << "x" << s.out[2] << "\n";
  }
  std::exit(1);
}

static bool nonempty(const Mask &mask) {
  return std::any_of(mask.begin(), mask.end(), [](unsigned char x) { return x != 0; });
}

// This is an independent whole-graph forward/backward transitive reachability
// computation, with explicit edges (not an interval/window recurrence).
static void verify(const std::vector<Step> &chain, size_t id,
                   Statistics &stats) {
  const size_t n = chain.size();
  std::vector<Shape> shape{chain.front().in};
  std::vector<Factor> factors;
  std::vector<std::vector<Edge>> graph;
  for (const Step &s : chain) {
    if (shape.back() != s.in)
      fail(chain, id, "fixture has inconsistent domains");
    shape.push_back(s.out);
    factors.push_back(describe(s));
    graph.push_back(edges(s));
  }
  std::vector<Mask> forward(n + 1), backward(n + 1);
  forward[0].assign(size(shape[0]), 1);
  for (size_t k = 0; k < n; ++k) {
    forward[k + 1].assign(size(shape[k + 1]), 0);
    for (const Edge &edge : graph[k])
      if (forward[k][edge.from])
        forward[k + 1][edge.to] = 1;
  }
  backward[n].assign(size(shape[n]), 1);
  for (size_t k = n; k-- > 0;) {
    backward[k].assign(size(shape[k]), 0);
    for (const Edge &edge : graph[k])
      if (backward[k + 1][edge.to])
        backward[k][edge.from] = 1;
  }
  std::vector<Mask> both(n + 1);
  bool empty = false, roll_guard = false, has_roll = false;
  for (size_t k = 0; k <= n; ++k) {
    both[k].resize(size(shape[k]));
    for (size_t i = 0; i < both[k].size(); ++i)
      both[k][i] = forward[k][i] && backward[k][i];
    empty |= !nonempty(both[k]);
    // The current planner has a conservative explicit refusal for a partial
    // support along an actually rolled axis. It does not create two ranges.
    if (k < n && chain[k].kind == Step::Roll &&
        mod(chain[k].shift, shape[k][chain[k].axis]) != 0) {
      has_roll = true;
      const int d = chain[k].axis;
      std::vector<unsigned char> projection(size_t(shape[k][d]), 0);
      for (size_t i = 0; i < forward[k].size(); ++i)
        if (forward[k][i])
          projection[size_t(coord(i, shape[k])[d])] = 1;
      roll_guard |= std::find(projection.begin(), projection.end(), 0) !=
                    projection.end();
    }
  }

  Maker maker(Limits{});
  maker.dims = 3;
  maker.cancel = false;  // isolate window guards, don't cancel Fourier pairs
  if (!maker.read(factors.data(), int64_t(factors.size())))
    fail(chain, id, std::string("valid restricted descriptors refused at read: ") +
                        maker.plan.why);
  // A length-one DFT is an identity. read() drops these from right
  // to left, retaining one token if the whole product is identity.
  // Keep the full graph and check even the elided logical boundaries.
  std::vector<size_t> stage{0};
  std::vector<Shape> expected{shape.front()};
  const auto identity = [](const Step &s) {
    return s.kind == Step::Fourier && s.in[s.axis] == 1;
  };
  const bool all_identity = std::all_of(chain.begin(), chain.end(), identity);
  for (size_t k = 0; k < n; ++k) {
    if (!identity(chain[k]) || (all_identity && k == 0))
      expected.push_back(shape[k + 1]);
    stage.push_back(expected.size() - 1);
  }
  if (maker.tokens.size() + 1 != expected.size() || maker.grid != expected)
    fail(chain, id, "tokenization did not preserve the checked logical sequence");
  if (!maker.windows()) {
    const std::string reason = maker.plan.why;
    if (reason == "an empty array" && empty) {
      ++stats.rejected_empty;
      return;
    }
    if (reason == "a part of an image that goes round" && roll_guard) {
      ++stats.rejected_roll;
      return;
    }
    fail(chain, id, "unexpected window refusal: " + reason);
  }
  if (roll_guard)
    fail(chain, id, "admitted chain violating the partial-roll premise");
  ++stats.admitted;
  if (maker.window.size() != expected.size())
    fail(chain, id, "wrong window count");
  for (size_t k = 0; k <= n; ++k) {
    ++stats.windows_checked;
    const auto &w = maker.window[stage[k]];
    for (int d = 0; d < 3; ++d)
      if (w.lo[d] < 0 || w.n[d] <= 0 || w.lo[d] + w.n[d] > shape[k][d])
        fail(chain, id, "invalid rectangular window at stage " + std::to_string(k));
    bool extra = false;
    for (size_t i = 0; i < both[k].size(); ++i) {
      const Shape p = coord(i, shape[k]);
      bool represented = true;
      for (int d = 0; d < 3; ++d)
        represented &= w.lo[d] <= p[d] && p[d] < w.lo[d] + w.n[d];
      if (both[k][i] && !represented)
        fail(chain, id, "live path omitted at stage " + std::to_string(k) +
                            ", logical index " + std::to_string(i));
      if (represented && !both[k][i]) {
        // The current planner may conservatively keep a whole rolled axis
        // in the reverse demand scan. This is safe, but not exact minimality.
        if (!has_roll)
          fail(chain, id, "non-roll window over-retained a position");
        extra = true;
        ++stats.conservative_extra;
      }
      ++stats.positions_checked;
    }
    stats.extra_windows += extra;
  }
}

static Step resize(Shape from, Shape to, bool corner, bool adjoint = false) {
  Step s{Step::Resize, from, to};
  s.corner = corner;
  s.adjoint = adjoint;
  return s;
}
static Step roll(Shape shape, int axis, int64_t shift, bool adjoint = false) {
  Step s{Step::Roll, shape, shape};
  s.axis = axis;
  s.shift = shift;
  s.adjoint = adjoint;
  return s;
}
static Step fourier(Shape shape, int axis, bool centered, bool adjoint = false) {
  Step s{Step::Fourier, shape, shape};
  s.axis = axis;
  s.centered = centered;
  s.adjoint = adjoint;
  return s;
}

int main(int argc, char **argv) {
  const uint64_t seed = argc > 1 ? std::stoull(argv[1]) : 72239223;
  const size_t count = argc > 2 ? std::stoull(argv[2]) : 3000;
  std::mt19937_64 rng(seed);
  auto pick = [&](int n) { return int(rng() % uint64_t(n)); };
  Statistics stats;
  const Shape small{1, 2, 1}, large{3, 4, 5};
  // Explicit empty-support, crop-before-read, partial-roll refusal, and
  // Fourier-full-support cases; mixed parity, directions and alignment.
  verify({resize(small, large, false), resize(large, {1, 1, 1}, true)},
         0, stats);
  verify({resize(large, small, false, true), resize(small, large, true)}, 1,
         stats);
  verify({resize(small, large, false), roll(large, 2, 1)}, 2, stats);
  verify({resize(small, large, false), fourier(large, 2, false, true),
          roll(large, 2, -2)}, 3, stats);
  verify({resize(small, large, true), fourier(large, 1, true),
          resize(large, small, false, true)}, 4, stats);
  verify({resize(small, large, true), roll(large, 2, 0)}, 5, stats);
  // A backward demand through a periodic shift may not be a single interval.
  // The actual planner retains a larger safe rectangle for it.
  const Shape before_roll{4, 5, 5}, after_crop{4, 3, 5};
  verify({roll(before_roll, 1, 4, true), fourier(before_roll, 2, false),
          resize(before_roll, after_crop, false, true)}, 6, stats);

  verify({fourier(small, 0, false), fourier(small, 2, false, true)}, count + 7, stats);
  verify({fourier(small, 0, false), resize(small, large, false),
          resize(large, small, false), fourier(small, 2, false)}, count + 8, stats);

  const auto random_shape = [&] {
    return Shape{1 + pick(5), 1 + pick(5), 1 + pick(5)};
  };
  for (size_t k = 0; k < count; ++k) {
    Shape shape = random_shape();
    std::vector<Step> chain;
    const int steps = 1 + pick(10);
    for (int j = 0; j < steps; ++j) {
      const int choice = pick(6), axis = pick(3);
      if (choice < 2) {
        const Shape next = random_shape();
        chain.push_back(resize(shape, next, pick(2), pick(2)));
        shape = next;
      } else if (choice < 4) {
        chain.push_back(fourier(shape, axis, shape[axis] % 2 == 0 && pick(2),
                                pick(2)));
      } else if (choice == 4) {
        chain.push_back(roll(shape, axis, pick(13) - 6, pick(2)));
      } else {
        chain.push_back({Step::Weight, shape, shape});
      }
    }
    verify(chain, k + 7, stats);
  }
  if (!stats.admitted || !stats.rejected_empty || !stats.rejected_roll ||
      !stats.conservative_extra) {
    std::cerr << "missing admission/refusal coverage\n";
    return 1;
  }
  std::cout << "seed " << seed << "; " << stats.admitted
            << " admitted, " << stats.rejected_empty
            << " empty-support refusal, " << stats.rejected_roll
            << " partial-roll refusal; " << stats.windows_checked
            << " windows and " << stats.positions_checked
            << " logical position memberships checked; " << stats.conservative_extra
            << " extra (safe) positions in " << stats.extra_windows
            << " conservatively enlarged roll-chain windows\n";
}
