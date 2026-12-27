// The image of a small network, and its gradient, on the host: see ../inr.h.
//
// A thread takes a slice, and in it a few voxels of a line at a time, whose
// activations fit the first cache.  The layers, their gradients and those of
// their weights are one matrix product each, C += A B, with a vector of B's
// columns in a register.

#include "../inr.h"
#include "../common/lanes.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <memory>
#include <new>
#include <omp.h>
#include <vector>

#ifdef _WIN32
#define MRLANG_EXPORT __declspec(dllexport)
#else
#define MRLANG_EXPORT __attribute__((visibility("default")))
#endif

using namespace mrlang_inr;
using mrlang::LANES;
using mrlang::Wide;

namespace {

constexpr int64_t VOXELS = 64; // of a line at a time
constexpr int WIDEST = 128;    // units of a layer

int64_t padded(int64_t n) { return (n + LANES - 1) / LANES * LANES; }

struct alignas(64) Line {
  float v[16];
};
/// Floats at the address of a register.
struct Floats {
  std::vector<Line> held;
  explicit Floats(int64_t n = 0) : held(size_t((n + 15) / 16)) {}
  float *at(int64_t i = 0) { return held.data()->v + i; }
  const float *at(int64_t i = 0) const { return held.data()->v + i; }
  void clear() { std::fill(held.begin(), held.end(), Line{}); }
};

Wide load(const float *p) {
  Wide v;
  std::memcpy(&v, p, sizeof v);
  return v;
}
void store(float *p, Wide v) { std::memcpy(p, &v, sizeof v); }

/// R rows of C += A B, V registers of columns.  A's entry (r, k) is a[r * down
/// + k * right].
template <int R, int V>
void tile(float *c, int64_t cs, const float *a, int64_t down, int64_t right, const float *b,
          int64_t bs, int64_t K) {
  Wide s[R][V];
  for (int r = 0; r < R; ++r)
    for (int v = 0; v < V; ++v)
      s[r][v] = load(c + r * cs + v * LANES);
  for (int64_t k = 0; k < K; ++k) {
    Wide row[V];
    for (int v = 0; v < V; ++v)
      row[v] = load(b + k * bs + v * LANES);
    for (int r = 0; r < R; ++r) {
      const float f = a[r * down + k * right];
      for (int v = 0; v < V; ++v)
        s[r][v] += f * row[v];
    }
  }
  for (int r = 0; r < R; ++r)
    for (int v = 0; v < V; ++v)
      store(c + r * cs + v * LANES, s[r][v]);
}

/// C (R, n) += A (R, K) B (K, n), n whole registers.
void product(float *c, int64_t cs, const float *a, int64_t down, int64_t right, const float *b,
             int64_t bs, int64_t R, int64_t K, int64_t n) {
  // Sums for twice the registers a multiply-add takes to end, and as many as
  // there are.
  constexpr int ROWS = LANES == 16 ? 8 : 4;
  for (int64_t j = 0; j < n;) {
    const bool two = j + 2 * LANES <= n;
    for (int64_t r = 0; r < R;) {
      float *to = c + r * cs + j;
      const float *from = a + r * down;
      const int some = R - r >= ROWS ? ROWS : 1;
      if (two)
        (some > 1 ? tile<ROWS, 2> : tile<1, 2>)(to, cs, from, down, right, b + j, bs, K);
      else
        (some > 1 ? tile<ROWS, 1> : tile<1, 1>)(to, cs, from, down, right, b + j, bs, K);
      r += some;
    }
    j += two ? 2 * LANES : LANES;
  }
}

/// The layers, with their weights in whole registers, as they are and turned.
struct Dense {
  int64_t in, out, wide_in, wide_out;
  int64_t at; // in theta
  Floats w, turned, bias;

  Dense(const float *theta, int64_t at, int64_t in, int64_t out)
      : in(in), out(out), wide_in(padded(in)), wide_out(padded(out)), at(at), w(in * wide_out),
        turned(out * wide_in), bias(wide_out) {
    for (int64_t i = 0; i < in; ++i)
      for (int64_t o = 0; o < out; ++o)
        *w.at(i * wide_out + o) = *turned.at(o * wide_in + i) = theta[at + i * out + o];
    std::copy_n(theta + at + in * out, out, bias.at());
  }
};

/// Cells of a line's voxels: which nodes they lie between, and how far from the
/// first.
struct Axis {
  std::vector<int32_t> cell;
  std::vector<float> part;
  Axis(int64_t n, int64_t cells) : cell(size_t(n)), part(size_t(n)) {
    for (int64_t i = 0; i < n; ++i) {
      const double at = (double(i) + 0.5) * double(cells) / double(n);
      const auto c = std::min(int64_t(at), cells - 1);
      cell[size_t(i)] = int32_t(c);
      part[size_t(i)] = float(at - double(c));
    }
  }
};

struct Level {
  int64_t table, line; // in theta;  floats of a line of nodes
  Axis z, y, x;
  std::vector<int32_t> first,
      second; // of the voxels of a line, in a line of nodes
};

struct Network {
  const Problem &p;
  std::vector<Level> levels;
  std::vector<Dense> layers;
  int64_t inputs, size = 0;

  explicit Network(const Problem &p) : p(p), inputs(p.levels * p.features) {
    for (int l = 0; l < p.levels; ++l) {
      const int64_t *g = p.grid[l];
      Level v{size,
              p.features * TOGETHER,
              {p.shape[0], g[0]},
              {p.shape[1], g[1]},
              {p.shape[2], g[2]},
              {},
              {}};
      auto place = [&](int32_t n) { return int32_t(n / TOGETHER * v.line + n % TOGETHER); };
      for (int32_t c : v.x.cell) {
        v.first.push_back(place(c));
        v.second.push_back(place(c + 1));
      }
      size += held(p, l) * v.line;
      levels.push_back(std::move(v));
    }
    int64_t in = inputs;
    for (int64_t k = 0; k <= p.layers; ++k) {
      const int64_t out = k < p.layers ? p.width : 2 * p.channels;
      layers.emplace_back(p.theta, size, in, out);
      size += (in + 1) * out;
      in = out;
    }
  }
};

/// Adds `v` where other threads add too, two numbers at once.
void add_shared(float *to, const float *v, int64_t n) {
  for (int64_t i = 0; i < n; i += 2) {
    auto *at = reinterpret_cast<std::atomic<uint64_t> *>(to + i);
    uint64_t was = at->load(std::memory_order_relaxed), now;
    do {
      float a[2];
      std::memcpy(a, &was, 8);
      a[0] += v[i];
      a[1] += v[i + 1];
      std::memcpy(&now, a, 8);
    } while (!at->compare_exchange_weak(was, now, std::memory_order_relaxed));
  }
}

/// What a thread works in.
struct Bench {
  const Network &net;
  const Problem &p;
  /// The nodes of a slice, and of a line of voxels, by level.
  struct Nodes {
    std::vector<Floats> plane, row;
  };
  Nodes value, back;           // and their gradients
  std::vector<Floats> act;     // what goes into every layer, and the values, (voxel, unit)
  Floats features;             // (feature, voxel)
  Floats slope, before;        // by the units of a layer
  std::vector<Floats> weights; // gradients (in, out) and of the biases

  explicit Bench(const Network &net)
      : net(net), p(net.p), features(net.inputs * VOXELS), slope(VOXELS * WIDEST),
        before(VOXELS * WIDEST) {
    for (const Level &l : net.levels) {
      const int64_t *g = p.grid[&l - net.levels.data()];
      value.row.emplace_back(along(g) * l.line);
      value.plane.emplace_back((g[1] + 1) * along(g) * l.line);
    }
    if (p.grad)
      back = value;
    act.emplace_back(VOXELS * padded(net.inputs));
    for (const Dense &d : net.layers) {
      act.emplace_back(VOXELS * d.wide_out);
      weights.emplace_back(p.grad ? (d.in + 1) * d.wide_out : 0);
    }
  }

  /// `f(line of theta, line of the plane, weight)` for the nodes on both sides
  /// of a slice.
  template <class F> void nodes(Nodes &of, int l, int64_t z, F f) {
    const Level &v = net.levels[size_t(l)];
    const int64_t *g = p.grid[l], lines = along(g), at = v.z.cell[size_t(z)];
    const float part = v.z.part[size_t(z)];
    for (int64_t y = 0; y <= g[1]; ++y)
      for (int64_t x = 0; x < lines; ++x) {
        float *in = of.plane[size_t(l)].at((y * lines + x) * v.line);
        f(v.table + slot(p, l, at, y, x) * v.line, in, 1 - part, v.line);
        f(v.table + slot(p, l, at + 1, y, x) * v.line, in, part, v.line);
      }
  }

  void read(int64_t z) {
    for (int l = 0; l < p.levels; ++l) {
      value.plane[size_t(l)].clear();
      nodes(value, l, z, [&](int64_t from, float *to, float w, int64_t n) {
        const float *t = p.theta + from;
#pragma omp simd
        for (int64_t i = 0; i < n; ++i)
          to[i] += w * t[i];
      });
    }
  }
  void write(int64_t z) {
    for (int l = 0; l < p.levels; ++l)
      nodes(back, l, z, [&](int64_t to, const float *from, float w, int64_t n) {
        float v[64];
        for (int64_t i = 0; i < n; ++i)
          v[i] = w * from[i];
        add_shared(p.grad + to, v, n);
      });
  }

  /// `f(row, first line of the plane, second, their weights, floats)` for a
  /// line.
  template <class F> void line(Nodes &of, int64_t y, F f) {
    for (size_t l = 0; l < net.levels.size(); ++l) {
      const Level &v = net.levels[l];
      const int64_t n = along(p.grid[l]) * v.line, at = v.y.cell[size_t(y)];
      const float part = v.y.part[size_t(y)];
      float *near = of.plane[l].at(at * n);
      f(of.row[l].at(), near, near + n, 1 - part, part, n);
    }
  }

  /// The values of the voxels from x on, `n` of them.
  void forward(int64_t x, int64_t n) {
    const int64_t wide = padded(net.inputs);
    int64_t f = 0;
    for (size_t l = 0; l < net.levels.size(); ++l) {
      const Level &v = net.levels[l];
      const int32_t *a = v.first.data() + x, *b = v.second.data() + x;
      const float *part = v.x.part.data() + x;
      for (int64_t k = 0; k < p.features; ++k, ++f) {
        const float *r = value.row[l].at(k * TOGETHER);
        float *to = features.at(f * VOXELS);
#pragma omp simd
        for (int64_t i = 0; i < n; ++i)
          to[i] = (1 - part[i]) * r[a[i]] + part[i] * r[b[i]];
      }
    }
    for (int64_t i = 0; i < n; ++i)
      for (int64_t k = 0; k < net.inputs; ++k)
        *act[0].at(i * wide + k) = *features.at(k * VOXELS + i);
    for (size_t k = 0; k < net.layers.size(); ++k) {
      const Dense &d = net.layers[k];
      float *out = act[k + 1].at();
      for (int64_t i = 0; i < n; ++i)
        std::copy_n(d.bias.at(), d.wide_out, out + i * d.wide_out);
      product(out, d.wide_out, act[k].at(), d.wide_in, 1, d.w.at(), d.wide_out, n, d.in,
              d.wide_out);
      if (k + 1 < net.layers.size())
        for (int64_t i = 0; i < n * d.wide_out; ++i)
          out[i] = out[i] > 0 ? out[i] : 0;
    }
  }

  /// From `slope` of the values to the gradients of the weights and of the
  /// line's nodes.
  void backward(int64_t x, int64_t n) {
    for (size_t k = net.layers.size(); k-- > 0;) {
      const Dense &d = net.layers[k];
      if (k + 1 < net.layers.size()) {
        const float *a = act[k + 1].at();
        float *s = slope.at();
#pragma omp simd
        for (int64_t i = 0; i < n * d.wide_out; ++i)
          s[i] = a[i] > 0 ? s[i] : 0;
      }
      float *g = weights[k].at();
      product(g, d.wide_out, act[k].at(), 1, d.wide_in, slope.at(), d.wide_out, d.in, n,
              d.wide_out);
      for (int64_t i = 0; i < n; ++i)
        for (int64_t o = 0; o < d.out; ++o)
          g[d.in * d.wide_out + o] += *slope.at(i * d.wide_out + o);
      std::fill_n(before.at(), n * d.wide_in, 0.f);
      product(before.at(), d.wide_in, slope.at(), d.wide_out, 1, d.turned.at(), d.wide_in, n, d.out,
              d.wide_in);
      std::swap(before.held, slope.held);
    }
    const int64_t wide = padded(net.inputs);
    int64_t f = 0;
    for (size_t l = 0; l < net.levels.size(); ++l) {
      const Level &v = net.levels[l];
      for (int64_t k = 0; k < p.features; ++k, ++f) {
        float *r = back.row[l].at(k * TOGETHER);
        for (int64_t i = 0; i < n; ++i) {
          const float s = *slope.at(i * wide + f), part = v.x.part[size_t(x + i)];
          r[v.first[size_t(x + i)]] += (1 - part) * s;
          r[v.second[size_t(x + i)]] += part * s;
        }
      }
    }
  }

  void run(int64_t z) {
    const int64_t nx = p.shape[2], C = p.channels, volume = p.shape[0] * p.shape[1] * nx;
    const Dense &last = net.layers.back();
    read(z);
    for (Floats &f : back.plane)
      f.clear();
    for (int64_t y = 0; y < p.shape[1]; ++y) {
      line(value, y, [](float *r, const float *a, const float *b, float u, float v, int64_t n) {
#pragma omp simd
        for (int64_t i = 0; i < n; ++i)
          r[i] = u * a[i] + v * b[i];
      });
      for (Floats &f : back.row)
        f.clear();
      for (int64_t x = 0; x < nx; x += VOXELS) {
        const int64_t n = std::min(VOXELS, nx - x);
        cx *image = p.x + (z * p.shape[1] + y) * nx + x;
        forward(x, n);
        if (p.grad)
          slope.clear();
        float *v = p.grad ? slope.at() : act.back().at();
        for (int64_t i = 0; i < n; ++i, v += last.wide_out)
          for (int64_t c = 0; c < C; ++c) {
            cx &at = image[c * volume + i];
            if (p.grad)
              v[2 * c] = at.x, v[2 * c + 1] = at.y;
            else
              at = {v[2 * c], v[2 * c + 1]};
          }
        if (p.grad)
          backward(x, n);
      }
      if (p.grad)
        line(back, y, [](const float *r, float *a, float *b, float u, float v, int64_t n) {
#pragma omp simd
          for (int64_t i = 0; i < n; ++i)
            a[i] += u * r[i], b[i] += v * r[i];
        });
    }
    if (p.grad)
      write(z);
  }
};

} // namespace

extern "C" {

/// How many numbers theta has.
MRLANG_EXPORT int64_t mrlang_cpu_inr_size(const Problem *p) {
  int64_t size = 0, in = p->levels * p->features;
  for (int l = 0; l < p->levels; ++l)
    size += held(*p, l) * p->features * TOGETHER;
  for (int64_t k = 0; k <= p->layers; ++k) {
    const int64_t out = k < p->layers ? p->width : 2 * p->channels;
    size += (in + 1) * out;
    in = out;
  }
  return size;
}

/// Returns 0, or -1 where there is no memory.
MRLANG_EXPORT int64_t mrlang_cpu_inr(const Problem *p) {
  try {
    const Network net(*p);
    const int threads = int(std::min<int64_t>(omp_get_max_threads(), p->shape[0]));
    std::vector<std::unique_ptr<Bench>> at(static_cast<size_t>(threads));
    std::atomic<bool> failed{false};
#pragma omp parallel num_threads(threads)
    {
      const auto me = size_t(omp_get_thread_num());
      try {
        at[me] = std::make_unique<Bench>(net);
      } catch (const std::bad_alloc &) {
        failed = true;
      }
#pragma omp barrier
#pragma omp for schedule(static)
      for (int64_t z = 0; z < p->shape[0]; ++z)
        if (!failed)
          at[me]->run(z);
    }
    if (failed)
      return -1;
    if (p->grad)
      for (const auto &b : at)
        for (size_t k = 0; b && k < net.layers.size(); ++k) {
          const Dense &d = net.layers[k];
          for (int64_t i = 0; i <= d.in; ++i)
            for (int64_t o = 0; o < d.out; ++o)
              p->grad[d.at + i * d.out + o] += *b->weights[k].at(i * d.wide_out + o);
        }
    return 0;
  } catch (const std::bad_alloc &) {
    return -1;
  }
}
}
