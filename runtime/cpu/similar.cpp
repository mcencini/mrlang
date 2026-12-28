// ../similar.h on the CPU.
//
// The planes that the references of a plane reach are held as rows of real and rows of
// imaginary parts.  Distances are found for some rows of references by a thread at a time.
// Then every thread shrinks the patches of as many references as a register has lanes, whose
// matrices are diagonalised side by side, and last each adds up the image rows that are its
// own: no two write to one place, and the sums do not depend on who was first.

#include "../similar.h"
#include "matrices.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>
#include <type_traits>
#include <vector>

// Windows exports what says so; elsewhere, what is visible.
#ifdef _WIN32
#define MRLANG_EXPORT __declspec(dllexport)
#else
#define MRLANG_EXPORT __attribute__((visibility("default")))
#endif

using mrlang_similar::Similar;

namespace {

constexpr int64_t ROWS = 8; // of references whose places a thread looks for together

Wide get(const float *from) {
  Wide a;
  std::memcpy(&a, from, sizeof a);
  return a;
}
void put(float *to, Wide a) { std::memcpy(to, &a, sizeof a); }

/// d[i] = the sum over rows e and channels, `next` floats apart, of (u[e][i] - w[e][i])^2.
void squares(const float *const *u, const float *const *w, int rows, int64_t next, int channels,
             int64_t from, int64_t to, float *d) {
  int64_t i = from;
  const auto few = [&](auto wide) {
    constexpr int W = decltype(wide)::value;
    for (; i + W * LANES <= to; i += W * LANES) {
      Wide sum[W] = {};
      for (int e = 0; e < rows; ++e) {
        const float *p = u[e] + i, *q = w[e] + i;
        for (int c = 0; c < channels; ++c, p += next, q += next)
          for (int v = 0; v < W; ++v) {
            const Wide apart = get(p + v * LANES) - get(q + v * LANES);
            sum[v] += apart * apart;
          }
      }
      for (int v = 0; v < W; ++v)
        put(d + i + v * LANES, sum[v]);
    }
  };
  few(std::integral_constant<int, 4>{});
  few(std::integral_constant<int, 1>{});
  if (i < to && to - from >= LANES) { // the last ones, some of them once more
    i = to - LANES;
    few(std::integral_constant<int, 1>{});
  }
  for (; i < to; ++i) {
    d[i] = 0.f;
    for (int e = 0; e < rows; ++e)
      for (int c = 0; c < channels; ++c) {
        const float apart = u[e][c * next + i] - w[e][c * next + i];
        d[i] += apart * apart;
      }
  }
}

/// Some planes of an image, plane z in place z % planes.
struct Ring {
  int64_t planes = 0, ny = 0, nx = 0, rows = 0;
  std::vector<float> held;
  void make(int64_t planes_, int64_t ny_, int64_t rows_, int64_t nx_) {
    planes = planes_, ny = ny_, rows = rows_, nx = nx_;
    held.resize(planes * ny * rows * nx);
  }
  float *row(int64_t z, int64_t y, int64_t c) {
    return held.data() + (((z % planes) * ny + y) * rows + c) * nx;
  }
  const float *row(int64_t z, int64_t y, int64_t c) const {
    return const_cast<Ring *>(this)->row(z, y, c);
  }
};

/// The array of one reference: L joint entries of K patches, whose voxels follow one
/// another in `wide` floats; real parts, then imaginary ones.
struct Sizes {
  int L, K, V, wide;
  explicit Sizes(const Similar &p)
      : L(p.joint), K(p.K), V(p.voxels()), wide((V + LANES - 1) / LANES * LANES) {}
  int64_t floats() const { return 2 * half(); }
  int64_t half() const { return int64_t(L) * K * wide; }
};

/// The array as a matrix: row i has `parts` pieces of `wide` floats.
struct Unfolded {
  int rows, parts;
  int64_t row, part, half;
  int wide;
  Unfolded(const Sizes &s, bool joint)
      : rows(joint ? s.L : s.K), parts(joint ? s.K : s.L), row(joint ? s.K * s.wide : s.wide),
        part(joint ? s.wide : s.K * s.wide), half(s.half()), wide(s.wide) {}
  int even() const { return (rows + 1) & ~1; }

  /// Lane g of G[i, j .. j + J) = row i of A times the conjugate of rows j .. of B.
  template <int J> void products(const float *A, const float *B, int i, int j, Z *G, int g) const {
    Wide re[J] = {}, im[J] = {};
    for (int s = 0; s < parts; ++s) {
      const float *a = A + i * row + s * part, *b = B + j * row + s * part;
      for (int v = 0; v < wide; v += LANES) {
        const Wide x = get(a + v), y = get(a + half + v);
        for (int r = 0; r < J; ++r) {
          const Wide u = get(b + r * row + v), w = get(b + r * row + half + v);
          re[r] += x * u;
          re[r] += y * w;
          im[r] += y * u;
          im[r] -= x * w;
        }
      }
    }
    for (int r = 0; r < J; ++r) {
      Z &to = G[i * even() + j + r];
      for (int v = 0; v < LANES; ++v)
        to.x[g] += re[r][v], to.y[g] += im[r][v];
    }
  }

  /// Lane g of G += A B^H, on and below the diagonal.
  void products(const float *A, const float *B, Z *G, int g) const {
    for (int i = 0; i < rows; ++i) {
      int j = 0;
      for (; j + 4 <= i + 1; j += 4)
        products<4>(A, B, i, j, G, g);
      for (; j <= i; ++j)
        products<1>(A, B, i, j, G, g);
    }
  }

  /// Rows i .. i + I of `to` (+)= lane g of S times `from`.
  template <int I>
  void times(const Z *S, int g, const float *from, float *to, int i, bool more) const {
    float x[I][MAX_K], y[I][MAX_K];
    for (int r = 0; r < I; ++r)
      for (int j = 0; j < rows; ++j)
        x[r][j] = S[(i + r) * even() + j].x[g], y[r][j] = S[(i + r) * even() + j].y[g];
    for (int s = 0; s < parts; ++s)
      for (int v = 0; v < wide; v += LANES) {
        Wide re[I] = {}, im[I] = {};
        for (int j = 0; j < rows; ++j) {
          const float *f = from + j * row + s * part + v;
          const Wide a = get(f), b = get(f + half);
          for (int r = 0; r < I; ++r) {
            re[r] += x[r][j] * a;
            re[r] -= y[r][j] * b;
            im[r] += x[r][j] * b;
            im[r] += y[r][j] * a;
          }
        }
        for (int r = 0; r < I; ++r) {
          float *t = to + (i + r) * row + s * part + v;
          put(t, more ? get(t) + re[r] : re[r]);
          put(t + half, more ? get(t + half) + im[r] : im[r]);
        }
      }
  }
  void times(const Z *S, int g, const float *from, float *to, bool more = false) const {
    int i = 0;
    for (; i + 4 <= rows; i += 4)
      times<4>(S, g, from, to, i, more);
    for (; i < rows; ++i)
      times<1>(S, g, from, to, i, more);
  }

  void mirror(Z *G) const {
    for (int i = 0; i < rows; ++i)
      for (int j = 0; j < i; ++j)
        G[j * even() + i] = conj(G[i * even() + j]);
  }
};

/// The two shrinkages of the arrays of up to LANES references.
struct Shrinkage {
  const Sizes s;
  const Unfolded similar, joint;
  const float t_similar, t_joint;
  Matrices m[2];
  std::vector<float> between, second, third;

  Shrinkage(const Similar &p, const Sizes &s)
      : s(s), similar(s, false), joint(s, true), t_similar(s.K > 1 ? p.t_similar : 0.f),
        t_joint(s.L > 1 ? p.t_joint : 0.f), m{Matrices(s.K), Matrices(s.L)},
        between(LANES * s.floats()) {
    if (p.along)
      second.resize(LANES * s.floats()), third.resize(s.floats());
  }

  Z *G(int a) { return m[a].held.data(); }
  Z *B(int a, const Unfolded &u) { return m[a].Q(u.rows); }

  /// The array of each lane at `x` is replaced.
  void operator()(float *x, int lanes) {
    float *from = x, *to = between.data();
    int a = 0;
    for (const Unfolded *u : {&similar, &joint}) {
      const float t = a ? t_joint : t_similar;
      if (t > 0.f) {
        std::fill_n(G(a), u->even() * u->even(), Z{});
        for (int g = 0; g < lanes; ++g)
          u->products(from + g * s.floats(), from + g * s.floats(), G(a), g);
        u->mirror(G(a));
        m[a].solve(u->rows, t, false);
        for (int g = 0; g < lanes; ++g)
          u->times(G(a), g, from + g * s.floats(), to + g * s.floats());
        std::swap(from, to);
      }
      ++a;
    }
    if (from != x)
      std::copy_n(from, lanes * s.floats(), x);
  }

  /// Q = D M^H + M D^H for one unfolding, and from it S D + B M in place of D.
  void along(int a, const Unfolded &u, float t, const float *M, float *D, int lanes) {
    std::fill_n(G(a), u.even() * u.even(), Z{});
    Z *const Q = B(a, u);
    std::fill_n(Q, u.even() * u.even(), Z{});
    for (int g = 0; g < lanes; ++g) {
      const float *const x = M + g * s.floats(), *const d = D + g * s.floats();
      u.products(x, x, G(a), g);
      u.products(d, x, Q, g);
      u.products(x, d, Q, g);
    }
    u.mirror(G(a));
    u.mirror(Q);
    m[a].solve(u.rows, t, true);
    for (int g = 0; g < lanes; ++g) {
      float *const d = D + g * s.floats();
      u.times(G(a), g, d, third.data());
      u.times(Q, g, M + g * s.floats(), third.data(), true);
      std::copy_n(third.data(), s.floats(), d);
    }
  }

  /// The derivative at the arrays x along d, which is replaced, or its adjoint.
  void derivative(const float *x, float *d, int lanes, bool back) {
    const float *shrunk = x;
    const auto first = [&](bool only) { // S(M), where the second is taken
      if (t_similar <= 0.f)
        return;
      if (!only)
        return along(0, similar, t_similar, x, d, lanes);
      std::fill_n(G(0), similar.even() * similar.even(), Z{});
      for (int g = 0; g < lanes; ++g)
        similar.products(x + g * s.floats(), x + g * s.floats(), G(0), g);
      similar.mirror(G(0));
      m[0].solve(similar.rows, t_similar, false);
    };
    const auto shrink = [&] {
      if (t_similar <= 0.f)
        return;
      for (int g = 0; g < lanes; ++g)
        similar.times(G(0), g, x + g * s.floats(), between.data() + g * s.floats());
      shrunk = between.data();
    };
    first(back);
    if (t_joint > 0.f) {
      shrink(); // S is still in G
      along(1, joint, t_joint, shrunk, d, lanes);
    }
    if (back)
      first(false);
  }
};

struct Cpu {
  const Similar &p;
  const int threads;
  const Sizes s;
  const int64_t nz, ny, nx, ry, rx;
  Ring x, g, count;
  std::vector<uint16_t> places;
  std::vector<int32_t> rank; // of a displacement: how many are nearer
  std::vector<float> arrays, points;
  double slopes[2] = {0., 0.};

  Cpu(const Similar &p, int threads)
      : p(p), threads(threads), s(p), nz(p.n[0]), ny(p.n[1]), nx(p.n[2]), ry(p.references(1)),
        rx(p.references(2)) {
    if (!(p.looks_only() && p.like))
      x.make(p.planes(), ny, 2 * p.joint, nx);
    if (p.along)
      g.make(p.planes(), ny, 2 * p.joint, nx);
    if (!p.counts)
      count.make(p.planes(), ny, 1, nx);
    if (!p.places)
      places.resize(ry * rx * p.K);
    if (!p.known) {
      rank.resize(p.displacements());
      for (int o = 0; o < p.displacements(); ++o)
        rank[p.order[o]] = o;
    }
    arrays.resize(threads * LANES * s.floats());
    if (p.along)
      points.resize(threads * LANES * s.floats());
  }

  float *counted(int64_t z, int64_t y) {
    return p.counts ? p.counts + (z * ny + y) * nx : count.row(z, y, 0);
  }
  cx *line(cx *image, int64_t z, int64_t y, int c) const {
    return image + z * p.stride[0] + y * p.stride[1] + p.joints[c];
  }

  /// Plane z is held from now on, and its place in the image takes the sums.
  void enter(int64_t z) {
#pragma omp parallel for num_threads(threads) schedule(static)
    for (int64_t y = 0; y < ny; ++y) {
      float *const many = counted(z, y);
      if (!p.back)
        std::fill_n(many, nx, 0.f);
      const auto take = [&](const cx *from, float *re, float *im) {
        for (int64_t i = 0; i < nx; ++i)
          re[i] = from[i * p.stride[2]].x, im[i] = from[i * p.stride[2]].y;
      };
      for (int c = 0; c < p.joint; ++c) {
        take(line(p.data, z, y, c), x.row(z, y, c), x.row(z, y, p.joint + c));
        cx *const to = line(p.along ? p.along : p.data, z, y, c);
        if (p.along) {
          float *const re = g.row(z, y, c), *const im = g.row(z, y, p.joint + c);
          take(to, re, im);
          for (int64_t i = 0; i < nx && p.back; ++i)
            re[i] /= many[i], im[i] /= many[i];
        }
        for (int64_t i = 0; i < nx && !p.looks_only(); ++i)
          to[i * p.stride[2]] = {0.f, 0.f};
      }
    }
  }

  /// No reference to come reaches plane z.
  void leave(int64_t z) {
    if (p.back || p.looks_only())
      return;
#pragma omp parallel for num_threads(threads) schedule(static)
    for (int64_t y = 0; y < ny; ++y) {
      const float *const many = counted(z, y);
      for (int c = 0; c < p.joint; ++c) {
        cx *const to = line(p.along ? p.along : p.data, z, y, c);
        for (int64_t i = 0; i < nx; ++i)
          to[i * p.stride[2]] = (1.f / many[i]) * to[i * p.stride[2]];
      }
    }
  }

  /// The places of the references of plane z in rows [first, last).  Displacements that
  /// differ along x only are done together: they read the same few rows.
  void look(int64_t z, int64_t first, int64_t last, uint16_t *found, std::vector<float> &room) {
    const int K = p.K, channels = p.like ? p.channels : 2 * p.joint;
    const int64_t next = p.like ? nz * ny * nx : nx; // from a channel to the next
    const int64_t top = p.reference(1, first), rows = p.reference(1, last - 1) + p.side[1] - top;
    const int64_t most = nx - p.side[2];
    const int across = 2 * p.reach[2] + 1;
    room.resize((last - first) * rx * K + (across * rows + 2) * nx);
    float *const nearest = room.data(), *const sum = nearest + (last - first) * rx * K;
    float *const box = sum + nx, *const apart = box + nx;
    std::fill_n(nearest, (last - first) * rx * K, std::numeric_limits<float>::infinity());
    std::fill_n(found, (last - first) * rx * K,
                static_cast<uint16_t>(p.displacements() / 2)); // where nothing can be compared
    const auto row = [&](int64_t z, int64_t y) {
      return p.like ? p.like + (z * ny + y) * nx : x.row(z, y, 0);
    };
    std::vector<const float *> u(p.side[0]), w(p.side[0]), moved(p.side[0]);
    for (int dz = -p.reach[0]; dz <= p.reach[0]; ++dz) {
      if (z + dz < 0 || z + dz + p.side[0] > nz)
        continue;
      for (int dy = -p.reach[1]; dy <= p.reach[1]; ++dy) {
        // References that have such a place, and the columns of their patches.
        int64_t a = first, b = last;
        while (a < b && p.reference(1, a) + dy < 0)
          ++a;
        while (a < b && p.reference(1, b - 1) + dy + p.side[1] > ny)
          --b;
        if (a >= b)
          continue;
        const auto ends = [&](int dx, int64_t &left, int64_t &right) {
          left = std::max(0, -dx), right = std::min(nx, nx - dx);
          return right - left >= p.side[2];
        };
        int64_t left, right;
        const int64_t from = p.reference(1, a), to = p.reference(1, b - 1) + p.side[1];
        for (int64_t y = from; y < to; ++y) {
          for (int e = 0; e < p.side[0]; ++e)
            u[e] = row(z + e, y), w[e] = row(z + dz + e, y + dy);
          for (int i = 0; i < across; ++i) {
            const int dx = i - p.reach[2];
            if (!ends(dx, left, right))
              continue;
            for (int e = 0; e < p.side[0]; ++e)
              moved[e] = w[e] + dx;
            squares(u.data(), moved.data(), p.side[0], next, channels, left, right,
                    apart + (i * rows + y - top) * nx);
          }
        }
        for (int i = 0; i < across; ++i) {
          const int dx = i - p.reach[2];
          if (!ends(dx, left, right))
            continue;
          const int number =
              ((dz + p.reach[0]) * (2 * p.reach[1] + 1) + dy + p.reach[1]) * across + i;
          for (int64_t r = a; r < b; ++r) {
            const float *d = apart + (i * rows + p.reference(1, r) - top) * nx;
            std::copy_n(d + left, right - left, sum + left);
            for (int e = 1; e < p.side[1]; ++e) {
              d += nx;
#pragma omp simd
              for (int64_t i = left; i < right; ++i)
                sum[i] += d[i];
            }
            const int64_t end = right - p.side[2] + 1;
            std::copy_n(sum + left, end - left, box + left);
            for (int e = 1; e < p.side[2]; ++e)
#pragma omp simd
              for (int64_t i = left; i < end; ++i)
                box[i] += sum[i + e];
            for (int64_t q = (left + p.step - 1) / p.step; q < rx; ++q) {
              const int64_t at = std::min(q * p.step, most);
              if (at >= end)
                break;
              const int64_t one = ((r - first) * rx + q) * K;
              insert(nearest + one, found + one, box[at], number);
            }
          }
        }
      }
    }
  }

  /// Among the K nearest, if it is one: of equally near ones, the least displaced.
  void insert(float *nearest, uint16_t *found, float apart, int number) const {
    int k = p.K - 1;
    if (!(apart <= nearest[k]))
      return;
    const auto before = [&](int k) {
      return apart < nearest[k] || (apart == nearest[k] && rank[number] < rank[found[k]]);
    };
    if (!before(k))
      return;
    for (; k > 0 && before(k - 1); --k)
      nearest[k] = nearest[k - 1], found[k] = found[k - 1];
    nearest[k] = apart, found[k] = static_cast<uint16_t>(number);
  }

  /// Where patch k of reference r of the plane at z begins.
  void place(int64_t z, int64_t r, int k, const uint16_t *found, int64_t *at) const {
    int by[3];
    p.displacement(found[r * p.K + k], by);
    at[0] = z + by[0];
    at[1] = p.reference(1, r / rx) + by[1];
    at[2] = p.reference(2, r % rx) + by[2];
  }

  void load(const Ring &from, int64_t z, int64_t r, const uint16_t *found, float *to) const {
    std::fill_n(to, s.floats(), 0.f);
    for (int k = 0; k < s.K; ++k) {
      int64_t at[3];
      place(z, r, k, found, at);
      for (int c = 0; c < 2 * s.L; ++c) {
        float *t = to + (int64_t(c) * s.K + k) * s.wide;
        for (int e = 0; e < p.side[0]; ++e)
          for (int f = 0; f < p.side[1]; ++f, t += p.side[2]) {
            const float *const row = from.row(at[0] + e, at[1] + f, c) + at[2];
            for (int i = 0; i < p.side[2]; ++i)
              t[i] = row[i];
          }
      }
    }
  }

  /// Adds the array to the rows of the image that are thread `mine`'s.
  void add(const float *from, int64_t z, int64_t r, const uint16_t *found, int mine) {
    cx *const image = p.along ? p.along : p.data;
    for (int k = 0; k < s.K; ++k) {
      int64_t at[3];
      place(z, r, k, found, at);
      for (int e = 0; e < p.side[0]; ++e) {
        const int64_t plane = at[0] + e, before = (plane + at[1]) % threads;
        // Row y is the thread's if (plane + y) % threads says so.
        for (int64_t f = (mine - before + threads) % threads; f < p.side[1]; f += threads) {
          const int64_t y = at[1] + f;
          const int64_t v = (e * p.side[1] + f) * p.side[2];
          for (int c = 0; c < s.L; ++c) {
            const float *const re = from + (int64_t(c) * s.K + k) * s.wide + v;
            cx *const to = line(image, plane, y, c) + at[2] * p.stride[2];
            for (int i = 0; i < p.side[2]; ++i) {
              cx &one = to[i * p.stride[2]];
              one = {one.x + re[i], one.y + re[i + s.half()]};
            }
          }
          if (!p.back) {
            float *const many = counted(plane, y) + at[2];
            for (int i = 0; i < p.side[2]; ++i)
              many[i] += 1.f;
          }
        }
      }
    }
  }

  void plane(int64_t number, std::vector<std::unique_ptr<Shrinkage>> &with) {
    const int64_t z = p.reference(0, number), all = ry * rx;
    uint16_t *const found = p.places ? p.places + number * all * p.K : places.data();
    if (!p.known)
#pragma omp parallel num_threads(threads)
    {
      std::vector<float> room;
#pragma omp for schedule(dynamic)
      for (int64_t r = 0; r < ry; r += ROWS)
        look(z, r, std::min(r + ROWS, ry), found + r * rx * p.K, room);
    }
    if (p.looks_only())
      return;
    const int64_t chunk = int64_t(threads) * LANES;
#pragma omp parallel num_threads(threads)
    for (int64_t from = 0; from < all; from += chunk) {
      const int64_t to = std::min(from + chunk, all);
#pragma omp for schedule(static, 1)
      for (int t = 0; t < threads; ++t) {
        const int64_t a = from + t * int64_t(LANES);
        const int lanes = static_cast<int>(std::max<int64_t>(0, std::min<int64_t>(LANES, to - a)));
        float *const arr = arrays.data() + t * LANES * s.floats();
        if (!lanes)
          continue;
        if (!with[t])
          with[t] = std::make_unique<Shrinkage>(p, s);
        for (int v = 0; v < lanes; ++v)
          load(p.along ? g : x, z, a + v, found, arr + v * s.floats());
        if (!p.along) {
          (*with[t])(arr, lanes);
          continue;
        }
        float *const point = points.data() + t * LANES * s.floats();
        for (int v = 0; v < lanes; ++v)
          load(x, z, a + v, found, point + v * s.floats());
        with[t]->derivative(point, arr, lanes, p.back);
      }
#pragma omp for schedule(static, 1)
      for (int t = 0; t < threads; ++t)
        for (int64_t r = from; r < to; ++r)
          add(arrays.data() + (r - from) * s.floats(), z, r, found, t);
    }
  }

  void run() {
    int64_t entered = 0, left = 0;
    const int64_t planes = p.references(0);
    std::vector<std::unique_ptr<Shrinkage>> with(threads);
    for (int64_t i = 0; i < planes; ++i) {
      const int64_t z = p.reference(0, i);
      for (; left < z - p.reach[0]; ++left)
        leave(left);
      const int64_t upto = std::min(nz, z + p.reach[0] + p.side[0]);
      for (; entered < upto && !(p.looks_only() && p.like); ++entered)
        enter(entered);
      plane(i, with);
    }
    for (; left < nz; ++left)
      leave(left);
    for (const auto &w : with)
      for (int a = 0; w && a < 2; ++a)
        slopes[a] += w->m[a].slope;
  }
};

} // namespace

// The proximal step in the place of `data`, or its derivative in that of `along`.  `slopes`:
// Re <along, the derivative for t_similar> and for t_joint, where `back`; or null.
extern "C" MRLANG_EXPORT int64_t mrlang_cpu_similar(const Similar *p, double *slopes,
                                                    int32_t threads) {
  if (refused(*p))
    return 1;
  Cpu cpu(*p, threads);
  cpu.run();
  if (slopes)
    slopes[0] = cpu.slopes[0], slopes[1] = cpu.slopes[1];
  return 0;
}

// Why a problem cannot be done, or null.
extern "C" MRLANG_EXPORT const char *mrlang_cpu_similar_refused(const Similar *p) {
  return refused(*p);
}

// Bytes of working memory.
extern "C" MRLANG_EXPORT int64_t mrlang_cpu_similar_room(const Similar *p, int32_t threads) {
  const Sizes s(*p);
  const int fields = p->along ? 2 : 1;
  const int64_t plane = p->n[1] * p->n[2];
  return 4 * p->planes() * plane * (fields * 2 * p->joint + !p->counts) +
         4 * threads * int64_t(LANES) * s.floats() * (p->along ? 4 : 2) +
         (p->places ? 0 : 2 * p->references(1) * p->references(2) * p->K);
}
