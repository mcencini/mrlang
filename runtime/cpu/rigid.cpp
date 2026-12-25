// Rigid motion on the host: see ../rigid.h.
//
// The passes run a few lines at a time: those along x in place, those along y
// and z on a tile of a few x that is copied out, so consecutive ones along y and
// z are one trip through memory.  A shot's lines are read and put back a tile of
// x at a time as well: no coil image is held.

#include "../rigid.h"

#include "../common/lanes.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

using namespace mrlang_rigid;
using mrlang::LANES;
using mrlang::Wide;

namespace {

using Fft = void (*)(void *, int64_t, const int64_t *, const int64_t *, int64_t, int64_t, double,
                     int64_t);

constexpr int64_t TILE = 16;  // values of x a tile of the passes holds
constexpr int64_t ROWS = 8;   // lines along x at a time
constexpr int64_t BLOCK = 16; // frequencies between two exact phases

struct Turn {
  double re, im;
};
inline Turn turn(double angle) { return {std::cos(angle), std::sin(angle)}; }
inline Turn operator*(Turn a, Turn b) {
  return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}

/// What a pass does to its lines' spectra.
struct Ramp {
  Pass pass, rate;
  int64_t n, what;
  double lo0, hi0; // the centre of the other two axes

  Ramp(const Move &m, int64_t i) : pass(m.passes[i]), what(m.what) {
    const int64_t size[3] = {m.nx, m.ny, m.nz};
    const int64_t a = pass.axis;
    n = size[a];
    lo0 = double(size[a == 0 ? 1 : 0] / 2);
    hi0 = double(size[a == 2 ? 1 : 2] / 2);
    rate = m.rates ? m.rates[i] : Pass{a, 0, 0, 0};
  }
  /// The phase from one frequency to the next.
  double step(int64_t lo, int64_t hi) const {
    const double d = pass.moved + pass.lo * (double(lo) - lo0) + pass.hi * (double(hi) - hi0);
    return (what == ADJOINT || what == GRADIENT ? 2 : -2) * M_PI * d / double(n);
  }
  double rate_of(int64_t lo, int64_t hi) const {
    return -2 * M_PI * (rate.moved + rate.lo * (double(lo) - lo0) + rate.hi * (double(hi) - hi0)) /
           double(n);
  }
  void sum(double *g, int64_t lo, int64_t hi, double by) const {
    g[0] += (double(lo) - lo0) * by;
    g[1] += (double(hi) - hi0) * by;
    g[2] += by;
  }
};

/// W columns side by side, `stride` numbers from one frequency to the next, whose
/// phases go on by step[w].  `b` is the second volume.
template <int64_t W>
void columns(const Ramp &r, cx *a, cx *b, int64_t stride, const double *step, const double *rate,
             double *sums) {
  alignas(64) double at_re[W], at_im[W], by_re[W], by_im[W];
  alignas(64) float s_re[W], s_im[W], p_re[W], p_im[W], dd[W], part[W];
  for (int64_t w = 0; w < W; ++w) {
    const Turn one = turn(step[w]), far = turn(step[w] * BLOCK);
    s_re[w] = float(one.re), s_im[w] = float(one.im);
    by_re[w] = far.re, by_im[w] = far.im;
    at_re[w] = 1, at_im[w] = 0;
    dd[w] = rate ? float(rate[w]) : 0.f;
  }
  const int64_t n = r.n;
  // Times (re, +-im), after what the derivative takes at frequency k.
  const auto apply = [&](int64_t index, int64_t k, float sign) {
    float *x = &a[index * stride].x, *y = b ? &b[index * stride].x : nullptr;
    if (r.what == TANGENT) {
#pragma omp simd
      for (int64_t w = 0; w < W; ++w) {
        const float c = dd[w] * float(k);
        y[2 * w] -= c * x[2 * w + 1];
        y[2 * w + 1] += c * x[2 * w];
      }
    } else if (r.what == GRADIENT) {
      const float c = float(2 * M_PI * double(k) / double(n));
#pragma omp simd
      for (int64_t w = 0; w < W; ++w)
        part[w] += c * (y[2 * w] * x[2 * w + 1] - y[2 * w + 1] * x[2 * w]);
    }
    for (float *v : {x, y}) {
      if (!v)
        continue;
#pragma omp simd
      for (int64_t w = 0; w < W; ++w) {
        const float re = v[2 * w], im = v[2 * w + 1], pi = sign * p_im[w];
        v[2 * w] = re * p_re[w] - im * pi;
        v[2 * w + 1] = re * pi + im * p_re[w];
      }
    }
  };
  for (int64_t from = 0; from <= n / 2; from += BLOCK) {
#pragma omp simd
    for (int64_t w = 0; w < W; ++w) {
      p_re[w] = float(at_re[w]), p_im[w] = float(at_im[w]);
      const double re = at_re[w] * by_re[w] - at_im[w] * by_im[w];
      at_im[w] = at_re[w] * by_im[w] + at_im[w] * by_re[w];
      at_re[w] = re;
      part[w] = 0.f;
    }
    for (int64_t k = from; k < std::min(from + BLOCK, n / 2 + 1); ++k) {
      if (k < (n + 1) / 2)
        apply(k, k, 1.f);
      if (k)
        apply(n - k, -k, -1.f);
#pragma omp simd
      for (int64_t w = 0; w < W; ++w) {
        const float re = p_re[w] * s_re[w] - p_im[w] * s_im[w];
        p_im[w] = p_re[w] * s_im[w] + p_im[w] * s_re[w];
        p_re[w] = re;
      }
    }
    if (sums)
      for (int64_t w = 0; w < W; ++w)
        sums[w] += double(part[w]) / double(n);
  }
}

/// One line that lies in memory in one piece.
double line(const Ramp &r, cx *a, cx *b, double step, double rate) {
  constexpr int64_t B = BLOCK;
  alignas(64) float base_re[B], base_im[B], p_re[B], p_im[B];
  const Turn one = turn(step), far = turn(step * double(B));
  Turn t = {1, 0};
  for (int64_t i = 0; i < B; ++i, t = t * one)
    base_re[i] = float(t.re), base_im[i] = float(t.im);
  const int64_t n = r.n, half = (n + 1) / 2;
  double sum = 0;
  for (int side = 0; side < 2; ++side) {
    const int64_t begin = side ? half : 0, end = side ? n : half, off = side ? n : 0;
    Turn at = turn(step * double(begin - off));
    for (int64_t from = begin; from < end; from += B, at = at * far) {
      const int64_t m = std::min(B, end - from);
      const float c = float(at.re), s = float(at.im);
#pragma omp simd
      for (int64_t i = 0; i < B; ++i) {
        p_re[i] = c * base_re[i] - s * base_im[i];
        p_im[i] = c * base_im[i] + s * base_re[i];
      }
      float *x = &a[from].x, *y = b ? &b[from].x : nullptr;
      const float k0 = float(from - off);
      if (r.what == TANGENT) {
#pragma omp simd
        for (int64_t i = 0; i < m; ++i) {
          const float d = float(rate) * (k0 + float(i));
          y[2 * i] -= d * x[2 * i + 1];
          y[2 * i + 1] += d * x[2 * i];
        }
      } else if (r.what == GRADIENT) {
        float part = 0;
#pragma omp simd reduction(+ : part)
        for (int64_t i = 0; i < m; ++i)
          part += (k0 + float(i)) * (y[2 * i] * x[2 * i + 1] - y[2 * i + 1] * x[2 * i]);
        sum += double(part);
      }
      for (float *v : {x, y}) {
        if (!v)
          continue;
#pragma omp simd
        for (int64_t i = 0; i < m; ++i) {
          const float re = v[2 * i], im = v[2 * i + 1];
          v[2 * i] = re * p_re[i] - im * p_im[i];
          v[2 * i + 1] = re * p_im[i] + im * p_re[i];
        }
      }
    }
  }
  return sum * 2 * M_PI / (double(n) * double(n));
}

/// `count` numbers of a volume from the images, and back into them.
void take(const Move &m, int v, int64_t at, int64_t count, cx *out) {
  const int64_t size = m.nz * m.ny * m.nx;
  float *o = &out->x;
  for (int64_t k = 0; k < m.K; ++k) {
    const float *x = &m.load[v][k * size + at].x;
    if (!m.basis) {
      std::memcpy(static_cast<void *>(o), x, sizeof(cx) * size_t(count));
      continue;
    }
    const float re = m.basis[k].x, im = m.basis[k].y, keep = k ? 1.f : 0.f;
    if (!k)
      std::memset(static_cast<void *>(o), 0, sizeof(cx) * size_t(count));
#pragma omp simd
    for (int64_t i = 0; i < count; ++i) {
      o[2 * i] = keep * o[2 * i] + re * x[2 * i] - im * x[2 * i + 1];
      o[2 * i + 1] = keep * o[2 * i + 1] + re * x[2 * i + 1] + im * x[2 * i];
    }
  }
  if (m.phase) {
    const float *p = &m.phase[at].x;
#pragma omp simd
    for (int64_t i = 0; i < count; ++i) {
      const float re = o[2 * i], im = o[2 * i + 1];
      o[2 * i] = re * p[2 * i] - im * p[2 * i + 1];
      o[2 * i + 1] = re * p[2 * i + 1] + im * p[2 * i];
    }
  }
}
void give(const Move &m, int v, int64_t at, int64_t count, const cx *from) {
  const int64_t size = m.nz * m.ny * m.nx;
  const float *x = &from->x;
  const float *p = m.phase ? &m.phase[at].x : nullptr;
  for (int64_t k = 0; k < m.K; ++k) {
    float *o = &m.add[v][k * size + at].x;
    const float re = m.basis ? m.basis[k].x : 1.f, im = m.basis ? -m.basis[k].y : 0.f;
    if (p) {
#pragma omp simd
      for (int64_t i = 0; i < count; ++i) {
        const float a = x[2 * i] * p[2 * i] + x[2 * i + 1] * p[2 * i + 1];
        const float b = x[2 * i + 1] * p[2 * i] - x[2 * i] * p[2 * i + 1];
        o[2 * i] += re * a - im * b;
        o[2 * i + 1] += re * b + im * a;
      }
    } else {
#pragma omp simd
      for (int64_t i = 0; i < count; ++i) {
        o[2 * i] += re * x[2 * i] - im * x[2 * i + 1];
        o[2 * i + 1] += re * x[2 * i + 1] + im * x[2 * i];
      }
    }
  }
}

/// Passes [from, to) of `order`: one along x, or a run of them along y and z.
void trip(const Move &m, const int64_t *order, int64_t from, int64_t to, bool first, bool last,
          double *gradient) {
  const Fft fft = reinterpret_cast<Fft>(m.fft);
  const int64_t nx = m.nx, ny = m.ny, nz = m.nz;
  const int volumes = m.what >= TANGENT ? 2 : 1;
  const auto fetch = [&](int v, int64_t at, int64_t count, cx *out) {
    if (first && m.load[v])
      take(m, v, at, count, out);
    else if (out != m.work[v] + at)
      std::memcpy(static_cast<void *>(out), m.work[v] + at, sizeof(cx) * size_t(count));
  };
  const auto put = [&](int v, int64_t at, int64_t count, const cx *in) {
    if (last && m.add[v])
      give(m, v, at, count, in);
    else if (in != m.work[v] + at)
      std::memcpy(static_cast<void *>(m.work[v] + at), in, sizeof(cx) * size_t(count));
  };
  if (from == to || m.passes[order[from]].axis == 0) {
    const int64_t lines = nz * ny;
#pragma omp for schedule(static)
    for (int64_t c = 0; c < (lines + ROWS - 1) / ROWS; ++c) {
      const int64_t l0 = c * ROWS, many = std::min(ROWS, lines - l0);
      const int64_t shape[2] = {many, nx}, strides[2] = {nx, 1};
      for (int v = 0; v < volumes; ++v)
        fetch(v, l0 * nx, many * nx, m.work[v] + l0 * nx);
      for (int64_t i = from; i < to; ++i) {
        const Ramp r(m, order[i]);
        for (int v = 0; v < volumes; ++v)
          fft(m.work[v] + l0 * nx, 2, shape, strides, 2, 1, 1.0, 1);
        for (int64_t l = l0; l < l0 + many; ++l) {
          const int64_t y = l % ny, z = l / ny;
          cx *b = volumes == 2 ? m.work[1] + l * nx : nullptr;
          const double g = line(r, m.work[0] + l * nx, b, r.step(y, z), r.rate_of(y, z));
          if (m.what == GRADIENT)
            r.sum(gradient + 3 * order[i], y, z, g);
        }
        for (int v = 0; v < volumes; ++v)
          fft(m.work[v] + l0 * nx, 2, shape, strides, 2, 0, 1.0 / double(nx), 1);
      }
      for (int v = 0; v < volumes; ++v)
        put(v, l0 * nx, many * nx, m.work[v] + l0 * nx);
    }
    return;
  }
  std::vector<cx> room[2];
  for (int v = 0; v < volumes; ++v)
    room[v].resize(size_t(nz * ny * TILE));
#pragma omp for schedule(static)
  for (int64_t c = 0; c < (nx + TILE - 1) / TILE; ++c) {
    const int64_t x0 = c * TILE, wide = std::min(TILE, nx - x0);
    if (wide < TILE)
      for (int v = 0; v < volumes; ++v)
        std::fill(room[v].begin(), room[v].end(), cx{0, 0});
    for (int v = 0; v < volumes; ++v)
      for (int64_t l = 0; l < nz * ny; ++l)
        fetch(v, l * nx + x0, wide, room[v].data() + l * TILE);
    for (int64_t i = from; i < to; ++i) {
      const Ramp r(m, order[i]);
      const bool y = r.pass.axis == 1;
      const int64_t alongy[3] = {nz, ny, TILE}, stepy[3] = {ny * TILE, TILE, 1};
      const int64_t alongz[2] = {nz, ny * TILE}, stepz[2] = {ny * TILE, 1};
      const auto transform = [&](bool forward) {
        for (int v = 0; v < volumes; ++v)
          fft(room[v].data(), y ? 3 : 2, y ? alongy : alongz, y ? stepy : stepz, y ? 2 : 1, forward,
              forward ? 1.0 : 1.0 / double(r.n), 1);
      };
      transform(true);
      const int64_t others = y ? nz : ny;
      for (int64_t o = 0; o < others; ++o) {
        const int64_t at = o * (y ? ny * TILE : TILE);
        double step[TILE], rate[TILE], sums[TILE] = {};
        for (int64_t w = 0; w < TILE; ++w) {
          step[w] = r.step(x0 + w, o);
          rate[w] = r.rate_of(x0 + w, o);
        }
        columns<TILE>(r, room[0].data() + at, volumes == 2 ? room[1].data() + at : nullptr,
                      y ? TILE : ny * TILE, step, m.rates ? rate : nullptr,
                      m.what == GRADIENT ? sums : nullptr);
        if (m.what == GRADIENT)
          for (int64_t w = 0; w < wide; ++w)
            r.sum(gradient + 3 * order[i], x0 + w, o, sums[w]);
      }
      transform(false);
    }
    for (int v = 0; v < volumes; ++v)
      for (int64_t l = 0; l < nz * ny; ++l)
        put(v, l * nx + x0, wide, room[v].data() + l * TILE);
  }
}

void move(const Move &m) {
  std::vector<int64_t> order;
  for (int64_t i = 0; i < m.count; ++i)
    order.push_back(m.what == ADJOINT || m.what == GRADIENT ? m.count - 1 - i : i);
  std::vector<int64_t> cuts{0};
  for (int64_t i = 1; i < m.count; ++i)
    if (m.passes[order[size_t(i)]].axis == 0 || m.passes[order[size_t(i - 1)]].axis == 0)
      cuts.push_back(i);
  cuts.push_back(m.count);
  const size_t trips = cuts.size() - 1;
#pragma omp parallel
  {
    std::vector<double> mine(size_t(3 * m.count + 1), 0.0);
    for (size_t t = 0; t < trips; ++t)
      trip(m, order.data(), cuts[t], cuts[t + 1], t == 0, t + 1 == trips, mine.data());
    if (m.what == GRADIENT)
#pragma omp critical
      for (int64_t i = 0; i < 3 * m.count; ++i)
        m.gradient[i] += mine[size_t(i)];
  }
}

// ------------------------------------------------------------- a shot's lines

using Cx = mrlang::Complex<Wide>;

inline void add_times(Cx &acc, cx a, const Cx &b) {
  acc.x += a.x * b.x - a.y * b.y;
  acc.y += a.x * b.y + a.y * b.x;
}
inline void add_conj_times(Cx &acc, cx a, const Cx &b) {
  acc.x += a.x * b.x + a.y * b.y;
  acc.y += a.x * b.y - a.y * b.x;
}

inline Cx load(const cx *p) {
  Cx v;
  float *re = reinterpret_cast<float *>(&v.x), *im = reinterpret_cast<float *>(&v.y);
#pragma omp simd
  for (int i = 0; i < LANES; ++i)
    re[i] = p[i].x, im[i] = p[i].y;
  return v;
}
inline Cx load(const cx *p, int64_t wide) {
  if (wide == LANES)
    return load(p);
  cx all[LANES] = {};
  std::copy(p, p + wide, all);
  return load(all);
}
inline void store(cx *p, const Cx &v, int64_t wide) {
  const float *re = reinterpret_cast<const float *>(&v.x);
  const float *im = reinterpret_cast<const float *>(&v.y);
  if (wide == LANES) {
#pragma omp simd
    for (int i = 0; i < LANES; ++i)
      p[i] = cx{re[i], im[i]};
    return;
  }
  for (int64_t i = 0; i < wide; ++i)
    p[i] = cx{re[i], im[i]};
}

/// out[j] = sum_t small[j, t] folded[residue[j], t], four rows at a time.
void onto_rows(const Read &p, int64_t m, const Cx *folded, Cx *out) {
  int64_t j = 0;
  for (; j + 4 <= p.rows; j += 4) {
    const cx *s = p.small + j * m;
    const Cx *f[4];
    for (int i = 0; i < 4; ++i)
      f[i] = folded + p.residue[j + i] * m;
    Cx a{}, b{}, c{}, d{};
    for (int64_t t = 0; t < m; ++t) {
      add_times(a, s[t], f[0][t]);
      add_times(b, s[m + t], f[1][t]);
      add_times(c, s[2 * m + t], f[2][t]);
      add_times(d, s[3 * m + t], f[3][t]);
    }
    out[j] = a, out[j + 1] = b, out[j + 2] = c, out[j + 3] = d;
  }
  for (; j < p.rows; ++j) {
    Cx a{};
    for (int64_t t = 0; t < m; ++t)
      add_times(a, p.small[j * m + t], folded[p.residue[j] * m + t]);
    out[j] = a;
  }
}

/// Its adjoint: folded[r, t] = sum_j conj(small[j, t]) in[j] over the rows of r.
void from_rows(const Read &p, int64_t m, const Cx *in, Cx *folded) {
  std::fill(folded, folded + p.residues * m, Cx{});
  int64_t j = 0;
  while (j < p.rows) {
    const cx *s = p.small + j * m;
    Cx *f = folded + p.residue[j] * m;
    if (j + 4 <= p.rows && p.residue[j] == p.residue[j + 1] && p.residue[j] == p.residue[j + 2] &&
        p.residue[j] == p.residue[j + 3]) {
      const Cx a = in[j], b = in[j + 1], c = in[j + 2], d = in[j + 3];
      for (int64_t t = 0; t < m; ++t) {
        Cx v = f[t];
        add_conj_times(v, s[t], a);
        add_conj_times(v, s[m + t], b);
        add_conj_times(v, s[2 * m + t], c);
        add_conj_times(v, s[3 * m + t], d);
        f[t] = v;
      }
      j += 4;
      continue;
    }
    for (int64_t t = 0; t < m; ++t)
      add_conj_times(f[t], s[t], in[j]);
    ++j;
  }
}

/// The kernels of a coil's partition taken onto a tile of x: (my).
void onto_x(const Read &p, int64_t coil, int64_t z, int64_t x0, int64_t wide, Cx *line) {
  const cx *of = p.kernels + (coil * p.nz + z) * p.my * p.mx;
  std::fill(line, line + p.my, Cx{});
  for (int64_t i = 0; i < p.mx; ++i) {
    const Cx t = load(p.onto_x + i * p.nx + x0, wide);
    for (int64_t k = 0; k < p.my; ++k)
      add_times(line[k], of[k * p.mx + i], t);
  }
}

inline void add_product(Cx &acc, const Cx &a, const Cx &b) {
  acc.x += a.x * b.x - a.y * b.y;
  acc.y += a.x * b.y + a.y * b.x;
}

/// A coil's rows from the image's spectrum and the coil's kernels on x, four
/// rows at a time.
void meet(const Read &p, const Cx *line, const Cx *spectrum, Cx *rows) {
  int64_t j = 0;
  for (; j + 4 <= p.rows; j += 4) {
    const int32_t *at = p.meet + j * p.my;
    Cx a{}, b{}, c{}, d{};
    for (int64_t k = 0; k < p.my; ++k) {
      const Cx v = line[k];
      add_product(a, v, spectrum[at[k]]);
      add_product(b, v, spectrum[at[p.my + k]]);
      add_product(c, v, spectrum[at[2 * p.my + k]]);
      add_product(d, v, spectrum[at[3 * p.my + k]]);
    }
    rows[j] = a, rows[j + 1] = b, rows[j + 2] = c, rows[j + 3] = d;
  }
  for (; j < p.rows; ++j) {
    Cx a{};
    for (int64_t k = 0; k < p.my; ++k)
      add_product(a, line[k], spectrum[p.meet[j * p.my + k]]);
    rows[j] = a;
  }
}

/// Its adjoint, added to the spectrum.
void part(const Read &p, const Cx *line, const Cx *rows, Cx *spectrum) {
  for (int64_t j = 0; j < p.rows; ++j) {
    const Cx v = rows[j];
    const int32_t *at = p.meet + j * p.my;
    for (int64_t k = 0; k < p.my; ++k)
      add_product(spectrum[at[k]], mrlang::conj(line[k]), v);
  }
}

/// The transform onto the spectrum's places as one onto rows.
Read deep(const Read &p) {
  Read d = p;
  d.fold = p.deep_fold, d.small = p.deep_small, d.residue = p.deep_residue;
  d.rows = p.places, d.residues = p.deep_residues, d.g = p.deep_g;
  return d;
}

/// A tile of partition z of the image or, with kernels, times their scale.
inline Cx scaled(const Read &p, int64_t z, int64_t y, int64_t x0, int64_t wide, Cx v) {
  if (p.kernels && p.scale) {
    Wide f{};
    const float *from = p.scale + (z * p.ny + y) * p.nx + x0;
    std::copy(from, from + wide, reinterpret_cast<float *>(&f));
    v.x *= f, v.y *= f;
  }
  return v;
}

/// A coil's map, `(y)`, on a tile.
struct Given {
  const cx *of;
  int64_t nx, wide;
  Cx times(int64_t y, const Cx &v) const { return load(of + y * nx, wide) * v; }
  Cx conj_times(int64_t y, const Cx &v) const { return mrlang::conj(load(of + y * nx, wide)) * v; }
};
/// None: the image itself.
struct Whole {
  static Cx times(int64_t, const Cx &v) { return v; }
  static Cx conj_times(int64_t, const Cx &v) { return v; }
};

/// One coil's partition onto the rows; `image` is a line along y of the tile.
template <class Map>
void down(const Read &p, int64_t m, const Map &map, const Cx *image, Cx *folded, Cx *out) {
  std::fill(folded, folded + p.residues * m, Cx{});
  for (int64_t s = 0; s < p.g; ++s)
    for (int64_t t = 0; t < m; ++t) {
      const Cx v = map.times(s * m + t, image[s * m + t]);
      for (int64_t r = 0; r < p.residues; ++r)
        add_times(folded[r * m + t], p.fold[r * p.g + s], v);
    }
  onto_rows(p, m, folded, out);
}

/// The adjoint, added to the line.
template <class Map>
void up(const Read &p, int64_t m, const Map &map, const Cx *in, Cx *folded, Cx *image) {
  from_rows(p, m, in, folded);
  for (int64_t s = 0; s < p.g; ++s)
    for (int64_t t = 0; t < m; ++t) {
      Cx v{};
      for (int64_t r = 0; r < p.residues; ++r)
        add_conj_times(v, p.fold[r * p.g + s], folded[r * m + t]);
      image[s * m + t] = image[s * m + t] + map.conj_times(s * m + t, v);
    }
}

struct Aligned { // vectors of Cx, which std::vector aligns from C++17 on
  std::vector<Cx> v;
  Cx *at(size_t n) {
    if (v.size() < n)
      v.resize(n);
    return v.data();
  }
};

void normal(const Read &p) {
  const int64_t m = p.ny / p.g, tiles = (p.nx + LANES - 1) / LANES;
  int64_t most = 0;
  for (int64_t q = 0; q < p.groups; ++q)
    most = std::max<int64_t>(most, p.group[q + 1] - p.group[q]);
  const Read d = deep(p);
  const bool made = p.kernels;
  // What the coils read: the image, or its spectrum where they are kernels.
  const int64_t span = made ? p.places : p.ny, deep_m = made ? p.ny / p.deep_g : 0;
  const int64_t folds = std::max(p.residues * m, p.deep_residues * deep_m);
#pragma omp parallel
  {
    Aligned room;
    Cx *const image =
        room.at(size_t(most * (2 * span + 2 * p.rows + (made ? p.my : 0)) + folds + p.ny));
    Cx *const sum = image + most * span, *const rows = sum + most * span;
    Cx *const coupled = rows + most * p.rows, *const folded = coupled + most * p.rows;
    Cx *const whole = folded + folds, *const lines = whole + p.ny;
    std::vector<int32_t> place(size_t(p.nz), 0);
#pragma omp for collapse(2) schedule(dynamic)
    for (int64_t q = 0; q < p.groups; ++q)
      for (int64_t tile = 0; tile < tiles; ++tile) {
        const int64_t x0 = tile * LANES, wide = std::min<int64_t>(LANES, p.nx - x0);
        const int32_t *z = p.member + p.group[q];
        const int64_t many = p.group[q + 1] - p.group[q];
        for (int64_t i = 0; i < many; ++i) {
          place[size_t(z[i])] = int32_t(i);
          Cx *const to = made ? whole : image + i * p.ny;
          for (int64_t y = 0; y < p.ny; ++y)
            to[y] =
                scaled(p, z[i], y, x0, wide, load(p.image + (z[i] * p.ny + y) * p.nx + x0, wide));
          if (made)
            down(d, deep_m, Whole{}, whole, folded, image + i * span);
        }
        std::fill(sum, sum + many * span, Cx{});
        for (int64_t c = 0; c < p.coils; ++c) {
          const auto map = [&](int64_t i) {
            return Given{p.maps + (c * p.nz + z[i]) * p.ny * p.nx + x0, p.nx, wide};
          };
          for (int64_t i = 0; i < many; ++i) {
            if (made) {
              onto_x(p, c, z[i], x0, wide, lines + i * p.my);
              meet(p, lines + i * p.my, image + i * span, rows + i * p.rows);
            } else {
              down(p, m, map(i), image + i * p.ny, folded, rows + i * p.rows);
            }
          }
          for (int64_t i = 0; i < many; ++i)
            for (int64_t j = 0; j < p.rows; ++j) {
              const int64_t e = int64_t(p.kind[j]) * p.nz + z[i];
              Cx v{};
              for (int32_t k = p.along.start[e]; k < p.along.start[e + 1]; ++k)
                add_times(v, p.along.value[k], rows[place[size_t(p.along.column[k])] * p.rows + j]);
              coupled[i * p.rows + j] = v;
            }
          for (int64_t i = 0; i < many; ++i)
            if (made)
              part(p, lines + i * p.my, coupled + i * p.rows, sum + i * span);
            else
              up(p, m, map(i), coupled + i * p.rows, folded, sum + i * p.ny);
        }
        for (int64_t i = 0; i < many; ++i) {
          Cx *const from = made ? whole : sum + i * p.ny;
          if (made) {
            std::fill(whole, whole + p.ny, Cx{});
            up(d, deep_m, Whole{}, sum + i * span, folded, whole);
          }
          for (int64_t y = 0; y < p.ny; ++y)
            store(p.image + (z[i] * p.ny + y) * p.nx + x0, scaled(p, z[i], y, x0, wide, from[y]),
                  wide);
        }
      }
  }
}

void there_or_back(const Read &p) {
  const int64_t m = p.ny / p.g, tiles = (p.nx + LANES - 1) / LANES;
  const Read d = deep(p);
  const bool made = p.kernels;
  const int64_t span = made ? p.places : p.ny, deep_m = made ? p.ny / p.deep_g : 0;
  const int64_t folds = std::max(p.residues * m, p.deep_residues * deep_m);
#pragma omp parallel
  {
    Aligned room;
    Cx *const image = room.at(size_t(p.nz * (span + p.rows) + folds + p.ny + (made ? p.my : 0)));
    Cx *const rows = image + p.nz * span, *const folded = rows + p.nz * p.rows;
    Cx *const whole = folded + folds, *const line = whole + p.ny;
#pragma omp for schedule(static)
    for (int64_t tile = 0; tile < tiles; ++tile) {
      const int64_t x0 = tile * LANES, wide = std::min<int64_t>(LANES, p.nx - x0);
      if (p.way == SPREAD)
        std::fill(image, image + p.nz * span, Cx{});
      for (int64_t z = 0; z < p.nz && p.way == READ; ++z) {
        Cx *const to = made ? whole : image + z * p.ny;
        for (int64_t y = 0; y < p.ny; ++y)
          to[y] = scaled(p, z, y, x0, wide, load(p.image + (z * p.ny + y) * p.nx + x0, wide));
        if (made)
          down(d, deep_m, Whole{}, whole, folded, image + z * span);
      }
      for (int64_t c = 0; c < p.coils; ++c) {
        const auto map = [&](int64_t z) {
          return Given{p.maps + (c * p.nz + z) * p.ny * p.nx + x0, p.nx, wide};
        };
        cx *lines = p.lines + c * p.count * p.nx + x0;
        if (p.way == READ) {
          for (int64_t z = 0; z < p.nz; ++z)
            if (made) {
              onto_x(p, c, z, x0, wide, line);
              meet(p, line, image + z * span, rows + z * p.rows);
            } else {
              down(p, m, map(z), image + z * p.ny, folded, rows + z * p.rows);
            }
          for (int64_t l = 0; l < p.count; ++l) {
            Cx v{};
            for (int32_t k = p.across.start[p.partition[l]]; k < p.across.start[p.partition[l] + 1];
                 ++k)
              add_times(v, p.across.value[k], rows[p.across.column[k] * p.rows + p.row[l]]);
            store(lines + l * p.nx, v, wide);
          }
          continue;
        }
        std::fill(rows, rows + p.nz * p.rows, Cx{});
        for (int64_t l = 0; l < p.count; ++l) {
          const Cx v = load(lines + l * p.nx, wide);
          for (int32_t k = p.across.start[p.partition[l]]; k < p.across.start[p.partition[l] + 1];
               ++k)
            add_conj_times(rows[p.across.column[k] * p.rows + p.row[l]], p.across.value[k], v);
        }
        for (int64_t z = 0; z < p.nz; ++z)
          if (made) {
            onto_x(p, c, z, x0, wide, line);
            part(p, line, rows + z * p.rows, image + z * span);
          } else {
            up(p, m, map(z), rows + z * p.rows, folded, image + z * p.ny);
          }
      }
      for (int64_t z = 0; z < p.nz && p.way == SPREAD; ++z) {
        const Cx *const from = made ? whole : image + z * p.ny;
        if (made) {
          std::fill(whole, whole + p.ny, Cx{});
          up(d, deep_m, Whole{}, image + z * span, folded, whole);
        }
        for (int64_t y = 0; y < p.ny; ++y)
          store(p.image + (z * p.ny + y) * p.nx + x0, scaled(p, z, y, x0, wide, from[y]), wide);
      }
    }
  }
}

} // namespace

/// The passes of a `Move`, or the lines of a `Read`: one of the two is given.
extern "C" __attribute__((visibility("default"))) int64_t mrlang_cpu_rigid(const Move *m,
                                                                           const Read *p) {
  if (m)
    move(*m);
  else if (p->way == NORMAL)
    normal(*p);
  else
    there_or_back(*p);
  return 0;
}

extern "C" __attribute__((visibility("default"))) int64_t mrlang_cpu_rigid_version() {
  return VERSION;
}
