// The lines of a shot on the host: see ../shots.h.
//
// They are read and put back a tile of a few x at a time: no coil image is held.

#include "../shots.h"

#include "../common/lanes.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

using namespace mrlang_shots;
using mrlang::LANES;
using mrlang::Wide;

namespace {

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

extern "C" __attribute__((visibility("default"))) int64_t mrlang_cpu_shots(const Read *p) {
  if (p->way == NORMAL)
    normal(*p);
  else
    there_or_back(*p);
  return 0;
}
