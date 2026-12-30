// ../formula.h on the CPU: every step works on some hundred voxels before the next one,
// so that finding out what a step is costs nothing beside doing it, and the registers
// stay in a core's first cache.

#include "../cones_maker.h"
#include "nearest.h"
#include "compact.h"
#include "../formula_writer.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include <omp.h>

// Windows exports what says so; elsewhere, what is visible.
#ifdef _WIN32
#define MRLANG_EXPORT __declspec(dllexport)
#else
#define MRLANG_EXPORT __attribute__((visibility("default")))
#endif

using namespace mrlang_formula;
using mrlang::Ints;
using mrlang::Lanes;
using mrlang::LANES;

namespace {

constexpr int MOST = 256, LEAST = 32; // voxels at a time
constexpr int CACHE = 24 << 10;       // bytes of registers

MRLANG_HD Lanes all(float k) { return Lanes{} + k; }

/// exp of any number, by the polynomial of common/numbers.h.
MRLANG_HD Lanes exponential(Lanes x) {
  const Lanes high = all(88.7f), low = all(-87.f);
  const Lanes in = x > high ? high : x < low ? low : x;
  const Lanes turns = in * 1.44269504088896341f;
  const Ints n = __builtin_convertvector(turns + (turns < 0.f ? all(-.5f) : all(.5f)), Ints);
  const Lanes nf = __builtin_convertvector(n, Lanes);
  const Lanes r = in - nf * 0.693359375f + nf * 2.12194440e-4f;
  Lanes y = 1.9875691500e-4f * r + 1.3981999507e-3f;
  y = y * r + 8.3334519073e-3f;
  y = y * r + 4.1665795894e-2f;
  y = y * r + 1.6666665459e-1f;
  y = y * r + 5.0000001201e-1f;
  // In two factors, as 2^128 is not a float.
  const Ints half = n >> 1, one = (half + 127) << 23, two = (n - half + 127) << 23;
  Lanes a, b;
  std::memcpy(&a, &one, sizeof a), std::memcpy(&b, &two, sizeof b);
  const Lanes made = (y * r * r + r + 1.f) * a * b;
  const Lanes over = all(std::numeric_limits<float>::infinity());
  return x > high ? over : x < low ? all(0.f) : x == x ? made : x;
}

/// log, by the polynomial of Cephes' logf.
MRLANG_HD Lanes logarithm(Lanes x) {
  const Lanes tiny = all(std::numeric_limits<float>::min());
  const Lanes from = x < tiny ? tiny : x;
  Ints bits;
  std::memcpy(&bits, &from, sizeof bits);
  Ints e = (bits >> 23) - 126;
  bits = (bits & 0x007fffff) | 0x3f000000;
  Lanes m;
  std::memcpy(&m, &bits, sizeof m); // in [0.5, 1)
  const Ints less = m < 0.707106781186547524f;
  e += less; // -1 where so
  const Lanes z = (less ? m + m : m) - 1.f, zz = z * z;
  Lanes y = 7.0376836292e-2f * z - 1.1514610310e-1f;
  y = y * z + 1.1676998740e-1f;
  y = y * z - 1.2420140846e-1f;
  y = y * z + 1.4249322787e-1f;
  y = y * z - 1.6668057665e-1f;
  y = y * z + 2.0000714765e-1f;
  y = y * z - 2.4999993993e-1f;
  y = y * z + 3.3333331174e-1f;
  const Lanes ef = __builtin_convertvector(e, Lanes);
  const Lanes made = z + (y * z * zz - 2.12194440e-4f * ef - .5f * zz) + .693359375f * ef;
  const float inf = std::numeric_limits<float>::infinity();
  return x == inf   ? x
         : x > 0.f  ? made
         : x == 0.f ? all(-inf)
                    : all(std::numeric_limits<float>::quiet_NaN());
}

template <class F> MRLANG_HD Lanes each(Lanes a, Lanes b, F f) {
  Lanes to{};
  for (int i = 0; i < LANES; ++i)
    to[i] = f(a[i], b[i]);
  return to;
}

/// sin(2 pi u) for |u| <= 1/4, by its series.
MRLANG_HD Lanes of_quarter(Lanes u) {
  const Lanes z = 6.283185307179586f * u, w = z * z;
  Lanes s = -2.5052108e-08f + 1.6059044e-10f * w;
  s = 2.7557319e-06f + s * w;
  s = -1.9841270e-04f + s * w;
  s = 8.3333333e-03f + s * w;
  s = -1.6666667e-01f + s * w;
  return z + z * w * s;
}

MRLANG_HD Lanes size_of(Lanes x) { return x < 0.f ? -x : x; }

/// The function of a table (`Shape`) in `value`, and in `slope` its derivative.
template <int SHAPE, bool VALUE, bool SLOPE>
MRLANG_HD void shaped(Lanes x, Lanes &value, Lanes &slope) {
  if constexpr (SHAPE == COSINE) {
    // Without the whole turns, from -1/2 to 1/2: exact, as the angle is in turns.
    const Lanes near = x + (x > 0.f ? all(.5f) : all(-.5f));
    const Lanes t = x - __builtin_convertvector(__builtin_convertvector(near, Ints), Lanes);
    if constexpr (VALUE)
      value = of_quarter(.25f - size_of(t));
    if constexpr (SLOPE) {
      const Lanes a = .25f - size_of(size_of(t) - .25f);
      slope = 6.283185307179586f * of_quarter(t < 0.f ? a : -a);
    }
  } else if constexpr (SHAPE == HYPERBOLIC) {
    value = 1.f - 2.f / (exponential(2.f * x) + 1.f);
    slope = 1.f - value * value;
  } else if constexpr (SHAPE == EXPONENTIAL) {
    value = slope = exponential(x);
  } else {
    value = x > 0.f ? x : all(0.f), slope = x > 0.f ? all(1.f) : all(0.f);
  }
}

/// Lanes that sums over a table keep for `side` registers of voxels.
int64_t held_by(const Table &q) {
  if (q.shape >= WIDE)
    return (2 * room_of(Cones<double>(q)) + LANES - 1) / LANES;
  if (q.shape >= NEAREST)
    return (room_of(Cones<float>(q)) + LANES - 1) / LANES;
  return 4 * 2 * int64_t(q.inputs + q.outputs);
}

/// A step with a table for S registers of voxels, row after row (`Kind`): `x` and what
/// lies behind it, `apart` between numbers, to `to`.
template <int SHAPE, int KIND, bool ALSO_VALUES, int S>
void rows(const Table &q, const Step &step, const Lanes *x, Lanes *to, int apart, Lanes *held) {
  constexpr bool VALUE = KIND == VALUES || ALSO_VALUES;
  const int D = q.inputs, P = q.outputs, more = KIND == FORTH ? D : KIND == BACK ? P : 0;
  const int first = KIND == BACK ? D : P, out = first + (ALSO_VALUES ? P : 0);
  Lanes *const in = held, *const other = in + D * S, *const sum = other + more * S;
  Lanes *const y = KIND == VALUES ? sum : sum + first * S;
  const int few = step.few;
  Range wanted{0, step.few};
  if constexpr (ALSO_VALUES)
    std::memcpy(&wanted, &step.k, sizeof wanted);
  for (int d = 0; d < D + more; ++d)
    for (int s = 0; s < S; ++s)
      in[d * S + s] = x[int64_t(d) * apart + s];
  for (int i = 0; i < out * S; ++i)
    sum[i] = Lanes{};
  for (int64_t f = 0; f < q.rows; ++f) {
    const float *const t = q.turns + f * q.turns_row, *const w = q.weight + f * q.weight_row;
    Lanes angle[S], by[S] = {};
    for (int s = 0; s < S; ++s)
      angle[s] = all(q.shift[f]);
    for (int64_t d = 0; d < D; ++d)
      for (int s = 0; s < S; ++s)
        angle[s] += t[d * q.turns_input] * in[d * S + s];
    for (int64_t d = 0; KIND == FORTH && d < D; ++d)
      for (int s = 0; s < S; ++s)
        by[s] += t[d * q.turns_input] * other[d * S + s];
    for (int64_t p = 0; KIND == BACK && p < P; ++p)
      for (int s = 0; s < S; ++s)
        by[s] += w[p * q.weight_output] * other[p * S + s];
    for (int s = 0; s < S; ++s) {
      Lanes slope;
      shaped<SHAPE, VALUE, KIND != VALUES>(angle[s], angle[s], slope);
      if constexpr (KIND != VALUES)
        by[s] *= slope;
    }
    for (int64_t p = wanted.from; VALUE && p < wanted.to; ++p)
      for (int s = 0; s < S; ++s)
        y[p * S + s] += w[p * q.weight_output] * angle[s];
    for (int64_t p = 0; KIND == FORTH && p < few; ++p)
      for (int s = 0; s < S; ++s)
        sum[p * S + s] += w[p * q.weight_output] * by[s];
    for (int64_t d = 0; KIND == BACK && d < few; ++d)
      for (int s = 0; s < S; ++s)
        sum[d * S + s] += t[d * q.turns_input] * by[s];
  }
  for (int p = 0; p < out; ++p)
    for (int s = 0; s < S; ++s)
      to[int64_t(p) * apart + s] = sum[p * S + s];
}

template <int SHAPE, int KIND, bool ALSO_VALUES>
void rows(const Table &q, const Step &step, const Lanes *x, Lanes *to, int side, int apart,
          Lanes *held) {
  int i = 0;
  for (; i + 4 <= side; i += 4)
    rows<SHAPE, KIND, ALSO_VALUES, 4>(q, step, x + i, to + i, apart, held);
  for (; i + 2 <= side; i += 2)
    rows<SHAPE, KIND, ALSO_VALUES, 2>(q, step, x + i, to + i, apart, held);
  if (i < side)
    rows<SHAPE, KIND, ALSO_VALUES, 1>(q, step, x + i, to + i, apart, held);
}

template <int SHAPE>
void rows(const Table &q, const Step &step, const Lanes *x, Lanes *to, int side, int apart,
          Lanes *held) {
  switch (step.c) {
  case VALUES: return rows<SHAPE, VALUES, false>(q, step, x, to, side, apart, held);
  case FORTH: return rows<SHAPE, FORTH, false>(q, step, x, to, side, apart, held);
  case BACK: return rows<SHAPE, BACK, false>(q, step, x, to, side, apart, held);
  case FORTH | ALSO: return rows<SHAPE, FORTH, true>(q, step, x, to, side, apart, held);
  default: return rows<SHAPE, BACK, true>(q, step, x, to, side, apart, held);
  }
}

/// Voxels that a program works on at a time.
int voxels(const Program &p) {
  const int n = CACHE / (4 * std::max(p.registers, 1)) / LEAST * LEAST;
  // The rows of a table want four registers of voxels, and take most of the time.
  const bool rows = std::any_of(p.steps.begin(), p.steps.end(),
                                [](const Step &s) { return s.op == ROWS; });
  return std::min(MOST, std::max(rows ? std::max(LEAST, 4 * LANES) : LEAST, n));
}

struct Run {
  const Program &p;
  const Task &t;
  const int64_t n[4], width; // voxels, and those between two registers

  /// `count` voxels of the last axis, the first of them at `at`.
  void block(const int64_t (&at)[4], int count, Lanes *room, Lanes *held) const {
    const int side = (count + LANES - 1) / LANES, apart = int(width / LANES);
    const auto r = [&](int i) { return room + size_t(i) * apart; };
    const auto place = [&](const Port &port, int64_t &stride) {
      const Array &a = t.of(port);
      stride = a.strides[3];
      return a.data + port.item * a.item + port.part * a.part + at[0] * a.strides[0] +
             at[1] * a.strides[1] + at[2] * a.strides[2] + at[3] * a.strides[3];
    };
    const auto load = [&](int port, auto *into) {
      using T = std::remove_pointer_t<decltype(into)>;
      int64_t by;
      const T *const from = reinterpret_cast<const T *>(place(p.ports[port], by));
      by /= sizeof(T) / sizeof(float);
      if (by == 1)
        std::memcpy(into, from, sizeof(T) * count);
      else
        for (int i = 0; i < count; ++i)
          into[i] = from[i * by];
      for (int i = count; i < side * LANES; ++i)
        into[i] = into[count - 1];
    };
#define EACH(expression)                                                                         \
  for (int i = 0; i < side; ++i)                                                                 \
    to[i] = (expression);                                                                        \
  break
    for (const Step &s : p.steps) {
      Lanes *const to = r(s.to);
      const Lanes *const a = r(s.a), *const b = r(s.b), *const c = r(s.c);
      const float k = s.k;
      switch (s.op) {
      case CONST:
        EACH(all(k));
      case LOAD: load(s.a, reinterpret_cast<float *>(to)); break;
      case STORE: {
        const Port &port = p.ports[s.b];
        int64_t by;
        float *const into = place(port, by);
        const float *const from = reinterpret_cast<const float *>(a);
        if (t.of(port).adds)
          for (int i = 0; i < count; ++i)
            into[i * by] += from[i];
        else
          for (int i = 0; i < count; ++i)
            into[i * by] = from[i];
        break;
      }
      case ADD: EACH(a[i] + b[i]);
      case SUB: EACH(a[i] - b[i]);
      case MUL: EACH(a[i] * b[i]);
      case DIV: EACH(a[i] / b[i]);
      case MAX: EACH(a[i] > b[i] ? a[i] : b[i]);
      case MIN: EACH(a[i] < b[i] ? a[i] : b[i]);
      case LESS: EACH(a[i] < b[i] ? all(1.f) : all(0.f));
      case EQUAL: EACH(a[i] == b[i] ? all(1.f) : all(0.f));
      case SELECT: EACH(c[i] != 0.f ? a[i] : b[i]);
      case MULK: EACH(a[i] * k);
      case ADDK: EACH(a[i] + k);
      case KSUB: EACH(k - a[i]);
      case KDIV: EACH(k / a[i]);
      case FMA: EACH(a[i] * b[i] + c[i]);
      case FMAK: EACH(a[i] * k + c[i]);
      case FNMA: EACH(c[i] - a[i] * b[i]);
      case EXP: EACH(exponential(a[i]));
      case LOG: EACH(logarithm(a[i]));
      case ABS: EACH(a[i] < 0.f ? -a[i] : a[i]);
      case SINCOS: {
        Lanes *const cosine = r(s.c);
        for (int i = 0; i < side; ++i) {
          Lanes one, other;
          mrlang::sincos_(a[i], one, other);
          to[i] = one, cosine[i] = other;
        }
        break;
      }
      case SIN:
      case COS:
        for (int i = 0; i < side; ++i) {
          Lanes sine, cosine;
          mrlang::sincos_(a[i], sine, cosine);
          to[i] = s.op == SIN ? sine : cosine;
        }
        break;
      case SQRT: {
        const float *const from = reinterpret_cast<const float *>(a);
        float *const into = reinterpret_cast<float *>(to);
#pragma omp simd
        for (int i = 0; i < side * LANES; ++i)
          into[i] = std::sqrt(from[i]);
        break;
      }
      case ROWS: {
        const Table &q = t.tables[s.b];
        const auto look = [&](auto number) {
          using T = decltype(number);
          const T *x = reinterpret_cast<const T *>(a);
          float *const into = reinterpret_cast<float *>(to);
          T *const some = reinterpret_cast<T *>(held);
          if (s.c & LAID) {
            T *const mine = reinterpret_cast<T *>(held + held_by(q));
            for (int i = 0; i < q.inputs; ++i)
              load(s.a + i, mine + i * width);
            x = mine;
          }
          const Cones<T> c(q);
          const bool all = q.turns_row > 0;
          const int shape = narrow(q.shape);
          shape == NEAREST          ? nearest<false, false>(c, all, x, into, count, width, some)
          : shape == NEAREST_PAIRED ? nearest<false, true>(c, all, x, into, count, width, some)
                                    : nearest<true, true>(c, all, x, into, count, width, some);
        };
        if (q.shape >= NEAREST) {
          q.shape >= WIDE ? look(double()) : look(float());
          break;
        }
        switch (q.shape) {
        case COSINE: rows<COSINE>(q, s, a, to, side, apart, held); break;
        case HYPERBOLIC: rows<HYPERBOLIC>(q, s, a, to, side, apart, held); break;
        case EXPONENTIAL: rows<EXPONENTIAL>(q, s, a, to, side, apart, held); break;
        default: rows<POSITIVE>(q, s, a, to, side, apart, held);
        }
        break;
      }
      case TAKE: {
        const Table &q = t.tables[s.b];
        const float *const x = reinterpret_cast<const float *>(a), *const from = q.turns + s.c;
        float *const into = reinterpret_cast<float *>(to);
        for (int i = 0; i < side * LANES; ++i)
          into[i] = from[row_of(q, x[i]) * q.turns_row];
        break;
      }
      case FLOOR: EACH(each(a[i], a[i], [](float x, float) { return std::floor(x); }));
      case TANH: EACH(each(a[i], a[i], [](float x, float) { return std::tanh(x); }));
      case ERF: EACH(each(a[i], a[i], [](float x, float) { return std::erf(x); }));
      case ATAN2: EACH(each(a[i], b[i], [](float y, float x) { return std::atan2(y, x); }));
      case POW: EACH(each(a[i], b[i], [](float x, float y) { return std::pow(x, y); }));
      }
    }
#undef EACH
  }

  void all_of_them() const {
    const int64_t rows = n[0] * n[1] * n[2], parts = (n[3] + width - 1) / width;
    int64_t more = 0;
    // As many for each thread, or a few at a time where some voxels take longer: those
    // that are far from every row of a table.
    int64_t some = rows * parts / omp_get_max_threads() + 1;
    for (const Step &s : p.steps)
      if (s.op == ROWS) {
        more = std::max(more, held_by(t.tables[s.b]) * LANES +
                                  (s.c & LAID ? 2 * t.tables[s.b].inputs * width : 0));
        some = t.tables[s.b].shape >= NEAREST ? 4 : some;
      }
#pragma omp parallel if (rows * parts > 1)
    {
      const size_t all = (size_t(p.registers) + 1) * width;
      std::vector<float> held(all + more + LANES);
      const size_t off = reinterpret_cast<uintptr_t>(held.data()) / 4 % LANES;
      Lanes *const room = reinterpret_cast<Lanes *>(held.data() + (off ? LANES - off : 0));
#pragma omp for schedule(dynamic, some)
      for (int64_t i = 0; i < rows * parts; ++i) {
        const int64_t row = i / parts, x = i % parts * width;
        const int64_t at[4] = {row / (n[1] * n[2]), row / n[2] % n[1], row % n[2], x};
        block(at, int(std::min(width, n[3] - x)), room, room + all / LANES);
      }
    }
  }
};

} // namespace

extern "C" {

/// A program for the contrasts [first, first + images) of an equation, or null.  `parts`,
/// `sizes` and `lists` are the Writer's.  Given back by `mrlang_cpu_formula_drop`.
MRLANG_EXPORT void *mrlang_cpu_formula_write(const void *nodes, int64_t count,
                                             const int32_t *outputs, int64_t contrasts,
                                             int64_t unknowns, int64_t what, int64_t first,
                                             int64_t images, int64_t parts,
                                             const int32_t *sizes, const int32_t *lists) {
  auto made = std::make_unique<Program>();
  Writer writer(static_cast<const Node *>(nodes), int(count), outputs, int(contrasts),
                int(unknowns), int(parts), sizes, lists);
  return writer.write(int(what), int(first), int(images), *made) ? made.release() : nullptr;
}

MRLANG_EXPORT void mrlang_cpu_formula_drop(void *program) {
  delete static_cast<Program *>(program);
}

/// Steps, ports and registers of a program, and its steps and ports where asked for.
MRLANG_EXPORT void mrlang_cpu_formula_read(const void *program, int64_t *sizes, void *steps,
                                           void *ports) {
  const Program &p = *static_cast<const Program *>(program);
  sizes[0] = int64_t(p.steps.size()), sizes[1] = int64_t(p.ports.size());
  sizes[2] = p.registers;
  if (steps)
    std::memcpy(steps, p.steps.data(), sizeof(Step) * p.steps.size());
  if (ports)
    std::memcpy(ports, p.ports.data(), sizeof(Port) * p.ports.size());
}

MRLANG_EXPORT int32_t mrlang_cpu_formula_group() { return GROUP; }

/// C* P C for INT8 complex coil maps and alternating Fourier lines.
/// P acts on pairs of adjacent spans by (u, v) -> (w, sign*w), with
/// w = (u + sign*v)/2. Decode both maps in registers and reuse them
/// for the adjoint. The caller supplies a distinct zeroed output.
MRLANG_EXPORT int mrlang_cpu_sense_int8_pairs(
    const int8_t *codes, const float *scales, const float *x, float *out,
    int64_t coils, int64_t sites, int64_t span, int sign) {
  if (sites < 1 || span < 1 || span > sites / 2 || sites % (2 * span) ||
      coils < 1 || coils > INT64_MAX / 2 / sites || (sign != 1 && sign != -1))
    return 0;
  for (int64_t start = 0; start < sites; start += 2 * span) {
    for (int64_t c = 0; c < coils; ++c) {
      const int8_t *map = codes + 2 * sites * c;
      const float scale = scales[c];
#pragma omp simd
      for (int64_t i = start; i < start + span; ++i) {
        const int64_t j = 2 * i, k = 2 * (i + span);
        const float ar = scale * map[j], ai = scale * map[j + 1];
        const float br = sign * scale * map[k], bi = sign * scale * map[k + 1];
        const float ur = ar * x[j] - ai * x[j + 1];
        const float ui = ar * x[j + 1] + ai * x[j];
        const float vr = br * x[k] - bi * x[k + 1];
        const float vi = br * x[k + 1] + bi * x[k];
        const float re = .5f * (ur + vr), im = .5f * (ui + vi);
        out[j] += ar * re + ai * im;
        out[j + 1] += ar * im - ai * re;
        out[k] += br * re + bi * im;
        out[k + 1] += br * im - bi * re;
      }
    }
  }
  return 1;
}

/// One residue per Fourier axis. The first sampled frequency in ordinary
/// FFT order determines the phase of each member of the alias group.
/// As for pairs, out is a distinct zeroed image.
static int sense_int8_grid(
    const int8_t *codes, const float *scales, const float *x, float *out,
    int64_t coils, int64_t height, int64_t width, int rows, int cols,
    int first, int second, bool missing) {
  if (height < 1 || width < 1 || coils < 1 || rows < 1 || cols < 1 ||
      rows > 8 / cols || first < 0 || first >= rows || second < 0 ||
      second >= cols || height % rows || width % cols ||
      coils > INT64_MAX / 2 / height / width)
    return 0;
  const int count = rows * cols;
  const int64_t sites = height * width, h = height / rows, w = width / cols;
  int64_t offset[8];
  float real[8], imag[8];
  for (int k = 0; k < count; ++k) {
    const int i = k / cols, j = k % cols;
    offset[k] = (i * h * width + j * w) * 2;
    const int turns = (i * first * cols + j * second * rows) % count;
    const double angle = -6.283185307179586 * turns / count;
    real[k] = float(std::cos(angle));
    imag[k] = float(std::sin(angle));
  }
  for (int64_t row = 0; row < h; ++row) {
    for (int64_t c = 0; c < coils; ++c) {
      const int8_t *map = codes + 2 * sites * c;
      const float scale = scales[c];
      for (int64_t col = 0; col < w; ++col) {
        const int64_t site = 2 * (row * width + col);
        float ar[8], ai[8], re = 0.f, im = 0.f;
        for (int k = 0; k < count; ++k) {
          const int64_t p = site + offset[k];
          const float u = scale * map[p], v = scale * map[p + 1];
          ar[k] = real[k] * u - imag[k] * v;
          ai[k] = real[k] * v + imag[k] * u;
          re += ar[k] * x[p] - ai[k] * x[p + 1];
          im += ar[k] * x[p + 1] + ai[k] * x[p];
        }
        re /= count;
        im /= count;
        for (int k = 0; k < count; ++k) {
          const int64_t p = site + offset[k];
          // When the grid is omitted, apply I - P in the same phased
          // coordinates before the adjoint. No extra coil image is needed.
          const float u = missing ? ar[k] * x[p] - ai[k] * x[p + 1] - re : re;
          const float v = missing ? ar[k] * x[p + 1] + ai[k] * x[p] - im : im;
          out[p] += ar[k] * u + ai[k] * v;
          out[p + 1] += ar[k] * v - ai[k] * u;
        }
      }
    }
  }
  return 1;
}

MRLANG_EXPORT int mrlang_cpu_sense_int8_grid(
    const int8_t *codes, const float *scales, const float *x, float *out,
    int64_t coils, int64_t height, int64_t width, int rows, int cols,
    int first, int second) {
  return sense_int8_grid(codes, scales, x, out, coils, height, width, rows, cols,
                         first, second, false);
}

MRLANG_EXPORT int mrlang_cpu_sense_int8_missing(
    const int8_t *codes, const float *scales, const float *x, float *out,
    int64_t coils, int64_t height, int64_t width, int rows, int cols,
    int first, int second) {
  return sense_int8_grid(codes, scales, x, out, coils, height, width, rows, cols,
                         first, second, true);
}

#ifdef __FLT16_MANT_DIG__
MRLANG_EXPORT int mrlang_cpu_formula_compact_prepare(
    const uint16_t *codes, const float *length, int k, int parts,
    const float *unit, int rows, float *reach) {
  if (k < 1 || k > 8 || (parts != 1 && parts != 2) || rows < 1 || rows > 512)
    return 0;
  return Compact{codes, length, k, parts}.prepare(unit, rows, reach);
}

MRLANG_EXPORT int mrlang_cpu_formula_compact_prepare_indexed(
    const uint16_t *codes, const float *length, int k, int parts,
    const float *unit, int rows, float *reach) {
  if (k < 1 || k > 8 || (parts != 1 && parts != 2) || rows < 1 || rows > 512)
    return 0;
  return Compact{codes, length, k, parts}.prepare(unit, rows, reach, true);
}

MRLANG_EXPORT int mrlang_cpu_formula_compact_groups(
    const uint16_t *codes, int k, int parts, int rows, int32_t *order) {
  if (k < 1 || k > 8 || (parts != 1 && parts != 2) || rows < 1)
    return 0;
  std::iota(order, order + rows, 0);
  Compact{codes, nullptr, k, parts}.split(order, rows);
  return 1;
}

MRLANG_EXPORT int mrlang_cpu_formula_compact_indexed(
    const uint16_t *codes, const float *length, int k, int parts,
    const float *reach, int rows, const float *x, int count, int paired,
    int64_t *index, float *signals, const int32_t *order) {
  if (k < 1 || k > 8 || (parts != 1 && parts != 2) || rows < 1)
    return 0;
  Compact d{codes, length, k, parts, order};
  if (parts == 2)
    return d.match<true, true>(reach, rows, x, count, index, signals);
  if (paired)
    return d.match<false, true>(reach, rows, x, count, index, signals);
  return d.match<false, false>(reach, rows, x, count, index, signals);
}

MRLANG_EXPORT int mrlang_cpu_formula_compact(
    const uint16_t *codes, const float *length, int k, int parts,
    const float *reach, int rows, const float *x, int count, int paired,
    int64_t *index, float *signals) {
  return mrlang_cpu_formula_compact_indexed(
      codes, length, k, parts, reach, rows, x, count, paired, index, signals, nullptr);
}
#endif

/// The same exhaustive NEAREST for one dense tile with no padding or
/// permutation. Rows and voxels have k entries, complex pairs interleaved.
/// Winning squared scores allow the caller to merge consecutive tiles.
MRLANG_EXPORT int mrlang_cpu_formula_nearest_dense_scores(
    const float *rows, int count, int k, int parts, int paired, const float *x,
    int voxels, int64_t *index, float *winning) {
  if (k < 1 || k > 8)
    return 0;
  const Cones<float> c(rows, nullptr, count, k, parts);
  float room[16];
  if (parts == 2)
    return Search<true, true, float>(c, true, room).dense(x, voxels, count, index, winning);
  if (paired)
    return Search<false, true, float>(c, true, room).dense(x, voxels, count, index, winning);
  return Search<false, false, float>(c, true, room).dense(x, voxels, count, index, winning);
}

MRLANG_EXPORT int mrlang_cpu_formula_nearest_dense(const float *rows, int count, int k,
                                                   int parts, int paired, const float *x,
                                                   int voxels, int64_t *index) {
  return mrlang_cpu_formula_nearest_dense_scores(rows, count, k, parts, paired, x,
                                                 voxels, index, nullptr);
}

/// Exhaustive NEAREST on a packed CPU tile. Return squared scores too so
/// the caller can combine consecutive tiles. Room holds 2*k floats.
MRLANG_EXPORT void mrlang_cpu_formula_nearest(const float *rows, const int32_t *order,
                                              int count, int k, int parts, int paired,
                                              const float *x, int voxels, float *index,
                                              float *scores, float *room) {
  const Cones<float> c(rows, order, count, k, parts);
  if (parts == 2)
    nearest<true, true>(c, true, x, index, voxels, voxels, room, scores);
  else if (paired)
    nearest<false, true>(c, true, x, index, voxels, voxels, room, scores);
  else
    nearest<false, false>(c, true, x, index, voxels, voxels, room, scores);
}

/// Numbers that a NEAREST table of `count` rows of `n` numbers holds, whose real parts come
/// first where `parts` is 2; `together`, `twice`: as below.
MRLANG_EXPORT int64_t mrlang_cpu_formula_cones_size(int64_t count, int64_t n, int64_t parts,
                                                    int64_t together, int64_t twice) {
  if (together && twice)
    return Twice(nullptr, count, int(n), int(parts)).size();
  return Cones<float>(nullptr, count, int(n), int(parts)).size();
}

/// Makes them; `together`: for a card, `twice`: in double precision.  Returns whether rows may be left out.
MRLANG_EXPORT int64_t mrlang_cpu_formula_cones(const void *rows, int64_t count, int64_t n,
                                               int64_t parts, int64_t together, int64_t twice,
                                               void *to) {
  const auto make = [&](auto number) {
    const Cones made(static_cast<const decltype(number) *>(to), count, int(n), int(parts));
    return enclosed(static_cast<const double *>(rows), count, made, together);
  };
  if (together && twice)
    return enclosed(static_cast<const double *>(rows), count,
                    Twice(static_cast<const double *>(to), count, int(n), int(parts)));
  return twice ? make(double()) : make(float());
}

MRLANG_EXPORT int64_t mrlang_cpu_formula(const void *program, const void *task) {
  const Program &p = *static_cast<const Program *>(program);
  const Task &t = *static_cast<const Task *>(task);
  Run{p, t, {t.n[0], t.n[1], t.n[2], t.n[3]}, voxels(p)}.all_of_them();
  return 0;
}
}
