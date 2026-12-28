// ../formula.h on the CPU: every step works on some hundred voxels before the next one,
// so that finding out what a step is costs nothing beside doing it, and the registers
// stay in a core's first cache.

#include "../common/numbers.h"
#include "../formula_writer.h"

#include <algorithm>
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
  return x == inf ? x : x > 0.f ? made : x == 0.f ? all(-inf) : all(std::numeric_limits<float>::quiet_NaN());
}

template <class F> MRLANG_HD Lanes each(Lanes a, Lanes b, F f) {
  Lanes to{};
  for (int i = 0; i < LANES; ++i)
    to[i] = f(a[i], b[i]);
  return to;
}

/// Voxels that a program works on at a time.
int voxels(const Program &p) {
  const int n = CACHE / (4 * std::max(p.registers, 1)) / LEAST * LEAST;
  return std::min(MOST, std::max(LEAST, n));
}

struct Run {
  const Program &p;
  const Task &t;
  const int64_t n[4], width; // voxels, and those between two registers

  const Array &of(const Port &port) const {
    return port.array < KNOWN ? t.arrays[port.array] : t.known[port.array - KNOWN];
  }

  /// `count` voxels of the last axis, the first of them at `at`.
  void block(const int64_t (&at)[4], int count, Lanes *room) const {
    const int side = (count + LANES - 1) / LANES, apart = int(width / LANES);
    const auto r = [&](int i) { return room + size_t(i) * apart; };
    const auto place = [&](const Port &port, int64_t &stride) {
      const Array &a = of(port);
      stride = a.strides[3];
      return a.data + port.item * a.item + port.part * a.part + at[0] * a.strides[0] +
             at[1] * a.strides[1] + at[2] * a.strides[2] + at[3] * a.strides[3];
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
      case LOAD: {
        int64_t by;
        const float *const from = place(p.ports[s.a], by);
        float *const into = reinterpret_cast<float *>(to);
        if (by == 1)
          std::memcpy(into, from, sizeof(float) * count);
        else
          for (int i = 0; i < count; ++i)
            into[i] = from[i * by];
        for (int i = count; i < side * LANES; ++i)
          into[i] = into[count - 1];
        break;
      }
      case STORE: {
        const Port &port = p.ports[s.b];
        int64_t by;
        float *const into = place(port, by);
        const float *const from = reinterpret_cast<const float *>(a);
        if (of(port).adds)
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
#pragma omp parallel if (rows * parts > 1)
    {
      std::vector<float> held((size_t(p.registers) + 1) * width + LANES);
      const size_t off = reinterpret_cast<uintptr_t>(held.data()) / 4 % LANES;
      Lanes *const room = reinterpret_cast<Lanes *>(held.data() + (off ? LANES - off : 0));
#pragma omp for schedule(static)
      for (int64_t i = 0; i < rows * parts; ++i) {
        const int64_t row = i / parts, x = i % parts * width;
        const int64_t at[4] = {row / (n[1] * n[2]), row / n[2] % n[1], row % n[2], x};
        block(at, int(std::min(width, n[3] - x)), room);
      }
    }
  }
};

} // namespace

extern "C" {

/// A program for the contrasts [first, first + images) of an equation, or null.  Given back
/// by `mrlang_cpu_formula_drop`.
MRLANG_EXPORT void *mrlang_cpu_formula_write(const void *nodes, int64_t count,
                                             const int32_t *outputs, int64_t contrasts,
                                             int64_t unknowns, int64_t what, int64_t first,
                                             int64_t images) {
  auto made = std::make_unique<Program>();
  Writer writer(static_cast<const Node *>(nodes), int(count), outputs, int(contrasts),
                int(unknowns));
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

MRLANG_EXPORT int64_t mrlang_cpu_formula(const void *program, const void *task) {
  const Program &p = *static_cast<const Program *>(program);
  const Task &t = *static_cast<const Task *>(task);
  Run{p, t, {t.n[0], t.n[1], t.n[2], t.n[3]}, voxels(p)}.all_of_them();
  return 0;
}
}
