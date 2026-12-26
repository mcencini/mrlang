// The adjoint of an extended-phase-graph simulation: from a cotangent of the
// signal, the gradient by every row of the train's tables (interval, flip
// angle, phase) and by the tissue, in one sweep forward and one back.
//
// Ported from BlochSim's src/blochsim/_layout_real_vjp.hpp: the state is kept
// every K rows on the way forward; the way back replays K rows from there and
// walks them in reverse.  As there, the number type makes it the gradient
// (float) or the gradient's derivative along a direction (Dual), which is the
// gradient of a derivative of the signal.
//
// The tables are those of mri.epg (src/mrlang/_epg.py), with a field
// precessing the states.  F+ = b + i a, with one real set (a) across the axis
// of the pulses and one (b) along it, as in LowerEPG.cpp.  When all pulses
// share an axis b is zero and SETS is one (BlochSim's _real_subspace.hpp).

#ifndef MRLANG_EPG_ADJOINT_H
#define MRLANG_EPG_ADJOINT_H

#include "common/numbers.h"

#ifndef MRLANG_UNROLL
#ifdef __CUDACC__
#define MRLANG_UNROLL _Pragma("unroll")
#else
#define MRLANG_UNROLL
#endif
#endif

namespace mrlang_epg {

using namespace mrlang;

enum : int32_t { FIXED = 4, SPOIL = 16, INVERT = 32, ARRAY = 64 };
enum { T1, T2, B1, B0, EFFICIENCY, DIFFUSION, VELOCITY, TISSUE };
enum { BY_TIME, BY_FLIP, BY_PHASE, BY_EFFICIENCY, BY_MOMENT, PER_ROW };
enum { BY_DELAY, BY_TURN, BY_SWAY, PER_SAMPLE };
enum { P, M, Z, WHICH }; // times the set
constexpr float TWO_PI = 6.283185307179586f;

/// Mirrors _adjoint._Problem in Python.
struct Problem {
  // (rows, int_width): flags, shifts, end, keep, first; with shapes the
  // pulse's; with pools the interval's row in `exchange`; the pulse's shim.
  const int32_t *row_ints;
  // (rows, value_width): dt, flip, c, s, sh, cos, sin, precession; with shapes
  // the knots per radian; with pools what the pulse deposits; with flow the
  // winding of one order times dt and the first moment, both over 2 pi.
  const float *row_values;
  // (samples, sample_width): flags, shifts, output; with pools the interval's.
  const int32_t *sample_ints;
  const float *sample_times;                       // (samples, time_width): time, lapse; with flow
                                                   // the first moment
  const float *factors;                            // (samples, coefficients, 2)
  const float *tissue[TISSUE], *direction[TISSUE]; // (voxels), or null
  const float *cotangent, *cotangent_direction;    // (outputs, voxels, 2)
  float *by_tissue;                                // (parts, TISSUE, voxels), or null
  double *by_train;     // (groups, PER_ROW rows + PER_SAMPLE samples, parts)
  const float *profile; // with shapes: (shapes, knots, 8), see _transition.py
  float *trajectory;    // card: (slots, voxels of the launch)
  // With pools (epg_adjoint_pools.h): (intervals, entries, wide), the first
  // row being the state at rest and the last the rates; and the gradient by it.
  const float *exchange, *exchange_direction;
  float *by_exchange; // (parts, intervals, entries, wide)
  // With shims, for shaped pulses: (3 shims, voxels), of each its drive and the
  // cos and sin of its phase; and the gradient by drive and phase, from zero.
  // A pulse of an ARRAY takes two shims' places, for its pair (a, b) and the
  // root of its squared field's integral, and its gradient is by those.
  const float *shims;
  float *by_shims; // (parts, 3 shims, voxels)
  // With a semisolid pool: (2 shapes, voxels), what it absorbs of each shape of
  // pulse and the derivative of that by the field.
  const float *lines, *lines_direction;
  int64_t rows, samples, coefficients, outputs, states, voxels, stretch, knots;
  int64_t intervals, wide, driven; // the last: how many shims
  int32_t projected, sets, pools, semisolid;
  int32_t int_width, value_width, sample_width, time_width;
  float winding; // with flow: of one order, in rad/m
  float washout; // with flow: 1 / the size of a voxel in m, or 0 without inflow
};

MRLANG_HD int64_t stretches(const Problem &p) { return (p.rows + p.stretch - 1) / p.stretch; }

/// Numbers per order: of each pool F+, F- and Z, and the semisolid one's Z.
MRLANG_HD int components(const Problem &p) {
  return p.sets * (WHICH * (p.pools ? p.pools : 1) + p.semisolid);
}

/// Numbers that describe an interval of pools: see epg_adjoint_pools.h.
MRLANG_HD int entries(const Problem &p) {
  const int along = p.pools + p.semisolid;
  return along * (along + 1) + 2 * p.pools * p.pools;
}

/// Numbers kept per voxel: the state at every stretch and at each row of one.
MRLANG_HD int64_t slots(const Problem &p) {
  return (stretches(p) + p.stretch) * components(p) * p.states;
}

/// A shaped pulse's rotation of (F+, F-, Z), which is linear over the complex
/// numbers, from its pair (a, b); or a derivative of it.
template <class N> struct Spinor {
  using C = Complex<N>;
  C aa, bb, ab, cross; // a^2, b^2, a b, conj(a) b
  N keep;              // |a|^2 - |b|^2

  MRLANG_HD void apply(C p, C m, C z, C &np, C &nm, C &nz) const {
    const C twice = z + z;
    np = conj(aa) * p - conj(bb) * m - conj(ab) * twice;
    nm = aa * m - bb * p - ab * twice;
    nz = cross * p + conj(cross) * m + keep * z;
  }
  /// Its adjoint.
  MRLANG_HD void back(C np, C nm, C nz, C &p, C &m, C &z) const {
    p = aa * np - conj(bb) * nm + conj(cross) * nz;
    m = conj(aa) * nm - bb * np + cross * nz;
    const C half = ab * np + conj(ab) * nm;
    z = keep * nz - half - half;
  }
};

/// The gradient by a pair (a, b), summed over the orders it turned: from the
/// states before and the cotangents after.
template <class N> struct PairGradient {
  using C = Complex<N>;
  C aa, bb, ab, cross; // by the entries of Spinor
  N keep;

  MRLANG_HD void start() {
    keep = constant<N>(0.0f);
    aa = bb = ab = cross = C{keep, keep};
  }
  MRLANG_HD void add(C p, C m, C z, C cp, C cm, C cz) {
    const C twice = z + z;
    aa = aa + conj(cp) * p + cm * conj(m);
    bb = bb - conj(cp) * m - cm * conj(p);
    ab = ab - conj(cp) * twice - cm * conj(twice);
    cross = cross + cz * conj(p) + conj(cz) * m;
    keep = keep + dot(cz, z);
  }
  MRLANG_HD void by(C a, C b, C &ga, C &gb) const {
    const N twice = keep + keep;
    ga = conj(a + a) * aa + conj(b) * ab + b * conj(cross) + twice * a;
    gb = conj(b + b) * bb + conj(a) * ab + a * cross - twice * b;
  }
};

/// What a row does to the states.  Kept while interval and flip repeat.
template <class N> struct Row {
  float dt = -1, flip = 0;
  bool first = true;
  N e1, e2, recovery, c, s, sh, frameC, frameS;
  N washed; // see staying
};

/// When a row is worked: the first time, again to replay a stretch, or on the
/// way back, which needs the rotation's derivatives.
enum Pass { FIRST, AGAIN, BACK };

/// `Env` spells how a number is read, kept and summed on the machine.  Where it
/// REMEMBERS, a shaped pulse is looked up once and not for every pass.
/// ORDERS: as many as the states have places for, known when it is compiled.
/// Then every place is named by a constant and a card holds them in registers;
/// an array indexed while it runs would lie in its slow memory.  Zero:
/// `p.states`, as it comes.
template <class N, int SETS, bool SHAPED, class Env, int ORDERS = 0> struct Sweep {
  const Problem p; // a copy, which no store to the states can change
  Env &env;
  N *x, *y; // state and cotangent: component * states + order
  N *damp;  // per order: with diffusion (along, across); then with flow (cos,
            // sin)
  N *cot;   // the cotangent on the coefficients
  N *known; // (rows, REMEMBERED) where the machine remembers

  MRLANG_HD Sweep(const Problem &p, Env &env, N *x, N *y, N *damp, N *cot, N *known)
      : p(p), env(env), x(x), y(y), damp(damp), cot(cot), known(known) {}
  static constexpr int REMEMBERED = SHAPED ? 8 : 0;
  N rate1, rate2, b1, b0, efficiency, diffusion, velocity;
  N by[TISSUE];
  Row<N> r;
  Spinor<N> shape, byAngle, byPhase; // of a shaped pulse; its derivatives
  N drive;                           // what its shim multiplies the flip by
  Complex<N> pairA, pairB, pairTurn; // of an ARRAY: its pair, and what turned b
  PairGradient<N> byPair;
  bool field, diffuses, flows;
  /// Flow's two columns of values, and that of ints for a shim.
  MRLANG_HD int wound() const { return p.pools ? 10 : SHAPED ? 9 : 8; }
  MRLANG_HD int shim() const { return p.pools ? 7 : 6; }

  MRLANG_HD static N number(float v) { return constant<N>(v); }
  MRLANG_HD int64_t places() const { return ORDERS ? ORDERS : p.states; }
  MRLANG_HD N &at(N *s, int set, int which, int64_t k) {
    return s[(set * WHICH + which) * places() + k];
  }
  /// act(k) for the orders from `from` up to `to`, or back down.
  template <class Act> MRLANG_HD void up(int64_t from, int64_t to, const Act &act) {
    if constexpr (ORDERS > 0) {
      MRLANG_UNROLL for (int k = 0; k < ORDERS; ++k) if (k >= from && k < to) act(k);
    } else {
      for (int64_t k = from; k < to; ++k)
        act(k);
    }
  }
  template <class Act> MRLANG_HD void down(int64_t from, int64_t to, const Act &act) {
    if constexpr (ORDERS > 0) {
      MRLANG_UNROLL for (int k = ORDERS - 1; k >= 0; --k) if (k >= from && k < to) act(k);
    } else {
      for (int64_t k = to - 1; k >= from; --k)
        act(k);
    }
  }
  MRLANG_HD const int32_t *ints(int64_t i) const { return p.row_ints + p.int_width * i; }
  MRLANG_HD const float *values(int64_t i) const { return p.row_values + p.value_width * i; }
  MRLANG_HD int64_t before(int64_t i) const { return i ? ints(i - 1)[3] : 1; }

  MRLANG_HD void start() {
    auto map = [&](int which, float otherwise) {
      return p.tissue[which] ? env.template read<N>(p.tissue[which], p.direction[which])
                             : number(otherwise);
    };
    rate1 = 1000.0f / map(T1, 1000.0f);
    rate2 = 1000.0f / map(T2, 1000.0f);
    b1 = map(B1, 1.0f), b0 = map(B0, 0.0f);
    efficiency = map(EFFICIENCY, 1.0f), diffusion = map(DIFFUSION, 0.0f);
    drive = number(1.0f);
    velocity = map(VELOCITY, 0.0f), flows = SETS == 2 && p.tissue[VELOCITY];
    field = p.tissue[B0], diffuses = p.tissue[DIFFUSION];
    if constexpr (ORDERS > 0) {
      MRLANG_UNROLL for (int i = 0; i < SETS * WHICH * ORDERS; ++i) x[i] = y[i] = number(0.0f);
    } else {
      for (int64_t i = 0; i < components(p) * p.states; ++i)
        x[i] = y[i] = number(0.0f);
    }
    at(x, 0, Z, 0) = number(1.0f);
    for (N &g : by)
      g = number(0.0f);
    if (p.projected)
      for (int64_t c = 0; c < p.coefficients; ++c)
        env.template readPair<N>(p, c, cot[2 * c], cot[2 * c + 1]);
  }

  /// The part of a voxel's spins that stay for `seconds`, and the derivative of
  /// its logarithm by velocity times seconds.  What flows in is at rest
  /// (BlochSim's _washout).
  MRLANG_HD N staying(float seconds, N &washed) {
    using Plain = typename Traits<N>::Plain;
    const Plain v = Traits<N>::part(velocity, 0); // none of it at rest
    const N away = Traits<N>::make(below_(-v, 0.0f) - below_(v, 0.0f), Plain{});
    const N lost = velocity * away * (seconds * p.washout);
    const N some = Traits<N>::make(below_(Traits<N>::part(lost, 0), 1.0f), Plain{});
    washed = -(some * away * p.washout) / (1.0f - lost * some);
    return (1.0f - lost) * some;
  }

  /// The first `held` orders of the state, to or from what the machine keeps.
  MRLANG_HD void keep(int64_t slot, int64_t held) {
    if constexpr (ORDERS > 0)
      MRLANG_UNROLL for (int c = 0; c < SETS * WHICH; ++c) up(0, held, [&](int64_t k) {
        env.keep(slot, c, components(p), p.states, k, x[c * ORDERS + k]);
      });
    else
      env.keep(slot, x, components(p), p.states, held);
  }
  MRLANG_HD void fetch(int64_t slot, int64_t held) {
    if constexpr (ORDERS > 0)
      MRLANG_UNROLL for (int c = 0; c < SETS * WHICH; ++c) up(0, held, [&](int64_t k) {
        env.fetch(slot, c, components(p), p.states, k, x[c * ORDERS + k]);
      });
    else
      env.fetch(slot, x, components(p), p.states, held);
  }

  /// What row i does.
  template <Pass PASS> MRLANG_HD void read(int64_t i) {
    const float *v = values(i);
    const int32_t flags = ints(i)[0];
    if (r.first || r.dt != v[0]) {
      r.dt = v[0];
      r.e1 = exp_(-(rate1 * r.dt)), r.e2 = exp_(-(rate2 * r.dt));
      if (flows) {
        const N stays = staying(r.dt, r.washed);
        r.e1 = r.e1 * stays, r.e2 = r.e2 * stays;
      }
      r.recovery = 1.0f - r.e1;
      if (diffuses)
        up(0, p.states, [&](int64_t k) {
          const float l = static_cast<float>(k);
          damp[2 * k] = exp_(-(diffusion * (r.dt * l * l)));
          damp[2 * k + 1] = exp_(-(diffusion * (r.dt * (l * l + l + 1.0f / 3.0f))));
        });
      if (flows)
        up(0, p.states, [&](int64_t k) {
          sincos_(env.wrap(velocity * (v[wound()] * static_cast<float>(k))) * TWO_PI, wind(k)[1],
                  wind(k)[0]);
        });
    }
    r.flip = v[1];
    if (flags & FIXED) {
      r.c = flags & INVERT ? efficiency * v[2] : number(v[2]);
      r.s = number(v[3]), r.sh = number(v[4]);
    } else if constexpr (SHAPED) {
      lookUp<PASS>(i);
    } else {
      sincos_(b1 * r.flip, r.s, r.c);
      r.sh = 0.5f * (1.0f - r.c);
    }
    r.first = false;
    if (SETS == 1)
      return;
    // With shapes the frame stands still, and the phase is in the pair.
    r.frameC = number(SHAPED ? 1.0f : v[5]), r.frameS = number(SHAPED ? 0.0f : v[6]);
    if (field) {
      N s, c;
      sincos_(env.wrap(flows ? b0 * v[7] + velocity * v[wound() + 1] : b0 * v[7]) * TWO_PI, s, c);
      const N turned = r.frameC * c - r.frameS * s;
      r.frameS = r.frameS * c + r.frameC * s;
      r.frameC = turned;
    }
  }

  /// The pair of row i's shaped pulse at the voxel's flip, by cubic Hermite
  /// between the knots of its table, and its derivative by the angle.
  template <bool SLOPES> MRLANG_HD void interpolate(int64_t i, N *w, N *d) {
    using Plain = typename Traits<N>::Plain;
    const float perRadian = values(i)[8], step = 1.0f / perRadian;
    N place = b1 * drive * (r.flip * perRadian);
    Plain near[4], slope0[4], far[4], slope1[4];
    const Plain inside =
        env.gather(p.profile + ints(i)[5] * p.knots * 8, p.knots, place, near, slope0, far, slope1);
    const N u = place, u2 = u * u, u3 = u2 * u;
    const N h01 = 3.0f * u2 - 2.0f * u3, h00 = 1.0f - h01;
    const N h11 = (u3 - u2) * step, h10 = (u3 - 2.0f * u2 + u) * step;
    // Past the grid the table is held, and has no slope.
    const N in = Traits<N>::make(inside, Plain{});
    const N d01 = in * ((u - u2) * (6.0f * perRadian));
    const N d11 = in * (3.0f * u2 - 2.0f * u), d10 = in * (3.0f * u2 - 4.0f * u + 1.0f);
    for (int c = 0; c < 4; ++c) {
      const N n0 = Traits<N>::make(near[c], Plain{}), n1 = Traits<N>::make(far[c], Plain{});
      const N s0 = Traits<N>::make(slope0[c], Plain{}), s1 = Traits<N>::make(slope1[c], Plain{});
      w[c] = h00 * n0 + h10 * s0 + h01 * n1 + h11 * s1;
      if constexpr (SLOPES)
        d[c] = d01 * (n1 - n0) + d10 * s0 + d11 * s1;
    }
  }

  /// The rotation of row i's shaped pulse, and on the way back its derivatives.
  template <Pass PASS> MRLANG_HD void lookUp(int64_t i) {
    using C = Complex<N>;
    const float *v = values(i);
    N own[8];
    N *w = own;
    if constexpr (Env::REMEMBERS)
      w = known + 8 * i;
    C phase{number(v[5]), number(-v[6])};
    if (ints(i)[0] & ARRAY) {
      const float *own = p.shims + 3 * ints(i)[shim()] * p.voxels;
      const auto entry = [&](int c) { return env.template read<N>(own + c * p.voxels, nullptr); };
      pairA = C{entry(0), entry(1)}, pairTurn = phase;
      pairB = C{entry(2), entry(3)} * phase, drive = entry(4);
      const C a = pairA, b = pairB, none{number(0.0f), number(0.0f)};
      shape = {a * a, b * b, a * b, conj(a) * b, dot(a, a) - dot(b, b)};
      if constexpr (PASS == BACK) {
        byAngle = {none, none, none, none, none.re};
        phaseSlopes();
        byPair.start();
      }
      return;
    }
    if (p.shims) {
      const float *own = p.shims + 3 * ints(i)[shim()] * p.voxels;
      drive = env.template read<N>(own, nullptr);
      phase = phase * C{env.template read<N>(own + p.voxels, nullptr),
                        -env.template read<N>(own + 2 * p.voxels, nullptr)};
    }
    if constexpr (!Env::REMEMBERS || PASS == FIRST)
      interpolate<Env::REMEMBERS || PASS == BACK>(i, w, w + 4);
    const N *d = w + 4;
    const C a{w[0], w[1]}, b = C{w[2], w[3]} * phase;
    shape = {a * a, b * b, a * b, conj(a) * b, dot(a, a) - dot(b, b)};
    if constexpr (PASS != BACK)
      return;
    const C da{d[0], d[1]}, db = C{d[2], d[3]} * phase;
    const C ada = a * da, bdb = b * db;
    const N slope = dot(a, da) - dot(b, db);
    byAngle = {ada + ada, bdb + bdb, da * b + a * db, conj(da) * b + conj(a) * db, slope + slope};
    phaseSlopes();
  }
  MRLANG_HD void phaseSlopes() {
    using C = Complex<N>;
    const auto behind = [](C x) { return C{x.im, -x.re}; }; // -i x, as b turns
    const C none{number(0.0f), number(0.0f)}, quarter = behind(shape.bb);
    byPhase = {none, quarter + quarter, behind(shape.ab), behind(shape.cross), number(0.0f)};
  }

  /// F+, F- and Z of the two real sets, and back.
  using States = N[2][WHICH];
  MRLANG_HD static void join(const States &v, Complex<N> &p, Complex<N> &m, Complex<N> &z) {
    p = {v[1][P], v[0][P]}, m = {v[1][M], v[0][M]}, z = {v[0][Z], -v[1][Z]};
  }
  MRLANG_HD static void split(Complex<N> p, Complex<N> m, Complex<N> z, States &v) {
    v[1][P] = p.re, v[0][P] = p.im, v[1][M] = m.re, v[0][M] = m.im;
    v[0][Z] = z.re, v[1][Z] = -z.im;
  }

  /// Spoiling and dephasing, from `held` orders to `count`.  BANKS: the sets of
  /// every pool that precesses.
  template <int BANKS = SETS> MRLANG_HD void shift(int64_t i) {
    const int64_t s = ints(i)[1], count = ints(i)[3], held = before(i);
    const N zero = number(0.0f);
    MRLANG_UNROLL for (int set = 0; set < BANKS; ++set) {
      if (ints(i)[0] & SPOIL)
        up(0, held, [&](int64_t k) { at(x, set, P, k) = at(x, set, M, k) = zero; });
      up(held, count,
         [&](int64_t k) { at(x, set, P, k) = at(x, set, M, k) = at(x, set, Z, k) = zero; });
    }
    if (s == 1) // at most two orders per row
      shiftBy<1, BANKS>(count, held);
    else if (s == 2)
      shiftBy<2, BANKS>(count, held);
  }
  template <int S, int BANKS> MRLANG_HD void shiftBy(int64_t count, int64_t held) {
    const N zero = number(0.0f);
    MRLANG_UNROLL for (int set = 0; set < BANKS; ++set) {
      down(S, count,
           [&](int64_t k) { at(x, set, P, k) = k - S < held ? at(x, set, P, k - S) : zero; });
      MRLANG_UNROLL for (int k = 0; k < S; ++k) if (k < count) {
        const N v = S - k < held ? at(x, set, M, S - k) : zero;
        at(x, set, P, k) = set % SETS ? v : -v;
      }
      up(0, count, [&](int64_t k) {
        at(x, set, M, k) =
            inside(k + S) && k + S < held ? at(x, set, M, inside(k + S) ? k + S : 0) : zero;
      });
    }
  }
  /// Whether there is a place for order k: a constant where the loops are
  /// unrolled.
  MRLANG_HD static bool inside(int64_t k) { return !ORDERS || k < ORDERS; }

  template <int BANKS = SETS> MRLANG_HD void shiftBack(int64_t i) {
    const int64_t s = ints(i)[1], count = ints(i)[3], held = before(i);
    const int64_t top = held > count ? held : count;
    const N zero = number(0.0f);
    MRLANG_UNROLL for (int set = 0; set < BANKS; ++set) up(count, held, [&](int64_t k) {
      at(y, set, P, k) = at(y, set, M, k) = at(y, set, Z, k) = zero;
    });
    if (s == 1)
      shiftBackBy<1, BANKS>(count, top);
    else if (s == 2)
      shiftBackBy<2, BANKS>(count, top);
    if (ints(i)[0] & SPOIL)
      MRLANG_UNROLL for (int set = 0; set < BANKS; ++set)
          up(0, top, [&](int64_t k) { at(y, set, P, k) = at(y, set, M, k) = zero; });
  }
  template <int S, int BANKS> MRLANG_HD void shiftBackBy(int64_t count, int64_t top) {
    const N zero = number(0.0f);
    MRLANG_UNROLL for (int set = 0; set < BANKS; ++set) {
      N low[2] = {zero, zero};
      MRLANG_UNROLL for (int k = 0; k < S; ++k) if (k < count) low[k] =
          set % SETS ? at(y, set, P, k) : -at(y, set, P, k);
      down(0, top, [&](int64_t k) {
        N v = k >= S ? at(y, set, M, k >= S ? k - S : 0) : zero;
        if (k >= 1 && k <= S)
          v = v + low[k >= 1 && k <= S ? S - k : 0];
        at(y, set, M, k) = v;
      });
      up(0, top, [&](int64_t k) {
        at(y, set, P, k) =
            inside(k + S) && k + S < count ? at(y, set, P, inside(k + S) ? k + S : 0) : zero;
      });
    }
  }

  /// Order k of the state in the frame of row i's pulse, of the pool whose
  /// first set is `base`, and relaxed there.
  MRLANG_HD void turn(int64_t k, N (&v)[SETS][WHICH], int base = 0) {
    if constexpr (SETS == 1) {
      for (int which = 0; which < WHICH; ++which)
        v[0][which] = at(x, base, which, k);
    } else {
      const N ap = at(x, base, P, k), am = at(x, base, M, k);
      const N cp = at(x, base + 1, P, k), cm = at(x, base + 1, M, k);
      v[0][P] = ap * r.frameC - cp * r.frameS, v[1][P] = cp * r.frameC + ap * r.frameS;
      v[0][M] = am * r.frameC + cm * r.frameS, v[1][M] = cm * r.frameC - am * r.frameS;
      v[0][Z] = at(x, base, Z, k), v[1][Z] = at(x, base + 1, Z, k);
      if (flows) // commutes with the frame's turn
        for (int which = 0; which < WHICH; ++which) {
          const N a = v[0][which], c = v[1][which];
          v[0][which] = a * wind(k)[0] + c * wind(k)[1];
          v[1][which] = c * wind(k)[0] - a * wind(k)[1];
        }
    }
  }
  MRLANG_HD N *wind(int64_t k) { return damp + 2 * (places() + k); }
  MRLANG_HD N along(int64_t k) { return diffuses ? r.e1 * damp[2 * k] : r.e1; }
  MRLANG_HD N across(int64_t k) { return diffuses ? r.e2 * damp[2 * k + 1] : r.e2; }

  MRLANG_HD void relax(int64_t k, N (&v)[SETS][WHICH]) {
    const N e1 = along(k), e2 = across(k);
    for (int set = 0; set < SETS; ++set)
      v[set][P] = v[set][P] * e2, v[set][M] = v[set][M] * e2, v[set][Z] = v[set][Z] * e1;
    if (k == 0)
      v[0][Z] = v[0][Z] + r.recovery;
  }

  template <Pass PASS> MRLANG_HD void forward(int64_t i) {
    read<PASS>(i);
    shift(i);
    const N hs = 0.5f * r.s;
    const int64_t count = ints(i)[3];
    const bool shaped = SHAPED && !(ints(i)[0] & FIXED);
    up(0, count, [&](int64_t k) {
      N v[SETS][WHICH];
      turn(k, v);
      relax(k, v);
      if constexpr (SHAPED)
        if (shaped) {
          Complex<N> q[WHICH], n[WHICH];
          join(v, q[P], q[M], q[Z]);
          shape.apply(q[P], q[M], q[Z], n[P], n[M], n[Z]);
          split(n[P], n[M], n[Z], v);
          for (int set = 0; set < SETS; ++set)
            for (int which = 0; which < WHICH; ++which)
              at(x, set, which, k) = v[set][which];
          return;
        }
      for (int set = 0; set < SETS; ++set) {
        const N pl = v[set][P], mi = v[set][M], z = v[set][Z];
        const N d = pl - mi, u = r.sh * d + r.s * z;
        at(x, set, P, k) = pl - u;
        at(x, set, M, k) = mi + u;
        at(x, set, Z, k) = r.c * z + hs * d;
      }
    });
  }

  /// From the cotangent after row i to the one before it, given the state
  /// before it, which is lost.
  MRLANG_HD void backward(int64_t i) {
    read<BACK>(i);
    shift(i);
    const int32_t flags = ints(i)[0];
    const int64_t count = ints(i)[3];
    const N hs = 0.5f * r.s, zero = number(0.0f);
    N angle = zero, inverted = zero, cot1 = zero, cot2 = zero, spread = zero, turned = zero;
    N phase = zero, winding = zero;
    const bool shaped = SHAPED && !(flags & FIXED);
    up(0, count, [&](int64_t k) {
      N v[SETS][WHICH], w[SETS][WHICH],
          q[SETS][WHICH]; // before and after relaxation
      turn(k, v);
      for (int set = 0; set < SETS; ++set)
        for (int which = 0; which < WHICH; ++which)
          q[set][which] = v[set][which];
      relax(k, q);
      // The rotation back, and its derivatives against the cotangent.
      if constexpr (SHAPED)
        if (shaped) {
          Complex<N> s[WHICH], c[WHICH], d[WHICH];
          for (int set = 0; set < SETS; ++set)
            for (int which = 0; which < WHICH; ++which)
              w[set][which] = at(y, set, which, k);
          join(q, s[P], s[M], s[Z]);
          join(w, c[P], c[M], c[Z]);
          byAngle.apply(s[P], s[M], s[Z], d[P], d[M], d[Z]);
          angle = angle + dot(c[P], d[P]) + dot(c[M], d[M]) + dot(c[Z], d[Z]);
          if (flags & ARRAY)
            byPair.add(s[P], s[M], s[Z], c[P], c[M], c[Z]);
          byPhase.apply(s[P], s[M], s[Z], d[P], d[M], d[Z]);
          phase = phase + dot(c[P], d[P]) + dot(c[M], d[M]) + dot(c[Z], d[Z]);
          shape.back(c[P], c[M], c[Z], d[P], d[M], d[Z]);
          split(d[P], d[M], d[Z], w);
        }
      if (!shaped)
        for (int set = 0; set < SETS; ++set) {
          const N z = q[set][Z], d = q[set][P] - q[set][M];
          const N pb = at(y, set, P, k), mb = at(y, set, M, k), zb = at(y, set, Z, k);
          const N ub = mb - pb;
          angle = angle + ub * (hs * d + r.c * z) + zb * (0.5f * r.c * d - r.s * z);
          inverted = inverted + zb * z;
          const N db = r.sh * ub + hs * zb;
          w[set][P] = pb + db, w[set][M] = mb - db;
          w[set][Z] = r.c * zb + r.s * ub;
        }
      const N e1 = along(k), e2 = across(k);
      const float l = static_cast<float>(k);
      for (int set = 0; set < SETS; ++set) {
        const bool recovers = k == 0 && set == 0;
        // The relaxation's derivative, by its exponents.
        const N transverse = w[set][P] * q[set][P] + w[set][M] * q[set][M];
        const N kept = w[set][Z] * v[set][Z] * e1;
        cot2 = cot2 + transverse;
        cot1 = cot1 + kept;
        if (recovers)
          cot1 = cot1 - w[set][Z] * r.e1;
        if (diffuses)
          spread = spread + kept * (l * l) + transverse * (l * l + l + 1.0f / 3.0f);
        w[set][P] = w[set][P] * e2, w[set][M] = w[set][M] * e2, w[set][Z] = w[set][Z] * e1;
      }
      if constexpr (SETS == 1) {
        for (int which = 0; which < WHICH; ++which)
          at(y, 0, which, k) = w[0][which];
      } else {
        turned =
            turned + w[1][P] * v[0][P] - w[0][P] * v[1][P] - w[1][M] * v[0][M] + w[0][M] * v[1][M];
        if (flows) {
          N sum = zero;
          for (int which = 0; which < WHICH; ++which) {
            const N a = w[0][which], c = w[1][which];
            sum = sum + a * v[1][which] - c * v[0][which];
            w[0][which] = a * wind(k)[0] - c * wind(k)[1];
            w[1][which] = c * wind(k)[0] + a * wind(k)[1];
          }
          winding = winding + sum * l;
        }
        at(y, 0, P, k) = w[0][P] * r.frameC + w[1][P] * r.frameS;
        at(y, 1, P, k) = w[1][P] * r.frameC - w[0][P] * r.frameS;
        at(y, 0, M, k) = w[0][M] * r.frameC - w[1][M] * r.frameS;
        at(y, 1, M, k) = w[1][M] * r.frameC + w[0][M] * r.frameS;
        at(y, 0, Z, k) = w[0][Z], at(y, 1, Z, k) = w[1][Z];
      }
    });
    shiftBack(i);

    N time = -(cot1 * rate1) - cot2 * rate2;
    by[T1] = by[T1] + cot1 * r.dt, by[T2] = by[T2] + cot2 * r.dt;
    if (diffuses) {
      time = time - spread * diffusion;
      by[DIFFUSION] = by[DIFFUSION] - spread * r.dt;
    }
    if (field) {
      time = time + turned * b0 * TWO_PI;
      by[B0] = by[B0] + turned * (TWO_PI * values(i)[7]);
    }
    if (flows) {
      const N lost = (cot1 + cot2) * r.washed;
      time = time + winding * velocity * p.winding + lost * velocity;
      by[VELOCITY] = by[VELOCITY] + lost * r.dt;
      carried(i, winding, turned);
    }
    env.total(i * PER_ROW + BY_TIME, time);
    env.total(i * PER_ROW + BY_PHASE, SHAPED ? phase : turned);
    if (!(flags & FIXED)) {
      rotated(i, angle, phase);
    } else if (flags & INVERT) { // the table holds minus the event's own
      env.total(i * PER_ROW + BY_EFFICIENCY, -(inverted * efficiency));
      by[EFFICIENCY] = by[EFFICIENCY] + inverted * values(i)[2];
    }
  }

  /// The gradient by what flow turns: an order, by `winding`, and the frame.
  MRLANG_HD void carried(int64_t i, const N &winding, const N &turned) {
    const float *v = values(i) + wound();
    by[VELOCITY] = by[VELOCITY] + (winding * v[0] + turned * v[1]) * TWO_PI;
    env.total(i * PER_ROW + BY_MOMENT, turned * velocity);
  }
  /// The gradient by a shaped pulse's `angle`, which is b1 drive flip; for an
  /// ARRAY by its pair, and `angle` is by the root behind that.
  MRLANG_HD void rotated(int64_t i, N angle, const N &phase) {
    const int64_t to = 3 * ints(i)[p.shims ? shim() : 0], all = 3 * p.driven;
    if (ints(i)[0] & ARRAY) {
      Complex<N> a, b;
      byPair.by(pairA, pairB, a, b);
      b = conj(pairTurn) * b;
      const N given[5] = {a.re, a.im, b.re, b.im, angle};
      for (int c = 0; c < 5; ++c)
        env.gain(p.by_shims, all, p.voxels, to + c, given[c]);
      return;
    }
    if (p.shims) {
      env.gain(p.by_shims, all, p.voxels, to, angle * b1 * r.flip);
      env.gain(p.by_shims, all, p.voxels, to + 1, phase);
      angle = angle * drive;
    }
    env.total(i * PER_ROW + BY_FLIP, angle * b1);
    by[B1] = by[B1] + angle * r.flip;
  }

  /// The cotangent of what sample j records, before its factors.
  MRLANG_HD void recorded(int64_t j, N &re, N &im) {
    if (p.projected) {
      re = im = number(0.0f);
      for (int64_t c = 0; c < p.coefficients; ++c) {
        const float fr = p.factors[2 * (j * p.coefficients + c)];
        const float fi = p.factors[2 * (j * p.coefficients + c) + 1];
        re = re + cot[2 * c] * fr + cot[2 * c + 1] * fi;
        im = im + cot[2 * c + 1] * fr - cot[2 * c] * fi;
      }
    } else {
      const float fr = p.factors[2 * j], fi = p.factors[2 * j + 1];
      N vr, vi;
      env.template readPair<N>(p, p.sample_ints[p.sample_width * j + 2], vr, vi);
      re = vr * fr + vi * fi, im = vi * fr - vr * fi;
    }
  }

  /// Sample j sees the state after row i: its part of the cotangent.
  MRLANG_HD void sample(int64_t j, int64_t i) {
    const int64_t s = p.sample_ints[p.sample_width * j + 1];
    const float *times = p.sample_times + p.time_width * j;
    const float t = times[0];
    N re, im;
    recorded(j, re, im);
    if (s >= ints(i)[3]) // an order that is not held: zero
      return;
    N rate = rate2;
    if (diffuses)
      rate = rate + diffusion * (1.0f / 3.0f);
    N e = exp_(-(rate * t)), washed = number(0.0f);
    if (flows)
      e = e * staying(t, washed);
    N gr = e, gi = number(0.0f);
    if (field) {
      N sn, cs;
      sincos_(env.wrap(flows ? b0 * t + velocity * times[2] : b0 * t) * TWO_PI, sn, cs);
      gr = e * cs, gi = -(e * sn);
    }
    N cb = gr * re + gi * im, ab = gr * im - gi * re;
    N real = number(0.0f),
      imag = real; // conj(cotangent) times the recorded value
    const auto seen = [&](int64_t s) {
      if constexpr (SETS == 1) { // the factor holds the i of i a
        N &to = s ? at(y, 0, M, s) : at(y, 0, P, 0);
        const N v = s ? -at(x, 0, M, s) : at(x, 0, P, 0);
        to = s ? to - cb : to + cb;
        real = cb * v, imag = -(ab * v);
      } else {
        const N a0 = s ? -at(x, 0, M, s) : at(x, 0, P, 0);
        const N c0 = s ? at(x, 1, M, s) : at(x, 1, P, 0);
        real = cb * c0 + ab * a0, imag = cb * a0 - ab * c0;
        if (s) {
          at(y, 0, M, s) = at(y, 0, M, s) - ab;
          at(y, 1, M, s) = at(y, 1, M, s) + cb;
        } else {
          at(y, 0, P, 0) = at(y, 0, P, 0) + ab;
          at(y, 1, P, 0) = at(y, 1, P, 0) + cb;
        }
      }
    };
    up(s, s + 1, seen);
    N time = -(real * rate);
    by[T2] = by[T2] + real * t;
    if (diffuses)
      by[DIFFUSION] = by[DIFFUSION] - real * (t / 3.0f);
    if (field) {
      time = time + imag * b0 * TWO_PI;
      by[B0] = by[B0] + imag * (TWO_PI * t);
    }
    if (flows) {
      time = time + real * washed * velocity;
      by[VELOCITY] = by[VELOCITY] + imag * (TWO_PI * times[2]) + real * washed * t;
      env.total(p.rows * PER_ROW + j * PER_SAMPLE + BY_SWAY, imag * velocity);
    }
    env.total(p.rows * PER_ROW + j * PER_SAMPLE + BY_DELAY, time);
    env.total(p.rows * PER_ROW + j * PER_SAMPLE + BY_TURN, imag);
  }

  /// The gradient by the tissue, in the units of the maps.
  MRLANG_HD void finish() {
    if (!p.by_tissue)
      return;
    by[T1] = by[T1] * rate1 * rate1 * 1e-3f; // the exponents are -dt 1000 / T
    by[T2] = by[T2] * rate2 * rate2 * 1e-3f;
    for (int which = 0; which < TISSUE; ++which)
      env.write(p, which, by[which]);
  }
};

/// Forward keeping the state now and then, and back replaying a stretch at a
/// time: for any sweep that has these steps.
template <class S> MRLANG_HD void run(S &sweep) {
  const Problem &p = sweep.p;
  const int64_t last = stretches(p) - 1;
  // The state before row i, of which only the orders held then count.
  const auto keep = [&](int64_t slot, int64_t i) { sweep.keep(slot, sweep.before(i)); };
  const auto fetch = [&](int64_t slot, int64_t i) { sweep.fetch(slot, sweep.before(i)); };
  const auto ints = [&](int64_t i) { return sweep.ints(i); };
  sweep.start();
  for (int64_t i = 0; i < last * p.stretch; ++i) {
    if (i % p.stretch == 0)
      keep(i / p.stretch, i);
    sweep.template forward<FIRST>(i);
  }
  keep(last, last * p.stretch);
  for (int64_t part = last; part >= 0; --part) {
    const int64_t from = part * p.stretch;
    const int64_t to = from + p.stretch < p.rows ? from + p.stretch : p.rows;
    fetch(part, from);
    for (int64_t i = from; i < to; ++i) {
      keep(last + 1 + i - from, i);
      part == last ? sweep.template forward<FIRST>(i) : sweep.template forward<AGAIN>(i);
    }
    for (int64_t i = to - 1; i >= from; --i) {
      for (int64_t j = ints(i)[2] - 1; j >= ints(i)[4]; --j)
        sweep.sample(j, i); // x is the state after row i
      fetch(last + 1 + i - from, i);
      sweep.backward(i);
      if (i > from && ints(i - 1)[2] > ints(i - 1)[4]) // the row before has samples
        fetch(last + 1 + i - from, i);
    }
  }
  sweep.finish();
}

} // namespace mrlang_epg

#endif
