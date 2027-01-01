// One iteration of a proximal solver, or its gradient, as a list of operations.
//
// A step of BART's iterative algorithms (src/iter/italgos.c, admm.c), and of
// bartorch's blocks made of them (src/bartorch/optim/_blocks.py), is a few
// applications of operators, combinations of vectors, proximal steps and maybe a
// linear solve.  Its gradient is the transposed list: an operator becomes its
// adjoint, a combination hands its result to every vector in it, a proximal step
// becomes its derivative, a solve one more solve.  common/list.h makes both lists;
// this runs them.  Combinations that belong together arrive as one operation,
// which is one pass over the arrays, and one that ends in a soft threshold is
// one pass with it.

#ifndef MRLANG_LAYERS_H
#define MRLANG_LAYERS_H

#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

#include "common/ops.h"
#include "solvers.h"

namespace mrlang_solvers {

/// The terms of a sum that count.  Nobody may have filled the array of one with zero.
struct Counted {
  int32_t in[TERMS], terms = 0;
  double c[TERMS], d[TERMS]; // d: of the second result, if any

  explicit Counted(const Op &o) {
    for (int k = 0; k < o.terms; ++k)
      if (o.c[k] != 0 || o.d[k] != 0 || (terms == 0 && k + 1 == o.terms)) {
        in[terms] = o.in[k];
        d[terms] = o.d[k];
        c[terms++] = o.c[k];
      }
  }
};

/// f(the sum of the operation), with the number of its terms known to the
/// compiler.
template <class F> void summed(const Counted &o, void **buffers, F f) {
  auto make = [&](auto n) {
    Sum<decltype(n)::value> s;
    for (int k = 0; k < n; ++k) {
      s.in[k] = static_cast<const cx *>(buffers[o.in[k]]);
      s.c[k] = static_cast<real>(o.c[k]);
    }
    f(s);
  };
  switch (o.terms) {
  case 1:
    return make(std::integral_constant<int, 1>{});
  case 2:
    return make(std::integral_constant<int, 2>{});
  case 3:
    return make(std::integral_constant<int, 3>{});
  default:
    return make(std::integral_constant<int, 4>{});
  }
}

/// A sum in which A x, that nobody else reads, is a term and need not be an array, and the
/// proximal step of an entry behind it (common/pointwise.h).
template <int N, class F> struct Fused {
  static constexpr int In = 0, Out = 0;
  const cx *made;
  real c;
  Sum<N> rest;
  cx *out;
  F then;
  template <class S> MRLANG_HD void operator()(int64_t i, S *) const {
    out[i] = then(rest(i) + c * made[i]);
  }
};
/// Such a step of a sum.
template <class W, class F> struct StepOf {
  W w;
  F then;
  MRLANG_HD cx operator()(int64_t i) const { return then(w(i)); }
};

inline Leap leaping(const Op &o, void *const *buffers) {
  auto in = [&](int k) { return static_cast<const cx *>(buffers[o.in[k]]); };
  return {in(0),
          in(1),
          in(2),
          in(3),
          static_cast<cx *>(buffers[o.out]),
          static_cast<cx *>(buffers[o.dual]),
          real(o.c[2]),
          real(o.t),
          real(o.c[0]),
          real(o.c[3]),
          real(o.c[1])};
}

/// Whether `next` is a proximal step that takes each entry of what the sum `o` made by
/// itself, in place; and which.
inline bool stepped(const Op &o, const Op &next, mrlang_point::Any<real> &one) {
  return next.kind == STEP && o.kind == SUM && o.dual < 0 && next.out == o.out &&
         next.size == o.size && next.prox->kind != PROX_HOST &&
         pointwise(*next.prox, next.t, o.size, one);
}

/// The real part as a step of one entry.
inline mrlang_point::Any<real> real_part() {
  return {mrlang_point::ABOVE, -std::numeric_limits<real>::max(), 0};
}

/// Whether the step `then`, behind the product for an image that is known to be real, can
/// take the real part as well; and with it.
inline bool takes_real_part(mrlang_point::Any<real> &then) {
  if (then.kind == mrlang_point::CLAMP)
    then = {mrlang_point::ABOVE, 0, 0};
  return then.kind == mrlang_point::ABOVE;
}

/// The product `o` and the sum behind it as one, where the backend can, with the step `then`
/// of what they make.
template <class V>
bool fused(V &v, const Op &o, const Op &next, void **buffers,
           const mrlang_point::Any<real> &then) {
  auto make_with = [&](auto n, auto then) {
    Fused<decltype(n)::value, decltype(then)> s{};
    s.then = then;
    s.out = static_cast<cx *>(buffers[next.out]);
    // A backend may put the product there, whose array nobody else has meanwhile.
    s.made = static_cast<const cx *>(buffers[o.out]);
    for (int k = 0, at = 0; k <= n; ++k) {
      if (next.in[k] == o.out) {
        s.c = static_cast<real>(next.c[k]);
        continue;
      }
      s.rest.in[at] = static_cast<const cx *>(buffers[next.in[k]]);
      s.rest.c[at++] = static_cast<real>(next.c[k]);
    }
    return v.through(*o.program, o.in[0], s, &decltype(s)::made, next.size);
  };
  auto make = [&](auto n) { return v.with(then, [&](auto one) { return make_with(n, one); }); };
  if (o.size != next.size)
    return false;
  if (next.kind == LEAP) {
    Leap s = leaping(next, buffers);
    s.g = nullptr;
    return v.through(*o.program, o.in[0], s, &Leap::g, next.size);
  }
  switch (next.terms) {
  case 2:
    return make(std::integral_constant<int, 1>{});
  case 3:
    return make(std::integral_constant<int, 2>{});
  default:
    return make(std::integral_constant<int, 3>{});
  }
}

/// Where the pass `o` puts its result, of `size` entries, if the operation behind it, `next`,
/// makes two sums with it and one of them takes its array: into these.  False: it may not.
inline bool summed_into(const Op &o, const Op &next, int64_t size, void **buffers, Into &to) {
  if (next.kind != SUM || next.dual < 0 || next.size != size ||
      (next.out != o.out && next.dual != o.out))
    return false;
  int own = 0, others = 0;
  int32_t in[2] = {};
  for (int32_t k = 0; k < next.terms; ++k)
    if (next.c[k] == 0 && next.d[k] == 0) { // as in `Counted`: it may never have been filled
      continue;
    } else if (next.in[k] == o.out) {
      to.of_c = real(next.c[k]), to.of_d = real(next.d[k]);
      ++own;
    } else {
      if (others == 2)
        return false;
      in[others] = next.in[k];
      to.c[others] = real(next.c[k]), to.d[others++] = real(next.d[k]);
    }
  if (own != 1 || !others)
    return false;
  if (others == 1) { // counts twice, half of it each time
    in[1] = in[0];
    to.c[1] = to.c[0] /= 2, to.d[1] = to.d[0] /= 2;
  }
  // What the pass reads beside its own place stays as it is.
  for (const void *read : {o.point, o.beyond})
    if (read && (read == buffers[next.out] || read == buffers[next.dual]))
      return false;
  for (const int32_t read : {o.in[0], o.kind == DIVERGE ? o.in[1] : -1,
                             o.kind == DIVERGE ? o.factors : -1})
    if (read >= 0 && (buffers[read] == buffers[next.out] || buffers[read] == buffers[next.dual]))
      return false;
  for (int k = 0; k < 2; ++k)
    to.in[k] = static_cast<const cx *>(buffers[in[k]]);
  to.out = static_cast<cx *>(buffers[next.out]);
  to.dual = static_cast<cx *>(buffers[next.dual]);
  return true;
}

/// The same where `next` is one sum of the result and an array x, and nobody else reads the
/// result.  `beside`: an array that the pass hands on as it is, `Into::dual`.
inline bool summed_beside(const Op &o, const Op &next, int64_t size, void **buffers,
                          int32_t beside, Into &to) {
  if (next.kind != SUM || next.dual >= 0 || next.size != size || next.terms != 2 || beside < 0)
    return false;
  const int own = next.in[0] == o.out ? 0 : 1;
  const int32_t x = next.in[1 - own];
  if (next.in[own] != o.out || x == o.out || !(next.last >> own & 1))
    return false;
  const void *const written[] = {buffers[next.out], buffers[beside]};
  for (const void *to : written)
    if (to == buffers[o.in[1]] || to == buffers[o.factors] || to == buffers[o.out])
      return false;
  if (written[0] == written[1])
    return false;
  to = {{static_cast<const cx *>(buffers[x]), static_cast<const cx *>(buffers[beside])},
        {real(next.c[1 - own]), 0},
        {0, 1},
        real(next.c[own]),
        0,
        static_cast<cx *>(buffers[next.out]),
        static_cast<cx *>(buffers[beside])};
  return true;
}

/// The derivatives of shrinkages that are applied to what the lift `i` made, where it lies.
struct Bends {
  const Op *found[2] = {};
  int64_t last; // the last operation of these, or `i` if there are others

  template <class Due> Bends(const Layer &f, int64_t i, const Due &due) : last(i) {
    const Op &o = f.ops[i];
    const int count = o.in[1] >= 0 ? 2 : 1, rank = int(o.grid->rank);
    int64_t at = i;
    for (int k = 0; k < count; ++at) {
      if (at + 1 == f.count)
        return;
      const Op &next = f.ops[at + 1];
      const bool same = next.kind == SUM && next.dual < 0 && next.terms == 1 && next.c[0] == 1 &&
                        next.in[0] == o.out && next.out == o.out;
      if (same)
        continue;
      const int64_t size = o.size * (k ? rank * (rank + 1) / 2 : rank);
      if (next.kind != TANGENT || next.out != o.out || !due(next) || next.result ||
          next.split != k * o.size * rank || next.size != size ||
          !Tangent<cx *>::fits(*next.layout, o.size, int(size / o.size)))
        return;
      found[k++] = &next;
    }
    if (count == 1)
      found[1] = found[0];
    last = at;
  }
  /// act(the first, the second), however their points are read
  template <class F> void with(void *const *buffers, int64_t n, F act) const {
    auto run = [&](auto point) {
      using P = decltype(point(*found[0]));
      auto one = [&](const Op &t) {
        const Layout &l = *t.layout;
        const bool apart = l.joint[0] * l.joint[1] == 1;
        return Tangent<P>{point(t), l, real(t.t), real(t.lift), t.part != 0, apart, n};
      };
      act(one(*found[0]), one(*found[1]));
    };
    if (found[0]->stored)
      run([&](const Op &t) { return Packed(buffers[t.in[0]], t.stored, t.split); });
    else
      run([&](const Op &t) { return static_cast<const cx *>(buffers[t.in[0]]) + t.split; });
  }
};

/// The operation `i`, a lift, and `Bends` as one pass: the last operation that this did, or `i`
/// for none.  `held(act)` calls act with the array that the lift writes, which may be the one
/// term beside the differences.
template <class V, class Due, class Held>
int64_t derived(V &v, const Layer &f, int64_t i, void **buffers, const Due &due,
                const Held &held) {
  const Op &o = f.ops[i];
  const bool field = o.in[1] >= 0;
  if (o.factors >= 0 || o.in[0] < 0 || field == bool(o.part) || o.grid->pairs || o.terms < 1)
    return i;
  const Bends bends(f, i, due);
  if (bends.last == i)
    return i;
  auto at = [&](int k) { return o.in[k] < 0 ? nullptr : buffers[o.in[k]]; };
  void *in[] = {at(2), at(3)};
  bends.with(buffers, o.size, [&](const auto &one, const auto &two) {
    const Differences<V> of{v, *o.grid, o.size};
    auto run = [&](auto more, auto out) {
      of.derived(at(0), at(1), o.c[0], o.c[1], more, out, one, two);
    };
    held([&](auto w) {
      using W = decltype(w);
      if constexpr (std::is_same_v<W, Whole>)
        run(of.others(o.terms, in, o.c + 2), w);
      else
        run(Scaled<W>{w, real(o.c[2]), o.size}, w);
    });
  });
  return bends.last;
}

/// Factors that the last pass of a turn has made already for the next one, which begins
/// with them: from these arrays, for this threshold.
struct Foreseen {
  const void *factors = nullptr, *from = nullptr;
  double t = 0;
};

/// The operation behind `k` that runs.
template <class Due> int64_t next_due(const Layer &f, int64_t k, const Due &due) {
  do
    ++k;
  while (k < f.count && !due(f.ops[k]));
  return k;
}

/// The passes of a primal-dual turn behind its product, from the operation `i` on, in one
/// sweep through memory (`Swept`), with the factors that the next turn begins with.  Or those
/// of ADMM behind its linear solve: the same, but for the image, which the solve made and
/// the lift reads as it is; the update is that of the residual.  The last operation of
/// these, or `i` if they are others.  `z`: how the first of them reads the duals w and their
/// shrinkage.
template <class V, class W, class Due>
int64_t swept(V &v, const Layer &f, int64_t i, const Shared<W> &z, const Due &due,
              Foreseen &foreseen) {
  void **buffers = f.buffers;
  const Op &down = f.ops[i];
  const Grid &grid = *down.grid;
  const int64_t n = down.size;
  if (down.part || down.point || down.in[0] >= 0 || down.split || grid.pairs ||
      f.mixing || (down.half && f.unit <= 0) || !V::sweeps(grid, n))
    return i;
  auto next = [&](int64_t k) { return next_due(f, k, due); };
  auto alike = [&](const Op &o) {
    return o.factors == down.factors && o.half == down.half && !o.split && !o.point;
  };
  const int64_t first = next(i), behind = next(first);
  if (behind >= f.count)
    return i;
  const bool solved = f.ops[first].dual < 0; // the image is there already
  auto join = [&](auto rank, auto with, auto kept) -> int64_t {
    constexpr int D = rank;
    constexpr bool Field = with;
    using S = Swept<D, Shrinking<D, W>, Field, kept>;
    S pass = {};
    Shrinking<D, W> &end = pass.end;
    end.w = z.w, end.c = const_cast<real *>(z.c), end.n = n, end.second = (n + 1) / 2 * 2;
    auto weighs = [&](int which, const double *by) { // see `shared` below
      end.both[which] = real(by[0] + by[1]), end.of_z[which] = real(by[0]);
    };
    weighs(S::DOWN, down.c);
    const int32_t image = solved ? f.ops[behind].in[0] : f.ops[first].dual;
    if (solved ? f.apart || !summed_beside(down, f.ops[first], n, buffers, image, pass.image)
               : !summed_into(down, f.ops[first], n, buffers, pass.image))
      return i;
    int32_t field = -1;
    int64_t sum = -1, k = behind;
    if constexpr (Field) {
      const Op &pull = f.ops[k];
      sum = next(k);
      if (!pull.part || !alike(pull) || pull.in[1] != down.in[1] || sum >= f.count ||
          !summed_into(pull, f.ops[sum], n * D, buffers, pass.field))
        return i;
      weighs(S::PULL, pull.c);
      field = f.ops[sum].dual;
      k = next(sum);
    }
    if (k >= f.count)
      return i;
    const Op &lift = f.ops[k];
    if (lift.kind != LIFT || !alike(lift) || lift.in[0] != image || lift.in[1] != field ||
        bool(lift.part) == Field || lift.in[2] != down.in[1] || lift.out != down.in[1])
      return i;
    weighs(S::UP, lift.c + 2);
    pass.a = real(lift.c[0]), pass.b = real(lift.c[1]);
    // Nobody else may write where the factors wait for the next turn, up to the first that
    // asks for them, or read the field's extrapolation, which is no array then.
    const Op *factors = nullptr;
    for (int64_t j = k + 1; !factors && j < f.count + k; ++j) {
      const Op &o = f.ops[j % f.count];
      if (o.kind == FACTORS && o.out == down.factors)
        factors = &o;
      else if (o.out == down.factors || o.dual == down.factors ||
               (o.lies && down.factors >= o.over && down.factors < o.over + o.lies))
        return i;
    }
    for (int64_t j = 0; Field && j < f.count; ++j)
      for (int m = 0; j != k && j != sum && m < TERMS; ++m)
        if (f.ops[j].in[m] == field)
          return i;
    for (int64_t j = 0; Field && j < f.moved_count; ++j)
      if (f.moved[j].now == field || f.moved[j].before == field)
        return i;
    auto together = [&](const Layout *l, int count) {
      return l && l->joint[0] * l->joint[1] == count && Tangent<cx *>::fits(*l, n, count);
    };
    if (!factors || factors->point || factors->part || factors->t <= 0 ||
        factors->in[0] != down.in[1] || !together(factors->layout, D) ||
        Field != bool(factors->second) ||
        (Field && (factors->split != D * n || factors->ratio <= 0 ||
                   !together(factors->second, D * (D + 1) / 2))))
      return i;
    end.layout[0] = *factors->layout;
    end.t[0] = real(factors->t);
    if (Field) {
      end.layout[1] = *factors->second;
      end.t[1] = real(factors->ratio * factors->t);
    }
    v.sweep(pass, grid, n);
    foreseen = {end.c, buffers[lift.out], factors->t};
    return k;
  };
  auto ranked = [&](auto with, auto kept) {
    if (grid.rank == 2)
      return join(std::integral_constant<int, 2>{}, with, kept);
    return join(std::integral_constant<int, 3>{}, with, kept);
  };
  if (solved)
    return ranked(std::false_type{}, std::false_type{});
  if (f.ops[behind].kind == DIVERGE)
    return ranked(std::true_type{}, std::true_type{});
  return ranked(std::false_type{}, std::true_type{});
}

/// The same of a turn of the transpose, from the operation `i` on: G^H of w, into an image and
/// into a field; their lift into w and the derivatives of the shrinkages applied to it.
template <class V, class W, class Due>
int64_t swept_back(V &v, const Layer &f, int64_t i, const W &w, const Due &due) {
  void **buffers = f.buffers;
  const Op &down = f.ops[i];
  const Grid &grid = *down.grid;
  const int64_t n = down.size;
  if (down.part || grid.pairs || (down.half && f.unit <= 0) ||
      !V::sweeps(grid, n))
    return i;
  auto next = [&](int64_t k) { return next_due(f, k, due); };
  // What the lift reads goes to `dual`, the other sum to `out`.
  auto turned = [](Into &to) {
    std::swap(to.out, to.dual);
    std::swap(to.of_c, to.of_d);
    for (int k = 0; k < 2; ++k)
      std::swap(to.c[k], to.d[k]);
  };
  int64_t k = next(i);
  Into image = {}, field = {};
  int32_t also = -1;
  const bool with = k < f.count && f.ops[k].kind == DROP;
  if (with) {
    const Op &pull = f.ops[k];
    k = next(k);
    if (!pull.part || pull.in[0] != down.in[0] || pull.half != down.half || k >= f.count ||
        !summed_into(pull, f.ops[k], grid.rank * n, buffers, field))
      return i;
    also = f.ops[k].out;
    turned(field);
    k = next(k);
  }
  // The image as it is, and a sum with two others or one that the lift reads
  if (k >= f.count || f.ops[k].kind != SUM || f.ops[k].dual >= 0)
    return i;
  const Op &sum = f.ops[k];
  Op two = sum;
  two.dual = two.out, two.out = down.out;
  std::copy(sum.c, sum.c + TERMS, two.d);
  for (int m = 0; m < TERMS; ++m)
    two.c[m] = m < sum.terms && sum.in[m] == down.out;
  if (sum.out == down.out || !summed_into(down, two, n, buffers, image))
    return i;
  const int64_t at = next(k);
  if (at >= f.count)
    return i;
  const Op &lift = f.ops[at];
  if (lift.kind != LIFT || lift.factors >= 0 || lift.in[0] != sum.out || lift.in[1] != also ||
      bool(lift.part) == with || lift.terms != 1 || lift.in[2] != down.in[0] ||
      lift.out != down.in[0] || lift.half != down.half || lift.last != (with ? 3 : 1))
    return i;
  const Bends bends(f, at, due);
  if (bends.last == at)
    return i;
  // Points in the memory of what the sweep writes would be read too late.
  for (const Op *t : bends.found)
    for (const void *to : {buffers[lift.out], static_cast<void *>(image.out),
                           static_cast<void *>(image.dual), static_cast<void *>(field.out),
                           static_cast<void *>(field.dual)})
      if (buffers[t->in[0]] == to)
        return i;
  bends.with(buffers, n, [&](const auto &one, const auto &strains) {
    using P = std::decay_t<decltype(one.point)>;
    auto run = [&](auto rank, auto field_too) {
      constexpr int D = rank;
      constexpr bool Field = field_too;
      using End = Bending<D, W, P>;
      const End end{w, n, {1, 1, real(lift.c[2])}, one, strains};
      v.sweep(Swept<D, End, Field, false>{end, real(lift.c[0]), real(lift.c[1]), image, field},
              grid, n);
    };
    auto ranked = [&](auto field_too) {
      if (grid.rank == 2)
        run(std::integral_constant<int, 2>{}, field_too);
      else
        run(std::integral_constant<int, 3>{}, field_too);
    };
    if (with)
      ranked(std::true_type{});
    else
      ranked(std::false_type{});
  });
  return bends.last;
}

/// Keeps apart what was put off and proximal steps in the same memory: a place of a
/// transform on a shifted grid is not that of the image.
class Rooms {
  std::vector<const void *> touched, rooms;
  bool others = false; // a solve has put off passes on arrays of its own
  static bool has(const std::vector<const void *> &all, const void *p) {
    return p && std::find(all.begin(), all.end(), p) != all.end();
  }

public:
  Foreseen foreseen;
  /// Whether what was put off has to run before `o`.
  bool meets(const Op &o, void *const *buffers) {
    const bool back = o.kind == BACK, step = o.kind == STEP || back;
    auto at = [&](int32_t k) { return k < 0 ? nullptr : buffers[k]; };
    const void *own[] = {at(o.out),   at(o.factors), step ? nullptr : at(o.dual), at(o.in[0]),
                         at(o.in[1]), at(o.in[2]),   at(o.in[3])};
    const bool sums = o.kind == RUN || o.kind == SUM || o.kind == SHRINK || o.kind == SQUARE;
    const int count = back ? 4 : step ? 1 : 3 + (sums ? std::max(o.terms, 1) : TERMS);
    const int32_t lies = step ? o.lies : 0;
    const void *room = step ? at(o.dual) : nullptr;
    bool meet = room && (others || has(touched, room));
    for (int32_t k = 0; k < lies; ++k)
      meet |= has(touched, buffers[o.over + k]);
    for (int k = 0; k < count; ++k)
      meet |= has(rooms, own[k]);
    const bool solve = o.kind == SOLVE;
    if (meet || solve) {
      touched.clear();
      rooms.clear();
      others = solve;
    }
    for (int k = 0; k < count; ++k)
      if (own[k] && !has(touched, own[k]))
        touched.push_back(own[k]);
    if (room && !has(rooms, room))
      rooms.push_back(room);
    for (int32_t k = 0; k < lies; ++k)
      rooms.push_back(buffers[o.over + k]);
    return meet || solve;
  }
};

/// Runs the list.  `ahead`: before the first turn, see `Layer::ahead`.  Non-zero: a host
/// step failed.
template <class V> int64_t layer(V &v, Layer &f, Rooms &rooms, bool ahead = false) {
  void **buffers = f.buffers;
  // Scalars wait on the device, so that one read serves several.
  constexpr int ROOM = S4 - S0 + 1;
  double *wanted[ROOM], most = 0; // of the thresholds
  int waiting = 0;
  auto flush = [&] {
    double s[ROOM];
    if (waiting)
      v.read(S0, waiting, s);
    for (int k = 0; k < waiting; ++k)
      *wanted[k] = s[k];
    waiting = 0;
  };
  auto slot = [&](double *result) {
    if (!result)
      return -1;
    if (waiting == ROOM)
      flush();
    // A sum over a larger array may have filled more parts of it.
    v.clear(S0 + waiting, 1);
    wanted[waiting] = result;
    return int(S0) + waiting++;
  };
  // act(w, the one array of a split)
  auto held_in = [&](const Op &o, void *w, auto act) {
    if constexpr (sizeof(real) == 4)
      if (o.half) {
        const double u = f.unit > 0 ? f.unit : 1;
        return act(Halved{static_cast<Half *>(w), float(u), float(1 / u)});
      }
    act(Whole{static_cast<cx *>(w)});
  };
  // act(the point of a derivative, that of its second part): the shrinkage's argument,
  // or in halves its result, whose zeros say which entries it took all of
  auto points = [](const Op &o, auto act) {
    if (o.unit > 0) {
      auto halved = [](const void *p, double u) {
        return Halved{static_cast<Half *>(const_cast<void *>(p)), float(u), float(1 / u)};
      };
      return act(halved(o.point, o.unit), halved(o.beyond, o.beyond ? o.further : 1));
    }
    act(static_cast<const cx *>(o.point), static_cast<const cx *>(o.beyond));
  };
  // act(the directions, the strains) of c_0 z + c_1 w
  auto shared = [&](const Op &o, const double *by, void *w, auto act) {
    const real both = real(by[0] + by[1]), less = real(by[0]);
    if (o.point) {
      const auto *c = static_cast<const cx *>(buffers[o.factors]);
      return points(o, [&](auto p, auto q) {
        held_in(o, w, [&](auto all) {
          using L = Leaning<decltype(all), decltype(p)>;
          act(L{all, c, o.size, o.split, both, less, p},
              L{all + o.grid->rank * o.size, c + o.size, o.size, o.split, both, less, q});
        });
      });
    }
    if (o.grid->pairs) { // total variation alone: no strains
      const auto *c = static_cast<const cx *>(buffers[o.factors]);
      return held_in(o, w, [&](auto all) {
        const Shared<decltype(all), cx> z{all, c, o.size, o.split, both, less};
        act(z, z);
      });
    }
    const auto *c = static_cast<const real *>(buffers[o.factors]);
    held_in(o, w, [&](auto all) {
      using W = decltype(all);
      act(Shared<W>{all, c, o.size, o.split, both, less},
          Shared<W>{all + o.grid->rank * o.size, c + (o.size + 1) / 2 * 2, o.size, o.split, both,
                    less});
    });
  };
  // The same of a gradient: the first change of the array, which grows from there on.
  auto start = [&](const Op &o) {
    if (!o.half || f.unit > 0)
      return;
    flush();
    double size = 0;
    for (int k = 0; k < 2; ++k)
      if (o.in[k] >= 0) {
        double part = 0;
        const int64_t n = o.size * (k ? o.grid->rank : 1);
        v.norm(buffers[o.in[k]], S0, n);
        v.read(S0, 1, &part);
        v.clear(S0, 1);
        size += o.c[k] * o.c[k] * part / double(n);
      }
    if (size > 1e-60 && size < 1e60) // or all of it is zero still
      f.unit = std::sqrt(size);
  };
  // The first image says what a half is a multiple of.
  auto measure = [&](const Op &o) {
    if (!o.half || f.unit > 0)
      return;
    flush();
    double size = 0;
    v.norm(buffers[CG_X], S0, o.size);
    v.read(S0, 1, &size);
    v.clear(S0, 1);
    const double u = std::max(std::sqrt(size / double(o.size)) / 8, most / 4096);
    f.unit = u > 1e-30 && u < 1e30 ? u : 1;
  };
  const int64_t now = f.turns ? f.done : 0;
  const bool still = f.begin && !f.started && now == 0;
  const bool anew = now % REFRESH == 0 && (now > 0 || f.forms);
  auto due = [&](const Op &o) {
    switch (o.when) {
    case ALWAYS:
      return true;
    case AHEAD:
      return now == 0 && !still;
    case LATER:
      return ahead || now + 1 < f.turns;
    case ONCE:
      return now == 0;
    case AFTER:
      return !still;
    case ANEW:
      return anew;
    case KNOWN:
      return !anew;
    case MOVED:
      return f.shifts != 0;
    default:
      return now % o.when == 0 && !still;
    }
  };
  // act(where the pass `i` writes), with the sums behind it where they can be in it
  auto into = [&](const Op &o, int64_t &i, auto act) {
    Into to = {};
    if (i + 1 < f.count && due(f.ops[i + 1]) &&
        summed_into(o, f.ops[i + 1], o.size * (o.part ? o.grid->rank : 1), buffers, to)) {
      if (rooms.meets(f.ops[++i], buffers))
        v.flush();
      return act(to);
    }
    auto *out = static_cast<cx *>(buffers[o.out]);
    if constexpr (V::Fetches) {
      to = {};
      to.out = out;
      act(to);
    } else
      act(out);
  };
  Op spare;             // an operation with fewer terms than the list has
  int64_t altered = -1; // which one
  // Whether the operation behind the sum `i` is one of its entries: then it goes with it.
  mrlang_point::Any<real> then = {};
  auto steps = [&](int64_t i) {
    then = {};
    if (i + 1 < f.count && due(f.ops[i + 1]) && stepped(f.ops[i], f.ops[i + 1], then))
      return true;
    then = {};
    return false;
  };
  auto solves = [](int32_t kind) { return kind == SOLVE || kind == SETTLE; };
  if (f.shares > 1)
    v.flush();
  for (int64_t i = 0; i < f.count; ++i) {
    if (!due(f.ops[i]) || (ahead && solves(f.ops[i].kind)))
      continue;
    Op &o = altered == i ? spare : f.ops[i];
    void *out = o.out < 0 ? nullptr : buffers[o.out];
    void *dual = o.dual < 0 ? nullptr : buffers[o.dual];
    if (o.kind == RUN && still && o.in[0] == f.start) {
      // The product with nothing: the sum that reads it goes without both.
      const int64_t next = i + o.part;
      if (o.part && f.ops[next].kind != LEAP) {
        spare = f.ops[next];
        altered = next;
        int32_t left = 0;
        for (int32_t k = 0; k < spare.terms; ++k)
          if (spare.in[k] != o.out && spare.in[k] != f.start) {
            spare.in[left] = spare.in[k];
            spare.c[left++] = spare.c[k];
          }
        spare.terms = left;
      } else {
        v.zero(static_cast<cx *>(out), o.size);
      }
      continue;
    }
    bool alone = o.kind == RUN && o.part;
    for (int64_t k = i + 1; alone && k < i + o.part; ++k)
      alone = !due(f.ops[k]);
    if (alone) {
      Op product = o; // its result is no array
      product.out = -1;
      const int64_t next = i + o.part;
      const bool first = rooms.meets(product, buffers), second = rooms.meets(f.ops[next], buffers);
      bool step = steps(next);
      const bool is_real = o.program->is_real;
      if (is_real && !(step && takes_real_part(then)))
        step = false, then = real_part(); // what steps behind it runs by itself
      const bool third = step && rooms.meets(f.ops[next + 1], buffers);
      if (first || second || third)
        v.flush();
      const bool leap = f.ops[next].kind == LEAP; // has no place for the real part
      if (!(is_real && leap) && fused(v, o, f.ops[next], buffers, then)) {
        i = next + step;
        continue;
      }
    }
    if (rooms.meets(o, buffers))
      v.flush();
    switch (o.kind) {
    case RUN:
      if (apply(v, *o.program, o.in[0], o.out))
        return -1;
      if (o.program->is_real) {
        const Sum<1> all{{static_cast<const cx *>(out)}, {1}};
        v.with(real_part(),
               [&](auto one) { v.assign(StepOf<Sum<1>, decltype(one)>{all, one}, out, o.size); });
      }
      break;
    case SUM:
      if (o.terms == 0)
        v.combine(false, 0, out, out, o.size);
      else if (dual)
        summed(Counted(o), buffers,
               [&, s = Counted(o)](auto w) { v.both(w, s.d, out, dual, o.size); });
      else if (steps(i)) {
        if (rooms.meets(f.ops[++i], buffers))
          v.flush();
        summed(Counted(o), buffers, [&](auto w) {
          v.with(then, [&](auto one) {
            v.assign(StepOf<decltype(w), decltype(one)>{w, one}, out, o.size);
          });
        });
      } else if (const Counted s(o); s.terms > 1 || s.c[0] != 1 || s.in[0] != o.out)
        summed(s, buffers, [&](auto s) { v.assign(s, out, o.size); });
      break;
    case SHRINK:
      if (o.point) {
        cx *const z = static_cast<cx *>(out);
        summed(Counted(o), buffers, [&](auto s) { v.assign(s, dual ? dual : out, o.size); });
        if (dual)
          v.combine(false, 1, dual, out, o.size);
        points(o, [&](auto p, auto q) {
          const double t = o.t, s = o.ratio * o.t;
          v.tangent(z, p, t, o.unit > 0 ? t : 0, *o.layout, -1);
          if (o.second)
            v.tangent(z + o.split, q, s, o.unit > 0 ? s : 0, *o.second, -1);
        });
        if (dual)
          v.combine(true, -1, out, dual, o.size);
      } else if (o.t > 0) {
        summed(Counted(o), buffers, [&](auto s) {
          if (o.rank > 0 && o.rank <= MAX_RANK)
            v.shaped(o.rank, o.shape);
          v.shrink(s, out, dual, o.t, *o.layout);
          if (!o.second)
            return;
          for (auto &in : s.in)
            in += o.split;
          v.shrink(s, static_cast<cx *>(out) + o.split,
                   dual ? static_cast<cx *>(dual) + o.split : nullptr, o.ratio * o.t, *o.second);
        });
      } else {
        summed(Counted(o), buffers, [&](auto s) { v.assign(s, out, o.size); });
        if (dual)
          v.combine(false, 0, dual, dual, o.size);
      }
      break;
    case CLAMP:
      if (o.in[0] != o.out)
        v.combine(false, 1, buffers[o.in[0]], out, o.size);
      v.clamp(out, o.size);
      break;
    case TANGENT:
      if (o.t > 0) {
        void *const point = buffers[o.in[0]];
        auto at = [&](auto p) {
          v.tangent(static_cast<cx *>(out) + o.split, p, o.t, o.lift, *o.layout, slot(o.result),
                    o.part);
        };
        if (o.stored)
          at(Packed(point, o.stored, o.split));
        else
          at(static_cast<const cx *>(point) + o.split);
      } else if (o.part) // the derivative of nothing taken off is all of it
        v.zero(static_cast<cx *>(out) + o.split, o.size);
      if (o.t <= 0 && o.result)
        *o.result = 0;
      break;
    case MASK:
      v.mask(out, buffers[o.in[0]], o.size);
      break;
    case DOT:
      v.overlap(buffers[o.in[0]], buffers[o.in[1]], slot(o.result), o.size);
      break;
    case SQUARE:
      summed(Counted(o), buffers, [&](auto s) { v.norm_of(s, slot(o.result), o.size); });
      break;
    case LEAP:
      v.leap(leaping(o, buffers), o.size);
      break;
    case NORM:
      summed(Counted(o), buffers, [&](auto s) { v.norm_of(s, SIZE, o.size); });
      break;
    case SOLVE: {
      flush(); // it has scalars of its own in the same places
      v.clear(S0, ROOM);
      o.system->rho = o.c[0];
      o.system->lam = o.c[1];
      bool forms = o.terms == 1 || (anew && o.part);
      if (o.terms == READY && o.in[0] >= 0) {
        cx *r = static_cast<cx *>(buffers[CG_R]);
        const cx *e = static_cast<const cx *>(buffers[o.in[0]]);
        const cx *b = static_cast<const cx *>(buffers[o.in[1]]);
        const Sum<3> whole{{r, e, b}, {1, -1, 1}};
        forms = anew;
        if (anew)
          v.assign(whole, r, o.size);
        else if (f.tol > 0)
          v.norm_of(whole, SIZE, o.size);
      }
      const int start = !forms                              ? o.terms
                        : now == 0 && f.forms && !f.started ? 0
                        : f.apart                           ? APART
                                                            : 1;
      if (cg(v, *o.system, o.size, start, f.tol, f.iters, f.check, f.drop) < 0 || v.failed)
        return -1;
      if (f.shares)
        v.flush();
      break;
    }
    case FACTORS: {
      auto *c = static_cast<real *>(out);
      const Foreseen made = std::exchange(rooms.foreseen, {});
      if (made.factors == out && made.from == buffers[o.in[0]] && made.t == o.t && !o.point)
        break;
      const int64_t each = (o.size + 1) / 2 * 2;
      const int64_t all = o.part ? o.terms * o.size : o.second ? 2 * each : o.size;
      if (o.point) {
        auto *f = static_cast<cx *>(out);
        most = std::max(most, o.t);
        points(o, [&](auto p, auto q) {
          held_in(o, buffers[o.in[0]], [&](auto w) {
            v.leaning(w, p, o.t, o.unit > 0, *o.layout, Keep<cx>{f, o.part ? 0 : o.size});
            if (o.second)
              v.leaning(w + o.split, q, o.ratio * o.t, o.unit > 0, *o.second,
                        Keep<cx>{f + o.size, o.size});
          });
        });
        break;
      }
      const bool pairs = o.layout->pairs;
      if (o.t <= 0) {
        v.zero(c, pairs ? all : (all + 1) / 2);
        break;
      }
      most = std::max(most, o.t);
      held_in(o, buffers[o.in[0]], [&](auto w) {
        if (pairs)
          return v.shrunk_pairs(w, o.t, *o.layout,
                                Keep<cx>{static_cast<cx *>(out), o.part ? 0 : o.size});
        v.shrunk(w, o.t, *o.layout, Keep<real>{c, o.part ? 0 : o.size});
        if (o.second)
          v.shrunk(w + o.split, o.ratio * o.t, *o.second, Keep<real>{c + each, o.size});
      });
      break;
    }
    case SETTLE:
      shared(o, o.c, buffers[o.in[1]], [&](auto z1, auto z2) {
        if constexpr (!decltype(z1)::Paired)
          Differences<V>{v, *o.grid, o.size}.settle(z1, z2, buffers[o.in[0]], out, dual, o.part);
      });
      break;
    case CURVE:
      Differences<V>{v, *o.grid, o.size}.curve(buffers[o.in[0]], o.c[0], out);
      break;
    case DIVERGE:
      shared(o, o.c, buffers[o.in[1]], [&](auto z, auto z2) {
        void *field = o.in[0] < 0 ? nullptr : buffers[o.in[0]];
        const Differences<V> of{v, *o.grid, o.size};
        if constexpr (V::Sweeps && std::is_same_v<decltype(z), Shared<typename decltype(z)::Array>>)
            if (const int64_t last = swept(v, f, i, z, due, rooms.foreseen); last > i) {
              i = last;
              return;
            }
        into(o, i, [&](auto to) {
          if constexpr (!decltype(z)::Paired)
            if (o.part)
              return of.pull(z, z2, to);
          of.diverge(z, field, to);
        });
      });
      break;
    case LIFT: {
      auto at = [&](int k) { return o.in[k] < 0 ? nullptr : buffers[o.in[k]]; };
      void *in[] = {at(2), at(3)};
      if (o.factors >= 0) {
        measure(o);
        shared(o, o.c + 2, in[0], [&](auto z1, auto z2) {
          auto to = z1.w;
          to.p = static_cast<decltype(to.p)>(out);
          Differences<V>{v, *o.grid, o.size}.lift(at(0), at(1), o.c[0], o.c[1], z1, z2, to, o.part);
        });
        break;
      }
      if (V::Fetches || o.half) {
        start(o);
        auto held = [&](auto act) { held_in(o, out, act); };
        if (const int64_t last = derived(v, f, i, buffers, due, held); last > i) {
          i = last;
          break;
        }
        if (o.half) // see `Compiled::rough`
          return -1;
      }
      Differences<V>{v, *o.grid, o.size}.lift(at(0), at(1), o.c[0], o.c[1], o.terms, in, o.c + 2,
                                              out, o.part);
      break;
    }
    case STEP:
    case BACK: {
      Prox &g = *o.prox;
      if (g.kind == PROX_HOST) {
        v.flush();
        if (o.kind != STEP || !f.called || f.called(f.turns ? f.done : 0, i, o.in[0], o.out, o.t))
          return -1;
        break;
      }
      works_in(g, o.dual);
      // A solver's first step is that for its start.
      const bool first = !f.turns || o.when == AHEAD || ahead;
      const int64_t turn = first ? 0 : f.begin ? f.done + 1 : f.done;
      if (o.kind == STEP) {
        if (prox(v, buffers, g, o.out, o.t, turn))
          return -1;
      } else if (o.t > 0) {
        if (prox_back(v, buffers, g, out, buffers[o.in[0]], o.t, turn, slot(o.result)))
          return -1;
      } else if (o.result) {
        *o.result = 0;
      }
      break;
    }
    case DROP:
      held_in(o, buffers[o.in[0]],
              [&](auto w) {
                // Arrays that are worth it are in halves.
                if constexpr (V::Sweeps && std::is_same_v<decltype(w), Halved>)
                  if (const int64_t last = swept_back(v, f, i, w, due); last > i) {
                    i = last;
                    return;
                  }
                into(o, i, [&](auto to) {
                  Differences<V>{v, *o.grid, o.size}.drop(w, to, o.part);
                });
              });
      break;
    case SWEEP:
      if (ahead) { // the field stays where it is
        v.zero(static_cast<cx *>(out), o.size * o.grid->rank);
        break;
      }
      Differences<V>{v, *o.grid, o.size}.sweep(out, o.part);
      break;
    default:
      return -1;
    }
  }
  flush();
  return 0;
}

/// The weights, of sum one, that make the mean of `n` residuals smallest: G w = 1 by
/// Cholesky's method, with a ridge on the scale of the residuals.
inline void weights(const Mixing &m, int n, double *w) {
  double g[Mixing::MOST][Mixing::MOST], most = 1e-300;
  for (int i = 0; i < n; ++i)
    most = std::max(most, m.gram[i * m.room + i]);
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j <= i; ++j) {
      double v = m.gram[i * m.room + j] / most + (i == j ? 1e-8 : 0);
      for (int k = 0; k < j; ++k)
        v -= g[i][k] * g[j][k];
      g[i][j] = i == j ? std::sqrt(std::max(v, 1e-16)) : v / g[j][j];
    }
    w[i] = 1;
    for (int k = 0; k < i; ++k)
      w[i] -= g[i][k] * w[k];
    w[i] /= g[i][i];
  }
  double sum = 0;
  for (int i = n - 1; i >= 0; --i) {
    for (int k = i + 1; k < n; ++k)
      w[i] -= g[k][i] * w[k];
    w[i] /= g[i][i];
    sum += w[i];
  }
  for (int i = 0; i < n; ++i)
    w[i] /= sum;
}

/// Anderson acceleration of a turn that made `now` of `before`: the next one starts
/// from the mean of the last ones' images with the weights above, which is written to
/// `before`.  As in the tutorial of Kolter, Duvenaud and Johnson on implicit layers
/// (http://implicit-layers-tutorial.org, chapter 4).  True, and nothing is mixed,
/// where the arrays moved by less than `tol` of their norm.
template <class V> bool mix(V &v, Mixing &m, void *const *now, void *const *before, double tol) {
  double s[3];
  v.clear(S0, 3);
  for (int a = 0; a < m.count; ++a)
    v.measure(now[a], before[a], m.size[a]);
  v.read(S0, 3, s);
  m.far = s[0];
  m.whole = s[1];
  if (tol > 0 && m.far <= tol * tol * m.whole)
    return true;
  const int at = int(m.turn % m.room), n = int(std::min<int64_t>(m.turn + 1, m.room));
  ++m.turn;
  auto in = [](const void *p) { return static_cast<const cx *>(p); };
  void **const images = m.images + at * m.count, **const residuals = m.residuals + at * m.count;
  for (int a = 0; a < m.count; ++a) {
    v.assign(Sum<1>{{in(now[a])}, {1}}, images[a], m.size[a]);
    v.assign(Sum<2>{{in(now[a]), in(before[a])}, {1, -1}}, before[a], m.size[a]);
    v.assign(Sum<1>{{in(before[a])}, {1}}, residuals[a], m.size[a]);
  }
  // A few inner products to a read
  constexpr int ROOM = S4 - S0 + 1;
  double *to[ROOM], some[ROOM];
  double row[Mixing::MOST] = {};
  int waiting = 0;
  auto flush = [&] {
    if (waiting)
      v.read(S0, waiting, some);
    for (int k = 0; k < waiting; ++k)
      *to[k] += some[k];
    waiting = 0;
  };
  row[at] = m.far;
  for (int k = 0; k < n; ++k)
    for (int a = 0; k != at && a < m.count; ++a) {
      if (waiting == ROOM)
        flush();
      v.clear(S0 + waiting, 1); // a larger array may have filled more parts
      v.overlap(before[a], m.residuals[k * m.count + a], S0 + waiting, m.size[a]);
      to[waiting++] = &row[k];
    }
  flush();
  for (int k = 0; k < n; ++k)
    m.gram[at * m.room + k] = m.gram[k * m.room + at] = row[k];
  double w[Mixing::MOST];
  weights(m, n, w);
  for (int a = 0; a < m.count; ++a) {
    const cx *whole = in(before[a]);
    for (int k = -1; k < n;) {
      // The newest image is still at hand, the others are taken three at a time.
      Sum<4> s;
      int terms = 0;
      auto term = [&](const cx *p, double c) {
        s.in[terms] = p;
        s.c[terms++] = static_cast<real>(c);
      };
      if (k < 0) {
        term(in(now[a]), w[at]);
        k = 0;
      } else {
        term(whole, 1);
      }
      for (; k < n && terms < 4; ++k)
        if (k != at)
          term(in(m.images[k * m.count + a]), w[k]);
      if (terms == 1 && whole == s.in[0])
        break;
      for (; terms < 4;)
        term(s.in[0], 0);
      v.assign(s, before[a], m.size[a]);
    }
  }
  v.flush();
  return false;
}

/// Runs the list as often as it says.  Its passes may wait for others and run a few
/// places at a time with them, those of the turns that follow too.
template <class V> int64_t turned(V &v, Layer &f) {
  Rooms rooms;
  if (!f.turns)
    return layer(v, f, rooms);
  bool still = false;
  if (f.begin) {
    if (!f.started && f.start >= 0)
      v.zero(static_cast<cx *>(f.buffers[0]), f.ops[0].size);
    for (int64_t k = 0; k < f.cleared_count; ++k)
      v.zero(static_cast<cx *>(f.buffers[f.cleared[k].buffer]), f.cleared[k].size);
  }
  f.done = 0;
  if (f.begin && f.started && f.ahead) {
    if (layer(v, f, rooms, true))
      return -1;
    f.next(f.context, -1);
  }
  for (; f.done < f.turns && !still; ++f.done) {
    if (layer(v, f, rooms))
      return -1;
    if (f.watch) {
      v.flush();
      if (f.watch(f.caller, f.done, f.shown))
        return -1;
    }
    if (f.mixing) {
      void *now[Mixing::MOST], *before[Mixing::MOST];
      for (int64_t k = 0; k < f.moved_count; ++k) {
        now[k] = f.buffers[f.moved[k].now];
        before[k] = f.buffers[f.moved[k].before];
      }
      still = mix(v, *f.mixing, now, before, f.still);
      for (int64_t k = 0; k < f.moved_count && !still; ++k)
        std::swap(f.buffers[f.moved[k].now], f.buffers[f.moved[k].before]);
    } else if (f.moved_count) {
      v.clear(S0, 3);
      for (int64_t k = 0; k < f.moved_count; ++k)
        v.measure(f.buffers[f.moved[k].now], f.buffers[f.moved[k].before], f.moved[k].size);
      double s[3]; // |new - old|^2, |new|^2, |old|^2
      v.read(S0, 3, s);
      still = s[0] <= f.still * f.still * s[1];
    }
    // What waits has the arrays' addresses, whatever place `next` gives them.
    still = f.next(f.context, f.done) || still;
  }
  return 0;
}

template <class V> int64_t layers(V &v, Layer &f) {
  v.together(true);
  if (turned(v, f))
    return -1;
  v.together(false);
  return v.failed ? -1 : 0;
}

} // namespace mrlang_solvers

#endif
