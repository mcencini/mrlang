//===- LowerTrains.cpp - echo trains with a field map, on a processor -----===//
//
// `C^H E^H E C` for coil maps `C` and `mri.echoes` `E` in one pass over the image, and
// `E C` and `C^H E^H`, where a run is a whole shot.  The phase of a voxel goes on from
// echo to echo by the same step, so along a train
//
//   s[j] = sum_v exp(2 pi i j u[v]) g[v],  u = field dt - y ky / ny - z kz / nz,
//
// is a transform of the voxels at the places `u`.  A processor has no use for the sums
// as they stand (LowerEchoes.cpp): with 80 lines it would do 80 products a voxel and
// coil.  Here a voxel goes to WIDTH cells of a grid (common/echoes.h), and one transform
// of the grid gives all the lines:
//
//   - Some neighbouring places along the readout, a register of them, and all that falls
//     on each other are worked on at once; a grid for every place, shot and register of
//     coils fits the nearest caches.
//   - The cells and the phases of a voxel are the same for all coils: registers run
//     along the readout as they are made, and along the coils where they are used.
//   - What the cells are multiplied by is a polynomial in the place between two cells,
//     and the two sides of the window share its even and its odd terms.
//   - The grid is transformed in place, both ways (Stockham's order), with the weights
//     and what the window did in between.
//
//   - The maps of a few places lie far apart, a register's worth for every phase encode,
//     which no processor sees coming: the next ones are asked for a tile ahead.
//
// 32 x 432 x 496, 12 coils and 82 lines on 4 cores: 100 to 130 ms, without asking ahead
// 200 to 240, and 980 to 1200 with tables (_line_times._Tables).
//
//===----------------------------------------------------------------------===//

#include "Arithmetic.h"
#include "Registers.h"
#include "common/echoes.h"
#include "mrlang/Dialect/MRI/MRIOps.h"
#include "mrlang/Dialect/MRI/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/PassRegistry.h"

#include <cmath>

using namespace mlir;
using namespace mrlang::mri;
namespace echoes = mrlang::echoes;

namespace {

/// The window that spreads a voxel (Kaiser and Bessel's), in cells from its middle.
struct Window {
  static constexpr int WIDTH = echoes::WIDTH, TERMS = 10;
  double beta = M_PI * WIDTH * (1 - 1 / (2 * echoes::LONGER)) * 0.985;

  static double bessel(double x) {
    double sum = 1, term = 1;
    for (int k = 1; k < 60; ++k)
      sum += term *= x * x / 4 / k / k;
    return sum;
  }
  double at(double t) const {
    double q = 1 - 4 * t * t / WIDTH / WIDTH;
    return q > 0 ? bessel(beta * std::sqrt(q)) / bessel(beta) : 0;
  }
  /// What a line `z` turns a cell gets from the window: its transform.
  double seen(double z) const {
    double q = beta * beta - std::pow(M_PI * WIDTH * z, 2);
    double part = q > 0 ? std::sinh(std::sqrt(q)) / std::sqrt(q)
                        : std::sin(std::sqrt(-q)) / std::sqrt(-q);
    return WIDTH * part / bessel(beta);
  }

  /// The polynomial with TERMS terms through `f` at Chebyshev's places in [-1, 1].
  static SmallVector<double> fit(llvm::function_ref<double(double)> f) {
    double a[TERMS][TERMS + 1];
    for (int i = 0; i < TERMS; ++i) {
      double x = std::cos(M_PI * (i + 0.5) / TERMS), power = 1;
      for (int j = 0; j < TERMS; ++j, power *= x)
        a[i][j] = power;
      a[i][TERMS] = f(x);
    }
    for (int i = 0; i < TERMS; ++i) {
      int best = i;
      for (int j = i; j < TERMS; ++j)
        if (std::fabs(a[j][i]) > std::fabs(a[best][i]))
          best = j;
      std::swap(a[i], a[best]);
      for (int j = 0; j < TERMS; ++j)
        if (j != i)
          for (int k = TERMS; k >= i; --k)
            a[j][k] -= a[j][i] / a[i][i] * a[i][k];
    }
    SmallVector<double> terms;
    for (int j = 0; j < TERMS; ++j)
      terms.push_back(a[j][TERMS] / a[j][j]);
    return terms;
  }
};

struct Train : Registers {
  /// Phase encodes that are worked on at once.
  static constexpr int64_t TILE = 8;
  static constexpr int64_t WIDTH = echoes::WIDTH;

  EchoesKernelBufferOp op;
  Window window;
  Math m{b, b.getLoc(), b.getF32Type(), width}; // on registers
  Math d{b, b.getLoc(), b.getF64Type(), 1};     // where rounding would show

  Value nz, ny, nx, coils, shots, lines, folds, alike; // extents
  Value cells, groups, line, volume; // of a grid, registers of coils, reals of a grid
  Value even;                        // half a turn where the lines are even, or 0
  Value sign;                        // of what goes round the end of the grid
  Value image, maps, field, runs, steps, out;
  Value turns, twist, scale, ends;                // tables for all
  Value grids, spare, seen, held, phases, parts, cell; // a thread's arrays

  Train(EchoesKernelBufferOp op, OpBuilder &at, int64_t lanes)
      : Registers(op.getLoc(), at, at.getF32Type(), lanes), op(op) {}

  Value one(Value p) { return b.create<LLVM::LoadOp>(real, p, bytes()); }
  void put(Value v, Value p) { b.create<LLVM::StoreOp>(v, p, bytes()); }
  Value single(Value v) { return b.create<arith::TruncFOp>(real, v); }
  Value twice(Value v) { return b.create<arith::ExtFOp>(b.getF64Type(), v); }
  Value number(Value i, Type of) { // an index as a number
    return b.create<arith::SIToFPOp>(of, b.create<arith::IndexCastOp>(b.getI64Type(), i));
  }
  Value number(Value i) { return number(i, b.getF64Type()); }
  Value over(Value x, Value y) { return b.create<arith::DivFOp>(x, y); }
  Value below(Value x, Value y) {
    return b.create<arith::CmpIOp>(arith::CmpIPredicate::ult, x, y);
  }
  Value equal(Value x, Value y) {
    return b.create<arith::CmpIOp>(arith::CmpIPredicate::eq, x, y);
  }
  Value rem(Value x, Value y) { return b.create<arith::RemUIOp>(x, y); }
  Value div(Value x, Value y) { return b.create<arith::DivUIOp>(x, y); }
  Value size(Value v, int64_t d) { return b.create<memref::DimOp>(v, d); }
  /// The register that is `i` registers after `p`.
  Value reg(Value p, Value i) { return at(p, mul(i, width)); }
  Value reg(Value p, int64_t i) { return at(p, index(i * width)); }
  Pair both(Value p) { return {load(p), load(reg(p, 1))}; }
  void both(Pair v, Value p) {
    store(v.re, p);
    store(v.im, reg(p, 1));
  }
  /// `v` times `w`, or times its conjugate.
  Pair times(Pair v, Pair w, bool conjugate) {
    if (conjugate)
      return {fused(v.im, w.im, m.mul(v.re, w.re)),
              fused(v.im, w.re, minus(m.mul(v.re, w.im)))};
    return {fused(minus(v.im), w.im, m.mul(v.re, w.re)),
            fused(v.im, w.re, m.mul(v.re, w.im))};
  }
  Value polynomial(Value x, ArrayRef<double> terms) {
    Value sum = m.cst(terms.back());
    for (double c : llvm::reverse(terms.drop_back()))
      sum = fused(sum, x, m.cst(c));
    return sum;
  }

  /// The nearest whole number to one of double precision.
  Value nearest(Value x) {
    Value side = d.select(b.create<arith::CmpFOp>(arith::CmpFPredicate::OLT, x, d.cst(0)),
                          d.cst(-0.5), d.cst(0.5));
    Value whole = b.create<arith::FPToSIOp>(b.getI64Type(), d.add(x, side));
    return b.create<arith::SIToFPOp>(b.getF64Type(), whole);
  }
  /// The whole numbers at or below those of a register, as numbers and as integers.
  std::pair<Value, Value> floor(Value x) {
    Value i = b.create<arith::FPToSIOp>(m.integer(), x);
    Value f = b.create<arith::SIToFPOp>(wide, i);
    Value above = b.create<arith::CmpFOp>(arith::CmpFPredicate::OLT, x, f);
    return {m.select(above, m.sub(f, m.cst(1)), f),
            m.select(above, m.isub(i, m.icst(1)), i)};
  }
  /// exp(2 pi i (x y + z)): of many turns in `x y` what is left is exact.
  Pair turned(Value x, Value y, Value z) {
    Value t = fused(x, y, z);
    Value half = m.select(
        b.create<arith::CmpFOp>(arith::CmpFPredicate::OLT, t, m.cst(0)), m.cst(-0.5),
        m.cst(0.5));
    Value q = b.create<arith::FPToSIOp>(m.integer(), fused(t, m.cst(4), half));
    Value near = b.create<arith::SIToFPOp>(wide, q);
    Value left = m.add(fused(x, y, m.mul(near, m.cst(-0.25))), z);
    Value r = m.mul(left, m.cst(2 * M_PI));
    auto [sine, cosine] = m.quadrant(q, r);
    return {cosine, sine};
  }

  /// The cells of the grid for a train of `lines`, as `echoes::grid` has them.
  Value grid() {
    Value n = index(0);
    for (int size : llvm::reverse(echoes::GRIDS))
      n = b.create<arith::SelectOp>(
          b.create<arith::CmpIOp>(arith::CmpIPredicate::ule, lines,
                                  index(int64_t(size / echoes::LONGER))),
          index(size), n);
    return n;
  }

  /// Turns of the transform, and before and after it, and what lines are multiplied by.
  void prepare(bool all) {
    auto turn = [&](Value t, Value to) {
      auto [sine, cosine] = d.sincos(d.mul(t, d.cst(2 * M_PI)));
      put(single(cosine), to);
      put(single(sine), at(to, index(1)));
    };
    const Value n = number(cells);
    const Value middle = d.mul(number(sub(lines, index(1))), d.cst(0.5));
    loop(index(0), cells, 1, [&](Value k) {
      Value t = over(number(k), n);
      turn(t, at(turns, mul(k, 2)));
      Value by = d.mul(t, middle);
      turn(d.sub(by, nearest(by)), at(twist, mul(k, 2)));
    });
    const double most = 0.5 / echoes::LONGER;
    // One over what the window did is even in the line: a polynomial in its square.
    auto terms = Window::fit(
        [&](double x) { return 1 / window.seen(most * std::sqrt((x + 1) / 2)); });
    loop(index(0), lines, 1, [&](Value j) {
      Value from = d.sub(number(j), middle), z = over(from, n);
      Value x = d.mad(d.mul(z, z), d.cst(2 / (most * most)), d.cst(-1));
      Value sum = d.cst(terms.back());
      for (double c : llvm::reverse(ArrayRef(terms).drop_back()))
        sum = d.mad(sum, x, d.cst(c));
      loop(index(0), shots, 1, [&](Value h) {
        Value w = b.create<memref::LoadOp>(op.getWeights(), ValueRange{h, j});
        w = d.mul(twice(w), sum);
        put(single(all ? d.mul(w, w) : w), at(scale, add(mul(h, lines), j)));
      });
      // The first cell is not a train's first place.
      Value t = d.add(d.mul(z, d.cst(1 - WIDTH / 2.0)), d.mul(from, d.cst(-0.5)));
      if (!all)
        turn(d.sub(t, nearest(t)), at(ends, mul(j, 2)));
    });
  }

  // Where things are in a thread's arrays, in registers.
  Value gridOf(Value i, Value h, Value g) {
    return at(grids, mul(add(mul(add(mul(i, shots), h), groups), g), line));
  }
  Value heldAt(Value i, Value g, Value t) {
    return reg(held, mul(add(mul(add(mul(i, groups), g), index(TILE)), t), 2));
  }
  Value seenAt(Value c, Value t) { return reg(seen, mul(add(mul(c, TILE), t), 2)); }
  Value phaseAt(Value h, Value t) { return reg(phases, mul(add(mul(h, TILE), t), 2)); }

  /// The places a thread has at hand.
  struct Here {
    Value first, count, whole, r;
  };
  /// `body` with the masks of complex numbers and of reals, or none for all of them.
  void masked(Here here, llvm::function_ref<void(Pair, Value)> body) {
    when(here.whole, [&] { body({}, {}); },
         [&] { body(masks(here.count), lanes(here.count)); });
  }
  /// Entries of a volume before the places at hand.
  Value entry(Here here, Value z, Value y) {
    return add(mul(add(mul(z, ny), y), nx), here.first);
  }

  /// Asks for the places at hand of the phase encodes one tile after those at `p`: too
  /// far apart in memory for a processor to see them coming.
  void ahead(Value p, int64_t parts = 2) {
    Value next = at(p, mul(nx, parts * TILE));
    for (int64_t byte = 0; byte < parts * width * bytes(); byte += 64)
      b.create<LLVM::Prefetch>(at(next, index(byte / bytes())), 0, 3, 1);
  }

  /// Cells, their weights and the phases in the middle of every shot.
  void tables(Here here, Value z, Value top, Value count, bool back) {
    auto constant = [&](int64_t i) { return twice(one(at(steps, index(i)))); };
    const Value dt = d.mul(constant(0), d.cst(2)), n = number(cells);
    const Value ky = over(constant(1), number(ny)), kz = over(constant(2), number(nz));
    const Value fromZ = number(sub(z, div(nz, index(2))));
    const Value perHertz = d.mul(dt, n), perCell = m.splat(single(perHertz));
    const Value rounded = m.splat(single(d.sub(perHertz, twice(single(perHertz)))));
    const Value whole = b.create<vector::BroadcastOp>(
        m.integer(), b.create<arith::IndexCastOp>(b.getI32Type(), cells));
    const Value one_ = m.splat(single(over(d.cst(1), n)));
    SmallVector<SmallVector<double>> terms;
    for (int64_t k = 0; k <= WIDTH / 2; ++k)
      terms.push_back(
          Window::fit([&](double s) { return window.at((s + 1) / 2 - WIDTH / 2. + k); }));

    loop(index(0), count, 1, [&](Value t) {
      Value y = add(top, t), fromY = number(sub(y, div(ny, index(2))));
      Value from = at(field, entry(here, z, y));
      ahead(from, 1);
      ahead(at(back ? out : image, mul(entry(here, z, y), 2)));
      Value to = reg(parts, mul(t, WIDTH + 1));
      masked(here, [&](Pair, Value mask) { store(load(from, mask), reg(to, WIDTH)); });
      Value f = load(reg(to, WIDTH));
      Value u = d.neg(d.add(d.mul(fromY, ky), d.mul(fromZ, kz))), near = nearest(u);
      Value place = d.mul(d.add(d.sub(u, near), d.cst(0.5)), n);
      Value first = b.create<arith::FPToSIOp>(b.getI32Type(), place);
      Value rest = d.sub(place, b.create<arith::SIToFPOp>(b.getF64Type(), first));
      rest = m.splat(single(rest));
      Value e;
      auto [below, cellsOn] = floor(fused(f, perCell, rest));
      // Without the whole cells first: a product of many keeps too few digits of what
      // is left.
      e = m.add(fused(f, perCell, minus(below)), fused(f, rounded, rest));
      Value k = m.iadd(cellsOn, b.create<vector::BroadcastOp>(m.integer(), first));
      Value on = b.create<arith::SIToFPOp>(wide, k);
      auto [round, rounds] = floor(m.mul(m.add(on, m.cst(0.5)), one_));
      k = m.isub(k, m.imul(rounds, whole));
      b.create<LLVM::StoreOp>(k, reg(cell, t), bytes());

      // From cell to cell, and as much from the other side.
      Value s = fused(e, m.cst(-2), m.cst(1)), square = m.mul(s, s);
      for (int64_t k = 0; k <= WIDTH / 2; ++k) {
        SmallVector<double> evens, odds;
        for (auto [i, c] : llvm::enumerate(terms[k]))
          (i % 2 ? odds : evens).push_back(c);
        Value sum = polynomial(square, evens);
        if (2 * k + 1 == WIDTH) {
          store(sum, reg(to, k));
          continue;
        }
        Value odd = m.mul(polynomial(square, odds), s);
        store(m.add(sum, odd), reg(to, k));
        store(m.sub(sum, odd), reg(to, WIDTH - 1 - k));
      }
      Value more = m.mul(round, m.splat(single(even)));
      loop(index(0), shots, 1, [&](Value h) {
        auto given = [&](int64_t c) { return one(at(runs, add(mul(h, 3), index(c)))); };
        auto half = [&](Value from, int64_t c, Value n) {
          return over(d.mul(d.mul(from, twice(given(c))), d.cst(0.5)), number(n));
        };
        Value turn = d.neg(d.add(half(fromY, 1, ny), half(fromZ, 2, nz)));
        turn = d.add(turn, d.mul(near, even));
        turn = d.sub(turn, nearest(turn));
        both(turned(f, m.splat(given(0)), m.add(m.splat(single(turn)), more)),
             phaseAt(h, t));
      });
    });
  }

  /// `body(z, first phase encode, how many)` for all that falls on each other.
  void tiles(Here here, bool back,
             llvm::function_ref<void(Value, Value, Value)> body) {
    loop(index(0), folds, 1, [&](Value q) {
      Value z = add(mul(q, alike), here.r);
      loop(index(0), ny, TILE, [&](Value top) {
        Value count = least(index(TILE), sub(ny, top));
        tables(here, z, top, count, back);
        body(z, top, count);
      });
    });
  }

  /// Registers along the places become registers along the coils, or the other way.
  void transpose(Value count, bool toCoils) {
    loop(index(0), groups, 1, [&](Value g) {
      loop(index(0), count, 1, [&](Value t) {
        for (int64_t part : {0, 1}) {
          auto where = [&](bool byCoil, int64_t i) {
            Value p = byCoil ? seenAt(add(mul(g, width), index(i)), t)
                             : heldAt(index(i), g, t);
            return reg(p, part);
          };
          SmallVector<Value> v;
          for (int64_t i = 0; i < width; ++i)
            v.push_back(load(where(toCoils, i)));
          SmallVector<int64_t> low, high;
          for (int64_t i = 0; i < width / 2; ++i) {
            low.append({i, i + width});
            high.append({i + width / 2, i + width / 2 + width});
          }
          for (int64_t done = 1; done < width; done *= 2) {
            SmallVector<Value> next;
            for (int64_t i = 0; i < width / 2; ++i)
              for (ArrayRef<int64_t> which : {ArrayRef(low), ArrayRef(high)})
                next.push_back(b.create<vector::ShuffleOp>(v[i], v[i + width / 2], which));
            v = next;
          }
          for (int64_t i = 0; i < width; ++i)
            store(v[i], where(!toCoils, i));
        }
      });
    });
  }

  Pair spreadPair(Value p) { return {spread(p), spread(at(p, index(1)))}; }
  /// The phase of place `i`, the same for all coils.
  Pair phase(Value h, Value t, Value i) {
    Value p = at(phaseAt(h, t), i);
    return {spread(p), spread(reg(p, 1))};
  }
  /// The first cell of a voxel in the grid `p`.
  Value cellOf(Value p, Value t, Value i) {
    Value k = b.create<LLVM::LoadOp>(b.getI32Type(), at(reg(cell, t), i), bytes());
    return at(p, mul(b.create<arith::IndexCastOp>(b.getIndexType(), k), 2 * width));
  }
  Value part(Value t, int64_t k, Value i) {
    return spread(at(reg(parts, add(mul(t, WIDTH + 1), index(k))), i));
  }

  void toGrids(Here here) {
    tiles(here, false, [&](Value z, Value top, Value count) {
      loop(index(0), coils, 1, [&](Value c) {
        loop(index(0), count, 1, [&](Value t) {
          Value at_ = entry(here, z, add(top, t));
          Value map = at(maps, mul(add(mul(c, volume), at_), 2));
          ahead(map);
          masked(here, [&](Pair mask, Value) {
            Pair x = load(at(image, mul(at_, 2)), mask);
            Pair w = load(map, mask);
            both(times(x, w, false), seenAt(c, t));
          });
        });
      });
      transpose(count, true);
      loop(index(0), here.count, 1, [&](Value i) {
        loop(index(0), groups, 1, [&](Value g) {
          loop(index(0), shots, 1, [&](Value h) {
            Value p = gridOf(i, h, g);
            loop(index(0), count, 1, [&](Value t) {
              Pair v = times(both(heldAt(i, g, t)), phase(h, t, i), false);
              Value to = cellOf(p, t, i);
              for (int64_t k = 0; k < WIDTH; ++k) {
                Value w = part(t, k, i), next = reg(to, 2 * k);
                Pair had = both(next);
                both({fused(w, v.re, had.re), fused(w, v.im, had.im)}, next);
              }
            });
          });
        });
      });
    });
  }

  void fromGrids(Here here) {
    tiles(here, true, [&](Value z, Value top, Value count) {
      loop(index(0), here.count, 1, [&](Value i) {
        loop(index(0), groups, 1, [&](Value g) {
          loop(index(0), count, 1, [&](Value t) {
            auto all = sum(index(0), shots, {zero(), zero()}, [&](Value h, ValueRange so) {
              Value from = cellOf(gridOf(i, h, g), t, i);
              Pair v;
              for (int64_t k = 0; k < WIDTH; ++k) {
                Value w = part(t, k, i);
                Pair x = both(reg(from, 2 * k));
                v = k ? Pair{fused(w, x.re, v.re), fused(w, x.im, v.im)}
                      : Pair{m.mul(w, x.re), m.mul(w, x.im)};
              }
              v = times(v, phase(h, t, i), true);
              return SmallVector<Value>{m.add(so[0], v.re), m.add(so[1], v.im)};
            });
            both({all[0], all[1]}, heldAt(i, g, t));
          });
        });
      });
      transpose(count, false);
      loop(index(0), count, 1, [&](Value t) {
        Value at_ = entry(here, z, add(top, t));
        masked(here, [&](Pair mask, Value) {
          auto all = sum(index(0), coils, {zero(), zero()}, [&](Value c, ValueRange so) {
            Value map = at(maps, mul(add(mul(c, volume), at_), 2));
            ahead(map);
            Pair w = load(map, mask);
            Pair v = times(both(seenAt(c, t)), w, true);
            return SmallVector<Value>{m.add(so[0], v.re), m.add(so[1], v.im)};
          });
          store(Pair{all[0], all[1]}, at(out, mul(at_, 2)), mask);
        });
      });
    });
  }

  /// One step of the transform: sums of `radix` numbers `n / radix` apart, of which
  /// `s` at a time are alike.
  void step(int64_t radix, Value n, Value s, Value from, Value to, bool ahead) {
    Value apart = div(n, index(radix));
    loop(index(0), apart, 1, [&](Value q) {
      SmallVector<Pair> w(1);
      for (int64_t p = 1; p < radix; ++p)
        w.push_back(spreadPair(at(turns, mul(mul(q, s), 2 * p))));
      loop(index(0), s, 1, [&](Value k) {
        SmallVector<Pair> x;
        for (int64_t p = 0; p < radix; ++p)
          x.push_back(both(
              reg(from, mul(add(k, mul(s, add(q, mul(apart, p)))), 2))));
        auto plus = [&](Pair p, Pair q) {
          return Pair{m.add(p.re, q.re), m.add(p.im, q.im)};
        };
        auto less = [&](Pair p, Pair q) {
          return Pair{m.sub(p.re, q.re), m.sub(p.im, q.im)};
        };
        // Times i on the way to the lines, and -i on the way back.
        auto quarter = [&](Pair p) {
          return ahead ? Pair{minus(p.im), p.re} : Pair{p.im, minus(p.re)};
        };
        auto write = [&](int64_t p, Pair v) {
          both(p ? times(v, w[p], !ahead) : v,
               reg(to, mul(add(k, mul(s, add(mul(q, radix), index(p)))), 2)));
        };
        if (radix == 4) {
          Pair a = plus(x[0], x[2]), c = less(x[0], x[2]);
          Pair e = plus(x[1], x[3]), f = quarter(less(x[1], x[3]));
          write(0, plus(a, e)), write(1, plus(c, f));
          write(2, less(a, e)), write(3, less(c, f));
        } else if (radix == 3) {
          Pair e = plus(x[1], x[2]), f = quarter(less(x[1], x[2]));
          Value side = m.cst(std::sqrt(0.75)), half = m.cst(-0.5);
          f = {m.mul(f.re, side), m.mul(f.im, side)};
          Pair a{fused(e.re, half, x[0].re), fused(e.im, half, x[0].im)};
          write(0, plus(x[0], e)), write(1, plus(a, f)), write(2, less(a, f));
        } else {
          write(0, plus(x[0], x[1])), write(1, less(x[0], x[1]));
        }
      });
    });
  }
  /// The transform of a grid; it ends up in one of the two arrays.
  Value transform(Value from, Value other, bool ahead) {
    Type i = b.getIndexType(), p = from.getType();
    auto made = b.create<scf::WhileOp>(
        TypeRange{i, i, p, p}, ValueRange{cells, index(1), from, other},
        [&](OpBuilder &in, Location, ValueRange v) {
          inside(in, [&] {
            Value more = b.create<arith::CmpIOp>(arith::CmpIPredicate::ugt, v[0], index(1));
            b.create<scf::ConditionOp>(more, v);
          });
        },
        [&](OpBuilder &in, Location, ValueRange v) {
          inside(in, [&] {
            auto by = [&](int64_t r) { return equal(rem(v[0], index(r)), index(0)); };
            auto go = [&](int64_t r) { step(r, v[0], v[1], v[2], v[3], ahead); };
            Value four = by(4), three = by(3);
            when(four, [&] { go(4); },
                 [&] { when(three, [&] { go(3); }, [&] { go(2); }); });
            Value r = m.select(four, index(4), m.select(three, index(3), index(2)));
            b.create<scf::YieldOp>(ValueRange{div(v[0], r), mul(v[1], r), v[3], v[2]});
          });
        });
    return made.getResult(2);
  }

  /// The address of a sample of coil `c` in the samples `p`.
  Value sample(Value p, Here here, Value c, Value h, Value j, Value i) {
    Value n = add(mul(c, alike), here.r);
    n = add(mul(n, shots), h);
    n = add(mul(add(mul(n, lines), j), nx), add(here.first, i));
    return at(p, mul(n, 2));
  }
  /// `body(coil's lane, address in the grid's line j, address of the sample)`.
  void samples(Value all, Value p, Here here, Value h, Value g, Value i,
               llvm::function_ref<void(Value, Value, Value)> body) {
    loop(index(0), lines, 1, [&](Value j) {
      Value first = mul(g, width);
      loop(index(0), least(index(width), sub(coils, first)), 1, [&](Value c) {
        body(j, at(reg(p, mul(j, 2)), c), sample(all, here, add(first, c), h, j, i));
      });
    });
  }
  std::pair<Value, Value> turnedOnce(Value re, Value im, Value by, bool conjugate) {
    Math s{b, b.getLoc(), b.getF32Type(), 1};
    Value c = one(by), t = one(at(by, index(1)));
    if (conjugate)
      t = s.neg(t);
    return {s.sub(s.mul(re, c), s.mul(im, t)), s.mad(re, t, s.mul(im, c))};
  }

  void transforms(Here here, bool there, bool back) {
    auto clear = [&](Value p, Value from, Value to) {
      loop(from, to, 1, [&](Value k) { both({zero(), zero()}, reg(p, mul(k, 2))); });
    };
    const Value end = index(WIDTH);
    loop(index(0), here.count, 1, [&](Value i) {
      loop(index(0), shots, 1, [&](Value h) {
        loop(index(0), groups, 1, [&](Value g) {
          Value p = gridOf(i, h, g), tail = at(p, mul(cells, 2 * width));
          Value by = at(scale, mul(h, lines)), seen = spare;
          // Before and after the transform the grid is turned: its lines are counted
          // from the middle of the train.
          auto turn = [&](Value from, bool ahead) {
            loop(index(0), cells, 1, [&](Value k) {
              Value at_ = mul(k, 2);
              both(times(both(reg(from, at_)), spreadPair(at(twist, at_)), ahead),
                   reg(p, at_));
            });
          };
          if (there) {
            loop(index(0), mul(end, 2), 1, [&](Value k) {
              store(fused(load(reg(tail, k)), sign, load(reg(p, k))), reg(p, k));
            });
            turn(p, true);
            seen = transform(p, spare, true);
          }
          if (there && back) {
            loop(index(0), lines, 1, [&](Value j) {
              Value w = spread(at(by, j)), to = reg(seen, mul(j, 2));
              Pair v = both(to);
              both({m.mul(v.re, w), m.mul(v.im, w)}, to);
            });
            clear(seen, lines, cells);
          } else if (there) {
            samples(out, seen, here, h, g, i, [&](Value j, Value from, Value to) {
              Math s{b, b.getLoc(), b.getF32Type(), 1};
              auto [re, im] = turnedOnce(one(from), one(reg(from, 1)),
                                         at(ends, mul(j, 2)), false);
              Value w = one(at(by, j));
              put(s.mul(re, w), to);
              put(s.mul(im, w), at(to, index(1)));
            });
          } else {
            clear(seen, index(0), cells);
            samples(image, seen, here, h, g, i, [&](Value j, Value to, Value from) {
              Math s{b, b.getLoc(), b.getF32Type(), 1};
              auto [re, im] = turnedOnce(one(from), one(at(from, index(1))),
                                         at(ends, mul(j, 2)), true);
              Value w = one(at(by, j));
              put(s.mul(re, w), to);
              put(s.mul(im, w), reg(to, 1));
            });
          }
          if (back) {
            Value other = there ? Value(m.select(b.create<LLVM::ICmpOp>(
                                                     LLVM::ICmpPredicate::eq, seen, p),
                                                 spare, p))
                                : p;
            turn(transform(seen, other, false), false);
            loop(index(0), mul(end, 2), 1, [&](Value k) {
              store(m.mul(load(reg(p, k)), sign), reg(tail, k));
            });
          }
        });
      });
    });
  }

  /// Room for as many reals as each of `sizes` says, in one array.
  Value room(ArrayRef<std::pair<Value *, Value>> sizes) {
    Value all = index(0);
    SmallVector<Value> first;
    for (auto [_, n] : sizes) {
      first.push_back(all);
      all = add(all, mul(up(n, width), width));
    }
    Value made = b.create<memref::AllocOp>(MemRefType::get({ShapedType::kDynamic}, real),
                                           ValueRange{all}, b.getI64IntegerAttr(64));
    Value p = pointer(made);
    for (auto [i, one] : llvm::enumerate(sizes))
      *one.first = at(p, first[i]);
    return made;
  }

  void run() {
    const bool there = cast<MemRefType>(op.getInput().getType()).getRank() == 3;
    const bool back = cast<MemRefType>(op.getInto().getType()).getRank() == 3;
    nz = size(op.getField(), 0), ny = size(op.getField(), 1), nx = size(op.getField(), 2);
    coils = size(op.getMaps(), 0), shots = size(op.getRuns(), 0);
    lines = size(op.getWeights(), 1), folds = op.getFolds(), alike = div(nz, folds);
    volume = mul(mul(nz, ny), nx), groups = up(coils, width), cells = grid();
    line = mul(add(cells, index(WIDTH)), 2 * width);
    Value odd = equal(rem(lines, index(2)), index(1));
    even = d.select(odd, d.cst(0), d.cst(0.5));
    sign = m.select(odd, m.cst(1), m.cst(-1));
    image = pointer(op.getInput()), maps = pointer(op.getMaps());
    field = pointer(op.getField()), runs = pointer(op.getRuns());
    steps = pointer(op.getSteps()), out = pointer(op.getInto());
    Value shared = room({{&turns, mul(cells, 2)},
                         {&twist, mul(cells, 2)},
                         {&scale, mul(shots, lines)},
                         {&ends, mul(lines, 2)}});
    prepare(there && back);

    const Value places = index(width), tile = index(TILE), padded = mul(groups, width);
    const Value blocks = up(nx, width);
    threads(mul(alike, blocks), [&](Value block) {
      Value first = mul(rem(block, blocks), width);
      Value count = least(places, sub(nx, first));
      Here here{first, count, equal(count, places), div(block, blocks)};
      Value of = mul(mul(tile, 2), width), own = mul(mul(mul(places, shots), groups), line);
      Value made = room({{&grids, own},
                         {&spare, line},
                         {&seen, mul(padded, of)},
                         {&held, mul(padded, of)},
                         {&phases, mul(shots, of)},
                         {&parts, mul(tile, (WIDTH + 1) * width)},
                         {&cell, mul(tile, width)}});
      auto clear = [&](Value p, Value n) {
        loop(index(0), n, width, [&](Value i) { store(zero(), at(p, i)); });
      };
      if (there) {
        clear(grids, own);
        clear(seen, mul(padded, of)); // the lanes that no coil has
        toGrids(here);
      }
      transforms(here, there, back);
      if (back)
        fromGrids(here);
      b.create<memref::DeallocOp>(made);
    });
    b.create<memref::DeallocOp>(shared);
  }
};

struct LowerTrainsPass : PassWrapper<LowerTrainsPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerTrainsPass)
  LowerTrainsPass() = default;
  LowerTrainsPass(const LowerTrainsPass &other) : PassWrapper(other) {}
  Option<int64_t> lanes{*this, "lanes",
                        llvm::cl::desc("Reals in a register of the processor"),
                        llvm::cl::init(4)};
  StringRef getArgument() const final { return "mri-lower-trains"; }
  StringRef getDescription() const final {
    return "Write echo trains with a field map as transforms along them, on a processor";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, LLVM::LLVMDialect, math::MathDialect,
                    memref::MemRefDialect, scf::SCFDialect, vector::VectorDialect>();
  }
  void runOnOperation() override {
    SmallVector<EchoesKernelBufferOp> found;
    getOperation().walk([&](EchoesKernelBufferOp op) { found.push_back(op); });
    for (EchoesKernelBufferOp op : found) {
      bool plain = !op.getPairs();
      for (Value v : op->getOperands())
        if (auto type = dyn_cast<MemRefType>(v.getType())) {
          Type of = type.getElementType();
          if (auto pair = dyn_cast<ComplexType>(of))
            of = pair.getElementType();
          plain &= type.getLayout().isIdentity() && of.isF32();
        }
      if (!plain) {
        op.emitError("a processor takes echo trains of whole arrays in single precision, "
                     "and images as they are");
        return signalPassFailure();
      }
      OpBuilder at(op);
      Train(op, at, lanes).run();
      op.erase();
    }
  }
};

} // namespace

void mrlang::mri::registerTrainsPasses() { PassRegistration<LowerTrainsPass>(); }
