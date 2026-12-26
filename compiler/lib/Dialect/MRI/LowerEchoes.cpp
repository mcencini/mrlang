//===- LowerEchoes.cpp - echo trains with a field map, on a card ----------===//
//
// `C^H E^H E C` for coil maps `C` and `mri.echoes` `E` in one launch, and in the same
// way `E C` and `C^H E^H`, which start or end at the samples.  As matrices,
// one for every place along the readout, `E` is larger than the image by the number of
// lines, and reading it takes longer than all there is to compute.  Here it is never
// written down:
//
//   - The phase goes on evenly from line to line of a run, so that a thread turns it
//     as it sums, from the field map at every voxel.
//   - It turns from the middle of the run: with g = x exp(i centre) the lines d + 1/2
//     steps before and after it are sums of the same four products,
//     re(g) cos, im(g) sin, re(g) sin and im(g) cos.  Half the multiplications.
//   - A thread has a run for a few coils, and keeps its sums in registers, from the
//     image to the lines and, once weighted, on the way back to the image.
//   - The phases are the same for all coils: a block makes them once, in shared memory.
//   - A block has some neighbouring places along the readout, all runs and as many
//     coils as fit.  A processor holds two blocks at 80 registers a thread: 32 x 432 x
//     496 and 12 coils on an A40, ms with 3 coils a thread and 80 registers 8.8, 4 and
//     96 9.9, 6 and 157 9.6, and before the phases were shared, 4 and 122 15.2.
//     It copies tiles of the image times the maps into shared memory,
//     all threads wait for the card's memory together, and it adds up there what the
//     threads give for the image.
//   - An image that is real but for a known phase comes and goes as one number a voxel
//     (`mri.pairs`): the phase is a factor as the tiles are copied, and as they are
//     added up.
//
//===----------------------------------------------------------------------===//

#include "Arithmetic.h"
#include "mrlang/Dialect/MRI/MRIOps.h"
#include "mrlang/Dialect/MRI/Passes.h"

#include "mlir/Dialect/Complex/IR/Complex.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "mlir/Pass/PassRegistry.h"

#include <cmath>

using namespace mlir;
using namespace mrlang::mri;

namespace {

struct Pair {
  Value re, im;
};

struct Echoes {
  /// Phase encodes that a block copies at once, and of those it adds up at once.
  static constexpr int64_t TILE = 16, PART = 8;
  /// Threads a block may have: a card has 128 registers for each of so many.
  static constexpr int64_t MOST = 512;
  /// Bytes of shared memory a block may have on any card.
  static constexpr int64_t ROOM = 48 << 10;

  ImplicitLocOpBuilder b;
  EchoesKernelBufferOp op;
  int64_t kept, places, half; // coils of a thread, places of a block, half a run
  int64_t registers;          // of a thread at most, 0: the driver's choice
  Math m{b, b.getLoc(), b.getF32Type(), 1};

  Value index(int64_t n) { return b.create<arith::ConstantIndexOp>(n); }
  Value add(Value x, Value y) { return b.create<arith::AddIOp>(x, y); }
  Value sub(Value x, Value y) { return b.create<arith::SubIOp>(x, y); }
  Value mul(Value x, Value y) { return b.create<arith::MulIOp>(x, y); }
  Value mul(Value x, int64_t y) { return mul(x, index(y)); }
  Value div(Value x, Value y) { return b.create<arith::DivUIOp>(x, y); }
  Value rem(Value x, Value y) { return b.create<arith::RemUIOp>(x, y); }
  Value up(Value x, int64_t y) { return div(add(x, index(y - 1)), index(y)); }
  Value up(Value x, Value y) { return div(add(x, sub(y, index(1))), y); }
  Value least(Value x, Value y) { return b.create<arith::MinUIOp>(x, y); }
  Value most(Value x, Value y) { return b.create<arith::MaxUIOp>(x, y); }
  Value below(Value x, Value y) {
    return b.create<arith::CmpIOp>(arith::CmpIPredicate::ult, x, y);
  }
  Value both(Value x, Value y) { return b.create<arith::AndIOp>(x, y); }
  /// A number for the sums of phases, from an index less an offset.
  Value real(Value x) {
    return b.create<arith::SIToFPOp>(b.getF32Type(),
                                     b.create<arith::IndexCastOp>(b.getI32Type(), x));
  }

  using Body = llvm::function_ref<SmallVector<Value>(Value, ValueRange)>;
  SmallVector<Value> loop(Value from, Value to, Value step, ValueRange start, Body body) {
    auto made = b.create<scf::ForOp>(from, to, step, start);
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(made.getBody());
    SmallVector<Value> next = body(made.getInductionVar(), made.getRegionIterArgs());
    if (!start.empty())
      b.create<scf::YieldOp>(next);
    return llvm::to_vector(ValueRange(made.getResults()));
  }
  void loop(Value from, Value to, Value step, llvm::function_ref<void(Value)> body) {
    loop(from, to, step, ValueRange(), [&](Value i, ValueRange) {
      body(i);
      return SmallVector<Value>();
    });
  }

  Pair parts(Value v) {
    return {b.create<complex::ReOp>(v), b.create<complex::ImOp>(v)};
  }
  Pair product(Pair x, Pair y) {
    return {m.sub(m.mul(x.re, y.re), m.mul(x.im, y.im)),
            m.mad(x.re, y.im, m.mul(x.im, y.re))};
  }
  Pair turned(Value turns) {
    auto [sine, cosine] = m.sincos(m.mul(turns, m.cst(2 * M_PI)));
    return {cosine, sine};
  }
  /// `y k / n` without its whole turns.  `y k` is exact, and so is what is left of it.
  Value turns(Value y, Value k, Value n, Value one) {
    Value v = m.mul(y, k), near = m.mul(v, one);
    Value side = m.select(b.create<arith::CmpFOp>(arith::CmpFPredicate::OLT, near,
                                                  m.cst(0)),
                          m.cst(-0.5), m.cst(0.5));
    Value whole = b.create<arith::FPToSIOp>(b.getI32Type(), m.add(near, side));
    whole = b.create<arith::SIToFPOp>(b.getF32Type(), whole);
    return m.mul(m.sub(v, m.mul(whole, n)), one);
  }

  /// Shared memory of the size that the launch asks for: pairs from `from` on.
  Value view(Value room, Type of, Value from, Value count) {
    auto space = gpu::AddressSpaceAttr::get(b.getContext(), gpu::AddressSpace::Workgroup);
    auto type = MemRefType::get({ShapedType::kDynamic}, of, MemRefLayoutAttrInterface{},
                                space);
    return b.create<memref::ViewOp>(type, room, from, ValueRange{count});
  }
  Pair pair(Value table, Value at) {
    Value v = b.create<memref::LoadOp>(table, at);
    return {b.create<vector::ExtractOp>(v, 0), b.create<vector::ExtractOp>(v, 1)};
  }
  void put(Pair x, Value table, Value at) {
    auto type = VectorType::get({2}, b.getF32Type());
    Value v = b.create<arith::ConstantOp>(b.getZeroAttr(type));
    v = b.create<vector::InsertOp>(x.re, v, 0);
    b.create<memref::StoreOp>(b.create<vector::InsertOp>(x.im, v, 1), table, at);
  }

  void run() {
    const Value image = op.getInput(), maps = op.getMaps(), out = op.getInto();
    // Samples are (coil, partition that is left, run, line of the run, place).
    const bool there_ = cast<MemRefType>(image.getType()).getRank() == 3;
    const bool back = cast<MemRefType>(out.getType()).getRank() == 3;
    const Value folds = op.getFolds(), zero = index(0), one = index(1);
    auto size = [&](Value v, int64_t d) -> Value { return b.create<memref::DimOp>(v, d); };
    const Value whole = op.getField();
    const Value nz = size(whole, 0), ny = size(whole, 1), nx = size(whole, 2);
    const Value coils = size(maps, 0), many = size(op.getRuns(), 0);
    const Value alike = div(nz, folds);
    auto number = [&](Value table, ValueRange at) -> Value {
      return b.create<memref::LoadOp>(table, at);
    };
    // Shared memory: the data (phase encode, coil, place), what the threads give
    // (phase encode, thread, place), both in pairs, and the field (phase encode, place).
    // And the phases (run, phase encode, place), behind all runs' the steps.  In pairs a
    // place there is room for `pairs`, of which a run for some coils takes PART, some
    // coils' data TILE each, and the phases TILE a run, with the steps and the field.
    const int64_t pairs = ROOM / 8 / places - TILE - TILE / 2;
    // The runs that fit with one group of coils are a launch, or all of them do: 29 runs
    // of 8 lines with 3 coils and 8 places.  A longer train takes several launches.
    const int64_t fit = std::min((pairs - kept * TILE) / (TILE + PART), MOST / places);
    const Value runs = up(many, up(many, fit));
    // And as many coils as there are threads and room for.
    Value groups = least(up(coils, kept), most(div(index(MOST / places), runs), one));
    groups = least(groups, div(sub(index(pairs), mul(runs, TILE)),
                               add(mul(runs, PART), index(kept * TILE))));
    // The runtime takes a block with one row of threads for a kernel of another kind.
    groups = b.create<arith::SelectOp>(below(one, runs), groups, most(groups, index(2)));
    const Value together = mul(groups, kept), units = mul(groups, runs);
    const Value threads = mul(units, places);
    const Value held = mul(together, TILE * places), given = mul(units, PART * places);
    const Value angles = mul(add(runs, one), TILE * places);
    const Value there = mul(held, 8), further = add(there, mul(given, 8));
    const Value then = add(further, mul(angles, 8));
    const Value bytes = add(then, index(4 * TILE * places));

    // Beyond an end the last entry is read again and zeros taken: no branch, which
    // would wait for the entry.
    auto inside = [&](Value i, Value end) { return least(i, sub(end, one)); };
    loop(zero, many, runs, [&](Value begin) {
      loop(zero, coils, together, [&](Value first) {
      auto launch = b.create<gpu::LaunchOp>(
          up(nx, places), alike, one, index(places), units, one,
          b.create<arith::IndexCastOp>(b.getI32Type(), bytes));
      OpBuilder::InsertionGuard guard(b);
      b.setInsertionPointToStart(&launch.getBody().front());
      const Value x = launch.getThreadIds().x, u = launch.getThreadIds().y;
      const Value me = add(mul(u, places), x);
      const Value left = mul(launch.getBlockIds().x, places), r = launch.getBlockIds().y;
      // Among the runs of the launch and among all; the last launch may have fewer.
      const Value here = rem(u, runs), mine = mul(div(u, runs), kept);
      const Value which = inside(add(begin, here), many), is = below(add(begin, here), many);
      auto space = gpu::AddressSpaceAttr::get(b.getContext(),
                                              gpu::AddressSpace::Workgroup);
      Value room = b.create<gpu::DynamicSharedMemoryOp>(
          MemRefType::get({ShapedType::kDynamic}, b.getI8Type(),
                          MemRefLayoutAttrInterface{}, space));
      auto two = VectorType::get({2}, b.getF32Type());
      const Value data = view(room, two, zero, held);
      const Value gives = view(room, two, there, given);
      const Value phase = view(room, two, further, angles);
      const Value field = view(room, b.getF32Type(), then, index(TILE * places));

      auto constant = [&](Value table, int64_t i) { return number(table, index(i)); };
      const Value dt = constant(op.getSteps(), 0), dy = constant(op.getSteps(), 1),
                  dz = constant(op.getSteps(), 2);
      const Value n = real(mul(ny, 2)), o = real(mul(nz, 2));
      const Value byN = b.create<arith::DivFOp>(m.cst(1), n);
      const Value byO = b.create<arith::DivFOp>(m.cst(1), o);

      const Value scale = op.getScale(), even = index(2);
      auto voxel = [&](Value z, Value y, Value x) -> Pair {
        if (!op.getPairs())
          return parts(number(image, {z, y, x}));
        Pair v = parts(number(image, {z, y, div(x, even)}));
        Value first = b.create<arith::CmpIOp>(arith::CmpIPredicate::eq, rem(x, even), zero);
        Value real = m.select(first, v.re, v.im);
        if (!scale)
          return {real, m.cst(0)};
        Pair s = parts(number(scale, {z, y, x}));
        return {m.mul(s.re, real), m.mul(s.im, real)};
      };
      auto tile = [&](Value z, Value top, bool to) {
        loop(me, held, threads, [&](Value i) {
          Value at = add(left, rem(i, index(places))), j = div(i, index(places));
          Value c = add(first, rem(j, together)), y = add(top, div(j, together));
          Value good = both(both(below(at, nx), below(y, ny)), below(c, coils));
          Value ay = inside(y, ny), ax = inside(at, nx);
          Pair v = parts(number(maps, {inside(c, coils), z, ay, ax}));
          if (to)
            v = product(v, voxel(z, ay, ax));
          put({m.select(good, v.re, m.cst(0)), m.select(good, v.im, m.cst(0))}, data, i);
        });
        loop(me, index(TILE * places), threads, [&](Value i) {
          Value at = add(left, rem(i, index(places))), y = add(top, div(i, index(places)));
          Value f = number(op.getField(), {z, inside(y, ny), inside(at, nx)});
          b.create<memref::StoreOp>(f, field, i);
        });
        auto wait = b.create<gpu::BarrierOp>();
        if (registers)
          wait->setAttr("mri.registers", b.getI32IntegerAttr(registers));
        // The phase in the middle of every run, and half of that from line to line.  The
        // threads of all coils need the same ones: each makes a few for all.
        loop(me, angles, threads, [&](Value i) {
          Value j = div(i, index(places)), t = rem(j, index(TILE));
          Value k = div(j, index(TILE)), y = add(top, t);
          Value f = number(field, rem(i, index(TILE * places)));
          Value run = below(k, runs), of_ = inside(add(begin, k), many);
          auto either = [&](int64_t c, Value step) {
            return m.select(run, number(op.getRuns(), {of_, index(c)}), step);
          };
          Value fromY = real(sub(y, div(ny, index(2))));
          Value fromZ = real(sub(z, div(nz, index(2))));
          Value of = m.mul(f, either(0, dt));
          of = m.sub(of, turns(fromY, either(1, dy), n, byN));
          put(turned(m.sub(of, turns(fromZ, either(2, dz), o, byO))), phase, i);
        });
        b.create<gpu::BarrierOp>();
      };
      auto phases = [&](Value t) -> std::pair<Pair, Pair> {
        auto at = [&](Value run) {
          return pair(phase, add(mul(add(mul(run, TILE), t), places), x));
        };
        return {at(here), at(runs)};
      };
      auto held_ = [&](Value t, int64_t k) {
        return pair(data, add(mul(add(mul(t, together), add(mine, index(k))), places), x));
      };
      auto s = [&](int64_t k, int64_t d, int64_t i) { return 4 * (k * half + d) + i; };

      // To the lines.
      SmallVector<Value> sums(4 * kept * half, m.cst(0));
      if (there_)
        sums = loop(zero, folds, one, sums, [&](Value q, ValueRange so) {
        Value z = add(mul(q, alike), r);
        return loop(zero, ny, index(TILE), so, [&](Value top, ValueRange so) {
          tile(z, top, true);
          auto got = loop(zero, index(TILE), one, so, [&](Value t, ValueRange so) {
            auto [centre, h] = phases(t);
            Pair step = product(h, h);
            SmallVector<Pair> g;
            for (int64_t k = 0; k < kept; ++k)
              g.push_back(product(held_(t, k), centre));
            SmallVector<Value> next(so);
            for (int64_t d = 0; d < half; ++d) {
              for (int64_t k = 0; k < kept; ++k) {
                Value *v = &next[s(k, d, 0)];
                v[0] = m.mad(g[k].re, h.re, v[0]);
                v[1] = m.mad(g[k].im, h.im, v[1]);
                v[2] = m.mad(g[k].re, h.im, v[2]);
                v[3] = m.mad(g[k].im, h.re, v[3]);
              }
              if (d + 1 < half)
                h = product(h, step);
            }
            return next;
          });
          b.create<gpu::BarrierOp>();
          return got;
        });
      });
      // A line after the middle and the one before it, weighted; their sum and their
      // difference are what the way back needs.
      const Value at = add(left, x);
      for (int64_t d = 0; d < half; ++d) {
        auto weight = [&](int64_t i) {
          Value w = number(op.getWeights(), {which, index(i)});
          w = m.select(is, w, m.cst(0));
          return there_ && back ? m.mul(w, w) : w;
        };
        Value after = weight(half + d), before = weight(half - 1 - d);
        auto times = [&](Value w, Value re, Value im) {
          return Pair{m.mul(w, re), m.mul(w, im)};
        };
        for (int64_t k = 0; k < kept; ++k) {
          Value *v = &sums[s(k, d, 0)];
          Value c = add(add(first, mine), index(k));
          Value good = both(both(below(c, coils), is), below(at, nx));
          auto place = [&](Value c, int64_t line, Value at) {
            return SmallVector<Value>{c, r, which, index(line), at};
          };
          auto read = [&](int64_t line) {
            Pair v = parts(number(image, place(inside(c, coils), line, inside(at, nx))));
            return Pair{m.select(good, v.re, m.cst(0)), m.select(good, v.im, m.cst(0))};
          };
          Pair p, q;
          if (there_) {
            p = {m.sub(v[0], v[1]), m.add(v[2], v[3])};
            q = {m.add(v[0], v[1]), m.sub(v[3], v[2])};
          } else {
            p = read(half + d), q = read(half - 1 - d);
          }
          p = times(after, p.re, p.im), q = times(before, q.re, q.im);
          if (!back) {
            auto only = b.create<scf::IfOp>(good, false);
            OpBuilder::InsertionGuard guard(b);
            b.setInsertionPointToStart(only.thenBlock());
            Type elem = cast<MemRefType>(out.getType()).getElementType();
            auto write = [&](Pair v, int64_t line) {
              Value both = b.create<complex::CreateOp>(elem, v.re, v.im);
              b.create<memref::StoreOp>(both, out, place(c, line, at));
            };
            write(p, half + d), write(q, half - 1 - d);
          }
          v[0] = m.add(p.re, q.re), v[1] = m.add(p.im, q.im);
          v[2] = m.sub(p.im, q.im), v[3] = m.sub(p.re, q.re);
        }
      }
      // And back.
      if (back)
        loop(zero, folds, one, [&](Value q) {
        Value z = add(mul(q, alike), r);
        loop(zero, ny, index(TILE), [&](Value top) {
          tile(z, top, false);
          loop(zero, index(TILE), index(PART), [&](Value some) {
            loop(zero, index(PART), one, [&](Value p) {
              Value t = add(some, p);
              auto [centre, h] = phases(t);
              Pair step = product(h, h);
              SmallVector<Pair> g(kept, Pair{m.cst(0), m.cst(0)});
              for (int64_t d = 0; d < half; ++d) {
                for (int64_t k = 0; k < kept; ++k) {
                  Value *v = &sums[s(k, d, 0)];
                  g[k].re = m.mad(v[0], h.re, m.mad(v[2], h.im, g[k].re));
                  g[k].im = m.sub(m.mad(v[1], h.re, g[k].im), m.mul(v[3], h.im));
                }
                if (d + 1 < half)
                  h = product(h, step);
              }
              Pair all{m.cst(0), m.cst(0)};
              for (int64_t k = 0; k < kept; ++k) {
                Pair c = held_(t, k);
                all.re = m.mad(c.re, g[k].re, m.mad(c.im, g[k].im, all.re));
                all.im = m.sub(m.mad(c.re, g[k].im, all.im), m.mul(c.im, g[k].re));
              }
              all = product(all, {centre.re, m.neg(centre.im)});
              put(all, gives, add(mul(add(mul(p, units), u), places), x));
            });
            b.create<gpu::BarrierOp>();
            const int64_t near = op.getPairs() ? 2 : 1; // places of a number
            loop(me, index(PART * places / near), threads, [&](Value i) {
              Value p = div(i, index(places / near)), along = rem(i, index(places / near));
              Value y = add(add(top, some), p), at = add(div(left, index(near)), along);
              const Value end = div(nx, index(near));
              SmallVector<Value> none(2, m.cst(0));
              auto sum = [&](Value along) {
                return loop(zero, units, one, none, [&](Value k, ValueRange so) {
                  Pair v = pair(gives, add(mul(add(mul(p, units), k), places), along));
                  return SmallVector<Value>{m.add(so[0], v.re), m.add(so[1], v.im)};
                });
              };
              SmallVector<Value> all;
              if (near == 1) {
                all = sum(along);
              } else {
                for (int64_t odd = 0; odd < 2; ++odd) {
                  auto v = sum(add(mul(along, near), index(odd)));
                  if (scale) {
                    Value x = inside(add(mul(at, near), index(odd)), nx);
                    Pair s = parts(number(scale, {z, inside(y, ny), x}));
                    v[0] = m.mad(s.re, v[0], m.mul(s.im, v[1]));
                  }
                  all.push_back(v[0]);
                }
              }
              auto only = b.create<scf::IfOp>(both(below(y, ny), below(at, end)), false);
              OpBuilder::InsertionGuard guard(b);
              b.setInsertionPointToStart(only.thenBlock());
              // What the coils and runs before these gave is there already.
              Value more = below(zero, add(first, begin));
              Pair had = parts(number(out, {z, y, at}));
              Value re = m.add(all[0], m.select(more, had.re, m.cst(0)));
              Value im = m.add(all[1], m.select(more, had.im, m.cst(0)));
              Type elem = cast<MemRefType>(out.getType()).getElementType();
              b.create<memref::StoreOp>(b.create<complex::CreateOp>(elem, re, im), out,
                                        ValueRange{z, y, at});
            });
            b.create<gpu::BarrierOp>();
          });
        });
      });
      b.create<gpu::TerminatorOp>();
      });
    });
  }
};

struct LowerEchoesPass : PassWrapper<LowerEchoesPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerEchoesPass)
  LowerEchoesPass() = default;
  LowerEchoesPass(const LowerEchoesPass &other) : PassWrapper(other) {}
  Option<int64_t> coils{*this, "coils", llvm::cl::desc("Coils of a thread"),
                        llvm::cl::init(3)};
  Option<int64_t> places{*this, "places",
                         llvm::cl::desc("Places along the readout of a block"),
                         llvm::cl::init(8)};
  Option<int64_t> registers{*this, "registers",
                            llvm::cl::desc("Registers of a thread at most, 0: any"),
                            llvm::cl::init(80)};
  StringRef getArgument() const final { return "mri-lower-echoes"; }
  StringRef getDescription() const final {
    return "Write echo trains with a field map as one launch on a card";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<gpu::GPUDialect, memref::MemRefDialect, scf::SCFDialect,
                    arith::ArithDialect, complex::ComplexDialect, math::MathDialect,
                    vector::VectorDialect>();
  }
  void runOnOperation() override {
    SmallVector<EchoesKernelBufferOp> found;
    getOperation().walk([&](EchoesKernelBufferOp op) { found.push_back(op); });
    for (EchoesKernelBufferOp op : found) {
      auto run = cast<MemRefType>(op.getWeights().getType());
      if (run.isDynamicDim(1)) {
        op.emitError("a card takes echo trains in runs of a static number of lines");
        return signalPassFailure();
      }
      Echoes{ImplicitLocOpBuilder(op.getLoc(), op), op, coils, places,
             run.getDimSize(1) / 2, registers}
          .run();
      op.erase();
    }
  }
};

} // namespace

void mrlang::mri::registerEchoesPasses() { PassRegistration<LowerEchoesPass>(); }
