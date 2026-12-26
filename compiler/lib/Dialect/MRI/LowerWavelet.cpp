//===- LowerWavelet.cpp - wavelet steps to loops for a processor ----------===//
//
// A wavelet transform is a chain of steps on one array, each along one axis of
// a block that shrinks from level to level.  The steps are BART's
// (src/wavelet/wavelet.c, wavelet_down3 and wavelet_up3) with periodic edges,
// and a line is copied before its two bands are written over it, as in
// runtime/wavelet.h, so that a step works in place.
//
// What the compiler adds is the order.  It sees all steps of a transform:
//
//   - where none of them runs along the first axis (coils, frames, slices), a
//     thread does the whole transform of one image before the next, which stays
//     in its cache from the first level to the last;
//   - where one does, the other axes of a level are done slice by slice, so a
//     level reads the volume twice and not once for every axis;
//   - with few images or slices, every step is spread over the threads.
//
// The filters are real, so a complex number is two reals that take the same
// sums.  A line along another axis than the last is done for a register full
// of neighbours at once.  Along the last axis a register takes consecutive
// results of one line, whose even and odd entries were set apart first.
//
// With `library` the pass writes the same lines for runtime/cpu/wavelet.cpp,
// the wavelets of the priors: any size, and the edges of runtime/wavelet.h.
//
//===----------------------------------------------------------------------===//

#include "mrlang/Dialect/MRI/MRIOps.h"
#include "mrlang/Dialect/MRI/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/PassRegistry.h"

#include <numeric>

using namespace mlir;
using namespace mrlang::mri;

namespace {

/// Reals in a register; older processors split it.
constexpr int64_t LANES = 16;
/// Images, or slices, from which on each goes to one thread.
constexpr int64_t MANY = 8;
/// Parts a step is cut into for the threads.
constexpr int64_t PARTS = 64;
/// Filter lengths with code of their own; others are looped over.
constexpr int64_t TAPS[] = {2, 4, 8, 10};

/// How the lines of a step lie in memory.
enum Lie {
  Across, // a register of neighbours
  Partly, // fewer neighbours than a register takes
  Along,  // the last axis: one line after the other
};

/// Index arithmetic, and access to an array of reals, in few words.
struct Emitter {
  ImplicitLocOpBuilder b;
  Type real;
  VectorType wide;

  Emitter(Location loc, OpBuilder &at, Type real)
      : b(loc, at), real(real), wide(VectorType::get({LANES}, real)) {}

  Value index(int64_t n) { return b.create<arith::ConstantIndexOp>(n); }
  Value add(Value x, Value y) { return b.create<arith::AddIOp>(x, y); }
  Value sub(Value x, Value y) { return b.create<arith::SubIOp>(x, y); }
  Value mul(Value x, Value y) { return b.create<arith::MulIOp>(x, y); }
  Value mul(Value x, int64_t y) { return mul(x, index(y)); }
  Value div(Value x, Value y) { return b.create<arith::DivUIOp>(x, y); }
  Value rem(Value x, Value y) { return b.create<arith::RemUIOp>(x, y); }
  Value up(Value x, int64_t y) { // x / y, rounded up
    return div(add(x, index(y - 1)), index(y));
  }

  /// The address `i` reals after `p`.
  Value at(Value p, Value i) {
    Value offset = b.create<arith::IndexCastOp>(b.getI64Type(), i);
    return b.create<LLVM::GEPOp>(p.getType(), real, p, ValueRange{offset});
  }
  unsigned bytes() { return real.getIntOrFloatBitWidth() / 8; }

  /// The first `count` lanes, or all of them where there is no count.
  Value lanes(Value count) {
    SmallVector<int64_t> numbers(LANES);
    std::iota(numbers.begin(), numbers.end(), 0);
    auto type = VectorType::get({LANES}, b.getI64Type());
    Value lane =
        b.create<arith::ConstantOp>(type, b.getI64VectorAttr(numbers));
    Value n = b.create<vector::BroadcastOp>(
        type, b.create<arith::IndexCastOp>(b.getI64Type(), count));
    return b.create<arith::CmpIOp>(arith::CmpIPredicate::slt, lane, n);
  }
  Value load(Value p, Value mask = {}) {
    if (!mask)
      return b.create<LLVM::LoadOp>(wide, p, bytes());
    Value zero = b.create<arith::ConstantOp>(wide, b.getZeroAttr(wide));
    return b.create<LLVM::MaskedLoadOp>(wide, p, mask, ValueRange{zero},
                                        bytes());
  }
  void store(Value v, Value p, Value mask = {}) {
    if (!mask)
      b.create<LLVM::StoreOp>(v, p, bytes());
    else
      b.create<LLVM::MaskedStoreOp>(v, p, mask, bytes());
  }
  Value shuffle(Value x, Value y, ArrayRef<int64_t> which) {
    return b.create<vector::ShuffleOp>(x, y, which);
  }

  void loop(Value from, Value to, int64_t step,
            llvm::function_ref<void(Value)> body) {
    b.create<scf::ForOp>(from, to, index(step), ValueRange(),
                         [&](OpBuilder &in, Location, Value i, ValueRange) {
                           OpBuilder::InsertionGuard guard(b);
                           b.setInsertionPoint(in.getInsertionBlock(),
                                               in.getInsertionPoint());
                           body(i);
                           b.create<scf::YieldOp>();
                         });
  }
  void when(Value condition, llvm::function_ref<void()> then,
            llvm::function_ref<void()> otherwise = nullptr) {
    auto branch = b.create<scf::IfOp>(condition, bool(otherwise));
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(branch.thenBlock());
    then();
    if (otherwise) {
      b.setInsertionPointToStart(branch.elseBlock());
      otherwise();
    }
  }
};

/// How a line goes on beyond its ends, as in runtime/wavelet.h; 0: with zeros.
enum Edges : int64_t { Mirror = 2, Periodic = 4 };

/// The code of one line, or of a register of lines side by side.
///
/// With f the filters, in the order of `mri.dwt` or, for a line of
/// runtime/wavelet.h, the other way round, and `before` the entries a line is
/// continued by at its start (none, or the taps less two),
///
///   split:  c[j] = sum_r f[r] x[2 j + r - before]
///   join:   x[i] = sum_r f[r] c[(i + before - r) / 2],  r as i even or odd
///
/// for both bands, the high one from `high` on.  What lies between them is zero.
/// A join with mirrored edges is the transpose of such a split: what it puts
/// beyond the ends is added to where it was read.
struct Line : Emitter {
  Lie lie;
  bool transpose, library; // for runtime/wavelet.h
  Value x, stride, n, high, count, filters, taps, edges, work;
  Type given;    // the filters' type, no wider than the data's
  int64_t known; // the number of taps, or 0
  SmallVector<std::pair<Value, Value>> bank; // low-pass, high-pass
  Value before, band; // `band`: how many results a band has

  using Emitter::Emitter;

  Value equal(Value a, Value c) {
    return b.create<arith::CmpIOp>(arith::CmpIPredicate::eq, a, c);
  }
  Value less(Value a, Value c) {
    return b.create<arith::CmpIOp>(arith::CmpIPredicate::slt, a, c);
  }
  Value fused(Value u, Value v) {
    return b.create<arith::AddFOp>(u, v, arith::FastMathFlags::contract);
  }
  Value times(Value f, Value v) {
    return b.create<arith::MulFOp>(f, v, arith::FastMathFlags::contract);
  }

  /// Of filter `band` the coefficient `r`, in every lane.
  Value coefficient(int band, Value r) {
    if (library)
      r = sub(sub(taps, index(1)), r);
    Value offset = b.create<arith::IndexCastOp>(b.getI64Type(),
                                                band ? add(taps, r) : r);
    Value p = b.create<LLVM::GEPOp>(filters.getType(), given, filters,
                                    ValueRange{offset});
    Value f = b.create<LLVM::LoadOp>(given, p);
    if (given != real)
      f = b.create<arith::ExtFOp>(real, f);
    return b.create<vector::BroadcastOp>(wide, f);
  }
  void readBank() {
    for (int64_t r = 0; r < known; ++r)
      bank.push_back({coefficient(0, index(r)), coefficient(1, index(r))});
  }

  /// Sums over the taps `2 q + parity`, or over all with a parity of -1, of the
  /// products `term(low, high, r)`.
  using Term = llvm::function_ref<SmallVector<Value>(Value, Value, Value)>;
  SmallVector<Value> sum(int parity, unsigned results, Term term) {
    const int64_t every = parity < 0 ? 1 : 2, first = parity < 0 ? 0 : parity;
    auto join = [&](ValueRange sums, ArrayRef<Value> terms) {
      SmallVector<Value> out;
      for (auto [s, t] : llvm::zip_equal(sums, terms))
        out.push_back(fused(s, t));
      return out;
    };
    if (known) {
      SmallVector<Value> sums;
      for (int64_t r = first; r < known; r += every) {
        SmallVector<Value> terms = term(bank[r].first, bank[r].second, index(r));
        sums = sums.empty() ? terms : join(sums, terms);
      }
      return sums;
    }
    auto over = b.create<scf::ForOp>(
        index(first), taps, index(every), SmallVector<Value>(results, zero()),
        [&](OpBuilder &in, Location, Value r, ValueRange sums) {
          OpBuilder::InsertionGuard guard(b);
          b.setInsertionPoint(in.getInsertionBlock(), in.getInsertionPoint());
          b.create<scf::YieldOp>(
              join(sums, term(coefficient(0, r), coefficient(1, r), r)));
        });
    return SmallVector<Value>(over.getResults());
  }
  Value zero() { return b.create<arith::ConstantOp>(wide, b.getZeroAttr(wide)); }

  /// `body(k, left)` for `total` results of a line a register at a time; `left`
  /// is how many the last one takes, or nothing for a full one.
  void registers(Value total, llvm::function_ref<void(Value, Value)> body) {
    const int64_t each = LANES / 2;
    Value full = mul(div(total, index(each)), each), left = sub(total, full);
    loop(index(0), full, each, [&](Value k) { body(k, {}); });
    when(less(index(0), left), [&] { body(full, left); });
  }
  /// The mask for `left` complex numbers, if any are named.
  Value some(Value left) { return left ? lanes(mul(left, 2)) : Value(); }

  /// One entry of what a line or a register of lines holds in working memory.
  void copy(Value from, Value to) {
    if (lie != Along)
      return store(load(from), to);
    auto pair = VectorType::get({2}, real);
    store(b.create<LLVM::LoadOp>(pair, from, bytes()), to);
  }
  void clear(Value to) {
    if (lie != Along)
      return store(zero(), to);
    auto pair = VectorType::get({2}, real);
    store(b.create<arith::ConstantOp>(pair, b.getZeroAttr(pair)), to);
  }

  /// Zeros in `x` between the bands.
  void gap(Value mask) {
    if (!library)
      return;
    if (lie != Along)
      return loop(band, high, 1, [&](Value j) {
        store(zero(), at(x, mul(j, stride)), mask);
      });
    loop(band, high, 1, [&](Value j) { clear(at(x, mul(j, 2))); });
  }

  void split(Value mask) {
    // Where entry `i` of the line that goes on beyond its ends is: a row of
    // registers, or first all even entries, then all odd ones.
    Value apart = add(add(add(n, before), taps), index(2 * LANES));
    auto entry = [&](Value i) {
      if (lie != Along)
        return at(work, mul(i, LANES));
      Value side = mul(rem(i, index(2)), apart);
      return at(work, add(side, mul(div(i, index(2)), 2)));
    };
    if (lie != Along) {
      loop(index(0), n, 1, [&](Value i) {
        store(load(at(x, mul(i, stride)), mask), entry(add(before, i)));
      });
    } else {
      registers(up(n, 2), [&](Value k, Value left) {
        Value p = at(x, mul(k, 4)), first, second;
        if (left) {
          Value reals = mul(sub(n, mul(k, 2)), 2);
          first = lanes(reals), second = lanes(sub(reals, index(LANES)));
        }
        Value u = load(p, first), v = load(at(p, index(LANES)), second);
        for (int side : {0, 1}) {
          SmallVector<int64_t> which;
          for (int64_t i = 0; i < LANES / 2; ++i)
            which.append({4 * i + 2 * side, 4 * i + 2 * side + 1});
          store(shuffle(u, v, which),
                entry(add(add(before, mul(k, 2)), index(side))));
        }
      });
    }
    // What is beyond the ends; from the ends on, as a short line repeats.
    Value end = add(before, n), last = sub(end, index(1));
    auto periodic = [&] {
      loop(index(0), taps, 1, [&](Value i) {
        copy(entry(add(before, i)), entry(add(end, i)));
      });
      if (library)
        loop(index(0), before, 1, [&](Value i) {
          copy(entry(sub(last, i)), entry(sub(sub(before, index(1)), i)));
        });
    };
    if (!library)
      periodic();
    else
      when(equal(edges, index(Periodic)), periodic, [&] {
        Value mirrored = equal(edges, index(Mirror));
        loop(index(0), taps, 1, [&](Value i) {
          when(mirrored, [&] { copy(entry(sub(last, i)), entry(add(end, i))); },
               [&] { clear(entry(add(end, i))); });
        });
        loop(index(0), before, 1, [&](Value i) {
          Value to = entry(sub(sub(before, index(1)), i));
          when(mirrored, [&] { copy(entry(add(before, i)), to); },
               [&] { clear(to); });
        });
      });

    auto bands = [&](Value j) {
      return sum(-1, 2, [&](Value low, Value high, Value r) {
        Value v = load(entry(add(mul(j, 2), r)));
        return SmallVector<Value>{times(low, v), times(high, v)};
      });
    };
    if (lie != Along) {
      loop(index(0), band, 1, [&](Value j) {
        auto made = bands(j);
        store(made[0], at(x, mul(j, stride)), mask);
        store(made[1], at(x, mul(add(high, j), stride)), mask);
      });
    } else {
      registers(band, [&](Value j, Value left) {
        auto made = bands(j);
        Value mask = some(left);
        store(made[0], at(x, mul(j, 2)), mask);
        store(made[1], at(x, mul(add(high, j), 2)), mask);
      });
    }
    gap(mask);
  }

  void join(Value mask) {
    // Each band between as many entries as the filters look beyond its ends.
    const int64_t each = lie == Along ? 2 : LANES;
    Value back = up(taps, 2), ahead = library ? add(taps, index(1)) : index(0);
    Value low = at(work, mul(back, each));
    Value top = at(low, add(mul(add(add(band, ahead), back), each),
                            index(2 * LANES)));
    Value bands[] = {low, top}, from[] = {index(0), high};
    auto both = [&](Value k, Value left, Value mask) {
      for (int i : {0, 1})
        store(load(at(x, mul(add(from[i], k), lie == Along ? index(2) : stride)),
                   mask),
              at(bands[i], mul(k, each)));
    };
    if (lie == Along)
      registers(band, [&](Value k, Value left) { both(k, left, some(left)); });
    else
      loop(index(0), band, 1, [&](Value k) { both(k, {}, mask); });
    auto beyond = [&](bool periodic) {
      for (Value c : bands) {
        auto entry = [&](Value j) { return at(c, mul(j, each)); };
        loop(index(1), add(back, index(1)), 1, [&](Value i) {
          Value to = entry(sub(index(0), i));
          periodic ? copy(entry(sub(band, i)), to) : clear(to);
        });
        if (library)
          loop(index(0), ahead, 1, [&](Value i) {
            Value to = entry(add(band, i));
            periodic ? copy(entry(i), to) : clear(to);
          });
      }
    };
    if (library)
      when(equal(edges, index(Periodic)), [&] { beyond(true); },
           [&] { beyond(false); });
    else
      beyond(true);

    // The sum for the entries 2 k + parity, `before` entries early.
    auto entries = [&](Value k, int parity) {
      return sum(parity, 1, [&](Value f, Value g, Value r) {
        Value j = mul(sub(k, div(r, index(2))), each);
        return SmallVector<Value>{fused(times(f, load(at(low, j))),
                                        times(g, load(at(top, j))))};
      })[0];
    };
    Value early = div(before, index(2));
    if (lie != Along) {
      loop(index(0), up(n, 2), 1, [&](Value k) {
        Value there = add(k, early), i = mul(k, 2), next = add(i, index(1));
        store(entries(there, 0), at(x, mul(i, stride)), mask);
        auto odd = [&] {
          store(entries(there, 1), at(x, mul(next, stride)), mask);
        };
        library ? when(less(next, n), odd) : odd();
      });
    } else {
      registers(up(n, 2), [&](Value k, Value left) {
        Value there = add(k, early);
        Value even = entries(there, 0), odd = entries(there, 1);
        Value p = at(x, mul(k, 4));
        for (int64_t part : {0, 1}) {
          SmallVector<int64_t> which;
          for (int64_t i = 0; i < LANES / 4; ++i) {
            const int64_t from = 2 * i + part * LANES / 2;
            which.append({from, from + 1, from + LANES, from + LANES + 1});
          }
          Value mask;
          if (left)
            mask = lanes(sub(mul(sub(n, mul(k, 2)), 2), index(part * LANES)));
          store(shuffle(even, odd, which), at(p, index(part * LANES)), mask);
        }
      });
    }
    if (!library)
      return;
    auto fold = [&](Value i, Value v) { // v is added to the entry i
      Value p = at(x, mul(i, lie == Along ? index(2) : stride));
      Value where = lie == Along ? lanes(index(2)) : mask;
      store(fused(load(p, where), v), p, where);
    };
    when(equal(edges, index(Mirror)), [&] {
      Value end = add(before, n);
      loop(index(0), early, 1, [&](Value k) {
        for (int64_t parity : {0, 1})
          fold(sub(before, add(mul(k, 2), index(1 + parity))),
               entries(k, parity));
      });
      loop(div(end, index(2)), div(add(end, taps), index(2)), 1, [&](Value k) {
        for (int64_t parity : {0, 1}) {
          Value i = sub(add(mul(k, 2), index(parity)), end);
          when(less(index(-1), i), [&] {
            fold(sub(sub(n, index(1)), i), entries(k, parity));
          });
        }
      });
    });
  }

  void run() {
    Value mask = lie == Partly ? lanes(count) : Value();
    before = library ? sub(taps, index(2)) : index(0);
    band = high;
    if (library)
      band = b.create<arith::SelectOp>(
          equal(edges, index(Periodic)), div(n, index(2)),
          div(sub(add(n, taps), index(1)), index(2)));
    readBank();
    transpose ? join(mask) : split(mask);
  }
};

/// One step of a transform.
struct Step {
  int64_t axis;
  bool transpose;
  SmallVector<Value> extents;
};

struct LowerWaveletPass
    : PassWrapper<LowerWaveletPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerWaveletPass)
  StringRef getArgument() const final { return "mri-lower-wavelet"; }
  StringRef getDescription() const final {
    return "Write chains of wavelet steps on a buffer as loops for a processor";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, func::FuncDialect, LLVM::LLVMDialect,
                    memref::MemRefDialect, scf::SCFDialect,
                    vector::VectorDialect>();
  }

  Option<bool> library{
      *this, "library",
      llvm::cl::desc("Only write the functions for the lines of "
                     "runtime/wavelet.h, which its library calls"),
      llvm::cl::init(false)};

  LowerWaveletPass() = default;
  LowerWaveletPass(const LowerWaveletPass &other) : PassWrapper(other) {}

  static const char *ending(Type real, Type given) {
    return real.isF32() ? "_f32" : given.isF32() ? "_f64_f32" : "_f64";
  }
  /// Many kernels of one library have this function; the linker keeps one.
  void share(func::FuncOp fn) {
    fn.setPrivate();
    fn->setAttr("llvm.linkage",
                LLVM::LinkageAttr::get(&getContext(),
                                       LLVM::Linkage::LinkonceODR));
  }

  /// The function for lines that lie so, written on first use.
  func::FuncOp lineFunction(Location loc, Type real, Type given, Lie lie,
                            bool transpose) {
    ModuleOp module = getOperation();
    std::string name = "mrlang_wavelet_";
    name += transpose ? "join" : "split";
    name += lie == Across ? "_across" : lie == Partly ? "_partly" : "_along";
    if (!library)
      name += ending(real, given);
    if (auto known = module.lookupSymbol<func::FuncOp>(name))
      return known;
    OpBuilder top(module.getBodyRegion());
    Type p = LLVM::LLVMPointerType::get(&getContext()), i = top.getIndexType();
    auto fn = top.create<func::FuncOp>(
        loc, name, top.getFunctionType({p, i, i, i, i, p, i, i, p}, {}));
    if (!library)
      share(fn);
    Block *entry = fn.addEntryBlock();
    OpBuilder at = OpBuilder::atBlockBegin(entry);
    Value taps = entry->getArgument(6);
    auto cases = at.create<scf::IndexSwitchOp>(loc, TypeRange(), taps, TAPS,
                                               std::size(TAPS));
    auto fill = [&](Region &region, int64_t known) {
      OpBuilder in = OpBuilder::atBlockBegin(&region.emplaceBlock());
      Line line(loc, in, real);
      line.lie = lie;
      line.transpose = transpose;
      line.library = library;
      line.known = known;
      line.given = given;
      line.x = entry->getArgument(0);
      line.stride = entry->getArgument(1);
      line.n = entry->getArgument(2);
      line.high = entry->getArgument(3);
      line.count = entry->getArgument(4);
      line.filters = entry->getArgument(5);
      line.taps = known ? line.index(known) : taps;
      line.edges = entry->getArgument(7);
      line.work = entry->getArgument(8);
      line.run();
      line.b.create<scf::YieldOp>();
    };
    for (auto [region, known] : llvm::zip(cases.getCaseRegions(), TAPS))
      fill(region, known);
    fill(cases.getDefaultRegion(), 0);
    at.setInsertionPointToEnd(entry);
    at.create<func::ReturnOp>(loc);
    return fn;
  }

  /// The loops of one chain.
  struct Chain : Emitter {
    LowerWaveletPass &pass;
    int64_t rank;
    Value data, filters, taps, room;
    Type given;                 // the filters' type
    SmallVector<Value> strides; // in reals
    SmallVector<Step> steps;

    Chain(LowerWaveletPass &pass, Location loc, OpBuilder &at, Type real)
        : Emitter(loc, at, real), pass(pass) {}

    /// The axes lines are counted over: all but the step's, the last, which a
    /// register runs along, and with `inside` the first, which is fixed.
    SmallVector<int64_t> over(const Step &s, bool inside) {
      SmallVector<int64_t> out;
      for (int64_t d = inside; d < rank; ++d)
        if (d != s.axis && (d != rank - 1 || s.axis == rank - 1))
          out.push_back(d);
      return out;
    }
    Value width(const Step &s) { return mul(s.extents[rank - 1], 2); }
    /// Lines, or registers of them.
    Value count(const Step &s, bool inside) {
      Value n = s.axis == rank - 1 ? index(1) : up(width(s), LANES);
      for (int64_t d : over(s, inside))
        n = mul(n, s.extents[d]);
      return n;
    }
    /// Lines `from` up to `to` of a step on the array at `base`: a function for
    /// all steps along the same axis of arrays with as many.
    void lines(const Step &s, bool inside, Value base, Value work, Value from,
               Value to) {
      std::string name = ("mrlang_wavelet_" +
                          Twine(s.transpose ? "join" : "split") + "_axis" +
                          Twine(s.axis) + "of" + Twine(rank) +
                          (inside ? "_inside" : "") + pass.ending(real, given))
                             .str();
      SmallVector<Value> args{base, work, from, to, filters, taps};
      args.append(s.extents);
      args.append(strides);
      ModuleOp module = pass.getOperation();
      auto fn = module.lookupSymbol<func::FuncOp>(name);
      if (!fn) {
        OpBuilder top(module.getBodyRegion());
        fn = top.create<func::FuncOp>(
            b.getLoc(), name,
            top.getFunctionType(ValueRange(args).getTypes(), {}));
        pass.share(fn);
        Block *entry = fn.addEntryBlock();
        OpBuilder in = OpBuilder::atBlockBegin(entry);
        Chain body(pass, b.getLoc(), in, real);
        ValueRange given = entry->getArguments();
        body.given = this->given;
        body.rank = rank;
        body.filters = given[4];
        body.taps = given[5];
        body.strides = llvm::to_vector(given.take_back(rank));
        Step step = s;
        step.extents = llvm::to_vector(given.drop_front(6).take_front(rank));
        body.each(step, inside, given[0], given[1], given[2], given[3]);
        body.b.create<func::ReturnOp>();
      }
      b.create<func::CallOp>(fn, args);
    }
    void each(const Step &s, bool inside, Value base, Value work, Value from,
              Value to) {
      const bool along = s.axis == rank - 1;
      Value n = s.extents[s.axis], half = div(n, index(2));
      loop(from, to, 1, [&](Value t) {
        Value p = base, left;
        if (!along) {
          Value strips = up(width(s), LANES);
          Value start = mul(rem(t, strips), LANES);
          t = div(t, strips);
          left = sub(width(s), start);
          p = at(p, start);
        }
        const SmallVector<int64_t> axes = over(s, inside);
        for (int64_t d : llvm::reverse(axes)) {
          p = at(p, mul(rem(t, s.extents[d]), strides[d]));
          t = div(t, s.extents[d]);
        }
        auto call = [&](Lie lie) {
          b.create<func::CallOp>(
              pass.lineFunction(b.getLoc(), real, given, lie, s.transpose),
              ValueRange{p, strides[s.axis], n, half, along ? index(0) : left,
                         filters, taps, index(Periodic), work});
        };
        if (along)
          return call(Along);
        when(b.create<arith::CmpIOp>(arith::CmpIPredicate::uge, left,
                                     index(LANES)),
             [&] { call(Across); }, [&] { call(Partly); });
      });
    }
    /// `body(i, work)` for `n` parts on the threads, each with room for a line.
    void threads(Value n, llvm::function_ref<void(Value, Value)> body) {
      auto loop = b.create<scf::ParallelOp>(ValueRange{index(0)}, ValueRange{n},
                                            ValueRange{index(1)});
      OpBuilder::InsertionGuard guard(b);
      b.setInsertionPointToStart(loop.getBody());
      Value own = b.create<memref::AllocOp>(
          MemRefType::get({ShapedType::kDynamic}, real), ValueRange{room},
          b.getI64IntegerAttr(64));
      body(loop.getInductionVars()[0], pointer(own));
      b.create<memref::DeallocOp>(own);
    }
    Value pointer(Value buffer) {
      Value p = b.create<memref::ExtractAlignedPointerAsIndexOp>(buffer);
      return b.create<LLVM::IntToPtrOp>(
          LLVM::LLVMPointerType::get(b.getContext()),
          b.create<arith::IndexCastOp>(b.getI64Type(), p));
    }

    /// A step over the threads.
    void alone(const Step &s) {
      Value n = count(s, false);
      Value parts = b.create<arith::MinUIOp>(n, index(PARTS));
      threads(parts, [&](Value i, Value work) {
        lines(s, false, data, work, div(mul(i, n), parts),
              div(mul(add(i, index(1)), n), parts));
      });
    }
    /// Steps that leave the first axis alone, one place of it after the other
    /// where there are enough.
    void together(ArrayRef<Step> some) {
      Value places = some[0].extents[0];
      Value fits = b.create<arith::CmpIOp>(arith::CmpIPredicate::uge, places,
                                           index(MANY));
      for (const Step &s : some.drop_front())
        fits = b.create<arith::AndIOp>(
            fits, b.create<arith::CmpIOp>(arith::CmpIPredicate::eq, places,
                                          s.extents[0]));
      when(
          fits,
          [&] {
            threads(places, [&](Value i, Value work) {
              Value base = at(data, mul(i, strides[0]));
              for (const Step &s : some)
                lines(s, true, base, work, index(0), count(s, true));
            });
          },
          [&] {
            for (const Step &s : some)
              alone(s);
          });
    }
    void run() {
      Value longest = index(0);
      for (const Step &s : steps)
        longest = b.create<arith::MaxUIOp>(longest, s.extents[s.axis]);
      // Along the last axis two reals an entry, and registers past the end.
      room = mul(add(longest, add(mul(taps, 2), index(8))), LANES);
      for (size_t i = 0; i < steps.size();) {
        size_t j = i;
        while (j < steps.size() && steps[j].axis != 0)
          ++j;
        if (rank > 1 && j > i) {
          together(ArrayRef(steps).slice(i, j - i));
          i = j;
        } else {
          alone(steps[i++]);
        }
      }
    }
  };

  LogicalResult lower(ArrayRef<DwtKernelBufferOp> chain) {
    DwtKernelBufferOp last = chain.back();
    auto type = cast<MemRefType>(last.getBuffer().getType());
    auto filters = cast<MemRefType>(last.getFilters().getType());
    auto elem = dyn_cast<ComplexType>(type.getElementType());
    Type given = filters.getElementType();
    if (!elem || !(given.isF32() || given.isF64()) ||
        (elem.getElementType() != given && !elem.getElementType().isF64()))
      return last.emitError("a wavelet step needs complex data in single or "
                            "double precision and filters no more precise");
    if (!type.getLayout().isIdentity() || !filters.getLayout().isIdentity())
      return last.emitError("a wavelet step needs arrays without gaps");
    OpBuilder at(last);
    Chain made(*this, last.getLoc(), at, elem.getElementType());
    made.rank = type.getRank();
    made.given = given;
    made.data = made.pointer(last.getBuffer());
    made.filters = made.pointer(last.getFilters());
    made.taps = made.b.create<memref::DimOp>(last.getFilters(), 1);
    made.strides.resize(made.rank);
    Value stride = made.index(2);
    for (int64_t d = made.rank; d-- > 0;) {
      made.strides[d] = stride;
      stride = made.mul(
          stride, made.b.create<memref::DimOp>(last.getBuffer(), d).getResult());
    }
    for (DwtKernelBufferOp op : chain)
      made.steps.push_back({int64_t(op.getAxis()), op.getTranspose(),
                            SmallVector<Value>(op.getExtents())});
    made.run();
    for (DwtKernelBufferOp op : chain)
      op.erase();
    return success();
  }

  void runOnOperation() override {
    if (library) {
      Type real = Float32Type::get(&getContext());
      for (Lie lie : {Across, Partly, Along})
        for (bool transpose : {false, true})
          lineFunction(getOperation().getLoc(), real, real, lie, transpose);
      return;
    }
    // Steps on one array with nothing between them that touches memory.
    SmallVector<SmallVector<DwtKernelBufferOp>> chains;
    getOperation().walk([&](Block *block) {
      bool open = false;
      for (Operation &op : *block) {
        auto step = dyn_cast<DwtKernelBufferOp>(op);
        if (!step) {
          open &= isMemoryEffectFree(&op);
          continue;
        }
        if (!open || chains.back().back().getBuffer() != step.getBuffer() ||
            chains.back().back().getFilters() != step.getFilters())
          chains.emplace_back();
        chains.back().push_back(step);
        open = true;
      }
    });
    for (ArrayRef<DwtKernelBufferOp> chain : chains)
      if (failed(lower(chain)))
        return signalPassFailure();
  }
};

} // namespace

void mrlang::mri::registerWaveletPasses() {
  PassRegistration<LowerWaveletPass>();
}
