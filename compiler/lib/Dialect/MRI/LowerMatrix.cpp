//===- LowerMatrix.cpp - a matrix along one axis, in registers ------------===//
//
// `mri.mix` with a dense matrix becomes a linalg.generic (emitMix), and as plain
// loops every term of its sums goes through memory.  This pass writes the loops
// instead, as libraries for matrix products do (Goto and van de Geijn, ACM TOMS
// 34, 12, 2008): results stay in registers until their sums are complete.
//
//   out[o, k, m, t] = sum_j w[k, j(, t)] x[o, j, m, t]
//
// with every axis before the matrix's in `o` and those after it in `m` and `t`,
// where `t` are the axes that the matrix varies over, or all of them.  It may vary
// over the last axes in `o` too: those loops are outermost then, so that what shares
// a matrix (all coils) finds it in the cache.  `x` may be a
// product itself, of factors that were fused into the sum (coil maps before a basis,
// a phase for every sample).
//
//   - Where the axis is the last one, the matrix is copied once so that a register
//     takes neighbours k, and side lines o are summed at once (`runAlong`).
//   - Otherwise registers run along `t`, with side results k at once (`runAcross`).
//   - A matrix that varies over `t` is copied in small blocks that serve all the
//     places which share it, such as all coils (`runVarying`).
//
// Real and imaginary parts are apart in registers, and side by side in memory.
//
//===----------------------------------------------------------------------===//

#include "mrlang/Dialect/MRI/MRIOps.h"
#include "mrlang/Dialect/MRI/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Complex/IR/Complex.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "mlir/Pass/PassRegistry.h"

#include <functional>
#include <numeric>

using namespace mlir;
using namespace mrlang::mri;

namespace {

/// Terms of a sum taken before the next lines, and lines that share them.
constexpr int64_t TERMS = 256, LINES = 32;
/// Neighbours for which a thread works out once where it is.
constexpr int64_t NEAR = 64;
/// Where every place has a matrix of its own: sums that share a copy of the data,
/// how much of what shares the matrix goes into that copy, terms in it, and from how
/// many that share it the copies pay.
constexpr int64_t GROUP = 32, COILS = 16, DEPTH = 48, SHARED = 3;

/// A number, or a register of them; `im` is empty where it is real.
struct Pair {
  Value re, im;
};

/// What is multiplied by the matrix: arithmetic on inputs of the linalg.generic.
struct Factors {
  linalg::GenericOp op;
  Value re, im; // in its region
  SmallVector<unsigned> inputs;

  /// Whether every operation up to `v` can be done on registers.
  bool collect(Value v) {
    Operation *def = v.getDefiningOp();
    if (!def)
      return false;
    if (isa<complex::ReOp, complex::ImOp>(def)) {
      auto arg = dyn_cast<BlockArgument>(def->getOperand(0));
      if (!arg || arg.getArgNumber() + 1 >= op.getNumDpsInputs())
        return false;
      if (!llvm::is_contained(inputs, arg.getArgNumber()))
        inputs.push_back(arg.getArgNumber());
      return true;
    }
    if (isa<arith::ConstantOp>(def))
      return true;
    if (!isa<arith::MulFOp, arith::AddFOp, arith::SubFOp, arith::NegFOp>(def))
      return false;
    for (Value operand : def->getOperands()) {
      auto arg = dyn_cast<BlockArgument>(operand);
      if (arg && arg.getArgNumber() + 1 < op.getNumDpsInputs()) {
        if (!llvm::is_contained(inputs, arg.getArgNumber()))
          inputs.push_back(arg.getArgNumber());
      } else if (arg || !collect(operand)) {
        return false;
      }
    }
    return true;
  }

  /// The two numbers next to the matrix's in the products that emitProduct wrote.
  bool find(Value weight, bool complexWeights) {
    auto other = [](arith::MulFOp product, Value one) {
      return product.getLhs() == one ? product.getRhs() : product.getLhs();
    };
    Value w = weight;
    if (complexWeights) {
      w = {};
      for (Operation *user : weight.getUsers())
        if (isa<complex::ReOp>(user))
          w = user->getResult(0);
      if (!w)
        return false;
    }
    SmallVector<arith::MulFOp> products;
    for (Operation *user : w.getUsers())
      if (auto product = dyn_cast<arith::MulFOp>(user))
        products.push_back(product);
      else
        return false;
    if (products.size() != 2)
      return false;
    for (arith::MulFOp product : products) {
      bool first = product->isBeforeInBlock(
          products[product == products[0]].getOperation());
      if (complexWeights) {
        if (!product->hasOneUse())
          return false;
        first = isa<arith::SubFOp>(*product->user_begin());
      }
      (first ? re : im) = other(product, w);
    }
    return re && im && collect(re) && collect(im);
  }
};

struct Matrix {
  /// Reals in a register of the processor. A wider one than it has is taken apart, and
  /// the sums no longer fit its registers: slower, and several times the code.
  int64_t width;
  ImplicitLocOpBuilder b;
  Factors factors;
  int64_t axis, last;          // the matrix's, and the first of those in `tail`
  SmallVector<Value> extents;  // of the data, `terms` at `axis`
  Type real;
  VectorType wide;
  bool adjoint, varies, complexWeights;
  Value w, out;                // addresses
  Value outer, mid, tail;      // extents
  Value overs;                 // of the axes in `outer` that the matrix varies over
  Value terms, sums, wStride;  // of j, of k, and entries from a row of w to the next

  /// Sums in registers side by side, each with a real and an imaginary part.
  int64_t side;

  Matrix(Location loc, OpBuilder &at, Type real, int64_t lanes, int64_t rows)
      : width(lanes), b(loc, at), real(real), wide(VectorType::get({lanes}, real)),
        side(rows) {}

  Value index(int64_t n) { return b.create<arith::ConstantIndexOp>(n); }
  Value add(Value p, Value q) { return b.create<arith::AddIOp>(p, q); }
  Value sub(Value p, Value q) { return b.create<arith::SubIOp>(p, q); }
  Value mul(Value p, Value q) { return b.create<arith::MulIOp>(p, q); }
  Value mul(Value p, int64_t q) { return mul(p, index(q)); }
  Value least(Value p, Value q) { return b.create<arith::MinUIOp>(p, q); }
  Value up(Value p, int64_t q) { // p / q, rounded up
    return b.create<arith::DivUIOp>(add(p, index(q - 1)), index(q));
  }
  Value down(Value p, int64_t q) { // the largest multiple of q up to p
    return mul(b.create<arith::DivUIOp>(p, index(q)), q);
  }

  /// The address `i` reals after `p`.
  Value at(Value p, Value i) {
    Value offset = b.create<arith::IndexCastOp>(b.getI64Type(), i);
    return b.create<LLVM::GEPOp>(p.getType(), real, p, ValueRange{offset});
  }
  unsigned bytes() { return real.getIntOrFloatBitWidth() / 8; }

  void loop(Value from, Value to, int64_t step,
            llvm::function_ref<void(Value)> body) {
    b.create<scf::ForOp>(from, to, index(step), ValueRange(),
                         [&](OpBuilder &in, Location, Value i, ValueRange) {
                           inside(in, [&] {
                             body(i);
                             b.create<scf::YieldOp>();
                           });
                         });
  }
  /// `count` sums over j, all of them in registers.
  SmallVector<Value>
  sum(Value from, Value to, ArrayRef<Value> start,
      llvm::function_ref<SmallVector<Value>(Value, ValueRange)> term) {
    auto made = b.create<scf::ForOp>(
        from, to, index(1), start,
        [&](OpBuilder &in, Location, Value j, ValueRange so) {
          inside(in, [&] { b.create<scf::YieldOp>(term(j, so)); });
        });
    return SmallVector<Value>(made.getResults());
  }
  void when(Value condition, llvm::function_ref<void()> then,
            llvm::function_ref<void()> otherwise) {
    auto branch = b.create<scf::IfOp>(condition, true);
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(branch.thenBlock());
    then();
    b.setInsertionPointToStart(branch.elseBlock());
    otherwise();
  }
  void inside(OpBuilder &in, llvm::function_ref<void()> body) {
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPoint(in.getInsertionBlock(), in.getInsertionPoint());
    body();
  }
  void threads(Value n, llvm::function_ref<void(Value)> body) {
    auto made = b.create<scf::ParallelOp>(ValueRange{index(0)}, ValueRange{n},
                                          ValueRange{index(1)});
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(made.getBody());
    body(made.getInductionVars()[0]);
  }

  /// Lanes below `count`, for a register that memory does not fill.
  Value lanes(Value count) {
    SmallVector<int64_t> numbers(width);
    std::iota(numbers.begin(), numbers.end(), 0);
    auto type = VectorType::get({width}, b.getI64Type());
    Value lane =
        b.create<arith::ConstantOp>(type, b.getI64VectorAttr(numbers));
    Value n = b.create<vector::BroadcastOp>(
        type, b.create<arith::IndexCastOp>(b.getI64Type(), count));
    return b.create<arith::CmpIOp>(arith::CmpIPredicate::slt, lane, n);
  }
  Value zero() {
    return b.create<arith::ConstantOp>(wide, b.getZeroAttr(wide));
  }
  Value load(Value p, Value mask = {}) {
    if (!mask)
      return b.create<LLVM::LoadOp>(wide, p, bytes());
    return b.create<LLVM::MaskedLoadOp>(wide, p, mask, ValueRange{zero()},
                                        bytes());
  }
  void store(Value v, Value p, Value mask = {}) {
    if (!mask)
      b.create<LLVM::StoreOp>(v, p, bytes());
    else
      b.create<LLVM::MaskedStoreOp>(v, p, mask, bytes());
  }
  Value spread(Value p) { // one real in every lane
    return b.create<vector::BroadcastOp>(
        wide, b.create<LLVM::LoadOp>(real, p, bytes()));
  }
  /// The masks for `count` complex numbers of a register's worth, or none.
  Pair masks(Value count) {
    return {lanes(mul(count, 2)), lanes(sub(mul(count, 2), index(width)))};
  }
  Pair load(Value p, Pair masks) {
    Value low = load(p, masks.re), high = load(at(p, index(width)), masks.im);
    SmallVector<int64_t> even, odd;
    for (int64_t i = 0; i < width; ++i) {
      even.push_back(2 * i);
      odd.push_back(2 * i + 1);
    }
    return {b.create<vector::ShuffleOp>(low, high, even),
            b.create<vector::ShuffleOp>(low, high, odd)};
  }
  void store(Pair v, Value p, Pair masks) {
    for (int64_t part : {0, 1}) {
      SmallVector<int64_t> which;
      for (int64_t i = 0; i < width / 2; ++i) {
        which.push_back(i + part * width / 2);
        which.push_back(i + part * width / 2 + width);
      }
      store(b.create<vector::ShuffleOp>(v.re, v.im, which),
            at(p, index(part * width)), part ? masks.im : masks.re);
    }
  }
  Value fused(Value p, Value q, Value sum) {
    return b.create<vector::FMAOp>(p, q, sum);
  }
  Value minus(Value v) { return b.create<arith::NegFOp>(v); }
  /// sum + w v, with conj(w) for the adjoint.
  Pair accumulate(Pair sum, Pair w, Pair v) {
    sum.re = fused(w.re, v.re, sum.re);
    sum.im = fused(w.re, v.im, sum.im);
    if (w.im) {
      Value other = minus(w.im);
      sum.re = fused(adjoint ? w.im : other, v.im, sum.re);
      sum.im = fused(adjoint ? other : w.im, v.re, sum.im);
    }
    return sum;
  }

  /// The factors' product where the axes are at `where`, for a register of
  /// neighbours from `s` on along those from `along` on.
  Pair product(ArrayRef<Value> where, int64_t along, Value s, Pair masks,
               Value half) {
    DenseMap<Value, Pair> numbers;
    DenseMap<Value, Value> reals;
    const int64_t rank = extents.size();
    for (unsigned i : factors.inputs) {
      Value given = factors.op.getInputs()[i];
      AffineMap map = factors.op.getMatchingIndexingMap(
          factors.op.getDpsInputOperand(i));
      Value place = index(0);
      bool varies = false;
      for (AffineExpr e : map.getResults()) {
        auto dim = dyn_cast<AffineDimExpr>(e);
        if (!dim)
          continue; // an axis of one place
        int64_t d = dim.getPosition();
        d = d == rank ? axis : d;
        varies |= d >= along;
        if (d < along)
          place = add(mul(place, extents[d]), where[d]);
        else
          place = mul(place, extents[d]);
      }
      if (varies)
        place = add(place, s);
      Value arg = factors.op.getRegion().getArgument(i);
      Value p = pointer(given);
      if (isa<ComplexType>(arg.getType())) {
        p = at(p, mul(place, 2));
        numbers[arg] = varies ? load(p, masks)
                              : Pair{spread(p), spread(at(p, index(1)))};
      } else {
        p = at(p, place);
        reals[arg] = varies ? load(p, half) : spread(p);
      }
    }
    std::function<Value(Value)> made = [&](Value v) -> Value {
      if (Value known = reals.lookup(v))
        return known;
      Operation *def = v.getDefiningOp();
      Value got;
      if (isa<complex::ReOp>(def))
        got = numbers[def->getOperand(0)].re;
      else if (isa<complex::ImOp>(def))
        got = numbers[def->getOperand(0)].im;
      else if (auto number = dyn_cast<arith::ConstantOp>(def))
        got = b.create<arith::ConstantOp>(
            wide, DenseElementsAttr::get(wide, number.getValue()));
      else if (isa<arith::NegFOp>(def))
        got = minus(made(def->getOperand(0)));
      else {
        Value p = made(def->getOperand(0)), q = made(def->getOperand(1));
        auto fast = arith::FastMathFlags::contract;
        if (isa<arith::MulFOp>(def))
          got = b.create<arith::MulFOp>(p, q, fast);
        else if (isa<arith::AddFOp>(def))
          got = b.create<arith::AddFOp>(p, q, fast);
        else
          got = b.create<arith::SubFOp>(p, q, fast);
      }
      return reals[v] = got;
    };
    Value re = made(factors.re);
    return {re, made(factors.im)};
  }
  /// The places along the axes from `from` up to `to` of the entry `n` of them.
  void unravel(Value n, int64_t from, int64_t to, SmallVector<Value> &where) {
    for (int64_t d = to; d-- > from;) {
      where[d] = b.create<arith::RemUIOp>(n, extents[d]);
      n = b.create<arith::DivUIOp>(n, extents[d]);
    }
  }
  /// Whether registers can run over the axes from `along` on of every factor: it
  /// has all of them, last and in order, or none.
  bool reads(int64_t along) {
    const int64_t rank = extents.size();
    for (unsigned i : factors.inputs) {
      auto type = cast<MemRefType>(factors.op.getInputs()[i].getType());
      auto elem = dyn_cast<ComplexType>(type.getElementType());
      if ((elem ? elem.getElementType() : type.getElementType()) != real ||
          !type.getLayout().isIdentity())
        return false;
      AffineMap map = factors.op.getMatchingIndexingMap(
          factors.op.getDpsInputOperand(i));
      int64_t next = along;
      for (AffineExpr e : map.getResults()) {
        if (auto one = dyn_cast<AffineConstantExpr>(e); one && one.getValue() == 0)
          continue; // an axis of one place
        auto dim = dyn_cast<AffineDimExpr>(e);
        if (!dim || int64_t(dim.getPosition()) == axis)
          return false; // another number for every sum
        int64_t d = dim.getPosition() == rank ? axis : dim.getPosition();
        if (d >= along ? d != next++ : next != along)
          return false;
      }
      if (next != along && next != rank)
        return false;
    }
    return true;
  }

  int64_t parts() { return complexWeights ? 2 : 1; }
  /// The entry of the matrix from j to k, of the `h`-th one before its axis.
  Value entry(Value h, Value k, Value j) {
    Value i = adjoint ? add(mul(j, sums), k) : add(mul(k, terms), j);
    if (h)
      i = add(mul(h, mul(sums, terms)), i);
    if (varies)
      i = mul(i, tail);
    return at(w, mul(i, parts()));
  }

  /// `rows` sums from `k` on, for one register of neighbours.
  void across(int64_t rows, Value h, Value k, ArrayRef<Value> place, Value to,
              Value s, Pair masks, Value half) {
    Value step = mul(mid, tail);
    SmallVector<Value> start(2 * rows, zero());
    auto got = sum(index(0), terms, start, [&](Value j, ValueRange so) {
      SmallVector<Value> where(place);
      where[axis] = j;
      Pair v = product(where, last, s, masks, half);
      SmallVector<Value> next;
      for (int64_t r = 0; r < rows; ++r) {
        Value p = entry(h, add(k, index(r)), j);
        Pair f;
        if (varies)
          f = load(at(p, mul(s, 2)), masks);
        else
          f = {spread(p), complexWeights ? spread(at(p, index(1))) : Value()};
        Pair a = accumulate({so[2 * r], so[2 * r + 1]}, f, v);
        next.append({a.re, a.im});
      }
      return next;
    });
    for (int64_t r = 0; r < rows; ++r)
      store(Pair{got[2 * r], got[2 * r + 1]},
            at(to, mul(mul(add(k, index(r)), step), 2)), masks);
  }

  Value later(Value first) {
    return b.create<arith::CmpIOp>(arith::CmpIPredicate::ne, first, index(0));
  }

  /// What `rows` sums begin with: what is there already, or zero for the first terms.
  /// Read either way, so that one loop does both.
  SmallVector<Value> begun(int64_t rows, llvm::function_ref<Value(int64_t)> place,
                           Pair masks, Value go) {
    SmallVector<Value> start;
    for (int64_t r = 0; r < rows; ++r) {
      Pair had = load(place(r), masks);
      for (Value v : {had.re, had.im})
        start.push_back(b.create<arith::SelectOp>(go, v, zero()));
    }
    return start;
  }

  /// `rows` sums over the terms of a copied piece of the matrix, `kept`, and of what
  /// it multiplies, `x`; added to what is there if `go`.
  void turn(int64_t rows, Value terms, Value kept, Value x, Value to, Pair masks,
            Value go) {
    auto two = [&](Value p, Value i) {
      p = at(p, mul(i, 2 * width));
      return Pair{load(p), load(at(p, index(width)))};
    };
    auto place = [&](int64_t r) {
      return at(to, mul(mul(index(r), mul(mid, tail)), 2));
    };
    SmallVector<Value> start = begun(rows, place, masks, go);
    auto got = sum(index(0), terms, start, [&](Value j, ValueRange so) {
      Pair v = two(x, j);
      SmallVector<Value> next;
      for (int64_t r = 0; r < rows; ++r) {
        Pair a = accumulate({so[2 * r], so[2 * r + 1]},
                            two(kept, add(mul(j, rows), index(r))), v);
        next.append({a.re, a.im});
      }
      return next;
    });
    for (int64_t r = 0; r < rows; ++r)
      store(Pair{got[2 * r], got[2 * r + 1]}, place(r), masks);
  }

  /// A matrix of its own for every place. `DEPTH` terms of `side` sums fit the
  /// first cache and serve the places that share them (all coils) while they are
  /// there; the factors' product serves `GROUP` sums.
  void runVarying() {
    Value strips = up(tail, width), groups = up(sums, GROUP);
    Value alike = overs ? b.create<arith::DivUIOp>(outer, overs) : outer;
    Value sharing = mul(alike, mid), inner = mul(strips, groups);
    Value each = mul(up(sharing, COILS), inner);
    threads(overs ? mul(overs, each) : each, [&](Value n) {
      Value h;
      if (overs) {
        h = b.create<arith::DivUIOp>(n, each);
        n = b.create<arith::RemUIOp>(n, each);
      }
      // Of the axes before the matrix's, those that share it and then the others.
      auto before = [&](Value o) -> Value {
        o = b.create<arith::DivUIOp>(o, mid);
        return h ? add(mul(o, overs), h) : o;
      };
      Value top = mul(b.create<arith::DivUIOp>(n, inner), COILS);
      Value bottom = least(add(top, index(COILS)), sharing);
      n = b.create<arith::RemUIOp>(n, inner);
      Value s = mul(b.create<arith::DivUIOp>(n, groups), width);
      Value from = mul(b.create<arith::RemUIOp>(n, groups), GROUP);
      Value end = least(add(from, index(GROUP)), sums);
      Value left = sub(tail, s);
      auto room = [&](int64_t times) -> Value {
        return b.create<memref::AllocOp>(
            MemRefType::get({DEPTH * 2 * width * times}, real), ValueRange(),
            b.getI64IntegerAttr(64));
      };
      Value matrix = room(side), data = room(COILS);
      Value kept = pointer(matrix), x = pointer(data);
      auto put = [&](Pair v, Value to, Value i) {
        to = at(to, mul(i, 2 * width));
        store(v.re, to);
        store(v.im, at(to, index(width)));
      };
      auto block = [&](Value first, Value last, Pair masks, Value half) {
        Value go = later(first);
        auto start = [&](Value o) {
          return at(x, mul(sub(o, top), DEPTH * 2 * width));
        };
        loop(top, bottom, 1, [&](Value o) {
          SmallVector<Value> place(extents.size());
          unravel(before(o), 0, axis, place);
          unravel(b.create<arith::RemUIOp>(o, mid), axis + 1, this->last, place);
          loop(first, last, 1, [&](Value j) {
            place[axis] = j;
            put(product(place, this->last, s, masks, half), start(o),
                sub(j, first));
          });
        });
        auto every = [&](int64_t rows, Value k) {
          loop(first, last, 1, [&](Value j) {
            for (int64_t r = 0; r < rows; ++r)
              put(load(at(entry(h, add(k, index(r)), j), mul(s, 2)), masks), kept,
                  add(mul(sub(j, first), rows), index(r)));
          });
          loop(top, bottom, 1, [&](Value o) {
            Value line = add(mul(before(o), sums), k);
            line = add(mul(line, mid), b.create<arith::RemUIOp>(o, mid));
            Value to = at(out, mul(add(mul(line, tail), s), 2));
            turn(rows, sub(last, first), kept, start(o), to, masks, go);
          });
        };
        Value whole = add(from, down(sub(end, from), side));
        loop(from, whole, side, [&](Value k) { every(side, k); });
        loop(whole, end, 1, [&](Value k) { every(1, k); });
      };
      auto all = [&](Pair masks, Value half) {
        loop(index(0), terms, DEPTH, [&](Value first) {
          block(first, least(add(first, index(DEPTH)), terms), masks, half);
        });
      };
      when(b.create<arith::CmpIOp>(arith::CmpIPredicate::uge, left,
                                   index(width)),
           [&] { all({}, {}); }, [&] { all(masks(left), lanes(left)); });
      b.create<memref::DeallocOp>(data);
      b.create<memref::DeallocOp>(matrix);
    });
  }

  /// A thread works out where it is once for `NEAR` neighbours.
  void runAcross() {
    Value parts = up(tail, NEAR);
    Value inner = mul(mid, parts);
    threads(mul(outer, inner), [&](Value n) {
      Value o = b.create<arith::DivUIOp>(n, inner);
      Value rest = b.create<arith::RemUIOp>(n, inner);
      Value m = b.create<arith::DivUIOp>(rest, parts);
      Value from = mul(b.create<arith::RemUIOp>(rest, parts), NEAR);
      SmallVector<Value> place(extents.size());
      unravel(o, 0, axis, place);
      unravel(m, axis + 1, last, place);
      Value h = overs ? b.create<arith::RemUIOp>(o, overs).getResult() : Value();
      Value line = mul(add(mul(mul(o, sums), mid), m), tail);
      auto all = [&](Value s, Pair masks, Value half) {
        Value to = at(out, mul(add(line, s), 2));
        Value whole = down(sums, side);
        loop(index(0), whole, side, [&](Value k) {
          across(side, h, k, place, to, s, masks, half);
        });
        loop(whole, sums, 1,
             [&](Value k) { across(1, h, k, place, to, s, masks, half); });
      };
      Value end = least(add(from, index(NEAR)), tail);
      Value full = add(from, down(sub(end, from), width));
      loop(from, full, width, [&](Value s) { all(s, {}, {}); });
      Value left = sub(end, full);
      when(b.create<arith::CmpIOp>(arith::CmpIPredicate::ne, left, index(0)),
           [&] { all(full, masks(left), lanes(left)); }, [] {});
    });
  }

  /// The matrix with neighbours k side by side: panels of width of them, and in
  /// those a register for every j, two where it is complex.
  Value packed() {
    return packed([&](Value k, Value j) {
      SmallVector<Value> numbers;
      for (int64_t part = 0; part < parts(); ++part)
        numbers.push_back(b.create<LLVM::LoadOp>(real, at(entry({}, k, j), index(part)),
                                                 bytes()));
      return numbers;
    });
  }
  Value packed(llvm::function_ref<SmallVector<Value>(Value, Value)> numbers) {
    Value panels = up(sums, width);
    Value size = mul(mul(panels, terms), width * parts());
    Value room = b.create<memref::AllocOp>(
        MemRefType::get({ShapedType::kDynamic}, real), ValueRange{size},
        b.getI64IntegerAttr(64));
    Value to = pointer(room);
    threads(panels, [&](Value p) {
      loop(index(0), terms, 1, [&](Value j) {
        Value there =
            at(to, mul(add(mul(p, terms), j), width * parts()));
        for (int64_t part = 0; part < parts(); ++part)
          store(zero(), at(there, index(part * width)));
        loop(index(0), least(index(width), sub(sums, mul(p, width))), 1,
             [&](Value i) {
               for (auto [part, v] : llvm::enumerate(numbers(add(mul(p, width), i), j)))
                 b.create<LLVM::StoreOp>(
                     v, at(there, add(i, index(part * width))), bytes());
             });
      });
    });
    return room;
  }

  Value pointer(Value buffer) {
    Value p = b.create<memref::ExtractAlignedPointerAsIndexOp>(buffer);
    return b.create<LLVM::IntToPtrOp>(
        LLVM::LLVMPointerType::get(b.getContext()),
        b.create<arith::IndexCastOp>(b.getI64Type(), p));
  }

  /// The terms from `first` to `last` of a register of sums in `rows` lines.
  void along(int64_t rows, Value line, Value top, Value panel, Value x,
             Value first, Value last, Value k, Pair masks, Value go) {
    auto to = [&](int64_t r) {
      return at(out, mul(add(mul(add(line, index(r)), sums), k), 2));
    };
    SmallVector<Value> start = begun(rows, to, masks, go);
    auto got = sum(first, last, start, [&](Value j, ValueRange so) {
      Value p = at(panel, mul(j, width * parts()));
      Pair f{load(p), complexWeights ? load(at(p, index(width))) : Value()};
      SmallVector<Value> next;
      for (int64_t r = 0; r < rows; ++r) {
        Value row = add(sub(line, top), index(r));
        Value from = at(x, add(mul(row, TERMS), sub(j, first)));
        Pair v{spread(from), spread(at(from, index(LINES * TERMS)))};
        Pair a = accumulate({so[2 * r], so[2 * r + 1]}, f, v);
        next.append({a.re, a.im});
      }
      return next;
    });
    for (int64_t r = 0; r < rows; ++r)
      store(Pair{got[2 * r], got[2 * r + 1]}, to(r), masks);
  }

  /// The terms from `first` to `last` of the lines from `line` to `end`, real parts
  /// and then imaginary ones.
  void gather(Value line, Value end, Value first, Value last, Value x) {
    loop(line, end, 1, [&](Value l) {
      SmallVector<Value> where(extents.size());
      unravel(l, 0, axis, where);
      loop(first, last, width, [&](Value j) {
        Value to = at(x, add(mul(sub(l, line), TERMS), sub(j, first)));
        auto put = [&](Pair masks, Value half) {
          Pair v = product(where, axis, j, masks, half);
          store(v.re, to);
          store(v.im, at(to, index(LINES * TERMS)));
        };
        Value left = sub(last, j);
        when(b.create<arith::CmpIOp>(arith::CmpIPredicate::uge, left,
                                     index(width)),
             [&] { put({}, {}); }, [&] { put(masks(left), lanes(left)); });
      });
    });
  }

  void runAlong() {
    Value room = packed(), panels = pointer(room);
    threads(up(outer, LINES), [&](Value part) {
      Value line = mul(part, LINES);
      Value end = least(add(line, index(LINES)), outer);
      Value own = b.create<memref::AllocOp>(
          MemRefType::get({2 * LINES * TERMS}, real), ValueRange(),
          b.getI64IntegerAttr(64));
      Value x = pointer(own);
      auto block = [&](Value first, Value last) {
        Value go = later(first);
        gather(line, end, first, last, x);
        loop(index(0), sums, width, [&](Value k) {
          Value panel = at(panels, mul(mul(k, terms), parts()));
          auto lines = [&](Pair masks) {
            Value whole = add(line, down(sub(end, line), side));
            loop(line, whole, side, [&](Value l) {
              along(side, l, line, panel, x, first, last, k, masks, go);
            });
            loop(whole, end, 1, [&](Value l) {
              along(1, l, line, panel, x, first, last, k, masks, go);
            });
          };
          Value left = sub(sums, k);
          when(b.create<arith::CmpIOp>(arith::CmpIPredicate::uge, left,
                                       index(width)),
               [&] { lines({}); }, [&] { lines(masks(left)); });
        });
      };
      loop(index(0), terms, TERMS, [&](Value first) {
        block(first, least(add(first, index(TERMS)), terms));
      });
      b.create<memref::DeallocOp>(own);
    });
    b.create<memref::DeallocOp>(room);
  }

  /// The terms from `first` to `last` of the lines from `line` to `end`, each with the
  /// one that lies as far behind the middle: their sums, and after those, their
  /// differences.  `reach` less a term is its other; without one, or in the middle, a
  /// term is alone.
  void gatherMirrored(Value line, Value end, Value first, Value last, Value reach,
                      Value x) {
    SmallVector<int64_t> turned;
    for (int64_t i = width; i-- > 0;)
      turned.push_back(i);
    auto put = [&](Pair p, Pair q, Value to, Value mask) {
      auto of = [&](int64_t part) { return at(to, index(part * LINES * TERMS)); };
      store(b.create<arith::AddFOp>(p.re, q.re), of(0), mask);
      store(b.create<arith::AddFOp>(p.im, q.im), of(1), mask);
      store(b.create<arith::SubFOp>(p.re, q.re), of(2), mask);
      store(b.create<arith::SubFOp>(p.im, q.im), of(3), mask);
    };
    auto below = [&](Value p, Value q) -> Value {
      return b.create<arith::CmpIOp>(arith::CmpIPredicate::ult, p, q);
    };
    loop(line, end, 1, [&](Value l) {
      SmallVector<Value> where(extents.size());
      unravel(l, 0, axis, where);
      loop(first, last, width, [&](Value j) {
        auto to = [&](Value i) {
          return at(x, add(mul(sub(l, line), TERMS), sub(i, first)));
        };
        Value next = add(j, index(width));
        // All of a register have another, in front of which they lie.
        Value good = b.create<arith::AndIOp>(
            below(mul(next, 2), add(reach, index(2))), below(sub(reach, j), extents[axis]));
        good = b.create<arith::AndIOp>(good, below(next, add(last, index(1))));
        when(good,
             [&] {
               Pair p = product(where, axis, j, {}, {});
               Pair q = product(where, axis, sub(add(reach, index(1)), next), {}, {});
               put(p, {b.create<vector::ShuffleOp>(q.re, q.re, turned),
                       b.create<vector::ShuffleOp>(q.im, q.im, turned)},
                   to(j), {});
             },
             [&] {
               loop(j, least(next, last), 1, [&](Value i) {
                 Value one = lanes(index(1)), other = sub(reach, i);
                 Value two = b.create<arith::AndIOp>(below(i, other),
                                                     below(other, extents[axis]));
                 Pair p = product(where, axis, i, masks(index(1)), one);
                 Pair q = product(where, axis, b.create<arith::SelectOp>(two, other, i),
                                  masks(index(1)), one);
                 q = {b.create<arith::SelectOp>(two, q.re, zero()),
                      b.create<arith::SelectOp>(two, q.im, zero())};
                 put(p, q, to(i), one);
               });
             });
      });
    });
  }

  /// A matrix that is its own mirror image, as `CardMatrix::tiled` has it: two of half
  /// the size each way, whose results `half` holds for some lines.
  void runMirrored(bool sumsOn, bool termsOn) {
    Value every = sums, all = terms, one = index(1);
    Value reach = sumsOn ? every : sub(every, one), far = termsOn ? all : sub(all, one);
    auto half = [&](Value n) { return add(b.create<arith::DivUIOp>(n, index(2)), one); };
    auto below = [&](Value p, Value q) -> Value {
      return b.create<arith::CmpIOp>(arith::CmpIPredicate::ult, p, q);
    };
    auto number = [&](Value k, Value j) -> Value {
      Value i = adjoint ? add(mul(j, every), k) : add(mul(k, all), j);
      return b.create<LLVM::LoadOp>(real, at(w, i), bytes());
    };
    sums = half(reach), terms = half(far);
    Value rooms[2], panels[2];
    for (int64_t h = 0; h < 2; ++h) {
      rooms[h] = packed([&](Value k, Value j) -> SmallVector<Value> {
        // One of the two may be missing at an end.
        Value r = sub(reach, k), t = sub(far, j), has = below(t, all);
        r = b.create<arith::SelectOp>(below(r, every), r, k);
        Value p = number(k, j);
        Value q = number(b.create<arith::SelectOp>(has, k, r),
                         b.create<arith::SelectOp>(has, t, j));
        Value v = h ? b.create<arith::SubFOp>(p, q).getResult()
                    : b.create<arith::AddFOp>(p, q).getResult();
        return {b.create<arith::MulFOp>(
            v, b.create<arith::ConstantOp>(b.getFloatAttr(real, 0.5)))};
      });
      panels[h] = pointer(rooms[h]);
    }
    threads(up(outer, LINES), [&](Value part) {
      Value line = mul(part, LINES), result = out;
      Value end = least(add(line, index(LINES)), outer);
      Value own = b.create<memref::AllocOp>(MemRefType::get({4 * LINES * TERMS}, real),
                                            ValueRange(), b.getI64IntegerAttr(64));
      Value kept = b.create<memref::AllocOp>(MemRefType::get({ShapedType::kDynamic}, real),
                                             ValueRange{mul(sums, 4 * LINES)},
                                             b.getI64IntegerAttr(64));
      Value x = pointer(own), y = pointer(kept);
      auto of = [&](int64_t h) { return at(y, mul(sums, h * 2 * LINES)); };
      loop(index(0), terms, TERMS, [&](Value first) {
        Value last = least(add(first, index(TERMS)), terms), go = later(first);
        gatherMirrored(line, end, first, last, far, x);
        for (int64_t h = 0; h < 2; ++h) {
          Value from = at(x, index(h * 2 * LINES * TERMS));
          out = of(h);
          loop(index(0), sums, width, [&](Value k) {
            Value panel = at(panels[h], mul(k, terms));
            auto lines = [&](Pair masks) {
              Value count = sub(end, line), whole = down(count, side);
              loop(index(0), whole, side, [&](Value l) {
                along(side, l, index(0), panel, from, first, last, k, masks, go);
              });
              loop(whole, count, 1, [&](Value l) {
                along(1, l, index(0), panel, from, first, last, k, masks, go);
              });
            };
            Value left = sub(sums, k);
            when(b.create<arith::CmpIOp>(arith::CmpIPredicate::uge, left, index(width)),
                 [&] { lines({}); }, [&] { lines(masks(left)); });
          });
        }
      });
      out = result;
      loop(line, end, 1, [&](Value l) {
        Value to = at(out, mul(mul(l, every), 2));
        Value e = at(of(0), mul(mul(sub(l, line), sums), 2));
        Value o = at(of(1), mul(mul(sub(l, line), sums), 2));
        auto part = [&](Value p, Value i) -> Value {
          return b.create<LLVM::LoadOp>(real, at(p, i), bytes());
        };
        loop(index(0), mul(sums, 2), 1, [&](Value i) {
          b.create<LLVM::StoreOp>(b.create<arith::AddFOp>(part(e, i), part(o, i)),
                                  at(to, i), bytes());
        });
        // Those whose other is there, and not themselves.
        Value half = b.create<arith::DivUIOp>(add(reach, one), index(2));
        loop(index(sumsOn ? 1 : 0), half, 1, [&](Value k) {
          for (int64_t im = 0; im < 2; ++im) {
            Value i = add(mul(k, 2), index(im));
            Value there = add(mul(sub(reach, k), 2), index(im));
            b.create<LLVM::StoreOp>(b.create<arith::SubFOp>(part(e, i), part(o, i)),
                                    at(to, there), bytes());
          }
        });
      });
      b.create<memref::DeallocOp>(kept);
      b.create<memref::DeallocOp>(own);
    });
    for (Value room : rooms)
      b.create<memref::DeallocOp>(room);
    sums = every, terms = all;
  }
};

/// The same for a card, whose threads have registers and no lanes.  A thread keeps
/// some sums k in registers, for some neighbours in front of the axis where those
/// share entries of the matrix, so that one read serves several products.
/// Neighbouring threads take neighbouring places, which one access to the card's
/// memory serves.
struct CardMatrix {
  /// Threads of a block (_CUDA in _compile.py).
  static constexpr int64_t BLOCK = 256;

  ImplicitLocOpBuilder b;
  Factors &factors;
  int64_t axis, rank;
  bool adjoint, complexWeights, varies;
  Value w, out, sums, terms;
  int64_t kept, sharing, along, held; // see the pass's options
  /// Whether the matrix is its own mirror image, and where the middles lie: on a place
  /// (i and n - i belong together) or between two (i and n - 1 - i).
  bool mirrored = false, sumsOn = false, termsOn = false;

  Value index(int64_t n) { return b.create<arith::ConstantIndexOp>(n); }

  /// The factors' product where the loops of the linalg.generic are at `at`.
  Pair product(ArrayRef<Value> at) {
    IRMapping seen;
    linalg::GenericOp op = factors.op;
    for (unsigned i : factors.inputs) {
      SmallVector<Value> place;
      AffineMap map = op.getMatchingIndexingMap(op.getDpsInputOperand(i));
      for (unsigned r = 0; r < map.getNumResults(); ++r)
        place.push_back(at[map.getDimPosition(r)]);
      seen.map(op.getRegion().getArgument(i),
               b.create<memref::LoadOp>(op.getInputs()[i], place));
    }
    std::function<Value(Value)> made = [&](Value v) -> Value {
      if (seen.contains(v) || isa<BlockArgument>(v))
        return seen.lookup(v);
      Operation *def = v.getDefiningOp();
      for (Value operand : def->getOperands())
        made(operand);
      b.clone(*def, seen);
      return seen.lookup(v);
    };
    Value re = made(factors.re);
    return {re, made(factors.im)};
  }

  /// sum + f v, with the matrix conjugate in the adjoint.
  Pair accumulate(Pair sum, Pair f, Pair v) {
    auto joined = [&](Value s, Value p, Value q, bool minus) -> Value {
      Value made = b.create<arith::MulFOp>(p, q);
      return minus ? b.create<arith::SubFOp>(s, made).getResult()
                   : b.create<arith::AddFOp>(s, made).getResult();
    };
    sum = {joined(sum.re, f.re, v.re, false), joined(sum.im, f.re, v.im, false)};
    if (f.im)
      sum = {joined(sum.re, f.im, v.im, !adjoint),
             joined(sum.im, f.im, v.re, adjoint)};
    return sum;
  }

  static Value tiles(ImplicitLocOpBuilder &b, Value n, int64_t size) {
    if (size == 1)
      return n;
    Value more = b.create<arith::ConstantIndexOp>(size - 1);
    return b.create<arith::DivUIOp>(b.create<arith::AddIOp>(n, more),
                                    b.create<arith::ConstantIndexOp>(size));
  }

  /// The matrix with its sums last, a register of terms j for neighbouring k.
  Value turned() {
    Value table = b.create<memref::AllocOp>(
        MemRefType::get({ShapedType::kDynamic, ShapedType::kDynamic},
                        cast<MemRefType>(w.getType()).getElementType()),
        ValueRange{terms, sums});
    b.create<scf::ParallelOp>(
        ValueRange{index(0), index(0)}, ValueRange{terms, sums},
        ValueRange{index(1), index(1)}, [&](OpBuilder &in, Location l, ValueRange at) {
          Value v = in.create<memref::LoadOp>(l, w, ValueRange{at[1], at[0]});
          in.create<memref::StoreOp>(l, v, table, at);
        });
    return table;
  }

  void run() {
    const bool last = axis == rank - 1;
    // Along the axis itself neighbouring threads have neighbouring k, so many each;
    // elsewhere they have neighbouring places behind it, and a thread several k.
    const int64_t rows = last ? along : kept;
    Value table = last && !adjoint ? turned() : w;
    const int64_t front = axis == 0 ? 1 : last ? kept : varies ? sharing : 1;
    SmallVector<Value> to;
    for (int64_t d = 0; d < rank; ++d)
      to.push_back(b.create<memref::DimOp>(out, d));
    auto tiles = [&](Value n, int64_t size) { return CardMatrix::tiles(b, n, size); };
    // The places the matrix varies over, or all those behind the axis, a block of
    // threads at a time: the blocks that read the same data run together, and find
    // it in the card's cache.
    const int64_t trail = cast<MemRefType>(w.getType()).getRank() - 2;
    const int64_t behind = last ? rank : varies ? rank - trail : axis + 1;
    Value places = index(1);
    for (int64_t d = behind; d < rank; ++d)
      places = b.create<arith::MulIOp>(places, to[d]);
    Value chunks = tiles(places, BLOCK);
    Value chunk = b.create<arith::DivUIOp>(
        b.create<arith::AddIOp>(places,
                                b.create<arith::SubIOp>(chunks, index(1))),
        chunks);
    enum { CHUNK = -1, THREAD = -2 };
    SmallVector<int64_t> loops;
    if (varies)
      loops.append({CHUNK, axis});
    for (int64_t d = 0; d < axis; ++d)
      loops.push_back(d);
    if (varies)
      for (int64_t d = axis + 1; d < behind; ++d)
        loops.push_back(d);
    else if (last)
      loops.push_back(axis);
    else
      loops.append({CHUNK, axis});
    if (!last)
      loops.push_back(THREAD);
    auto size = [&](int64_t d) {
      return d == axis ? rows : d == axis - 1 ? front : 1;
    };
    SmallVector<Value> counts;
    for (int64_t d : loops)
      counts.push_back(d == CHUNK    ? chunks
                       : d == THREAD ? chunk
                                     : tiles(to[d], size(d)));
    SmallVector<Value> from(loops.size(), index(0)), step(loops.size(), index(1));
    b.create<scf::ParallelOp>(
        from, counts, step, [&](OpBuilder &in, Location l, ValueRange n) {
          OpBuilder::InsertionGuard guard(b);
          b.setInsertionPoint(in.getInsertionBlock(), in.getInsertionPoint());
          SmallVector<Value> at(rank);
          Value place = index(0);
          for (auto [i, d] : llvm::enumerate(loops)) {
            if (d == CHUNK)
              place = b.create<arith::AddIOp>(
                  place, b.create<arith::MulIOp>(n[i], chunk));
            else if (d == THREAD)
              place = b.create<arith::AddIOp>(place, n[i]);
            else
              at[d] = size(d) == 1
                          ? n[i]
                          : b.create<arith::MulIOp>(n[i], index(size(d)));
          }
          if (last)
            return tile(at, to, rows, front, table);
          auto only = b.create<scf::IfOp>(
              b.create<arith::CmpIOp>(arith::CmpIPredicate::ult, place, places),
              false);
          b.setInsertionPointToStart(only.thenBlock());
          for (int64_t d = rank; --d > behind;) {
            at[d] = b.create<arith::RemUIOp>(place, to[d]);
            place = b.create<arith::DivUIOp>(place, to[d]);
          }
          at[behind] = place;
          tile(at, to, rows, front, table);
        });
    if (table != w)
      b.create<memref::DeallocOp>(table);
  }

  /// Along the last axis, for a matrix larger than a processor's own cache: a block of 256
  /// threads, `down` by `across`, makes 16 `rows` sums of 64 lines, `rows` of `kept` a
  /// thread.  It copies the data and the entries of some terms into shared memory, and
  /// multiplies there, as Goto's matrix product does with a processor's caches.  Read as
  /// they are needed, each term has the threads wait for the card's memory once; here
  /// they wait once for `held` terms, 32.
  ///
  /// A matrix that is its own mirror image, w[k, j] = w[K - k, J - j], is two of half the
  /// size each way: with e and o the halves of w[k, j] + w[k, J - j] and of their
  /// difference, y[k] = sum_j e (x[j] + x[J - j]) + o (x[j] - x[J - j]), and y[K - k]
  /// has the second part with the other sign.  `rows` counts such pairs of sums.
  void tiled(int64_t rows) {
    const int64_t across = 16, down = BLOCK / across;
    const int64_t halves = mirrored ? 2 : 1;
    const int64_t parts = complexWeights || mirrored ? 2 : 1;
    const int64_t some = held / halves, lines = kept * across;
    // Neighbouring terms lie a pair, and an entry, further than a power of two, so that
    // the 32 threads that write a line's terms at once meet different banks.
    const int64_t next = lines + 1, nextEntry = down + 1;
    Type real = cast<ComplexType>(cast<MemRefType>(out.getType()).getElementType())
                    .getElementType();
    auto pair = VectorType::get({2 * halves}, real), wide = VectorType::get({rows * parts}, real);
    auto space = gpu::AddressSpaceAttr::get(b.getContext(), gpu::AddressSpace::Workgroup);
    auto shared = [&](int64_t n, Type of) -> Type {
      return MemRefType::get({n}, of, MemRefLayoutAttrInterface{}, space);
    };
    auto add = [&](Value x, Value y) -> Value { return b.create<arith::AddIOp>(x, y); };
    auto mul = [&](Value x, int64_t n) -> Value {
      return n == 1 ? x : b.create<arith::MulIOp>(x, index(n)).getResult();
    };
    auto div = [&](Value x, Value y) -> Value { return b.create<arith::DivUIOp>(x, y); };
    auto rem = [&](Value x, Value y) -> Value { return b.create<arith::RemUIOp>(x, y); };
    auto below = [&](Value x, Value y) -> Value {
      return b.create<arith::CmpIOp>(arith::CmpIPredicate::ult, x, y);
    };
    SmallVector<Value> to;
    for (int64_t d = 0; d < rank; ++d)
      to.push_back(b.create<memref::DimOp>(out, d));
    Value one = index(1), zero = index(0);
    // Pairs that lie on each other have their first place up to the middle.
    auto last = [&](Value n, bool on) -> Value {
      return on ? n : b.create<arith::SubIOp>(n, one).getResult();
    };
    Value lastSum = last(sums, sumsOn), lastTerm = last(terms, termsOn);
    auto half = [&](Value n) -> Value { return add(div(n, index(2)), one); };
    Value sums = mirrored ? half(lastSum) : this->sums;
    Value terms = mirrored ? half(lastTerm) : this->terms;
    Value lineBlocks = tiles(b, to[axis - 1], lines), blocks = lineBlocks;
    for (int64_t d = 0; d < axis - 1; ++d)
      blocks = b.create<arith::MulIOp>(blocks, to[d]);
    // The card starts the blocks of all sums of some lines side by side, so that they
    // find those lines in its cache; it would read them for each tile of sums otherwise.
    auto launch = b.create<gpu::LaunchOp>(
        tiles(b, sums, down * rows), blocks, one, index(across), index(down), one, Value(),
        Type(), ValueRange(), TypeRange{shared(some * next, pair), shared(some * nextEntry, wide)});
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(&launch.getBody().front());
    Value data = launch.getWorkgroupAttributions()[0];
    Value entries = launch.getWorkgroupAttributions()[1];
    Value ofLines = launch.getThreadIds().x, ofSums = launch.getThreadIds().y;
    Value place = launch.getBlockIds().y;
    SmallVector<Value> at(rank);
    Value firstLine = mul(rem(place, lineBlocks), lines);
    place = div(place, lineBlocks);
    for (int64_t d = axis - 1; d-- > 0;) {
      at[d] = d ? rem(place, to[d]) : place;
      if (d)
        place = div(place, to[d]);
    }
    Value firstSum = mul(launch.getBlockIds().x, down * rows);
    Value thread = add(mul(ofSums, across), ofLines);
    Value nothing = b.create<arith::ConstantOp>(b.getFloatAttr(real, 0.0));

    // `made` gives an element and where it goes.  Written out whole, the loop would take
    // twice the registers of the sums, so its count comes from the launch, not as a
    // constant.  Two or four elements read at once were slower on an A40.
    using Element = std::pair<Value, Value>;
    auto each = [&](int64_t n, Value to, function_ref<Element(Value)> made) {
      Value steps = b.create<gpu::BlockDimOp>(gpu::Dimension::x);
      if (n < across)
        steps = b.create<arith::ShRUIOp>(steps, index(llvm::Log2_64(across / n)));
      auto loop = b.create<scf::ForOp>(zero, steps, one);
      OpBuilder::InsertionGuard guard(b);
      b.setInsertionPointToStart(loop.getBody());
      auto [v, at] = made(add(mul(loop.getInductionVar(), BLOCK), thread));
      b.create<memref::StoreOp>(v, to, ValueRange{at});
    };
    // Beyond the end the last place is read again, and zeros taken: no branch, which
    // would wait for the element.
    auto inside = [&](Value i, Value n) -> Value {
      return b.create<arith::MinUIOp>(i, b.create<arith::SubIOp>(n, one));
    };
    auto orZero = [&](Value good, Value v) -> Value {
      return b.create<arith::SelectOp>(
          good, v,
          b.create<arith::ConstantOp>(b.getZeroAttr(cast<VectorType>(v.getType()))));
    };
    auto both = [&](Value x, Value y) -> Value { return b.create<arith::AndIOp>(x, y); };

    auto other = [&](Value n, Value i) -> Value { return b.create<arith::SubIOp>(n, i); };
    auto choose = [&](Value good, Value x, Value y) -> Value {
      return b.create<arith::SelectOp>(good, x, y);
    };
    auto plus = [&](Value x, Value y) -> Value { return b.create<arith::AddFOp>(x, y); };
    auto less = [&](Value x, Value y) -> Value { return b.create<arith::SubFOp>(x, y); };

    SmallVector<Value> start(2 * rows * kept * halves, nothing);
    auto sum = b.create<scf::ForOp>(zero, terms, index(some), start);
    {
      OpBuilder::InsertionGuard guard(b);
      b.setInsertionPointToStart(sum.getBody());
      Value first = sum.getInductionVar();
      // The data, `held` terms of a line at once.
      each(some * lines / BLOCK, data, [&](Value n) -> Element {
        Value t = rem(n, index(some)), l = div(n, index(some));
        Value line = add(firstLine, l), j = add(first, t);
        SmallVector<Value> from(at);
        from[axis - 1] = inside(line, to[axis - 1]);
        from.push_back(inside(j, terms));
        Pair p = product(from);
        Value v = b.create<arith::ConstantOp>(b.getZeroAttr(pair));
        if (mirrored) {
          // A place in the middle, or at an end without its mirror image, is alone.
          Value first = from.back(), there = other(lastTerm, first);
          Value two = both(below(first, there), below(there, this->terms));
          from.back() = choose(two, there, first);
          Pair q = product(from);
          q = {choose(two, q.re, nothing), choose(two, q.im, nothing)};
          v = b.create<vector::InsertOp>(less(p.re, q.re), v, 2);
          v = b.create<vector::InsertOp>(less(p.im, q.im), v, 3);
          p = {plus(p.re, q.re), plus(p.im, q.im)};
        }
        v = b.create<vector::InsertOp>(p.re, v, 0);
        v = b.create<vector::InsertOp>(p.im, v, 1);
        // The lines of a thread are neighbours, those of neighbouring threads side by side.
        Value lies = add(mul(rem(l, index(kept)), across), div(l, index(kept)));
        return {orZero(both(below(line, to[axis - 1]), below(j, terms)), v),
                add(mul(t, next), lies)};
      });
      // The entries, along the matrix's own rows.
      each(some * down / BLOCK, entries, [&](Value n) -> Element {
        Value by = index(adjoint ? down : some), a = rem(n, by), c = div(n, by);
        Value t = adjoint ? c : a, g = adjoint ? a : c;
        Value j = add(first, t), k = add(firstSum, mul(g, rows)), term = inside(j, terms);
        Value all = b.create<arith::ConstantOp>(b.getZeroAttr(wide));
        for (int64_t i = 0; i < rows; ++i) {
          Value row = inside(add(k, index(i)), sums);
          auto entry = [&](Value row, Value term) -> Value {
            return b.create<memref::LoadOp>(w, adjoint ? ValueRange{term, row}
                                                       : ValueRange{row, term});
          };
          Value e = entry(row, term);
          if (mirrored) {
            // The entry of the mirrored term, which is that of the mirrored sum: one of
            // the two may be missing at an end.
            Value t = other(lastTerm, term), r = other(lastSum, row);
            Value has = below(t, this->terms), turned = below(r, this->sums);
            Value f = entry(choose(has, row, choose(turned, r, row)), choose(has, t, term));
            Value by = b.create<arith::ConstantOp>(b.getFloatAttr(real, 0.5));
            auto scaled = [&](Value v) -> Value { return b.create<arith::MulFOp>(by, v); };
            all = b.create<vector::InsertOp>(scaled(plus(e, f)), all, 2 * i);
            all = b.create<vector::InsertOp>(scaled(less(e, f)), all, 2 * i + 1);
            continue;
          }
          if (!complexWeights) {
            all = b.create<vector::InsertOp>(e, all, i);
            continue;
          }
          all = b.create<vector::InsertOp>(b.create<complex::ReOp>(e), all, 2 * i);
          all = b.create<vector::InsertOp>(b.create<complex::ImOp>(e), all, 2 * i + 1);
        }
        return {orZero(below(j, terms), all), add(mul(t, nextEntry), g)};
      });
      b.create<gpu::BarrierOp>();
      auto inner = b.create<scf::ForOp>(zero, index(some), one, sum.getRegionIterArgs());
      {
        OpBuilder::InsertionGuard guard(b);
        b.setInsertionPointToStart(inner.getBody());
        Value t = inner.getInductionVar();
        auto part = [&](Value v, int64_t i) -> Value {
          return b.create<vector::ExtractOp>(v, i);
        };
        Value all = b.create<memref::LoadOp>(entries,
                                             ValueRange{add(mul(t, nextEntry), ofSums)});
        SmallVector<Value> made;
        for (int64_t o = 0; o < kept; ++o) {
          Value lies = add(mul(t, next), add(index(o * across), ofLines));
          Value two = b.create<memref::LoadOp>(data, ValueRange{lies});
          Pair v{part(two, 0), part(two, 1)};
          for (int64_t k = 0; k < rows; ++k) {
            int64_t i = 2 * halves * (o * rows + k);
            if (mirrored) {
              for (int64_t h = 0; h < 2; ++h) {
                Pair a = accumulate({inner.getRegionIterArg(i + 2 * h),
                                     inner.getRegionIterArg(i + 2 * h + 1)},
                                    Pair{part(all, 2 * k + h), Value()},
                                    Pair{part(two, 2 * h), part(two, 2 * h + 1)});
                made.append({a.re, a.im});
              }
              continue;
            }
            Pair f = complexWeights ? Pair{part(all, 2 * k), part(all, 2 * k + 1)}
                                    : Pair{part(all, k), Value()};
            Pair a = accumulate(
                {inner.getRegionIterArg(i), inner.getRegionIterArg(i + 1)}, f, v);
            made.append({a.re, a.im});
          }
        }
        b.create<scf::YieldOp>(made);
      }
      b.create<gpu::BarrierOp>();
      b.create<scf::YieldOp>(inner.getResults());
    }
    Type elem = cast<MemRefType>(out.getType()).getElementType();
    Value line = add(firstLine, mul(ofLines, kept)), k = add(firstSum, mul(ofSums, rows));
    for (int64_t o = 0; o < kept; ++o)
      for (int64_t i = 0; i < rows; ++i) {
        SmallVector<Value> place(at);
        place[axis - 1] = add(line, index(o)), place[axis] = add(k, index(i));
        auto only = b.create<scf::IfOp>(
            both(below(place[axis - 1], to[axis - 1]), below(place[axis], sums)), false);
        OpBuilder::InsertionGuard guard(b);
        b.setInsertionPointToStart(only.thenBlock());
        int64_t n = 2 * halves * (o * rows + i);
        auto put = [&](Value re, Value im) {
          Value v = b.create<complex::CreateOp>(elem, re, im);
          b.create<memref::StoreOp>(v, out, place);
        };
        if (!mirrored) {
          put(sum.getResult(n), sum.getResult(n + 1));
          continue;
        }
        Value re = sum.getResult(n), im = sum.getResult(n + 1);
        Value ore = sum.getResult(n + 2), oim = sum.getResult(n + 3);
        put(plus(re, ore), plus(im, oim));
        Value here = place[axis], there = other(lastSum, here);
        auto two = b.create<scf::IfOp>(
            both(below(here, there), below(there, this->sums)), false);
        b.setInsertionPointToStart(two.thenBlock());
        place[axis] = there;
        put(less(re, ore), less(im, oim));
      }
    b.create<gpu::TerminatorOp>();
  }

  /// The sums of one thread.  Beyond the end it repeats the last ones, which are
  /// not written.
  void tile(SmallVector<Value> at, ArrayRef<Value> to, int64_t rows,
            int64_t front, Value table) {
    auto along = [&](int64_t d, int64_t n) {
      SmallVector<Value> places{at[d]}, inside{Value()};
      Value end = b.create<arith::SubIOp>(to[d], index(1));
      for (int64_t i = 1; i < n; ++i) {
        Value place = b.create<arith::AddIOp>(at[d], index(i));
        inside.push_back(
            b.create<arith::CmpIOp>(arith::CmpIPredicate::ule, place, end));
        places.push_back(b.create<arith::SelectOp>(inside.back(), place, end));
      }
      return std::make_pair(places, inside);
    };
    auto [ks, goodk] = along(axis, rows);
    SmallVector<Value> fronts{Value()}, goodf{Value()};
    if (front > 1)
      std::tie(fronts, goodf) = along(axis - 1, front);
    Type real = cast<ComplexType>(cast<MemRefType>(out.getType()).getElementType())
                    .getElementType();
    Value zero = b.create<arith::ConstantOp>(b.getFloatAttr(real, 0.0));
    SmallVector<Value> start(2 * rows * front, zero);
    auto sum = b.create<scf::ForOp>(index(0), terms, index(1), start);
    {
      OpBuilder::InsertionGuard guard(b);
      b.setInsertionPointToStart(sum.getBody());
      Value j = sum.getInductionVar();
      SmallVector<Pair> f, v;
      for (Value k : ks) {
        SmallVector<Value> entry{k, j};
        if (adjoint || table != w)
          entry = {j, k};
        if (varies)
          entry.append(at.end() - (cast<MemRefType>(w.getType()).getRank() - 2),
                       at.end());
        Value e = b.create<memref::LoadOp>(table, entry);
        if (complexWeights)
          f.push_back({b.create<complex::ReOp>(e), b.create<complex::ImOp>(e)});
        else
          f.push_back({e, Value()});
      }
      for (Value o : fronts) {
        SmallVector<Value> place(at);
        if (o)
          place[axis - 1] = o;
        place[axis] = Value(); // the factors do not depend on k
        place.push_back(j);
        v.push_back(product(place));
      }
      SmallVector<Value> next;
      for (int64_t o = 0; o < front; ++o)
        for (int64_t k = 0; k < rows; ++k) {
          int64_t i = 2 * (o * rows + k);
          Pair a = accumulate({sum.getRegionIterArg(i), sum.getRegionIterArg(i + 1)},
                              f[k], v[o]);
          next.append({a.re, a.im});
        }
      b.create<scf::YieldOp>(next);
    }
    Type elem = cast<MemRefType>(out.getType()).getElementType();
    for (int64_t o = 0; o < front; ++o)
      for (int64_t k = 0; k < rows; ++k) {
        SmallVector<Value> place(at);
        if (fronts[o])
          place[axis - 1] = fronts[o];
        place[axis] = ks[k];
        int64_t i = 2 * (o * rows + k);
        auto store = [&] {
          Value v = b.create<complex::CreateOp>(elem, sum.getResult(i),
                                                sum.getResult(i + 1));
          b.create<memref::StoreOp>(v, out, place);
        };
        Value inside = goodk[k];
        if (goodf[o])
          inside = inside ? b.create<arith::AndIOp>(inside, goodf[o]).getResult()
                          : goodf[o];
        if (!inside) {
          store();
          continue;
        }
        auto only = b.create<scf::IfOp>(inside, false);
        OpBuilder::InsertionGuard guard(b);
        b.setInsertionPointToStart(only.thenBlock());
        store();
      }
  }

  /// Whether no factor changes along the axis of the sums k.
  bool possible() {
    for (unsigned i : factors.inputs) {
      AffineMap map = factors.op.getMatchingIndexingMap(
          factors.op.getDpsInputOperand(i));
      if (!map.isProjectedPermutation())
        return false;
      for (unsigned r = 0; r < map.getNumResults(); ++r)
        if (int64_t(map.getDimPosition(r)) == axis)
          return false;
    }
    return true;
  }
};

struct LowerMatrixPass
    : PassWrapper<LowerMatrixPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerMatrixPass)
  LowerMatrixPass() = default;
  LowerMatrixPass(const LowerMatrixPass &other) : PassWrapper(other) {}
  Option<bool> card{*this, "card",
                    llvm::cl::desc("For the threads of a card, not for lanes"),
                    llvm::cl::init(false)};
  Option<int64_t> lanes{*this, "lanes",
                        llvm::cl::desc("Reals in a register of the processor"),
                        llvm::cl::init(16)};
  Option<int64_t> rows{*this, "rows",
                       llvm::cl::desc("Sums a processor keeps in registers"),
                       llvm::cl::init(4)};
  Option<int64_t> sums{*this, "sums",
                       llvm::cl::desc("Sums of a card's thread, and lines where the "
                                      "axis is the last one"),
                       llvm::cl::init(4)};
  // On an A40 4 sums of 4 coils, 121 registers, take 0.18, 0.31 and 0.28 ms for the
  // matrices of a field map at 136, 270 and 432 terms; of 2 coils, 72 registers, 0.27,
  // 0.49 and 0.48: the matrices are larger than the cache, and each pass reads them all.
  Option<int64_t> coils{*this, "coils",
                        llvm::cl::desc("Coils of a card's thread whose places have "
                                       "a matrix each"),
                        llvm::cl::init(4)};
  // For each of 4 lines one sum reads 5 numbers for 8 products, 4 sums 8 for 32: 310
  // sums of 620 terms for 6528 lines take 1.43 ms on an A40 with 1, 0.99 with 2, 0.76
  // with 4.
  Option<int64_t> along{*this, "along",
                        llvm::cl::desc("Sums a card's thread keeps of each of its "
                                       "lines where the axis is the last one"),
                        llvm::cl::init(4)};
  // An A40, ms by strips and by tiles: 0.112 and 0.069 at 156 sums of 312 terms, 0.76
  // and 0.56 at 310 of 620, 2.09 and 1.15 at 400 of 800, 3.55 and 1.81 at 496 of 992.
  // Nothing smaller is timed.
  Option<int64_t> tiles{*this, "tiles",
                        llvm::cl::desc("Numbers of a matrix along the last axis from "
                                       "which a block of threads copies tiles of it into "
                                       "shared memory; 0: never"),
                        llvm::cl::init(40000)};
  // By 8 sums, ms: 0.101, 0.56, 1.04 and 1.62.  The adjoint, whose entries of a thread
  // lie side by side, gains nothing.
  Option<int64_t> deep{*this, "deep",
                       llvm::cl::desc("Numbers of a real matrix, forward, from which a "
                                      "thread keeps 8 sums of each line in a tile, not "
                                      "4; 0: never"),
                       llvm::cl::init(250000)};
  // An A40, ms by 2 and by 4 pairs: 0.061 and 0.077 at 156 sums of 312 terms, 0.50 and
  // 0.40 at 310 of 620, 0.91 and 0.71 at 400 of 800, 1.42 and 1.08 at 496 of 992.
  Option<int64_t> pairs{*this, "pairs",
                        llvm::cl::desc("Pairs of sums of a card's thread where the matrix "
                                       "is its own mirror image; 0: as any other"),
                        llvm::cl::init(4)};
  Option<int64_t> many{*this, "many",
                       llvm::cl::desc("Numbers of such a matrix from which a thread has "
                                      "`pairs` of them, not 2"),
                       llvm::cl::init(100000)};
  Option<int64_t> held{*this, "held",
                       llvm::cl::desc("Terms of a tile a block copies into shared "
                                      "memory at once, a power of two"),
                       llvm::cl::init(32)};
  StringRef getArgument() const final { return "mri-lower-matrix"; }
  StringRef getDescription() const final {
    return "Write products with a matrix along one axis as loops over registers";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, complex::ComplexDialect, gpu::GPUDialect,
                    LLVM::LLVMDialect,
                    memref::MemRefDialect, scf::SCFDialect,
                    vector::VectorDialect>();
  }

  void runOnOperation() override {
    SmallVector<std::pair<linalg::GenericOp, linalg::IndexOp>> found;
    getOperation().walk([&](linalg::IndexOp mark) {
      auto op = dyn_cast<linalg::GenericOp>(mark->getParentOp());
      if (op && mark->hasAttr("mri.matrix") && op.hasPureBufferSemantics())
        found.push_back({op, mark});
    });
    for (auto [op, mark] : found)
      lower(op, mark);
  }

  /// Leaves alone what it has no loops for: they are written as others are.
  void lower(linalg::GenericOp op, linalg::IndexOp mark) {
    Value out = op.getOutputs()[0], w = op.getInputs().back();
    auto wt = cast<MemRefType>(w.getType());
    auto ot = cast<MemRefType>(out.getType());
    auto elem = dyn_cast<ComplexType>(ot.getElementType());
    if (!elem || !wt.getLayout().isIdentity() || !ot.getLayout().isIdentity())
      return;
    Type real = elem.getElementType(), given = wt.getElementType();
    auto weights = dyn_cast<ComplexType>(given);
    if ((weights ? weights.getElementType() : given) != real)
      return;
    const int64_t axis = cast<IntegerAttr>(mark->getAttr("mri.matrix")).getInt();
    auto before = mark->getAttrOfType<IntegerAttr>("mri.over");
    const int64_t over = before ? before.getInt() : 0;
    const int64_t rank = ot.getRank(), trail = wt.getRank() - 2 - over;
    // One sum for every place of the output, and nothing else that is summed.
    auto reads = [&](OpOperand *operand, ArrayRef<int64_t> dims) {
      AffineMap map = op.getMatchingIndexingMap(operand);
      if (!map.isProjectedPermutation() || map.getNumResults() != dims.size())
        return false;
      for (auto [i, d] : llvm::enumerate(dims))
        if (int64_t(map.getDimPosition(i)) != d)
          return false;
      return true;
    };
    const bool adjoint = mark->hasAttr("mri.adjoint");
    SmallVector<int64_t> places = llvm::to_vector(llvm::seq<int64_t>(0, rank));
    SmallVector<int64_t> entries(places.begin() + axis - over, places.begin() + axis);
    entries.append({adjoint ? rank : axis, adjoint ? axis : rank});
    entries.append(places.end() - trail, places.end());
    if (op.getNumLoops() != rank + 1 || int64_t(mark.getDim()) != rank ||
        !reads(op.getDpsInitOperand(0), places) ||
        !reads(op.getDpsInputOperand(op.getNumDpsInputs() - 1), entries) ||
        (trail && (axis == rank - 1 || !weights)) || (over && (card || axis == rank - 1)))
      return;

    if (card) {
      Factors factors;
      factors.op = op;
      ImplicitLocOpBuilder b(op.getLoc(), op);
      if (!factors.find(op.getRegion().getArgument(op.getNumDpsInputs() - 1),
                        bool(weights)))
        return;
      CardMatrix made{b,     factors, axis, rank, adjoint, bool(weights), trail > 0,
                      w,     out,     {},   {},   sums, coils, along, held};
      if (!made.possible())
        return;
      if (auto how = mark->getAttrOfType<IntegerAttr>("mri.mirrored"); how && !weights) {
        made.mirrored = axis == rank - 1 && axis > 0 && pairs;
        made.sumsOn = how.getInt() & (adjoint ? 4 : 2);
        made.termsOn = how.getInt() & (adjoint ? 2 : 4);
      }
      made.sums = b.create<memref::DimOp>(out, axis);
      made.terms = b.create<memref::DimOp>(w, adjoint ? 0 : 1);
      if (axis == rank - 1 && axis > 0 && tiles) {
        // With fewer lines most of a block's threads would have none.
        auto least = [&](Value n, int64_t of) -> Value {
          return b.create<arith::CmpIOp>(arith::CmpIPredicate::uge, n,
                                         b.create<arith::ConstantIndexOp>(of));
        };
        Value numbers = b.create<arith::MulIOp>(made.sums, made.terms);
        Value lines = b.create<memref::DimOp>(out, axis - 1);
        auto either = b.create<scf::IfOp>(
            b.create<arith::AndIOp>(least(numbers, tiles), least(lines, 32)), true);
        made.b.setInsertionPointToStart(either.thenBlock());
        if (made.mirrored) {
          auto large = b.create<scf::IfOp>(least(numbers, many), true);
          made.b.setInsertionPointToStart(large.thenBlock());
          made.tiled(pairs);
          made.b.setInsertionPointToStart(large.elseBlock());
          made.tiled(2);
          made.b.setInsertionPointAfter(large);
        } else if (deep && !adjoint && !made.complexWeights) {
          auto large = b.create<scf::IfOp>(least(numbers, deep), true);
          made.b.setInsertionPointToStart(large.thenBlock());
          made.tiled(8);
          made.b.setInsertionPointToStart(large.elseBlock());
        }
        if (!made.mirrored)
          made.tiled(4);
        made.b.setInsertionPointToStart(either.elseBlock());
      }
      made.run();
      op.erase();
      return;
    }

    OpBuilder at(op);
    // Half as many numbers of double precision fill a register.
    const int64_t width = real.isF64() ? std::max<int64_t>(lanes / 2, 2) : lanes;
    Matrix made(op.getLoc(), at, real, width, rows);
    made.adjoint = adjoint;
    made.varies = trail > 0;
    made.complexWeights = bool(weights);
    made.factors.op = op;
    if (!made.factors.find(op.getRegion().getArgument(op.getNumDpsInputs() - 1),
                           made.complexWeights))
      return;
    made.axis = axis;
    made.last = axis == rank - 1 ? axis : trail ? rank - trail : axis + 1;
    made.extents.resize(rank);
    if (!made.reads(made.last))
      return;
    for (int64_t d = 0; d < rank; ++d)
      made.extents[d] = made.b.create<memref::DimOp>(out, d);
    made.sums = made.extents[axis];
    made.terms = made.extents[axis] =
        made.b.create<memref::DimOp>(w, over + (made.adjoint ? 0 : 1));
    auto extent = [&](int64_t from, int64_t to) {
      Value n = made.index(1);
      for (int64_t d = from; d < to; ++d)
        n = made.mul(n, made.extents[d]);
      return n;
    };
    made.outer = extent(0, axis);
    if (over)
      made.overs = extent(axis - over, axis);
    made.w = made.pointer(w);
    made.out = made.pointer(out);
    Value along; // the places a register runs over
    if (axis == rank - 1) {
      along = made.sums;
    } else {
      made.mid = extent(axis + 1, made.last);
      along = made.tail = extent(made.last, rank);
    }
    // Processors without masks write a part of a register number by number.
    made.when(
        made.b.create<arith::CmpIOp>(arith::CmpIPredicate::ult, along,
                                     made.index(std::max<int64_t>(made.width / 2, 4))),
        [&] { made.b.clone(*op); },
        [&] {
          auto how = mark->getAttrOfType<IntegerAttr>("mri.mirrored");
          if (axis == rank - 1 && how && !weights)
            return made.runMirrored(how.getInt() & (adjoint ? 4 : 2),
                                    how.getInt() & (adjoint ? 2 : 4));
          if (axis == rank - 1)
            return made.runAlong();
          if (!made.varies)
            return made.runAcross();
          Value alike = over ? extent(0, axis - over) : made.outer;
          made.when(made.b.create<arith::CmpIOp>(arith::CmpIPredicate::ult,
                                                 made.mul(alike, made.mid),
                                                 made.index(SHARED)),
                    [&] { made.runAcross(); }, [&] { made.runVarying(); });
        });
    op.erase();
  }
};

} // namespace

void mrlang::mri::registerMatrixPasses() {
  PassRegistration<LowerMatrixPass>();
}
