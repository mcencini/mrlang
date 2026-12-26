//===- Arithmetic.h - numbers in emitted loops ----------------------------===//
//
// What the emitters write for one number, or for a vector of them.  Sines and
// exponentials in single precision are written out: on a card math.sin is a call
// of a function that only a library of NVIDIA's compiler has, and on a processor
// one of the C library for every number.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Matchers.h"

#include <vector>

namespace mrlang::mri {
using namespace mlir;

/// What was computed from what, in order, so that it can be walked back: each
/// result with the numbers it moves with, and by how much.
struct Tape {
  enum How { SAME, MINUS, TIMES, LESS, WHERE, UNLESS }; // 1, -1, by, -by, by a mask
  struct Term {
    Value of;
    How how;
    Value by = {};
  };
  struct Entry {
    Value result;
    SmallVector<Term, 2> terms;
  };
  std::vector<Entry> entries;
};

/// Arithmetic on the number type (a scalar, or a vector of lanes).
struct Math {
  OpBuilder &b;
  Location loc;
  FloatType real;
  int64_t lanes;
  Tape *tape = nullptr; // written while there is one
  /// Exponentials and sines of the step walked back before, for one that has the
  /// same: they are worked out where `fresh` says so.
  struct Memory {
    Value cells, fresh;
    int64_t used = 0;
  };
  static constexpr int64_t REMEMBERED = 64;
  Memory *memory = nullptr;

  Value note(Value result, ArrayRef<Tape::Term> terms) const {
    if (tape)
      tape->entries.push_back({result, SmallVector<Tape::Term, 2>(terms)});
    return result;
  }

  Type number() const {
    return lanes > 1 ? Type(VectorType::get({lanes}, real)) : Type(real);
  }
  Type integer() const {
    Type i32 = b.getI32Type();
    return lanes > 1 ? Type(VectorType::get({lanes}, i32)) : i32;
  }
  arith::FastMathFlagsAttr fast() const {
    return arith::FastMathFlagsAttr::get(b.getContext(),
                                         arith::FastMathFlags::contract);
  }
  Value cst(double v) const {
    TypedAttr a = b.getFloatAttr(real, v);
    if (lanes > 1)
      a = SplatElementsAttr::get(cast<ShapedType>(number()), a);
    return b.create<arith::ConstantOp>(loc, a);
  }
  Value icst(int32_t v) const {
    TypedAttr a = b.getI32IntegerAttr(v);
    if (lanes > 1)
      a = SplatElementsAttr::get(cast<ShapedType>(integer()), a);
    return b.create<arith::ConstantOp>(loc, a);
  }
  Value index(int64_t v) const {
    return b.create<arith::ConstantIndexOp>(loc, v);
  }
  Value splat(Value scalar) const {
    return lanes > 1
               ? Value(b.create<vector::BroadcastOp>(loc, number(), scalar))
               : scalar;
  }
  Value mul(Value x, Value y) const {
    return note(b.create<arith::MulFOp>(loc, x, y, fast()),
                {{x, Tape::TIMES, y}, {y, Tape::TIMES, x}});
  }
  Value add(Value x, Value y) const {
    return note(b.create<arith::AddFOp>(loc, x, y, fast()),
                {{x, Tape::SAME}, {y, Tape::SAME}});
  }
  Value sub(Value x, Value y) const {
    return note(b.create<arith::SubFOp>(loc, x, y, fast()),
                {{x, Tape::SAME}, {y, Tape::MINUS}});
  }
  Value div(Value x, Value y) const {
    Value q = b.create<arith::DivFOp>(loc, x, y, fast());
    if (!tape)
      return q;
    Value each = b.create<arith::DivFOp>(loc, cst(1.0), y, fast());
    Value slope = b.create<arith::MulFOp>(loc, q, each, fast());
    return note(q, {{x, Tape::TIMES, each}, {y, Tape::LESS, slope}});
  }
  /// |x|, spelled out: math.absf becomes a library call on a card.
  Value magnitude(Value x) const {
    Value below = b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OLT, x, cst(0.0));
    return select(below, neg(x), x);
  }
  Value neg(Value x) const {
    return note(b.create<arith::NegFOp>(loc, x), {{x, Tape::MINUS}});
  }
  Value mad(Value x, Value y, Value z) const { return add(mul(x, y), z); }

  Value iadd(Value x, Value y) const { return b.create<arith::AddIOp>(loc, x, y); }
  Value isub(Value x, Value y) const { return b.create<arith::SubIOp>(loc, x, y); }
  Value imul(Value x, Value y) const { return b.create<arith::MulIOp>(loc, x, y); }
  Value less(Value x, Value y) const {
    return b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, x, y);
  }
  Value select(Value c, Value x, Value y) const {
    return note(b.create<arith::SelectOp>(loc, c, x, y),
                {{x, Tape::WHERE, c}, {y, Tape::UNLESS, c}});
  }

  /// exp(x) and exp(x) - 1 for x <= 0.  The second keeps its accuracy near
  /// zero, where the first loses the difference.
  std::pair<Value, Value> expAndExpm1(Value x) const {
    Math plain = *this;
    plain.tape = nullptr;
    auto [e, less1] = once([&] { return plain.expanded(x); });
    note(e, {{x, Tape::TIMES, e}}), note(less1, {{x, Tape::TIMES, e}});
    return {e, less1};
  }
  std::pair<Value, Value> sincos(Value x) const {
    Math plain = *this;
    plain.tape = nullptr;
    auto [s, c] = once([&] { return plain.wave(x); });
    note(s, {{x, Tape::TIMES, c}}), note(c, {{x, Tape::LESS, s}});
    return {s, c};
  }

private:
  template <class F> std::pair<Value, Value> once(F &&body) const {
    if (!tape || !memory || !memory->fresh || memory->used + 2 > REMEMBERED)
      return body();
    Value at[2];
    for (Value &place : at)
      place = b.create<arith::ConstantIndexOp>(loc, memory->used++);
    auto anew = b.create<scf::IfOp>(loc, memory->fresh, /*withElse=*/false);
    {
      OpBuilder::InsertionGuard guard(b);
      b.setInsertionPointToStart(anew.thenBlock());
      auto [x, y] = body();
      b.create<memref::StoreOp>(loc, x, memory->cells, at[0]);
      b.create<memref::StoreOp>(loc, y, memory->cells, at[1]);
    }
    Value x = b.create<memref::LoadOp>(loc, memory->cells, at[0]);
    Value y = b.create<memref::LoadOp>(loc, memory->cells, at[1]);
    return {x, y};
  }
  std::pair<Value, Value> expanded(Value x) const {
    if (!real.isF32()) {
      Value e = b.create<math::ExpOp>(loc, x);
      return {e, b.create<math::ExpM1Op>(loc, x)};
    }
    // Not arith.maximumf: on a card that is max.NaN, which needs sm_80.
    // Written like this a NaN still comes out as one.
    x = select(b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OLT, x, cst(-87.0)),
               cst(-87.0), x);
    Value n = b.create<arith::FPToSIOp>(
        loc, integer(), sub(mul(x, cst(1.44269504088896341)), cst(0.5)));
    Value nf = b.create<arith::SIToFPOp>(loc, number(), n);
    Value r = sub(sub(x, mul(nf, cst(0.693359375))), mul(nf, cst(-2.12194440e-4)));
    Value y = cst(1.9875691500e-4);
    for (double c : {1.3981999507e-3, 8.3334519073e-3, 4.1665795894e-2,
                     1.6666665459e-1, 5.0000001201e-1})
      y = mad(y, r, cst(c));
    Value small = add(mul(y, mul(r, r)), r); // exp(r) - 1
    Value bits = b.create<arith::ShLIOp>(loc, iadd(n, icst(127)), icst(23));
    Value scale = b.create<arith::BitcastOp>(loc, number(), bits);
    // 2^n (small + 1) - 1 = 2^n small + (2^n - 1), exact in its last term.
    Value scaled = mul(scale, small);
    return {add(scaled, scale), add(scaled, sub(scale, cst(1.0)))};
  }

  std::pair<Value, Value> wave(Value x) const {
    if (!real.isF32())
      return {b.create<math::SinOp>(loc, x), b.create<math::CosOp>(loc, x)};
    Value half = select(b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OLT, x, cst(0.0)),
                        cst(-0.5), cst(0.5));
    Value q = b.create<arith::FPToSIOp>(
        loc, integer(), add(mul(x, cst(0.636619772367581343)), half));
    Value qf = b.create<arith::SIToFPOp>(loc, number(), q);
    Value r = sub(sub(x, mul(qf, cst(1.5703125))), mul(qf, cst(4.83826794896619e-4)));
    return quadrant(q, r);
  }

public:
  /// Sine and cosine of `r` and `q` quarters of a turn, where `r` is an eighth at most.
  std::pair<Value, Value> quadrant(Value q, Value r) const {
    Value z = mul(r, r);
    Value s = mad(mad(cst(-1.9515295891e-4), z, cst(8.3321608736e-3)), z,
                  cst(-1.6666654611e-1));
    s = add(mul(mul(s, z), r), r);
    Value c = mad(mad(cst(2.443315711809948e-5), z, cst(-1.388731625493765e-3)), z,
                  cst(4.166664568298827e-2));
    c = add(sub(mul(mul(c, z), z), mul(z, cst(0.5))), cst(1.0));
    auto bit = [&](Value v, int32_t mask) {
      return b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne,
                                     b.create<arith::AndIOp>(loc, v, icst(mask)),
                                     icst(0)).getResult();
    };
    Value odd = bit(q, 1);
    Value sine = select(odd, c, s), cosine = select(odd, s, c);
    return {select(bit(q, 2), neg(sine), sine),
            select(bit(iadd(q, icst(1)), 2), neg(cosine), cosine)};
  }
};

/// Cotangents: how a real sum moves with each number on the way to it.
class Cotangents {
public:
  explicit Cotangents(const Math &m) : m(m) { this->m.tape = nullptr; }
  void add(Value v, Value by) {
    Value &sum = held[v];
    sum = sum ? m.add(sum, by) : by;
  }
  /// Of a number the sum does not move with: none.
  Value of(Value v) const { return held.lookup(v); }
  /// From what the tape ends with to what it began with.  The builder stands
  /// where all of it is known.
  void walk(const Tape &tape) {
    for (const Tape::Entry &e : llvm::reverse(tape.entries)) {
      Value c = of(e.result);
      if (!c)
        continue;
      for (const Tape::Term &t : e.terms) {
        if (matchPattern(t.of, m_Constant()))
          continue;
        switch (t.how) {
        case Tape::SAME: add(t.of, c); break;
        case Tape::MINUS: subtract(t.of, c); break;
        case Tape::TIMES: add(t.of, m.mul(c, t.by)); break;
        case Tape::LESS: subtract(t.of, m.mul(c, t.by)); break;
        case Tape::WHERE: add(t.of, m.select(t.by, c, m.cst(0.0))); break;
        case Tape::UNLESS: add(t.of, m.select(t.by, m.cst(0.0), c)); break;
        }
      }
    }
  }

private:
  void subtract(Value v, Value by) {
    Value &sum = held[v];
    sum = sum ? m.sub(sum, by) : m.neg(by);
  }
  Math m;
  DenseMap<Value, Value> held;
};

} // namespace mrlang::mri
