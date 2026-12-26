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
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Builders.h"

namespace mrlang::mri {
using namespace mlir;

/// Arithmetic on the number type (a scalar, or a vector of lanes).
struct Math {
  OpBuilder &b;
  Location loc;
  FloatType real;
  int64_t lanes;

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
  Value mul(Value x, Value y) const { return b.create<arith::MulFOp>(loc, x, y, fast()); }
  Value add(Value x, Value y) const { return b.create<arith::AddFOp>(loc, x, y, fast()); }
  Value sub(Value x, Value y) const { return b.create<arith::SubFOp>(loc, x, y, fast()); }
  /// |x|, spelled out: math.absf becomes a library call on a card.
  Value magnitude(Value x) {
    Value below = b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OLT, x, cst(0.0));
    return b.create<arith::SelectOp>(loc, below, neg(x), x);
  }
  Value neg(Value x) const { return b.create<arith::NegFOp>(loc, x); }
  Value mad(Value x, Value y, Value z) const { return add(mul(x, y), z); }

  Value iadd(Value x, Value y) const { return b.create<arith::AddIOp>(loc, x, y); }
  Value isub(Value x, Value y) const { return b.create<arith::SubIOp>(loc, x, y); }
  Value imul(Value x, Value y) const { return b.create<arith::MulIOp>(loc, x, y); }
  Value less(Value x, Value y) const {
    return b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, x, y);
  }
  Value select(Value c, Value x, Value y) const {
    return b.create<arith::SelectOp>(loc, c, x, y);
  }

  /// exp(x) and exp(x) - 1 for x <= 0.  The second keeps its accuracy near
  /// zero, where the first loses the difference.
  std::pair<Value, Value> expAndExpm1(Value x) const {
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

  std::pair<Value, Value> sincos(Value x) const {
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

} // namespace mrlang::mri
