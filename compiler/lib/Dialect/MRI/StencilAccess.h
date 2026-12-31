//===- StencilAccess.h - terms and reads of a stencil ---------------------===//
//
// What a term of `mri.stencil` reads and how it joins a sum, for the emitters that
// write its loops: LowerToLinalg.cpp for any device, WalkStencils.cpp for steps in one
// launch on a card.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "mrlang/Dialect/MRI/LocalStencil.h"
#include "mrlang/Dialect/MRI/MRIOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Complex/IR/Complex.h"
#include "mlir/IR/Builders.h"

namespace mrlang::mri {
using namespace mlir;

inline Type realTypeOf(Type elem) {
  if (auto c = dyn_cast<ComplexType>(elem))
    return c.getElementType();
  return elem;
}

/// `w * v`, or `conj(w) * v`, for a real or complex `w` and `v` of type
/// `elem`.  Complex products are spelled out on real and imaginary parts:
/// the stock lowering of complex.mul emits C99 NaN-recovery code.
/// A stored real value in the type that is computed with.  bf16 is the top
/// half of an f32, so it is widened by a shift, which needs no conversion
/// instruction or library call on any target.
inline Value widen(OpBuilder &b, Location l, Value w, Type real) {
  if (w.getType() == real)
    return w;
  auto from = cast<FloatType>(w.getType());
  auto to = cast<FloatType>(real);
  if (from.isBF16() && to.getWidth() >= 32) {
    Value bits = b.create<arith::BitcastOp>(l, b.getI16Type(), w);
    Value wide = b.create<arith::ExtUIOp>(l, b.getI32Type(), bits);
    Value sixteen = b.create<arith::ConstantOp>(l, b.getI32IntegerAttr(16));
    w = b.create<arith::BitcastOp>(l, b.getF32Type(),
                                   b.create<arith::ShLIOp>(l, wide, sixteen));
    from = cast<FloatType>(w.getType());
    if (from == to)
      return w;
  }
  if (from.getWidth() > to.getWidth())
    return b.create<arith::TruncFOp>(l, real, w);
  return b.create<arith::ExtFOp>(l, real, w);
}

/// w * v (or conj(w) * v).  `w` is complex, or real; `wim`, when given, is
/// the imaginary part of weights stored as pairs of reals (`w` the real one).
inline Value emitProduct(OpBuilder &b, Location l, Value w, Value v, Type elem,
                  bool conjugate, Value wim = {}) {
  if (!isa<ComplexType>(elem))
    return b.create<arith::MulFOp>(l, widen(b, l, w, elem), v);
  Type real = cast<ComplexType>(elem).getElementType();
  Value vr = b.create<complex::ReOp>(l, v);
  Value vi = b.create<complex::ImOp>(l, v);
  Value re, im;
  if (!isa<ComplexType>(w.getType()) && !wim) {
    w = widen(b, l, w, real);
    re = b.create<arith::MulFOp>(l, w, vr);
    im = b.create<arith::MulFOp>(l, w, vi);
  } else {
    Value wr = widen(b, l, wim ? w : Value(b.create<complex::ReOp>(l, w)), real);
    Value wi = widen(b, l, wim ? wim : Value(b.create<complex::ImOp>(l, w)), real);
    if (conjugate)
      wi = b.create<arith::NegFOp>(l, wi);
    re = b.create<arith::SubFOp>(l, b.create<arith::MulFOp>(l, wr, vr),
                                 b.create<arith::MulFOp>(l, wi, vi));
    im = b.create<arith::AddFOp>(l, b.create<arith::MulFOp>(l, wr, vi),
                                 b.create<arith::MulFOp>(l, wi, vr));
  }
  return b.create<complex::CreateOp>(l, elem, re, im);
}

inline Value emitSum(OpBuilder &b, Location l, Value x, Value y, Type elem) {
  if (!isa<ComplexType>(elem))
    return b.create<arith::AddFOp>(l, x, y);
  Value re = b.create<arith::AddFOp>(l, b.create<complex::ReOp>(l, x),
                                     b.create<complex::ReOp>(l, y));
  Value im = b.create<arith::AddFOp>(l, b.create<complex::ImOp>(l, x),
                                     b.create<complex::ImOp>(l, y));
  return b.create<complex::CreateOp>(l, elem, re, im);
}

inline Value emitZero(OpBuilder &b, Location l, Type elem) {
  Type real = realTypeOf(elem);
  Value zero = b.create<arith::ConstantOp>(l, b.getFloatAttr(real, 0.0));
  if (!isa<ComplexType>(elem))
    return zero;
  return b.create<complex::CreateOp>(l, elem, zero, zero);
}

inline stencil::Boundary stencilBoundary(StencilOp op, unsigned axis) {
  if (op.getPeriodic()[axis])
    return stencil::Boundary::Periodic;
  auto clamp = op.getClamp();
  return clamp && (*clamp)[axis] ? stencil::Boundary::Clamp
                                 : stencil::Boundary::Zero;
}

/// Decode the same term records used for structural reach. Unrouted
/// scalar fields have one distinct slot per displacement.
inline stencil::Term stencilTerm(StencilOp op, size_t t) {
  size_t rank = op.getPeriodic().size();
  auto d = op.getOffsets().slice(t * rank, rank);
  stencil::Term term{0, 0, static_cast<int64_t>(t), {d.begin(), d.end()}};
  if (auto routes = op.getRoutes()) {
    term.output = (*routes)[3 * t];
    term.input = (*routes)[3 * t + 1];
    term.slot = (*routes)[3 * t + 2];
  }
  return term;
}

/// The field always lives on the fine grid, including by_weights.
inline int64_t stencilExtent(StencilOp op, unsigned axis) {
  auto field = op.getByWeights() ? cast<RankedTensorType>(op.getGiven().getType())
                                 : op.getType().getDomain();
  return field.getDimSize(axis + op.getRoutes().has_value());
}

inline int64_t stencilStride(StencilOp op, unsigned axis) {
  auto strides = op.getStrides();
  return strides ? std::min((*strides)[axis], stencilExtent(op, axis)) : 1;
}

inline Value stencilAnchor(OpBuilder &b, Location l, StencilOp op, unsigned a,
                    Value point) {
  int64_t s = stencilStride(op, a);
  if (s == 1)
    return point;
  return b.create<arith::MulIOp>(l, point,
                                b.create<arith::ConstantIndexOp>(l, s));
}

/// Project each half-open clamped preimage onto the retained subgrid.
/// A stride past the grid keeps one point. It is cut at the extent, so that
/// a card's divisions of 32 bits hold it, and nothing is added to an endpoint.
inline Value stencilCeiling(OpBuilder &b, Location l, Value endpoint, int64_t s) {
  if (s == 1)
    return endpoint;
  Value step = b.create<arith::ConstantIndexOp>(l, s);
  Value part = b.create<arith::CmpIOp>(
      l, arith::CmpIPredicate::ne, b.create<arith::RemUIOp>(l, endpoint, step),
      b.create<arith::ConstantIndexOp>(l, 0));
  return b.create<arith::AddIOp>(
      l, b.create<arith::DivUIOp>(l, endpoint, step),
      b.create<arith::IndexCastUIOp>(l, b.getIndexType(), part));
}

/// Keep periodic steps in [0,n) and zero-exterior steps in [-n,n].
inline int64_t stencilStep(StencilOp op, int64_t delta, unsigned axis,
                    stencil::Direction direction) {
  int64_t n = stencilExtent(op, axis);
  auto mode = stencilBoundary(op, axis);
  if (mode == stencil::Boundary::Clamp && n == 1)
    return 0;
  int64_t d = stencil::displacement(delta, n, mode, direction);
  return mode == stencil::Boundary::Periodic && d < 0 ? d + n : d;
}

/// Even for an absent term, speculative extracts need valid coordinates.
inline Value offsetIndex(OpBuilder &b, Location loc, Value i, int64_t n, Value d,
                  stencil::Boundary mode, Value &valid) {
  Value extent = b.create<arith::ConstantIndexOp>(loc, n);
  Value shifted = b.create<arith::AddIOp>(loc, i, d);
  // A negative shift past zero also fails this unsigned comparison.
  Value inside = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ult,
                                         shifted, extent);
  Value other;
  if (mode == stencil::Boundary::Periodic) {
    other = b.create<arith::SubIOp>(loc, shifted, extent);
  } else if (mode == stencil::Boundary::Clamp) {
    Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
    Value last = b.create<arith::ConstantIndexOp>(loc, n - 1);
    Value left = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, d, zero);
    other = b.create<arith::SelectOp>(loc, left, zero, last);
  } else {
    other = b.create<arith::ConstantIndexOp>(loc, 0);
    valid = valid ? b.create<arith::AndIOp>(loc, valid, inside).getResult()
                  : inside;
  }
  return b.create<arith::SelectOp>(loc, inside, shifted, other);
}

} // namespace mrlang::mri
