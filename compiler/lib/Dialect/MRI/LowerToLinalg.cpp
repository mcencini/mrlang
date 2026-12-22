//===- LowerToLinalg.cpp - mri.apply to linalg and kernels ----------------===//
//
// Walks the operator description under each mri.apply and emits the data
// path: element-wise passes as linalg.generic (so that linalg fusion merges
// neighbours) and transforms as mri kernels.
//
//===----------------------------------------------------------------------===//

#include "mrlang/Dialect/MRI/MRIDialect.h"
#include "mrlang/Dialect/MRI/MRIOps.h"
#include "mrlang/Dialect/MRI/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Complex/IR/Complex.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StructuredOpsUtils.h"
#include "mlir/Pass/PassRegistry.h"

#include <cmath>

using namespace mlir;
using namespace mrlang::mri;

namespace {

/// A tensor on the data path together with its sizes.  Sizes are carried
/// along instead of being read off the tensor with tensor.dim: a dim of an
/// intermediate result would be a second use of it and block fusion.
struct Data {
  Value value;
  SmallVector<OpFoldResult> sizes;
  explicit operator bool() const { return static_cast<bool>(value); }
};

Type realTypeOf(Type elem) {
  if (auto c = dyn_cast<ComplexType>(elem))
    return c.getElementType();
  return elem;
}

/// Replace sizes that are only known at run time by the static ones `type`
/// declares, where it declares any.
void refine(OpBuilder &b, SmallVectorImpl<OpFoldResult> &sizes,
            RankedTensorType type) {
  for (auto [size, dim] : llvm::zip(sizes, type.getShape()))
    if (!ShapedType::isDynamic(dim))
      size = b.getIndexAttr(dim);
}

/// `w * v`, or `conj(w) * v`, for a real or complex `w` and `v` of type
/// `elem`.  Complex products are spelled out on real and imaginary parts:
/// the stock lowering of complex.mul emits C99 NaN-recovery code.
Value emitProduct(OpBuilder &b, Location l, Value w, Value v, Type elem,
                  bool conjugate) {
  if (!isa<ComplexType>(elem))
    return b.create<arith::MulFOp>(l, w, v);
  Value vr = b.create<complex::ReOp>(l, v);
  Value vi = b.create<complex::ImOp>(l, v);
  Value re, im;
  if (!isa<ComplexType>(w.getType())) {
    re = b.create<arith::MulFOp>(l, w, vr);
    im = b.create<arith::MulFOp>(l, w, vi);
  } else {
    Value wr = b.create<complex::ReOp>(l, w);
    Value wi = b.create<complex::ImOp>(l, w);
    if (conjugate)
      wi = b.create<arith::NegFOp>(l, wi);
    re = b.create<arith::SubFOp>(l, b.create<arith::MulFOp>(l, wr, vr),
                                 b.create<arith::MulFOp>(l, wi, vi));
    im = b.create<arith::AddFOp>(l, b.create<arith::MulFOp>(l, wr, vi),
                                 b.create<arith::MulFOp>(l, wi, vr));
  }
  return b.create<complex::CreateOp>(l, elem, re, im);
}

Value emitSum(OpBuilder &b, Location l, Value x, Value y, Type elem) {
  if (!isa<ComplexType>(elem))
    return b.create<arith::AddFOp>(l, x, y);
  Value re = b.create<arith::AddFOp>(l, b.create<complex::ReOp>(l, x),
                                     b.create<complex::ReOp>(l, y));
  Value im = b.create<arith::AddFOp>(l, b.create<complex::ImOp>(l, x),
                                     b.create<complex::ImOp>(l, y));
  return b.create<complex::CreateOp>(l, elem, re, im);
}

Value emitZero(OpBuilder &b, Location l, Type elem) {
  Type real = realTypeOf(elem);
  Value zero = b.create<arith::ConstantOp>(l, b.getFloatAttr(real, 0.0));
  if (!isa<ComplexType>(elem))
    return zero;
  return b.create<complex::CreateOp>(l, elem, zero, zero);
}

/// mri.multiply.  Forward: out[lead.., i..] = w[..] * x[i..], one parallel
/// pass.  Adjoint: out[i..] = sum over lead of conj(w[..]) * x[lead.., i..].
Data emitMultiply(OpBuilder &b, Location loc, MultiplyOp op, Data x,
                  bool adjoint) {
  RankedTensorType domain = op.getType().getDomain();
  RankedTensorType codomain = op.getType().getCodomain();
  auto wtype = cast<RankedTensorType>(op.getWeights().getType());
  Type elem = codomain.getElementType();
  unsigned full = codomain.getRank(), small = domain.getRank();
  unsigned lead = full - small, wlead = full - wtype.getRank();

  // The weights' access: aligned on the right, size-one dimensions broadcast.
  SmallVector<AffineExpr> wexprs;
  for (unsigned j = 0; j < wtype.getRank(); ++j)
    wexprs.push_back(wtype.getDimSize(j) == 1 ? b.getAffineConstantExpr(0)
                                              : b.getAffineDimExpr(wlead + j));
  AffineMap wmap = AffineMap::get(full, 0, wexprs, b.getContext());
  AffineMap fullMap = b.getMultiDimIdentityMap(full);
  AffineMap smallMap = AffineMap::getMinorIdentityMap(full, small, b.getContext());

  if (!adjoint) {
    // Sizes of the leading dimensions come from the weights or the type.
    SmallVector<OpFoldResult> sizes;
    for (unsigned i = 0; i < lead; ++i) {
      if (!codomain.isDynamicDim(i)) {
        sizes.push_back(b.getIndexAttr(codomain.getDimSize(i)));
      } else if (i >= wlead && wtype.getDimSize(i - wlead) != 1) {
        sizes.push_back(tensor::getMixedSize(b, loc, op.getWeights(), i - wlead));
      } else {
        op.emitError("the size of codomain dimension ")
            << i << " is neither static nor given by the weights";
        return {};
      }
    }
    sizes.append(x.sizes.begin(), x.sizes.end());
    refine(b, sizes, codomain);
    Value init = b.create<tensor::EmptyOp>(loc, sizes, elem);
    SmallVector<utils::IteratorType> iterators(full, utils::IteratorType::parallel);
    auto generic = b.create<linalg::GenericOp>(
        loc, TypeRange{init.getType()}, ValueRange{x.value, op.getWeights()},
        ValueRange{init}, ArrayRef<AffineMap>{smallMap, wmap, fullMap},
        iterators, [&](OpBuilder &nb, Location l, ValueRange args) {
          nb.create<linalg::YieldOp>(
              l, emitProduct(nb, l, args[1], args[0], elem, false));
        });
    return {generic.getResult(0), sizes};
  }

  SmallVector<OpFoldResult> sizes(x.sizes.begin() + lead, x.sizes.end());
  refine(b, sizes, domain);
  Value init = b.create<tensor::EmptyOp>(loc, sizes, elem);
  SmallVector<utils::IteratorType> iterators(full, utils::IteratorType::parallel);
  for (unsigned i = 0; i < lead; ++i)
    iterators[i] = utils::IteratorType::reduction;
  if (lead > 0)
    init = b.create<linalg::FillOp>(loc, emitZero(b, loc, elem), init).getResult(0);
  auto generic = b.create<linalg::GenericOp>(
      loc, TypeRange{init.getType()}, ValueRange{x.value, op.getWeights()},
      ValueRange{init}, ArrayRef<AffineMap>{fullMap, wmap, smallMap}, iterators,
      [&](OpBuilder &nb, Location l, ValueRange args) {
        Value term = emitProduct(nb, l, args[1], args[0], elem, true);
        if (lead > 0)
          term = emitSum(nb, l, args[2], term, elem);
        nb.create<linalg::YieldOp>(l, term);
      });
  return {generic.getResult(0), sizes};
}

/// x[i..] * factor * (-1)^(sum of the indices along `axes`): the modulation
/// that turns a plain FFT into a centered one when every transformed size is
/// even.  An element-wise pass, so it fuses with its neighbours.  `factor`
/// is a scalar computed outside the pass.
Data emitModulation(OpBuilder &b, Location loc, Data x, ArrayRef<int64_t> axes,
                    Value factor) {
  auto type = cast<RankedTensorType>(x.value.getType());
  Type elem = type.getElementType();
  unsigned rank = type.getRank();
  Value negated = b.create<arith::NegFOp>(loc, factor);
  Value init = b.create<tensor::EmptyOp>(loc, x.sizes, elem);
  SmallVector<AffineMap> maps(2, b.getMultiDimIdentityMap(rank));
  SmallVector<utils::IteratorType> iterators(rank, utils::IteratorType::parallel);
  auto generic = b.create<linalg::GenericOp>(
      loc, TypeRange{init.getType()}, ValueRange{x.value}, ValueRange{init},
      maps, iterators, [&](OpBuilder &nb, Location l, ValueRange args) {
        if (axes.empty()) { // a plain scaling
          nb.create<linalg::YieldOp>(
              l, emitProduct(nb, l, factor, args[0], elem, false));
          return;
        }
        Value sum;
        for (int64_t axis : axes) {
          Value index = nb.create<linalg::IndexOp>(l, axis);
          sum = sum ? nb.create<arith::AddIOp>(l, sum, index).getResult() : index;
        }
        Type i32 = nb.getI32Type();
        Value bit = nb.create<arith::AndIOp>(
            l, nb.create<arith::IndexCastOp>(l, i32, sum),
            nb.create<arith::ConstantOp>(l, nb.getI32IntegerAttr(1)));
        Value sign = nb.create<arith::SelectOp>(
            l,
            nb.create<arith::CmpIOp>(
                l, arith::CmpIPredicate::eq, bit,
                nb.create<arith::ConstantOp>(l, nb.getI32IntegerAttr(0))),
            factor, negated);
        nb.create<linalg::YieldOp>(
            l, emitProduct(nb, l, sign, args[0], elem, false));
      });
  return {generic.getResult(0), x.sizes};
}

/// mri.fft.  A centered transform over even sizes is a plain transform
/// between two sign modulations, with the 1/sqrt(N) scale in the first; they
/// fuse with the neighbouring passes.  The sizes are even either provably
/// (static) or by the caller's promise (`assumeEven`, sizes then being read
/// at run time).  Otherwise the runtime kernel centers and scales.
Data emitFFT(OpBuilder &b, Location loc, FFTOp op, Data x, bool adjoint,
             bool assumeEven) {
  bool inverse = op.getInverse() != adjoint;
  ArrayRef<int64_t> axes = op.getAxes();
  auto type = cast<RankedTensorType>(x.value.getType());
  Type real = realTypeOf(type.getElementType());

  // A plain transform only needs its scale folded, which any sizes allow.
  bool centered = op.getCentered();
  bool foldable = true, allStatic = true;
  for (int64_t axis : axes) {
    if (type.isDynamicDim(axis))
      allStatic = false;
    else if (centered && type.getDimSize(axis) % 2 != 0)
      foldable = false;
  }
  if (centered && !allStatic && !assumeEven)
    foldable = false;

  if (!foldable) {
    Value y = b.create<FFTKernelOp>(loc, x.value, axes, inverse,
                                    op.getCentered(), /*normalized=*/true);
    return {y, x.sizes};
  }

  // Y[k] = (-1)^(sum n/2) (-1)^k FFT((-1)^j x[j]) / sqrt(N).
  Value factor;
  if (allStatic) {
    double count = 1.0;
    int64_t halves = 0;
    for (int64_t axis : axes) {
      count *= static_cast<double>(type.getDimSize(axis));
      halves += type.getDimSize(axis) / 2;
    }
    factor = b.create<arith::ConstantOp>(
        loc, b.getFloatAttr(real, (centered && halves % 2 ? -1.0 : 1.0) /
                                      std::sqrt(count)));
  } else {
    Type i64 = b.getI64Type();
    Value count, halves;
    Value two = b.create<arith::ConstantOp>(loc, b.getI64IntegerAttr(2));
    for (int64_t axis : axes) {
      Value n = b.create<arith::IndexCastOp>(
          loc, i64, getValueOrCreateConstantIndexOp(b, loc, x.sizes[axis]));
      Value half = b.create<arith::DivSIOp>(loc, n, two);
      count = count ? b.create<arith::MulIOp>(loc, count, n).getResult() : n;
      halves = halves ? b.create<arith::AddIOp>(loc, halves, half).getResult() : half;
    }
    Value magnitude = b.create<math::RsqrtOp>(
        loc, b.create<arith::SIToFPOp>(loc, real, count));
    Value odd = b.create<arith::CmpIOp>(
        loc, arith::CmpIPredicate::ne,
        b.create<arith::RemSIOp>(loc, halves, two),
        b.create<arith::ConstantOp>(loc, b.getI64IntegerAttr(0)));
    factor = centered
                 ? b.create<arith::SelectOp>(
                        loc, odd, b.create<arith::NegFOp>(loc, magnitude),
                        magnitude).getResult()
                 : magnitude;
  }
  x = emitModulation(b, loc, x, centered ? axes : ArrayRef<int64_t>(), factor);
  x.value = b.create<FFTKernelOp>(loc, x.value, axes, inverse,
                                  /*centered=*/false, /*normalized=*/false);
  if (!centered)
    return x;
  Value one = b.create<arith::ConstantOp>(loc, b.getFloatAttr(real, 1.0));
  return emitModulation(b, loc, x, axes, one);
}

/// Emit the application of `linop` (or of its adjoint) to `x`.  Returns an
/// empty Data, after reporting an error, for an operator it cannot lower.
Data emitApply(OpBuilder &b, Location loc, Value linop, Data x, bool adjoint,
               bool assumeEven) {
  Operation *def = linop.getDefiningOp();
  if (auto op = dyn_cast_or_null<AdjointOp>(def))
    return emitApply(b, loc, op.getInput(), x, !adjoint, assumeEven);

  if (auto op = dyn_cast_or_null<ComposeOp>(def)) {
    // Forward: the last factor acts first.  Adjoint: the first one does.
    SmallVector<Value> order(op.getFactors().begin(), op.getFactors().end());
    if (!adjoint)
      std::reverse(order.begin(), order.end());
    for (Value factor : order) {
      x = emitApply(b, loc, factor, x, adjoint, assumeEven);
      if (!x)
        return {};
    }
    return x;
  }

  if (auto op = dyn_cast_or_null<MultiplyOp>(def))
    return emitMultiply(b, loc, op, x, adjoint);
  if (auto op = dyn_cast_or_null<FFTOp>(def))
    return emitFFT(b, loc, op, x, adjoint, assumeEven);

  emitError(loc, "mri.apply: operator is not built from mri ops this pass "
                 "can lower");
  return {};
}

struct LowerToLinalgPass
    : PassWrapper<LowerToLinalgPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerToLinalgPass)
  LowerToLinalgPass() = default;
  LowerToLinalgPass(const LowerToLinalgPass &other) : PassWrapper(other) {}

  Option<bool> assumeEven{
      *this, "assume-even-fft-sizes",
      llvm::cl::desc("The caller guarantees that every size a centered FFT "
                     "transforms is even, so centering is folded into "
                     "neighbouring passes even when sizes are not static"),
      llvm::cl::init(false)};

  StringRef getArgument() const final { return "mri-lower-to-linalg"; }
  StringRef getDescription() const final {
    return "Lower mri.apply to linalg operations and mri kernels";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<linalg::LinalgDialect, tensor::TensorDialect,
                    arith::ArithDialect, complex::ComplexDialect,
                    math::MathDialect>();
  }

  void runOnOperation() override {
    SmallVector<ApplyOp> applies;
    getOperation().walk([&](ApplyOp op) { applies.push_back(op); });

    for (ApplyOp apply : applies) {
      OpBuilder b(apply);
      Location loc = apply.getLoc();
      Data input{apply.getInput(),
                 tensor::getMixedSizes(b, loc, apply.getInput())};
      Data result = emitApply(b, loc, apply.getOp(), input, false, assumeEven);
      if (!result)
        return signalPassFailure();
      Value value = result.value;
      if (value.getType() != apply.getType())
        value = b.create<tensor::CastOp>(loc, apply.getType(), value);
      apply.getResult().replaceAllUsesWith(value);
      apply.erase();
    }

    // The operator description has served its purpose; drop what is unused.
    bool erased = true;
    while (erased) {
      erased = false;
      SmallVector<Operation *> dead;
      getOperation().walk([&](Operation *op) {
        if (isa<MRIDialect>(op->getDialect()) && !isa<FFTKernelOp>(op) &&
            !isa<FFTKernelBufferOp>(op) && op->use_empty())
          dead.push_back(op);
      });
      for (Operation *op : dead) {
        op->erase();
        erased = true;
      }
    }
  }
};

} // namespace

std::unique_ptr<Pass> mrlang::mri::createLowerToLinalgPass() {
  return std::make_unique<LowerToLinalgPass>();
}
