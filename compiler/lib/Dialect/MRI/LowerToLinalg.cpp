#include "mrlang/Dialect/MRI/MRIDialect.h"
#include "mrlang/Dialect/MRI/MRIOps.h"
#include "mrlang/Dialect/MRI/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Complex/IR/Complex.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StructuredOpsUtils.h"
#include "mlir/Pass/PassRegistry.h"

using namespace mlir;
using namespace mrlang::mri;

namespace {

/// `weights * x` (or `conj(weights) * x`) as one element-wise linalg.generic.
/// Complex products are spelled out on real and imaginary parts: the stock
/// lowering of complex.mul emits C99 NaN-recovery code.
///
/// `shape` is the tensor the output sizes are read from.  It is the input of
/// the whole mri.apply, not `x`: reading sizes off an intermediate result
/// would give that result a second use and block element-wise fusion.
Value emitDiagonal(OpBuilder &b, Location loc, Value weights, Value x,
                   Value shape, bool conjugate) {
  auto type = cast<RankedTensorType>(x.getType());
  Type elem = type.getElementType();
  unsigned rank = type.getRank();

  SmallVector<OpFoldResult> sizes = tensor::getMixedSizes(b, loc, shape);
  Value init = b.create<tensor::EmptyOp>(loc, sizes, elem);
  SmallVector<AffineMap> maps(3, b.getMultiDimIdentityMap(rank));
  SmallVector<utils::IteratorType> iterators(rank,
                                             utils::IteratorType::parallel);

  auto body = [&](OpBuilder &nb, Location l, ValueRange args) {
    Value v = args[0], w = args[1];
    if (!isa<ComplexType>(elem)) {
      nb.create<linalg::YieldOp>(l, nb.create<arith::MulFOp>(l, w, v).getResult());
      return;
    }
    Value wr = nb.create<complex::ReOp>(l, w);
    Value wi = nb.create<complex::ImOp>(l, w);
    if (conjugate)
      wi = nb.create<arith::NegFOp>(l, wi);
    Value vr = nb.create<complex::ReOp>(l, v);
    Value vi = nb.create<complex::ImOp>(l, v);
    Value re = nb.create<arith::SubFOp>(l, nb.create<arith::MulFOp>(l, wr, vr),
                                        nb.create<arith::MulFOp>(l, wi, vi));
    Value im = nb.create<arith::AddFOp>(l, nb.create<arith::MulFOp>(l, wr, vi),
                                        nb.create<arith::MulFOp>(l, wi, vr));
    Value out = nb.create<complex::CreateOp>(l, elem, re, im);
    nb.create<linalg::YieldOp>(l, out);
  };

  auto generic = b.create<linalg::GenericOp>(
      loc, TypeRange{type}, ValueRange{x, weights}, ValueRange{init}, maps,
      iterators, body);
  return generic.getResult(0);
}

/// Emit the application of `linop` (or of its adjoint) to `x`.  Returns a
/// null value, after reporting an error, for an operator it cannot lower.
Value emitApply(OpBuilder &b, Location loc, Value linop, Value x, Value shape,
                bool adjoint) {
  Operation *def = linop.getDefiningOp();
  if (auto op = dyn_cast_or_null<AdjointOp>(def))
    return emitApply(b, loc, op.getInput(), x, shape, !adjoint);

  if (auto op = dyn_cast_or_null<ComposeOp>(def)) {
    // Forward: the last factor acts first.  Adjoint: the first one does.
    SmallVector<Value> order(op.getFactors().begin(), op.getFactors().end());
    if (!adjoint)
      std::reverse(order.begin(), order.end());
    for (Value factor : order) {
      x = emitApply(b, loc, factor, x, shape, adjoint);
      if (!x)
        return {};
    }
    return x;
  }

  if (auto op = dyn_cast_or_null<DiagonalOp>(def)) {
    if (op.getWeights().getType() != x.getType()) {
      op.emitError("mri.diagonal weights of type ")
          << op.getWeights().getType() << " applied to " << x.getType()
          << "; broadcasting is not supported yet";
      return {};
    }
    return emitDiagonal(b, loc, op.getWeights(), x, shape, adjoint);
  }

  emitError(loc, "mri.apply: operator is not built from mri ops this pass "
                 "can lower");
  return {};
}

struct LowerToLinalgPass
    : PassWrapper<LowerToLinalgPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerToLinalgPass)

  StringRef getArgument() const final { return "mri-lower-to-linalg"; }
  StringRef getDescription() const final {
    return "Lower mri.apply to linalg operations on its input";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<linalg::LinalgDialect, tensor::TensorDialect,
                    arith::ArithDialect, complex::ComplexDialect>();
  }

  void runOnOperation() override {
    SmallVector<ApplyOp> applies;
    getOperation().walk([&](ApplyOp op) { applies.push_back(op); });

    for (ApplyOp apply : applies) {
      OpBuilder b(apply);
      Value result = emitApply(b, apply.getLoc(), apply.getOp(),
                               apply.getInput(), apply.getInput(), false);
      if (!result)
        return signalPassFailure();
      apply.getResult().replaceAllUsesWith(result);
      apply.erase();
    }

    // The operator description has served its purpose; drop what is unused.
    bool erased = true;
    while (erased) {
      erased = false;
      SmallVector<Operation *> dead;
      getOperation().walk([&](Operation *op) {
        if (isa<MRIDialect>(op->getDialect()) && op->use_empty())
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

void mrlang::mri::registerPasses() {
  PassRegistration<LowerToLinalgPass>();
}
