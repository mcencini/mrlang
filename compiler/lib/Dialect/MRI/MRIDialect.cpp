#include "mrlang/Dialect/MRI/MRIDialect.h"
#include "mrlang/Dialect/MRI/MRIOps.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;
using namespace mrlang::mri;

#include "mrlang/Dialect/MRI/MRIOpsDialect.cpp.inc"

#define GET_TYPEDEF_CLASSES
#include "mrlang/Dialect/MRI/MRIOpsTypes.cpp.inc"

#define GET_OP_CLASSES
#include "mrlang/Dialect/MRI/MRIOps.cpp.inc"

void MRIDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "mrlang/Dialect/MRI/MRIOps.cpp.inc"
      >();
  addTypes<
#define GET_TYPEDEF_LIST
#include "mrlang/Dialect/MRI/MRIOpsTypes.cpp.inc"
      >();
}

//===----------------------------------------------------------------------===//
// mri.compose
//===----------------------------------------------------------------------===//

LogicalResult ComposeOp::verify() {
  if (getFactors().empty())
    return emitOpError("needs at least one factor");
  return success();
}

namespace {
/// compose(a, compose(b, c), d) -> compose(a, b, c, d);  compose(a) -> a.
struct FlattenCompose : OpRewritePattern<ComposeOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(ComposeOp op,
                                PatternRewriter &rewriter) const override {
    if (op.getFactors().size() == 1) {
      rewriter.replaceOp(op, op.getFactors().front());
      return success();
    }
    SmallVector<Value> flat;
    bool changed = false;
    for (Value factor : op.getFactors()) {
      if (auto inner = factor.getDefiningOp<ComposeOp>()) {
        flat.append(inner.getFactors().begin(), inner.getFactors().end());
        changed = true;
      } else {
        flat.push_back(factor);
      }
    }
    if (!changed)
      return failure();
    rewriter.replaceOpWithNewOp<ComposeOp>(op, op.getType(), flat);
    return success();
  }
};

/// adjoint(adjoint(a)) -> a.
struct DoubleAdjoint : OpRewritePattern<AdjointOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AdjointOp op,
                                PatternRewriter &rewriter) const override {
    auto inner = op.getInput().getDefiningOp<AdjointOp>();
    if (!inner)
      return failure();
    rewriter.replaceOp(op, inner.getInput());
    return success();
  }
};

/// adjoint(compose(a, b)) -> compose(adjoint(b), adjoint(a)).
struct AdjointOfCompose : OpRewritePattern<AdjointOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AdjointOp op,
                                PatternRewriter &rewriter) const override {
    auto inner = op.getInput().getDefiningOp<ComposeOp>();
    if (!inner)
      return failure();
    SmallVector<Value> reversed;
    for (Value factor : llvm::reverse(inner.getFactors()))
      reversed.push_back(
          rewriter.create<AdjointOp>(op.getLoc(), op.getType(), factor)
              .getResult());
    rewriter.replaceOpWithNewOp<ComposeOp>(op, op.getType(), reversed);
    return success();
  }
};
} // namespace

void ComposeOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                            MLIRContext *context) {
  results.add<FlattenCompose>(context);
}

void AdjointOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                            MLIRContext *context) {
  results.add<DoubleAdjoint, AdjointOfCompose>(context);
}
