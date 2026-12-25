//===- ReuseBuffers.cpp - element-wise passes in place --------------------===//
//
// Lowering emits every element-wise pass with a fresh output, which is the
// form linalg fusion wants.  Once fusion has run, a pass whose input is an
// intermediate result of the same shape that nobody else reads can overwrite
// that input instead.  Making the input the output tensor tells
// bufferization exactly that, and removes one full-size temporary per pass.
//
//===----------------------------------------------------------------------===//

#include "mrlang/Dialect/MRI/MRIOps.h"
#include "mrlang/Dialect/MRI/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Pass/PassRegistry.h"

using namespace mlir;
using namespace mrlang::mri;

namespace {

struct ReuseBuffersPass
    : PassWrapper<ReuseBuffersPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ReuseBuffersPass)

  StringRef getArgument() const final { return "mri-reuse-buffers"; }
  StringRef getDescription() const final {
    return "Let element-wise passes overwrite intermediate results they are "
           "the only reader of";
  }

  void runOnOperation() override {
    getOperation().walk([](linalg::GenericOp op) {
      if (op.getNumDpsInits() != 1 || op.getNumParallelLoops() != op.getNumLoops())
        return;
      OpOperand *init = op.getDpsInitOperand(0);
      if (!init->get().getDefiningOp<tensor::EmptyOp>())
        return;
      AffineMap outMap = op.getMatchingIndexingMap(init);
      if (!outMap.isIdentity())
        return;
      for (OpOperand *input : op.getDpsInputOperands()) {
        Value value = input->get();
        Operation *def = value.getDefiningOp();
        // Only results this compiler produced on the data path: arguments
        // and caller-owned buffers must not be overwritten.
        if (!def || !(isa<linalg::LinalgOp>(def) || isa<FFTKernelOp, DwtKernelOp>(def) ||
                      isa<tensor::InsertSliceOp>(def)))
          continue;
        if (!value.hasOneUse() || value.getType() != init->get().getType() ||
            op.getMatchingIndexingMap(input) != outMap)
          continue;
        init->set(value);
        return;
      }
    });
  }
};

} // namespace

std::unique_ptr<Pass> mrlang::mri::createReuseBuffersPass() {
  return std::make_unique<ReuseBuffersPass>();
}
