// The rules of NormalRules.cpp as a pass, for tests and for looking at them:
// the run time applies them through lib/Rewriter.

#include "mrlang/Dialect/MRI/MRIDialect.h"
#include "mrlang/Dialect/MRI/MRIOps.h"
#include "mrlang/Dialect/MRI/Passes.h"
#include "mrlang/Dialect/MRI/Rules.h"

#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

using namespace mlir;

namespace {
struct SimplifyProductsPass
    : PassWrapper<SimplifyProductsPass, OperationPass<>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SimplifyProductsPass)

  SimplifyProductsPass() = default;
  SimplifyProductsPass(const SimplifyProductsPass &other)
      : PassWrapper(other) {}

  StringRef getArgument() const final { return "mri-simplify-products"; }
  StringRef getDescription() const final {
    return "Rewrite products of operators";
  }

  Option<bool> normal{*this, "normal",
                      llvm::cl::desc("also the rules for A^H A alone"),
                      llvm::cl::init(false)};

  Option<bool> planes{*this, "planes",
                      llvm::cl::desc("a volume into planes, and nothing else"),
                      llvm::cl::init(false)};

  Option<bool> items{*this, "items",
                     llvm::cl::desc("frames that are never joined, and nothing else"),
                     llvm::cl::init(false)};

  Option<bool> slabs{*this, "slabs",
                     llvm::cl::desc("form loops over declared leading axes"),
                     llvm::cl::init(false)};

  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    if (slabs)
      mrlang::mri::populateSlabRules(patterns);
    else if (items)
      mrlang::mri::populateItemRules(patterns);
    else if (planes)
      mrlang::mri::populatePlaceRules(patterns);
    else if (normal)
      mrlang::mri::populateNormalRules(patterns);
    else
      mrlang::mri::populateProductRules(patterns);
    if (failed(applyPatternsAndFoldGreedily(getOperation(),
                                            std::move(patterns))))
      signalPassFailure();
  }
};
} // namespace

std::unique_ptr<Pass> mrlang::mri::createSimplifyProductsPass() {
  return std::make_unique<SimplifyProductsPass>();
}
