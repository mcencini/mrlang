//===- DevicePasses.cpp - shaping the data path for GPU targets -----------===//
//
// Three small passes used by the GPU pipelines, between bufferization and
// the upstream parallel-loops-to-gpu conversion:
//
//   mri-reductions-innermost     reorder a pass so its parallel dimensions
//                                come first; the reduction then runs inside
//                                one kernel instead of one launch per term.
//   mri-collapse-parallel-loops  make every outermost parallel loop
//                                one-dimensional, so one tiling and one grid
//                                mapping serve any rank.
//   mri-alloc-on-device          temporaries come from the device allocator.
//   mri-copies-to-linalg         buffer copies become element-wise passes, so
//                                they turn into kernels like everything else
//                                (a memref.copy would be a host memcpy on
//                                device pointers).
//
// and one used by the CPU pipeline:
//
//   mri-parallelize-outer-loops  keep only the outermost dimension of every
//                                parallel loop parallel; the inner ones become
//                                plain loops the vectorizer understands.
//
//===----------------------------------------------------------------------===//

#include "mrlang/Dialect/MRI/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/PassRegistry.h"

#include <numeric>

using namespace mlir;

namespace {

struct ReductionsInnermostPass
    : PassWrapper<ReductionsInnermostPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ReductionsInnermostPass)
  StringRef getArgument() const final { return "mri-reductions-innermost"; }
  StringRef getDescription() const final {
    return "Reorder linalg.generic loops so that reductions are innermost";
  }

  void runOnOperation() override {
    SmallVector<linalg::GenericOp> ops;
    getOperation().walk([&](linalg::GenericOp op) { ops.push_back(op); });
    IRRewriter rewriter(getOperation().getContext());
    for (linalg::GenericOp op : ops) {
      SmallVector<unsigned> parallel, reduction;
      op.getParallelDims(parallel);
      op.getReductionDims(reduction);
      if (reduction.empty() || parallel.empty() ||
          parallel.back() < reduction.front())
        continue;
      // interchangeVector[new position] = old position.
      SmallVector<unsigned> interchange(parallel.begin(), parallel.end());
      interchange.append(reduction.begin(), reduction.end());
      rewriter.setInsertionPoint(op);
      if (failed(linalg::interchangeGenericOp(rewriter, op, interchange))) {
        op.emitError("could not move the reduction innermost");
        return signalPassFailure();
      }
    }
  }
};

struct CollapseParallelLoopsPass
    : PassWrapper<CollapseParallelLoopsPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CollapseParallelLoopsPass)
  StringRef getArgument() const final { return "mri-collapse-parallel-loops"; }
  StringRef getDescription() const final {
    return "Collapse every outermost scf.parallel to one dimension";
  }

  void runOnOperation() override {
    SmallVector<scf::ParallelOp> loops;
    getOperation().walk([&](scf::ParallelOp op) {
      if (!op->getParentOfType<scf::ParallelOp>() && op.getNumLoops() > 1)
        loops.push_back(op);
    });
    for (scf::ParallelOp op : loops) {
      std::vector<unsigned> all(op.getNumLoops());
      std::iota(all.begin(), all.end(), 0);
      collapseParallelLoops(op, {all});
    }
  }
};

struct AllocOnDevicePass
    : PassWrapper<AllocOnDevicePass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(AllocOnDevicePass)
  StringRef getArgument() const final { return "mri-alloc-on-device"; }
  StringRef getDescription() const final {
    return "Turn memref.alloc and memref.dealloc into gpu.alloc and gpu.dealloc";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<gpu::GPUDialect>();
  }

  void runOnOperation() override {
    SmallVector<Operation *> ops;
    getOperation().walk([&](Operation *op) {
      if (isa<memref::AllocOp, memref::DeallocOp>(op))
        ops.push_back(op);
    });
    Type token = gpu::AsyncTokenType::get(getOperation().getContext());
    for (Operation *op : ops) {
      OpBuilder b(op);
      Location loc = op->getLoc();
      // The async form is the one the runtime lowering accepts; the wait
      // right after makes it synchronous again.
      Value start = b.create<gpu::WaitOp>(loc, token, ValueRange{}).getAsyncToken();
      if (auto alloc = dyn_cast<memref::AllocOp>(op)) {
        auto device = b.create<gpu::AllocOp>(
            loc, alloc.getType(), token, ValueRange{start},
            alloc.getDynamicSizes(), alloc.getSymbolOperands());
        b.create<gpu::WaitOp>(loc, Type(), ValueRange{device.getAsyncToken()});
        alloc.getResult().replaceAllUsesWith(device.getMemref());
      } else {
        auto dealloc = cast<memref::DeallocOp>(op);
        auto device = b.create<gpu::DeallocOp>(loc, token, ValueRange{start},
                                               dealloc.getMemref());
        b.create<gpu::WaitOp>(loc, Type(), ValueRange{device.getAsyncToken()});
      }
      op->erase();
    }
  }
};

struct CopiesToLinalgPass
    : PassWrapper<CopiesToLinalgPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CopiesToLinalgPass)
  StringRef getArgument() const final { return "mri-copies-to-linalg"; }
  StringRef getDescription() const final {
    return "Turn memref.copy into linalg.copy";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<linalg::LinalgDialect>();
  }

  void runOnOperation() override {
    SmallVector<memref::CopyOp> copies;
    getOperation().walk([&](memref::CopyOp op) { copies.push_back(op); });
    for (memref::CopyOp op : copies) {
      OpBuilder b(op);
      b.create<linalg::CopyOp>(op.getLoc(), op.getSource(), op.getTarget());
      op.erase();
    }
  }
};

struct ParallelizeOuterLoopsPass
    : PassWrapper<ParallelizeOuterLoopsPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ParallelizeOuterLoopsPass)
  StringRef getArgument() const final { return "mri-parallelize-outer-loops"; }
  StringRef getDescription() const final {
    return "Split scf.parallel into a one-dimensional parallel loop around "
           "sequential loops";
  }

  void runOnOperation() override {
    SmallVector<scf::ParallelOp> loops;
    getOperation().walk([&](scf::ParallelOp op) {
      if (!op->getParentOfType<scf::ParallelOp>() && op.getNumLoops() > 1 &&
          op.getNumResults() == 0)
        loops.push_back(op);
    });
    for (scf::ParallelOp op : loops) {
      OpBuilder b(op);
      Location loc = op.getLoc();
      SmallVector<Value> lbs(op.getLowerBound()), ubs(op.getUpperBound()),
          steps(op.getStep());
      scf::ForOp innermost;
      SmallVector<Value> ivs;
      b.create<scf::ParallelOp>(
          loc, ArrayRef<Value>(lbs).take_front(1),
          ArrayRef<Value>(ubs).take_front(1),
          ArrayRef<Value>(steps).take_front(1),
          [&](OpBuilder &nb, Location l, ValueRange outer) {
            ivs.push_back(outer.front());
            scf::LoopNest nest = scf::buildLoopNest(
                nb, l, ArrayRef<Value>(lbs).drop_front(),
                ArrayRef<Value>(ubs).drop_front(),
                ArrayRef<Value>(steps).drop_front());
            for (scf::ForOp loop : nest.loops)
              ivs.push_back(loop.getInductionVar());
            innermost = nest.loops.back();
          });
      // Move the body over, without its terminator.
      Block *from = op.getBody(), *to = innermost.getBody();
      to->getOperations().splice(Block::iterator(to->getTerminator()),
                                 from->getOperations(), from->begin(),
                                 Block::iterator(from->getTerminator()));
      for (auto [oldIv, newIv] : llvm::zip(op.getInductionVars(), ivs))
        oldIv.replaceAllUsesWith(newIv);
      op.erase();
    }
  }
};

} // namespace

void mrlang::mri::registerDevicePasses() {
  PassRegistration<ParallelizeOuterLoopsPass>();
  PassRegistration<CopiesToLinalgPass>();
  PassRegistration<ReductionsInnermostPass>();
  PassRegistration<CollapseParallelLoopsPass>();
  PassRegistration<AllocOnDevicePass>();
}
