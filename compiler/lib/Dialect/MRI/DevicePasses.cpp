//===- DevicePasses.cpp - shaping the data path for GPU targets -----------===//
//
// Small passes used by the GPU pipelines, between bufferization and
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
//   mri-transformed-axis-first   a temporary lies so that each of its transforms
//                                is one launch.
//   mri-sums-in-registers        a sum inside a thread is written once, at its
//                                end, not read and written for every term.
//   mri-paired-accesses          a complex number moves by one instruction.
//   mri-blocks-at-launch         the threads of a block are read by the kernel,
//                                so that the runtime can fit them to the card.
//
// and one used by the CPU pipeline:
//
//   mri-parallelize-outer-loops  keep only the outermost dimension of every
//                                parallel loop parallel; the inner ones become
//                                plain loops the vectorizer understands.
//
//===----------------------------------------------------------------------===//

#include "mrlang/Dialect/MRI/MRIOps.h"
#include "mrlang/Dialect/MRI/Passes.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Transforms/LoopInvariantCodeMotionUtils.h"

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

/// Inside a GPU kernel the collapsed loop index is taken apart again, a
/// division and a remainder per dimension, and MLIR does both on 64-bit
/// signed integers: eight such divisions an element for a rank-5 array,
/// which a card does slowly (a plain multiplication ran at 1.5 times
/// PyTorch's time on an RTX 4060 for it).  The numbers are indices of
/// arrays on the card, never negative and below 2^32 (the frontend refuses
/// larger arrays there), so each pair becomes one 32-bit unsigned division
/// and a multiplication.
struct NarrowIndexDivisionsPass
    : PassWrapper<NarrowIndexDivisionsPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(NarrowIndexDivisionsPass)
  StringRef getArgument() const final { return "mri-narrow-index-divisions"; }
  StringRef getDescription() const final {
    return "32-bit unsigned index divisions in GPU kernels";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect>();
  }

  void runOnOperation() override {
    getOperation().walk([&](gpu::GPUFuncOp func) {
      SmallVector<Operation *> divisions, remainders;
      func.walk([&](Operation *op) {
        if (!op->getNumResults() || !op->getResult(0).getType().isIndex())
          return;
        if (isa<arith::DivSIOp, arith::DivUIOp>(op))
          divisions.push_back(op);
        else if (isa<arith::RemSIOp, arith::RemUIOp>(op))
          remainders.push_back(op);
      });
      // (dividend, divisor, block) -> the narrow quotient, as an index.
      DenseMap<std::tuple<Value, Value, Block *>, Value> quotients;
      Type i32 = IntegerType::get(func.getContext(), 32);
      auto quotient = [&](Operation *op) {
        Value a = op->getOperand(0), d = op->getOperand(1);
        auto key = std::make_tuple(a, d, op->getBlock());
        auto it = quotients.find(key);
        if (it != quotients.end() &&
            it->second.getDefiningOp()->isBeforeInBlock(op))
          return it->second;
        OpBuilder b(op);
        Location loc = op->getLoc();
        Value q = b.create<arith::DivUIOp>(
            loc, b.create<arith::IndexCastUIOp>(loc, i32, a),
            b.create<arith::IndexCastUIOp>(loc, i32, d));
        Value wide = b.create<arith::IndexCastUIOp>(loc, b.getIndexType(), q);
        quotients[key] = wide;
        return wide;
      };
      // In program order, so that a quotient serves the operations after it.
      SmallVector<Operation *> all(divisions.begin(), divisions.end());
      all.append(remainders.begin(), remainders.end());
      SmallVector<Operation *> ordered;
      func.walk([&](Operation *op) {
        if (llvm::is_contained(all, op))
          ordered.push_back(op);
      });
      for (Operation *op : ordered) {
        Value q = quotient(op);
        if (isa<arith::DivSIOp, arith::DivUIOp>(op)) {
          op->getResult(0).replaceAllUsesWith(q);
        } else {
          OpBuilder b(op);
          Location loc = op->getLoc();
          Value back = b.create<arith::MulIOp>(loc, q, op->getOperand(1));
          Value r = b.create<arith::SubIOp>(loc, op->getOperand(0), back);
          op->getResult(0).replaceAllUsesWith(r);
        }
        op->erase();
      }
    });
  }
};

/// A sum over coils or images runs inside one thread, but as it comes from
/// linalg it lives in the answer's array: every term reads it from the card's
/// memory and writes it back.  LLVM leaves it there, and leaves reads of tables
/// in the loop too, since for all it knows the arrays overlap.  The kernels'
/// arrays do not (the frontend hands over separate ones), so the sum is held in
/// registers and written once.
struct SumsInRegistersPass
    : PassWrapper<SumsInRegistersPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SumsInRegistersPass)
  StringRef getArgument() const final { return "mri-sums-in-registers"; }
  StringRef getDescription() const final {
    return "Hold what a loop adds up in registers, not in the output array";
  }

  static Value whole(Value array) {
    while (auto view = array.getDefiningOp<ViewLikeOpInterface>())
      array = view.getViewSource();
    return array;
  }

  /// What the sum starts from, if `load` only serves every term but the first:
  /// the value that the first takes instead, made in front of the loop.
  static Value start(OpBuilder &b, scf::ForOp loop, memref::LoadOp load,
                     arith::SelectOp &select) {
    if (!load->hasOneUse())
      return {};
    select = dyn_cast<arith::SelectOp>(*load->user_begin());
    if (!select || select.getFalseValue() != load.getResult())
      return {};
    auto first = select.getCondition().getDefiningOp<arith::CmpIOp>();
    if (!first || first.getPredicate() != arith::CmpIPredicate::eq ||
        first.getLhs() != loop.getInductionVar())
      return {};
    APInt from, at;
    if (first.getRhs() != loop.getLowerBound() &&
        !(matchPattern(first.getRhs(), m_ConstantInt(&at)) &&
          matchPattern(loop.getLowerBound(), m_ConstantInt(&from)) && at == from))
      return {};
    Value value = select.getTrueValue();
    if (loop.isDefinedOutsideOfLoop(value))
      return value;
    Operation *made = value.getDefiningOp();
    if (!made || !isPure(made) || made->getNumRegions() ||
        !llvm::all_of(made->getOperands(),
                      [&](Value v) { return loop.isDefinedOutsideOfLoop(v); }))
      return {};
    return b.clone(*made)->getResult(cast<OpResult>(value).getResultNumber());
  }

  static scf::ForOp hold(scf::ForOp loop, memref::StoreOp store) {
    auto outside = [&](Value v) { return loop.isDefinedOutsideOfLoop(v); };
    Value array = store.getMemRef();
    if (!outside(array) || !llvm::all_of(store.getIndices(), outside))
      return {};
    memref::LoadOp load;
    bool alone = true;
    loop.getBody()->walk([&](Operation *op) {
      if (op == store)
        return;
      if (isa<CallOpInterface, gpu::BarrierOp>(op))
        alone = false;
      if (!llvm::any_of(op->getOperands(), [&](Value v) {
            return isa<MemRefType>(v.getType()) && whole(v) == whole(array);
          }))
        return;
      auto read = dyn_cast<memref::LoadOp>(op);
      if (load || !read || read->getBlock() != loop.getBody() ||
          read.getMemRef() != array || read.getIndices() != store.getIndices() ||
          !read->isBeforeInBlock(store))
        alone = false;
      load = read;
    });
    if (!alone || !load)
      return {};

    OpBuilder b(loop);
    Location loc = loop.getLoc();
    arith::SelectOp select;
    Value from = start(b, loop, load, select);
    if (!from) {
      select = {};
      from = b.create<memref::LoadOp>(loc, array, load.getIndices());
    }
    IRRewriter rewriter(b);
    Value sum = store.getValueToStore();
    auto made = cast<scf::ForOp>(*loop.replaceWithAdditionalYields(
        rewriter, from, /*replaceInitOperandUsesInLoop=*/false,
        [&](OpBuilder &, Location, ArrayRef<BlockArgument>) {
          return SmallVector<Value>{sum};
        }));
    Value held = made.getRegionIterArgs().back();
    if (select) {
      select.getResult().replaceAllUsesWith(held);
      select.erase();
    } else {
      load.getResult().replaceAllUsesWith(held);
    }
    load.erase();
    b.setInsertionPointAfter(made);
    b.create<memref::StoreOp>(loc, made.getResults().back(), array, store.getIndices());
    store.erase();
    return made;
  }

  void runOnOperation() override {
    SmallVector<scf::ForOp> loops; // innermost first, so a sum climbs out
    getOperation().walk([&](scf::ForOp op) {
      if (op->getParentOfType<gpu::LaunchOp>())
        loops.push_back(op);
    });
    for (scf::ForOp loop : loops) {
      SmallVector<memref::StoreOp> stores(loop.getBody()->getOps<memref::StoreOp>());
      for (memref::StoreOp store : stores)
        if (scf::ForOp made = hold(loop, store))
          loop = made;
    }
  }
};

/// cuFFT takes many transforms along one axis in one launch if the axis is the last,
/// or if it is the first: what lies behind it is the batch.  An axis in the middle is a
/// launch for every place in front of it (32 partitions of 12 coils: 384 launches, 1.7 ms
/// on an A40 for a transform that one pass over the memory does in 0.3).  An array that
/// the kernel makes for itself may lie as it likes: such an axis goes to its front,
/// and those who fill and read the array follow.
struct TransformedAxisFirstPass
    : PassWrapper<TransformedAxisFirstPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TransformedAxisFirstPass)
  StringRef getArgument() const final { return "mri-transformed-axis-first"; }
  StringRef getDescription() const final {
    return "Lay temporaries out so that their transforms are one launch each";
  }

  static void turn(memref::AllocOp alloc) {
    MemRefType type = alloc.getType();
    const int64_t rank = type.getRank();
    if (!type.getLayout().isIdentity() || !alloc.getSymbolOperands().empty())
      return;
    SmallVector<Operation *> users;
    int64_t front = 0;
    for (OpOperand &use : alloc.getResult().getUses()) {
      Operation *op = use.getOwner();
      if (auto fft = dyn_cast<mrlang::mri::FFTKernelBufferOp>(op)) {
        ArrayRef<int64_t> axes = fft.getAxes();
        if (axes.size() != 1)
          return;
        if (axes[0] != rank - 1) {
          if (front && front != axes[0])
            return; // one of them has to stay in the middle
          front = axes[0];
        }
      } else if (auto dim = dyn_cast<memref::DimOp>(op)) {
        if (!dim.getConstantIndex())
          return;
      } else if (auto store = dyn_cast<memref::StoreOp>(op)) {
        if (store.getValueToStore() == alloc.getResult())
          return;
      } else if (!isa<memref::LoadOp, memref::DeallocOp>(op)) {
        return;
      }
      users.push_back(op);
    }
    if (!front)
      return;

    // The axis goes to the front, those before it one place back.
    auto place = [&](int64_t axis) {
      return axis == front ? 0 : axis < front ? axis + 1 : axis;
    };
    auto turned = [&](auto entries) {
      SmallVector<std::decay_t<decltype(entries[0])>> out(entries.begin(), entries.end());
      std::rotate(out.begin(), out.begin() + front, out.begin() + front + 1);
      return out;
    };
    OpBuilder b(alloc);
    SmallVector<OpFoldResult> sizes = alloc.getMixedSizes();
    auto made = b.create<memref::AllocOp>(alloc.getLoc(), turned(sizes),
                                          type.getElementType(), type.getMemorySpace());
    made.setAlignmentAttr(alloc.getAlignmentAttr());
    for (Operation *op : users) {
      if (auto load = dyn_cast<memref::LoadOp>(op)) {
        load.getIndicesMutable().assign(turned(SmallVector<Value>(load.getIndices())));
      } else if (auto store = dyn_cast<memref::StoreOp>(op)) {
        store.getIndicesMutable().assign(turned(SmallVector<Value>(store.getIndices())));
      } else if (auto dim = dyn_cast<memref::DimOp>(op)) {
        b.setInsertionPoint(op);
        dim.getIndexMutable().assign(b.create<arith::ConstantIndexOp>(
            op->getLoc(), place(*dim.getConstantIndex())));
      } else if (auto fft = dyn_cast<mrlang::mri::FFTKernelBufferOp>(op)) {
        fft.setAxes({place(fft.getAxes()[0])});
      }
      op->replaceUsesOfWith(alloc.getResult(), made.getResult());
    }
    alloc.erase();
  }

  void runOnOperation() override {
    SmallVector<memref::AllocOp> all;
    getOperation().walk([&](memref::AllocOp op) { all.push_back(op); });
    for (memref::AllocOp op : all)
      turn(op);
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

/// Move what is the same all along the loops of `inner` and around it out of
/// them, up to `outer`, with reads of arrays given to the kernel that the
/// loops do not write.  A table's entries (mri.fold) are then read once a
/// line: left inside, the line could not become vector instructions, since
/// what it writes might be the table for all LLVM can tell.
void hoistReads(scf::ForOp inner, Operation *outer) {
  for (Operation *loop = inner; loop != outer; loop = loop->getParentOp()) {
    if (!isa<scf::ForOp>(loop))
      continue;
    llvm::SmallDenseSet<Value> written;
    loop->walk([&](memref::StoreOp op) { written.insert(op.getMemRef()); });
    auto reads = [&](Operation *op) {
      auto load = dyn_cast<memref::LoadOp>(op);
      auto from = load ? dyn_cast<BlockArgument>(load.getMemRef()) : BlockArgument();
      return from && isa<func::FuncOp>(from.getOwner()->getParentOp()) &&
             !written.contains(from);
    };
    moveLoopInvariantCode(
        {&loop->getRegion(0)},
        [](Value v, Region *r) { return !r->isAncestor(v.getParentRegion()); },
        [&](Operation *op, Region *) {
          return (isMemoryEffectFree(op) && isSpeculatable(op)) || reads(op);
        },
        [&](Operation *op, Region *) { op->moveBefore(loop); });
  }
}

struct ParallelizeOuterLoopsPass
    : PassWrapper<ParallelizeOuterLoopsPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ParallelizeOuterLoopsPass)
  StringRef getArgument() const final { return "mri-parallelize-outer-loops"; }
  StringRef getDescription() const final {
    return "Split scf.parallel into a one-dimensional parallel loop around "
           "sequential loops";
  }

  void runOnOperation() override {
    SmallVector<scf::ParallelOp> loops, inside;
    getOperation().walk([&](scf::ParallelOp op) {
      if (op.getNumResults() != 0)
        return;
      if (op->getParentOfType<scf::ParallelOp>())
        inside.push_back(op);
      else if (op.getNumLoops() > 1)
        loops.push_back(op);
    });
    // A parallel loop inside one runs on the thread it is met by: a plain
    // loop, without a call to the threads' runtime each time.
    for (scf::ParallelOp op : inside) {
      OpBuilder b(op);
      scf::LoopNest nest = scf::buildLoopNest(b, op.getLoc(), op.getLowerBound(),
                                              op.getUpperBound(), op.getStep());
      Block *from = op.getBody(), *to = nest.loops.back().getBody();
      to->getOperations().splice(Block::iterator(to->getTerminator()),
                                 from->getOperations(), from->begin(),
                                 Block::iterator(from->getTerminator()));
      for (auto [oldIv, loop] : llvm::zip(op.getInductionVars(), nest.loops))
        oldIv.replaceAllUsesWith(loop.getInductionVar());
      op.erase();
    }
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
    SmallVector<scf::ForOp> lines;
    getOperation().walk([&](memref::LoadOp op) {
      auto line = op->getParentOfType<scf::ForOp>();
      if (op.getType().isInteger(32) && line && !llvm::is_contained(lines, line))
        lines.push_back(line);
    });
    for (scf::ForOp line : lines)
      if (auto parallel = line->getParentOfType<scf::ParallelOp>())
        hoistReads(line, parallel);
  }
};

/// The tiling of a kernel's loop fixes the threads of a block: a thread's own
/// index is `block * 256 + thread`, with 256 in the code.  How many threads
/// a block should have depends on the card, though: on the registers the
/// driver's compiler gives the kernel there, and on how many processors there
/// are to fill.  The kernel therefore reads the size of the block it runs in
/// (gpu.block_dim), and any size gives the same answer; the runtime chooses it
/// at the launch (mrlang_cuda_launch_tiled in runtime/cuda/driver.c).
struct BlocksAtLaunchPass
    : PassWrapper<BlocksAtLaunchPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(BlocksAtLaunchPass)
  StringRef getArgument() const final { return "mri-blocks-at-launch"; }
  StringRef getDescription() const final {
    return "Kernels of tiled loops read the number of threads in their block";
  }

  /// The one affine.apply `id * step + first` an id of the kernel goes into.
  template <typename Id> static affine::AffineApplyOp placed(gpu::GPUFuncOp f) {
    affine::AffineApplyOp found;
    WalkResult all = f.walk([&](Id id) {
      if (id.getDimension() != gpu::Dimension::x)
        return id->use_empty() ? WalkResult::advance() : WalkResult::interrupt();
      for (Operation *user : id->getUsers()) {
        auto apply = dyn_cast<affine::AffineApplyOp>(user);
        AffineExpr d, s, first;
        bindDims(f.getContext(), d);
        bindSymbols(f.getContext(), s, first);
        if (!apply || found || apply.getAffineMap().getNumResults() != 1 ||
            apply.getAffineMap().getResult(0) != d * s + first)
          return WalkResult::interrupt();
        found = apply;
      }
      return WalkResult::advance();
    });
    return all.wasInterrupted() ? affine::AffineApplyOp() : found;
  }

  void runOnOperation() override {
    SymbolTableCollection symbols;
    WalkResult done = getOperation().walk([&](gpu::LaunchFuncOp launch) {
      auto fail = [&](StringRef why) {
        launch.emitError("the threads of this kernel's blocks are fixed: ") << why;
        return WalkResult::interrupt();
      };
      auto f = symbols.lookupNearestSymbolFrom<gpu::GPUFuncOp>(
          launch, launch.getKernelAttr());
      if (!f)
        return fail("no kernel");
      // A launch written with a block of its own shape (LowerMatrix.cpp): its threads
      // are fixed, and so are the constants in it, which came to it as arguments.
      if (!matchPattern(launch.getBlockSizeOperandValues().y, m_One())) {
        OpBuilder b(f.getContext());
        b.setInsertionPointToStart(&f.getBody().front());
        for (auto [i, given] : llvm::enumerate(launch.getKernelOperands()))
          if (Operation *made = given.getDefiningOp<arith::ConstantOp>())
            f.getArgument(i).replaceAllUsesWith(b.clone(*made)->getResult(0));
        // As many registers as let one more block on a processor (LowerEchoes.cpp).
        f.walk([&](gpu::BarrierOp op) {
          if (Attribute most = op->getAttr("mri.registers"))
            f->setAttr("nvvm.maxnreg", most);
        });
        return WalkResult::advance();
      }
      auto block = placed<gpu::BlockIdOp>(f);
      auto thread = placed<gpu::ThreadIdOp>(f);
      if (!block || !thread)
        return fail("not a tiled loop");
      // Neighbouring threads take neighbouring steps, so that the step from a
      // block to the next is its number of threads.
      Value step = thread.getSymbolOperands()[0];
      if (auto arg = dyn_cast<BlockArgument>(step))
        step = launch.getKernelOperand(arg.getArgNumber());
      if (!matchPattern(step, m_One()))
        return fail("its threads are further apart than one step");
      OpBuilder b(block);
      Value size = b.create<gpu::BlockDimOp>(block.getLoc(), gpu::Dimension::x);
      block->setOperand(1, size);
      return WalkResult::advance();
    });
    if (done.wasInterrupted())
      signalPassFailure();
  }
};

/// A complex<f32> reaches the NVPTX back end as a struct of two floats, which
/// it loads and stores one float at a time.  As a vector of two it is one
/// 64-bit access, CUDA's float2.  Such an access must be aligned to 8 bytes:
/// complex data in a card's memory is, wherever it starts, but a kernel's own
/// stack slots need not be and are left alone.
struct PairedAccessesPass
    : PassWrapper<PairedAccessesPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PairedAccessesPass)
  StringRef getArgument() const final { return "mri-paired-accesses"; }
  StringRef getDescription() const final {
    return "Load and store complex<f32> in device memory as one 64-bit word";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<LLVM::LLVMDialect>();
  }

  static bool isPair(Type type) {
    auto pair = dyn_cast<LLVM::LLVMStructType>(type);
    return pair && !pair.isOpaque() && !pair.isPacked() &&
           pair.getBody().size() == 2 &&
           llvm::all_of(pair.getBody(), [](Type t) { return t.isF32(); });
  }

  /// Whether an address is computed from an argument of the kernel.
  static bool isGiven(Value address) {
    while (auto gep = address.getDefiningOp<LLVM::GEPOp>())
      address = gep.getBase();
    auto arg = dyn_cast<BlockArgument>(address);
    return arg && arg.getOwner()->isEntryBlock() &&
           isa<LLVM::LLVMFuncOp>(arg.getOwner()->getParentOp());
  }

  void runOnOperation() override {
    SmallVector<LLVM::LoadOp> loads;
    SmallVector<LLVM::StoreOp> stores;
    getOperation().walk([&](gpu::GPUModuleOp module) {
      module.walk([&](LLVM::LoadOp op) {
        if (!op.getVolatile_() && isPair(op.getType()) && isGiven(op.getAddr()))
          loads.push_back(op);
      });
      module.walk([&](LLVM::StoreOp op) {
        if (!op.getVolatile_() && isPair(op.getValue().getType()) &&
            isGiven(op.getAddr()))
          stores.push_back(op);
      });
    });

    auto place = [](OpBuilder &b, Location loc, int64_t i) -> Value {
      return b.create<LLVM::ConstantOp>(loc, b.getI32Type(),
                                        b.getI32IntegerAttr(i));
    };
    Type two = VectorType::get(2, Float32Type::get(&getContext()));

    for (LLVM::LoadOp op : loads) {
      OpBuilder b(op);
      Location loc = op.getLoc();
      Value word = b.create<LLVM::LoadOp>(loc, two, op.getAddr(), 8);
      Value pair = b.create<LLVM::UndefOp>(loc, op.getType());
      for (int64_t i : {0, 1}) {
        Value part =
            b.create<LLVM::ExtractElementOp>(loc, word, place(b, loc, i));
        pair = b.create<LLVM::InsertValueOp>(loc, pair, part, i);
      }
      op.replaceAllUsesWith(pair);
      op.erase();
    }
    for (LLVM::StoreOp op : stores) {
      OpBuilder b(op);
      Location loc = op.getLoc();
      Value word = b.create<LLVM::UndefOp>(loc, two);
      for (int64_t i : {0, 1}) {
        Value part = b.create<LLVM::ExtractValueOp>(loc, op.getValue(), i);
        word = b.create<LLVM::InsertElementOp>(loc, word, part, place(b, loc, i));
      }
      b.create<LLVM::StoreOp>(loc, word, op.getAddr(), 8);
      op.erase();
    }
  }
};

} // namespace

void mrlang::mri::registerDevicePasses() {
  PassRegistration<PairedAccessesPass>();
  PassRegistration<BlocksAtLaunchPass>();
  PassRegistration<ParallelizeOuterLoopsPass>();
  PassRegistration<CopiesToLinalgPass>();
  PassRegistration<ReductionsInnermostPass>();
  PassRegistration<CollapseParallelLoopsPass>();
  PassRegistration<AllocOnDevicePass>();
  PassRegistration<NarrowIndexDivisionsPass>();
  PassRegistration<SumsInRegistersPass>();
  PassRegistration<TransformedAxisFirstPass>();
}
