//===- ShareReads.cpp - one read for all who need the entry, on a card ----===//
//
// The adjoint of `mri.fold` gives every place r of the long grid what the short one
// holds at `from[r]`.  As a loop over r, each entry of the short array is read as often
// as places fall on it, and since these lie far apart on the grid, from the card's
// memory each time.  Samples to image, 12 coils of 32 x 432 x 496 with one line in 8,
// read the 82 MB of the last short array four times that way, beside 660 MB of maps.
//
// Here a thread takes a place q of the short grid with all the places `to[.., q]`:
//
//   for some of the places a:            WIDTH at a time, so that sums stay in registers
//     for every coil c:                  if what follows the fold adds up coils
//       v = x[c, .., q, ..]
//       sum[a] += what is made of v at the place to[a, q]
//     out[.., to[a, q], ..] = sum[a]
//
// It needs every place of the long grid to be one that something falls from, which is
// so if there are as many as entries in `to`.  Otherwise, and for a fold of one place,
// the plain loop runs: the kernel asks for the sizes.
//
// In the other direction every coil's pass over the image reads all of it:
//
//   out[c, .., q, ..] = sum_a maps[c, .., to[a, q], ..] * image[.., to[a, q], ..]
//
// There a thread takes WIDTH coils, and an entry of the image once for them.
//
// The fold is found by a mark on the comparison that emitFold (LowerToLinalg.cpp)
// makes of the entry of `from`; factors fused into the pass, such as coil maps, stay
// what they are.  The table `to` is an argument of the kernel that the mark names.
//
//===----------------------------------------------------------------------===//

#include "mrlang/Dialect/MRI/Passes.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Complex/IR/Complex.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

using namespace mlir;

namespace {

/// Places that a thread adds up at once.
constexpr int64_t WIDTH = 4;

/// One pass of a kernel, and the places of it that a thread takes together.
struct Together {
  linalg::GenericOp op;
  Value to, from;             // a fold's tables
  SmallVector<unsigned> axes; // the loops over the long grid, or over coils
  int sum = -1;               // the loop over what is added up
  /// What differs from place to place of one q, and from term to term of the sum.
  DenseSet<Value> placed, summed;
  DenseMap<Value, unsigned> given; // entries of `from`: q's index along the axis

  Block &body() { return op.getRegion().front(); }

  static int loopOf(Value index) {
    auto at = index.getDefiningOp<linalg::IndexOp>();
    return at ? int(at.getDim()) : -1;
  }

  /// The adjoint of a fold, by the mark that emitFold left.
  bool fold(arith::CmpIOp mark, func::FuncOp func) {
    const unsigned grid = mark->getAttrOfType<IntegerAttr>("mri.grid").getInt();
    to = func.getArgument(mark->getAttrOfType<IntegerAttr>("mri.fold").getInt());
    auto first = mark.getLhs().getDefiningOp<memref::LoadOp>();
    if (!first || op.getNumDpsInits() != 1 || !op.hasPureBufferSemantics())
      return false;
    from = first.getMemRef();
    for (unsigned g = 0; g < grid; ++g) {
      const int loop = loopOf(first.getIndices()[g]);
      if (loop < 0)
        return false;
      axes.push_back(loop);
    }
    return read();
  }

  /// An image times the maps of the coils along the first loop.
  bool coils() {
    if (op.getNumLoops() < 2 || op.getNumDpsInits() != 1 || !op.hasPureBufferSemantics() ||
        op.getIteratorTypesArray()[0] != utils::IteratorType::parallel)
      return false;
    axes.push_back(0);
    if (!read())
      return false;
    // Tables are small: it is an image that does not depend on the coil.
    const int64_t grid = op.getNumLoops() - 1 - (sum >= 0);
    auto image = [&](Value array, Value entry) {
      auto type = cast<MemRefType>(array.getType());
      return isa<ComplexType>(type.getElementType()) && type.getRank() == grid &&
             !entry.use_empty() && !placed.contains(entry);
    };
    bool some = false;
    for (OpOperand *input : op.getDpsInputOperands())
      some |= image(input->get(), body().getArgument(input->getOperandNumber()));
    for (auto load : body().getOps<memref::LoadOp>())
      some |= image(load.getMemRef(), load.getResult());
    return some;
  }

  /// What the pass is made of, and which of it differs from place to place.
  bool read() {
    const unsigned grid = axes.size();
    SmallVector<utils::IteratorType> kinds = op.getIteratorTypesArray();
    for (auto [loop, kind] : llvm::enumerate(kinds))
      if (kind != utils::IteratorType::parallel) {
        if (sum >= 0)
          return false;
        sum = loop;
      }
    AffineMap out = op.getMatchingIndexingMap(op.getDpsInitOperand(0));
    if (!out.isProjectedPermutation() || out.getNumResults() + (sum >= 0) != kinds.size() ||
        llvm::is_contained(axes, unsigned(sum)))
      return false;

    auto uses = [&](AffineMap map, unsigned loop) { return map.isFunctionOfDim(loop); };
    for (OpOperand *input : op.getDpsInputOperands()) {
      if (!isa<MemRefType>(input->get().getType()))
        return false;
      AffineMap map = op.getMatchingIndexingMap(input);
      Value arg = body().getArgument(input->getOperandNumber());
      if (llvm::any_of(axes, [&](unsigned a) { return uses(map, a); }))
        placed.insert(arg);
      if (sum >= 0 && uses(map, sum))
        summed.insert(arg);
    }
    Value held = op.getRegionOutputArgs()[0];
    if (sum < 0 ? !held.use_empty() : !startsAtZero(held))
      return false;
    placed.insert(held);
    summed.insert(held);
    for (Operation &each : body().without_terminator()) {
      if (each.getNumRegions() || each.getNumResults() != 1)
        return false;
      Value made = each.getResult(0);
      if (auto index = dyn_cast<linalg::IndexOp>(each)) {
        if (llvm::is_contained(axes, index.getDim()))
          placed.insert(made);
        if (int(index.getDim()) == sum)
          summed.insert(made);
        continue;
      }
      auto load = dyn_cast<memref::LoadOp>(each);
      if (!load && !isPure(&each))
        return false;
      if (load && from && load.getMemRef() == from) {
        APInt axis;
        for (unsigned g = 0; g < grid; ++g)
          if (loopOf(load.getIndices()[g]) != int(axes[g]))
            return false;
        if (!matchPattern(load.getIndices()[grid], m_ConstantInt(&axis)))
          return false;
        given[made] = axis.getZExtValue();
        continue;
      }
      for (Value v : each.getOperands()) {
        if (placed.contains(v))
          placed.insert(made);
        if (summed.contains(v))
          summed.insert(made);
      }
    }
    return true;
  }

  /// Whether what the output holds is used from the second term on alone.
  bool startsAtZero(Value held) {
    return llvm::all_of(held.getUsers(), [&](Operation *user) {
      auto select = dyn_cast<arith::SelectOp>(user);
      auto first = select ? select.getCondition().getDefiningOp<arith::CmpIOp>()
                          : arith::CmpIOp();
      return first && select.getFalseValue() == held && select.getTrueValue() != held &&
             first.getPredicate() == arith::CmpIPredicate::eq &&
             loopOf(first.getLhs()) == sum && matchPattern(first.getRhs(), m_Zero());
    });
  }

  void run() {
    ImplicitLocOpBuilder b(op.getLoc(), op);
    auto number = [&](int64_t v) -> Value { return b.create<arith::ConstantIndexOp>(v); };
    auto size = [&](Value array, unsigned d) -> Value {
      return b.create<memref::DimOp>(array, int64_t(d));
    };
    Value zero = number(0), one = number(1), width = number(WIDTH);
    Value places, fits;
    SmallVector<Value> ends;
    for (Range range : cast<linalg::LinalgOp>(op.getOperation()).createLoopRanges(b, b.getLoc()))
      ends.push_back(getValueOrCreateConstantIndexOp(b, b.getLoc(), range.size));
    if (to) {
      places = size(to, 0);
      Value all = places, here = one;
      for (auto [g, axis] : llvm::enumerate(axes)) {
        Value some = size(to, g + 1);
        all = b.create<arith::MulIOp>(all, some);
        here = b.create<arith::MulIOp>(here, ends[axis]);
        ends[axis] = some;
      }
      fits = b.create<arith::CmpIOp>(arith::CmpIPredicate::eq, all, here);
    } else {
      places = ends[0];
      ends[0] = b.create<arith::DivUIOp>(
          b.create<arith::AddIOp>(places, number(WIDTH - 1)), width);
      fits = b.create<arith::ConstantIntOp>(1, 1);
    }
    fits = b.create<arith::AndIOp>(
        fits, b.create<arith::CmpIOp>(arith::CmpIPredicate::ugt, places, one));
    Value terms = sum >= 0 ? ends[sum] : Value();
    auto either = b.create<scf::IfOp>(fits, /*withElseRegion=*/true);
    op->moveBefore(either.elseBlock()->getTerminator());
    b.setInsertionPoint(either.thenBlock()->getTerminator());

    SmallVector<Value> upper;
    SmallVector<unsigned> loops;
    for (unsigned d = 0; d < ends.size(); ++d)
      if (int(d) != sum) {
        upper.push_back(ends[d]);
        loops.push_back(d);
      }
    auto each = b.create<scf::ParallelOp>(SmallVector<Value>(upper.size(), zero), upper,
                                          SmallVector<Value>(upper.size(), one));
    b.setInsertionPoint(each.getBody()->getTerminator());
    SmallVector<Value> at(ends.size());
    for (auto [d, iv] : llvm::zip(loops, each.getInductionVars()))
      at[d] = iv;
    SmallVector<Value> short_; // q
    for (unsigned axis : axes)
      short_.push_back(at[axis]);
    Value group;
    if (to) {
      auto loop = b.create<scf::ForOp>(zero, places, width);
      b.setInsertionPoint(loop.getBody()->getTerminator());
      group = loop.getInductionVar();
    } else {
      group = b.create<arith::MulIOp>(at[0], width);
    }

    // The places of this group; one that is not there does as the first, unused.
    IRMapping shared;
    SmallVector<IRMapping> own(WIDTH);
    SmallVector<Value> there(WIDTH);
    SmallVector<SmallVector<Value>> where(WIDTH, at);
    for (int64_t w = 0; w < WIDTH; ++w) {
      Value a = b.create<arith::AddIOp>(group, number(w));
      there[w] = b.create<arith::CmpIOp>(arith::CmpIPredicate::ult, a, places);
      a = b.create<arith::SelectOp>(there[w], a, zero);
      if (!to)
        where[w][0] = a;
      for (auto [g, axis] : llvm::enumerate(to ? ArrayRef<unsigned>(axes) : ArrayRef<unsigned>())) {
        SmallVector<Value> entry{a};
        entry.append(short_.begin(), short_.end());
        entry.push_back(number(g));
        where[w][axis] = b.create<arith::IndexCastOp>(
            b.getIndexType(), b.create<memref::LoadOp>(to, entry));
      }
    }

    AffineMap outMap = op.getMatchingIndexingMap(op.getDpsInitOperand(0));
    auto entries = [&](AffineMap map, ArrayRef<Value> loops) {
      SmallVector<Value> out;
      for (AffineExpr e : map.getResults()) {
        if (auto d = dyn_cast<AffineDimExpr>(e)) {
          out.push_back(loops[d.getPosition()]);
          continue;
        }
        // Loops that are not there yet do not occur in it.
        SmallVector<Value> known(loops);
        std::replace(known.begin(), known.end(), Value(), zero);
          out.push_back(b.createOrFold<affine::AffineApplyOp>(
              AffineMap::get(map.getNumDims(), 0, e), known));
      }
      return out;
    };
    // What is made of `v` for one place, or for all of them, with what is so far known.
    auto make = [&](Operation *each, IRMapping &known, ArrayRef<Value> loops) {
      if (auto index = dyn_cast<linalg::IndexOp>(each)) {
        known.map(index.getResult(), loops[index.getDim()]);
      } else if (auto it = given.find(each->getResult(0)); it != given.end()) {
        known.map(each->getResult(0),
                  b.create<arith::IndexCastOp>(each->getResult(0).getType(),
                                               short_[it->second]));
      } else {
        Operation *made = b.clone(*each, known);
        made->removeAttr("mri.fold");
        made->removeAttr("mri.grid");
      }
    };
    auto fetch = [&](bool inSum, bool perPlace, IRMapping &known, ArrayRef<Value> loops) {
      for (OpOperand *input : op.getDpsInputOperands()) {
        Value arg = body().getArgument(input->getOperandNumber());
        if (arg.use_empty() || summed.contains(arg) != inSum ||
            placed.contains(arg) != perPlace)
          continue;
        known.map(arg, b.create<memref::LoadOp>(
                           input->get(), entries(op.getMatchingIndexingMap(input), loops)));
      }
      for (Operation &each : body().without_terminator())
        if (Value made = each.getResult(0);
            summed.contains(made) == inSum && placed.contains(made) == perPlace)
          make(&each, known, loops);
    };
    // In front of the sum: first what all places share.  The rest sees it.
    fetch(false, false, shared, at);
    for (int64_t w = 0; w < WIDTH; ++w) {
      own[w] = shared;
      fetch(false, true, own[w], where[w]);
    }
    Value result = body().getTerminator()->getOperand(0);
    SmallVector<Value> done(WIDTH);
    if (sum >= 0) {
      Type type = result.getType();
      Value none;
      if (auto pair = dyn_cast<ComplexType>(type)) {
        Value part = b.create<arith::ConstantOp>(b.getFloatAttr(pair.getElementType(), 0.0));
        none = b.create<complex::CreateOp>(type, part, part);
      } else {
        none = b.create<arith::ConstantOp>(b.getFloatAttr(type, 0.0));
      }
      auto loop = b.create<scf::ForOp>(zero, terms, one, SmallVector<Value>(WIDTH, none));
      b.setInsertionPointToEnd(loop.getBody());
      at[sum] = loop.getInductionVar();
      IRMapping term = shared;
      fetch(true, false, term, at);
      SmallVector<Value> next;
      for (int64_t w = 0; w < WIDTH; ++w) {
        where[w][sum] = loop.getInductionVar();
        Value so = loop.getRegionIterArgs()[w];
        auto more = b.create<scf::IfOp>(TypeRange{type}, there[w], /*withElseRegion=*/true);
        b.setInsertionPointToEnd(more.elseBlock());
        b.create<scf::YieldOp>(so);
        b.setInsertionPointToEnd(more.thenBlock());
        IRMapping known = own[w];
        for (auto [from, made] : term.getValueMap())
          known.map(from, made);
        known.map(Value(op.getRegionOutputArgs()[0]), so);
        fetch(true, true, known, where[w]);
        b.create<scf::YieldOp>(known.lookup(result));
        b.setInsertionPointAfter(more);
        next.push_back(more.getResult(0));
      }
      b.create<scf::YieldOp>(next);
      b.setInsertionPointAfter(loop);
      done.assign(loop.getResults().begin(), loop.getResults().end());
    } else {
      for (int64_t w = 0; w < WIDTH; ++w)
        done[w] = own[w].lookup(result);
    }
    for (int64_t w = 0; w < WIDTH; ++w) {
      auto put = b.create<scf::IfOp>(there[w], /*withElseRegion=*/false);
      b.setInsertionPoint(put.thenBlock()->getTerminator());
      b.create<memref::StoreOp>(done[w], op.getDpsInits()[0], entries(outMap, where[w]));
      b.setInsertionPointAfter(put);
    }
  }
};

struct ShareReadsPass : PassWrapper<ShareReadsPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ShareReadsPass)
  StringRef getArgument() const final { return "mri-share-reads"; }
  StringRef getDescription() const final {
    return "Read an entry once for the places a fold repeats it at, or for a few coils";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<affine::AffineDialect, arith::ArithDialect, complex::ComplexDialect,
                    memref::MemRefDialect, scf::SCFDialect>();
  }

  void runOnOperation() override {
    // Fused passes name their loops through maps: plain indices again.
    RewritePatternSet plain(&getContext());
    affine::AffineApplyOp::getCanonicalizationPatterns(plain, &getContext());
    if (failed(applyPatternsAndFoldGreedily(getOperation(), std::move(plain))))
      return signalPassFailure();
    SmallVector<arith::CmpIOp> marks;
    getOperation().walk([&](arith::CmpIOp op) {
      if (op->hasAttr("mri.fold"))
        marks.push_back(op);
    });
    DenseSet<Operation *> seen;
    for (arith::CmpIOp mark : marks) {
      auto op = dyn_cast<linalg::GenericOp>(mark->getParentOp());
      Together places;
      places.op = op;
      if (op && !seen.contains(op) && places.fold(mark, getOperation())) {
        seen.insert(op);
        places.run();
      }
    }
    SmallVector<linalg::GenericOp> passes;
    getOperation().walk([&](linalg::GenericOp op) { passes.push_back(op); });
    for (linalg::GenericOp op : passes) {
      Together places;
      places.op = op;
      if (!seen.contains(op) && places.coils())
        places.run();
    }
  }
};

} // namespace

void mrlang::mri::registerShareReadsPasses() { PassRegistration<ShareReadsPass>(); }
