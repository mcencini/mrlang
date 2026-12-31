//===- WalkStencils.cpp - several stencils in one launch on a card --------===//
//
// A function whose answer is a chain of stencils, each maybe followed by a function of
// every place, and that says how large a tile is:
//
//   func.func @k(...) attributes {mri.tile = array<i64: 192, 16, 16>, mri.threads = 256}
//
// becomes one launch without an array for what lies between the steps.  A block owns a
// tile of the answer and walks along the first axis.  At each plane its threads take
// every step once: the first reads the field, the others the last few planes of the
// step before, which the block keeps in its shared memory with the halo that the steps
// after it still need, and the last one writes the answer.  A step runs one plane more
// ahead than its successor reads, so that all of them share one barrier a plane.
//
// What a halo holds: a place beyond the grid stands for the place that it wraps to if
// the axis is periodic.  On the other axes places beyond the grid are never made nor
// used: a read past the end counts nothing, or is brought back to the end, which is
// never further from the reader.
//
// Without the attribute, and on a processor, the same function is a pass over the data
// for each stencil.
//
//===----------------------------------------------------------------------===//

#include "StencilAccess.h"
#include "common/walks.h"
#include "mrlang/Dialect/MRI/Passes.h"

#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "mlir/Pass/PassRegistry.h"

using namespace mlir;
using namespace mrlang::mri;

namespace {

/// Coefficients that a thread keeps in registers, in real numbers.
constexpr int64_t HELD = 16;

struct Term {
  stencil::Term route; // offset: signed steps, the shorter way around a periodic axis
  size_t index;
};

struct Stage : mrlang::walks::Step, mrlang::walks::Halo {
  StencilOp op;
  bool adjoint = false;
  SmallVector<linalg::GenericOp> after; // functions of every place of the sum
  Type kind;                            // of what it gives
  SmallVector<Term> added;
  Value weights;
  SmallVector<Value> held;
  Value first, end; // the planes it makes
  Value kept; // in shared memory: planes, channels, places of a plane

  bool routed() { return op.getRoutes().has_value(); }
};

struct Walk {
  ImplicitLocOpBuilder b;
  std::vector<Stage> stages; // in the order they are taken
  Value field, answer;
  mrlang::walks::Extents tile, grid;
  int64_t threads;

  Value index(int64_t i) { return b.create<arith::ConstantIndexOp>(i); }
  Value add(Value x, Value y) { return b.create<arith::AddIOp>(x, y); }
  Value add(Value x, int64_t y) { return y ? add(x, index(y)) : x; }
  Value sub(Value x, Value y) { return b.create<arith::SubIOp>(x, y); }
  Value less(Value x, Value y) {
    return b.create<arith::CmpIOp>(arith::CmpIPredicate::ult, x, y);
  }
  Value both(Value x, Value y) {
    return x ? b.create<arith::AndIOp>(x, y).getResult() : y;
  }

  static Type stored(Type kind) {
    auto pair = dyn_cast<ComplexType>(kind);
    return pair ? VectorType::get({2}, pair.getElementType()) : kind;
  }
  Value take(Stage &s, Value plane, int64_t channel, Value place) {
    Value v = b.create<memref::LoadOp>(s.kept, ValueRange{plane, index(channel), place});
    if (!isa<ComplexType>(s.kind))
      return v;
    return b.create<complex::CreateOp>(s.kind, b.create<vector::ExtractOp>(v, 0),
                                       b.create<vector::ExtractOp>(v, 1));
  }
  void keep(Stage &s, Value v, Value plane, int64_t channel, Value place) {
    if (isa<ComplexType>(s.kind))
      v = b.create<vector::InsertOp>(
          b.create<complex::ImOp>(v).getResult(),
          b.create<vector::SplatOp>(cast<VectorType>(stored(s.kind)),
                                    b.create<complex::ReOp>(v)),
          1);
    b.create<memref::StoreOp>(v, s.kept, ValueRange{plane, index(channel), place});
  }

  /// Everything a stage gives at one place.  `at` is the place in the grid, `beyond` the
  /// same before it was wrapped, `in` its coordinates in the stage's own halo.
  SmallVector<Value> sums(size_t k, ValueRange at, ValueRange beyond, ValueRange in,
                          Value start) {
    Stage &s = stages[k];
    Location l = b.getLoc();
    const unsigned rank = grid.size();
    Type elem = s.op.getType().getCodomain().getElementType();
    SmallVector<Value> sum(s.outputs, emitZero(b, l, elem));
    for (Term &term : s.added) {
      const auto &d = term.route.offset;
      auto direction =
          s.adjoint ? stencil::Direction::Adjoint : stencil::Direction::Forward;
      Value valid;
      // Where it reads, in the grid: for the field and for weights at the source.
      SmallVector<Value> from;
      bool varying = cast<MemRefType>(s.weights.getType()).getRank() > 1;
      if (!k || (s.adjoint && varying))
        for (unsigned a = 0; a < rank; ++a) {
          int64_t step = stencilStep(
              s.op, s.op.getOffsets()[term.index * rank + a], a, direction);
          from.push_back(step ? offsetIndex(b, l, at[a], grid[a], index(step),
                                            stencilBoundary(s.op, a), valid)
                              : at[a]);
        }
      Value w;
      if (!s.held.empty()) {
        w = s.held[term.route.slot];
      } else {
        SmallVector<Value> of{index(term.route.slot)};
        if (varying)
          llvm::append_range(of, s.adjoint ? ValueRange(from) : at);
        w = b.create<memref::LoadOp>(s.weights, of);
      }
      const int64_t input = s.adjoint ? term.route.output : term.route.input;
      const int64_t output = s.adjoint ? term.route.input : term.route.output;
      Value v;
      if (!k) {
        if (s.routed())
          from.insert(from.begin(), index(input));
        v = b.create<memref::LoadOp>(field, from);
      } else {
        Stage &before = stages[k - 1];
        SmallVector<Value> local;
        valid = {};
        for (unsigned a = 0; a < rank; ++a) {
          // A halo's coordinates begin `left` before the tile.
          int64_t ahead = a ? before.left[a] - s.left[a] : 0;
          Value there = add(in[a], ahead + d[a]);
          if (d[a] && !s.periodic[a]) {
            Value shifted = add(beyond[a], d[a]);
            Value inside = less(shifted, index(grid[a]));
            if (stencilBoundary(s.op, a) == stencil::Boundary::Zero) {
              valid = both(valid, inside);
            } else {
              Value end = index(d[a] < 0 ? 0 : grid[a] - 1);
              there = b.create<arith::SelectOp>(
                  inside, there, add(add(in[a], ahead), sub(end, beyond[a])));
            }
          }
          local.push_back(there);
        }
        Value plane = b.create<arith::RemUIOp>(local[0], index(before.planes));
        v = take(before, plane, input, inPlane(before, local));
      }
      Value next = emitSum(b, l, sum[output], emitProduct(b, l, w, v, elem, s.adjoint),
                           elem);
      sum[output] = valid ? b.create<arith::SelectOp>(valid, next, sum[output]).getResult()
                          : next;
    }
    for (Value &v : sum)
      for (linalg::GenericOp g : s.after) {
        IRMapping map;
        map.map(g.getBody()->getArgument(0), v);
        for (Operation &op : g.getBody()->without_terminator())
          b.clone(op, map);
        v = map.lookupOrDefault(g.getBody()->getTerminator()->getOperand(0));
      }
    return sum;
  }

  Value inPlane(Stage &s, ValueRange local) {
    Value place = index(0);
    for (unsigned a = 1; a < grid.size(); ++a)
      place = add(b.create<arith::MulIOp>(place, index(s.width(a, tile))), local[a]);
    return place;
  }

  /// Halos, from the last step to the first, or why they cannot be.
  const char *measure() {
    std::vector<mrlang::walks::Step> steps(stages.begin(), stages.end());
    std::vector<mrlang::walks::Halo> around;
    const char *why = mrlang::walks::halos(grid, tile, steps, around);
    for (size_t k = 0; !why && k < stages.size(); ++k)
      static_cast<mrlang::walks::Halo &>(stages[k]) = around[k];
    return why;
  }

  void run() {
    const unsigned rank = grid.size();
    const int64_t count = stages.size();
    const int64_t warm = stages[0].left[0] + stages[0].lead;

    auto space = gpu::AddressSpaceAttr::get(b.getContext(), gpu::AddressSpace::Workgroup);
    SmallVector<Type> rooms;
    for (Stage &s : MutableArrayRef<Stage>(stages).drop_back())
      rooms.push_back(MemRefType::get({s.planes, s.outputs, s.places(tile)},
                                      stored(s.kind), MemRefLayoutAttrInterface{},
                                      space));
    SmallVector<Value> blocks(3, index(1));
    for (unsigned a = 0; a < rank; ++a)
      blocks[rank - 1 - a] = index((grid[a] - 1) / tile[a] + 1);
    // The runtime takes a block with one row of threads for a kernel of another kind.
    auto launch = b.create<gpu::LaunchOp>(blocks[0], blocks[1], blocks[2],
                                          index(threads / 2), index(2), index(1),
                                          Value(), Type(), ValueRange(), rooms);
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(&launch.getBody().front());
    for (auto [s, room] : llvm::zip(stages, launch.getWorkgroupAttributions()))
      s.kept = room;
    const Value zero = index(0), one = index(1);
    const Value me = add(b.create<arith::MulIOp>(launch.getThreadIds().y,
                                                 index(threads / 2)),
                         launch.getThreadIds().x);
    const Value ids[] = {launch.getBlockIds().x, launch.getBlockIds().y,
                         launch.getBlockIds().z};
    SmallVector<Value> corner;
    for (unsigned a = 0; a < rank; ++a)
      corner.push_back(b.create<arith::MulIOp>(ids[rank - 1 - a], index(tile[a])));
    const Value end = b.create<arith::MinUIOp>(add(corner[0], tile[0]), index(grid[0]));

    for (Stage &s : stages) {
      auto type = cast<MemRefType>(s.weights.getType());
      const int64_t slots = type.getDimSize(0);
      const int64_t reals = isa<ComplexType>(type.getElementType()) ? 2 : 1;
      if (type.getRank() == 1 && slots * reals <= HELD)
        for (int64_t i = 0; i < slots; ++i)
          s.held.push_back(b.create<memref::LoadOp>(s.weights, ValueRange{index(i)}));
      // Counted from `warm` planes before the tile, so that nothing is negative.
      s.first = index(warm - s.left[0]);
      s.end = add(sub(end, corner[0]), warm + s.right[0]);
      if (!s.wraps[0]) {
        // corner - warm + i >= 0, and < n.
        Value w = index(warm);
        Value early = b.create<arith::SubIOp>(w, b.create<arith::MinUIOp>(w, corner[0]));
        s.first = b.create<arith::MaxUIOp>(s.first, early);
        s.end = b.create<arith::MinUIOp>(s.end,
                                         sub(add(index(grid[0]), w), corner[0]));
      }
    }

    auto planes = b.create<scf::ForOp>(zero, add(sub(end, corner[0]), warm), one);
    b.setInsertionPointToStart(planes.getBody());
    for (int64_t k = 0; k < count; ++k) {
      Stage &s = stages[k];
      const bool last = k + 1 == count;
      // Planes from `warm` before the tile, and where that is in the grid.
      Value plane = add(planes.getInductionVar(), s.lead);
      Value good = both(b.create<arith::CmpIOp>(arith::CmpIPredicate::uge, plane, s.first),
                        less(plane, s.end));
      auto now = b.create<scf::IfOp>(good, /*withElseRegion=*/false);
      OpBuilder::InsertionGuard guard(b);
      b.setInsertionPointToStart(now.thenBlock());
      auto mine = b.create<scf::ForOp>(me, index(s.places(tile)), index(threads));
      b.setInsertionPointToStart(mine.getBody());
      SmallVector<Value> in(rank), beyond(rank), at(rank);
      Value rest = mine.getInductionVar(), inside;
      in[0] = plane;
      beyond[0] = sub(add(corner[0], plane), index(warm));
      for (unsigned a = rank - 1; a > 0; --a) {
        Value wide = index(s.width(a, tile));
        in[a] = a > 1 ? b.create<arith::RemUIOp>(rest, wide).getResult() : rest;
        if (a > 1)
          rest = b.create<arith::DivUIOp>(rest, wide);
        beyond[a] = sub(add(corner[a], in[a]), index(s.left[a]));
        if (last ? grid[a] % tile[a] != 0 : !s.wraps[a])
          inside = both(inside, less(beyond[a], index(grid[a])));
      }
      for (unsigned a = 0; a < rank; ++a) {
        at[a] = beyond[a];
        if (last || !s.wraps[a])
          continue;
        Value n = index(grid[a]);
        Value low = b.create<arith::CmpIOp>(arith::CmpIPredicate::slt, at[a], zero);
        Value high = b.create<arith::CmpIOp>(arith::CmpIPredicate::sge, at[a], n);
        at[a] = b.create<arith::SelectOp>(
            low, add(at[a], n), b.create<arith::SelectOp>(high, sub(at[a], n), at[a]));
      }
      if (inside)
        b.setInsertionPointToStart(
            b.create<scf::IfOp>(inside, /*withElseRegion=*/false).thenBlock());
      SmallVector<Value> made = sums(k, at, beyond, in, corner[0]);
      if (!last) {
        Value slot = b.create<arith::RemUIOp>(plane, index(s.planes));
        Value place = inPlane(s, in);
        for (auto [c, v] : llvm::enumerate(made))
          keep(s, v, slot, c, place);
        continue;
      }
      const bool channels =
          cast<MemRefType>(answer.getType()).getRank() > static_cast<int64_t>(rank);
      for (auto [c, v] : llvm::enumerate(made)) {
        SmallVector<Value> to(at);
        if (channels)
          to.insert(to.begin(), index(c));
        b.create<memref::StoreOp>(v, answer, to);
      }
    }
    if (count > 1)
      b.create<gpu::BarrierOp>();
    b.setInsertionPointToEnd(&launch.getBody().front());
    b.create<gpu::TerminatorOp>();
  }
};

struct WalkStencilsPass
    : PassWrapper<WalkStencilsPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(WalkStencilsPass)
  StringRef getArgument() const final { return "mri-walk-stencils"; }
  StringRef getDescription() const final {
    return "Several stencils as one launch that keeps its halos in shared memory";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, complex::ComplexDialect, gpu::GPUDialect,
                    memref::MemRefDialect, scf::SCFDialect, vector::VectorDialect>();
  }

  static Value memory(Value tensor) {
    auto from = tensor.getDefiningOp<bufferization::ToTensorOp>();
    return from ? from.getMemref() : Value();
  }

  /// The stage that an application of a stencil is, or why it is none.
  std::optional<StringRef> read(Stage &s, ApplyOp apply, ArrayRef<int64_t> grid) {
    Value op = apply.getOp();
    if (auto back = op.getDefiningOp<AdjointOp>()) {
      s.adjoint = true;
      op = back.getInput();
    }
    s.op = op.getDefiningOp<StencilOp>();
    if (!s.op || s.op.getByWeights())
      return "it takes stencils of a field only";
    if (!s.op.getFactor().empty() || s.op.getActiveTerms())
      return "products of fields take launches of their own";
    if (auto strides = s.op.getStrides();
        strides && llvm::any_of(*strides, [](int64_t n) { return n != 1; }))
      return "steps of one launch have one grid";
    s.weights = memory(s.op.getGiven());
    if (!s.weights)
      return "coefficients have to be in memory";
    const unsigned rank = s.op.getPeriodic().size();
    if (rank != grid.size())
      return "a tile has an extent for each axis";
    auto given = s.adjoint ? s.op.getType().getDomain() : s.op.getType().getCodomain();
    s.outputs = s.routed() ? given.getDimSize(0) : 1;
    if (!s.kind)
      s.kind = given.getElementType();
    s.below.assign(rank, 0), s.above.assign(rank, 0);
    for (unsigned a = 0; a < rank; ++a)
      s.periodic.push_back(stencilBoundary(s.op, a) == stencil::Boundary::Periodic);
    for (size_t t = 0; t < s.op.getOffsets().size() / rank; ++t) {
      Term term{stencilTerm(s.op, t), t};
      bool empty = false;
      for (unsigned a = 0; a < rank; ++a) {
        const int64_t n = grid[a];
        if (stencilExtent(s.op, a) != n)
          return "steps of one launch have one grid";
        const bool clamp = stencilBoundary(s.op, a) == stencil::Boundary::Clamp;
        int64_t d = mrlang::walks::signed_step(term.route.offset[a], n, s.periodic[a], clamp);
        empty |= !s.periodic[a] && (d == n || d == -n);
        if (s.adjoint && d && clamp)
          return "what an edge is repeated from takes a launch of its own";
        term.route.offset[a] = d = s.adjoint ? -d : d;
        if (empty)
          continue;
        s.below[a] = std::max(s.below[a], -d);
        s.above[a] = std::max(s.above[a], d);
      }
      if (!empty)
        s.added.push_back(term);
    }
    return std::nullopt;
  }

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    auto tile = func->getAttrOfType<DenseI64ArrayAttr>("mri.tile");
    if (!tile)
      return;
    auto fail = [&](StringRef why) {
      func.emitError("mri.tile: ") << why;
      signalPassFailure();
    };
    bufferization::MaterializeInDestinationOp end;
    int64_t ends = 0;
    func.walk([&](bufferization::MaterializeInDestinationOp op) { end = op, ++ends; });
    if (ends != 1 || !isa<MemRefType>(end.getDest().getType()))
      return fail("it needs one answer in memory");
    Walk walk{ImplicitLocOpBuilder(end.getLoc(), end), {}, {}, end.getDest(),
              {}, {}, 256};
    if (auto threads = func->getAttrOfType<IntegerAttr>("mri.threads"))
      walk.threads = threads.getInt();
    walk.tile.assign(tile.asArrayRef().begin(), tile.asArrayRef().end());
    const size_t rank = walk.tile.size();
    if (rank < 2 || rank > 3)
      return fail("a tile has two or three axes");
    if (walk.threads < 2 || walk.threads % 2 || walk.threads > 1024)
      return fail("a block has an even number of threads up to 1024");
    auto shape = cast<ShapedType>(end.getSource().getType()).getShape();
    if (shape.size() < rank || shape.size() > rank + 1)
      return fail("a tile has an extent for each axis");
    walk.grid.assign(shape.end() - rank, shape.end());

    // Back from the answer to the field.
    Value v = end.getSource();
    SmallVector<Operation *> chain;
    Stage stage;
    while (!memory(v)) {
      Operation *op = v.getDefiningOp();
      if (!op || !v.hasOneUse())
        return fail("what lies between two steps is used elsewhere");
      chain.push_back(op);
      if (auto each = dyn_cast<linalg::GenericOp>(op)) {
        if (each.getNumDpsInputs() != 1 || each.getNumResults() != 1 ||
            each.getNumLoops() != each.getNumParallelLoops() ||
            !llvm::all_of(each.getIndexingMapsArray(),
                          [](AffineMap m) { return m.isIdentity(); }) ||
            !each.getBody()->getArgument(1).use_empty())
          return fail("only functions of a place go between two steps");
        stage.after.insert(stage.after.begin(), each);
        if (!stage.kind)
          stage.kind = each.getBody()->getTerminator()->getOperand(0).getType();
        v = each.getDpsInputOperand(0)->get();
        continue;
      }
      auto apply = dyn_cast<ApplyOp>(op);
      if (!apply)
        return fail("only stencils and functions of a place go into one launch");
      if (auto why = read(stage, apply, walk.grid))
        return fail(*why);
      walk.stages.insert(walk.stages.begin(), stage);
      stage = Stage();
      v = apply.getInput();
    }
    if (walk.stages.empty() || !stage.after.empty())
      return fail("a function of the field itself takes a launch of its own");
    walk.field = memory(v);
    if (const char *why = walk.measure())
      return fail(why);
    walk.run();
    end.erase();
    for (Operation *op : chain)
      op->erase();
  }
};

} // namespace

void mrlang::mri::registerStencilPasses() { PassRegistration<WalkStencilsPass>(); }
