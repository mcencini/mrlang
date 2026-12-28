//===- SharePlaces.cpp - a thread per place of the grid, all images in it -===//
//
// What has no transform in it treats every place of the grid alike: sums over
// maps, coils and images of numbers that belong to that place.  Written one
// linalg operation after the other, each is a pass over the memory of its own, and
// each entry of its output reads anew what others have read.  On a card such passes
// are as quick as the memory, so what is read decides.
//
// Here the whole function, marked `mri.places`, becomes one loop over the places.
// Within it every number is worked out from those it is made of, starting at the
// outputs:
//
//   - an array given to the kernel is read once a place and entry, however often
//     it is used, and before the loop over the images if it is the same for all;
//   - an array made on the way (a model's derivative from its formula) is not held:
//     its numbers are made where they are needed;
//   - axes of known size are written out, so that all sums stay in registers;
//   - one axis may be of unknown size, the images of a series: a loop, and all sums
//     over it are made in the same.
//
// A processor takes as many places at once as its registers have lanes, with real and
// imaginary parts apart, in pieces of the grid that its threads share; what is left of
// a piece, one by one.
//
// The arrays are (.., grid..) with the grid in the same order at the end, or have
// no axis of the grid at all.  They may be parts of others (memref.subview), whose
// axes before the grid's then lie further apart.
//
//===----------------------------------------------------------------------===//

#include "mrlang/Dialect/MRI/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Complex/IR/Complex.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Pass/PassRegistry.h"

#include <map>

using namespace mlir;

namespace {

/// Where along an axis: a known entry (0 and up), the image that the loop is at, or
/// this place of the grid's axis d, GRID - d.
constexpr int64_t IMAGE = -1, GRID = -2;
using At = SmallVector<int64_t, 6>;

/// Places in a piece of the grid that a processor's thread takes.
constexpr int64_t PIECE = 1024;

/// A number, or a register of them; `im` is empty where it is real.
struct Number {
  Value re, im;
  explicit operator bool() const { return bool(re); }
};

struct Places {
  func::FuncOp func;
  OpBuilder before;       // all loops
  OpBuilder outer, inner; // before the loop over the images, and in it
  Location loc;
  unsigned grid; // axes of it
  int64_t lanes = 1;
  Value place, image, images;
  /// Numbers known already, those that differ from image to image apart.
  std::map<std::pair<void *, std::vector<int64_t>>, Number> same, differ;
  /// Sums over the images that are not made yet.
  SmallVector<std::pair<linalg::GenericOp, At>> wanted;
  DenseMap<Value, Value> flat; // the arrays given, their grid as one axis
  std::string wrong;

  Places(func::FuncOp func, unsigned grid)
      : func(func), before(func), outer(func), inner(func), loc(func.getLoc()), grid(grid) {}

  Number fail(const char *why) {
    if (wrong.empty())
      wrong = why;
    return {};
  }

  /// An array with the axes of the grid in one.
  Value flattened(Value given) {
    if (Value known = flat.lookup(given))
      return known;
    auto type = cast<MemRefType>(given.getType());
    const int64_t rank = type.getRank(), lead = rank - grid;
    if (lead < 0 || grid < 2)
      return flat[given] = given;
    SmallVector<ReassociationIndices> groups;
    for (int64_t d = 0; d < lead; ++d)
      groups.push_back({d});
    groups.emplace_back();
    for (int64_t d = lead; d < rank; ++d)
      groups.back().push_back(d);
    OpBuilder b(func.getContext());
    b.setInsertionPointAfterValue(given);
    return flat[given] = b.create<memref::CollapseShapeOp>(loc, given, groups);
  }

  /// How long an axis is, as an array given to the kernel tells; before all loops.
  Value length(OpBuilder &b, Value array, int64_t axis) {
    Operation *def = array.getDefiningOp();
    if (auto given = dyn_cast_or_null<bufferization::ToTensorOp>(def))
      return b.create<memref::DimOp>(loc, given.getMemref(), axis);
    if (isa_and_nonnull<tensor::CastOp, tensor::InsertSliceOp, tensor::ExtractSliceOp>(def))
      return length(b, def->getOperand(0), axis);
    auto op = dyn_cast_or_null<linalg::GenericOp>(def);
    if (!op)
      return {};
    AffineMap out = op.getMatchingIndexingMap(op.getDpsInitOperand(0));
    return length(b, op, out.getDimPosition(axis));
  }
  Value length(OpBuilder &b, linalg::GenericOp op, unsigned loop) {
    for (OpOperand *input : op.getDpsInputOperands())
      for (auto [i, e] : llvm::enumerate(op.getMatchingIndexingMap(input).getResults()))
        if (auto d = dyn_cast<AffineDimExpr>(e); d && d.getPosition() == loop)
          if (Value n = length(b, input->get(), i))
            return n;
    return {};
  }

  static bool varies(ArrayRef<int64_t> at) { return llvm::is_contained(at, IMAGE); }

  Value index(OpBuilder &b, int64_t at) {
    return at == IMAGE ? image : b.create<arith::ConstantIndexOp>(loc, at).getResult();
  }

  /// The indices of an array given to the kernel.
  FailureOr<SmallVector<Value>> indices(OpBuilder &b, ArrayRef<int64_t> at) {
    SmallVector<Value> out;
    unsigned axes = 0;
    for (int64_t i : at) {
      if (i > GRID)
        out.push_back(index(b, i));
      else if (GRID - i != int64_t(axes++))
        return failure();
    }
    if (axes && (axes != grid || at.back() > GRID))
      return failure();
    if (axes)
      out.push_back(place);
    return out;
  }

  Type wide(Type type) {
    return lanes > 1 && !type.isIndex() ? VectorType::get({lanes}, type) : type;
  }

  /// Where an entry of an array begins.
  Value address(OpBuilder &b, Value array, ValueRange at) {
    auto type = cast<MemRefType>(array.getType());
    auto lies = b.create<memref::ExtractStridedMetadataOp>(loc, array);
    Value i = lies.getOffset();
    for (auto [step, k] : llvm::zip(lies.getStrides(), at))
      i = b.create<arith::AddIOp>(loc, i, b.create<arith::MulIOp>(loc, k, step));
    Value p = b.create<memref::ExtractAlignedPointerAsIndexOp>(loc, array);
    auto pointer = LLVM::LLVMPointerType::get(b.getContext());
    p = b.create<LLVM::IntToPtrOp>(loc, pointer,
                                   b.create<arith::IndexCastOp>(loc, b.getI64Type(), p));
    Type elem = type.getElementType();
    if (auto pair = dyn_cast<ComplexType>(elem)) {
      elem = pair.getElementType();
      i = b.create<arith::MulIOp>(loc, i, index(b, 2));
    }
    return b.create<LLVM::GEPOp>(
        loc, pointer, elem, p,
        ValueRange{b.create<arith::IndexCastOp>(loc, b.getI64Type(), i).getResult()});
  }

  static unsigned bytes(Type real) { return real.getIntOrFloatBitWidth() / 8; }

  // A raw LLVM vector access advances by one element per lane, unlike a
  // memref access. Only the flattened grid axis must be contiguous: strides
  // of leading axes and the base offset can still be dynamic.
  static bool unitGridStride(Value array) {
    SmallVector<int64_t> strides;
    int64_t offset;
    return succeeded(getStridesAndOffset(cast<MemRefType>(array.getType()), strides, offset)) &&
           !strides.empty() && strides.back() == 1;
  }

  /// An entry of an array, `each`: of this place, not one for all of them.
  Number load(OpBuilder &b, Value array, ValueRange at, bool each) {
    Type elem = cast<MemRefType>(array.getType()).getElementType();
    auto pair = dyn_cast<ComplexType>(elem);
    if (lanes == 1 || !each) {
      Value v = b.create<memref::LoadOp>(loc, array, at);
      if (!pair)
        return {spread(b, v), {}};
      return {spread(b, b.create<complex::ReOp>(loc, v)),
              spread(b, b.create<complex::ImOp>(loc, v))};
    }
    if (!unitGridStride(array))
      return fail("a vector grid read without a statically unit stride");
    Type real = pair ? pair.getElementType() : elem;
    Value v = b.create<LLVM::LoadOp>(loc, VectorType::get({pair ? 2 * lanes : lanes}, real),
                                     address(b, array, at), bytes(real));
    if (!pair)
      return {v, {}};
    SmallVector<int64_t> even, odd;
    for (int64_t i = 0; i < lanes; ++i)
      even.push_back(2 * i), odd.push_back(2 * i + 1);
    return {b.create<vector::ShuffleOp>(loc, v, v, even),
            b.create<vector::ShuffleOp>(loc, v, v, odd)};
  }

  LogicalResult store(OpBuilder &b, Number v, Value array, ValueRange at) {
    Type elem = cast<MemRefType>(array.getType()).getElementType();
    if (lanes == 1) {
      Value all = v.im ? b.create<complex::CreateOp>(loc, elem, v.re, v.im).getResult() : v.re;
      b.create<memref::StoreOp>(loc, all, array, at);
      return success();
    }
    if (!unitGridStride(array))
      return fail("a vector grid write without a statically unit stride"), failure();
    Value all = v.re;
    if (v.im) {
      SmallVector<int64_t> which;
      for (int64_t i = 0; i < lanes; ++i)
        which.push_back(i), which.push_back(i + lanes);
      all = b.create<vector::ShuffleOp>(loc, v.re, v.im, which);
      elem = cast<ComplexType>(elem).getElementType();
    }
    b.create<LLVM::StoreOp>(loc, all, address(b, array, at), bytes(elem));
    return success();
  }

  Value spread(OpBuilder &b, Value v) {
    Type type = wide(v.getType());
    return type == v.getType() ? v : b.create<vector::BroadcastOp>(loc, type, v).getResult();
  }

  /// The number that `array` has at `at`; null where it waits for a sum over the
  /// images, or cannot be told.
  Number number(Value array, At at) {
    const bool each = varies(at);
    auto &known = each ? differ : same;
    auto key = std::make_pair(array.getAsOpaquePointer(),
                              std::vector<int64_t>(at.begin(), at.end()));
    if (auto it = known.find(key); it != known.end())
      return it->second;
    Number made = make(array, at, each ? inner : outer);
    if (made)
      known[key] = made;
    return made;
  }

  Number make(Value array, const At &at, OpBuilder &b) {
    Operation *def = array.getDefiningOp();
    if (auto given = dyn_cast_or_null<bufferization::ToTensorOp>(def)) {
      auto where = indices(b, at);
      if (failed(where))
        return fail("an array does not have the grid's axes last and in order");
      const bool whole = llvm::any_of(at, [](int64_t i) { return i <= GRID; });
      return load(b, whole ? flattened(given.getMemref()) : given.getMemref(), *where, whole);
    }
    if (auto cast = dyn_cast_or_null<tensor::CastOp>(def))
      return number(cast.getSource(), at);
    if (auto slice = dyn_cast_or_null<tensor::InsertSliceOp>(def)) {
      At inside = at;
      if (!slice.hasUnitStride() || slice.getSourceType().getRank() != int64_t(at.size()))
        return fail("a slice with steps");
      for (auto [d, i] : llvm::enumerate(at)) {
        auto from = getConstantIntValue(slice.getMixedOffsets()[d]);
        if (!from)
          return fail("a slice from an unknown place on");
        if (i < 0) {
          if (*from)
            return fail("a slice of the images or of the grid");
          continue;
        }
        auto size = getConstantIntValue(slice.getMixedSizes()[d]);
        if (!size)
          return fail("a slice of unknown size");
        if (i < *from || i >= *from + *size)
          return number(slice.getDest(), at);
        inside[d] = i - *from;
      }
      return number(slice.getSource(), inside);
    }
    if (auto slice = dyn_cast_or_null<tensor::ExtractSliceOp>(def)) {
      At inside = at;
      if (!slice.hasUnitStride() || slice.getSourceType().getRank() != int64_t(at.size()))
        return fail("a slice with steps");
      for (auto [d, i] : llvm::enumerate(at)) {
        auto from = getConstantIntValue(slice.getMixedOffsets()[d]);
        if (!from || (i < 0 && *from))
          return fail("a slice from an unknown place on");
        if (i >= 0)
          inside[d] = i + *from;
      }
      return number(slice.getSource(), inside);
    }
    auto op = dyn_cast_or_null<linalg::GenericOp>(def);
    if (!op || op.getNumDpsInits() != 1)
      return fail("something that is not made place by place");

    // The loops: those of the output, and what is summed.
    AffineMap out = op.getMatchingIndexingMap(op.getDpsInitOperand(0));
    if (!out.isProjectedPermutation())
      return fail("an output that is not read in order");
    At loops(op.getNumLoops(), std::numeric_limits<int64_t>::min());
    for (unsigned d = 0; d < out.getNumResults(); ++d)
      loops[out.getDimPosition(d)] = at[d];
    SmallVector<int64_t> sizes = op.getStaticLoopRanges();
    SmallVector<unsigned> summed;
    for (unsigned d = 0; d < loops.size(); ++d) {
      if (loops[d] != std::numeric_limits<int64_t>::min())
        continue;
      if (ShapedType::isDynamic(sizes[d])) {
        // All of them in one loop: wait until everything that needs it is known.
        if (varies(at))
          return fail("a sum over images for each image");
        wanted.push_back({op, at});
        return {};
      }
      loops[d] = 0;
      summed.push_back(d);
    }
    Number sum;
    if (!summed.empty())
      sum = zero(b, op);
    return terms(op, loops, summed, sizes, sum);
  }

  Number zero(OpBuilder &b, linalg::GenericOp op) {
    Type elem = cast<ShapedType>(op->getResult(0).getType()).getElementType();
    auto pair = dyn_cast<ComplexType>(elem);
    Type real = pair ? pair.getElementType() : elem;
    Value nought = spread(b, b.create<arith::ConstantOp>(loc, b.getFloatAttr(real, 0.0)));
    return {nought, pair ? nought : Value()};
  }

  /// `sum` with the terms of the loops in `summed`, one after the other.
  Number terms(linalg::GenericOp op, At loops, ArrayRef<unsigned> summed,
               ArrayRef<int64_t> sizes, Number sum) {
    while (true) {
      sum = term(op, loops, sum);
      if (!sum)
        return {};
      int64_t d = int64_t(summed.size()) - 1;
      for (; d >= 0; --d) {
        if (++loops[summed[d]] < sizes[summed[d]])
          break;
        loops[summed[d]] = 0;
      }
      if (d < 0)
        return sum;
    }
  }

  /// The body of `op` once.  `sum` is what it adds to, null where it does not.
  Number term(linalg::GenericOp op, ArrayRef<int64_t> loops, Number sum) {
    OpBuilder &b = varies(loops) ? inner : outer;
    Block *body = op.getBody();
    DenseMap<Value, Number> map;
    for (OpOperand *input : op.getDpsInputOperands()) {
      At at;
      for (AffineExpr e : op.getMatchingIndexingMap(input).getResults()) {
        if (auto d = dyn_cast<AffineDimExpr>(e)) {
          at.push_back(loops[d.getPosition()]);
          continue;
        }
        // An entry further on along an axis that is written out.
        SmallVector<AffineExpr> known;
        for (int64_t i : loops)
          known.push_back(b.getAffineConstantExpr(i));
        auto fixed = dyn_cast<AffineConstantExpr>(e.replaceDims(known));
        bool all = true;
        for (unsigned d = 0; d < loops.size(); ++d)
          all &= !e.isFunctionOfDim(d) || loops[d] >= 0;
        if (!fixed || !all)
          return fail("an index that is not known");
        at.push_back(fixed.getValue());
      }
      BlockArgument arg = body->getArgument(input->getOperandNumber());
      if (arg.use_empty())
        continue;
      Number v = number(input->get(), at);
      if (!v)
        return {};
      map[arg] = v;
    }
    BlockArgument already = body->getArgument(op.getNumDpsInputs());
    if (sum)
      map[already] = sum;
    auto known = [&](Value v) -> Number {
      if (auto it = map.find(v); it != map.end())
        return it->second;
      return map[v] = {spread(outer, v), {}}; // a number given to the kernel
    };
    for (Operation &o : body->without_terminator()) {
      if (auto index = dyn_cast<linalg::IndexOp>(o)) {
        const int64_t i = loops[index.getDim()];
        if (i <= GRID)
          return fail("a number that depends on where the place is");
        map[index.getResult()] = {this->index(b, i), {}};
        continue;
      }
      if (auto choice = dyn_cast<arith::SelectOp>(o)) {
        // "The first term, or what there is and this one": sums begin at zero here.
        if (sum && choice.getFalseValue() == already && isZero(choice.getTrueValue())) {
          map[choice.getResult()] = sum;
          continue;
        }
        Value which = known(choice.getCondition()).re;
        Number x = known(choice.getTrueValue()), y = known(choice.getFalseValue());
        map[choice.getResult()] = {
            b.create<arith::SelectOp>(loc, which, x.re, y.re),
            x.im ? b.create<arith::SelectOp>(loc, which, x.im, y.im).getResult() : Value()};
        continue;
      }
      if (auto pair = dyn_cast<complex::CreateOp>(o)) {
        map[pair.getResult()] = {known(pair.getReal()).re, known(pair.getImaginary()).re};
        continue;
      }
      if (auto part = dyn_cast<complex::ReOp>(o)) {
        map[part.getResult()] = {known(part.getComplex()).re, {}};
        continue;
      }
      if (auto part = dyn_cast<complex::ImOp>(o)) {
        map[part.getResult()] = {known(part.getComplex()).im, {}};
        continue;
      }
      if (o.getNumResults() != 1 || o.getNumRegions() || !isMemoryEffectFree(&o) ||
          isa<ComplexType>(o.getResult(0).getType()))
        return fail("a body with more than arithmetic in it");
      if (isa<arith::ConstantOp>(o)) {
        map[o.getResult(0)] = {spread(b, b.clone(o)->getResult(0)), {}};
        continue;
      }
      // An operation on numbers is one on registers; indices stay as they are.
      SmallVector<Value> operands;
      for (Value v : o.getOperands())
        operands.push_back(known(v).re);
      Type type = o.getResult(0).getType();
      if (lanes > 1 && llvm::any_of(operands, [](Value v) { return isa<VectorType>(v.getType()); }))
        type = wide(type);
      Operation *made = b.create(loc, o.getName().getIdentifier(), operands, type, o.getAttrs());
      if (lanes > 1 && isa<arith::MulFOp, arith::AddFOp, arith::SubFOp>(made))
        made->setAttr("fastmath", arith::FastMathFlagsAttr::get(b.getContext(),
                                                                arith::FastMathFlags::contract));
      map[o.getResult(0)] = {made->getResult(0), {}};
    }
    return known(body->getTerminator()->getOperand(0));
  }

  static bool isZero(Value v) {
    if (auto pair = v.getDefiningOp<complex::CreateOp>())
      return isZero(pair.getReal()) && isZero(pair.getImaginary());
    return matchPattern(v, m_AnyZeroFloat());
  }

  /// Opens a loop over the images; `body` gives what each hands on to the next.
  using Body = function_ref<LogicalResult(ArrayRef<Number>, SmallVector<Number> &)>;
  LogicalResult overImages(ArrayRef<Number> begin, Body body, SmallVector<Number> &last) {
    SmallVector<Value> first, parts;
    for (Number v : begin) {
      first.push_back(v.re);
      if (v.im)
        first.push_back(v.im);
    }
    // The numbers that these parts are of.
    auto joined = [&](ValueRange from) {
      SmallVector<Number> all;
      unsigned i = 0;
      for (Number v : begin) {
        all.push_back({from[i], v.im ? from[i + 1] : Value()});
        i += v.im ? 2 : 1;
      }
      return all;
    };
    Value zero = outer.create<arith::ConstantIndexOp>(loc, 0);
    Value one = outer.create<arith::ConstantIndexOp>(loc, 1);
    auto loop = outer.create<scf::ForOp>(loc, zero, images, one, first);
    if (first.empty())
      loop.getBody()->getTerminator()->erase();
    outer.setInsertionPoint(loop);
    inner.setInsertionPointToStart(loop.getBody());
    image = loop.getInductionVar();
    SmallVector<Number> next;
    if (failed(body(joined(loop.getRegionIterArgs()), next)))
      return failure();
    for (Number v : next) {
      parts.push_back(v.re);
      if (v.im)
        parts.push_back(v.im);
    }
    inner.create<scf::YieldOp>(loc, parts);
    differ.clear();
    outer.setInsertionPointAfter(loop);
    last = joined(loop.getResults());
    return success();
  }

  /// Makes every sum over the images that was asked for.
  LogicalResult makeSums() {
    auto now = std::move(wanted);
    wanted.clear();
    SmallVector<std::pair<linalg::GenericOp, At>> each;
    for (auto &w : now)
      if (llvm::none_of(each, [&](auto &e) { return e.first == w.first && e.second == w.second; }))
        each.push_back(w);
    if (!images) {
      linalg::GenericOp op = each[0].first;
      SmallVector<int64_t> sizes = op.getStaticLoopRanges();
      for (unsigned d = 0; d < sizes.size() && !images; ++d)
        if (ShapedType::isDynamic(sizes[d]) &&
            op.getIteratorTypesArray()[d] == utils::IteratorType::reduction)
          images = length(before, op, d);
      if (!images)
        return fail("a sum over nobody knows how many images"), failure();
    }
    SmallVector<Number> first, last;
    for (auto &[op, at] : each)
      first.push_back(zero(outer, op));
    auto body = [&](ArrayRef<Number> sums, SmallVector<Number> &next) -> LogicalResult {
      for (auto [w, sum] : llvm::zip(each, sums)) {
        linalg::GenericOp op = w.first;
        AffineMap out = op.getMatchingIndexingMap(op.getDpsInitOperand(0));
        At loops(op.getNumLoops(), std::numeric_limits<int64_t>::min());
        for (unsigned d = 0; d < out.getNumResults(); ++d)
          loops[out.getDimPosition(d)] = w.second[d];
        SmallVector<int64_t> sizes = op.getStaticLoopRanges();
        SmallVector<unsigned> summed;
        for (unsigned d = 0; d < loops.size(); ++d) {
          if (loops[d] != std::numeric_limits<int64_t>::min())
            continue;
          if (!ShapedType::isDynamic(sizes[d])) {
            loops[d] = 0;
            summed.push_back(d);
          } else if (varies(loops)) {
            return fail("two axes of unknown size"), failure();
          } else {
            loops[d] = IMAGE;
          }
        }
        Number made = terms(op, loops, summed, sizes, sum);
        if (!made)
          return fail("a sum over images within another"), failure();
        next.push_back(made);
      }
      return success();
    };
    if (failed(overImages(first, body, last)))
      return failure();
    for (auto [w, sum] : llvm::zip(each, last))
      same[{w.first->getResult(0).getAsOpaquePointer(),
            std::vector<int64_t>(w.second.begin(), w.second.end())}] = sum;
    return success();
  }

  LogicalResult run() {
    SmallVector<bufferization::MaterializeInDestinationOp> ends;
    func.walk([&](bufferization::MaterializeInDestinationOp op) { ends.push_back(op); });
    if (ends.empty())
      return fail("no output"), failure();
    before.setInsertionPoint(ends.back());
    OpBuilder &top = before;
    Value zero = top.create<arith::ConstantIndexOp>(loc, 0);
    Value one = top.create<arith::ConstantIndexOp>(loc, 1);

    // The entries of the outputs that a place has: known ones, times the images.
    std::optional<bool> every; // an output for every image, not sums over them
    Value count;
    for (auto end : ends) {
      auto type = dyn_cast<MemRefType>(end.getDest().getType());
      const int64_t lead = type ? type.getRank() - int64_t(grid) : -1;
      if (lead < 0)
        return fail("an output without the grid"), failure();
      bool each = false;
      SmallVector<At> entries{At{}};
      for (int64_t d = 0; d < lead; ++d) {
        SmallVector<At> more;
        const bool open = type.isDynamicDim(d);
        if (open && each)
          return fail("two axes of unknown size"), failure();
        each |= open;
        if (open && !images)
          images = top.create<memref::DimOp>(loc, end.getDest(), d);
        for (const At &e : entries)
          for (int64_t i = 0; i < (open ? 1 : type.getDimSize(d)); ++i) {
            more.push_back(e);
            more.back().push_back(open ? IMAGE : i);
          }
        entries = std::move(more);
      }
      if (every.value_or(each) != each)
        return fail("outputs with and without the images"), failure();
      every = each;
      for (At &e : entries) {
        for (unsigned d = 0; d < grid; ++d)
          e.push_back(GRID - int64_t(d));
        outputs.push_back({end.getSource(), end.getDest(), e});
      }
      if (!count)
        count = top.create<memref::DimOp>(loc, flattened(end.getDest()), lead);
    }
    // The numbers at `place`, from where `b` is on.
    auto here = [&](OpBuilder &b, Value i, int64_t registers) -> LogicalResult {
      place = i, lanes = registers;
      same.clear();
      outer.restoreInsertionPoint(b.saveInsertionPoint());
      if (*every) {
        SmallVector<Number> none;
        auto body = [&](ArrayRef<Number>, SmallVector<Number> &) {
          return all(inner);
        };
        if (failed(overImages({}, body, none)))
          return fail("a sum over images for each image"), failure();
        return success();
      }
      while (failed(all(outer)))
        if (!wrong.empty() || failed(makeSums()))
          return failure();
      return success();
    };

    const int64_t registers = lanes;
    Value step = top.create<arith::ConstantIndexOp>(loc, registers > 1 ? PIECE : 1);
    auto loop = top.create<scf::ParallelOp>(loc, ValueRange{zero}, ValueRange{count},
                                            ValueRange{step});
    OpBuilder b(loop.getBody()->getTerminator());
    before.setInsertionPoint(loop);
    Value from = loop.getInductionVars()[0];
    if (registers == 1) {
      if (failed(here(b, from, 1)))
        return failure();
    } else {
      Value left = b.create<arith::SubIOp>(loc, count, from);
      left = b.create<arith::MinUIOp>(loc, left, step);
      Value lane = b.create<arith::ConstantIndexOp>(loc, registers);
      Value whole = b.create<arith::SubIOp>(loc, left, b.create<arith::RemUIOp>(loc, left, lane));
      Value mid = b.create<arith::AddIOp>(loc, from, whole);
      Value end = b.create<arith::AddIOp>(loc, from, left);
      auto many = b.create<scf::ForOp>(loc, from, mid, lane);
      auto rest = b.create<scf::ForOp>(loc, mid, end, one);
      for (auto [piece, n] : {std::pair(many, registers), std::pair(rest, int64_t(1))}) {
        OpBuilder in(piece.getBody()->getTerminator());
        if (failed(here(in, piece.getInductionVar(), n)))
          return failure();
      }
    }
    for (auto end : ends)
      end.erase();
    return success();
  }

  /// An entry of an output, that every place has.
  struct Output {
    Value result, into;
    At at;
  };
  SmallVector<Output> outputs;

  /// Makes all outputs, and only then writes them: they may be inputs too.
  LogicalResult all(OpBuilder &b) {
    SmallVector<Number> made;
    for (const Output &o : outputs)
      made.push_back(number(o.result, o.at));
    if (!wrong.empty() || !wanted.empty())
      return failure();
    for (auto [o, v] : llvm::zip(outputs, made))
      if (failed(store(b, v, flattened(o.into), *indices(b, o.at))))
        return failure();
    return success();
  }
};

struct SharePlacesPass : PassWrapper<SharePlacesPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SharePlacesPass)
  SharePlacesPass() = default;
  SharePlacesPass(const SharePlacesPass &other) : PassWrapper(other) {}
  Option<int64_t> lanes{*this, "lanes",
                        llvm::cl::desc("Places at once, a processor's; 1 for a card's threads"),
                        llvm::cl::init(1)};
  StringRef getArgument() const final { return "mri-share-places"; }
  StringRef getDescription() const final {
    return "One loop over the places of the grid for a function marked mri.places";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, complex::ComplexDialect, LLVM::LLVMDialect,
                    memref::MemRefDialect, scf::SCFDialect, vector::VectorDialect>();
  }

  void runOnOperation() override {
    auto grid = getOperation()->getAttrOfType<IntegerAttr>("mri.places");
    if (!grid)
      return;
    if (lanes <= 0) {
      getOperation().emitError("the number of places per register must be positive");
      return signalPassFailure();
    }
    Places places(getOperation(), unsigned(grid.getInt()));
    places.lanes = lanes;
    if (failed(places.run())) {
      getOperation().emitError("not a function of one place at a time: ") << places.wrong;
      return signalPassFailure();
    }
    getOperation()->removeAttr("mri.places");
    // What the numbers were made after is not needed: from its users on.
    bool erased = true;
    while (erased) {
      erased = false;
      SmallVector<Operation *> dead;
      getOperation().walk([&](Operation *op) {
        if (op != getOperation() && isOpTriviallyDead(op))
          dead.push_back(op);
      });
      for (Operation *op : dead)
        if (op->use_empty()) {
          op->erase();
          erased = true;
          break;
        }
    }
  }
};

} // namespace

void mrlang::mri::registerPlacesPasses() { PassRegistration<SharePlacesPass>(); }
