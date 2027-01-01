//===- LowerToLinalg.cpp - mri.apply to linalg and kernels ----------------===//
//
// Walks the operator description under each mri.apply and emits the data
// path: element-wise passes as linalg.generic (so that linalg fusion merges
// neighbours) and transforms as mri kernels.
//
//===----------------------------------------------------------------------===//

#include "Arithmetic.h"
#include "StencilAccess.h"
#include "mrlang/Dialect/MRI/LocalStencil.h"
#include "mrlang/Dialect/MRI/MRIDialect.h"
#include "mrlang/Dialect/MRI/MRIOps.h"
#include "mrlang/Dialect/MRI/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Complex/IR/Complex.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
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
  /// A sign modulation still owed to `value` (the one that follows a
  /// centered FFT).  It is applied by whatever comes next, which lets a crop
  /// slice first and modulate only what it keeps.
  SmallVector<int64_t> owedAxes;
  Value owedFactor;
  Data() = default;
  Data(Value value, ArrayRef<OpFoldResult> sizes)
      : value(value), sizes(sizes.begin(), sizes.end()) {}
  explicit operator bool() const { return static_cast<bool>(value); }
};

/// Replace sizes that are only known at run time by the static ones `type`
/// declares, where it declares any.
void refine(OpBuilder &b, SmallVectorImpl<OpFoldResult> &sizes,
            RankedTensorType type) {
  for (auto [size, dim] : llvm::zip(sizes, type.getShape()))
    if (!ShapedType::isDynamic(dim))
      size = b.getIndexAttr(dim);
}

/// Whether `v` is what emitZero gives.
bool isZero(Value v) {
  if (auto pair = v.getDefiningOp<complex::CreateOp>())
    return isZero(pair.getReal()) && isZero(pair.getImaginary());
  return matchPattern(v, m_AnyZeroFloat());
}

struct Data;
Data settle(OpBuilder &b, Location loc, Data x);

/// mri.multiply.  Forward: out[lead.., i..] = w[..] * x[i..], one parallel
/// pass.  Adjoint: out[i..] = sum over lead of conj(w[..]) * x[lead.., i..].
Data emitMultiply(OpBuilder &b, Location loc, MultiplyOp op, Data x,
                  bool adjoint) {
  x = settle(b, loc, x);
  RankedTensorType domain = op.getType().getDomain();
  RankedTensorType codomain = op.getType().getCodomain();
  auto wtype = cast<RankedTensorType>(op.getWeights().getType());
  Type elem = codomain.getElementType();
  unsigned full = codomain.getRank(), small = domain.getRank();
  bool pairs = op.getPairs();
  unsigned wrank = wtype.getRank() - (pairs ? 1 : 0);
  unsigned lead = full - small, wlead = full - wrank;

  // Weights of which every entry along the second axis serves as many neighbours are
  // read in the loops' body, at a place that no affine map gives.
  const bool each = op.getEach();
  Value serves;
  if (each) {
    auto at = [&](Value of, unsigned d) {
      return getValueOrCreateConstantIndexOp(b, loc, tensor::getMixedSize(b, loc, of, d));
    };
    serves = b.create<arith::DivUIOp>(loc, at(x.value, adjoint ? wlead + 1 : wlead + 1 - lead),
                                      at(op.getWeights(), 1));
  }

  // The weights' access: aligned on the right, size-one dimensions broadcast.
  // Weights stored as pairs are read twice, at (.., 0) and (.., 1).
  SmallVector<AffineExpr> wexprs;
  for (unsigned j = 0; j < wrank; ++j)
    wexprs.push_back(wtype.getDimSize(j) == 1 ? b.getAffineConstantExpr(0)
                                              : b.getAffineDimExpr(wlead + j));
  SmallVector<AffineMap> wmaps;
  SmallVector<Value> winputs;
  for (unsigned part = 0; part < (each ? 0u : pairs ? 2u : 1u); ++part) {
    SmallVector<AffineExpr> exprs(wexprs.begin(), wexprs.end());
    if (pairs)
      exprs.push_back(b.getAffineConstantExpr(part));
    wmaps.push_back(AffineMap::get(full, 0, exprs, b.getContext()));
    winputs.push_back(op.getWeights());
  }
  AffineMap fullMap = b.getMultiDimIdentityMap(full);
  AffineMap smallMap = AffineMap::getMinorIdentityMap(full, small, b.getContext());
  auto product = [&](OpBuilder &nb, Location l, ValueRange args, bool conj) {
    if (each) {
      SmallVector<Value> at;
      for (unsigned j = 0; j < wrank; ++j) {
        Value i = wtype.getDimSize(j) == 1
                      ? Value(nb.create<arith::ConstantIndexOp>(l, 0))
                      : Value(nb.create<linalg::IndexOp>(l, wlead + j));
        at.push_back(j == 1 ? Value(nb.create<arith::DivUIOp>(l, i, serves)) : i);
      }
      auto part = [&](int64_t k) -> Value {
        SmallVector<Value> place(at);
        if (pairs)
          place.push_back(nb.create<arith::ConstantIndexOp>(l, k));
        return nb.create<tensor::ExtractOp>(l, op.getWeights(), place);
      };
      Value re = part(0);
      return emitProduct(nb, l, re, args[0], elem, conj, pairs ? part(1) : Value());
    }
    return emitProduct(nb, l, args[1], args[0], elem, conj,
                       pairs ? args[2] : Value());
  };
  unsigned outArg = 1 + winputs.size();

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
    SmallVector<Value> inputs{x.value};
    inputs.append(winputs.begin(), winputs.end());
    SmallVector<AffineMap> maps{smallMap};
    maps.append(wmaps.begin(), wmaps.end());
    maps.push_back(fullMap);
    auto generic = b.create<linalg::GenericOp>(
        loc, TypeRange{init.getType()}, inputs, ValueRange{init}, maps,
        iterators, [&](OpBuilder &nb, Location l, ValueRange args) {
          nb.create<linalg::YieldOp>(l, product(nb, l, args, false));
        });
    return Data(generic.getResult(0), sizes);
  }

  SmallVector<OpFoldResult> sizes(x.sizes.begin() + lead, x.sizes.end());
  refine(b, sizes, domain);
  Value init = b.create<tensor::EmptyOp>(loc, sizes, elem);
  SmallVector<utils::IteratorType> iterators(full, utils::IteratorType::parallel);
  for (unsigned i = 0; i < lead; ++i)
    iterators[i] = utils::IteratorType::reduction;
  // Not cleared first: the sum over the leading dimensions starts at its
  // first term (see firstOrSum), which saves a pass over the output.
  SmallVector<Value> inputs{x.value};
  inputs.append(winputs.begin(), winputs.end());
  SmallVector<AffineMap> maps{fullMap};
  maps.append(wmaps.begin(), wmaps.end());
  maps.push_back(smallMap);
  auto generic = b.create<linalg::GenericOp>(
      loc, TypeRange{init.getType()}, inputs, ValueRange{init}, maps, iterators,
      [&](OpBuilder &nb, Location l, ValueRange args) {
        Value term = product(nb, l, args, true);
        if (lead > 0) {
          Value zero = nb.create<arith::ConstantIndexOp>(l, 0);
          Value first;
          for (unsigned i = 0; i < lead; ++i) {
            Value at = nb.create<arith::CmpIOp>(
                l, arith::CmpIPredicate::eq, nb.create<linalg::IndexOp>(l, i), zero);
            first = first ? Value(nb.create<arith::AndIOp>(l, first, at)) : at;
          }
          Value sum = nb.create<arith::SelectOp>(l, first, emitZero(nb, l, elem),
                                                 args[outArg]);
          term = emitSum(nb, l, sum, term, elem);
        }
        nb.create<linalg::YieldOp>(l, term);
      });
  return Data(generic.getResult(0), sizes);
}

/// The term of a sum that nothing uses yet (emitSum with firstOrSum): a scale of the
/// sum may go to it, and to what the sum `start`s at, if not at zero.  Not of a matrix
/// product, whose terms LowerMatrix.cpp looks at.
Value termOf(linalg::GenericOp sum, arith::SelectOp &start) {
  if (sum->getNumResults() != 1 || !sum->use_empty() || !sum.getNumReductionLoops() ||
      !sum.getDpsInits()[0].getDefiningOp<tensor::EmptyOp>() ||
      !sum.getMatchingIndexingMap(sum.getDpsInitOperand(0)).isProjectedPermutation())
    return {};
  bool matrix = false;
  sum.getBody()->walk([&](Operation *op) { matrix |= op->hasAttr("mri.matrix"); });
  Value made = sum.getBody()->getTerminator()->getOperand(0);
  auto pair = made.getDefiningOp<complex::CreateOp>();
  auto re = (pair ? pair.getReal() : made).getDefiningOp<arith::AddFOp>();
  auto im = pair ? pair.getImaginary().getDefiningOp<arith::AddFOp>() : re;
  if (matrix || !re || !im)
    return {};
  // `sum so far + term`, the first being what the output holds or the start.
  auto of = [&](Value part) -> Value {
    if (!pair)
      return part;
    if (auto op = part.getDefiningOp<complex::ReOp>())
      return op.getComplex();
    auto op = part.getDefiningOp<complex::ImOp>();
    return op ? op.getComplex() : Value();
  };
  Value so = of(re.getLhs()), term = of(re.getRhs());
  start = so ? so.getDefiningOp<arith::SelectOp>() : arith::SelectOp();
  if (!start || start.getFalseValue() != sum.getRegionOutputArgs()[0] || !term ||
      !term.getDefiningOp() || of(im.getLhs()) != so || of(im.getRhs()) != term)
    return {};
  // The sum runs along no axis of what it gives (`sequentialAxis`).
  for (AffineExpr e : sum.getMatchingIndexingMap(sum.getDpsInitOperand(0)).getResults())
    if (sum.getIteratorTypesArray()[cast<AffineDimExpr>(e).getPosition()] !=
        utils::IteratorType::parallel)
      return {};
  return term;
}

/// x[i..] * factor * (-1)^(sum of the indices along `axes`): the modulation
/// that turns a plain FFT into a centered one when every transformed size is
/// even.  An element-wise pass, so it fuses with its neighbours.  `factor`
/// is a scalar computed outside the pass.
Data emitModulation(OpBuilder &b, Location loc, Data x, ArrayRef<int64_t> axes,
                    Value factor, Value indexOffset = {}) {
  auto type = cast<RankedTensorType>(x.value.getType());
  Type elem = type.getElementType();
  unsigned rank = type.getRank();
  Value negated = b.create<arith::NegFOp>(loc, factor);
  // `index(axis)` is the place along an axis of x.
  auto modulated = [&](OpBuilder &nb, Location l, Value v,
                       function_ref<Value(int64_t)> index) {
    if (axes.empty()) // a plain scaling
      return emitProduct(nb, l, factor, v, elem, false);
    // `indexOffset` shifts the pattern: the tensor is a window of a
    // larger one that starts at that (summed) offset.
    Value sum = indexOffset;
    for (int64_t axis : axes) {
      Value at = index(axis);
      sum = sum ? nb.create<arith::AddIOp>(l, sum, at).getResult() : at;
    }
    Type i32 = nb.getI32Type();
    Value bit = nb.create<arith::AndIOp>(
        l, nb.create<arith::IndexCastOp>(l, i32, sum),
        nb.create<arith::ConstantOp>(l, nb.getI32IntegerAttr(1)));
    Value sign = nb.create<arith::SelectOp>(
        l,
        nb.create<arith::CmpIOp>(l, arith::CmpIPredicate::eq, bit,
                                 nb.create<arith::ConstantOp>(l, nb.getI32IntegerAttr(0))),
        factor, negated);
    return emitProduct(nb, l, sign, v, elem, false);
  };

  // A sum does not fuse with a pass behind it: its terms take the modulation.
  arith::SelectOp start;
  if (auto sum = x.value.getDefiningOp<linalg::GenericOp>())
    if (Value term = termOf(sum, start)) {
      sum->moveBefore(b.getInsertionBlock(), b.getInsertionPoint()); // `factor` first
      AffineMap out = sum.getMatchingIndexingMap(sum.getDpsInitOperand(0));
      OpBuilder nb(sum.getContext());
      auto index = [&](int64_t axis) -> Value {
        return nb.create<linalg::IndexOp>(loc, out.getDimPosition(axis));
      };
      if (Value first = start.getTrueValue(); !isZero(first)) { // as of mri.joint
        nb.setInsertionPoint(start);
        start.getTrueValueMutable().assign(modulated(nb, loc, first, index));
      }
      nb.setInsertionPointAfterValue(term);
      SmallPtrSet<Operation *, 8> own;
      Operation *behind = &*nb.getInsertionPoint();
      Value made = modulated(nb, loc, term, index);
      for (Operation *op = term.getDefiningOp()->getNextNode(); op != behind;
           op = op->getNextNode())
        own.insert(op);
      term.replaceAllUsesExcept(made, own);
      return x;
    }

  Value init = b.create<tensor::EmptyOp>(loc, x.sizes, elem);
  SmallVector<AffineMap> maps(2, b.getMultiDimIdentityMap(rank));
  SmallVector<utils::IteratorType> iterators(rank, utils::IteratorType::parallel);
  auto generic = b.create<linalg::GenericOp>(
      loc, TypeRange{init.getType()}, ValueRange{x.value}, ValueRange{init},
      maps, iterators, [&](OpBuilder &nb, Location l, ValueRange args) {
        nb.create<linalg::YieldOp>(l, modulated(nb, l, args[0], [&](int64_t axis) -> Value {
                                     return nb.create<linalg::IndexOp>(l, axis);
                                   }));
      });
  return Data(generic.getResult(0), x.sizes);
}

/// Apply the modulation `x` still owes, if any.
Data settle(OpBuilder &b, Location loc, Data x) {
  if (!x.owedFactor)
    return x;
  SmallVector<int64_t> axes(x.owedAxes);
  Value factor = x.owedFactor;
  x.owedAxes.clear();
  x.owedFactor = {};
  return emitModulation(b, loc, x, axes, factor);
}

/// Sum of the offsets along `axes`, as one index value.
Value sumOffsets(OpBuilder &b, Location loc, ArrayRef<OpFoldResult> offsets,
                 ArrayRef<int64_t> axes) {
  Value sum;
  for (int64_t axis : axes) {
    Value v = getValueOrCreateConstantIndexOp(b, loc, offsets[axis]);
    sum = sum ? b.create<arith::AddIOp>(loc, sum, v).getResult() : v;
  }
  return sum;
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
    x = settle(b, loc, x);
    Value y = b.create<FFTKernelOp>(loc, x.value, axes, inverse,
                                    op.getCentered(), /*normalized=*/true);
    return Data(y, x.sizes);
  }

  // Signs along other axes and scales pass through a transform.  So what goes in
  // front of this one goes in front of those before it as well, into the pass that
  // fills their input, and what those still owe waits until after this one: a row
  // of transforms along different axes has no pass over the memory in between.
  auto apart = [&](ArrayRef<int64_t> others) {
    return llvm::none_of(others, [&](int64_t a) { return llvm::is_contained(axes, a); });
  };
  SmallVector<DictionaryAttr> before;
  Data owing;
  if (apart(x.owedAxes)) {
    auto k = x.value.getDefiningOp<FFTKernelOp>();
    while (k && k->use_empty() && apart(k.getAxes())) {
      before.push_back(k->getAttrDictionary());
      x.value = k.getInput();
      k.erase();
      k = x.value.getDefiningOp<FFTKernelOp>();
    }
    if (!before.empty()) {
      std::swap(owing.owedAxes, x.owedAxes);
      std::swap(owing.owedFactor, x.owedFactor);
    }
  }
  x = settle(b, loc, x);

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
  // If the input was just zero-padded, modulate the part that is not zero
  // before it is inserted, where the pass fuses with its neighbours and
  // touches no padding.
  auto insert = x.value.getDefiningOp<tensor::InsertSliceOp>();
  if (insert && insert.getDest().getDefiningOp<linalg::FillOp>() && insert->use_empty()) {
    SmallVector<OpFoldResult> offsets = insert.getMixedOffsets();
    Data inner(insert.getSource(), insert.getMixedSizes());
    inner = emitModulation(b, loc, inner, centered ? axes : ArrayRef<int64_t>(), factor,
                           centered ? sumOffsets(b, loc, offsets, axes) : Value());
    x.value = b.create<tensor::InsertSliceOp>(loc, inner.value, insert.getDest(), offsets,
                                              insert.getMixedSizes(), insert.getMixedStrides());
    insert->erase();
  } else {
    x = emitModulation(b, loc, x, centered ? axes : ArrayRef<int64_t>(), factor);
  }
  for (DictionaryAttr other : llvm::reverse(before))
    x.value = b.create<FFTKernelOp>(loc, TypeRange{x.value.getType()},
                                    ValueRange{x.value}, other.getValue());
  x.value = b.create<FFTKernelOp>(loc, x.value, axes, inverse,
                                  /*centered=*/false, /*normalized=*/false);
  x.owedAxes = owing.owedAxes;
  x.owedFactor = owing.owedFactor;
  if (centered)
    x.owedAxes.append(axes.begin(), axes.end());
  if (centered && !x.owedFactor) {
    x.owedFactor = b.create<arith::ConstantOp>(loc, b.getFloatAttr(real, 1.0));
  }
  return x;
}

/// The matrix axis of mri.mix runs inside one thread, not across threads:
/// a thread then works a whole voxel, reading its inputs and its matrix
/// once from memory (the rest from cache) where threads spread along the
/// axis each read all of them.  For rank 4 with a packed matrix that is 72
/// bytes read a voxel instead of 192; the pass was two fifths of a 3-D
/// subspace normal on an RTX 4060.  Linalg has no "sequential" iterator, so
/// the axis is declared as a reduction, which loops the same way; each of
/// its iterations still writes its own output entry.
/// The running sum a reduction adds to, or zero at its first term: the
/// output then needs no pass of its own to be cleared first.
Value firstOrSum(OpBuilder &b, Location l, Value j, Value sum, Type elem) {
  Value first = b.create<arith::CmpIOp>(l, arith::CmpIPredicate::eq, j,
                                        b.create<arith::ConstantIndexOp>(l, 0));
  return b.create<arith::SelectOp>(l, first, emitZero(b, l, elem), sum);
}

utils::IteratorType sequentialAxis() { return utils::IteratorType::reduction; }

/// mri.mix: a matrix along one axis.  The loop nest has the output's
/// dimensions plus one reduction dimension running over the input's axis.
Data emitPackedMix(OpBuilder &b, Location loc, MixOp op, Data x);

Data emitMix(OpBuilder &b, Location loc, MixOp op, Data x, bool adjoint) {
  if (op.getPacked())
    return emitPackedMix(b, loc, op, x);
  x = settle(b, loc, x);
  RankedTensorType target =
      adjoint ? op.getType().getDomain() : op.getType().getCodomain();
  auto wtype = cast<RankedTensorType>(op.getWeights().getType());
  Type elem = target.getElementType();
  unsigned rank = target.getRank(), axis = op.getAxis();
  unsigned over = op.getOver(), trail = wtype.getRank() - 2 - over;
  AffineExpr extra = b.getAffineDimExpr(rank);

  SmallVector<AffineExpr> xexprs, wexprs, oexprs;
  for (unsigned d = 0; d < rank; ++d) {
    xexprs.push_back(d == axis ? extra : b.getAffineDimExpr(d));
    oexprs.push_back(b.getAffineDimExpr(d));
  }
  for (unsigned h = 0; h < over; ++h)
    wexprs.push_back(b.getAffineDimExpr(axis - over + h));
  // Forward: w[out, in, ..]; adjoint: conj(w[in, out, ..]).
  wexprs.push_back(adjoint ? extra : b.getAffineDimExpr(axis));
  wexprs.push_back(adjoint ? b.getAffineDimExpr(axis) : extra);
  for (unsigned t = 0; t < trail; ++t)
    wexprs.push_back(b.getAffineDimExpr(rank - trail + t));
  AffineMap xmap = AffineMap::get(rank + 1, 0, xexprs, b.getContext());
  AffineMap wmap = AffineMap::get(rank + 1, 0, wexprs, b.getContext());
  AffineMap omap = AffineMap::get(rank + 1, 0, oexprs, b.getContext());

  SmallVector<OpFoldResult> sizes(x.sizes.begin(), x.sizes.end());
  sizes[axis] =
      tensor::getMixedSize(b, loc, op.getWeights(), over + (adjoint ? 1 : 0));
  refine(b, sizes, target);
  Value init = b.create<tensor::EmptyOp>(loc, sizes, elem);
  // Not filled: the first term of each sum starts it (firstOrSum).
  SmallVector<utils::IteratorType> iterators(rank + 1, utils::IteratorType::parallel);
  iterators[rank] = utils::IteratorType::reduction;
  iterators[axis] = sequentialAxis();
  auto generic = b.create<linalg::GenericOp>(
      loc, TypeRange{init.getType()}, ValueRange{x.value, op.getWeights()},
      ValueRange{init}, ArrayRef<AffineMap>{xmap, wmap, omap}, iterators,
      [&](OpBuilder &nb, Location l, ValueRange args) {
        Value term = emitProduct(nb, l, args[1], args[0], elem, adjoint);
        auto j = nb.create<linalg::IndexOp>(l, rank);
        // For LowerMatrix.cpp: an operation inside stays when factors are fused in.
        j->setAttr("mri.matrix", nb.getI64IntegerAttr(axis));
        if (adjoint)
          j->setAttr("mri.adjoint", nb.getUnitAttr());
        if (over)
          j->setAttr("mri.over", nb.getI64IntegerAttr(over));
        if (op.getMirrored())
          j->setAttr("mri.mirrored", nb.getI64IntegerAttr(op.getMirrored()));
        nb.create<linalg::YieldOp>(
            l, emitSum(nb, l, firstOrSum(nb, l, j, args[2], elem), term, elem));
      });
  return Data(generic.getResult(0), sizes);
}

/// mri.real_part, in both directions.
Data emitRealPart(OpBuilder &b, Location loc, RealPartOp op, Data x, bool adjoint) {
  x = settle(b, loc, x);
  Type elem = op.getType().getDomain().getElementType();
  auto complexType = dyn_cast<ComplexType>(elem);
  if (!complexType)
    return x;
  unsigned rank = op.getType().getDomain().getRank();
  Value count = op.getCount();
  Value init = b.create<tensor::EmptyOp>(loc, x.sizes, elem);
  SmallVector<AffineMap> maps(2, b.getMultiDimIdentityMap(rank));
  SmallVector<Value> inputs{x.value};
  Value scale = op.getScale();
  if (scale) {
    unsigned trail = cast<RankedTensorType>(scale.getType()).getRank();
    SmallVector<AffineExpr> at;
    for (unsigned d = rank - trail; d < rank; ++d)
      at.push_back(b.getAffineDimExpr(d));
    maps.insert(maps.begin() + 1, AffineMap::get(rank, 0, at, b.getContext()));
    inputs.push_back(scale);
  }
  SmallVector<utils::IteratorType> iterators(rank, utils::IteratorType::parallel);
  auto generic = b.create<linalg::GenericOp>(
      loc, TypeRange{init.getType()}, inputs, ValueRange{init}, maps,
      iterators, [&](OpBuilder &nb, Location l, ValueRange args) {
        Value real = nb.create<arith::CmpIOp>(
            l, arith::CmpIPredicate::ult, nb.create<linalg::IndexOp>(l, 0), count);
        Value zero = nb.create<arith::ConstantOp>(
            l, nb.getFloatAttr(complexType.getElementType(), 0.0));
        Value im = nb.create<complex::ImOp>(l, args[0]);
        Value re = nb.create<complex::ReOp>(l, args[0]);
        if (scale) {
          Value sr = nb.create<complex::ReOp>(l, args[1]);
          Value si = nb.create<complex::ImOp>(l, args[1]);
          // scale * re(x), or re(conj(scale) * x)
          Value a = nb.create<arith::MulFOp>(l, sr, re), other = zero;
          if (adjoint)
            a = nb.create<arith::AddFOp>(l, a, nb.create<arith::MulFOp>(l, si, im));
          else
            other = nb.create<arith::MulFOp>(l, si, re);
          re = nb.create<arith::SelectOp>(l, real, a, re);
          im = nb.create<arith::SelectOp>(l, real, other, im);
        } else {
          im = nb.create<arith::SelectOp>(l, real, zero, im);
        }
        nb.create<linalg::YieldOp>(
            l, nb.create<complex::CreateOp>(l, elem, re, im).getResult());
      });
  return Data(generic.getResult(0), x.sizes);
}

/// mri.pairs, in both directions.
Data emitPairs(OpBuilder &b, Location loc, PairsOp op, Data x, bool adjoint) {
  x = settle(b, loc, x);
  const Type elem = op.getType().getDomain().getElementType();
  const int64_t rank = op.getType().getDomain().getRank(), last = rank - 1;
  Value scale = op.getScale(), two = b.create<arith::ConstantIndexOp>(loc, 2);
  SmallVector<OpFoldResult> sizes = x.sizes;
  Value many = getValueOrCreateConstantIndexOp(b, loc, sizes[last]);
  sizes[last] = adjoint ? b.create<arith::DivUIOp>(loc, many, two).getResult()
                        : b.create<arith::MulIOp>(loc, many, two).getResult();
  Value init = b.create<tensor::EmptyOp>(loc, sizes, elem);
  SmallVector<utils::IteratorType> iterators(rank, utils::IteratorType::parallel);
  auto generic = b.create<linalg::GenericOp>(
      loc, TypeRange{init.getType()}, ValueRange{}, ValueRange{init},
      b.getMultiDimIdentityMap(rank), iterators,
      [&](OpBuilder &nb, Location l, ValueRange) {
        SmallVector<Value> at;
        for (int64_t d = 0; d < rank; ++d)
          at.push_back(nb.create<linalg::IndexOp>(l, d));
        const Value i = at[last];
        auto parts = [&](Value of, Value k) {
          at[last] = k;
          const size_t lead = rank - cast<RankedTensorType>(of.getType()).getRank();
          Value v = nb.create<tensor::ExtractOp>(l, of, ArrayRef(at).drop_front(lead));
          return std::pair<Value, Value>(nb.create<complex::ReOp>(l, v),
                                         nb.create<complex::ImOp>(l, v));
        };
        Value re, im;
        if (adjoint) {
          Value part[2];
          for (int64_t odd = 0; odd < 2; ++odd) {
            Value k = nb.create<arith::MulIOp>(l, i, two);
            k = nb.create<arith::AddIOp>(l, k, nb.create<arith::ConstantIndexOp>(l, odd));
            auto [yr, yi] = parts(x.value, k);
            part[odd] = yr;
            if (scale) {
              auto [sr, si] = parts(scale, k);
              part[odd] = nb.create<arith::AddFOp>(l, nb.create<arith::MulFOp>(l, sr, yr),
                                                   nb.create<arith::MulFOp>(l, si, yi));
            }
          }
          re = part[0], im = part[1];
        } else {
          auto [even, odd] = parts(x.value, nb.create<arith::DivUIOp>(l, i, two));
          Value which = nb.create<arith::CmpIOp>(
              l, arith::CmpIPredicate::eq, nb.create<arith::RemUIOp>(l, i, two),
              nb.create<arith::ConstantIndexOp>(l, 0));
          re = nb.create<arith::SelectOp>(l, which, even, odd);
          im = nb.create<arith::ConstantOp>(l, nb.getZeroAttr(re.getType()));
          if (scale) {
            auto [sr, si] = parts(scale, i);
            im = nb.create<arith::MulFOp>(l, si, re);
            re = nb.create<arith::MulFOp>(l, sr, re);
          }
        }
        nb.create<linalg::YieldOp>(
            l, nb.create<complex::CreateOp>(l, elem, re, im).getResult());
      });
  return Data(generic.getResult(0), sizes);
}

/// mri.joint, in both directions.  The unknowns are two blocks of one tensor,
/// parameters and coil maps, read and written as slices of it.  Where nothing made
/// on the way is held (SharePlaces.cpp), the images of all coils go through one image
/// without coils, for fewer products.
Data emitJoint(OpBuilder &b, Location loc, JointOp op, Data x, bool adjoint) {
  x = settle(b, loc, x);
  RankedTensorType target = adjoint ? op.getType().getDomain() : op.getType().getCodomain();
  Type elem = target.getElementType();
  const unsigned space = op.getType().getDomain().getRank() - 1;
  Value jac = op.getJac(), images = op.getImages(), maps = op.getMaps();
  OpFoldResult T = tensor::getMixedSize(b, loc, jac, 0), P = tensor::getMixedSize(b, loc, jac, 1),
               C = tensor::getMixedSize(b, loc, maps, 0);
  OpFoldResult zero = b.getIndexAttr(0), one = b.getIndexAttr(1);

  // One block of the unknowns: `count` entries from `from` on.
  SmallVector<OpFoldResult> grid;
  for (unsigned i = 0; i < space; ++i)
    grid.push_back(tensor::getMixedSize(b, loc, images, i + 1));
  auto block = [&](OpFoldResult count) {
    SmallVector<OpFoldResult> sizes{count};
    sizes.append(grid.begin(), grid.end());
    return sizes;
  };
  auto start = [&](OpFoldResult from) {
    SmallVector<OpFoldResult> offsets(space + 1, zero);
    offsets[0] = from;
    return offsets;
  };
  SmallVector<OpFoldResult> strides(space + 1, one);

  // A map that reads the loops `lead` and then the grid's.
  auto map = [&](unsigned loops, ArrayRef<unsigned> lead, unsigned first) {
    SmallVector<AffineExpr> at;
    for (unsigned l : lead)
      at.push_back(b.getAffineDimExpr(l));
    for (unsigned i = 0; i < space; ++i)
      at.push_back(b.getAffineDimExpr(first + i));
    return AffineMap::get(loops, 0, at, b.getContext());
  };
  auto parallel = utils::IteratorType::parallel, reduction = utils::IteratorType::reduction;
  const bool bare = op->getParentOfType<func::FuncOp>()->hasAttr("mri.places");
  // An image: the sum over the last loop of products of two.
  auto summed = [&](Value of, AffineMap at, Value by, AffineMap from, bool conjugate) {
    SmallVector<OpFoldResult> sizes{T};
    sizes.append(grid.begin(), grid.end());
    SmallVector<utils::IteratorType> iterators(space + 2, parallel);
    iterators.back() = reduction;
    SmallVector<unsigned> lead{0};
    Value init = b.create<tensor::EmptyOp>(loc, sizes, elem);
    return b
        .create<linalg::GenericOp>(
            loc, TypeRange{init.getType()}, ValueRange{of, by}, ValueRange{init},
            ArrayRef<AffineMap>{at, from, map(space + 2, lead, 1)}, iterators,
            [&](OpBuilder &nb, Location l, ValueRange a) {
              Value i = nb.create<linalg::IndexOp>(l, space + 1);
              Value term = emitProduct(nb, l, a[1], a[0], elem, conjugate);
              nb.create<linalg::YieldOp>(
                  l, emitSum(nb, l, firstOrSum(nb, l, i, a[2], elem), term, elem));
            })
        .getResult(0);
  };
  const unsigned last = space + 1;

  if (!adjoint && bare) {
    Value params = b.create<tensor::ExtractSliceOp>(loc, x.value, start(zero), block(P), strides);
    Value coils = b.create<tensor::ExtractSliceOp>(loc, x.value, start(P), block(C), strides);
    Value image = summed(params, map(space + 2, {last}, 1), jac, map(space + 2, {0, last}, 1), false);
    SmallVector<OpFoldResult> sizes{C, T};
    sizes.append(grid.begin(), grid.end());
    refine(b, sizes, target);
    Value init = b.create<tensor::EmptyOp>(loc, sizes, elem);
    const unsigned n = space + 2;
    auto generic = b.create<linalg::GenericOp>(
        loc, TypeRange{init.getType()}, ValueRange{image, maps, images, coils}, ValueRange{init},
        ArrayRef<AffineMap>{map(n, {1}, 2), map(n, {0}, 2), map(n, {1}, 2), map(n, {0}, 2),
                            map(n, {0, 1}, 2)},
        SmallVector<utils::IteratorType>(n, parallel), [&](OpBuilder &nb, Location l, ValueRange a) {
          nb.create<linalg::YieldOp>(l, emitSum(nb, l, emitProduct(nb, l, a[1], a[0], elem, false),
                                                emitProduct(nb, l, a[2], a[3], elem, false), elem));
        });
    return Data(generic.getResult(0), sizes);
  }

  if (!adjoint) {
    Value params = b.create<tensor::ExtractSliceOp>(loc, x.value, start(zero), block(P), strides);
    Value coils = b.create<tensor::ExtractSliceOp>(loc, x.value, start(P), block(C), strides);
    SmallVector<OpFoldResult> sizes{C, T};
    sizes.append(grid.begin(), grid.end());
    refine(b, sizes, target);
    Value init = b.create<tensor::EmptyOp>(loc, sizes, elem);
    // Loops: coil, image, grid, parameter.
    const unsigned n = space + 3, p = space + 2;
    SmallVector<utils::IteratorType> iterators(n, parallel);
    iterators[p] = reduction;
    auto generic = b.create<linalg::GenericOp>(
        loc, TypeRange{init.getType()}, ValueRange{params, jac, coils, images, maps},
        ValueRange{init},
        ArrayRef<AffineMap>{map(n, {p}, 2), map(n, {1, p}, 2), map(n, {0}, 2), map(n, {1}, 2),
                            map(n, {0}, 2), map(n, {0, 1}, 2)},
        iterators, [&](OpBuilder &nb, Location l, ValueRange a) {
          Value first = nb.create<arith::CmpIOp>(l, arith::CmpIPredicate::eq,
                                                 nb.create<linalg::IndexOp>(l, p),
                                                 nb.create<arith::ConstantIndexOp>(l, 0));
          Value coil = emitProduct(nb, l, a[3], a[2], elem, false);
          Value sum = nb.create<arith::SelectOp>(l, first, coil, a[5]);
          Value term = emitProduct(nb, l, a[1], a[0], elem, false);
          term = emitProduct(nb, l, a[4], term, elem, false);
          nb.create<linalg::YieldOp>(l, emitSum(nb, l, sum, term, elem));
        });
    return Data(generic.getResult(0), sizes);
  }

  // Loops: unknown, grid, image, coil (the sum of the first two is a sum
  // over both, of the maps over the images only).
  const unsigned t = space + 1, c = space + 2;
  SmallVector<utils::IteratorType> iterators(space + 3, parallel);
  iterators[0] = sequentialAxis();
  iterators[t] = iterators[c] = reduction;
  Value init = b.create<tensor::EmptyOp>(loc, block(P), elem);
  Value params;
  if (bare) { // loops: parameter, grid, image
    Value image =
        summed(x.value, map(space + 2, {last, 0}, 1), maps, map(space + 2, {last}, 1), true);
    SmallVector<utils::IteratorType> kinds(space + 2, parallel);
    kinds.back() = reduction;
    params = b.create<linalg::GenericOp>(
                  loc, TypeRange{init.getType()}, ValueRange{image, jac}, ValueRange{init},
                  ArrayRef<AffineMap>{map(last + 1, {last}, 1), map(last + 1, {last, 0}, 1),
                                      map(last + 1, {0}, 1)},
                  kinds,
                  [&](OpBuilder &nb, Location l, ValueRange a) {
                    Value i = nb.create<linalg::IndexOp>(l, last);
                    Value term = emitProduct(nb, l, a[1], a[0], elem, true);
                    nb.create<linalg::YieldOp>(
                        l, emitSum(nb, l, firstOrSum(nb, l, i, a[2], elem), term, elem));
                  })
                 .getResult(0);
  } else
    params =
      b.create<linalg::GenericOp>(
           loc, TypeRange{init.getType()}, ValueRange{x.value, jac, maps}, ValueRange{init},
           ArrayRef<AffineMap>{map(space + 3, {c, t}, 1), map(space + 3, {t, 0}, 1),
                               map(space + 3, {c}, 1), map(space + 3, {0}, 1)},
           iterators,
           [&](OpBuilder &nb, Location l, ValueRange a) {
             Value term = emitProduct(nb, l, a[2], a[0], elem, true);
             term = emitProduct(nb, l, a[1], term, elem, true);
             Value at = nb.create<arith::AddIOp>(l, nb.create<linalg::IndexOp>(l, t),
                                                 nb.create<linalg::IndexOp>(l, c));
             nb.create<linalg::YieldOp>(
                 l, emitSum(nb, l, firstOrSum(nb, l, at, a[3], elem), term, elem));
           })
          .getResult(0);
  iterators.pop_back();
  init = b.create<tensor::EmptyOp>(loc, block(C), elem);
  Value coils =
      b.create<linalg::GenericOp>(
           loc, TypeRange{init.getType()}, ValueRange{x.value, images}, ValueRange{init},
           ArrayRef<AffineMap>{map(space + 2, {0, t}, 1), map(space + 2, {t}, 1),
                               map(space + 2, {0}, 1)},
           iterators,
           [&](OpBuilder &nb, Location l, ValueRange a) {
             Value term = emitProduct(nb, l, a[1], a[0], elem, true);
             Value at = nb.create<linalg::IndexOp>(l, t);
             nb.create<linalg::YieldOp>(
                 l, emitSum(nb, l, firstOrSum(nb, l, at, a[2], elem), term, elem));
           })
          .getResult(0);

  Value all = b.create<arith::AddIOp>(loc, getValueOrCreateConstantIndexOp(b, loc, P),
                                      getValueOrCreateConstantIndexOp(b, loc, C));
  SmallVector<OpFoldResult> sizes = block(all);
  refine(b, sizes, target);
  Value out = b.create<tensor::EmptyOp>(loc, sizes, elem);
  out = b.create<tensor::InsertSliceOp>(loc, params, out, start(zero), block(P), strides);
  out = b.create<tensor::InsertSliceOp>(loc, coils, out, start(P), block(C), strides);
  return Data(out, sizes);
}

/// mri.mix with a packed Hermitian matrix.  The place of an entry in the
/// upper triangle is not affine in the two indices, so the weight is fetched
/// inside the pass; the lower triangle reads the mirrored entry, conjugated.
/// The operator is its own adjoint.
Data emitPackedMix(OpBuilder &b, Location loc, MixOp op, Data x) {
  x = settle(b, loc, x);
  RankedTensorType target = op.getType().getCodomain();
  auto wtype = cast<RankedTensorType>(op.getWeights().getType());
  Type elem = target.getElementType();
  unsigned rank = target.getRank(), axis = op.getAxis();
  Value weights = op.getWeights();
  // Kept only at some places: the entry of a place is fetched through the
  // table, and the matrix is zero where the table is negative.
  Value places = op.getPlaces();
  unsigned trail = places ? cast<RankedTensorType>(places.getType()).getRank()
                          : wtype.getRank() - 1;
  bool complexWeights = isa<ComplexType>(wtype.getElementType());

  SmallVector<AffineExpr> xexprs, oexprs;
  for (unsigned d = 0; d < rank; ++d) {
    xexprs.push_back(d == axis ? b.getAffineDimExpr(rank) : b.getAffineDimExpr(d));
    oexprs.push_back(b.getAffineDimExpr(d));
  }
  AffineMap xmap = AffineMap::get(rank + 1, 0, xexprs, b.getContext());
  AffineMap omap = AffineMap::get(rank + 1, 0, oexprs, b.getContext());

  SmallVector<OpFoldResult> sizes(x.sizes.begin(), x.sizes.end());
  refine(b, sizes, target);
  Value init = b.create<tensor::EmptyOp>(loc, sizes, elem);
  // Not filled: the first term of each sum starts it (firstOrSum).
  SmallVector<utils::IteratorType> iterators(rank + 1, utils::IteratorType::parallel);
  iterators[rank] = utils::IteratorType::reduction;
  iterators[axis] = sequentialAxis();
  auto generic = b.create<linalg::GenericOp>(
      loc, TypeRange{init.getType()}, ValueRange{x.value}, ValueRange{init},
      ArrayRef<AffineMap>{xmap, omap}, iterators,
      [&](OpBuilder &nb, Location l, ValueRange args) {
        Value k = nb.create<linalg::IndexOp>(l, axis);
        Value j = nb.create<linalg::IndexOp>(l, rank);
        Value below = nb.create<arith::CmpIOp>(l, arith::CmpIPredicate::ugt, k, j);
        Value lo = nb.create<arith::SelectOp>(l, below, j, k);
        Value hi = nb.create<arith::SelectOp>(l, below, k, j);
        Value one = nb.create<arith::ConstantIndexOp>(l, 1);
        Value two = nb.create<arith::ConstantIndexOp>(l, 2);
        // BART's upper_triag_idx: i + j (j + 1) / 2 for i <= j.
        Value at = nb.create<arith::AddIOp>(
            l, lo,
            nb.create<arith::DivUIOp>(
                l, nb.create<arith::MulIOp>(l, hi, nb.create<arith::AddIOp>(l, hi, one)),
                two));
        SmallVector<Value> idx{at};
        SmallVector<Value> where;
        for (unsigned t = 0; t < trail; ++t) {
          // One entry for all places along an axis: a pattern alike along it.
          const bool one = !places && wtype.getDimSize(1 + t) == 1;
          where.push_back(one ? nb.create<arith::ConstantIndexOp>(l, 0).getResult()
                              : nb.create<linalg::IndexOp>(l, rank - trail + t).getResult());
        }
        Value absent;
        if (places && op.getRuns()) {
          // A run a line: where it lies, and its start and length.
          auto constant = [&](int64_t v) -> Value {
            return nb.create<arith::ConstantIndexOp>(l, v);
          };
          auto number = [&](int64_t which) -> Value {
            where.back() = constant(which);
            return nb.create<arith::IndexCastUIOp>(
                l, nb.getIndexType(), nb.create<tensor::ExtractOp>(l, places, where));
          };
          Value entry = where.back();
          Value first = number(0), both = number(1);
          Value start = nb.create<arith::RemUIOp>(l, both, constant(1 << 16));
          Value length = nb.create<arith::DivUIOp>(l, both, constant(1 << 16));
          Value on = nb.create<arith::SubIOp>(l, entry, start);
          Value turned = nb.create<arith::AddIOp>(
              l, on, nb.create<tensor::DimOp>(l, x.value, rank - 1));
          on = nb.create<arith::SelectOp>(
              l, nb.create<arith::CmpIOp>(l, arith::CmpIPredicate::ult, entry, start),
              turned, on);
          absent = nb.create<arith::CmpIOp>(l, arith::CmpIPredicate::uge, on, length);
          on = nb.create<arith::AddIOp>(l, first, on);
          idx.push_back(nb.create<arith::SelectOp>(l, absent, constant(0), on));
        } else if (places) {
          Value place = nb.create<tensor::ExtractOp>(l, places, where);
          Value zero32 = nb.create<arith::ConstantIntOp>(l, 0, 32);
          absent = nb.create<arith::CmpIOp>(l, arith::CmpIPredicate::slt, place, zero32);
          place = nb.create<arith::SelectOp>(l, absent, zero32, place);
          idx.push_back(nb.create<arith::IndexCastOp>(l, nb.getIndexType(), place));
        } else {
          idx.append(where.begin(), where.end());
        }
        Value w = nb.create<tensor::ExtractOp>(l, weights, idx);
        if (absent)
          w = nb.create<arith::SelectOp>(
              l, absent, emitZero(nb, l, wtype.getElementType()), w);
        Value term;
        if (complexWeights && isa<ComplexType>(elem)) {
          Value wr = nb.create<complex::ReOp>(l, w);
          Value wi = nb.create<complex::ImOp>(l, w);
          wi = nb.create<arith::SelectOp>(l, below, nb.create<arith::NegFOp>(l, wi), wi);
          term = emitProduct(nb, l, wr, args[0], elem, false, wi);
        } else {
          term = emitProduct(nb, l, w, args[0], elem, false);
        }
        nb.create<linalg::YieldOp>(
            l, emitSum(nb, l, firstOrSum(nb, l, j, args[1], elem), term, elem));
      });
  return Data(generic.getResult(0), sizes);
}

/// On an mri.dwt: becomes a step in place, which `mri-lower-wavelet` writes.
constexpr StringLiteral IN_PLACE = "in_place";

/// mri.dwt.  The loop nest is the data's dimensions plus the filter taps
/// (and, for the adjoint, the two channels) as reductions; the source entry
/// and the coefficient are selected per point, so entries outside the block
/// pass through in the same pass.
Data emitDwt(OpBuilder &b, Location loc, DwtOp op, Data x, bool adjoint) {
  x = settle(b, loc, x);
  RankedTensorType type = op.getType().getDomain();
  Type elem = type.getElementType();
  if (op->hasAttr(IN_PLACE)) {
    // The first step works on a copy: a pass, which fuses with what made the
    // data and writes where the result goes.
    if (!x.value.getDefiningOp<DwtKernelOp>()) {
      Value init = b.create<tensor::EmptyOp>(loc, x.sizes, elem);
      x.value = b.create<linalg::CopyOp>(loc, x.value, init).getResult(0);
    }
    x.value = b.create<DwtKernelOp>(loc, x.value, op.getFilters(),
                                    op.getExtents(), op.getAxis(), adjoint);
    return x;
  }
  Type real = realTypeOf(elem);
  unsigned rank = type.getRank(), axis = op.getAxis();
  unsigned loops = rank + (adjoint ? 2 : 1);
  Value source = x.value, filters = op.getFilters();
  SmallVector<Value> extents(op.getExtents().begin(), op.getExtents().end());
  Value taps = b.create<tensor::DimOp>(loc, filters, 1);

  SmallVector<OpFoldResult> sizes(x.sizes.begin(), x.sizes.end());
  refine(b, sizes, type);
  Value init = b.create<tensor::EmptyOp>(loc, sizes, elem);
  init = b.create<linalg::FillOp>(loc, emitZero(b, loc, elem), init).getResult(0);

  // The reduction dimensions have no tensor of their size among the
  // operands except the filters: taps along its second dimension, channels
  // along its first.
  SmallVector<AffineExpr> oexprs, fexprs;
  for (unsigned d = 0; d < rank; ++d)
    oexprs.push_back(b.getAffineDimExpr(d));
  fexprs.push_back(adjoint ? b.getAffineDimExpr(rank + 1)
                           : b.getAffineConstantExpr(0));
  fexprs.push_back(b.getAffineDimExpr(rank));
  AffineMap omap = AffineMap::get(loops, 0, oexprs, b.getContext());
  AffineMap fmap = AffineMap::get(loops, 0, fexprs, b.getContext());
  SmallVector<utils::IteratorType> iterators(loops, utils::IteratorType::parallel);
  for (unsigned d = rank; d < loops; ++d)
    iterators[d] = utils::IteratorType::reduction;

  auto generic = b.create<linalg::GenericOp>(
      loc, TypeRange{init.getType()}, ValueRange{filters}, ValueRange{init},
      ArrayRef<AffineMap>{fmap, omap}, iterators,
      [&](OpBuilder &nb, Location l, ValueRange args) {
        Value zero = nb.create<arith::ConstantIndexOp>(l, 0);
        Value one = nb.create<arith::ConstantIndexOp>(l, 1);
        Value two = nb.create<arith::ConstantIndexOp>(l, 2);
        SmallVector<Value> idx;
        Value inside;
        for (unsigned d = 0; d < rank; ++d) {
          idx.push_back(nb.create<linalg::IndexOp>(l, d));
          Value in = nb.create<arith::CmpIOp>(l, arith::CmpIPredicate::ult,
                                              idx[d], extents[d]);
          inside = inside ? Value(nb.create<arith::AndIOp>(l, inside, in)) : in;
        }
        Value j = nb.create<linalg::IndexOp>(l, rank);
        Value n = extents[axis];
        Value half = nb.create<arith::DivUIOp>(l, n, two);
        Value k = idx[axis];
        Value channel, from, valid;
        if (!adjoint) {
          // out[c * half + kk] reads x[(2 kk + j) mod n] with f[c, j].
          Value high = nb.create<arith::CmpIOp>(l, arith::CmpIPredicate::uge, k, half);
          Value kk = nb.create<arith::SelectOp>(
              l, high, nb.create<arith::SubIOp>(l, k, half), k);
          channel = nb.create<arith::SelectOp>(l, high, one, zero);
          Value at = nb.create<arith::AddIOp>(
              l, nb.create<arith::MulIOp>(l, kk, two), j);
          from = nb.create<arith::RemUIOp>(l, at, n);
          valid = nb.create<arith::ConstantIntOp>(l, 1, 1);
        } else {
          // out[m] collects f[c, j] x[c * half + k] over 2k + j = m (mod n).
          channel = nb.create<linalg::IndexOp>(l, rank + 1);
          Value shifted = nb.create<arith::RemUIOp>(
              l, nb.create<arith::SubIOp>(
                     l, nb.create<arith::AddIOp>(l, k, nb.create<arith::MulIOp>(l, n, taps)), j),
              n);
          valid = nb.create<arith::CmpIOp>(
              l, arith::CmpIPredicate::eq,
              nb.create<arith::RemUIOp>(l, shifted, two), zero);
          from = nb.create<arith::AddIOp>(
              l, nb.create<arith::MulIOp>(l, channel, half),
              nb.create<arith::DivUIOp>(l, shifted, two));
        }
        // Outside the block: the entry itself, once (first tap, first channel).
        Value first = nb.create<arith::CmpIOp>(l, arith::CmpIPredicate::eq, j, zero);
        if (adjoint)
          first = nb.create<arith::AndIOp>(
              l, first,
              nb.create<arith::CmpIOp>(l, arith::CmpIPredicate::eq, channel, zero));
        idx[axis] = nb.create<arith::SelectOp>(l, inside, from, k);
        Value coefficient;
        if (!adjoint) {
          // The filter row depends on the output index, so it is fetched.
          coefficient = nb.create<tensor::ExtractOp>(l, filters, ValueRange{channel, j});
        } else {
          coefficient = args[0];
        }
        coefficient = widen(nb, l, coefficient, real);
        Value fzero = nb.create<arith::ConstantOp>(l, nb.getFloatAttr(real, 0.0));
        Value fone = nb.create<arith::ConstantOp>(l, nb.getFloatAttr(real, 1.0));
        Value use = nb.create<arith::AndIOp>(l, inside, valid);
        Value outside = nb.create<arith::SelectOp>(l, first, fone, fzero);
        Value pass = nb.create<arith::SelectOp>(l, inside, fzero, outside);
        coefficient = nb.create<arith::SelectOp>(l, use, coefficient, pass);
        Value value = nb.create<tensor::ExtractOp>(l, source, idx);
        Value term = emitProduct(nb, l, coefficient, value, elem, false);
        nb.create<linalg::YieldOp>(l, emitSum(nb, l, args[1], term, elem));
      });
  return Data(generic.getResult(0), sizes);
}

/// Only execute a routed term for its destination channel or slot.
Value forChannel(OpBuilder &b, Location l, Value channel, int64_t destination,
                 Value base, function_ref<Value(OpBuilder &, Location)> add) {
  if (!channel)
    return add(b, l);
  Value match = b.create<arith::CmpIOp>(
      l, arith::CmpIPredicate::eq, channel,
      b.create<arith::ConstantIndexOp>(l, destination));
  return b.create<scf::IfOp>(
              l, match,
              [&](OpBuilder &nb, Location nl) {
                nb.create<scf::YieldOp>(nl, add(nb, nl));
              },
              [&](OpBuilder &nb, Location nl) {
                nb.create<scf::YieldOp>(nl, base);
              })
      .getResult(0);
}

/// Half-open preimage of a single clamped coordinate i. The reversed
/// displacement d gives an ordinary singleton or empty interval. At the
/// endpoint that was clamped, extend it to include every aliased source.
std::pair<Value, Value> clampPreimage(OpBuilder &b, Location l, Value i,
                                      int64_t n, int64_t d) {
  auto index = [&](int64_t v) { return b.create<arith::ConstantIndexOp>(l, v); };
  Value shifted = b.create<arith::AddIOp>(l, i, index(d));
  Value inside = b.create<arith::CmpIOp>(l, arith::CmpIPredicate::ult,
                                         shifted, index(n));
  Value first = b.create<arith::SelectOp>(l, inside, shifted, index(d > 0 ? n : 0));
  Value next = b.create<arith::AddIOp>(l, shifted, index(1));
  Value end = b.create<arith::SelectOp>(l, inside, next, first);
  Value edge = b.create<arith::CmpIOp>(l, arith::CmpIPredicate::eq, i,
                                       index(d > 0 ? 0 : n - 1));
  if (d > 0)
    first = b.create<arith::SelectOp>(l, edge, index(0), first);
  else
    end = b.create<arith::SelectOp>(l, edge, index(n), end);
  return {first, end};
}

/// Adjoint by the coefficients. Keep one parallel dimension per term,
/// reducing the grid dimensions only for spatially shared coefficients.
Data emitStencilWeights(OpBuilder &b, Location loc, StencilOp op, Data y) {
  auto grid = op.getType().getCodomain();
  auto weights = op.getType().getDomain();
  Type elem = weights.getElementType();
  unsigned rank = grid.getRank(), full = rank + 1;
  bool shared = weights.getRank() == 1;
  SmallVector<OpFoldResult> sizes;
  for (int64_t n : weights.getShape())
    sizes.push_back(b.getIndexAttr(n));
  Value init = b.create<tensor::EmptyOp>(loc, sizes, elem);
  SmallVector<utils::IteratorType> iterators(full, utils::IteratorType::parallel);
  auto output = b.getMultiDimIdentityMap(full);
  if (shared) {
    init = b.create<linalg::FillOp>(loc, emitZero(b, loc, elem), init).getResult(0);
    std::fill(iterators.begin() + 1, iterators.end(), utils::IteratorType::reduction);
    output = AffineMap::get(full, 0, b.getAffineDimExpr(0));
  }
  auto input = AffineMap::getMinorIdentityMap(full, rank, b.getContext());
  auto generic = b.create<linalg::GenericOp>(
      loc, TypeRange{init.getType()}, ValueRange{y.value}, ValueRange{init},
      ArrayRef<AffineMap>{input, output}, iterators,
      [&](OpBuilder &nb, Location l, ValueRange args) {
        Value t = nb.create<linalg::IndexOp>(l, 0);
        SmallVector<Value> from;
        Value valid;
        for (unsigned a = 0; a < rank; ++a) {
          // The displacement depends only on the outer term loop.
          Value step;
          for (int64_t k = 0; k < weights.getDimSize(0); ++k) {
            int64_t d = stencilStep(op, op.getOffsets()[k * rank + a], a,
                                    stencil::Direction::Forward);
            Value v = nb.create<arith::ConstantIndexOp>(l, d);
            if (k) {
              Value match = nb.create<arith::CmpIOp>(
                  l, arith::CmpIPredicate::eq, t,
                  nb.create<arith::ConstantIndexOp>(l, k));
              v = nb.create<arith::SelectOp>(l, match, v, step);
            }
            step = v;
          }
          Value i = nb.create<linalg::IndexOp>(l, a + 1);
          from.push_back(offsetIndex(nb, l, i, grid.getDimSize(a), step,
                                     stencilBoundary(op, a), valid));
        }
        Value v = nb.create<tensor::ExtractOp>(l, op.getGiven(), from);
        Value term = emitProduct(nb, l, v, args[0], grid.getElementType(), true);
        if (elem != grid.getElementType())
          term = nb.create<complex::ReOp>(l, term);
        // The sum comes last and alone, so that it can be split (DevicePasses.cpp).
        if (valid)
          term = nb.create<arith::SelectOp>(l, valid, term, emitZero(nb, l, elem));
        if (shared)
          term = emitSum(nb, l, args[1], term, elem);
        nb.create<linalg::YieldOp>(l, term);
      });
  return Data(generic.getResult(0), sizes);
}

/// Sample a factor at the original output point, including
/// inside every clamped preimage of a field adjoint. Any read can
/// suppress the whole term at a zero boundary.
Value stencilFactor(OpBuilder &b, Location l, StencilOp op, size_t j,
                    size_t t, int64_t channel, ValueRange point, Value &valid) {
  bool routed = op.getRoutes().has_value();
  if (auto channels = op.getFactorChannels()) {
    size_t terms = op.getOffsets().size() / point.size();
    channel = (*channels)[j * terms + t];
    // An omitted factor contributes one, with no validity test or read.
    if (channel == -1)
      return {};
  }
  size_t start = j * op.getOffsets().size() + t * point.size();
  auto offset = op.getFactorOffsets()->slice(start, point.size());
  SmallVector<Value> from;
  if (routed)
    from.push_back(b.create<arith::ConstantIndexOp>(l, channel));
  for (unsigned a = 0; a < point.size(); ++a) {
    auto d = stencilStep(op, offset[a], a, stencil::Direction::Forward);
    Value step = b.create<arith::ConstantIndexOp>(l, d);
    Value anchor = stencilAnchor(b, l, op, a, point[a]);
    from.push_back(offsetIndex(b, l, anchor, stencilExtent(op, a), step,
                               stencilBoundary(op, a), valid));
  }
  return b.create<tensor::ExtractOp>(l, op.getFactor()[j], from);
}

/// Set on a stencil for a card: its sums over the grid are taken as passes of their
/// own (SplitReductionsPass), not in the loops of one thread.
constexpr StringLiteral SPLIT = "split_sums";

/// Each destination owns one slot, or one (slot, point) for varying
/// weights. Accumulate every term using it, with no channel scatters.
/// Shared weights sum over the grid: in loops of their own, with the sum in a
/// register, or as reductions of the pass where a card is to split them.
Data emitTermWeights(OpBuilder &b, Location loc, StencilOp op, Data y) {
  auto grid = op.getType().getCodomain();
  auto weights = op.getType().getDomain();
  Type elem = weights.getElementType();
  bool routed = op.getRoutes().has_value();
  unsigned rank = grid.getRank() - routed;
  bool shared = weights.getRank() == 1, split = shared && op->hasAttr(SPLIT);
  SmallVector<OpFoldResult> sizes;
  for (int64_t n : weights.getShape())
    sizes.push_back(b.getIndexAttr(n));
  Value init = b.create<tensor::EmptyOp>(loc, sizes, elem);
  SmallVector<utils::IteratorType> iterators(split ? rank + 1 : sizes.size(),
                                            utils::IteratorType::parallel);
  auto output = b.getMultiDimIdentityMap(iterators.size());
  SmallVector<Value> extent; // only its shape is read
  SmallVector<AffineMap> maps;
  if (split) {
    init = b.create<linalg::FillOp>(loc, emitZero(b, loc, elem), init).getResult(0);
    std::fill(iterators.begin() + 1, iterators.end(), utils::IteratorType::reduction);
    output = AffineMap::get(rank + 1, 0, b.getAffineDimExpr(0));
    Value plane = y.value;
    if (routed) {
      SmallVector<OpFoldResult> from(rank + 1, b.getIndexAttr(0)),
          step(rank + 1, b.getIndexAttr(1)), size{b.getIndexAttr(1)};
      for (int64_t n : grid.getShape().drop_front())
        size.push_back(b.getIndexAttr(n));
      auto kind = RankedTensorType::get(grid.getShape().drop_front(),
                                        grid.getElementType());
      plane = b.create<tensor::ExtractSliceOp>(loc, kind, y.value, from, size, step);
    }
    extent.push_back(plane);
    maps.push_back(AffineMap::getMinorIdentityMap(rank + 1, rank, b.getContext()));
  }
  maps.push_back(output);
  auto generic = b.create<linalg::GenericOp>(
      loc, TypeRange{init.getType()}, extent, ValueRange{init}, maps, iterators,
      [&](OpBuilder &nb, Location l, ValueRange args) {
        Value slot = nb.create<linalg::IndexOp>(l, 0);
        SmallVector<Value> lower, upper, steps, point;
        for (unsigned a = 0; a < rank; ++a) {
          if (shared && !split) {
            lower.push_back(nb.create<arith::ConstantIndexOp>(l, 0));
            upper.push_back(
                nb.create<arith::ConstantIndexOp>(l, grid.getDimSize(a + routed)));
            steps.push_back(nb.create<arith::ConstantIndexOp>(l, 1));
          } else {
            point.push_back(nb.create<linalg::IndexOp>(l, a + 1));
          }
        }
        Value sum = emitZero(nb, l, elem);
        for (size_t t = 0; t < op.getOffsets().size() / rank; ++t) {
          if (auto active = op.getActiveTerms(); active && !(*active)[t])
            continue;
          auto route = stencilTerm(op, t);
          auto accumulate = [&](OpBuilder &body, Location where, ValueRange ivs,
                                ValueRange acc) -> scf::ValueVector {
            ValueRange at = shared && !split ? ivs : ValueRange(point);
            SmallVector<Value> from, out;
            if (routed) {
              from.push_back(body.create<arith::ConstantIndexOp>(
                  where, route.input));
              out.push_back(body.create<arith::ConstantIndexOp>(
                  where, route.output));
            }
            llvm::append_range(out, at);
            Value valid;
            for (unsigned a = 0; a < rank; ++a) {
              int64_t d = stencilStep(op, route.offset[a], a,
                                      stencil::Direction::Forward);
              Value step = body.create<arith::ConstantIndexOp>(where, d);
              Value anchor = stencilAnchor(body, where, op, a, at[a]);
              from.push_back(offsetIndex(body, where, anchor,
                                         stencilExtent(op, a), step,
                                         stencilBoundary(op, a), valid));
            }
            Value x = body.create<tensor::ExtractOp>(where, op.getGiven(), from);
            for (size_t j = 0; j < op.getFactor().size(); ++j) {
              Value z = stencilFactor(body, where, op, j, t, route.input,
                                      at, valid);
              if (z)
                x = emitProduct(body, where, x, z, grid.getElementType(), false);
            }
            Value dy = body.create<tensor::ExtractOp>(where, y.value, out);
            Value term =
                emitProduct(body, where, x, dy, grid.getElementType(), true);
            if (elem != grid.getElementType())
              term = body.create<complex::ReOp>(where, term);
            Value next = emitSum(body, where, acc[0], term, elem);
            if (valid)
              next = body.create<arith::SelectOp>(where, valid, next, acc[0]);
            return {next};
          };
          sum = forChannel(nb, l, slot, route.slot, sum,
                           [&](OpBuilder &body, Location where) {
            auto nest = scf::buildLoopNest(body, where, lower, upper, steps,
                                           ValueRange{sum}, accumulate);
            return nest.results.front();
          });
        }
        nb.create<linalg::YieldOp>(
            l, split ? emitSum(nb, l, args.back(), sum, elem) : sum);
      });
  return Data(generic.getResult(0), sizes);
}

/// One parallel gather in either direction. Capture the source separately
/// from the output so that a neighbouring read cannot be overwritten.
Data emitStencil(OpBuilder &b, Location loc, StencilOp op, Data x, bool adjoint) {
  x = settle(b, loc, x);
  bool routed = op.getRoutes().has_value();
  if (op.getByWeights() && adjoint)
    return (routed || !op.getFactor().empty() || op.getStrides() ||
            op.getActiveTerms())
               ? emitTermWeights(b, loc, op, x)
               : emitStencilWeights(b, loc, op, x);
  auto grid = op.getType().getCodomain();
  Value field = op.getByWeights() ? op.getGiven() : x.value;
  Value weights = op.getByWeights() ? x.value : op.getGiven();
  Type elem = grid.getElementType();
  unsigned rank = grid.getRank() - routed;
  auto direction = adjoint ? stencil::Direction::Adjoint
                           : stencil::Direction::Forward;
  bool varying = cast<RankedTensorType>(weights.getType()).getRank() > 1;
  auto offsets = op.getOffsets();
  if (op.getByWeights())
    x.sizes = tensor::getMixedSizes(b, loc, field);
  refine(b, x.sizes, adjoint ? op.getType().getDomain() : grid);
  Value init = b.create<tensor::EmptyOp>(loc, x.sizes, elem);
  SmallVector<utils::IteratorType> iterators(grid.getRank(),
                                            utils::IteratorType::parallel);
  auto generic = b.create<linalg::GenericOp>(
      loc, TypeRange{init.getType()}, ValueRange{}, ValueRange{init},
      ArrayRef<AffineMap>{b.getMultiDimIdentityMap(grid.getRank())}, iterators,
      [&](OpBuilder &nb, Location l, ValueRange) {
        Value channel;
        if (routed)
          channel = nb.create<linalg::IndexOp>(l, 0);
        SmallVector<Value> point;
        for (unsigned a = 0; a < rank; ++a)
          point.push_back(nb.create<linalg::IndexOp>(l, a + routed));
        Value sum = emitZero(nb, l, elem);
        for (size_t t = 0; t < offsets.size() / rank; ++t) {
          if (auto active = op.getActiveTerms(); active && !(*active)[t])
            continue;
          auto route = stencilTerm(op, t);
          SmallVector<Value> from(point), lower, upper, steps;
          SmallVector<unsigned> axes;
          Value valid;
          bool empty = false;
          for (unsigned a = 0; a < rank; ++a) {
            int64_t n = stencilExtent(op, a);
            int64_t s = stencilStride(op, a);
            int64_t d = stencilStep(op, route.offset[a], a, direction);
            if (!d && s == 1)
              continue;
            auto mode = stencilBoundary(op, a);
            if (mode == stencil::Boundary::Zero && (d == n || d == -n)) {
              empty = true;
              break;
            }
            if (adjoint && d && mode == stencil::Boundary::Clamp) {
              auto bounds = clampPreimage(nb, l, point[a], n, d);
              axes.push_back(a);
              lower.push_back(stencilCeiling(nb, l, bounds.first, s));
              upper.push_back(stencilCeiling(nb, l, bounds.second, s));
              steps.push_back(nb.create<arith::ConstantIndexOp>(l, 1));
            } else {
              Value step = nb.create<arith::ConstantIndexOp>(l, d);
              Value p = adjoint ? point[a]
                                : stencilAnchor(nb, l, op, a, point[a]);
              from[a] = offsetIndex(nb, l, p, n, step, mode, valid);
              if (adjoint && s > 1) {
                // Invert the fine-grid boundary map before selecting
                // multiples of s. A periodic wrap can change the residue.
                Value stride = nb.create<arith::ConstantIndexOp>(l, s);
                Value residue = nb.create<arith::RemUIOp>(l, from[a], stride);
                Value zero = nb.create<arith::ConstantIndexOp>(l, 0);
                Value hit = nb.create<arith::CmpIOp>(
                    l, arith::CmpIPredicate::eq, residue, zero);
                valid = valid ? nb.create<arith::AndIOp>(l, valid, hit).getResult()
                              : hit;
                from[a] = nb.create<arith::DivUIOp>(l, from[a], stride);
              }
            }
          }
          if (empty)
            continue;
          // With no shifted clamp axes the body is emitted once, as before.
          auto accumulate = [&](OpBuilder &body, Location where, ValueRange ivs,
                                ValueRange acc) -> scf::ValueVector {
            for (auto [axis, iv] : llvm::zip(axes, ivs))
              from[axis] = iv;
            SmallVector<Value> at{
                body.create<arith::ConstantIndexOp>(where, route.slot)};
            if (varying)
              llvm::append_range(at, adjoint ? from : point);
            Value w = body.create<tensor::ExtractOp>(where, weights, at);
            Value present = valid;
            for (size_t j = 0; j < op.getFactor().size(); ++j) {
              Value z = stencilFactor(body, where, op, j, t, route.input,
                                      adjoint ? from : point, present);
              if (z)
                w = emitProduct(body, where, w, z, elem, false);
            }
            SmallVector<Value> source;
            if (routed)
              source.push_back(body.create<arith::ConstantIndexOp>(
                  where, adjoint ? route.output : route.input));
            llvm::append_range(source, from);
            Value v = body.create<tensor::ExtractOp>(where, field, source);
            Value term = emitProduct(body, where, w, v, elem, adjoint);
            Value next = emitSum(body, where, acc[0], term, elem);
            if (present)
              next = body.create<arith::SelectOp>(where, present, next, acc[0]);
            return {next};
          };
          sum = forChannel(nb, l, channel, adjoint ? route.input : route.output,
                           sum, [&](OpBuilder &body, Location where) {
            auto nest = scf::buildLoopNest(body, where, lower, upper, steps,
                                           ValueRange{sum}, accumulate);
            return nest.results.front();
          });
        }
        nb.create<linalg::YieldOp>(l, sum);
      });
  return Data(generic.getResult(0), x.sizes);
}

/// mri.grad.  Both directions read a neighbour along an axis that depends
/// on the leading index, so the neighbour is fetched with tensor.extract
/// inside the pass; the pass must not write into the buffer it reads.
Data emitGrad(OpBuilder &b, Location loc, GradOp op, Data x, bool adjoint) {
  x = settle(b, loc, x);
  RankedTensorType domain = op.getType().getDomain();
  Type elem = domain.getElementType();
  unsigned rank = domain.getRank(), full = rank + 1;
  ArrayRef<int64_t> axes = op.getAxes();
  AffineMap fullMap = b.getMultiDimIdentityMap(full);
  AffineMap smallMap = AffineMap::getMinorIdentityMap(full, rank, b.getContext());

  SmallVector<OpFoldResult> small, large;
  if (!adjoint) {
    small.assign(x.sizes.begin(), x.sizes.end());
  } else {
    small.assign(x.sizes.begin() + 1, x.sizes.end());
  }
  refine(b, small, domain);
  large.push_back(b.getIndexAttr(axes.size()));
  large.append(small.begin(), small.end());
  // Project each stacked difference onto its periodic axis. Group repeated
  // axes for index calculation only: each channel still contributes its own
  // difference, in the original order. Dynamic sizes wrap in the loop.
  auto direction = adjoint ? stencil::Direction::Adjoint
                           : stencil::Direction::Forward;
  SmallVector<SmallVector<unsigned>> channels(rank);
  SmallVector<int64_t> steps(rank);
  SmallVector<Value> extents(rank);
  bool local = true;
  for (unsigned k = 0; k < axes.size(); ++k) {
    unsigned d = axes[k];
    if (channels[d].empty()) {
      int64_t n = domain.getDimSize(d);
      // An empty grid executes no iterations. Never take a remainder by zero.
      steps[d] = n > 0
                     ? stencil::displacement(1, n, stencil::Boundary::Periodic,
                                             direction)
                     : (adjoint ? -1 : 1);
      if (steps[d]) {
        extents[d] = getValueOrCreateConstantIndexOp(b, loc, small[d]);
        local = false;
      }
    }
    channels[d].push_back(k);
  }

  Value source = x.value;
  auto neighbour = [&](OpBuilder &nb, Location l, Value centre) {
    // Preserve centre - centre, including for non-finite values.
    if (local)
      return centre;
    Value a = nb.create<linalg::IndexOp>(l, 0);
    Value zero = nb.create<arith::ConstantIndexOp>(l, 0);
    Value one = nb.create<arith::ConstantIndexOp>(l, 1);
    SmallVector<Value> idx;
    if (adjoint)
      idx.push_back(a);
    for (unsigned d = 0; d < rank; ++d) {
      Value i = nb.create<linalg::IndexOp>(l, d + 1);
      if (!steps[d]) {
        idx.push_back(i);
        continue;
      }
      Value moved;
      if (steps[d] > 0) {
        Value next = nb.create<arith::AddIOp>(l, i, one);
        Value wrap = nb.create<arith::CmpIOp>(l, arith::CmpIPredicate::eq,
                                              next, extents[d]);
        moved = nb.create<arith::SelectOp>(l, wrap, zero, next);
      } else {
        Value first = nb.create<arith::CmpIOp>(l, arith::CmpIPredicate::eq,
                                               i, zero);
        Value last = nb.create<arith::SubIOp>(l, extents[d], one);
        moved = nb.create<arith::SelectOp>(
            l, first, last, nb.create<arith::SubIOp>(l, i, one));
      }
      if (channels[d].size() == axes.size()) {
        idx.push_back(moved);
        continue;
      }
      Value here;
      for (unsigned k : channels[d]) {
        Value match = nb.create<arith::CmpIOp>(
            l, arith::CmpIPredicate::eq, a,
            nb.create<arith::ConstantIndexOp>(l, k));
        here = here ? nb.create<arith::OrIOp>(l, here, match).getResult()
                    : match;
      }
      idx.push_back(nb.create<arith::SelectOp>(l, here, moved, i));
    }
    return nb.create<tensor::ExtractOp>(l, source, idx).getResult();
  };
  auto difference = [&](OpBuilder &nb, Location l, Value far, Value near) {
    if (!isa<ComplexType>(elem))
      return Value(nb.create<arith::SubFOp>(l, far, near));
    Value re = nb.create<arith::SubFOp>(l, nb.create<complex::ReOp>(l, far),
                                        nb.create<complex::ReOp>(l, near));
    Value im = nb.create<arith::SubFOp>(l, nb.create<complex::ImOp>(l, far),
                                        nb.create<complex::ImOp>(l, near));
    return Value(nb.create<complex::CreateOp>(l, elem, re, im));
  };

  SmallVector<utils::IteratorType> iterators(full, utils::IteratorType::parallel);
  if (!adjoint) {
    Value init = b.create<tensor::EmptyOp>(loc, large, elem);
    auto generic = b.create<linalg::GenericOp>(
        loc, TypeRange{init.getType()}, ValueRange{source}, ValueRange{init},
        ArrayRef<AffineMap>{smallMap, fullMap}, iterators,
        [&](OpBuilder &nb, Location l, ValueRange args) {
          nb.create<linalg::YieldOp>(
              l, difference(nb, l, neighbour(nb, l, args[0]), args[0]));
        });
    return Data(generic.getResult(0), large);
  }
  iterators[0] = utils::IteratorType::reduction;
  Value init = b.create<tensor::EmptyOp>(loc, small, elem);
  init = b.create<linalg::FillOp>(loc, emitZero(b, loc, elem), init).getResult(0);
  auto generic = b.create<linalg::GenericOp>(
      loc, TypeRange{init.getType()}, ValueRange{source}, ValueRange{init},
      ArrayRef<AffineMap>{fullMap, smallMap}, iterators,
      [&](OpBuilder &nb, Location l, ValueRange args) {
        Value term = difference(nb, l, neighbour(nb, l, args[0]), args[0]);
        nb.create<linalg::YieldOp>(l, emitSum(nb, l, args[1], term, elem));
      });
  return Data(generic.getResult(0), small);
}

/// mri.pad.  Forward: the input is inserted in the middle of a zero tensor;
/// adjoint: the middle is sliced out.  Bufferization turns both into views,
/// so the pass before a pad writes straight into the padded buffer and the
/// pass after a crop reads straight from the larger one.
Data emitPad(OpBuilder &b, Location loc, PadOp op, Data x, bool adjoint) {
  auto type = cast<RankedTensorType>(x.value.getType());
  Type elem = type.getElementType();
  unsigned rank = type.getRank();
  SmallVector<OpFoldResult> small, large, offsets, strides(rank, b.getIndexAttr(1));
  for (unsigned d = 0; d < rank; ++d) {
    small.push_back(getAsOpFoldResult(op.getSizes()[d]));
    large.push_back(getAsOpFoldResult(op.getSizes()[rank + d]));
  }
  refine(b, small, op.getType().getDomain());
  refine(b, large, op.getType().getCodomain());
  Value two = b.create<arith::ConstantIndexOp>(loc, 2);
  for (unsigned d = 0; d < rank; ++d) {
    // offset = N/2 - n/2
    Value n = getValueOrCreateConstantIndexOp(b, loc, small[d]);
    Value N = getValueOrCreateConstantIndexOp(b, loc, large[d]);
    if (op.getCorner()) {
      offsets.push_back(b.getIndexAttr(0));
      continue;
    }
    Value offset = b.create<arith::SubIOp>(
        loc, b.create<arith::DivSIOp>(loc, N, two),
        b.create<arith::DivSIOp>(loc, n, two));
    offsets.push_back(offset);
  }
  if (adjoint) {
    // Slice first; a modulation owed by a centered FFT then runs on the
    // slice only, with its pattern shifted by the slice's offset.
    Data slice(b.create<tensor::ExtractSliceOp>(loc, x.value, offsets, small, strides), small);
    if (x.owedFactor)
      return emitModulation(b, loc, slice, x.owedAxes, x.owedFactor,
                            sumOffsets(b, loc, offsets, x.owedAxes));
    return slice;
  }
  x = settle(b, loc, x);
  Value zeros = b.create<linalg::FillOp>(
      loc, emitZero(b, loc, elem), b.create<tensor::EmptyOp>(loc, large, elem).getResult())
      .getResult(0);
  // The slice has the sizes the input was built with (the same values, so
  // that bufferization can see the producer writes exactly this window).
  Value padded = b.create<tensor::InsertSliceOp>(loc, x.value, zeros, offsets, x.sizes, strides);
  return Data(padded, large);
}

/// The entry of `value` at `at`.  Where `value` is made by a pointwise pass,
/// that pass is written out here for the one entry, and so are the ones before
/// it: linalg fuses producers that are read in place, and these are not.
Value entryOf(OpBuilder &b, Location loc, Value value, ArrayRef<Value> at) {
  auto pass = value.getDefiningOp<linalg::GenericOp>();
  if (!pass || pass.getNumResults() != 1 ||
      pass.getNumParallelLoops() != pass.getNumLoops() ||
      !pass.getMatchingIndexingMap(pass.getDpsInitOperand(0)).isIdentity() ||
      pass.payloadUsesValueFromOperand(pass.getDpsInitOperand(0)))
    return b.create<tensor::ExtractOp>(loc, value, at);
  IRMapping seen;
  Block &body = pass.getRegion().front();
  for (OpOperand *input : pass.getDpsInputOperands()) {
    BlockArgument arg = body.getArgument(input->getOperandNumber());
    if (arg.use_empty())
      continue;
    if (!isa<RankedTensorType>(input->get().getType())) {
      seen.map(arg, input->get());
      continue;
    }
    SmallVector<Value> where;
    for (AffineExpr e : pass.getMatchingIndexingMap(input).getResults()) {
      if (auto d = dyn_cast<AffineDimExpr>(e))
        where.push_back(at[d.getPosition()]);
      else
        where.push_back(b.create<arith::ConstantIndexOp>(
            loc, cast<AffineConstantExpr>(e).getValue()));
    }
    seen.map(arg, entryOf(b, loc, input->get(), where));
  }
  for (Operation &op : body.without_terminator()) {
    if (auto index = dyn_cast<linalg::IndexOp>(op))
      seen.map(index.getResult(), at[index.getDim()]);
    else
      b.clone(op, seen);
  }
  return seen.lookupOrDefault(body.getTerminator()->getOperand(0));
}

/// mri.fold.  Both directions fetch what they read through a table, the
/// tables' entries being the same along the axes after the grid.
Data emitFold(OpBuilder &b, Location loc, FoldOp op, Data x, bool adjoint) {
  x = settle(b, loc, x);
  RankedTensorType target =
      adjoint ? op.getType().getDomain() : op.getType().getCodomain();
  Type elem = target.getElementType();
  unsigned rank = target.getRank(), axis = op.getAxis();
  unsigned grid = cast<RankedTensorType>(op.getPhases().getType()).getRank();
  // Forward: the places that fall on one output are a loop between the grid
  // and the axes after it, which stay innermost.
  unsigned places = axis + grid, loops = rank + (adjoint ? 0 : 1);
  Value table = adjoint ? op.getFrom() : op.getTo();
  const bool gaps = adjoint || op.getPartial(); // entries of the table below zero

  SmallVector<OpFoldResult> sizes(x.sizes.begin(), x.sizes.end());
  for (unsigned g = 0; g < grid; ++g)
    sizes[axis + g] = tensor::getMixedSize(b, loc, table, g + (adjoint ? 0 : 1));
  refine(b, sizes, target);
  Value init = b.create<tensor::EmptyOp>(loc, sizes, elem);

  SmallVector<AffineExpr> out;
  for (unsigned d = 0; d < rank; ++d)
    out.push_back(b.getAffineDimExpr(!adjoint && d >= places ? d + 1 : d));
  SmallVector<AffineMap> maps{AffineMap::get(loops, 0, out, b.getContext())};
  SmallVector<utils::IteratorType> iterators(loops, utils::IteratorType::parallel);
  SmallVector<Value> inputs;
  if (!adjoint) {
    // The loop over places needs an operand of its size: the table itself.
    SmallVector<AffineExpr> at{b.getAffineDimExpr(places)};
    for (unsigned g = 0; g < grid; ++g)
      at.push_back(b.getAffineDimExpr(axis + g));
    at.push_back(b.getAffineConstantExpr(0));
    maps.insert(maps.begin(), AffineMap::get(loops, 0, at, b.getContext()));
    inputs.push_back(table);
    iterators[places] = utils::IteratorType::reduction;
  }
  Value source = x.value;
  auto generic = b.create<linalg::GenericOp>(
      loc, TypeRange{init.getType()}, inputs, ValueRange{init}, maps, iterators,
      [&](OpBuilder &nb, Location l, ValueRange args) {
        SmallVector<Value> entry, here, there;
        if (!adjoint)
          entry.push_back(nb.create<linalg::IndexOp>(l, places));
        for (unsigned g = 0; g < grid; ++g)
          here.push_back(nb.create<linalg::IndexOp>(l, axis + g));
        entry.append(here.begin(), here.end());
        Value absent;
        for (unsigned g = 0; g < grid; ++g) {
          Value t;
          if (!adjoint && g == 0) {
            t = args[0];
          } else {
            entry.push_back(nb.create<arith::ConstantIndexOp>(l, g));
            t = nb.create<tensor::ExtractOp>(l, table, entry);
            entry.pop_back();
          }
          if (gaps) {
            Value none = nb.create<arith::ConstantIntOp>(l, 0, 32);
            if (g == 0) {
              auto mark = nb.create<arith::CmpIOp>(l, arith::CmpIPredicate::slt, t, none);
              // For ShareReads.cpp: which argument of the kernel has the other table.
              auto to = op.getTo().getDefiningOp<bufferization::ToTensorOp>();
              auto arg = to ? dyn_cast<BlockArgument>(to.getMemref()) : BlockArgument();
              if (adjoint && arg) {
                mark->setAttr("mri.fold", nb.getI64IntegerAttr(arg.getArgNumber()));
                mark->setAttr("mri.grid", nb.getI64IntegerAttr(grid));
              }
              absent = mark;
            }
            t = nb.create<arith::SelectOp>(l, absent, none, t);
          }
          there.push_back(nb.create<arith::IndexCastOp>(l, nb.getIndexType(), t));
        }
        SmallVector<Value> at;
        for (unsigned d = 0; d < axis; ++d)
          at.push_back(nb.create<linalg::IndexOp>(l, d));
        at.append(there.begin(), there.end());
        for (unsigned d = places; d < rank; ++d)
          at.push_back(nb.create<linalg::IndexOp>(l, adjoint ? d : d + 1));
        Value phase = nb.create<tensor::ExtractOp>(l, op.getPhases(), adjoint ? here : there);
        // Nothing falls from here, or on here: a phase of zero, the same all along a
        // line, where a choice of the product would be one for every entry.
        if (gaps) {
          auto type = cast<ComplexType>(phase.getType());
          Value none = nb.create<arith::ConstantOp>(l, nb.getFloatAttr(type.getElementType(), 0.0));
          Value re = nb.create<complex::ReOp>(l, phase), im = nb.create<complex::ImOp>(l, phase);
          phase = nb.create<complex::CreateOp>(l, type,
                                               nb.create<arith::SelectOp>(l, absent, none, re),
                                               nb.create<arith::SelectOp>(l, absent, none, im));
        }
        Value term = emitProduct(nb, l, phase, entryOf(nb, l, source, at), elem, adjoint);
        if (!adjoint)
          term = emitSum(nb, l,
                         firstOrSum(nb, l, nb.create<linalg::IndexOp>(l, places), args[1], elem),
                         term, elem);
        nb.create<linalg::YieldOp>(l, term);
      });
  return Data(generic.getResult(0), sizes);
}

/// mri.ramp: the phase worked out at every entry.  What the generated passes
/// do line by line (EmitLines.cpp, `emitTurns`) is much faster; this one runs
/// where none was built.
Data emitRamp(OpBuilder &b, Location loc, RampOp op, Data x, bool adjoint) {
  x = settle(b, loc, x);
  auto type = cast<RankedTensorType>(x.value.getType());
  const unsigned rank = type.getRank(), axis = op.getAxis();
  Type elem = type.getElementType(), real = realTypeOf(elem);
  Type i64 = b.getI64Type(), f64 = b.getF64Type();
  SmallVector<unsigned> others; // the inner one first
  for (unsigned a = rank; a-- > rank - 3;)
    if (a != axis)
      others.push_back(a);
  auto constant = [&](OpBuilder &nb, Location l, double v) -> Value {
    return nb.create<arith::ConstantOp>(l, nb.getF64FloatAttr(v));
  };
  const bool each = cast<RankedTensorType>(op.getNumbers().getType()).getRank() == 2;
  auto numbers = [&](OpBuilder &nb, Location l) {
    SmallVector<Value> out, at;
    if (each)
      at.push_back(nb.create<linalg::IndexOp>(l, rank - 4));
    at.push_back(Value());
    for (int64_t i = 0; i < 3; ++i) {
      at.back() = nb.create<arith::ConstantIndexOp>(l, i);
      out.push_back(nb.create<tensor::ExtractOp>(l, op.getNumbers(), at));
    }
    return out;
  };
  auto size = [&](unsigned a) -> Value {
    return b.create<arith::IndexCastOp>(
        loc, i64, getValueOrCreateConstantIndexOp(b, loc, x.sizes[a]));
  };
  Value one = b.create<arith::ConstantIntOp>(loc, 1, 64);
  Value n = size(axis);
  // Frequencies from (n + 1) / 2 on are negative.
  Value half = b.create<arith::ShRSIOp>(loc, b.create<arith::AddIOp>(loc, n, one), one);
  Value step = b.create<arith::DivFOp>(loc, constant(b, loc, adjoint ? 1. : -1.),
                                       b.create<arith::SIToFPOp>(loc, f64, n));
  SmallVector<Value> centre;
  for (unsigned a : others)
    centre.push_back(b.create<arith::SIToFPOp>(
        loc, f64, b.create<arith::ShRSIOp>(loc, size(a), one)));
  Value init = b.create<tensor::EmptyOp>(loc, x.sizes, elem);
  SmallVector<AffineMap> maps(2, b.getMultiDimIdentityMap(rank));
  SmallVector<utils::IteratorType> iterators(rank, utils::IteratorType::parallel);
  auto generic = b.create<linalg::GenericOp>(
      loc, TypeRange{init.getType()}, ValueRange{x.value}, ValueRange{init}, maps, iterators,
      [&](OpBuilder &nb, Location l, ValueRange args) {
        auto at = [&](unsigned a) -> Value {
          return nb.create<arith::IndexCastOp>(l, i64, nb.create<linalg::IndexOp>(l, a));
        };
        // Read in here: on a card the numbers lie in its memory, not the host's.
        const SmallVector<Value> number = numbers(nb, l);
        Value d = number[2];
        for (unsigned i = 0; i < 2; ++i) {
          Value c = nb.create<arith::SubFOp>(
              l, nb.create<arith::SIToFPOp>(l, f64, at(others[i])), centre[i]);
          d = nb.create<arith::AddFOp>(l, d, nb.create<arith::MulFOp>(l, number[i], c));
        }
        Value k = at(axis);
        k = nb.create<arith::SelectOp>(
            l, nb.create<arith::CmpIOp>(l, arith::CmpIPredicate::slt, k, half), k,
            nb.create<arith::SubIOp>(l, k, n));
        Value turns = nb.create<arith::MulFOp>(
            l, nb.create<arith::MulFOp>(l, nb.create<arith::SIToFPOp>(l, f64, k), step), d);
        // Whole turns go before the angle is rounded to the data's precision.
        turns = nb.create<arith::SubFOp>(l, turns, nb.create<math::RoundEvenOp>(l, turns));
        Value angle = nb.create<arith::MulFOp>(l, turns, constant(nb, l, 2 * M_PI));
        if (real != f64)
          angle = nb.create<arith::TruncFOp>(l, real, angle);
        auto [sine, cosine] = Math{nb, l, cast<FloatType>(real), 1}.sincos(angle);
        Value w = nb.create<complex::CreateOp>(l, elem, cosine, sine);
        nb.create<linalg::YieldOp>(l, emitProduct(nb, l, w, args[0], elem, false));
      });
  return Data(generic.getResult(0), x.sizes);
}

/// `E C`, `C^H E^H` or `C^H E^H E C` for coil maps `C` and an echo train `E`
/// (mri.echoes) as one kernel, or an empty Data where the factors are something else.
/// `C^H E^H E C` may have a real image on either side (mri.pairs).
Data emitEchoes(OpBuilder &b, Location loc, ArrayRef<Value> factors, Data x,
                bool adjoint) {
  auto turned = [&](Value v) -> Operation * {
    auto adjoint = v.getDefiningOp<AdjointOp>();
    return adjoint ? adjoint.getInput().getDefiningOp() : nullptr;
  };
  PairsOp pairs;
  if (factors.size() == 6) {
    pairs = factors.back().getDefiningOp<PairsOp>();
    auto other = dyn_cast_or_null<PairsOp>(turned(factors.front()));
    if (!pairs || !other || pairs.getScale() != other.getScale())
      return {};
    factors = factors.drop_front().drop_back();
  }
  if (factors.size() != 2 && factors.size() != 4)
    return {};
  const bool both = factors.size() == 4;
  auto maps = factors.back().getDefiningOp<MultiplyOp>();
  auto train = factors[factors.size() - 2].getDefiningOp<EchoesOp>();
  auto back = dyn_cast_or_null<EchoesOp>(turned(factors[1]));
  auto sum = dyn_cast_or_null<MultiplyOp>(turned(factors[0]));
  if (!both && !maps && !train) { // C^H E^H, the adjoint of what the next line is
    adjoint = !adjoint;
    maps = sum, train = back;
  }
  if (!both)
    sum = maps, back = train;
  if (!maps || !train || !back || !sum || maps.getPairs() || sum.getPairs() ||
      maps.getWeights() != sum.getWeights() ||
      // A size comes to every operator by an argument of its own; with one table of
      // runs it is one size.
      !llvm::equal(train->getOperands().drop_back(), back->getOperands().drop_back()))
    return {};
  auto coils = cast<RankedTensorType>(maps.getWeights().getType());
  auto image = cast<LinopType>(maps.getType()).getDomain();
  if (coils.getRank() != 4 || image.getRank() != 3 ||
      coils.getElementType() != image.getElementType())
    return {};
  x = settle(b, loc, x);
  auto size = [&](Value v, int64_t d) { return tensor::getMixedSize(b, loc, v, d); };
  SmallVector<OpFoldResult> sizes;
  if (pairs)
    sizes = x.sizes;
  else if (both || adjoint) {
    for (int64_t d = 0; d < 3; ++d)
      sizes.push_back(size(train.getField(), d));
  } else {
    Value z = getValueOrCreateConstantIndexOp(b, loc, size(train.getField(), 0));
    z = b.create<arith::DivUIOp>(loc, z, train.getFolds());
    sizes = {size(maps.getWeights(), 0), z, size(train.getWeights(), 0),
             size(train.getWeights(), 1), size(train.getField(), 2)};
  }
  Value into = b.create<tensor::EmptyOp>(loc, sizes, image.getElementType());
  return Data(b.create<EchoesKernelOp>(loc, x.value, maps.getWeights(), train.getField(),
                                       train.getRuns(), train.getWeights(),
                                       train.getSteps(), into, train.getFolds(),
                                       pairs ? pairs.getScale() : Value(), bool(pairs)),
              sizes);
}

std::pair<Value, Value> packedWave(OpBuilder &nb, Location l, FloatType real,
                                   Value k, Value m, bool inverse) {
  auto number = [&](Value i) -> Value {
    Value j = nb.create<arith::IndexCastOp>(l, nb.getI64Type(), i);
    return nb.create<arith::SIToFPOp>(l, real, j);
  };
  Value phase = nb.create<arith::DivFOp>(l, number(k), number(m));
  Value pi = nb.create<arith::ConstantOp>(
      l, nb.getFloatAttr(real, inverse ? M_PI : -M_PI));
  Value angle = nb.create<arith::MulFOp>(l, phase, pi);
  Math math{nb, l, real, 1};
  auto wave = [&]() -> std::pair<Value, Value> {
    if (real.isF32())
      return math.sincos(angle);
    // Device PTX is loaded without libdevice. Here |angle| <= 2pi.
    // Evaluate through degree 17 on [-pi/4, pi/4] (first omitted
    // term < 3e-18), then double three times.
    Value a = math.mul(angle, math.cst(0.125));
    Value t = math.mul(a, a);
    Value s = math.cst(1), c = s;
    for (int j = 16; j >= 2; j -= 2) {
      s = math.add(math.cst(1),
                   math.mul(math.mul(t, s), math.cst(-1.0 / (j * (j + 1)))));
      c = math.add(math.cst(1),
                   math.mul(math.mul(t, c), math.cst(-1.0 / (j * (j - 1)))));
    }
    s = math.mul(s, a);
    for (int j = 0; j < 3; ++j) {
      Value next = math.mul(math.add(s, s), c);
      c = math.sub(math.mul(c, c), math.mul(s, s));
      s = next;
    }
    return {s, c};
  };
  return wave();
}

/// In a transform, diagonal, inverse transform chain the full spectrum
/// is never observed. If U is the transform of adjacent pairs, the
/// even and odd spectra are (U+V)/2 and (U-V)/(2i), V=conj(U[-k]).
/// For weights H0,H1 a half-row apart (projected onto Hermitian
/// symmetry), the packed output is
///   (H0+H1)/2 U + (H0-H1)/2 (sin(theta) U + i cos(theta) V).
/// Centering shifts the weights. The two spatial phases cancel.
Data compactFilter(OpBuilder &b, Location loc, ArrayRef<Value> order, Data x,
                   bool adjoint) {
  bool back[5];
  Operation *defs[5];
  for (int i = 0; i < 5; ++i) {
    auto v = order[i];
    back[i] = adjoint;
    while (auto op = v.getDefiningOp<AdjointOp>()) {
      back[i] = !back[i];
      v = op.getInput();
    }
    defs[i] = v.getDefiningOp();
  }
  auto pairs = dyn_cast_or_null<PairsOp>(defs[0]);
  auto fft = dyn_cast_or_null<FFTOp>(defs[1]);
  auto diag = dyn_cast_or_null<MultiplyOp>(defs[2]);
  if (!pairs || pairs.getScale() || back[0] || !back[4] ||
      defs[4] != pairs.getOperation() || !fft ||
      !fft->hasAttr("mri.packed_real") || defs[3] != fft.getOperation() ||
      back[3] == back[1] || !diag ||
      diag.getType().getDomain() != diag.getType().getCodomain())
    return {};
  const int64_t d = x.sizes.size() - 1;
  auto axes = fft.getAxes();
  if (!llvm::is_contained(axes, d))
    return {};
  auto weights = diag.getWeights();
  auto type = cast<RankedTensorType>(weights.getType());
  auto elem = cast<RankedTensorType>(x.value.getType()).getElementType();
  auto real = cast<FloatType>(realTypeOf(elem));
  const bool inverse = fft.getInverse() != back[1];
  x = settle(b, loc, x);
  x.value = b.create<FFTKernelOp>(loc, x.value, axes, inverse, false, true);
  SmallVector<Value> sizes;
  for (auto size : x.sizes)
    sizes.push_back(getValueOrCreateConstantIndexOp(b, loc, size));
  const int64_t rank = type.getRank() - int64_t(diag.getPairs());
  Value serves;
  if (diag.getEach()) {
    // The second weight axis groups neighbouring bins in the full,
    // centered spectrum, including when it is the half-packed axis.
    const int64_t axis = d + 2 - rank;
    Value n = sizes[axis];
    if (axis == d)
      n = b.create<arith::AddIOp>(loc, n, n);
    auto groups = getValueOrCreateConstantIndexOp(
        b, loc, tensor::getMixedSize(b, loc, weights, 1));
    serves = b.create<arith::DivUIOp>(loc, n, groups);
  }
  Value init = b.create<tensor::EmptyOp>(loc, x.sizes, elem);
  SmallVector<utils::IteratorType> parallel(d + 1,
                                            utils::IteratorType::parallel);
  auto op = b.create<linalg::GenericOp>(
      loc, TypeRange{init.getType()}, ValueRange{}, ValueRange{init},
      b.getMultiDimIdentityMap(d + 1), parallel,
      [&](OpBuilder &nb, Location l, ValueRange) {
        auto add = [&](Value a, Value z) -> Value {
          return nb.create<arith::AddIOp>(l, a, z);
        };
        auto reflect = [&](Value a, Value n) -> Value {
          return nb.create<arith::RemUIOp>(l, nb.create<arith::SubIOp>(l, n, a),
                                           n);
        };
        Value two = nb.create<arith::ConstantIndexOp>(l, 2);
        Value zero = nb.create<arith::ConstantIndexOp>(l, 0);
        SmallVector<Value> at, mirror;
        for (int i = 0; i <= d; ++i) {
          Value a = nb.create<linalg::IndexOp>(l, i);
          at.push_back(a);
          mirror.push_back(llvm::is_contained(axes, i) ? reflect(a, sizes[i])
                                                       : a);
        }
        Value u = nb.create<tensor::ExtractOp>(l, x.value, at);
        Value v = nb.create<tensor::ExtractOp>(l, x.value, mirror);
        Math math{nb, l, real, 1};
        auto complex = [&](Value a, Value z) -> Value {
          return nb.create<complex::CreateOp>(l, elem, a, z);
        };
        auto sum = [&](Value a, Value z) { return emitSum(nb, l, a, z, elem); };
        auto times = [&](Value a, Value z) {
          return emitProduct(nb, l, a, z, elem, false);
        };
        auto weight = [&](bool high, bool reflected) {
          SmallVector<Value> indices;
          for (int j = 0; j < rank; ++j) {
            int i = d + 1 - rank + j;
            Value a = at[i], n = sizes[i];
            if (i == d) {
              if (high)
                a = add(a, n);
              n = add(n, n);
            }
            if (llvm::is_contained(axes, i)) {
              if (reflected)
                a = reflect(a, n);
              if (fft.getCentered()) {
                Value half = nb.create<arith::DivUIOp>(l, n, two);
                a = nb.create<arith::RemUIOp>(l, add(a, half), n);
              }
            }
            if (serves && j == 1)
              a = nb.create<arith::DivUIOp>(l, a, serves);
            indices.push_back(type.getDimSize(j) == 1 ? zero : a);
          }
          auto part = [&](int k) -> Value {
            SmallVector<Value> pos(indices);
            if (diag.getPairs())
              pos.push_back(nb.create<arith::ConstantIndexOp>(l, k));
            return nb.create<tensor::ExtractOp>(l, weights, pos);
          };
          return emitProduct(nb, l, part(0), complex(math.cst(0.25), math.cst(0)),
                             elem, reflected != back[2],
                             diag.getPairs() ? part(1) : Value());
        };
        Value a = sum(weight(false, false), weight(false, true));
        Value z = sum(weight(true, false), weight(true, true));
        auto [s, c] = packedWave(nb, l, real, at[d], sizes[d], inverse);
        Value iv = complex(nb.create<complex::ImOp>(l, v),
                           nb.create<complex::ReOp>(l, v));
        Value delta = sum(times(s, u), times(c, iv));
        Value diff = sum(a, times(math.cst(-1), z));
        nb.create<linalg::YieldOp>(
            l, sum(times(sum(a, z), u), times(diff, delta)));
      });
  x.value =
      b.create<FFTKernelOp>(loc, op.getResult(0), axes, !inverse, false, true);
  return x;
}

/// A real transform consumes adjacent even/odd pairs. Transform only the
/// packed row, then separate its real sequences by reflection. The dual
/// sums both halves of an arbitrary complex input before the shorter FFT.
/// Centering a row of length 2m translates the bin by m and multiplies
/// by (-1)^k. Other axes remain ordinary, independent complex transforms.
Data packedTransform(OpBuilder &b, Location loc, Value a, Value z, Data x,
                     bool adjoint) {
  auto factor = [&](Value v, bool &back) {
    back = adjoint;
    while (auto op = v.getDefiningOp<AdjointOp>()) {
      back = !back;
      v = op.getInput();
    }
    return v.getDefiningOp();
  };
  bool left, right;
  Operation *first = factor(a, left), *last = factor(z, right);
  const bool dual = isa_and_nonnull<PairsOp>(last);
  auto pairs = dyn_cast_or_null<PairsOp>(dual ? last : first);
  auto fft = dyn_cast_or_null<FFTOp>(dual ? first : last);
  if (!pairs || pairs.getScale() || !fft || !fft->hasAttr("mri.packed_real") ||
      (dual ? !right : left))
    return {};
  const int64_t d = pairs.getType().getDomain().getRank() - 1;
  if (!llvm::is_contained(fft.getAxes(), d))
    return {};
  SmallVector<int64_t> outer;
  for (int64_t axis : fft.getAxes())
    if (axis != d)
      outer.push_back(axis);
  const bool inverse = fft.getInverse() != (dual ? left : right);
  const bool centered = fft.getCentered();
  x = settle(b, loc, x);
  auto transform = [&](ArrayRef<int64_t> axes, bool shift) {
    if (!axes.empty())
      x.value = b.create<FFTKernelOp>(loc, x.value, axes, inverse, shift, true);
  };
  if (dual)
    transform(outer, centered);
  else
    transform({d}, false);
  auto elem = cast<RankedTensorType>(x.value.getType()).getElementType();
  auto real = cast<FloatType>(realTypeOf(elem));
  Value two = b.create<arith::ConstantIndexOp>(loc, 2);
  Value n = getValueOrCreateConstantIndexOp(b, loc, x.sizes[d]);
  Value m = n;
  if (dual)
    m = b.create<arith::DivUIOp>(loc, n, two);
  else
    n = b.create<arith::MulIOp>(loc, m, two);
  x.sizes[d] = dual ? m : n;
  Value init = b.create<tensor::EmptyOp>(loc, x.sizes, elem);
  SmallVector<utils::IteratorType> parallel(d + 1,
                                            utils::IteratorType::parallel);
  auto op = b.create<linalg::GenericOp>(
      loc, TypeRange{init.getType()}, ValueRange{}, ValueRange{init},
      b.getMultiDimIdentityMap(d + 1), parallel,
      [&](OpBuilder &nb, Location l, ValueRange) {
        SmallVector<Value> at;
        for (int64_t i = 0; i <= d; ++i)
          at.push_back(nb.create<linalg::IndexOp>(l, i));
        auto add = [&](Value u, Value v) -> Value {
          return nb.create<arith::AddIOp>(l, u, v);
        };
        auto sub = [&](Value u, Value v) -> Value {
          return nb.create<arith::SubIOp>(l, u, v);
        };
        auto mod = [&](Value u, Value v) -> Value {
          return nb.create<arith::RemUIOp>(l, u, v);
        };
        auto shift = [&](Value i) { return centered ? mod(add(i, m), n) : i; };
        auto flip = [&](Value v, bool conjugate) -> Value {
          Value re = nb.create<complex::ReOp>(l, v),
                im = nb.create<complex::ImOp>(l, v);
          if (!conjugate)
            re = nb.create<arith::NegFOp>(l, re);
          return nb.create<complex::CreateOp>(l, elem, re,
                                              nb.create<arith::NegFOp>(l, im));
        };
        auto sign = [&](Value v, Value k) -> Value {
          if (!centered)
            return v;
          Value zero = nb.create<arith::ConstantIndexOp>(l, 0);
          Value even = nb.create<arith::CmpIOp>(l, arith::CmpIPredicate::eq,
                                                mod(k, two), zero);
          return nb.create<arith::SelectOp>(l, even, v, flip(v, false));
        };
        auto read = [&](Value i) -> Value {
          at[d] = dual ? shift(i) : mod(i, m);
          Value v = nb.create<tensor::ExtractOp>(l, x.value, at);
          return dual ? sign(v, i) : v;
        };
        auto conj = [&](Value v) -> Value { return flip(v, true); };
        const Value k = dual ? at[d] : shift(at[d]);
        Value u = read(k), v = conj(read(mod(sub(n, k), n)));
        if (dual) {
          // Project onto Hermitian spectra even for a non-Hermitian cotangent.
          u = emitSum(nb, l, u, v, elem);
          v = emitSum(nb, l, read(add(k, m)), conj(read(sub(m, k))), elem);
        }
        auto [s,c]=packedWave(nb,l,real,k,m,inverse);
        Value wr = s, wi = c;
        if (dual)
          wr = nb.create<arith::NegFOp>(l, s);
        else
          wi = nb.create<arith::NegFOp>(l, c);
        Value w = nb.create<complex::CreateOp>(l, elem, wr, wi);
        Value delta = emitSum(nb, l, u, flip(v, false), elem);
        Value result = emitSum(nb, l, emitSum(nb, l, u, v, elem),
                               emitProduct(nb, l, w, delta, elem, false), elem);
        Value scale = nb.create<arith::ConstantOp>(
            l, nb.getFloatAttr(real, 0.5 / std::sqrt(2.0)));
        result = emitProduct(nb, l, scale, result, elem, false);
        nb.create<linalg::YieldOp>(l, dual ? result : sign(result, k));
      });
  x.value = op.getResult(0);
  if (dual)
    transform({d}, false);
  else
    transform(outer, centered);
  return x;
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
    if (Data whole = emitEchoes(b, loc, order, x, adjoint))
      return whole;
    if (!adjoint)
      std::reverse(order.begin(), order.end());
    for (size_t i = 0; i < order.size(); ++i) {
      if (i + 5 <= order.size())
        if (Data y = compactFilter(b, loc, ArrayRef<Value>(order).slice(i, 5),
                                   x, adjoint)) {
          x = y;
          i += 4;
          continue;
        }
      if (i + 1 < order.size())
        if (Data y = packedTransform(b, loc, order[i], order[i + 1], x, adjoint)) {
          x = y;
          ++i;
          continue;
        }
      x = emitApply(b, loc, order[i], x, adjoint, assumeEven);
      if (!x)
        return {};
    }
    return x;
  }

  if (auto op = dyn_cast_or_null<MultiplyOp>(def))
    return emitMultiply(b, loc, op, x, adjoint);
  if (auto op = dyn_cast_or_null<RampOp>(def))
    return emitRamp(b, loc, op, x, adjoint);
  if (auto op = dyn_cast_or_null<PadOp>(def); op && !op.getWraps())
    return emitPad(b, loc, op, x, adjoint);
  if (auto op = dyn_cast_or_null<FoldOp>(def))
    return emitFold(b, loc, op, x, adjoint);
  if (auto op = dyn_cast_or_null<StencilOp>(def))
    return emitStencil(b, loc, op, x, adjoint);
  if (auto op = dyn_cast_or_null<GradOp>(def))
    return emitGrad(b, loc, op, x, adjoint);
  if (auto op = dyn_cast_or_null<MixOp>(def))
    return emitMix(b, loc, op, x, adjoint);
  if (auto op = dyn_cast_or_null<RealPartOp>(def))
    return emitRealPart(b, loc, op, x, adjoint);
  if (auto op = dyn_cast_or_null<PairsOp>(def))
    return emitPairs(b, loc, op, x, adjoint);
  if (auto op = dyn_cast_or_null<JointOp>(def))
    return emitJoint(b, loc, op, x, adjoint);
  if (auto op = dyn_cast_or_null<DwtOp>(def))
    return emitDwt(b, loc, op, x, adjoint);
  if (auto op = dyn_cast_or_null<FFTOp>(def))
    return emitFFT(b, loc, op, x, adjoint, assumeEven);

  emitError(loc, "mri.apply: operator is not built from mri ops this pass "
                 "can lower");
  return {};
}

/// mri.expand: a product with one matrix after the other, first axis first.
Value emitExpand(OpBuilder &b, ExpandOp op) {
  Location loc = op.getLoc();
  Value cur = op.getCore();
  auto type = cast<RankedTensorType>(cur.getType());
  Type elem = type.getElementType();
  const unsigned rank = type.getRank(), lead = rank - op.getBy().size();
  for (auto [i, matrix] : llvm::enumerate(op.getBy())) {
    const unsigned axis = lead + i;
    SmallVector<AffineExpr> from, to;
    for (unsigned d = 0; d < rank; ++d) {
      to.push_back(b.getAffineDimExpr(d));
      from.push_back(b.getAffineDimExpr(d == axis ? rank : d));
    }
    SmallVector<AffineMap> maps{
        AffineMap::get(rank + 1, 0, from, b.getContext()),
        AffineMap::get(rank + 1, 0, {b.getAffineDimExpr(axis), b.getAffineDimExpr(rank)},
                       b.getContext()),
        AffineMap::get(rank + 1, 0, to, b.getContext())};
    SmallVector<OpFoldResult> sizes = tensor::getMixedSizes(b, loc, cur);
    sizes[axis] = tensor::getMixedSize(b, loc, matrix, 0);
    Value init = b.create<tensor::EmptyOp>(loc, sizes, elem);
    SmallVector<utils::IteratorType> iterators(rank + 1, utils::IteratorType::parallel);
    iterators[rank] = utils::IteratorType::reduction;
    cur = b.create<linalg::GenericOp>(
               loc, TypeRange{init.getType()}, ValueRange{cur, matrix}, ValueRange{init}, maps,
               iterators,
               [&](OpBuilder &nb, Location l, ValueRange args) {
                 Value term = emitProduct(nb, l, args[1], args[0], elem, false);
                 Value j = nb.create<linalg::IndexOp>(l, rank);
                 nb.create<linalg::YieldOp>(
                     l, emitSum(nb, l, firstOrSum(nb, l, j, args[2], elem), term, elem));
               })
              .getResult(0);
  }
  if (cur.getType() != op.getType())
    cur = b.create<tensor::CastOp>(loc, op.getType(), cur);
  return cur;
}

/// The arrays made place by place: mri.decays, mri.echo_signals, mri.series, mri.weigh,
/// mri.accumulate.
Value emitPlaces(OpBuilder &b, Operation *op) {
  Location loc = op->getLoc();
  auto type = cast<RankedTensorType>(op->getResult(0).getType());
  Type elem = type.getElementType();
  const unsigned rank = type.getRank();
  auto dim = [&](unsigned d) { return b.getAffineDimExpr(d); };
  auto map = [&](unsigned loops, unsigned from, unsigned to) {
    SmallVector<AffineExpr> at;
    for (unsigned d = from; d < to; ++d)
      at.push_back(dim(d));
    return AffineMap::get(loops, 0, at, b.getContext());
  };
  SmallVector<utils::IteratorType> iterators(rank, utils::IteratorType::parallel);
  SmallVector<AffineMap> maps;
  SmallVector<OpFoldResult> sizes;
  SmallVector<Value> inputs;
  std::function<Value(OpBuilder &, Location, ValueRange)> body;

  if (auto decays = dyn_cast<DecaysOp>(op)) {
    inputs = {decays.getA(), decays.getB(), decays.getAfter()};
    maps = {map(rank, 0, 2), map(rank, 0, 2), map(rank, 0, 1)};
    // The rate of every tissue there is; which it is, is known once the axis of the
    // maps is written out, and the others are not read then.
    const std::optional<ArrayRef<int64_t>> slots = decays.getSlots();
    const auto given = cast<RankedTensorType>(decays.getRates().getType());
    const int64_t tissues = slots ? given.getDimSize(0) : 1;
    if (slots && (given.isDynamicDim(0) || int64_t(slots->size()) != type.getDimSize(1))) {
      op->emitError("needs to know how many tissues there are, and one for each map");
      return {};
    }
    for (int64_t k = 0; k < tissues; ++k) {
      SmallVector<AffineExpr> at;
      if (slots)
        at.push_back(b.getAffineConstantExpr(k));
      for (unsigned d = 2; d < rank; ++d)
        at.push_back(dim(d));
      inputs.push_back(decays.getRates());
      maps.push_back(AffineMap::get(rank, 0, at, b.getContext()));
    }
    maps.push_back(map(rank, 0, rank));
    sizes = tensor::getMixedSizes(b, loc, decays.getA());
    llvm::append_range(sizes, ArrayRef(tensor::getMixedSizes(b, loc, decays.getRates()))
                                  .drop_front(slots ? 1 : 0));
    SmallVector<int64_t> of;
    if (slots)
      llvm::append_range(of, *slots);
    body = [=](OpBuilder &nb, Location l, ValueRange a) {
      Math math{nb, l, cast<FloatType>(a[3].getType()), 1};
      Value rate = a[3];
      if (tissues > 1) {
        Value p = nb.create<linalg::IndexOp>(l, 1);
        for (auto [m, k] : llvm::enumerate(of))
          if (k)
            rate = math.select(nb.create<arith::CmpIOp>(l, arith::CmpIPredicate::eq, p,
                                                        math.index(m)),
                               a[3 + k], rate);
      }
      Value decay = math.expAndExpm1(math.neg(math.mul(a[2], rate))).first;
      return emitSum(nb, l, a[0], emitProduct(nb, l, decay, a[1], elem, false), elem);
    };
  } else if (auto echoes = dyn_cast<EchoSignalsOp>(op)) {
    inputs = {echoes.getTimes(), echoes.getRates()};
    maps = {map(rank, 0, 1), map(rank, 1, rank), map(rank, 0, rank)};
    sizes = tensor::getMixedSizes(b, loc, echoes.getTimes());
    llvm::append_range(sizes, tensor::getMixedSizes(b, loc, echoes.getRates()));
    body = [=](OpBuilder &nb, Location l, ValueRange a) {
      Math math{nb, l, cast<FloatType>(a[0].getType()), 1};
      auto part = [&](Value v) { return math.neg(math.mul(a[0], v)); };
      Value left = math.expAndExpm1(part(nb.create<complex::ReOp>(l, a[1]))).first;
      auto [sine, cosine] = math.sincos(part(nb.create<complex::ImOp>(l, a[1])));
      return nb.create<complex::CreateOp>(l, elem, math.mul(left, cosine), math.mul(left, sine))
          .getResult();
    };
  } else if (auto weigh = dyn_cast<WeighOp>(op)) {
    inputs = {weigh.getBy(), weigh.getSeries()};
    SmallVector<AffineExpr> at{dim(0)};
    for (unsigned d = 2; d < rank; ++d)
      at.push_back(dim(d));
    const unsigned axes = cast<RankedTensorType>(inputs[0].getType()).getRank();
    maps = {map(rank, 0, axes), AffineMap::get(rank, 0, at, b.getContext()), map(rank, 0, rank)};
    sizes = tensor::getMixedSizes(b, loc, inputs[1]);
    sizes.insert(sizes.begin() + 1, tensor::getMixedSize(b, loc, inputs[0], 1));
    body = [=](OpBuilder &nb, Location l, ValueRange a) {
      return emitProduct(nb, l, a[0], a[1], elem, false);
    };
  } else if (auto series = dyn_cast<SeriesOp>(op)) {
    inputs = {series.getJac(), series.getMaps()};
    auto jac = cast<RankedTensorType>(inputs[0].getType());
    auto of = cast<RankedTensorType>(inputs[1].getType());
    if (jac.isDynamicDim(1) || of.isDynamicDim(0) || of.getDimSize(0) > jac.getDimSize(1)) {
      op->emitError("needs to know how many maps there are");
      return {};
    }
    SmallVector<AffineExpr> at{dim(0), dim(rank) + jac.getDimSize(1) - of.getDimSize(0)};
    SmallVector<AffineExpr> from{dim(rank)};
    for (unsigned d = 1; d < rank; ++d)
      at.push_back(dim(d)), from.push_back(dim(d));
    maps = {AffineMap::get(rank + 1, 0, at, b.getContext()),
            AffineMap::get(rank + 1, 0, from, b.getContext()), map(rank + 1, 0, rank)};
    iterators.push_back(utils::IteratorType::reduction);
    sizes = tensor::getMixedSizes(b, loc, inputs[1]);
    sizes[0] = tensor::getMixedSize(b, loc, inputs[0], 0);
    body = [=](OpBuilder &nb, Location l, ValueRange a) {
      Value sum = firstOrSum(nb, l, nb.create<linalg::IndexOp>(l, rank), a[2], elem);
      return emitSum(nb, l, sum, emitProduct(nb, l, a[0], a[1], elem, false), elem);
    };
  } else {
    auto more = cast<AccumulateOp>(op);
    inputs = {more.getInput(), more.getGiven()};
    maps.assign(3, map(rank, 0, rank));
    sizes = tensor::getMixedSizes(b, loc, inputs[0]);
    body = [=, factor = more.getFactor()](OpBuilder &nb, Location l, ValueRange a) {
      return emitSum(nb, l, a[1], emitProduct(nb, l, factor, a[0], elem, false), elem);
    };
  }
  refine(b, sizes, type);
  Value init = b.create<tensor::EmptyOp>(loc, sizes, elem);
  Value made = b.create<linalg::GenericOp>(loc, TypeRange{init.getType()}, inputs, ValueRange{init},
                                           maps, iterators,
                                           [&](OpBuilder &nb, Location l, ValueRange a) {
                                             nb.create<linalg::YieldOp>(l, body(nb, l, a));
                                           })
                   .getResult(0);
  return made.getType() == type ? made : b.create<tensor::CastOp>(loc, type, made).getResult();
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

  Option<bool> splitSums{
      *this, "split-sums",
      llvm::cl::desc("Leave sums over a grid as reductions, for a card to split"),
      llvm::cl::init(false)};
  Option<bool> waveletsInPlace{
      *this, "wavelets-in-place",
      llvm::cl::desc("Wavelet steps stay kernels on a buffer, for "
                     "mri-lower-wavelet"),
      llvm::cl::init(false)};

  StringRef getArgument() const final { return "mri-lower-to-linalg"; }
  StringRef getDescription() const final {
    return "Lower mri.apply to linalg operations and mri kernels";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<linalg::LinalgDialect, tensor::TensorDialect,
                    arith::ArithDialect, complex::ComplexDialect,
                    math::MathDialect, scf::SCFDialect>();
  }

  void runOnOperation() override {
    SmallVector<ApplyOp> applies;
    getOperation().walk([&](ApplyOp op) { applies.push_back(op); });
    if (splitSums)
      getOperation().walk([&](StencilOp op) { op->setAttr(SPLIT, UnitAttr::get(&getContext())); });
    if (waveletsInPlace)
      getOperation().walk([](DwtOp op) {
        op->setAttr(IN_PLACE, UnitAttr::get(op.getContext()));
      });

    for (ApplyOp apply : applies) {
      OpBuilder b(apply);
      Location loc = apply.getLoc();
      Data input(apply.getInput(),
                 tensor::getMixedSizes(b, loc, apply.getInput()));
      Data result = emitApply(b, loc, apply.getOp(), input, false, assumeEven);
      if (!result)
        return signalPassFailure();
      result = settle(b, loc, result);
      Value value = result.value;
      if (value.getType() != apply.getType())
        value = b.create<tensor::CastOp>(loc, apply.getType(), value);
      apply.getResult().replaceAllUsesWith(value);
      apply.erase();
    }

    // Weights that are made of smaller arrays, all of them at once here; one
    // array for the product and its adjoint.
    SmallVector<ExpandOp> expands;
    getOperation().walk([&](ExpandOp op) { expands.push_back(op); });
    SmallVector<std::pair<ExpandOp, Value>> made;
    for (ExpandOp op : expands) {
      Value known;
      for (auto &[other, value] : made)
        if (other->getBlock() == op->getBlock() &&
            llvm::equal(other->getOperands(), op->getOperands()))
          known = value;
      if (!known) {
        OpBuilder b(op);
        known = emitExpand(b, op);
        made.emplace_back(op, known);
      }
      op.getResult().replaceAllUsesWith(known);
    }

    SmallVector<Operation *> places;
    getOperation().walk([&](Operation *op) {
      if (isa<DecaysOp, EchoSignalsOp, SeriesOp, WeighOp, AccumulateOp>(op))
        places.push_back(op);
    });
    for (Operation *op : places) {
      OpBuilder b(op);
      Value made = emitPlaces(b, op);
      if (!made)
        return signalPassFailure();
      op->getResult(0).replaceAllUsesWith(made);
    }

    // The operator description has served its purpose; drop what is unused.
    bool erased = true;
    while (erased) {
      erased = false;
      SmallVector<Operation *> dead;
      getOperation().walk([&](Operation *op) {
        if (isa<MRIDialect>(op->getDialect()) && !isa<FFTKernelOp, EPGOp>(op) &&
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
