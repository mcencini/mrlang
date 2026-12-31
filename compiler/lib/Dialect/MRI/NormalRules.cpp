//===- NormalRules.cpp - rewriting products of operators ------------------===//
//
// Compiled twice: into mrlang-opt, and into the library that rewrites the
// products a user writes (lib/Rewriter), which holds no code generation.
//
// The rules are those src/mrlang/_linop.py had (`_simplified`, `_inverts`,
// `_coil_energy`, `_subspace_kernel`); the packed matrix a sample is
// bartorch's `upper_triag` (src/csrc/substitute/nufft_finufft.c).
//
//===----------------------------------------------------------------------===//

#include "mrlang/Dialect/MRI/MRIDialect.h"
#include "mrlang/Dialect/MRI/MRIOps.h"
#include "mrlang/Dialect/MRI/Rules.h"
#include "mrlang/Dialect/MRI/Slab.h"

#include "mlir/IR/Builders.h"

#include <complex>
#include <optional>

using namespace mlir;
using namespace mrlang::mri;

namespace {

int64_t rankIn(Value v) {
  return cast<LinopType>(v.getType()).getDomain().getRank();
}
int64_t rankOut(Value v) {
  return cast<LinopType>(v.getType()).getCodomain().getRank();
}

/// The sizes of pointwise weights as they lie on the data, without the last one of
/// complex numbers stored as pairs.
ArrayRef<int64_t> sizesOf(MultiplyOp op) {
  auto type = cast<RankedTensorType>(op.getWeights().getType());
  return type.getShape().drop_back(op.getPairs() ? 1 : 0);
}

/// The same operator, whether it is one op or was written twice.
bool sameOperator(Value a, Value b) {
  if (a == b)
    return true;
  auto s = a.getDefiningOp<AdjointOp>(), t = b.getDefiningOp<AdjointOp>();
  if (s && t)
    return sameOperator(s.getInput(), t.getInput());
  auto p = a.getDefiningOp<ComposeOp>(), q = b.getDefiningOp<ComposeOp>();
  if (p && q)
    return p.getFactors().size() == q.getFactors().size() &&
           llvm::all_of_zip(p.getFactors(), q.getFactors(), sameOperator);
  Operation *x = a.getDefiningOp(), *y = b.getDefiningOp();
  return x && y &&
         OperationEquivalence::isEquivalentTo(
             x, y, OperationEquivalence::IgnoreLocations);
}

/// `left` is the adjoint of `right`.
bool isAdjointOf(Value left, Value right) {
  if (auto other = left.getDefiningOp<OpaqueOp>())
    return other.getHermitian() && sameOperator(left, right);
  if (auto real = left.getDefiningOp<RealPartOp>())
    return !real.getScale() && sameOperator(left, right);
  auto adjoint = left.getDefiningOp<AdjointOp>();
  return adjoint && sameOperator(adjoint.getInput(), right);
}

/// A rule over `width` neighbouring factors of a product.
struct RunRule : OpRewritePattern<ComposeOp> {
  unsigned width;
  RunRule(MLIRContext *context, unsigned width)
      : OpRewritePattern(context), width(width) {}

  /// What the run becomes, or failure.  Nothing in `out`: the identity.
  virtual LogicalResult replace(OpBuilder &b, ValueRange run,
                                SmallVectorImpl<Value> &out) const = 0;

  LogicalResult matchAndRewrite(ComposeOp op,
                                PatternRewriter &rewriter) const override {
    OperandRange factors = op.getFactors();
    for (unsigned i = 0; i + width <= factors.size(); ++i) {
      SmallVector<Value> made;
      if (failed(replace(rewriter, factors.slice(i, width), made)))
        continue;
      SmallVector<Value> all(factors.begin(), factors.begin() + i);
      all.append(made);
      all.append(factors.begin() + i + width, factors.end());
      if (all.empty()) // a product has a factor: the number one
        all.push_back(rewriter.create<ScaleOp>(op.getLoc(), op.getType(),
                                               APFloat(1.0), APFloat(0.0)));
      rewriter.replaceOpWithNewOp<ComposeOp>(op, all);
      return success();
    }
    return failure();
  }
};

/// A unitary transform next to its adjoint, a rearrangement and its reverse.
struct CancelInverses : RunRule {
  CancelInverses(MLIRContext *context) : RunRule(context, 2) {}

  /// Whether `a^H a` (or with `turned` `a a^H`) is the identity.
  static bool undone(Value a, bool turned) {
    if (a.getDefiningOp<FFTOp>())
      return true;
    auto other = a.getDefiningOp<OpaqueOp>();
    return other && (turned ? other.getCoisometry() : other.getIsometry());
  }
  LogicalResult replace(OpBuilder &, ValueRange run,
                        SmallVectorImpl<Value> &) const override {
    return success((isAdjointOf(run[0], run[1]) && undone(run[1], false)) ||
                   (isAdjointOf(run[1], run[0]) && undone(run[0], true)));
  }
};

/// `C^H C` of coil maps: a multiplication by their energy.  Weights that are known to
/// be alike along an axis the maps make are added up as often as it is long, which the
/// energy of them does not say.
struct CoilEnergy : RunRule {
  CoilEnergy(MLIRContext *context) : RunRule(context, 2) {}
  LogicalResult replace(OpBuilder &b, ValueRange run,
                        SmallVectorImpl<Value> &out) const override {
    auto coils = run[1].getDefiningOp<MultiplyOp>();
    if (!coils || coils.getEach() || !isAdjointOf(run[0], run[1]) ||
        rankIn(run[1]) >= rankOut(run[1]))
      return failure();
    ArrayRef<int64_t> maps = sizesOf(coils), made = coils.getType().getCodomain().getShape();
    if (maps.size() != made.size())
      return failure();
    for (int64_t axis = 0; axis < rankOut(run[1]) - rankIn(run[1]); ++axis)
      if (maps[axis] == 1 && made[axis] != 1)
        return failure();
    RankedTensorType image = coils.getType().getDomain();
    auto type = RankedTensorType::get(image.getShape(), b.getF32Type());
    Value energy = b.create<EnergyOp>(coils.getLoc(), type, coils.getWeights(),
                                      coils.getPairsAttr());
    out.push_back(b.create<MultiplyOp>(
        coils.getLoc(), LinopType::get(b.getContext(), image, image), energy,
        UnitAttr()));
    return success();
  }
};

/// Fixed weights around others, `S^H D S` of a pattern S and of weights between the
/// encoding and its adjoint: one weight, and so are complex ones beside their adjoint,
/// `D^H D`, which is real.  `varies`, on what is known not to change, has a bit for each
/// axis the weights vary along; the product is not to be larger than the largest of them,
/// but where they are `roomy`: small beside the image.  A real pattern beside itself
/// stays between transforms, as the kernels read one array for both.
struct WeightsAround : OpRewritePattern<ComposeOp> {
  using OpRewritePattern::OpRewritePattern;

  static MultiplyOp fixed(Value f) {
    if (auto adjoint = f.getDefiningOp<AdjointOp>())
      f = adjoint.getInput();
    auto op = f.getDefiningOp<MultiplyOp>();
    // `mri.times` has no form for pairs.
    return op && op->hasAttr("varies") && !op.getPairs() ? op : MultiplyOp();
  }
  static bool isComplex(Value f) {
    auto weights = cast<RankedTensorType>(fixed(f).getWeights().getType());
    return isa<ComplexType>(weights.getElementType());
  }
  static bool areAdjoint(Value a, Value b) { return isAdjointOf(a, b) || isAdjointOf(b, a); }
  static OpaqueOp opaque(Value f) {
    if (auto adjoint = f.getDefiningOp<AdjointOp>())
      f = adjoint.getInput();
    return f.getDefiningOp<OpaqueOp>();
  }

  LogicalResult matchAndRewrite(ComposeOp op,
                                PatternRewriter &rewriter) const override {
    OperandRange factors = op.getFactors();
    for (size_t i = 0; i < factors.size(); ++i) {
      size_t end = i;
      while (end < factors.size() && fixed(factors[end]))
        ++end;
      // The longest first: weights around weights around a pattern.
      for (; end >= i + 2; --end) {
        const auto run = factors.slice(i, end - i);
        if (!areAdjoint(run.front(), run.back()))
          continue;
        const bool behind = i > 0 && end < factors.size() && opaque(factors[end]) &&
                            areAdjoint(factors[i - 1], factors[end]);
        if (run.size() == 2 && !isComplex(run[0]) && !behind)
          continue;
        SmallVector<Value> weights;
        SmallVector<bool> adjoint;
        int64_t all = 0, most = 0;
        bool roomy = true;
        for (Value f : run) {
          MultiplyOp one = fixed(f);
          const int64_t varies = one->getAttrOfType<IntegerAttr>("varies").getInt();
          all |= varies;
          most = llvm::popcount(uint64_t(varies)) > llvm::popcount(uint64_t(most)) ? varies : most;
          roomy &= one->hasAttr("roomy");
          weights.push_back(one.getWeights());
          adjoint.push_back(bool(f.getDefiningOp<AdjointOp>()));
        }
        if (all != most && !roomy)
          continue;
        // Pairs from the outside in are real, whatever they are.
        auto inner = run;
        while (inner.size() > 1 && areAdjoint(inner.front(), inner.back()))
          inner = inner.drop_front().drop_back();
        RankedTensorType space = fixed(run[0]).getType().getDomain();
        Type element = rewriter.getF32Type();
        if (llvm::any_of(inner, isComplex))
          element = ComplexType::get(element);
        Value made = rewriter.create<TimesOp>(
            op.getLoc(), RankedTensorType::get(space.getShape(), element), weights,
            rewriter.getDenseBoolArrayAttr(adjoint));
        SmallVector<Value> left(factors.begin(), factors.begin() + i);
        left.push_back(rewriter.create<MultiplyOp>(
            run[0].getLoc(), LinopType::get(op.getContext(), space, space), made, UnitAttr()));
        left.append(factors.begin() + end, factors.end());
        rewriter.replaceOpWithNewOp<ComposeOp>(op, left);
        return success();
      }
    }
    return failure();
  }
};

/// `R^H W R -> carried(R, W)`: weights behind a rearrangement are weights before it, and
/// those of samples read off a grid are a function on that grid.  `carried` on the
/// weights is the name of the operator beside them that can take them.
struct CarryWeights : RunRule {
  CarryWeights(MLIRContext *context) : RunRule(context, 3) {}

  LogicalResult replace(OpBuilder &b, ValueRange run,
                        SmallVectorImpl<Value> &out) const override {
    auto W = run[1].getDefiningOp<MultiplyOp>();
    auto by = W ? W->getAttrOfType<IntegerAttr>("carried") : IntegerAttr();
    OpaqueOp R = WeightsAround::opaque(run[2]);
    if (!by || !R || R.getIdAttr().getInt() != by.getInt() ||
        !WeightsAround::areAdjoint(run[0], run[2]))
      return failure();
    RankedTensorType space = cast<LinopType>(run[2].getType()).getDomain();
    out.push_back(b.create<CarriedOp>(
        W.getLoc(), LinopType::get(b.getContext(), space, space), run[2], run[1]));
    return success();
  }
};

/// The number an operator is, if it is one.
std::optional<std::complex<double>> numberOf(Value f) {
  if (auto scale = f.getDefiningOp<ScaleOp>())
    return std::complex<double>(scale.getRe().convertToDouble(),
                                scale.getIm().convertToDouble());
  return std::nullopt;
}

/// Whether nothing comes out of this operator.
bool isZero(Value f) {
  if (auto product = f.getDefiningOp<ComposeOp>())
    return llvm::any_of(product.getFactors(), isZero);
  return f.getDefiningOp<ZeroOp>() || numberOf(f) == 0.0;
}

/// `A 0 B -> 0`.
struct ZeroProduct : OpRewritePattern<ComposeOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ComposeOp op,
                                PatternRewriter &rewriter) const override {
    if (!isZero(op))
      return failure();
    rewriter.replaceOpWithNewOp<ZeroOp>(op, op.getType());
    return success();
  }
};

/// The terms of a sum with their numbers.
struct Terms {
  SmallVector<Value> of;
  SmallVector<double> re, im;

  void add(std::complex<double> z, Value term) {
    of.push_back(term);
    re.push_back(z.real());
    im.push_back(z.imag());
  }
  void replace(SumOp op, bool apart, PatternRewriter &rewriter) const {
    if (of.empty())
      rewriter.replaceOpWithNewOp<ZeroOp>(op, op.getType());
    else
      rewriter.replaceOpWithNewOp<SumOp>(op, op.getType(), of, re, im, apart);
  }
};

/// `a (b A + c B) + d C -> ab A + ac B + d C`, and without the terms that are
/// zero.  Blocks laid out along an axis take the number of a sum they are alone
/// in.
struct OpenSums : OpRewritePattern<SumOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(SumOp op,
                                PatternRewriter &rewriter) const override {
    if (op.getApart())
      return failure();
    Terms all;
    bool changed = false, apart = false;
    for (auto [term, re, im] :
         llvm::zip_equal(op.getTerms(), op.getRe(), op.getIm())) {
      std::complex<double> z(re, im);
      if (z == 0.0 || isZero(term)) {
        changed = true;
        continue;
      }
      auto inner = term.getDefiningOp<SumOp>();
      if (!inner || (inner.getApart() && op.getTerms().size() > 1)) {
        all.add(z, term);
        continue;
      }
      changed = true;
      apart = inner.getApart();
      for (auto [t, a, b] :
           llvm::zip_equal(inner.getTerms(), inner.getRe(), inner.getIm()))
        all.add(z * std::complex<double>(a, b), t);
    }
    if (!changed)
      return failure();
    all.replace(op, apart, rewriter);
    return success();
  }
};

/// `a A + b (c A) -> (a + bc) A`: a term's own number joins the one it has in
/// the sum, equal terms are one, and what is left with nothing goes.
struct GatherTerms : OpRewritePattern<SumOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(SumOp op,
                                PatternRewriter &rewriter) const override {
    if (op.getApart())
      return failure();
    struct Term {
      std::complex<double> times;
      Value of;
      SmallVector<Value> factors; // none: the identity
    };
    SmallVector<Term> known;
    bool changed = false;
    for (auto [term, re, im] :
         llvm::zip_equal(op.getTerms(), op.getRe(), op.getIm())) {
      std::complex<double> z(re, im);
      Value of = term;
      SmallVector<Value> factors{term};
      if (auto product = term.getDefiningOp<ComposeOp>())
        factors.assign(product.getFactors().begin(),
                       product.getFactors().end());
      if (auto own = numberOf(factors.front())) {
        factors.erase(factors.begin());
        if (*own != 1.0 || !factors.empty()) {
          z *= *own;
          if (factors.empty())
            of = rewriter.create<ScaleOp>(term.getLoc(), term.getType(),
                                          APFloat(1.0), APFloat(0.0));
          else
            of = rewriter.create<ComposeOp>(term.getLoc(), term.getType(),
                                            factors);
          changed = true;
        }
      }
      auto *at = llvm::find_if(known, [&](Term &have) {
        return have.factors.size() == factors.size() &&
               llvm::all_of_zip(have.factors, factors, sameOperator);
      });
      if (at == known.end()) {
        known.push_back({z, of, factors});
      } else {
        at->times += z;
        changed = true;
      }
    }
    Terms all;
    for (Term &term : known)
      if (term.times != 0.0)
        all.add(term.times, term.of);
    if (!changed && all.of.size() == known.size())
      return failure();
    all.replace(op, false, rewriter);
    return success();
  }
};

/// `a L W R + b L V R -> L (a W + b V) R` with real weights W and V: several samplings
/// of one image by the same coils are one encoding with one function.  The weights
/// are what somebody marked so (`weights`, a name for their form); a run of pointwise
/// ones is one, and none is the identity.  Not where nothing is left on either side.
struct ShareEnds : OpRewritePattern<SumOp> {
  using OpRewritePattern::OpRewritePattern;

  static int64_t formOf(Value f) {
    if (auto adjoint = f.getDefiningOp<AdjointOp>())
      f = adjoint.getInput();
    auto form = f.getDefiningOp()->getAttrOfType<IntegerAttr>("weights");
    return form ? form.getInt() : -1;
  }

  /// Whether the weights between the ends can be added to others: 0 is the form
  /// of pointwise ones.
  static bool canAdd(ArrayRef<Value> between, std::optional<int64_t> &form) {
    if (between.size() != 1 &&
        !llvm::all_of(between, [](Value f) { return formOf(f) == 0; }))
      return false;
    const int64_t own = between.empty() ? 0 : formOf(between.front());
    if (own < 0 || (form && *form != own))
      return false;
    form = own;
    return true;
  }

  LogicalResult matchAndRewrite(SumOp op,
                                PatternRewriter &rewriter) const override {
    if (op.getApart() || op.getTerms().size() < 2)
      return failure();
    struct Group {
      SmallVector<unsigned> of; // places in the sum
      size_t before = 0, after = 0;
    };
    SmallVector<SmallVector<Value>> factors;
    for (Value term : op.getTerms()) {
      auto product = term.getDefiningOp<ComposeOp>();
      if (!product)
        return failure();
      factors.emplace_back(product.getFactors());
    }
    auto between = [&](unsigned term, const Group &g) {
      ArrayRef<Value> all = factors[term];
      return all.drop_front(g.before).drop_back(g.after);
    };
    SmallVector<Group> groups;
    for (unsigned t = 0; t < factors.size(); ++t) {
      auto joins = [&](Group &g) {
        ArrayRef<Value> mine = factors[t], first = factors[g.of.front()];
        if (op.getIm()[t] != 0 || op.getIm()[g.of.front()] != 0)
          return false;
        const bool alone = g.of.size() == 1;
        const size_t most = std::min(mine.size(), first.size());
        Group with = g;
        with.before = with.after = 0;
        while (with.before < (alone ? most : g.before) &&
               with.before < most &&
               sameOperator(mine[with.before], first[with.before]))
          ++with.before;
        while (with.after < (alone ? most : g.after) &&
               with.before + with.after < most &&
               sameOperator(mine[mine.size() - 1 - with.after],
                            first[first.size() - 1 - with.after]))
          ++with.after;
        if (with.before + with.after == 0)
          return false;
        with.of.push_back(t);
        std::optional<int64_t> form;
        if (!llvm::all_of(with.of, [&](unsigned k) {
              return canAdd(between(k, with), form);
            }))
          return false;
        g = with;
        return true;
      };
      if (llvm::none_of(groups, joins))
        groups.push_back({{t}});
    }
    if (groups.size() == factors.size())
      return failure();
    Terms all;
    for (const Group &g : groups) {
      const unsigned first = g.of.front();
      Value term = op.getTerms()[first];
      if (g.of.size() == 1) {
        all.add({op.getRe()[first], op.getIm()[first]}, term);
        continue;
      }
      // The sum's terms have the places of the products they are from.
      Terms weights;
      const int64_t at = g.before;
      Type inside;
      for (unsigned k : g.of)
        if (!between(k, g).empty())
          inside = between(k, g).front().getType();
      for (unsigned k : g.of) {
        Location loc = op.getTerms()[k].getLoc();
        SmallVector<Value> own(between(k, g));
        if (own.empty())
          own.push_back(rewriter.create<ScaleOp>(loc, inside, APFloat(1.0),
                                                 APFloat(0.0)));
        const int64_t count = between(k, g).size();
        auto product = rewriter.create<ComposeOp>(loc, inside, own);
        product->setAttr("run", rewriter.getDenseI64ArrayAttr({at, count}));
        weights.add({op.getRe()[k], op.getIm()[k]}, product);
      }
      ArrayRef<Value> ends = factors[first];
      SmallVector<Value> joined(ends.take_front(g.before));
      joined.push_back(rewriter.create<SumOp>(term.getLoc(), inside, weights.of,
                                              weights.re, weights.im, false));
      llvm::append_range(joined, ends.take_back(g.after));
      all.add(1.0, rewriter.create<ComposeOp>(term.getLoc(), term.getType(),
                                              joined));
    }
    all.replace(op, false, rewriter);
    return success();
  }
};

/// Numbers next to each other are one, and one is none.  A real number goes to
/// the front of the product.  A complex one stays where it is until it meets
/// its conjugate or the front: the Jacobian of a model with real parameters
/// does not commute with it.
struct GatherNumbers : OpRewritePattern<ComposeOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ComposeOp op,
                                PatternRewriter &rewriter) const override {
    OperandRange factors = op.getFactors();
    auto written = [&](std::complex<double> z, Type type, Value was) -> Value {
      if (was && numberOf(was) == z)
        return was;
      return rewriter.create<ScaleOp>(op.getLoc(), type, APFloat(z.real()),
                                      APFloat(z.imag()));
    };
    std::complex<double> front = 1.0;
    SmallVector<Value> all;
    for (unsigned i = 0; i < factors.size(); ++i) {
      Value first = factors[i];
      std::optional<std::complex<double>> z = numberOf(first);
      if (!z) {
        all.push_back(first);
        continue;
      }
      while (i + 1 < factors.size() && numberOf(factors[i + 1]))
        *z *= *numberOf(factors[++i]);
      if (all.empty() || z->imag() == 0)
        front *= *z;
      else
        all.push_back(written(*z, first.getType(), first));
    }
    if (front != 1.0 || all.empty()) {
      RankedTensorType space = cast<LinopType>(op.getType()).getCodomain();
      Type type = LinopType::get(op.getContext(), space, space);
      all.insert(all.begin(), written(front, type, factors.front()));
    }
    if (llvm::equal(all, factors))
      return failure();
    rewriter.replaceOpWithNewOp<ComposeOp>(op, all);
    return success();
  }
};

/// `B^H M^H M B`, a mask over (frames, samples) and a basis along the frames:
/// one matrix a sample, on the coefficients.  The frames never appear.
/// With `once`, `B^H W B` with one real weight that stays as it is.
struct SubspaceGram : RunRule {
  bool once;
  SubspaceGram(MLIRContext *context, bool once)
      : RunRule(context, once ? 3 : 4), once(once) {}
  LogicalResult replace(OpBuilder &b, ValueRange run,
                        SmallVectorImpl<Value> &out) const override {
    const Value M = run[width - 2], B = run.back();
    auto mask = M.getDefiningOp<MultiplyOp>();
    auto basis = B.getDefiningOp<MixOp>();
    if (!mask || !basis || mask.getPairs() || basis.getPacked() ||
        !isAdjointOf(run[0], B) || rankIn(M) != rankOut(M))
      return failure();
    if (once ? !mask->hasAttr("varies") || WeightsAround::isComplex(M) ||
                   !isa<BlockArgument>(mask.getWeights())
             : !isAdjointOf(run[1], M))
      return failure();
    auto along = cast<RankedTensorType>(basis.getWeights().getType());
    auto pattern = cast<RankedTensorType>(mask.getWeights().getType());
    int64_t rest = rankOut(B) - static_cast<int64_t>(basis.getAxis());
    // The mask may not vary along the axes before the frames.  The basis may
    // along the samples (segments along a readout, sets with a phase each) while it
    // has fewer coefficients than make the packed matrix the more to compute.
    if (along.getRank() < 2 || along.getRank() > rest + 1 ||
        (along.getRank() > 2 && !basis->hasAttr("few")) ||
        pattern.getRank() > rest)
      return failure();
    RankedTensorType space = basis.getType().getDomain();
    SmallVector<int64_t> shape(rest, ShapedType::kDynamic);
    Value weights = b.create<GramOp>(
        basis.getLoc(), RankedTensorType::get(shape, along.getElementType()),
        mask.getWeights(), basis.getWeights(), once ? b.getUnitAttr() : UnitAttr());
    out.push_back(b.create<MixOp>(
        basis.getLoc(), LinopType::get(b.getContext(), space, space), weights,
        Value(), basis.getAxisAttr(), b.getBoolAttr(true)));
    return success();
  }
};

/// `N^H N` of samples off the grid: a convolution, on the grid the planner
/// chose.  An axis taken by parity is transformed at the image's own length,
/// under a linear phase; one whose samples are on the grid is as it is; the
/// others are zero-filled.  All of the schedules are this one product:
/// BART's and bartorch's frequency sets are every axis by parity (linear
/// phases, src/noncart/nufft.c; coset_normal,
/// src/csrc/substitute/nufft_finufft.c), its pairs two of three (paired.cu),
/// the zero-filled and the doubled grid none (octet.cu).
struct NufftNormal : RunRule {
  NufftNormal(MLIRContext *context) : RunRule(context, 2) {}
  LogicalResult replace(OpBuilder &b, ValueRange run,
                        SmallVectorImpl<Value> &out) const override {
    auto nufft = run[1].getDefiningOp<NufftOp>();
    if (!nufft || nufft.getSizes().empty() || !nufft.getAlong().empty() ||
        !isAdjointOf(run[0], run[1]))
      return failure();
    Location loc = nufft.getLoc();
    RankedTensorType image = nufft.getType().getDomain();
    auto type = LinopType::get(b.getContext(), image, image);
    ArrayRef<int64_t> axes = nufft.getAxes(), parity = nufft.getParity(),
                      periodic = nufft.getPeriodic();
    const bool centered = nufft.getCentered();

    SmallVector<Value> right; // in the order of the product
    right.push_back(
        b.create<FFTOp>(loc, type, axes, centered, /*inverse=*/false));
    // One form of kernel for all units and cases: in the corner the pad stays
    // where nothing grows, centered a phase stays on an axis that has none.
    if (!centered || parity.size() + periodic.size() < axes.size())
      right.push_back(b.create<PadOp>(loc, type, nufft.getSizes(), !centered));
    if (!parity.empty())
      for (int64_t axis : centered ? axes : parity)
        right.push_back(b.create<PhaseOp>(loc, type, axis));

    const int64_t rank = image.getRank(), grid = axes.size();
    const bool basis = nufft.getBasis();
    Value weights = b.create<TransferOp>(
        loc,
        RankedTensorType::get(
            SmallVector<int64_t>(grid + basis, ShapedType::kDynamic),
            b.getF32Type()),
        nufft.getSamples(), basis);
    Value middle =
        basis ? b.create<MixOp>(loc, type, weights, Value(),
                                b.getI64IntegerAttr(rank - grid - 1),
                                b.getBoolAttr(true))
                    .getResult()
              : b.create<MultiplyOp>(loc, type, weights, false)
                    .getResult();
    for (Value f : llvm::reverse(right))
      out.push_back(b.create<AdjointOp>(loc, f));
    out.push_back(middle);
    out.append(right);
    if (parity.empty())
      return success();
    Value unit = b.create<ComposeOp>(loc, out);
    out.assign(1, b.create<UnitsOp>(loc, type, unit, parity, /*maps=*/true,
                                    /*matrix=*/false, /*filled=*/false,
                                    /*apart=*/false));
    return success();
  }
};

/// A matrix for every voxel, such as the Jacobian of a signal model.
bool isVoxelwise(Value v) {
  auto mix = v.getDefiningOp<MixOp>();
  return mix && !mix.getPacked() && mix.getAxis() == 0 &&
         cast<RankedTensorType>(mix.getWeights().getType()).getRank() ==
             rankIn(v) + 1;
}

/// A matrix along the first axis with values of its own over the image: the coil
/// images of several sets of maps.  Axes in between, such as coefficients, share it.
bool isAcrossSets(Value v) {
  auto mix = v.getDefiningOp<MixOp>();
  return mix && !mix.getPacked() && mix.getAxis() == 0 &&
         cast<RankedTensorType>(mix.getWeights().getType()).getRank() > 2;
}

/// `B^H (sum_u T_u) B` as `sum_u B^H T_u B`, for coil maps, so that a unit is
/// one kernel from image to image and no bank of coil images is kept between
/// units (bartorch fused_coset, src/csrc/substitute/nufft_finufft.c), and
/// then for a matrix for every voxel, with the real part before it.  Such a
/// matrix goes in as maps do where it makes the coil images themselves, from
/// several sets of maps (soft SENSE).
struct IntoUnits : OpRewritePattern<ComposeOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ComposeOp op,
                                PatternRewriter &rewriter) const override {
    OperandRange factors = op.getFactors();
    for (size_t i = 1; i + 1 < factors.size(); ++i) {
      auto units = factors[i].getDefiningOp<UnitsOp>();
      if (!units || !isAdjointOf(factors[i - 1], factors[i + 1]))
        continue;
      Value inner = factors[i + 1];
      const bool maps = units.getMaps() && inner.getDefiningOp<MultiplyOp>() &&
                        rankIn(inner) < rankOut(inner);
      const bool sets =
          units.getMaps() && units.getApart() && isAcrossSets(inner);
      const bool matrix =
          units.getMatrix() && units.getFilled() && isVoxelwise(inner);
      if (!maps && !sets && !matrix)
        continue;
      size_t taken = 1;
      if (matrix && i > 1 && i + 2 < factors.size() &&
          factors[i + 2].getDefiningOp<RealPartOp>() &&
          isRealPart(factors[i - 2]) &&
          isAdjointOf(factors[i - 2], factors[i + 2]))
        taken = 2;
      SmallVector<Value> body(factors.slice(i - taken, taken));
      body.push_back(units.getBody());
      llvm::append_range(body, factors.slice(i + 1, taken));
      Value unit = rewriter.create<ComposeOp>(units.getLoc(), body);
      SmallVector<Value> all(factors.begin(), factors.begin() + (i - taken));
      all.push_back(rewriter.create<UnitsOp>(
          units.getLoc(), unit.getType(), unit, units.getParity(),
          units.getMaps(), units.getMatrix() && !sets, /*filled=*/true,
          /*apart=*/false));
      all.append(factors.begin() + (i + taken + 1), factors.end());
      rewriter.replaceOpWithNewOp<ComposeOp>(op, all);
      return success();
    }
    return failure();
  }

  static bool isRealPart(Value v) {
    if (auto adjoint = v.getDefiningOp<AdjointOp>())
      v = adjoint.getInput();
    return v.getDefiningOp<RealPartOp>() != nullptr;
  }
};

/// `A^H A -> N` for an operator that has a normal of its own.
struct OwnNormal : RunRule {
  OwnNormal(MLIRContext *context) : RunRule(context, 2) {}

  static bool has(Value a, bool turned) {
    auto op = a.getDefiningOp<OpaqueOp>();
    return op && (turned ? op.getConormal() : op.getNormal());
  }
  LogicalResult replace(OpBuilder &b, ValueRange run,
                        SmallVectorImpl<Value> &out) const override {
    if (!(isAdjointOf(run[0], run[1]) && has(run[1], false)) &&
        !(isAdjointOf(run[1], run[0]) && has(run[0], true)))
      return failure();
    RankedTensorType space = cast<LinopType>(run[1].getType()).getDomain();
    out.push_back(b.create<NormalOp>(
        run[1].getLoc(), LinopType::get(b.getContext(), space, space), run[1]));
    return success();
  }
};

/// `F^H D F -> G^H D G` for pointwise `D`, `G` without the axes of `F` that no
/// `D` varies along: there the two transforms cancel.  bartorch's Cartesian
/// normal does this for the readout (`varying` in src/csrc/ops/grid.c).  The
/// weights say it by a size of one.  Only where 1 to 3 neighbouring axes are
/// left, the first of `F` among them: those have kernels.
struct AlikeAlongAxes : OpRewritePattern<ComposeOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ComposeOp op,
                                PatternRewriter &rewriter) const override {
    SmallVector<Value> all(op.getFactors());
    for (size_t j = 2; j < all.size(); ++j) {
      auto transform = all[j].getDefiningOp<FFTOp>();
      if (!transform)
        continue;
      SmallVector<int64_t> keep(transform.getAxes());
      llvm::SmallDenseSet<int64_t> varies;
      size_t i = j;
      while (i > 0) {
        Value f = all[i - 1];
        if (auto adjoint = f.getDefiningOp<AdjointOp>())
          f = adjoint.getInput();
        auto weights = f.getDefiningOp<MultiplyOp>();
        if (!weights || rankIn(f) != rankOut(f))
          break;
        ArrayRef<int64_t> sizes = sizesOf(weights);
        const int64_t lead = rankOut(f) - static_cast<int64_t>(sizes.size());
        for (int64_t axis : transform.getAxes())
          if (axis >= lead && sizes[axis - lead] != 1)
            varies.insert(axis);
        --i;
      }
      llvm::erase_if(keep, [&](int64_t axis) { return !varies.contains(axis); });
      if (i == j || i == 0 || !isAdjointOf(all[i - 1], all[j]) ||
          keep.size() == transform.getAxes().size() || keep.empty() ||
          keep.front() != transform.getAxes().front() ||
          keep.back() - keep.front() + 1 != static_cast<int64_t>(keep.size()))
        continue;
      // One transform with that of a convolution behind it (OneConvolution).
      auto behind = j + 1 < all.size() ? all[j + 1].getDefiningOp<ConvolveOp>()
                                       : ConvolveOp();
      if (behind && keep.back() + 1 != behind.getAxes().front())
        continue;
      Value some = rewriter.create<FFTOp>(all[j].getLoc(), all[j].getType(),
                                          keep, transform.getCentered(),
                                          transform.getInverse());
      all[i - 1] = rewriter.create<AdjointOp>(all[i - 1].getLoc(), some);
      all[j] = some;
      rewriter.replaceOpWithNewOp<ComposeOp>(op, op.getType(), all);
      return success();
    }
    return failure();
  }
};

/// `C^H Z^H F^H W F Z C -> flat(C, F, Z, W)`: a volume whose pattern is alike
/// along an axis, the readout of a Cartesian scan, or a stack whose slices share
/// one function, falls into planes.  The last such axis is taken, and the others are
/// named: no transform is needed along them either.
struct VolumeIntoPlanes : OpRewritePattern<ComposeOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ComposeOp op,
                                PatternRewriter &rewriter) const override {
    SmallVector<Value> f(op.getFactors());
    auto peel = [&]() -> Value { // `X` of `X^H .. X`
      if (f.size() < 3 || !isAdjointOf(f.front(), f.back()))
        return Value();
      Value inner = f.back();
      f.erase(f.begin());
      f.pop_back();
      return inner;
    };
    Value maps = peel();
    if (!maps || !maps.getDefiningOp<MultiplyOp>())
      return failure();
    // Coils, maybe coefficients, and a volume.
    const int64_t rank = rankIn(maps), volume = rank - 3 + 1;
    if (rankOut(maps) != rank + 1 || (rank != 3 && rank != 4))
      return failure();
    Value next = peel(), fill;
    if (next && next.getDefiningOp<OpaqueOp>()) {
      fill = next;
      next = peel();
    }
    auto transform = next ? next.getDefiningOp<FFTOp>() : FFTOp();
    if (!transform || transform.getInverse())
      return failure();
    ArrayRef<int64_t> axes = transform.getAxes();
    // Along all three axes of the volume, or every place of the first alone: flat
    // images, which may be alike along their own readout as well.
    const int64_t first = volume + 3 - static_cast<int64_t>(axes.size());
    if ((axes.size() != 2 && axes.size() != 3) ||
        !llvm::equal(axes, llvm::seq<int64_t>(first, volume + 3)))
      return failure();
    llvm::SmallDenseSet<int64_t> apart;
    for (int64_t axis = 0; axis < 3; ++axis)
      if (axes.size() == 3 || axis != 1)
        apart.insert(axis);
    if (fill) {
      auto along = fill.getDefiningOp<OpaqueOp>().getAlong();
      if (!along)
        return failure();
      for (int64_t axis : *along)
        apart.erase(axis - volume);
    }
    for (Value w : f) {
      if (auto adjoint = w.getDefiningOp<AdjointOp>())
        w = adjoint.getInput();
      auto matrix = w.getDefiningOp<MixOp>();
      auto weights = w.getDefiningOp<MultiplyOp>();
      // One matrix across the coefficients, or patterns where there are none.  Flat
      // images may have coefficients where a volume has its first axis.
      if (matrix ? !matrix.getPacked() || matrix.getAxis() != 1 || f.size() != 1 ||
                       (rank == 3 && axes.size() == 3)
                 : rank == 4 || !weights || rankIn(w) != rankOut(w))
        return failure();
      if (matrix && rank == 3)
        apart.erase(0);
      ArrayRef<int64_t> sizes =
          matrix ? cast<RankedTensorType>(matrix.getWeights().getType()).getShape().drop_front()
                 : sizesOf(weights);
      const int64_t lead = 3 - static_cast<int64_t>(sizes.size());
      if (lead < 0)
        return failure();
      for (int64_t axis = lead; axis < 3; ++axis)
        if (sizes[axis - lead] != 1)
          apart.erase(axis);
    }
    if (apart.empty())
      return failure();
    SmallVector<int64_t> alike(apart.begin(), apart.end());
    llvm::sort(alike);
    const int64_t axis = alike.pop_back_val();
    rewriter.replaceOpWithNewOp<FlatOp>(
        op, op.getType(), maps, transform, fill, f, axis,
        alike.empty() ? DenseI64ArrayAttr() : rewriter.getDenseI64ArrayAttr(alike));
    return success();
  }
};

/// `F .. C -> items(F, .., C)`: no factor joins the entries along an axis of the
/// image that lies in front of others.  The first such axis is taken.  Coil maps
/// that have it are no items but a volume of planes (VolumeIntoPlanes).
struct ProductIntoItems : OpRewritePattern<ComposeOp> {
  using OpRewritePattern::OpRewritePattern;

  /// Whether `f` keeps the entries apart along the axis that is the `back`-th
  /// from the end.
  static bool apart(Value f, int64_t back) {
    if (auto adjoint = f.getDefiningOp<AdjointOp>())
      f = adjoint.getInput();
    const int64_t in = rankIn(f) - back;
    if (in < 0 || rankOut(f) < back)
      return false;
    if (auto fft = f.getDefiningOp<FFTOp>())
      return !llvm::is_contained(fft.getAxes(), in);
    if (auto opaque = f.getDefiningOp<OpaqueOp>()) {
      auto along = opaque.getAlong();
      return along && !llvm::is_contained(*along, in);
    }
    if (auto matrix = f.getDefiningOp<MixOp>())
      return matrix.getPacked() && in > int64_t(matrix.getAxis());
    auto weights = f.getDefiningOp<MultiplyOp>();
    if (!weights)
      return false;
    if (rankIn(f) == rankOut(f))
      return true;
    ArrayRef<int64_t> sizes = sizesOf(weights);
    const int64_t at = static_cast<int64_t>(sizes.size()) - back;
    return at < 0 || sizes[at] == 1;
  }

  LogicalResult matchAndRewrite(ComposeOp op,
                                PatternRewriter &rewriter) const override {
    auto factors = op.getFactors();
    if (factors.size() < 3)
      return failure();
    const int64_t rank = rankIn(factors.back());
    if (rankOut(factors.front()) != rank)
      return failure();
    for (int64_t axis = 0; axis + 1 < rank; ++axis)
      if (llvm::all_of(factors,
                       [&](Value f) { return apart(f, rank - axis); })) {
        rewriter.replaceOpWithNewOp<ItemsOp>(op, op.getType(), factors, axis);
        return success();
      }
    return failure();
  }
};

/// `C^H F^H [M] G -> merged(C, G)`, and the same read from the other end: GRAPPA
/// between the samples and the coil maps is a convolution, so a product in the
/// image, and the maps take it in.  `M` is the lattice of kernels that went in
/// before; it changes nothing where slices were taken apart on its samples.
struct KernelsIntoMaps : OpRewritePattern<ComposeOp> {
  using OpRewritePattern::OpRewritePattern;

  /// `f` where it is not the adjoint of one of these, or with `turned` where it
  /// is.
  template <typename Op> static Op as(Value f, bool turned) {
    if (auto adjoint = f.getDefiningOp<AdjointOp>())
      return turned ? adjoint.getInput().template getDefiningOp<Op>() : Op();
    return turned ? Op() : f.getDefiningOp<Op>();
  }
  /// The factors in the order of `C^H F^H [M] G`.
  static bool matches(ArrayRef<Value> f, bool turned) {
    auto maps = as<MultiplyOp>(f.front(), !turned);
    auto transform = as<FFTOp>(f[1], !turned);
    auto kernels = as<KernelsOp>(f.back(), turned);
    if (!maps || !transform || !kernels || !kernels.getWrap() ||
        !transform.getCentered() || transform.getInverse() ||
        rankOut(maps) != rankIn(maps) + 1)
      return false;
    ArrayRef<int64_t> axes = transform.getAxes();
    const int64_t count = kernels.getAxes(), rank = rankOut(maps);
    if (static_cast<int64_t>(axes.size()) != count)
      return false;
    for (int64_t axis = 0; axis < count; ++axis)
      if (!llvm::is_contained(axes, rank - count + axis))
        return false;
    if (f.size() == 3)
      return true;
    auto mask = as<MultiplyOp>(f[2], false);
    if (!mask)
      mask = as<MultiplyOp>(f[2], true);
    return mask && kernels.getSlices() &&
           mask.getWeights() == kernels.getLattice();
  }

  LogicalResult matchAndRewrite(ComposeOp op,
                                PatternRewriter &rewriter) const override {
    SmallVector<Value> all(op.getFactors());
    for (size_t end = 3; end <= all.size(); ++end)
      for (size_t width : {3, 4})
        for (bool turned : {false, true}) {
          if (width > end)
            continue;
          SmallVector<Value> some(all.begin() + (end - width),
                                  all.begin() + end);
          if (turned)
            std::reverse(some.begin(), some.end());
          if (!matches(some, turned))
            continue;
          Value maps = some.front(), kernels = some.back();
          auto type = LinopType::get(
              op.getContext(),
              cast<LinopType>(all[end - 1].getType()).getDomain(),
              cast<LinopType>(all[end - width].getType()).getCodomain());
          Value made = rewriter.create<MergedOp>(kernels.getLoc(), type, maps,
                                                 some[1], kernels);
          all.erase(all.begin() + (end - width), all.begin() + end);
          all.insert(all.begin() + (end - width), made);
          rewriter.replaceOpWithNewOp<ComposeOp>(op, op.getType(), all);
          return success();
        }
    return failure();
  }
};

/// The fold a lattice, or bands on one, with these weights leads to, over
/// `grid` axes from `axis` on.
Value makeFold(OpBuilder &b, Location loc, Type type, Value weights,
               StringRef of, bool weighted, int64_t grid, int64_t axis) {
  auto table = [&](int64_t rank, Type element) {
    return RankedTensorType::get(
        SmallVector<int64_t>(rank, ShapedType::kDynamic), element);
  };
  Type index = b.getI32Type();
  auto places = b.create<PlacesOp>(
      loc, table(grid + 2, index), table(grid + 1, index),
      table(grid, ComplexType::get(b.getF32Type())), weights, of, weighted);
  return b.create<FoldOp>(loc, type, places.getTo(), places.getFrom(),
                          places.getPhases(), axis);
}

/// Whether the type says how many axes there are and nothing of their sizes, as
/// the types of a product the frontend asks about do.  The short transforms
/// around a pattern have other sizes, which nothing here knows.
bool sizesOpen(Value f) {
  auto type = cast<LinopType>(f.getType());
  auto open = [](RankedTensorType t) {
    return llvm::all_of(t.getShape(), ShapedType::isDynamic);
  };
  return open(type.getDomain()) && open(type.getCodomain());
}

/// Turns a product into its adjoint.
void turn(OpBuilder &b, Location loc, SmallVectorImpl<Value> &all) {
  std::reverse(all.begin(), all.end());
  for (Value &f : all) {
    auto adjoint = f.getDefiningOp<AdjointOp>();
    f = adjoint ? adjoint.getInput() : b.create<AdjointOp>(loc, f).getResult();
  }
}

/// Regular undersampling: places of the image fall on each other and nothing
/// else, so the transform needs only as many points as there are samples.  With
/// `B` a fold with phases and short transforms,
///
///   F^H W F -> B^H G^H w G B,    W F -> S^H G B
///
/// where `S` picks the samples out of the whole k-space, `w` are the weights on
/// the lattice, and `G` leaves an axis out that they do not vary along: there it
/// meets its adjoint.  Where the lines are shifted against each other by parts
/// of a place the axes fold one after the other, the transform along the lines
/// between them.  src/mrlang/_lattice.py has the sums.
struct ShortTransforms : OpRewritePattern<ComposeOp> {
  using OpRewritePattern::OpRewritePattern;

  /// The factors around one lattice; the first is applied last.
  struct Factors {
    PatternRewriter &rewriter;
    RegularOp regular;
    Location loc;
    Type type;
    SmallVector<Value> all;

    Value fold(StringRef of, bool weighted = false) {
      const int64_t lines = regular.getLines(), other = regular.getOther();
      const bool one = other < 0 || of == "lines";
      const int64_t grid = one ? 1 : 2, axis = one ? lines : std::min(lines, other);
      return makeFold(rewriter, loc, type, regular.getWeights(), of, weighted,
                      grid, axis);
    }
    Value transform(ArrayRef<int64_t> axes, bool centered = false) {
      return rewriter.create<FFTOp>(loc, type, axes, centered, false);
    }
    Value held(bool one) {
      auto was = cast<RankedTensorType>(regular.getWeights().getType());
      auto held = rewriter.create<HeldOp>(
          loc, one ? RankedTensorType::get({}, was.getElementType()) : was,
          regular.getWeights(), one);
      return rewriter.create<MultiplyOp>(loc, type, held, false);
    }
    /// `X^H w X` for the factors so far, with weights where there are some.
    void square(Value weights) {
      SmallVector<Value> back;
      for (Value f : llvm::reverse(all))
        back.push_back(rewriter.create<AdjointOp>(loc, f));
      if (weights)
        back.push_back(weights);
      all.insert(all.begin(), back.begin(), back.end());
    }
    void normal() {
      const bool along = regular.getOtherVaries();
      // Weights with a root go into the phases of a fold; else they stay beside
      // the transform along the lines, which are all they vary along.
      const bool rooted = !along && !regular.getNegative();
      SmallVector<int64_t> varies;
      if (along)
        varies.push_back(regular.getOther());
      if (regular.getLinesVary())
        varies.push_back(regular.getLines());
      llvm::sort(varies);
      if (regular.getTogether() && (!regular.getShifted() || !along)) {
        all = {fold("both")};
        if (!varies.empty())
          all.insert(all.begin(), transform(varies));
        square(varies.empty() ? Value() : held(false));
        if (varies.empty())
          all.insert(all.begin(), held(true));
        return;
      }
      all = {fold("other", rooted), transform(regular.getLines()), fold("lines")};
      if (along)
        all.insert(all.begin(), transform(regular.getOther()));
      square(rooted ? Value() : held(false));
    }
    void forward(ArrayRef<int64_t> axes) {
      const int64_t lines = regular.getLines(), other = regular.getOther();
      if (regular.getTogether() && !regular.getShifted()) {
        SmallVector<int64_t> both{lines};
        if (other >= 0)
          both.push_back(other);
        llvm::sort(both);
        all = {transform(both), fold("both")};
      } else {
        all = {transform(other), fold("other"), transform(lines), fold("lines")};
      }
      // The rest of the axes as they were, neighbours together, as the kernels
      // are.
      SmallVector<int64_t> run;
      for (int64_t axis : axes) {
        if (axis == lines || axis == other)
          continue;
        if (!run.empty() && run.back() + 1 != axis) {
          all.insert(all.begin(), transform(run, true));
          run.clear();
        }
        run.push_back(axis);
      }
      if (!run.empty())
        all.insert(all.begin(), transform(run, true));
      all.insert(all.begin(),
                 rewriter.create<AdjointOp>(loc, fold("samples")));
    }
  };

  /// The transform that `f`, or with `turned` its adjoint, is, where it takes
  /// the axes of the lattice.
  static FFTOp around(Value f, bool turned, RegularOp regular) {
    if (auto adjoint = f.getDefiningOp<AdjointOp>())
      f = turned ? adjoint.getInput() : Value();
    else if (turned)
      f = Value();
    auto transform = f ? f.getDefiningOp<FFTOp>() : FFTOp();
    if (!transform || !transform.getCentered() || transform.getInverse())
      return FFTOp();
    auto takes = [&](int64_t axis) {
      return axis < 0 || llvm::is_contained(transform.getAxes(), axis);
    };
    return takes(regular.getLines()) && takes(regular.getOther()) ? transform
                                                                  : FFTOp();
  }

  LogicalResult matchAndRewrite(ComposeOp op,
                                PatternRewriter &rewriter) const override {
    SmallVector<Value> all(op.getFactors());
    for (bool normal : {true, false})
      for (size_t i = 0; i < all.size(); ++i) {
        auto regular = all[i].getDefiningOp<RegularOp>();
        if (!regular || !sizesOpen(regular))
          continue;
        FFTOp right, left;
        if (i + 1 < all.size())
          right = around(all[i + 1], false, regular);
        if (i > 0)
          left = around(all[i - 1], true, regular);
        const bool both = left && right && sameOperator(left, right);
        if (both != normal || (!left && !right))
          continue;
        Factors made{rewriter, regular, regular.getLoc(), regular.getType(), {}};
        if (both) {
          made.normal();
        } else {
          made.forward((right ? right : left).getAxes());
          if (!right)
            turn(rewriter, regular.getLoc(), made.all);
        }
        const size_t from = i - (both || !right), to = i + 1 + bool(right);
        all.erase(all.begin() + from, all.begin() + to);
        all.insert(all.begin() + from, made.all.begin(), made.all.end());
        rewriter.replaceOpWithNewOp<ComposeOp>(op, op.getType(), all);
        return success();
      }
    return failure();
  }
};

/// Slices excited together, each with a phase for every line, seen on equidistant
/// lines.  With `L` the fold of the lines, `B` the sum over the slices on each
/// line, and `S` the lines out of the whole k-space,
///
///   M F -> S^H F' B G L,    F^H M^H M F -> L^H G^H B^H B G L
///
/// `G` transforms the lines, short, and `F'` the other axes, once for all slices;
/// in the normal operator it meets its adjoint.  Where the phases move the slices
/// by whole places, slices and lines fold at once, into `D`: `D^H D`, or
/// `D^H G^H w G D` where the lines have weights `w`.
struct SlicesTogether : OpRewritePattern<ComposeOp> {
  using OpRewritePattern::OpRewritePattern;

  /// The transform `f` is, where that takes the lines and nothing before them.
  static FFTOp around(Value f, BandsOp bands) {
    auto fft = f.getDefiningOp<FFTOp>();
    if (!fft || !fft.getCentered() || fft.getInverse())
      return FFTOp();
    const int64_t axis = bands.getAxis();
    return llvm::is_contained(fft.getAxes(), axis + 1) &&
                   llvm::all_of(fft.getAxes(),
                                [&](int64_t a) { return a > axis; })
               ? fft
               : FFTOp();
  }
  static Value inside(Value f) {
    auto adjoint = f.getDefiningOp<AdjointOp>();
    return adjoint ? adjoint.getInput() : Value();
  }

  LogicalResult matchAndRewrite(ComposeOp op,
                                PatternRewriter &rewriter) const override {
    SmallVector<Value> all(op.getFactors());
    for (size_t i = 0; i + 1 < all.size(); ++i) {
      // The product from i on: M F, or F^H M^H.
      auto bands = all[i].getDefiningOp<BandsOp>();
      FFTOp fft = bands ? around(all[i + 1], bands) : FFTOp();
      const bool turned = !fft;
      if (turned) {
        Value left = inside(all[i]), right = inside(all[i + 1]);
        if (!left || !right || !(bands = right.getDefiningOp<BandsOp>()) ||
            !(fft = around(left, bands)))
          continue;
      }
      if (!sizesOpen(bands))
        continue;
      const bool square = turned && i + 3 < all.size() &&
                          sameOperator(all[i + 2], bands) &&
                          sameOperator(all[i + 3], fft);

      Location loc = bands.getLoc();
      Type type = bands.getType();
      const int64_t axis = bands.getAxis();
      auto fold = [&](StringRef of, int64_t grid, bool weighted = false) {
        return makeFold(rewriter, loc, type, bands.getWeights(), of, weighted,
                        grid, grid == 1 ? axis + 1 : axis);
      };
      auto transform = [&](int64_t along, bool centered = false) -> Value {
        return rewriter.create<FFTOp>(loc, type, along, centered, false);
      };
      SmallVector<Value> made;
      if (!square) {
        made.push_back(rewriter.create<AdjointOp>(loc, fold("samples", 2)));
        for (int64_t a : llvm::reverse(fft.getAxes()))
          if (a != axis + 1)
            made.push_back(transform(a, true));
        // The transform over the one sample there is along the slices: nothing,
        // but the kernels of volumes have it.
        made.append({transform(axis), fold("bands", 2), transform(axis + 1),
                     fold("lines", 1)});
        if (turned)
          turn(rewriter, loc, made);
      } else {
        SmallVector<Value> half;
        if (!bands.getMoved())
          half = {fold("bands", 2), transform(axis + 1), fold("lines", 1)};
        else if (bands.getEven())
          half = {fold("both", 2, true)};
        else
          half = {transform(axis + 1), fold("both", 2)};
        made = half;
        turn(rewriter, loc, made);
        if (bands.getMoved() && !bands.getEven()) {
          auto w = cast<RankedTensorType>(bands.getWeights().getType());
          auto held = rewriter.create<HeldOp>(loc, w, bands.getWeights(), false);
          made.push_back(rewriter.create<MultiplyOp>(loc, type, held, false));
        }
        made.append(half);
      }
      all.erase(all.begin() + i, all.begin() + i + (square ? 4 : 2));
      all.insert(all.begin() + i, made.begin(), made.end());
      rewriter.replaceOpWithNewOp<ComposeOp>(op, op.getType(), all);
      return success();
    }
    return failure();
  }
};

/// Whether `f` does the same to every place along `axis` and leaves each where it is.
bool alikeAlong(Value f, int64_t axis) {
  if (auto adjoint = f.getDefiningOp<AdjointOp>())
    f = adjoint.getInput();
  if (rankIn(f) != rankOut(f))
    return false;
  auto one = [&](Value weights, int64_t before) { // these many axes are not data's
    auto type = cast<RankedTensorType>(weights.getType());
    const int64_t at = axis - rankOut(f) + type.getRank();
    return at < before || type.getDimSize(at) == 1;
  };
  if (auto weights = f.getDefiningOp<MultiplyOp>()) {
    ArrayRef<int64_t> sizes = sizesOf(weights);
    const int64_t at = axis - rankOut(f) + static_cast<int64_t>(sizes.size());
    return at < 0 || sizes[at] == 1;
  }
  if (auto regular = f.getDefiningOp<RegularOp>())
    return axis != regular.getLines() && axis != regular.getOther();
  if (auto bands = f.getDefiningOp<BandsOp>())
    return axis != static_cast<int64_t>(bands.getAxis()) && one(bands.getWeights(), 0);
  return false;
}

/// `F^H W R F -> F'^H W F' (G^H R G)` with `G` the transform along the axis of `R` and
/// `F'` the one along the others: a step along the readout, there and back to samples
/// off the grid on its ramps, is a convolution of the image.  `W`, the sampling of the
/// lines, is alike along the readout, and may stand on either side of `R`.
struct ReadoutConvolution : OpRewritePattern<ComposeOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ComposeOp op,
                                PatternRewriter &rewriter) const override {
    SmallVector<Value> all(op.getFactors());
    for (size_t i = 1; i + 1 < all.size(); ++i) {
      auto step = all[i].getDefiningOp<ReadoutOp>();
      if (!step)
        continue;
      const int64_t axis = step.getAxis();
      size_t from = i, to = i + 1;
      while (from > 0 && alikeAlong(all[from - 1], axis))
        --from;
      while (to < all.size() && alikeAlong(all[to], axis))
        ++to;
      auto transform = to < all.size() ? all[to].getDefiningOp<FFTOp>() : FFTOp();
      if (!from || !transform || !transform.getCentered() || transform.getInverse() ||
          !llvm::is_contained(transform.getAxes(), axis) ||
          !isAdjointOf(all[from - 1], transform))
        continue;
      Location loc = transform.getLoc();
      SmallVector<int64_t> others;
      for (int64_t a : transform.getAxes())
        if (a != axis)
          others.push_back(a);
      SmallVector<Value> made;
      for (size_t k = from; k < to; ++k)
        if (k != i)
          made.push_back(all[k]);
      if (!others.empty()) {
        Value rest = rewriter.create<FFTOp>(loc, transform.getType(), others,
                                            /*centered=*/true, /*inverse=*/false);
        made.insert(made.begin(), rewriter.create<AdjointOp>(loc, rest));
        made.push_back(rest);
      }
      made.push_back(rewriter.create<ConvolveOp>(step.getLoc(), transform.getType(),
                                                 step, ValueRange(), axis));
      all.erase(all.begin() + from - 1, all.begin() + to + 1);
      all.insert(all.begin() + from - 1, made.begin(), made.end());
      rewriter.replaceOpWithNewOp<ComposeOp>(op, op.getType(), all);
      return success();
    }
    return failure();
  }
};

/// `L C -> C L` for a fold `L` of other axes than the convolution `C` is along: fewer
/// lines go through it.
struct ConvolveFolded : RunRule {
  ConvolveFolded(MLIRContext *context) : RunRule(context, 2) {}
  LogicalResult replace(OpBuilder &b, ValueRange run,
                        SmallVectorImpl<Value> &out) const override {
    auto fold = run[0].getDefiningOp<FoldOp>();
    auto convolve = run[1].getDefiningOp<ConvolveOp>();
    if (!fold || !convolve)
      return failure();
    const int64_t first = fold.getAxis();
    const int64_t grid = cast<RankedTensorType>(fold.getPhases().getType()).getRank();
    if (llvm::any_of(convolve.getAxes(), [&](int64_t axis) {
          return axis >= first && axis < first + grid;
        }) ||
        !convolve.getWeights().empty())
      return failure();
    RankedTensorType space = cast<LinopType>(run[0].getType()).getCodomain();
    out.push_back(b.create<ConvolveOp>(
        convolve.getLoc(), LinopType::get(b.getContext(), space, space),
        convolve.getReadout(), ValueRange(), convolve.getAxes()));
    out.push_back(run[0]);
    return success();
  }
};

/// `F^H W F C -> C'`: weights on no lattice between transforms along the other axes go
/// into the one function of the convolution `C`.
struct OneConvolution : OpRewritePattern<ComposeOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ComposeOp op,
                                PatternRewriter &rewriter) const override {
    SmallVector<Value> all(op.getFactors());
    for (size_t i = 2; i < all.size(); ++i) {
      auto convolve = all[i].getDefiningOp<ConvolveOp>();
      auto transform = all[i - 1].getDefiningOp<FFTOp>();
      if (!convolve || !transform || !transform.getCentered() || transform.getInverse())
        continue;
      SmallVector<int64_t> axes(transform.getAxes());
      if (llvm::any_of(axes, [&](int64_t a) {
            return llvm::is_contained(convolve.getAxes(), a);
          }))
        continue;
      size_t from = i - 1;
      while (from > 0) {
        Value f = all[from - 1];
        if (auto adjoint = f.getDefiningOp<AdjointOp>())
          f = adjoint.getInput();
        if (!f.getDefiningOp<MultiplyOp>() ||
            !llvm::all_of(convolve.getAxes(),
                          [&](int64_t a) { return alikeAlong(f, a); }))
          break;
        --from;
      }
      if (!from || !isAdjointOf(all[from - 1], all[i - 1]))
        continue;
      SmallVector<Value> weights(all.begin() + from, all.begin() + i - 1);
      llvm::append_range(weights, convolve.getWeights());
      llvm::append_range(axes, convolve.getAxes());
      llvm::sort(axes);
      Value made = rewriter.create<ConvolveOp>(convolve.getLoc(), convolve.getType(),
                                               convolve.getReadout(), weights, axes);
      all.erase(all.begin() + from - 1, all.begin() + i + 1);
      all.insert(all.begin() + from - 1, made);
      rewriter.replaceOpWithNewOp<ComposeOp>(op, op.getType(), all);
      return success();
    }
    return failure();
  }
};

/// Weights over the output of the operator, or their adjoint.
MultiplyOp diagonal(Value v) {
  if (auto adjoint = v.getDefiningOp<AdjointOp>())
    v = adjoint.getInput();
  auto weights = v.getDefiningOp<MultiplyOp>();
  return weights && rankIn(v) == rankOut(v) ? weights : MultiplyOp();
}

/// Terms that are the same product but for some weights: one product with an
/// axis for the terms, so that coils are looped and grids are held once for
/// all.  Frames and contrasts are this (bartorch keeps a kernel for each under
/// one coil loop, `_item_vector`, src/bartorch/linop/_sense.py), and segments
/// along a readout are, whose sum is `sum_l diag(b_l) E diag(c_l)`
/// (`_SegmentedSense`, src/bartorch/linop/_mri.py).
struct SideBySide : OpRewritePattern<BatchOp> {
  using OpRewritePattern::OpRewritePattern;

  /// Two diagonals whose weights can lie side by side.
  static bool alike(Value a, Value b) {
    MultiplyOp x = diagonal(a), y = diagonal(b);
    return x && y && a.getType() == b.getType() &&
           bool(a.getDefiningOp<AdjointOp>()) ==
               bool(b.getDefiningOp<AdjointOp>()) &&
           x.getPairs() == y.getPairs() &&
           x.getWeights().getType() == y.getWeights().getType();
  }

  LogicalResult matchAndRewrite(BatchOp op,
                                PatternRewriter &rewriter) const override {
    SmallVector<SmallVector<Value>> terms;
    for (Value term : op.getTerms()) {
      auto product = term.getDefiningOp<ComposeOp>();
      terms.emplace_back(product ? SmallVector<Value>(product.getFactors())
                                 : SmallVector<Value>{term});
      if (terms.back().size() != terms.front().size())
        return failure();
    }
    if (terms.empty())
      return failure();
    const size_t length = terms.front().size();
    SmallVector<SmallVector<Value>> each(length);
    for (size_t p = 0; p < length; ++p) {
      Value first = terms.front()[p];
      bool same = true, stacked = true;
      for (auto &term : terms) {
        same = same && sameOperator(first, term[p]);
        stacked = stacked && alike(first, term[p]);
        each[p].push_back(term[p]);
      }
      if (same)
        each[p].resize(1);
      else if (!stacked)
        return failure();
    }
    // Weights that all terms end with, a mask, are applied to the sum: they
    // commute with those of each term.
    SmallVector<Value> all;
    if (op.getSum()) {
      size_t run = 0;
      while (run < each.size() && diagonal(each[run].front()))
        ++run;
      for (size_t p = 0; p < run && run > 1;) {
        if (each[p].size() > 1) {
          ++p;
          continue;
        }
        all.push_back(each[p].front());
        each.erase(each.begin() + p);
        --run;
      }
      if (run == 0)
        return failure();
    }
    if (op.getRepeat() &&
        (each.size() < 1 + op.getSum() || !diagonal(each.back().front())))
      return failure();
    for (size_t p = 0; p < each.size(); ++p) {
      const bool sums = op.getSum() && p == 0,
                 repeats = op.getRepeat() && p + 1 == each.size();
      all.push_back(rewriter.create<EachOp>(each[p].front().getLoc(),
                                            each[p].front().getType(), each[p],
                                            /*along=*/ValueRange(), repeats, sums,
                                            DenseI64ArrayAttr()));
    }
    rewriter.replaceOpWithNewOp<ComposeOp>(op, op.getType(), all);
    return success();
  }
};

/// Weights of each term along the samples, added up after the transform all
/// terms have: a basis of the transform, a coefficient for each term.  A basis
/// that is there already, of the transform or a matrix after it, becomes one
/// over terms and coefficients together (`sum` on the matrix).  Either keeps the
/// weights as `along`.
struct SumIntoSamples : RunRule {
  SumIntoSamples(MLIRContext *context) : RunRule(context, 2) {}
  LogicalResult replace(OpBuilder &b, ValueRange run,
                        SmallVectorImpl<Value> &out) const override {
    auto sum = run[0].getDefiningOp<EachOp>();
    auto each = run[1].getDefiningOp<EachOp>();
    if (!sum || !each || sum.getSlab() || each.getSlab() ||
        !sum.getSum() || !sum.getAlong().empty() ||
        !diagonal(sum.getOf().front()) || each.getSum() || each.getRepeat() ||
        each.getOf().size() != 1)
      return failure();
    if (auto basis = each.getOf().front().getDefiningOp<MixOp>()) {
      if (basis.getPacked() || basis.getOver())
        return failure();
      out.push_back(b.create<EachOp>(each.getLoc(), each.getType(), each.getOf(),
                                     sum.getOf(), /*repeat=*/false, /*sum=*/true,
                                     DenseI64ArrayAttr()));
      return success();
    }
    auto nufft = each.getOf().front().getDefiningOp<NufftOp>();
    if (!nufft || !nufft.getAlong().empty())
      return failure();
    out.push_back(b.create<NufftOp>(
        nufft.getLoc(), nufft.getType(), nufft.getSamples(), nufft.getSizes(),
        sum.getOf(), nufft.getAxes(), nufft.getParity(), nufft.getPeriodic(),
        nufft.getBasis(), nufft.getCentered()));
    return success();
  }
};

/// Keep the prefix and suffix outside the loop. The operands and types
/// remain in product order, the restriction range is in application order.
struct IntoSlabs : OpRewritePattern<ComposeOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(ComposeOp op,
                                PatternRewriter &b) const override {
    auto factors = op.getFactors();
    std::vector<mrlang::slabs::Factor> order;
    for (Value v : llvm::reverse(factors))
      if (!slabFactor(v, order.emplace_back()))
        return failure();
    auto cut = mrlang::slabs::find(order);
    if (!cut || !mrlang::slabs::admitted(order, cut->begin, cut->end, cut->first,
                                         cut->last, cut->count, cut->sliced,
                                         cut->summed))
      return failure();

    unsigned post = factors.size() - cut->end;
    auto body = factors.slice(post, cut->end - cut->begin);
    auto type = LinopType::get(
        b.getContext(), cast<LinopType>(body.back().getType()).getDomain(),
        cast<LinopType>(body.front().getType()).getCodomain());
    auto range = b.getDenseI64ArrayAttr(
        {cut->count, cut->first - cut->begin, cut->last - cut->begin});
    Value loop = b.create<EachOp>(op.getLoc(), type, body, ValueRange(),
                                  !cut->sliced, cut->summed, range);
    if (!post && !cut->begin) {
      b.replaceOp(op, loop);
    } else {
      SmallVector<Value> result(factors.take_front(post));
      result.push_back(loop);
      llvm::append_range(result, factors.take_back(cut->begin));
      b.replaceOpWithNewOp<ComposeOp>(op, result);
    }
    return success();
  }
};

} // namespace

void mrlang::mri::populateProductRules(RewritePatternSet &patterns) {
  MLIRContext *context = patterns.getContext();
  ComposeOp::getCanonicalizationPatterns(patterns, context);
  AdjointOp::getCanonicalizationPatterns(patterns, context);
  patterns.add<AlikeAlongAxes, CancelInverses, CoilEnergy, ConvolveFolded, GatherNumbers,
               IntoUnits, KernelsIntoMaps, OneConvolution, OwnNormal, ReadoutConvolution,
               ShortTransforms, SlicesTogether, SideBySide,
               SumIntoSamples, WeightsAround, CarryWeights, ZeroProduct>(context);
  populateSumRules(patterns);
}

void mrlang::mri::populateSumRules(RewritePatternSet &patterns) {
  patterns.add<OpenSums, GatherTerms, ShareEnds>(patterns.getContext());
}

void mrlang::mri::populateNormalRules(RewritePatternSet &patterns) {
  populateProductRules(patterns);
  patterns.add<SubspaceGram>(patterns.getContext(), /*once=*/false);
  patterns.add<SubspaceGram>(patterns.getContext(), /*once=*/true);
  patterns.add<NufftNormal>(patterns.getContext());
}

void mrlang::mri::populatePlaceRules(RewritePatternSet &patterns) {
  patterns.add<VolumeIntoPlanes>(patterns.getContext());
}

void mrlang::mri::populateItemRules(RewritePatternSet &patterns) {
  patterns.add<ProductIntoItems>(patterns.getContext());
}

void mrlang::mri::populateSlabRules(RewritePatternSet &patterns) {
  patterns.add<IntoSlabs>(patterns.getContext());
}
