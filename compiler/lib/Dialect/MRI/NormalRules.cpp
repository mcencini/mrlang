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

/// The same operator, whether it is one op or was written twice.
bool sameOperator(Value a, Value b) {
  if (a == b)
    return true;
  Operation *x = a.getDefiningOp(), *y = b.getDefiningOp();
  return x && y &&
         OperationEquivalence::isEquivalentTo(
             x, y, OperationEquivalence::IgnoreLocations);
}

/// `left` is the adjoint of `right`.
bool isAdjointOf(Value left, Value right) {
  if (auto other = left.getDefiningOp<OpaqueOp>())
    return other.getHermitian() && sameOperator(left, right);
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

/// `C^H C` of coil maps: a multiplication by their energy.
struct CoilEnergy : RunRule {
  CoilEnergy(MLIRContext *context) : RunRule(context, 2) {}
  LogicalResult replace(OpBuilder &b, ValueRange run,
                        SmallVectorImpl<Value> &out) const override {
    auto coils = run[1].getDefiningOp<MultiplyOp>();
    if (!coils || !isAdjointOf(run[0], run[1]) ||
        rankIn(run[1]) >= rankOut(run[1]))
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

/// Numbers next to each other are one, and one is none.  A real number goes to
/// the front of the product.  A complex one stays where it is until it meets
/// its conjugate or the front: the Jacobian of a model with real parameters
/// does not commute with it.
struct GatherNumbers : OpRewritePattern<ComposeOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ComposeOp op,
                                PatternRewriter &rewriter) const override {
    OperandRange factors = op.getFactors();
    auto number = [](Value f) -> std::optional<std::complex<double>> {
      if (auto scale = f.getDefiningOp<ScaleOp>())
        return std::complex<double>(scale.getRe().convertToDouble(),
                                    scale.getIm().convertToDouble());
      return std::nullopt;
    };
    auto written = [&](std::complex<double> z, Type type, Value was) -> Value {
      if (was && number(was) == z)
        return was;
      return rewriter.create<ScaleOp>(op.getLoc(), type, APFloat(z.real()),
                                      APFloat(z.imag()));
    };
    std::complex<double> front = 1.0;
    SmallVector<Value> all;
    for (unsigned i = 0; i < factors.size(); ++i) {
      Value first = factors[i];
      std::optional<std::complex<double>> z = number(first);
      if (!z) {
        all.push_back(first);
        continue;
      }
      while (i + 1 < factors.size() && number(factors[i + 1]))
        *z *= *number(factors[++i]);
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
struct SubspaceGram : RunRule {
  SubspaceGram(MLIRContext *context) : RunRule(context, 4) {}
  LogicalResult replace(OpBuilder &b, ValueRange run,
                        SmallVectorImpl<Value> &out) const override {
    auto mask = run[2].getDefiningOp<MultiplyOp>();
    auto basis = run[3].getDefiningOp<MixOp>();
    if (!mask || !basis || mask.getPairs() || basis.getPacked() ||
        !isAdjointOf(run[1], run[2]) || !isAdjointOf(run[0], run[3]) ||
        rankIn(run[2]) != rankOut(run[2]))
      return failure();
    auto along = cast<RankedTensorType>(basis.getWeights().getType());
    auto pattern = cast<RankedTensorType>(mask.getWeights().getType());
    int64_t rest = rankOut(run[3]) - static_cast<int64_t>(basis.getAxis());
    // The mask may not vary along the axes before the frames.
    if (along.getRank() != 2 || pattern.getRank() > rest)
      return failure();
    RankedTensorType space = basis.getType().getDomain();
    SmallVector<int64_t> shape(rest, ShapedType::kDynamic);
    Value weights = b.create<GramOp>(
        basis.getLoc(), RankedTensorType::get(shape, along.getElementType()),
        mask.getWeights(), basis.getWeights());
    out.push_back(b.create<MixOp>(
        basis.getLoc(), LinopType::get(b.getContext(), space, space), weights,
        Value(), basis.getAxisAttr(), b.getBoolAttr(true)));
    return success();
  }
};

} // namespace

void mrlang::mri::populateProductRules(RewritePatternSet &patterns) {
  MLIRContext *context = patterns.getContext();
  ComposeOp::getCanonicalizationPatterns(patterns, context);
  AdjointOp::getCanonicalizationPatterns(patterns, context);
  patterns.add<CancelInverses, CoilEnergy, GatherNumbers>(context);
}

void mrlang::mri::populateNormalRules(RewritePatternSet &patterns) {
  populateProductRules(patterns);
  patterns.add<SubspaceGram>(patterns.getContext());
}
