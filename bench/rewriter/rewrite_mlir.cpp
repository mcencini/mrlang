/* The normal-operator rules as MLIR patterns over the compiler's dialect,
 * and nothing that generates code: MLIR's IR, its greedy rewriter, and (in
 * one entry point) its parser. */
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#ifdef MRLANG_TEXT
#include "mlir/Parser/Parser.h"
#endif
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/TypeSwitch.h"

#include "NormalDialect.h.inc"
#define GET_TYPEDEF_CLASSES
#include "NormalTypes.h.inc"
#define GET_OP_CLASSES
#include "NormalOps.h.inc"
namespace mrlang::mri {
bool compatible(mlir::RankedTensorType a, mlir::RankedTensorType b);
}

/* The dialect as the compiler has it, without what only code generation
 * needs (build.sh cuts those sections out). */
#include "MRIDialect.cut.cpp"

#include "words.h"

namespace {

/* Whether one is the adjoint of the other: the same operator, written twice
 * or once. */
bool sameOp(Value a, Value b) {
  if (a == b)
    return true;
  Operation *x = a.getDefiningOp(), *y = b.getDefiningOp();
  return x && y &&
         OperationEquivalence::isEquivalentTo(x, y, OperationEquivalence::IgnoreLocations);
}
bool adjointPair(Value left, Value right) {
  auto adj = left.getDefiningOp<AdjointOp>();
  return adj && sameOp(adj.getInput(), right);
}
int64_t rankIn(Value v) { return cast<LinopType>(v.getType()).getDomain().getRank(); }
int64_t rankOut(Value v) { return cast<LinopType>(v.getType()).getCodomain().getRank(); }

/* A rule over a run of `width` neighbouring factors. */
struct RunRule : OpRewritePattern<ComposeOp> {
  unsigned width;
  RunRule(MLIRContext *c, unsigned width) : OpRewritePattern(c), width(width) {}
  virtual bool rewrite(OpBuilder &b, Location loc, ValueRange run,
                       SmallVectorImpl<Value> &out) const = 0;
  LogicalResult matchAndRewrite(ComposeOp op, PatternRewriter &rw) const override {
    auto f = op.getFactors();
    for (unsigned i = 0; i + width <= f.size(); ++i) {
      SmallVector<Value> to;
      if (!rewrite(rw, op.getLoc(), f.slice(i, width), to))
        continue;
      if (to.empty() && f.size() == width)
        continue; // the identity has no operator here
      SmallVector<Value> all(f.begin(), f.begin() + i);
      all.append(to);
      all.append(f.begin() + i + width, f.end());
      rw.replaceOpWithNewOp<ComposeOp>(op, all);
      return success();
    }
    return failure();
  }
};

/* F^H F = 1. */
struct CancelTransform : RunRule {
  CancelTransform(MLIRContext *c) : RunRule(c, 2) {}
  bool rewrite(OpBuilder &, Location, ValueRange r, SmallVectorImpl<Value> &) const override {
    return (r[1].getDefiningOp<FFTOp>() && adjointPair(r[0], r[1])) ||
           (r[0].getDefiningOp<FFTOp>() && adjointPair(r[1], r[0]));
  }
};

/* C^H C = the energy of the coils. */
struct CoilEnergy : RunRule {
  CoilEnergy(MLIRContext *c) : RunRule(c, 2) {}
  bool rewrite(OpBuilder &b, Location loc, ValueRange r, SmallVectorImpl<Value> &out) const override {
    auto c = r[1].getDefiningOp<MultiplyOp>();
    if (!c || !adjointPair(r[0], r[1]) || rankIn(r[1]) >= rankOut(r[1]))
      return false;
    auto space = cast<LinopType>(r[1].getType()).getDomain();
    auto t = RankedTensorType::get(space.getShape(), b.getF32Type());
    Value e = b.create<EnergyOp>(loc, t, c.getWeights());
    out.push_back(b.create<MultiplyOp>(loc, LinopType::get(b.getContext(), space, space), e, UnitAttr()));
    return true;
  }
};

/* B^H M^H M B = one packed matrix at every sample (bartorch `upper_triag`). */
struct SubspaceGram : RunRule {
  SubspaceGram(MLIRContext *c) : RunRule(c, 4) {}
  bool rewrite(OpBuilder &b, Location loc, ValueRange r, SmallVectorImpl<Value> &out) const override {
    auto mask = r[2].getDefiningOp<MultiplyOp>();
    auto basis = r[3].getDefiningOp<MixOp>();
    if (!mask || !basis || basis.getPacked() || mask.getPairs() || !adjointPair(r[1], r[2]) ||
        !adjointPair(r[0], r[3]) || rankIn(r[2]) != rankOut(r[2]))
      return false;
    int64_t rank = rankOut(r[3]);
    if (cast<RankedTensorType>(basis.getWeights().getType()).getRank() != 2 ||
        cast<RankedTensorType>(mask.getWeights().getType()).getRank() > rank - (int64_t)basis.getAxis())
      return false;
    auto space = cast<LinopType>(r[3].getType()).getDomain();
    SmallVector<int64_t> dims(rank - basis.getAxis(), ShapedType::kDynamic);
    auto t = RankedTensorType::get(dims, cast<RankedTensorType>(basis.getWeights().getType()).getElementType());
    Value g = b.create<GramOp>(loc, t, mask.getWeights(), basis.getWeights());
    out.push_back(b.create<MixOp>(loc, LinopType::get(b.getContext(), space, space), g, Value(),
                                  basis.getAxisAttr(), b.getBoolAttr(true)));
    return true;
  }
};

/* N^H N = a convolution: zero-filled, or a sum over frequency sets (BART's
 * low-memory Toeplitz, bartorch's cosets). */
struct Toeplitz : RunRule {
  Toeplitz(MLIRContext *c) : RunRule(c, 2) {}
  bool rewrite(OpBuilder &b, Location loc, ValueRange r, SmallVectorImpl<Value> &out) const override {
    auto n = r[1].getDefiningOp<NufftOp>();
    if (!n || !adjointPair(r[0], r[1]))
      return false;
    auto space = cast<LinopType>(r[1].getType()).getDomain();
    auto square = LinopType::get(b.getContext(), space, space);
    int64_t rank = space.getRank(), d = n.getNdim(), sets = n.getSets();
    SmallVector<int64_t> axes;
    for (int64_t a = rank - d; a < rank; ++a)
      axes.push_back(a);
    bool packed = bool(n.getBasis());
    Type elem = n.getReal() ? Type(b.getF32Type()) : Type(ComplexType::get(b.getF32Type()));
    auto t = RankedTensorType::get(SmallVector<int64_t>(d + packed, ShapedType::kDynamic), elem);
    auto middle = [&](int64_t set) -> Value {
      Value w = b.create<TransferOp>(loc, t, n.getTraj(), n.getBasis(), b.getI64IntegerAttr(set));
      if (packed)
        return b.create<MixOp>(loc, square, w, Value(), b.getI64IntegerAttr(rank - d - 1), b.getBoolAttr(true));
      return b.create<MultiplyOp>(loc, square, w, UnitAttr());
    };
    Value F = b.create<FFTOp>(loc, square, b.getDenseI64ArrayAttr(axes), sets ? b.getUnitAttr() : UnitAttr(), UnitAttr());
    Value Fh = b.create<AdjointOp>(loc, F);
    if (!sets) {
      Value Z = b.create<PadOp>(loc, square, ValueRange(), b.getUnitAttr());
      Value Zh = b.create<AdjointOp>(loc, Z);
      out.append({Zh, Fh, middle(-1), F, Z});
      return true;
    }
    SmallVector<Value> terms;
    auto line = RankedTensorType::get(SmallVector<int64_t>(d, ShapedType::kDynamic), ComplexType::get(b.getF32Type()));
    for (int64_t s = 0; s < sets; ++s) {
      Value ramp = b.create<RampOp>(loc, line, b.getI64IntegerAttr(s));
      Value P = b.create<MultiplyOp>(loc, square, ramp, UnitAttr());
      Value Ph = b.create<AdjointOp>(loc, P);
      terms.push_back(b.create<ComposeOp>(loc, ValueRange{Ph, Fh, middle(s), F, P}));
    }
    out.push_back(b.create<SumOp>(loc, square, terms));
    return true;
  }
};

/* C^H (sum of T) C = sum of C^H T C: one kernel a term, no bank of coil
 * images between them (bartorch `fused_coset`). */
struct CoilsIntoSum : RunRule {
  CoilsIntoSum(MLIRContext *c) : RunRule(c, 3) {}
  bool rewrite(OpBuilder &b, Location loc, ValueRange r, SmallVectorImpl<Value> &out) const override {
    auto sum = r[1].getDefiningOp<SumOp>();
    if (!sum || !r[2].getDefiningOp<MultiplyOp>() || rankIn(r[2]) >= rankOut(r[2]) || !adjointPair(r[0], r[2]))
      return false;
    auto space = cast<LinopType>(r[2].getType()).getDomain();
    SmallVector<Value> terms;
    for (Value t : sum.getTerms())
      terms.push_back(b.create<ComposeOp>(loc, ValueRange{r[0], t, r[2]}));
    out.push_back(b.create<SumOp>(loc, LinopType::get(b.getContext(), space, space), terms));
    return true;
  }
};

struct Rewriter {
  MLIRContext ctx{MLIRContext::Threading::DISABLED};
  FrozenRewritePatternSet patterns;
  Rewriter() {
    ctx.allowUnregisteredDialects();
    ctx.loadDialect<MRIDialect>();
    RewritePatternSet set(&ctx);
    ComposeOp::getCanonicalizationPatterns(set, &ctx);
    AdjointOp::getCanonicalizationPatterns(set, &ctx);
    set.add<CancelTransform, CoilEnergy, SubspaceGram, Toeplitz, CoilsIntoSum>(&ctx);
    patterns = std::move(set);
  }
  bool run(ModuleOp m) { return succeeded(applyPatternsAndFoldGreedily(m, patterns)); }
};
Rewriter &rewriter() {
  static Rewriter r;
  return r;
}

RankedTensorType space(OpBuilder &b, int64_t rank) {
  return RankedTensorType::get(SmallVector<int64_t>(rank, ShapedType::kDynamic), ComplexType::get(b.getF32Type()));
}

struct Reader {
  const int64_t *w;
  OpBuilder b;
  Location loc;
  llvm::DenseMap<int64_t, Value> named;
  Block *block;
  Reader(const int64_t *w, OpBuilder b, Location loc, Block *block) : w(w), b(b), loc(loc), block(block) {}
  Value weight(int64_t id, int64_t rank) {
    auto &v = named[id];
    if (!v) {
      auto t = RankedTensorType::get(SmallVector<int64_t>(rank, ShapedType::kDynamic), b.getF32Type());
      v = block->addArgument(t, loc);
      argName.push_back(id);
    }
    return v;
  }
  SmallVector<int64_t> argName;
  Value product() {
    int64_t n = *w++;
    SmallVector<Value> f;
    for (int64_t i = 0; i < n; ++i, w += WORDS) {
      auto type = LinopType::get(b.getContext(), space(b, w[6]), space(b, w[7]));
      Value v;
      switch (w[0]) {
      case Multiply:
        v = b.create<MultiplyOp>(loc, type, weight(w[2], w[8]), UnitAttr());
        break;
      case FFT: {
        SmallVector<int64_t> axes;
        for (int64_t a = w[7] - w[4]; a < w[7]; ++a)
          axes.push_back(a);
        v = b.create<FFTOp>(loc, type, b.getDenseI64ArrayAttr(axes), w[5] ? b.getUnitAttr() : UnitAttr(), UnitAttr());
        break;
      }
      case Pad:
        v = b.create<PadOp>(loc, type, ValueRange(), w[5] ? b.getUnitAttr() : UnitAttr());
        break;
      case Mix:
        v = b.create<MixOp>(loc, type, weight(w[2], w[8]), Value(), b.getI64IntegerAttr(w[4]), b.getBoolAttr(w[5] & 1));
        break;
      default:
        v = b.create<NufftOp>(loc, type, weight(w[2], 2), w[3] >= 0 ? weight(w[3], 2) : Value(),
                              b.getI64IntegerAttr(w[4]), b.getI64IntegerAttr(w[5] & 255),
                              (w[5] & 256) ? b.getUnitAttr() : UnitAttr());
      }
      f.push_back(w[1] ? b.create<AdjointOp>(loc, v).getResult() : v);
    }
    return f.size() == 1 ? f[0] : b.create<ComposeOp>(loc, f).getResult();
  }
};

struct Writer {
  std::vector<int64_t> made, body;
  llvm::DenseMap<Value, int64_t> names;
  int64_t count = 0;
  int64_t name(Value v) {
    if (!v)
      return -1;
    auto it = names.find(v);
    if (it != names.end())
      return it->second;
    Operation *op = v.getDefiningOp();
    int64_t r[4] = {0, -1, -1, 0};
    if (auto e = dyn_cast<EnergyOp>(op))
      r[0] = Energy, r[1] = name(e.getWeights());
    else if (auto g = dyn_cast<GramOp>(op))
      r[0] = Gram, r[1] = name(g.getMask()), r[2] = name(g.getBasis());
    else if (auto t = dyn_cast<TransferOp>(op))
      r[0] = Transfer, r[1] = name(t.getTraj()), r[2] = name(t.getBasis()), r[3] = t.getSet();
    else if (auto p = dyn_cast<RampOp>(op))
      r[0] = Ramp, r[3] = p.getSet();
    made.insert(made.end(), r, r + 4);
    return names[v] = MADE + count++;
  }
  void product(Value v) {
    if (auto c = v.getDefiningOp<ComposeOp>()) {
      body.push_back(c.getFactors().size());
      for (Value f : c.getFactors())
        factor(f);
    } else {
      body.push_back(1);
      factor(v);
    }
  }
  void factor(Value v) {
    int64_t adj = 0;
    if (auto a = v.getDefiningOp<AdjointOp>())
      v = a.getInput(), adj = 1;
    auto put = [&](int64_t k, int64_t a, int64_t b, int64_t axis, int64_t flag) {
      body.insert(body.end(), {k, adj, a, b, axis, flag});
    };
    Operation *op = v.getDefiningOp();
    if (auto m = dyn_cast<MultiplyOp>(op))
      put(Multiply, name(m.getWeights()), -1, 0, 0);
    else if (auto f = dyn_cast<FFTOp>(op))
      put(FFT, -1, -1, f.getAxes().size(), f.getCentered());
    else if (auto p = dyn_cast<PadOp>(op))
      put(Pad, -1, -1, 0, p.getCorner());
    else if (auto x = dyn_cast<MixOp>(op))
      put(Mix, name(x.getWeights()), -1, x.getAxis(), x.getPacked());
    else if (auto n = dyn_cast<NufftOp>(op))
      put(Nufft, name(n.getTraj()), name(n.getBasis()), n.getNdim(), n.getSets() + (n.getReal() ? 256 : 0));
    else if (auto s = dyn_cast<SumOp>(op)) {
      put(Sum, s.getTerms().size(), -1, 0, 0);
      for (Value t : s.getTerms())
        product(t);
    }
  }
};
} // namespace

#define API extern "C" __attribute__((visibility("default")))

API int64_t rules_start() { return rewriter().ctx.getLoadedDialects().size(); }

/* The normal operator of the product, simplified.  Returns the length of the
 * answer, -1 where the rewriter fails. */
API int64_t rules_normal(const int64_t *in, int64_t *out) {
  Rewriter &r = rewriter();
  Location loc = UnknownLoc::get(&r.ctx);
  OwningOpRef<ModuleOp> m = ModuleOp::create(loc);
  Block *block = m->getBody();
  OpBuilder b = OpBuilder::atBlockEnd(block);
  Block weights;
  Reader reader(in, b, loc, &weights);
  Value A = reader.product();
  Value N = b.create<ComposeOp>(loc, ValueRange{b.create<AdjointOp>(loc, A), A});
  // An operation nobody knows is never dropped, and so keeps the answer.
  OperationState state(loc, "answer.is");
  state.addOperands(N);
  Operation *keep = b.create(state);
  int64_t n = -1;
  if (r.run(*m)) {
    Writer w;
    for (auto [arg, id] : llvm::zip(weights.getArguments(), reader.argName))
      w.names[arg] = id;
    Value top = keep->getOperand(0);
    w.product(top);
    n = 0;
    out[n++] = w.count;
    for (int64_t v : w.made)
      out[n++] = v;
    for (int64_t v : w.body)
      out[n++] = v;
  }
  m = nullptr; // before the block whose arguments it uses
  return n;
}

#ifdef MRLANG_TEXT
/* The same from and to MLIR's text. */
API int64_t rules_text(const char *in, char *out, int64_t room) {
  Rewriter &r = rewriter();
  OwningOpRef<ModuleOp> m = parseSourceString<ModuleOp>(in, &r.ctx);
  if (!m || !r.run(*m))
    return -1;
  std::string s;
  llvm::raw_string_ostream os(s);
  m->print(os);
  os.flush();
  if ((int64_t)s.size() >= room)
    return -1;
  std::copy(s.begin(), s.end(), out);
  out[s.size()] = 0;
  return s.size();
}
#endif
