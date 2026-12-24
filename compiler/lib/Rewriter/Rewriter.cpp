//===- Rewriter.cpp - the rules, asked about a product as numbers ---------===//
//
// The one entry of rewrite_cpu.so.  src/mrlang/_rewrite.py describes the
// factors of a product, the rules of NormalRules.cpp rewrite it, and the answer
// says which factors are left and which are to be made from which.
//
// `in`: the number of factors, 1 where the product is a normal operator, then
// WORDS values for each factor in the order of the product (the last is applied
// first):
//
//   kind, adjoint, name, flags, rank of the input, rank of the output,
//   rank of the weights, axis, and the real and imaginary parts of a number
//   (doubles)
//
// `name` is the same for factors that are one operator; `adjoint` says that a
// factor is the adjoint of the operator described.
//
// `out`: the number of factors, then ANSWER values for each: 0 and the place of
// the factor it is; 1, and the two halves of a number; 2, and the place of the
// coil maps whose energy it multiplies by; 3, and the places of the mask and the
// basis whose matrix a sample it is.  Room for as many factors as came in, and
// one.  Returns 0, or -1 for a description it cannot read.
//
//===----------------------------------------------------------------------===//

#include "mrlang/Dialect/MRI/MRIDialect.h"
#include "mrlang/Dialect/MRI/MRIOps.h"
#include "mrlang/Dialect/MRI/Rules.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include <cstring>
#include <mutex>

using namespace mlir;
using namespace mrlang::mri;

namespace {
enum { WORDS = 10, ANSWER = 3 };
enum Kind : int64_t { Opaque = 0, Multiply = 1, Fft = 2, Mix = 4, Scale = 5 };
enum Flag : int64_t {
  Pairs = 1,      // Multiply
  Packed = 2,     // Mix
  Isometry = 4,   // Opaque: A^H A is the identity
  Coisometry = 8, // Opaque: A A^H is
  Hermitian = 16, // Opaque: A is A^H
};
enum Made : int64_t { Given = 0, Number = 1, Energy = 2, Gram = 3 };

struct Rewriter {
  MLIRContext context{MLIRContext::Threading::DISABLED};
  FrozenRewritePatternSet product, normal;
  std::mutex busy;

  Rewriter() {
    context.allowUnregisteredDialects();
    context.loadDialect<MRIDialect>();
    RewritePatternSet some(&context), all(&context);
    populateProductRules(some);
    populateNormalRules(all);
    product = std::move(some);
    normal = std::move(all);
  }
};

double real(int64_t bits) {
  double value;
  std::memcpy(&value, &bits, sizeof value);
  return value;
}
int64_t bits(const llvm::APFloat &value) {
  double plain = value.convertToDouble();
  int64_t out;
  std::memcpy(&out, &plain, sizeof out);
  return out;
}

/// The place in the product a value came from is kept as its location, which
/// two spellings of one operator may differ in.
Location placed(MLIRContext *context, int64_t place) {
  return FileLineColLoc::get(context, "product", place, 0);
}
int64_t placeOf(Location loc) { return cast<FileLineColLoc>(loc).getLine(); }

/// A tensor of `rank` unknown sizes.
RankedTensorType tensor(int64_t rank, Type element) {
  return RankedTensorType::get(SmallVector<int64_t>(rank, ShapedType::kDynamic),
                               element);
}
} // namespace

#ifdef _WIN32
#define MRLANG_EXPORT __declspec(dllexport)
#else
#define MRLANG_EXPORT __attribute__((visibility("default")))
#endif

extern "C" MRLANG_EXPORT int64_t
mrlang_cpu_rewrite(const int64_t *in, int64_t *out) {
  // Never destroyed: threads may still ask while the process ends.
  static Rewriter &rewriter = *new Rewriter;
  std::lock_guard<std::mutex> alone(rewriter.busy);

  MLIRContext *context = &rewriter.context;
  const int64_t count = *in++;
  const bool isNormal = *in++ != 0;
  if (count < 1)
    return -1;

  // The weights are arguments of a block of their own, which goes after the
  // module that uses them.
  Block weights;
  OwningOpRef<ModuleOp> module = ModuleOp::create(UnknownLoc::get(context));
  OpBuilder b = OpBuilder::atBlockEnd(module->getBody());
  Type real32 = b.getF32Type(), complex64 = ComplexType::get(real32);
  llvm::SmallDenseMap<int64_t, Value, 8> named;
  SmallVector<Value> factors;

  for (int64_t place = 0; place < count; ++place, in += WORDS) {
    const int64_t kind = in[0], name = in[2], flags = in[3];
    for (int k : {4, 5, 6})
      if (in[k] < 0 || in[k] > 64)
        return -1;
    Location loc = placed(context, place);
    auto type = LinopType::get(context, tensor(in[4], complex64),
                               tensor(in[5], complex64));
    auto weight = [&]() {
      Value &w = named[name];
      if (!w)
        w = weights.addArgument(tensor(in[6], real32), loc);
      return w;
    };
    auto flag = [&](int64_t which) {
      return (flags & which) ? b.getUnitAttr() : UnitAttr();
    };
    Value f;
    switch (kind) {
    case Multiply:
      f = b.create<MultiplyOp>(loc, type, weight(), flag(Pairs));
      break;
    case Mix:
      f = b.create<MixOp>(loc, type, weight(), Value(),
                          b.getI64IntegerAttr(in[7]),
                          b.getBoolAttr(flags & Packed));
      break;
    case Fft: // `name` stands for the axes: the rules only compare them
      f = b.create<FFTOp>(loc, type, b.getDenseI64ArrayAttr({name}), UnitAttr(),
                          UnitAttr());
      break;
    case Scale:
      f = b.create<ScaleOp>(loc, type, llvm::APFloat(real(in[8])),
                            llvm::APFloat(real(in[9])));
      break;
    default:
      f = b.create<OpaqueOp>(loc, type, name, bool(flags & Isometry),
                             bool(flags & Coisometry),
                             bool(flags & Hermitian));
    }
    factors.push_back(in[1] ? b.create<AdjointOp>(loc, f).getResult() : f);
  }

  // An operation nobody knows is never dropped, and so keeps the answer.
  Location loc = placed(context, 0);
  OperationState state(loc, "answer.is");
  state.addOperands(b.create<ComposeOp>(loc, factors).getResult());
  Operation *answer = b.create(state);
  if (failed(applyPatternsAndFoldGreedily(
          *module, isNormal ? rewriter.normal : rewriter.product)))
    return -1;

  SmallVector<Value> left{answer->getOperand(0)};
  if (auto product = left[0].getDefiningOp<ComposeOp>())
    left.assign(product.getFactors().begin(), product.getFactors().end());
  *out++ = left.size();
  for (Value f : left) {
    Operation *op = f.getDefiningOp();
    int64_t words[ANSWER] = {Given, placeOf(op->getLoc()), 0};
    // A weight's place is that of the first factor that has it.
    auto from = [](Value w) {
      return placeOf(cast<BlockArgument>(w).getLoc());
    };
    if (auto scale = dyn_cast<ScaleOp>(op)) {
      words[0] = Number;
      words[1] = bits(scale.getRe());
      words[2] = bits(scale.getIm());
    } else if (auto m = dyn_cast<MultiplyOp>(op)) {
      if (auto energy = m.getWeights().getDefiningOp<EnergyOp>())
        words[0] = Energy, words[1] = from(energy.getWeights());
    } else if (auto m = dyn_cast<MixOp>(op)) {
      if (auto gram = m.getWeights().getDefiningOp<GramOp>())
        words[0] = Gram, words[1] = from(gram.getMask()),
        words[2] = from(gram.getBasis());
    }
    out = std::copy(words, words + ANSWER, out);
  }
  module = nullptr; // before the weights it uses
  return 0;
}
