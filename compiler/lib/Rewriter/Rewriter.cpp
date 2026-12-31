//===- Rewriter.cpp - the rules, asked about a product as numbers ---------===//
//
// The one entry of rewrite_cpu.so.  src/mrlang/_rewrite.py describes the
// factors of a product, the rules of NormalRules.cpp rewrite it, and the answer
// says which factors are left and which are to be made from which.
//
// `in`: the number of factors, what is asked (1: the product is a normal
// operator; 2: the products are terms side by side, and then 4 where they read
// one input, 8 where they are added), then
// WORDS values for each factor in the order of the product (the last is applied
// first):
//
//   kind, adjoint, name, flags, rank of the input, rank of the output,
//   rank of the weights (without the axis of pairs), axis, and the real and imaginary parts of a number
//   (doubles)
//
// For a non-uniform transform the last four are the number of axes it
// transforms, those taken by parity and those that are periodic (a bit each),
// and nothing.
//
// A sum (asked 16) is a list of terms with their numbers in the last two values
// of the Term before each; a sum inside it stands between Open, which has its
// number, and Close.
//
// A transform has a bit for each of its axes in place of the rank of weights;
// kernels in k-space (GRAPPA) the number of theirs, and in place of `axis` the
// name of the weights that are their lattice.
//
// Pointwise weights have a bit in place of `axis` for each axis of the output
// they are alike along, where that is of interest, and a matrix across an axis,
// in the value after it, one for each axis of its weights.  A step along the readout
// has its axis there.  Weights on a lattice have the axis of the lines in place of `axis` and the
// other one, or a negative number, as an integer after it.
//
// Terms side by side come one after the other, a factor of kind Term before
// each.
//
// `name` is the same for factors that are one operator; `adjoint` says that a
// factor is the adjoint of the operator described.
//
// `out`: the number of factors, then ANSWER values for each: 0 and the place of
// the factor it is; 1, and the two halves of a number; 2, and the place of the
// coil maps whose energy it multiplies by; 3, and the places of the mask and the
// basis whose matrix a sample it is.  Of a convolution, each with whether the
// adjoint is meant: 4, zero-filling, and whether to the corner; 5, the transform,
// and whether it is centered; 6, the phase of a unit, and its axis; and 7, the
// weights, and whether they are a matrix across coefficients.  Before the factors
// that are summed over units comes 8, their number, and the axes taken by parity.
// Of terms side by side: 9, the place of the factor of the first term, and bits
// for whether each term has its own (1), whether it repeats the input (2) and
// whether it adds the terms up (4); 10, the place of a transform of samples that
// takes the weights of the terms as its basis.
// 11: nothing, the product is zero.
// Of a sum: 12, the number of terms and whether they are blocks laid out along
// an axis, then for each term 1 with its number and 0 with the place of the
// product it is among all that were given, which without a number of its own is
// what the number belongs to.  Or, for terms that share both ends, 1 and the number
// one, 19 and how many they are, and for each 1 with its number, 0 with the place
// of its product and 20 with where its weights begin among that one's factors and how
// many they are: in the first product the sum of the weights takes their place.
// 13: the coil maps and the kernels at these places as new maps; the
// next line has the place of the transform between them.
// Of a regular pattern: 14, its place, and which fold (0 both axes, 1 the lines,
// 2 the other axis, 3 the samples, 4 slices on each line) in the bits from 2 on, above whether it is the
// adjoint (1) and has the weights in it (2); 15, the weights on the lattice of the
// pattern at this place, and whether they are one number.  A transform that was
// made has its axes in the bits above the one for the adjoint.
// 16: the normal operator of the factor at this place, as it has one of its own.
// 21: weights that are the product of so many, whose places follow, each with whether its
// conjugate is meant.
// 22: the weights at this place between the operator after them and its adjoint, as that
// operator writes them.
// 23: as 3, with real weights in place of the mask and its adjoint.
// 24: the convolution that the step at this place is, and how many weights are in its
// function; then 5, the transform it takes, and the place of each of the weights.
// Asked for planes (32): 17, the axis of the volume that goes to the front and
// whether there is a zero-filling; then the places of the coil maps, the
// transform, the zero-filling and each factor between.
// Asked for items (64): 18 and the axis of the image that they are.
// Room for ROOM factors more than came in.  Returns 0, or -1 for a description it cannot read.
//
//===----------------------------------------------------------------------===//

#include "mrlang/Dialect/MRI/MRIDialect.h"
#include "mrlang/Dialect/MRI/MRIOps.h"
#include "mrlang/Dialect/MRI/Rules.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "llvm/ADT/StringSwitch.h"

#include <cstring>
#include <memory>
#include <mutex>

using namespace mlir;
using namespace mrlang::mri;

namespace {
enum { WORDS = 10, ANSWER = 3, ROOM = 16 };
enum Kind : int64_t {
  Opaque = 0,
  Multiply = 1,
  Fft = 2,
  Mix = 4,
  Scale = 5,
  Nufft = 6,
  Units = 7, // a sum over units somebody made
  Real = 8,
  Term = 9, // the factors of a term follow
  Zero = 11,
  Open = 12, // a sum inside the sum: its terms follow, up to
  Close = 13,
  Kernels = 14, // GRAPPA
  Regular = 15, // weights on a lattice
  Bands = 16,   // slices excited together
  Readout = 17, // a step along one axis that is a convolution of the image
};
enum Asked : int64_t {
  Normal = 1,
  Beside = 2,
  Repeats = 4,
  Adds = 8,
  Total = 16,
  Planes = 32,
  Items = 64
};
enum Flag : int64_t {
  Pairs = 1,      // Multiply
  Serves = 2,     // Multiply
  Fixed = 4,      // Multiply: may be made one with others; the axes it varies along
                  // are bits in the place of a number's real part
  Roomy = 8,      // Multiply: and may vary along the axes of all of them
  Taken = 16,     // Multiply: the operator after it, whose name is in the place of a
                  // number's imaginary part, can take it from between its adjoint
  Complex = 32,   // Multiply: Fixed, and not real
  Packed = 2,     // Mix
  Few = 4,        // Mix: several rows, and too few columns for its normal matrix to
                  // be the more to compute
  Isometry = 4,   // Opaque: A^H A is the identity
  Coisometry = 8, // Opaque: A A^H is
  Hermitian = 16, // Opaque: A is A^H
  Basis = 32,     // Nufft
  Centered = 64,  // Nufft
  Maps = 128,     // Units: may take coil maps
  Matrix = 256,   // Units: may take a matrix for every voxel, when Filled
  Filled = 512,   // Units: has coil maps inside
  Scaled = 1024,  // Real
  Unplanned = 2048, // Nufft: no grid was chosen for its normal
  Apart = 4096,     // Open: blocks, not added to each other
  Wrap = 8192,      // Kernels: they run over the edges of k-space
  Slices = 16384,   // Kernels: they take slices apart
  Normed = 32768,   // Opaque: A^H A has a form of its own
  Conormed = 65536, // Opaque: A A^H has
  AlongAxes = 131072, // Opaque: works along the axes it names alone
  Summable = 262144,  // Opaque: real weights of the form `axis` that may be added up
  Images = 524288,    // Units: take the images along the first axis one by one
  Shifted = 1,      // Regular: as in the dialect
  Together = 2,
  OtherVaries = 4,
  LinesVary = 8,
  Negative = 16,
  Moved = 1, // Bands: as in the dialect
  Even = 2,
};
enum Made : int64_t {
  Given = 0,
  Number = 1,
  Energy = 2,
  Gram = 3,
  Fill = 4,
  Fourier = 5,
  Phase = 6,
  Weights = 7,
  Sum = 8,
  Each = 9,
  Along = 10,
  Nothing = 11,
  Terms = 12,
  Merged = 13,
  Folded = 14,
  Held = 15,
  Own = 16,
  Flat = 17,
  Separate = 18,
  Joined = 19,
  Run = 20,
  Times = 21,
  Carried = 22,
  Weighed = 23,
  Convolved = 24,
};

struct Rewriter {
  MLIRContext context{MLIRContext::Threading::DISABLED};
  FrozenRewritePatternSet product, normal, sums, places, items;
  std::mutex busy;

  Rewriter() {
    context.allowUnregisteredDialects();
    context.loadDialect<MRIDialect>();
    RewritePatternSet some(&context), all(&context), adding(&context),
        flat(&context), separate(&context);
    populateProductRules(some);
    populateNormalRules(all);
    populateSumRules(adding);
    sums = std::move(adding);
    populatePlaceRules(flat);
    places = std::move(flat);
    populateItemRules(separate);
    items = std::move(separate);
    product = std::move(some);
    normal = std::move(all);
  }
};

/// Unlike the algebraic rules, slab loops mention concrete sizes. MLIR
/// interns types and attributes for the lifetime of a context. Retire this
/// one periodically so a long process need not keep every shape ever seen.
struct SlabRules {
  MLIRContext context{MLIRContext::Threading::DISABLED};
  FrozenRewritePatternSet patterns;
  unsigned calls = 0;

  SlabRules() {
    context.allowUnregisteredDialects();
    context.loadDialect<MRIDialect>();
    RewritePatternSet loops(&context);
    populateSlabRules(loops);
    patterns = std::move(loops);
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

SmallVector<int64_t> bitsOf(int64_t mask) {
  SmallVector<int64_t> out;
  for (int64_t axis = 0; axis < 64; ++axis)
    if (mask >> axis & 1)
      out.push_back(axis);
  return out;
}

/// The factors `f` stands for, as the answer has them.
void answered(Value f, SmallVectorImpl<int64_t> &out, int64_t &count) {
  const bool adjoint = bool(f.getDefiningOp<AdjointOp>());
  if (auto product = f.getDefiningOp<ComposeOp>()) {
    for (Value g : product.getFactors())
      answered(g, out, count);
    return;
  }
  Operation *op = f.getDefiningOp();
  Operation *plain =
      adjoint ? cast<AdjointOp>(op).getInput().getDefiningOp() : op;
  auto say = [&](int64_t what, int64_t a, int64_t b) {
    out.append({what, a, b});
    ++count;
  };
  // A weight's place is that of the first factor that has it.
  auto from = [](Value w) { return placeOf(cast<BlockArgument>(w).getLoc()); };
  if (auto merged = dyn_cast<MergedOp>(plain)) {
    auto place = [](Value v) { return placeOf(v.getDefiningOp()->getLoc()); };
    say(Merged, place(merged.getMaps()), place(merged.getKernels()));
    return say(Given, place(merged.getTransform()), 0);
  }
  if (auto flat = dyn_cast<FlatOp>(plain)) {
    int64_t also = 0; // a bit for each axis, above the one for the filling
    if (auto axes = flat.getAlso())
      for (int64_t axis : *axes)
        also |= 1 << axis;
    say(Flat, flat.getAxis(), also << 1 | bool(flat.getFill()));
    for (Value part : flat->getOperands())
      say(Given, placeOf(part.getDefiningOp()->getLoc()), 0);
    return;
  }
  if (auto items = dyn_cast<ItemsOp>(plain))
    return say(Separate, items.getAxis(), 0);
  if (isa<NormalOp>(plain))
    return say(Own, placeOf(plain->getLoc()), 0);
  if (auto carried = dyn_cast<CarriedOp>(plain)) {
    // The operator stands beside its weights, on their right.
    return say(Carried, placeOf(carried.getLoc()), 0);
  }
  if (auto convolve = dyn_cast<ConvolveOp>(plain)) {
    int64_t axes = 0;
    for (int64_t axis : convolve.getAxes())
      axes |= int64_t(1) << axis;
    say(Convolved, placeOf(convolve.getReadout().getDefiningOp()->getLoc()),
        convolve.getWeights().size());
    say(Fourier, 0, axes << 1);
    for (Value w : convolve.getWeights())
      say(Given, placeOf(w.getDefiningOp()->getLoc()), 0);
    return;
  }
  if (isa<ZeroOp>(plain))
    return say(Nothing, 0, 0);
  if (auto sum = dyn_cast<SumOp>(plain)) {
    say(Terms, sum.getTerms().size(), sum.getApart());
    for (auto [term, re, im] :
         llvm::zip_equal(sum.getTerms(), sum.getRe(), sum.getIm())) {
      say(Number, bits(llvm::APFloat(re)), bits(llvm::APFloat(im)));
      SumOp joined;
      if (auto product = term.getDefiningOp<ComposeOp>())
        for (Value f : product.getFactors())
          if (auto inner = f.getDefiningOp<SumOp>())
            joined = inner;
      if (!joined) {
        say(Given, placeOf(term.getLoc()), 0);
        continue;
      }
      say(Joined, joined.getTerms().size(), 0);
      for (auto [one, a, b] : llvm::zip_equal(
               joined.getTerms(), joined.getRe(), joined.getIm())) {
        auto run = one.getDefiningOp()->getAttrOfType<DenseI64ArrayAttr>("run");
        say(Number, bits(llvm::APFloat(a)), bits(llvm::APFloat(b)));
        say(Given, placeOf(one.getLoc()), 0);
        say(Run, run[0], run[1]);
      }
    }
    return;
  }
  if (auto units = dyn_cast<UnitsOp>(plain)) {
    if (!units.getBody().getDefiningOp<OpaqueOp>()) {
      int64_t parity = 0, inside = 0;
      for (int64_t axis : units.getParity())
        parity |= int64_t(1) << axis;
      say(Sum, 0, parity);
      const size_t at = out.size() - 2;
      answered(units.getBody(), out, inside);
      out[at] = inside;
      count += inside;
      return;
    }
  } else if (auto each = dyn_cast<EachOp>(plain)) {
    return say(Each, placeOf(each.getLoc()),
               (each.getOf().size() > 1) | each.getRepeat() << 1 |
                   each.getSum() << 2);
  } else if (auto nufft = dyn_cast<NufftOp>(plain)) {
    if (!nufft.getAlong().empty())
      return say(Along, placeOf(nufft.getLoc()), 0);
  } else if (auto pad = dyn_cast<PadOp>(plain)) {
    return say(Fill, pad.getCorner(), adjoint);
  } else if (auto phase = dyn_cast<PhaseOp>(plain)) {
    return say(Phase, phase.getAxis(), adjoint);
  } else if (auto fft = dyn_cast<FFTOp>(plain)) {
    if (!fft->hasAttr("id")) {
      int64_t axes = 0;
      for (int64_t axis : fft.getAxes())
        axes |= int64_t(1) << axis;
      return say(Fourier, fft.getCentered(), adjoint | axes << 1);
    }
  } else if (auto fold = dyn_cast<FoldOp>(plain)) {
    auto places = fold.getTo().getDefiningOp<PlacesOp>();
    const int64_t of = llvm::StringSwitch<int64_t>(places.getOf())
                           .Case("both", 0)
                           .Case("lines", 1)
                           .Case("other", 2)
                           .Case("bands", 4)
                           .Default(3);
    return say(Folded, placeOf(fold.getLoc()),
               adjoint | places.getWeighted() << 1 | of << 2);
  } else if (auto scale = dyn_cast<ScaleOp>(plain)) {
    return say(Number, bits(scale.getRe()), bits(scale.getIm()));
  } else if (auto m = dyn_cast<MultiplyOp>(plain)) {
    if (auto energy = m.getWeights().getDefiningOp<EnergyOp>())
      return say(Energy, from(energy.getWeights()), 0);
    if (auto times = m.getWeights().getDefiningOp<TimesOp>()) {
      say(Times, times.getWeights().size(), 0);
      for (auto [w, turned] : llvm::zip_equal(times.getWeights(), times.getAdjoint()))
        say(Given, from(w), turned);
      return;
    }
    if (m.getWeights().getDefiningOp<TransferOp>())
      return say(Weights, 0, 0);
    if (auto held = m.getWeights().getDefiningOp<HeldOp>())
      return say(Held, placeOf(m.getLoc()), held.getOne());
  } else if (auto m = dyn_cast<MixOp>(plain)) {
    if (auto gram = m.getWeights().getDefiningOp<GramOp>())
      return say(gram.getOnce() ? Weighed : Gram, from(gram.getMask()), from(gram.getBasis()));
    if (m.getWeights().getDefiningOp<TransferOp>())
      return say(Weights, 1, 0);
  }
  say(Given, placeOf(op->getLoc()), 0);
}

/// A tensor of `rank` unknown sizes, but one along the axes of `ones`.
RankedTensorType tensor(int64_t rank, Type element, int64_t ones = 0) {
  SmallVector<int64_t> sizes(rank, ShapedType::kDynamic);
  for (int64_t axis : bitsOf(ones))
    if (axis < rank)
      sizes[axis] = 1;
  return RankedTensorType::get(sizes, element);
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
  const int64_t asked = *in++;
  if (count < 1)
    return -1;

  // The weights are arguments of a block of their own, which goes after the
  // module that uses them.
  Block weights;
  OwningOpRef<ModuleOp> module = ModuleOp::create(UnknownLoc::get(context));
  OpBuilder b = OpBuilder::atBlockEnd(module->getBody());
  Type real32 = b.getF32Type(), complex64 = ComplexType::get(real32);
  llvm::SmallDenseMap<int64_t, Value, 8> named, others;
  SmallVector<Value> factors, terms;
  // The sums that are open, the outermost first, and the product a term is.
  struct Adding {
    SmallVector<Value> of;
    SmallVector<double> re, im;
    LinopType type;
    bool apart;
  };
  SmallVector<Adding> adding;
  const bool total = asked & Total;
  int64_t leaves = 0, opened = -1;
  auto ended = [&]() { // the product of the factors so far is a term
    if (opened < 0)
      return true;
    if (factors.empty())
      return false;
    adding.back().of.push_back(b.create<ComposeOp>(
        placed(context, leaves++), factors));
    factors.clear();
    opened = -1;
    return true;
  };

  for (int64_t place = 0; place < count; ++place, in += WORDS) {
    const int64_t kind = in[0], name = in[2], flags = in[3];
    for (int k : {4, 5, 6})
      if (in[k] < 0 || (in[k] > 64 && (k < 6 || kind != Fft)))
        return -1;
    Location loc = placed(context, place);
    if (kind == Term && !total) {
      if (!(asked & Beside) || (place && factors.empty()))
        return -1;
      if (place)
        terms.push_back(b.create<ComposeOp>(loc, factors));
      factors.clear();
      continue;
    }
    auto type = LinopType::get(context, tensor(in[4], complex64),
                               tensor(in[5], complex64));
    if (total && (kind == Term || kind == Open || kind == Close)) {
      if (!ended())
        return -1;
      if (kind == Close) {
        if (adding.size() < 2 || adding.back().of.empty())
          return -1;
        Adding one = adding.pop_back_val();
        adding.back().of.push_back(b.create<SumOp>(
            loc, one.type, one.of, one.re, one.im, one.apart));
        continue;
      }
      if (adding.empty())
        adding.push_back({{}, {}, {}, type, false});
      adding.back().re.push_back(real(in[8]));
      adding.back().im.push_back(real(in[9]));
      if (kind == Open)
        adding.push_back({{}, {}, {}, type, bool(flags & Apart)});
      else
        opened = place;
      continue;
    }
    // The axes pointwise weights are alike along.
    const int64_t ones =
        kind == Multiply ? in[7] >> std::max<int64_t>(in[5] - in[6], 0)
        : kind == Mix    ? in[8]
                         : 0;
    auto weight = [&]() {
      Value &w = named[name];
      if (w)
        return w;
      RankedTensorType type =
          tensor(in[6], kind == Multiply && (flags & Complex) ? complex64 : real32, ones);
      if (kind == Multiply && (flags & Pairs)) { // re and im along an axis at the end
        SmallVector<int64_t> sizes(type.getShape());
        sizes.push_back(2);
        type = RankedTensorType::get(sizes, real32);
      }
      return w = weights.addArgument(type, loc);
    };
    auto flag = [&](int64_t which) {
      return (flags & which) ? b.getUnitAttr() : UnitAttr();
    };
    Value f;
    switch (kind) {
    case Multiply:
      f = b.create<MultiplyOp>(loc, type, weight(), flag(Pairs), UnitAttr(), flag(Serves));
      if (flags & Fixed)
        f.getDefiningOp()->setAttr("varies", b.getI64IntegerAttr(in[8]));
      if (flags & Roomy)
        f.getDefiningOp()->setAttr("roomy", b.getUnitAttr());
      if (flags & Taken)
        f.getDefiningOp()->setAttr("carried", b.getI64IntegerAttr(in[9]));
      break;
    case Mix:
      f = b.create<MixOp>(loc, type, weight(), Value(),
                          b.getI64IntegerAttr(in[7]),
                          b.getBoolAttr(flags & Packed));
      if (flags & Few)
        f.getDefiningOp()->setAttr("few", b.getUnitAttr());
      break;
    case Fft: // two of other sizes are not one operator: hence the name
      f = b.create<FFTOp>(loc, type, b.getDenseI64ArrayAttr(bitsOf(in[6])),
                          flag(Centered), UnitAttr());
      f.getDefiningOp()->setAttr("id", b.getI64IntegerAttr(name));
      break;
    case Scale:
      f = b.create<ScaleOp>(loc, type, llvm::APFloat(real(in[8])),
                            llvm::APFloat(real(in[9])));
      break;
    case Nufft: {
      SmallVector<int64_t> axes;
      for (int64_t axis = in[4] - in[6]; axis < in[4]; ++axis)
        axes.push_back(axis);
      if (axes.empty() || axes.front() < ((flags & Basis) ? 1 : 0))
        return -1;
      Value &size = others[name]; // stands for all of them
      if (!size)
        size = weights.addArgument(b.getIndexType(), loc);
      f = b.create<NufftOp>(loc, type, weight(),
                            SmallVector<Value>(
                                (flags & Unplanned) ? 0 : in[4] * 2, size),
                            /*along=*/ValueRange(), axes,
                            bitsOf(in[7]), bitsOf(in[8]), bool(flags & Basis),
                            bool(flags & Centered));
      break;
    }
    case Kernels: {
      Value &lattice = named[in[7]]; // a mask with these values, or its own
      if (!lattice)
        lattice = weights.addArgument(tensor(in[6], real32), loc);
      f = b.create<KernelsOp>(loc, type, name, lattice, in[6],
                              bool(flags & Wrap), bool(flags & Slices));
      break;
    }
    case Regular:
      f = b.create<RegularOp>(loc, type, weight(), in[8], in[7],
                              bool(flags & Shifted), bool(flags & Together),
                              bool(flags & OtherVaries),
                              bool(flags & LinesVary),
                              bool(flags & Negative));
      break;
    case Bands:
      f = b.create<BandsOp>(loc, type, weight(), in[7], bool(flags & Moved),
                            bool(flags & Even));
      break;
    case Readout:
      f = b.create<ReadoutOp>(loc, type, name, in[7]);
      break;
    case Units: {
      Value body = b.create<OpaqueOp>(loc, type, name, false, false, false,
                                        false, false, DenseI64ArrayAttr());
      f = b.create<UnitsOp>(loc, type, body, ArrayRef<int64_t>(),
                            bool(flags & Maps), bool(flags & Matrix),
                            bool(flags & Filled), bool(flags & Images));
      break;
    }
    case Real: {
      Value &count = named[name];
      if (!count)
        count = weights.addArgument(b.getIndexType(), loc);
      Value &scale = others[name];
      if ((flags & Scaled) && !scale)
        scale = weights.addArgument(tensor(1, complex64), loc);
      f = b.create<RealPartOp>(loc, type, count, scale);
      break;
    }
    case Zero:
      f = b.create<ZeroOp>(loc, type);
      break;
    default:
      f = b.create<OpaqueOp>(loc, type, name, bool(flags & Isometry),
                             bool(flags & Coisometry),
                             bool(flags & Hermitian), bool(flags & Normed),
                             bool(flags & Conormed),
                             (flags & AlongAxes)
                                 ? b.getDenseI64ArrayAttr(bitsOf(in[7]))
                                 : DenseI64ArrayAttr());
      if (flags & Summable)
        f.getDefiningOp()->setAttr("weights", b.getI64IntegerAttr(in[7]));
    }
    factors.push_back(in[1] ? b.create<AdjointOp>(loc, f).getResult() : f);
  }

  // An operation nobody knows is never dropped, and so keeps the answer.
  Location loc = placed(context, 0);
  OperationState state(loc, "answer.is");
  Value product;
  if (total) {
    if (!ended() || adding.size() != 1)
      return -1;
    Adding &one = adding.front();
    product =
        b.create<SumOp>(loc, one.type, one.of, one.re, one.im, one.apart);
  } else if (factors.empty()) {
    return -1;
  } else {
    product = b.create<ComposeOp>(loc, factors);
  }
  if (asked & Beside) {
    terms.push_back(product);
    product = b.create<BatchOp>(loc, product.getType(), terms,
                                bool(asked & Repeats), bool(asked & Adds));
  }
  state.addOperands(product);
  Operation *answer = b.create(state);
  if (failed(applyPatternsAndFoldGreedily(
          *module, total              ? rewriter.sums
                   : (asked & Planes) ? rewriter.places
                   : (asked & Items)  ? rewriter.items
                   : (asked & Normal) ? rewriter.normal
                                      : rewriter.product)))
    return -1;

  SmallVector<int64_t> words;
  int64_t left = 0;
  answered(answer->getOperand(0), words, left);
  if (left > count + ROOM)
    return -1;
  *out++ = left;
  std::copy(words.begin(), words.end(), out);
  module = nullptr; // before the weights it uses
  return 0;
}

/// Restriction declarations in application order: five capability words,
/// input and output ranks, then their extents. Return the Walk binding
/// (cut_places in runtime/python/planner.h), 0 for whole, -1 for bad input.
extern "C" MRLANG_EXPORT int64_t
mrlang_cpu_slabs(const int64_t *in, int64_t words, int64_t *out) {
  struct Cache {
    std::mutex busy;
    std::unique_ptr<SlabRules> rules;
  };
  static Cache &cache = *new Cache;
  std::lock_guard<std::mutex> alone(cache.busy);
  if (!cache.rules || cache.rules->calls == 1024)
    cache.rules = std::make_unique<SlabRules>();
  ++cache.rules->calls;
  auto *context = &cache.rules->context;
  Location loc = UnknownLoc::get(context);
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  OpBuilder b = OpBuilder::atBlockEnd(module->getBody());
  auto element = ComplexType::get(b.getF32Type());
  SmallVector<Value> factors;
  while (words > 0) {
    if (words < 7 || in[5] < 0 || in[6] < 0 || in[5] > words - 7 ||
        in[6] > words - 7 - in[5])
      return -1;
    auto size = 7 + in[5] + in[6];
    if (std::any_of(in + 7, in + size, [](int64_t n) { return n < 0; }))
      return -1;
    auto domain = RankedTensorType::get(ArrayRef<int64_t>(in + 7, in[5]), element);
    auto image = RankedTensorType::get(ArrayRef<int64_t>(in + 7 + in[5], in[6]), element);
    if (!factors.empty() &&
        cast<LinopType>(factors.back().getType()).getCodomain() != domain)
      return -1;
    auto type = LinopType::get(context, domain, image);
    auto f = b.create<OpaqueOp>(loc, type, factors.size(), false, false, false,
                                 false, false, DenseI64ArrayAttr());
    f->setAttr("mri.restrict", b.getDenseI64ArrayAttr(ArrayRef<int64_t>(in, 5)));
    factors.push_back(f);
    words -= size;
    in += size;
  }
  if (factors.empty())
    return -1;
  std::reverse(factors.begin(), factors.end());
  OperationState state(loc, "answer.is");
  state.addOperands(b.create<ComposeOp>(loc, factors).getResult());
  Operation *answer = b.create(state);
  if (failed(applyPatternsAndFoldGreedily(*module, cache.rules->patterns)))
    return -1;

  Value product = answer->getOperand(0);
  auto each = product.getDefiningOp<EachOp>();
  int64_t begin = 0;
  if (!each) {
    auto composed = product.getDefiningOp<ComposeOp>();
    if (!composed)
      return -1;
    for (Value v : llvm::reverse(composed.getFactors())) {
      each = v.getDefiningOp<EachOp>();
      if (each)
        break;
      ++begin;
    }
  }
  if (!each)
    return 0;
  if (failed(each.verify()))
    return -1;
  auto slab = *each.getSlab();
  out[0] = begin;
  out[1] = begin + each.getOf().size();
  out[2] = begin + slab[1];
  out[3] = begin + slab[2];
  out[4] = slab[0];
  out[5] = !each.getRepeat();
  out[6] = each.getSum();
  return 1;
}
