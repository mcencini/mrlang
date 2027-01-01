//===- EmitLines.cpp - fused line-transform kernels for CUDA ---------------===//
//
// A product in which a transform over the last axes of a zero-filled grid
// sits between factors that act an entry at a time is written out as CUDA
// C++: the transform is split into passes along one axis each, and every
// neighbouring factor becomes part of the pass next to it -- what a pass
// loads (a multiplication by a coil map, the zero-fill), what the innermost
// pass does between its transform and the transform back (the function), and
// what the last pass stores (the crop, the conjugate map, the sum over
// coils).  The templates it instantiates are runtime/cuda/lines/lines.cuh;
// the schedule is that of bartorch's octet kernels (src/csrc/ops/octet.cu),
// derived here from the product instead of written for one case.
//
// See docs/design/fused-line-transforms.md.
//
//===----------------------------------------------------------------------===//

#include "common/rules.h"
#include "mrlang/Dialect/MRI/MRIOps.h"
#include "mrlang/Dialect/MRI/Passes.h"

#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Support/xxhash.h"

#include <string>

namespace rules = mrlang::rules;
using namespace mlir;
using namespace mrlang::mri;

namespace {

/// A factor that acts on one entry at a time, as the kernels will see it.
struct Pointwise {
  unsigned arg = 0;       // which argument of the function holds the weights
  unsigned rank = 0;      // of the weights
  bool complex = false;   // complex<f32>, else a real type
  bool bf16 = false;
  bool pairs = false;     // complex, stored as pairs of bfloat16
  bool conj = false;      // the adjoint of a multiplication
  bool each = false;      // an entry of its second axis serves several coefficients
  // For each transformed axis, the weights' own axis along it, or -1 where
  // they do not vary along it (an axis of length one, or none): a ramp along
  // one axis is such a weight.
  int along[3] = {-1, -1, -1};
  bool partial = false;
  // Maps made of their k-space kernels (`madeOf`): `arg` holds those, and these are
  // the matrices, an axis each.
  SmallVector<int, 3> made;
};

/// One factor of the product, in the order of application.
struct Factor {
  Operation *op;
  bool adjoint;
};

void flatten(Value linop, bool adjoint, SmallVectorImpl<Factor> &out) {
  Operation *def = linop.getDefiningOp();
  if (auto a = dyn_cast_or_null<AdjointOp>(def))
    return flatten(a.getInput(), !adjoint, out);
  if (auto c = dyn_cast_or_null<ComposeOp>(def)) {
    SmallVector<Value> order(c.getFactors().begin(), c.getFactors().end());
    if (!adjoint)
      std::reverse(order.begin(), order.end());
    for (Value f : order)
      flatten(f, adjoint, out);
    return;
  }
  out.push_back({def, adjoint});
}

/// The position among the function's arguments of the value a tensor or an
/// index was read from, or -1.
int argumentOf(Value v) {
  if (auto t = v.getDefiningOp<bufferization::ToTensorOp>())
    v = t.getMemref();
  if (auto arg = dyn_cast<BlockArgument>(v))
    return static_cast<int>(arg.getArgNumber());
  return -1;
}

/// The factors as runtime/common/rules.h has them.
std::vector<rules::Factor> described(ArrayRef<Factor> factors) {
  std::vector<rules::Factor> all;
  for (const Factor &f : factors) {
    rules::Factor r;
    r.adjoint = f.adjoint;
    if (auto p = dyn_cast<PadOp>(f.op)) {
      r.kind = rules::Kind::Pad;
      r.corner = p.getCorner();
      r.wraps = p.getWraps();
    } else if (auto t = dyn_cast<FFTOp>(f.op)) {
      r.kind = rules::Kind::FFT;
      r.centred = t.getCentered();
      r.inverse = t.getInverse();
      r.axes.assign(t.getAxes().begin(), t.getAxes().end());
    } else if (auto m = dyn_cast<MixOp>(f.op)) {
      r.kind = m.getOver() ? rules::Kind::Other : rules::Kind::Mix;
      r.packed = m.getPacked();
    } else if (isa<MultiplyOp>(f.op)) {
      r.kind = rules::Kind::Multiply;
    } else if (isa<RealPartOp>(f.op)) {
      r.kind = rules::Kind::RealPart;
    } else if (isa<JointOp>(f.op)) {
      r.kind = rules::Kind::Joint;
    } else if (auto ramp = dyn_cast<RampOp>(f.op)) {
      r.kind = rules::Kind::Ramp;
      r.axes = {static_cast<int64_t>(ramp.getAxis())};
    } else if (isa<GridOp>(f.op)) {
      r.kind = rules::Kind::Grid;
    } else if (auto ramp = dyn_cast<DualRampOp>(f.op)) {
      r.kind = rules::Kind::Ramp;
      r.axes = {static_cast<int64_t>(ramp.getAxis())};
    }
    all.push_back(std::move(r));
  }
  return all;
}

/// What a product becomes, built by taking its factors one at a time in
/// the order they are applied.  Each factor is absorbed by a rule, or the
/// product is not one this pass writes:
///
///  - a multiplication before any transform joins what the first pass
///    loads; after the last transform, what the last pass stores; after a
///    forward transform it waits, and becomes the middle of one kernel if
///    the transform back follows, or part of the store if nothing does;
///  - a zero-fill at the end of the axes joins the forward transform that
///    follows it (lines are read short), a crop the transform back before it
///    (lines are written short);
///  - a transform over several axes is a line transform along each; one
///    followed by its own adjoint, with only waiting factors between, shares
///    the pass along the innermost axis with it;
///  - a packed matrix after a forward transform waits as the multiplications
///    do, alone.
///  - a transform along other axes after one that stands alone is a stage
///    of its own: what waited is stored by the stage before (wave encoding:
///    along the readout, the wave's phase, along the phase encodes);
///  - a centred zero-fill before the first transform is part of what the
///    first pass loads, a centred crop after the last of what the last
///    stores, and multiplications after the crop follow it there;
///  - the Jacobian of a signal model before everything else, a full matrix
///    for every voxel, is part of what the first pass loads, and its adjoint
///    after a transform and its adjoint part of what the last one stores;
///    so is the derivative by the parameters and the coil maps together
///    (mri.joint), which makes the coil axis itself;
///  - a full matrix onto the samples, weights there and its adjoint are the
///    middle between a transform and its adjoint, as a packed matrix is.
struct Stage {
  mutable FFTOp fft;
  SmallVector<Factor> after;
  bool back = false; // the transform's adjoint
  // The matrix where the chain turns: packed, or one onto the samples and
  // its adjoint with `after` between.
  mutable MixOp mix, up;
};

struct Plan {
  enum Lines { None, Forward, Inverse, Both };

  SmallVector<Factor> load, waiting, store, tail;
  SmallVector<Stage> stages;
  PadOp resize, crop;
  PadOp fill;
  FFTOp fft;
  MixOp mix;
  MixOp down, up;   // a matrix onto the samples, and its adjoint
  MixOp into, from; // the matrix loaded through, and its adjoint
  JointOp joint;    // or a derivative by parameters and coil maps
  RealPartOp real, realBack;
  Lines lines = None;
  bool cropped = false;
  int scale = -1; // the argument that multiplies the real maps

  /// The rules are those of runtime/common/rules.h, which the run time
  /// asks too: the factors are described to them, and what they answer by
  /// place in the product is read back as operations.
  bool take(ArrayRef<Factor> factors) {
    const std::vector<rules::Factor> all = described(factors);
    rules::Lines found;
    if (!found.take(all))
      return false;

    auto some = [&](const std::vector<int> &from, SmallVectorImpl<Factor> &to) {
      for (int i : from)
        to.push_back(factors[i]);
    };
    some(found.load, load);
    some(found.waiting, waiting);
    some(found.store, store);
    some(found.tail, tail);
    for (const rules::Stage &st : found.stages) {
      stages.push_back({cast<FFTOp>(factors[st.fft].op), {}, factors[st.fft].adjoint});
      some(st.after, stages.back().after);
      if (st.mix >= 0)
        stages.back().mix = cast<MixOp>(factors[st.mix].op);
      if (st.down >= 0) {
        stages.back().mix = cast<MixOp>(factors[st.down].op);
        stages.back().up = cast<MixOp>(factors[st.up].op);
      }
    }
    if (found.resize >= 0)
      resize = cast<PadOp>(factors[found.resize].op);
    if (found.crop >= 0)
      crop = cast<PadOp>(factors[found.crop].op);
    if (found.fill >= 0)
      fill = cast<PadOp>(factors[found.fill].op);
    if (found.fft >= 0)
      fft = cast<FFTOp>(factors[found.fft].op);
    if (found.mix >= 0)
      mix = cast<MixOp>(factors[found.mix].op);
    if (found.down >= 0) {
      down = cast<MixOp>(factors[found.down].op);
      up = cast<MixOp>(factors[found.up].op);
    }
    if (found.into >= 0 && isa<JointOp>(factors[found.into].op)) {
      joint = cast<JointOp>(factors[found.into].op);
      auto back = cast<JointOp>(factors[found.from].op);
      for (auto [a, b] : llvm::zip(joint->getOperands(), back->getOperands()))
        if (argumentOf(a) < 0 || argumentOf(a) != argumentOf(b))
          return false;
    } else {
      if (found.into >= 0)
        into = cast<MixOp>(factors[found.into].op);
      if (found.from >= 0)
        from = cast<MixOp>(factors[found.from].op);
    }
    if (found.real_in >= 0) {
      real = cast<RealPartOp>(factors[found.real_in].op);
      realBack = cast<RealPartOp>(factors[found.real_out].op);
      if (argumentOf(real.getCount()) < 0 || argumentOf(realBack.getCount()) < 0)
        return false;
      if (real.getScale()) {
        // The same scale back, and as an adjoint.
        scale = argumentOf(real.getScale());
        if (scale < 0 || !realBack.getScale() || argumentOf(realBack.getScale()) != scale ||
            factors[found.real_in].adjoint || !factors[found.real_out].adjoint)
          return false;
        auto c = dyn_cast<ComplexType>(
            cast<RankedTensorType>(real.getScale().getType()).getElementType());
        if (!c || !c.getElementType().isF32())
          return false;
      } else if (realBack.getScale()) {
        return false;
      }
    }
    lines = static_cast<Lines>(found.lines);
    cropped = found.cropped;
    return true;
  }
};

/// A multiplication as the kernels will read it: its weights cover the `d`
/// transformed axes, or some of them (an axis of static length one is
/// broadcast), and any of the axes before, of data of rank `rank`.
bool pointwiseOf(const Factor &f, unsigned d, unsigned rank, Pointwise &p, bool served = false) {
  auto m = dyn_cast<MultiplyOp>(f.op);
  if (!m || (m.getEach() && !served))
    return false;
  p.each = m.getEach();
  int arg = argumentOf(m.getWeights());
  if (arg < 0)
    return false;
  auto wtype = cast<RankedTensorType>(m.getWeights().getType());
  Type elem = wtype.getElementType();
  p.arg = arg;
  p.rank = wtype.getRank();
  p.conj = f.adjoint;
  if (m.getPairs()) {
    // (re, im) along one more axis, the innermost (mr.Coils in half
    // precision).
    if (!elem.isBF16() || p.rank < 1)
      return false;
    p.rank -= 1;
    p.pairs = p.complex = true;
  }
  if (auto c = dyn_cast<ComplexType>(elem)) {
    p.complex = true;
    if (!c.getElementType().isF32())
      return false;
  } else if (elem.isBF16()) {
    p.bf16 = !p.pairs;
  } else if (!elem.isF32()) {
    return false;
  }
  for (unsigned i = 0; i < d; ++i) {
    int k = static_cast<int>(p.rank) - static_cast<int>(d) + static_cast<int>(i);
    if (k >= 0 && wtype.isDynamicDim(k))
      p.along[i] = k;
    else if (k >= 0 && wtype.getDimSize(k) != 1)
      return false;
    else
      p.partial = true;
  }
  return p.rank <= rank;
}

const char *ctypeOf(const Pointwise &p) {
  return p.pairs ? "__nv_bfloat16" : p.complex ? "cplx" : p.bf16 ? "__nv_bfloat16" : "float";
}

/// The coordinates c0.. along the transformed axes of place g in a grid of
/// the sizes `sizes`.
void emitCoordinates(raw_ostream &os, unsigned d, const char *sizes) {
  os << "\t\tconst size_t c" << d - 1 << " = g % " << sizes << "[" << d - 1 << "];\n";
  if (d == 2)
    os << "\t\tconst size_t c0 = g / " << sizes << "[1];\n";
  else if (d == 3)
    os << "\t\tconst size_t c1 = (g / " << sizes << "[2]) % " << sizes << "[1];\n"
       << "\t\tconst size_t c0 = g / ((size_t)" << sizes << "[2] * " << sizes << "[1]);\n";
  for (unsigned i = 0; i < d; ++i)
    os << "\t\t(void)c" << i << ";\n";
}

/// Where the kernel of a product keeps its weights: the argument's own field, or a slot
/// of `Frame` (lines.cuh), which the passes of all products have alike.  What a pass loads
/// with has the slots from 0 on, the middle those from 2 on and the store those from 4 on:
/// a pass is the same text then, whatever stands in the others.
struct Slots {
  bool on = false;
  SmallVector<std::pair<unsigned, unsigned>, 8> of;

  static constexpr unsigned MOST = 8; // `w` of Frame
  bool taken(unsigned slot) const {
    return llvm::any_of(of, [&](auto s) { return s.second == slot; });
  }
  /// False where there is no slot left.
  bool give(unsigned arg, unsigned from) {
    if (llvm::any_of(of, [&](auto s) { return s.first == arg; }))
      return true;
    for (unsigned k = 0; k < MOST; ++k)
      if (const unsigned slot = (from + k) % MOST; !taken(slot)) {
        of.push_back({arg, slot});
        return true;
      }
    return false;
  }
  std::string field(unsigned arg) const {
    if (on)
      for (auto [a, slot] : of)
        if (a == arg)
          return "w[" + std::to_string(slot) + "]";
    return "w" + std::to_string(arg);
  }
  std::string read(const Pointwise &p, const char *run = "r") const {
    const std::string at = std::string(run) + "." + field(p.arg);
    return on ? "((const " + std::string(ctypeOf(p)) + "*)" + at + ")" : at;
  }
};

/// The operations of passes, under a name that is made of their text: two products with
/// the same one share its kernels (tools/build_lines.py).  They are written into
/// `mrlang_passes`, and the product's own namespace `space` has them as what they are
/// there, In or Mid.
class Shared {
public:
  Shared(std::string &text, std::string space, bool on, std::string frame = "Frame")
      : text(text), space(std::move(space)), frame(std::move(frame)), on(on) {
    if (on)
      text += "using Run = " + this->frame + ";\n\n";
  }

  /// The text from `from` on is the definition of `name`.
  void define(size_t from, StringRef name) {
    if (!on)
      return;
    std::string body = text.substr(from);
    text.resize(from);
    for (const auto &[mine, theirs] : names)
      body = renamed(body, mine, theirs);
    body = renamed(renamed(body, "Run", frame), name.str(), "@");
    const std::string whole =
        name.str() + "_" + llvm::utohexstr(llvm::xxh3_64bits(StringRef(body)), /*LowerCase=*/true, 16);
    body = llvm::join(llvm::split(StringRef(body), '@'), whole);
    text += "} // namespace\n\n#ifndef MRLANG_HAS_" + whole + "\n#define MRLANG_HAS_" + whole +
            "\nnamespace mrlang_passes MRLANG_LOCAL {\n\n" + StringRef(body).trim('\n').str() +
            "\n\n} // namespace mrlang_passes\n#endif /* " + whole + " */\n\nnamespace " + space +
            " MRLANG_LOCAL {\n\nusing " + name.str() + " = mrlang_passes::" + whole + ";\n\n";
    names.push_back({name.str(), whole});
  }
  /// `name` as the launches are told of it, outside of any namespace.
  std::string operator()(StringRef name) const {
    for (const auto &[mine, theirs] : names)
      if (mine == name)
        return "mrlang_passes::" + theirs;
    return space + "::" + name.str();
  }

private:
  static bool word(char c) { return llvm::isAlnum(c) || c == '_'; }
  static std::string renamed(const std::string &body, const std::string &from, const std::string &to) {
    std::string out;
    size_t done = 0;
    for (size_t at = body.find(from); at != std::string::npos; at = body.find(from, at + 1)) {
      const size_t end = at + from.size();
      if ((at > 0 && word(body[at - 1])) || (end < body.size() && word(body[end])))
        continue;
      out += body.substr(done, at - done) + to;
      done = end;
    }
    return out + body.substr(done);
  }

  std::string &text;
  std::string space, frame;
  bool on;
  SmallVector<std::pair<std::string, std::string>, 8> names;
};

/// v times the weight at place g, or at its coordinates where the weight
/// does not vary along every transformed axis.
void emitWeight(raw_ostream &os, unsigned d, const char *sizes, const Pointwise &p, const Slots &slots = {}) {
  std::string at = "g";
  if (p.partial) {
    at = "0";
    for (unsigned i = 0; i < d; ++i)
      if (p.along[i] >= 0)
        at = "(" + at + ") * " + sizes + "[" + std::to_string(i) + "] + c" + std::to_string(i);
  }
  std::string w = p.pairs ? "pair_of(" + slots.read(p) + ", " + at + ")" : slots.read(p) + "[" + at + "]";
  if (!p.made.empty())
    w = "map_at(r.w" + std::to_string(p.arg) + ", map, c0, c1, c2)";
  if (p.complex)
    os << "\t\tv = " << (p.conj ? "cmulc" : "cmul") << "(v, " << w << ");\n";
  else
    os << "\t\tv = cscale(v, widen(" << w << "));\n";
}

/// A map that is made may be handed to a load or a store, which else makes it (`map_at`,
/// half_made.cuh): what stands in front of the function, and its last argument.
bool anyMade(ArrayRef<Pointwise> ps) {
  return llvm::any_of(ps, [](const Pointwise &p) { return !p.made.empty(); });
}
const char *mapTemplate(ArrayRef<Pointwise> ps) { return anyMade(ps) ? "\ttemplate <class Map = Here>\n" : ""; }
const char *mapArgument(ArrayRef<Pointwise> ps) { return anyMade(ps) ? ", Map map = {}" : ""; }

/// The maps that a pass may make for eight voxels at once, where they are the only ones.
void emitMaps(raw_ostream &os, ArrayRef<Pointwise> ps) {
  int arg = -1;
  for (const Pointwise &p : ps) {
    if (p.made.empty() || arg == static_cast<int>(p.arg))
      continue;
    if (arg >= 0)
      return;
    arg = p.arg;
  }
  if (arg >= 0)
    os << "\tMRLANG_DEVICE const HalfMade& maps() const { return r.w" << arg << "; }\n";
}

/// The kernel's signature: the arguments of the function it stands for, a
/// memref as two pointers, an offset, its sizes and its strides.
void emitSignature(raw_ostream &os, func::FuncOp fn) {
  os << "extern \"C\" int " << fn.getSymName() << "(";
  FunctionType type = fn.getFunctionType();
  for (unsigned a = 0; a < type.getNumInputs(); ++a) {
    if (a)
      os << ", ";
    if (auto mt = dyn_cast<MemRefType>(type.getInput(a))) {
      os << "void* b" << a << ", void* a" << a << ", int64_t o" << a;
      for (int64_t k = 0; k < mt.getRank(); ++k)
        os << ", int64_t z" << a << "_" << k;
      for (int64_t k = 0; k < mt.getRank(); ++k)
        os << ", int64_t t" << a << "_" << k;
    } else {
      os << "int64_t a" << a;
    }
  }
  os << ")\n";
}

/// Every kernel of a zero-filled product and back takes its sizes from one end.  The
/// sizes of the other are arguments of their own, and need not be the same: an image
/// may go to one of another size.  Then the kernel is not for it, nor where an axis that
/// no transform goes along is zero-filled.
void emitAlike(raw_ostream &os, func::FuncOp fn) {
  SmallVector<Factor> factors;
  fn.walk([&](ApplyOp op) { flatten(op.getOp(), false, factors); });
  auto same = [&](Value x, Value y) {
    int a = argumentOf(x), b = argumentOf(y);
    if (a >= 0 && b >= 0 && a != b)
      os << "\tif (a" << a << " != a" << b << ")\n\t\treturn 1;\n";
  };
  SmallVector<int64_t> along;
  for (const Factor &f : factors)
    if (auto fft = dyn_cast<FFTOp>(f.op))
      along.append(fft.getAxes().begin(), fft.getAxes().end());
  for (size_t i = 0, n = factors.size(); i < n / 2; ++i) {
    auto there = dyn_cast<PadOp>(factors[i].op), back = dyn_cast<PadOp>(factors[n - 1 - i].op);
    if (!there || !back || factors[i].adjoint == factors[n - 1 - i].adjoint)
      continue;
    for (auto [x, y] : llvm::zip(there.getSizes(), back.getSizes()))
      same(x, y);
    const int64_t rank = there.getSizes().size() / 2;
    for (int64_t axis = 0; axis < rank; ++axis)
      if (!llvm::is_contained(along, axis))
        same(there.getSizes()[axis], there.getSizes()[rank + axis]);
  }
}

/// Where a kernel for a processor has seen that it takes the product, and before it
/// does anything: what it can do beside writing its answer into an array nobody reads,
/// for a caller that asks (`Tune::ask`, lines.cuh).  `place`: the input and the output may
/// be one array, as every place of the image is read before it is written and not
/// after; `adds`: the answer can be added to what the output holds (`keeps`).  `later`:
/// the passes for a card say so themselves, once they know that they take the lengths.
void emitAble(raw_ostream &os, bool place, bool adds, bool later = false) {
  os << (later ? "#ifdef MRLANG_LINES_LIBRARY" : "#ifndef __CUDACC__") << "\n\tif (queried())\n\t\treturn ABLE" << (place ? " | IN_PLACE" : "")
     << (adds ? " | ADDS" : "") << ";\n\n#endif\n";
}

/// A unit as a file; false where it cannot be one.
bool written(StringRef text, StringRef output) {
  std::error_code ec;
  llvm::raw_fd_ostream os(output, ec, llvm::sys::fs::OF_Text);
  if (!ec)
    os << text;
  return !ec;
}

/// Transforms that stand alone, forward or adjoint, each a stage: one pass
/// along each of its axes.  What comes before the first is in what the
/// first pass loads (through a centred zero-fill, if there is one); what
/// follows a stage is in what its last pass stores; the last pass of all
/// scales, crops, and writes the result.  The data is a block of up to
/// three axes, with a leading axis (coils) looped over on the host that
/// may be made on the way in or summed on the way out.  Where a chain turns
/// back, a matrix may take several images together (a subspace, segments):
/// then every pass is taken for each of them, and between the passes there
/// and back one more goes over all of them.
/// Returns false, having written nothing, for a product that is not that.
bool emitChain(func::FuncOp fn, ApplyOp apply, const Plan &plan, StringRef output) {
  FFTOp first = plan.stages.front().fft;
  unsigned rank = first.getType().getCodomain().getRank();

  int64_t low = rank;
  for (const Stage &st : plan.stages) {
    if (st.fft.getType().getCodomain().getRank() != rank || st.fft.getAxes().empty())
      return false;
    for (int64_t a : st.fft.getAxes())
      low = std::min(low, a);
  }
  MixOp mix, up;
  size_t turn = 0; // the stage it follows
  for (size_t i = 0; i < plan.stages.size(); ++i)
    if (plan.stages[i].mix) {
      mix = plan.stages[i].mix;
      up = plan.stages[i].up;
      turn = i;
    }
  const bool rows = static_cast<bool>(mix), pair = static_cast<bool>(up);
  unsigned lead = low >= 1 ? 1 : 0;
  if (rows) {
    lead = mix.getAxis() + 1;
    if (lead > 2 || low < static_cast<int64_t>(lead) || mix.getPlaces())
      return false;
  }
  if (rank < 1 + lead || rank > 3 + lead)
    return false;
  unsigned d = rank - lead;
  bool coils = lead == (rows ? 2 : 1);
  unsigned inRank = cast<RankedTensorType>(apply.getInput().getType()).getRank();
  unsigned outRank = cast<RankedTensorType>(apply.getType()).getRank();
  if (inRank < d || inRank > rank || outRank < d || outRank > rank)
    return false;
  const bool inMix = static_cast<bool>(plan.into), outMix = static_cast<bool>(plan.from);
  const bool boundary = inMix || outMix;
  int inWeights = -1, outWeights = -1;
  auto denseBoundary = [&](MixOp m) -> int {
    if (!m || m.getPacked() || m.getPlaces() || m.getAxis() != 0)
      return -1;
    auto t = cast<RankedTensorType>(m.getWeights().getType());
    auto c = dyn_cast<ComplexType>(t.getElementType());
    if (t.getRank() != d + 2 || !c || !c.getElementType().isF32() ||
        !llvm::all_of(t.getShape(), [](int64_t n) { return ShapedType::isDynamic(n); }))
      return -1;
    return argumentOf(m.getWeights());
  };
  if (boundary) {
    if (rows || !coils || lead != 1 || inRank != d + 1 || outRank != d + 1 ||
        plan.joint || plan.real || plan.realBack ||
        (inMix && (inWeights = denseBoundary(plan.into)) < 0) ||
        (outMix && (outWeights = denseBoundary(plan.from)) < 0))
      return false;
  }
  bool coilsIn = inRank == d + 1 && !inMix, coilsOut = outRank == d + 1 && !outMix;
  // One image spread over the segments on the way in, and added up again.
  bool spread = false;
  if (rows) {
    spread = pair && coils && inRank == d;
    if (inRank != outRank || inRank != d + (spread ? 0 : 1))
      return false;
    coilsIn = coilsOut = false;
  }
  // The passes, in the order they are taken.
  struct Pass {
    unsigned axis;
    bool centred;
    bool fwd;
    ArrayRef<Factor> after;
  };
  SmallVector<Pass> passes;
  size_t mixAfter = 0; // the pass the matrix follows
  size_t joined = 0;   // a pass that is one with the pass before it
  // With one matrix for a whole readout, the last pass there, the matrix and the first
  // pass back are one where a block holds the lines (middle.cuh).
  bool middle = false;
  const auto alike = [&] {
    auto w = cast<RankedTensorType>(mix.getWeights().getType());
    return !pair && w.getRank() == static_cast<int64_t>(d) + 1 && w.getDimSize(d) == 1 &&
           !w.getElementType().isBF16() &&
           llvm::all_of(w.getShape().drop_back(), [](int64_t n) { return ShapedType::isDynamic(n); });
  };
  for (const Stage &st : plan.stages) {
    SmallVector<int64_t> axes(st.fft.getAxes().begin(), st.fft.getAxes().end());
    llvm::sort(axes);
    // Back again along the axis the way there ended with, where that is an outer one:
    // the order within a transform is free, and the two are one pass.
    if (!rows && st.back && !passes.empty() && passes.back().fwd && passes.back().axis + 1 < d &&
        passes.back().centred == st.fft.getCentered()) {
      auto last = llvm::find(axes, static_cast<int64_t>(passes.back().axis + lead));
      if (last != axes.end()) {
        joined = passes.size();
        std::rotate(axes.begin(), last, last + 1);
      }
    }
    if (rows && passes.size() > 1 && passes.size() == mixAfter + 1 && st.back && alike() &&
        !passes.back().centred && !st.fft.getCentered() && passes.back().axis + 2 == d &&
        passes.back().after.empty()) {
      auto last = llvm::find(axes, static_cast<int64_t>(passes.back().axis + lead));
      if (last != axes.end()) {
        middle = true;
        std::rotate(axes.begin(), last, last + 1);
      }
    }
    for (int64_t a : axes)
      passes.push_back({static_cast<unsigned>(a - lead), st.fft.getCentered(), !st.back, {}});
    passes.back().after = st.after;
    if (rows && &st == &plan.stages[turn])
      mixAfter = passes.size() - 1;
  }

  auto changes = [](ArrayRef<Factor> fs) {
    unsigned n = 0;
    for (const Factor &f : fs) {
      auto t = cast<MultiplyOp>(f.op).getType();
      if (t.getDomain().getRank() != t.getCodomain().getRank())
        ++n;
    }
    return n;
  };
  for (size_t i = 0; i + 1 < passes.size(); ++i)
    if (changes(passes[i].after))
      return false;
  const unsigned also = spread ? 1 : 0;
  if (changes(plan.load) != (coils && !coilsIn && !inMix ? 1u : 0u) + also ||
      changes(passes.back().after) + changes(plan.tail) != (coils && !coilsOut && !outMix ? 1u : 0u) + also)
    return false;

  auto pointwiseAll = [&](ArrayRef<Factor> fs, SmallVectorImpl<Pointwise> &out) {
    for (const Factor &f : fs) {
      Pointwise p;
      // A map for several coefficients (`each`): beside a matrix across them.
      if (!pointwiseOf(f, d, rank, p, rows && coils) || (p.each && p.rank != rank))
        return false;
      out.push_back(p);
    }
    return true;
  };
  SmallVector<Pointwise> R, Tl;
  SmallVector<SmallVector<Pointwise>> A(passes.size());
  if (!pointwiseAll(plan.load, R) || !pointwiseAll(plan.tail, Tl))
    return false;
  for (size_t i = 0; i < passes.size(); ++i)
    if (!pointwiseAll(passes[i].after, A[i]))
      return false;

  // The pass back that is one with the matrix writes no image.
  middle = middle && mixAfter + 2 < passes.size();
  FunctionType type = fn.getFunctionType();
  int in = argumentOf(apply.getInput());
  unsigned out = type.getNumInputs() - 1;
  if (in < 0)
    return false;
  // The matrix's weights, and what a matrix onto the samples has between it
  // and its adjoint, which the pass before then does not store.
  Pointwise K;
  SmallVector<Pointwise> Bt;
  std::string count = "1";
  if (rows) {
    auto wtype = cast<RankedTensorType>(mix.getWeights().getType());
    int arg = argumentOf(mix.getWeights());
    unsigned first = pair ? 2 : 1, trail = wtype.getRank() - first;
    if (arg < 0 || trail < 1 || trail > d || (!pair && trail != d) ||
        (pair && (argumentOf(up.getWeights()) != arg || up.getAxis() != mix.getAxis())))
      return false;
    K.arg = arg;
    K.rank = wtype.getRank();
    K.partial = trail < d;
    Type elem = wtype.getElementType();
    if (auto c = dyn_cast<ComplexType>(elem)) {
      K.complex = true;
      if (!c.getElementType().isF32())
        return false;
    } else if (elem.isBF16()) {
      K.bf16 = true;
    } else if (!elem.isF32()) {
      return false;
    }
    for (unsigned i = d - trail; i < d; ++i) {
      const unsigned at = first + i - (d - trail);
      if (wtype.isDynamicDim(at))
        K.along[i] = at;
      else if (wtype.getDimSize(at) == 1)
        K.partial = true; // alike along this axis
      else
        return false;
    }
    if (pair) {
      Bt = A[mixAfter];
      A[mixAfter].clear();
      count = "(size_t)z" + std::to_string(arg) + "_1";
    } else {
      count = "(size_t)z" + std::to_string(in) + "_0";
    }
  }
  // The number of coils: off the data that has the axis, or off the
  // weights that make it.
  std::string coilCount = "1";
  if (coilsOut) {
    coilCount = "(size_t)z" + std::to_string(out) + "_0";
  } else if (coilsIn) {
    coilCount = "(size_t)z" + std::to_string(in) + "_0";
  } else if (boundary) {
    coilCount = "(size_t)z" + std::to_string(inMix ? inWeights : outWeights) + "_0";
  } else if (coils) {
    coilCount.clear();
    for (const Pointwise &p : R)
      if (p.rank == rank)
        coilCount = "(size_t)z" + std::to_string(p.arg) + "_0";
    if (coilCount.empty())
      return false;
  }

  // Zero-filled and cropped again: the block is neither the input nor the
  // output, and its sizes are read off the weights between the passes: one that
  // covers every axis, or several that do together (the phase of a wave, a
  // factor for each of its gradients).
  const bool inner = plan.resize && plan.crop;
  std::string sizes[3];
  if (inner) {
    auto read = [&](const Pointwise &p) {
      for (unsigned i = 0; i < d; ++i)
        if (sizes[i].empty() && p.along[i] >= 0)
          sizes[i] = "(size_t)z" + std::to_string(p.arg) + "_" + std::to_string(p.along[i]);
    };
    for (auto &a : A)
      llvm::for_each(a, read);
    if (rows)
      read(K);
    llvm::for_each(Bt, read);
    if (llvm::any_of(ArrayRef<std::string>(sizes, d), [](const std::string &of) { return of.empty(); }))
      return false;
  }

  std::string text;
  llvm::raw_string_ostream os(text);

  std::string name = fn.getSymName().str();
  bool resized = static_cast<bool>(plan.resize), cropped = static_cast<bool>(plan.crop);
  bool sums = coils && !coilsOut;
  // There along the last axis, then the two others, and back the same way: three trips
  // through a card's memory for five, where the lengths have the factors (chain.cuh).
  bool three = d == 3 && !rows && !boundary && passes.size() == 6 && joined == 3 && A[1].empty() && A[3].empty();
  const unsigned way[6] = {2, 0, 1, 1, 0, 2};
  for (unsigned i = 0; three && i < 6; ++i)
    three = passes[i].axis == way[i] && passes[i].fwd == (i < 3) &&
            passes[i].centred == passes[i == 0 || i == 5 ? 0 : 1].centred;
  bool buffered = rows || passes.size() > 1;

  os << "/* Generated by mrlang-opt --mri-emit-lines: do not edit. */\n"
     << "#include <math.h>\n\n#include \"" << (three ? "chain.cuh" : "lines.cuh") << "\"\n"
     << (middle ? "#include \"middle.cuh\"\n" : "")
     << (boundary ? "#include \"../../common/line_boundary.h\"\n" : "") << "\n"
     << "using namespace mrlang_lines;\n\nnamespace " << name << "_ns MRLANG_LOCAL {\n\n";
  // The passes of all products have one layout (`Frame`), except for these.
  Slots slots;
  slots.on = !boundary;
  {
    bool room = true;
    auto give = [&](ArrayRef<Pointwise> ps) {
      for (const Pointwise &p : ps)
        room = slots.give(p.arg, 0) && room;
    };
    give(R);
    for (auto &a : A)
      give(a);
    give(Tl);
    give(Bt);
    if (rows)
      give(K);
    slots.on = slots.on && room;
  }
  Shared share(text, name + "_ns", slots.on);
  // n: the block the passes run over; m: the image a zero-fill reads from
  // or a crop writes to, which lies `off` into the block.
  if (!slots.on)
    os << "struct Run {\n\tconst cplx* src;\n\tcplx* dst;\n\tcplx* buf[1];\n"
       << "\tsize_t n[3];\n\tsize_t m[3];\n\tsize_t off[3];\n\tLength len[3];\n\tfloat scale;\n";
  if (rows && !slots.on)
    os << "\tsize_t block, entry; /* from an image to the next, from an entry of the matrix to the next */\n"
       << "\tunsigned count;\n";
  if (boundary)
    os << "\tsize_t boundaryRow;\n";
  if (inMix)
    os << "\tmrlang::line_boundary::Layout inBoundary;\n\tconst cplx* inMaps;\n";
  if (outMix)
    os << "\tmrlang::line_boundary::Layout outBoundary;\n\tconst cplx* outMaps;\n\tbool boundaryAdds;\n";
  // What follows the first pass back is loaded by the one after it, as the first is one
  // with the matrix.
  const size_t moved = middle ? mixAfter + 2 : 0;
  SmallVector<Pointwise> before;
  if (middle)
    std::swap(before, A[mixAfter + 1]);
  SmallVector<unsigned> seen;
  auto once = [&](ArrayRef<Pointwise> ps, auto fnc) {
    for (const Pointwise &p : ps)
      if (!llvm::is_contained(seen, p.arg)) {
        seen.push_back(p.arg);
        fnc(p);
      }
  };
  auto everywhere = [&](auto fnc) {
    once(R, fnc);
    once(before, fnc);
    for (auto &a : A)
      once(a, fnc);
    once(Tl, fnc);
    once(Bt, fnc);
    if (rows)
      once(K, fnc);
  };
  if (!slots.on) {
    everywhere([&](const Pointwise &p) { os << "\tconst " << ctypeOf(p) << "* w" << p.arg << ";\n"; });
    os << "};\n\n";
  }
  if (boundary)
    os << "struct BoundaryRead {\n\tconst cplx* w;\n"
       << "\tMRLANG_DEVICE cplx operator()(size_t g) const { return w[g]; }\n};\n"
       << "struct BoundaryAlgebra {\n"
       << "\tMRLANG_DEVICE cplx zero() const { return czero(); }\n"
       << "\tMRLANG_DEVICE cplx add(cplx a, cplx b) const { return cadd(a, b); }\n"
       << "\tMRLANG_DEVICE cplx mul(cplx a, cplx b) const { return cmul(a, b); }\n"
       << "\tMRLANG_DEVICE cplx mul_conj(cplx a, cplx b) const { return cmulc(a, b); }\n};\n\n";

  auto partial = [](ArrayRef<Pointwise> ps) {
    return llvm::any_of(ps, [](const Pointwise &p) { return p.partial; });
  };
  // A pass knows where its lines lie, so the place of a value along every axis
  // of the block is handed to what it loads and stores (`load_at`, `store_at` in
  // lines.cuh), as p0, p1, ...: found from the place alone it takes four divisions
  // of 64 bits for every value, and the readout passes of wave encoding spent half of
  // their time on them.
  auto handed = [&](unsigned axis) {
    std::string names[3] = {"p0", "p1", "p2"}; // line, row, column
    if (d == 1)
      return std::string("unsigned, unsigned, unsigned p0");
    if (d == 2)
      return std::string(axis == 0 ? "unsigned p0, unsigned, unsigned p1" : "unsigned, unsigned p0, unsigned p1");
    if (axis == 1)
      std::swap(names[0], names[1]);
    return "unsigned " + names[0] + ", unsigned " + names[1] + ", unsigned " + names[2];
  };
  // The same out of the place `g` alone, for who does not know more.
  auto divided = [&](unsigned axis) {
    if (d == 1)
      return std::string("0, 0, (unsigned)g");
    const std::string nx = "r.n[" + std::to_string(d - 1) + "]";
    const std::string x = "(unsigned)(g % " + nx + ")", rest = "(unsigned)(g / " + nx + ")";
    if (d == 2)
      return axis == 0 ? rest + ", 0, " + x : "0, " + rest + ", " + x;
    const std::string z = "(unsigned)(g / " + nx + " / r.n[1])", y = "(unsigned)(g / " + nx + " % r.n[1])";
    return (axis == 1 ? y + ", " + z : z + ", " + y) + ", " + x;
  };
  auto coordinates = [&] {
    for (unsigned i = 0; i < d; ++i)
      os << "\t\tconst size_t c" << i << " = p" << i << ";\n\t\t(void)c" << i << ";\n";
  };
  auto loads = [&](unsigned axis) {
    os << "\tMRLANG_DEVICE cplx load(size_t g) const { return load(g, " << divided(axis) << "); }\n"
       << "\tMRLANG_DEVICE cplx load(size_t g, " << handed(axis) << ") const\n\t{\n";
  };
  auto stores = [&](unsigned axis) {
    os << "\tMRLANG_DEVICE void store(size_t g, cplx v) const { store(g, v, " << divided(axis) << "); }\n"
       << "\tMRLANG_DEVICE void store(size_t g, cplx v, " << handed(axis) << ") const\n\t{\n";
  };
  // Place g of the block as a place of the image, with its coordinates there;
  // `outside` is what a place off the image gives.
  auto intoImage = [&](const char *outside) {
    for (unsigned i = 0; i < d; ++i)
      os << "\t\tconst unsigned c" << i << " = p" << i << " - (unsigned)r.off[" << i << "];\n"
         << "\t\tif (c" << i << " >= (unsigned)r.m[" << i << "])\n\t\t\t" << outside << ";\n";
    std::string at = "(size_t)c0";
    for (unsigned i = 1; i < d; ++i)
      at = "(" + at + ") * r.m[" + std::to_string(i) + "] + c" + std::to_string(i);
    os << "\t\tg = " << at << ";\n";
  };
  const char* initial = inMix
      ? "mrlang::line_boundary::load(r.inBoundary, r.src, BoundaryRead{r.inMaps}, BoundaryAlgebra{}, r.boundaryRow, 0, g)"
      : "r.src[g]";
  auto loadSource = [&] {
    const unsigned axis = passes.front().axis;
    if (resized) {
      loads(axis);
      intoImage("return cplx{ 0.f, 0.f }");
      os << "\t\tcplx v = " << initial << ";\n";
      for (const Pointwise &p : R)
        emitWeight(os, d, "r.m", p, slots);
    } else {
      if (partial(R)) {
        loads(axis);
        coordinates();
      } else {
        os << "\tMRLANG_DEVICE cplx load(size_t g) const\n\t{\n";
      }
      os << "\t\tcplx v = " << initial << ";\n";
      for (const Pointwise &p : R)
        emitWeight(os, d, "r.n", p, slots);
    }
    os << "\t\treturn v;\n\t}\n";
  };
  for (size_t i = 0; i < passes.size(); ++i) {
    bool last = i + 1 == passes.size();
    const size_t from = text.size();
    const std::string mine = "P" + std::to_string(i);
    os << "struct " << mine << " {\n\tRun r;\n";
    if (i == 0) {
      loadSource();
    } else if (i == moved) {
      os << "\tMRLANG_DEVICE cplx load(size_t g) const\n\t{\n\t\tcplx v = r.buf[0][g];\n";
      if (partial(before))
        emitCoordinates(os, d, "r.n");
      for (const Pointwise &p : before)
        emitWeight(os, d, "r.n", p, slots);
      os << "\t\treturn v;\n\t}\n";
    } else {
      os << "\tMRLANG_DEVICE cplx load(size_t g) const { return r.buf[0][g]; }\n";
    }
    const bool placed = partial(A[i]) || (last && cropped);
    if (joined == i + 1) {
      // What lies between is asked for by itself.
      if (placed)
        os << "\tMRLANG_DEVICE cplx mid(size_t g, cplx v) const { return mid(g, v, " << divided(passes[i].axis) << "); }\n"
           << "\tMRLANG_DEVICE cplx mid(size_t g, cplx v, " << handed(passes[i].axis) << ") const\n\t{\n";
      else
        os << "\tMRLANG_DEVICE cplx mid(size_t g, cplx v) const\n\t{\n\t\t(void)g;\n";
      if (partial(A[i]))
        coordinates();
      for (const Pointwise &p : A[i])
        emitWeight(os, d, "r.n", p, slots);
      os << "\t\treturn v;\n\t}\n"
         << "\tMRLANG_DEVICE void store(size_t g, cplx v) const { r.buf[0][g] = mid(g, v); }\n};\n\n";
      share.define(from, mine);
      continue;
    }
    if (placed)
      stores(passes[i].axis);
    else
      os << "\tMRLANG_DEVICE void store(size_t g, cplx v) const\n\t{\n";
    if (partial(A[i])) {
      if (last && cropped) // the image's coordinates come after the block's
        os << "\t\t{\n";
      coordinates();
    }
    for (const Pointwise &p : A[i])
      emitWeight(os, d, "r.n", p, slots);
    if (!last) {
      os << "\t\tr.buf[0][g] = v;\n\t}\n};\n\n";
      share.define(from, mine);
      continue;
    }
    os << "\t\tv = cscale(v, r.scale);\n";
    const char *write = outMix
        ? "\t\tmrlang::line_boundary::store(r.outBoundary, r.dst, BoundaryRead{r.outMaps}, BoundaryAlgebra{}, r.boundaryRow, 0, g, v, r.boundaryAdds);\n"
        : sums ? "\t\tr.dst[g] = cadd(r.dst[g], v);\n" : "\t\tr.dst[g] = v;\n";
    if (cropped) {
      if (partial(A[i]))
        os << "\t\t}\n";
      intoImage("return");
      for (const Pointwise &p : Tl)
        emitWeight(os, d, "r.m", p, slots);
      os << write;
    } else {
      os << write;
    }
    os << "\t}\n};\n\n";
    share.define(from, mine);
  }
  if (rows) {
    // Every place of all the images in registers at once: loaded through
    // the matrix, stored where they were.
    std::string at = "g";
    if (K.partial) {
      at = "0";
      for (unsigned i = 0; i < d; ++i)
        if (K.along[i] >= 0)
          at = "(" + at + ") * r.n[" + std::to_string(i) + "] + c" + std::to_string(i);
    }
    const std::string w = slots.read(K);
    os << "struct Mixing {\n\tRun r;\n";
    if (pair) {
      os << "\tMRLANG_DEVICE cplx between(size_t g, cplx v) const\n\t{\n";
      if (partial(Bt))
        emitCoordinates(os, d, "r.n");
      for (const Pointwise &p : Bt)
        emitWeight(os, d, "r.n", p, slots);
      os << "\t\t(void)g;\n\t\treturn v;\n\t}\n";
    }
    os << "\ttemplate <unsigned R>\n\tMRLANG_DEVICE void mixed(size_t g) const\n\t{\n"
       << "\t\tconst unsigned count = (0 != R) ? R : r.count;\n"
       << "\t\tcplx v[(0 != R) ? R : MRLANG_LINES_MOST];\n\n"
       << "\t\tMRLANG_UNROLL\n\t\tfor (unsigned c = 0; c < count; c++)\n"
       << "\t\t\tv[c] = r.buf[0][c * r.block + g];\n\n";
    if (K.partial)
      emitCoordinates(os, d, "r.n");
    os << "\t\tconst size_t at = " << at << ";\n";
    if (pair) {
      const std::string m = w + "[c * r.entry + at]";
      os << "\t\tcplx s = czero();\n\n\t\tMRLANG_UNROLL\n\t\tfor (unsigned c = 0; c < count; c++)\n"
         << "\t\t\ts = cadd(s, " << (K.complex ? "cmul(v[c], " + m + ")" : "cscale(v[c], widen(" + m + "))")
         << ");\n\n\t\ts = between(g, s);\n\n\t\tMRLANG_UNROLL\n"
         << "\t\tfor (unsigned c = 0; c < count; c++)\n\t\t\tr.buf[0][c * r.block + g] = "
         << (K.complex ? "cmulc(s, " + m + ")" : "cscale(s, widen(" + m + "))") << ";\n";
    } else {
      // The upper triangle, entry (lo, hi) at lo + hi (hi + 1) / 2; the
      // lower is its conjugate.
      os << "\t\tcplx o[(0 != R) ? R : MRLANG_LINES_MOST];\n\n"
         << "\t\tMRLANG_UNROLL\n\t\tfor (unsigned c = 0; c < count; c++)\n\t\t\to[c] = czero();\n\n"
         << "\t\tMRLANG_UNROLL\n\t\tfor (unsigned hi = 0; hi < count; hi++)\n"
         << "\t\t\tMRLANG_UNROLL\n\t\t\tfor (unsigned lo = 0; lo <= hi; lo++) {\n\n"
         << "\t\t\t\tconst " << (K.complex ? "cplx" : "float") << " m = " << (K.complex ? "" : "widen(") << w
         << "[(size_t)(lo + hi * (hi + 1) / 2) * r.entry + at]" << (K.complex ? "" : ")") << ";\n"
         << "\t\t\t\to[lo] = cadd(o[lo], " << (K.complex ? "cmul" : "cscale") << "(v[hi], m));\n\n"
         << "\t\t\t\tif (lo != hi)\n\t\t\t\t\to[hi] = cadd(o[hi], " << (K.complex ? "cmulc" : "cscale")
         << "(v[lo], m));\n\t\t\t}\n\n"
         << "\t\tMRLANG_UNROLL\n\t\tfor (unsigned c = 0; c < count; c++)\n"
         << "\t\t\tr.buf[0][c * r.block + g] = o[c];\n";
    }
    os << "\t}\n\n\tMRLANG_DEVICE char load(size_t) const { return 0; }\n"
       << "\tMRLANG_DEVICE void store(size_t g, char) const\n\t{\n\t\tswitch (r.count) {\n";
    for (unsigned k = 2; k <= 8; k++)
      os << "\t\tcase " << k << ": mixed<" << k << ">(g); return;\n";
    os << "\t\tdefault: mixed<0>(g);\n\t\t}\n\t}\n};\n\n";
  }
  // Compiled in parts for a card (MRLANG_FIRST, lines.cuh), by the kinds of length.
  if (joined) {
    const size_t from = text.size();
    os << "using Turn = mrlang_lines::Both<P" << joined - 1 << ", P" << joined << ">;\n";
    share.define(from, "Turn");
  }
  if (three) {
    // The ends are those of the first and the last pass, without their weights.
    auto weighted = [&](const char *what, ArrayRef<Pointwise> ps) {
      os << "\tMRLANG_DEVICE cplx " << what << "(size_t g, cplx v, unsigned p0, unsigned p1, unsigned p2) const\n\t{\n"
         << "\t\t(void)g;\n";
      if (partial(ps))
        coordinates();
      else
        os << "\t\t(void)p0;\n\t\t(void)p1;\n\t\t(void)p2;\n";
      for (const Pointwise &p : ps)
        emitWeight(os, d, "r.n", p, slots);
      os << "\t\treturn v;\n\t}\n";
    };
    os << "#ifdef MRLANG_LINES_CUBE\n";
    size_t from = text.size();
    os << "struct Sides {\n\tRun r;\n"
       << "\tMRLANG_DEVICE cplx load(size_t g, unsigned p0, unsigned p1, unsigned p2) const { return load_at(P0{ r }, g, p0, p1, p2, 0); }\n"
       << "\tMRLANG_DEVICE void store(size_t g, cplx v, unsigned p0, unsigned p1, unsigned p2) const { (void)store_at(P5{ r }, g, v, p0, p1, p2, 0); }\n";
    weighted("there", A[0]);
    weighted("back", A[4]);
    os << "};\n\n";
    share.define(from, "Sides");
    from = text.size();
    os << "struct Middle {\n\tRun r;\n";
    weighted("mid", A[2]);
    os << "};\n\n";
    share.define(from, "Middle");
    os << "#endif\n\n";
  }
  os << "} // namespace\n\n";
  for (size_t i = 0; i < passes.size(); ++i) {
    const bool one = joined && i + 1 == joined;
    os << "MRLANG_KINDS(" << (one ? "turned" : passes[i].axis == d - 1 ? "row" : "strided") << ", "
       << share(one ? "Turn" : "P" + std::to_string(i)) << ")\n";
    i += one;
  }
  const char *entries = K.complex ? "mrlang_lines::cplx" : "float";
  if (middle)
    os << "#if defined(__CUDACC__) || !defined(MRLANG_LINES_LIBRARY)\nMRLANG_ACROSS_OF(" << entries << ")\n#endif\n";
  if (three)
    os << "MRLANG_CHAINS(" << share("Sides") << ", " << share("Middle") << ")\n";
  os << "\n/* parts: " << (middle ? 12 : three ? 9 : 4) << " */\n#if MRLANG_FIRST\n";

  emitSignature(os, fn);
  os << "{\n";
  emitAlike(os, fn);
  os << "\tusing namespace " << name << "_ns;\n\n\tRun r;\n";
  // The block's sizes: the input's, or the output's after a zero-fill.
  unsigned big = resized ? out : static_cast<unsigned>(in);
  unsigned bigRank = resized ? outRank : inRank;
  unsigned small = resized ? static_cast<unsigned>(in) : out;
  unsigned smallRank = resized ? inRank : outRank;
  for (unsigned i = 0; i < 3; ++i) {
    if (i < d) {
      if (inner)
        os << "\tr.n[" << i << "] = " << sizes[i] << ";\n"
           << "\tif ((size_t)z" << out << "_" << outRank - d + i << " != (size_t)z" << in << "_" << inRank - d + i
           << ")\n\t\treturn 1;\n";
      else
        os << "\tr.n[" << i << "] = (size_t)z" << big << "_" << bigRank - d + i << ";\n";
      if (resized || cropped)
        os << "\tr.m[" << i << "] = (size_t)z" << small << "_" << smallRank - d + i << ";\n";
      else
        os << "\tr.m[" << i << "] = r.n[" << i << "];\n";
    } else {
      os << "\tr.n[" << i << "] = 1;\n\tr.m[" << i << "] = 1;\n";
    }
    os << "\tif (r.m[" << i << "] > r.n[" << i << "])\n\t\treturn 1;\n"
       << "\tr.off[" << i << "] = r.n[" << i << "] / 2 - r.m[" << i << "] / 2;\n";
  }
  os << "\n\tif (";
  for (size_t i = 0; i < passes.size(); ++i) {
    unsigned a = passes[i].axis;
    os << (i ? " || " : "") << "!length_of((unsigned)r.n[" << a << "], &r.len[" << a
       << "]) || (0 == " << (a + 1 == d ? "row_tile_of" : "tile_of") << "((unsigned)r.n[" << a << "]))";
    if (passes[i].centred)
      os << " || (r.n[" << a << "] & 1)";
  }
  os << ")\n\t\treturn 1;\n\n";
  auto whole = [&](const Pointwise &p, const char *sizes) {
    for (unsigned i = 0; i < d; ++i)
      if (p.along[i] >= 0)
        os << "\tif ((size_t)z" << p.arg << "_" << p.along[i] << " != " << sizes << "[" << i
           << "])\n\t\treturn 1;\n";
  };
  for (const Pointwise &p : R)
    whole(p, resized ? "r.m" : "r.n");
  for (auto &a : A)
    for (const Pointwise &p : a)
      whole(p, "r.n");
  for (const Pointwise &p : before)
    whole(p, "r.n");
  for (const Pointwise &p : Tl)
    whole(p, "r.m");
  for (const Pointwise &p : Bt)
    whole(p, "r.n");
  if (rows) {
    everywhere([&](const Pointwise &p) {
      if (p.each)
        os << "\tif (0 != " << count << " % z" << p.arg << "_1)\n\t\treturn 1;\n";
    });
    whole(K, "r.n");
    os << "\tif (" << count << " > MRLANG_LINES_MOST)\n\t\treturn 1;\n";
    if (pair)
      os << "\tif (1 != z" << K.arg << "_0)\n\t\treturn 1;\n";
  }
  if (boundary)
    os << "\tsize_t V, M;\n"
       << "\tif (!mrlang::line_boundary::times(r.n[0], r.n[1], V) || !mrlang::line_boundary::times(V, r.n[2], V) ||\n"
       << "\t    !mrlang::line_boundary::times(r.m[0], r.m[1], M) || !mrlang::line_boundary::times(M, r.m[2], M))\n\t\treturn 1;\n";
  else
    os << "\tconst size_t V = r.n[0] * r.n[1] * r.n[2];\n"
       << "\tconst size_t M = r.m[0] * r.m[1] * r.m[2];\n";
  os << "\tconst size_t Vin = " << (resized ? "M" : "V") << ", Vout = " << (cropped ? "M" : "V") << ";\n"
     << "\t(void)M;\n\t(void)Vin;\n"
     << "\tconst size_t coils = " << coilCount << ";\n"
     << "\tconst size_t count = " << count << ";\n";
  if (boundary) {
    auto setupBoundary = [&](const char* side, int arg, unsigned imageArg, unsigned imageRank, const char* volume) {
      std::string w = std::to_string(arg), x = std::to_string(imageArg);
      os << "\tif ((size_t)z" << w << "_0 != coils || z" << w << "_1 != z" << x << "_0)\n\t\treturn 1;\n";
      for (unsigned a = 0; a < d; ++a) {
        os << "\tif (z" << w << "_" << 2 + a << " != z" << x << "_" << imageRank - d + a << ")\n\t\treturn 1;\n";
        std::string stride = "(size_t)1";
        for (unsigned b = a + 1; b < d; ++b)
          stride += " * (size_t)z" + x + "_" + std::to_string(imageRank - d + b);
        os << "\tif ((size_t)t" << w << "_" << 2 + a << " != " << stride
           << " || (size_t)t" << x << "_" << imageRank - d + a << " != " << stride << ")\n\t\treturn 1;\n";
      }
      os << "\t{\n\t\tsize_t images, bank;\n"
         << "\t\tif (!mrlang::line_boundary::times((size_t)z" << w << "_1, " << volume << ", images) || !mrlang::line_boundary::times(coils, images, bank) ||\n"
         << "\t\t    (size_t)t" << w << "_0 != images || (size_t)t" << w << "_1 != " << volume
         << " || (size_t)t" << x << "_0 != " << volume << ")\n\t\t\treturn 1;\n"
         << "\t\tr." << side << "Boundary = { coils, (size_t)z" << w << "_1, 1, " << volume
         << ", images, " << volume << ", 0, " << volume << ", images };\n"
         << "\t\tif (!r." << side << "Boundary.valid(bank, images))\n\t\t\treturn 1;\n"
         << "\t\tmrlang::line_boundary::Bytes bytes;\n"
         << "\t\tif (!mrlang::line_boundary::fits(r." << side << "Boundary, 1, 1, V, sizeof(cplx), 0, mrlang::line_boundary::unlimited, bytes))\n\t\t\treturn 1;\n"
         << "\t\tr." << side << "Maps = (const cplx*)a" << w << " + o" << w << ";\n\t}\n";
    };
    if (inMix)
      setupBoundary("in", inWeights, in, inRank, "Vin");
    if (outMix)
      setupBoundary("out", outWeights, out, outRank, "Vout");
  }
  os << "\tcudaStream_t s = stream();\n"
     << "\tconst cplx* src = (const cplx*)a" << in << " + o" << in << ";\n"
     << "\tcplx* dst = (cplx*)a" << out << " + o" << out << ";\n\n";
  if (boundary) {
    os << "\tsize_t srcEntries, dstEntries;\n"
       << "\tif (!mrlang::line_boundary::times(" << (inMix ? "r.inBoundary.cols" : "coils") << ", Vin, srcEntries) ||\n"
       << "\t    !mrlang::line_boundary::times(" << (outMix ? "r.outBoundary.cols" : "coils") << ", Vout, dstEntries) ||\n"
       << "\t    !mrlang::line_boundary::disjoint(src, srcEntries, dst, dstEntries, sizeof(cplx)))\n\t\treturn 1;\n";
    auto mapDisjoint = [&](const char* side, const char* volume) {
      os << "\t{\n\t\tsize_t mapEntries;\n"
         << "\t\tif (!mrlang::line_boundary::times(coils, r." << side << "Boundary.cols, mapEntries) ||\n"
         << "\t\t    !mrlang::line_boundary::times(mapEntries, " << volume << ", mapEntries) ||\n"
         << "\t\t    !mrlang::line_boundary::disjoint(r." << side << "Maps, mapEntries, dst, dstEntries, sizeof(cplx)))\n\t\t\treturn 1;\n\t}\n";
    };
    if (inMix)
      mapDisjoint("in", "Vin");
    if (outMix)
      mapDisjoint("out", "Vout");
  }
  os << "\tr.scale = 1.f / sqrtf((float)(1";
  for (const Pass &p : passes)
    os << " * r.n[" << p.axis << "]";
  os << "));\n";
  std::string halves;
  for (const Pass &p : passes)
    if (p.centred)
      halves += (halves.empty() ? "" : " + ") + ("r.n[" + std::to_string(p.axis) + "] / 2");
  if (!halves.empty())
    os << "\n\tif ((" << halves << ") & 1)\n\t\tr.scale = -r.scale;\n";
  if (buffered)
    os << "\n\tcplx* all = (cplx*)scratch(0, sizeof(cplx) * V * count);\n\tr.buf[0] = all;\n\n"
       << "\tif (nullptr == all)\n\t\treturn 2;\n";
  else
    os << "\n\tr.buf[0] = nullptr;\n";
  if (sums && !outMix)
    os << "\n\tif (!keeps() && (cudaSuccess != cudaMemsetAsync(dst, 0, sizeof(cplx) * Vout" << (rows && !spread ? " * count" : "") << ", s)))\n\t\treturn 3;\n";
  if (three)
    os << "\n#ifdef MRLANG_LINES_CUBE\n\tconst Chain chain = chain_of(r.n, r.len, " << (passes[1].centred ? 1 : 0) << ", "
       << (passes[0].centred ? 1 : 0) << ");\n#endif\n";
  if (middle)
    os << "\n\t/* Places along the readout that a block takes of every image; 0: too many for one. */\n"
       << "#if defined(__CUDACC__) || !defined(MRLANG_LINES_LIBRARY)\n"
       << "\tconst Length turning = r.len[" << d - 2 << "];\n"
       << "\tconst unsigned places = (MRLANG_COLUMNS_MOST < count) ? 0 : columned_places(turning.P, count);\n"
       << "#else\n\tconst unsigned places = 0;\n#endif\n";
  os << "\n\tbool ok = true;\n\n\tfor (size_t c = 0; ok && (c < coils); c++) {\n\n"
     << "\t\tr.src = src + " << (coilsIn ? "c * Vin" : "0") << ";\n"
     << "\t\tr.dst = dst + " << (coilsOut ? "c * Vout" : "0") << ";\n";
  if (boundary)
    os << "\t\tr.boundaryRow = c;\n";
  if (outMix)
    os << "\t\tr.boundaryAdds = (c != 0) || keeps();\n";
  // Where the weights of this coil and of this image start.
  auto point = [&](const Pointwise &p) {
    os << "\t\tr." << slots.field(p.arg) << " = (const " << ctypeOf(p) << "*)a" << p.arg << " + o" << p.arg;
    unsigned before = p.rank > d ? p.rank - d : 0;
    for (unsigned k = 0; k < before && !(rows && p.arg == K.arg); ++k) {
      bool isCoil = coils && lead - before + k == 0;
      const std::string size = "z" + std::to_string(p.arg) + "_" + std::to_string(k);
      os << " + ((1 == " << size << ") ? 0 : "
         << (isCoil ? "c" : p.each ? "b / (count / (size_t)" + size + ")" : "b") << ") * t" << p.arg << "_" << k;
    }
    os << ";\n";
  };
  // The passes from `from` on, for one image after the other.
  auto images = [&](bool open) {
    if (!rows)
      return;
    if (!open) {
      os << "\t\t}\n";
      return;
    }
    os << "\t\tfor (size_t b = 0; ok && (b < count); b++) {\n\n"
       << "\t\tr.buf[0] = all + b * V;\n";
    if (!spread)
      os << "\t\tr.src = src + b * Vin;\n\t\tr.dst = dst + b * Vout;\n";
  };
  if (rows)
    os << "\t\tr.count = (unsigned)count;\n\t\tr.block = V;\n"
       << "\t\tr.entry = (size_t)t" << K.arg << (pair ? "_1" : "_0") << ";\n";
  images(true);
  seen.clear();
  everywhere(point);
  std::string nx = "r.n[" + std::to_string(d - 1) + "]";
  os << "\n";
  if (three)
    os << "#ifdef MRLANG_LINES_CUBE\n\t\tif (0 != chain.W) {\n\n"
       << "\t\t\tok = pass_chain_side<true>(chain, Sides{ r }, r.buf[0], s) && pass_chain_turn(chain, Middle{ r }, r.buf[0], s)\n"
       << "\t\t\t\t&& pass_chain_side<false>(chain, Sides{ r }, r.buf[0], s);\n\t\t\tcontinue;\n\t\t}\n#endif\n";
  for (size_t i = 0; i < passes.size(); ++i) {
    unsigned a = passes[i].axis;
    if (rows && i == mixAfter + 1) {
      images(false);
      os << "\n\t\t{\n\t\t\tconst size_t b = 0;\n\t\t\t(void)b;\n\t\t\tr.buf[0] = all;\n";
      seen.clear();
      once(Bt, point);
      once(K, point);
      if (middle)
        os << "#if defined(__CUDACC__) || !defined(MRLANG_LINES_LIBRARY)\n\t\t\tif (0 != places)\n"
           << "\t\t\t\tok = ok && across_pass(Across<" << entries << ">{ " << slots.read(K)
           << ", all, Length{}, turning, twiddles(turning.P), places, r.count,\n"
           << "\t\t\t\t\t\t" << (d == 3 ? "r.n[0]" : "(size_t)1") << ", " << nx << ", { r.n[" << d - 2
           << "], 1 }, r.entry, 1.f });\n\t\t\telse\n#endif\n\t";
      os << "\t\t\tok = ok && pass_each(V, Mixing{ r }, s);\n\t\t}\n\n";
      images(true);
      seen.clear();
      everywhere(point);
    }
    const char *centred = passes[i].centred ? "1" : "0";
    const bool fwd = passes[i].fwd;
    const char *dir = fwd ? "true" : "false";
    const char *gather = fwd ? "0" : "1", *scatter = fwd ? "1" : "0";
    std::string op = "P" + std::to_string(i) + "{ r }";
    if (a == d - 1) {
      os << "\t\tok = ok && pass_row(V / " << nx << ", " << (d == 3 ? "r.n[1]" : "V / " + nx) << ", r.len[" << a << "], " << op << ", s, " << dir << ", "
         << centred << ");\n";
      continue;
    }
    // Lines along an outer axis: `apart` between their places, `rows` of
    // them side by side in each of the nx columns' planes.
    std::string apart, offset, rows;
    if (d == 2) {
      apart = nx, offset = nx, rows = "(size_t)1";
    } else if (a == 0) {
      apart = "r.n[1] * r.n[2]", offset = nx, rows = "r.n[1]";
    } else {
      apart = nx, offset = nx + " * r.n[1]", rows = "r.n[0]";
    }
    if (middle && (i == mixAfter || i == mixAfter + 1))
      os << "\t\tif (0 == places)\n";
    os << "\t\t{\n\t\t\tGeom m = { " << nx << ", " << apart << ", " << offset << ", " << apart << ", " << offset
       << ", (unsigned)r.n[" << a << "], (unsigned)r.n[" << a << "], " << gather << ", " << scatter << ", "
       << centred << " };\n"
       << "\t\t\tok = ok && ";
    if (0 < joined && i + 1 == joined) {
      os << "pass_turned(m, r.len[" << a << "], " << op << ", P" << ++i << "{ r }, s, " << rows << ");\n\t\t}\n";
      continue;
    }
    os << "pass(m, r.len[" << a << "], " << op << ", s, " << rows << ", " << dir << ");\n\t\t}\n";
  }
  images(false);
  os << "\t}\n\n\treturn ran(ok);\n}\n#endif\n";
  return written(text, output);
}

/// Whether factor `i` comes back at the end, with the same arguments and as
/// the adjoint.
bool undone(ArrayRef<Factor> factors, size_t i) {
  const Factor &f = factors[i], &g = factors[factors.size() - 1 - i];
  if (f.op->getName() != g.op->getName() || f.op->getAttrDictionary() != g.op->getAttrDictionary() ||
      f.adjoint || !g.adjoint)
    return false;
  auto given = [](Value x, Value y) { return argumentOf(x) >= 0 && argumentOf(x) == argumentOf(y); };
  for (auto [x, y] : llvm::zip(f.op->getOperands(), g.op->getOperands())) {
    // Weights made of the same smaller arrays (mri.expand).
    auto a = x.getDefiningOp<ExpandOp>(), b = y.getDefiningOp<ExpandOp>();
    if (!a || !b) {
      if (!given(x, y))
        return false;
      continue;
    }
    if (a->getNumOperands() != b->getNumOperands())
      return false;
    for (auto [v, w] : llvm::zip(a->getOperands(), b->getOperands()))
      if (!given(v, w))
        return false;
  }
  return true;
}

/// Coil maps made of a small array by a matrix along each axis of the volume:
/// the arguments, the array's first.  `lead` axes of one entry follow the coils.
bool madeOf(const Factor &f, unsigned d, unsigned lead, SmallVectorImpl<int> &args) {
  auto m = dyn_cast<MultiplyOp>(f.op);
  auto made = m ? m.getWeights().getDefiningOp<ExpandOp>() : ExpandOp();
  if (!made || m.getPairs() || made.getBy().size() != d)
    return false;
  auto type = cast<RankedTensorType>(made.getType());
  auto elem = dyn_cast<ComplexType>(type.getElementType());
  if (!elem || !elem.getElementType().isF32() || type.getRank() != d + 1 + lead ||
      (lead && type.getDimSize(1) != 1))
    return false;
  for (Value v : made->getOperands())
    args.push_back(argumentOf(v));
  return !llvm::is_contained(args, -1);
}

/// `pointwiseOf`, or maps made in the pass (runtime/cuda/lines/half_made.cuh).
bool pointwiseOrMade(const Factor &f, unsigned d, unsigned rank, Pointwise &p) {
  if (pointwiseOf(f, d, rank, p))
    return true;
  SmallVector<int> args;
  p = Pointwise();
  if (d != 3 || !madeOf(f, d, rank - d - 1, args))
    return false;
  p.arg = args[0];
  p.rank = rank;
  p.complex = p.partial = true;
  p.conj = f.adjoint;
  p.made.assign(args.begin() + 1, args.end());
  return true;
}

/// Whether a voxel takes more than one weight with a value a voxel, or a map that is made
/// there: a thread then loads one, and not all that its short transform takes.
bool heavyLoad(ArrayRef<Pointwise> ps, unsigned d) {
  unsigned full = 0;
  for (const Pointwise &p : ps) {
    if (!p.made.empty())
      return true;
    full += llvm::all_of(ArrayRef<int>(p.along, d), [](int a) { return a >= 0; });
  }
  return full > 1;
}

/// The matrices of the maps that a kernel makes itself, `bank` and their argument, after
/// the sizes `r.n`; a kernel with others is refused.
void emitBanks(raw_ostream &os, unsigned d, ArrayRef<Pointwise> ps) {
  for (const Pointwise &p : ps) {
    if (p.made.empty())
      continue;
    const std::string n = std::to_string(p.arg);
    os << "\tBank bank" << n << " = {};\n\n";
    for (unsigned i = 0; i < d; ++i) {
      const std::string b = std::to_string(p.made[i]);
      os << "\tif ((z" << b << "_0 != (int64_t)r.n[" << i << "]) || (z" << b << "_1 != z" << n << "_" << p.rank - d + i
         << "))\n\t\treturn 1;\n\n\tbank" << n << ".by[" << i << "] = (const cplx*)a" << b << " + o" << b << ";\n\tbank"
         << n << ".m[" << i << "] = (size_t)z" << b << "_1;\n\tbank" << n << ".n[" << i << "] = r.n[" << i << "];\n";
    }
    os << "\n";
  }
}

/// The k-space kernel of coil c in it.
void emitCoil(raw_ostream &os, const Pointwise &p) {
  const std::string n = std::to_string(p.arg);
  os << "\t\tbank" << n << ".core = (const cplx*)a" << n << " + o" << n << " + ((1 == z" << n << "_0) ? 0 : c) * t" << n
     << "_0;\n";
}

/// The real image that a product starts and ends with, as an argument, or -1.
int scaledBy(ArrayRef<Factor> factors, unsigned d, unsigned rank) {
  Pointwise before, after;
  if (!pointwiseOf(factors.front(), d, rank, before) || !pointwiseOf(factors.back(), d, rank, after) ||
      before.arg != after.arg || before.rank != d || before.complex || before.bf16 || before.partial)
    return -1;
  return static_cast<int>(before.arg);
}

/// What `madeOf` found as `maps` (runtime/cuda/lines/made.cuh), each array
/// without gaps, as the operator hands them over.
void emitMade(raw_ostream &os, ArrayRef<int> made, int scale, unsigned lead = 0) {
  auto start = [&](int arg, const char *type) {
    os << "(" << type << ")a" << arg << " + o" << arg << ";\n";
  };
  os << "\tMade maps = {};\n\n\tmaps.core = ";
  start(made[0], "const cplx*");
  if (scale >= 0) {
    os << "\tmaps.scale = ";
    start(scale, "const float*");
  }
  for (unsigned a = 0; a + 1 < made.size(); ++a) {
    os << "\tmaps.by[" << a << "] = ";
    start(made[a + 1], "const cplx*");
    os << "\tmaps.m[" << a << "] = (size_t)z" << made[a + 1] << "_1;\n"
       << "\tif (z" << made[0] << "_" << lead + 1 + a << " != z" << made[a + 1] << "_1)\n\t\treturn 1;\n";
  }
  os << "\n";
}

/// Maps, a plain transform along the two outer axes of a volume, real weights of
/// the frequencies, and the way back: nothing mixes the places along the
/// innermost axis, so a processor takes a few of them through all coils
/// (runtime/cuda/lines/columns.cuh).  With a temporal basis the image has its
/// coefficients in front, which share the maps, and a packed matrix across them,
/// one for all places of the readout, stands where the weights do.
///
/// Returns false, having written nothing, for a product that is not that.
bool emitColumns(func::FuncOp fn, ApplyOp apply, ArrayRef<Factor> factors, StringRef output) {
  const unsigned d = 3;
  if (argumentOf(apply.getInput()) != 0)
    return false;
  const unsigned rank = cast<RankedTensorType>(apply.getInput().getType()).getRank(), lead = rank - d;
  if (rank < d || lead > 1)
    return false;
  // A real image that the maps are multiplied by, at either end.
  int scale = -1;
  if (factors.size() == 7) {
    scale = scaledBy(factors, d, rank);
    if (scale < 0)
      return false;
    factors = factors.drop_front().drop_back();
  }
  if (factors.size() != 5 || !undone(factors, 0) || !undone(factors, 1))
    return false;
  Pointwise maps, weights;
  SmallVector<int> made; // the maps' arrays, where they are not arrays themselves
  auto fft = dyn_cast<FFTOp>(factors[1].op);
  const int64_t first = lead + 1;
  if (!fft || fft.getCentered() || fft.getInverse() || fft.getAxes() != ArrayRef<int64_t>{first, first + 1})
    return false;
  if (!madeOf(factors[0], d, lead, made) &&
      (scale >= 0 || !pointwiseOf(factors[0], d, rank + 1, maps) || maps.rank != rank + 1 || maps.partial ||
       !maps.complex))
    return false;
  if (lead) {
    auto held = cast<RankedTensorType>(cast<MultiplyOp>(factors[0].op).getWeights().getType());
    auto mix = dyn_cast<MixOp>(factors[2].op);
    if (held.getDimSize(1) != 1 || !mix || !mix.getPacked() || mix.getPlaces() || mix.getAxis() != 1)
      return false;
    auto type = cast<RankedTensorType>(mix.getWeights().getType());
    weights.arg = argumentOf(mix.getWeights());
    weights.complex = isa<ComplexType>(type.getElementType());
    if (weights.arg < 0 || type.getRank() != d + 1 || type.getDimSize(d) != 1 || !type.isDynamicDim(1) ||
        !type.isDynamicDim(2) || !(type.getElementType().isF32() || weights.complex))
      return false;
    weights.along[0] = 1;
    weights.along[1] = 2;
  } else if (!pointwiseOf(factors[2], d, d, weights) || weights.rank != d || weights.complex || weights.bf16) {
    return false;
  }

  std::error_code error;
  llvm::raw_fd_ostream os(output, error);
  if (error) {
    fn.emitError() << "cannot write " << output << ": " << error.message();
    return true;
  }
  const unsigned out = fn.getFunctionType().getNumInputs() - 1;
  os << "/* Generated by mrlang-opt --mri-emit-lines: do not edit. */\n#include \"columns.cuh\"\n\n"
     << "using namespace mrlang_lines;\n\n";
  // Compiled in parts for a card (MRLANG_FIRST, lines.cuh); made maps are in the first,
  // as are all that go with the coils together (strips.cuh).
  const char *entries = !lead ? "void" : weights.complex ? "mrlang_lines::cplx" : "float";
  const bool rounded = made.empty() && cast<MultiplyOp>(factors[0].op).getRounded();
  if (made.empty()) {
    const std::string map = maps.pairs ? "<mrlang_lines::PairMaps>" : "<mrlang_lines::Maps>";
    for (const char *pass : {"In", "Out"})
      os << "MRLANG_KINDS(strided, mrlang_lines::Columns" << pass << map << ")\n";
    if (lead)
      os << "MRLANG_ACROSS_OF(" << entries << ")\n";
    else
      os << "#ifdef MRLANG_LINES_MANY\nMRLANG_PLANES_OF(mrlang_lines::Ahead"
         << (rounded ? "<mrlang_lines::PackedMaps>" : map) << ", LINES)\n#endif\n";
    os << "\n/* parts: " << (lead ? 12 : 10) << " */\n";
  } else if (lead) {
    os << "MRLANG_ACROSS_OF(" << entries << ")\n\n/* parts: 12 */\n";
  }
  os << "#if MRLANG_FIRST\n";
  emitSignature(os, fn);
  os << "{\n";
  emitAlike(os, fn);
  os << "\tColumned f = {};\n\n";
  auto same = [&](int arg, unsigned axis, unsigned a) {
    os << "\tif (z" << arg << "_" << axis << " != z0_" << lead + a << ")\n\t\treturn 1;\n";
  };
  for (unsigned a = 0; a < d; ++a) {
    os << "\tf.n[" << a << "] = (size_t)z0_" << lead + a << ";\n";
    if (made.empty())
      same(maps.arg, first + a, a);
    else
      same(made[a + 1], 0, a);
    if (weights.along[a] >= 0) {
      os << "\tf.apart[" << a << "] = (size_t)t" << weights.arg << "_" << weights.along[a] << ";\n";
      same(weights.arg, weights.along[a], a);
    }
    if (scale >= 0)
      same(scale, a, a);
  }
  auto start = [&](int arg, const char *type = "const cplx*") {
    os << "(" << type << ")a" << arg << " + o" << arg;
  };
  os << "\tf.coils = (size_t)z" << (made.empty() ? maps.arg : made[0]) << "_0;\n\tf.src = ";
  start(0);
  os << ";\n\tf.dst = ";
  start(out, "cplx*");
  os << ";\n\tf." << (!lead ? "weights" : weights.complex ? "turned" : "matrix") << " = ";
  start(weights.arg, weights.complex ? "const cplx*" : "const float*");
  if (lead)
    os << ";\n\tf.rank = (size_t)z0_0;\n\tf.entry = (size_t)t" << weights.arg << "_0;\n"
       << "\tf.between[0] = (size_t)t0_0;\n\tf.between[1] = (size_t)t" << out << "_0;\n"
       << "\tif ((size_t)z" << weights.arg << "_0 != f.rank * (f.rank + 1) / 2)\n\t\treturn 1";
  os << ";\n\tf.adds = keeps();\n\n";
  emitAble(os, true, true);
  if (made.empty()) {
    os << "\treturn columned<" << entries << (rounded ? ", true" : "") << ">(f, " << (maps.pairs ? "PairMaps{ " : "Maps{ ");
    start(maps.arg, maps.pairs ? "const __nv_bfloat16*" : "const cplx*");
    os << ", (size_t)t" << maps.arg << "_0 });\n}\n#endif\n";
    return true;
  }
  emitMade(os, made, scale, lead);
  os << "\treturn columned<" << entries << ">(f, maps);\n}\n#endif\n";
  return true;
}

/// Lines along the last axis zero-filled at their end, transformed, multiplied by one real
/// function of the frequency, and all of that back: the argument that has the function,
/// or -1 for anything else.
int convolvedLast(ArrayRef<Factor> factors) {
  if (factors.size() != 5 || !undone(factors, 1) || factors[2].adjoint)
    return -1;
  // The sizes of the two are arguments of their own, alike as the product goes together.
  auto pad = dyn_cast<PadOp>(factors[0].op), back = dyn_cast<PadOp>(factors[4].op);
  if (!back || !back.getCorner() || factors[0].adjoint || !factors[4].adjoint)
    return -1;
  auto fft = dyn_cast<FFTOp>(factors[1].op);
  auto by = dyn_cast<MultiplyOp>(factors[2].op);
  if (!pad || !pad.getCorner() || !fft || fft.getCentered() || fft.getInverse() || !by)
    return -1;
  const int64_t rank = fft.getType().getDomain().getRank();
  auto type = cast<RankedTensorType>(by.getWeights().getType());
  if (fft.getAxes().size() != 1 || fft.getAxes()[0] != rank - 1 || type.getRank() != 1 ||
      !type.getElementType().isF32())
    return -1;
  return argumentOf(by.getWeights());
}

/// The normal operator of flat images one behind the other -- frames that share
/// their maps, or slices with maps of their own -- with a transform along the
/// lines alone, since their weights are alike along the readout
/// (_layout.series).  One pass over the image (runtime/cuda/lines/series.cuh).
/// With a temporal basis the coefficients lie in front of the images and share
/// their maps, and a packed matrix across them stands where the weights do; or they
/// lie behind the images, places of a volume then, which share that matrix.
/// Returns false, having written nothing, for a product that is not that.
bool emitSeries(func::FuncOp fn, ApplyOp apply, ArrayRef<Factor> factors, StringRef output) {
  const unsigned d = 3;
  if (argumentOf(apply.getInput()) != 0)
    return false;
  const unsigned rank = cast<RankedTensorType>(apply.getInput().getType()).getRank(), lead = rank - d;
  if (rank < d || lead > 1)
    return false;
  if (factors.size() != 5 || !undone(factors, 0) || !undone(factors, 1))
    return false;
  auto fft = dyn_cast<FFTOp>(factors[1].op);
  if (!fft || fft.getCentered() || fft.getInverse() || fft.getAxes() != ArrayRef<int64_t>{lead + 2})
    return false;
  Pointwise maps, weights;
  if (!pointwiseOf(factors[0], d, rank + 1, maps, true) || maps.rank != rank + 1 || !maps.complex || maps.along[1] < 0 ||
      maps.along[2] < 0)
    return false;
  bool behind = false; // the images in front of the coefficients
  bool sets = false;   // slices excited together: maps for so many coefficients each
  if (lead) {
    auto of = cast<RankedTensorType>(cast<MultiplyOp>(factors[0].op).getWeights().getType());
    auto mix = dyn_cast<MixOp>(factors[2].op);
    if (!mix || !mix.getPacked() || mix.getPlaces() || (mix.getAxis() != 1 && mix.getAxis() != 2))
      return false;
    behind = mix.getAxis() == 2;
    sets = cast<MultiplyOp>(factors[0].op).getEach();
    if (sets ? behind || !of.isDynamicDim(1)
             : behind ? !of.isDynamicDim(1) || of.getDimSize(2) != 1 : of.getDimSize(1) != 1)
      return false;
    if (behind)
      maps.along[0] = 1;
    auto type = cast<RankedTensorType>(mix.getWeights().getType());
    weights.arg = argumentOf(mix.getWeights());
    weights.complex = isa<ComplexType>(type.getElementType());
    const unsigned held = type.getRank(), lines = held - 2; // the lines' axis
    if (weights.arg < 0 || held != (behind ? d : d + 1) || type.getDimSize(held - 1) != 1 ||
        !type.isDynamicDim(1) || !type.isDynamicDim(lines) || !(type.getElementType().isF32() || weights.complex))
      return false;
    weights.along[0] = behind ? -1 : 1;
    weights.along[1] = lines;
  } else if (!pointwiseOf(factors[2], d, d, weights) || weights.rank != d || weights.complex || weights.bf16 ||
      weights.along[0] < 0 || weights.along[1] < 0 || weights.along[2] >= 0) {
    return false;
  }

  std::error_code error;
  llvm::raw_fd_ostream os(output, error);
  if (error) {
    fn.emitError() << "cannot write " << output << ": " << error.message();
    return true;
  }
  const unsigned out = fn.getFunctionType().getNumInputs() - 1;
  // A kernel each (`series_part`, series.cuh): five without a matrix, else one for every
  // number of coefficients, and of sets that divides it, by three kinds of length.
  const char *matrix = !lead ? "void" : weights.complex ? "mrlang_lines::cplx" : "float";
  const unsigned parts = 1 + 3 * (!lead ? 5 : sets ? 12 : 7);
  os << "/* Generated by mrlang-opt --mri-emit-lines: do not edit. */\n#include \"series.cuh\"\n\n"
     << "using namespace mrlang_lines;\n\n"
     << "MRLANG_SERIES(" << (maps.pairs ? "PairMaps, " : "Maps, ") << matrix << (sets ? ", true, " : ", false, ") << parts
     << ")\n/* parts: " << parts << " */\n#if MRLANG_FIRST\n";
  emitSignature(os, fn);
  os << "{\n";
  emitAlike(os, fn);
  os << "\tSeries f = {};\n\n";
  auto axis = [&](unsigned a) { return behind && a == 0 ? 0 : lead + a; }; // of the image
  for (unsigned a = 0; a < d; ++a) {
    os << "\tf.n[" << a << "] = (size_t)z0_" << axis(a) << ";\n";
    for (const Pointwise *p : {&maps, &weights})
      if (p->along[a] >= 0)
        os << "\tif (z" << p->arg << "_" << p->along[a] << " != z0_" << axis(a) << ")\n\t\treturn 1;\n";
  }
  auto start = [&](int arg, const char *type) { os << "(" << type << ")a" << arg << " + o" << arg; };
  os << "\tf.coils = (size_t)z" << maps.arg << "_0;\n\tf.src = ";
  start(0, "const cplx*");
  os << ";\n\tf.dst = ";
  start(out, "cplx*");
  os << ";\n\tf." << (weights.complex ? "turned = " : "weights = ");
  start(weights.arg, weights.complex ? "const cplx*" : "const float*");
  for (unsigned a = behind ? 1 : 0; a < 2; ++a)
    os << ";\n\tf.apart[" << a << "] = (size_t)t" << weights.arg << "_" << weights.along[a];
  os << ";\n\tf.rank = " << (!lead ? "1" : behind ? "(size_t)z0_1" : "(size_t)z0_0") << ";\n"
     << "\tf.next = " << (behind ? "f.rank * " : "") << "f.n[1] * f.n[2];\n";
  if (lead)
    os << "\tf.entry = (size_t)t" << weights.arg << "_0;\n\tf.between_ranks[0] = (size_t)t0_" << (behind ? 1 : 0) << ";\n"
       << "\tf.between_ranks[1] = (size_t)t" << out << "_" << (behind ? 1 : 0) << ";\n"
       << "\tif ((size_t)z" << weights.arg << "_0 != f.rank * (f.rank + 1) / 2)\n\t\treturn 1;\n";
  if (maps.along[0] >= 0)
    os << "\tf.between = f.n[1] * f.n[2];\n";
  os << "\tf.sets = " << (sets ? "(size_t)z" + std::to_string(maps.arg) + "_1" : std::string("1")) << ";\n";
  if (sets)
    os << "\tf.between_sets = (size_t)t" << maps.arg << "_1" << (maps.pairs ? " / 2" : "")
       << ";\n\tif ((0 == f.sets) || (0 != f.rank % f.sets))\n\t\treturn 1;\n";
  os << "\tf.adds = keeps();\n\n";
  emitAble(os, true, true);
  os << "\treturn series<" << matrix << (sets ? ", true" : "") << ">(f, " << (maps.pairs ? "PairMaps{ " : "Maps{ ");
  start(maps.arg, maps.pairs ? "const __nv_bfloat16*" : "const cplx*");
  os << ", (size_t)t" << maps.arg << "_0 });\n}\n#endif\n";
  return true;
}

/// The normal operator of coil maps and a regular pattern: maps, places that
/// fall on each other added (mri.fold), at most one transform along one of the
/// folded axes and weights there, or in their place a second fold, and all of it
/// back.  One pass over the image (runtime/cuda/lines/fold.cuh): what is
/// written here is the kernel's arguments put in its terms.  The innermost axis
/// must not fold: a block takes neighbours along it.
/// Returns false, having written nothing, for a product that is not that.
bool emitFolded(func::FuncOp fn, ApplyOp apply, ArrayRef<Factor> factors, StringRef output) {
  // Maps made where they are used, and a real image they are multiplied by.
  int scale = -1;
  SmallVector<int> made;
  if (factors.size() > 2 && madeOf(factors[1], 3, 0, made)) {
    scale = scaledBy(factors, 3, 3);
    if (scale < 0)
      return false;
    factors = factors.drop_front().drop_back();
  } else if (!factors.empty()) {
    made.clear();
    if (!madeOf(factors[0], 3, 0, made))
      made.clear();
  }
  // A convolution along the readout of the sums over the places.
  int alongReadout = -1;
  SmallVector<Factor> others;
  if (factors.size() > 7) {
    alongReadout = convolvedLast(factors.slice(2, 5));
    if (alongReadout >= 0) {
      others.assign(factors.begin(), factors.begin() + 2);
      others.append(factors.begin() + 7, factors.end());
      factors = others;
    }
  }
  const size_t count = factors.size();
  if (count < 4)
    return false;
  auto inputType = cast<RankedTensorType>(apply.getInput().getType());
  auto resultType = cast<RankedTensorType>(apply.getType());
  const unsigned d = inputType.getRank(), rank = d + 1;
  if (d < 2 || d > 3 || resultType.getRank() != d)
    return false;

  auto mirrored = [&](size_t i) { return undone(factors, i); };

  Pointwise maps;
  if (!mirrored(0) || !isa<FoldOp>(factors[1].op) || !mirrored(1) || (!made.empty() && d != 3))
    return false;
  if (made.empty() && (!pointwiseOf(factors[0], d, rank, maps) || maps.rank != rank || maps.partial || !maps.complex))
    return false;
  auto spanOf = [&](FoldOp f, unsigned &axis, unsigned &k) {
    k = cast<RankedTensorType>(f.getPhases().getType()).getRank();
    axis = static_cast<unsigned>(f.getAxis()) - 1; // of the image
    return f.getAxis() >= 1 && axis + k <= d;
  };
  FoldOp first = cast<FoldOp>(factors[1].op), second;
  unsigned axis, k;
  if (!spanOf(first, axis, k))
    return false;
  // Where the innermost axis folds, the places along the readout are in front
  // of the plane and not behind it (_layout.py, Flat): the kernel of a plane.
  const unsigned lead = axis + k == d ? 1 : 0;
  if (lead && (d != 3 || axis < 1 || !made.empty()))
    return false;
  if (alongReadout >= 0 && lead)
    return false;

  size_t i = 2;
  unsigned along = axis + k - 1;
  FFTOp fft;
  if (i < count && isa<FFTOp>(factors[i].op)) {
    fft = cast<FFTOp>(factors[i].op);
    if (!mirrored(i) || fft.getCentered() || fft.getInverse() || fft.getAxes().size() != 1)
      return false;
    along = static_cast<unsigned>(fft.getAxes()[0]) - 1;
    if (along < axis || along >= axis + k)
      return false;
    ++i;
  }
  int weights = -1;
  Pointwise W;
  if (fft && i < count && isa<FoldOp>(factors[i].op)) {
    // Lines that fold onto each other after their transform: only the other
    // axis changes.
    second = cast<FoldOp>(factors[i].op);
    unsigned at, both;
    if (!mirrored(i) || !spanOf(second, at, both) || both != 2 || k != 1 || at != lead)
      return false;
    ++i;
  } else if (i < count && isa<MultiplyOp>(factors[i].op)) {
    // Once, in the middle.
    if (count != 2 * i + 1 || factors[i].adjoint)
      return false;
    auto type = cast<RankedTensorType>(cast<MultiplyOp>(factors[i].op).getWeights().getType());
    weights = argumentOf(cast<MultiplyOp>(factors[i].op).getWeights());
    if (weights < 0 || !type.getElementType().isF32() || type.getRank() > d - lead)
      return false;
    W.rank = type.getRank();
  }
  if (count != 2 * i + (weights >= 0 ? 1 : 0))
    return false;

  std::error_code error;
  llvm::raw_fd_ostream os(output, error);
  if (error) {
    fn.emitError() << "cannot write " << output << ": " << error.message();
    return true;
  }
  const unsigned out = fn.getFunctionType().getNumInputs() - 1;
  // The image's outer axes, two of them: a flat image has one row of one.
  const int shift = lead ? -1 : 3 - static_cast<int>(d); // axis a of the image is N[a + shift]
  auto size = [](unsigned arg, unsigned axis) { return "z" + std::to_string(arg) + "_" + std::to_string(axis); };
  auto table = [&](FoldOp f, const char *name) {
    const unsigned to = argumentOf(f.getTo()), phases = argumentOf(f.getPhases());
    const unsigned axes = cast<RankedTensorType>(f.getPhases().getType()).getRank();
    os << "\tf." << name << " = Table{ (const int32_t*)a" << to << " + o" << to << ", (const cplx*)a" << phases
       << " + o" << phases << ", (unsigned)" << size(to, 0) << ", " << axes << " };\n";
  };
  const unsigned to = argumentOf(first.getTo()), phases = argumentOf(first.getPhases());

  os << "/* Generated by mrlang-opt --mri-emit-lines: do not edit. */\n#include \""
     << (made.empty() ? "fold.cuh" : "made.cuh") << "\"\n\n"
     << "using namespace mrlang_lines;\n\n";
  emitSignature(os, fn);
  os << "{\n";
  emitAlike(os, fn);
  os << "\tFolded f = {};\n\n";
  for (int a = 0; a < 2; ++a)
    os << "\tf.N[" << a << "] = " << (a < shift ? "1" : "(size_t)" + size(0, a - shift)) << ";\n";
  os << "\tf.nx = " << (lead ? "1" : "(size_t)" + size(0, d - 1)) << ";\n"
     << "\tf.along = " << along + shift << ";\n";
  table(first, "first");
  // The short sizes.
  os << "\tf.P = (unsigned)" << size(to, 1 + along - axis) << ";\n";
  if (second) {
    const unsigned other = argumentOf(second.getTo());
    table(second, "second");
    os << "\tf.rows = (unsigned)" << size(other, 1 + (1 - (along - lead))) << ";\n"
       << "\n\tif ((" << size(other, 1 + along - lead) << " != f.P) || ((size_t)f.second.many * f.rows != f.N["
       << 1 - (along - lead) << "]))\n\t\treturn 1;\n\n";
  } else {
    os << "\tf.second.many = 1;\n";
    if (k == 2)
      os << "\tf.rows = (unsigned)" << size(to, 1 + (1 - (along - axis))) << ";\n";
    else
      os << "\tf.rows = (unsigned)f.N[" << 1 - (along + shift) << "];\n";
  }
  // Every place of the image falls somewhere, and the maps are of its size.
  os << "\tif ((size_t)f.first.many * f.P" << (k == 2 ? " * f.rows" : "") << " != "
     << (k == 2 ? "f.N[0] * f.N[1]" : "f.N[" + std::to_string(along + shift) + "]") << ")\n\t\treturn 1;\n";
  for (unsigned a = 0; a < k; ++a)
    os << "\tif (" << size(phases, a) << " != " << size(0, axis + a) << ")\n\t\treturn 1;\n";
  for (unsigned a = 0; a < d; ++a) {
    os << "\tif (" << (made.empty() ? size(maps.arg, a + 1) : size(made[a + 1], 0)) << " != " << size(0, a)
       << ")\n\t\treturn 1;\n";
    if (scale >= 0)
      os << "\tif (" << size(scale, a) << " != " << size(0, a) << ")\n\t\treturn 1;\n";
  }
  if (weights >= 0) {
    os << "\n\tf.weights = (const float*)a" << weights << " + o" << weights << ";\n";
    for (unsigned a = 0; a < W.rank; ++a) {
      const unsigned of = a + 3 - lead - W.rank;
      const std::string want = of == 2 ? "f.nx" : static_cast<int>(of) == static_cast<int>(along) + shift ? "f.P" : "f.rows";
      os << "\tf.apart[" << of << "] = (1 == " << size(weights, a) << ") ? 0 : (size_t)t" << weights << "_" << a << ";\n"
         << "\tif ((1 != " << size(weights, a) << ") && ((size_t)" << size(weights, a) << " != " << want
         << "))\n\t\treturn 1;\n";
    }
  }
  if (alongReadout >= 0)
    os << "\n\tf.along_x = (const float*)a" << alongReadout << " + o" << alongReadout << ";\n"
       << "\tf.filled = (unsigned)" << size(alongReadout, 0) << ";\n"
       << "\tif (f.filled < f.nx)\n\t\treturn 1;\n";
  os << "\n\tf.transformed = " << (fft ? "true" : "false") << ";\n"
     << "\tf.scale = " << (fft ? "1.f / (float)f.P" : "1.f") << ";\n"
     << "\tf.coils = (size_t)" << size(made.empty() ? maps.arg : made[0], 0) << ";\n"
     << "\tf.src = (const cplx*)a0 + o0;\n\tf.dst = (cplx*)a" << out << " + o" << out << ";\n"
     << "\tf.adds = keeps();\n\n";
  // The planes and the maps made on the way are a processor's.
  const bool card = made.empty() && !lead;
  // Its convolution goes over the image once for a few coils.
  emitAble(os, alongReadout < 0, true, card);
  if (card)
    os << "#ifndef MRLANG_LINES_LIBRARY\n\tif (queried())\n\t\treturn fold_able(f);\n\n#endif\n";
  os << "\tEnds* const ends = ends_for(f.N[0] * f.N[1] * f.nx);\n\n"
     << "\tf.last = last_of(ends, true, 0);\n\n";
  if (!made.empty()) {
    emitMade(os, made, scale);
    os << "\treturn fold_normal(f, maps);\n}\n";
    return true;
  }
  os << "\tconst int code = " << (lead ? "fold_planes(f, (size_t)" + size(0, 0) + ", " : "fold_normal(f, ")
     << (maps.pairs ? "PairMaps{ (const __nv_bfloat16*)a" : "Maps{ (const cplx*)a") << maps.arg << " + o" << maps.arg
     << ", (size_t)t" << maps.arg << "_0 });\n\n"
     << "\tif ((0 == code) && (nullptr != ends))\n\t\tends->done = 1;\n\n"
     << "\treturn code;\n}\n";
  return true;
}

/// Transforms along one axis each, phases that follow from the place between
/// them and the way back, one after the other (mri.ramp; a rotation is five):
/// see `rules::Legs`.  One volume goes through all of them, in the output
/// itself unless the answer is added to it, a trip through memory for every
/// run of legs along the outer axes (runtime/cuda/lines/turns.cuh).  Maps in
/// front are summed as the first trip loads, those behind applied as the last
/// one stores, so no coil has a volume of its own either way; a weight that the
/// coils have in common is applied once for all of them, and a row of a basis
/// (a number for each) is one more kind of map.
///
/// With mri.dual_ramp for the ramps two volumes go through the legs together: the
/// product acts on pairs, whose axis is the one in front of the last three.  How the
/// two are handed over is said where they are read.
/// Returns false, having written nothing, for a product that is not that.
bool emitTurns(func::FuncOp fn, ApplyOp apply, ArrayRef<Factor> factors, StringRef output) {
  rules::Legs found;
  if (!found.take(described(factors)))
    return false;
  const unsigned d = 3;
  const unsigned rank = cast<FFTOp>(factors[found.legs[0].fft].op).getType().getDomain().getRank();
  // Every ramp a dual one of the same way, one to a leg, or none.
  unsigned duals = 0, gathers = 0;
  for (const auto &leg : found.legs)
    for (int i : leg.ramps)
      if (auto dual = dyn_cast<DualRampOp>(factors[i].op)) {
        if (factors[i].adjoint || leg.ramps.size() != 1 || argumentOf(dual.getBy()) < 0)
          return false;
        ++duals;
        gathers += dual.getGathers() ? 1 : 0;
      }
  if (duals && (duals != found.legs.size() || (gathers && gathers != duals)))
    return false;
  auto inputType = cast<RankedTensorType>(apply.getInput().getType());
  auto resultType = cast<RankedTensorType>(apply.getType());
  const bool pair = duals != 0;
  const unsigned whole = pair ? d + 1 : d; // the axes of a volume, or of two
  if ((rank != whole && rank != d + 1) || inputType.getRank() < whole || inputType.getRank() > whole + 1 ||
      resultType.getRank() < whole || resultType.getRank() > whole + 1)
    return false;
  // Several volumes, one after the other: of one image or of as many, each with
  // its own numbers and weights where those have the axis.
  const bool items = !pair && rank == d + 1, itemsIn = items && inputType.getRank() == d + 1,
             itemsOut = items && resultType.getRank() == d + 1;
  const bool coilsIn = !items && inputType.getRank() == whole + 1,
             coilsOut = !items && resultType.getRank() == whole + 1;
  if (coilsIn && coilsOut)
    return false;
  // Maps are the one factor that sees the coils: the first or the last.  All of a
  // coil's, or a number for it.
  auto lone = [](const Pointwise &p) { return llvm::all_of(p.along, [](int k) { return k < 0; }); };
  auto taken = [&](const Factor &f, bool ofCoils, Pointwise &p) {
    if (!pointwiseOf(f, d, whole + 1, p))
      return false;
    if (p.rank <= d || items)
      return true;
    if (!ofCoils || p.rank != whole + 1 || (p.partial && !lone(p)))
      return false;
    auto type = cast<RankedTensorType>(cast<MultiplyOp>(f.op).getWeights().getType());
    return type.isDynamicDim(0) && (!pair || (!type.isDynamicDim(1) && type.getDimSize(1) == 1));
  };
  SmallVector<Pointwise> load, store;
  for (int i : found.load) {
    Pointwise p;
    if (!taken(factors[i], coilsIn && i == found.load[0], p))
      return false;
    load.push_back(p);
  }
  for (int i : found.store) {
    Pointwise p;
    if (!taken(factors[i], coilsOut && i == found.store.back(), p))
      return false;
    store.push_back(p);
  }
  if ((coilsIn && (load.empty() || load[0].rank != whole + 1)) ||
      (coilsOut && (store.empty() || store.back().rank != whole + 1)))
    return false;
  const int in = argumentOf(apply.getInput());
  const unsigned out = fn.getFunctionType().getNumInputs() - 1;
  if (in < 0)
    return false;
  for (const auto &leg : found.legs)
    for (int i : leg.ramps)
      if (argumentOf(factors[i].op->getOperand(0)) < 0)
        return false;

  std::error_code ec;
  llvm::raw_fd_ostream os(output, ec, llvm::sys::fs::OF_Text);
  if (ec)
    return false;
  const std::string name = fn.getSymName().str();
  os << "/* Generated by mrlang-opt --mri-emit-lines: do not edit. */\n#include \"turns.cuh\"\n\n"
     << "using namespace mrlang_lines;\n\nnamespace " << name << "_ns MRLANG_LOCAL {\n\n"
     << "struct Run {\n\tconst cplx* src;\n\tcplx* dst;\n\tsize_t n[3], V, coils;\n\tbool adds, spends;\n";
  SmallVector<Pointwise> all;
  for (auto *ps : {&load, &store})
    for (const Pointwise &p : *ps)
      if (llvm::none_of(all, [&](const Pointwise &q) { return q.arg == p.arg; }))
        all.push_back(p);
  for (const Pointwise &p : all)
    os << "\tconst " << ctypeOf(p) << "* w" << p.arg << ";\n" << (p.rank > d && !items ? "\tsize_t each;\n" : "");

  // One coil after the other over the same few neighbours: `c` is the coil.  What the
  // coils have in common is done once: `taken` and `given`.  A weight without an
  // array is one, so that a phase needs no form of its own.
  auto ofCoil = [&](const Pointwise &p) { return p.rank > d && !items; };
  auto each = [&](const char *name, ArrayRef<Pointwise> ps) {
    os << "\tMRLANG_DEVICE cplx " << name << "(size_t g, cplx v) const\n\t{\n\t\tconst Run& r = *this;\n\t\t(void)r;\n\t\t(void)g;\n";
    if (llvm::any_of(ps, [&](const Pointwise &p) { return p.partial && !ofCoil(p); }))
      emitCoordinates(os, d, "n");
    for (const Pointwise &p : ps) {
      if (ofCoil(p))
        continue;
      if (!items)
        os << "\t\tif (nullptr != w" << p.arg << ")\n\t";
      emitWeight(os, d, "n", p);
    }
    os << "\t\treturn v;\n\t}\n";
  };
  auto coil = [&](ArrayRef<Pointwise> ps) {
    for (const Pointwise &p : ps) {
      if (!ofCoil(p))
        continue;
      const std::string w = "w" + std::to_string(p.arg), at = lone(p) ? "c" : "c * each + g";
      os << "\t\tv = " << (p.complex ? (p.conj ? "cmulc" : "cmul") : "cscale") << "(v, "
         << (p.pairs ? "pair_of(" + w + ", " + at + ")" : p.complex ? w + "[" + at + "]" : "widen(" + w + "[" + at + "])")
         << ");\n";
    }
  };
  os << "\n\tMRLANG_DEVICE cplx load(size_t c, size_t g) const\n\t{\n\t\tcplx v = src[c * V + g];\n";
  coil(load);
  os << "\t\treturn v;\n\t}\n"
     << "\tMRLANG_DEVICE void store(size_t c, size_t g, cplx v) const\n\t{\n";
  coil(store);
  os << "\t\tdst[c * V + g] = adds ? cadd(dst[c * V + g], v) : v;\n\t}\n";
  each("taken", load);
  each("given", store);
  os << "\n\tenum { Plain = " << (store.empty() ? 1 : 0) << ", Taken = " << (llvm::all_of(load, ofCoil) ? 0 : 1)
     << " }; /* the store is one of the values as they are; `taken` does something */\n};\n\n} // namespace\n\n";

  emitSignature(os, fn);
  os << "{\n";
  emitAlike(os, fn);
  os << "\tusing namespace " << name << "_ns;\n\n\tRun r;\n\tLeg legs[" << found.legs.size() << "] = {};\n\n";
  for (unsigned i = 0; i < d; ++i) {
    os << "\tr.n[" << i << "] = (size_t)z" << in << "_" << i + inputType.getRank() - d << ";\n";
    for (const Pointwise &p : all)
      if (p.along[i] >= 0)
        os << "\tif ((size_t)z" << p.arg << "_" << p.along[i] << " != r.n[" << i << "])\n\t\treturn 1;\n";
  }
  os << "\tr.V = r.n[0] * r.n[1] * r.n[2];\n\tr.src = (const cplx*)a" << in << " + o" << in << ";\n"
     << "\tr.dst = (cplx*)a" << out << " + o" << out << ";\n\tr.adds = keeps();\n\tr.spends = spends();\n\tr.coils = "
     << (coilsIn ? "(size_t)z" + std::to_string(in) + "_0" : coilsOut ? "(size_t)z" + std::to_string(out) + "_0" : "1") << ";\n";
  for (const Pointwise &p : all) {
    os << "\tr.w" << p.arg << " = (const " << ctypeOf(p) << "*)a" << p.arg << " + o" << p.arg << ";\n";
    if (ofCoil(p))
      os << "\tr.each = (size_t)t" << p.arg << "_0" << (p.pairs ? " / 2" : "") << ";\n";
  }
  // Two volumes lie where the caller has them: the stride from one to the other is
  // any, and an array may lack one, the change on the way in and the first on the way
  // out (turns.cuh).
  if (pair) {
    os << "\n\tRun two[2] = { r, r };\n\n";
    for (bool back : {false, true}) {
      const std::string a = std::to_string(back ? out : static_cast<unsigned>(in));
      const std::string at = "_" + std::string((back ? coilsOut : coilsIn) ? "1" : "0"), field = back ? "dst" : "src";
      if (back ? coilsOut : coilsIn)
        os << "\tif ((1 < r.coils) && ((size_t)t" << a << "_0 != r.V))\n\t\treturn 1;\n";
      os << "\tif (2 == z" << a << at << ")\n\t\ttwo[1]." << field << " = r." << field << " + t" << a << at
         << ";\n\telse\n\t\ttwo[" << (back ? 0 : 1) << "]." << field << " = nullptr;\n";
    }
  }
  // The number of volumes: off the data that has the axis, or the numbers.
  std::string many = itemsIn ? "(size_t)z" + std::to_string(in) + "_0" : "(size_t)z" + std::to_string(out) + "_0";
  if (items && !itemsIn && !itemsOut) {
    many.clear();
    for (const Pointwise &p : load)
      if (p.rank > d)
        many = "(size_t)z" + std::to_string(p.arg) + "_0";
  }
  // Not several volumes made of one, or made into one.
  emitAble(os, !items || (itemsIn && itemsOut), true, true);
  if (items)
    os << "\n\tconst Run whole = r;\n\n\tfor (size_t i = 0; i < " << many << "; i++) {\n\n"
       // One volume that all of them read is free with the last.
       << (itemsIn ? "\tr.src = whole.src + i * r.V;\n"
                   : "\tr.spends = whole.spends && (i + 1 == " + many + ");\n")
       << (itemsOut ? "\tr.dst = whole.dst + i * r.V;\n" : "\tr.adds = whole.adds || (0 < i);\n");
  for (const Pointwise &p : all)
    if (items && p.rank > d)
      os << "\tr.w" << p.arg << " = whole.w" << p.arg << " + i * t" << p.arg << "_0;\n";
  os << "\n";
  for (size_t l = 0; l < found.legs.size(); ++l) {
    if (items) // the one before had its own numbers
      os << "\tlegs[" << l << "] = Leg{};\n";
    os << "\tlegs[" << l << "].axis = " << found.legs[l].axis - (rank - d) << ";\n";
    for (int i : found.legs[l].ramps) {
      Value numbers = factors[i].op->getOperand(0);
      const std::string a = std::to_string(argumentOf(numbers));
      const bool each = cast<RankedTensorType>(numbers.getType()).getRank() == 2;
      os << "\tlegs[" << l << "].add((const double*)a" << a << " + o" << a << (each ? " + i * t" + a + "_0" : "")
         << ", " << (factors[i].adjoint ? "-1." : "1.")
         << ");\n";
      if (auto dual = dyn_cast<DualRampOp>(factors[i].op)) {
        const std::string by = std::to_string(argumentOf(dual.getBy()));
        os << "\tlegs[" << l << "].change((double*)a" << by << " + o" << by << ");\n";
      }
    }
  }
  const std::string turn = std::string("turn_volumes<") + (coilsIn ? "true" : "false") + ", " +
                           (coilsOut ? "true" : "false") + ", " +
                           (gathers ? "TURNS_GATHER" : pair ? "TURNS_CHANGE" : "TURNS_ONE") + ">(" +
                           (pair ? "two" : "&r") + ", legs, " + std::to_string(found.legs.size()) + ")";
  if (items)
    os << "\n\tif (0 != " << turn << ")\n\t\treturn 4;\n\t}\n\n\treturn ran(true);\n}\n";
  else
    os << "\n\treturn " << turn << ";\n}\n";
  return true;
}

/// A sampling boundary also stands on its own. In application order it
/// may gather, spread, or do both with distinct weights and basis ranks.
/// Its inputs are already fine grids or samples, with no pad or FFT.
bool emitSampling(func::FuncOp fn, ApplyOp apply, ArrayRef<Factor> factors, StringRef output) {
  if (factors.empty() || factors.size() > 2)
    return false;
  const bool gather = !factors.front().adjoint, spread = factors.back().adjoint;
  if (factors.size() == 2 && !(gather && spread))
    return false;

  const int input = argumentOf(apply.getInput()), out = fn.getNumArguments() - 1;
  auto array = [&](int arg, int rank) -> std::string {
    if (arg < 0 || arg > out)
      return {};
    auto type = dyn_cast<MemRefType>(fn.getArgument(arg).getType());
    if (!type || type.getRank() != rank)
      return {};
    auto complex = dyn_cast<ComplexType>(type.getElementType());
    if (!complex || !complex.getElementType().isF32())
      return {};
    const auto a = std::to_string(arg);
    auto dims = [&](const char *name) {
      std::string text = "{";
      for (int i = 0; i < rank; ++i)
        text += (i ? ", " : "") + std::string(name) + a + "_" + std::to_string(i);
      return text + "}";
    };
    return "{ (cplx*)a" + a + " + o" + a + ", " + std::to_string(rank) + ", " + dims("z") + ", " + dims("t") + " }";
  };
  std::string side[2] = {"{}", "{}"};
  int ranks[2] = {2, 2};
  for (const Factor &f : factors) {
    auto grid = dyn_cast_or_null<GridOp>(f.op);
    if (!grid)
      return false;
    auto weights = array(argumentOf(grid.getWeights()), 1);
    auto rows = grid.getRows() ? array(argumentOf(grid.getRows()), 2) : "{}";
    if (weights.empty() || rows.empty())
      return false;
    side[f.adjoint] = "{ " + weights + ", " + rows + " }";
    ranks[f.adjoint] = grid.getRows() ? 5 : 4;
  }
  auto from = array(input, ranks[0]), to = array(out, ranks[1]);
  if (from.empty() || to.empty())
    return false;

  std::error_code ec;
  llvm::raw_fd_ostream os(output, ec, llvm::sys::fs::OF_Text);
  if (ec) {
    fn.emitError() << "cannot write " << output << ": " << ec.message();
    return true;
  }
  os << "/* Generated by mrlang-opt --mri-emit-lines: do not edit. */\n#include \"sample_pass.cuh\"\n\n";
  emitSignature(os, fn);
  os << "{\n#ifdef MRLANG_LINES_CUBE\n\tusing namespace mrlang_lines;\n\treturn sample_pass<"
     << (gather ? "true" : "false") << ", " << (spread ? "true" : "false") << ">(\n\t\t"
     << from << ",\n\t\t" << to << ",\n\t\t" << side[0] << ",\n\t\t" << side[1]
     << ");\n#else\n\treturn 1;\n#endif\n}\n";
  return true;
}

/// Samples off the grid (mri.grid; `rules::Gridded`): what stands at the image, the
/// kernel's correction among it, is in the first pass of the transform there and in the
/// last of the one back, one coil and one coefficient at a time in one fine grid
/// (runtime/cuda/lines/grid.cuh).  Between them the samples are read off and spread by a
/// library that the caller names (samples.h).  The product of the two holds the samples of
/// one coil.
///
/// The coefficients are the image's (a basis), or a weight makes them from one image and
/// their sum is one again (the time segments of a field map).
/// Returns false, having written nothing, for a product that is not that.
bool emitGridded(func::FuncOp fn, ApplyOp apply, ArrayRef<Factor> factors, StringRef output) {
  const unsigned d = 3;
  rules::Gridded found;
  if (!found.take(described(factors)))
    return false;
  const bool there = found.grid >= 0, back = found.back >= 0;
  GridOp grids[2];
  if (there)
    grids[0] = cast<GridOp>(factors[found.grid].op);
  if (back)
    grids[1] = cast<GridOp>(factors[found.back].op);
  GridOp grid = there ? grids[0] : grids[1];
  const bool rows = static_cast<bool>(grid.getRows());
  const unsigned lead = rows ? 2 : 1, rank = d + lead;
  if (there && back && static_cast<bool>(grids[1].getRows()) != rows)
    return false;
  for (const Factor &f : factors)
    if (auto fft = dyn_cast<FFTOp>(f.op))
      if (fft.getAxes() != ArrayRef<int64_t>{lead, lead + 1, lead + 2})
        return false;

  const int in = argumentOf(apply.getInput());
  const unsigned out = fn.getFunctionType().getNumInputs() - 1;
  if (in < 0)
    return false;
  // Which of the two axes before the image's own an image has: the coils, the coefficients.
  struct Image {
    unsigned arg, rank;
    bool coils, rows;
  };
  auto axes = [&](unsigned arg, RankedTensorType type, bool &ok) {
    const unsigned r = type.getRank();
    ok = ok && r >= d && r <= rank;
    // Of one axis before a coil's: coefficients, where there are any.
    return Image{arg, r, r == rank, rows && r > d};
  };
  bool ok = true;
  Image from{}, to{};
  if (there)
    from = axes(in, cast<RankedTensorType>(apply.getInput().getType()), ok);
  if (back)
    to = axes(out, cast<RankedTensorType>(apply.getType()), ok);
  if (!ok)
    return false;
  SmallVector<Pointwise> load, store;
  auto read = [&](ArrayRef<int> which, SmallVectorImpl<Pointwise> &ps) {
    for (int i : which) {
      Pointwise p;
      if (!pointwiseOrMade(factors[i], d, rank, p))
        return false;
      ps.push_back(p);
    }
    return true;
  };
  if (!read(found.load, load) || !read(found.store, store))
    return false;
  int weights[2] = {-1, -1}, basis[2] = {-1, -1};
  for (int k = 0; k < 2; ++k) {
    if (!grids[k])
      continue;
    weights[k] = argumentOf(grids[k].getWeights());
    if (rows)
      basis[k] = argumentOf(grids[k].getRows());
    auto element = dyn_cast<ComplexType>(cast<RankedTensorType>(grids[k].getWeights().getType()).getElementType());
    if (weights[k] < 0 || (rows && basis[k] < 0) || !element || !element.getElementType().isF32())
      return false;
  }
  auto size = [](unsigned arg, unsigned axis) {
    return "(size_t)z" + std::to_string(arg) + "_" + std::to_string(axis);
  };
  // The coils: of the samples, of images that have them, or of a weight that makes them.
  std::string coils;
  if (!there)
    coils = size(in, 0);
  else if (!back)
    coils = size(out, 0);
  else if (from.coils)
    coils = size(in, 0);
  for (const Pointwise &p : load)
    if (coils.empty() && p.rank == rank)
      coils = size(p.arg, 0);
  if (coils.empty())
    return false;

  std::error_code ec;
  llvm::raw_fd_ostream os(output, ec, llvm::sys::fs::OF_Text);
  if (ec) {
    fn.emitError() << "cannot write " << output << ": " << ec.message();
    return true;
  }
  const std::string name = fn.getSymName().str();
  SmallVector<Pointwise> all;
  for (auto *ps : {&load, &store})
    for (const Pointwise &p : *ps)
      if (llvm::none_of(all, [&](const Pointwise &q) { return q.arg == p.arg; }))
        all.push_back(p);
  os << "/* Generated by mrlang-opt --mri-emit-lines: do not edit. */\n#include \"grid.cuh\"\n"
     << (llvm::any_of(all, [](const Pointwise &p) { return !p.made.empty(); }) ? "#include \"half_made.cuh\"\n" : "")
     << "\n#ifdef MRLANG_LINES_CUBE\nusing namespace mrlang_lines;\n\nnamespace " << name << "_ns MRLANG_LOCAL {\n\n"
     << "struct Run {\n\tconst cplx* src;\n\tcplx* dst;\n\tsize_t n[3];\n\tfloat scale;\n\tbool adds;\n\tLast sum;\n";
  for (const Pointwise &p : all)
    if (p.made.empty())
      os << "\tconst " << ctypeOf(p) << "* w" << p.arg << ";\n";
    else
      os << "\tHalfMade w" << p.arg << ";\n";
  os << "};\n\n";
  auto weighted = [&](ArrayRef<Pointwise> ps) {
    for (unsigned i = 0; i < d; ++i)
      os << "\t\tconst size_t c" << i << " = p" << i << ";\n\t\t(void)c" << i << ";\n";
    for (const Pointwise &p : ps)
      emitWeight(os, d, "r.n", p);
  };
  if (there) {
    // Several voxels of this do not fit a thread's registers (`heavyLoad`).
    os << "struct In {\n\tRun r;\n\tstatic constexpr bool heavy = " << (heavyLoad(load, d) ? "true" : "false")
       << ";\n";
    emitMaps(os, load);
    os << mapTemplate(load) << "\tMRLANG_DEVICE cplx load(size_t g, unsigned p0, unsigned p1, unsigned p2"
       << mapArgument(load) << ") const\n\t{\n"
       << "\t\tcplx v = cscale(r.src[g], r.scale);\n";
    weighted(load);
    os << "\t\treturn v;\n\t}\n};\n\n";
  }
  if (back) {
    os << "struct Out {\n\tRun r;\n\tMRLANG_DEVICE const Last& last() const { return r.sum; }\n";
    emitMaps(os, store);
    os << mapTemplate(store) << "\tMRLANG_DEVICE double store(size_t g, cplx v, unsigned p0, unsigned p1, unsigned p2"
       << mapArgument(store) << ") const\n\t{\n"
       << "\t\tv = cscale(v, r.scale);\n";
    weighted(store);
    os << "\t\tcplx now = r.adds ? cadd(r.dst[g], v) : v;\n"
       << "\t\tconst double part = (nullptr != r.sum.p) ? r.sum(g, now) : 0.;\n\n"
       << "\t\tr.dst[g] = now;\n\t\treturn part;\n\t}\n};\n\n";
  }
  os << "} // namespace\n#endif\n\n";

  emitSignature(os, fn);
  os << "{\n";
  emitAlike(os, fn);
  os << "#ifndef MRLANG_LINES_CUBE\n\treturn 1;\n#else\n\tusing namespace " << name << "_ns;\n\n"
     << "\tconst MrlangSamples* const s = samples_given();\n\n\tif (nullptr == s)\n\t\treturn 1;\n\n\tRun r = {};\n";
  const Image &image = there ? from : to;
  for (unsigned i = 0; i < d; ++i)
    os << "\tr.n[" << i << "] = " << size(image.arg, image.rank - d + i) << ";\n";
  if (there && back)
    for (unsigned i = 0; i < d; ++i)
      os << "\tif (" << size(to.arg, to.rank - d + i) << " != r.n[" << i << "])\n\t\treturn 1;\n";
  for (const Pointwise &p : all)
    for (unsigned i = 0; i < d; ++i)
      if (p.along[i] >= 0)
        os << "\tif (" << size(p.arg, p.along[i]) << " != r.n[" << i << "])\n\t\treturn 1;\n";
  os << "\n\tconst size_t V = r.n[0] * r.n[1] * r.n[2], M = (size_t)s->count, coils = " << coils << ", count = "
     << (rows ? size(basis[there ? 0 : 1], 0) : std::string("1")) << ";\n\t(void)V;\n";
  auto refuse = [&](const std::string &when) { os << "\tif (" << when << ")\n\t\treturn 1;\n"; };
  if (!there || !back)
    refuse(size(there ? out : in, 1) + " != M");
  else
    refuse("nullptr == s->between");
  for (const Image *i : {&from, &to}) {
    if (!(i == &from ? there : back))
      continue;
    if (i->rows)
      refuse(size(i->arg, i->rank - d - 1) + " != count");
    if (i->coils)
      refuse(size(i->arg, 0) + " != coils");
  }
  // A leading weight dimension is either shared or indexed at every
  // coil/coefficient. Check before the first gather or spread, including
  // when a caller supplies a descriptor with a truncated bank.
  for (const Pointwise &p : all) {
    if (!p.made.empty() || p.rank <= d)
      continue;
    const unsigned before = p.rank - d;
    for (unsigned k = 0; k < before; ++k) {
      auto n = size(p.arg, k);
      refuse("(" + n + " != 1) && (" + n + " != " + (lead - before + k == 0 ? "coils" : "count") + ")");
    }
  }
  for (int k = 0; k < 2; ++k)
    if (grids[k]) {
      refuse(size(weights[k], 0) + " != M");
      if (rows)
        refuse("(" + size(basis[k], 0) + " != count) || (0 == " + size(basis[k], 1) + ") || (0 != M % " + size(basis[k], 1) + ")");
    }
  // The weights and rows of the samples, for coefficient b.
  auto handed = [&](int k) {
    const std::string w = std::to_string(weights[k]), b = std::to_string(basis[k]);
    std::string text = "(0 == t" + w + "_0) ? nullptr : (const cplx*)a" + w + " + o" + w + ", ";
    if (!rows)
      return text + "nullptr, 1";
    return text + "(const cplx*)a" + b + " + o" + b + " + b * t" + b + "_0, (int64_t)(M / " + size(basis[k], 1) + ")";
  };
  os << "\n\tGrid a;\n\n\tif (!grid_of(r.n, s->size, s->touched, &a))\n\t\treturn 1;\n\n";
  if (back)
    os << "\tEnds* const ends = ends_for(V" << (to.rows ? " * count" : "") << (to.coils ? " * coils" : "") << ");\n";
  emitBanks(os, d, all);
  for (const Pointwise &p : all)
    if (!p.made.empty())
      os << "\tHalfMade there" << p.arg << " = {}, back" << p.arg << " = {};\n\n";
  os << "\tcudaStream_t stream = mrlang_lines::stream();\n\tcplx* const grid = (cplx*)s->grid;\n"
     << "\tconst bool adds = keeps();\n\tbool ok = true;\n\n"
     << "\tr.scale = 1.f / sqrtf((float)((size_t)s->size[0] * s->size[1] * s->size[2]));\n"
     << "\tr.sum = last_of(nullptr, false, 0);\n\n"
     << "\tfor (size_t c = 0; ok && (c < coils); c++) {\n\n\t\tcplx* const samples = "
     << (there && back ? std::string("(cplx*)s->between")
                       : "(cplx*)a" + std::to_string(there ? out : in) + " + o" + std::to_string(there ? out : in) +
                             " + c * M")
     << ";\n\n";
  auto place = [&](const Image &i) {
    std::string at = i.coils ? (i.rows ? "(c * count + b) * V" : "c * V") : i.rows ? "b * V" : "0";
    return "(cplx*)a" + std::to_string(i.arg) + " + o" + std::to_string(i.arg) + " + " + at;
  };
  // The maps of a coil along two axes, for the pass with the image there and that back.
  for (const Pointwise &p : all) {
    if (p.made.empty())
      continue;
    const std::string n = std::to_string(p.arg), one = "half_made(bank" + n + ", ";
    emitCoil(os, p);
    if (there)
      os << "\t\tok = ok && " << one << "0, &there" << n << ", stream);\n";
    if (back && there)
      os << "\t\tback" << n << " = there" << n << ";\n\n\t\tif (0 != grid_back_axis(a))\n\t";
    if (back)
      os << "\t\tok = ok && " << one << "grid_back_axis(a), &back" << n << ", stream);\n";
    os << "\n";
  }
  auto start = [&](ArrayRef<Pointwise> ps, const char *way) {
    SmallVector<unsigned> seen;
    for (const Pointwise &p : ps) {
      if (llvm::is_contained(seen, static_cast<unsigned>(p.arg)))
        continue;
      seen.push_back(p.arg);
      if (!p.made.empty()) {
        os << "\t\t\tr.w" << p.arg << " = " << way << p.arg << ";\n";
        continue;
      }
      os << "\t\t\tr.w" << p.arg << " = (const " << ctypeOf(p) << "*)a" << p.arg << " + o" << p.arg;
      const unsigned before = p.rank > d ? p.rank - d : 0;
      for (unsigned k = 0; k < before; ++k)
        os << " + ((1 == z" << p.arg << "_" << k << ") ? 0 : " << (lead - before + k == 0 ? "c" : "b") << ") * t"
           << p.arg << "_" << k;
      os << ";\n";
    }
  };
  if (there) {
    os << "\t\tfor (size_t b = 0; ok && (b < count); b++) {\n\n\t\t\tr.src = " << place(from) << ";\n";
    start(load, "there");
    os << "\t\t\tok = pass_grid_there(a, In{ r }, grid, stream)\n\t\t\t\t&& (0 == s->gather(s->self, " << handed(0)
       << ", grid, samples, (0 < b)" << (back ? "" : " || adds") << ", stream));\n\t\t}\n";
  }
  if (back) {
    os << "\n\t\tfor (size_t b = 0; ok && (b < count); b++) {\n\n\t\t\tr.dst = " << place(to) << ";\n";
    start(store, "back");
    // The first to write a place finds nothing there, and the last sees the answer.
    std::string first = "true", last = "true";
    if (!to.coils)
      first += " && (0 == c)", last += " && (c + 1 == coils)";
    if (rows && !to.rows)
      first += " && (0 == b)", last += " && (b + 1 == count)";
    os << "\t\t\tr.adds = adds || !(" << first << ");\n"
       << "\t\t\tr.sum = last_of(ends, " << last << ", (size_t)(r.dst - ((cplx*)a" << to.arg << " + o" << to.arg << ")));\n"
       << "\t\t\tok = grid_clear(a, grid, stream) && (0 == s->spread(s->self, " << handed(1)
       << ", samples, grid, stream))\n\t\t\t\t&& pass_grid_back(a, Out{ r }, grid, stream);\n\t\t}\n";
  }
  os << "\t}\n\n\tok = 0 == ran(ok);\n\n";
  if (back)
    os << "\tif (ok && (nullptr != ends))\n\t\tends->done = 1;\n\n";
  os << "\treturn ok ? 0 : 4;\n#endif\n}\n";
  return true;
}

/// The lines that were acquired (mri.lines) of maps and a transform along the two outer
/// axes of a volume, or a transform along the second and a matrix across the first, and
/// the way back from them, or both: a processor takes a few places of the readout through all
/// coils and makes no coil's image (runtime/cuda/lines/lined.cuh).
/// Returns false, having written nothing, for a product that is not that.
bool emitLined(func::FuncOp fn, ApplyOp apply, ArrayRef<Factor> factors, StringRef output) {
  const unsigned d = 3;
  if (argumentOf(apply.getInput()) != 0 || factors.size() < 3)
    return false;
  // As they act on the way there.
  const bool back = factors[0].adjoint;
  // There and back at once: the lines are kept nowhere.
  bool both = factors.size() % 2 == 0;
  for (size_t i = 0; both && i < factors.size() / 2; ++i)
    both = undone(factors, i);
  SmallVector<Factor> there(factors.begin(), both ? factors.begin() + factors.size() / 2 : factors.end());
  if (back)
    std::reverse(there.begin(), there.end());
  if (llvm::any_of(there, [&](const Factor &f) { return f.adjoint != back; }))
    return false;
  auto lines = dyn_cast<LinesOp>(there.back().op);
  if (!lines || lines.getType().getDomain().getRank() != d + 1)
    return false;
  ArrayRef<Factor> rest = ArrayRef<Factor>(there).drop_back();

  Pointwise maps, scaled;
  SmallVector<int> made;
  int scale = -1;
  if (!madeOf(rest[0], d, 0, made) && pointwiseOf(rest[0], d, d, scaled) && scaled.rank == d) {
    if (scaled.complex || scaled.bf16 || scaled.partial || rest.size() < 2 || !madeOf(rest[1], d, 0, made))
      return false;
    scale = static_cast<int>(scaled.arg);
    rest = rest.drop_front();
  }
  if (made.empty() && (!pointwiseOf(rest[0], d, d + 1, maps) || maps.rank != d + 1 || maps.partial || !maps.complex))
    return false;
  if (rest.size() < 2 || rest.size() > 3)
    return false;
  auto fft = dyn_cast<FFTOp>(rest[1].op);
  auto mix = rest.size() == 3 ? dyn_cast<MixOp>(rest[2].op) : MixOp();
  if (!fft || fft.getCentered() || fft.getInverse() || (rest.size() == 3 && !mix) ||
      fft.getAxes() != (mix ? ArrayRef<int64_t>{2} : ArrayRef<int64_t>{1, 2}))
    return false;
  int across = -1;
  if (mix) {
    auto type = cast<RankedTensorType>(mix.getWeights().getType());
    across = argumentOf(mix.getWeights());
    if (mix.getAxis() != 1 || mix.getPacked() || mix.getPlaces() || mix.getOver() || across < 0 ||
        type.getRank() != 2 || !isa<ComplexType>(type.getElementType()))
      return false;
  }
  const int at = argumentOf(lines.getAt()), weights = argumentOf(lines.getWeights());
  if (at < 0 || weights < 0)
    return false;

  std::error_code error;
  llvm::raw_fd_ostream os(output, error);
  if (error) {
    fn.emitError() << "cannot write " << output << ": " << error.message();
    return true;
  }
  const unsigned out = fn.getFunctionType().getNumInputs() - 1;
  const unsigned image = back || both ? out : 0;
  const int line = both ? -1 : back ? 0 : out, first = made.empty() ? maps.arg : made[0];
  os << "/* Generated by mrlang-opt --mri-emit-lines: do not edit. */\n#include \"lined.cuh\"\n\n"
     << "using namespace mrlang_lines;\n\n";
  emitSignature(os, fn);
  os << "{\n";
  emitAlike(os, fn);
  os << "\tLined f = {};\n\n";
  auto start = [&](int arg, const char *type) {
    os << "(" << type << ")a" << arg << " + o" << arg << ";\n";
  };
  auto same = [&](int arg, unsigned axis, const std::string &size) {
    os << "\tif (z" << arg << "_" << axis << " != " << size << ")\n\t\treturn 1;\n";
  };
  auto size = [](unsigned arg, unsigned axis) { return "z" + std::to_string(arg) + "_" + std::to_string(axis); };
  for (unsigned a = 0; a < d; ++a) {
    os << "\tf.n[" << a << "] = (size_t)" << size(image, a) << ";\n";
    if (made.empty())
      same(maps.arg, a + 1, size(image, a));
    else
      same(made[a + 1], 0, size(image, a));
    if (scale >= 0)
      same(scale, a, size(image, a));
  }
  if (both)
    for (unsigned a = 0; a < d; ++a)
      same(0, a, size(out, a));
  else
    same(line, 2, size(image, 2));
  if (!both)
    same(at, 0, size(line, 1));
  same(weights, 0, size(at, 0));
  os << "\tf.coils = (size_t)" << size(first, 0) << ";\n\tf.count = (size_t)" << size(at, 0) << ";\n\tf.image = ";
  start(image, "cplx*");
  os << "\tf.from = ";
  start(both ? 0 : image, "const cplx*");
  if (!both) {
    same(line, 0, size(first, 0));
    os << "\tf.between[0] = (size_t)t" << line << "_0;\n\tf.between[1] = (size_t)t" << line << "_1;\n\tf.lines = ";
    start(line, "cplx*");
  }
  os << "\tf.at = ";
  start(at, "const int32_t*");
  os << "\tf.weights = ";
  start(weights, "const cplx*");
  if (mix) {
    same(across, 1, size(image, 0));
    os << "\tf.partitions = (size_t)" << size(across, 0) << ";\n\tf.across = ";
    start(across, "const cplx*");
  }
  if (back || both)
    os << "\tf.adds = keeps();\n";
  os << "\n";
  emitAble(os, both, back || both);
  const char *way = both ? "LINED_BOTH" : back ? "LINED_BACK" : "LINED_THERE";
  if (made.empty()) {
    os << "\treturn lined(f, " << (maps.pairs ? "PairMaps" : "Maps") << "{ (const "
       << (maps.pairs ? "__nv_bfloat16" : "cplx") << "*)a" << maps.arg << " + o" << maps.arg << ", (size_t)t" << maps.arg
       << "_0 }, " << way << ");\n}\n";
    return true;
  }
  emitMade(os, made, scale);
  os << "\treturn lined(f, maps, " << way << ");\n}\n";
  return true;
}

/// A periodic wavelet transform along two or three axes: all axes of a level in
/// one pass, each level on the low band of the one before
/// (runtime/cuda/lines/wavelet.cuh).  The sizes are looked at when it runs.  A
/// processor has the lines of LowerWavelet.cpp instead.
/// Returns false, having written nothing, for a product that is not that.
bool emitLevels(func::FuncOp fn, ApplyOp apply, ArrayRef<Factor> factors, StringRef output) {
  SmallVector<DwtOp> steps;
  for (const Factor &f : factors) {
    auto step = dyn_cast<DwtOp>(f.op);
    if (!step || f.adjoint != factors[0].adjoint || (steps.size() && step.getFilters() != steps[0].getFilters()))
      return false;
    steps.push_back(step);
  }
  if (steps.empty())
    return false;
  const bool back = factors[0].adjoint; // the coarsest level first
  if (back)
    std::reverse(steps.begin(), steps.end());

  SmallVector<int64_t> along;
  for (DwtOp step : steps) {
    if (llvm::is_contained(along, step.getAxis()))
      break;
    along.push_back(step.getAxis());
  }
  const size_t many = along.size();
  if (many < 2 || many > 3 || steps.size() % many)
    return false;
  llvm::sort(along);
  const unsigned rank = cast<RankedTensorType>(apply.getInput().getType()).getRank();
  const int in = argumentOf(apply.getInput()), filters = argumentOf(steps[0].getFilters());
  if (in < 0 || filters < 0)
    return false;
  std::string rows;
  for (size_t l = 0; l < steps.size(); l += many)
    for (int64_t axis : along) {
      const auto level = ArrayRef<DwtOp>(steps).slice(l, many);
      const auto *step = llvm::find_if(level, [&](DwtOp s) { return static_cast<int64_t>(s.getAxis()) == axis; });
      if (step == level.end())
        return false;
      rows += "\t\t";
      for (Value n : const_cast<DwtOp &>(*step).getExtents()) {
        const int arg = argumentOf(n);
        if (arg < 0)
          return false;
        rows += "a" + std::to_string(arg) + ", ";
      }
      rows += "\n";
    }

  std::error_code error;
  llvm::raw_fd_ostream os(output, error);
  if (error) {
    fn.emitError() << "cannot write " << output << ": " << error.message();
    return true;
  }
  const unsigned out = fn.getFunctionType().getNumInputs() - 1;
  const std::string f = std::to_string(filters);
  os << "/* Generated by mrlang-opt --mri-emit-lines: do not edit. */\n#include \"wavelet.cuh\"\n\n"
     << "using namespace mrlang_lines;\n\n";
  emitSignature(os, fn);
  os << "{\n";
  emitAlike(os, fn);
  os << "\tconst unsigned along[] = { ";
  llvm::interleaveComma(along, os);
  os << " };\n\tconst int64_t shape[] = { ";
  for (unsigned d = 0; d < rank; ++d)
    os << (d ? ", " : "") << "z" << in << "_" << d;
  os << " };\n\tconst int64_t extents[] = {\n" << rows << "\t};\n\tWaves w = {};\n\n\tw.rank = " << rank
     << ";\n\tw.axes = " << many << ";\n\tw.levels = " << steps.size() / many
     << ";\n\tw.along = along;\n\tw.shape = shape;\n\tw.extents = extents;\n\tw.filters = (const float*)a" << f << " + o"
     << f << ";\n\tw.taps = z" << f << "_1;\n\tw.apart = t" << f << "_0;\n\tw.src = (const cplx*)a" << in << " + o" << in
     << ";\n\tw.dst = (cplx*)a" << out << " + o" << out << ";\n\tw.back = " << (back ? "true" : "false")
     << ";\n\n\treturn waved(w);\n}\n";
  return true;
}

struct EmitLinesPass : PassWrapper<EmitLinesPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(EmitLinesPass)
  EmitLinesPass() = default;
  EmitLinesPass(const EmitLinesPass &other) : PassWrapper(other) {}

  Option<std::string> output{
      *this, "output",
      llvm::cl::desc("Where the CUDA C++ of the kernel is written; nothing is "
                     "written for a function that is not such a product"),
      llvm::cl::init("")};

  StringRef getArgument() const final { return "mri-emit-lines"; }
  StringRef getDescription() const final {
    return "Write a product around a zero-filled transform as fused "
           "line-transform kernels in CUDA C++";
  }

  void runOnOperation() override {
    func::FuncOp fn = getOperation();
    if (output.empty())
      return;

    ApplyOp apply;
    unsigned applies = 0;
    fn.walk([&](ApplyOp op) {
      apply = op;
      ++applies;
    });
    if (applies != 1)
      return;

    SmallVector<Factor> factors;
    flatten(apply.getOp(), false, factors);

    if (emitFolded(fn, apply, factors, output) || emitTurns(fn, apply, factors, output) ||
        emitColumns(fn, apply, factors, output) || emitSeries(fn, apply, factors, output) ||
        emitLined(fn, apply, factors, output) ||
        emitLevels(fn, apply, factors, output) || emitGridded(fn, apply, factors, output) ||
        emitSampling(fn, apply, factors, output))
      return;

    Plan plan;
    if (!plan.take(factors))
      return;
    if (plan.lines != Plan::Both) {
      emitChain(fn, apply, plan, output);
      return;
    }

    // A transform and its adjoint around a middle: the passes along the
    // outer axes there, one kernel along the innermost axis that
    // transforms, applies the middle and transforms back, and the passes
    // back.  Without a zero-fill the transform is at the image's own size
    // and may be centred (a Cartesian normal): between a centred transform
    // and its adjoint the modulations cancel, and what is left is the
    // function read half a period on (lines.cuh, `Outer::centred`).
    ArrayRef<Factor> right = plan.load, middle = plan.waiting, left = plan.store;
    PadOp pad = plan.fill;
    FFTOp fft = plan.fft;
    // The matrix: Hermitian by its upper triangle, or a row onto the
    // samples and its adjoint with the weights of the samples between.
    const bool pair = static_cast<bool>(plan.down);
    MixOp mix = pair ? plan.down : plan.mix;
    bool centred = fft.getCentered();

    // The transform is over the last `spatial` axes of the padded data.
    // Before them: the coefficients the matrix mixes, where there is one,
    // and before those the axis a multiplication makes and its adjoint sums
    // (the coils), where the image has fewer axes than the padded data.
    unsigned rank = fft.getType().getCodomain().getRank();
    ArrayRef<int64_t> axes = fft.getAxes();
    unsigned d = axes.size();
    if (d < 1 || d > 3 || rank < d)
      return;
    for (unsigned i = 0; i < d; ++i)
      if (axes[i] != static_cast<int64_t>(rank - d + i))
        return;
    auto inputType = cast<RankedTensorType>(apply.getInput().getType());
    auto resultType = cast<RankedTensorType>(apply.getType());
    unsigned image = inputType.getRank();
    // One image that a multiplication on the way in takes to the images the
    // matrix adds up (segments), and its adjoint back to one.
    const bool spread = pair && image == d && rank == d + 2;
    if (resultType.getRank() != image || image < d || rank < image ||
        rank > image + (spread ? 2 : 1))
      return;
    bool coils = spread || rank == image + 1;
    bool rows = static_cast<bool>(mix);
    // One more axis in front of the image's: items (frames, contrasts)
    // that go through one after the other, each with its own weights where
    // a weight has that axis.
    // Two in front of all, of data that is no image but several coils' of several
    // items: they go through as items, and an item's weights come round
    // again with the next coil.  (Without this the plain kernel took them, three
    // times as long as one item after the other on an A40.)
    const bool round = !rows && image == d + 2 && rank == image && !plan.into && !plan.joint;
    if (!spread && !round && image != d + (rows ? 1 : 0) && image != d + (rows ? 1 : 0) + 1)
      return;
    bool items = round || (!spread && image == d + (rows ? 1 : 0) + 1);
    // The items lie in front of the coefficients, or between them and the
    // grid: then the matrix has an axis for them, a matrix per item.
    bool inside = rows && items && mix.getAxis() == rank - d - 2;
    if (rows && !inside && mix.getAxis() != rank - d - 1)
      return;
    unsigned lead = rank - d;

    // Maps that serve several coefficients each: of a coil, with a matrix across them.
    const bool served = rows && !inside && !pair && !items && coils && rank == d + 2;
    // The maps of a volume's coils may be made in the first and the last pass.
    const bool making = coils && !round && !plan.into && !plan.joint;
    auto pointwise = [&](const Factor &f, Pointwise &p) {
      if (making && pointwiseOrMade(f, d, rank, p) && !p.each)
        return true;
      if (making && !served)
        return false;
      p = {};
      return pointwiseOf(f, d, rank, p, served) && (!p.each || p.rank == rank);
    };

    SmallVector<Pointwise> R, M, L;
    for (const Factor &f : right) {
      Pointwise p;
      if (!pointwise(f, p) || p.conj)
        return;
      R.push_back(p);
    }
    for (const Factor &f : middle) {
      Pointwise p;
      if (!pointwise(f, p) || !p.made.empty())
        return;
      M.push_back(p);
    }
    for (const Factor &f : left) {
      Pointwise p;
      if (!pointwise(f, p) || (!p.conj && (p.complex || p.pairs))) // real ones are their own adjoints
        return;
      L.push_back(p);
    }
    const Pointwise *maps = llvm::find_if(R, [](const Pointwise &p) { return p.each; });
    if (maps == R.end())
      maps = nullptr;
    for (const Pointwise &p : L)
      if (p.each && (!maps || p.arg != maps->arg))
        return;
    for (const Pointwise &p : L)
      if (!p.made.empty() && llvm::none_of(R, [&](const Pointwise &q) { return q.arg == p.arg && q.made == p.made; }))
        return;
    for (const Pointwise &p : R)
      if (!p.made.empty() && (d != 3 || items || p.rank != rank))
        return;
    Pointwise K; // the matrix: one block per entry of the upper triangle
    int at = -1; // the argument with its table of places, if it has one
    bool runs = false; // the table has a run for every line, not a place for every entry
    if (rows) {
      int arg = argumentOf(mix.getWeights());
      auto wtype = cast<RankedTensorType>(mix.getWeights().getType());
      Type elem = wtype.getElementType();
      // Kept only at some places: (entries, kept) and a table over the
      // grid, a negative place for a matrix of zeros.
      if (Value places = mix.getPlaces()) {
        at = argumentOf(places);
        if (at < 0 || cast<RankedTensorType>(places.getType()).getRank() != d)
          return;
        runs = mix.getRuns();
        if (runs && (d != 3 || !pad))
          return;
      }
      if (inside && (at >= 0 || pair))
        return;
      if (pair) {
        // (1, images, *the last axes): a readout's worth where the weights
        // are the same for every line.
        unsigned trail = wtype.getRank() - 2;
        if (arg < 0 || argumentOf(plan.up.getWeights()) != arg ||
            plan.up.getAxis() != mix.getAxis() || trail < 1 || trail > d)
          return;
        for (unsigned i = d - trail; i < d; ++i) {
          if (!wtype.isDynamicDim(2 + i - (d - trail)))
            return;
          K.along[i] = 2 + i - (d - trail);
        }
        K.partial = trail < d;
      } else if (arg < 0 || wtype.getRank() != (at >= 0 ? 2 : inside ? d + 2 : d + 1)) {
        return;
      }
      K.arg = arg;
      K.rank = wtype.getRank();
      if (auto c = dyn_cast<ComplexType>(elem)) {
        K.complex = true;
        if (!c.getElementType().isF32())
          return;
      } else if (elem.isBF16()) {
        K.bf16 = true;
      } else if (!elem.isF32()) {
        return;
      }
    }
    if (round)
      for (ArrayRef<Pointwise> ps : {ArrayRef<Pointwise>(R), ArrayRef<Pointwise>(M), ArrayRef<Pointwise>(L)})
        for (const Pointwise &p : ps)
          if (p.rank > d + 1)
            return;
    // The matrix that the image is loaded through and the answer stored
    // through: (images, maps, *grid), the same one on both sides.  What the
    // kernel is given and gives are then maps, and the images are nowhere.
    Pointwise J;
    const bool joint = static_cast<bool>(plan.joint);
    const bool model = joint || static_cast<bool>(plan.into);
    // Flat images with coils: the model once an image, not once a coil.
    const bool perImage = model && coils && d == 2;
    // With coefficients beside the maps the matrix is one from sets of maps to the
    // coils, the same for every coefficient: (sets, coefficients, *grid) in and out.
    // The images it makes are the coils, which go through as items.
    const bool sets = model && !joint && rows && !inside && !coils && image == d + 2;
    int frames = -1, coilMaps = -1; // the arguments of a joint derivative
    if (joint) {
      // (images, parameters, *grid), (images, *grid), (coils, *grid): the
      // derivative makes both the coils and the images.
      frames = argumentOf(plan.joint.getImages());
      coilMaps = argumentOf(plan.joint.getMaps());
      auto wtype = cast<RankedTensorType>(plan.joint.getJac().getType());
      if (image != d + 1 || !coils || lead != 2 || wtype.getRank() != d + 2)
        return;
      for (Value w : {plan.joint.getImages(), plan.joint.getMaps()}) {
        auto c = dyn_cast<ComplexType>(cast<RankedTensorType>(w.getType()).getElementType());
        if (!c || !c.getElementType().isF32())
          return;
      }
      J.arg = argumentOf(plan.joint.getJac());
      J.rank = wtype.getRank();
      Type elem = wtype.getElementType();
      if (auto c = dyn_cast<ComplexType>(elem)) {
        J.complex = true;
        if (!c.getElementType().isF32())
          return;
      } else if (elem.isBF16()) {
        J.bf16 = true;
      } else if (!elem.isF32()) {
        return;
      }
      for (unsigned i = 0; i < d; ++i) {
        if (!wtype.isDynamicDim(2 + i))
          return;
        J.along[i] = 2 + i;
      }
    } else if (model) {
      MixOp j = plan.into;
      auto wtype = cast<RankedTensorType>(j.getWeights().getType());
      int arg = argumentOf(j.getWeights());
      if (arg < 0 || arg != argumentOf(plan.from.getWeights()) || j.getPlaces() ||
          (image != d + 1 && !sets) || j.getAxis() != 0 || plan.from.getAxis() != 0 ||
          wtype.getRank() != d + 2 || (coils && lead < 2))
        return;
      J.arg = arg;
      J.rank = wtype.getRank();
      Type elem = wtype.getElementType();
      if (auto c = dyn_cast<ComplexType>(elem)) {
        J.complex = true;
        if (!c.getElementType().isF32())
          return;
      } else if (elem.isBF16()) {
        J.bf16 = true;
      } else if (!elem.isF32()) {
        return;
      }
      for (unsigned i = 0; i < d; ++i) {
        if (!wtype.isDynamicDim(2 + i))
          return;
        J.along[i] = 2 + i;
      }
    }
    // The coil axis exists exactly when a multiplication on the way in is
    // typed to make it and an adjoint on the way out to sum it.
    auto changes = [&](ArrayRef<Factor> fs) {
      for (const Factor &f : fs) {
        auto t = cast<MultiplyOp>(f.op).getType();
        if (t.getDomain().getRank() != t.getCodomain().getRank())
          return true;
      }
      return false;
    };
    const bool made = coils && !joint;
    if (changes(right) != made || changes(left) != made || changes(middle))
      return;

    // The sizes: from the pad's operands (index arguments of the function)
    // where there is one, and otherwise the image's own, read off the
    // input; the number of coils off the weights that make that axis.
    unsigned in = argumentOf(apply.getInput());
    SmallVector<std::string> small(rank), large(rank);
    for (unsigned k = 0; k < rank; ++k) {
      if (pad) {
        int a = argumentOf(pad.getSizes()[k]), b = argumentOf(pad.getSizes()[rank + k]);
        if (a < 0 || b < 0)
          return;
        small[k] = "a" + std::to_string(a);
        large[k] = "a" + std::to_string(b);
      } else if (joint && k == 0) {
        small[k] = large[k] = "z" + std::to_string(coilMaps) + "_0";
      } else if (coils && k == 0) {
        for (const Pointwise &p : R)
          if (p.rank == rank)
            small[k] = large[k] = "z" + std::to_string(p.arg) + "_0";
        if (small[k].empty())
          return;
      } else if (spread && k == 1) {
        small[k] = large[k] = "z" + std::to_string(K.arg) + "_1";
      } else {
        small[k] = large[k] =
            "z" + std::to_string(in) + "_" + std::to_string(k - (coils ? 1 : 0) - (spread ? 1 : 0));
      }
    }

    if (model && !pad)
      small[sets ? 0 : lead - 1] = large[sets ? 0 : lead - 1] = "z" + std::to_string(J.arg) + "_0";

    std::string text;
    llvm::raw_string_ostream os(text);

    std::string name = fn.getSymName().str();
    const auto ctype = ctypeOf;

    // At the image's own size the same load, middle and store also run as
    // callbacks of cuFFT (callbacks.cuh), where the unit is compiled for that.
    const bool own = !pad && !model && !pair && d >= 2;
    const bool banks = llvm::any_of(R, [](const Pointwise &p) { return !p.made.empty(); });
    const bool called = own && !banks;
    // A volume there goes through the card's memory three times in place of
    // five, where its second axis has the two factors (cube.cuh).
    const bool cube = own && d == 3 && !rows;
    os << "/* Generated by mrlang-opt --mri-emit-lines: do not edit. */\n"
       << (cube ? "#include \"cube.cuh\"\n" : "#include \"lines.cuh\"\n")
       << (banks ? "#include \"half_made.cuh\"\n" : "")
       << (called ? "#ifdef MRLANG_LINES_CALLBACKS\n#include \"callbacks.cuh\"\n#endif\n" : "")
       << "\nusing namespace mrlang_lines;\n\nnamespace " << name << "_ns MRLANG_LOCAL {\n\n";

    // What the passes of one coil and one coefficient are handed.
    // The passes of all products have one layout (`Frame`) and are shared, except for
    // those with maps that they make.
    Slots slots;
    slots.on = !banks;
    for (auto [ps, first] : {std::pair<ArrayRef<Pointwise>, unsigned>(R, 0), {M, 2}, {L, 4}})
      for (const Pointwise &p : ps)
        slots.on = slots.give(p.arg, first) && slots.on;
    if (rows)
      slots.on = slots.give(K.arg, 6) && slots.on;
    Shared share(text, name + "_ns", slots.on, model ? "ModelFrame" : "Frame");
    const size_t layout = text.size();
    os << "struct Run {\n\tconst cplx* src;\n\tcplx* dst;\n\tcplx* buf[2];\n"
       << "\tsize_t n[3];\n\tunsigned P[3];\n\tLength len[3];\n\tunsigned count;\n"
       << "\tsize_t apart;\n"
       << "\tsize_t z0;\n\tunsigned zs; /* the slab of the first axis the inner passes are at */\n"
       << "\tbool adds; /* the answer is added to what the output holds */\n"
       << "\tfloat scale;\n\tLast last; /* a solver's work in the last store */\n";
    SmallVector<unsigned> seen;
    auto each = [&](ArrayRef<Pointwise> ps, auto fnc) {
      for (const Pointwise &p : ps)
        fnc(p);
    };
    auto once = [&](const Pointwise &p) {
      if (llvm::is_contained(seen, p.arg))
        return;
      seen.push_back(p.arg);
      if (p.made.empty())
        os << "\tconst " << ctype(p) << "* w" << p.arg << ";\n";
      else
        os << "\tHalfMade w" << p.arg << ";\n";
    };
    each(R, once);
    each(M, once);
    each(L, once);
    if (rows)
      once(K);
    const SmallVector<unsigned> used = seen;
    if (model)
      os << "\tconst " << ctype(J) << "* jac; /* of this image, a map after the other */\n"
         << "\tsize_t step, V;\n\tunsigned maps, reals;\n"
         << (plan.scale >= 0 ? "\tconst cplx* amp;\n" : "")
         << (joint ? "\tconst cplx *coil, *frame; /* this coil's map, this image */\n"
                     "\tsize_t own; /* where the unknown map of this coil lies */\n"
                   : "")
         << (perImage ? "#ifdef MRLANG_LINES_LIBRARY\n\tcplx *sum, *back; /* this image from the maps, and back, for all its coils */\n#endif\n" : "");
    if (at >= 0)
      os << "\tconst int* at;\n\tsize_t kept;\n";
    if (inside || pair)
      os << "\tsize_t entry;\n";
    os << "};\n\n";
    if (slots.on)
      text.resize(layout);

    // The place in a weight that does not vary along every transformed
    // axis, from the coordinates c0.. of the place in the grid.
    auto partialAny = [&](ArrayRef<Pointwise> ps) {
      return llvm::any_of(ps, [](const Pointwise &p) { return p.partial; });
    };
    auto coordinates = [&](const char *sizes) {
      os << "\t\tconst size_t c" << d - 1 << " = g % " << sizes << "[" << d - 1 << "];\n";
      if (d == 2)
        os << "\t\tconst size_t c0 = g / " << sizes << "[1];\n";
      else
        os << "\t\tconst size_t c1 = (g / " << sizes << "[2]) % " << sizes << "[1];\n"
           << "\t\tconst size_t c0 = g / ((size_t)" << sizes << "[2] * " << sizes << "[1]);\n";
      for (unsigned i = 0; i < d; ++i)
        os << "\t\t(void)c" << i << ";\n";
    };
    // The same from the pass itself, which knows where it is: the place
    // along its line, its row and its column.  A division of 64 bits for
    // every value read and written was most of the first and last passes
    // (A40, 192^3: 31 ms of 39); bartorch's passes are handed the two
    // (src/csrc/ops/paired.cu, ZIn::load(g, y, z)).
    auto handed = [&]() {
      os << "\t\tconst size_t c0 = line;\n";
      if (d == 3)
        os << "\t\tconst size_t c1 = row;\n";
      os << "\t\tconst size_t c" << d - 1 << " = col;\n";
      for (unsigned i = 0; i < d; ++i)
        os << "\t\t(void)c" << i << ";\n";
      os << "\t\t(void)line;\n\t\t(void)row;\n\t\t(void)col;\n";
    };
    const char *sizesNow = "r.n";
    // A complex weight that the first pass multiplies by and the last by its
    // conjugate, the coil maps, may wait in between in shared memory
    // (plane.cuh).
    const bool cached = d == 2 && !model && !spread;
    int keep = -1;
    if (cached)
      for (const Pointwise &p : R)
        if (keep < 0 && p.complex && !p.partial &&
            llvm::any_of(L, [&](const Pointwise &q) {
              return q.arg == p.arg && q.conj != p.conj && !q.partial;
            }))
          keep = static_cast<int>(p.arg);
    const char *kept = nullptr; // where it is, where it waits
    auto apply1 = [&](const Pointwise &p) {
      std::string at = "g";
      if (p.partial) {
        at = "0";
        for (unsigned i = 0; i < d; ++i)
          if (p.along[i] >= 0)
            at = "(" + at + ") * " + sizesNow + "[" + std::to_string(i) +
                 "] + c" + std::to_string(i);
      }
      std::string w = p.pairs ? "pair_of(" + slots.read(p) + ", " + at + ")" : slots.read(p) + "[" + at + "]";
      if (kept && static_cast<int>(p.arg) == keep)
        w = kept;
      if (!p.made.empty())
        w = "map_at(r.w" + std::to_string(p.arg) + ", map, c0, c1, c2)";
      if (p.complex)
        os << "\t\tv = " << (p.conj ? "cmulc" : "cmul") << "(v, " << w
           << ");\n";
      else
        os << "\t\tv = cscale(v, widen(" << w << "));\n";
    };

    // The first pass loads the image through the factors before the
    // transform; beyond the image's length a line is zero, which the pass
    // itself supplies.
    size_t from = text.size();
    if (model) {
      os << "struct Model {\n\n";
      // An image's value from the maps, and what it adds to each of them.
      // The first `reals` maps are real numbers.
      auto times = [&](const char *f) {
        return J.complex ? std::string("cmul") + f : std::string("cscale");
      };
      const std::string jac = slots.on ? "((const " + std::string(ctype(J)) + "*)r.jac)" : "r.jac";
      std::string value = J.complex ? jac + "[k * r.step + g]" : "widen(" + jac + "[k * r.step + g])";
      auto choose = [&](const char *kind, const char *args) {
        for (unsigned k : {2u, 3u, 4u, 5u, 6u, 0u})
          os << (k ? "\tcase " + std::to_string(k) : std::string("\tdefault")) << ": return " << kind
             << "<" << k << ">(r, " << args << ");\n";
      };
      const bool scaled = plan.scale >= 0;
      // With a scale the real maps add up apart, and are multiplied once.
      os << "template <unsigned K>\nMRLANG_DEVICE static cplx image_of(const Run& r, size_t g)\n{\n"
         << "\tconst unsigned maps = (0 != K) ? K : r.maps;\n\tcplx v = czero();\n"
         << (scaled ? "\tcplx u = czero();\n\n" : "\n")
         << "\tMRLANG_UNROLL\n\tfor (unsigned k = 0; k < maps; k++) {\n\n"
         << "\t\tcplx x = r.src[k * r.V + g];\n\n\t\tif (k < r.reals)\n\t\t\tx.y = 0.f;\n\n"
         << "\t\tx = " << times("") << "(x, " << value << ");\n\n"
         << (scaled ? "\t\tif (k < r.reals)\n\t\t\tu = cadd(u, x);\n\t\telse\n\t\t\tv = cadd(v, x);\n\t}\n\n"
                      "\treturn cadd(v, cmul(u, r.amp[g]));\n}\n\n"
             : joint ? "\t\tv = cadd(v, x);\n\t}\n\n"
                       "\treturn cadd(cmul(v, r.coil[g]), cmul(r.src[r.own + g], r.frame[g]));\n}\n\n"
                    : "\t\tv = cadd(v, x);\n\t}\n\n\treturn v;\n}\n\n")
         << "MRLANG_DEVICE static cplx image_at(const Run& r, size_t g)\n{\n\tswitch (r.maps) {\n";
      choose("image_of", "g");
      os << "\t}\n}\n\n"
         << "template <unsigned K>\nMRLANG_DEVICE static void add_to(const Run& r, size_t g, cplx v)\n{\n"
         << "\tconst unsigned maps = (0 != K) ? K : r.maps;\n"
         << (scaled ? "\tconst cplx u = cmulc(v, r.amp[g]);\n\n"
             : joint ? "\n\tr.dst[r.own + g] = cadd(r.dst[r.own + g], cmulc(v, r.frame[g]));\n"
                       "\tv = cmulc(v, r.coil[g]);\n\n"
                     : "\n")
         << "\tMRLANG_UNROLL\n\tfor (unsigned k = 0; k < maps; k++) {\n\n"
         << "\t\tcplx x = " << times(J.complex ? "c" : "")
         << (scaled ? "((k < r.reals) ? u : v, " : "(v, ") << value << ");\n\n"
         << "\t\tif (k < r.reals)\n\t\t\tx.y = 0.f;\n\n"
         << "\t\tr.dst[k * r.V + g] = cadd(r.dst[k * r.V + g], x);\n\t}\n}\n\n"
         << "MRLANG_DEVICE static void add_at(const Run& r, size_t g, cplx v)\n{\n\tswitch (r.maps) {\n";
      choose("add_to", "g, v");
      os << "\t}\n}\n\n";
    }
    // The coils of an image share what the signal model makes of the maps:
    // on the host that is one volume, made before them and gone back through
    // after them, a map after the other so that the loops vectorize.  A coil
    // then reads and writes images, with no choice left for every value.
    if (perImage) {
      const bool scaled = plan.scale >= 0;
      const std::string weight = J.complex ? "j[g]" : "widen(j[g])";
      const std::string scale = J.complex ? "cmul" : "cscale";
      os << "#ifdef MRLANG_LINES_LIBRARY\n"
         << "static inline void maps_to_image(const Run& r, size_t from, size_t to)\n{\n"
         << "\tcplx* const v = r.sum;\n\n"
         << "\tfor (size_t g = from; g < to; g++)\n\t\tv[g] = r.back[g] = czero();\n\n"
         << "\tfor (unsigned k = 0; k < r.maps; k++) {\n\n"
         << "\t\tconst cplx* x = r.src + k * r.V;\n\t\tconst " << ctype(J) << "* j = (const " << ctype(J) << "*)r.jac + k * r.step;\n"
         << "\t\tconst float im = (k < r.reals) ? 0.f : 1.f;\n\n"
         << "\t\tMRLANG_APART\n\t\tfor (size_t g = from; g < to; g++) {\n\n"
         << "\t\t\tcplx one = x[g];\n\n\t\t\tone.y *= im;\n"
         << "\t\t\tv[g] = cadd(v[g], " << scale << "(one, " << weight << "));\n\t\t}\n";
      if (scaled)
        os << "\n\t\tif (k + 1 == r.reals) {\n\n\t\t\tMRLANG_APART\n"
           << "\t\t\tfor (size_t g = from; g < to; g++)\n\t\t\t\tv[g] = cmul(v[g], r.amp[g]);\n\t\t}\n";
      os << "\t}\n}\n\n"
         << "static inline void image_to_maps(const Run& r, size_t from, size_t to)\n{\n"
         << "\tconst cplx* const v = r.back;\n\n"
         << "\tfor (unsigned k = 0; k < r.maps; k++) {\n\n"
         << "\t\tcplx* x = r.dst + k * r.V;\n\t\tconst " << ctype(J) << "* j = (const " << ctype(J) << "*)r.jac + k * r.step;\n"
         << "\t\tconst bool real = k < r.reals;\n\t\tconst float im = real ? 0.f : 1.f;\n\n"
         << "\t\tMRLANG_APART\n\t\tfor (size_t g = from; g < to; g++) {\n\n"
         << "\t\t\tcplx one = " << scale << (J.complex ? "c(" : "(")
         << (scaled ? "real ? cmulc(v[g], r.amp[g]) : v[g]" : "v[g]") << ", " << weight << ");\n\n"
         << "\t\t\tone.y *= im;\n\t\t\tx[g] = cadd(x[g], one);\n\t\t}\n\t}\n}\n#endif\n\n";
      // What a coil reads and writes then: the image, not the maps.
      os << "MRLANG_DEVICE static cplx value_at(const Run& r, size_t g)\n{\n"
         << "#ifdef MRLANG_LINES_LIBRARY\n\treturn "
         << (joint ? "cadd(cmul(r.sum[g], r.coil[g]), cmul(r.src[r.own + g], r.frame[g]))" : "r.sum[g]")
         << ";\n#else\n\treturn image_at(r, g);\n#endif\n}\n\n"
         << "MRLANG_DEVICE static void add_value(const Run& r, size_t g, cplx v)\n{\n"
         << "#ifdef MRLANG_LINES_LIBRARY\n"
         << (joint ? "\tr.dst[r.own + g] = cadd(r.dst[r.own + g], cmulc(v, r.frame[g]));\n"
                     "\tr.back[g] = cadd(r.back[g], cmulc(v, r.coil[g]));\n"
                   : "\tr.back[g] = cadd(r.back[g], v);\n")
         << "#else\n\tadd_at(r, g, v);\n#endif\n}\n\n";
    }
    const char *read = perImage ? "Model::value_at(r, g)" : model ? "Model::image_at(r, g)" : "r.src[g]";
    std::string write =
        model ? std::string(perImage ? "Model::add_value" : "Model::add_at") + "(r, g, v);\n\t}\n"
              : std::string("cplx now = ") +
                    (coils ? "cadd(r.dst[g], v)" : "r.adds ? cadd(r.dst[g], v) : v") +
                    ";\n\t\tconst double part = (nullptr != r.last.p) ? r.last(g, now) : 0.;\n\n"
                    "\t\tr.dst[g] = now;\n\t\treturn part;\n\t}\n";
    // What the store returns is a solver's sum (lines.cuh, `Last`).  With a
    // signal model a place is written once for every image: not the end.
    const char *stored = model ? "void" : "double";
    if (model) {
      os << "};\n\n";
      share.define(from, "Model");
      from = text.size();
    }
    os << "struct In {\n\tRun r;\n\tcplx* out;\n"
       << "\tMRLANG_DEVICE cplx load(size_t g) const\n\t{\n\t\tcplx v = " << read << ";\n";
    if (partialAny(R))
      coordinates("r.n");
    if (anyMade(R))
      os << "\t\tconst Here map;\n";
    each(R, apply1);
    os << "\t\treturn v;\n\t}\n";
    if (d >= 2 && partialAny(R)) {
      emitMaps(os, R);
      os << mapTemplate(R) << "\tMRLANG_DEVICE cplx load(size_t g, unsigned line, unsigned row, unsigned col"
         << mapArgument(R) << ") const\n"
         << "\t{\n\t\tcplx v = " << read << ";\n";
      handed();
      each(R, apply1);
      os << "\t\treturn v;\n\t}\n";
    }
    if (keep >= 0) {
      const Pointwise &map = *llvm::find_if(R, [&](const Pointwise &p) {
        return static_cast<int>(p.arg) == keep;
      });
      const std::string w = slots.read(map);
      os << "#ifdef MRLANG_LINES_MANY\n"
         << "\tstatic constexpr bool HOLDS = " << (model ? "false" : "true") << ";\n"
         << "\tMRLANG_DEVICE cplx image(size_t g) const { return " << read << "; }\n"
         << "\tMRLANG_DEVICE cplx load_kept(cplx v, size_t g, unsigned line, unsigned "
            "row, unsigned col, cplx* slot) const\n"
         << "\t{\n\t\tconst cplx map = "
         << (map.pairs ? "pair_of(" + w + ", g)" : w + "[g]") << ";\n\n\t\t*slot = map;\n";
      handed();
      kept = "map";
      each(R, apply1);
      kept = nullptr;
      os << "\t\treturn v;\n\t}\n"
         << "\tMRLANG_DEVICE cplx load_held(cplx v, size_t g, unsigned line, unsigned "
            "row, unsigned col) const\n\t{\n";
      handed();
      each(R, apply1);
      os << "\t\treturn v;\n\t}\n#endif\n";
    }
    // Neighbours together on the host, an image of the sum after the other, so
    // that the loops over them vectorize.
    const bool many_maps = model && !joint && !perImage && !plan.real && plan.scale < 0;
    const std::string weightAt = J.complex ? "j[c]" : "widen(j[c])";
    auto runs_of = [&](ArrayRef<Pointwise> ps) {
      if (partialAny(ps))
        coordinates("r.n");
      each(ps, apply1);
    };
    if (many_maps) {
      os << "#ifdef MRLANG_LINES_LIBRARY\n"
         << "\tvoid load_many(size_t from, size_t n, cplx* __restrict to) const\n\t{\n"
         << "\t\tfor (unsigned k = 0; k < r.maps; k++) {\n\n"
         << "\t\t\tconst cplx* const x = r.src + k * r.V + from;\n"
         << "\t\t\tconst " << ctype(J) << "* const j = (const " << ctype(J) << "*)r.jac + k * r.step + from;\n\n"
         << "\t\t\tMRLANG_APART\n\t\t\tfor (size_t c = 0; c < n; c++) {\n\n"
         << "\t\t\t\tconst cplx one = " << (J.complex ? "cmul" : "cscale") << "(x[c], " << weightAt << ");\n\n"
         << "\t\t\t\tto[c] = (0 == k) ? one : cadd(to[c], one);\n\t\t\t}\n\t\t}\n";
      if (!R.empty()) {
        os << "\n\t\tMRLANG_APART\n\t\tfor (size_t c = 0; c < n; c++) {\n\n"
           << "\t\tconst size_t g = from + c;\n\t\tcplx v = to[c];\n\n";
        runs_of(R);
        os << "\t\tto[c] = v;\n\t\t}\n";
      }
      os << "\t}\n#endif\n";
    }
    os << "\tMRLANG_DEVICE void store(size_t g, cplx v) const { out[g] = v; "
          "}\n};\n\n";
    share.define(from, "In");
    from = text.size();

    if (!rows) {
      os << "struct Mid {\n\tRun r;\n"
         << "\tMRLANG_DEVICE cplx mid(size_t g, cplx v) const\n\t{\n";
      sizesNow = "r.P";
      if (partialAny(M))
        coordinates("r.P");
      each(M, apply1);
      os << "\t\treturn v;\n\t}\n";
      if (cube && partialAny(M)) {
        os << "\tMRLANG_DEVICE cplx mid(size_t g, cplx v, unsigned line, unsigned row, unsigned col) const\n\t{\n";
        handed();
        each(M, apply1);
        os << "\t\treturn v;\n\t}\n";
      }
      sizesNow = "r.n";
      os << "};\n\n";
    } else if (pair) {
      // s = sum_j w[j] v[j] at every sample, weighted there; out[k] =
      // conj(w[k]) s.  The images' weights are `block` apart.
      os << "struct Mid {\n\tRun r;\n\tsize_t block;\n"
         << "\tMRLANG_DEVICE cplx between(size_t g, cplx v) const\n\t{\n";
      sizesNow = "r.P";
      if (partialAny(M))
        coordinates("r.P");
      each(M, apply1);
      os << "\t\t(void)g;\n\t\treturn v;\n\t}\n\n"
         << "\ttemplate <unsigned R>\n"
         << "\tMRLANG_DEVICE void mixed(size_t g, cplx* v) const\n\t{\n"
         << "\t\tconst unsigned count = (0 != R) ? R : r.count;\n";
      std::string at = "g";
      if (K.partial) {
        coordinates("r.P");
        at = "0";
        for (unsigned i = 0; i < d; ++i)
          if (K.along[i] >= 0)
            at = "(" + at + ") * r.P[" + std::to_string(i) + "] + c" + std::to_string(i);
      }
      sizesNow = "r.n";
      std::string w = slots.read(K) + "[c * block + at]";
      auto times = [&](bool conj, const char *x) {
        return K.complex ? std::string(conj ? "cmulc(" : "cmul(") + x + ", " + w + ")"
                         : std::string("cscale(") + x + ", widen(" + w + "))";
      };
      os << "\t\tconst size_t at = " << at << ";\n\t\tcplx s = czero();\n\n"
         << "\t\tMRLANG_UNROLL\n\t\tfor (unsigned c = 0; c < count; c++)\n"
         << "\t\t\ts = cadd(s, " << times(false, "v[c]") << ");\n\n"
         << "\t\ts = between(g, s);\n\n"
         << "\t\tMRLANG_UNROLL\n\t\tfor (unsigned c = 0; c < count; c++)\n"
         << "\t\t\tv[c] = " << times(true, "s") << ";\n\t}\n\n";
    } else {
      // out[k] = sum_j w[k, j] v[j], the upper triangle given: entry (lo,
      // hi) at lo + hi (hi + 1) / 2, a block of the grid apart, the lower
      // triangle its conjugate.  Each entry is read once.
      os << "struct Mid {\n\tRun r;\n\tsize_t block;\n"
         // The count as a constant for the usual ranks, so that the sums
         // are unrolled and kept in registers (bartorch compiles a unit a
         // rank, paired_rank.cu); 0 reads it at run time.
         << "\ttemplate <unsigned R>\n"
         << "\tMRLANG_DEVICE void " << (at >= 0 ? "matrix(size_t place" : "mixed(size_t g")
         << ", cplx* v) const\n\t{\n"
         << "\t\tconst unsigned count = (0 != R) ? R : r.count;\n"
         << "\t\tcplx o[(0 != R) ? R : MRLANG_LINES_MOST];\n\n"
         << "\t\tMRLANG_UNROLL\n"
         << "\t\tfor (unsigned c = 0; c < count; c++)\n\t\t\to[c] = czero();\n\n"
         << "\t\tMRLANG_UNROLL\n"
         << "\t\tfor (unsigned hi = 0; hi < count; hi++)\n"
         << "\t\t\tMRLANG_UNROLL\n"
         << "\t\t\tfor (unsigned lo = 0; lo <= hi; lo++) {\n\n";
      std::string w = slots.read(K) +
                      "[(size_t)(lo + hi * (hi + 1) / 2) * block + " +
                      (at >= 0 ? "place]" : "g]");
      if (K.complex)
        os << "\t\t\t\tcplx m = " << w << ";\n"
           << "\t\t\t\to[lo] = cadd(o[lo], cmul(v[hi], m));\n\n"
           << "\t\t\t\tif (lo != hi)\n"
           << "\t\t\t\t\to[hi] = cadd(o[hi], cmulc(v[lo], m));\n";
      else
        os << "\t\t\t\tfloat m = widen(" << w << ");\n"
           << "\t\t\t\to[lo] = cadd(o[lo], cscale(v[hi], m));\n\n"
           << "\t\t\t\tif (lo != hi)\n"
           << "\t\t\t\t\to[hi] = cadd(o[hi], cscale(v[lo], m));\n";
      os << "\t\t\t}\n\n\t\tMRLANG_UNROLL\n"
         << "\t\tfor (unsigned c = 0; c < count; c++)\n"
         << "\t\t\tv[c] = o[c];\n\t}\n\n";
      // Kept only at some places: zero at the others.
      if (runs)
        // Of every line of the innermost axis one run, as the lines of a volume meet
        // the ball or the cylinder of the samples: two numbers a line in place of one
        // an entry (512^3: 2 MiB for 512).  A pass asks for the line once (`of_row`,
        // lines.cuh), and leaves out those with nothing.
        os << "\tstruct Row {\n\t\tconst Mid& m;\n\t\tsize_t from, place;\n\t\tunsigned start, length, P;\n\n"
           << "\t\tMRLANG_DEVICE bool empty() const { return 0 == length; }\n\n"
           << "\t\ttemplate <unsigned R>\n"
           << "\t\tMRLANG_DEVICE void mixed(size_t g, cplx* v) const\n\t\t{\n"
           << "\t\t\tconst unsigned count = (0 != R) ? R : m.r.count, e = (unsigned)(g - from);\n"
           << "\t\t\tconst unsigned on = (e < start) ? e + P - start : e - start;\n\n"
           << "\t\t\tif (on < length) {\n\n\t\t\t\tm.template matrix<R>(place + on, v);\n\t\t\t\treturn;\n\t\t\t}\n\n"
           << "\t\t\tMRLANG_UNROLL\n"
           << "\t\t\tfor (unsigned c = 0; c < count; c++)\n\t\t\t\tv[c] = czero();\n\t\t}\n\t};\n\n"
           << "\tMRLANG_DEVICE Row of_row(size_t row) const\n\t{\n"
           << "\t\tconst unsigned both = (unsigned)r.at[2 * row + 1], P = r.P[" << d - 1 << "];\n\n"
           << "\t\treturn Row{ *this, row * P, (size_t)(unsigned)r.at[2 * row], both & 0xffffu, both >> 16, P };\n\t}\n\n"
           << "\ttemplate <unsigned R>\n"
           << "\tMRLANG_DEVICE void mixed(size_t g, cplx* v) const\n\t{\n"
           << "\t\tof_row(g / r.P[" << d - 1 << "]).template mixed<R>(g, v);\n\t}\n\n";
      else if (at >= 0)
        os << "\ttemplate <unsigned R>\n"
           << "\tMRLANG_DEVICE void mixed(size_t g, cplx* v) const\n\t{\n"
           << "\t\tconst unsigned count = (0 != R) ? R : r.count;\n"
           << "\t\tconst int place = r.at[g];\n\n"
           << "\t\tif (0 <= place) {\n\n\t\t\tmatrix<R>((size_t)place, v);\n\t\t\treturn;\n\t\t}\n\n"
           << "\t\tMRLANG_UNROLL\n"
           << "\t\tfor (unsigned c = 0; c < count; c++)\n\t\t\tv[c] = czero();\n\t}\n\n";
    }
    if (rows) {
      // The host takes neighbours together (lines.cuh, `middle_run`), an
      // entry of the matrix at a time, so that the loops over them vectorize.
      if (!pair && (at < 0 || runs)) {
        const std::string w = slots.read(K);
        const char *times = K.complex ? "cmul" : "cscale", *back = K.complex ? "cmulc" : "cscale";
        os << "#ifdef MRLANG_LINES_LIBRARY\n"
           << "\tvoid " << (runs ? "matrix_run" : "mix_run") << "(size_t g, cplx* row, size_t S, size_t n) const\n\t{\n"
           << "\t\tcplx o[MRLANG_LINES_MOST][MRLANG_LINES_RUN];\n\n"
           << "\t\tfor (unsigned hi = 0; hi < r.count; hi++) {\n\n"
           << "\t\t\tconst cplx* __restrict high = row + hi * S;\n"
           << "\t\t\tcplx* __restrict to = o[hi];\n"
           << "\t\t\tconst " << ctype(K) << "* __restrict m = " << w
           << " + (size_t)(hi + hi * (hi + 1) / 2) * block + g;\n\n"
           << "\t\t\tMRLANG_APART\n\t\t\tfor (size_t e = 0; e < n; e++)\n"
           << "\t\t\t\tto[e] = " << times << "(high[e], " << (K.complex ? "m[e]" : "widen(m[e])") << ");\n\n"
           << "\t\t\tfor (unsigned lo = 0; lo < hi; lo++) {\n\n"
           << "\t\t\t\tconst cplx* __restrict low = row + lo * S;\n"
           << "\t\t\t\tcplx* __restrict up = o[lo];\n\n"
           << "\t\t\t\tm = " << w << " + (size_t)(lo + hi * (hi + 1) / 2) * block + g;\n\n"
           << "\t\t\t\tMRLANG_APART\n\t\t\t\tfor (size_t e = 0; e < n; e++) {\n\n"
           << "\t\t\t\t\tconst " << (K.complex ? "cplx one = m[e]" : "float one = widen(m[e])") << ";\n\n"
           << "\t\t\t\t\tup[e] = cadd(up[e], " << times << "(high[e], one));\n"
           << "\t\t\t\t\tto[e] = cadd(to[e], " << back << "(low[e], one));\n\t\t\t\t}\n\t\t\t}\n\t\t}\n\n"
           << "\t\tfor (unsigned c = 0; c < r.count; c++)\n"
           << "\t\t\tmemcpy(row + c * S, o[c], sizeof(cplx) * n);\n\t}\n";
        if (runs)
          // The part of the line's run that these neighbours have, and zeros.
          os << "\n\tvoid mix_run(size_t g, cplx* row, size_t S, size_t n) const\n\t{\n"
             << "\t\tconst Row l = of_row(g / r.P[" << d - 1 << "]);\n"
             << "\t\tconst size_t e = g - l.from;\n\t\tsize_t done = 0;\n\n"
             << "\t\tauto zeros = [&](size_t to) {\n\n"
             << "\t\t\tfor (unsigned c = 0; (done < to) && (c < r.count); c++)\n"
             << "\t\t\t\tmemset((void*)(row + c * S + done), 0, sizeof(cplx) * (to - done));\n\t\t};\n\n"
             << "\t\t/* Its part from the line's beginning on, where it goes past the end, is first. */\n"
             << "\t\tfor (size_t back : { (size_t)l.P, (size_t)0 }) {\n\n"
             << "\t\t\tconst size_t end = (size_t)l.start + l.length;\n"
             << "\t\t\tsize_t a = (back > l.start) ? 0 : l.start - back;\n"
             << "\t\t\tsize_t b = (end > back) ? end - back : 0;\n\n"
             << "\t\t\ta = (a > e) ? a : e;\n\t\t\tb = (b < e + n) ? b : e + n;\n\n"
             << "\t\t\tif (a >= b)\n\t\t\t\tcontinue;\n\n"
             << "\t\t\tzeros(a - e);\n"
             << "\t\t\tmatrix_run(l.place + (a + back - l.start), row + (a - e), S, b - a);\n"
             << "\t\t\tdone = b - e;\n\t\t}\n\n\t\tzeros(n);\n\t}\n";
        os << "#endif\n\n";
      }
      os << "\tMRLANG_DEVICE void mix(size_t g, cplx* v) const\n\t{\n"
         << "\t\tswitch (r.count) {\n";
      for (unsigned k = 2; k <= 8; k++)
        os << "\t\tcase " << k << ": mixed<" << k << ">(g, v); return;\n";
      os << "\t\tdefault: mixed<0>(g, v);\n\t\t}\n\t}\n};\n\n";
    }

    share.define(from, "Mid");
    from = text.size();
    os << "struct Out {\n\tRun r;\n\tconst cplx* in;\n"
       << "\tMRLANG_DEVICE cplx load(size_t g) const { return in[g]; }\n"
       << (model ? "" : "\tMRLANG_DEVICE const Last& last() const { return r.last; }\n")
       << "\tMRLANG_DEVICE " << stored << " store(size_t g, cplx v) const\n\t{\n";
    if (partialAny(L))
      coordinates("r.n");
    if (anyMade(L))
      os << "\t\tconst Here map;\n";
    each(L, apply1);
    os << "\t\tv = cscale(v, r.scale);\n\t\t" << write;
    if (d >= 2 && partialAny(L)) {
      emitMaps(os, L);
      os << mapTemplate(L) << "\tMRLANG_DEVICE " << stored
         << " store(size_t g, cplx v, unsigned line, unsigned row, unsigned col" << mapArgument(L) << ") const\n\t{\n";
      handed();
      each(L, apply1);
      os << "\t\tv = cscale(v, r.scale);\n\t\t" << write;
    }
    if (many_maps) {
      os << "#ifdef MRLANG_LINES_LIBRARY\n"
         << "\tvoid store_many(size_t from, size_t n, const cplx* v0) const\n\t{\n"
         << "\t\tcplx part[64];\n\n"
         << "\t\tfor (size_t done = 0; done < n; done += 64) {\n\n"
         << "\t\tconst size_t few = (n - done < 64) ? n - done : 64;\n\n"
         << "\t\tMRLANG_APART\n\t\tfor (size_t c = 0; c < few; c++) {\n\n"
         << "\t\tconst size_t g = from + done + c;\n\t\tcplx v = v0[done + c];\n\n\t\t(void)g;\n";
      runs_of(L);
      os << "\t\tpart[c] = cscale(v, r.scale);\n\t\t}\n\n"
         << "\t\tfor (unsigned k = 0; k < r.maps; k++) {\n\n"
         << "\t\t\tcplx* const x = r.dst + k * r.V + from + done;\n"
         << "\t\t\tconst " << ctype(J) << "* const j = (const " << ctype(J) << "*)r.jac + k * r.step + from + done;\n\n"
         << "\t\t\tMRLANG_APART\n\t\t\tfor (size_t c = 0; c < few; c++)\n"
         << "\t\t\t\tx[c] = cadd(x[c], " << (J.complex ? "cmulc" : "cscale") << "(part[c], " << weightAt << "));\n"
         << "\t\t}\n\t\t}\n\t}\n#endif\n";
    }
    // The same in two steps, for a sum that stays in shared memory until the
    // last coil (plane.cuh).
    if (cached) {
      os << "#ifdef MRLANG_LINES_MANY\n"
         << "\tMRLANG_DEVICE cplx part(size_t g, cplx v, unsigned line, "
            "unsigned row, unsigned col) const\n\t{\n";
      handed();
      each(L, apply1);
      os << "\t\treturn cscale(v, r.scale);\n\t}\n";
      if (keep >= 0) {
        os << "\tMRLANG_DEVICE cplx part_kept(size_t g, cplx v, unsigned line, "
              "unsigned row, unsigned col, const cplx* slot) const\n"
           << "\t{\n";
        handed();
        kept = "*slot";
        each(L, apply1);
        os << "\t\treturn cscale(v, r.scale);\n\t}\n";
        kept = nullptr;
      }
      os << "\tMRLANG_DEVICE double whole(size_t g, cplx v) const\n\t{\n"
         << "\t\tcplx now = r.adds ? cadd(r.dst[g], v) : v;\n"
         << "\t\tconst double part = (nullptr != r.last.p) ? r.last(g, now) : "
            "0.;\n\n"
         << "\t\tr.dst[g] = now;\n\t\treturn part;\n\t}\n#endif\n";
    }
    os << "};\n\n";
    share.define(from, "Out");

    // What the callbacks are told of all that (callbacks.cuh).
    if (called) {
      const std::string block = at >= 0  ? "r.kept"
                                : inside ? "r.entry"
                                         : "(size_t)r.P[0] * r.P[1] * r.P[2]";
      os << "#ifdef MRLANG_LINES_CALLBACKS\nstruct Calls {\n\n\ttypedef Run "
            "R;\n"
         << "\tstatic constexpr bool rows = " << (rows ? "true" : "false")
         << ", kept = " << (at >= 0 ? "true" : "false")
         << ", centred = " << (centred ? "true" : "false")
         << ";\n\tstatic constexpr unsigned axes = " << d
         << ";\n\n\tMRLANG_DEVICE static Run at(const Run& a, const Run& b, "
            "size_t k)\n\t{\n"
         << "\t\tRun r = a;\n\t\tmoved(r.src, a.src, b.src, "
            "k);\n\t\tmoved(r.dst, a.dst, b.dst, k);\n";
      for (unsigned arg : seen)
        os << "\t\tmoved(r." << slots.field(arg) << ", a." << slots.field(arg) << ", b." << slots.field(arg) << ", k);\n";
      os << "\t\treturn r;\n\t}\n\n"
         << "\tMRLANG_DEVICE static In in(const Run& r) { return In{ r, nullptr }; }\n"
         << "\tMRLANG_DEVICE static Out out(const Run& r) { return Out{ r, nullptr }; }\n";
      if (rows)
        os << "\ttemplate <unsigned N>\n"
           << "\tMRLANG_DEVICE static void matrix(const Run& r, size_t g, cplx* v)\n\t{\n"
           << "\t\tMid{ r, " << block << " }." << (at >= 0 ? "matrix" : "mixed")
           << "<N>(g, v);\n\t}\n";
      else
        os << "\tMRLANG_DEVICE static Mid mid(const Run& r) { return Mid{ r }; }\n";
      os << "};\n#else\n\n";
    }

    // A unit is compiled in parts (MRLANG_FIRST, lines.cuh): the kinds of length of its
    // passes, which are named before their first use, and the kernels of planes.
    const char *first = "#if MRLANG_FIRST\n", *others = "#endif\n\n";
    const std::string space = name + "_ns";
    auto kinds = [&](std::initializer_list<std::pair<const char *, std::string>> passes) {
      os << "} // namespace\n\n";
      for (const auto &[pass, op] : passes)
        os << "MRLANG_KINDS(" << pass << ", " << op << ")\n";
      if (cube)
        os << "MRLANG_CUBES(" << share("In") << ", " << share("Mid") << ", " << share("Out") << ")\n";
      os << "\nnamespace " << space << " MRLANG_LOCAL {\n\n";
    };
    if (d == 1)
      kinds({{rows ? "mixed" : "inner", share("Mid")}});
    else if (d == 2)
      kinds({{"strided", share("In")}, {"strided", share("Out")},
             {rows ? "mixed" : "inner", share("Mid")}});
    else
      kinds({{"strided", share("In")}, {"strided", share("Out")}, {"strided", "mrlang_lines::Plain"},
             {rows ? "mixed" : "inner", share("Mid")}});
    os << first;

    // The passes.  Along axis i the data read is (P0 .. P(i-1), n(i) ..
    // n(d-1)) and the data written has P(i) there.
    std::string nx = "r.n[" + std::to_string(d - 1) + "]";
    for (unsigned i = 0; i + 1 < d; ++i) {
      std::string S = i + 2 == d ? nx : "r.n[1] * r.n[2]";
      std::string count, Oin, Oout;
      if (i == 0) {
        count = d == 3 ? "r.n[1]" : "(size_t)1";
        Oin = Oout = nx;
      } else {
        // A slab of the first axis at a time: the volume after this pass
        // is as large as the slab, not as the grid.
        count = "(size_t)r.zs";
        Oin = nx + " * r.n[1]";
        Oout = nx + " * r.P[1]";
      }
      std::string from = i == 0 ? "" : "r.buf[" + std::to_string(i - 1) + "] + r.z0 * " + Oin;
      std::string to = "r.buf[" + std::to_string(i) + "]";
      std::string len = "r.len[" + std::to_string(i) + "]";
      std::string P = "r.P[" + std::to_string(i) + "]";
      os << "bool in" << i << "(const Run& r, cudaStream_t s)\n{\n"
         << "\tGeom m = { " << nx << ", " << S << ", " << Oin << ", " << S
         << ", " << Oout << ", (unsigned)r.n[" << i << "], " << P << " };\n";
      if (i == 0)
        os << "\treturn pass(m, " << len << ", In{ r, " << to << " }, s, " << count << ", true);\n}\n\n";
      else
        os << "\treturn pass(m, " << len << ", Plain{ " << from << ", " << to << " }, s, "
           << count << ", true);\n}\n\n";
      os << "bool out" << i << "(const Run& r, cudaStream_t s)\n{\n"
         << "\tGeom m = { " << nx << ", " << S << ", " << Oout << ", " << S
         << ", " << Oin << ", " << P << ", (unsigned)r.n[" << i << "] };\n";
      if (i == 0)
        os << "\treturn pass(m, " << len << ", Out{ r, " << to << " }, s, " << count << ", false);\n}\n\n";
      else
        os << "\treturn pass(m, " << len << ", Plain{ " << to << ", " << from << " }, s, "
           << count << ", false);\n}\n\n";
    }
    // One axis: the line is loaded and stored by passes of their own, and
    // the innermost pass is the only transform.
    // Without a matrix the three are one block: the line is the whole of
    // the data, loaded, transformed, multiplied, transformed back and
    // stored by the same kernel.
    const bool oneBlock = d == 1 && !rows;
    if (oneBlock)
      os << "struct Whole {\n\tIn in;\n\tMid m;\n\tOut out;\n"
         << "\tMRLANG_DEVICE cplx load(size_t g) const { return in.load(g); }\n"
         << "\tMRLANG_DEVICE cplx mid(size_t g, cplx v) const { return m.mid(g, v); }\n"
         << "\tMRLANG_DEVICE void store(size_t g, cplx v) const { out.store(g, v); }\n};\n\n"
         << "bool whole(const Run& r, cudaStream_t s)\n{\n"
         << "\treturn pass_whole(r.n[0], r.len[0], " << (centred ? 1 : 0)
         << ", Whole{ In{ r, nullptr }, Mid{ r }, Out{ r, nullptr } }, s);\n}\n\n";
    if (d == 1)
      os << "bool in0(const Run& r, cudaStream_t s)\n{\n"
         << "\treturn pass_each(r.n[0], In{ r, r.buf[0] }, s);\n}\n\n"
         << "bool out0(const Run& r, cudaStream_t s)\n{\n"
         << "\treturn pass_each(r.n[0], Out{ r, r.buf[0] }, s);\n}\n\n";
    const unsigned inner = d > 1 ? d - 2 : 0; // the buffer of the last pass
    os << "bool mid(const Run& r, cudaStream_t s)\n{\n"
       << "\tsize_t lines = " << (d == 1 ? "1" : d == 3 ? "(size_t)r.zs" : "(size_t)r.P[0]")
       << (d == 3 ? " * r.P[1]" : "") << ";\n"
       << "\tOuter outer = { { r.len[0], r.len[1] }, " << d - 1 << ", "
       << (centred ? 1 : 0) << ", " << (d == 3 ? "r.z0 * r.P[1]" : "0") << " };\n";
    std::string last = "r.len[" + std::to_string(d - 1) + "]";
    // What the middle is told beside the run: how far apart a matrix's
    // entries lie.
    const std::string entry = !rows              ? ""
                              : at >= 0          ? ", r.kept"
                              : (inside || pair) ? ", r.entry"
                                                 : ", W";
    if (rows)
      os << "\treturn pass_mixed(r.buf[" << inner << "], lines, " << nx
         << ", r.count, r.apart, " << last << ", outer, Mid{ r, "
         << (at >= 0 ? std::string("r.kept")
             : (inside || pair) ? std::string("r.entry")
                      : d == 3 ? std::string("(size_t)r.P[0] * r.P[1] * r.P[2]")
                               : "lines * r.P[" + std::to_string(d - 1) + "]")
         << " }, s);\n}\n\n";
    else
      os << "\treturn pass_inner(r.buf[" << inner << "], lines, " << nx << ", "
         << last << ", outer, Mid{ r }, s);\n}\n\n";
    // Flat images, of every item, coil and coefficient, one pass in one launch:
    // what differs from one to the next are pointers, each as far on as from the
    // first to the second.
    const bool many = d == 2 && !model && !spread;
    if (many) {
      auto pointers = [&](auto each) {
        for (const char *name : {"src", "dst", "buf[0]", "last.p"})
          each(std::string(name));
        for (unsigned arg : used)
          each(slots.field(arg));
      };
      auto steps = [&](const char *run, const char *k) {
        pointers([&](const std::string &p) {
          if (maps && run[0] == 'b' && p == slots.field(maps->arg)) {
            os << "\t\tq." << p << " = " << slots.read(*maps, "a") << " + kb / serves * apart;\n";
            return;
          }
          const bool again = round && p[0] == 'w' && run[0] == 'f';
          os << "\t\tstepped(q." << p << ", a." << p << ", " << run << "." << p << ", " << k << (again ? " % own" : "") << ");\n";
        });
      };
      const std::string matrix = !rows              ? ""
                                 : at >= 0          ? ", r.kept"
                                 : (inside || pair) ? ", r.entry"
                                                    : ", (size_t)r.P[0] * r.P[1]";
      os << others << "#ifdef MRLANG_LINES_MANY\n";
      from = text.size();
      os << "struct Many {\n\n"
         << "\tRun a, b, f, c; /* the first image, and one coefficient, item and coil on */\n"
         << "\tunsigned count, items;\n" << (round ? "\tunsigned own; /* items after which the weights come round again */\n" : "")
         << (maps ? "\tunsigned serves; /* coefficients that a map serves */\n\tsize_t apart; /* from one to the next */\n" : "") << "\n"
         << "\tMRLANG_DEVICE Run at(size_t i) const\n\t{\n"
         << "\t\tconst unsigned whole = (unsigned)i / count, kb = (unsigned)i - whole * count;\n"
         << "\t\tconst unsigned kc = whole / items, kf = whole - kc * items;\n\t\tRun q = a;\n\n";
      steps("b", "kb");
      steps("f", "kf");
      steps("c", "kc");
      os << "\t\treturn q;\n\t}\n";
      if (cached)
        os << "\n\tMRLANG_DEVICE static In in(const Run& r) { return In{ r, nullptr }; }\n"
           << "\tMRLANG_DEVICE static Mid mid(const Run& r) { return Mid{ r" << matrix << " }; }\n"
           << "\tMRLANG_DEVICE static Out out(const Run& r) { return Out{ r, nullptr }; }\n"
           << "\tstatic constexpr bool rows = " << (rows ? "true" : "false") << ";\n";
      os << "};\n\n";
      share.define(from, "Many");
      from = text.size();
      os << "struct Ins {\n\tMany m;\n\tMRLANG_DEVICE In item(size_t i, bool = true) const { const Run q = m.at(i); return In{ q, q.buf[0] }; }\n};\n\n";
      share.define(from, "Ins");
      from = text.size();
      os << "/* `ends`: the last that adds to its image. */\nstruct Outs {\n\tMany m;\n\tMRLANG_DEVICE Out item(size_t i, bool ends) const\n\t{\n\t\tRun q = m.at(i);\n\n\t\tif (!ends)\n\t\t\tq.last.p = nullptr;\n\n\t\treturn Out{ q, q.buf[0] };\n\t}\n};\n\n";
      share.define(from, "Outs");
      from = text.size();
      os << "struct Mids {\n\tMany m;\n\tMRLANG_DEVICE Mid item(size_t i) const { const Run r = m.at(i * m.count); return Mid{ r"
         << matrix
         << " }; }\n};\n\n";
      share.define(from, "Mids");
      kinds({{"strided_many", share("Ins")}, {"strided_added", share("Outs")},
             {rows ? "mixed_many" : "inner_many", share("Mids")}});
      os << first << "bool ins(const Many& m, cudaStream_t s, size_t coils)\n{\n\tconst Run& r = m.a;\n"
         << "\tGeom g = { " << nx << ", " << nx << ", " << nx << ", " << nx << ", " << nx << ", (unsigned)r.n[0], r.P[0] };\n"
         << "\treturn pass_many(g, r.len[0], Ins{ m }, s, Images{ m.count, m.items, (unsigned)coils });\n}\n\n"
         << "bool outs(const Many& m, cudaStream_t s, size_t coils)\n{\n\tconst Run& r = m.a;\n"
         << "\tGeom g = { " << nx << ", " << nx << ", " << nx << ", " << nx << ", " << nx << ", r.P[0], (unsigned)r.n[0] };\n"
         << "\treturn pass_added(g, r.len[0], Outs{ m }, s, Images{ m.count, m.items, (unsigned)coils });\n}\n\n"
         << "bool mids(const Many& m, cudaStream_t s, size_t n)\n{\n\tconst Run& r = m.a;\n"
         << "\tOuter outer = { { r.len[0], r.len[1] }, 1, " << (centred ? 1 : 0) << ", 0 };\n"
         << "\treturn pass_" << (rows ? "mixed" : "inner") << "_many((size_t)r.P[0], " << nx
         << (rows ? ", r.count, r.apart, " : ", ") << last << ", outer, Mids{ m }, s, n);\n}\n" << others << "#endif\n\n";
    } else {
      os << others;
    }
    os << (called ? "#endif\n" : "") << "} // namespace\n\n";
    if (cached)
      os << "#ifdef MRLANG_LINES_MANY\nMRLANG_PLANES_OF(" << share("Many") << (rows ? ", ROWS" : ", LINES")
         << ")\n#endif\n\n";
    os << "/* parts: " << (cached ? rows ? 7 : 10 : cube ? 9 : 4) << " */\n" << first;
    if (called)
      os << "#ifdef MRLANG_LINES_LTO\nMRLANG_LINES_CALLED(" << name << "_ns::Calls)\n#else\n\n";

    // The kernel, with the arguments of the function it stands for: a
    // memref is two pointers, an offset, its sizes and its strides.
    emitSignature(os, fn);
    unsigned out = fn.getFunctionType().getNumInputs() - 1;
    os << "{\n";
    emitAlike(os, fn);
    os << "\tusing namespace " << name << "_ns;\n\n\tRun r;\n";
    for (unsigned i = 0; i < d; ++i)
      os << "\tr.n[" << i << "] = (size_t)" << small[lead + i] << ";\n"
         << "\tr.P[" << i << "] = (unsigned)" << large[lead + i] << ";\n";
    for (unsigned i = d; i < 3; ++i)
      os << "\tr.n[" << i << "] = 1;\n\tr.P[" << i << "] = 1;\n";
    os << "\n" << (called ? "#ifndef MRLANG_LINES_CALLBACKS\n" : "");
    os << "\tif (";
    for (unsigned i = 0; i < d; ++i)
      os << (i ? " || " : "") << "!length_of(r.P[" << i << "], &r.len[" << i
         << "]) || (0 == " << (i + 1 == d ? "row_tile_of" : "tile_of") << "(r.P[" << i << "]))";
    os << ")\n\t\treturn 1;\n\n";
    for (unsigned i = d; i < 3; ++i)
      os << "\tr.len[" << i << "] = r.len[0];\n";
    os << (called ? "#endif\n" : "") << "\n"
       << "\tconst size_t V = r.n[0] * r.n[1] * r.n[2];\n"
       << "\tconst size_t W = (size_t)r.P[0] * r.P[1] * r.P[2];\n"
       << "\tconst size_t A = (size_t)r.P[0] * r.n[1] * r.n[2];\n"
       << "\tconst size_t B = " << (d == 3 ? "(size_t)r.P[0] * r.P[1] * r.n[2]" : "A") << ";\n"
       << "\tconst size_t coils = " << (coils ? "(size_t)" + small[0] : std::string("1")) << ";\n"
       << "\tconst size_t count = " << (rows ? "(size_t)" + small[lead - (inside ? 2 : 1)] : std::string("1")) << ";\n"
       << "\tconst size_t items = "
       << (round ? "(size_t)" + small[0] + " * (size_t)" + small[1]
                 : items ? "(size_t)" + small[inside ? lead - 1 : coils ? 1 : 0] : std::string("1")) << ";\n"
       << (round ? "\tconst size_t own = (size_t)" + small[1] + "; /* items with weights of their own */\n" : std::string());
    std::string many_more = round ? ", (unsigned)own" : "";
    if (maps) {
      const std::string sets = "z" + std::to_string(maps->arg) + "_1";
      os << "\n\tif ((0 == " << sets << ") || (0 != count % (size_t)" << sets << "))\n\t\treturn 1;\n\n"
         << "\tconst size_t serves = count / (size_t)" << sets << "; /* coefficients that a map serves */\n";
      many_more = ", (unsigned)serves, (size_t)t" + std::to_string(maps->arg) + "_1";
    }
    os << "\tcudaStream_t s = stream();\n\n";
    // The kernels index a weight by the place in the grid: its axes along
    // the transformed ones must be whole (not of size one, broadcast).
    auto whole = [&](const Pointwise &p, const char *sizes) {
      for (unsigned i = 0; i < d; ++i)
        if (p.along[i] >= 0)
          os << "\tif ((size_t)z" << p.arg << "_" << p.along[i] << " != (size_t)"
             << sizes << "[" << i << "])\n\t\treturn 1;\n";
    };
    each(R, [&](const Pointwise &p) { whole(p, "r.n"); });
    each(L, [&](const Pointwise &p) { whole(p, "r.n"); });
    each(M, [&](const Pointwise &p) { whole(p, "r.P"); });
    if (rows)
      whole(K, "r.P");
    // One row onto the samples: more is a matrix the plain kernel applies.
    if (pair)
      os << "\tif (1 != z" << K.arg << "_0)\n\t\treturn 1;\n";
    if (model)
      whole(J, "r.n");
    if (at >= 0) {
      for (unsigned i = 0; i < d; ++i)
        os << "\tif ((size_t)z" << at << "_" << i << " != (size_t)"
           << (runs && i + 1 == d ? std::string("2") : "r.P[" + std::to_string(i) + "]")
           << ")\n\t\treturn 1;\n";
      os << "\tr.at = (const int*)a" << at << " + o" << at << ";\n"
         << "\tr.kept = (size_t)z" << K.arg << "_1;\n";
    }
    os << "\n";
    // Where the weights of one coil and one coefficient start: a weight's
    // axes before the transformed ones are the last of the data's, and one
    // of size one serves every entry.
    auto point = [&](const Pointwise &p, bool perRow, const char *run = "\t\t\tr") {
      if (!p.made.empty()) // `banked`, once a coil
        return;
      os << run << "." << slots.field(p.arg) << " = (const " << ctype(p) << "*)a" << p.arg
         << " + o" << p.arg;
      unsigned before = p.rank > d ? p.rank - d : 0;
      for (unsigned k = 0; k < before; ++k) {
        unsigned axis = lead - before + k; // of the data
        bool isCoil = coils && axis == 0;
        bool isItem = items && axis == (inside ? lead - 1 : coils || round ? 1u : 0u);
        if (!isCoil && !isItem && !perRow)
          continue;
        os << " + ((1 == z" << p.arg << "_" << k << ") ? 0 : "
           << (isCoil ? "c" : isItem ? (round ? "(f % own)" : "f") : p.each ? "(b / serves)" : "b") << ") * t"
           << p.arg << "_" << k;
      }
      os << ";\n";
    };
    if (called) {
      // The callbacks' whole kernel: where each image, coil and coefficient
      // begins, and the rest is the same for every product.
      os << "#ifdef MRLANG_LINES_CALLBACKS\n"
         << (rows ? "\tif (count > MRLANG_LINES_MOST)\n\t\treturn 1;\n\n" : "")
         << "\tconst cplx* src = (const cplx*)a" << in << " + o" << in << ";\n"
         << "\tcplx* dst = (cplx*)a" << out << " + o" << out << ";\n\n"
         << "\tr.scale = 1.f / (float)W;\n\tr.count = (unsigned)count;\n"
         << "\tr.adds = keeps();\n\tr.last = last_of(nullptr, false, 0);\n\n";
      if (coils)
        os << "\tif (!r.adds && (cudaSuccess != cudaMemsetAsync(dst, 0, sizeof(cplx) * V * count * items, s)))\n"
           << "\t\treturn 3;\n\n";
      const char *image = inside ? "(b * items + f) * V" : "(f * count + b) * V";
      os << "\tauto to = [=](size_t f, size_t c, size_t b) mutable {\n\n"
         << "\t\t\t(void)c;\n\t\t\tr.src = src + " << image << ";\n\t\t\tr.dst = dst + " << image << ";\n";
      seen.clear();
      for (ArrayRef<Pointwise> ps : {ArrayRef<Pointwise>(R), ArrayRef<Pointwise>(M), ArrayRef<Pointwise>(L)})
        each(ps, [&](const Pointwise &p) {
          if (!llvm::is_contained(seen, p.arg)) {
            seen.push_back(p.arg);
            point(p, true);
          }
        });
      if (rows)
        os << "\t\t\tr." << slots.field(K.arg) << " = (const " << ctype(K) << "*)a" << K.arg << " + o" << K.arg
           << (inside ? " + f * t" + std::to_string(K.arg) + "_1" : std::string()) << ";\n";
      if (inside)
        os << "\t\t\tr.entry = (size_t)t" << K.arg << "_0;\n";
      os << "\t\t\treturn r;\n\t};\n\n"
         << "\treturn normal_around<Calls>(Image{ \"" << name << "\", MRLANG_LINES_IMAGE, MRLANG_LINES_IMAGE_BYTES }, "
         << "to, coils, count, items, s);\n#else\n";
    }
    if (rows)
      os << "\tif (!rows_fit(r.P[" << d - 1 << "], count))\n\t\treturn 1;\n\n";
    // The passes along the inner axes go a slab of the first axis at a
    // time, so the volume between them is a slab's: the largest of what a
    // kernel held (A40, 192^3, rank 4: 864 MiB of 3.1 GiB).
    if (d == 3)
      os << "#ifdef MRLANG_LINES_LIBRARY\n\tconst unsigned zs = r.P[0];\n#else\n"
         << "\tconst unsigned zs = (B == A) ? r.P[0] : (r.P[0] + slabs(B * count) - 1) / slabs(B * count);\n#endif\n"
         << "\tconst size_t Bs = (size_t)zs * r.P[1] * r.n[2];\n";
    else
      os << "\tconst unsigned zs = r.P[0];\n\tconst size_t Bs = B;\n";
    os << "\tr.z0 = 0;\n\tr.zs = zs;\n";
    if (cached) {
      // Slices kept in the card's cache (plane.cuh), before anything is allocated.
      const std::string place = inside ? "(b * items + f) * V" : "(f * count + b) * V";
      os << "#if defined(MRLANG_LINES_MANY) && defined(__CUDACC__)\n\t{\n"
         << "\t\tr.scale = 1.f / (float)W;\n\t\tr.count = (unsigned)count;\n\t\tr.adds = keeps();\n\n"
         << "\t\tEnds* const ends = asked();\n"
         << "\t\tconst bool solves = (nullptr != ends) && ((size_t)ends->size == V * count * items);\n\n"
         << "\t\tauto image = [&](size_t f, size_t c, size_t b) {\n\n\t\t\tRun q = r;\n\n"
         << "\t\t\tq.src = (const cplx*)a" << in << " + o" << in << " + " << place << ";\n"
         << "\t\t\tq.dst = (cplx*)a" << out << " + o" << out << " + " << place << ";\n"
         << "\t\t\tq.buf[0] = q.buf[1] = nullptr;\n";
      seen.clear();
      for (ArrayRef<Pointwise> ps : {ArrayRef<Pointwise>(R), ArrayRef<Pointwise>(M), ArrayRef<Pointwise>(L)})
        each(ps, [&](const Pointwise &p) {
          if (!llvm::is_contained(seen, p.arg)) {
            seen.push_back(p.arg);
            point(p, true, "\t\t\tq");
          }
        });
      if (rows)
        os << "\t\t\tq." << slots.field(K.arg) << " = (const " << ctype(K) << "*)a" << K.arg << " + o" << K.arg
           << (inside ? " + f * t" + std::to_string(K.arg) + "_1" : std::string()) << ";\n";
      if (inside || pair)
        os << "\t\t\tq.entry = (size_t)t" << K.arg << (pair ? "_1" : "_0") << ";\n";
      os << "\t\t\tq.last = last_of(solves ? ends : nullptr, c + 1 == coils, " << place << ");\n\t\t\treturn q;\n\t\t};\n\n"
         << "\t\tauto from = [&](size_t c) {\n\n"
         << "\t\t\tconst Run a = image(0, c, 0);\n\n"
         << "\t\t\treturn Many{ a, image(0, c, 1), image(1, c, 0), image(0, c + 1, 0), (unsigned)count, (unsigned)items" << many_more << " };\n\t\t};\n\n"
         << "\t\tif (pass_planes_cached(from(0), from(coils - 1), r.n[0], r.n[1], r.len[0], r.len[1], "
         << (centred ? 1 : 0) << ", count, items, coils, s)) {\n\n"
         << "\t\t\tasked() = nullptr;\n\n\t\t\tif (solves)\n\t\t\t\tends->done = 1;\n\n"
         << "\t\t\treturn 0;\n\t\t}\n\t}\n#endif\n";
    }
    if (many)
      os << "#ifdef MRLANG_LINES_MANY\n"
         << "\tconst auto batch = together(A, count, r.n[1], coils, items);\n"
         << "\tconst size_t C = batch.coils, G = "
         << (round ? "(batch.items < own) ? batch.items : batch.items / own * own" : "batch.items") << ";\n"
         << "\tconst size_t held = A * count * G * C;\n#else\n\tconst size_t held = A * count;\n#endif\n";
    os << "\tcplx* first = (cplx*)scratch(0, sizeof(cplx) * " << (many ? "held" : "A * count") << ");\n"
       << (d == 3 ? "#ifdef MRLANG_LINES_LIBRARY\n\tcplx* second = first; /* planes go through buffers of their own */\n#else\n" : "")
       << "\tcplx* second = " << (d == 3 ? "(B == A) ? first : (cplx*)scratch(1, sizeof(cplx) * Bs * count) /* in place where the second axis keeps its length, as bartorch's pass along y (paired.cu, run_in) */" : "first") << ";\n"
       << (d == 3 ? "#endif\n\n" : "\n")
       << "\tif ((nullptr == first) || (nullptr == second))\n\t\treturn 2;\n\n"
       << "\tconst cplx* src = (const cplx*)a" << in << " + o" << in << ";\n"
       << "\tcplx* dst = (cplx*)a" << out << " + o" << out << ";\n"
       << "\tr.scale = 1.f / (float)W;\n\tr.count = (unsigned)count;\n"
       << "\tr.apart = Bs;\n\n";
    // A sum over units adds into one output (bartorch ZOut::store sums into
    // the answer): the caller asks for it and clears the output itself.
    os << "\tr.adds = keeps();\n\tr.last = last_of(nullptr, false, 0);\n\n";
    // Its last pass must be one that adds up what the stores return: `pass`.
    const bool ends = !model && d > 1;
    if (ends)
      os << "\tEnds* const ends = ends_for(" << (spread ? "V" : "V * count * items") << ");\n\n";
    if (model) {
      std::string a = std::to_string(J.arg);
      if (perImage)
        os << "#ifdef MRLANG_LINES_LIBRARY\n\tr.sum = r.back = nullptr;\n#endif\n";
      os << "\tr.maps = (unsigned)z" << a << "_1;\n\tr.reals = "
         << (plan.real ? "(unsigned)a" + std::to_string(argumentOf(plan.real.getCount())) : std::string("0"))
         << ";\n";
      if (plan.real)
        os << "\n\tif ((int64_t)r.reals != a" << argumentOf(plan.realBack.getCount()) << ")\n\t\treturn 1;\n\n";
      if (plan.scale >= 0) {
        const std::string w = std::to_string(plan.scale);
        os << "\tr.amp = (const cplx*)a" << w << " + o" << w << ";\n";
        for (unsigned i = 0; i < d; ++i)
          os << "\tif ((size_t)z" << w << "_" << i << " != (size_t)r.n[" << i
             << "])\n\t\treturn 1;\n";
      }
      os << "\tr.step = (size_t)t" << a << "_1;\n\tr.V = V" << (sets ? " * count" : "") << ";\n\n";
    }
    if (joint) {
      const std::string i = std::to_string(frames), m = std::to_string(coilMaps);
      for (unsigned k = 0; k < d; ++k)
        os << "\tif (((size_t)z" << i << "_" << k + 1 << " != r.n[" << k << "]) || ((size_t)z" << m << "_"
           << k + 1 << " != r.n[" << k << "]))\n\t\treturn 1;\n";
      os << "\tif (((size_t)z" << i << "_0 != items * count) || ((size_t)z" << J.arg
         << "_0 != items * count) || ((size_t)z" << m << "_0 != coils) || ((size_t)z" << in
         << "_0 != r.maps + coils))\n\t\treturn 1;\n\n";
    }
    // A flat image too large for a core's cache is refused further down.
    emitAble(os, false, model || d == 3);
    if (model)
      os << "\tif (!r.adds && (cudaSuccess != cudaMemsetAsync(dst, 0, sizeof(cplx) * V * "
         << (joint ? "(r.maps + coils)" : sets ? "count * r.maps" : "r.maps") << ", s)))\n\t\treturn 3;\n\n";
    else if (coils)
      os << "\tif (!r.adds && (cudaSuccess != cudaMemsetAsync(dst, 0, sizeof(cplx) * V * " << (spread ? "1" : "count * items") << ", s)))\n\t\treturn 3;\n\n";

    const std::string a = std::to_string(J.arg);
    const std::string jacAt = std::string("(const ") + ctype(J) + "*)a" + a + " + o" + a +
                              (sets ? " + f * t" : " + (f * count + b) * t") + a + "_0";
    // What a joint derivative reads besides: this coil's map and this image.
    std::string jointAt;
    if (joint) {
      const std::string i = std::to_string(frames), m = std::to_string(coilMaps);
      jointAt = "\t\t\tr.frame = (const cplx*)a" + i + " + o" + i + " + (f * count + b) * t" + i +
                "_0;\n\t\t\tr.coil = (const cplx*)a" + m + " + o" + m + " + c * t" + m +
                "_0;\n\t\t\tr.own = (r.maps + c) * V;\n";
    }
    if (cube)
      os << "#ifdef MRLANG_LINES_CUBE\n\tconst Cube cube = cube_of(r.n, r.P, r.len, count, "
         << (centred ? 1 : 0) << ");\n#endif\n\n";
    emitBanks(os, d, R);
    // One coil of one item, from the first pass to the last.  A flat image
    // that is not zero-filled is one call of the host's library each way.
    const bool flats = d == 2;
    if (many) {
      // Item f0 + f and coil c0 + c of a launch.
      const char *image = inside ? "(b * items + f0 + f) * V" : "((f0 + f) * count + b) * V";
      os << "#ifdef MRLANG_LINES_MANY\n"
         << "\tauto image = [&](size_t f0, size_t c0, size_t f, size_t c, size_t b) {\n\n\t\tRun q = r;\n\n"
         << "\t\tq.src = src + " << image << ";\n\t\tq.dst = dst + " << image << ";\n"
         << "\t\tq.buf[0] = q.buf[1] = first + ((c * G + f) * count + b) * A;\n"
         << "\t\tf += f0;\n\t\tc += c0;\n";
      seen.clear();
      for (ArrayRef<Pointwise> ps : {ArrayRef<Pointwise>(R), ArrayRef<Pointwise>(M), ArrayRef<Pointwise>(L)})
        each(ps, [&](const Pointwise &p) {
          if (!llvm::is_contained(seen, p.arg)) {
            seen.push_back(p.arg);
            point(p, true, "\t\tq");
          }
        });
      if (rows)
        os << "\t\tq." << slots.field(K.arg) << " = (const " << ctype(K) << "*)a" << K.arg << " + o" << K.arg
           << (inside ? " + f * t" + std::to_string(K.arg) + "_1" : std::string()) << ";\n";
      if (inside || pair)
        os << "\t\tq.entry = (size_t)t" << K.arg << (pair ? "_1" : "_0") << ";\n";
      os << "\t\tq.last = last_of(ends, c0 + C >= coils, (size_t)(q.dst - dst));\n\t\treturn q;\n\t};\n\n"
         << "\tbool well = true;\n\n"
         << "\tfor (size_t f0 = 0; well && (f0 < items); f0 += "
         << (round ? "(G < own) ? std::min(G, own - f0 % own) : G" : "G") << ")\n"
         << "\t\tfor (size_t c0 = 0; well && (c0 < coils); c0 += C) {\n\n"
         << (round ? "\t\t\tconst size_t left = (G < own) ? own - f0 % own : items - f0; /* to where the weights begin again */\n"
                     "\t\t\tconst size_t g = (left < G) ? left : G, k = (coils - c0 < C) ? coils - c0 : C;\n"
                   : "\t\t\tconst size_t g = (items - f0 < G) ? items - f0 : G, k = (coils - c0 < C) ? coils - c0 : C;\n")
         << "\t\t\tconst Many from{ image(f0, c0, 0, 0, 0), image(f0, c0, 0, 0, 1), image(f0, c0, 1, 0, 0), "
            "image(f0, c0, 0, 1, 0), (unsigned)count, (unsigned)g" << many_more << " };\n\n"
         << "\t\t\twell = ins(from, s, k);\n\n\t\t\tif (well)\n\t\t\t\tbefore_middle(s);\n\n"
         << "\t\t\twell = well && mids(from, s, g * k);\n\n"
         << "\t\t\tif (well && (f0 + g == items) && (c0 + k == coils))\n\t\t\t\tafter_middle(s);\n\n"
         << "\t\t\twell = well && outs(from, s, k);\n\t\t}\n\n"
         << "\twell = (0 == ran(well));\n\n\tif (well && (nullptr != ends))\n\t\tends->done = 1;\n\n\treturn well ? 0 : 4;\n#else\n\n";
    }
    if (flats)
      os << "\tbool flat = false; /* a thread has the plane to itself */\n\n\t(void)flat;\n\n";
    const char *imageAt =
        perImage ? "#ifdef MRLANG_LINES_LIBRARY\n\t\t\tr.sum = sum + b * V;\n\t\t\tr.back = back + b * V;\n#endif\n" : "";
    os << "\tauto one = [&](Run r, cplx* dst, cplx* first, cplx* second, size_t f, size_t c) {\n\n"
       << "\t\tbool ok = true;\n\n\t\t(void)f;\n\t\t(void)c;\n\n";
    for (const Pointwise &p : R)
      if (!p.made.empty()) {
        emitCoil(os, p);
        // Three trips have the image in rows of x, five along z (cube.cuh, lines.cuh).
        if (cube)
          os << "#ifdef MRLANG_LINES_CUBE\n\t\tconst unsigned along = (0 != cube.W) ? 2 : 0;\n"
             << "#else\n\t\tconst unsigned along = 0;\n#endif\n";
        os << "\t\tok = half_made(bank" << p.arg << ", " << (cube ? "along" : "0") << ", &r.w" << p.arg << ", s);\n\n";
      }
    os
       << (perImage ? "#ifdef MRLANG_LINES_LIBRARY\n\t\tcplx *const sum = r.sum, *const back = r.back;\n#endif\n\n" : "")
       << "\t\tfor (size_t b = 0; ok && (b < count); b++) {\n\n"
       << "\t\t\tr.src = src"
       << (sets ? " + b * V" : model || spread ? "" : inside ? " + (b * items + f) * V" : " + (f * count + b) * V") << ";\n"
       << (model ? "\t\t\tr.jac = " + jacAt + ";\n" : std::string()) << jointAt << imageAt
       << "\t\t\tr.buf[0] = first + b * A;\n\t\t\tr.buf[1] = second + b * Bs;\n";
    seen.clear();
    each(R, [&](const Pointwise &p) {
      if (!llvm::is_contained(seen, p.arg)) {
        seen.push_back(p.arg);
        point(p, true);
      }
    });
    // On the host a volume's planes each fit the cache: the passes along
    // the two inner axes, the middle and the way back are taken a plane at
    // a time (lines.cuh, `pass_planes`), three passes over the volume in
    // place of five.
    const bool planes = d == 3;
    if (cube)
      os << "#ifdef MRLANG_LINES_CUBE\n\t\t\tif (0 != cube.W)\n"
         << "\t\t\t\tok = pass_cube_side<true>(cube, In{ r, nullptr }, r.buf[0], s);\n\t\t\telse\n#endif\n";
    if (!oneBlock) {
      if (flats)
        os << "#ifdef MRLANG_LINES_LIBRARY\n\t\t\tif (flat)\n"
           << "\t\t\t\tok = flat_in(In{ r, nullptr }, first + b * A, r.n);\n\t\t\telse\n#endif\n";
      os << "\t\t\tok = in0(r, s);\n";
    }
    os << "\t\t}\n\n\t\tif (ok) {\n\n\t\t\tsize_t b = 0;\n"
       << "\t\t\t(void)b;\n"
       << "\t\t\tr.buf[0] = first;\n\t\t\tr.buf[1] = second;\n";
    seen.clear();
    each(M, [&](const Pointwise &p) {
      if (!llvm::is_contained(seen, p.arg)) {
        seen.push_back(p.arg);
        point(p, true);
      }
    });
    if (rows)
      os << "\t\t\tr." << slots.field(K.arg) << " = (const " << ctype(K) << "*)a" << K.arg
         << " + o" << K.arg
         << (inside ? " + f * t" + std::to_string(K.arg) + "_1" : std::string())
         << ";\n";
    if (inside || pair)
      os << "\t\t\tr.entry = (size_t)t" << K.arg << (pair ? "_1" : "_0") << ";\n";
    if (planes)
      os << "#ifdef MRLANG_LINES_LIBRARY\n"
         << "\t\t\tok = pass_planes(r.buf[0], r.P[0], r.n[1], r.n[2], r.len[0], r.len[1], r.len[2], "
         << (centred ? 1 : 0) << ", "
         << (rows ? "r.count, A, Mid{ r, " +
                        (at >= 0 ? std::string("r.kept")
                         : (inside || pair) ? std::string("r.entry")
                                  : std::string("W")) +
                        " }"
                  : std::string("1, A, Mid{ r }"))
         << ", s);\n"
         << "#else\n"
         << (cube ? "#ifdef MRLANG_LINES_CUBE\n\t\t\tif (0 != cube.W) {\n\n"
                    "\t\t\t\tbefore_middle(s);\n"
                    "\t\t\t\tok = until(2) || pass_cube_turn(cube, Mid{ r }, r.buf[0], s);\n\n"
                    "\t\t\t\tif (ok && (f + 1 == items) && (c + 1 == coils))\n\t\t\t\t\tafter_middle(s);\n\n"
                    "\t\t\t} else\n#endif\n"
                  : "")
         << "\t\t\tfor (size_t z0 = 0; ok && (z0 < r.P[0]); z0 += zs) {\n\n"
         << "\t\t\t\tr.z0 = z0;\n"
         << "\t\t\t\tr.zs = (unsigned)((z0 + zs <= r.P[0]) ? zs : r.P[0] - z0);\n\n"
         << "\t\t\t\tfor (size_t k = 0; ok && (k < count); k++) {\n\n"
         << "\t\t\t\t\tr.buf[0] = first + k * A;\n\t\t\t\t\tr.buf[1] = second + k * Bs;\n"
         << "\t\t\t\t\tok = until(2) || in1(r, s);\n\t\t\t\t}\n\n"
         << "\t\t\t\tr.buf[0] = first;\n\t\t\t\tr.buf[1] = second;\n"
         << "\t\t\t\tif (ok)\n\t\t\t\t\tbefore_middle(s);\n\n"
         << "\t\t\t\tok = ok && (until(3) || mid(r, s));\n\n"
         << "\t\t\t\tif (ok && (f + 1 == items) && (c + 1 == coils) && (z0 + zs >= r.P[0]))\n"
         << "\t\t\t\t\tafter_middle(s);\n\n"
         << "\t\t\t\tfor (size_t k = 0; ok && (k < count); k++) {\n\n"
         << "\t\t\t\t\tr.buf[0] = first + k * A;\n\t\t\t\t\tr.buf[1] = second + k * Bs;\n"
         << "\t\t\t\t\tok = until(4) || out1(r, s);\n\t\t\t\t}\n\t\t\t}\n\n"
         << "\t\t\tr.z0 = 0;\n\t\t\tr.zs = zs;\n#endif\n";
    else if (!oneBlock)
      os << "\t\t\tbefore_middle(s);\n"
         << (flats ? "#ifdef MRLANG_LINES_LIBRARY\n\t\t\tif (flat)\n"
                     "\t\t\t\tmiddle_plane(Mid{ r" + entry + " }, first, A, (unsigned)count, 0, r.len[0], r.P[1], " +
                         std::string(centred ? "1" : "0") + ");\n\t\t\telse\n#endif\n"
                   : std::string())
         << "\t\t\tok = mid(r, s);\n\n"
         << "\t\t\tif (ok && (f + 1 == items) && (c + 1 == coils))\n\t\t\t\tafter_middle(s);\n";
    else
      os << "\t\t\tbefore_middle(s);\n";
    os << "\t\t}\n\n"
       << "\t\tfor (size_t b = 0; ok && (b < count); b++) {\n\n"
       << "\t\t\tr.dst = dst"
       << (sets ? " + b * V" : model || spread ? "" : inside ? " + (b * items + f) * V" : " + (f * count + b) * V") << ";\n"
       << (model ? "\t\t\tr.jac = " + jacAt + ";\n" : std::string()) << jointAt << imageAt
       << "\t\t\tr.buf[0] = first + b * A;\n\t\t\tr.buf[1] = second + b * Bs;\n";
    seen.clear();
    each(L, [&](const Pointwise &p) {
      if (!llvm::is_contained(seen, p.arg)) {
        seen.push_back(p.arg);
        point(p, true);
      }
    });
    if (ends)
      os << "\t\t\tr.last = last_of(ends, (c + 1 == coils)"
         << (spread ? " && (f + 1 == items) && (b + 1 == count)" : "")
         << ", (size_t)(r.dst - dst));\n";
    if (cube)
      os << "#ifdef MRLANG_LINES_CUBE\n\t\t\tif (0 != cube.W)\n"
         << "\t\t\t\tok = until(5) || pass_cube_side<false>(cube, Out{ r, nullptr }, r.buf[0], s);\n\t\t\telse\n#endif\n";
    os << "\t\t\tok = ";
    if (oneBlock)
      os << "whole(r, s);\n";
    else
      os << (planes  ? "(until(5) || out0(r, s));\n"
             : flats ? "false;\n#ifdef MRLANG_LINES_LIBRARY\n\t\t\tif (flat)\n"
                       "\t\t\t\tok = flat_out(Out{ r, nullptr }, first + b * A, r.n);\n\t\t\telse\n#endif\n"
                       "\t\t\tok = out0(r, s);\n"
                     : "out0(r, s);\n");
    os << "\t\t}\n\n\t\treturn ok;\n\t};\n\n\tbool ok = true;\n\n";
    // Flat images on the host: a thread takes whole ones.  Items that go to
    // places of their own by the item; otherwise by the coil and the item,
    // each thread with a sum of its own while that is no more than the
    // volumes it works in.
    if (d == 2 && (coils || items)) {
      const bool apart = items && !model && !spread;
      const std::string out = model ? (joint ? "V * (r.maps + coils)" : sets ? "V * count * r.maps" : "V * r.maps")
                                    : spread ? std::string("V") : std::string("V * count * items");
      os << "#ifdef MRLANG_LINES_LIBRARY\n"
         << "\tconst bool same = (r.n[0] == r.P[0]) && (r.n[1] == r.P[1]);\n\n";
      if (apart)
        os << "\tif (side_by_side(items, same ? 0 : A, count, same) || (same && (coils == 1) && worth_turns(items))) {\n\n\t\tflat = same;\n"
           << "\t\treturn planes_apart(items, A * count, dst, 0, false, [&](size_t i, cplx* to, cplx* at) {\n\n"
           << "\t\t\tbool ok = true;\n\n\t\t\tfor (size_t c = 0; ok && (c < coils); c++)\n"
           << "\t\t\t\tok = one(r, to, at, at, i, c);\n\n\t\t\treturn ok;\n\t\t}) ? 0 : 4;\n\t}\n\n";
      if (perImage)
        os << "\t/* Coils c0 to c1 of an image, `images` with room for it and what comes back. */\n"
           << "\tauto seen = [&](cplx* to, cplx* at, cplx* then, cplx* images, size_t f, size_t c0, size_t c1) {\n\n"
           << "\t\tRun q = r;\n\t\tbool ok = true;\n\n\t\tq.src = src;\n\t\tq.dst = to;\n\n"
           << "\t\tauto each = [&](void (*fnc)(const Run&, size_t, size_t)) {\n\n"
           << "\t\t\tfor (size_t b = 0; b < count; b++) {\n\n"
           << "\t\t\t\tq.jac = " << jacAt << ";\n"
           << "\t\t\t\tq.sum = images + b * V;\n\t\t\t\tq.back = images + (count + b) * V;\n"
           << "\t\t\t\tover_threads(V, [&](size_t begin, size_t end) {\n\n"
           << "\t\t\t\t\tfor (size_t g = begin; g < end; g += 1024)\n"
           << "\t\t\t\t\t\tfnc(q, g, (end < g + 1024) ? end : g + 1024);\n\t\t\t\t});\n\t\t\t}\n\t\t};\n\n"
           << "\t\teach(Model::maps_to_image);\n\n"
           << "\t\tq.sum = images;\n\t\tq.back = images + count * V;\n\n"
           << "\t\tfor (size_t c = c0; ok && (c < c1); c++)\n\t\t\tok = one(q, to, at, then, f, c);\n\n"
           << "\t\teach(Model::image_to_maps);\n\n\t\treturn ok;\n\t};\n\n"
           << "\tconst size_t held = (A + 2 * V) * count;\n\n"
           << "\tif (side_by_side(items, A, count, true) && (" << out << " <= 4 * A * count)) {\n\n\t\tflat = same;\n"
           << "\t\treturn planes_apart(items, held, dst, " << out << ", true, "
           << "[&](size_t f, cplx* to, cplx* at) {\n\n"
           << "\t\t\treturn seen(to, at, at, at + A * count, f, 0, coils);\n\t\t}) ? 0 : 4;\n\t}\n\n"
           << "\tif (side_by_side(items * coils, A, count, same) && (" << out << " <= 4 * A * count)) {\n\n\t\tflat = same;\n"
           << "\t\treturn planes_apart(items * coils, held, dst, " << out << ", true, "
           << "[&](size_t i, cplx* to, cplx* at) {\n\n"
           << "\t\t\treturn seen(to, at, at, at + A * count, i / coils, i % coils, i % coils + 1);\n\t\t}) ? 0 : 4;\n\t}\n\n"
           << "\tstd::vector<cplx> images(2 * V * count);\n\n"
           << "\tfor (size_t f = 0; ok && (f < items); f++)\n"
           << "\t\tok = seen(dst, first, second, images.data(), f, 0, coils);\n\n"
           << "\treturn ran(ok);\n";
      else if (coils || !apart) {
        // Into one sum, a coil after the other at every place.  (The segments of
        // one image add several volumes of a coil into the same places.)
        if (!model && !spread)
          os << "\tif (same && worth_turns(items * coils)) {\n\n\t\tflat = true;\n"
             << "\t\treturn planes_in_turn(items, coils, count, r.n[0], A * count, "
             << "[&](size_t i, cplx* at) {\n\n"
             << "\t\t\treturn one(r, dst, at, at, i / coils, i % coils);\n\t\t}) ? 0 : 4;\n\t}\n\n";
        os << "\tif (side_by_side(items * coils, A, count, same) && (" << out << " <= 4 * A * count)) {\n\n\t\tflat = same;\n"
           << "\t\treturn planes_apart(items * coils, A * count, dst, " << out << ", true, "
           << "[&](size_t i, cplx* to, cplx* at) {\n\n"
           << "\t\t\treturn one(r, to, at, at, i / coils, i % coils);\n\t\t}) ? 0 : 4;\n\t}\n";
      }
      // The plain kernel is the faster one for a plane no core can hold.
      if (!model)
        os << "\n\tif (same)\n\t\treturn 1;\n";
      os << "#endif\n\n";
    }
    os << "\tfor (size_t f = 0; ok && (f < items); f++)\n"
       << "\t\tfor (size_t c = 0; ok && (c < coils); c++)\n"
       << "\t\t\tok = one(r, dst, first, second, f, c);\n\n"
       << "\tok = (0 == ran(ok));\n\n"
       << (ends ? "\tif (ok && (nullptr != ends))\n\t\tends->done = 1;\n\n" : "")
       << "\treturn ok ? 0 : 4;\n" << (many ? "#endif\n" : "") << (called ? "#endif\n" : "") << "}\n"
       << (called ? "#endif\n" : "")
       << "#endif\n";
    if (!written(text, output)) {
      fn.emitError("mri-emit-lines: cannot write ") << output;
      signalPassFailure();
    }
  }
};

} // namespace

std::unique_ptr<Pass> mrlang::mri::createEmitLinesPass() {
  return std::make_unique<EmitLinesPass>();
}
