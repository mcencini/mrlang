//===- EmitSpokes.cpp - a model inside the encoding of few samples --------===//
//
// Fits of image series with a spoke or two an image are encoded by a kernel of the
// runtime that takes a few rows of an image in a block (runtime/cuda/lines/spokes.cuh).
// Which numbers the images are made of is the model's: a function of one voxel and one
// image, marked `mri.spokes`, that the front end writes in the dialect's operations and
// `mri-share-places` turns into one loop over the voxels around one over the images.
//
// This pass prints the body of these loops as a C++ type with
//
//   load(v, t, seen, signal)   the image, and what the changes of coil maps are times
//   signal(v, t)               the latter alone
//   gather(v, t, u, z)         what a number of the image says of every map
//
// and the kernel's entry around it.  The arguments with `mri.value` are those numbers, in
// this order: u, seen, signal, z.  All others are arrays, the first the maps, whose
// address is the caller's.
//
//===----------------------------------------------------------------------===//

#include "mrlang/Dialect/MRI/Passes.h"
#include "mrlang/Dialect/MRI/PrintScalars.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Complex/IR/Complex.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Pass/PassRegistry.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;
using namespace mrlang::mri;

namespace {

/// Rows that a block of each kernel takes.
constexpr int ROWS[] = {16, 8, 4, 2, 1};

struct Spokes {
  func::FuncOp fn;
  SmallVector<unsigned> numbers; // the arguments with mri.value
  Value place, image;
  SmallVector<Value> seen, signal, back;

  LogicalResult fail(const Twine &why) { return fn.emitError("not a model of one voxel and image: ") << why; }

  /// The argument that an array is, or begins with.
  static BlockArgument argument(Value array) {
    if (auto part = array.getDefiningOp<memref::SubViewOp>()) {
      const bool plain = llvm::all_of(part.getStaticOffsets(), [](int64_t i) { return i == 0; }) &&
                         llvm::all_of(part.getStaticStrides(), [](int64_t i) { return i == 1; }) &&
                         part.getSourceType().getRank() == part.getType().getRank();
      return plain ? argument(part.getSource()) : BlockArgument();
    }
    return dyn_cast<BlockArgument>(array);
  }

  LogicalResult find() {
    for (unsigned i = 0; i < fn.getNumArguments(); ++i)
      if (fn.getArgAttr(i, "mri.value"))
        numbers.push_back(i);
    if (numbers.size() != 4)
      return fail("it needs four numbers");
    SmallVector<scf::ParallelOp> places;
    SmallVector<scf::ForOp> images;
    fn.walk([&](scf::ParallelOp op) { places.push_back(op); });
    fn.walk([&](scf::ForOp op) { images.push_back(op); });
    if (places.size() != 1 || places[0].getInductionVars().size() != 1 || images.size() != 1 ||
        images[0].getNumRegionIterArgs())
      return fail("the images are not one loop within one over the voxels");
    place = places[0].getInductionVars()[0];
    image = images[0].getInductionVar();
    auto maps = cast<MemRefType>(fn.getArgument(numbers[3]).getType()).getDimSize(1);
    back.assign(maps, Value());
    seen.assign(1, Value());
    signal.assign(1, Value());
    LogicalResult good = success();
    fn.walk([&](memref::StoreOp op) {
      BlockArgument to = argument(op.getMemref());
      const unsigned at = to ? to.getArgNumber() : 0;
      APInt which(64, 0);
      const bool map = at == numbers[3];
      if (map && !matchPattern(op.getIndices()[1], m_ConstantInt(&which)))
        good = fail("a map that is not known");
      else if (at == numbers[1])
        seen[0] = op.getValue();
      else if (at == numbers[2])
        signal[0] = op.getValue();
      else if (map)
        back[which.getZExtValue()] = op.getValue();
      else
        good = fail("it writes something else");
    });
    if (failed(good) || !seen[0] || !signal[0] || llvm::is_contained(back, Value()))
      return failed(good) ? good : fail("a number is missing");
    return success();
  }

  bool isNumber(unsigned i) const { return llvm::is_contained(numbers, i); }

  /// Whether arithmetic makes the signal, not one read.
  bool made() {
    auto pair = signal[0].getDefiningOp<complex::CreateOp>();
    auto re = pair ? pair.getReal().getDefiningOp<complex::ReOp>() : complex::ReOp();
    auto im = pair ? pair.getImaginary().getDefiningOp<complex::ImOp>() : complex::ImOp();
    return !(re && im && re.getComplex() == im.getComplex() && re.getComplex().getDefiningOp<memref::LoadOp>());
  }

  /// The body of a function that gives `outs` the `values`.
  LogicalResult body(raw_ostream &os, ArrayRef<Value> values, ArrayRef<std::string> outs) {
    ScalarPrinter p(os, 4);
    p.bind(place, "v");
    p.bind(image, "t");
    auto read = [&](Operation *op) -> std::string {
      auto load = cast<memref::LoadOp>(op);
      BlockArgument from = argument(load.getMemref());
      if (!from)
        return "";
      if (isNumber(from.getArgNumber()))
        return from.getArgNumber() == numbers[0] ? "u" : "";
      std::string a = "a" + std::to_string(from.getArgNumber()), at;
      for (auto [d, i] : llvm::enumerate(load.getIndices()))
        at += (d ? " + " : "") + p.name(i) + " * s" + a.substr(1) + "_" + std::to_string(d);
      return a + "[" + at + "]";
    };
    if (failed(p.print(values, read)))
      return failure();
    for (auto [v, out] : llvm::zip(values, outs))
      os << "    " << out << " " << p.name(v) << ";\n";
    return success();
  }

  LogicalResult emit(raw_ostream &os) {
    const std::string name = fn.getSymName().str();
    os << "// Generated by mrlang-opt --mri-emit-spokes: do not edit.\n/* parts: " << std::size(ROWS)
       << " */\n#include \"spokes.cuh\"\n\nusing namespace mrlang_series;\n\nnamespace {\n\nstruct Model {\n"
       << "  static constexpr int MAPS = " << back.size() << ";\n  static constexpr bool MADE = "
       << (made() ? "true" : "false") << ";\n";
    // The arrays, as a kernel is told of them: twice where, from which entry on, how
    // many along each axis and how far apart these are.
    std::string members, given;
    unsigned word = 0;
    for (unsigned i = 0; i < fn.getNumArguments(); ++i) {
      if (isNumber(i))
        continue;
      auto type = cast<MemRefType>(fn.getArgument(i).getType());
      const std::string elem = ScalarPrinter::type(type.getElementType()), n = std::to_string(i);
      if (elem.empty() || !type.getLayout().isIdentity())
        return fail("an array of a kind that is not known");
      members += "  const " + elem + " *a" + n + ";\n  int64_t ";
      given += (i ? "    a" + n + " = reinterpret_cast<const " + elem + " *>(w[" + std::to_string(word + 1) + "]) + w[" +
                        std::to_string(word + 2) + "];\n"
                  : "    a0 = maps;\n");
      const unsigned rank = type.getRank();
      for (unsigned d = 0; d < rank; ++d) {
        members += (d ? ", s" : "s") + n + "_" + std::to_string(d);
        given += "    s" + n + "_" + std::to_string(d) + " = w[" + std::to_string(word + 3 + rank + d) + "];\n";
      }
      members += ";\n";
      word += 3 + 2 * rank;
    }
    os << members << "\n  Model(const cx *maps, const int64_t *w) {\n" << given << "  }\n\n"
       << "  __device__ __forceinline__ void load(int64_t v, int64_t t, cx &seen, cx &signal) const {\n";
    if (failed(body(os, {seen[0], signal[0]}, {"seen =", "signal ="})))
      return failure();
    os << "  }\n\n  __device__ __forceinline__ cx signal(int64_t v, int64_t t) const {\n";
    if (failed(body(os, signal, {"return"})))
      return failure();
    os << "  }\n\n  __device__ __forceinline__ void gather(int64_t v, int64_t t, cx u, cx (&z)[MAPS]) const {\n";
    SmallVector<std::string> outs;
    for (size_t m = 0; m < back.size(); ++m)
      outs.push_back("z[" + std::to_string(m) + "] =");
    if (failed(body(os, back, outs)))
      return failure();
    os << "  }\n};\n\n} // namespace\n\n";

    // A file for each number of rows: the driver translates one at a time.
    const std::string arguments = "(const Samples &q, const cx *in, cx *out, void *queue)";
    for (int rows : ROWS)
      os << "extern \"C\" __attribute__((visibility(\"hidden\"))) int " << name << "_" << rows << arguments << ";\n";
    for (auto [part, rows] : llvm::enumerate(ROWS))
      os << "\n#if !defined(MRLANG_PART) || " << part << " == MRLANG_PART\nint " << name << "_" << rows << arguments
         << " {\n  return spoked<" << rows
         << ">(q, Made<Model>(Model(q.there ? in : nullptr, q.made->words)), in, out, queue);\n}\n#endif\n";
    os << "\n#if !defined(MRLANG_PART) || 0 == MRLANG_PART\nextern \"C\" int64_t " << name
       << "(const cx *in, const cx *, cx *out, cx *, const Samples *q, void *queue) {\n  switch (rows_of(*q, "
          "Made<Model>::HELD)) {\n";
    for (auto [part, rows] : llvm::enumerate(ROWS))
      os << "  case " << part << ":\n    return " << name << "_" << rows << "(*q, in, out, queue);\n";
    os << "  }\n  return 1;\n}\n#endif\n";
    return success();
  }
};

struct EmitSpokesPass : PassWrapper<EmitSpokesPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(EmitSpokesPass)
  EmitSpokesPass() = default;
  EmitSpokesPass(const EmitSpokesPass &other) : PassWrapper(other) {}
  Option<std::string> output{*this, "output", llvm::cl::desc("Where the CUDA C++ is written"),
                             llvm::cl::init("")};
  StringRef getArgument() const final { return "mri-emit-spokes"; }
  StringRef getDescription() const final {
    return "Write a function marked mri.spokes, a model of one voxel and image, into the "
           "kernel that encodes images of few samples";
  }

  void runOnOperation() override {
    if (output.empty() || !getOperation()->hasAttr("mri.spokes"))
      return;
    Spokes spokes{getOperation()};
    std::string text;
    llvm::raw_string_ostream os(text);
    if (failed(spokes.find()) || failed(spokes.emit(os)))
      return signalPassFailure();
    std::error_code error;
    llvm::raw_fd_ostream file(output, error);
    if (error) {
      getOperation().emitError("cannot write ") << output << ": " << error.message();
      return signalPassFailure();
    }
    file << os.str();
  }
};

} // namespace

void mrlang::mri::registerSpokesPasses() { PassRegistration<EmitSpokesPass>(); }
