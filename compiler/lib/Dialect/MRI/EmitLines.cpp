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

#include "mrlang/Dialect/MRI/MRIOps.h"
#include "mrlang/Dialect/MRI/Passes.h"

#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/raw_ostream.h"

#include <string>

using namespace mlir;
using namespace mrlang::mri;

namespace {

/// A factor that acts on one entry at a time, as the kernels will see it.
struct Pointwise {
  unsigned arg = 0;       // which argument of the function holds the weights
  unsigned rank = 0;      // of the weights
  bool complex = false;   // complex<f32>, else a real type
  bool bf16 = false;
  bool conj = false;      // the adjoint of a multiplication
  bool lead = false;      // one block of weights per entry of the leading axis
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

  /// Read a multiplication; false where the kernels cannot take it.
  bool pointwise(const Factor &f, unsigned spatial, Pointwise &p) {
    auto m = dyn_cast<MultiplyOp>(f.op);
    if (!m || m.getPairs())
      return false;
    int arg = argumentOf(m.getWeights());
    if (arg < 0)
      return false;
    auto wtype = cast<RankedTensorType>(m.getWeights().getType());
    Type elem = wtype.getElementType();
    p.arg = arg;
    p.rank = wtype.getRank();
    p.conj = f.adjoint;
    if (auto c = dyn_cast<ComplexType>(elem)) {
      p.complex = true;
      if (!c.getElementType().isF32())
        return false;
    } else if (elem.isBF16()) {
      p.bf16 = true;
    } else if (!elem.isF32()) {
      return false;
    }
    if (p.rank != spatial && p.rank != spatial + 1)
      return false;
    p.lead = p.rank == spatial + 1;
    return true;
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

    // right* pad fft middle* fft^H pad^H left*
    SmallVector<Factor> right, middle, left;
    PadOp pad;
    FFTOp fft;
    unsigned stage = 0;
    for (const Factor &f : factors) {
      if (auto p = dyn_cast<PadOp>(f.op)) {
        if (!p.getCorner() || !((stage == 0 && !f.adjoint) || (stage == 3 && f.adjoint)))
          return;
        if (stage == 0)
          pad = p;
        ++stage;
      } else if (auto t = dyn_cast<FFTOp>(f.op)) {
        if (t.getCentered() || t.getInverse())
          return;
        if (!((stage == 1 && !f.adjoint) || (stage == 2 && f.adjoint)))
          return;
        if (stage == 1)
          fft = t;
        else if (t.getAxes() != fft.getAxes())
          return;
        ++stage;
      } else if (isa<MultiplyOp>(f.op)) {
        (stage == 0 ? right : stage == 2 ? middle : stage == 4 ? left : right)
            .push_back(f);
        if (stage != 0 && stage != 2 && stage != 4)
          return;
      } else {
        return;
      }
    }
    if (stage != 4)
      return;

    // The transform is over the last `spatial` axes of the padded data.
    unsigned rank = pad.getType().getCodomain().getRank();
    ArrayRef<int64_t> axes = fft.getAxes();
    unsigned spatial = axes.size();
    if (spatial < 2 || spatial > 3 || rank < spatial || rank > spatial + 1)
      return;
    for (unsigned i = 0; i < spatial; ++i)
      if (axes[i] != static_cast<int64_t>(rank - spatial + i))
        return;
    bool coils = rank == spatial + 1;

    auto inputType = cast<RankedTensorType>(apply.getInput().getType());
    auto resultType = cast<RankedTensorType>(apply.getType());
    if (inputType.getRank() != spatial || resultType.getRank() != spatial)
      return;

    SmallVector<Pointwise> R, M, L;
    for (const Factor &f : right) {
      Pointwise p;
      if (!pointwise(f, spatial, p) || p.conj)
        return;
      R.push_back(p);
    }
    for (const Factor &f : middle) {
      Pointwise p;
      if (!pointwise(f, spatial, p))
        return;
      M.push_back(p);
    }
    for (const Factor &f : left) {
      Pointwise p;
      if (!pointwise(f, spatial, p) || !p.conj)
        return;
      L.push_back(p);
    }
    // The leading axis is made by a multiplication on the way in and summed
    // by an adjoint on the way out: it is walked an entry at a time, outside
    // the passes, so one entry's volumes are all that is in transit.
    bool made = false, summed = false;
    for (const Pointwise &p : R)
      made |= p.lead;
    for (const Pointwise &p : L)
      summed |= p.lead;
    if (made != coils || summed != coils)
      return;

    // The sizes: the padded grid from the pad's operands (the function's
    // index arguments), the image from them too.
    SmallVector<int> small, large;
    for (unsigned d = 0; d < rank; ++d) {
      small.push_back(argumentOf(pad.getSizes()[d]));
      large.push_back(argumentOf(pad.getSizes()[rank + d]));
      if (small.back() < 0 || large.back() < 0)
        return;
    }

    std::error_code ec;
    llvm::raw_fd_ostream os(output, ec, llvm::sys::fs::OF_Text);
    if (ec) {
      fn.emitError("mri-emit-lines: cannot write ") << output;
      return signalPassFailure();
    }

    std::string name = fn.getSymName().str();
    unsigned d = spatial;
    auto P = [](unsigned i) { return "P" + std::to_string(i); };
    auto N = [](unsigned i) { return "n" + std::to_string(i); };

    os << "/* Generated by mrlang-opt --mri-emit-lines: do not edit. */\n"
       << "#include \"lines.cuh\"\n#include \"lines_sizes.h\"\n\n"
       << "#include <cuda_runtime.h>\n\n"
       << "using namespace mrlang_lines;\n\nnamespace " << name << "_ns {\n\n";

    // What a run of the passes is handed.
    os << "struct Run {\n\tconst cplx* src;\n\tcplx* dst;\n\tcplx* buf[2];\n"
       << "\tsize_t n[3];\n\tunsigned P[3];\n\tsize_t entry;\n\tfloat scale;\n";
    auto declare = [&](const Pointwise &p) {
      os << "\tconst "
         << (p.complex ? "cplx" : p.bf16 ? "__nv_bfloat16" : "float") << "* w"
         << p.arg << ";\n";
    };
    SmallVector<unsigned> seen;
    auto each = [&](ArrayRef<Pointwise> ps, auto fnc) {
      for (const Pointwise &p : ps)
        fnc(p);
    };
    auto once = [&](const Pointwise &p) {
      if (llvm::is_contained(seen, p.arg))
        return;
      seen.push_back(p.arg);
      declare(p);
    };
    each(R, once);
    each(M, once);
    each(L, once);
    os << "};\n\n";

    auto apply1 = [&](const Pointwise &p, StringRef index) {
      std::string w = "r.w" + std::to_string(p.arg) + "[" + index.str() + "]";
      if (p.complex)
        os << "\t\tv = " << (p.conj ? "cmulc" : "cmul") << "(v, " << w << ");\n";
      else
        os << "\t\tv = cscale(v, widen(" << w << "));\n";
    };

    // The first pass loads the image through the factors before the
    // transform; a line beyond the image's length is zero, which the pass
    // itself supplies.
    os << "struct In {\n\tRun r;\n\tcplx* out;\n"
       << "\t__device__ cplx load(size_t g) const\n\t{\n\t\tcplx v = r.src[g];\n";
    each(R, [&](const Pointwise &p) { apply1(p, "g"); });
    os << "\t\treturn v;\n\t}\n"
       << "\t__device__ void store(size_t g, cplx v) const { out[g] = v; }\n};\n\n";

    os << "struct Mid {\n\tRun r;\n"
       << "\t__device__ cplx mid(size_t g, cplx v) const\n\t{\n";
    each(M, [&](const Pointwise &p) { apply1(p, "g"); });
    os << "\t\treturn v;\n\t}\n};\n\n";

    os << "struct Out {\n\tRun r;\n\tconst cplx* in;\n"
       << "\t__device__ cplx load(size_t g) const { return in[g]; }\n"
       << "\t__device__ void store(size_t g, cplx v) const\n\t{\n";
    each(L, [&](const Pointwise &p) { apply1(p, "g"); });
    os << "\t\tv = cscale(v, r.scale);\n\t\tr.dst[g] = "
       << (coils ? "cadd(r.dst[g], v)" : "v") << ";\n\t}\n};\n\n";

    // The passes, per compiled length.  Along axis i the data read is
    // (P0 .. P(i-1), n(i) .. n(d-1)) and the data written has P(i) there.
    for (unsigned i = 0; i + 1 < d; ++i) {
      std::string S = i + 2 == d ? "r.n[" + std::to_string(d - 1) + "]"
                                 : "r.n[1] * r.n[2]";
      std::string nx = "r.n[" + std::to_string(d - 1) + "]";
      std::string rows, Oin, Oout;
      if (i == 0) {
        rows = d == 3 ? "r.n[1]" : "(size_t)1";
        Oin = Oout = nx;
      } else {
        rows = "(size_t)r.P[0]";
        Oin = nx + " * r.n[1]";
        Oout = nx + " * P";
      }
      std::string from = i == 0 ? "" : "r.buf[" + std::to_string(i - 1) + "]";
      std::string to = "r.buf[" + std::to_string(i) + "]";
      os << "template <unsigned P>\nbool in" << i
         << "(const Run& r, cudaStream_t s)\n{\n"
         << "\tGeom m = { " << nx << ", " << S << ", " << Oin << ", " << S
         << ", " << Oout << ", (unsigned)r.n[" << i << "], P };\n";
      if (i == 0)
        os << "\treturn pass_in<P>(m, In{ r, " << to << " }, s, " << rows << ");\n}\n\n";
      else
        os << "\treturn pass_in<P>(m, Plain{ " << from << ", " << to << " }, s, "
           << rows << ");\n}\n\n";
      os << "template <unsigned P>\nbool out" << i
         << "(const Run& r, cudaStream_t s)\n{\n"
         << "\tGeom m = { " << nx << ", " << S << ", " << Oout << ", " << S
         << ", " << Oin << ", P, (unsigned)r.n[" << i << "] };\n";
      if (i == 0)
        os << "\treturn pass_out<P>(m, Out{ r, " << to << " }, s, " << rows << ");\n}\n\n";
      else
        os << "\treturn pass_out<P>(m, Plain{ " << to << ", " << from << " }, s, "
           << rows << ");\n}\n\n";
    }
    os << "template <unsigned P>\nbool mid(const Run& r, cudaStream_t s)\n{\n"
       << "\tsize_t rows = (size_t)r.P[0]" << (d == 3 ? " * r.P[1]" : "") << ";\n"
       << "\treturn pass_inner<P>(r.buf[" << d - 2 << "], rows, r.n[" << d - 1
       << "], Mid{ r }, s);\n}\n\n";

    os << "struct Entry {\n\tunsigned n;\n";
    for (unsigned i = 0; i + 1 < d; ++i)
      os << "\tbool (*in" << i << ")(const Run&, cudaStream_t);\n"
         << "\tbool (*out" << i << ")(const Run&, cudaStream_t);\n";
    os << "\tbool (*mid)(const Run&, cudaStream_t);\n};\n\n"
       << "#define MRLANG_LINES_ENTRY(n) { n, ";
    for (unsigned i = 0; i + 1 < d; ++i)
      os << "in" << i << "<n>, out" << i << "<n>, ";
    os << "mid<n> },\n"
       << "const Entry table[] = { MRLANG_LINES_SIZES(MRLANG_LINES_ENTRY) };\n\n"
       << "const Entry* entry(size_t n)\n{\n\tfor (const Entry& e : table)\n"
       << "\t\tif (e.n == n)\n\t\t\treturn &e;\n\treturn nullptr;\n}\n\n"
       << "} // namespace\n\n";

    // The kernel, with the arguments of the function it stands for: a
    // memref is two pointers, an offset, its sizes and its strides.
    os << "extern \"C\" int " << name << "(";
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
    unsigned in = argumentOf(apply.getInput());
    unsigned out = type.getNumInputs() - 1;
    os << ")\n{\n\tusing namespace " << name << "_ns;\n\n\tRun r;\n";
    unsigned lead = coils ? 1 : 0;
    for (unsigned i = 0; i < d; ++i)
      os << "\tr.n[" << i << "] = (size_t)a" << small[lead + i] << ";\n"
         << "\tr.P[" << i << "] = (unsigned)a" << large[lead + i] << ";\n";
    for (unsigned i = d; i < 3; ++i)
      os << "\tr.n[" << i << "] = 1;\n\tr.P[" << i << "] = 1;\n";
    os << "\n";
    for (unsigned i = 0; i < d; ++i)
      os << "\tconst Entry* e" << i << " = entry(r.P[" << i << "]);\n";
    os << "\n\tif (";
    for (unsigned i = 0; i < d; ++i)
      os << (i ? " || " : "") << "(nullptr == e" << i << ")";
    os << ")\n\t\treturn 1;\n\n"
       << "\tconst size_t V = r.n[0] * r.n[1] * r.n[2];\n"
       << "\tconst size_t W = (size_t)r.P[0] * r.P[1] * r.P[2];\n"
       << "\tconst size_t count = " << (coils ? "(size_t)a" + std::to_string(small[0]) : std::string("1")) << ";\n"
       << "\tcudaStream_t s = stream();\n\n"
       << "\tr.buf[0] = (cplx*)scratch(0, sizeof(cplx) * r.P[0] * r.n[1] * r.n[2]);\n";
    if (d == 3)
      os << "\tr.buf[1] = (cplx*)scratch(1, sizeof(cplx) * r.P[0] * r.P[1] * r.n[2]);\n";
    else
      os << "\tr.buf[1] = r.buf[0];\n";
    os << "\n\tif ((nullptr == r.buf[0]) || (nullptr == r.buf[1]))\n\t\treturn 2;\n\n"
       << "\tr.src = (const cplx*)a" << in << " + o" << in << ";\n"
       << "\tr.dst = (cplx*)a" << out << " + o" << out << ";\n"
       << "\tr.scale = 1.f / (float)W;\n\n";
    if (coils)
      os << "\tif (cudaSuccess != cudaMemsetAsync(r.dst, 0, sizeof(cplx) * V, s))\n\t\treturn 3;\n\n";
    os << "\tbool ok = true;\n\n\tfor (size_t c = 0; ok && (c < count); c++) {\n\n";
    seen.clear();
    auto point = [&](const Pointwise &p) {
      if (llvm::is_contained(seen, p.arg))
        return;
      seen.push_back(p.arg);
      const char *t = p.complex ? "cplx" : p.bf16 ? "__nv_bfloat16" : "float";
      os << "\t\tr.w" << p.arg << " = (const " << t << "*)a" << p.arg << " + o"
         << p.arg;
      if (p.lead)
        os << " + c * z" << p.arg << "_1";
      // One block per entry of the leading axis: its size is the product
      // of the weights' remaining sizes.
      if (p.lead)
        for (unsigned k = 2; k < p.rank; ++k)
          os << " * z" << p.arg << "_" << k;
      os << ";\n";
    };
    each(R, point);
    each(M, point);
    each(L, point);
    os << "\n\t\tok = e0->in0(r, s)";
    if (d == 3)
      os << " && e1->in1(r, s)";
    os << " && e" << d - 1 << "->mid(r, s)";
    if (d == 3)
      os << " && e1->out1(r, s)";
    os << " && e0->out0(r, s);\n\t}\n\n"
       << "\treturn ok ? 0 : 4;\n}\n";
    (void)N;
    (void)P;
  }
};

} // namespace

std::unique_ptr<Pass> mrlang::mri::createEmitLinesPass() {
  return std::make_unique<EmitLinesPass>();
}
