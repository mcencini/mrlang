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

    // right* pad fft middle fft^H pad^H left*, the middle being
    // multiplications or one matrix along the axis before the transform's.
    SmallVector<Factor> right, middle, left;
    PadOp pad;
    FFTOp fft;
    MixOp mix;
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
      } else if (auto m = dyn_cast<MixOp>(f.op)) {
        if (stage != 2 || mix || !middle.empty() || !m.getPacked())
          return;
        mix = m;
      } else if (isa<MultiplyOp>(f.op)) {
        if (stage == 0)
          right.push_back(f);
        else if (stage == 2 && !mix)
          middle.push_back(f);
        else if (stage == 4)
          left.push_back(f);
        else
          return;
      } else {
        return;
      }
    }
    if (stage != 4)
      return;

    // The transform is over the last `spatial` axes of the padded data.
    // Before them: the coefficients the matrix mixes, where there is one,
    // and before those the axis a multiplication makes and its adjoint sums
    // (the coils), where the image has fewer axes than the padded data.
    unsigned rank = pad.getType().getCodomain().getRank();
    ArrayRef<int64_t> axes = fft.getAxes();
    unsigned d = axes.size();
    if (d < 2 || d > 3 || rank < d)
      return;
    for (unsigned i = 0; i < d; ++i)
      if (axes[i] != static_cast<int64_t>(rank - d + i))
        return;
    auto inputType = cast<RankedTensorType>(apply.getInput().getType());
    auto resultType = cast<RankedTensorType>(apply.getType());
    unsigned image = inputType.getRank();
    if (resultType.getRank() != image || image < d || rank < image || rank > image + 1)
      return;
    bool coils = rank == image + 1;
    bool rows = static_cast<bool>(mix);
    if (image != d + (rows ? 1 : 0))
      return;
    if (rows && mix.getAxis() != rank - d - 1)
      return;
    unsigned lead = rank - d;

    auto pointwise = [&](const Factor &f, Pointwise &p) {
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
      // The weights cover the transformed axes and any of the axes before.
      return p.rank >= d && p.rank <= rank;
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
      if (!pointwise(f, p))
        return;
      M.push_back(p);
    }
    for (const Factor &f : left) {
      Pointwise p;
      if (!pointwise(f, p) || !p.conj)
        return;
      L.push_back(p);
    }
    Pointwise K; // the matrix: one block per entry of the upper triangle
    if (rows) {
      int arg = argumentOf(mix.getWeights());
      auto wtype = cast<RankedTensorType>(mix.getWeights().getType());
      Type elem = wtype.getElementType();
      if (arg < 0 || wtype.getRank() != d + 1)
        return;
      K.arg = arg;
      K.rank = d + 1;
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
    if (changes(right) != coils || changes(left) != coils || changes(middle))
      return;

    SmallVector<int> small, large;
    for (unsigned k = 0; k < rank; ++k) {
      small.push_back(argumentOf(pad.getSizes()[k]));
      large.push_back(argumentOf(pad.getSizes()[rank + k]));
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
    auto ctype = [](const Pointwise &p) {
      return p.complex ? "cplx" : p.bf16 ? "__nv_bfloat16" : "float";
    };

    os << "/* Generated by mrlang-opt --mri-emit-lines: do not edit. */\n"
       << "#include \"lines.cuh\"\n#include \"lines_sizes.h\"\n\n"
       << "#include <cuda_runtime.h>\n\n"
       << "using namespace mrlang_lines;\n\nnamespace " << name << "_ns {\n\n";

    // What the passes of one coil and one coefficient are handed.
    os << "struct Run {\n\tconst cplx* src;\n\tcplx* dst;\n\tcplx* buf[2];\n"
       << "\tsize_t n[3];\n\tunsigned P[3];\n\tunsigned count;\n\tsize_t apart;\n"
       << "\tfloat scale;\n";
    SmallVector<unsigned> seen;
    auto each = [&](ArrayRef<Pointwise> ps, auto fnc) {
      for (const Pointwise &p : ps)
        fnc(p);
    };
    auto once = [&](const Pointwise &p) {
      if (llvm::is_contained(seen, p.arg))
        return;
      seen.push_back(p.arg);
      os << "\tconst " << ctype(p) << "* w" << p.arg << ";\n";
    };
    each(R, once);
    each(M, once);
    each(L, once);
    if (rows)
      once(K);
    os << "};\n\n";

    auto apply1 = [&](const Pointwise &p) {
      std::string w = "r.w" + std::to_string(p.arg) + "[g]";
      if (p.complex)
        os << "\t\tv = " << (p.conj ? "cmulc" : "cmul") << "(v, " << w << ");\n";
      else
        os << "\t\tv = cscale(v, widen(" << w << "));\n";
    };

    // The first pass loads the image through the factors before the
    // transform; beyond the image's length a line is zero, which the pass
    // itself supplies.
    os << "struct In {\n\tRun r;\n\tcplx* out;\n"
       << "\t__device__ cplx load(size_t g) const\n\t{\n\t\tcplx v = r.src[g];\n";
    each(R, apply1);
    os << "\t\treturn v;\n\t}\n"
       << "\t__device__ void store(size_t g, cplx v) const { out[g] = v; }\n};\n\n";

    if (!rows) {
      os << "struct Mid {\n\tRun r;\n"
         << "\t__device__ cplx mid(size_t g, cplx v) const\n\t{\n";
      each(M, apply1);
      os << "\t\treturn v;\n\t}\n};\n\n";
    } else {
      // out[k] = sum_j w[k, j] v[j], the upper triangle given: entry (lo,
      // hi) at lo + hi (hi + 1) / 2, a block of the grid apart, the lower
      // triangle its conjugate.  Each entry is read once.
      os << "struct Mid {\n\tRun r;\n\tsize_t block;\n"
         << "\t__device__ void mix(size_t g, cplx* v) const\n\t{\n"
         << "\t\tcplx o[MRLANG_LINES_MOST];\n\n"
         << "\t\tfor (unsigned c = 0; c < r.count; c++)\n\t\t\to[c] = czero();\n\n"
         << "\t\tfor (unsigned hi = 0; hi < r.count; hi++)\n"
         << "\t\t\tfor (unsigned lo = 0; lo <= hi; lo++) {\n\n";
      std::string w = "r.w" + std::to_string(K.arg) +
                      "[(size_t)(lo + hi * (hi + 1) / 2) * block + g]";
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
      os << "\t\t\t}\n\n\t\tfor (unsigned c = 0; c < r.count; c++)\n"
         << "\t\t\tv[c] = o[c];\n\t}\n};\n\n";
    }

    os << "struct Out {\n\tRun r;\n\tconst cplx* in;\n"
       << "\t__device__ cplx load(size_t g) const { return in[g]; }\n"
       << "\t__device__ void store(size_t g, cplx v) const\n\t{\n";
    each(L, apply1);
    os << "\t\tv = cscale(v, r.scale);\n\t\tr.dst[g] = "
       << (coils ? "cadd(r.dst[g], v)" : "v") << ";\n\t}\n};\n\n";

    // The passes, per compiled length.  Along axis i the data read is
    // (P0 .. P(i-1), n(i) .. n(d-1)) and the data written has P(i) there.
    std::string nx = "r.n[" + std::to_string(d - 1) + "]";
    for (unsigned i = 0; i + 1 < d; ++i) {
      std::string S = i + 2 == d ? nx : "r.n[1] * r.n[2]";
      std::string count, Oin, Oout;
      if (i == 0) {
        count = d == 3 ? "r.n[1]" : "(size_t)1";
        Oin = Oout = nx;
      } else {
        count = "(size_t)r.P[0]";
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
        os << "\treturn pass_in<P>(m, In{ r, " << to << " }, s, " << count << ");\n}\n\n";
      else
        os << "\treturn plain_in(P, m, Plain{ " << from << ", " << to << " }, s, "
           << count << ");\n}\n\n";
      os << "template <unsigned P>\nbool out" << i
         << "(const Run& r, cudaStream_t s)\n{\n"
         << "\tGeom m = { " << nx << ", " << S << ", " << Oout << ", " << S
         << ", " << Oin << ", P, (unsigned)r.n[" << i << "] };\n";
      if (i == 0)
        os << "\treturn pass_out<P>(m, Out{ r, " << to << " }, s, " << count << ");\n}\n\n";
      else
        os << "\treturn plain_out(P, m, Plain{ " << to << ", " << from << " }, s, "
           << count << ");\n}\n\n";
    }
    os << "template <unsigned P>\nbool mid(const Run& r, cudaStream_t s)\n{\n"
       << "\tsize_t lines = (size_t)r.P[0]" << (d == 3 ? " * r.P[1]" : "") << ";\n";
    if (rows)
      os << "\treturn pass_mixed<P>(r.buf[" << d - 2 << "], lines, " << nx
         << ", r.count, r.apart, Mid{ r, lines * P }, s);\n}\n\n";
    else
      os << "\treturn pass_inner<P>(r.buf[" << d - 2 << "], lines, " << nx
         << ", Mid{ r }, s);\n}\n\n";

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
       << "\tconst size_t A = (size_t)r.P[0] * r.n[1] * r.n[2];\n"
       << "\tconst size_t B = " << (d == 3 ? "(size_t)r.P[0] * r.P[1] * r.n[2]" : "A") << ";\n"
       << "\tconst size_t coils = " << (coils ? "(size_t)a" + std::to_string(small[0]) : std::string("1")) << ";\n"
       << "\tconst size_t count = " << (rows ? "(size_t)a" + std::to_string(small[lead - 1]) : std::string("1")) << ";\n"
       << "\tcudaStream_t s = stream();\n\n";
    if (rows)
      os << "\tif (count > MRLANG_LINES_MOST)\n\t\treturn 1;\n\n";
    os << "\tcplx* first = (cplx*)scratch(0, sizeof(cplx) * A * count);\n"
       << "\tcplx* second = " << (d == 3 ? "(cplx*)scratch(1, sizeof(cplx) * B * count)" : "first") << ";\n\n"
       << "\tif ((nullptr == first) || (nullptr == second))\n\t\treturn 2;\n\n"
       << "\tconst cplx* src = (const cplx*)a" << in << " + o" << in << ";\n"
       << "\tcplx* dst = (cplx*)a" << out << " + o" << out << ";\n"
       << "\tr.scale = 1.f / (float)W;\n\tr.count = (unsigned)count;\n"
       << "\tr.apart = B;\n\n";
    if (coils)
      os << "\tif (cudaSuccess != cudaMemsetAsync(dst, 0, sizeof(cplx) * V * count, s))\n\t\treturn 3;\n\n";

    // Where the weights of one coil and one coefficient start: a weight's
    // axes before the transformed ones are the last of the data's, and one
    // of size one serves every entry.
    auto point = [&](const Pointwise &p, bool perRow) {
      os << "\t\t\tr.w" << p.arg << " = (const " << ctype(p) << "*)a" << p.arg
         << " + o" << p.arg;
      unsigned before = p.rank - d;
      for (unsigned k = 0; k < before; ++k) {
        unsigned axis = lead - before + k; // of the data
        bool isCoil = coils && axis == 0;
        if (!isCoil && !perRow)
          continue;
        os << " + ((1 == z" << p.arg << "_" << k << ") ? 0 : "
           << (isCoil ? "c" : "b") << ") * t" << p.arg << "_" << k;
      }
      os << ";\n";
    };
    os << "\tbool ok = true;\n\n\tfor (size_t c = 0; ok && (c < coils); c++) {\n\n"
       << "\t\tfor (size_t b = 0; ok && (b < count); b++) {\n\n"
       << "\t\t\tr.src = src + b * V;\n"
       << "\t\t\tr.buf[0] = first + b * A;\n\t\t\tr.buf[1] = second + b * B;\n";
    seen.clear();
    each(R, [&](const Pointwise &p) {
      if (!llvm::is_contained(seen, p.arg)) {
        seen.push_back(p.arg);
        point(p, true);
      }
    });
    os << "\t\t\tok = e0->in0(r, s)";
    if (d == 3)
      os << " && e1->in1(r, s)";
    os << ";\n\t\t}\n\n\t\tif (ok) {\n\n\t\t\tsize_t b = 0;\n"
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
      os << "\t\t\tr.w" << K.arg << " = (const " << ctype(K) << "*)a" << K.arg
         << " + o" << K.arg << ";\n";
    os << "\t\t\tok = e" << d - 1 << "->mid(r, s);\n\t\t}\n\n"
       << "\t\tfor (size_t b = 0; ok && (b < count); b++) {\n\n"
       << "\t\t\tr.dst = dst + b * V;\n"
       << "\t\t\tr.buf[0] = first + b * A;\n\t\t\tr.buf[1] = second + b * B;\n";
    seen.clear();
    each(L, [&](const Pointwise &p) {
      if (!llvm::is_contained(seen, p.arg)) {
        seen.push_back(p.arg);
        point(p, true);
      }
    });
    os << "\t\t\tok = ";
    if (d == 3)
      os << "e1->out1(r, s) && ";
    os << "e0->out0(r, s);\n\t\t}\n\t}\n\n\treturn ok ? 0 : 4;\n}\n";
  }
};

} // namespace

std::unique_ptr<Pass> mrlang::mri::createEmitLinesPass() {
  return std::make_unique<EmitLinesPass>();
}
