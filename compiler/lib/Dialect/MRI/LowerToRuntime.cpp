//===- LowerToRuntime.cpp - mri kernels to runtime calls ------------------===//
//
// After bufferization the remaining mri ops are kernels acting on buffers.
// Each becomes a call into the mrlang runtime library, which receives the
// buffer as an MLIR unranked memref descriptor (rank, pointer to the ranked
// descriptor) and so works for any rank and any strides.
//
//===----------------------------------------------------------------------===//

#include "mrlang/Dialect/MRI/MRIOps.h"
#include "mrlang/Dialect/MRI/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Pass/PassRegistry.h"

using namespace mlir;
using namespace mrlang::mri;

namespace {

struct LowerToRuntimePass : PassWrapper<LowerToRuntimePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerToRuntimePass)
  LowerToRuntimePass() = default;
  LowerToRuntimePass(const LowerToRuntimePass &other) : PassWrapper(other) {}

  // Every backend's runtime has its own symbol names, so that the CPU and
  // the CUDA runtime can live in one process without one answering calls
  // meant for the other.
  Option<std::string> backend{
      *this, "backend",
      llvm::cl::desc("Runtime backend the calls go to: cpu or cuda"),
      llvm::cl::init("cpu")};

  StringRef getArgument() const final { return "mri-lower-to-runtime"; }
  StringRef getDescription() const final {
    return "Lower bufferized mri kernels to calls into the mrlang runtime";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<func::FuncDialect, memref::MemRefDialect, arith::ArithDialect>();
  }

  /// The declaration of a runtime function, added to the module on first use.
  func::FuncOp declare(StringRef name, FunctionType type) {
    ModuleOp module = getOperation();
    if (auto existing = module.lookupSymbol<func::FuncOp>(name))
      return existing;
    OpBuilder b(module.getBodyRegion());
    auto fn = b.create<func::FuncOp>(module.getLoc(), name, type);
    fn.setPrivate();
    return fn;
  }

  void runOnOperation() override {
    SmallVector<FFTKernelBufferOp> kernels;
    getOperation().walk([&](FFTKernelBufferOp op) { kernels.push_back(op); });

    for (FFTKernelBufferOp op : kernels) {
      OpBuilder b(op);
      Location loc = op.getLoc();
      auto type = cast<MemRefType>(op.getBuffer().getType());
      auto elem = dyn_cast<ComplexType>(type.getElementType());
      std::string name = "mrlang_" + backend.getValue() + "_fft_c2c_";
      if (elem && elem.getElementType().isF32())
        name += "f32";
      else if (elem && elem.getElementType().isF64())
        name += "f64";
      else {
        op.emitError("no runtime FFT for element type ") << type.getElementType();
        return signalPassFailure();
      }

      int64_t mask = 0;
      for (int64_t axis : op.getAxes())
        mask |= int64_t(1) << axis;
      // Keep in step with runtime/mrlang_runtime.h.
      int64_t flags = (op.getInverse() ? 1 : 0) | (op.getCentered() ? 2 : 0) |
                      (op.getNormalized() ? 4 : 0);

      Type unranked = UnrankedMemRefType::get(type.getElementType(),
                                              type.getMemorySpace());
      Type i64 = b.getI64Type();
      func::FuncOp callee =
          declare(name, b.getFunctionType({unranked, i64, i64}, {}));
      Value buffer = b.create<memref::CastOp>(loc, unranked, op.getBuffer());
      Value maskValue = b.create<arith::ConstantOp>(loc, b.getI64IntegerAttr(mask));
      Value flagsValue = b.create<arith::ConstantOp>(loc, b.getI64IntegerAttr(flags));
      b.create<func::CallOp>(loc, callee, ValueRange{buffer, maskValue, flagsValue});
      op.erase();
    }
  }
};

} // namespace

std::unique_ptr<Pass> mrlang::mri::createLowerToRuntimePass() {
  return std::make_unique<LowerToRuntimePass>();
}

void mrlang::mri::registerPasses() {
  registerPass(createLowerToLinalgPass);
  registerPass(createReuseBuffersPass);
  registerPass(createEmitLinesPass);
  registerPass(createSimplifyProductsPass);
  registerPass(createLowerToRuntimePass);
  registerDevicePasses();
  registerEPGPasses();
  registerMatrixPasses();
  registerPlacesPasses();
  registerSpokesPasses();
  registerEchoesPasses();
  registerTrainsPasses();
  registerShareReadsPasses();
  registerWaveletPasses();
  registerStencilPasses();
}
