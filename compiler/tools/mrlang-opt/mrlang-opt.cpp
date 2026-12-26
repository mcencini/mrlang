// mrlang-opt: mlir-opt with the mri dialect and its passes registered.

#include "mlir/IR/DialectRegistry.h"
#include "mlir/InitAllDialects.h"
#include "mlir/InitAllExtensions.h"
#include "mlir/InitAllPasses.h"
#include "mlir/Target/LLVMIR/Dialect/All.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"

#include "mrlang/Dialect/MRI/MRIDialect.h"
#include "mrlang/Dialect/MRI/Passes.h"

int main(int argc, char **argv) {
  mlir::registerAllPasses();
  mrlang::mri::registerPasses();

  mlir::DialectRegistry registry;
  mlir::registerAllDialects(registry);
  mlir::registerAllExtensions(registry);
  // Needed to serialise gpu.module (PTX, AMD GCN) from this driver.
  mlir::registerAllGPUToLLVMIRTranslations(registry);
  registry.insert<mrlang::mri::MRIDialect>();

  return mlir::asMainReturnCode(
      mlir::MlirOptMain(argc, argv, "mrlang optimizer driver\n", registry));
}
