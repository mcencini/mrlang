#ifndef MRLANG_DIALECT_MRI_PASSES_H
#define MRLANG_DIALECT_MRI_PASSES_H

#include <memory>

#include "mlir/Pass/Pass.h"

namespace mrlang::mri {

/// Replace every `mri.apply` by linalg operations on its input, walking the
/// operator expression (compose, adjoint, diagonal).  One element-wise
/// linalg.generic is emitted per diagonal; fusing them is left to the stock
/// `linalg-fuse-elementwise-ops` pass.
std::unique_ptr<mlir::Pass> createLowerToLinalgPass();

/// Register the passes of this dialect with the global pass registry.
void registerPasses();

} // namespace mrlang::mri

#endif
