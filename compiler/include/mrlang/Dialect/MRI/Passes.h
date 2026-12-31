#ifndef MRLANG_DIALECT_MRI_PASSES_H
#define MRLANG_DIALECT_MRI_PASSES_H

#include <memory>

#include "mlir/Pass/Pass.h"

namespace mrlang::mri {

/// Replace every `mri.apply` by linalg operations on its input, walking the
/// operator expression (compose, adjoint, diagonal).  One element-wise
/// linalg.generic is emitted per diagonal; fusing them is left to the stock
/// `linalg-fuse-elementwise-ops` pass.
/// mri.apply -> linalg operations and mri kernels, on tensors.
std::unique_ptr<mlir::Pass> createLowerToLinalgPass();

/// Element-wise passes overwrite single-use intermediates (run after fusion).
std::unique_ptr<mlir::Pass> createReuseBuffersPass();

/// A product around a zero-filled transform -> fused line-transform kernels
/// in CUDA C++, written to a file (EmitLines.cpp).
std::unique_ptr<mlir::Pass> createEmitLinesPass();

/// The rules of NormalRules.cpp, as a pass for tests.
std::unique_ptr<mlir::Pass> createSimplifyProductsPass();

/// Bufferized mri kernels -> calls into the mrlang runtime library.
std::unique_ptr<mlir::Pass> createLowerToRuntimePass();

/// mri.epg -> a parallel loop over voxels around the event loop (LowerEPG.cpp).
void registerEPGPasses();

/// Products with a matrix along one axis -> loops over registers (LowerMatrix.cpp).
void registerMatrixPasses();
/// Kernels that take a place of the grid at a time (SharePlaces.cpp).
void registerPlacesPasses();
/// A signal model in the encoding of images of few samples, as CUDA C++ (EmitSpokes.cpp).
void registerSpokesPasses();
/// Echo trains with a field map -> one launch on a card (LowerEchoes.cpp).
void registerEchoesPasses();
/// And as transforms along them, on a processor (LowerTrains.cpp).
void registerTrainsPasses();
/// One read for the places a fold repeats, or for a few coils, on a card (ShareReads.cpp).
void registerShareReadsPasses();
/// Wavelet steps on a buffer -> loops for a processor (LowerWavelet.cpp).
void registerWaveletPasses();
/// Several stencils in one launch on a card (WalkStencils.cpp).
void registerStencilPasses();

/// Register the passes of this dialect with the global pass registry.
void registerPasses();

/// Passes that shape the data path for GPU targets (DevicePasses.cpp).
void registerDevicePasses();

} // namespace mrlang::mri

#endif
