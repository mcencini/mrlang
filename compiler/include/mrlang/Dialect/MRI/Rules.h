#ifndef MRLANG_DIALECT_MRI_RULES_H
#define MRLANG_DIALECT_MRI_RULES_H

#include "mlir/IR/PatternMatch.h"

namespace mrlang::mri {

/// What cancels in a product of operators: a unitary transform against its
/// adjoint, coil maps against theirs, numbers.  True of any product.
void populateProductRules(mlir::RewritePatternSet &patterns);

/// Sums inside sums, equal terms, numbers and zeros.  The products that are the
/// terms stay as they are.
void populateSumRules(mlir::RewritePatternSet &patterns);

/// Volumes as planes, one for each place along an axis, for a solver that keeps
/// all its arrays in that order.  Not among the others: whether it pays is not
/// a question of the product.
void populatePlaceRules(mlir::RewritePatternSet &patterns);

/// Frames, phases or contrasts that a product never joins, for a solver that
/// goes through them one after another.  Apart from the others for the same
/// reason.
void populateItemRules(mlir::RewritePatternSet &patterns);

/// Form one leading-axis loop over a declared product, preserving the
/// invariant prefix and suffix. The run time binds the width later.
void populateSlabRules(mlir::RewritePatternSet &patterns);

/// What a normal operator may become beside: a mask and a basis along the
/// frames as one matrix a sample.  For `A^H A` only, as it trades the frames
/// for weights that have to be made.
void populateNormalRules(mlir::RewritePatternSet &patterns);

} // namespace mrlang::mri

#endif
