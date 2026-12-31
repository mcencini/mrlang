#ifndef MRLANG_DIALECT_MRI_SLAB_H
#define MRLANG_DIALECT_MRI_SLAB_H

#include "mrlang/Dialect/MRI/MRIOps.h"

#include "common/slabs.h"

namespace mrlang::mri {

/// A capability supplied by the operator's restriction rule, never inferred
/// from equal extents. Shapes are in application order, even for an adjoint.
/// The five fields are kind, adjoint, output-axis state for an absent and
/// a present input axis (-1 forbids the transition), and transform rank.
inline bool slabFactor(mlir::Value value, slabs::Factor &f) {
  auto op = value.getDefiningOp<OpaqueOp>();
  if (!op)
    return false;
  auto a = op->getAttrOfType<mlir::DenseI64ArrayAttr>("mri.restrict");
  if (!a || a.size() != 5)
    return false;
  auto in = op.getType().getDomain(), out = op.getType().getCodomain();
  if (!in.hasStaticShape() || !out.hasStaticShape() ||
      a[0] < 0 || a[0] > int(slabs::Kind::Sum) || a[1] < 0 || a[1] > 1 ||
      a[2] < -1 || a[2] > 1 || a[3] < -1 || a[3] > 1 ||
      a[4] < 0 || a[4] > in.getRank())
    return false;
  f = {slabs::Kind(a[0]), bool(a[1]), in.getShape().vec(), out.getShape().vec(),
       int(a[2]), int(a[3]), int(a[4])};
  return (!f.makes() || !f.out.empty()) &&
         (f.kind != slabs::Kind::View || !f.in.empty());
}

} // namespace mrlang::mri

#endif
