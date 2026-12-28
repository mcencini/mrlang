#ifndef MRLANG_DIALECT_MRI_PRINTSCALARS_H
#define MRLANG_DIALECT_MRI_PRINTSCALARS_H

#include <string>

#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/Support/raw_ostream.h"

namespace mrlang::mri {

/// Prints what numbers are made of as C++, for a host or a card: operations of `arith`,
/// `complex` and `math` on scalars, and what they read.  It knows nothing of the kernel
/// around them.  The text uses `cx`, a pair `x`, `y` of floats, `Half` for bfloat16 and
/// `as_bits<To>(from)`, as runtime/cuda/lines/spokes.cuh has them.
class ScalarPrinter {
public:
  /// The C++ of a `memref.load`, whose indices `name` gives; empty where it has none.
  using Read = llvm::function_ref<std::string(mlir::Operation *load)>;

  ScalarPrinter(llvm::raw_ostream &os, unsigned indent) : os(os), indent(indent) {}

  /// What a value is called that is there already, such as a loop's index.
  void bind(mlir::Value value, std::string name) { names[value] = std::move(name); }

  /// Prints all that `wanted` are made of, a constant each, those of the enclosing
  /// regions included, in the order they stand in.  An operation it does not know
  /// is an error of that operation.
  mlir::LogicalResult print(llvm::ArrayRef<mlir::Value> wanted, Read read);

  /// The name of a value, printed or bound before.
  std::string name(mlir::Value value) const { return names.lookup(value); }

  /// The C++ type, or an empty string.
  static std::string type(mlir::Type type);

private:
  std::string expression(mlir::Operation *op, Read read) const;

  llvm::raw_ostream &os;
  unsigned indent, count = 0;
  llvm::DenseMap<mlir::Value, std::string> names;
};

} // namespace mrlang::mri

#endif
