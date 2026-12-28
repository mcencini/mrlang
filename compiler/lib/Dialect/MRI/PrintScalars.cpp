//===- PrintScalars.cpp - scalar operations as C++ ------------------------===//

#include "mrlang/Dialect/MRI/PrintScalars.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Complex/IR/Complex.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Matchers.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;
using namespace mrlang::mri;

std::string ScalarPrinter::type(Type type) {
  if (type.isF32())
    return "float";
  if (type.isF64())
    return "double";
  if (type.isBF16())
    return "Half";
  if (type.isIndex())
    return "int64_t";
  if (auto pair = dyn_cast<ComplexType>(type))
    return pair.getElementType().isF32() ? "cx" : "";
  if (auto whole = dyn_cast<IntegerType>(type)) {
    if (whole.getWidth() == 1)
      return "bool";
    if (llvm::is_contained({8u, 16u, 32u, 64u}, whole.getWidth()))
      return "int" + std::to_string(whole.getWidth()) + "_t";
  }
  return "";
}

/// The C++ of a constant that every compiler reads back to the last bit.
static std::string constant(Attribute value) {
  if (auto real = dyn_cast<FloatAttr>(value)) {
    const APFloat &v = real.getValue();
    if (!v.isFinite() || real.getType().isBF16())
      return "";
    char text[64];
    v.convertToHexString(text, 0, false, APFloat::rmNearestTiesToEven);
    return std::string(text) + (real.getType().isF32() ? "f" : "");
  }
  if (auto whole = dyn_cast<IntegerAttr>(value)) {
    if (whole.getType().isInteger(1))
      return whole.getValue().isZero() ? "false" : "true";
    // The least number has no literal of its own.
    if (whole.getValue().isMinSignedValue())
      return "";
    return std::to_string(whole.getValue().getSExtValue()) +
           (whole.getValue().getBitWidth() > 32 ? "ll" : "");
  }
  return "";
}

static const char *comparison(arith::CmpFPredicate p) {
  switch (p) {
  case arith::CmpFPredicate::OEQ:
    return " == ";
  case arith::CmpFPredicate::OGT:
    return " > ";
  case arith::CmpFPredicate::OGE:
    return " >= ";
  case arith::CmpFPredicate::OLT:
    return " < ";
  case arith::CmpFPredicate::OLE:
    return " <= ";
  case arith::CmpFPredicate::UNE:
    return " != ";
  default:
    return nullptr;
  }
}

static const char *comparison(arith::CmpIPredicate p) {
  switch (p) {
  case arith::CmpIPredicate::eq:
    return " == ";
  case arith::CmpIPredicate::ne:
    return " != ";
  case arith::CmpIPredicate::slt:
    return " < ";
  case arith::CmpIPredicate::sle:
    return " <= ";
  case arith::CmpIPredicate::sgt:
    return " > ";
  case arith::CmpIPredicate::sge:
    return " >= ";
  default:
    return nullptr;
  }
}

std::string ScalarPrinter::expression(Operation *op, Read read) const {
  SmallVector<std::string> v;
  for (Value operand : op->getOperands())
    v.push_back(name(operand));
  const std::string to = type(op->getResult(0).getType());
  Attribute value;
  if (matchPattern(op, m_Constant(&value)))
    return constant(value);
  if (isa<memref::LoadOp>(op))
    return read(op);
  if (isa<arith::NegFOp>(op))
    return "-" + v[0];
  if (isa<arith::SelectOp>(op))
    return v[0] + " ? " + v[1] + " : " + v[2];
  if (isa<complex::CreateOp>(op))
    return "cx{" + v[0] + ", " + v[1] + "}";
  if (isa<complex::ReOp>(op))
    return v[0] + ".x";
  if (isa<complex::ImOp>(op))
    return v[0] + ".y";
  if (auto c = dyn_cast<arith::CmpFOp>(op)) {
    const char *how = comparison(c.getPredicate());
    return how ? v[0] + how + v[1] : "";
  }
  if (auto c = dyn_cast<arith::CmpIOp>(op)) {
    const char *how = comparison(c.getPredicate());
    return how ? v[0] + how + v[1] : "";
  }
  if (isa<arith::BitcastOp>(op))
    return "as_bits<" + to + ">(" + v[0] + ")";
  if (isa<arith::FPToSIOp, arith::SIToFPOp, arith::ExtSIOp, arith::TruncIOp, arith::ExtFOp,
          arith::IndexCastOp>(op) &&
      !op->getOperand(0).getType().isInteger(1) && !op->getOperand(0).getType().isBF16())
    return to + "(" + v[0] + ")";
  if (auto wide = dyn_cast<arith::ExtUIOp>(op)) {
    if (wide.getIn().getType().isInteger(1))
      return to + "(" + v[0] + ")";
    return to + "(u" + type(wide.getIn().getType()) + "(" + v[0] + "))";
  }
  // Shifts of whole numbers are of their bits.
  if (isa<arith::ShLIOp, arith::ShRUIOp>(op))
    return to + "(u" + (to == "int64_t" && op->getResult(0).getType().isIndex() ? "int64_t" : to) + "(" +
           v[0] + ")" + (isa<arith::ShLIOp>(op) ? " << " : " >> ") + v[1] + ")";
  const char *between = llvm::TypeSwitch<Operation *, const char *>(op)
                            .Case<arith::AddFOp, arith::AddIOp>([](auto) { return " + "; })
                            .Case<arith::SubFOp, arith::SubIOp>([](auto) { return " - "; })
                            .Case<arith::MulFOp, arith::MulIOp>([](auto) { return " * "; })
                            .Case<arith::DivFOp>([](auto) { return " / "; })
                            .Case<arith::AndIOp>([](auto) { return " & "; })
                            .Case<arith::OrIOp>([](auto) { return " | "; })
                            .Case<arith::XOrIOp>([](auto) { return " ^ "; })
                            .Default([](auto) { return nullptr; });
  if (between)
    return v[0] + between + v[1];
  StringRef call = llvm::StringSwitch<StringRef>(op->getName().getStringRef())
                       .Case("math.absf", "fabs")
                       .Case("math.atan2", "atan2")
                       .Case("math.cos", "cos")
                       .Case("math.exp", "exp")
                       .Case("math.log", "log")
                       .Case("math.sin", "sin")
                       .Case("math.sqrt", "sqrt")
                       .Case("math.tanh", "tanh")
                       .Default("");
  if (call.empty() || (to != "float" && to != "double"))
    return "";
  std::string all = call.str() + (to == "float" ? "f(" : "(");
  for (auto [i, one] : llvm::enumerate(v))
    all += (i ? ", " : "") + one;
  return all + ")";
}

LogicalResult ScalarPrinter::print(ArrayRef<Value> wanted, Read read) {
  // What they are made of, each behind its operands.
  SetVector<Operation *> all;
  auto visit = [&](auto &visit, Value v) -> LogicalResult {
    if (names.count(v))
      return success();
    Operation *op = v.getDefiningOp();
    if (!op)
      return emitError(v.getLoc(), "a number that nothing makes");
    if (all.contains(op))
      return success();
    for (Value operand : op->getOperands())
      if (!isa<MemRefType>(operand.getType()) && failed(visit(visit, operand)))
        return failure();
    all.insert(op);
    return success();
  };
  for (Value v : wanted)
    if (failed(visit(visit, v)))
      return failure();
  for (Operation *op : all) {
    std::string to = op->getNumResults() == 1 ? type(op->getResult(0).getType()) : "";
    std::string made = to.empty() ? "" : expression(op, read);
    if (made.empty())
      return op->emitError("has no C++ here");
    std::string named = "v" + std::to_string(count++);
    os.indent(indent) << "const " << to << " " << named << " = " << made << ";\n";
    names[op->getResult(0)] = named;
  }
  return success();
}
