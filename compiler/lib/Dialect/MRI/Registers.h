//===- Registers.h - loops over a processor's registers -------------------===//
//
// What passes that write loops for a processor say in few words: arithmetic on
// indices, loops, and registers of reals that come from an address and go to one.
// Complex numbers have their parts apart in registers, and side by side in memory.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"

#include <numeric>

namespace mrlang::mri {
using namespace mlir;

/// A number, or a register of them; `im` is empty where it is real.
struct Pair {
  Value re, im;
};

struct Registers {
  /// Reals in a register of the processor. A wider one than it has is taken apart, and
  /// the sums no longer fit its registers: slower, and several times the code.
  int64_t width;
  ImplicitLocOpBuilder b;
  Type real;
  VectorType wide;

  Registers(Location loc, OpBuilder &at, Type real, int64_t lanes)
      : width(lanes), b(loc, at), real(real), wide(VectorType::get({lanes}, real)) {}

  Value index(int64_t n) { return b.create<arith::ConstantIndexOp>(n); }
  Value add(Value p, Value q) { return b.create<arith::AddIOp>(p, q); }
  Value sub(Value p, Value q) { return b.create<arith::SubIOp>(p, q); }
  Value mul(Value p, Value q) { return b.create<arith::MulIOp>(p, q); }
  Value mul(Value p, int64_t q) { return mul(p, index(q)); }
  Value least(Value p, Value q) { return b.create<arith::MinUIOp>(p, q); }
  Value up(Value p, int64_t q) { // p / q, rounded up
    return b.create<arith::DivUIOp>(add(p, index(q - 1)), index(q));
  }
  Value down(Value p, int64_t q) { // the largest multiple of q up to p
    return mul(b.create<arith::DivUIOp>(p, index(q)), q);
  }

  /// The address `i` reals after `p`.
  Value at(Value p, Value i) {
    Value offset = b.create<arith::IndexCastOp>(b.getI64Type(), i);
    return b.create<LLVM::GEPOp>(p.getType(), real, p, ValueRange{offset});
  }
  unsigned bytes() { return real.getIntOrFloatBitWidth() / 8; }

  void loop(Value from, Value to, int64_t step,
            llvm::function_ref<void(Value)> body) {
    b.create<scf::ForOp>(from, to, index(step), ValueRange(),
                         [&](OpBuilder &in, Location, Value i, ValueRange) {
                           inside(in, [&] {
                             body(i);
                             b.create<scf::YieldOp>();
                           });
                         });
  }
  /// `count` sums over j, all of them in registers.
  SmallVector<Value>
  sum(Value from, Value to, ArrayRef<Value> start,
      llvm::function_ref<SmallVector<Value>(Value, ValueRange)> term) {
    auto made = b.create<scf::ForOp>(
        from, to, index(1), start,
        [&](OpBuilder &in, Location, Value j, ValueRange so) {
          inside(in, [&] { b.create<scf::YieldOp>(term(j, so)); });
        });
    return SmallVector<Value>(made.getResults());
  }
  void when(Value condition, llvm::function_ref<void()> then,
            llvm::function_ref<void()> otherwise) {
    auto branch = b.create<scf::IfOp>(condition, true);
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(branch.thenBlock());
    then();
    b.setInsertionPointToStart(branch.elseBlock());
    otherwise();
  }
  void inside(OpBuilder &in, llvm::function_ref<void()> body) {
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPoint(in.getInsertionBlock(), in.getInsertionPoint());
    body();
  }
  void threads(Value n, llvm::function_ref<void(Value)> body) {
    auto made = b.create<scf::ParallelOp>(ValueRange{index(0)}, ValueRange{n},
                                          ValueRange{index(1)});
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(made.getBody());
    body(made.getInductionVars()[0]);
  }

  /// Lanes below `count`, for a register that memory does not fill.
  Value lanes(Value count) {
    SmallVector<int64_t> numbers(width);
    std::iota(numbers.begin(), numbers.end(), 0);
    auto type = VectorType::get({width}, b.getI64Type());
    Value lane =
        b.create<arith::ConstantOp>(type, b.getI64VectorAttr(numbers));
    Value n = b.create<vector::BroadcastOp>(
        type, b.create<arith::IndexCastOp>(b.getI64Type(), count));
    return b.create<arith::CmpIOp>(arith::CmpIPredicate::slt, lane, n);
  }
  Value zero() {
    return b.create<arith::ConstantOp>(wide, b.getZeroAttr(wide));
  }
  Value load(Value p, Value mask = {}) {
    if (!mask)
      return b.create<LLVM::LoadOp>(wide, p, bytes());
    return b.create<LLVM::MaskedLoadOp>(wide, p, mask, ValueRange{zero()},
                                        bytes());
  }
  void store(Value v, Value p, Value mask = {}) {
    if (!mask)
      b.create<LLVM::StoreOp>(v, p, bytes());
    else
      b.create<LLVM::MaskedStoreOp>(v, p, mask, bytes());
  }
  Value spread(Value p) { // one real in every lane
    return b.create<vector::BroadcastOp>(
        wide, b.create<LLVM::LoadOp>(real, p, bytes()));
  }
  /// The masks for `count` complex numbers of a register's worth, or none.
  Pair masks(Value count) {
    return {lanes(mul(count, 2)), lanes(sub(mul(count, 2), index(width)))};
  }
  Pair load(Value p, Pair masks) {
    Value low = load(p, masks.re), high = load(at(p, index(width)), masks.im);
    SmallVector<int64_t> even, odd;
    for (int64_t i = 0; i < width; ++i) {
      even.push_back(2 * i);
      odd.push_back(2 * i + 1);
    }
    return {b.create<vector::ShuffleOp>(low, high, even),
            b.create<vector::ShuffleOp>(low, high, odd)};
  }
  void store(Pair v, Value p, Pair masks) {
    for (int64_t part : {0, 1}) {
      SmallVector<int64_t> which;
      for (int64_t i = 0; i < width / 2; ++i) {
        which.push_back(i + part * width / 2);
        which.push_back(i + part * width / 2 + width);
      }
      store(b.create<vector::ShuffleOp>(v.re, v.im, which),
            at(p, index(part * width)), part ? masks.im : masks.re);
    }
  }
  Value fused(Value p, Value q, Value sum) {
    return b.create<vector::FMAOp>(p, q, sum);
  }
  Value minus(Value v) { return b.create<arith::NegFOp>(v); }

  Value pointer(Value buffer) {
    Value p = b.create<memref::ExtractAlignedPointerAsIndexOp>(buffer);
    return b.create<LLVM::IntToPtrOp>(
        LLVM::LLVMPointerType::get(b.getContext()),
        b.create<arith::IndexCastOp>(b.getI64Type(), p));
  }
};

} // namespace mrlang::mri
