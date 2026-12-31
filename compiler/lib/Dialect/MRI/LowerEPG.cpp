//===- LowerEPG.cpp - mri.epg to loops ------------------------------------===//
//
// One emitter writes the simulation and its derivatives for every target.
// What differs between targets is only how a number and a loop over the
// dephasing orders are spelled:
//
//   CPU  a number is a vector with one voxel per lane, so every operation of
//        the simulation is one vector instruction and no lane ever talks to
//        another.  Orders are a loop over a small buffer on the stack, and a
//        pulse reads one buffer and writes another, which merges dephasing,
//        relaxation and rotation into one pass.
//   GPU  a number is a scalar and a thread holds one voxel.  The loop over
//        orders is unrolled, so that its buffer becomes registers.  Where that
//        takes more registers than there are, `spread` threads of a warp hold
//        one voxel, each an order or two, and dephasing passes the states on
//        from thread to thread (BlochSim's _layout_complex.hpp).
//
// Derivatives are carried forward beside the state (one tangent per tissue
// property), written with the zeros of each property left out: relaxation
// by T1 only touches the longitudinal states, by T2 only the transverse
// ones, and B1 only enters at pulses.
//
// The rotation by an angle a of the real states (p, m, z) is computed as
//     d = p - m,  u = sh d + s z,  p' = p - u,  m' = m + u,  z' = c z + s/2 d
// with sh = (1 - c) / 2: four products instead of nine.
//
// Where a term comes from in BlochSim (src/blochsim):
//   real states about one axis        _real_subspace.hpp
//   a field read off the samples      sequence/_accelerators.py,
//                                     _analytic_dephasing
//   precession of the states          _layout_complex.hpp, relax
//   damping of an order by diffusion  _epg_cpu.cpp, Damping
//   exchanging pools                  _pools.py and _layout_complex.hpp
//                                     (relax_pools, SATURATES in pulse);
//                                     formed here from runtime/pools.h
//   dipolar order, in no BlochSim     docs/design/dipolar-order.md
//   rotation of a shaped pulse        _layout_complex.hpp, rotate_spinor and
//                                     the table read in pulse
//
//===----------------------------------------------------------------------===//

#include "mrlang/Dialect/MRI/MRIOps.h"
#include "mrlang/Dialect/MRI/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Pass/PassRegistry.h"

#include "Arithmetic.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallSet.h"
#include "pools.h"

using namespace mlir;
using namespace mrlang::mri;

namespace {

// Flags of the tables.  Keep in step with src/mrlang/_epg.py.
enum : int32_t {
  NEW_INTERVAL = 1, // the interval is not the previous pulse's
  NEW_FLIP = 2,     // the nominal flip is not the previous pulse's
  FIXED = 4,        // not a rotation by B1 times the flip: use the table
  NEW_PHASE = 8,    // the pulse phase differs from the previous pulse's
  SPOIL = 16,       // the transverse states are lost before this pulse
  INVERT = 32,      // the table's cosine is times the inversion efficiency
  ARRAY = 64,       // `shims` holds the voxel's rotation itself
  NEW_TIME = 1,     // (samples) the time is not the previous sample's
  NEW_LAPSE = 2,    // (samples) nor is the unrefocused time
};

// Coefficients of a temporal basis kept in registers on a GPU.
constexpr int64_t COEFFICIENTS = 8;
// Orders a GPU keeps in registers.  With more, or with several pools, they
// go to the thread's stack and the passes are loops.
constexpr int64_t REGISTERS = 24;
// On the way back: numbers of a voxel's states.
constexpr int64_t NUMBERS = 72;
// Threads in a block: the tile size of the card's pipeline (_compile.py).
constexpr int64_t BLOCK = 128;
constexpr int64_t WARP = 32;
/// How many samples a period of a train that repeats has at most.
constexpr int64_t SAMPLES = 4;
/// And how many of them a card has registers for.
constexpr int64_t NEAR = 2;
// On the way back a processor asks for the cotangent so many samples before.
constexpr int64_t AHEAD = 8;
constexpr double TWO_PI = 6.283185307179586;

} // namespace

// Formulas of the run time, written over their number type, become IR when that
// type is Symbol: its arithmetic emits the operation.  A Symbol without a value
// is zero, and what it would add or multiply is not emitted.
namespace mrlang::symbolic {

thread_local const Math *emit = nullptr;
struct Emitting { // the formulas in its scope go where `m` writes
  explicit Emitting(const Math &m) { emit = &m; }
  ~Emitting() { emit = nullptr; }
};

struct Symbol {
  Value v;
  Value value() const { return v ? v : emit->cst(0.0); }
};
struct Mask {
  Value v;
};

inline Symbol constant(double c) { return {c == 0.0 ? Value() : emit->cst(c)}; }
inline Symbol operator-(const Symbol &a) { return {a.v ? emit->neg(a.v) : a.v}; }
inline Symbol operator+(const Symbol &a, const Symbol &b) {
  return !a.v ? b : !b.v ? a : Symbol{emit->add(a.v, b.v)};
}
inline Symbol operator-(const Symbol &a, const Symbol &b) {
  return !b.v ? a : !a.v ? -b : Symbol{emit->sub(a.v, b.v)};
}
inline Symbol operator*(const Symbol &a, const Symbol &b) {
  return !a.v || !b.v ? Symbol{} : Symbol{emit->mul(a.v, b.v)};
}
inline Symbol operator/(const Symbol &a, const Symbol &b) {
  return a.v ? Symbol{emit->div(a.v, b.v)} : a;
}
inline Symbol operator+(const Symbol &a, double b) { return a + constant(b); }
inline Symbol operator-(double a, const Symbol &b) { return constant(a) - b; }
inline Symbol operator*(const Symbol &a, double b) {
  return b == 0.0 ? Symbol{} : b == 1.0 ? a : a * constant(b);
}
inline Symbol operator*(double a, const Symbol &b) { return b * a; }
inline Symbol operator/(double a, const Symbol &b) { return constant(a) / b; }

inline Mask compare(arith::CmpFPredicate how, const Symbol &a, double b) {
  return {emit->b.create<arith::CmpFOp>(emit->loc, how, a.value(), emit->cst(b))};
}
inline Mask operator<(const Symbol &a, double b) {
  return compare(arith::CmpFPredicate::OLT, a, b);
}
inline Mask operator>=(const Symbol &a, double b) {
  return compare(arith::CmpFPredicate::OGE, a, b);
}
// Known only when the kernel runs: both sides are computed.
inline bool all_(const Mask &) { return false; }
inline bool mixed_(const Mask &) { return true; }
inline Symbol where_(const Mask &which, const Symbol &a, const Symbol &b) {
  return a.v == b.v ? a : Symbol{emit->select(which.v, a.value(), b.value())};
}

inline Symbol exact_exp(const Symbol &x) { return {emit->expAndExpm1(x.value()).first}; }
inline Symbol exact_sqrt(const Symbol &x) {
  auto noted = [&](Value root) -> Symbol {
    mrlang::mri::Math plain = *emit;
    plain.tape = nullptr;
    if (emit->tape)
      emit->note(root, {{x.v, Tape::TIMES, plain.div(plain.cst(0.5), root)}});
    return {root};
  };
  if (emit->lanes > 1)
    return noted(emit->b.create<math::SqrtOp>(emit->loc, x.value()));
  // By name: math.sqrt becomes a library call on a card.
  auto name = emit->b.getStringAttr(emit->real.isF32() ? "llvm.sqrt.f32" : "llvm.sqrt.f64");
  return noted(emit->b
                   .create<LLVM::CallIntrinsicOp>(emit->loc, TypeRange{emit->real}, name,
                                                  ValueRange{x.value()},
                                                  LLVM::FastmathFlagsAttr::get(
                                                      emit->b.getContext(), {}))
                   .getResult(0));
}
inline Symbol exact_sin(const Symbol &x) {
  return x.v ? Symbol{emit->sincos(x.v).first} : x;
}
inline Symbol exact_cos(const Symbol &x) {
  return x.v ? Symbol{emit->sincos(x.v).second} : constant(1.0);
}

// A time that is the same along every direction.
template <int K> Multi<K, Symbol> operator*(Multi<K, Symbol> a, const Symbol &b) {
  a.v = a.v * b;
  for (Symbol &d : a.d)
    d = d * b;
  return a;
}
template <class N> Complex<N> operator*(const Complex<N> &a, const Symbol &b) {
  return {a.re * b, a.im * b};
}

} // namespace mrlang::symbolic

template <> struct mrlang::Innermost<mrlang::symbolic::Symbol> {
  using type = double;
};
template <> struct mrlang::PerLane<mrlang::symbolic::Mask> : std::true_type {};

namespace {

using mrlang::symbolic::Symbol;

/// Writes the body of the loop over voxels for one mri.epg.
class Emitter {
public:
  /// `place`: where the thread stands among those that share a voxel.  Without
  /// one a voxel's threads are the lanes of a vector, which is how a CPU runs
  /// that form in the tests.
  Emitter(OpBuilder &b, EPGOp op, int64_t lanes, bool unroll, Value voxels,
          Value place = {})
      : b(b), op(op), loc(op.getLoc()), unroll(unroll), voxels(voxels),
        wrt(op.getWrt().begin(), op.getWrt().end()),
        sets(op.getPhased() ? 2 : 1), parts(1 + wrt.size()),
        pools(op.getExchange() ? op.getPools() : 1),
        semisolid(op.getExchange() && op.getSemisolid()),
        dipolar(semisolid && op.getDipolar()), banks(sets * pools),
        comps(sets * parts * (3 * pools + semisolid + dipolar)),
        spread(unroll ? op.getSpread() : 0),
        looped(unroll && !spread && !inRegisters()),
        tabled(!unroll || looped || (unroll && !spread && op.getTotals())),
        m{b, loc,
          cast<FloatType>(cast<MemRefType>(op.getT1().getType()).getElementType()),
          spread ? (place ? 1 : spread) : lanes},
        thread(place) {}

  void run(Value voxel);
  /// On the way back: the group of voxels that this one is added up with, and
  /// the row of `kept` for its states.
  void addTo(Value group, Value room) { this->group = group, this->room = room; }
  /// The same on a card, for the thread of that number, as one of a warp whose
  /// sums become one, or on a processor in its place on its own.
  void addTo(Value number, bool warp) {
    group = room = number, this->warp = warp;
    if (warp)
      group = b.create<arith::DivUIOp>(loc, number, m.index(WARP));
    // Threads past the last voxel repeat it and give nothing.
    mine = m.less(number, voxels);
  }

  /// The voxels run once for every position across the slice, the positions one
  /// after the other: `voxel` becomes one of them, or past the last.
  static bool averages(EPGOp op) {
    return op.getProfile() && cast<MemRefType>(op.getProfile().getType()).getRank() == 4;
  }

private:
  enum { P = 0, M = 1, Z = 2 };
  enum { T1 = 0, T2 = 1, B1 = 2, B0 = 3, INVERSION = 4, T2_PRIME = 5, DIFFUSION = 6,
         POOLS = 7, VELOCITY = 9 };
  static constexpr int64_t GHOSTS = 2; // orders -1 and -2 of p

  /// Whether a thread's registers have room for the orders.
  bool inRegisters() {
    if (op.getExchange())
      return false;
    if (op.getTotals()) // the cotangents take as many
      return comps * op.getCapacity() <= NUMBERS;
    return op.getCapacity() <= REGISTERS;
  }

  // -- storage --------------------------------------------------------------
  // Everything mutable lives in stack buffers of numbers.  On a GPU all
  // their indices are constants and they become registers.
  Value cell(int64_t n = 1) {
    return b.create<memref::AllocaOp>(loc, MemRefType::get({n}, m.number()));
  }
  Value get(Value buffer, int64_t at = 0) {
    if (m.tape)
      if (Value v = written.lookup({buffer, at}))
        return v;
    return b.create<memref::LoadOp>(loc, buffer, ValueRange{m.index(at)});
  }
  void set(Value buffer, Value v, int64_t at = 0) {
    if (m.tape) {
      written[{buffer, at}] = v;
      return;
    }
    b.create<memref::StoreOp>(loc, v, buffer, ValueRange{m.index(at)});
  }
  /// Pools that precess follow each other as further pairs of sets, then come the
  /// semisolid one and last its dipolar order.
  int component(int set, int part, int which) const {
    return (set * parts + part) * 3 + which;
  }
  int bound(int set, int part) const {
    return banks * parts * 3 + set * parts + part;
  }
  /// Address of order `k` (an index value) of a component in buffer `side`.
  Value slot(Value side, int comp, Value k) {
    if (unroll) // which has one side
      return m.iadd(m.index(comp * row()), k);
    Value row = m.iadd(m.imul(side, m.index(comps)), m.index(comp));
    return m.iadd(m.iadd(m.imul(row, stride), m.index(GHOSTS)), k);
  }
  Value load(Value side, int comp, Value k) {
    return b.create<memref::LoadOp>(loc, state, ValueRange{slot(side, comp, k)});
  }
  void store(Value side, int comp, Value k, Value v) {
    b.create<memref::StoreOp>(loc, v, state, ValueRange{slot(side, comp, k)});
  }
  // With constant sizes the same addresses are folded here.
  Value load(int comp, int64_t k) {
    if (op.getPeriod() && k == 0) { // one order is a magnetization, see `repeated`
      int set = comp / 3 / parts, which = comp % 3;
      if (which == M)
        return mirrored(set, get(state, comp - M + P));
      if (which == Z && set)
        return m.cst(0.0);
    }
    return get(state, comp * row() + k);
  }
  void store(int comp, int64_t k, Value v) {
    if (op.getPeriod() && (comp % 3 == M || (comp % 3 == Z && comp / 3 >= parts)))
      return;
    set(state, v, comp * row() + k);
  }
  /// F- of the zeroth order, which is held conjugate, from F+.
  Value mirrored(int set, Value v) { return set == 0 ? m.neg(v) : v; }
  // Stacked orders end with GHOSTS that stay zero.
  int64_t row() { return slots() + (looped || op.getTotals() ? GHOSTS : 0); }
  /// How many orders the passes may ask for.
  Value every() { return unroll ? m.index(op.getCapacity()) : op.getStates(); }
  // Orders a thread holds.
  int64_t slots() { return op.getCapacity() / (spread ? spread : 1); }
  /// The number of the order in slot `i`.
  Value orderAt(int64_t i) {
    if (!spread)
      return m.cst(double(i));
    Value first = slots() == 1 ? place : m.mul(place, m.cst(double(slots())));
    return i ? m.add(first, m.cst(double(i))) : first;
  }
  /// `v` as the thread `by` places on holds it; past the last one, anything.
  Value beyond(Value v, int64_t by) {
    if (by == 0)
      return v;
    if (thread) {
      auto constant = [&](int64_t c) -> Value {
        return b.create<arith::ConstantOp>(loc, b.getI32IntegerAttr(c));
      };
      return b.create<gpu::ShuffleOp>(loc, v, constant(std::abs(by)), constant(32),
                                      by > 0 ? gpu::ShuffleMode::DOWN
                                             : gpu::ShuffleMode::UP)
          .getShuffleResult();
    }
    SmallVector<int64_t> from;
    for (int64_t lane = 0; lane < spread; ++lane)
      from.push_back(std::clamp<int64_t>(lane + by, 0, spread - 1));
    return b.create<vector::ShuffleOp>(loc, v, v, from);
  }
  Value ordered(arith::CmpFPredicate how, Value x, Value y) {
    return b.create<arith::CmpFOp>(loc, how, x, y);
  }
  /// What only the zeroth order gains.
  Value resting(Value v) {
    return !recovers ? m.cst(0.0) : spread ? m.mul(v, first) : v;
  }
  /// Whether the stack is a card's, with room for COEFFICIENTS.
  bool few() const { return unroll && (spread || m.lanes == 1); }
  Value stacked(int comp, Value k) {
    return b.create<memref::LoadOp>(loc, state,
                                    ValueRange{m.iadd(m.index(comp * row()), k)});
  }
  void stack(int comp, Value k, Value v) {
    b.create<memref::StoreOp>(loc, v, state,
                              ValueRange{m.iadd(m.index(comp * row()), k)});
  }

  // -- tables ---------------------------------------------------------------
  Value table(Value t, Value i, int64_t j) {
    return b.create<memref::LoadOp>(loc, t, ValueRange{i, m.index(j)});
  }
  Value asIndex(Value i32) {
    return b.create<arith::IndexCastOp>(loc, b.getIndexType(), i32);
  }
  Value asNumber(Value index) {
    Value i = b.create<arith::IndexCastOp>(loc, b.getI32Type(), index);
    return m.splat(b.create<arith::SIToFPOp>(loc, m.real, i));
  }
  Value flag(Value flags, int32_t mask) {
    Value zero = b.create<arith::ConstantOp>(loc, b.getI32IntegerAttr(0));
    Value bits = b.create<arith::AndIOp>(
        loc, flags, b.create<arith::ConstantOp>(loc, b.getI32IntegerAttr(mask)));
    return b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, bits, zero);
  }
  template <typename F> void when(Value condition, F &&body) {
    auto branch = b.create<scf::IfOp>(loc, condition, /*withElse=*/false);
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(branch.thenBlock());
    body();
  }
  /// One of two ways.  On the tape, which has no branches, both are worked out
  /// and every cell takes what one of them left in it.
  template <typename F, typename G> void either(Value condition, F &&one, G &&other) {
    if (m.tape) {
      auto before = written;
      one();
      auto first = written;
      written = before;
      other();
      for (auto [cell, v] : first) {
        Value &otherwise = written[cell];
        if (otherwise != v)
          otherwise = m.select(condition, v, otherwise ? otherwise : m.cst(0.0));
      }
      return;
    }
    auto branch = b.create<scf::IfOp>(loc, condition, /*withElse=*/true);
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(branch.thenBlock());
    one();
    b.setInsertionPointToStart(branch.elseBlock());
    other();
  }
  /// What is worked out again where the table says that it is new, and always
  /// on the tape.
  template <typename F> void renew(Value flags, int32_t mask, F &&body) {
    if (!m.tape)
      return when(flag(flags, mask), body);
    if (after)
      memory.fresh = b.create<arith::OrIOp>(loc, latest, flag(after, mask));
    body();
    memory.fresh = {};
  }
  /// On the way back row `i` of a table follows the next one, whose flags say
  /// whether it repeats this one.
  void following(Value ints, Value i) {
    if (unroll) // a card's registers are for the states
      return;
    Value last = m.isub(b.create<memref::DimOp>(loc, ints, 0), m.index(1));
    latest = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::uge, i, last);
    after = table(ints, b.create<arith::MinUIOp>(loc, m.iadd(i, m.index(1)), last), 0);
    m.memory = &memory;
  }
  /// What the tape does not see: tables filled in a loop, on the way back only
  /// where the interval is not that of the pulse after.
  template <typename F> void aside(F &&body) {
    Tape *tape = std::exchange(m.tape, nullptr);
    tape ? when(renewed, body) : body();
    m.tape = tape;
  }
  /// A column of a row of the pulses' or samples' numbers, on the tape the same
  /// value for all who ask.
  Value column(Value t, Value i, int64_t j) {
    if (!m.tape)
      return m.splat(table(t, i, j));
    Value &v = columns[j];
    return v ? v : v = m.splat(table(t, i, j));
  }
  template <typename F> void loop(Value from, Value to, F &&body) {
    auto nest = b.create<scf::ForOp>(loc, from, to, m.index(1));
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(nest.getBody());
    body(nest.getInductionVar());
  }

  /// body(k) for the orders `from` to `to`, upwards or down.  In registers every
  /// order is named by a constant.
  template <typename F> void walk(Value from, Value to, F &&body, bool down = false) {
    if (!unroll || looped)
      return loop(from, to, [&](Value k) {
        body(down ? m.isub(m.isub(m.iadd(from, to), m.index(1)), k) : k);
      });
    for (int64_t n = 0; n < row(); ++n) {
      Value k = m.index(down ? row() - 1 - n : n);
      when(b.create<arith::AndIOp>(loc, b.create<arith::CmpIOp>(
                                            loc, arith::CmpIPredicate::uge, k, from),
                                   m.less(k, to)),
           [&] { body(k); });
    }
  }

  /// read(k + by), or zero past the ghosts.
  template <typename F> Value within(Value k, int64_t by, F &&read) {
    Value from = m.iadd(k, m.index(by));
    if (auto n = getConstantIntValue(k))
      return *n + by < row() ? read(from) : m.cst(0.0);
    return read(from);
  }

  // -- tissue maps and outputs ----------------------------------------------
  Value gather(Value map, ArrayRef<Value> leading = {});
  Value given(Value map, ArrayRef<Value> leading);
  void write(Value out, SmallVector<Value> row, Value re, Value im);

  /// Minus the derivative of a rate in 1/s by its time in ms.
  Value slope(Value rate) { return m.mul(m.mul(rate, rate), m.cst(1e-3)); }

  // -- physics --------------------------------------------------------------
  struct Pulse {
    Value e1, e2, recovery, d1, d2; // relaxation and its derivatives
    Value c, s, sh, hs, flip;       // rotation; flip for the B1 derivative
    Value frameC, frameS;           // change of the pulse phase
    Value lapse;                    // 2 pi times the precession time
    Value inverted;                 // derivative of c by the efficiency
    Value dt;
    Value sway;                     // 2 pi times the interval's first moment
    Value windC, windS, wind;       // turn of the order by its flow; 2 pi l a
    Value washed;                   // derivative of log e1 and log e2 by the flow
  };
  using Triple = std::array<Value, 3>;
  using Pair = std::pair<Value, Value>;
  /// What an interval does to a group of pools: see `pools` of mri.epg.
  int longitudinal() const { return pools + semisolid; }
  int width() const {
    return longitudinal() * (longitudinal() + 1) + 2 * pools * pools + dipolar;
  }
  int derivative(int part) const { // of the operators; 0 is none
    int64_t of = part > 0 ? wrt[part - 1] : 0;
    return of >= POOLS && of < VELOCITY ? of - POOLS + 1 : 0;
  }
  int64_t restsAt(int pool, int64_t block = 0) const {
    return block * width() + longitudinal() * longitudinal() + pool;
  }
  Value operators(Value row, Value entry);
  Value operators(Value row, int64_t entry) { return operators(row, m.index(entry)); }
  int64_t blocks() const { // of operators: their values, then derivatives
    int64_t n = 1;
    for (int t = 1; t < parts; ++t)
      n += derivative(t) > 0;
    return n;
  }
  void saturate(Value power, Value angle, Value flip, ArrayRef<Value> lines,
                ArrayRef<Value> slopes);
  template <class F> void closedForms(F &&body);
  void formOperators(Value seconds);
  void formSampled(Value seconds);
  void formShares();
  template <class F> void growing(Value dt, F &&entry, bool across = false);
  void exchange(SmallVectorImpl<Triple> &x, SmallVectorImpl<Value> &z, bool zeroth);
  void orders(const Pulse &q, bool frame, bool zeroth, SmallVectorImpl<Triple> &x,
              SmallVectorImpl<Value> &z, Value order);
  void step(Pulse q, bool frame, bool zeroth, SmallVectorImpl<Triple> &x,
            Value order, ArrayRef<Value> rest = {});
  void along(const Pulse &q, bool zeroth, SmallVectorImpl<Value> &z, Value order,
             ArrayRef<Value> rest);
  template <size_t N>
  void windings(const Pulse &q, SmallVectorImpl<std::array<Value, N>> &x);
  /// cos and sin of 2 pi (b0 t + velocity moment), whole turns taken off first.
  void rotateShaped(const Pulse &q, ArrayRef<Triple> before,
                    SmallVectorImpl<Triple> &x);
  void readShape(Value i, Value flags);
  void keepPair(ArrayRef<Value> v, ArrayRef<Value> d, Value across, Value along);
  std::pair<Value, Value> precession(Value t, Value moment = {}) {
    Value turns = m.mul(b0, t);
    return turned(velocity ? m.mad(velocity, moment, turns) : turns);
  }
  std::pair<Value, Value> turned(Value turns) {
    Value half = m.select(
        b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OLT, turns, m.cst(0.0)),
        m.cst(-0.5), m.cst(0.5));
    Value whole = b.create<arith::SIToFPOp>(
        loc, m.number(),
        b.create<arith::FPToSIOp>(loc, m.integer(), m.add(turns, half)));
    auto [sine, cosine] = m.sincos(m.mul(m.sub(turns, whole), m.cst(TWO_PI)));
    return {cosine, sine};
  }
  /// What flow does to order `k`, from the table of `winding`.
  void wound(Pulse &q, Value k) {
    Value at = m.imul(k, m.index(2));
    q.windC = b.create<memref::LoadOp>(loc, winding, ValueRange{at});
    q.windS = b.create<memref::LoadOp>(loc, winding, ValueRange{m.iadd(at, m.index(1))});
    q.wind = m.mul(q.wind, asNumber(k));
  }
  /// The part of a voxel's spins that stay while it moves `share` of its size
  /// per unit of velocity, and the derivative of its logarithm by the velocity.
  /// What flows in is at rest (BlochSim's `_washout`).
  Pair staying(Value share) {
    Value one = m.cst(1.0), zero = m.cst(0.0);
    auto below = [&](Value x, Value y) -> Value {
      return b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OLT, x, y);
    };
    Value lost = m.mul(m.magnitude(velocity), share), some = below(lost, one);
    Value stays = m.select(some, m.sub(one, lost), zero);
    if (!by(VELOCITY))
      return {stays, zero};
    Value slope = m.select(below(zero, velocity), m.neg(share), zero);
    slope = m.select(below(velocity, zero), share, slope); // none at rest
    Value safe = m.select(some, stays, one);
    return {stays, m.div(m.select(some, slope, zero), safe)};
  }
  bool by(int64_t property) const { return llvm::is_contained(wrt, property); }
  void pulseOnCPU(const Pulse &q, Value flags, Value shifts, Value count);
  void pulseOnStack(const Pulse &q, Value flags, Value shifts, Value count);
  void pulseOnGPU(const Pulse &q, Value flags, Value shifts);
  void pulseSpread(const Pulse &q, Value flags, Value shifts);
  Pulse arrive(Value i, Value flags);
  Pulse atOrder(const Pulse &q, Value k, Value &l);
  void ghosts(Value to);
  void play(Value i, const Pulse &q, Value flags);
  void sample(Value j);
  void lapsed(Value j);
  SmallVector<Value> heard(Value j);
  Pair factor(Value j, Value r);
  SmallVector<Pair> contributions(Value j, ArrayRef<Value> held, Pair f);
  /// Where the states carry the field, the lapse is not the unrefocused time.
  Value unrefocused(Value j) {
    return m.magnitude(column(op.getSampleTimes(), j, velocity ? 4 : 1));
  }
  template <class F> void record(Value j, F &&contributions);
  void leave(Value row, ArrayRef<Pair> v);
  void gather(Value row, ArrayRef<Pair> v);
  void leaveGathered();
  void repeated();
  void back();
  void shift(Value flags, Value shifts, Value held, Value count);
  void shiftBack(Value flags, Value shifts, Value held);
  template <class F> void eachShift(Value shifts, F &&body);
  Value atSide(Value of);
  void keep(Value slot, Value held);
  void fetch(Value slot, Value held);
  Value kept(Value slot, int comp, Value k);
  void unshift(Value slot, Value held);
  void backPulse(Value i, Value flags, Value count, Value held);
  void backSample(Value j);
  void total(Value entry, Value v);
  Pair cotangent(Value out, SmallVector<Value> row);
  void toTissue(const Cotangents &back);
  void give(Value map, ArrayRef<Value> leading, Value v);
  void giveReads(const Cotangents &back);
  Value inside();
  void compare(Value row, SmallVector<Pair> v);
  void finishPart(Value part, Value all);

  OpBuilder &b;
  EPGOp op;
  Location loc;
  bool unroll;
  Value voxels;
  SmallVector<int64_t> wrt;
  int sets, parts, pools;
  bool semisolid, dipolar;
  int banks, comps;
  int64_t spread;
  bool looped;
  Math m;
  bool tabled;        // damping and turns of every order lie in a table
  Value thread;       // of a spread voxel, on a card
  Value place, first; // spread: the thread's number, and 1 in the zeroth, else 0
  Value mine;         // spread: whether this thread writes the voxel's results
  Value position, positions; // across the slice, where their mean is taken

  Value voxel, state, stride, side, lower;
  Value rate1, rate2, b1;
  Value b0, efficiency, rate3, diffusion, velocity;
  Value relax, turn, decay; // cells: { e1, e2, recovery, d1, d2 }, ...
  Value shaped; // cells: the rotation of a shaped pulse, then its derivative
  Value spin, lapse;        // cos and sin of the precession; of a sample
  Value damp;               // CPU: { longitudinal, transverse } per order
                            // GPU: { exp(-b), exp(-2 b), exp(-b / 3) }
  Value winding;            // GPU: { cos, sin } of one order; else of each
  Value mix, mixed; // cells: operators of the interval; of a sample, summed
  Value rests;      // cells: what every pool holds at rest, by block
  Value absorb;     // cells: what the semisolid pool keeps, by B1, by B0; with
                    // dipolar order each the entries 00, 01 and 11 of a matrix
  // On the way back.
  // Cells, while on the tape, in the order they were written: `either` goes through
  // them, and two builds of one form must give the same code.
  llvm::MapVector<std::pair<Value, int64_t>, Value> written;
  DenseMap<int64_t, Value> columns;                   // of the row on the tape
  struct Read {
    Value v, map;
    SmallVector<Value, 2> at;
  };
  SmallVector<Read> reads; // of maps that have a gradient, on the tape
  Value rates;                // cells: of the pools' exchange and relaxation
  Math::Memory memory;
  Value latest, after; // see `following`
  Value renewed;                                      // see `aside`
  Value damps, winds;       // minus D dt; the turn of the first order
  bool warp = false;        // see `addTo`
  Value ahead, aheadSide;   // cotangents, laid out as `state` and `side`
  SmallVector<Value> recorded; // of a sample: the zeroth order's states,
  SmallVector<Pair> seen;      // and what they give
  Value group, room;           // see `addTo`
  Value bySums;                // cells: the voxels' gradient by the tissue,
  Value gains;                 // and by what the orders share
  static constexpr int64_t SHARED = 512;
  // Of a train that repeats, see `repeated`.
  bool recovers = true; // or a part of the magnetization that only decays
  Value gathered;       // cells: samples of one output so far
  Value output;         // which that is
  Value sums;               // coefficients on the temporal basis
  Value rows;               // how many of them
  Value products;           // of a fit: see `compare`
};

/// `gather` of what the kernel gives a gradient by.
Value Emitter::given(Value map, ArrayRef<Value> leading) {
  Value v = map == op.getExchange() ? operators(leading[0], leading[1])
                                    : gather(map, leading);
  if (m.tape)
    reads.push_back({v, map, SmallVector<Value, 2>(leading)});
  return v;
}

Value Emitter::gather(Value map, ArrayRef<Value> leading) {
  SmallVector<Value> at(leading.begin(), leading.end());
  at.push_back(voxel);
  if (m.lanes == 1 || spread)
    return m.splat(b.create<memref::LoadOp>(loc, map, at));
  // Lanes past the last voxel repeat it; they are not written back.
  Value last = m.isub(voxels, m.index(1));
  Value v = m.cst(0.0);
  for (int64_t lane = 0; lane < m.lanes; ++lane) {
    at.back() = b.create<arith::MinSIOp>(loc, m.iadd(voxel, m.index(lane)), last);
    v = b.create<vector::InsertOp>(
        loc, b.create<memref::LoadOp>(loc, map, at).getResult(), v,
        ArrayRef<int64_t>{lane});
  }
  return v;
}

void Emitter::write(Value out, SmallVector<Value> row, Value re, Value im) {
  Value at = m.imul(voxel, m.index(2));
  row.push_back(at);
  auto put = [&](Value v) {
    if (!positions) {
      b.create<memref::StoreOp>(loc, v, out, row);
      return;
    }
    // Other threads add the voxel's other positions.
    Value each = b.create<arith::DivFOp>(
        loc, v, b.create<arith::SIToFPOp>(
                    loc, m.real,
                    b.create<arith::IndexCastOp>(loc, b.getI32Type(), positions)));
    b.create<memref::AtomicRMWOp>(loc, arith::AtomicRMWKind::addf, each, out, row);
  };
  if (spread && !thread) {
    re = b.create<vector::ExtractOp>(loc, re, 0);
    im = b.create<vector::ExtractOp>(loc, im, 0);
  }
  if (thread) {
    when(mine, [&] {
      put(re);
      row.back() = m.iadd(at, m.index(1));
      put(im);
    });
    return;
  }
  if (m.lanes == 1 || spread) {
    put(re);
    row.back() = m.iadd(at, m.index(1));
    put(im);
    return;
  }
  SmallVector<int64_t> interleave;
  for (int64_t lane = 0; lane < m.lanes; ++lane) {
    interleave.push_back(lane);
    interleave.push_back(lane + m.lanes);
  }
  Value both = b.create<vector::ShuffleOp>(loc, re, im, interleave);
  Value left = m.isub(voxels, voxel);
  Value full = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge, left,
                                       m.index(m.lanes));
  auto branch = b.create<scf::IfOp>(loc, full, /*withElse=*/true);
  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(branch.thenBlock());
  b.create<vector::StoreOp>(loc, both, out, row);
  b.setInsertionPointToStart(branch.elseBlock());
  Value mask = b.create<vector::CreateMaskOp>(
      loc, VectorType::get({2 * m.lanes}, b.getI1Type()),
      ValueRange{m.imul(left, m.index(2))});
  b.create<vector::MaskedStoreOp>(loc, out, row, mask, both);
}

/// The turn that flow gives an order: F+ = c + i a, F- likewise and Z = a - i c,
/// all times one phase.
template <size_t N>
void Emitter::windings(const Pulse &q, SmallVectorImpl<std::array<Value, N>> &x) {
  for (int t = 0; t < parts; ++t)
    for (size_t which = 0; which < N; ++which) {
      Value a = x[t][which], c = x[parts + t][which];
      x[t][which] = m.mad(a, q.windC, m.mul(c, q.windS));
      x[parts + t][which] = m.sub(m.mul(c, q.windC), m.mul(a, q.windS));
      if (t > 0 && wrt[t - 1] == VELOCITY) {
        x[t][which] = m.mad(q.wind, x[parts][which], x[t][which]);
        x[parts + t][which] = m.sub(x[parts + t][which], m.mul(q.wind, x[0][which]));
      }
    }
}

/// Turn and relax the longitudinal states `z` of one order and pool, per set
/// and part.  It holds `rest` when at rest, per part, or one.
void Emitter::along(const Pulse &q, bool zeroth, SmallVectorImpl<Value> &z,
                    Value order, ArrayRef<Value> rest) {
  if (velocity) {
    SmallVector<std::array<Value, 1>> x;
    for (Value v : z)
      x.push_back({v});
    windings(q, x);
    for (auto [v, turned] : llvm::zip(z, x))
      v = turned[0];
  }
  for (int set = 0; set < sets; ++set) {
    Value *y = &z[set * parts];
    bool recovers = zeroth && set == 0;
    auto away = [&]() -> Value { // from rest
      return recovers ? m.sub(y[0], resting(rest.empty() ? m.cst(1.0) : rest[0]))
                      : y[0];
    };
    // Tangents first: they need the state before it moves on.
    for (int t = 1; t < parts; ++t) {
      int64_t by = wrt[t - 1];
      y[t] = m.mul(y[t], q.e1);
      if (by == T1) // d/dT1 of z e1 + (1 - e1)
        y[t] = m.mad(away(), q.d1, y[t]);
      else if (by == DIFFUSION && (!zeroth || spread)) // minus dt l^2
        y[t] = m.sub(y[t], m.mul(m.mul(m.mul(q.dt, m.mul(order, order)), q.e1), y[0]));
      else if (by == VELOCITY)
        y[t] = m.mad(m.mul(q.washed, q.e1), away(), y[t]);
      if (recovers && !rest.empty() && rest[t])
        y[t] = m.mad(resting(q.recovery), rest[t], y[t]);
    }
    if (!recovers)
      y[0] = m.mul(y[0], q.e1);
    else
      y[0] = m.mad(y[0], q.e1,
                   resting(rest.empty() ? q.recovery : m.mul(q.recovery, rest[0])));
  }
}

/// Relax and rotate one order.  `x` holds (p, m, z) per set and part, in
/// component order, and is replaced.
void Emitter::step(Pulse q, bool frame, bool zeroth, SmallVectorImpl<Triple> &x,
                   Value order, ArrayRef<Value> rest) {
  Value weight; // minus the derivative by diffusion: dt (l^2 + l + 1/3)
  if (diffusion && by(DIFFUSION))
    weight = m.mul(q.dt, m.add(m.mad(order, order, order), m.cst(1.0 / 3.0)));
  SmallVector<Value> z;
  for (const Triple &v : x)
    z.push_back(v[Z]);
  along(q, zeroth, z, order, rest);
  if (velocity) {
    SmallVector<std::array<Value, 2>> across;
    for (const Triple &v : x)
      across.push_back({v[P], v[M]});
    windings(q, across);
    for (auto [v, turned] : llvm::zip(x, across))
      v[P] = turned[P], v[M] = turned[M];
  }
  if (frame) {
    // Set 0 lies across the pulse's axis, set 1 along it: F+ = b + i a and
    // F- = b' + i a' in the frame of the pulse.  A new phase turns the frame.
    for (int t = 0; t < parts; ++t) {
      Triple &a = x[t], &c = x[parts + t];
      Value ap = m.sub(m.mul(a[P], q.frameC), m.mul(c[P], q.frameS));
      Value bp = m.mad(c[P], q.frameC, m.mul(a[P], q.frameS));
      Value am = m.mad(a[M], q.frameC, m.mul(c[M], q.frameS));
      Value bm = m.sub(m.mul(c[M], q.frameC), m.mul(a[M], q.frameS));
      a[P] = ap, a[M] = am, c[P] = bp, c[M] = bm;
    }
    for (int t = 1; t < parts; ++t) {
      if (wrt[t - 1] != B0 && wrt[t - 1] != VELOCITY)
        continue;
      Value weight = wrt[t - 1] == B0 ? q.lapse : q.sway;
      // The derivative of a turn is the turned state a quarter turn on.
      Triple &a = x[t], &c = x[parts + t], &a0 = x[0], &c0 = x[parts];
      a[P] = m.sub(a[P], m.mul(weight, c0[P]));
      c[P] = m.mad(weight, a0[P], c[P]);
      a[M] = m.mad(weight, c0[M], a[M]);
      c[M] = m.sub(c[M], m.mul(weight, a0[M]));
    }
  }
  SmallVector<Triple> relaxed;
  for (int set = 0; set < sets; ++set) {
    Triple *y = &x[set * parts];
    for (int which : {P, M}) {
      for (int t = 1; t < parts; ++t) { // before the state itself
        int64_t by = wrt[t - 1];
        y[t][which] = m.mul(y[t][which], q.e2);
        if (by == T2)
          y[t][which] = m.mad(y[0][which], q.d2, y[t][which]);
        else if (by == DIFFUSION)
          y[t][which] = m.sub(y[t][which], m.mul(m.mul(weight, q.e2), y[0][which]));
        else if (by == VELOCITY)
          y[t][which] = m.mad(m.mul(q.washed, q.e2), y[0][which], y[t][which]);
      }
      y[0][which] = m.mul(y[0][which], q.e2);
    }
    for (int t = 0; t < parts; ++t)
      y[t][Z] = z[set * parts + t];

    Triple before = y[0];
    if (shaped) {
      relaxed.push_back(before);
      continue;
    }
    for (int t = 0; t < parts; ++t) {
      Value d = m.sub(y[t][P], y[t][M]);
      Value u = m.mad(q.sh, d, m.mul(q.s, y[t][Z]));
      Value z = m.mad(q.c, y[t][Z], m.mul(q.hs, d));
      if (t > 0 && wrt[t - 1] == B1) {
        // The derivative of the rotation by its angle, on the state it turned.
        Value d0 = m.sub(before[P], before[M]);
        Value du = m.mad(q.hs, d0, m.mul(q.c, before[Z]));
        Value dz = m.sub(m.mul(m.mul(q.c, m.cst(0.5)), d0), m.mul(q.s, before[Z]));
        u = m.mad(du, q.flip, u);
        z = m.mad(dz, q.flip, z);
      } else if (t > 0 && wrt[t - 1] == INVERSION) {
        z = m.mad(q.inverted, before[Z], z);
      }
      y[t][P] = m.sub(y[t][P], u);
      y[t][M] = m.add(y[t][M], u);
      y[t][Z] = z;
    }
  }
  if (shaped)
    rotateShaped(q, relaxed, x);
}

// The rotation a pair (a, b) names, kept as the nine numbers that differ
// between voxels: a^2, b^2, a b, conj(a) b and |a|^2 - |b|^2.
enum { AA = 0, BB = 2, AB = 4, CROSS = 6, KEEP = 8, SHAPED = 9 };

/// The pair's rotation of one order, with F+ = x1 + i x0 in both transverse
/// components and Z = x0 - i x1 over the two real sets.
void Emitter::rotateShaped(const Pulse &q, ArrayRef<Triple> before,
                           SmallVectorImpl<Triple> &x) {
  auto times = [&](Pair u, Pair v) -> Pair {
    return {m.sub(m.mul(u.first, v.first), m.mul(u.second, v.second)),
            m.mad(u.first, v.second, m.mul(u.second, v.first))};
  };
  auto plus = [&](Pair u, Pair v) -> Pair {
    return {m.add(u.first, v.first), m.add(u.second, v.second)};
  };
  auto minus = [&](Pair u, Pair v) -> Pair {
    return {m.sub(u.first, v.first), m.sub(u.second, v.second)};
  };
  auto conj = [&](Pair u) -> Pair { return {u.first, m.neg(u.second)}; };
  auto turned = [&](const Triple &imag, const Triple &real, int64_t from) {
    auto entry = [&](int64_t at) -> Pair {
      return {get(shaped, from + at), get(shaped, from + at + 1)};
    };
    Pair p{real[P], imag[P]}, n{real[M], imag[M]}, z{imag[Z], m.neg(real[Z])};
    Pair aa = entry(AA), bb = entry(BB), ab = entry(AB), cross = entry(CROSS);
    Value keep = get(shaped, from + KEEP);
    Pair twice{m.add(z.first, z.first), m.add(z.second, z.second)};
    Pair np = minus(minus(times(conj(aa), p), times(conj(bb), n)), times(conj(ab), twice));
    Pair nm = minus(minus(times(aa, n), times(bb, p)), times(ab, twice));
    Pair nz = plus(times(cross, p), times(conj(cross), n));
    nz = {m.mad(keep, z.first, nz.first), m.mad(keep, z.second, nz.second)};
    return std::pair<Triple, Triple>{{np.second, nm.second, nz.first},
                                     {np.first, nm.first, m.neg(nz.second)}};
  };
  for (int t = 0; t < parts; ++t) {
    auto [a, c] = turned(x[t], x[parts + t], 0);
    if (t > 0 && wrt[t - 1] == B1) {
      auto [da, dc] = turned(before[0], before[1], SHAPED);
      for (int which : {P, M, Z}) {
        a[which] = m.add(a[which], da[which]);
        c[which] = m.add(c[which], dc[which]);
      }
    } else if (t > 0 && wrt[t - 1] == INVERSION) {
      a[Z] = m.mad(q.inverted, before[0][Z], a[Z]);
      c[Z] = m.mad(q.inverted, before[1][Z], c[Z]);
    }
    x[t] = a, x[parts + t] = c;
  }
}

/// Keeps what the pair `v` = (a, b), at a phase of zero, does to an order for a pulse
/// whose phase has the cos `across` and the sin `along`, and the same by its angle.
void Emitter::keepPair(ArrayRef<Value> v, ArrayRef<Value> d, Value across, Value along) {
  auto times = [&](Pair u, Pair w) -> Pair {
    return {m.sub(m.mul(u.first, w.first), m.mul(u.second, w.second)),
            m.mad(u.first, w.second, m.mul(u.second, w.first))};
  };
  Pair phase{across, m.neg(along)};
  Pair a{v[0], v[1]}, da{d[0], d[1]};
  Pair s = times({v[2], v[3]}, phase), ds = times({d[2], d[3]}, phase);
  auto put = [&](int64_t at, Pair x) { set(shaped, x.first, at), set(shaped, x.second, at + 1); };
  auto conj = [&](Pair x) -> Pair { return {x.first, m.neg(x.second)}; };
  auto twice = [&](Pair x) -> Pair { return {m.add(x.first, x.first), m.add(x.second, x.second)}; };
  auto sum = [&](Pair x, Pair y) -> Pair {
    return {m.add(x.first, y.first), m.add(x.second, y.second)};
  };
  auto dot = [&](Pair x, Pair y) { return m.mad(x.first, y.first, m.mul(x.second, y.second)); };
  put(AA, times(a, a)), put(BB, times(s, s)), put(AB, times(a, s));
  put(CROSS, times(conj(a), s));
  set(shaped, m.sub(dot(a, a), dot(s, s)), KEEP);
  put(SHAPED + AA, twice(times(a, da))), put(SHAPED + BB, twice(times(s, ds)));
  put(SHAPED + AB, sum(times(da, s), times(a, ds)));
  put(SHAPED + CROSS, sum(times(conj(da), s), times(conj(a), ds)));
  Value slope = m.sub(dot(a, da), dot(s, ds));
  set(shaped, m.add(slope, slope), SHAPED + KEEP);
}

/// The rotation of pulse `i` at the voxel's flip, by cubic Hermite between
/// the knots of its shape's table.
void Emitter::readShape(Value i, Value flags) {
  Value table3 = op.getProfile();
  auto value = [&](int64_t j) { return column(op.getPulseValues(), i, j); };
  auto still = [&] {
    for (int64_t at = 0; at < 2 * SHAPED; ++at)
      set(shaped, m.cst(at == AA ? 1.0 : 0.0), at);
    Value inverts = flag(flags, INVERT), cosine = value(2);
    set(shaped, m.select(inverts, m.mul(cosine, efficiency), cosine), KEEP);
    set(turn, m.select(inverts, cosine, m.cst(0.0)), 3);
  };
  auto played = [&] {
    set(turn, m.cst(0.0), 3);
    Value shape = asIndex(table(op.getPulseInts(), i, 5));
    Value bins = b.create<memref::DimOp>(loc, table3, positions ? 2 : 1);
    Value perRadian = value(8), flip = value(1);
    Value across = value(5), along = value(6); // of the pulse's phase
    if (m.tape) // other rows, whose results are not taken, must stay finite
      perRadian = m.select(ordered(arith::CmpFPredicate::OLT, m.cst(0.0), perRadian),
                           perRadian, m.cst(1.0));
    Value row, array;
    if (op.getShims()) {
      row = m.imul(asIndex(table(op.getPulseInts(), i, mix ? 7 : 6)), m.index(3));
      array = flag(flags, ARRAY);
    }
    auto tabled = [&] {
      if (op.getShims()) { // the voxel's own drive (BlochSim's transmit rows)
        flip = m.mul(flip, given(op.getShims(), {row}));
        Value c = given(op.getShims(), {m.iadd(row, m.index(1))});
        Value s = given(op.getShims(), {m.iadd(row, m.index(2))});
        Value turned = m.sub(m.mul(across, c), m.mul(along, s));
        along = m.mad(along, c, m.mul(across, s));
        across = turned;
      }
      Value at = m.mul(m.mul(flip, b1), perRadian);
      Value last = asNumber(m.isub(bins, m.index(1)));
      auto below = [&](Value x, Value y) {
        return b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OLT, x, y).getResult();
      };
      // Past the grid the table is held, and has no slope.
      Value outside = below(last, at);
      at = m.select(outside, last, at);
      // In the capacity-zero CPU worker, send unordered places to zero
      // before fptosi, so NaN cannot produce a poison gather address.
      auto low = op.getCapacity() == 0 ? arith::CmpFPredicate::ULT
                                       : arith::CmpFPredicate::OLT;
      at = m.select(ordered(low, at, m.cst(0.0)), m.cst(0.0), at);
      Value knot = b.create<arith::FPToSIOp>(loc, m.integer(), at);
      Value top = b.create<arith::IndexCastOp>(loc, b.getI32Type(), m.isub(bins, m.index(2)));
      if (m.lanes > 1)
        top = b.create<vector::BroadcastOp>(loc, m.integer(), top);
      knot = m.select(m.less(top, knot), top, knot);
      Value u = m.sub(at, b.create<arith::SIToFPOp>(loc, m.number(), knot));
      Value u2 = m.mul(u, u), u3 = m.mul(u2, u);
      Value step = m.div(m.cst(1.0), perRadian);
      Value h01 = m.sub(m.mul(m.cst(3.0), u2), m.mul(m.cst(2.0), u3));
      Value h00 = m.sub(m.cst(1.0), h01);
      Value h11 = m.mul(m.sub(u3, u2), step);
      Value h10 = m.mul(m.add(m.sub(u3, m.add(u2, u2)), u), step);
      // By the flip angle.
      Value d01 = m.mul(m.mul(m.cst(6.0), m.sub(u, u2)), perRadian);
      Value d11 = m.sub(m.mul(m.cst(3.0), u2), m.add(u, u));
      Value d10 = m.add(m.sub(d11, m.add(u, u)), m.cst(1.0));
      Value zero = m.index(0);
      auto entry = [&](int64_t j) -> Value {
        if (m.lanes == 1) {
          SmallVector<Value> at{shape, m.iadd(asIndex(knot), m.index(j / 8)), m.index(j % 8)};
          if (positions)
            at.insert(at.begin(), position);
          return b.create<memref::LoadOp>(loc, table3, at);
        }
        Value offset = m.iadd(m.imul(knot, m.icst(8)), m.icst(int32_t(j)));
        Value mask = b.create<arith::ConstantOp>(
            loc, SplatElementsAttr::get(VectorType::get({m.lanes}, b.getI1Type()), true));
        SmallVector<Value> from{shape, zero, zero};
        if (positions)
          from.insert(from.begin(), position);
        return b.create<vector::GatherOp>(loc, cast<VectorType>(m.number()), table3,
                                          from, offset, mask,
                                          m.cst(0.0));
      };
      SmallVector<Value> v, d;
      for (int64_t c = 0; c < 4; ++c) {
        Value near = entry(c), slope = entry(4 + c), far = entry(8 + c), slope1 = entry(12 + c);
        v.push_back(m.mad(h00, near, m.mad(h10, slope, m.mad(h01, far, m.mul(h11, slope1)))));
        Value dv = m.mad(d01, m.sub(far, near), m.mad(d10, slope, m.mul(d11, slope1)));
        // Times the nominal flip: the derivative by B1.
        d.push_back(m.select(outside, m.cst(0.0), m.mul(dv, flip)));
      }
      keepPair(v, d, across, along);
    };
    if (!op.getShims())
      return tabled();
    // Or its rotation, where every channel played a waveform (its dynamic pairs).
    // Rows past the last are not read where it is none.
    either(array, [&, across = across, along = along] {
      SmallVector<Value> pair, still(4, m.cst(0.0));
      for (int64_t c = 0; c < 4; ++c) {
        Value at = m.iadd(row, m.index(c));
        if (m.tape)
          at = b.create<arith::SelectOp>(loc, array, at, row);
        pair.push_back(given(op.getShims(), {at}));
      }
      keepPair(pair, still, across, along);
    }, tabled);
  };
  either(flag(flags, FIXED), still, played);
}

/// An entry of the pools' operators for these voxels.
Value Emitter::operators(Value row, Value entry) {
  SmallVector<Value> at{row, entry, voxel};
  if (m.lanes == 1 || spread)
    return m.splat(b.create<memref::LoadOp>(loc, op.getExchange(), at));
  return b.create<vector::LoadOp>(loc, cast<VectorType>(m.number()),
                                  op.getExchange(), at);
}

/// Calls body(rates, number) with the pools' rates as formulas of the tissue in
/// `exchange`.  They are read where they are used: kept, they would take the
/// registers of the states.
template <class F> void Emitter::closedForms(F &&body) {
  mrlang::symbolic::Emitting scope(m);
  auto with = [&](auto kind, auto number) {
    using P = decltype(kind);
    using N = decltype(number);
    N tissue[P::PROPERTIES];
    for (int q = 0; q < P::PROPERTIES; ++q)
      tissue[q] = mrlang_pools::Parts<N>::make([&](int part) {
        return Symbol{operators(m.index(part), q)};
      });
    body(typename P::template Rates<N>(tissue), kind);
  };
  auto of = [&](auto kind) {
    if (blocks() == 1)
      with(kind, Symbol{});
    else
      with(kind, mrlang::Multi<2, Symbol>{});
  };
  if (dipolar)
    pools > 1 ? of(mrlang_pools::Pools<1, 2>{}) : of(mrlang_pools::Pools<0, 2>{});
  else if (semisolid)
    pools > 1 ? of(mrlang_pools::Pools<1, 1>{}) : of(mrlang_pools::Pools<0, 1>{});
  else
    of(mrlang_pools::Pools<1, 0>{});
}

// Which form three pools' exponential takes cannot be decided here: whoever
// asks for `formed` has made sure that the series holds.
template <class E, int n>
mrlang_pools::Matrix<E, n> exponential(const mrlang_pools::Matrix<E, n> &x) {
  if constexpr (n == 3)
    return mrlang_pools::by_series<24>(mrlang_pools::Centred<E>(x));
  else
    return mrlang_pools::exponential(x);
}

/// `mix` for an interval of this length.
void Emitter::formOperators(Value seconds) {
  closedForms([&](const auto &rates, auto kind) {
    using P = decltype(kind);
    using N = std::decay_t<decltype(rates.rest[0])>;
    constexpr int n = P::n, m_ = P::m;
    auto put = [&](int entry, const N &x) {
      mrlang_pools::Parts<N>::split(x, [&](int part, const Symbol &v) {
        set(mix, v.value(), part * width() + entry);
      });
    };
    const Symbol time{seconds};
    const auto e = ::exponential(mrlang_pools::lasting(rates.a, time));
    const auto f = ::exponential(mrlang_pools::lasting(rates.c, time));
    for (int i = 0; i < n; ++i) {
      N grown = rates.rest[i];
      for (int j = 0; j < n; ++j) {
        put(i * n + j, e.at[i][j]);
        grown = grown - e.at[i][j] * rates.rest[j];
      }
      put(n * n + i, grown);
    }
    for (int i = 0; i < m_ * m_; ++i) {
      put(n * n + n + 2 * i, f.at[i / m_][i % m_].re);
      put(n * n + n + 2 * i + 1, f.at[i / m_][i % m_].im);
    }
    if constexpr (P::DIPOLAR)
      put(P::ENTRIES - 1, exact_exp(rates.dipolar * time));
  });
}

/// Notes on the tape how the operators of an interval grow with its length `dt`:
/// they are the exponentials of the rates in the last row of `exchange`, and
/// their derivatives those of a product.  `across`: only the operators on the
/// transverse states are there.
template <class F> void Emitter::growing(Value dt, F &&entry, bool across) {
  const int64_t n = longitudinal(), from = n * (n + 1), w = width();
  for (int64_t block = 0; block < blocks(); ++block) {
    // Of a derivative: its rates times the operators, and the rates times its own.
    SmallVector<std::pair<int64_t, int64_t>> terms{{block * w, 0}};
    if (block)
      terms.push_back({0, block * w});
    auto put = [&](int64_t at, Value slope) {
      m.note(entry(block * w + at), {{dt, Tape::TIMES, slope}});
    };
    auto rate = [&](int64_t at) { return get(rates, at); };
    for (int64_t i = 0; !across && i < n; ++i)
      for (int64_t j = 0; j <= n; ++j) { // the last: what grows back
        Value sum;
        for (auto [r, e] : terms)
          for (int64_t k = 0; k < n; ++k) {
            Value x = j < n ? entry(e + k * n + j)
                            : m.sub(entry(e + n * n + k), rate(e + n * n + k));
            sum = sum ? m.mad(rate(r + i * n + k), x, sum) : m.mul(rate(r + i * n + k), x);
          }
        put(j < n ? i * n + j : n * n + i, sum);
      }
    for (int64_t i = 0; i < pools; ++i)
      for (int64_t j = 0; j < pools; ++j) {
        Value re, im;
        for (auto [r, e] : terms)
          for (int64_t k = 0; k < pools; ++k) {
            const int64_t f = r + from + 2 * (i * pools + k), c = e + from + 2 * (k * pools + j);
            Value rr = rate(f), ri = rate(f + 1), cr = entry(c), ci = entry(c + 1);
            Value sr = m.sub(m.mul(rr, cr), m.mul(ri, ci)), si = m.mad(rr, ci, m.mul(ri, cr));
            re = re ? m.add(re, sr) : sr, im = im ? m.add(im, si) : si;
          }
        put(from + 2 * (i * pools + j), re), put(from + 2 * (i * pools + j) + 1, im);
      }
    if (dipolar && !across) {
      Value sum;
      for (auto [r, e] : terms) {
        Value each = m.mul(rate(r + w - 1), entry(e + w - 1));
        sum = sum ? m.add(sum, each) : each;
      }
      put(w - 1, sum);
    }
  }
}

/// What the pools hold at rest, where `mix` has what grows back.
void Emitter::formShares() {
  closedForms([&](const auto &rates, auto kind) {
    using N = std::decay_t<decltype(rates.rest[0])>;
    constexpr int n = decltype(kind)::n;
    for (int i = 0; i < n; ++i)
      mrlang_pools::Parts<N>::split(rates.rest[i], [&](int part, const Symbol &v) {
        set(mix, v.value(), part * width() + n * n + i);
      });
  });
}

/// `mixed` for a sample this long after its pulse.
void Emitter::formSampled(Value seconds) {
  closedForms([&](const auto &rates, auto kind) {
    using P = decltype(kind);
    using N = std::decay_t<decltype(rates.rest[0])>;
    constexpr int m_ = P::m;
    const auto f = ::exponential(mrlang_pools::lasting(rates.c, Symbol{seconds}));
    for (int j = 0; j < m_; ++j) {
      mrlang::Complex<N> sum = f.at[0][j];
      for (int i = 1; i < m_; ++i)
        sum = sum + f.at[i][j];
      for (int which = 0; which < 2; ++which)
        mrlang_pools::Parts<N>::split(
            which ? sum.im : sum.re, [&](int part, const Symbol &v) {
              set(mixed, v.value(), (part * pools + j) * 2 + which);
            });
    }
  });
}

/// Relaxation and exchange of one order, `x` as in `step` for every pool and
/// `z` the semisolid one per set and part, then its dipolar order.
void Emitter::exchange(SmallVectorImpl<Triple> &x, SmallVectorImpl<Value> &z,
                       bool zeroth) {
  int n = longitudinal(), w = width();
  // Tangents first: they need the state before it decays.
  for (int set = 0; dipolar && set < sets; ++set)
    for (int t = parts - 1; t >= 0; --t) {
      Value *y = &z[(sets + set) * parts];
      Value v = m.mul(y[t], get(mix, w - 1));
      if (int block = derivative(t))
        v = m.mad(y[0], get(mix, block * w + w - 1), v);
      y[t] = v;
    }
  SmallVector<Triple> x0(x.begin(), x.end());
  SmallVector<Value> z0(z.begin(), z.end());
  auto along = [&](int pool, int set, int t) {
    return pool < pools ? x0[(pool * sets + set) * parts + t][Z]
                        : z0[set * parts + t];
  };
  auto plus = [&](Value sum, Value factor, Value v) {
    return sum ? m.mad(factor, v, sum) : m.mul(factor, v);
  };
  for (int t = 0; t < parts; ++t) {
    // Of a derivative: the operator on it, and its own on the state.
    SmallVector<std::pair<int, int>> terms{{0, t}};
    if (int g = derivative(t))
      terms.push_back({g, 0});
    for (int pool = 0; pool < n; ++pool)
      for (int set = 0; set < sets; ++set) {
        Value sum;
        for (auto [block, from] : terms) {
          for (int other = 0; other < n; ++other)
            sum = plus(sum, get(mix, block * w + pool * n + other),
                       along(other, set, from));
          if (zeroth && set == 0 && (t == 0 || block > 0))
            sum = m.add(sum, resting(get(mix, block * w + n * n + pool)));
        }
        (pool < pools ? x[(pool * sets + set) * parts + t][Z]
                      : z[set * parts + t]) = sum;
      }
    // F+ = b + i a is multiplied by the operator, F- by its conjugate.
    for (int pool = 0; pool < pools; ++pool)
      for (int which : {P, M}) {
        Value re, im;
        for (auto [block, from] : terms)
          for (int other = 0; other < pools; ++other) {
            int64_t at = block * w + n * (n + 1) + 2 * (pool * pools + other);
            Value cr = get(mix, at), a = x0[other * sets * parts + from][which];
            im = plus(im, cr, a);
            if (sets == 1)
              continue;
            Value ci = get(mix, at + 1);
            if (which == M)
              ci = m.neg(ci);
            Value c = x0[(other * sets + 1) * parts + from][which];
            re = m.sub(plus(re, cr, c), m.mul(ci, a));
            im = m.mad(ci, c, im);
          }
        x[pool * sets * parts + t][which] = im;
        if (sets == 2)
          x[(pool * sets + 1) * parts + t][which] = re;
      }
  }
}

/// `step` for every pool of an order.
void Emitter::orders(const Pulse &q, bool frame, bool zeroth,
                     SmallVectorImpl<Triple> &x, SmallVectorImpl<Value> &z,
                     Value order) {
  if (!mix)
    return step(q, frame, zeroth, x, order);
  exchange(x, z, zeroth);
  // What flows in brings every pool at rest.
  bool inflow = zeroth && velocity;
  auto rest = [&](int pool) {
    SmallVector<Value> out;
    for (int t = 0; inflow && t < parts; ++t)
      out.push_back(t == 0 || derivative(t)
                        ? get(rests, derivative(t) * longitudinal() + pool)
                        : Value());
    return out;
  };
  int each = sets * parts;
  for (int pool = 0; pool < pools; ++pool) {
    SmallVector<Triple> one(x.begin() + pool * each, x.begin() + (pool + 1) * each);
    step(q, frame, inflow, one, order, rest(pool));
    llvm::copy(one, x.begin() + pool * each);
  }
  if (!semisolid)
    return;
  if (velocity || diffusion) {
    const int half = sets * parts;
    SmallVector<Value> held(z.begin(), z.begin() + half), order2(z.begin() + half, z.end());
    along(q, inflow, held, order, rest(pools));
    if (dipolar) // of which there is none at rest
      along(q, false, order2, order, {});
    z = held, z.append(order2);
  }
  if (dipolar) {
    for (int set = 0; set < sets; ++set) {
      const int one = set * parts, two = (sets + set) * parts;
      auto turned = [&](int t, int from) -> Pair { // by a symmetric matrix
        Value a = get(absorb, from), c = get(absorb, from + 1), d = get(absorb, from + 2);
        return {m.mad(a, z[one + t], m.mul(c, z[two + t])),
                m.mad(c, z[one + t], m.mul(d, z[two + t]))};
      };
      for (int t = parts - 1; t >= 0; --t) {
        auto [v, u] = turned(t, 0);
        if (t > 0 && (wrt[t - 1] == B1 || wrt[t - 1] == B0)) {
          auto [dv, du] = turned(0, wrt[t - 1] == B1 ? 3 : 6);
          v = m.add(v, dv), u = m.add(u, du);
        }
        z[one + t] = v, z[two + t] = u;
      }
    }
    return;
  }
  Value kept = get(absorb, 0);
  for (int set = 0; set < sets; ++set)
    for (int t = parts - 1; t >= 0; --t) {
      Value v = m.mul(z[set * parts + t], kept);
      if (t > 0 && (wrt[t - 1] == B1 || wrt[t - 1] == B0))
        v = m.mad(z[set * parts], get(absorb, wrt[t - 1] == B1 ? 1 : 2), v);
      z[set * parts + t] = v;
    }
}

/// The pulse as order `k` sees it, damped and turned by its own amount, and
/// `l`, the order as a number where that is needed.
Emitter::Pulse Emitter::atOrder(const Pulse &q, Value k, Value &l) {
  Pulse own = q;
  Value at = m.imul(k, m.index(2)), next = m.iadd(at, m.index(1));
  if (diffusion) {
    Value along = b.create<memref::LoadOp>(loc, damp, ValueRange{at});
    Value across = b.create<memref::LoadOp>(loc, damp, ValueRange{next});
    l = asNumber(k);
    if (m.tape) {
      Value square = m.mul(l, l);
      Value beside = m.add(m.add(square, l), m.cst(1.0 / 3.0));
      m.note(along, {{damps, Tape::TIMES, m.mul(square, along)}});
      m.note(across, {{damps, Tape::TIMES, m.mul(beside, across)}});
    }
    own.e1 = m.mul(q.e1, along), own.d1 = m.mul(q.d1, along);
    own.e2 = m.mul(q.e2, across), own.d2 = m.mul(q.d2, across);
  }
  if (velocity) {
    wound(own, k);
    if (m.tape) {
      Value order = asNumber(k);
      m.note(own.windC, {{winds, Tape::LESS, m.mul(order, own.windS)}});
      m.note(own.windS, {{winds, Tape::TIMES, m.mul(order, own.windC)}});
    }
  }
  return own;
}

/// What the ghost orders hold: the orders of m behind zero, as p sees them.
void Emitter::ghosts(Value to) {
  for (int set = 0; set < banks; ++set)
    for (int t = 0; t < parts; ++t)
      for (int64_t g = 1; g <= GHOSTS; ++g) {
        Value v = load(to, component(set, t, M), m.index(g));
        store(to, component(set, t, P), m.index(-g), set % sets == 0 ? m.neg(v) : v);
      }
}

/// One pass per pulse from one buffer to the other: read each order where
/// the dephasing since the last pulse moved it from, relax it, rotate it.
/// The ghost orders p[-1], p[-2] hold what crosses zero from m.
void Emitter::pulseOnCPU(const Pulse &q, Value flags, Value shifts, Value count) {
  Value zero = m.index(0), one = m.index(1);
  Value from = b.create<memref::LoadOp>(loc, side, ValueRange{zero});
  Value to = m.isub(one, from);
  when(flag(flags, SPOIL), [&] {
    Value end = m.iadd(count, m.index(GHOSTS));
    loop(m.index(-GHOSTS), end, [&](Value k) {
      for (int set = 0; set < banks; ++set)
        for (int t = 0; t < parts; ++t)
          for (int which : {P, M})
            store(from, component(set, t, which), k, m.cst(0.0));
    });
  });
  auto order = [&](Value k, bool frame, bool zeroth) {
    SmallVector<Triple> x;
    for (int set = 0; set < banks; ++set)
      for (int t = 0; t < parts; ++t)
        x.push_back({load(from, component(set, t, P), m.isub(k, shifts)),
                     load(from, component(set, t, M), m.iadd(k, shifts)),
                     load(from, component(set, t, Z), k)});
    SmallVector<Value> z;
    for (int i = banks * parts * 3; i < comps; ++i)
      z.push_back(load(from, i, k));
    // A shift of zero orders leaves p[0] itself; any other brings it from m
    // through the ghosts, so both cases are the one read above.
    Value l;
    Pulse own = atOrder(q, k, l);
    orders(own, frame, zeroth, x, z, l);
    for (int i = banks * parts * 3; i < comps; ++i)
      store(to, i, k, z[i - banks * parts * 3]);
    for (int set = 0; set < banks; ++set)
      for (int t = 0; t < parts; ++t)
        for (int which : {P, M, Z})
          store(to, component(set, t, which), k, x[set * parts + t][which]);
  };
  auto pass = [&](bool frame) {
    order(zero, frame, true);
    loop(one, count, [&](Value k) { order(k, frame, false); });
  };
  if (sets == 2 && ((mix && velocity) || op.getTotals())) {
    pass(true); // the turn is little beside the rest, and a second copy large
  } else if (sets == 2) {
    auto branch = b.create<scf::IfOp>(loc, flag(flags, NEW_PHASE), true);
    {
      OpBuilder::InsertionGuard guard(b);
      b.setInsertionPointToStart(branch.thenBlock());
      pass(true);
      b.setInsertionPointToStart(branch.elseBlock());
      pass(false);
    }
  } else {
    pass(false);
  }
  ghosts(to);
  b.create<memref::StoreOp>(loc, to, side, ValueRange{zero});
}

/// The same in place, for a GPU's stack: one walk up the orders that shifts and
/// turns them.  F- comes from orders not reached yet; F+ from the last two,
/// kept in registers before they are overwritten.
void Emitter::pulseOnStack(const Pulse &q, Value flags, Value shifts, Value count) {
  Value zero = m.index(0), one = m.index(1);
  auto each = [&](llvm::function_ref<void(int, int)> body) {
    for (int set = 0; set < banks; ++set)
      for (int t = 0; t < parts; ++t)
        body(set, t);
  };
  when(flag(flags, SPOIL), [&] {
    loop(zero, m.index(op.getCapacity()), [&](Value k) {
      each([&](int set, int t) {
        stack(component(set, t, P), k, m.cst(0.0));
        stack(component(set, t, M), k, m.cst(0.0));
      });
    });
  });
  auto is = [&](int64_t by) {
    return b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, shifts, m.index(by));
  };
  Value still = is(0), single = is(1);
  /// F+ one and two orders below, as they were before this pulse.
  auto below = [&](int set, int t, int64_t by) {
    return 2 * (set * parts + t) + by - 1;
  };
  auto shifted = [&](int set, int t, Value k, bool zeroth) -> Triple {
    Value p = stacked(component(set, t, P), k);
    Value minus = stacked(component(set, t, M), m.iadd(k, shifts));
    auto across = [&](Value v) { return set % sets == 0 ? m.neg(v) : v; };
    Value up, next;
    if (zeroth) { // what crosses zero comes from F-
      up = across(minus);
      next = across(stacked(component(set, t, M), one));
    } else {
      next = get(lower, below(set, t, 1));
      up = b.create<arith::SelectOp>(loc, single, next, get(lower, below(set, t, 2)));
    }
    Emitter::set(lower, next, below(set, t, 2));
    Emitter::set(lower, p, below(set, t, 1));
    return {b.create<arith::SelectOp>(loc, still, p, up), minus,
            stacked(component(set, t, Z), k)};
  };
  auto order = [&](Value k, bool frame, bool zeroth) {
    SmallVector<Triple> x;
    SmallVector<Value> z;
    each([&](int set, int t) { x.push_back(shifted(set, t, k, zeroth)); });
    for (int i = banks * parts * 3; i < comps; ++i)
      z.push_back(stacked(i, k));
    Value l;
    Pulse own = atOrder(q, k, l);
    orders(own, frame, zeroth, x, z, l);
    each([&](int set, int t) {
      for (int which : {P, M, Z})
        stack(component(set, t, which), k, x[set * parts + t][which]);
    });
    for (int i = banks * parts * 3; i < comps; ++i)
      stack(i, k, z[i - banks * parts * 3]);
  };
  auto pass = [&](bool frame) {
    order(zero, frame, true);
    loop(one, count, [&](Value k) { order(k, frame, false); });
  };
  if (sets == 1 || (mix && velocity) || op.getTotals()) // as on a CPU
    return pass(sets == 2);
  auto branch = b.create<scf::IfOp>(loc, flag(flags, NEW_PHASE), true);
  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(branch.thenBlock());
  pass(true);
  b.setInsertionPointToStart(branch.elseBlock());
  pass(false);
}

/// The same with a voxel's orders spread over threads: a shift is a pass of
/// states to the next thread.
void Emitter::pulseSpread(const Pulse &q, Value flags, Value shifts) {
  using arith::CmpFPredicate;
  int64_t n = slots();
  auto across = [&](llvm::function_ref<void(int, int)> body) {
    for (int set = 0; set < banks; ++set)
      for (int t = 0; t < parts; ++t)
        body(set, t);
  };
  when(flag(flags, SPOIL), [&] {
    across([&](int set, int t) {
      for (int which : {P, M})
        for (int64_t i = 0; i < n; ++i)
          store(component(set, t, which), i, m.cst(0.0));
    });
  });
  Value states = m.splat(b.create<arith::SIToFPOp>(
      loc, m.real,
      b.create<arith::IndexCastOp>(loc, b.getI32Type(), op.getStates())));
  auto shift = [&](int64_t by) {
    Value zero = m.cst(0.0);
    SmallVector<Value> kept, comes;
    for (int64_t i = 0; i < n; ++i) {
      kept.push_back(ordered(CmpFPredicate::OLT, orderAt(i), states));
      comes.push_back(ordered(CmpFPredicate::OLT,
                              m.add(orderAt(i), m.cst(double(by))), states));
    }
    across([&](int set, int t) {
      SmallVector<Value> p, q;
      for (int64_t i = 0; i < n; ++i) {
        p.push_back(load(component(set, t, P), i));
        q.push_back(load(component(set, t, M), i));
      }
      // Slot `at` of this thread, counted on into the next ones'.
      auto held = [&](ArrayRef<Value> v, int64_t at) {
        int64_t threads = at < 0 ? -((n - 1 - at) / n) : at / n;
        return beyond(v[at - threads * n], threads);
      };
      for (int64_t i = 0; i < n; ++i) {
        Value up = held(p, i - by);
        // What crosses zero comes from the order as far on its other side.
        for (int64_t k = i; k < by; k += n) {
          Value w = held(q, by - k - (k - i));
          up = m.select(ordered(CmpFPredicate::OEQ, orderAt(i), m.cst(double(k))),
                        set % sets == 0 ? m.neg(w) : w, up);
        }
        store(component(set, t, P), i, m.select(kept[i], up, zero));
        store(component(set, t, M), i, m.select(comes[i], held(q, i + by), zero));
      }
    });
  };
  for (int64_t by : {1, 2})
    when(b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, shifts, m.index(by)),
         [&] { shift(by); });
  auto pass = [&](bool frame) {
    for (int64_t i = 0; i < n; ++i) {
      Pulse own = q;
      if (diffusion) {
        own.e1 = m.mul(q.e1, get(damp, 2 * i)), own.d1 = m.mul(q.d1, get(damp, 2 * i));
        own.e2 = m.mul(q.e2, get(damp, 2 * i + 1));
        own.d2 = m.mul(q.d2, get(damp, 2 * i + 1));
      }
      if (velocity) {
        own.windC = get(winding, 2 * i), own.windS = get(winding, 2 * i + 1);
        own.wind = m.mul(q.wind, orderAt(i));
      }
      SmallVector<Triple> x;
      SmallVector<Value> z;
      across([&](int set, int t) {
        x.push_back({load(component(set, t, P), i), load(component(set, t, M), i),
                     load(component(set, t, Z), i)});
      });
      for (int c = banks * parts * 3; c < comps; ++c)
        z.push_back(load(c, i));
      orders(own, frame, i == 0, x, z, orderAt(i));
      for (int c = banks * parts * 3; c < comps; ++c)
        store(c, i, z[c - banks * parts * 3]);
      across([&](int set, int t) {
        for (int which : {P, M, Z})
          store(component(set, t, which), i, x[set * parts + t][which]);
      });
    }
  };
  if (sets == 1)
    return pass(false);
  auto branch = b.create<scf::IfOp>(loc, flag(flags, NEW_PHASE), true);
  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(branch.thenBlock());
  pass(true);
  b.setInsertionPointToStart(branch.elseBlock());
  pass(false);
}

void Emitter::pulseOnGPU(const Pulse &q, Value flags, Value shifts) {
  int64_t n = op.getCapacity();
  when(flag(flags, SPOIL), [&] {
    for (int set = 0; set < banks; ++set)
      for (int t = 0; t < parts; ++t)
        for (int which : {P, M})
          for (int64_t k = 0; k < n; ++k)
            store(component(set, t, which), k, m.cst(0.0));
  });
  auto shift = [&](int64_t by) {
    // Orders at and beyond the requested number stay zero.
    SmallVector<Value> kept(n);
    for (int64_t k = 0; k < n; ++k)
      kept[k] = m.less(m.index(k), op.getStates());
    for (int set = 0; set < banks; ++set)
      for (int t = 0; t < parts; ++t) {
        SmallVector<Value> p, q;
        for (int64_t k = 0; k < n; ++k) {
          p.push_back(load(component(set, t, P), k));
          q.push_back(load(component(set, t, M), k));
        }
        Value zero = m.cst(0.0);
        for (int64_t k = 0; k < n; ++k) {
          Value up;
          if (k >= by) {
            up = m.select(kept[k], p[k - by], zero);
          } else {
            up = by - k < n ? q[by - k] : zero;
            if (set % sets == 0)
              up = m.neg(up);
            if (k > 0)
              up = m.select(kept[k], up, zero);
          }
          store(component(set, t, P), k, up);
          store(component(set, t, M), k, k + by < n ? q[k + by] : zero);
        }
      }
  };
  for (int64_t by : {1, 2})
    when(b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, shifts, m.index(by)),
         [&] { shift(by); });
  auto pass = [&](bool frame) {
    // Each order's damping from the one before: the exponents' second
    // differences are constant.
    Value along, across, alongStep, acrossStep, twice;
    Value windC = m.cst(1.0), windS = m.cst(0.0);
    if (diffusion && !tabled) {
      along = m.cst(1.0), across = get(damp, 2);
      alongStep = get(damp, 0), twice = acrossStep = get(damp, 1);
    }
    for (int64_t k = 0; k < n; ++k) {
      Pulse own = q;
      if (tabled) {
        Value l;
        own = atOrder(q, m.index(k), l);
      }
      if (diffusion && !tabled) {
        own.e1 = m.mul(q.e1, along), own.d1 = m.mul(q.d1, along);
        own.e2 = m.mul(q.e2, across), own.d2 = m.mul(q.d2, across);
        along = m.mul(along, alongStep), across = m.mul(across, acrossStep);
        alongStep = m.mul(alongStep, twice), acrossStep = m.mul(acrossStep, twice);
      }
      if (velocity && !tabled) {
        own.windC = windC, own.windS = windS;
        own.wind = m.mul(q.wind, m.cst(double(k)));
        Value c = get(winding, 0), s = get(winding, 1);
        Value next = m.sub(m.mul(windC, c), m.mul(windS, s));
        windS = m.mad(windS, c, m.mul(windC, s)), windC = next;
      }
      SmallVector<Triple> x;
      for (int set = 0; set < banks; ++set)
        for (int t = 0; t < parts; ++t)
          x.push_back({load(component(set, t, P), k), load(component(set, t, M), k),
                       load(component(set, t, Z), k)});
      SmallVector<Value> z;
      for (int i = banks * parts * 3; i < comps; ++i)
        z.push_back(load(i, k));
      orders(own, frame, k == 0, x, z, m.cst(double(k)));
      for (int i = banks * parts * 3; i < comps; ++i)
        store(i, k, z[i - banks * parts * 3]);
      for (int set = 0; set < banks; ++set)
        for (int t = 0; t < parts; ++t)
          for (int which : {P, M, Z})
            store(component(set, t, which), k, x[set * parts + t][which]);
    }
  };
  if (sets == 2 && op.getTotals()) {
    pass(true);
  } else if (sets == 2) {
    auto branch = b.create<scf::IfOp>(loc, flag(flags, NEW_PHASE), true);
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(branch.thenBlock());
    pass(true);
    b.setInsertionPointToStart(branch.elseBlock());
    pass(false);
  } else {
    pass(false);
  }
}

/// One sample of a fit: the misfit beside the signal and its derivatives, and
/// their products added to the sums so far.  Column b's start at b^2: with
/// itself, then real and imaginary part with each column before.
void Emitter::compare(Value row, SmallVector<Pair> v) {
  Value ar = gather(op.getGuessRe()), ai = gather(op.getGuessIm());
  auto [re, im] = v[0];
  v.push_back({m.sub(m.sub(m.mul(ar, re), m.mul(ai, im)), gather(op.getDataRe(), {row})),
               m.sub(m.mad(ar, im, m.mul(ai, re)), gather(op.getDataIm(), {row}))});
  auto grow = [&](int64_t at, Value by) { set(products, m.add(get(products, at), by), at); };
  for (int64_t n = 0, count = v.size(); n < count; ++n) {
    auto [br, bi] = v[n];
    grow(n * n, m.mad(br, br, m.mul(bi, bi)));
    for (int64_t k = 0; k < n; ++k) {
      auto [cr, ci] = v[k];
      grow(n * n + 1 + 2 * k, m.mad(cr, br, m.mul(ci, bi)));
      grow(n * n + 2 + 2 * k, m.sub(m.mul(cr, bi), m.mul(ci, br)));
    }
  }
}

/// Write the coefficients of one of `all` parts, and start the next one's.
void Emitter::finishPart(Value part, Value all) {
  auto finish = [&](Value r) {
    auto sum = [&](int64_t j) -> Value {
      return b.create<memref::LoadOp>(
          loc, sums, m.iadd(m.imul(r, m.index(2 * parts)), m.index(j)));
    };
    // The parts of one coefficient follow each other.
    Value row = m.iadd(m.imul(r, all), part);
    write(op.getSignal(), {row}, sum(0), sum(1));
    if (parts == 1)
      return;
    Value ar = gather(op.getAmplitudeRe()), ai = gather(op.getAmplitudeIm());
    for (int t = 1; t < parts; ++t) {
      Value f = gather(op.getChain(), {m.index(t - 1)});
      Value re = m.mul(sum(2 * t), f), im = m.mul(sum(2 * t + 1), f);
      write(op.getJacobian(), {row, m.index(t - 1)},
            m.sub(m.mul(ar, re), m.mul(ai, im)), m.mad(ar, im, m.mul(ai, re)));
    }
  };
  if (!few()) {
    loop(m.index(0), rows, finish);
    loop(m.index(0), m.imul(rows, m.index(2 * parts)), [&](Value i) {
      b.create<memref::StoreOp>(loc, m.cst(0.0), sums, i);
    });
    return;
  }
  for (int64_t r = 0; r < COEFFICIENTS; ++r)
    when(m.less(m.index(r), rows), [&] { finish(m.index(r)); });
  for (int64_t i = 0; i < COEFFICIENTS * 2 * parts; ++i)
    set(sums, m.cst(0.0), i);
}

/// What the time from the pulse to sample `j` does, where that is new.
void Emitter::lapsed(Value j) {
  Value flags = table(op.getSampleInts(), j, 0);
  auto time = [&](int64_t which) { return column(op.getSampleTimes(), j, which); };
  renew(flags, NEW_TIME, [&] {
    if (mix && op.getFormed()) {
      formSampled(time(0));
    }
    if (mix && !op.getFormed()) { // the pools are recorded together: the
      // operators' columns.
      Value row = asIndex(table(op.getSampleInts(), j, 3));
      int64_t n = longitudinal(), w = width();
      DenseMap<int64_t, Value> read;
      auto entry = [&](int64_t at) {
        Value &v = read[at];
        return v ? v : v = given(op.getExchange(), {row, m.index(at)});
      };
      if (m.tape)
        growing(time(0), entry, /*across=*/true);
      for (int64_t block = 0; block < blocks(); ++block)
        for (int64_t i = 0; i < 2 * pools; ++i) {
          Value sum;
          for (int64_t pool = 0; pool < pools; ++pool) {
            Value v = entry(block * w + n * (n + 1) + 2 * pool * pools + i);
            sum = sum ? m.add(sum, v) : v;
          }
          set(mixed, sum, block * 2 * pools + i);
        }
    }
    Value t = time(0);
    Value rate = rate2;
    if (diffusion) { // the zeroth order, while transverse
      Value damped = m.mul(diffusion, m.cst(1.0 / 3.0));
      rate = rate ? m.add(damped, rate) : damped;
    }
    Value e = rate ? m.expAndExpm1(m.neg(m.mul(rate, t))).first : m.cst(1.0);
    if (velocity) {
      auto [stays, washed] = staying(time(3));
      e = m.mul(e, stays);
      if (by(VELOCITY))
        set(decay, m.mul(washed, e), 3);
    }
    set(decay, e, 0);
    if (by(T2))
      set(decay, m.mul(m.mul(slope(rate2), t), e), 1);
    if (by(DIFFUSION))
      set(decay, m.mul(m.mul(t, m.cst(-1.0 / 3.0)), e), 2);
  });
  if (b0)
    renew(flags, NEW_LAPSE, [&] {
      Value t = time(1);
      auto [cosine, sine] = precession(t, velocity ? time(2) : Value());
      Value size = unrefocused(j);
      Value spread = m.expAndExpm1(m.neg(m.mul(rate3, size))).first;
      set(lapse, m.mul(spread, cosine), 0);
      set(lapse, m.neg(m.mul(spread, sine)), 1);
    });
}

/// The transverse magnetization at sample `j` in the frame of the last pulse, for
/// every set and part.
SmallVector<Value> Emitter::heard(Value j) {
  Value shifts = asIndex(table(op.getSampleInts(), j, 1));
  Value e = get(decay, 0);
  Value now;
  if (!unroll)
    now = b.create<memref::LoadOp>(loc, side, ValueRange{m.index(0)});

  // The zeroth transverse order at the sample: what `shifts` more orders of
  // dephasing bring there from m.
  SmallVector<Value> zeroth;
  for (int set = 0; set < banks; ++set)
    for (int t = 0; t < parts; ++t) {
      Value v;
      if (!unroll) {
        v = load(now, component(set, t, P), m.isub(m.index(0), shifts));
      } else if (spread) {
        Value held = cell();
        Emitter::set(held, load(component(set, t, P), 0));
        for (int64_t by : {1, 2})
          when(b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, shifts,
                                       m.index(by)),
               [&] {
                 Value w = beyond(load(component(set, t, M), by % slots()), by / slots());
                 Emitter::set(held, set % sets == 0 ? m.neg(w) : w);
               });
        v = get(held);
      } else {
        v = load(component(set, t, P), 0);
        for (int64_t by = 1; by <= 2 && by < slots(); ++by) {
          Value w = load(component(set, t, M), by);
          v = m.select(b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                               shifts, m.index(by)),
                       set % sets == 0 ? m.neg(w) : w, v);
        }
      }
      zeroth.push_back(v);
    }
  if (m.tape)
    recorded = zeroth;
  SmallVector<Value> held(zeroth);
  held.resize(sets * parts);
  for (int t = 0; mix && t < parts; ++t) {
    SmallVector<std::pair<int, int>> terms{{0, t}};
    if (int g = derivative(t))
      terms.push_back({g, 0});
    Value re = m.cst(0.0), im = m.cst(0.0);
    for (auto [block, from] : terms)
      for (int pool = 0; pool < pools; ++pool) {
        Value cr = get(mixed, (block * pools + pool) * 2);
        Value ci = get(mixed, (block * pools + pool) * 2 + 1);
        Value a = zeroth[pool * sets * parts + from];
        im = m.mad(cr, a, im);
        if (sets == 1)
          continue;
        Value c = zeroth[(pool * sets + 1) * parts + from];
        re = m.sub(m.mad(cr, c, re), m.mul(ci, a));
        im = m.mad(ci, c, im);
      }
    held[t] = im;
    if (sets == 2)
      held[parts + t] = re;
  }
  for (int set = 0; (!mix || diffusion || velocity) && set < sets; ++set) {
    Value undamped = held[set * parts];
    for (int t = 0; t < parts; ++t) {
      Value &v = held[set * parts + t];
      v = m.mul(v, e);
      if (t > 0 && wrt[t - 1] == T2)
        v = m.mad(undamped, get(decay, 1), v);
      if (t > 0 && wrt[t - 1] == DIFFUSION)
        v = m.mad(undamped, get(decay, 2), v);
      if (t > 0 && wrt[t - 1] == VELOCITY)
        v = m.mad(undamped, get(decay, 3), v);
    }
  }
  return held;
}

/// The factor of sample `j` for row `r` of its outputs.
Emitter::Pair Emitter::factor(Value j, Value r) {
  auto part = [&](int64_t i) {
    return m.splat(b.create<memref::LoadOp>(loc, op.getFactors(),
                                            ValueRange{j, r, m.index(i)}));
  };
  Value re = part(0);
  return {re, part(1)};
}

/// The signal and its derivatives at sample `j`, times its factor `f`.  With one
/// set the factor holds the i that turns the across-axis states into signal.  No
/// factor is one.
SmallVector<Emitter::Pair> Emitter::contributions(Value j, ArrayRef<Value> held, Pair f) {
  auto time = [&](int64_t which) { return column(op.getSampleTimes(), j, which); };
  auto [fr, fi] = f;
  if (b0) {
    Value gr = get(lapse, 0), gi = get(lapse, 1);
    Value re = fr ? m.sub(m.mul(fr, gr), m.mul(fi, gi)) : gr;
    fi = fi ? m.mad(fr, gi, m.mul(fi, gr)) : gi, fr = re;
  } else if (!fr) {
    fr = m.cst(1.0), fi = m.cst(0.0);
  }
  SmallVector<Pair> out;
  for (int t = 0; t < parts; ++t) {
    Value a = held[t];
    Pair v;
    if (sets == 1) {
      v = {m.mul(fr, a), m.mul(fi, a)};
    } else {
      Value c = held[parts + t];
      v = {m.sub(m.mul(fr, c), m.mul(fi, a)), m.mad(fr, a, m.mul(fi, c))};
    }
    if (t > 0 && (wrt[t - 1] == B0 || wrt[t - 1] == VELOCITY)) {
      Value w = m.mul(time(wrt[t - 1] == B0 ? 1 : 2), m.cst(TWO_PI)); // times -i
      v = {m.mad(w, out[0].second, v.first), m.sub(v.second, m.mul(w, out[0].first))};
    } else if (t > 0 && wrt[t - 1] == T2_PRIME) {
      Value w = m.mul(unrefocused(j), slope(rate3));
      v = {m.mad(w, out[0].first, v.first), m.mad(w, out[0].second, v.second)};
    }
    out.push_back(v);
  }
  return out;
}

/// Writes one output, and its derivatives times those of the amplitude and chain.
void Emitter::leave(Value row, ArrayRef<Pair> all) {
  auto tangent = [&](int t, std::pair<Value, Value> v) -> std::pair<Value, Value> {
    Value ar = gather(op.getAmplitudeRe()), ai = gather(op.getAmplitudeIm());
    Value f = gather(op.getChain(), {m.index(t - 1)});
    ar = m.mul(ar, f), ai = m.mul(ai, f);
    return {m.sub(m.mul(ar, v.first), m.mul(ai, v.second)),
            m.mad(ar, v.second, m.mul(ai, v.first))};
  };
  for (int t = 0; t < parts; ++t) {
    auto v = all[t];
    if (t == 0) {
      write(op.getSignal(), {row}, v.first, v.second);
    } else {
      v = tangent(t, v);
      write(op.getJacobian(), {row, m.index(t - 1)}, v.first, v.second);
    }
  }
}

/// Adds to an output, which leaves when a sample of another one comes.
void Emitter::gather(Value row, ArrayRef<Pair> v) {
  Value zero = m.index(0);
  Value before = b.create<memref::LoadOp>(loc, output, ValueRange{zero});
  when(b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, row, before), [&] {
    leaveGathered();
    b.create<memref::StoreOp>(loc, row, output, ValueRange{zero});
  });
  for (int t = 0; t < parts; ++t) {
    set(gathered, m.add(get(gathered, 2 * t), v[t].first), 2 * t);
    set(gathered, m.add(get(gathered, 2 * t + 1), v[t].second), 2 * t + 1);
  }
}

void Emitter::leaveGathered() {
  SmallVector<Pair> all;
  for (int t = 0; t < parts; ++t) {
    all.push_back({get(gathered, 2 * t), get(gathered, 2 * t + 1)});
    set(gathered, m.cst(0.0), 2 * t), set(gathered, m.cst(0.0), 2 * t + 1);
  }
  leave(b.create<memref::LoadOp>(loc, output, ValueRange{m.index(0)}), all);
}

/// Puts sample `j` where it belongs: `contributions(r)` are those to row r.
template <class F> void Emitter::record(Value j, F &&contributions) {
  if (!op.getProjected()) {
    Value row = asIndex(table(op.getSampleInts(), j, 2));
    auto all = contributions(m.index(0));
    if (products)
      return compare(row, all);
    return gathered ? gather(row, all) : leave(row, all);
  }
  auto accumulate = [&](Value r) {
    auto all = contributions(r);
    for (int t = 0; t < parts; ++t) {
      auto v = all[t];
      for (int64_t part : {0, 1}) {
        Value at = m.iadd(m.imul(r, m.index(2 * parts)), m.index(2 * t + part));
        Value old = b.create<memref::LoadOp>(loc, sums, at);
        b.create<memref::StoreOp>(loc, m.add(old, part ? v.second : v.first), sums, at);
      }
    }
  };
  if (!few())
    loop(m.index(0), rows, accumulate);
  // Two halves: most bases need the first only.
  for (int64_t half = 0; few() && half < 2; ++half)
    when(m.less(m.index(half * COEFFICIENTS / 2), rows), [&] {
      for (int64_t r = 0; r < COEFFICIENTS / 2; ++r)
        when(m.less(m.index(half * COEFFICIENTS / 2 + r), rows),
             [&] { accumulate(m.index(half * COEFFICIENTS / 2 + r)); });
    });
}

void Emitter::sample(Value j) {
  lapsed(j);
  SmallVector<Value> held = heard(j);
  if (m.tape) {
    seen = contributions(j, held, factor(j, m.index(0)));
    return;
  }
  auto put = [&] {
    record(j, [&](Value r) { return contributions(j, held, factor(j, r)); });
  };
  // The zeroth order's thread alone has the sample.
  thread ? when(mine, put) : put();
}

/// What the interval before pulse `i` and the pulse itself do, of which only
/// what `flags` call new is worked out again.
Emitter::Pulse Emitter::arrive(Value i, Value flags) {
  auto value = [&](int64_t j) { return column(op.getPulseValues(), i, j); };
  const int64_t wound = mix ? 10 : shaped ? 9 : 8; // flow's three columns
  // Exponentials only where the interval changes, sines only where the
  // flip does: most trains repeat both.
  renew(flags, NEW_INTERVAL, [&] {
    Value dt = value(0);
    if (mix && op.getFormed()) {
      formOperators(dt);
    } else if (mix) {
      Value row = asIndex(table(op.getPulseInts(), i, 6));
      int64_t entries = cast<MemRefType>(mix.getType()).getDimSize(0);
      for (int64_t j = 0; j < entries; ++j)
        set(mix, given(op.getExchange(), {row, m.index(j)}), j);
      if (m.tape)
        growing(dt, [&](int64_t j) { return get(mix, j); });
    }
    Value e1 = m.cst(1.0), e2 = e1, recovery = m.cst(0.0);
    if (!mix) {
      Value less1;
      std::tie(e1, less1) = m.expAndExpm1(m.neg(m.mul(rate1, dt)));
      e2 = m.expAndExpm1(m.neg(m.mul(rate2, dt))).first;
      recovery = m.neg(less1);
    }
    if (velocity) {
      auto [stays, washed] = staying(value(wound + 2));
      recovery = m.mad(e1, m.sub(m.cst(1.0), stays), recovery);
      e1 = m.mul(e1, stays), e2 = m.mul(e2, stays);
      set(relax, washed, 5);
    }
    set(relax, e1, 0);
    set(relax, e2, 1);
    set(relax, recovery, 2);
    if (by(T1))
      set(relax, m.mul(m.mul(slope(rate1), dt), e1), 3);
    if (by(T2))
      set(relax, m.mul(m.mul(slope(rate2), dt), e2), 4);
    if (b0 && sets == 2) {
      auto [cosine, sine] = precession(
          value(7), velocity ? value(wound + 1) : Value());
      set(spin, cosine, 0);
      set(spin, sine, 1);
    }
    if (velocity) {
      Value one = m.mul(velocity, value(wound));
      if (spread) {
        for (int64_t i = 0; i < slots(); ++i) {
          auto [cosine, sine] = turned(m.mul(one, orderAt(i)));
          set(winding, cosine, 2 * i), set(winding, sine, 2 * i + 1);
        }
      } else if (!tabled) {
        auto [cosine, sine] = turned(one);
        set(winding, cosine, 0), set(winding, sine, 1);
      } else {
        aside([&] { loop(m.index(0), every(), [&](Value k) {
          auto [cosine, sine] = turned(m.mul(one, asNumber(k)));
          Value at = m.imul(k, m.index(2));
          b.create<memref::StoreOp>(loc, cosine, winding, ValueRange{at});
          b.create<memref::StoreOp>(loc, sine, winding,
                                    ValueRange{m.iadd(at, m.index(1))});
        }); });
        winds = m.mul(one, m.cst(TWO_PI));
      }
    }
    if (diffusion) {
      Value rate = m.neg(m.mul(diffusion, dt));
      auto spreads = [&](Value l) -> Pair { // of order l: along, across
        Value square = m.mul(l, l);
        Value across = m.add(m.add(square, l), m.cst(1.0 / 3.0));
        return {m.expAndExpm1(m.mul(rate, square)).first,
                m.expAndExpm1(m.mul(rate, across)).first};
      };
      if (spread) {
        for (int64_t i = 0; i < slots(); ++i) {
          auto [along, across] = spreads(orderAt(i));
          set(damp, along, 2 * i), set(damp, across, 2 * i + 1);
        }
      } else if (!tabled) {
        Value g = m.expAndExpm1(rate).first;
        set(damp, g, 0);
        set(damp, m.mul(g, g), 1);
        set(damp, m.expAndExpm1(m.mul(rate, m.cst(1.0 / 3.0))).first, 2);
      } else {
        aside([&] { loop(m.index(0), every(), [&](Value k) {
          auto [along, across] = spreads(asNumber(k));
          Value at = m.imul(k, m.index(2));
          b.create<memref::StoreOp>(loc, along, damp, ValueRange{at});
          b.create<memref::StoreOp>(loc, across, damp,
                                    ValueRange{m.iadd(at, m.index(1))});
        }); });
        damps = rate;
      }
    }
  });
  Pulse q;
  q.e1 = get(relax, 0), q.e2 = get(relax, 1), q.recovery = get(relax, 2);
  q.d1 = get(relax, 3), q.d2 = get(relax, 4);
  if (by(VELOCITY))
    q.washed = get(relax, 5);
  if (mix && !velocity) // `exchange` has relaxed the states
    q.e1 = q.e2 = m.cst(1.0), q.recovery = m.cst(0.0);
  if (semisolid)
    renew(flags, NEW_FLIP, [&] {
      // exp(-c (flip b1)^2 g(b0)); an inversion saturates nothing.
      Value power = m.select(flag(flags, FIXED), m.cst(0.0), value(9));
      Value flip = value(1);
      if (op.getShims()) {
        Value shim = asIndex(table(op.getPulseInts(), i, 7));
        // Of a rotation, what its power amounts to is behind the pair.
        Value array = flag(flags, ARRAY), row = m.imul(shim, m.index(3));
        Value behind = b.create<arith::SelectOp>(loc, array, m.index(4), m.index(0));
        flip = m.mul(flip, given(op.getShims(), {m.iadd(row, behind)}));
      }
      Value angle = m.mul(flip, b1);
      if (op.getShims())
        angle = m.select(flag(flags, ARRAY), flip, angle);
      // Where on the lineshape a pulse is played goes with its shape.
      const int64_t each = dipolar ? 3 : 1;
      Value shape = asIndex(table(op.getPulseInts(), i, 5));
      Value at = m.imul(shape, m.index(2 * each));
      SmallVector<Value> lines, slopes;
      for (int64_t c = 0; c < each; ++c) {
        Value line = gather(op.getAbsorption(), {m.iadd(at, m.index(c))});
        Value slope = gather(op.getAbsorption(), {m.iadd(at, m.index(each + c))});
        m.note(line, {{b0, Tape::TIMES, slope}});
        if (m.tape && by(B0)) { // the slopes' own follow all lines
          Value shapes = b.create<arith::DivUIOp>(
              loc, b.create<memref::DimOp>(loc, op.getAbsorption(), 0), m.index(3 * each));
          Value from = m.iadd(m.imul(shapes, m.index(2 * each)), m.imul(shape, m.index(each)));
          m.note(slope, {{b0, Tape::TIMES,
                          gather(op.getAbsorption(), {m.iadd(from, m.index(c))})}});
        }
        lines.push_back(line), slopes.push_back(slope);
      }
      if (dipolar)
        return saturate(power, angle, flip, lines, slopes);
      Value line = lines[0], slope = slopes[0];
      Value deposit = m.mul(power, m.mul(angle, angle));
      Value kept = m.expAndExpm1(m.neg(m.mul(deposit, line))).first;
      set(absorb, kept, 0);
      Value twice = m.mul(m.mul(m.cst(-2.0), m.mul(power, m.mul(angle, flip))), line);
      set(absorb, m.mul(twice, kept), 1);
      set(absorb, m.neg(m.mul(m.mul(deposit, slope), kept)), 2);
    });
  if (shaped) {
    renew(flags, NEW_FLIP, [&] { readShape(i, flags); });
    q.inverted = get(turn, 3);
  } else if (b1) {
    renew(flags, NEW_FLIP, [&] {
      auto fixed = [&] {
        Value cosine = value(2);
        if (efficiency) {
          Value inverts = flag(flags, INVERT);
          set(turn, m.select(inverts, cosine, m.cst(0.0)), 3);
          cosine = m.select(inverts, m.mul(cosine, efficiency), cosine);
        }
        set(turn, cosine, 0);
        set(turn, value(3), 1);
        set(turn, value(4), 2);
      };
      either(flag(flags, FIXED), fixed, [&] {
        auto [s, c] = m.sincos(m.mul(value(1), b1));
        set(turn, c, 0);
        set(turn, s, 1);
        set(turn, m.mul(m.cst(0.5), m.sub(m.cst(1.0), c)), 2);
        if (efficiency)
          set(turn, m.cst(0.0), 3);
      });
    });
    q.c = get(turn, 0), q.s = get(turn, 1), q.sh = get(turn, 2);
    q.flip = value(1);
    q.inverted = get(turn, 3);
  } else {
    q.c = value(2), q.s = value(3), q.sh = value(4);
  }
  if (!shaped)
    q.hs = m.mul(m.cst(0.5), q.s);
  q.dt = value(0);
  if (sets == 2) {
    q.frameC = value(5), q.frameS = value(6);
    if (b0) {
      // The states fall behind the frame of the pulses, which is one more
      // turn of it.
      Value c = get(spin, 0), s = get(spin, 1);
      if (shaped) // the frame stands still
        q.frameC = m.cst(1.0), q.frameS = m.cst(0.0);
      Value cosine = m.sub(m.mul(q.frameC, c), m.mul(q.frameS, s));
      q.frameS = m.mad(q.frameS, c, m.mul(q.frameC, s));
      q.frameC = cosine;
      q.lapse = m.mul(value(7), m.cst(TWO_PI));
      if (velocity) {
        q.sway = m.mul(value(wound + 1), m.cst(TWO_PI));
        q.wind = m.mul(value(wound), m.cst(TWO_PI)); // of the first order
      }
    }
  }
  return q;
}

/// `absorb` for a pool with dipolar order.  The pulse deposits `power` times the
/// squared `angle`, and `lines` are the entries of the matrix that takes from the
/// two orders per unit of it: what they keep is an exponential.
void Emitter::saturate(Value power, Value angle, Value flip, ArrayRef<Value> lines,
                       ArrayRef<Value> slopes) {
  mrlang::symbolic::Emitting scope(m);
  // The entries, then their derivatives by B1 and by B0 where they are asked for,
  // and where in `absorb` what is made of them goes.
  Value deposit = m.neg(m.mul(power, m.mul(angle, angle)));
  SmallVector<Symbol> given;
  SmallVector<int64_t> to{0};
  auto times = [&](Value by, ArrayRef<Value> entries) {
    for (Value entry : entries)
      given.push_back({m.mul(by, entry)});
  };
  times(deposit, lines);
  if (by(B1))
    times(m.mul(m.cst(-2.0), m.mul(power, m.mul(angle, flip))), lines), to.push_back(3);
  if (by(B0))
    times(deposit, slopes), to.push_back(6);
  auto with = [&](auto number) {
    using N = decltype(number);
    using Split = mrlang_pools::Parts<N>;
    N entries[3];
    for (int c = 0; c < 3; ++c)
      entries[c] = Split::make([&](int part) {
        return size_t(part) < to.size() ? given[part * 3 + c] : Symbol{};
      });
    const auto kept = mrlang_pools::exponential(mrlang_pools::Matrix<N, 2>{
        {{entries[0], entries[1]}, {entries[1], entries[2]}}});
    const N out[] = {kept.at[0][0], kept.at[0][1], kept.at[1][1]};
    for (int c = 0; c < 3; ++c)
      Split::split(out[c], [&](int part, const Symbol &v) {
        if (size_t(part) < to.size())
          set(absorb, v.value(), to[part] + c);
      });
  };
  // A direction that is not asked for is zero, and nothing is written for it.
  to.size() == 1 ? with(Symbol{}) : with(mrlang::Multi<2, Symbol>{});
}

/// The states from before pulse `i` to after it.
void Emitter::play(Value i, const Pulse &q, Value flags) {
  Value shifts = asIndex(table(op.getPulseInts(), i, 1));
  if (spread)
    pulseSpread(q, flags, shifts);
  else if (looped)
    pulseOnStack(q, flags, shifts, asIndex(table(op.getPulseInts(), i, 3)));
  else if (unroll)
    pulseOnGPU(q, flags, shifts);
  else
    pulseOnCPU(q, flags, shifts, asIndex(table(op.getPulseInts(), i, 3)));
}

/// The pulses [start, start + period), `repeats` times.  With one order the states
/// are a magnetization: whatever a period is made of takes it to A M + c, and the
/// samples are linear in it as well.  So the period is simulated once, for each
/// axis, of which nothing recovers, and for none, and then applied; derivatives go
/// along:  (A M)' = A M' + A' M.  From runtime/repeats.h, after BART's `--sim STM`
/// (src/simu/simulation.c).
void Emitter::repeated() {
  // Transverse across and along the pulses' axis, then longitudinal.
  const int axes = sets + 1;
  auto place = [&](int axis, int t) {
    return axis < sets ? component(axis, t, P) : component(0, t, Z);
  };
  Value magnetization = state;
  SmallVector<Value> units;
  for (int axis = 0; axis <= axes; ++axis) {
    units.push_back(cell(comps));
    for (int c = 0; c < comps; ++c)
      set(units[axis], m.cst(0.0), c);
    if (axis < axes)
      set(units[axis], m.cst(1.0), place(axis, 0));
  }
  /// Every unit in the place of the states.
  auto each = [&](auto &&body) {
    for (int axis = 0; axis <= axes; ++axis) {
      state = units[axis], recovers = axis == axes;
      body(axis);
    }
    state = magnetization, recovers = true;
  };
  // What a unit gives a sample: parts of two numbers.  Those of the first samples
  // go into registers on a card, of the others onto the stack: most periods have
  // none.
  const int64_t numbers = (axes + 1) * parts * 2;
  SmallVector<Value> near;
  for (int64_t k = 0; k < NEAR; ++k)
    near.push_back(cell(numbers));
  Value far = cell(numbers * (SAMPLES - NEAR));
  /// Calls body(address) for sample `k` of a period: address(at) is the buffer and
  /// the index of its number `at`.
  auto within = [&](Value k, auto &&body) {
    for (int64_t n = 0; n < NEAR; ++n)
      when(b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, k, m.index(n)), [&] {
        body([&](int64_t at) { return std::pair(near[n], m.index(at)); });
      });
    when(m.less(m.index(NEAR - 1), k), [&] {
      Value from = m.imul(m.isub(k, m.index(NEAR)), m.index(numbers));
      body([&](int64_t at) { return std::pair(far, m.iadd(from, m.index(at))); });
    });
  };

  Value start = op.getStart(), stop = m.iadd(start, op.getPeriod());
  Value firstSample = asIndex(table(op.getPulseInts(), start, 4));
  loop(start, stop, [&](Value i) {
    Value flags = table(op.getPulseInts(), i, 0);
    Pulse q = arrive(i, flags);
    each([&](int) { play(i, q, flags); });
    loop(asIndex(table(op.getPulseInts(), i, 4)), asIndex(table(op.getPulseInts(), i, 2)),
         [&](Value j) {
           lapsed(j);
           SmallVector<SmallVector<Pair>> all;
           each([&](int) { all.push_back(contributions(j, heard(j), {})); });
           within(m.isub(j, firstSample), [&](auto &&address) {
             for (int axis = 0; axis <= axes; ++axis)
               for (int t = 0; t < parts; ++t)
                 for (int which : {0, 1}) {
                   auto [re, im] = all[axis][t];
                   auto [to, at] = address((axis * parts + t) * 2 + which);
                   b.create<memref::StoreOp>(loc, which ? im : re, to, at);
                 }
           });
         });
  });
  Value sampled = m.isub(
      asIndex(table(op.getPulseInts(), m.isub(stop, m.index(1)), 2)), firstSample);

  loop(m.index(0), op.getRepeats(), [&](Value n) {
    SmallVector<Value> held; // the magnetization, by axis and part
    for (int axis = 0; axis < axes; ++axis)
      for (int t = 0; t < parts; ++t)
        held.push_back(get(magnetization, place(axis, t)));
    /// Part `t` of what a linear map gives, by the unit it is of and its part.
    auto apply = [&](int t, auto &&entry) {
      Value sum = entry(axes, t);
      for (int axis = 0; axis < axes; ++axis) {
        sum = m.mad(entry(axis, 0), held[axis * parts + t], sum);
        if (t)
          sum = m.mad(entry(axis, t), held[axis * parts], sum);
      }
      return sum;
    };
    Value base = m.iadd(firstSample, m.imul(n, sampled));
    loop(m.index(0), sampled, [&](Value k) {
      Value j = m.iadd(base, k);
      within(k, [&](auto &&address) {
        SmallVector<Pair> now;
        for (int t = 0; t < parts; ++t) {
          auto part = [&](int64_t which) {
            return apply(t, [&](int axis, int by) -> Value {
              auto [from, at] = address((axis * parts + by) * 2 + which);
              return b.create<memref::LoadOp>(loc, from, at);
            });
          };
          Value re = part(0);
          now.push_back({re, part(1)});
        }
        record(j, [&](Value r) {
          auto [fr, fi] = factor(j, r);
          SmallVector<Pair> out;
          for (auto [re, im] : now)
            out.push_back({m.sub(m.mul(fr, re), m.mul(fi, im)),
                           m.mad(fr, im, m.mul(fi, re))});
          return out;
        });
      });
    });
    SmallVector<Value> next;
    for (int axis = 0; axis < axes; ++axis)
      for (int t = 0; t < parts; ++t)
        next.push_back(apply(t, [&](int from, int by) {
          return get(units[from], place(axis, by));
        }));
    for (int axis = 0; axis < axes; ++axis)
      for (int t = 0; t < parts; ++t)
        set(magnetization, next[axis * parts + t], place(axis, t));
  });
}

void Emitter::run(Value voxelStart) {
  voxel = voxelStart;
  Value zero = m.index(0), one = m.index(1);
  if (averages(op)) {
    positions = b.create<memref::DimOp>(loc, op.getProfile(), 0);
    Value inside = m.less(voxel, m.imul(voxels, positions));
    position = b.create<arith::SelectOp>(
        loc, inside, b.create<arith::DivUIOp>(loc, voxel, voxels), zero);
    voxel = b.create<arith::SelectOp>(
        loc, inside, b.create<arith::RemUIOp>(loc, voxel, voxels), voxels);
  }
  if (thread) { // threads past the last voxel's repeat it and write nothing
    Value last = m.isub(voxels, one);
    Value i = b.create<arith::IndexCastOp>(loc, b.getI32Type(), thread);
    place = b.create<arith::SIToFPOp>(loc, m.real, i);
    mine = b.create<arith::AndIOp>(
        loc, m.less(voxel, voxels),
        b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, thread, zero));
    voxel = b.create<arith::MinSIOp>(loc, voxel, last);
  } else if (spread) {
    place = m.cst(0.0);
    for (int64_t lane = 0; lane < spread; ++lane)
      place = b.create<vector::InsertOp>(
          loc, b.create<arith::ConstantOp>(loc, b.getFloatAttr(m.real, double(lane)))
                   .getResult(),
          place, ArrayRef<int64_t>{lane});
  }
  if (spread)
    first = m.select(ordered(arith::CmpFPredicate::OLT, place, m.cst(0.5)),
                     m.cst(1.0), m.cst(0.0));

  // Rates in 1/s from times in ms.
  Value thousand = m.cst(1000.0);
  auto rate = [&](Value map) -> Value {
    return m.div(thousand, gather(map));
  };
  if (!op.getExchange()) { // which relaxes the pools
    rate1 = rate(op.getT1());
    rate2 = rate(op.getT2());
  }
  if (op.getB1())
    b1 = gather(op.getB1());
  if (op.getB0()) {
    b0 = gather(op.getB0());
    efficiency = gather(op.getEfficiency());
    rate3 = rate(op.getT2Prime());
    spin = cell(2), lapse = cell(2);
    set(spin, m.cst(1.0), 0), set(spin, m.cst(0.0), 1);
    set(lapse, m.cst(1.0), 0), set(lapse, m.cst(0.0), 1);
  }
  if (op.getDiffusion())
    diffusion = gather(op.getDiffusion());
  if (op.getVelocity())
    velocity = gather(op.getVelocity());
  if (op.getExchange()) {
    mix = cell(blocks() * width()), mixed = cell(blocks() * 2 * pools);
    for (int64_t i = 0; i < blocks() * width(); ++i)
      set(mix, m.cst(0.0), i);
    for (int64_t i = 0; i < blocks() * 2 * pools; ++i)
      set(mixed, m.cst(0.0), i);
    if (velocity)
      rests = cell(blocks() * longitudinal());
    absorb = cell(dipolar ? 9 : 3);
    for (int64_t i = 0; i < (dipolar ? 9 : 3); ++i)
      set(absorb, m.cst(i == 0 || (dipolar && i == 2) ? 1.0 : 0.0), i);
  }
  if (op.getProfile()) {
    shaped = cell(2 * SHAPED);
    for (int64_t i = 0; i < 2 * SHAPED; ++i)
      set(shaped, m.cst(0.0), i);
  }

  // The states: at rest, so that only the longitudinal zeroth order is one.
  relax = cell(6), turn = cell(4), decay = cell(4);
  if (unroll) {
    int64_t n = looped ? 0 : row();
    state = cell(comps * row());
    if (looped) {
      lower = cell(2 * banks * parts);
      loop(zero, m.index(comps * row()), [&](Value i) {
        b.create<memref::StoreOp>(loc, m.cst(0.0), state, ValueRange{i});
      });
      if (!mix)
        store(component(0, 0, Z), 0, m.cst(1.0));
    }
    for (int c = 0; c < comps; ++c)
      for (int64_t k = 0; k < n; ++k)
        store(c, k, !mix && c == Z && k == 0 ? resting(m.cst(1.0)) : m.cst(0.0));
  } else {
    // Orders -2 to n + 1, the last two always zero.
    stride = m.iadd(op.getStates(), m.index(2 * GHOSTS));
    Value size = m.imul(stride, m.index(2 * comps));
    state = b.create<memref::AllocaOp>(
        loc, MemRefType::get({ShapedType::kDynamic}, m.number()), size);
    loop(zero, size, [&](Value i) {
      b.create<memref::StoreOp>(loc, m.cst(0.0), state, i);
    });
    if (!mix)
      store(zero, component(0, 0, Z), zero, m.cst(1.0));
    side = b.create<memref::AllocaOp>(loc, MemRefType::get({1}, b.getIndexType()));
    b.create<memref::StoreOp>(loc, zero, side, ValueRange{zero});
  }
  if (mix && op.getFormed())
    formShares();
  if (mix) // at rest every pool holds its share, which may be an unknown
    for (int pool = 0; pool < longitudinal(); ++pool)
      for (int t = 0; t < parts; ++t) {
        if (t > 0 && derivative(t) == 0)
          continue;
        int64_t n = longitudinal();
        int64_t at = derivative(t) * width() + n * n + pool;
        Value v = op.getFormed() ? get(mix, at) : operators(zero, at);
        if (velocity)
          set(rests, v, derivative(t) * n + pool);
        int comp = pool < pools ? component(pool * sets, t, Z) : bound(0, t);
        if (unroll)
          store(comp, 0, resting(v));
        else
          store(zero, comp, zero, v);
      }
  for (int64_t i = 0; i < 6; ++i)
    set(relax, m.cst(0.0), i);
  for (int64_t i = 0; i < 4; ++i)
    set(turn, m.cst(0.0), i);
  for (int64_t i = 0; i < 4; ++i)
    set(decay, m.cst(0.0), i);
  if (diffusion) {
    if (unroll && (tabled || spread)) {
      damp = cell(2 * slots());
      for (int64_t i = 0; spread && i < 2 * slots(); ++i)
        set(damp, m.cst(1.0), i);
    } else if (unroll) {
      damp = cell(3);
      for (int64_t i = 0; i < 3; ++i)
        set(damp, m.cst(1.0), i);
    } else {
      damp = b.create<memref::AllocaOp>(
          loc, MemRefType::get({ShapedType::kDynamic}, m.number()),
          ValueRange{m.imul(op.getStates(), m.index(2))});
    }
  }
  if (velocity) {
    if (spread) {
      winding = cell(2 * slots());
      for (int64_t i = 0; i < 2 * slots(); ++i)
        set(winding, m.cst(i % 2 ? 0.0 : 1.0), i);
    } else if (tabled)
      winding = unroll ? cell(2 * op.getCapacity())
                       : Value(b.create<memref::AllocaOp>(
                             loc, MemRefType::get({ShapedType::kDynamic}, m.number()),
                             ValueRange{m.imul(op.getStates(), m.index(2))}));
    else
      winding = cell(2), set(winding, m.cst(1.0), 0), set(winding, m.cst(0.0), 1);
  }
  if (op.getProjected()) {
    rows = b.create<memref::DimOp>(loc, op.getFactors(), 1);
    if (few()) {
      sums = cell(COEFFICIENTS * 2 * parts);
      for (int64_t i = 0; i < COEFFICIENTS * 2 * parts; ++i)
        set(sums, m.cst(0.0), i);
    } else {
      Value size = m.imul(rows, m.index(2 * parts));
      sums = b.create<memref::AllocaOp>(
          loc, MemRefType::get({ShapedType::kDynamic}, m.number()), size);
      loop(zero, size, [&](Value i) {
        b.create<memref::StoreOp>(loc, m.cst(0.0), sums, i);
      });
    }
  }

  if (op.getDataRe()) {
    int64_t count = (parts + 1) * (parts + 1);
    products = cell(count);
    for (int64_t i = 0; i < count; ++i)
      set(products, m.cst(0.0), i);
  }

  if (op.getTotals())
    return back();

  Value pulses = b.create<memref::DimOp>(loc, op.getPulseInts(), 0);
  auto play = [&](Value i) {
    Value flags = table(op.getPulseInts(), i, 0);
    this->play(i, arrive(i, flags), flags);
    // Its samples run from the end of the previous pulse's.
    Value first = asIndex(table(op.getPulseInts(), i, 4));
    Value end = asIndex(table(op.getPulseInts(), i, 2));
    loop(first, end, [&](Value j) { sample(j); });
  };
  if (op.getPeriod()) { // a train of one part
    if (!op.getProjected()) {
      gathered = cell(2 * parts);
      for (int i = 0; i < 2 * parts; ++i)
        set(gathered, m.cst(0.0), i);
      output = b.create<memref::AllocaOp>(loc, MemRefType::get({1}, b.getIndexType()));
      b.create<memref::StoreOp>(loc, zero, output, ValueRange{zero});
    }
    loop(zero, op.getStart(), play);
    repeated();
    loop(m.iadd(op.getStart(), m.imul(op.getPeriod(), op.getRepeats())), pulses, play);
    gathered ? leaveGathered() : finishPart(zero, one);
  } else if (op.getProjected()) {
    // Row p of the samples' third column is the pulse that part p ends before:
    // a test at every sample would slow down the trains of one part.
    Value all = b.create<arith::DivUIOp>(
        loc, b.create<memref::DimOp>(loc, op.getSignal(), 0), rows);
    auto until = [&](Value p) { return asIndex(table(op.getSampleInts(), p, 2)); };
    loop(zero, all, [&](Value p) {
      Value from = b.create<arith::SelectOp>(
          loc, m.less(zero, p), until(b.create<arith::SubIOp>(
              loc, b.create<arith::MaxUIOp>(loc, p, m.index(1)), m.index(1))), zero);
      loop(from, until(p), play);
      finishPart(p, all);
    });
  } else {
    loop(zero, pulses, play);
  }

  for (int64_t n = 0; products && n <= parts; ++n)
    for (int64_t k = 0; k <= n; ++k) {
      bool same = k == n;
      write(op.getSignal(), {m.index(n * (n + 1) / 2 + k)},
            get(products, same ? n * n : n * n + 1 + 2 * k),
            same ? m.cst(0.0) : get(products, n * n + 2 + 2 * k));
    }
}

// -- the way back -----------------------------------------------------------
//
// The gradient of Re <cotangent, signal> by the train's numbers and the tissue.
// The simulation is written as ever, now and then keeping the states.  From the
// last pulse to the first each step is then written once more on a tape, whose
// entries say how a result moves with what it was made of, and walked back: no
// effect has a second set of formulas.  The states before a pulse come from
// what was kept, a stretch of pulses at a time (BlochSim's
// _layout_real_vjp.hpp).

// Numbers per pulse, then per sample.  Keep in step with src/mrlang/_adjoint.py.
enum { BY_TIME, BY_FLIP, BY_PHASE, BY_EFFICIENCY, BY_MOMENT, BY_WINDING, BY_LEAVING, PER_PULSE };
enum { BY_DELAY, BY_TURN, BY_SWAY, BY_LOSS, PER_SAMPLE };
// Rows of the gradient by the tissue.
enum { OF_T1, OF_T2, OF_B1, OF_B0, OF_EFFICIENCY, OF_DIFFUSION, OF_VELOCITY, TISSUE };

/// Which side of the states, or of the cotangents, holds the present ones.
Value Emitter::atSide(Value of) {
  return unroll ? m.index(0)
                : b.create<memref::LoadOp>(loc, of, ValueRange{m.index(0)}).getResult();
}

/// The first `held` orders of the states, to where they are kept.
void Emitter::keep(Value slot, Value held) {
  Value now = atSide(side), start = m.imul(m.imul(slot, m.index(comps)), op.getStates());
  for (int c = 0; c < comps; ++c)
    walk(m.index(0), held, [&](Value k) {
      Value at = m.iadd(m.iadd(start, m.imul(m.index(c), op.getStates())), k);
      Value v = load(now, c, k);
      if (m.lanes == 1) // the threads' side by side
        b.create<memref::StoreOp>(loc, v, op.getKept(), ValueRange{at, room});
      else
        b.create<vector::StoreOp>(loc, v, op.getKept(),
                                  ValueRange{room, m.imul(at, m.index(m.lanes))});
    });
}

/// Order `k` of a component from what is kept in `slot`.
Value Emitter::kept(Value slot, int comp, Value k) {
  Value at = m.iadd(m.imul(m.iadd(m.imul(slot, m.index(comps)), m.index(comp)), op.getStates()), k);
  if (m.lanes == 1)
    return b.create<memref::LoadOp>(loc, op.getKept(), ValueRange{at, room});
  return b.create<vector::LoadOp>(loc, cast<VectorType>(m.number()), op.getKept(),
                                  ValueRange{room, m.imul(at, m.index(m.lanes))});
}

/// The states were dephased in place: once more those that a sample may see.
void Emitter::unshift(Value slot, Value held) {
  for (int set = 0; set < banks; ++set)
    for (int t = 0; t < parts; ++t)
      for (int64_t k = 0; k <= GHOSTS; ++k) {
        int comp = component(set, t, k ? M : P);
        store(m.index(0), comp, m.index(k), m.cst(0.0));
        when(m.less(m.index(k), held),
             [&] { store(m.index(0), comp, m.index(k), kept(slot, comp, m.index(k))); });
      }
}

void Emitter::fetch(Value slot, Value held) {
  Value now = atSide(side), other = unroll ? Value() : m.isub(m.index(1), now);
  Value end = m.iadd(op.getStates(), m.index(GHOSTS));
  for (int c = 0; c < comps; ++c) {
    walk(m.index(0), held, [&](Value k) {
      store(now, c, k, kept(slot, c, k));
    });
    walk(held, end, [&](Value k) { // later pulses may have left more orders
      store(now, c, k, m.cst(0.0));
      if (other)
        store(other, c, k, m.cst(0.0));
    });
  }
  if (!unroll)
    ghosts(now);
}

template <class F> void Emitter::eachShift(Value shifts, F &&body) {
  for (int64_t by : {1, 2})
    when(b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, shifts, m.index(by)),
         [&] { body(by); });
}

/// Spoiling and dephasing in place, from `held` orders to `count`; beyond them
/// the states are zero.
void Emitter::shift(Value flags, Value shifts, Value held, Value count) {
  Value zero = m.index(0);
  auto each = [&](llvm::function_ref<void(int, int, int)> body) {
    for (int set = 0; set < banks; ++set)
      for (int t = 0; t < parts; ++t)
        body(component(set, t, P), component(set, t, M), set);
  };
  each([&](int p, int minus, int) {
    when(flag(flags, SPOIL), [&] {
      walk(zero, held, [&](Value k) {
        store(zero, p, k, m.cst(0.0)), store(zero, minus, k, m.cst(0.0));
      });
    });
  });
  eachShift(shifts, [&](int64_t by) {
    each([&](int p, int minus, int set) {
      walk(m.index(by), count, [&](Value k) {
        store(zero, p, k, load(zero, p, m.isub(k, m.index(by))));
      }, /*down=*/true);
      for (int64_t k = 0; k < by; ++k) { // what crosses zero
        Value v = load(zero, minus, m.index(by - k));
        store(zero, p, m.index(k), set % sets == 0 ? m.neg(v) : v);
      }
      walk(zero, count, [&](Value k) {
        store(zero, minus, k, within(k, by, [&](Value from) { return load(zero, minus, from); }));
      });
    });
  });
}

/// The same for the cotangents, backwards.
void Emitter::shiftBack(Value flags, Value shifts, Value held) {
  Value zero = m.index(0);
  std::swap(state, ahead);
  for (int set = 0; set < banks; ++set)
    for (int t = 0; t < parts; ++t) {
      int p = component(set, t, P), minus = component(set, t, M);
      eachShift(shifts, [&](int64_t by) {
        SmallVector<Value> crossed;
        for (int64_t k = 0; k < by; ++k)
          crossed.push_back(load(zero, p, m.index(k)));
        walk(zero, held, [&](Value k) {
          store(zero, p, k, within(k, by, [&](Value from) { return load(zero, p, from); }));
        });
        walk(m.index(by), held, [&](Value k) {
          store(zero, minus, k, load(zero, minus, m.isub(k, m.index(by))));
        }, /*down=*/true);
        store(zero, minus, zero, m.cst(0.0));
        if (by == 2)
          store(zero, minus, m.index(1), m.cst(0.0));
        for (int64_t k = 0; k < by; ++k) {
          Value to = m.index(by - k), v = load(zero, minus, to);
          store(zero, minus, to,
                set % sets == 0 ? m.sub(v, crossed[k]) : m.add(v, crossed[k]));
        }
      });
      when(flag(flags, SPOIL), [&] {
        walk(zero, held, [&](Value k) {
          store(zero, p, k, m.cst(0.0)), store(zero, minus, k, m.cst(0.0));
        });
      });
    }
  std::swap(state, ahead);
}

/// Adds the lanes to a number of the train's gradient.
void Emitter::total(Value entry, Value v) {
  if (!v)
    return;
  if (m.lanes > 1)
    v = b.create<vector::ReductionOp>(loc, vector::CombiningKind::ADD, v,
                                      arith::FastMathFlags::reassoc);
  else
    v = m.select(mine, v, m.cst(0.0));
  auto i32 = [&](int64_t c) -> Value {
    return b.create<arith::ConstantOp>(loc, b.getI32IntegerAttr(c));
  };
  for (int64_t apart = warp ? WARP / 2 : 0; apart; apart /= 2)
    v = m.add(v, b.create<gpu::ShuffleOp>(loc, v, i32(apart), i32(WARP),
                                          gpu::ShuffleMode::XOR)
                     .getShuffleResult());
  Type real = cast<MemRefType>(op.getTotals().getType()).getElementType();
  if (real != m.real)
    v = b.create<arith::ExtFOp>(loc, real, v);
  SmallVector<Value> at{group, entry};
  auto add = [&] {
    Value old = b.create<memref::LoadOp>(loc, op.getTotals(), at);
    b.create<memref::StoreOp>(loc, b.create<arith::AddFOp>(loc, old, v), op.getTotals(), at);
  };
  if (!warp)
    return add();
  Value lane = b.create<arith::RemUIOp>(loc, room, m.index(WARP));
  when(b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, lane, m.index(0)), add);
}

/// The cotangent of a row of the outputs; zero in lanes past the last voxel.
Emitter::Pair Emitter::cotangent(Value out, SmallVector<Value> row) {
  if (m.lanes == 1) {
    row.push_back(m.imul(voxel, m.index(2)));
    Value re = b.create<memref::LoadOp>(loc, out, row);
    row.back() = m.iadd(row.back(), m.index(1));
    Value im = b.create<memref::LoadOp>(loc, out, row);
    return {m.select(mine, re, m.cst(0.0)), m.select(mine, im, m.cst(0.0))};
  }
  Type wide = VectorType::get({2 * m.lanes}, m.real);
  Value none = b.create<arith::ConstantOp>(loc, b.getZeroAttr(wide));
  Value mask = b.create<vector::CreateMaskOp>(
      loc, VectorType::get({2 * m.lanes}, b.getI1Type()),
      ValueRange{m.imul(m.isub(voxels, voxel), m.index(2))});
  row.push_back(m.imul(voxel, m.index(2)));
  Value both = b.create<vector::MaskedLoadOp>(loc, wide, out, row, mask, none);
  SmallVector<int64_t> even, odd;
  for (int64_t lane = 0; lane < m.lanes; ++lane)
    even.push_back(2 * lane), odd.push_back(2 * lane + 1);
  return {b.create<vector::ShuffleOp>(loc, both, both, even),
          b.create<vector::ShuffleOp>(loc, both, both, odd)};
}

/// What sample `j`, which sees the present state, adds to the cotangents.
void Emitter::backSample(Value j) {
  Tape tape;
  written.clear(), columns.clear(), reads.clear();
  following(op.getSampleInts(), j);
  m.tape = &tape;
  sample(j);
  m.tape = nullptr;
  Value row = asIndex(table(op.getSampleInts(), j, 2));
  if (!unroll) { // rows far apart, which no processor sees coming
    Value soon = b.create<arith::MaxSIOp>(loc, m.isub(j, m.index(AHEAD)), m.index(0));
    soon = asIndex(table(op.getSampleInts(), soon, 2));
    for (int t = 0; t < parts; ++t)
      for (int64_t part : {0, 1}) {
        SmallVector<Value> at{soon};
        if (t)
          at.push_back(m.index(t - 1));
        at.push_back(m.imul(b.create<arith::MinSIOp>(
                                loc, m.iadd(voxel, m.index(part * m.lanes / 2)),
                                m.isub(voxels, m.index(1))),
                            m.index(2)));
        b.create<memref::PrefetchOp>(loc, t ? op.getJacobian() : op.getSignal(), at,
                                     /*isWrite=*/false, /*localityHint=*/3,
                                     /*isDataCache=*/true);
      }
  }
  Cotangents back(m);
  Value turned; // by the phase of the sample
  for (int t = 0; t < parts; ++t) {
    auto [re, im] = t ? cotangent(op.getJacobian(), {row, m.index(t - 1)})
                      : cotangent(op.getSignal(), {row});
    back.add(seen[t].first, re), back.add(seen[t].second, im);
    Value v = m.sub(m.mul(re, seen[t].second), m.mul(im, seen[t].first));
    turned = turned ? m.add(turned, v) : v;
  }
  back.walk(tape);

  Value shifts = asIndex(table(op.getSampleInts(), j, 1));
  Value there = atSide(aheadSide), at = m.isub(m.index(0), shifts);
  std::swap(state, ahead);
  for (int set = 0; set < banks; ++set)
    for (int t = 0; t < parts; ++t)
      if (Value c = back.of(recorded[set * parts + t])) {
        for (int64_t by = 0; unroll && by <= GHOSTS; ++by) { // no ghosts of p
          Value here = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, shifts, m.index(by));
          int comp = component(set, t, by ? M : P);
          Value some = m.select(here, by && set % sets == 0 ? m.neg(c) : c, m.cst(0.0));
          store(there, comp, m.index(by), m.add(load(there, comp, m.index(by)), some));
        }
        if (unroll)
          continue;
        Value old = load(there, component(set, t, P), at);
        store(there, component(set, t, P), at, m.add(old, c));
      }
  std::swap(state, ahead);

  Value pulses = b.create<memref::DimOp>(loc, op.getPulseInts(), 0);
  Value entry = m.iadd(m.imul(pulses, m.index(PER_PULSE)), m.imul(j, m.index(PER_SAMPLE)));
  auto by = [&](int64_t column) { return back.of(columns.lookup(column)); };
  // The time since the pulse is also what the field acts for.
  Value time = by(0);
  if (Value v = by(1))
    time = time ? m.add(time, v) : v;
  total(m.iadd(entry, m.index(BY_DELAY)), time);
  total(m.iadd(entry, m.index(BY_TURN)), turned);
  if (velocity)
    total(m.iadd(entry, m.index(BY_SWAY)), by(2)), total(m.iadd(entry, m.index(BY_LOSS)), by(3));
  toTissue(back);
}

/// From the cotangents after pulse `i` to those before it, given the states
/// before it, of which `held` orders are kept and `count` after it.
void Emitter::backPulse(Value i, Value flags, Value count, Value held) {
  Value zero = m.index(0), one = m.index(1);
  Value shifts = asIndex(table(op.getPulseInts(), i, 1)), spoils = flag(flags, SPOIL);
  Value from = atSide(side), after = atSide(aheadSide);
  Value before = unroll ? after : m.isub(one, after);

  // What the pulse does, by formulas of the table's row and the tissue.
  const auto values = op.getPulseValues();
  Tape arrival;
  written.clear(), columns.clear();
  damps = winds = Value();
  reads.clear();
  following(op.getPulseInts(), i);
  m.tape = &arrival;
  Value phase;
  if (sets == 2) { // the pulse's phase turns the frame
    Value cosine = column(values, i, 5), sine = column(values, i, 6);
    phase = m.splat(table(values, i, 5)); // stands for it
    m.note(cosine, {{phase, Tape::LESS, sine}});
    m.note(sine, {{phase, Tape::TIMES, cosine}});
  }
  Pulse q = arrive(i, flags);
  if (rests)
    for (int64_t block = 0; block < blocks(); ++block)
      for (int pool = 0; pool < longitudinal(); ++pool)
        set(rests, given(op.getExchange(), {zero, m.index(restsAt(pool, block))}),
            block * longitudinal() + pool);
  m.tape = nullptr;

  // All that the orders share.  Each adds to how the sum moves with it.
  llvm::SetVector<Value> shared;
  auto share = [&](Value v) {
    if (v && !matchPattern(v, m_Constant()))
      shared.insert(v);
  };
  for (Value v : {q.e1, q.e2, q.recovery, q.c, q.s, q.sh, q.hs, q.frameC, q.frameS,
                  q.inverted, damps, winds, q.d1, q.d2, q.flip, q.lapse,
                  q.dt, q.sway, q.wind, q.washed})
    share(v);
  llvm::SmallPtrSet<Value, 32> inCells;
  for (auto &[place, v] : written)
    inCells.insert(v);
  for (const Read &read : reads)
    if (inCells.contains(read.v))
      share(read.v);
  for (const Tape::Entry &e : arrival.entries)
    if (inCells.contains(e.result))
      share(e.result);
  assert(shared.size() <= SHARED);
  for (size_t n = 0; n < shared.size(); ++n)
    b.create<memref::StoreOp>(loc, m.cst(0.0), gains, ValueRange{m.index(n)});
  llvm::SmallSet<size_t, 32> moved; // which of them an order was turned by

  auto clear = [&](Value k) {
    for (int c = 0; c < comps; ++c)
      store(before, c, k, m.cst(0.0));
  };
  std::swap(state, ahead);
  if (unroll) // in place: the pulse gave no such orders
    walk(count, m.iadd(held, m.index(GHOSTS)), clear);
  // What samples left at the ghost orders belongs to the orders of m.
  for (int set = 0; !unroll && set < banks; ++set)
    for (int t = 0; t < parts; ++t)
      for (int64_t g = 1; g <= GHOSTS; ++g) {
        int comp = component(set, t, M);
        Value own = load(after, comp, m.index(g));
        Value ghost = load(after, component(set, t, P), m.index(-g));
        store(after, comp, m.index(g), set % sets == 0 ? m.sub(own, ghost) : m.add(own, ghost));
      }
  if (!unroll) { // orders that no state after the pulse comes from
    for (int64_t k = -GHOSTS; k < GHOSTS; ++k)
      clear(m.index(k));
    Value top = b.create<arith::MaxSIOp>(loc, count, held);
    loop(m.isub(b.create<arith::MaxSIOp>(loc, count, m.index(GHOSTS)), m.index(GHOSTS)),
         m.iadd(top, m.index(GHOSTS)), clear);
  }
  std::swap(state, ahead);
  if (unroll)
    shift(flags, shifts, held, count);

  auto order = [&](Value k, bool zeroth) {
    Tape tape;
    SmallVector<Triple> x;
    SmallVector<std::pair<int, Value>> places;
    SmallVector<Value> were, z;
    auto was = [&](int comp, Value at) {
      Value v = load(from, comp, at);
      places.push_back({comp, at}), were.push_back(v);
      return v;
    };
    Value below = unroll ? k : m.isub(k, shifts), above = unroll ? k : m.iadd(k, shifts);
    for (int set = 0; set < banks; ++set)
      for (int t = 0; t < parts; ++t) {
        Triple v{was(component(set, t, P), below), was(component(set, t, M), above),
                 was(component(set, t, Z), k)};
        x.push_back(v);
      }
    for (int i = banks * parts * 3; i < comps; ++i)
      z.push_back(was(i, k));
    m.tape = &tape;
    for (Triple &v : x)
      for (int which : {P, M})
        if (!unroll)
          v[which] = m.select(spoils, m.cst(0.0), v[which]);
    Value l;
    Pulse own = atOrder(q, k, l);
    orders(own, sets == 2, zeroth, x, z, l);
    m.tape = nullptr;

    Cotangents back(m);
    std::swap(state, ahead);
    for (int set = 0; set < banks; ++set)
      for (int t = 0; t < parts; ++t)
        for (int which : {P, M, Z})
          back.add(x[set * parts + t][which], load(after, component(set, t, which), k));
    for (int i = banks * parts * 3; i < comps; ++i)
      back.add(z[i - banks * parts * 3], load(after, i, k));
    back.walk(tape);
    for (auto [place, v] : llvm::zip(places, were))
      if (Value c = back.of(v))
        store(before, place.first, place.second, c);
      else if (unroll)
        store(before, place.first, place.second, m.cst(0.0));
    std::swap(state, ahead);
    for (auto [n, v] : llvm::enumerate(shared))
      if (Value c = back.of(v)) {
        moved.insert(n);
        Value at = m.index(n);
        Value old = b.create<memref::LoadOp>(loc, gains, ValueRange{at});
        b.create<memref::StoreOp>(loc, m.add(old, c), gains, ValueRange{at});
      }
  };
  order(zero, true);
  walk(one, count, [&](Value k) { order(k, false); });
  if (unroll)
    shiftBack(flags, shifts, held);
  else
    b.create<memref::StoreOp>(loc, before, aheadSide, ValueRange{zero});

  // And on to the table and the tissue.
  Cotangents back(m);
  for (auto [n, v] : llvm::enumerate(shared))
    if (moved.contains(n))
      back.add(v, b.create<memref::LoadOp>(loc, gains, ValueRange{m.index(n)}));
  back.walk(arrival);
  Value entry = m.imul(i, m.index(PER_PULSE));
  auto by = [&](int64_t c) { return back.of(columns.lookup(c)); };
  Value time = by(0); // the field acts as long as relaxation
  if (Value v = by(7))
    time = time ? m.add(time, v) : v;
  auto put = [&](int64_t at, Value v) { total(m.iadd(entry, m.index(at)), v); };
  put(BY_TIME, time), put(BY_FLIP, by(1));
  put(BY_PHASE, phase ? back.of(phase) : Value());
  if (Value v = by(2)) // the table holds minus an inversion's own efficiency
    put(BY_EFFICIENCY, m.select(flag(flags, INVERT), m.neg(v), m.cst(0.0)));
  if (velocity) {
    const int64_t wound = mix ? 10 : shaped ? 9 : 8;
    put(BY_WINDING, by(wound)), put(BY_MOMENT, by(wound + 1)), put(BY_LEAVING, by(wound + 2));
  }
  toTissue(back);
  written.clear();
}

/// Adds what a step says of the tissue to the voxels' sums.
void Emitter::toTissue(const Cotangents &back) {
  const std::array<Value, TISSUE> of{rate1, rate2, b1, b0, efficiency, diffusion, velocity};
  for (int p = 0; p < TISSUE; ++p)
    if (Value c = of[p] ? back.of(of[p]) : Value())
      set(bySums, m.add(get(bySums, p), c), p);
  giveReads(back);
}

/// Adds a gradient to one by a map the kernel is given.
void Emitter::give(Value map, ArrayRef<Value> leading, Value v) {
  bool shims = map == op.getShims();
  Value to = shims ? op.getByShims() : op.getByExchange();
  SmallVector<Value> at(leading);
  at.push_back(voxel);
  if (m.lanes == 1)
    return when(mine, [&] {
      Value old = b.create<memref::LoadOp>(loc, to, at);
      b.create<memref::StoreOp>(loc, m.add(old, v), to, at);
    });
  auto type = cast<VectorType>(m.number());
  if (!shims) { // padded to whole vectors
    Value old = b.create<vector::LoadOp>(loc, type, to, at);
    b.create<vector::StoreOp>(loc, m.add(old, v), to, at);
    return;
  }
  Value mask = inside();
  Value old = b.create<vector::MaskedLoadOp>(loc, type, to, at, mask, m.cst(0.0));
  b.create<vector::MaskedStoreOp>(loc, to, at, mask, m.add(old, v));
}

/// Which lanes hold a voxel of their own.
Value Emitter::inside() {
  return b.create<vector::CreateMaskOp>(loc, VectorType::get({m.lanes}, b.getI1Type()),
                                        ValueRange{m.isub(voxels, voxel)});
}

/// Adds what a step says of the tissue and of the maps it read.
void Emitter::giveReads(const Cotangents &back) {
  for (const Read &read : reads)
    if (Value c = back.of(read.v))
      give(read.map, read.at, c);
  reads.clear();
}

void Emitter::back() {
  Value zero = m.index(0), one = m.index(1);
  bySums = cell(TISSUE), gains = cell(SHARED);
  if (!unroll)
    memory.cells = cell(Math::REMEMBERED);
  for (int p = 0; p < TISSUE; ++p)
    set(bySums, m.cst(0.0), p);
  if (unroll) {
    ahead = cell(comps * row());
    for (int c = 0; c < comps; ++c)
      walk(zero, m.index(row()), [&](Value k) {
        b.create<memref::StoreOp>(loc, m.cst(0.0), ahead, ValueRange{slot(zero, c, k)});
      });
  } else {
    Value size = m.imul(stride, m.index(2 * comps));
    ahead = b.create<memref::AllocaOp>(
        loc, MemRefType::get({ShapedType::kDynamic}, m.number()), size);
    loop(zero, size, [&](Value i) {
      b.create<memref::StoreOp>(loc, m.cst(0.0), ahead, i);
    });
    aheadSide = b.create<memref::AllocaOp>(loc, MemRefType::get({1}, b.getIndexType()));
    b.create<memref::StoreOp>(loc, zero, aheadSide, ValueRange{zero});
  }

  if (mix) { // with what each pool holds at rest where that grows back
    rates = cell(blocks() * width());
    Value row = m.isub(b.create<memref::DimOp>(loc, op.getExchange(), 0), one);
    for (int64_t j = 0, n = longitudinal(); j < blocks() * width(); ++j) {
      const int64_t at = j % width();
      set(rates, operators(at >= n * n && at < n * n + n ? zero : row, j), j);
    }
  }

  Value rows = b.create<memref::DimOp>(loc, op.getPulseInts(), 0);
  Value stretch = op.getStretch();
  Value last = b.create<arith::DivUIOp>(loc, m.isub(rows, one), stretch);
  auto entry = [&](Value i, int64_t c) { return table(op.getPulseInts(), i, c); };
  auto clamped = [&](Value i) { return b.create<arith::MaxSIOp>(loc, i, zero); };
  /// The orders held before pulse i: at rest one.
  auto before = [&](Value i) -> Value {
    return b.create<arith::SelectOp>(loc, m.less(zero, i),
                                     asIndex(entry(clamped(m.isub(i, one)), 3)), one);
  };
  auto same = [&](Value x, Value y) -> Value {
    return b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, x, y);
  };
  auto bits = [&](int32_t v) -> Value {
    return b.create<arith::ConstantOp>(loc, b.getI32IntegerAttr(v));
  };
  /// `anew`: whether cells hold what another pulse than the last left.
  auto forward = [&](Value i, Value anew) {
    Value flags = entry(i, 0);
    if (anew)
      flags = b.create<arith::OrIOp>(
          loc, flags, b.create<arith::SelectOp>(loc, anew, bits(NEW_INTERVAL | NEW_FLIP),
                                                bits(0)));
    play(i, arrive(i, flags), flags);
  };
  Value upto = m.imul(last, stretch);
  auto isTrue = [&]() -> Value { return b.create<arith::ConstantIntOp>(loc, 1, 1); };
  auto pick = [&](Value which, Value x, Value y) -> Value {
    return b.create<arith::SelectOp>(loc, which, x, y);
  };
  // First once through the train, keeping the states where a stretch begins; then
  // a stretch after the other, from the last, played again and walked back.  On a
  // processor in one loop, so that the pulse is written once.  On a card the
  // cotangents would take registers all the way.
  if (unroll) {
    loop(zero, last, [&](Value part) {
      Value from = m.imul(part, stretch);
      keep(part, before(from));
      loop(from, m.iadd(from, stretch), [&](Value i) { forward(i, {}); });
    });
    keep(last, before(upto));
  }
  loop(unroll ? one : zero, m.iadd(last, m.index(2)), [&](Value n) {
    Value again = unroll ? isTrue() : m.less(zero, n), part = m.isub(m.iadd(last, one), n);
    Value from = pick(again, m.imul(part, stretch), zero);
    Value to = pick(again, b.create<arith::MinSIOp>(loc, m.iadd(from, stretch), rows), upto);
    auto slot = [&](Value i) { return m.iadd(m.iadd(last, one), m.isub(i, from)); };
    when(again, [&] { fetch(part, before(from)); });
    loop(from, to, [&](Value i) {
      Value begins = same(b.create<arith::RemUIOp>(loc, i, stretch), zero);
      when(b.create<arith::OrIOp>(loc, again, begins), [&] {
        keep(pick(again, slot(i), b.create<arith::DivUIOp>(loc, i, stretch)), before(i));
      });
      forward(i, b.create<arith::AndIOp>(loc, again, same(i, from)));
    });
    if (!unroll)
      when(same(n, zero), [&] { keep(last, before(upto)); });
    // Empty the first time.
    loop(pick(again, zero, m.isub(to, from)), m.isub(to, from), [&](Value n) {
      Value i = m.isub(m.isub(to, one), n), held = before(i);
      Value first = entry(i, 4), end = asIndex(entry(i, 2));
      // The present state is the one after pulse i.
      loop(zero, m.isub(end, asIndex(first)),
           [&](Value j) { backSample(m.isub(m.isub(end, one), j)); });
      fetch(slot(i), held);
      Value next = b.create<arith::MinSIOp>(loc, m.iadd(i, one), m.isub(rows, one));
      renewed = b.create<arith::AndIOp>(loc, m.less(zero, n),
                                        flag(entry(next, 0), NEW_INTERVAL));
      backPulse(i, entry(i, 0), asIndex(entry(i, 3)), held);
      if (unroll)
        unshift(slot(i), held);
    });
  });

  // The train began with every pool at rest.
  if (mix) {
    Value now = atSide(aheadSide);
    std::swap(state, ahead);
    for (int pool = 0; pool < longitudinal(); ++pool)
      for (int t = 0; t < parts; ++t)
        if (t == 0 || derivative(t))
          give(op.getExchange(), {zero, m.index(restsAt(pool, derivative(t)))},
               load(now, pool < pools ? component(pool * sets, t, Z) : bound(0, t), zero));
    std::swap(state, ahead);
  }
  // The rates are 1000 over the times.
  Value mask = m.lanes == 1 ? mine : inside();
  for (int p = 0; p < TISSUE; ++p) {
    Value v = get(bySums, p);
    if (p == OF_T1 || p == OF_T2) {
      Value rate = p == OF_T1 ? rate1 : rate2;
      v = rate ? m.neg(m.mul(v, m.mul(m.mul(rate, rate), m.cst(1e-3)))) : v;
    }
    SmallVector<Value> at{m.index(p), voxel};
    if (m.lanes == 1)
      when(mine, [&] { b.create<memref::StoreOp>(loc, v, op.getByTissue(), at); });
    else
      b.create<vector::MaskedStoreOp>(loc, op.getByTissue(), at, mask, v);
  }
}

struct LowerEPGPass : PassWrapper<LowerEPGPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerEPGPass)
  LowerEPGPass() = default;
  LowerEPGPass(const LowerEPGPass &other) : PassWrapper(other) {}

  Option<int64_t> lanes{*this, "lanes",
                        llvm::cl::desc("Voxels per vector (1: scalar code)"),
                        llvm::cl::init(1)};
  Option<bool> unroll{*this, "unroll-orders",
                      llvm::cl::desc("Keep the orders in registers"),
                      llvm::cl::init(false)};
  Option<bool> vectors{*this, "threads-as-lanes",
                       llvm::cl::desc("A CPU's vector for the threads that share a voxel"),
                       llvm::cl::init(false)};

  StringRef getArgument() const final { return "mri-lower-epg"; }
  StringRef getDescription() const final {
    return "Lower mri.epg to a parallel loop over voxels";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, func::FuncDialect, LLVM::LLVMDialect,
                    math::MathDialect, memref::MemRefDialect, scf::SCFDialect,
                    vector::VectorDialect>();
  }

  /// On a CPU the body is a function of its own, called once per vector of
  /// voxels: its stack buffers then live in a function's entry and are
  /// released when it returns, whatever thread runs the loop.
  void outline(OpBuilder &b, EPGOp op, Value voxel, Value voxels,
               ArrayRef<Value> sums = {}) {
    Location loc = op.getLoc();
    SmallVector<Value> args{voxel, voxels};
    args.append(sums.begin(), sums.end());
    const size_t own = args.size();
    args.append(op->operand_begin(), op->operand_end());
    auto parent = op->getParentOfType<func::FuncOp>();
    OpBuilder top(parent);
    auto fn = top.create<func::FuncOp>(
        loc, (parent.getName() + "_voxels").str(),
        top.getFunctionType(ValueRange(args).getTypes(), {}));
    fn.setPrivate();
    fn->setAttr("llvm.linkage", LLVM::LinkageAttr::get(b.getContext(),
                                                       LLVM::Linkage::Internal));
    Block *entry = fn.addEntryBlock();
    OpBuilder inner = OpBuilder::atBlockBegin(entry);
    auto copy = cast<EPGOp>(inner.clone(*op));
    copy->setOperands(entry->getArguments().drop_front(own));
    inner.setInsertionPoint(copy);
    Emitter emitter(inner, copy, lanes, unroll || copy.getPeriod(), entry->getArgument(1));
    if (!sums.empty())
      emitter.addTo(entry->getArgument(2), entry->getArgument(3));
    emitter.run(entry->getArgument(0));
    copy.erase();
    inner.setInsertionPointToEnd(entry);
    inner.create<func::ReturnOp>(loc);
    b.create<func::CallOp>(loc, fn, args);
  }

  /// The voxels in as many groups as `totals` has rows, so that the sums do not
  /// depend on the threads, of which each has a row of `kept`.
  void backInGroups(OpBuilder &b, EPGOp op, Value voxels) {
    Location loc = op.getLoc();
    auto index = [&](int64_t v) -> Value {
      return b.create<arith::ConstantIndexOp>(loc, v);
    };
    Value zero = index(0), one = index(1), wide = index(lanes);
    Value groups = b.create<memref::DimOp>(loc, op.getTotals(), 0);
    Value threads = b.create<memref::DimOp>(loc, op.getKept(), 0);
    Value vectors = b.create<arith::DivUIOp>(
        loc, b.create<arith::AddIOp>(loc, voxels, index(lanes - 1)), wide);
    /// The loop over part `i` of `n` equal ones of `all`.
    auto part = [&](Value all, Value i, Value n) {
      auto start = [&](Value i) -> Value {
        return b.create<arith::DivUIOp>(loc, b.create<arith::MulIOp>(loc, all, i), n);
      };
      auto loop = b.create<scf::ForOp>(loc, start(i),
                                       start(b.create<arith::AddIOp>(loc, i, one)), one);
      b.setInsertionPointToStart(loop.getBody());
      return loop.getInductionVar();
    };
    OpBuilder::InsertionGuard guard(b);
    auto all = b.create<scf::ParallelOp>(loc, ValueRange{zero}, ValueRange{threads},
                                         ValueRange{one});
    b.setInsertionPointToStart(all.getBody());
    Value thread = all.getInductionVars()[0];
    Value group = part(groups, thread, threads);
    Value vector = part(vectors, group, groups);
    outline(b, op, b.create<arith::MulIOp>(loc, vector, wide), voxels, {group, thread});
  }

  void runOnOperation() override {
    SmallVector<EPGOp> ops;
    getOperation().walk([&](EPGOp op) { ops.push_back(op); });
    for (EPGOp op : ops) {
      if (unroll && op.getCapacity() < 1) {
        op.emitError("orders in registers need a capacity");
        return signalPassFailure();
      }
      OpBuilder b(op);
      Location loc = op.getLoc();
      Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
      int64_t spread = unroll ? op.getSpread() : 0;
      bool warps = spread && !vectors;
      Value step = b.create<arith::ConstantIndexOp>(loc, spread ? 1 : lanes);
      // The signal is interleaved complex, two numbers per voxel.
      Value voxels = b.create<arith::DivUIOp>(
          loc, b.create<memref::DimOp>(loc, op.getSignal(), 1),
          b.create<arith::ConstantIndexOp>(loc, 2));
      Value all = voxels, shared; // what threads or groups of them simulate
      if (Emitter::averages(op))
        all = b.create<arith::MulIOp>(loc, voxels,
                                      b.create<memref::DimOp>(loc, op.getProfile(), 0));
      Value count = all;
      if (warps) { // whole blocks, so that no thread of a warp stays away
        auto index = [&](int64_t v) -> Value {
          return b.create<arith::ConstantIndexOp>(loc, v);
        };
        shared = index(spread);
        Value threads = b.create<arith::MulIOp>(loc, all, shared);
        Value blocks = b.create<arith::DivUIOp>(
            loc, b.create<arith::AddIOp>(loc, threads, index(BLOCK - 1)), index(BLOCK));
        count = b.create<arith::MulIOp>(loc, blocks, index(BLOCK));
      }
      if (op.getTotals() && lanes == 1) { // a thread each, on a card in whole blocks
        auto index = [&](int64_t v) -> Value {
          return b.create<arith::ConstantIndexOp>(loc, v);
        };
        if (!vectors)
          count = b.create<arith::MulIOp>(
              loc,
              b.create<arith::DivUIOp>(
                  loc, b.create<arith::AddIOp>(loc, voxels, index(BLOCK - 1)), index(BLOCK)),
              index(BLOCK));
        auto loop = b.create<scf::ParallelOp>(loc, ValueRange{zero}, ValueRange{count},
                                              ValueRange{step});
        b.setInsertionPointToStart(loop.getBody());
        Value number = loop.getInductionVars()[0];
        Value last = b.create<arith::SubIOp>(loc, voxels, index(1));
        Emitter emitter(b, op, 1, true, voxels);
        emitter.addTo(number, !vectors);
        emitter.run(b.create<arith::MinSIOp>(loc, number, last));
        op.erase();
        continue;
      }
      if (op.getTotals()) {
        backInGroups(b, op, voxels);
        op.erase();
        continue;
      }
      auto loop = b.create<scf::ParallelOp>(loc, ValueRange{zero}, ValueRange{count},
                                            ValueRange{step});
      b.setInsertionPointToStart(loop.getBody());
      Value voxel = loop.getInductionVars()[0];
      if (warps)
        Emitter(b, op, 1, true, voxels, b.create<arith::RemUIOp>(loc, voxel, shared))
            .run(b.create<arith::DivUIOp>(loc, voxel, shared));
      else if (unroll)
        Emitter(b, op, lanes, unroll, voxels).run(voxel);
      else
        outline(b, op, voxel, voxels);
      op.erase();
    }
  }
};

/// Stack buffers of fixed size move to the entry of the GPU function that
/// uses them, which is where LLVM turns them into registers.
struct HoistAllocasPass
    : PassWrapper<HoistAllocasPass, OperationPass<gpu::GPUModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(HoistAllocasPass)
  StringRef getArgument() const final { return "mri-hoist-allocas"; }
  StringRef getDescription() const final {
    return "Move fixed-size stack buffers to the entry of their GPU function";
  }
  void runOnOperation() override {
    getOperation().walk([](gpu::GPUFuncOp fn) {
      SmallVector<memref::AllocaOp> allocas;
      fn.walk([&](memref::AllocaOp op) {
        if (op.getType().hasStaticShape())
          allocas.push_back(op);
      });
      Block &entry = fn.getBody().front();
      for (memref::AllocaOp op : allocas)
        op->moveBefore(&entry, entry.begin());
    });
  }
};

} // namespace

void mrlang::mri::registerEPGPasses() {
  PassRegistration<LowerEPGPass>();
  PassRegistration<HoistAllocasPass>();
}
