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
  NEW_TIME = 1,     // (samples) the time is not the previous sample's
  NEW_LAPSE = 2,    // (samples) nor is the unrefocused time
};

// Coefficients of a temporal basis kept in registers on a GPU.
constexpr int64_t COEFFICIENTS = 8;
// Orders a GPU keeps in registers.  With more, or with several pools, they
// go to the thread's stack and the passes are loops.
constexpr int64_t REGISTERS = 24;
// Threads in a block: the tile size of the card's pipeline (_compile.py).
constexpr int64_t BLOCK = 128;
constexpr double TWO_PI = 6.283185307179586;

/// Arithmetic on the number type (a scalar, or a vector of lanes).
struct Math {
  OpBuilder &b;
  Location loc;
  FloatType real;
  int64_t lanes;

  Type number() const {
    return lanes > 1 ? Type(VectorType::get({lanes}, real)) : Type(real);
  }
  Type integer() const {
    Type i32 = b.getI32Type();
    return lanes > 1 ? Type(VectorType::get({lanes}, i32)) : i32;
  }
  arith::FastMathFlagsAttr fast() const {
    return arith::FastMathFlagsAttr::get(b.getContext(),
                                         arith::FastMathFlags::contract);
  }
  Value cst(double v) const {
    TypedAttr a = b.getFloatAttr(real, v);
    if (lanes > 1)
      a = SplatElementsAttr::get(cast<ShapedType>(number()), a);
    return b.create<arith::ConstantOp>(loc, a);
  }
  Value icst(int32_t v) const {
    TypedAttr a = b.getI32IntegerAttr(v);
    if (lanes > 1)
      a = SplatElementsAttr::get(cast<ShapedType>(integer()), a);
    return b.create<arith::ConstantOp>(loc, a);
  }
  Value index(int64_t v) const {
    return b.create<arith::ConstantIndexOp>(loc, v);
  }
  Value splat(Value scalar) const {
    return lanes > 1
               ? Value(b.create<vector::BroadcastOp>(loc, number(), scalar))
               : scalar;
  }
  Value mul(Value x, Value y) const { return b.create<arith::MulFOp>(loc, x, y, fast()); }
  Value add(Value x, Value y) const { return b.create<arith::AddFOp>(loc, x, y, fast()); }
  Value sub(Value x, Value y) const { return b.create<arith::SubFOp>(loc, x, y, fast()); }
  /// |x|, spelled out: math.absf becomes a library call on a card.
  Value magnitude(Value x) {
    Value below = b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OLT, x, cst(0.0));
    return b.create<arith::SelectOp>(loc, below, neg(x), x);
  }
  Value neg(Value x) const { return b.create<arith::NegFOp>(loc, x); }
  Value mad(Value x, Value y, Value z) const { return add(mul(x, y), z); }

  Value iadd(Value x, Value y) const { return b.create<arith::AddIOp>(loc, x, y); }
  Value isub(Value x, Value y) const { return b.create<arith::SubIOp>(loc, x, y); }
  Value imul(Value x, Value y) const { return b.create<arith::MulIOp>(loc, x, y); }
  Value less(Value x, Value y) const {
    return b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, x, y);
  }
  Value select(Value c, Value x, Value y) const {
    return b.create<arith::SelectOp>(loc, c, x, y);
  }

  /// exp(x) and exp(x) - 1 for x <= 0.  The second keeps its accuracy near
  /// zero, where the first loses the difference.
  std::pair<Value, Value> expAndExpm1(Value x) const {
    if (!real.isF32()) {
      Value e = b.create<math::ExpOp>(loc, x);
      return {e, b.create<math::ExpM1Op>(loc, x)};
    }
    // Not arith.maximumf: on a card that is max.NaN, which needs sm_80.
    // Written like this a NaN still comes out as one.
    x = select(b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OLT, x, cst(-87.0)),
               cst(-87.0), x);
    Value n = b.create<arith::FPToSIOp>(
        loc, integer(), sub(mul(x, cst(1.44269504088896341)), cst(0.5)));
    Value nf = b.create<arith::SIToFPOp>(loc, number(), n);
    Value r = sub(sub(x, mul(nf, cst(0.693359375))), mul(nf, cst(-2.12194440e-4)));
    Value y = cst(1.9875691500e-4);
    for (double c : {1.3981999507e-3, 8.3334519073e-3, 4.1665795894e-2,
                     1.6666665459e-1, 5.0000001201e-1})
      y = mad(y, r, cst(c));
    Value small = add(mul(y, mul(r, r)), r); // exp(r) - 1
    Value bits = b.create<arith::ShLIOp>(loc, iadd(n, icst(127)), icst(23));
    Value scale = b.create<arith::BitcastOp>(loc, number(), bits);
    // 2^n (small + 1) - 1 = 2^n small + (2^n - 1), exact in its last term.
    Value scaled = mul(scale, small);
    return {add(scaled, scale), add(scaled, sub(scale, cst(1.0)))};
  }

  std::pair<Value, Value> sincos(Value x) const {
    if (!real.isF32())
      return {b.create<math::SinOp>(loc, x), b.create<math::CosOp>(loc, x)};
    Value half = select(b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OLT, x, cst(0.0)),
                        cst(-0.5), cst(0.5));
    Value q = b.create<arith::FPToSIOp>(
        loc, integer(), add(mul(x, cst(0.636619772367581343)), half));
    Value qf = b.create<arith::SIToFPOp>(loc, number(), q);
    Value r = sub(sub(x, mul(qf, cst(1.5703125))), mul(qf, cst(4.83826794896619e-4)));
    Value z = mul(r, r);
    Value s = mad(mad(cst(-1.9515295891e-4), z, cst(8.3321608736e-3)), z,
                  cst(-1.6666654611e-1));
    s = add(mul(mul(s, z), r), r);
    Value c = mad(mad(cst(2.443315711809948e-5), z, cst(-1.388731625493765e-3)), z,
                  cst(4.166664568298827e-2));
    c = add(sub(mul(mul(c, z), z), mul(z, cst(0.5))), cst(1.0));
    auto bit = [&](Value v, int32_t mask) {
      return b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne,
                                     b.create<arith::AndIOp>(loc, v, icst(mask)),
                                     icst(0)).getResult();
    };
    Value odd = bit(q, 1);
    Value sine = select(odd, c, s), cosine = select(odd, s, c);
    return {select(bit(q, 2), neg(sine), sine),
            select(bit(iadd(q, icst(1)), 2), neg(cosine), cosine)};
  }
};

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
  return a.v ? Symbol{emit->b.create<arith::DivFOp>(emit->loc, a.v, b.v, emit->fast())}
             : a;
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
  if (emit->lanes > 1)
    return {emit->b.create<math::SqrtOp>(emit->loc, x.value())};
  // By name: math.sqrt becomes a library call on a card.
  auto name = emit->b.getStringAttr(emit->real.isF32() ? "llvm.sqrt.f32" : "llvm.sqrt.f64");
  return {emit->b
              .create<LLVM::CallIntrinsicOp>(emit->loc, TypeRange{emit->real}, name,
                                             ValueRange{x.value()},
                                             LLVM::FastmathFlagsAttr::get(
                                                 emit->b.getContext(), {}))
              .getResult(0)};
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
        semisolid(op.getExchange() && op.getSemisolid()), banks(sets * pools),
        comps(sets * parts * (3 * pools + semisolid)),
        spread(unroll ? op.getSpread() : 0),
        looped(unroll && !spread && (op.getExchange() || op.getCapacity() > REGISTERS)),
        m{b, loc,
          cast<FloatType>(cast<MemRefType>(op.getT1().getType()).getElementType()),
          spread ? (place ? 1 : spread) : lanes},
        thread(place) {}

  void run(Value voxel);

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

  // -- storage --------------------------------------------------------------
  // Everything mutable lives in stack buffers of numbers.  On a GPU all
  // their indices are constants and they become registers.
  Value cell(int64_t n = 1) {
    return b.create<memref::AllocaOp>(loc, MemRefType::get({n}, m.number()));
  }
  Value get(Value buffer, int64_t at = 0) {
    return b.create<memref::LoadOp>(loc, buffer, ValueRange{m.index(at)});
  }
  void set(Value buffer, Value v, int64_t at = 0) {
    b.create<memref::StoreOp>(loc, v, buffer, ValueRange{m.index(at)});
  }
  /// Pools that precess follow each other as further pairs of sets.
  int component(int set, int part, int which) const {
    return (set * parts + part) * 3 + which;
  }
  int bound(int set, int part) const {
    return banks * parts * 3 + set * parts + part;
  }
  /// Address of order `k` (an index value) of a component in buffer `side`.
  Value slot(Value side, int comp, Value k) {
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
    return get(state, comp * row() + k);
  }
  void store(int comp, int64_t k, Value v) {
    set(state, v, comp * row() + k);
  }
  // Stacked orders end with GHOSTS that stay zero.
  int64_t row() { return slots() + (looped ? GHOSTS : 0); }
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
  Value resting(Value v) { return spread ? m.mul(v, first) : v; }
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
  template <typename F> void loop(Value from, Value to, F &&body) {
    auto nest = b.create<scf::ForOp>(loc, from, to, m.index(1));
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(nest.getBody());
    body(nest.getInductionVar());
  }

  // -- tissue maps and outputs ----------------------------------------------
  Value gather(Value map, ArrayRef<Value> leading = {});
  void write(Value out, SmallVector<Value> row, Value re, Value im);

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
    return longitudinal() * (longitudinal() + 1) + 2 * pools * pools;
  }
  int derivative(int part) const { // of the operators; 0 is none
    int64_t of = part > 0 ? wrt[part - 1] : 0;
    return of >= POOLS && of < VELOCITY ? of - POOLS + 1 : 0;
  }
  Value operators(Value row, int64_t entry);
  int64_t blocks() const { // of operators: their values, then derivatives
    int64_t n = 1;
    for (int t = 1; t < parts; ++t)
      n += derivative(t) > 0;
    return n;
  }
  template <class F> void closedForms(F &&body);
  void formOperators(Value seconds);
  void formSampled(Value seconds);
  void formShares();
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
    return {stays, b.create<arith::DivFOp>(loc, m.select(some, slope, zero), safe)};
  }
  bool by(int64_t property) const { return llvm::is_contained(wrt, property); }
  void pulseOnCPU(const Pulse &q, Value flags, Value shifts, Value count);
  void pulseOnStack(const Pulse &q, Value flags, Value shifts, Value count);
  void pulseOnGPU(const Pulse &q, Value flags, Value shifts);
  void pulseSpread(const Pulse &q, Value flags, Value shifts);
  void sample(Value j);
  void compare(Value row, SmallVector<Pair> v);
  void finishPart(Value part, Value all);

  OpBuilder &b;
  EPGOp op;
  Location loc;
  bool unroll;
  Value voxels;
  SmallVector<int64_t> wrt;
  int sets, parts, pools;
  bool semisolid;
  int banks, comps;
  int64_t spread;
  bool looped;
  Math m;
  Value thread;       // of a spread voxel, on a card
  Value place, first; // spread: the thread's number, and 1 in the zeroth, else 0
  Value mine;         // spread: whether this thread writes the voxel's results
  Value position, positions; // across the slice, where their mean is taken

  Value voxel, state, stride, side, lower;
  Value rate1, rate2, slope1, slope2, b1;
  Value b0, efficiency, rate3, slope3, diffusion, velocity;
  Value relax, turn, decay; // cells: { e1, e2, recovery, d1, d2 }, ...
  Value shaped; // cells: the rotation of a shaped pulse, then its derivative
  Value spin, lapse;        // cos and sin of the precession; of a sample
  Value damp;               // CPU: { longitudinal, transverse } per order
                            // GPU: { exp(-b), exp(-2 b), exp(-b / 3) }
  Value winding;            // GPU: { cos, sin } of one order; else of each
  Value mix, mixed; // cells: operators of the interval; of a sample, summed
  Value rests;      // cells: what every pool holds at rest, by block
  Value absorb;     // cells: what the semisolid pool keeps, by B1, by B0
  Value sums;               // coefficients on the temporal basis
  Value rows;               // how many of them
  Value products;           // of a fit: see `compare`
};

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

/// The rotation of pulse `i` at the voxel's flip, by cubic Hermite between
/// the knots of its shape's table.
void Emitter::readShape(Value i, Value flags) {
  Value table3 = op.getProfile();
  auto value = [&](int64_t j) { return m.splat(table(op.getPulseValues(), i, j)); };
  auto branch = b.create<scf::IfOp>(loc, flag(flags, FIXED), true);
  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(branch.thenBlock());
  for (int64_t at = 0; at < 2 * SHAPED; ++at)
    set(shaped, m.cst(at == AA ? 1.0 : 0.0), at);
  Value inverts = flag(flags, INVERT), cosine = value(2);
  set(shaped, m.select(inverts, m.mul(cosine, efficiency), cosine), KEEP);
  set(turn, m.select(inverts, cosine, m.cst(0.0)), 3);

  b.setInsertionPointToStart(branch.elseBlock());
  set(turn, m.cst(0.0), 3);
  Value shape = asIndex(table(op.getPulseInts(), i, 5));
  Value bins = b.create<memref::DimOp>(loc, table3, positions ? 2 : 1);
  Value perRadian = value(8), flip = value(1);
  Value across = value(5), along = value(6); // of the pulse's phase
  if (op.getShims()) { // the voxel's own drive (BlochSim's transmit rows)
    Value row = m.imul(asIndex(table(op.getPulseInts(), i, mix ? 7 : 6)), m.index(3));
    flip = m.mul(flip, gather(op.getShims(), {row}));
    Value c = gather(op.getShims(), {m.iadd(row, m.index(1))});
    Value s = gather(op.getShims(), {m.iadd(row, m.index(2))});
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
  at = m.select(below(at, m.cst(0.0)), m.cst(0.0), at);
  Value knot = b.create<arith::FPToSIOp>(loc, m.integer(), at);
  Value top = b.create<arith::IndexCastOp>(loc, b.getI32Type(), m.isub(bins, m.index(2)));
  if (m.lanes > 1)
    top = b.create<vector::BroadcastOp>(loc, m.integer(), top);
  knot = m.select(m.less(top, knot), top, knot);
  Value u = m.sub(at, b.create<arith::SIToFPOp>(loc, m.number(), knot));
  Value u2 = m.mul(u, u), u3 = m.mul(u2, u);
  Value step = b.create<arith::DivFOp>(loc, m.cst(1.0), perRadian);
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

/// An entry of the pools' operators for these voxels.
Value Emitter::operators(Value row, int64_t entry) {
  SmallVector<Value> at{row, m.index(entry), voxel};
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
  if (semisolid && pools > 1)
    of(mrlang_pools::Pools<1, true>{});
  else if (semisolid)
    of(mrlang_pools::Pools<0, true>{});
  else
    of(mrlang_pools::Pools<1, false>{});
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
  });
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
/// `z` the semisolid one per set and part.
void Emitter::exchange(SmallVectorImpl<Triple> &x, SmallVectorImpl<Value> &z,
                       bool zeroth) {
  int n = longitudinal(), w = width();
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
  if (velocity || diffusion)
    along(q, inflow, z, order, rest(pools));
  Value kept = get(absorb, 0);
  for (int set = 0; set < sets; ++set)
    for (int t = parts - 1; t >= 0; --t) {
      Value v = m.mul(z[set * parts + t], kept);
      if (t > 0 && (wrt[t - 1] == B1 || wrt[t - 1] == B0))
        v = m.mad(z[set * parts], get(absorb, wrt[t - 1] == B1 ? 1 : 2), v);
      z[set * parts + t] = v;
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
    Pulse own = q;
    Value l;
    if (diffusion) {
      Value at = m.imul(k, m.index(2));
      Value along = b.create<memref::LoadOp>(loc, damp, ValueRange{at});
      Value across = b.create<memref::LoadOp>(loc, damp, ValueRange{m.iadd(at, m.index(1))});
      own.e1 = m.mul(q.e1, along), own.d1 = m.mul(q.d1, along);
      own.e2 = m.mul(q.e2, across), own.d2 = m.mul(q.d2, across);
      l = asNumber(k);
    }
    if (velocity)
      wound(own, k);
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
  if (sets == 2 && mix && velocity) {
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
  for (int set = 0; set < banks; ++set)
    for (int t = 0; t < parts; ++t)
      for (int64_t g = 1; g <= GHOSTS; ++g) {
        Value v = load(to, component(set, t, M), m.index(g));
        store(to, component(set, t, P), m.index(-g), set % sets == 0 ? m.neg(v) : v);
      }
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
    Pulse own = q;
    Value l;
    if (diffusion) {
      Value at = m.imul(k, m.index(2));
      Value along = b.create<memref::LoadOp>(loc, damp, ValueRange{at});
      Value across = b.create<memref::LoadOp>(loc, damp, ValueRange{m.iadd(at, one)});
      own.e1 = m.mul(q.e1, along), own.d1 = m.mul(q.d1, along);
      own.e2 = m.mul(q.e2, across), own.d2 = m.mul(q.d2, across);
      l = asNumber(k);
    }
    if (velocity)
      wound(own, k);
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
  if (sets == 1 || (mix && velocity)) // as on a CPU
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
    if (diffusion) {
      along = m.cst(1.0), across = get(damp, 2);
      alongStep = get(damp, 0), twice = acrossStep = get(damp, 1);
    }
    for (int64_t k = 0; k < n; ++k) {
      Pulse own = q;
      if (diffusion) {
        own.e1 = m.mul(q.e1, along), own.d1 = m.mul(q.d1, along);
        own.e2 = m.mul(q.e2, across), own.d2 = m.mul(q.d2, across);
        along = m.mul(along, alongStep), across = m.mul(across, acrossStep);
        alongStep = m.mul(alongStep, twice), acrossStep = m.mul(acrossStep, twice);
      }
      if (velocity) {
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
  if (sets == 2) {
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
  if (!unroll) {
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

void Emitter::sample(Value j) {
  Value flags = table(op.getSampleInts(), j, 0);
  Value shifts = asIndex(table(op.getSampleInts(), j, 1));
  auto time = [&](int64_t which) {
    return m.splat(table(op.getSampleTimes(), j, which));
  };
  when(flag(flags, NEW_TIME), [&] {
    if (mix && op.getFormed()) {
      formSampled(time(0));
    }
    if (mix && !op.getFormed()) { // the pools are recorded together: the
      // operators' columns.
      Value row = asIndex(table(op.getSampleInts(), j, 3));
      int64_t n = longitudinal(), w = width();
      for (int64_t block = 0; block < blocks(); ++block)
        for (int64_t i = 0; i < 2 * pools; ++i) {
          Value sum;
          for (int64_t pool = 0; pool < pools; ++pool) {
            Value v = operators(row, block * w + n * (n + 1) + 2 * pool * pools + i);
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
      set(decay, m.mul(m.mul(slope2, t), e), 1);
    if (by(DIFFUSION))
      set(decay, m.mul(m.mul(t, m.cst(-1.0 / 3.0)), e), 2);
  });
  // Where the states carry the field, the lapse is not the unrefocused time.
  auto unrefocused = [&] { return m.magnitude(time(velocity ? 4 : 1)); };
  if (b0)
    when(flag(flags, NEW_LAPSE), [&] {
      Value t = time(1);
      auto [cosine, sine] = precession(t, velocity ? time(2) : Value());
      Value size = unrefocused();
      Value spread = m.expAndExpm1(m.neg(m.mul(rate3, size))).first;
      set(lapse, m.mul(spread, cosine), 0);
      set(lapse, m.neg(m.mul(spread, sine)), 1);
    });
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
        for (int64_t by : {1, 2}) {
          Value w = load(component(set, t, M), by);
          v = m.select(b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                               shifts, m.index(by)),
                       set % sets == 0 ? m.neg(w) : w, v);
        }
      }
      zeroth.push_back(v);
    }
  // The zeroth order's thread alone has the sample.
  OpBuilder::InsertionGuard guard(b);
  if (thread)
    b.setInsertionPointToStart(
        b.create<scf::IfOp>(loc, mine, /*withElse=*/false).thenBlock());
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

  // Times the sample's factor.  With one set the factor holds the i that
  // turns the across-axis states into signal.
  auto contributions = [&](Value r) {
    Value fr = m.splat(b.create<memref::LoadOp>(loc, op.getFactors(),
                                                ValueRange{j, r, m.index(0)}));
    Value fi = m.splat(b.create<memref::LoadOp>(loc, op.getFactors(),
                                                ValueRange{j, r, m.index(1)}));
    if (b0) {
      Value gr = get(lapse, 0), gi = get(lapse, 1);
      Value re = m.sub(m.mul(fr, gr), m.mul(fi, gi));
      fi = m.mad(fr, gi, m.mul(fi, gr)), fr = re;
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
        Value w = m.mul(unrefocused(), slope3);
        v = {m.mad(w, out[0].first, v.first), m.mad(w, out[0].second, v.second)};
      }
      out.push_back(v);
    }
    return out;
  };
  auto tangent = [&](int t, std::pair<Value, Value> v) -> std::pair<Value, Value> {
    Value ar = gather(op.getAmplitudeRe()), ai = gather(op.getAmplitudeIm());
    Value f = gather(op.getChain(), {m.index(t - 1)});
    ar = m.mul(ar, f), ai = m.mul(ai, f);
    return {m.sub(m.mul(ar, v.first), m.mul(ai, v.second)),
            m.mad(ar, v.second, m.mul(ai, v.first))};
  };

  if (!op.getProjected()) {
    Value row = asIndex(table(op.getSampleInts(), j, 2));
    auto all = contributions(m.index(0));
    if (products)
      return compare(row, all);
    for (int t = 0; t < parts; ++t) {
      auto v = all[t];
      if (t == 0) {
        write(op.getSignal(), {row}, v.first, v.second);
      } else {
        v = tangent(t, v);
        write(op.getJacobian(), {row, m.index(t - 1)}, v.first, v.second);
      }
    }
    return;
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
  if (!unroll)
    loop(m.index(0), rows, accumulate);
  // Two halves: most bases need the first only.
  for (int64_t half = 0; unroll && half < 2; ++half)
    when(m.less(m.index(half * COEFFICIENTS / 2), rows), [&] {
      for (int64_t r = 0; r < COEFFICIENTS / 2; ++r)
        when(m.less(m.index(half * COEFFICIENTS / 2 + r), rows),
             [&] { accumulate(m.index(half * COEFFICIENTS / 2 + r)); });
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

  // Rates in 1/s from times in ms; slopes are minus their derivatives.
  Value thousand = m.cst(1000.0);
  auto rate = [&](Value map) -> Value {
    return b.create<arith::DivFOp>(loc, thousand, gather(map));
  };
  if (!op.getExchange()) { // which relaxes the pools
    rate1 = rate(op.getT1());
    rate2 = rate(op.getT2());
    slope1 = m.mul(m.mul(rate1, rate1), m.cst(1e-3));
    slope2 = m.mul(m.mul(rate2, rate2), m.cst(1e-3));
  }
  if (op.getB1())
    b1 = gather(op.getB1());
  if (op.getB0()) {
    b0 = gather(op.getB0());
    efficiency = gather(op.getEfficiency());
    rate3 = rate(op.getT2Prime());
    slope3 = m.mul(m.mul(rate3, rate3), m.cst(1e-3));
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
    absorb = cell(3);
    for (int64_t i = 0; i < 3; ++i)
      set(absorb, m.cst(i == 0 ? 1.0 : 0.0), i);
  }
  if (op.getProfile()) {
    shaped = cell(2 * SHAPED);
    for (int64_t i = 0; i < 2 * SHAPED; ++i)
      set(shaped, m.cst(0.0), i);
  }

  // The states: at rest, so that only the longitudinal zeroth order is one.
  relax = cell(6), turn = cell(4), decay = cell(4);
  if (unroll) {
    int64_t n = looped ? 0 : slots();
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
    if (looped || spread) {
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
    } else if (looped || !unroll)
      winding = looped ? cell(2 * op.getCapacity())
                       : Value(b.create<memref::AllocaOp>(
                             loc, MemRefType::get({ShapedType::kDynamic}, m.number()),
                             ValueRange{m.imul(op.getStates(), m.index(2))}));
    else
      winding = cell(2), set(winding, m.cst(1.0), 0), set(winding, m.cst(0.0), 1);
  }
  if (op.getProjected()) {
    rows = b.create<memref::DimOp>(loc, op.getFactors(), 1);
    if (unroll) {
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

  Value pulses = b.create<memref::DimOp>(loc, op.getPulseInts(), 0);
  auto play = [&](Value i) {
    Value flags = table(op.getPulseInts(), i, 0);
    Value shifts = asIndex(table(op.getPulseInts(), i, 1));
    auto value = [&](int64_t j) { return table(op.getPulseValues(), i, j); };
    const int64_t wound = mix ? 10 : shaped ? 9 : 8; // flow's three columns
    // Exponentials only where the interval changes, sines only where the
    // flip does: most trains repeat both.
    when(flag(flags, NEW_INTERVAL), [&] {
      Value dt = m.splat(value(0));
      if (mix && op.getFormed()) {
        formOperators(dt);
      } else if (mix) {
        Value row = asIndex(table(op.getPulseInts(), i, 6));
        int64_t entries = cast<MemRefType>(mix.getType()).getDimSize(0);
        for (int64_t j = 0; j < entries; ++j)
          set(mix, operators(row, j), j);
      }
      Value e1 = m.cst(1.0), e2 = e1, recovery = m.cst(0.0);
      if (!mix) {
        Value less1;
        std::tie(e1, less1) = m.expAndExpm1(m.neg(m.mul(rate1, dt)));
        e2 = m.expAndExpm1(m.neg(m.mul(rate2, dt))).first;
        recovery = m.neg(less1);
      }
      if (velocity) {
        auto [stays, washed] = staying(m.splat(value(wound + 2)));
        recovery = m.mad(e1, m.sub(m.cst(1.0), stays), recovery);
        e1 = m.mul(e1, stays), e2 = m.mul(e2, stays);
        set(relax, washed, 5);
      }
      set(relax, e1, 0);
      set(relax, e2, 1);
      set(relax, recovery, 2);
      if (by(T1))
        set(relax, m.mul(m.mul(slope1, dt), e1), 3);
      if (by(T2))
        set(relax, m.mul(m.mul(slope2, dt), e2), 4);
      if (b0 && sets == 2) {
        auto [cosine, sine] = precession(
            m.splat(value(7)), velocity ? m.splat(value(wound + 1)) : Value());
        set(spin, cosine, 0);
        set(spin, sine, 1);
      }
      if (velocity) {
        Value one = m.mul(velocity, m.splat(value(wound)));
        if (spread) {
          for (int64_t i = 0; i < slots(); ++i) {
            auto [cosine, sine] = turned(m.mul(one, orderAt(i)));
            set(winding, cosine, 2 * i), set(winding, sine, 2 * i + 1);
          }
        } else if (unroll && !looped) {
          auto [cosine, sine] = turned(one);
          set(winding, cosine, 0), set(winding, sine, 1);
        } else {
          loop(zero, op.getStates(), [&](Value k) {
            auto [cosine, sine] = turned(m.mul(one, asNumber(k)));
            Value at = m.imul(k, m.index(2));
            b.create<memref::StoreOp>(loc, cosine, winding, ValueRange{at});
            b.create<memref::StoreOp>(loc, sine, winding,
                                      ValueRange{m.iadd(at, m.index(1))});
          });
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
        } else if (unroll && !looped) {
          Value g = m.expAndExpm1(rate).first;
          set(damp, g, 0);
          set(damp, m.mul(g, g), 1);
          set(damp, m.expAndExpm1(m.mul(rate, m.cst(1.0 / 3.0))).first, 2);
        } else {
          loop(zero, op.getStates(), [&](Value k) {
            auto [along, across] = spreads(asNumber(k));
            Value at = m.imul(k, m.index(2));
            b.create<memref::StoreOp>(loc, along, damp, ValueRange{at});
            b.create<memref::StoreOp>(loc, across, damp,
                                      ValueRange{m.iadd(at, m.index(1))});
          });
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
      when(flag(flags, NEW_FLIP), [&] {
        // exp(-c (flip b1)^2 g(b0)); an inversion saturates nothing.
        Value power = m.select(flag(flags, FIXED), m.cst(0.0), m.splat(value(9)));
        Value flip = m.splat(value(1));
        if (op.getShims()) {
          Value shim = asIndex(table(op.getPulseInts(), i, 7));
          flip = m.mul(flip, gather(op.getShims(), {m.imul(shim, m.index(3))}));
        }
        Value angle = m.mul(flip, b1);
        // Where on the lineshape a pulse is played goes with its shape.
        Value at = m.imul(asIndex(table(op.getPulseInts(), i, 5)), m.index(2));
        Value line = gather(op.getAbsorption(), {at});
        Value slope = gather(op.getAbsorption(), {m.iadd(at, m.index(1))});
        Value deposit = m.mul(power, m.mul(angle, angle));
        Value kept = m.expAndExpm1(m.neg(m.mul(deposit, line))).first;
        set(absorb, kept, 0);
        Value twice = m.mul(m.mul(m.cst(-2.0), m.mul(power, m.mul(angle, flip))), line);
        set(absorb, m.mul(twice, kept), 1);
        set(absorb, m.neg(m.mul(m.mul(deposit, slope), kept)), 2);
      });
    if (shaped) {
      when(flag(flags, NEW_FLIP), [&] { readShape(i, flags); });
      q.inverted = get(turn, 3);
    } else if (b1) {
      when(flag(flags, NEW_FLIP), [&] {
        auto branch = b.create<scf::IfOp>(loc, flag(flags, FIXED), true);
        OpBuilder::InsertionGuard guard(b);
        b.setInsertionPointToStart(branch.thenBlock());
        Value cosine = m.splat(value(2));
        if (efficiency) {
          Value inverts = flag(flags, INVERT);
          set(turn, m.select(inverts, cosine, m.cst(0.0)), 3);
          cosine = m.select(inverts, m.mul(cosine, efficiency), cosine);
        }
        set(turn, cosine, 0);
        set(turn, m.splat(value(3)), 1);
        set(turn, m.splat(value(4)), 2);
        b.setInsertionPointToStart(branch.elseBlock());
        auto [s, c] = m.sincos(m.mul(m.splat(value(1)), b1));
        set(turn, c, 0);
        set(turn, s, 1);
        set(turn, m.mul(m.cst(0.5), m.sub(m.cst(1.0), c)), 2);
        if (efficiency)
          set(turn, m.cst(0.0), 3);
      });
      q.c = get(turn, 0), q.s = get(turn, 1), q.sh = get(turn, 2);
      q.flip = m.splat(value(1));
      q.inverted = get(turn, 3);
    } else {
      q.c = m.splat(value(2)), q.s = m.splat(value(3)), q.sh = m.splat(value(4));
    }
    if (!shaped)
      q.hs = m.mul(m.cst(0.5), q.s);
    q.dt = m.splat(value(0));
    if (sets == 2) {
      q.frameC = m.splat(value(5)), q.frameS = m.splat(value(6));
      if (b0) {
        // The states fall behind the frame of the pulses, which is one more
        // turn of it.
        Value c = get(spin, 0), s = get(spin, 1);
        if (shaped) // the frame stands still
          q.frameC = m.cst(1.0), q.frameS = m.cst(0.0);
        Value cosine = m.sub(m.mul(q.frameC, c), m.mul(q.frameS, s));
        q.frameS = m.mad(q.frameS, c, m.mul(q.frameC, s));
        q.frameC = cosine;
        q.lapse = m.splat(b.create<arith::MulFOp>(
            loc, value(7), b.create<arith::ConstantOp>(loc, b.getFloatAttr(m.real, TWO_PI))));
        if (velocity) {
          q.sway = m.mul(m.splat(value(wound + 1)), m.cst(TWO_PI));
          q.wind = m.mul(m.splat(value(wound)), m.cst(TWO_PI)); // of the first order
        }
      }
    }

    if (spread)
      pulseSpread(q, flags, shifts);
    else if (looped)
      pulseOnStack(q, flags, shifts, asIndex(table(op.getPulseInts(), i, 3)));
    else if (unroll)
      pulseOnGPU(q, flags, shifts);
    else
      pulseOnCPU(q, flags, shifts, asIndex(table(op.getPulseInts(), i, 3)));

    // Its samples run from the end of the previous pulse's.
    Value first = asIndex(table(op.getPulseInts(), i, 4));
    Value end = asIndex(table(op.getPulseInts(), i, 2));
    loop(first, end, [&](Value j) { sample(j); });
  };
  if (op.getProjected()) {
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
  void outline(OpBuilder &b, EPGOp op, Value voxel, Value voxels) {
    Location loc = op.getLoc();
    SmallVector<Value> args{voxel, voxels};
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
    copy->setOperands(entry->getArguments().drop_front(2));
    inner.setInsertionPoint(copy);
    Emitter(inner, copy, lanes, unroll, entry->getArgument(1)).run(entry->getArgument(0));
    copy.erase();
    inner.setInsertionPointToEnd(entry);
    inner.create<func::ReturnOp>(loc);
    b.create<func::CallOp>(loc, fn, args);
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
