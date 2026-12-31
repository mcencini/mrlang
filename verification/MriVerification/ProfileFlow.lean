import MriVerification.ProfileConversion
import MriVerification.ProfileGuards

/-! The pulse loop of the four-lane generated CPU EPG profile worker.
LLVM block numbers name vertices. The claimed region is just a partition
of those names, checked against every branch, including nested loops. -/
set_option warningAsError true

namespace MriVerification.ProfileFlow
open IndirectAccess ProfileConversion

structure Read where
  block : Nat
  ids : Bool
  column : Nat
  deriving DecidableEq

structure Flow where
  initial : Nat
  step : Nat
  idColumns : Nat
  valueColumns : Nat
  edges : List (Nat × Nat)
  reads : List Read

def Flow.columns (f : Flow) (ids : Bool) :=
  if ids then f.idColumns else f.valueColumns

def active (pc : Nat) : Prop := 247 ≤ pc ∧ pc ≤ 1437
instance (pc : Nat) : Decidable (active pc) := by unfold active; infer_instance

/-- Only the true arm of the signed comparison in 244 may enter the
region. The phi has exactly two possible predecessors. -/
def edgeOK (e : Nat × Nat) := decide (
  (active e.2 → active e.1 ∨ (e.1 = 244 ∧ e.2 = 247)) ∧
  (e.2 = 244 → e.1 = 231 ∨ e.1 = 1437))

def Flow.accepts (f : Flow) :=
  decide (f.initial = 0 ∧ f.step = 1) &&
  f.edges.all edgeOK &&
  f.reads.all (fun r => decide (active r.block ∧ r.column < f.columns r.ids))

/-- If rows fits signed i64, an unsigned bit pattern with the sign bit
set compares below rows. The induction excludes that case. -/
def below (i rows : Nat) := 2^63 ≤ i ∨ i < rows

/-- Phi transitions model wrapping i64 addition. Other branches may
choose either successor, independently of their conditions. -/
inductive Reach (f : Flow) (rows : Nat) : Nat → Nat → Prop where
  | start : Reach f rows 86 0
  | branch {pc i next : Nat} (here : Reach f rows pc i)
      (edge : (pc, next) ∈ f.edges)
      (test : pc = 244 → next = 247 → below i rows) :
      Reach f rows next (if next = 244 then
        if pc = 1437 then (i + f.step) % 2^64 else f.initial
        else i)

/-- Equality with the row count is allowed at loop exit. Every visit to
the latch, a pulse load or the gather is strictly below that count. -/
theorem invariant {f : Flow} (ok : f.accepts) {rows pc i : Nat}
    (size : rows < 2^63) (path : Reach f rows pc i) :
    i ≤ rows ∧ (active pc → i < rows) := by
  obtain ⟨base, _⟩ := Bool.and_eq_true_iff.mp ok
  obtain ⟨params, edges⟩ := Bool.and_eq_true_iff.mp base
  obtain ⟨initial, step⟩ := of_decide_eq_true params
  induction path with
  | start => simp [active]
  | @branch pc i next _ edge test ih =>
    have rule := of_decide_eq_true (List.all_eq_true.mp edges (pc, next) edge)
    by_cases header : next = 244
    · simp [header, initial, step, active]
      by_cases latch : pc = 1437
      · have inRange := ih.2 (by rw [latch]; decide)
        rw [if_pos latch, Nat.mod_eq_of_lt (by omega)]
        omega
      · simp [latch]
    · rw [if_neg header]
      refine ⟨ih.1, ?_⟩
      intro inside
      rcases rule.1 inside with stay | enter
      · exact ih.2 stay
      · have cmp := test enter.1 enter.2
        unfold below at cmp
        omega

/-- The selected descriptor has passed the host check for column count,
row equality and four-byte storage span. A contiguous one-row tensor can
have an arbitrary outer stride. -/
theorem readByte {f : Flow} (ok : f.accepts) {rows i width stride offset capacity b : Nat}
    {r : Read} (load : r ∈ f.reads) (path : Reach f rows r.block i)
    (wide : f.columns r.ids ≤ width) (layout : rows = 1 ∨ stride = width)
    (signed : 4 * (rows * width) ≤ 2^63)
    (storage : 4 * (offset + rows * width) ≤ capacity) (byte : b < 4) :
    let k := i * stride + r.column
    i < rows ∧ k < rows * width ∧ 4 * k + b < 2^63 ∧ 4 * (offset + k) + b < capacity := by
  have reads := (Bool.and_eq_true_iff.mp ok).2
  obtain ⟨region, room⟩ := of_decide_eq_true (List.all_eq_true.mp reads r load)
  have size := Nat.mul_le_mul_left rows (show 1 ≤ width by omega)
  rw [Nat.mul_one] at size
  have row := (invariant ok (by omega : rows < 2^63) path).2 region
  have reach := Nat.mul_le_mul_right width row
  rw [Nat.succ_mul] at reach
  have same : i * stride = i * width := by
    rcases layout with one | eq
    · rw [show i = 0 by omega, Nat.zero_mul, Nat.zero_mul]
    · rw [eq]
  dsimp
  rw [same]
  omega

/-- At each visit to the gather block the pulse index is in the domain
of the shape-ID reduction. Compose the resulting row with the floating
point conversion and field proof, including singleton shape strides. -/
theorem gatherByte {f : Flow} (ok : f.accepts) {p : Profile} (code : p.accepts)
    {rows i shapes bins last stride field b offset capacity : Nat}
    {first high : Int} {ids : Nat → Int}
    (size : rows < 2^63) (path : Reach f rows 387 i)
    (extrema : ∀ j, j < rows → first ≤ ids j ∧ ids j ≤ high)
    (checked : ¬ (first < 0 ∨ high ≥ (shapes : Int)))
    (lo : 2 ≤ bins) (hi : bins ≤ 2^28) (rounded : nearest (bins - 1) last)
    (x : Sample) (site : field ∈ p.fields)
    (layout : shapes = 1 ∨ stride = bins * 8)
    (signed : shapes * (bins * 8) * 4 ≤ 2^63)
    (storage : 4 * (offset + shapes * (bins * 8)) ≤ capacity) (byte : b < 4) :
    i < rows ∧ ∃ n, index 32 (clip false last x) = some n ∧
      let addr := ((ids i).toNat * stride + p.index bins n field) * 4 + b
      addr < 2^63 ∧ 4 * offset + addr < capacity := by
  have pulse := (invariant ok size path).2 (by decide : active 387)
  obtain ⟨_, row⟩ := ProfileGuards.shapeRow (extrema i pulse) checked
  obtain ⟨n, _, defined, _⟩ := conversion hi rounded false x
  have bound := profileByte (raw := n) code row lo hi signed site byte
  have same : (ids i).toNat * stride = (ids i).toNat * (bins * 8) := by
    rcases layout with one | eq
    · rw [show (ids i).toNat = 0 by omega, Nat.zero_mul, Nat.zero_mul]
    · rw [eq]
  refine ⟨pulse, n, defined, ?_⟩
  dsimp at bound ⊢
  rw [same]
  omega

end MriVerification.ProfileFlow
