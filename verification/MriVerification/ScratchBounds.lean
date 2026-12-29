import Mathlib.Data.Nat.Basic

/-!
Candidate #173 arithmetic obligations for the scratch allocation guard in
#313. Model the size_t maximum with an arbitrary natural bound; header bytes
are 64 in `runtime/cpu/scratch.cpp`. If this header fits, checking payload
against the available remainder before narrowing/adding is both necessary
and sufficient for a representable aggregate size.

The header offset preserves each alignment that already divides the base
address and header. This is not a claim that malloc returns a 64-byte aligned
pointer, that the allocation succeeds, that pointer conversion is defined
for impossible requests, or that cache ownership/concurrency is correct.
-/

set_option warningAsError true

namespace MriVerification.ScratchBounds

/-- #313 rejects a request whose payload exceeds max_size_t minus kHeader. -/
theorem header_guard_exact (limit header payload : ℕ) (fitsHeader : header ≤ limit) :
    payload ≤ limit - header ↔ payload + header ≤ limit := by
  omega

/-- Every payload byte after the prefix remains within the requested object.
For payload zero, the hypothesis cannot hold: no byte may be read. -/
theorem payload_index_in_allocation (limit header payload index : ℕ)
    (fitsHeader : header ≤ limit) (accept : payload ≤ limit - header)
    (inPayload : index < payload) :
    header + index < payload + header ∧ header + index < limit := by
  have hh := (header_guard_exact limit header payload fitsHeader).mp accept
  omega

/-- An alignment that holds at the base is preserved when the header size is
a multiple of that alignment. Divisibility is stated explicitly via remainder. -/
theorem aligned_payload (base header alignment : ℕ)
    (alignedBase : base % alignment = 0)
    (alignedHeader : header % alignment = 0) :
    (base + header) % alignment = 0 := by
  rw [Nat.add_mod, alignedBase, alignedHeader]; simp

end MriVerification.ScratchBounds

/-- info: 'MriVerification.ScratchBounds.header_guard_exact' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ScratchBounds.header_guard_exact

/-- info: 'MriVerification.ScratchBounds.payload_index_in_allocation' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ScratchBounds.payload_index_in_allocation

/-- info: 'MriVerification.ScratchBounds.aligned_payload' depends on axioms: [propext] -/
#guard_msgs in
#print axioms MriVerification.ScratchBounds.aligned_payload
