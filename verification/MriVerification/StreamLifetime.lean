import MriVerification.PlanOwnership

/-!
Asynchronous storage use (#173). A ticket is (stream, zero-based position).
In a snapshot, completed and started work are prefixes on each stream.
The one possibly started but unfinished command can still touch storage.
Apply the statements to every snapshot of a run satisfying these assumptions.

In `src/mrlang/_nufft.py`, `_Crossing.turns` issues a nonblocking slot fill, waits for
ready before the first reader and records release after the last reader.
The next fill of that slot waits on release or takes a stream snapshot.
`runtime/cuda/lines/support.cu` can move these waits/marks inside a launch
(before_middle, after_middle, mrlang_lines_marked_wait). Model the actual
ordered passes in that case. A dependency names the source prefix captured
by the particular wait, never a mutable event handle. A successful wait_stream
covering additional work is also allowed.

Assume successful enqueue, correct event generations, one reader stream per
generation and complete accounting of storage uses. No liveness, driver or
allocator implementation is proved. There is no GPU validation here.
A host return or copy stream synchronization alone need not retire the
compute stream's readers.
-/

set_option warningAsError true

namespace MriVerification.StreamLifetime

open MriVerification.PlanOwnership

abbrev Ticket := Nat × Nat
abbrev Wait := Ticket × Ticket

structure Snapshot where
  started : Nat → Nat
  finished : Nat → Nat
  submitted : ∀ s, finished s ≤ started s
  serial : ∀ s, started s ≤ finished s + 1

def Begun (p : Snapshot) (t : Ticket) : Prop := t.2 < p.started t.1
def Done (p : Snapshot) (t : Ticket) : Prop := t.2 < p.finished t.1

/-- Last producer command covered, first consumer command blocked. -/
def Respects (p : Snapshot) (edges : List Wait) : Prop :=
  ∀ e ∈ edges, Begun p e.2 → Done p e.1

/-- Same-stream order, a wait covering two commands, or a chain. -/
inductive Before (edges : List Wait) : Ticket → Ticket → Prop where
  | fifo {s i j} : i < j → Before edges (s, i) (s, j)
  | wait {s t i k l j} : ((s, k), (t, l)) ∈ edges → i ≤ k → l ≤ j →
      Before edges (s, i) (t, j)
  | chain {a b c} : Before edges a b → Before edges b c → Before edges a c

variable {p : Snapshot} {edges : List Wait}

theorem begun_of_done {t : Ticket} (h : Done p t) : Begun p t :=
  Nat.lt_of_lt_of_le h (p.submitted t.1)

theorem ordered {a b : Ticket} (ok : Respects p edges)
    (h : Before edges a b) : Begun p b → Done p a := by
  induction h with
  | @fifo s i j hij =>
    intro hb
    change j < p.started s at hb
    change i < p.finished s
    have := p.serial s
    omega
  | wait edge left right =>
    intro hb
    exact Nat.lt_of_le_of_lt left (ok _ edge (Nat.lt_of_le_of_lt right hb))
  | chain _ _ ih ih' => exact fun hb => ih (begun_of_done (ih' hb))

/-- Per physical slot, group all reads of the same fill into one interval.
A cache hit without a fresh copy is part of that same generation. -/
structure Generation where
  fill : Ticket
  stream : Nat
  first : Nat
  last : Nat
  nonempty : first ≤ last

def Generation.read (g : Generation) (j : Nat) : Ticket := (g.stream, j)

structure Slot (edges : List Wait) where
  gen : Nat → Generation
  final : Nat
  ready : ∀ i, i ≤ final →
    Before edges (gen i).fill ((gen i).read (gen i).first)
  release : ∀ i, i < final →
    Before edges ((gen i).read (gen i).last) (gen (i + 1)).fill

def Drained (p : Snapshot) (g : Generation) : Prop :=
  Done p g.fill ∧ ∀ j, g.first ≤ j → j ≤ g.last → Done p (g.read j)

variable (s : Slot edges)

theorem initialized (ok : Respects p edges) {i j : Nat} (hi : i ≤ s.final)
    (hj : (s.gen i).first ≤ j) (h : Begun p ((s.gen i).read j)) :
    Done p (s.gen i).fill :=
  ordered ok (s.ready i hi) (Nat.lt_of_le_of_lt hj h)

private theorem drain (ok : Respects p edges) {i : Nat} (hi : i ≤ s.final)
    (h : Done p ((s.gen i).read (s.gen i).last)) : Drained p (s.gen i) :=
  ⟨initialized s ok hi (s.gen i).nonempty (begun_of_done h),
   fun _ _ hj => Nat.lt_of_le_of_lt hj h⟩

/-- Only adjacent release waits are required. Every older generation has
completed even at the *start* of a later overwrite, regardless of slot count. -/
theorem overwrite (ok : Respects p edges) {i k : Nat} (hik : i < k)
    (hk : k ≤ s.final) (h : Begun p (s.gen k).fill) : Drained p (s.gen i) := by
  induction k with
  | zero => exact False.elim (Nat.not_lt_zero i hik)
  | succ k ih =>
    have prev := drain s ok (i := k) (Nat.le_of_succ_le hk)
      (ordered ok (s.release k (Nat.lt_of_succ_le hk)) h)
    rcases Nat.eq_or_lt_of_le (Nat.le_of_lt_succ hik) with he | earlier
    · exact he.symm ▸ prev
    · exact ih earlier (Nat.le_of_succ_le hk) (begun_of_done prev.1)

theorem completed (ok : Respects p edges)
    (last : Done p ((s.gen s.final).read (s.gen s.final).last)) :
    ∀ i, i ≤ s.final → Drained p (s.gen i) := by
  have final := drain s ok (Nat.le_refl _) last
  intro i hi
  rcases Nat.eq_or_lt_of_le hi with rfl | earlier
  · exact final
  · exact overwrite s ok earlier (Nat.le_refl _) (begun_of_done final.1)

/-- A forward traversal with one grouped compute ticket per copy ticket.
For width 1 a release precedes the very next fill. For width 2 the
intervening fill can overlap the reader. No release for a nonexistent
successor is needed. This specialization excludes cached fills. -/
def waits (count width : Nat) : List Wait :=
  (List.range count).map (fun i => ((0, i), (1, i))) ++
  (List.range (count - width)).map (fun i => ((1, i), (0, i + width)))

/-- Extract a lane of one physical slot from the two command streams.
The first command need not have index zero, and width can exceed two. -/
def lane (count width base last : Nat) (bound : base + last * width < count) :
    Slot (waits count width) where
  gen i := ⟨(0, base + i * width), 1, base + i * width, base + i * width, (Nat.le_refl _)⟩
  final := last
  ready i hi := by
    have h := Nat.mul_le_mul_right width hi
    refine Before.wait ?_ (Nat.le_refl _) (Nat.le_refl _)
    exact List.mem_append_left _ (List.mem_map.mpr
      ⟨base + i * width, List.mem_range.mpr (by omega), rfl⟩)
  release i hi := by
    have h := Nat.mul_le_mul_right width (show i + 1 ≤ last from hi)
    rw [Nat.succ_mul] at h
    refine Before.wait ?_ (Nat.le_refl _) (Nat.le_refl _)
    apply List.mem_append_right
    apply List.mem_map.mpr
    refine ⟨base + i * width, List.mem_range.mpr (by omega), ?_⟩
    simp [Generation.read, Nat.succ_mul, Nat.add_assoc]

/-- The runtime assigns slot i % width. A later fill with that same slot
cannot race the earlier reader, even across many intervening turns. -/
theorem lane_safe {count width i k : Nat} (positive : 0 < width)
    (ok : Respects p (waits count width)) (earlier : i < k) (bound : k < count)
    (same : i % width = k % width) (write : Begun p (0, k)) :
    i % width < width ∧ Done p (1, i) := by
  refine ⟨Nat.mod_lt i positive, ?_⟩
  have eq (n : Nat) : n % width + n / width * width = n := by
    rw [Nat.mul_comm, Nat.mod_add_div]
  have first : k % width + i / width * width = i := by rw [← same, eq]
  have lt : i / width < k / width := by
    apply Nat.lt_of_not_ge
    intro ge
    have reversed := Nat.add_le_add_left (Nat.mul_le_mul_right width ge) (k % width)
    rw [first, eq] at reversed
    exact (Nat.not_le_of_lt earlier) reversed
  have lim : k % width + k / width * width < count := by rw [eq]; exact bound
  have start : Begun p (0, k % width + k / width * width) := by rw [eq]; exact write
  have drained := overwrite (lane count width (k % width) (k / width) lim)
    ok lt (Nat.le_refl _) start
  have done : Done p (1, k % width + i / width * width) :=
    drained.2 _ (Nat.le_refl _) (Nat.le_refl _)
  rwa [first] at done

/-- A retirement queue holds packet owners through a fence at or after
the last reader. Host cache eviction is independent of this queue.
This is an obligation on allocation reuse, as in the copies stream
recorded by `_stream.aside`. Mere event metadata is not an owner. -/
abbrev Lease := Ticket × Packet

def pending (p : Snapshot) (leases : List Lease) : List Packet :=
  (leases.filter fun l => decide (p.finished l.1.1 ≤ l.1.2)).map Prod.snd

/-- A completed fence for one consumer cannot stand in for another's.
Reclamation by this queue alone is equivalent to *all* covering entries
having completed. This includes duplicate leases and aliased views. -/
theorem reclaim_iff (leases : List Lease) (n : Nat) :
    reclaimable (pending p leases) n = true ↔
      ∀ l ∈ leases, n ∈ l.2.owns → Done p l.1 := by
  simp only [reclaimable]
  constructor
  · intro free l hl owns
    simp at free
    rcases Nat.lt_or_ge l.1.2 (p.finished l.1.1) with done | active
    · exact done
    have keep : l.2 ∈ pending p leases :=
      List.mem_map.mpr ⟨l, List.mem_filter.mpr ⟨hl, decide_eq_true active⟩, rfl⟩
    exact False.elim (free l.2 keep owns)
  · intro all
    simp
    intro packet hp hn
    obtain ⟨l, hl, rfl⟩ := List.mem_map.mp hp
    obtain ⟨h, openFence⟩ := List.mem_filter.mp hl
    exact (Nat.not_lt_of_ge (of_decide_eq_true openFence)) (all l h hn)

/-- A packet may have vanished from the host table since launch. Its
launch-time ownership plus its retirement entry suffice, including reads
through views at different offsets of an allocation. -/
theorem safe_reuse (ok : Respects p edges) {roots : List Packet}
    (host : Reachable roots) {packet : Packet} (hp : packet ∈ roots)
    {leases : List Lease} {mark : Nat}
    (queued : (((s.gen s.final).stream, mark), packet) ∈ leases)
    (covers : (s.gen s.final).last ≤ mark) {r : Loc} (hr : r ∈ packet.reads)
    (free : reclaimable (pending p leases) r.1 = true) :
    ∀ i, i ≤ s.final → Drained p (s.gen i) := by
  apply completed s ok
  have owns := retained host packet hp r hr
  have done := (reclaim_iff leases r.1).mp free _ queued owns
  exact Nat.lt_of_le_of_lt covers done

/-- Ready alone is insufficient. Copy 0 completed, compute 0 is still
reading, and copy 1 has already started overwriting its slot. -/
theorem missing_release :
    ∃ q : Snapshot, Respects q [((0, 0), (1, 0))] ∧
      Begun q (1, 0) ∧ ¬Done q (1, 0) ∧ Begun q (0, 1) := by
  let q : Snapshot := ⟨fun s => if s = 0 then 2 else 1,
    fun s => if s = 0 then 1 else 0,
    fun s => by dsimp; split <;> decide, fun s => by dsimp; split <;> decide⟩
  refine ⟨q, ?_, by simp [Begun, Done, q]⟩
  simp [Respects, Done, Begun, q]

end MriVerification.StreamLifetime
