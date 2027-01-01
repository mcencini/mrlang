import Std.Tactic

/-!
A topological evaluation of pure nodes with shared inputs (#257).
A state holds the current values of inputs and earlier nodes. A projection
may read any of them repeatedly. Keys contain the actual dependencies and
the implementation and policy of the node. Opaque effects run afresh,
represented by the fallback branch. State transitions include publication
to later readers. Lifetime and the native test for equality are assumptions.
-/

set_option warningAsError true

namespace MriVerification.Incremental

variable {State Key Value : Type}

structure Node (State Key Value : Type) where
  key : State → Key
  run : Key → Value
  publish : State → Value → State
  entry : Option (Key × Value)
  valid : ∀ k v, entry = some (k, v) → v = run k

def cold (node : Node State Key Value) (s : State) : State :=
  node.publish s (node.run (node.key s))

def reuse [DecidableEq Key] (node : Node State Key Value) (s : State) : State :=
  match node.entry with
  | none => cold node s
  | some (k, v) =>
    if k = node.key s then node.publish s v else cold node s

/-- An eligible hit substitutes only its own result into today's state. -/
theorem one [DecidableEq Key] (node : Node State Key Value) (s : State) :
    reuse node s = cold node s := by
  unfold reuse
  cases h : node.entry with
  | none => rfl
  | some kv =>
    obtain ⟨k, v⟩ := kv
    by_cases hit : k = node.key s
    · simp [hit, node.valid k v h, cold]
    · simp [hit]

/-- Every downstream reader, including repeated uses of a shared value,
sees exactly the cold execution. Entries can be absent at any node. -/
theorem program [DecidableEq Key] (nodes : List (Node State Key Value)) (s : State) :
    nodes.foldl (fun st n => reuse n st) s =
    nodes.foldl (fun st n => cold n st) s := by
  simp only [one]

/-- Coordinate preparation depends on setup and the prepared points,
while the new application can use arbitrary new maps, basis and weights. -/
theorem geometry {Setup Points Plan Result : Type}
    (prepare : Setup → Points → Plan) (applyNow : Plan → Result)
    (old new : Setup) (a b : Points) (h : old = new) (e : a = b) :
    applyNow (prepare old a) = applyNow (prepare new b) := by
  rw [h, e]

end MriVerification.Incremental
