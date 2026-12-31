/-! LLVM's generated OpenMP wrapper captures pointer words directly and
integer words through stack temporaries. Slot zero of the source vector
is the derived voxel count. The other slots are the host ABI words. -/
set_option warningAsError true

namespace MriVerification.ProfileLaunch

structure Route where
  width : Nat
  shift : Nat
  captures : List Nat
  reloads : List Nat

def Route.matchesPacket (r : Route) (n : Nat) :=
  decide (r.width = 81 ∧ r.shift = 1 ∧ r.captures.length = n ∧
    r.reloads.map (fun k => r.captures[k]?.getD n) = List.range n)

def Route.accepts (r : Route) := r.matchesPacket 85

/-- Materialize the capture record, then read the slots in the order
used by the worker call. A missing slot gives none. -/
def Route.forward (r : Route) (source : Nat → Nat) :=
  let slots := r.captures.map source
  r.reloads.map (fun k => slots[k]?)

/-- Correctness is independent of the word values. Checking the composed
indices also excludes any out-of-range record read. -/
theorem forwarded {r : Route} {n : Nat} (ok : r.matchesPacket n) (source : Nat → Nat)
    {i : Nat} (valid : i < n) : (r.forward source)[i]? = some (some (source i)) := by
  obtain ⟨_, _, _, route⟩ := of_decide_eq_true ok
  have found := congrArg (fun a : List Nat => a[i]?) route
  simp only [List.getElem?_map, List.getElem?_range, valid, if_true] at found
  unfold Route.forward
  rw [List.getElem?_map]
  cases slot : r.reloads[i]? with
  | none => simp [slot] at found
  | some k =>
    cases index : r.captures[k]? with
    | none =>
      simp [slot, index] at found
      omega
    | some j =>
      simp [slot, index] at found
      simp [List.getElem?_map, index, found]

def Route.inputs (r : Route) (host : Nat → Nat) : Nat → Nat
  | 0 => host r.width >>> r.shift
  | k + 1 => host k

/-- After the separately supplied starting voxel, the worker receives
the voxel count and all n ABI words in order. The interleaved complex
signal carries two real numbers per voxel. -/
theorem sizedWorker {r : Route} {n : Nat} (ok : r.matchesPacket (n+1)) (host : Nat → Nat)
    {voxels : Nat} (signal : host 81 = 2 * voxels) :
    let args := r.forward (r.inputs host)
    args[0]? = some (some voxels) ∧
    ∀ i, i < n → args[i + 1]? = some (some (host i)) := by
  obtain ⟨width, shift, _, _⟩ := of_decide_eq_true ok
  refine ⟨?_, fun i hi => forwarded ok _ (by omega : i + 1 < n+1)⟩
  rw [forwarded ok _ (by omega : 0 < n+1)]
  simp [Route.inputs, width, shift, signal, Nat.shiftRight_eq_div_pow]

theorem worker {r : Route} (ok : r.accepts) (host : Nat → Nat)
    {voxels : Nat} (signal : host 81 = 2 * voxels) :
    let args := r.forward (r.inputs host)
    args[0]? = some (some voxels) ∧
    ∀ i, i < 84 → args[i + 1]? = some (some (host i)) :=
  sizedWorker (n := 84) ok host signal

/-- For nonempty interleaved signals LLVM constructs an inclusive group
limit, replacing the first four cases by zero. -/
def upper (voxels : Nat) :=
  if voxels < 5 then 0 else (voxels - 1) >>> 2

/-- Assume the OpenMP static initializer returns an active interval
inside the requested range. For any iteration passing the unsigned
loop test, the trip count, group addition and left shift fit in i64. -/
theorem groupBound {voxels lo hi iv : Nat}
    (width : 2 * voxels < 2^63) (positive : 0 < voxels)
    (ordered : lo ≤ hi) (assigned : hi ≤ upper voxels)
    (test : iv < ((hi - lo) % 2^64 + 1) % 2^64) :
    hi - lo + 1 < 2^64 ∧ iv + lo ≤ (voxels - 1) / 4 ∧
    ((iv + lo) % 2^64 * 4) % 2^64 = 4 * (iv + lo) := by
  have limit : upper voxels = (voxels - 1) / 4 := by
    unfold upper
    split
    · omega
    · rw [Nat.shiftRight_eq_div_pow]
  rw [limit] at assigned
  rw [Nat.mod_eq_of_lt (by omega : hi - lo < 2^64),
      Nat.mod_eq_of_lt (by omega : hi - lo + 1 < 2^64)] at test
  rw [Nat.mod_eq_of_lt (by omega : iv + lo < 2^64),
      Nat.mod_eq_of_lt (by omega : (iv + lo) * 4 < 2^64)]
  omega

/-- For a nonempty launch the OpenMP static schedule assigns each
worker a vector group no later than (voxels - 1) / 4. Worker arguments
%50..%53 are the B1 aligned pointer, offset, size and stride. The host
already includes the storage offset in the pointer. -/
theorem b1Byte {r : Route} (ok : r.accepts) (host : Nat → Nat)
    {voxels pointer stride offset capacity group lane b : Nat}
    (signal : host 81 = 2 * voxels) (width : host 81 < 2^63) (positive : 0 < voxels)
    (descriptor : host 48 = pointer ∧ host 49 = 0 ∧ host 50 = voxels ∧ host 51 = stride)
    (signed : 4 * (1 + (voxels - 1) * stride) ≤ 2^63)
    (storage : 4 * (offset + (1 + (voxels - 1) * stride)) ≤ capacity)
    (assigned : group ≤ (voxels - 1) / 4) (part : lane < 4) (byte : b < 4) :
    let args := r.forward (r.inputs host)
    let target := 4 * group + lane
    let addr := 4 * (min target (voxels - 1) * stride) + b
    args[0]? = some (some voxels) ∧ args[49]? = some (some pointer) ∧
    args[50]? = some (some 0) ∧ args[51]? = some (some voxels) ∧
    args[52]? = some (some stride) ∧ target < 2^63 ∧
    addr < 2^63 ∧ 4 * offset + addr < capacity := by
  obtain ⟨count, packet⟩ := worker ok host signal
  obtain ⟨ptr, off, size, step⟩ := descriptor
  have inside := Nat.mul_le_mul_right stride (Nat.min_le_right (4 * group + lane) (voxels - 1))
  refine ⟨count, ?_, ?_, ?_, ?_, ?_⟩
  · exact ptr ▸ packet 48 (by decide)
  · exact off ▸ packet 49 (by decide)
  · exact size ▸ packet 50 (by decide)
  · exact step ▸ packet 51 (by decide)
  · omega

end MriVerification.ProfileLaunch
