# Proposed #173 formal correspondence slices (checkpoint branch; Lean pending)

Pinned source reviewed: `163e9e53ccd65f4efde2c223f72a44cd77ca1079`
(latest main observed when preparing the candidates). No production source,
compiler optimization, solver algorithm, or defaults changed. The Lean files
are uncompiled candidates: the expected axiom lists are explicit in the
existing `#guard_msgs` style and must be checked on the actual pinned Lean /
Mathlib toolchain, not treated as successful checks. `#guard_msgs` must not
be dropped to bypass an unexpected axiom. Any changed standard-only
dependency should be reviewed against existing trust assumptions.

## Last-use and retention

`SolverLastUse.lean` addresses a narrower question than memory safety:
does the chronological overwrite scan return the last abstract array access
and preserve arrays designated retained until an end sentinel? Actual
source correspondence:

- `runtime/common/list.h::Compiled::place`, first loop (around lines
  1052–1075): arrays indexed by `v`, `last[v] = NONE` initially; at native
  integer index `i`, `steps[i].reads(seen); steps[i].writes(seen);` call
  a callback which sets `last[v] = i`. The finite label alphabet can contain
  repeated mentions; this does not change the last timestamp.
- The model shifts the C++ step index by one: native `NONE` maps to 0,
  step `i` maps to `i+1`; native `end=steps.size()` maps to
  `steps.size()+1`. The declarative maximum uses exact unbounded natural
  integers. It does not justify a C++ cast of a vector length to int.
- The constructor sets `spent` from explicit lent inputs, excludes all
  outputs from lending, and sizes the flags to the lowered list's array
  count. `place()` changes the last timestamp to `end` for every
  input/output with `!spent[v]`. The theorem takes the effective retention
  flag as a premise; it does not prove which flags are correct.
- `Node::reads` enumerates all `source` terms, plus non-NONE values from
  `point,start,e,b,factors,beside`; `Node::writes` enumerates non-NONE
  `out,dual,room[0],room[1],room[2]`. Proving these enumerators complete
  relative to every lowering/execution path (including opaque operator and
  proximal state, solver rooms, asynchronous operations, and any concealed
  aliases) is a separate obligation.
- `scan_is_max` and `scan_lt_end` give the exact latest timestamp and strict
  end bound; `touch_le_max`, `no_touch_after_last` and
  `no_touch_after_retire` establish that no event falls after the computed
  retirement; `end_iff_retained` separates retention from ordinary last
  touch. The actual lower bound of allocation liveness also depends on
  `first[v]`, input availability, and initialization. These are not proved
  in this candidate.

## Inclusive cell-span handoffs

The ordinary `place()` fit predicate (around lines 1166–1170) is
`s.to < start || to < s.from ||
 (inside && s.from < s.to && s.to == start)` for previously occupied span
`s`, candidate `[start,to]`; inside is true for SUM / SHRINK / LIFT / LEAP.
The source span must have positive duration in the endpoint exception.
Shape equality and all occupied cells are separate conditions in `found`.

`overlap_is_handoff` proves that *if* both inclusive spans contain the
same integer timestamp and fit, the overlap is exactly the allowed shared
endpoint, and inside is true. This is not a proof that a particular
operation is safe in place. It gives the explicit condition for proving
each marked operation's read-before-overwrite behavior, especially split
or aliased operands.

The lent-input fit predicate (around lines 1123–1132) instead uses
`to < s.from || (to == s.from && steps[s.from].kind == SUM)`. The input
starts at -1; an unread lent input with NONE last is conservatively given
time 0. `spent_overlap_is_sum` proves that any common timestamp in the
approved spans is the SUM endpoint. No proof of semantic correctness of
the SUM or the ownership classification is implied.

No statement here covers special cross-cell solve room overlays, physical
byte layout, simultaneous GPU launches, asynchronous host waits, or
end-of-iteration cyclic handoffs. Existing #306 is an implementation
correspondence fixture for the actual native acyclic SUM/opaque RUN subset.
That fixture and these abstract statements have complementary scope.

## Scratch byte and alignment bounds

`ScratchBounds.lean` formalizes the natural arithmetic precondition in
#313 for `runtime/cpu/scratch.cpp::mrlang_take`. Current reviewed main uses
`size_t size = size_t(bytes) + kHeader`; #313 inserts a check before the
narrowing or addition:
`bytes > std::numeric_limits<size_t>::max() - kHeader` returns nullptr.
`kHeader=64`. The native bound is finite; the Lean bound is deliberately
generic, with the explicit hypothesis the header alone is representable.

- The header guard is equivalent to representability of the exact sum.
- For any payload byte index below payload size, the offset after the
  header is strictly within the total size and below the size_t maximum.
  This inequality is conditional on successful allocation of that total
  size. Zero payload does not authorize dereferencing any byte.
- If a base address is aligned and the header is divisible by the alignment,
  adding the header preserves that alignment. This does **not** establish
  64-byte alignment for all malloc blocks. The actual allocator contract
  determines the base alignment; posix_memalign for large blocks guarantees
  the requested page alignment only when it succeeds. Header and payload
  alignment differ from representability.
- This is not a proof of cache accounting overflow (including g_bytes),
  allocation success, pointer provenance, every GPU byte product or
  thinning-path round-up, or memory ownership and concurrent lifetimes.
  #313 has actual source sanitizer tests for payload-plus-header boundary
  validation. #319 addresses a different double-to-int64 headroom estimate.

## Local independent oracle

`python verification/reference/check_abstract_bounds.py` executes standard-library unittest
without building the package, using explicit timestamps, sets of times
within inclusive integer intervals, and arbitrary-precision integers.
It enumerates:

- 66,666 scan/retention cases including duplicate mentions;
- 810 prior-prefix/timestamp cases;
- 882 ordinary and 252 spent-input interval cases;
- 71,320 header guard/byte-bound cases and 176 alignment cases.

It also detects nine deliberately wrong variants (write first use instead
of last, ignore retention, admit forbidden endpoint or early overlap,
forget SUM requirement, omit header, reject a representable endpoint, and
misalign the payload). This is an independent executable reference for the
abstract statements, **not** evidence that the Lean proofs have compiled or
that the native implementation is formally verified.

## LocalEdges CI repair

The actual Lean CI run 52385702704, job 162037233160, on #318
head `131241ccd366c386860b5617a656627d2bc9673d` failed with one error:
`edgeMatrix` depends on noncomputable complex addition. No proof or
axiom guard errors were emitted. Local replacement marks exactly that
definition noncomputable, preserving all theorem bodies and exact guards.
The existing Passes.lean `collect` definition demonstrates the same
noncomputable design. Wait for fresh Lean CI on any corrected head.
