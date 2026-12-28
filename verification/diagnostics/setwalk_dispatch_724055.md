# #151 — seed 724055: SetWalk dispatch and accumulation diagnostic

**Status: source-grounded contract failure reproduced with test doubles; actual
A40 failure route and numerical accuracy still unverified.** No production code
change and no A40 job. The source at the reported failure commit
`c0448d44ea57f4e493e6bdd811c87a8af1bfcb83` was audited against main
`87d4c5bdf95428a8189329af2fcd943fd6ee6c5c`. Relevant `_nufft.py`, `_apply.py`,
`_stream.py`, `_solvers.py`, `call.cpp`, `walk.h` and draw/encoding test files
were byte-identical. The `_nufft.py` blob is
`44ccb214870854ba3a3b8280af1b62c90a7e8e6f`.

## Reported case and dispatch context

Claude's [A40 report](https://github.com/mcencini/mrlang/issues/151#issuecomment-8166047139)
gave the repeatable error `_nufft.py:832 a unit did not add into the answer`,
radial 48×96×96, three images, seven 1×16 sample patterns, coils-as-kernels
6×6×12, Toeplitz sets, budget 4.0. It also failed on 7d20c67d. The single-case
GPU reproduction command is

```sh
MRLANG_WISDOM=0 python src/tests/random_on_card.py 724055
```

A replay of just the Python random-number decisions in
`random_on_card.py::draw` (radial branch, `small=1`; no Torch arrays) yields
two coils, rank 3, seven frames, complex basis, same trajectory across frames,
weights present, no phase, no half storage, `MRLANG_LINES=1`, no places or
short override, four threads. The image has 1,327,104 complex elements.
`test_random_encodings.py:381` therefore sets the encoding-test memory budget
to 42,467,328 bytes (40.5 MiB), about four single-precision image volumes.
The test's order at lines 423–431 is forward, adjoint, normal, then CG, using
the same operator (whose `N` is cached in `_linop.py:289–309`).
`_solvers.py:312–336` budgets solver vectors and
`_stream.reserve` (191–212) removes their bytes from applicable operator
budgets. The exact branch and reserve actually reached in this seed are not
yet known. Thus a whole-to-slab transition under solver reserve is plausible,
not established.

## Concrete contract gap

1. **Capability is historical and not local to the term.** In
   `_nufft.py:726–748`, `_SetWalk._around` shares a state dictionary and
   `_adds` identifies capability only by the number of right factors.
   Different around products, slots, and current plans can use the same
   boolean. The terms themselves are cached per operator and slot list
   (757–772); their regeneration does not invalidate this boolean.
   Crossing order reverses on successive applications (660–665), so even
   the first unit can change.
2. **The dispatch used is not guaranteed by the cached plan predicate.**
   At 843–851 the cache is primed by one fused call, no plain call,
   contiguity, CUDA, and `one_kernel`. But
   `_apply.one_kernel` (739–748) asks only whether `_plan` has one step.
   `_run` (605–700) may instead take repeated, individual-item, composed,
   native, or streamed paths. In particular `_repeated` (718–736) checks
   `_stream.choose(...).whole` at each applicable call before using the
   cached launch; `choose` (884–999) uses actual memory settings, placement,
   free space and solver state and subtracts reserved bytes at 915. Maps
   inflated from kernels contribute to its slab accounting at 926–965.
   A prior whole launch and a current multi-slab launch need not agree.
3. **Output identity is not evidence that a single kernel added.**
   `_SetWalk._apply_native` (810–832) asks the next line kernel to wait/mark,
   sets global `keep=1`, and calls ordinary `_run(..., out=out)` (default
   `add=False`). Only afterwards does it know whether one fused and no
   plain calls happened. But `_stream.run` (1243–1259, 1360–1377,
   1387–1428) expressly supports making a summed slab result **in** caller
   `into` (rather than `onto` for explicit add).
   `runtime/python/walk.h:190–212, 236–256` passes `into` as first
   slab's target while there is no accumulator, then uses that returned
   object as the accumulator and returns it. A contiguous output with a
   compatible summed split and no post-factor can legally be returned as
   the same Python object from two or more slab launches. Therefore
   `y is out` plus a fused delta of 2 (or another count mismatch) is a
   valid dispatch outcome that hits the exact line-832 exception.
4. **Do not just remove the assertion or replay into the same output.**
   Global keep is not the same contract as explicit `add=True` through
   the selected dispatcher. `runtime/python/call.cpp:102–122, 172–227`
   distinguishes ordinary stage calls and explicit-add/in-place stage calls
   that set/reset keep. Slab, item and composed routes may have intermediate
   allocations, non-line kernels, explicit adds and their own waits.
   `_SetWalk` hands the copy-ready event to the line kernel only in the
   optimistic branch; ordinary waits order *all* readers. A post-hoc retry
   when caller output has been touched cannot restore the preceding units.
   A new output object alone is also not a proof that every scratch write
   was safe under global keep. This is a dispatch and synchronization
   correctness issue, not a numerical-tolerance issue.

## CPU-only control-flow diagnostic

```sh
python verification/diagnostics/setwalk_dispatch_diagnostic.py --source src/mrlang/_nufft.py
```

The stdlib-only script extracts and runs exactly the historical
`_adds` property and `_apply_native` body, not a rewrite of their control
flow. It replaces only tensor objects, crossings, the actual execution
dispatcher and line counters by minimal test doubles. The doubles model
the source-defined returned-object and kernel-count contracts; they are
**not** a CUDA simulator or real PyTorch CPU test. With the verified
historical source blob, the run completed successfully:

```
whole: sum=3; cache=adds 1: True
whole -> slabs: a unit did not add into the answer; calls=[(2, 2, False, 0, False), (1, 2, False, 1, True)]
shared count-keyed cache: a unit did not add into the answer; calls=[(1, 2, False, 0, False), (2, 2, False, 1, True)]
ordinary control: sum=3; calls=[(2, 2, False, 0, False), (1, 2, True, 0, True)]
```

Tuples record (scalar term value, modeled slabs/fused calls, explicit add,
global keep, caller output supplied). The ordinary-route control sets the
cache false solely to exercise the existing regular branch, checking
explicit accumulation and main-stream wait. The simulated scalar sum does
not prove mrlang GPU numerics. The expected historical exception is a
successful diagnostic result; do not install this version-sensitive script
as a persistent CI regression test. The actual correction should have real
operator and budget-transition tests on the A40.

## Handoff / next steps for the repair owner

- First split the single-seed run into its encoding and solve phases (the
  driver reports just the innermost traceback), then identify the specific
  SetWalk call and term. At the historical assertion, record `self._adds`,
  cached `sure`, around/term/slot identity, crossing order, input and
  output device/dtype/contiguity, the fused/plain deltas and `y is out`.
  Distinguish the selected execution path (cached launch, whole plan,
  composed, item walk, streamed) rather than logging the plan alone.
  For a split, record its count, choice slab size/count, summed/post flag,
  budget, solver reserve, and whether `whole` changed. Record wait/mark
  use. Use a throwaway diagnostic checkout and the existing shared GPU lock.
- If the trace agrees, make optimization eligibility depend on a *current,
  selected* executable route that promises a single compatible line kernel,
  compatible input/output, add capability, and the intended ready/release
  event handling. Avoid global keep outside that route; where no such
  promise is available, take the existing ordinary main-stream-wait and
  explicit-add path **before** launching. Treat shared cached metadata as
  advisory, not authority to change output semantics.
- Potential tests after repair: prime a whole application outside reserve,
  lower memory or enter reserve on the same operator, repeat normal
  application; alternate whole/slabs and both crossing orders; distinguish
  different around products of equal factor count; exercise one/two slots
  and forced single-stream policy; test supplied-output identity where
  legal and compare normal/CG against written-out reference. Compare the
  supported optimization to the ordinary path and check line counters and
  driver faults. Preserve budget choices, user algorithm selection, and
  existing error tolerances. Add seed 724055 to fixed cases when validated.
- A safe conservative dispatch is preferable to a separate speculative
  production patch while Claude's compiler/runtime work is active. The
  classifier/guard itself must reflect actual execution, not just
  `one_kernel()`. Real GPU reproduction, event ordering, numerical
  verification and performance measurement remain outstanding.
