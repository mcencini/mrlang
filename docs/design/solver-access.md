# CPU solver memory correspondence (#173)

## Optimized byte checks

Run the following on Linux x86-64-v3 with GNU ld. The script uses the
existing CPU reference cases from [compiler/test](../../compiler/test)
and recompiles the C++ probes and the actual scratch allocator with
`-O3 -std=c++17 -fPIC -fvisibility=hidden -ffp-contract=fast -fno-math-errno -march=x86-64-v3`.
It runs the resulting machine code without sanitizer instrumentation.
This complements the existing sanitizer and [abstract arithmetic](solver-memory-proof-contract.md)
checks. It leaves compiler options and code in the package unchanged.

```sh
python3 verification/diagnostics/check_solver_bytes.py g++ clang++
```

[The diagnostic](../../verification/diagnostics/check_solver_bytes.py)
tests the following paths with GCC 14.2 and Clang 18.1.8 on Linux x86-64.
Counts are per compiler.

| Cases | What was checked |
| ---: | --- |
| 15,017 | Shape products, rounded-up half capacity, scalar and empty shapes, negative and overflowing requests, no partial registration on failure |
| 10,215 | Headroom and explicit caps against exact small dyadic results, finite large bounds and rejection of invalid counts and nonfinite fractions |
| 45,048 | Training storage and number of patches retained against the Python integer oracle, including products near signed limits |
| 64 | Every unrepresentable payload plus 64-byte header rejected before calling either allocator, preserving an existing cached allocation |

At the representable boundary, the wrappers simulate allocation failure
without requesting a giant block. For ordinary sizes the test touches
the first and last byte of each nonempty payload and checks alignment
for `std::max_align_t`. It includes zero and the three sizes around the
cache threshold. The first 4 MiB payload must use a successful 2 MiB
aligned allocation. Its payload starts 64 bytes after the base and
retains 64-byte alignment. The next 4 MiB allocation forces the
`posix_memalign` call to fail, exercises the malloc fallback and requires
the weaker ordinary alignment. Clients cannot infer page alignment
for a payload from the page alignment of the base.

These are finite checks of the named native paths. The caller must
still provide valid descriptors and successful storage for the promised
capacity. Tensor allocation, compiler correctness, cache contention,
all code generation targets and device arithmetic remain separate obligations.

## Solver lifetimes and machine accesses

[The native harness](../../verification/diagnostics/check_solver_access.cpp)
builds a one-turn list using `Compiled`, supplies storage according to the
actual cell and overlay decisions and runs `mrlang_cpu_layer`. The inputs
are synthetic complex64 vectors. One CG iteration with normal operator
2I and optional inverse ½I must return half the right side. The final
sum adds a bias which remains live across the entire solve. The operator
uses the library SCALE step bracketed by HOST callbacks that only record
the slots, mark the trace and optionally fail.

[The trace checker](../../verification/diagnostics/check_solver_access.py)
compares three descriptions of the same execution.

1. For the lowered SUM, SOLVE and RUN subset, the C++ driver reconstructs
   logical uses from named operands plus implicit CG cells and checks
   native first/last positions, retained inputs, outputs, ownership and
   the values of borrowed inputs. The event list for Lean comes directly
   from `Node::reads` and `Node::writes`. A SOLVE internally **reads**
   X/R/P/Q even though these cells appear in its write list. The union
   suffices for retirement here. Treating the read list alone as an
   execution trace would miss accesses.
2. Lean checks the observed retirement values against
   [scan and retire](../../verification/MriVerification/SolverLastUse.lean),
   shifting native times by one so that NONE is zero. It applies the
   spent-input or ordinary endpoint theorem to each simultaneous handoff.
   For a rank-changing RUN overlay after the solve it checks the actual
   [time mask and exclusion](../../verification/MriVerification/SolverOverlay.lean)
   and [physical byte capacity](../../verification/MriVerification/OverlayCapacity.lean).
   For APART it proves the four observed views have pairwise disjoint
   bytes and stay inside their 64-bit address space using
   [ViewBounds](../../verification/MriVerification/ViewBounds.lean).
   Equal obligations across configurations share one proof. A failed
   callback still has a complete *planned* lifetime record.
3. Valgrind Lackey observes loads, stores and modifications inside the
   instrumented image arena. Twelve complete launches and their twelve
   stepwise counterparts must agree on accessed slots and byte coverage
   for each direction. Stepwise markers localize each access and nested
   callbacks bound the actual operator calls. Every touched slot must
   cover exactly the expected bytes, including the tail. Each P/Q byte
   is initialized before its first read. A donated identity sum does no
   work. An in-place bias sum reads each old byte before overwriting it.
   The final values, input values and guard regions are checked in C++.

The six configurations cover a zero start, a warm start, a staged
warm start, staged preconditioning, a failing staged normal and staged
execution followed by two rank-changing RUNs sharing Q after retirement.
Each runs with retained 17-entry inputs and donated 257-entry inputs.
In APART, only the vector pass can read X to stage it in P before the
first normal. The normal reads P and writes Q. With preconditioning,
R must be available to the inverse, which reads R and writes Q. The
failed normal stops the execution before any further image access.
The checker rejects seven injected trace faults covering an early P
read, a one-byte overrun, a spurious identity write, a premature bias
overwrite, an extra R staging read, a direct normal read of staged X
and a write after failure. The invalid traces never execute.

### Reproduce on Linux x86-64-v3

Use Lean 4.19.0, GCC 14.2 and Valgrind 3.24.0. The solver translation
unit can take several minutes to compile. The separate Lean imports need
only the pinned standard library. The axiom guards on the last-use proofs
remain unchanged. Run from the repository root in Bash.

```bash
set -e
work=$(mktemp -d)
export LEAN_PATH="$work"
mkdir "$work/MriVerification"
(
  cd verification
  for module in SolverLastUse SolverOverlay OverlayCapacity PlanOwnership ViewBounds
  do
    lean -o "$work/MriVerification/$module.olean" "MriVerification/$module.lean"
  done
)
flags=(-O3 -std=c++17 -fPIC -fvisibility=hidden -fopenmp -ffp-contract=fast
       -fno-math-errno -Wno-psabi -march=x86-64-v3)
g++ "${flags[@]}" -I. compiler/test/solver_liveness.cpp -o "$work/liveness"
"$work/liveness" 173 5000
g++ "${flags[@]}" -I runtime -c verification/diagnostics/check_solver_access.cpp -o "$work/driver.o"
g++ "${flags[@]}" -c runtime/cpu/solvers.cpp -o "$work/solver.o"
g++ -fopenmp "$work/driver.o" "$work/solver.o" -o "$work/trace"
export OMP_NUM_THREADS=1
"$work/trace" > "$work/metadata"
python3 verification/diagnostics/check_solver_access.py "$work/trace"
```

With MRLang and PyTorch importable, add `--tensor-views` to the final
command. This separately binds the planned slots to CPU tensors using
[`_Cells.filled`](../../src/mrlang/_tape.py). For the known fixture shapes
it checks the actual view extents and addresses, including which pairs
must alias, which must be disjoint, and the identity of supplied input
storage. All 146 cell bindings agreed with the native plans. The 36
cases in `src/tests/test_overlay_capacity.py` also passed.

The independent optimized planner test covered 5,000 lists, 9,619
same-operation handoffs and 128 overlay plans including one- and two-cell
loans. It does not execute solver kernels. The trace diagnostic covers
196 retirement comparisons, 24 ordinary and 22 spent-input handoffs,
four Q overlays and 16 APART configurations. With both translation
units built at `-O3` it checked 41,292 image accesses. A comparison build
with an optimized planner and `-O0` solver observed 67,348 image accesses.
Both rejected all seven invalid traces. These counts depend on instruction
selection and represent accesses reported by Lackey, including repeated
reads of the same bytes.

### Limits

The trace covers the dynamic image arena and the shown single-worker
paths. It assumes correct marker placement and interpretation by Lackey.
It does not prove that the extraction is complete for other kernels,
bytes outside the arena, library-owned state, concurrent execution,
multi-turn solves or all possible inputs. The split launch checks
chronology within each step. Comparison to the whole launch checks
the aggregate sets and the nested operator accesses. APART exercises
the actual CPU branch with CPU storage. Device transfers, page locking,
visibility and asynchronous retirement require separate evidence.

## Logical field coverage

Run `python -m pytest -q compiler/test/test_solver_fields.py`. The
[independent field probe](../../compiler/test/solver_fields.cpp)
uses the actual C++ node visitors with both compilers at `-O3`. It
covers all 20 operation tags, source and second counts from zero through
four and every subset of six optional input and five optional output
IDs. Each compiler passed 1,024,000 combinations, including repeated
uses. The expected multiset distinguishes logical array touches from
scalar and operator metadata. Both reads and writes count toward last
use, including an output updated in place. These are visitor inputs,
not a claim that every possible field combination is a valid equation.

This is the input schema of the Lean last-use scan. The machine trace
above checks the link to actual loads and stores separately, within
the stated CG scope. A new operator with hidden operands needs its own
access contract and implementation check.
