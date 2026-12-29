# Optional SMT feasibility check: machine-arithmetic guards (#173)

This is a developer-side experiment, not a new runtime dependency, Lean theorem,
verified C++ translation, compiler pass, allocation limit, or performance claim.
The three already-merged guards are small candidates for an independently checkable
rewrite/certificate interface. The companion script hand-encodes their arithmetic
obligations in SMT-LIB and calls a locally installed Z3 shared library through
Python's standard-library ctypes. The source-to-formula correspondence below must
be reviewed separately (the script does not read or translate the C++). An
independent native regression run is complementary evidence, not a proof of
general source correspondence.

## Source snapshot and modeled obligations

Source snapshot: main commit `1864675833b7e56fa6ca004aa1806d762603f030`.
Exact Git blob IDs verified from the repository and local native test inputs:

| Source | Blob | Source rule |
|---|---|---|
| `runtime/cpu/scratch.cpp` | `1174e53a2c3a511bc8e9a147742b30aef7d6fc02` | `mrlang_take`: reject bytes above SIZE_MAX minus the 64-byte header before narrowing/addition (#313) |
| `runtime/common/list.h` | `4f0cf0559e95254f85f2f3dc488f01f2eac243cb` | `entries`, `half_entries`: validated extents, checked signed product, rounded-up packed-half count (#302) |
| `runtime/common/budget.h` | `a1dcb3cd76acc6670800ac50727e772d4d43030a` | `allowed`: nonnegative byte inputs, share in [0,1], bounded float-to-integer conversion, optional requested cap (#319) |

### Scratch size

Use a 64-bit unsigned input and independently model both 32- and 64-bit
`size_t`. An exact 65-bit widened sum accommodates the entire input plus 64.
The native unsigned guard is equivalent to representability of this widened
sum; accepted narrowing and addition give that exact result. For every valid
payload offset i (0 <= i < bytes), the corresponding byte offset 64 + i is
strictly less than the size. These are arithmetic facts only, not a guarantee
of successful allocation or valid object provenance. The 32-bit model is not
a 32-bit native build. No pointer, allocation/cache, alignment, concurrency,
ownership, or double-free property is claimed.

### Cardinality and packed-half count

The first source loop rejects negative extents before taking the empty-tensor
return. The second loop therefore starts at n = 1 with strictly positive
extents s, whenever reached. Given positive int64 values n and s, the exact
integer guard n <= floor(INT64_MAX / s) is equivalent to representability
of n*s. This is the induction step (n*=s remains positive and representable);
the script does not prove that the C++ enumerates the axes correctly.

For all nonnegative signed 64-bit n returned by entries, the bit-vector model
of signed n/2 + n%2 equals the independent 65-bit unsigned (n+1)/2, proving
the exact rounded-up count including zero and INT64_MAX. No upstream shape,
index or byte-product guarantee beyond this local predicate is implied.

### Memory headroom budget

Assume IEEE binary64 with round-to-nearest ties-to-even (RNE) for the numerical
operations and truncation toward zero for the final C++ cast, finite validated
share h in [0,1] and free/own in [0,INT64_MAX]. In particular, a float
conversion of INT64_MAX can round up to 2^63.

The source computes left=double(free), all=left+double(own),
a=left-h*all, b=left/2, c=left*(1-h), and most=min(max(a,b),c).
The SMT floating-point obligations are compositional:

- The int64-to-binary64 conversion lies in [0,2^63], so all lies in
  [0,2^64]. Multiplying a nonnegative value bounded by 2^64 by a share
  in [0,1] preserves that interval. Subtracting these finite bounded values
  yields finite a; the alternative single fused multiply-add is also
  checked for finiteness.
- b is finite and nonnegative. 1-h remains a share, so c is finite and
  nonnegative. The C++ comparison-based min/max rules therefore give
  finite, nonnegative most. The model uses the actual ordering of the
  std::min/std::max comparisons, including equality.
- For most >= left the source returns exact free rather than converting
  the floating-point estimate. Otherwise (since neither value is NaN),
  most < left <= 2^63, and the truncating cast is representable. It
  further returns a signed integer in [0,free], accounting for the rounding
  of double(free); this bound is checked with floating-point conversion
  and signed integer comparison, not assuming double(free)=free.
- The final optional cap by asked preserves 0 <= result <= free and
  result <= asked when asked is nonnegative.

The checks establish representability/output bounds under these floating-point
assumptions, not the tightness or usefulness of the heuristic; no numerical
equivalence of differently contracted/reassociated arithmetic is claimed.
Alternative rounding modes, non-IEEE compiler behavior, fast-math assumptions,
and the other budget helpers are outside this model. User-specified headroom
or budget remains unchanged and is not optimized by SMT.

## Reproduction and concrete evidence

From the repository root with a system Z3 shared library available:

```sh
python verification/diagnostics/smt_native_guards.py
```

Local run: Z3 4.13.3.0 on Linux x86-64, Python 3.12; 20 expected UNSAT
counterexample queries and six expected SAT mutant queries, roughly three
seconds total. Each check has a 5-second timeout and unexpected SAT, UNSAT
or unknown fails. No proof object is emitted or checked by an independent
kernel; Z3 is the trusted decision procedure for this experiment. A first
monolithic budget floating-point query exceeded the 5-second timeout;
decomposing it into separately checked range obligations made the boundary
contract tractable. This is a feasibility demonstration, not a solver
performance benchmark.

Concrete mutant witnesses from the run (different solver versions may find
other valid ones):

- Checking the payload alone instead of its header at width 32 or 64 accepts
  bytes=0xFFFFFFC0 or 0xFFFFFFFFFFFFFFC0 respectively (the widened sum is
  one past the representable range).
- Checking only after narrowing to 32 bits can accept 0x4000000000000000.
- Rejecting equality in the cardinality division guard rejects the valid
  n=4611686018427387903, s=2; the product still fits.
- Using signed (n+1)/2 for packed-half size fails at n=INT64_MAX. The
  mutant uses a wrapping BV sum solely to exhibit the out-of-range signed
  intermediate (in actual C++, signed overflow would be undefined).
- Converting the rounded budget unconditionally can see 2^63: for example
  free=0x7FFFFFFFFFFFFE31 rounds to that value. At zero share most=left,
  so this is an unsafe conversion in the absence of the native guard.

For native cross-checks, exact source and tests from the pinned main snapshot
were materialized and Git hashes verified. Existing standalone native tests
on G++ 14.2 produced:

| Existing native test | Local observed result |
|---|---|
| `compiler/test/test_solver_sizes.py` | 15,017 native cardinality cases passed under UBSan |
| `compiler/test/test_scratch_sizes.py` | 64 invalid payloads rejected before allocation; ordinary sizes and cache preserved |
| `compiler/test/test_budget_sizes.py` | 10,215 native budget checks passed under UBSan |

The scratch test's LeakSanitizer initially reported its fatal ptrace limitation
in this container; it was rerun here only with `ASAN_OPTIONS=detect_leaks=0`.
No test or CI configuration was changed and no leak-coverage claim is made.
No A40, full package, or production performance test was run.

## Integration boundary

For a future rewrite or shape guard interface, first define an unambiguous
mapping from typed compiler/native operations to mathematical or machine
expressions, including widths, signedness, overflow, finite precision and
preconditions. Check the actual emitted guard and its operands, not only a
separately written formula like this one. Record source/IR identity, target
and flags, assumptions and solver version with any result; unknown or timeout
cannot license a transformation. Keep user-directed algorithm/precision and
scheduling overrides intact; this developer diagnostic never runs during
reconstruction or training.

Alive2 tooling is not installed here and has not been evaluated. These
SMT checks do not claim Alive2 support for MRI dialect operations, a compiler
certificate implementation, native event/provenance safety, races, or GPU
semantics. The #173 certificate/SMT/Alive2 milestone remains open.
