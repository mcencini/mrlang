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
