# Replayable Gram rewrite certificates

The [developer checker](../../verification/diagnostics/gram/certify.py)
checks one actual pass boundary for #173.02. It generates a source
module for each admitted guard tuple, runs the normal-product pass
with MLIR verification enabled, and records the source, complete
result, guard values and stable Lean theorem identifier. The
certificate is plain JSON. Replaying reconstructs the source, checks
the theorem against the guard and existing Lean axiom audit,
independently constructs the expected packed program, and requires
the recorded and freshly transformed output to equal its canonical
MLIR. Replay only runs the compiler on reconstructed modules.

## Scope of the interface

- The [paired theorem](../../verification/MriVerification/SubspaceGram.lean)
  `MriVerification.gram_paired_rewrite` covers the ordered product
  Bᴴ Mᴴ M B. The basis argument is the same on both sides and the
  second mask use is its own adjoint. Real and complex masks qualify.
- `MriVerification.gram_once_rewrite` covers Bᴴ M B for a real mask.
  Require the varying-weight attribute and an argument as the source.
- Require an unpacked rank-two complex basis and a rank-two image with
  axis 0 or 1. The mask rank cannot exceed the number of axes starting
  at that axis. No extra uses, paired components, extra operations or
  other dialect forms are admitted. Check the original argument order,
  weight multiplicity, output rank, packed triangle, contraction axis,
  application and return. Dynamic dimensions must realize the exact
  finite shapes assumed by the theorem. Runtime shape checking remains
  an external obligation.

MLIR's `--verify-each` checks well-formedness after the pass. It can
accept a well-typed change of mathematical operand. The independent
target check closes that gap on this fragment. Exact printer matching
may refuse a harmless change. Recheck the template after printer changes.
Lean handles exact complex algebra, and [formal CI](../../.github/workflows/formal-verification.yml)
checks the theorem bodies and axioms. The Python check locates the
statements and audit entries. It does not itself run Lean or verify
floating-point equivalence. There is no execution-time checking cost.

## Layout and LLVM experiments

For the upper-triangle expression in [EmitLines](../../compiler/lib/Dialect/MRI/EmitLines.cpp)
the script checks that the source spelling still occurs. Translation of
the expression to SMT and Alive2 is manual. Neither tool consumes the
entire generated kernel.

Z3 checks the unsigned product bound and the widened address for
0 ≤ lo ≤ hi < rank and 0 ≤ site < sites. With stride at least sites,
each slot precedes the next column or row start. Consecutive starts
are ordered and contiguous lanes in a slot are distinct. These facts
establish disjoint offsets within one buffer. They assume a valid
allocation and the caller's base, extents and strides. Check the byte
extent separately for eight-byte entries. The fixed shapes use ranks
1, 8, 32, 256 and 65,536 with 253 sites at stride 256. At each shape
the violation query is unsatisfiable and allowing site = stride gives
a counterexample. An oversized rank, stride shorter than the site
extent and byte overflow fail before querying. This does not prove
that unrelated base pointers cannot alias.

Alive2 checks [an i32 refinement](../../verification/diagnostics/gram/packed.opt)
of the unsigned triangular index, replacing division by two with a
logical right shift. Its standalone transformation language models the
LLVM integer operations. With defined, non-poison loop inputs the
rewrite passed and a shift by two failed with a value mismatch.
An initial unrestricted-input run timed out. Treat a timeout as
inconclusive. There is no claim about arbitrary LLVM, loads, pointer
provenance, poison propagation from the enclosing loop or devices.

## Reproduction

Use an LLVM 18.1.8 developer build of mrlang-opt, Z3 4.13.3 and
[Alive2 ddff8b9d](https://github.com/AliveToolkit/alive2/commit/ddff8b9d690bc386458b811c2f0d0e226eab99e4).
Build its standalone `alive` target with re2c 4.1 and Z3 development
headers. On this host Clang 18 with libstdc++ 14 needed the additional
C++ flags `-include algorithm -include cstdint -include limits -include iostream`.
The tools are external developer dependencies. No changes to the
compiler, runtime or wheel are required.

```bash
export MRLANG_OPT=$PWD/build/compiler/mrlang-opt
check=(python verification/diagnostics/gram/certify.py --opt "$MRLANG_OPT" --alive "$ALIVE" --z3 "$Z3")
"${check[@]}" > /tmp/gram.jsonl
"${check[@]}" --replay /tmp/gram.jsonl
python -m pytest -q verification/diagnostics/gram/test_certify.py compiler/test/test_formal_subspace_gram.py
```

All nine certificates replayed. Thirty tests passed, including altered
inputs, swapped operands, incorrect packing, changed return values,
false guard tuples and substituted theorem identifiers.
