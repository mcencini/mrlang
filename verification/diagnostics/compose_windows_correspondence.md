# Restricted native window-guard correspondence (#173)

This developer-side diagnostic connects a **particular** actual native planner
path to the premise of an existing machine-checked theorem, not to a newly
asserted universal implementation theorem. It does not change the compiler,
runtime, solver, accuracy policy, exposed algorithm, or any CI workflow.

Pinned source reviewed and executed:

- main `0f4800bfb62f0c771e759e9d8ece89c0a155f19e`;
- `runtime/common/compose.h`, git blob
  `c742034904e00495f43ae9387de2cf826ae154ea`;
- `verification/MriVerification/Passes.lean`, git blob
  `ef9eefa9b530c9ea41e438fd789a04eb4b72252f`.

## Correspondence boundary

`MriVerification.Passes.only_the_window` assumes that prefix outputs are zero
outside a set S, and the suffix depends only on entries in N. Keeping their
intersection is then exact algebraically for every input. An over-approximation
of the intersection is sufficient too; it may retain unnecessary entries.
The separate `weights_through_a_shift` identity translates a pointwise weight
through an integer coordinate shift. Testing the native coordinate/support
selection is not testing that the kernel reads the translated weight correctly.

The test drives the **actual** `compose::detail::Maker::read` with valid
`Factor` descriptions, then calls `Maker::windows`. It sets three spatial
axes, disables transform-pair cancellation and checks the token count and
grid sequence. Since #405 a singleton DFT can disappear. The graph still
includes both sides of that identity, checked against the same native window.
An all-singleton DFT chain keeps its first token. No other omission is allowed
by this fixture. On 3e99c94c the original chain 8 ends in just such a DFT.
The updated diagnostic with seed 412 and 50,000 random chains plus nine fixed
cases admitted 38,965 and rejected 4,479 empty and 6,565 partial-roll cases,
checking 6,311,134 logical positions. The pinned evidence below predates #405. It does not
transcribe the native interval update into a second implementation.

An independently specified finite logical graph explicitly enumerates every
potential nonzero dependency edge of each source operator. The graph admits
positive small 3-D shapes (including singleton/odd axes), forward and adjoint
center/corner resizes, single-axis forward and adjoint DFTs, cyclic shifts,
and finite nonzero pointwise weights. A DFT contributes all edges along its
transformed line. Forward and backward Boolean graph reachability consequently
give the structural support and demand of each stage, not the numerical
support for one random input. The test checks:

- Each actual admitted rectangular window is geometrically valid and contains
  every index lying on an input-to-output path.
- In the subset without nontrivial rolls, membership equals that graph
  intersection at every position in these fixtures.
- A nontrivial roll following partial structural support along the rolled axis
  is refused; a Fourier expansion of that support before a roll is admitted.
- Refusal reasons correspond to empty intersections or the independent
  partial-roll guard in these fixtures.
- The planner may retain extra locations on a roll chain, as its reverse
  demand scan expands a rolled axis to the whole extent. This is safe
  over-retention in these checks, **not** evidence of minimum possible memory.

For example, rotate a 4 x 5 x 5 grid by -4 along its middle axis, take the
forward DFT along the innermost axis, and crop the middle axis
to length 3. The exact predecessor demand is a subset of the native
rectangular predecessor window, and the latter is retained. The test includes
this conservative case explicitly instead of demanding exact minimality.

## Test evidence

Actual pinned header fetched byte-for-byte; local git blob matched. Compile
the diagnostic from the repository root, not a copied implementation:

```sh
c++ -std=c++17 -O2 -Wall -Wextra -Werror -I runtime \
  verification/diagnostics/check_compose_windows.cpp -o /tmp/check_windows
/tmp/check_windows
c++ -std=c++17 -O1 -g -Wall -Wextra -Werror \
  -fsanitize=undefined -fno-sanitize-recover=all -I runtime \
  verification/diagnostics/check_compose_windows.cpp -o /tmp/check_windows_ubsan
/tmp/check_windows_ubsan 921744889 5000
/tmp/check_windows_ubsan 6429304 5000
```

With G++ 14.2.0 (CPU), all three runs completed. In addition to seven fixed
cases per run, the default seed tested 3,000 random chains, and each other
seed tested 5,000. The latter two runs enabled UBSan:

| seed | admitted | empty-support refusal | partial-roll refusal | windows | positions |
| --- | ---: | ---: | ---: | ---: | ---: |
| 72239223 | 2,291 | 298 | 418 | 13,643 | 368,793 |
| 921744889 | 3,903 | 466 | 638 | 23,129 | 629,701 |
| 6429304 | 3,859 | 482 | 666 | 22,871 | 622,266 |
| total | 10,053 | 1,246 | 1,722 | 59,643 | 1,620,760 |

There were 20,497 conservatively retained extra positions in 2,067 windows on
roll chains. Two isolated, uncommitted mutations in the actual header were
rejected by the same oracle: suppressing forward Fourier support expansion
made a valid post-DFT roll incorrectly fail; suppressing the partial-roll
guard admitted a case with partial support. Both were caught in fixed fixtures,
not by chance. No mutation is included in the repository.

## Unclosed proof obligations

This is bounded, source-linked correspondence evidence for the
`only_the_window` precondition, not a proof of all `Factor` descriptions,
tokenization, or buffer uses. No mixed channel matrices, sparse tables,
gather/scatter, branch composition, transforms moved by cancellation or
sample commuting, complex weights, arbitrary strides, numerical kernels,
floating-point equivalence, large machine arithmetic, aliases, lifetimes,
concurrency, A40, or end-to-end compiler/IR certificate is checked. The
existing actual rewrite and kernel tests remain necessary. UBSan here covers
only two small valid-descriptor test runs; it is not heap/race/overflow
verification. In particular neither this test nor the theorem closes the
source-to-machine proof or #173's broad acceptance gate.
