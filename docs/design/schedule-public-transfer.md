# Do short public timings transfer to a second start?

CPU replay for #412 and #665. Use the same 14 development rows as
[#663](schedule-trial-pairs.md), each with two starts. Select with one
start, evaluate on the other, then swap. Check input hashes and keep
the source start's original trial candidates and workspace counts.
The runtime's native `taken` function must reproduce the archived pick
before substituting other measurements. It did so in all 28 comparisons.

The evaluation uses the **forced public route** in the other start.
The denominator is the fastest public route with median measured peak
at most the larger of the rules and hand peaks. A transferred choice must
meet that same limit and be within 5% of the denominator. This estimates
selection quality on the archived subset. It does not rerun the A40,
simulate the complete trial, change the score, or measure #665 itself.

| Selection input | Within 5% and peak | Worst ratio |
|---|---:|---:|
| Recorded trial | 20/28 | 1.216 |
| Recorded trial plus 4 MiB charged to kernels | 22/28 | 1.216 |
| Named median of nine | 26/28 | 1.089 |
| Public median of nine | 28/28 | 1.015 |

The two misses with the named median were both c01-52. For c00-39 the
36 MiB read plan wins both trial comparisons at an extra 4 MiB for
kernels. One byte less keeps kernels because the selector requires
strictly more than 32 MiB difference. A separate CPU control of
`_composed._taken` at e6822e67 with the three c00-39 candidates, mocked
card metadata and injected `_own_of` results confirmed this discontinuity.
At 18c8a2d9 the selector still saw zero in that control. The actual
device allocation remains to be measured.

## Sensitivity to short samples

Take every subset of four of the nine public rounds, using the same
round indices across candidates. Choosing by the minimum yields 26 to
28 successful transfers depending on the subset. The failures are
c01-01 (56 of 126 subsets) and c10-02 (10 of 126), both selecting from
start 2. Using the median of four succeeds on every subset. The subsets
overlap and the two transfer directions are related. These rows were
already selected for development. This is a reason to compare estimators
in the final ranking step. In #665 the four-call minimum is only a first
screen, and the archive lacks the individual timed calls from that step.

With a CPU build providing the call extension, from the repository root:

```sh
git fetch origin bd8068907db63f0e49f72a46b45901e9603fc35a
PYTHONPATH=src python -m bench.schedule_public_transfer > transfer.jsonl
python -m unittest bench.test_schedule_public_transfer
```

Methods starting with `extra_` specify bytes. Four-round subsets are
numbered in lexicographic order from zero. A missing or over-budget
target route has a null ratio.
