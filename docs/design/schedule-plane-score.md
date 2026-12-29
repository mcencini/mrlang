# A40 plane column ranking after #446

The native score at 7b9fb4e6 picks the fastest **observed** execution in
six of seven rows of the eight-coil table in `runtime/cuda/lines/planes.h`.
Its sole miss is 512 slices of 96². The existing `planes::best` rule picks
the observed winner in all seven rows. The table informed that rule, so
this is a development check only.

## Replay

The columns below identify widths in columns per block. Predictions and
recorded wall times are in milliseconds. Rank includes every width for
which the native score returns a number and the separate passes option.
A dash in the source table provides no evidence about the execution time.
There are 22 numeric observations, including the seven passes timings.

| Slices × plane | Score pick | Rule | Predicted pick ms | Observed pick ms | Observed best ms | Rank of best |
|---|---:|---:|---:|---:|---:|---:|
| 512 × 64² | 16 | 16 | 1.70 | 2.0 | 2.0 | 1 |
| 512 × 96² | 16 | 8 | 3.11 | 4.3 | 4.0 | 2 |
| 256 × 128² | 16 | 16 | 2.53 | 2.7 | 2.7 | 1 |
| 192 × 192² | 8 | 8 | 4.91 | 4.6 | 4.6 | 1 |
| 256 × 256² | 8 | 8 | 10.94 | 10.9 | 10.9 | 1 |
| 64 × 384² | 6 | 6 | 7.67 | 9.9 | 9.9 | 1 |
| 20 × 512² | 4 | 4 | 4.53 | 5.6 | 5.6 | 1 |

At 96² the score predicts 4.55 ms for eight columns. A tie breaker would
never reach it. Both layouts can pair blocks on a processor. Sixteen
columns take 19 rounds, eight columns take 37. The modeled calls term
in `score::in_planes` charges two calls per coil per round, 304 versus
592. At the native A40 launch rate that term alone adds 1.49 ms to the
eight-column estimate. These are model units inside a plane launch.
The one-block correction in #446 does not resolve this ordering.

The rule skips 16 columns when the first transform length is not a power
of two. Retaining its pick as a challenger adds just one candidate across
these seven rows. Taking two by score also covers the observed winner,
with a second candidate on every row. The former gives a specific
disagreement to time on new data. The observed 7.5% loss at 96² comes
from rounded numbers with no individual turns or scatter, so neither
shortlist has a verified timing advantage here.

## How to reproduce

Run from the repository root with a C++17 compiler and Python.

```sh
out=$(mktemp -d)
g++ -std=c++17 -Iruntime bench/schedule_plane_score.cpp -o "$out/planes"
python -m bench.schedule_plane_score "$out/planes"
python -m unittest bench.test_schedule_plane_score
```

The program builds the whole-coil three-axis normal product used by
`src/tests/test_score.py::_alike` with the last two axes transformed.
This reconstruction assumes contiguous complex maps and a complex mask
shared by the coils. The header records the dimensions and times without
a serialized plan. The host adapter uses the existing A40 machine profile,
1024 reserved bytes per block as in the native test, `score::launches`,
`score::in_planes` and `card::seconds`. The ranking includes unmeasured
widths and refuses to evaluate a pick that has no recorded time. It
runs no kernels and makes no claim about memory or image correctness.
