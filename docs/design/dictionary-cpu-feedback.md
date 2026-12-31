# How compact CPU matches diverge during reconstruction

The [native CPU replay](dictionary-cpu-native.md) found different final
labels after running FISTA with two scorers on the same compact dictionary.
[This audit](../../bench/dictionary_cpu_feedback.py) separates a change in
the selected label on a common image from a change in the image itself.

With the rebuilt CPU formula module required by the native replay, run
`MRLANG_WISDOM=0 taskset -c 3 python -m bench.dictionary_cpu_feedback` from the repository
root with assertions enabled. It prints one JSON record per atom type.
These results used d5961715, PyTorch 2.16.0+cpu and one Xeon 8573C thread.
The six cases per type combine seeds 254 and 255 with clean, 40 dB and
20 dB data. Each starts both paths from the same eight-step CG image.
The audit saves every projection input and output and constructs full
400 × 576 reference score tables. Its memory use is specific to this
small diagnostic.

Pin the CPU planner when comparing counts. Replaying after the
[compact tile reuse change](dictionary-cpu-reuse.md) at e1f8214e with
`MRLANG_WISDOM=0` reproduced both JSON records byte for byte. With
planner measurements enabled on the same revision, one run instead
gave 825 real and 219 complex final differences. The conclusions below
are unchanged. The counts are specific to these arithmetic paths.

## Replaying a common image

For each of 41 dictionary projections in a 40-step FISTA solve, feed the
native path's pre-projection image to both matchers. Reconstruct the
directions from stored FP16 components and normalize again in FP64.
The reference score is the absolute complex inner product with the unit
signal. Loss is the best reference score minus the selected score.
These measurements isolate arithmetic on the stored dictionary. They
exclude the effect of rounding the original atoms for storage.

| Atoms | Voxel visits | Labels differing | Largest FP64 winner gap among changes | Largest loss for either scorer over all visits |
|---|---:|---:|---:|---:|
| Real | 141,696 | 3,021 | 3.92e-7 | 3.92e-7 |
| Complex | 141,696 | 311 | 3.24e-7 | 3.24e-7 |

No FP64 winner tied exactly with the runner-up. FP32 ties remain possible.
Forcing each backend to use the other's labels on these common inputs
gave equal scale and projection tensors in every check. The script checks
these equalities and the existing 2e-6 score-loss limit.

The native scorer uses a power-of-two signal scale. Dividing each query
by its largest absolute real or imaginary component first, as in the
PyTorch scorer, changed 2,734 real and 346 complex labels relative to
the original native result. Differences from PyTorch fell to 1,250 and
285. Scaling therefore matters, especially with real atoms. This control
leaves other differences in place, including the reduction order and
comparison of squared magnitudes versus magnitudes.

## Following separate images

The table compares the two paths on their own inputs at selected projection
calls. The final column compares matches on the two returned images.

| Atoms | Call 1 | Call 11 | Call 41 | Final changes out of 3,456 |
|---|---:|---:|---:|---:|
| Real | 191 | 805 | 819 | 820 |
| Complex | 36 | 235 | 221 | 221 |

Rescoring the PyTorch final images with both matchers changed zero labels
for either atom type. On the native final images only three real labels
and zero complex labels differed. Yet using the opposite path's final
labels on each image exceeded the 2e-6 loss limit at 222 real and 221
complex voxels in each direction. Maximum losses were about 1.28e-4 and
1.26e-4 respectively.

On these cases an initially ambiguous choice can feed back into subsequent
projections and produce a materially different match. A final rescore
alone cannot recover the other trajectory. An experiment targeting label
agreement should test a common decision rule for ambiguous rows inside
each projection and charge its cost throughout the solve.
