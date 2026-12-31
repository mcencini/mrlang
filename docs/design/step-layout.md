# Applying a layout to a solver step (#151, part 2.1)

The CPU pass starts from the original image, after `finish` has recorded
dependencies and before `forward` or `repeated` assigns storage. A normal
can couple all axes except the place that the existing product analysis
certified independent. A prior declares its own dependencies. The pass
checks every operation and array before changing anything. It moves the axis
bits and all image shapes together and emits the source and local strides
for the existing native carries. These describe the contiguous image that
the runner receives, even when the user gave a strided stack. The last,
overlapping tile still follows the existing rule.

This covers standalone unpreconditioned CG with the existing per-part
reductions, and fixed-iteration FISTA and POGM with L1 (including groups),
L2 or nonnegativity. A single flat encoding or several shots sharing a
layout may supply the product. A measured iteration, coupled or unknown
axis, non-image scratch, nested solve or a missing extension method keeps
the old path. This does not reassign the axes of a saved differentiation
tape. The Python product and prior bindings, frame groups and full-volume
layouts still need migration. The existing folded-product rule stands.

## CPU development check

Fresh CPU call extension on the x86-64-v4 build, single thread on a Xeon
Platinum 8573C. Use an existing CPU kernel directory with the line, solver
and SENSE modules, and rebuild the call extension there.

```sh
export PYTHONPATH=$PWD:$PWD/src:$PWD/src/tests CUDA_VISIBLE_DEVICES=''
export MRLANG_JIT=0 MRLANG_HALVES=0 MRLANG_WISDOM=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
python tools/build_modules.py "$MRLANG_KERNELS" --only call
taskset -c 4 python -m pytest -q -p no:cacheprovider src/tests/test_step_layout.py src/tests/test_places.py -k 'test_step_layout or (test_fista_takes_the_same_steps and not wavelet) or (test_shots_with_a_phase and cg) or test_conjugate_gradients or test_what_looks or test_the_step_is_that' --tb=short -x
taskset -c 4 python bench/step_layout.py
taskset -c 4 python bench/step_layout.py --paired
for kind in cg fista pogm; do for flag in --legacy ''; do taskset -c 4 python bench/step_layout.py --time "$kind" $flag; done; done
```

70 focused tests passed, including all rank-one through rank-four
permutations at widths one and full, rejection without mutation, and
bitwise comparisons against the previous split solver with grouped priors,
starts and subspace images. A separate 300 synthetic solves used four
coils, binary masks, seeds 5000–5299, three place axes, widths 2–5, and
checked entry to the native layout pass on each solve. Maximum relative
CG residual was 8.35e-6. FISTA and POGM had maximum relative image
errors 2.17e-7 and 3.03e-7 against the Python recurrence using an
independent double-precision PyTorch FFT normal. These cases isolate the
new path. The broader random-solver campaign remains open.

The timing fixture has shape 48 × 64 × 32, width 5 on the last axis.
Both arms use the same build. The first bypasses the pass and uses the
previous shape and stride calculation. Each row gives the bypass then the
pass. Cold and median of seven warm wall times are from separate processes.
Linux peak RSS includes interpreter and libraries, measured before checking
the image. Two additional paired runs give median process CPU times for
16 warm solves in alternating order. Times in ms, peaks in KiB.

| Solve | Cold | Warm | Peak | CPU run 1 | CPU run 2 | Relative error either arm |
|---|---|---|---|---|---|---|
| CG | 138 / 512 | 50.7 / 112.5 | 304876 / 304720 | 41.11 / 40.79 | 37.01 / 38.14 | 4.07e-6 residual |
| FISTA | 331 / 331 | 117.4 / 115.6 | 306512 / 304856 | 40.95 / 43.52 | 41.63 / 42.06 | 1.56e-7 |
| POGM | 145 / 239 | 70.5 / 95.7 | 305056 / 304788 | 50.74 / 48.97 | 44.62 / 46.17 | 2.60e-7 |

Concurrent builds shared the CPU quota. Wall times varied widely and
FISTA cost more CPU in both paired runs. These results do not establish
the no-regression criterion.
