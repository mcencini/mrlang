# Applying a layout to a solver step (#151, part 2.1)

The native pass starts from the original image, after `finish` has recorded
dependencies and before `forward` or `repeated` assigns storage. A normal
can couple all axes except the place that the existing product analysis
certified independent. A prior declares its own dependencies. The pass
checks every operation and array before changing anything. It moves the axis
bits and all image shapes together and emits the source and local strides
for the existing native carries. These describe the contiguous image that
the runner receives, even when the user gave a strided stack. The last,
overlapping tile still follows the existing rule.

The list pass handles unpreconditioned CG, fixed-iteration FISTA and POGM,
and ADMM with independent inner solves. In ADMM the tape lists each array
on the original domain, with handles bound to their local image. Only the
independent runner can declare that the CG residual carried from one
iteration to the next belongs to that part. The cache key includes the
domain, order, width and strides. On refusal the runner rebuilds a local
list without the transformation.

The product can be flat or the sum of several shots whose layouts agree.
A frame axis drops out for a batch of one, otherwise returning to its
operator's axis. For a spatial cut within a frame the inner solver gets
the layout pass and the outer loop uses the native compressed frame
descriptors. Full-volume permutations leave all dependencies intact,
including a grouped prior that looks across the leading axis. For TV,
the gradient direction axis stays in front of the transformed image.
Wavelet, local sparse and low-rank handles declare their local scratch
before assignment. A rejected ADMM layout rebuilds the list in local
coordinates. An odd centered Fourier factor can introduce phases that
prevent proving independence. Explicit transforms of only the remaining
axes still allow this pass.

Width and order rules are in `arrange.h`. Python still discovers
candidate products, binds reordered priors, copies or lends whole arrays
and arranges nested runners. A measured iteration, an unsafe split,
an unrecognized prior, a saved differentiation tape or a missing
extension method keeps its existing path. The folded-product rule stands.

## CPU development check

Fresh CPU call extension on the x86-64-v4 build, single thread on a Xeon
Platinum 8573C. Use an existing CPU kernel directory with the line, solver
and SENSE modules, and rebuild the call extension there.

```sh
export PYTHONPATH=$PWD:$PWD/src:$PWD/src/tests CUDA_VISIBLE_DEVICES=''
export MRLANG_JIT=0 MRLANG_HALVES=0 MRLANG_WISDOM=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
python tools/build_modules.py "$MRLANG_KERNELS" --only call
taskset -c 4 python -m pytest -q -p no:cacheprovider src/tests/test_step_layout.py src/tests/test_places.py src/tests/test_items.py -k 'test_step_layout or (test_fista_takes_the_same_steps and not wavelet) or (test_shots_with_a_phase and cg) or (test_a_solve_goes_item_by_item and (planes or volumes or contrasts) and not radial) or test_conjugate_gradients or test_what_looks or test_the_step_is_that' --tb=short
taskset -c 4 python bench/step_layout.py
taskset -c 4 python bench/step_layout.py --paired --pairs 128
taskset -c 4 python bench/step_layout.py --admm --cases 100
for flag in --legacy ''; do taskset -c 4 python bench/step_layout.py --time admm $flag; done
taskset -c 4 python bench/step_layout.py --paired --admm
for kind in cg fista pogm; do for flag in --legacy ''; do taskset -c 4 python bench/step_layout.py --time "$kind" $flag; done; done
```

112 focused tests plus nine dedicated full-order and compression tests passed, including all rank-one through rank-four
permutations at widths one and full, rejection without mutation, and
bitwise comparisons against the previous split solver with grouped priors,
starts and subspace images. A separate 300 synthetic solves used four
coils, binary masks, seeds 5000–5299, three place axes, widths 2–5, and
checked entry to the native layout pass on each solve. Maximum relative
CG residual was 8.35e-6. FISTA and POGM had maximum relative image
errors 2.17e-7 and 3.03e-7 against the Python recurrence using an
independent double-precision PyTorch FFT normal. Seeds 6000–6099 tested
ADMM separately. In the reference, 24 Richardson steps replace each
inner CG solve. With normalized maps, binary masks and unit penalty the
system spectrum is in [1, 2], so a step of 2/3 contracts the error by
at least a factor of three. Maximum relative image error was 6.34e-7.
These cases isolate the new path. The [subsequent solver batches](acceptance-checklist.md#offline-evidence-and-physical-replay)
check numerical agreement separately from workspace refusals.

The timing fixture has shape 48 × 64 × 32, width 5 on the last axis.
Both arms use the same build. The first bypasses the pass and uses the
previous shape and stride calculation. Each row gives the bypass then the
pass. Cold and median of seven warm wall times are from separate processes.
Linux peak RSS includes interpreter and libraries, measured before checking
the image. Two additional paired runs give median process CPU times for
16 warm solves in alternating order (one paired run for ADMM).
Times in ms, peaks in KiB. These numbers were measured at the first
working builds of each path, before broadening coverage.

| Solve | Cold | Warm | Peak | CPU run 1 | CPU run 2 | Relative error either arm |
|---|---|---|---|---|---|---|
| CG | 138 / 512 | 50.7 / 112.5 | 304876 / 304720 | 41.11 / 40.79 | 37.01 / 38.14 | 4.07e-6 residual |
| FISTA | 331 / 331 | 117.4 / 115.6 | 306512 / 304856 | 40.95 / 43.52 | 41.63 / 42.06 | 1.56e-7 |
| POGM | 145 / 239 | 70.5 / 95.7 | 305056 / 304788 | 50.74 / 48.97 | 44.62 / 46.17 | 2.60e-7 |
| ADMM | 1882 / 1851 | 1753.7 / 1359.4 | 308792 / 305832 | 346.42 / 342.22 | — | 3.47e-7 |

Concurrent builds shared the CPU quota. Wall times varied widely and
FISTA cost more CPU in both paired runs. These results do not establish
the no-regression criterion.


### Rechecking the paired CPU comparison

The frame loop collapsed the adjacent 48 × 64 axes into a single
3072-entry copy. The specialized list kept both axes in the copy as well
as in the operator. They now use the same test for adjacency in **both**
address spaces. Only the copy descriptor changes. The solver still sees
the original logical axes. The paired warmups check that the bypass and
the specialized list actually ran, and the standalone peak measurement
releases each previous result before starting the next solve.

With the release solver and rebuilt call extension, the two FISTA paths
gave bitwise identical images (relative error 1.47e-7). Separate processes
measured cold 56.28 / 41.40 ms, warm 28.81 / 29.79 ms and peak RSS
298496 / 297920 KiB. For 128 alternating pairs the warm process CPU
medians were 29.96 / 29.28 ms. The median within-pair change was
−0.70 ms with an interquartile range of −3.02 to +2.13 ms. CG measured
26.62 / 25.51 ms and POGM 29.44 / 28.87 ms. These measurements did
not reproduce the old FISTA regression on this single-thread fixture.
The spread and the fresh-process wall times preclude a general
speedup claim. The 300 small checks gave maximum relative errors 8.35e-6
for CG, 2.13e-7 for FISTA and 2.90e-7 for POGM. The separate 100 ADMM
checks reached 6.15e-7.

## Device validation for #151

Both backends use the same host-side frame compression and solver list
transformation. A non-dense frame view is ineligible. The CUDA paired
storage pass runs after the permutation. The host can compile both
descriptors and check local list identity without a CUDA context.
Actual device carries, pairing, residuals, peak allocator use and
throughput require the target. Use an installed package with matching
native bindings, CUDA line kernels and solver libraries.

```sh
export MRLANG_JIT=0 MRLANG_WISDOM=0
python -c 'import torch; assert torch.cuda.is_available()'
python -m pytest -q -rs src/tests/test_step_layout.py
python -m bench.step_layout --device cuda --cases 300
python -m bench.step_layout --device cuda --admm --cases 100
for kind in cg fista pogm admm; do
  for flag in --legacy ''; do python -m bench.step_layout --device cuda --time "$kind" $flag; done
done
python -m bench.step_layout --device cuda --paired
python -m bench.step_layout --device cuda --paired --admm
```

Require entry to the native layout pass on the prescribed solves and
bitwise agreement with the previous split solver for the same backend
and storage. Compare to the independent host reference at relative
residual below 1.1e-5 for CG and relative solution error below 4e-6 for
the finite iterations. Report cold and warm synchronized wall time,
paired medians, allocated and reserved peaks and RSS in separate arms.
The transformation preserves the selected width and solver budget.
No new performance or hardware acceptance threshold is implied.

## Frames and local coordinates

The native list now matches a candidate frame view to consecutive
axes of the original image, including a frame flattened from several
axes. It splits grouped dimensions only at existing boundaries and
checks the strides as well as the lengths. The same plan selects the
width, builds the carry descriptors and maps the axes seen by priors
and gradient terms. Unsupported prior contracts, non-dense views and
reads across frames decline this split. Python still supplies the
operator view, binds tensor arguments and instantiates the chosen prior.
Older host extensions without these methods decline the optimization.
Rebuild the call module with the package.

Run `python -m pytest -q src/tests/test_{step_layout,items,places,few_places}.py`.
The frame controls include all permutations of joined axes for three
asymmetric shapes, swapped equal extents, overlapping strides and
ineligible dependencies. The integrated CPU run passed 834 tests
with 54 physical-device skips. Use the same command with the CUDA
libraries and compare complete solves under the criteria above.

## Split execution and derivatives

The native planner now tries legal layouts in order until the prior binds
or the model selects the whole image. The list supplies the visit order to
the solve, fit, adjoint and tangent callbacks. The outside loop can be over
right-hand sides or over slabs if the map binding is shared. Python binds
tensor views and prior objects and still runs arbitrary user callbacks.
Use the matching call library. An older extension cannot provide this order.

When the last slab has to start early, only the prefix preceding that
start belongs to the previous slab. The runtime exposes this count to the
solve and its derivatives. This prevents a write into a lent initial image
from changing the last slab's seed. Reverse mode discards duplicate output
cotangents. Forward mode now saves the primal tensors for JVP separately.

Run `python -m pytest -q src/tests/test_slab_tolerance.py` with the layout
suite above. All 11 host tests passed, including every width through 31,
both loop orders, prior rejection, exceptions and both derivatives against
an unsplit complex polynomial. Check actual device ownership and peak
memory for overlapping tails on a CUDA build.

[SlabExecution.lean](../../verification/MriVerification/SlabExecution.lean)
proves that the committed prefixes give precisely one owner per valid
position, none outside the axis, and that advancing the start is safe for
positive widths through signed 64-bit counts. This assumes independent
places, successful calls and the stated storage layout. It does not show
that a particular prior is separable or that different streams synchronize.
The executable order and derivative tests above check the native binding.

## Volume axis selection and first use

The shared C++ planner enumerates volume permutations, asks for the
first legal binding and stops. A coefficient axis stays before the
remaining spatial axes. The MRI rewrite checks whether the transforms
can be omitted. Python supplies the actual tensors and axis equality
observations only when asked. Explicit restrictions, including an empty
set, survive. An exception while inspecting weights must abort selection.
Rebuild the call extension together with Python.

Run the two commands on host and target, with the full installed line
library. The second command covers #956. A zeroed slot before the plan
must not make a refilled function look constant. Require relative error
below 1e-5 against first use without a plan, for both schedules with and
without a basis, over two traversals. The card must actually stream the
function from host memory. Check copy/compute overlap separately.

```bash
python -m pytest -q -rs src/tests/test_{layout,step_layout,places,items,few_places}.py
MALLOC_PERTURB_=170 python -m pytest -q -rs src/tests/test_frontend.py::test_a_plan_asked_for_before_the_first_unit_is_there
```

The host layout, places, items and few-places run including the direction
test passed 889 cases with 23 skips. One more needed two pre-existing
compiled forms missing in the local library. That failure reproduced on
the base and passed with the matching forms. The separate step-layout
and first-use run passed 117 cases with 54 device skips. Results overlap.

## Joint series and shifted blocks

`Step::seriesLayout` chooses the input batch and place width from the
frame, worker count and byte limit. For a low-rank prior the native list
uses the same FISTA coefficients as an in-memory solve. The prior owns
the random shifts. `Step::Wavefront` uses them to order the block updates
and group successive iterations by the peak number of live arrays.
Python supplies tensor operations and file reads and writes. The
diagnostic order is materialized only for inspection.

A block owns the unpadded places in its interval. Its padded suffix
consumes saved gradient inputs, once each, before projection. Two blocks
can each need the other's input. At 29 places, width 26 and shift six,
the earlier planner made no progress and the output file ended early.
The native list stages the second input first, accounts for its memory
and releases each saved prefix on its final read. A callback failure
aborts the visit. The limit covers image payloads with a one-iteration
minimum. It does not bound process RSS, the I/O batch, the allocator,
the SVD or library scratch.

Run `python -m pytest -q -rs src/tests/test_joint_series.py src/tests/test_items.py`
with rebuilt libraries on host and target. The original 168 host checks
passed. New controls cover 160 shifted grids, live intervals, budget
cuts, exceptions, stable axis preferences, shape overflow and the
two-block regression. Require relative image error below 2e-6 against
whole-series FISTA. For a card also check copy and solver ordering and
compare peak allocation and synchronized time with the same in-memory
and file-backed controls. A host test cannot measure device residency.
