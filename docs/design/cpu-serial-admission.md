# CPU owner count and slab choices (#412 S4–S6)

## Trial cost on fresh grids

Keep the existing production policy. For these short workloads direct
binding of fewer owners was promising. Timing two extra candidates seldom
paid for itself. The [collector](../../bench/schedule_cpu_admission.py)
uses fresh synthetic grids and the real CPU runtime. The
[private controls](../../bench/schedule_cpu_admission.patch) extend the
[previous comparison](scheduling-acceptance.md#fft-batching-and-ordered-cpu-writes)
in temporary copies of the runtime only.

The fallback is the formula's ordered parallel coil traversal. Cross
one, two and four owners with one multidimensional FFT or separate
axis FFTs in reverse axis order. The grid, mask, maps, ordered additions
and named transform graph stay fixed. All six modes must be eligible.
All were forced on 48 × 80, 8 × 20 × 24, 96 × 144 and 12 × 32 × 36,
four and eight coils, in two process orders per build. Every application
used a retained public SENSE normal in an eight-step CG solve with
regularization 0.05, alternating two right-hand sides. Recheck the
selected name, retained handle, step count and input immutability.
All 3,072 solves agreed with independent centered complex128 FFT and CG
iterates within 2.06e−7 relative L2 error.

[Raw solves](data/cpu-admission.jsonl) include setup on the first solve
of each candidate. Four useful fallback solves and one discovery are
common. In each three-name comparison charge four extra solves for each
of the other two names. Only the median of solves 2–4 votes, with
fallback first on ties. Compare the next twelve separately measured
solves of the winner to the same twelve of the fallback. Charged cost
includes discovery, binding, the useful prefix and every rival trial.
The extra column for process startup includes imports, runtime and
library initialization once per side, as if starting a fresh job for
that case. The order of all six methods is shuffled each round.
These are matched replays of measured calls. They omit the Python
replay arithmetic and cannot reproduce cache interactions of running
just three names.

| Portfolio beside four owners | Median extra trial ms | Twelve-solve ratio | Charged ratio | With startup | Charged wins |
|---|---:|---:|---:|---:|---:|
| Two owners and four axiswise | 308.23 | 0.902 | 1.304 | 1.028 | 2/32 |
| Two owners and serial | 207.26 | 0.795 | 1.197 | 1.014 | 8/32 |
| Two axiswise and serial | 233.18 | 0.867 | 1.196 | 1.016 | 7/32 |

Ratios are medians of paired times relative to the formula. Below one
is faster. Without any rival trials, directly forcing serial won 26/32
paired totals at median 0.823 and two owners won 25/32 at 0.808.
Using serial only up to the earlier 4,096-voxel observation won 14/16
changed pairs. That direct rule was tested at only one smaller volume,
3,840, and one larger volume, 13,824. Other builds shared the host.
Startup took 9.670 and 3.462 s for Clang and 8.773 and 4.898 s for GCC.
Median discovery was 50.45 ms. The high variability and CPU contention
make a fixed crossover unsafe to infer.

### Matched resource and search budgets

Each compiler's comparisons share one library, initialization, metadata
and discovery per problem. Concurrent private builds including copying
the temporary tree took 163.76 s for Clang 18.1.8 (700,632 bytes)
and 223.96 s for GCC 14.2 (1,236,424 bytes). These are whole-library
costs. No smaller library was credited to a pruned set. Each portfolio
gets the same transient workspace cap of four complex64 grids. The
reported need is exactly one, two or four grids by ownership. At one
byte below each threshold the replay excludes the corresponding two
methods. At each threshold the fallback becomes serial, two or four
owners respectively. Below one grid the restricted family refuses.
This tests reported workspace and excludes unrelated runtime allocations.

Exhaust all ten distinct three-name sets retaining the fallback.
Also model previous six-call timings by averaging the old four-CPU
ratios across compilers, interpolating two owners halfway to serial,
and multiplying by the axiswise factor where applicable. Keep the two
lowest estimates beside the fallback. Perturb the serial and axiswise
factors independently by −25%, zero and +25% and repeat the same vote.
The calibrated screening scores are simulations. The costs below
come from replay on hardware. The best exhaustive set is retrospective.

| Eight pairs each | Admit serial and two | Calibration range | Best of ten |
|---|---:|---:|---:|
| Clang 2D | 1.131 | 1.131–1.357 | 1.131 |
| Clang 3D | 1.144 | 1.090–1.317 | 1.064 |
| GCC 2D | 1.266 | 1.212–1.312 | 1.212 |
| GCC 3D | 1.363 | 1.278–1.392 | 1.265 |

## Mixing passes and kernels by slab

The [second probe](../../bench/schedule_cpu_slabs.py) uses the ordinary
installed CPU runtime and a different family of SENSE normals. The
sampling weight is shared across every through-plane frequency. It
commutes with the through-plane Fourier transform, so the adjacent
inverse and forward through-plane transforms cancel in the normal.
Sensitivity multiplication lies outside that pair and stays local.
This allows exact independent spatial slabs. The search accepts a
two-dimensional mask only. A mask varying along the third axis, a
forward encoding or a coupled regularizer would need a separate proof.

For each of two slabs independently choose a named in-plane pass (P)
or kernels of the factors (K). Also choose whether to retain the
complex64 maps and forced handle (uppercase) or recompute maps from a
shared coil field times a spatial modulation and rebind (lowercase).
The [archive](data/cpu-slabs.jsonl) covers all 16 combinations for each
grid, including unequal slab widths. The operands are fixed for the
experiment. Each application checks the forced decision and bound handle.
The separate-kernel path has a null composed handle. All 224 outputs
matched a full 3D complex128 centered Fourier reference within 2.17e−7
relative infinity error. A probe of depth five lacked a unique matching pair of
pass and kernel routes and was excluded before timing a full comparison.

Price the resident expanded maps, largest transient slab maps, local
output and reported workspace, with transient costs added within a slab
before taking the maximum. Caller arrays, final output, compiler and
opaque native storage are excluded. Compare every distinct price and
one byte below it. From fitting ways retain one per P/K sequence,
favoring more retained map bytes. After the first call, three calls
vote by median and a separate three evaluate. Setup is recorded
separately. Equal costs can still represent different slab schedules.

| Grid | PP bytes | pp bytes | PP setup ms | PP warm ms | pp warm ms | Unrestricted vote | Best warm |
|---|---:|---:|---:|---:|---:|---|---|
| 3 × 20 × 24 | 61440 | 46080 | 46.224 | 0.131 | 32.925 | PK | PP |
| 4 × 24 × 32 | 122880 | 73728 | 14.105 | 0.139 | 219.852 | PP | PP |

Reconstruction includes operator creation and binding on every call.
It reduces modeled peak but is very costly here. At the smallest fitting
budget only pp survives. At the largest budget the mixed selection on
the smaller grid cost 2.48 times the best. This is a bounded host search
over existing native plans. Production integration, internal pass-level
recomputation, coupled slabs and device execution remain open.

## Reproduce

Use the CPU source and test paths, an installed x86-64-v4 kernel tree
in MRLANG_KERNELS and the matching runtime source revision. The private
builder checks its inputs before patching. Select four available CPU
IDs for the team and one for the independent single-thread probe.

```bash
set -e
export CUDA_VISIBLE_DEVICES='' MRLANG_WISDOM=0 MRLANG_JIT=0 OMP_WAIT_POLICY=PASSIVE
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
work=$(mktemp -d)
for cxx in clang++ g++; do
  python -m bench.schedule_cpu_admission_build "$work/$cxx" --compiler "$cxx" &
done
wait
for repeat in 0 1; do
  for cxx in clang++ g++; do
    MRLANG_KERNELS="$work/$cxx" taskset -c 0-3 python -m bench.schedule_cpu_admission \
      --compiler "$cxx" --repeat "$repeat" > "$work/$cxx-$repeat.jsonl"
  done
done
cat "$work"/*.jsonl > "$work/archive"
python -m bench.schedule_cpu_admission --archive "$work/archive"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 4 python -m bench.schedule_cpu_slabs --collect
python -m bench.schedule_cpu_slabs
python -m pytest -q bench/test_schedule_cpu_{admission,slabs,batch,distribution,waits,coverage}.py
```

With no arguments both replay programs read the checked-in development
rows. The original slab probe overlapped the second GCC process, on a
separate CPU under a shared quota. Expect timing differences.

## Which CPU can reuse a trial?

The production choice and processor calibration now include a
[CPU deployment signature](../../src/mrlang/_cpu_target.py). It keys
the selected binary level, library contents, architecture, OS and
runtime versions, PyTorch build configuration, FFT provider, worker
settings, allowed CPU set and visible L2 domains. AOT compiler or flag
changes that alter the binaries change the digest. Byte-identical AOT
outputs share the same effective build. The compiler on PATH need not
be the one that built the deployment. Unknown topology stays unknown.
Cache domain size is a description of a shared resource, never an
allocation guarantee. The cost model uses the selected binary's
vector class, so forcing the baseline x86 binary on an AVX-512 host
no longer prices wide vectors. Existing measured curves still describe
memory throughput and FFT cost at each thread count.

A winner also depends on the calibration values and variant list.
Changing a calibration invalidates a trial, while a JSON round trip
preserves the key. `src/tests/test_cpu_target.py` changes these inputs
individually and checks the actual winner lookup. Build metadata and
topology per affinity set are memoized for the process. Restart after
replacing binaries or changing physical topology. Retained operator
handles are already bound and need fresh planning on deployment changes.
This does not change CUDA keys or enable the private ownership variants.

## Opt-in CPU execution

The [planner](../../src/mrlang/cpu_slabs.py) implements the two storage
decisions and mixed routes through the installed MRLang CPU interfaces.
It does not load the private benchmark controls. With one Torch worker
and `MRLANG_WISDOM=0`, use the callable wherever a fixed normal is
accepted. For example, take four base sensitivities of shape (4,12,16),
a modulation of shape (5,12,16), a real mask of shape (12,16) and an
image-space right-hand side of shape (5,12,16).

```python
import mrlang as mr
from mrlang.cpu_slabs import plan_sense_slabs

normal = plan_sense_slabs(
    base, modulation, mask,
    cut=3,
    route=("passes", "kernels"),
    storage=("retain", "recompute"),
)
print(normal.chosen, normal.budget)
x = mr.cg(normal, rhs, lam=0.25, iters=5)
```

The maps are `base[:, None] * modulation` in complex64. The float32
mask represents a single sampling weight image shared by all coils
and through-plane frequencies. The planner refuses higher-rank masks.
It applies the normal only. The cancellation above allows each spatial
slab to use even a complete local 3D FFT. In particular a three-plane
slab can take a full local transform when the measured in-plane-only
route was absent. The mathematical identity does not require the two
slabs to have the same depth. Different FFT decompositions can round
differently.

By default the split is after half the depth rounded up. For each
slab inspect native pass names and the executable kernels of the
factors. Among pass names ending in the ordered `passes` traversal,
keep the one with least reported traffic, then workspace, then name.
Reject a rewritten sampling layout rather than restoring names from a
different operator. With both routes available there are sixteen plans
for the selected cut. `candidates` lists the feasible plans and
`refusals` gives missing routes and over-budget alternatives.
Automatic choice prefers fewer operator rebuilds per application,
then fewer recomputed map bytes, fewer separate-kernel routes and
smaller estimated peak. This fixed ordering reflects high rebinding
costs in the probe. It does not predict speed. Both pins can take
one value for both slabs, a pair, or `"auto"`.

The plan counts the full returned image in addition to the logical
storage and workspace convention of the probe. It checks the remaining
`mr.memory` budget after solver reservations before binding retained
maps and again before each replay. For a 3 × 12 × 16 image and four
coils the two local pass routes need 29,184 bytes when both sets of
maps are retained and 23,040 bytes when both are recomputed. A separate
`max_retained_bytes=6144` allows just the one-plane bank to stay.
These limits apply to logical arrays and advertised work. They exclude
caller-owned factors and input, private FFT scratch, internal packing,
allocator overhead and planning metadata. They are not RSS limits.

Use contiguous versioned fixed coefficients. Keep them unchanged,
including through external aliases. Version checks reject ordinary
in-place updates before replay and check again after it. Unsynchronized
mutation or writes bypassing version counters violate this contract.
A plan refuses concurrent calls, tracked operands, autocast, a worker
count other than one, wisdom selection, a smaller slab width than the
chosen split or a change in bound execution identity. Callers must
maintain the same runtime and thread settings throughout execution.
There is no backward rule for this planner.

Run `python -m pytest -q src/tests/test_sense_slabs.py` with CPU
libraries available. The tests disable JIT, assert no compilation,
exercise both directions of mixing, check bitwise repeatability within
a plan, compare with full-volume centered complex128 FFTs and check
five public CG steps against an independent recurrence. They cover
budget cliffs, reservation, mutation, layout, unsupported coupling and
fallback when one or both slabs lack pass names.

All 13 checks also passed after repacking the current Python package
with a previously built Linux x86-64-v4 CPU wheel's native payload,
installing to a separate directory and clearing both kernel and compiler
overrides. The test process checked the installed module and lines
library paths and recorded zero JIT compilations. This verifies replay
with the existing native ABI. It does not rebuild those binaries.

## Executable search space

Run `python -m pytest -qs bench/test_schedule_search.py compiler/test/test_product_search.py src/tests/test_sense_slabs.py`
from a CPU build with LLVM 18. The first suite checks prefix legality,
equivalent schedules, thresholds and exhaustive search. The second uses
the same search on a fresh specialized 5 × 67 packed BF16 product.
It asks LLVM for one, two or four lanes and one, two or four unrolls.
These are requests. The compiler may ignore them. Deduplication compares
the entire built binary, so distinct binaries with equivalent behavior
may survive. Each is launched and compared with complex128 multiplication.
On Linux x86-64 with Clang 18 we found nine different shared objects.
The smallest occupied 15,616 bytes. The width-two beam retained two legal
choices at that cap and none one byte below. This tests a package limit,
not speed. The test compiles all choices for its oracle.

The third suite exercises the independent slab decisions above with
named native passes and kernel boundaries. It exhausts the small product
of choices after selecting one available pass per slab. The CPU owner,
reduction, FFT batching and tiling comparisons are recorded in
[scheduling acceptance](scheduling-acceptance.md). The search layers
operate at different times. An installed application can only select
compiled implementations. There is no runtime recompilation of the
nine test binaries or claim of global optimality over arbitrary graphs.
