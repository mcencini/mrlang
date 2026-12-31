# Spatial priors in a masked reconstruction (#287.08)

[Reproduction program](../../src/tests/bench_stencil_mri.py) and
[raw timing samples](data/stencil-mri.jsonl). Run on Linux from the
source tree with Python 3.12, CPU PyTorch, MRLang CPU libraries and
`MRLANG_OPT` pointing to the MLIR compiler.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MRLANG_HALVES=0 MRLANG_WISDOM=0 MRLANG_JIT=1
taskset -c 0 python src/tests/bench_stencil_mri.py
python -m pytest -q src/tests/test_stencil_mri.py
```

The program generates a complex phantom and four smooth normalized
receive maps. Each of six iterations uses the residual of a noisy
undersampled Cartesian acquisition, a data consistency step of 0.85
and an 8% blend with two consecutive periodic binomial filters inside
a spatial mask. The three experiments retain every third, fourth or
fifth line respectively plus the central eleven. The prior weights
are the outer product of normalized Pascal rows of orders 2, 4 and 6.
Changing the radius changes the offset and coefficient arrays. Neither
the acquisition nor the filter needs a new application-specific kernel.
For varying weights, nonlinear pointwise operations and routed channels
see the [staged comparison](stencil-stages.md). The direct, separable
and FFT comparisons here require a translation invariant filter.
The spatial mask applies **after** both filtering steps.

Each method starts in a separate fork from a single-threaded parent.
One build child emits a 100,280-byte bundle. The recorded build took
2.38 s with a populated compiler cache. Execution children disable JIT
and verify zero compilations. They run in shuffled order, on the same
data per grid. Each records setup, one first reconstruction and seven
warm reconstructions. The wall times below are warm medians in ms on
one x86-64-v4 worker. Other CPU work shared this machine. In particular
the automatic and pinned routes sometimes run identical instructions
at noticeably different speeds. Treat close rankings as unresolved.

| Grid, radius | Direct | Separable | FFT | Auto | Tight | PyTorch conv2d | Explicit rolls |
|---|---:|---:|---:|---:|---:|---:|---:|
| 129 × 128, 1 | 33.07 | 50.66 | 88.97 | 45.21 | 479.40 | 30.20 | 82.31 |
| 256 × 256, 2 | 295.03 | 111.81 | 66.00 | 125.03 | 254.69 | 119.90 | 169.84 |
| 257 × 193, 3 | 333.16 | 174.84 | 147.26 | 161.57 | 1175.92 | 169.37 | 334.03 |

The convolution library led the smallest case. FFT led both larger
ones. Automatic selection chose direct on the smallest and separable
on both larger ones. The CPU planner prices a stencil without the
acquisition and does not consistently select the fastest route.

## Storage per prior application

Tight execution caps modeled temporary storage at 1.75 image payloads.
It selects 16 direct tiles at all three sizes. Halo is the extra field
traffic from overlapping work. Local peaks below use the dispatcher to
track visible storage excluding operands. RSS is the high-water mark
of the entire child in KiB before the reference and storage probes.

| Grid height | Cap B | Planned B | Halo B | Auto local B | Tight local B | Auto RSS | Tight RSS |
|---|---:|---:|---:|---:|---:|---:|---:|
| 129 | 231168 | 199524 | 65536 | 264192 | 170264 | 203812 | 204860 |
| 256 | 917504 | 771684 | 262144 | 1048576 | 664064 | 219964 | 220636 |
| 257 | 694414 | 622740 | 296448 | 793616 | 522472 | 214556 | 215300 |

The cap reduced local storage while raising running time. None of the
three measured process peaks improved. The acquisition and solver
arrays still live outside the local cap. The raw `visible` field includes
the complete iteration sequence. Internal library storage is visible
only through process measurements. No transfers between devices occur.

## Verification

The separate complex128 recurrence uses periodic rolls with no generated
stencils. Across 21 executions, relative L2 discrepancy stayed below
2e-7 against the 3e-6 threshold. Image NRMSE against truth was 0.1001,
0.1229 and 0.1343. This reconstruction error includes undersampling,
noise, fixed iteration count and prior bias.

[Discrete tests](../../src/tests/test_stencil_mri.py) compare with the
existing MRLang recurrence and the full reference on odd grids. A
separate manufactured solution checks the continuous Laplacian on a
periodic square. For sin(x) cos(2y) the exact result is −5 times the
field. Doubling each axis from 24 to 48 to 96 reduces the error by a
factor between 3.9 and 4.1 each time.
