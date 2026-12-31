# Independent CPU solve measurements for S7

This is the host part of [#412](https://github.com/mcencini/mrlang/issues/412).
The [driver](../../bench/host_solve_audit.py) generates new complex four-coil
data on the six public CPU development grids. It makes a live decision
before any comparison times are available. No archived trial is replayed.
Independence here means separate measurement after selection and an
independent numerical reference on the same host. This experiment uses
neither new held-out inputs nor a second machine. The A40 judgment stands.

## Results

The fastest complete solve reached the shortlist and the four finalists
on all six grids. Shortlists here include every eligible plan. The
automatic choice ranked first four times, in the top two five times and
in the top three six times. Loss is the selected plan's median divided
by the lowest plan median minus one. The median across grids was zero.
Nearest-rank p90 and maximum were both 25.66%. Six examples give little
information about a population tail.

Times are milliseconds. Range and median use the selected route after
binding. RSS in MiB covers the process through the first automatic solve
and then the entire experiment, including references and other plans.

| Shape | Plans | Shortlist | Finalists | Rank | Plan | First solve | Min | Median | Max | Best median | Loss % | First RSS | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 × 16 | 7 | 7 | 4 | 1 | 1378.783 | 38.539 | 0.332 | 0.511 | 28.823 | 0.511 | 0.000 | 317.305 | 322.453 |
| 32 × 48 | 7 | 7 | 4 | 3 | 1789.666 | 8.804 | 0.587 | 0.835 | 9.286 | 0.664 | 25.662 | 313.664 | 318.434 |
| 64 × 64 | 7 | 7 | 4 | 2 | 802.278 | 4.938 | 0.694 | 1.132 | 1.465 | 1.065 | 6.267 | 314.531 | 320.168 |
| 12 × 10 × 16 | 6 | 6 | 4 | 1 | 730.193 | 5.129 | 0.904 | 1.191 | 2.056 | 1.191 | 0.000 | 316.012 | 321.781 |
| 16 × 16 × 16 | 6 | 6 | 4 | 1 | 824.683 | 4.292 | 0.961 | 1.174 | 1.715 | 1.174 | 0.000 | 316.445 | 322.840 |
| 24 × 24 × 32 | 6 | 6 | 4 | 1 | 559.469 | 9.969 | 3.117 | 3.581 | 5.841 | 3.581 | 0.000 | 320.031 | 330.098 |

The two misses went in opposite directions. On 32 × 48 the planner
preferred the coil-parallel inner schedule to the kernel route. On
64 × 64 the kernel route lost to that inner schedule. Selection trials
time the normal, while the comparison includes solver dispatch and
eight CG steps. The machine was shared with other builds and tests.
The 28.8 ms outlier on the smallest grid illustrates how unstable a
single short sample can be. These measurements do not justify promoting
a different default or extrapolating to other workloads.

## Protocol

* Seed the input generator with 151980 plus the grid index. Normalize
  complex sensitivities per voxel, use a real random mask and shift
  the normal by 0.05. Disable wisdom and enable timing for this decision
  with the existing CPU observer. Planning includes constructing the
  operator, trial and trace collection after importing libraries and
  initializing the solve counter. Time the first complete solve separately.
* Check the automatic binding and enumerate all runnable named normal
  plans plus the separate-kernel route when available. Require equality
  with eligible trace entries. Bind each to a separate operator. Reuse
  the same right hand side. Shuffle within two warmup and eleven measured
  rounds using seed 980 plus the index. CPU calls are synchronous.
  The [raw observations](data/host-solve-audit.jsonl) contain all 429
  forced timings and planned workspace bytes. Zero workspace for the
  kernel alternative does not imply zero process memory.
* Compare forward, adjoint, pairing and solve outputs with explicit
  complex128 Fourier operations and a separate CG recurrence. Verify
  each forced binding and solution on warmup and again after sampling.
  Require exactly eight native iterations per call. The maximum measured
  error was 2.31e-7 or less against a 2e-5 limit. Relative errors use
  the reference norm. The pairing defect uses the product of the
  forward and data norms.

## Reproduction

Linux x86-64-v4, Xeon Platinum 8573C, Python 3.12, PyTorch 2.16.0+cpu,
source 6a439810. Use the #151 CPU toolchain and a targeted local bundle.
The native libraries include the CPU runtime, rewriter, SENSE forward,
adjoint and normal in 2D and 3D, call module, solver and generic lines.
Use the host line builder on the emitted mrlang_k_0045c82a10c31fc3152a
unit with its standard support and any sources. No specialized line
catalog is needed for this test. GCC 14 at -O1 took 130.55 s for the
solver module (3,824,680 bytes). The line library was 1,462,152 bytes.
See the [matched builds](cpu-serial-admission.md#matched-resource-and-search-budgets)
for separate Clang and GCC line compilation costs. Building a local gzip
tar archive from the Python tree and the six libraries took 4.579 s
and produced 5,944,950 bytes. This is a private test bundle. See
[installed wheel checks](solver-delivery.md#installed-execution) for
distribution testing.

Run from the repository root with the Python executable in PYTHON and
the CPU libraries in LIB. Unpack to an empty directory and hide the
compiler and the source package. The driver requires JIT off and checks
for zero compilations.

```bash
stage=$(mktemp -d)
git archive HEAD src/mrlang | tar xf - -C "$stage"
cp "$LIB"/{call,kernels,runtime,solvers,lines}_cpu_x86-64-v4.so "$LIB"/rewrite_cpu.so "$stage/src/mrlang/_kernels/"
tar -C "$stage/src" -czf "$stage/host.tgz" mrlang
mkdir "$stage/import"
tar -C "$stage/import" -xzf "$stage/host.tgz"
for i in {0..5}; do
  env -i HOME="$HOME" PATH=/nonexistent MRLANG_JIT=0 MRLANG_WISDOM=0 \
    MRLANG_HALVES=0 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE /usr/bin/taskset -c 0 \
    "$PYTHON" -I -c 'import sys,runpy;sys.path[:0]=[sys.argv.pop(1),"."];runpy.run_module("bench.host_solve_audit",run_name="__main__")' "$stage/import" "$i" || exit 1
done > "$stage/measurements.jsonl"
python -m pytest -q bench/test_host_solve_audit.py bench/test_schedule_{cpu_coverage,experiment}.py
MRLANG_CG_REUSE_CHECK=1 MRLANG_JIT=0 python -m pytest -q src/tests/test_retained_normal.py bench/test_schedule_cg_reuse.py
```

Seven archive and protocol tests passed. Another 21 CPU checks passed
against the source tree and development AOT libraries, including retained
public normals after writes through aliases and inside inference mode.
