# Local CPU stencil planning (#287.05 and #287.07)

`mr.plan_stencil_steps` plans a positive number of synchronous updates
with one fixed scalar stencil on a CPU grid. It uses the same discrete
rule as [slab exchange](stencil-halos.md). It returns a callable with
`reach` (left and right per axis per update), `chosen`, `candidates`,
`refusals`, `budget` and `derivative`. Preview reads shared coefficients
to check separability but never runs a stencil or compiles a kernel.

```python
with mr.memory(budget="128KiB"):
    p = mr.plan_stencil_steps(
        x, x.new_tensor([0.75, 0.125, 0.125]),
        [(0, 0), (-1, 0), (1, 0)],
        boundary=("periodic", "periodic"), steps=4, reduction="energy",
    )
    print(p.chosen, p.refusals)
    loss = p(x)
```

The example fits the modeled budget for a fixed 257 × 128 FP64 field
without derivative storage. `reduction="energy"` returns half the squared
norm of the final field. It accumulates squared real components, including
those of complex fields, so the Hessian remains defined at zero. With
`reduction="none"` the callable returns the field. A demonstrably Hermitian
positive semidefinite instance can serve directly as the normal passed
to `mr.cg`. An arbitrary stencil need not satisfy that contract. For a
manual solver reserve its vectors with `mr.reserve` around planning and
execution. MRLang solvers already reserve state around matvecs.

## Candidate legality and explicit controls

* `representation="direct"` uses the generated stencil and preserves the
  specified tap order. Pin `parts` for balanced first-axis spatial tiles
  and `block` for the maximum number of updates per tile. The input field
  and site coefficients stay whole in host memory. Unlike distributed
  execution, the local scheduler processes one tile at a time. It
  evaluates every stage on its required interval and crops the invalid
  fringe. Every stage in a block and the optional final pointwise square
  and reduction run before moving to the next tile. A one-block tiled
  energy needs no grid-sized intermediate in the forward pass. Individual
  stages use separate generated kernels with local tensors between them.
* `"separable"` requires a full Cartesian product of unique 2D offsets
  and fixed real shared taps. A pivot proposes two factors. Every product
  must reproduce its original coefficient exactly in rational arithmetic
  on the represented values. Each pass moves along only one axis, keeping
  its own zero, clamp or periodic rule. This sufficient test may miss
  valid factorizations. It declines tracked weights, transforms of the
  taps, zero pivots and more than 4096 taps. Dense trainable taps must
  remain free to vary independently away from a rank-one point.
* `"fft"` uses library transforms only on fully periodic grids with
  shift-invariant shared taps. A gather by d contributes its coefficient
  at −d modulo the grid, adding coincident offsets. Each update performs
  one circular convolution with the same response. Both alternative
  representations need the whole grid.
* `"auto"` authorizes floating-point reassociation among legal candidates.
  For finite inputs these implement the same real-arithmetic operator.
  Extreme ranges can overflow differently. Pin direct and a single part
  when rounding order matters. No choice changes the time step, iteration
  count, grid, boundary, precision or solver. The planner rejects other
  update orders. It cannot certify stability of a user-supplied recurrence.

Missing JIT and bundle access excludes generated candidates. As for
`mr.stencil_steps`, the deployment must supply the actual required forms.
Build representative schedules with `mr.build_stencils`, and pin the same
route and tiling for deployment with `mr.use_stencils`. A missing form,
changed weight version, incompatible field, new derivative request or
smaller available budget fails explicitly on replay. Replan to reconsider
alternatives. A plan requires versioned weights.

## Cost and scope

The search doubles the part count from the minimum permitted by
`mr.memory(slab=...)`, trying block widths 1, 4, 8 and the full depth
clipped to the requested steps. It stops at the row count or after a
fitting schedule at 64 or more parts. Explicit controls replace the
respective searches. For each tile, each side grows by its directional
reach per step until clipped at a boundary. Periodic growth stops once
every row is present. Summing these clipped arithmetic progressions
includes the final partial block, repeated fringe work and the extra
field rows gathered at block boundaries.

The score prices taps, passes, redundant work, dispatch, packing and
logical array traffic for working sets exceeding `cache_bytes` (default
1 MiB). A fixed launch charge of 131072 tap equivalents reflects the
small-grid cost of splitting one generated sum into two calls observed
in this development comparison. The FFT uses a size times log-size cost
and a workspace allowance. These estimates rank candidates and do not
predict elapsed time. The scalar CPU kernel accumulates a term at a time.
Tiling keeps each stage in a separate call, so register lifetimes do not
cross stages. There is no device shared memory. LLVM register allocation,
spills and cache misses have no hardware-specific model here.

`peak_bytes` models additional tensor storage. It includes output and
block state, gather and crop indices, coefficient and contiguity copies,
and first-order tape and adjoint work allowances when differentiating.
The cap uses `mr.memory` after solver reservations. Input storage,
compilation, Python objects, allocator overhead, opaque library workspaces
beyond the allowance and higher-order tapes can increase actual memory.
`halo_bytes` counts extra field input bytes across tiles, not network
traffic. `traffic_bytes` includes logical reads and writes, including for
site coefficients. These estimates are independent of measured RSS.

The planner covers repeated scalar rules and one terminal reduction.
Use [stencil chains](stencil-stages.md) for routed nonlinear stages.
Arbitrary mixed operator graphs, native cross-kernel fusion,
multidimensional partition search and distributed schedule selection
remain outside this CPU scope.

Arrays on a card are accepted. `cache_bytes` then defaults to 0: tiles are
chosen for the memory budget only, and each step is a launch of its own.

## Development measurements

Run `python src/tests/bench_stencil_plan.py` with the CPU compiler and
JIT available to build the bundles. Replay disables JIT. Each case checks
a separate FP64 sum of rolled fields (absolute and relative tolerance
1e-12). One Linux host, one Torch thread, cached compilation. Bundle
preparation including sample calls took 0.206, 0.308 and 0.236 seconds
respectively for the three sizes. Warm times are medians of eleven calls
after the first. A separate call tracked live, distinct storage exposed
through Torch dispatch excluding inputs. This misses opaque allocations.
Peak process RSS reached 345288 KiB including all cases and setup.

The first two sizes apply a periodic 5 × 5 binomial filter twice.

| Grid | Route | Preview ms | First ms | Warm ms | Planned bytes | Visible bytes |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 65 × 97 | Direct | 0.274 | 1.868 | 0.884 | 101080 | 100880 |
| | Separable | 1.315 | 11.540 | 2.575 | 151520 | 100880 |
| | FFT | 0.249 | 1.804 | 1.586 | 807640 | 504800 |
| | Auto → direct | 1.772 | 1.348 | 1.518 | 101080 | 100880 |
| 256 × 256 | Direct | 0.481 | 3.254 | 3.383 | 1048776 | 1048576 |
| | Separable | 0.770 | 14.945 | 2.788 | 1573064 | 1048576 |
| | FFT | 0.532 | 5.077 | 3.733 | 8389208 | 5243280 |
| | Auto → separable | 1.486 | 2.832 | 2.691 | 1573064 | 1048576 |

On 257 × 128 the half squared norm follows four three-tap updates.
Whole-grid execution used 526344 visible bytes (789528 modeled), 0.354 ms
preview, 3.352 ms first and 3.407 ms warm. A 128 KiB budget selected 16
parts and one four-step block. It used 75328 visible bytes (129624
modeled), 0.947 ms preview, 80.968 ms first and 50.149 ms warm. The
tiled schedule consumed 131072 extra halo bytes and nearly doubled
modeled traffic from 4473952 to 9335296 bytes. Saving memory cost time.
Shared-host noise is substantial even between calls to identical routes.
These development cases informed the heuristic.

Run `python -m pytest -q src/tests/test_stencil_plan.py` for direct
point-sum comparisons, exact-factor exclusions, repeated periodic taps,
masked field and coefficient tangents, mixed Hessians, zero-field energy,
budget fallback and reservation checks. A complex128 CG test uses the
square of a trainable periodic Laplacian with a positive shift. The solve
and implicit data and coefficient gradients agree with a dense solve to
1e-11 and 1e-10 respectively.
