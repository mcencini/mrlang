# Synchronous CPU slab exchange (#287.06, #258)

`mr.stencil_steps` executes a finite sequence of scalar Jacobi updates. It
runs the existing generated CPU stencil on local tensors. One process can
own the whole grid or simulate the decomposition, including for bundle
generation. A Gloo group runs it across processes with only the owned
rows as inputs and outputs.

```python
# x contains this rank's rows. Weights include the timestep.
result = mr.stencil_steps(
    x, x.new_tensor([0.75, 0.125, 0.125]),
    [(0, 0), (-1, 0), (1, 0)],
    boundary=("periodic", "clamp"),
    steps=7, block=3, group=torch.distributed.group.WORLD,
)
owned = result.x
```

Without a group, pass the whole input with `parts=P` to simulate P owners.
Running that call in `mr.build_stencils` captures the needed shapes for
the same decomposition, offsets, types, boundaries and block schedule.
Use `mr.use_stencils` on all workers with that bundle for JIT-off execution.

## Ownership and ordering

* Rank r owns first-axis rows in the half-open interval from
  floor(n r/P) to floor(n (r+1)/P), using the existing `Part.range`.
  Each row has one writer. Ranks agree on the descriptor and check sizes
  before the first data exchange. All ranks must be trusted, have the
  kernels available, and enter the same calls, including differentiation
  with matching gradient requests. Descriptor checks cannot detect a
  caller supplying the wrong values for a correctly sized owned tile.
* Let L and R bound the negative and positive first-axis offsets. For a
  block of b steps, extend each owned interval by b L rows on the left
  and b R on the right. Clip at physical zero/clamp boundaries or wrap
  periodic ranges. Once the interval spans the axis take the whole axis
  exactly once. A peer can be several slabs away. A blocking Gloo
  all-to-all with variable splits delivers each requested remote row from
  its owner. No kernel reads an in-flight buffer.
* Write W(k) for the interval extended by k layers. Every read needed for
  W(k-1) lies in W(k), or uses the original physical boundary rule.
  Unwrapped periodic intervals preserve the order of consecutive rows,
  including across the seam. The generated kernel evaluates W(k), then
  only W(k-1) survives. By induction the result after b steps agrees on
  W(0) with b global updates. Each update reads exclusively the previous
  iterate. Blocks exchange the new owned rows before proceeding. The final
  block can be shorter. Reusing the original halos for independent solves,
  overwriting updated sites in place and changing integrators are invalid.
* Spatially varying weights are owned with the output row. Their largest
  needed interval is W(b-1). They are constant across iterations, so one
  exchange suffices. For a vector of weights shared by all sites the
  descriptor checks replica agreement.
* In reverse, transpose the varying splits to send remote cotangents
  home. The transpose of the local gather adds repeated contributions,
  including those from different slabs and multiple updates. Even ranks
  with no incoming data participate. Replicated weight gradients are
  summed. Distributed forward AD is rejected.

This is a fixed finite recurrence on one scalar field with time-invariant
coefficients. The API rejects non-Jacobi orders. No asynchronous overlap,
automatic block selection, multidimensional decomposition or distributed
equilibrium solve is claimed. The host implementation can widen to the
entire grid and trades extra work and buffers for fewer synchronizations.

## CPU checks

`src/tests/test_stencil_steps.py` compares with nested Python point sums
and their autograd transposes. It exercises uneven ownership, one-sided
traffic, offsets wider than a slab, huge periodic reach, masks, all three
boundaries, short last blocks, and collective rejection of inconsistent
descriptors. Two Gloo ranks replay a bundle with JIT disabled. Complex128
fields with real site weights and real64 fields with replicated weights
match value, field and weight derivatives to absolute and relative
tolerance 1e-13.

`python src/tests/bench_stencil_halos.py` runs eight FP64 five-point updates
on 257 × 128 synthetic inputs, periodic then clamped axes. It compares with
a full-grid PyTorch sum of shifted fields at tolerance 1e-14. One Linux
development run used two Gloo ranks over loopback, one Torch thread each.
Building the common bundle including local simulations took 5.277 s.
Workers disabled JIT. Times include configuration agreement, packing,
exchange, generated kernels and cropping. Each sample takes the slower
rank, after a barrier outside the timed interval.

| Block | Field exchanges | Sent bytes | Evaluated sites | First call ms | Median of next 21 ms | Max worker RSS KiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 8 | 32,768 | 267,264 | 69.001 | 31.678 | 292,448 |
| 2 | 4 | 32,768 | 269,312 | 13.577 | 15.821 | 293,864 |
| 4 | 2 | 32,768 | 273,408 | 9.661 | 11.662 | 294,632 |

Bytes sum forward tensor payload across ranks, excluding metadata and
protocol overhead. Work includes discarded fringe outputs. RSS is the
cumulative high-water mark including Python, the full reference and prior
blocks in the same workers. It cannot isolate scratch memory. The example
reduces exchange count with the same payload and increased stencil work.
A second run on the shared host reused the compilation cache (0.468 s
bundle setup) and measured warm medians of 174.808, 35.679 and 29.975 ms
for blocks 1, 2 and 4 respectively. Both runs saw the same traffic and
work counts. The large timing variation rules out drawing conclusions
about portable speedups or GPU scheduling.
