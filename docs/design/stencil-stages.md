# Nonlinear CPU stencil chains (#287)

`mr.plan_stencil_stages` plans different local operators on one spatial
grid. A stage sums weighted gathers into each output channel, then
optionally applies a scalar function independently to each sum.
For example, use the squared norm of the divergence of a robust
one-dimensional difference as a loss.

```python
x = torch.randn(97, dtype=torch.float64, requires_grad=True)
w = x.new_tensor([1., -1.], requires_grad=True)
edges = ("periodic",)
stages = [
    mr.StencilStage(w, [(1,), (0,)], boundary=edges,
                    response=lambda u: u / torch.sqrt(1 + u.square())),
    mr.StencilStage(w, [(-1,), (0,)], boundary=edges),
]
plan = mr.plan_stencil_stages(x, stages, reduction="energy")
loss = plan(x)
grad_x, grad_w = torch.autograd.grad(loss, (x, w), create_graph=True)
```

The energy is half the sum of squared real and imaginary components.
The default reduction returns the output field. Scalar stages use
one weight per offset. For explicit leading channels set
`channels=(inputs, outputs)` and give one `(output, input, weight_slot)`
route per offset, in summation order. Spatial axes have independent
zero, periodic or clamp boundaries. Weights can be shared per slot or
vary per slot and grid site, for example to implement spatial masks.
Use `plan(x, weights=(a, b))` to replace both weight banks while
retaining their shapes and dtypes. A scalar stage has one channel when
joined to a routed stage.

## Response and derivatives

Planning reads a pure PyTorch expression with MRLang's signal equation
reader on a symbolic scalar field. Use finite scalar constants,
addition, subtraction, multiplication, division, squaring, sine,
cosine, exponential, log and square root on real components. Complex
fields admit real and imaginary extraction and complex arithmetic
decomposable into those rules. Keep the output shape and dtype. The
expression is static. Changes to closed constants require replanning.
Put learned parameters in weight tensors. Random operations, table and
map loads, tensor detaches, precision changes and unsupported primitives
such as tanh are rejected. Side effects and Python inspection of tensor
metadata are outside this contract.

A scalar SSA graph follows `mri.stencil` as a Linalg consumer.
The CPU compiler fuses the consumer into the gather loop on the tested
routed form. The LLVM test checks one parallel launch, the sine intrinsic
and absence of MRLang scratch allocation. The same representation
carries first and second partial derivatives. They recompute the sum
and its local derivative together. A real differential uses one column.
For a complex response with columns a and b the differential of u in
direction d is a Re(d) + b Im(d). Its real transpose applied to g is
Re(conj(a) g) + i Re(conj(b) g). The field and coefficient transposes
then use the existing generated gathers with boundary multiplicities.
This supports nonholomorphic responses. The caller must choose a smooth
domain for all retained samples. Third derivatives are unsupported.

Plan with `derivatives=True` to use derivatives later even if the
example inputs are fixed. To deploy, enclose representative calls in
`mr.build_stencils`, then use `mr.use_stencils` around replay and
differentiation. The forward capture includes the first and second
partial forms. Keep shapes, response, block depth, parts, reduction and
derivative policy fixed to reproduce the bundle. Missing symbols fail.

## Scheduling

The planner sums left and right reach along each axis backwards through
the stages. Each group starts with an expanded first-axis window. After
each stage it keeps only the window required by the remaining stages.
A periodic window crossing a seam gathers rows in wrapped order, using
the full canonical grid once the window covers the axis. A clipped
window preserves true zero and clamped edges. Mixing wrapped and clipped
windows on the split axis requires a group boundary. A pinned illegal
group fails. In derivative mode a response after a shrinking interval
runs separately on the cropped sum. Otherwise a discarded synthetic
edge could contaminate gradients through zero times an undefined slope.

Set `parts` and `block` to pin balanced spatial tiles and stages per
group. Automatic search doubles tile counts from the slab minimum,
trying groups of one, four or all stages clipped to the chain length.
It stops at one row per tile or after finding a fit with at least 64
tiles. A whole-grid candidate runs stage by stage. The estimates price
duplicated halo sites, routes, scalar operations, launches, materialized
group boundaries and traffic above `cache_bytes`. Each live real SSA
value above sixteen incurs a read and write proxy per site. This is a
heuristic for register pressure. The compiler can reassociate lifetimes
and allocate different registers. The peak estimate includes packing,
tile indices and a derivative tape allowance. It excludes caller-owned
fields and coefficients, allocator overhead, the compiler and library
storage. Replay rechecks the available budget and slab.

Pointwise fusion is inside a generated stage. Stages in a tile execute
as separate calls with local intermediates. The chain uses direct gathers
on unit-stride grids. For equivalent separable or FFT alternatives on
repeated linear scalar operators see [scalar planning](stencil-planning.md).
On a card stages can [share a launch](stencil-planning.md#several-steps-in-one-launch-on-a-card).
Arbitrary graphs, decimated stage chains, multi-axis tiling and
cross-stage fusion on a processor are outside this planner.

## CPU development evidence

Run `OMP_NUM_THREADS=1 python src/tests/bench_stencil_stages.py` with
a CPU compiler and JIT enabled for bundle preparation. The FP64 test
uses a 129 × 128 periodic grid, two differences, a robust scalar response
per direction, the transposed differences and the terminal energy.
Both plans match independent rolled tensors at 1e-12 relative and
absolute tolerance. Cached bundle preparation took 0.745 s. Replay
disabled JIT. Warm times are medians of eleven calls on a shared host
after the first. Visible storage counts live distinct Torch allocations
excluding inputs in a separate call and misses opaque native storage.

| Policy | Parts | Plan ms | First ms | Warm ms | Estimated bytes | Visible bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rolled reference | — | — | 2.596 | 0.413 | — | 660480 |
| Whole | 1 | 15.148 | 10.378 | 9.659 | 528400 | 396288 |
| 128 KiB | 16 | 14.335 | 152.478 | 113.987 | 102128 | 54528 |

The cap selected one two-stage group. It cut visible temporary storage
by 86% versus whole-grid execution but required 32 stencil calls and
59,776 evaluated sites instead of 49,536. Both generated routes were
slower than the eager reference on this small grid. Times varied
substantially across runs. These results establish a memory tradeoff.

`src/tests/test_stencil_stages.py` covers the generated IR, FP64 checks
of first and second derivatives, complex128 bundle replay with a masked
2 → 2 → 1 chain, joint JVPs and mixed second derivatives against explicit
rolls and padding, invalid fringes, mixed seams and budget refusals.

## Composing periodic taps

For two periodic stages with spatially constant coefficients, use
`first.then(second)` to build one gather before planning. Every pair
of taps with matching intermediate channels contributes the product
of their weights at the sum of the offsets. The constructor adds
coefficients of equal routes, retaining zero-valued paths for AD.
This is valid because translation modulo the grid composes. In contrast,
clamping after the first shift can change the second shift. Nonperiodic
boundaries, spatial variation and an intervening response are refused.
The final response can still be fused. The multiplication order changes,
so bitwise equality is not promised.

The coefficient vector is a snapshot. Recompose for each new training
graph or after edits. Expansion can cost a product of the original tap
counts, so this is explicit. In the coupled two-channel test three paths
become two taps with no intermediate channel field. The energy over
three tiles and its field and both weight gradients agree with FP64
rolls. The default stage planner retains the separate-call option.
