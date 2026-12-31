# Generating existing local operators on CPU (#287.01–04)

`mr.as_stencil(op)` is an explicit choice of implementation. The adapters
share the channel, offset, coefficient slot, stride and boundary description
in `_stencil_operators._Routes`. Each stage calls the existing
[`mri.stencil` frontend](local-sparse-contract.md#channel-routes-and-shared-coefficients).
It emits the same operations for compiler execution or for a trusted
`mr.build_stencils` bundle and `mr.use_stencils` deployment. No per-prior
native kernel is needed. Existing optimized operators remain the defaults.

## Differences, normals and ADMM

```python
G = mr.as_stencil(mr.Gradient(x.shape, axes=(0, 1), scales=(1., 0.5)))
g = G(x)
normal = G.weighted_normal(x, face_weights)
tv = mr.as_stencil(mr.priors.TotalVariation((0, 1), 0.1), shape=x.shape)
recon = mr.admm(A.N, A.H(y), [tv], rho=0.25)
```

The gradient shares the original axis sorting and real scales. Each
periodic difference becomes a pair of routes. Duplicate axes, coincident
neighbors and zero taps remain distinct contributions. For TV the
isotropic or directional grouping, joint axes, spatial weights and
shrinkage use the same prior methods. A TV weight mask affects the
penalty. A face coefficient in `weighted_normal` affects the operator.

For a real fixed tap a at displacement d contributing to output j, the
transpose reads output j at displacement −d. Pair it with every tap b
at e targeting that channel. In Gᴴ W G this contributes a b times the
field at e−d and W[j] at −d. The latter is a second shifted operand of
the common IR, so gradients reach the coefficients directly, even where
they vanish. This rule applies to the unit-stride periodic stages here.
The implementation gathers at each destination. It avoids materializing
Gx and W Gx. For complex inputs real weights are promoted to the field
dtype. Nonnegative real weights suffice for a PSD normal. Arbitrary
complex weights do not give that guarantee.

The TGV transform takes a packed leading dimension containing the image
and then the auxiliary fields in the order of the original sorted axes.
A single sum computes (G x + v, E v), with diagonal terms followed by
off-diagonal components scaled for the Frobenius norm. The same normal
composition applies to the packed map. The prior retains its two groups
and their separate thresholds.

```python
p = mr.as_stencil(mr.priors.TotalGeneralizedVariation((0, 1), 0.1),
                  shape=b.shape)
rhs = torch.cat((b[None], b.new_zeros(2, *b.shape)))

def measured(z):
    return torch.cat((A.N(z[0])[None], torch.zeros_like(z[1:])))

z = mr.admm(measured, rhs, [p], rho=0.25)
image, field = z[0], z[1:]
```

This explicitly solves for all primal channels together. The original
specialized TGV solver updates its field around each image solve.
Finite iterates of those algorithms can differ. The packed adapter
refuses the ordinary image shape. It leaves step lengths, algorithm
selection, initial values and stopping criteria with the caller.
For matched comparisons specify rho and storage precision.

## Convolution and learned priors

Centred `torch.nn.Conv1d`, `Conv2d` and `Conv3d` carry the batch as an
unshifted axis. A tap q in a direction with dilation d and numeric padding
p reads dq−p from the strided anchor. The input channel comes from the
output group and local channel. Bias follows the linear map. Eligible
padding modes are zeros, circular and replicate. The adapter checks
2p = d (kernel size − 1) before decimation. Asymmetric, valid-crop and
reflection rules are outside this adapter. MRLang's factorized network
convolution retains spatial subsampling followed by an unstrided
temporal stage with the original periodic or zero extension.

`mr.as_stencil(net)` for WCRR shares the original module parameters and
supports `energy`, `gradient` and `both` on complete real float32 CPU
batches. The existing normalization, quarter turns, noise scaling and
Huber potential surround generated 3D filters and their transposes. The
result can be passed to `mr.priors.SmoothPrior`. The global filter
normalization and the volume energy reduction remain nonlocal. The
pointwise law stays in PyTorch. This route can retain full activations
and compile many terms for wide networks. The checked model is small.

## Wavelets

`mr.Wavelet` and `mr.Dwt` use offset r for analysis tap r. The adapter
packs low and high outputs into the original active corner and leaves
other bands untouched. An arbitrary Dwt has an adjoint but no certified
inverse. `mr.as_stencil(mr.priors.Wavelet(..., randshift=False), shape=...)`
also uses the existing per-level extents, high-band starts and banks for
BART-style analysis with offsets 1−r. These are complex64 routes.

For a mirror line of length n and filter length L, m = floor((n+L−1)/2).
The interval [2−L, 2m) covers every source of the m outputs. Gather this
mirror extension, generate two stride-two routed bands and keep their
first m samples. The adjoint zero-extends the cotangent at that crop,
runs the generated transpose and sums repeated reflected preimages.
Inverse synthesis uses the dual filters and crops the extended line
instead. Both reverse the level order. The prior uses synthesis after
thresholding. Random shifts remain with the original path.

## Checks and CPU measurements

Run the following with the built CPU runtime, wavelet library and compiler.

```sh
python -m pytest -q src/tests/test_stencil_{operators,filters,wavelet}.py
python src/tests/bench_stencil_normal.py
```

The checks include JIT-off bundle replay, complex128 derivatives against
two-sided gathers in 2D and 3D, masked TV, TV ADMM with matched full
storage, and three packed TGV iterations against an independent 36 × 36
dense primal solve (1e-9 absolute and relative tolerances). Filter checks
compare grouped convolution, factorized space/time and rotated WCRR
against PyTorch, including image, filter, bias and noise derivatives.
Wavelets check odd mirror grids, repeated levels, CDF44 and periodic
banks, the original adjoints, inverse and proximal steps.

One Linux CPU thread, synthetic complex64 fields with masked real face
weights. All outputs had maximum absolute error below 2e-6 against a
complex128 two-sided gather cast to complex64. Warm milliseconds are
medians of eleven calls after the first. The generated operator replayed
with JIT disabled. Bundle preparation took 0.840 s and 1.025 s respectively.
A separate call measured visible live tensor storage excluding inputs.
It misses native workspaces and process overhead.

| Shape | Implementation | First ms | Warm ms | Visible bytes |
| --- | --- | ---: | ---: | ---: |
| 257 × 255 | Explicit rolls | 5.647 | 3.953 | 2359260 |
| | Existing Gradient | 1082.645 | 0.834 | 2097120 |
| | Generated weighted normal | 3.129 | 1.486 | 1572872 |
| 17 × 31 × 37 | Explicit rolls | 0.774 | 0.963 | 701964 |
| | Existing Gradient | 831.404 | 0.275 | 935952 |
| | Generated weighted normal | 2.950 | 1.002 | 624016 |

The current Gradient path includes first-use setup and was faster when
warm. The generated route used less tensor storage. Shared-host timings
vary. Arithmetic order can change, especially in the expanded normal.
These checks cover the specified CPU correspondences. For user-specified
smooth pointwise lowering see [stencil chains](stencil-stages.md).
Automatic replacement of arbitrary learned graphs, hardware race proofs
and GPU execution remain open.
