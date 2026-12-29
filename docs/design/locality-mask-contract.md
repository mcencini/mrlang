# Separating masks and Jacobian locality

Independent #173/#230/#289 checkpoint after #335. Source inspected at main
2add7846 (uncertainty.py blob c72b7e6bf390ea4f8e6aa02828c7c710ecca9753).
No implementation, solver tolerance or workflow change.

## Conditional exact theorem

Give each voxel a different subset of mask identifiers of the same size.
For distinct voxel labels u and v, neither code can be a subset of the
other: equal finite cardinalities would then force equality. Thus there
exists a mask containing u but not v, and vice versa.

Use real input/output coordinates with potentially many channels per
voxel. For a Jacobian J, suppose for EVERY mask and EVERY cotangent
supported inside it, its transpose J^T maps that cotangent into the same
mask. For any proposed off-voxel entry J[o,i], pick a mask containing the
output voxel but not the input voxel and the unit cotangent at o. The
outside input coordinate i then equals J[o,i], hence it is zero.
Conversely a block-local Jacobian preserves support for every mask.
This is a finite-dimensional exact statement; the noise factor must
also be local for the all-ones per-channel covariance aggregation.

LocalityMasks.lean contains two candidate theorems with explicit expected
axiom checks. They have NOT been compiled with pinned Lean/Mathlib.
They assume distinct equal-weight codes, not machine unranking or
floating-point correctness. Real-coordinate blocks include both
quadratures of complex values. The theorem says nothing about locality
at other operating points or dependence through a finite solver.

## Why one realized random vector per mask is not the premise

The merged #335 _apart enumerates distinct constant-weight codes. Its
_local first uses a rough rejection mask, then one random weighted
VJP for each separating mask. At a fixed exact J with nonzero
off-block entries, independent continuous weights detect the coupling
almost surely. This does not give a deterministic statement for fixed
finite-precision seeded weights, and inexact arithmetic can further
affect the check. The locality test cannot certify arbitrary programs.

The six-voxel fixture uses the four masks, in the actual order:
[0,0,0,1,1,1], [0,1,1,0,0,1], [1,0,1,0,1,0], [1,1,0,1,0,0].
For input 0, the first two masks exclude it. Only the second includes
outputs 1 and 2, both. For seed 1 (PyTorch 2.10.0 CPU), the rough
half includes input 0. If a and b are the float32 random cotangent
weights on outputs 1 and 2 of the second mask, respectively, use a
fixed affine program

    y0 = x0
    y1 = x1 + b*x0
    y2 = x2 - a*x0
    yj = xj for j=3,4,5

The only restrictive mask's contribution to input 0 is a*b - b*a,
which cancels with the observed host operations. With iid unit
input noise, the exact variances (up to float32 roundoff) are
[1, 1+b*b, 1+a*a, 1, 1, 1]. If admitted to the all-ones gradient
path, the variances instead are [(1+b-a)^2, 1, 1, 1, 1, 1].
The program is deliberately constructed against a fixed seed, not
an estimate of how often normal MRI programs will be misclassified.

In the local affine PyTorch fixture, helper bodies transcribed from
the source above admitted it, with a=0.9620521664619446 and
b=0.39347872138023376. Row-by-row VJPs gave [1,1.15482545,1.92554438,
1,1,1] whereas the all-ones formula gave [0.18612884,1,1,1,1,1].
This is not a packaged MRLang run. The durable standalone script reads
the actual three helper definitions by AST from the supplied source.
Its mock source/output wrappers and null solve context are valid only
for this affine fixture; they do not simulate native solvers.

The same standalone script passed 10 mask size comparisons against
independent sorted combinations (including all 65,536 codes, only the
count at 256^3), and 500 exact multichannel/rectangular-index checks
of the universal criterion. The diagnostic reports admission rather
than requiring a defect to persist.

## Integration boundary

Preserve the useful separating-mask rejection evidence but do not
promote one realized vector to a certificate. An exact-local mode
requires structural evidence with declared scope/invalidation from
the shared #289 fact analysis, or a complete basis/deterministic
check for tractable cases; unknown may use probes, or explicitly
refuse an exact request. A probabilistic diagnostic can remain useful
with an honestly documented scope. No estimator, precision, solver,
or tolerance policy is changed by this checkpoint. The proof candidate
is not imported into the root until a coordinated formal-only PR;
native/packaged and Lean CI remain outstanding. No A40 or paid runner.

Run the reference from its checkpoint with
python verification/reference/check_locality_masks.py --source src/mrlang/uncertainty.py.
