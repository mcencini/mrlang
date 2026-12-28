# Matching with a dictionary

`mr.Dictionary(atoms, values).match(x)` gives every voxel the atom that fits it best, its
complex scale and what the atom stands for; `mr.priors.InDictionary` is the same match as
a prior, which leaves of each voxel only its atom times its scale. Code:
`runtime/dictionary.h`, `runtime/cpu/dictionary.cpp`, `runtime/cuda/dictionary.cu`,
`src/mrlang/_dictionary.py`. Tests: `src/tests/test_dictionary.py`, which also runs the
card's kernels on the host.

## What is computed

For a voxel `s` and atoms `d` the one with the largest `|<d, s>| / ||d||`, and the first
of those that are equal. It is BlochSim's convention (`estimators/_dictionary.py`): both
parts of a complex voxel count, also where the atoms are real. The scale is
`<d, s> / ||d||^2`.

## Every atom counts, few are looked at

A dictionary of T1 and T2 is a surface in `K` dimensions with neighbours that are nearly
parallel. Atoms are put into groups of 64 by halving the set again and again across the
direction in which it differs most, and 64 groups are a panel. A group is a cone: a
middle, and the largest angle `r` of an atom with it. If the best atom so far makes the
angle `b` with the voxel, and the group's middle the angle `a`, no atom of the group is
nearer than `a - r`, so a group with `a > b + r` is left out. In scores, with `B` the best
one so far:

    |<middle, s>|  <  B cos r - sqrt(|s|^2 - B^2) sin r

There is no square root or arc a group, only one a voxel each time `B` grows. Panels
are tested first, then the groups of those that are left. The search begins with the group
whose middle is nearest, which nearly always gives a `B` close to the last one.

This is no approximation. The bound is widened by what rounding can do to a sum of `K`
products (`slack`), and `test_atoms_left_out_do_not_change_the_answer` compares the atom
found with the one of a search through all, also for voxels that are all noise. It holds
where no atoms are alike, too: then nothing is left out and the search takes as long as
the one through all atoms.

Fast group matching (Cauley et al., MRM 2015; BlochSim's `groups=`) leaves out groups by a
fraction of the best score, which may lose the best atom, and needs that fraction as a
setting. BlochSim's way of making groups, the atoms nearest to one and then the same with
the rest, leaves as many out on a fingerprinting dictionary of 79,506 atoms, but takes
`N^2` steps; halving takes `N log N`.

## Memory

- Scores of a voxel with all atoms are never written, in no chunks either: a thread keeps
  the best atom of its voxel. On a processor it keeps the scores with the middles, a number
  a group.
- The prior works in the memory of the image and allocates nothing. `match` allocates what
  it returns.
- The image is read as `(outer, K, inner)`, so no axis has to be moved.
- A dictionary keeps its atoms once as given, on the host, and once for each device and
  precision that it was used in, with 1/64 of that for the middles.
- For a gradient only the number of every voxel's atom is kept: with the atom as it is, the
  projection is linear and its own adjoint.

## Processor

GROUP atoms stand side by side in the lanes, a coefficient after the other, so that 64
scores are `2 K` multiply-adds on four registers each.

A volume of 256^3 voxels, complex64, two of five voxels noise only, atoms of a
fingerprinting train; 4 threads of a Xeon at 2.1 GHz with AVX-512; seconds, and MiB at the
peak beyond the volume (`src/tests/bench_dictionary.py cpu`). The ways marked with * ran on
a slab and are scaled up. The search finds the same atom as "every atom" in all voxels
compared.

| `K`, atoms | search | the prior's step | every atom* | PyTorch, products of matrices* | BlochSim, 100 groups* |
| --- | --- | --- | --- | --- | --- |
| 5, 5,075 | 3.3, 320 | not run | 10.2 (not scaled), 64 | 149, 88 | not run |
| 5, 36,881 | 6.2, 320 | 5.9, 0 | 56, 16 | 1428, 82 | 90, 5216 |
| 10, 36,881 | 11.7, 320 | 11.8, 0 | 106, 16 | 1416, 82 | 92, 5520 |
| 5, 36,881 complex | 8.3, 320 | 8.3, 0 | 97, 16 | 2783, 126 | 80, 1048 |
| 5, 298,106 | 15.5, 322 | 14.9, 0 | 956, 2 | 8565, 87 | 393, 270 |

The 320 MiB are the results: the index, the scale, T1 and T2. The peaks marked with * are
those of a slab.

## Card

`k_search` has a thread for a voxel. One turn of its loop scores the 64 signals of one
node of the tree, middles or atoms, so that threads at different places of the tree still
do the same thing. The numbers of an atom are together there, and are read through the
card's caches. `k_every` is BlochSim's kernel (`_match.cu`), which scores all atoms from
shared memory, four voxels a thread; it takes over what `whole` asks for. Which of the two
is faster on a card, and from what number of atoms on, is not measured yet: until then
the search is used always.

## As a prior

The set of atoms times numbers is not convex. The step is the projection of BLIP (Davies
et al., SIAM J. Imaging Sci. 2014) and CoverBLIP. A solver finds a point near its start,
so give it one, such as a few steps of `mr.cg`; in the small example of the tests FISTA's
image error falls for some tens of iterations and rises again slowly after. FISTA does
not take its optimized momentum with this prior, which is for convex ones
(`_solvers._proximal`).

The solver calls the step through Python once an iteration.

## Not there

More than one candidate a voxel, images larger than the card's memory, weights a
coefficient (scale both sides instead), and the match inside the encoding's passes.
