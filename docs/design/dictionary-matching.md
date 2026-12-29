# Matching with a dictionary

`mr.Dictionary(atoms, values).match(x)` gives every voxel the atom that fits it best, its
complex scale and what the atom stands for; `mr.priors.InDictionary` is the same match as
a prior, which leaves of each voxel only its atom times its scale. Code:
`src/mrlang/_dictionary.py`. Tests: `src/tests/test_dictionary.py`, which also runs the
card's kernels on the host.

There is no kernel for it. A match is an equation of one voxel in PyTorch, and the
runtime works it out ([signal-equations.md](signal-equations.md)):

    index = (s @ atoms.mH).abs().argmax(-1)
    d = atoms[index]
    scale = (d.conj() * s).sum(-1)

The best row of a table and the row that an index names are steps that any equation may
have. The search below is that of the first one (`runtime/cones.h`, `cones_maker.h`,
`cpu/nearest.h`, `cuda/nearest.h`). Until 2026-12-28 matching had two kernels of its own.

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
- A dictionary keeps its atoms once as given, on the host, and once for each device that
  it was used on, with 1/64 of that for the middles, and once more in the order given,
  where the best one is read.
- For a gradient only the number of every voxel's atom is kept: with the atom as it is, the
  projection is linear and its own adjoint.

## Precision

Programs are in single precision. Images in double precision are scored in it, against atoms
in it: the step that looks for the best row reads the images itself, so it takes numbers of
either length (`WIDE` in `formula.h`). It gives the number of the atom; the scale and the
projection are then worked out in double precision by PyTorch (`_of_atoms`), some voxels at a time. An equation
that asks for anything else of such images is refused. A dictionary of more than 2^24 atoms is refused,
as the index is a float on the way.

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

The equation against the kernel that matching had, 48 x 160 x 160 voxels like these, best of
four runs, ms, and MiB at the peak beyond the image (the match returns 24):

| `K`, atoms | match, kernel | match, equation | the prior's step, kernel | equation |
| --- | --- | --- | --- | --- |
| 5, 5,075 | 265, 23 | 246, 24 | 248, 0 | 227, 0 |
| 5, 36,881 | 461, 24 | 443, 24 | 468, 0 | 474, 3 |
| 10, 36,881 | 926, 24 | 880, 30 | 914, 0 | 872, 6 |
| 5, 36,881 complex | 631, 24 | 630, 28 | 638, 0 | 604, 7 |
| 5, 298,106 | 1200, 26 | 1176, 41 | 1138, 0 | 1195, 24 |

The atoms are the same in all voxels and the scales within 7e-8. What the equation takes more is
for reading it, the first time for each kind of image, and grows with the dictionary, not with the
image.

## Card

`search` has a thread for a voxel. One turn of its loop scores the 64 signals of one
node of the tree, middles or atoms, so that threads at different places of the tree still
do the same thing. The numbers of an atom are together there, and are read through the
card's caches. `every` is BlochSim's kernel (`_match.cu`), which scores all atoms from
shared memory, four voxels a thread. Both are compiled for each number of coefficients up
to 12, which then lie in the threads' registers; for more of them they are read from the
program's, and slower.

An A40, the same volume; seconds, by the kernels that matching had of its own and by the
equation (12fdce0a), each with all results, whose 320 to 330 MiB are the peak of both:

| `K`, atoms | search, kernel | equation | every atom, kernel | equation | the prior's step, kernel | equation |
| --- | --- | --- | --- | --- | --- | --- |
| 5, 5,075 | 0.384 | 0.383 | 0.133 | 0.133 | 0.129 | 0.138 |
| 5, 36,881 | 0.931 | 0.939 | 0.922 | 0.833 | 0.922 | 0.841 |
| 10, 36,881 | 2.66 | 2.63 | 1.60 | 1.43 | 1.60 | 1.45 |
| 5, 36,881 complex | 1.77 | 1.76 | 1.50 | 1.48 | 1.50 | 1.50 |
| 5, 298,106 | 2.27 | 2.34 | 7.55 | 6.41 | 2.27 | 2.39 |

All find the same atom in all voxels. The prior's step has nothing beside the image. The first
match of a process took 0.7 s longer.

BlochSim, seconds and MiB, with a part of the volume and its time multiplied:

| `K`, atoms | every atom | 100 groups |
| --- | --- | --- |
| 5, 5,075 | 0.306, 213 | 1.21, 973 |
| 5, 36,881 | 2.20, 213 | 1.93, 971 |
| 10, 36,881 | 2.54, 357 | 1.90, 1060 |
| 5, 36,881 complex | 44.1, 12462 | 1.74, 1499 |
| 5, 298,106 | 17.6, 213 | 9.12, 2956 |

What decides the time of `every` is how few instructions a row takes, about 65 for four voxels
of five numbers: hardly any row is the best so far, so one branch passes it over for all of
them, and images are read where they lie, so that a voxel needs four to seven registers.

A search hops through the card's memory, scoring all atoms reads them in order from the cache:
a voxel and atom cost 1.3e-12 s with `K` = 5, 2.3e-12 with 10 and 2.4e-12 complex, whatever the
number of atoms, and the time of a search grows as that number to the power 0.43. So
`all_of_them` takes every atom up to 9000 `K` real ones or 10000 `K` complex ones, and the
search beyond. On a processor the search is always faster.

A card has 32 to 64 times fewer units for doubles, so images in double precision are scored
in single precision there as well (`doubles` in `runtime/cuda/nearest.h`). Where no other atom
is within what rounding may do of the best one, that is the answer; where some are, a second
walk scores only those in double precision. The table holds its rows in both. On the A40, 128³
voxels, K 5, real atoms, the match in `complex128`, with the search:

| | scored in doubles | by hand | now | peak |
| --- | --- | --- | --- | --- |
| 5,075 atoms | 1423 ms | 581 ms | 120 ms | 56 MiB |
| 36,881 atoms | 10,173 ms | | 405 ms | 56 MiB |

It searches from 400 `K` atoms on.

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
