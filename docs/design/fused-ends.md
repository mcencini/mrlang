# Ends: model and solver work inside a line kernel's first load and last store

Written 2026-12-23 as a proposal; state on 2026-12-24:

- The matrix in load and store (step 2) is in: a signal model's Jacobian
  around the Toeplitz normal, and one image spread over segments.
- So is the derivative by a model's parameters and by unknown coil maps
  together (`mri.joint`, `mr.Joint`; BART's `moba`), with a Toeplitz function
  or a Cartesian pattern for every image: the solver's normal operator but
  for the smooth maps and real parts is one kernel, which holds one image of
  one coil. On four CPU cores with 3 coils (`tests/bench_series.py`), 200
  images of 192 x 192 take 138 ms against 300 for the passes apart, mostly
  because a thread takes whole images; 51 images of 386 x 384 take 246 ms
  against 260, where over half of the time is the transform itself. The peak
  is equal or a little lower. On a card it is off until measured there.
- Of the run-time ends (step 1) the store end of conjugate gradients is in:
  `q = A p + lam p` and `<p, q>` (`Ends` in runtime/solvers.h and lines.cuh).
  On since 2026-12-26: with planes in the cache a CG iteration on Cartesian lines
  (256^3, 8 coils, A40) takes 14.8 ms and 15.2 without, 320 MiB both, the same image
  to the bit. The stack of stars with a basis takes 54.5 and 54.7, echo planar and
  radial solves are unchanged: their kernels do not take it, and the loop does its
  own pass. When the encoding took 30 ms there was no gain to be seen.
- The load end is not written and will not be: the store end was to decide.

## What it is

`mri-emit-lines` writes the first pass's `In::load` and the last pass's
`Out::store` once for every form it takes. Extra per-voxel work attached
there is therefore in every line kernel, and survives units, slabs and coils
one at a time without more code.

The last store **accumulates** over coils and over the units of a streamed
function. The proposal concluded that only work linear in the answer can live
there. That is too strict: the store of the *last* coil of the last unit
reads the sum of the others and so sees the finished answer. Doing the
solver's work there alone also matters for speed: a reduction in every coil's
store reads p once a coil, which from two coils on is more than the separate
pass over p and q that it replaces.

## What it can save

Arrays of the image's size that go through memory in one step of conjugate
gradients, beside the operator: inner product 2 (3 with lam), `r -= a q` 3,
`x += a p; p = r + b p` 5. The store end leaves 1 of the first group, a load
end 4 of the last. So the store end spares 1 or 2 of 10 or 11 and both ends at
most 3. With the 5 to 6 % of a step measured for these passes at 256^3, rank
4 (A40), that is about 1 % and at most 1.5 %. It is worth more where the
operator itself is cheap: few coils, Cartesian, samples on the grid.

## Load end

1. The input value is `s0 * u0[g] + s1 * u1[g]`, the scalars given at run
   time, optionally written back to `u1`. Conjugate gradient's
   `p = r + beta p` then costs nothing: it happens while the kernel reads p.
2. Optionally a per-voxel matrix: coefficient `b` of voxel `g` is read as
   `sum_p J[b, p, g] * x[p, g]`. In the IR this is an unpacked `mri.mix`
   before the coil multiply with weights `(R, P, *spatial)`; the rule in
   `runtime/common/rules.h` is "a matrix before the first transform belongs
   to the load".
3. Then what is there today: coil map, unit phases, zero-fill.

## Store end

1. What is there today: crop, unit phases, conjugate coil map.
2. Optionally the adjoint matrix: each stored value `v` of coefficient `b`
   adds `conj(J[b, p, g]) * v` into `out[p, g]` for every `p`. Exact across
   coils and units because it is linear. In the IR: the adjoint Mix after
   the crop.
3. A start value for the answer: zero, what the output holds (today's
   `keep`), or `s * u[g]`. So `A p + lambda p` and `b - A x` are one kernel.
   A scale on what is accumulated.
4. A linear reduction: `<w, answer>` for a given vector `w`, summed with
   every store into a pair of doubles on the card. Conjugate gradient's
   `<p, A p>` comes back with the kernel.

What does not fuse there: `r -= alpha q` and `<r, r>`, because `alpha` needs
the finished reduction. A conjugate-gradient iteration becomes the line
kernel plus one update launch (x, r, `<r, r>`), against today's kernel plus
three or four.

## Interface at run time

As `mrlang_lines_middle_waits` today: set before the call, consumed by the
next kernel, forgotten by a kernel that did not run.

```c
typedef struct {
    const cplx* u0; const cplx* u1; float s0[2], s1[2]; int write_back;
    const cplx* init; float init_scale[2]; float scale[2];
    const cplx* dot_with; double* dot_out; /* on the device */
} mrlang_lines_ends_t;
void mrlang_lines_ends(const mrlang_lines_ends_t*);
```

Python: `_runtime.lines_ends(...)` beside `lines_between`. Where the kernel
answers 1 or 4, or the operator is no line kernel, a fallback applies the
same ends with the solver's own vector steps, so a loop has one code path.
`_SetWalk` forwards the ends to its units: the load end to each, the start
value to the first, the reduction to all.

The matrix (Jacobian) is not a run-time end: it is part of the product the
compiler sees, so a kernel with it is another catalog form.

## Steps

1. Run-time ends. Done for the store end of conjugate gradients where the
   normal operator is one line kernel of two or three axes. The loop falls
   back to its own pass where the kernel says it did not do it (`Ends.done`):
   another length, a plan in slabs or units, a wave kernel, a signal model.
   Next, if the card shows a gain: units (`_SetWalk`, its last unit), then
   the load end. Timing: `bench_encodings.py --solve 20`.
   An A40 showed no gain at 192^3 with 8 coils (Cartesian 25.6 ms without and 26.1
   with, subspace 91.1 and 91.1, iGROG 89.6 and 93.3), but there the plan has eight
   slabs of one coil, where the loop does its own pass. So this says nothing about
   the merged pass itself; it would have to work in slabs first.
2. Done. The matrix in load and store, J as an array the model kernel fills each
   outer iteration (4 coefficients x 3 parameters x 192^3: 680 MiB complex,
   340 MiB real).
3. The model's own generated code inside load and store, so that J is never
   stored. Needs the model lowering callable per voxel from the load
   functor.
4. Denoiser steps are not per-voxel; they stay their own kernels. What fuses
   with them is the vector update around them, through the same ends.

## Open questions

- Solver: is the reduction wanted on the device (read with the other
  scalars) or synchronised back? Which loops besides conjugate gradient
  should shape step 1? Is all solver state complex64, contiguous, shaped as
  the operator's input?
- Models: is `(R, P, *spatial)` with R outermost the layout, and J already
  projected on the subspace basis? Real or complex in the common cases?
  Do parameter scalings sit inside J?
