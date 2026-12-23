# Ends: model and solver work inside a line kernel's first load and last store

Proposal, 2026-12-23. Owners: build thread (EmitLines.cpp, lines.cuh,
`_runtime`), solver thread (loops), models thread (Jacobians).

## What it is

`mri-emit-lines` writes the first pass's `In::load` and the last pass's
`Out::store` once for every form it takes. Extra per-voxel work attached
there is therefore in every line kernel, and survives units, slabs and coils
one at a time without more code.

One constraint shapes it: the last store **accumulates** (over coils, over
the units of a streamed function, over slabs). Only work that is linear in
the kernel's answer can live there.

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

Python: `_runtime.lines_ends(...)` beside `lines_wait`. Where the kernel
answers 1 or 4, or the operator is no line kernel, a fallback applies the
same ends with the solver's own vector steps, so a loop has one code path.
`_SetWalk` forwards the ends to its units: the load end to each, the start
value to the first, the reduction to all.

The matrix (Jacobian) is not a run-time end: it is part of the product the
compiler sees, so a kernel with it is another catalog form.

## Steps

1. Run-time ends (affine load, start value, scale, reduction) in In/Out,
   host tests, then conjugate gradient through them; card timing against the
   present loop at 192^3, rank 4.
2. The matrix in load and store, J as an array the model kernel fills each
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
