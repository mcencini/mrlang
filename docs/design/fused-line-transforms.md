# Transforms the compiler can fuse through

Why this exists: bartorch's hand-fused Toeplitz kernels (octet.cu, paired.cu)
run 2.6 to 3.8 times faster on an RTX 4060 than what the compiler generated
for the same operator (docs/design/normal-operator-coverage.md).  The gap is
not code quality.  It has two causes, and both are things the compiler did
not know:

1. **A transform was a call.**  `mri.fft` lowers to one call into cuFFT.
   Multiplications before and after are fused with each other but each is its
   own pass over the volume, and nothing crosses the transform.  cuFFTDx
   instead compiles the transform of a line into the kernel that loads and
   stores it, so the load can multiply by a coil map and zero-fill, the store
   can crop, conjugate-multiply and accumulate, and a forward and an inverse
   transform along the same axis can sit in one kernel with a multiplication
   between them.
2. **The sets were separate.**  The Toeplitz normal was a sum of 2^d products,
   each transformed there and back.  Written as one convolution on a
   zero-filled grid it is separable, and the passes along all but one axis
   are shared: about 20 passes over a volume instead of 48.

## What the compiler learns

**A line transform.**  A new elementary operator, `mri.line`: an unnormalised
discrete Fourier transform along one axis, reading the first `n_in` entries
of each line (the rest are zero), transforming at length `P`, and writing the
first `n_out`.  Zero-filling and cropping at the end of an axis are therefore
part of it, not passes of their own.

**Decomposition.**  `mri.fft` over several axes, with a zero-fill before or a
crop after, is rewritten as a product of line transforms, one per axis.

**Fusion through a line.**  In a product, every factor that acts on one entry
at a time (`multiply`, `mix`, a real part, a scale) is absorbed by a
neighbouring line transform:

- to its right, into the load (`Coils` then a line: the map is multiplied as
  the line is read);
- to its left, into the store (a line then `Coils.H`: conjugate multiply and
  add into the result);
- between `line(axis).H` and `line(axis)` along the same axis, into the
  middle of one kernel: transform, multiply, transform back.

**The Toeplitz rule.**  `NUFFT.N` is emitted as the convolution with the point
spread function on the grid zero-filled to `P >= 2 n - 1` per axis, which the
rules above turn into: z in (with the coil map), y in, x there-multiply-back,
y out, z out (with the conjugate map, accumulated).  That is the octet
kernels' schedule, derived instead of written, and it holds for any lead
axes, a subspace matrix (`mix`) in the middle, a stack (fewer axes), bfloat16
functions and Cartesian normals.

## How it is lowered

On an NVIDIA card a line kernel is CUDA C++: the compiler emits, per fused
kernel, a load, a middle and a store functor from the absorbed factors, and
instantiates the templates of `runtime/cuda/lines/lines.cuh` (the tile and
shared-memory staging of bartorch's `strided` and `along_x` in
`src/csrc/ops/octet.cu`, generalised over those functors) with cuFFTDx's
`FFT1`.  cuFFTDx needs the length at compile time, so the catalog holds each
form for a list of lengths; an operator whose length is not in the list keeps
the cuFFT form.  A convolution may pick any listed length that is long
enough.  Built ahead of time by nvcc, as the pair kernels are.

The transform of a line is one building block behind an alias (`FFT1`).
It is cuFFTDx today, as in bartorch.  NVIDIA's license for it carries a
clause on medical use (see the notices), and it exists for NVIDIA cards only,
so it is to be replaced by a transform of our own under a permissive license,
which also opens the same kernels to AMD, Intel and Metal.

On a CPU the schedule does not pay: measured with 4 coils of 96^3 on 4
threads, the sets take 129 ms, the zero-filled form 138 ms and its per-axis
split 187 ms (313 ms in PyTorch against 126 ms for the sets).  The passes
there are bound by memory traffic on a grid eight times the image, where
each set stays at the image's size.  The CPU keeps the sets.

## State

Written by the compiler today (`mri-emit-lines`, `tools/build_lines.py`):
the zero-filled convolution in 2-D and 3-D, with and without coil maps, with
a float or bfloat16 function.  Not yet: a subspace matrix in the middle,
leading axes and stacks, centred transforms (Cartesian normals), and the
scratch volumes inside the planner's budget.

## Measure of success

Generated kernels match the octet and pair kernels on the RTX 4060 within
noise for the cases those cover, and cover the cases they do not (other
sizes through the length list, any number of coefficients, stacks, Cartesian
SENSE normals).  When they do, the hand-fused copies are removed.
