# Readout Toeplitz preparation

Part 1.3 of #151: move recognition and numerical preparation of readout
convolutions to native code. This first step is independent of the indexed
Cartesian planner and multistage dense boundary work. It does not change
the execution path or claim a new fused encoding yet.

## Algebra and admission

The source algorithm is `src/mrlang/_lattice.py::_along_readout`.
For a centred readout normal matrix R and the unitary centred DFT F,
compute T = F^H R F. Instead of constructing F and multiplying dense
matrices, transform one shifted copy of R along both axes using batched
in-place FFTs (inverse/forward, with combined normalization 1/n).
The production preparation adapter is `runtime/common/bounded_fft.h`.
Execution kernels still use the chosen FFT library;
`runtime/cpu/fft.cpp::mrlang_cpu_fft_strided_f64` is useful as an
independent comparison, but its vendor/DUCC plan construction, scratch
and retained caches do not expose a hard upper bound.

For every lag d, average the entries T[i,j] with i-j=d. For a Hermitian
normal, the opposite lags are conjugates and the zero lag is real.
Project onto that condition and compare *every* original T entry to
the candidate. Refuse when the maximum absolute difference exceeds
3e-6 times the maximum absolute T entry, as in the original rule. This
also refuses materially non-Hermitian inputs instead of silently
dropping their imaginary transfer. Invalid shapes, nonfinite values,
overflow, transform failure and insufficient workspace all refuse the
rewrite; no output is modified on refusal.

For a zero-filled convolution of length p >= 2n-1, place each lag at
d modulo p, set the other lags to zero, and apply an unnormalised
forward FFT. The cropped padded convolution of an image with this
real transfer equals the admitted Toeplitz candidate. Store the
transfer in float32, as in the existing rule.

## Memory and planning

For numerical preparation, a length L that is a power of two uses
in-place double-precision radix-2 butterflies, with no scratch. For
other lengths, Bluestein's convolution uses M = nextpow2(2 L - 1),
two M-entry complex128 buffers and L complex128 chirps. Forward DIF
transforms produce bit-reversed spectra; the inverse DIT transform
consumes that order, so the intermediate convolution needs no
permutation. The butterfly/order is adapted from
`runtime/cuda/lines/transform.h` and the chirp convolution from
`third_party/ducc0/src/ducc0/fft/fft1d_impl.h::cfftpblue` (BSD-3-Clause).
This is deliberately scalar, single-threaded, without FFT plans, cached
tables or opaque library allocation. It is not a replacement for the
optimized FFT library during reconstruction.

Let S(L) = 0 for powers of two, otherwise 16 (2 M + L) bytes.
`bounded_bytes` computes the conservative explicit allocation bound
(besides the existing input) of 16 n^2 + 20 p + max(S(n), S(p)) bytes,
including the real output. `prepare_bounded` refuses before input reads
or any allocation if that bound exceeds the budget. It allocates one
exact-size scratch array and reuses it across both matrix FFTs and the
transfer FFT; each other array is also allocated at its counted size.
The matrix is freed before the final transfer FFT. Every size calculation
checks arithmetic overflow; these are array payload bytes, not a process
RSS prediction (allocator metadata and fixed stack are separate).
There is no dense DFT matrix, distance/count matrix, or length-by-lag
trigonometric table. A reader callback can read strided or phased
input without another copy. This bound is not a GPU peak measurement.

The caller, not this numerical primitive, must choose the padded
length and whether the convolution pays. It should use the existing
zero-filled-convolution cost/length policies, including
`runtime/common/cost.h::zero_filled`, and the bounded preparation bytes
(including any input-device transfer). Account for preparation work as
well as the execution backend's cost and memory across the expected
number of applications. A refusal keeps the original operator. Do not
select a rewrite merely because Toeplitz structure is present.

## Validation and integration

The standalone host test in `src/tests/readout_toeplitz.cpp` uses an
independent explicit centred DFT, random positive semidefinite
Toeplitz matrices, strided float32 inputs, odd/even sizes and varied
padding; it compares the full applied operator on random complex
images. It also checks non-Toeplitz/non-Hermitian rejection, workspace,
overflow, nonfinite inputs and failed transforms with an independent
direct DFT callback. A new random stream exercises the bounded backend
itself, including exact-budget vs one-byte-short admission, untouched
output and no reads on refusal; independent direct FFT comparisons use
both signs, scales and strided axes across powers of two, primes and
composites, and guard the exact workspace on both ends. The pytest
wrapper compiles and exercises this native test.

Remaining work: export the bounded preparation through the native
runtime, represent the readout step in compiler IR, connect the rule to
the existing normal-rewrite/planning machinery and replace the Python
numerical recognition path. Keep the device-side FFT library for
execution, choose padded length using its cost model, and count any
cross-device input/output copies in admission. Check real readout cases and
generated kernels on the host before sending the integrated encoding
to the A40. This component alone is not a GPU-validation candidate.
