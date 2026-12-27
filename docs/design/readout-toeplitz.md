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
The backend can use `runtime/cpu/fft.cpp::mrlang_cpu_fft_strided_f64`,
which already implements strided in-place FFTs.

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

The explicit allocation bound (besides the existing input) is
16 n^2 + 20 p bytes, plus a caller-supplied bound on FFT workspace,
including the real output. This is intentionally conservative: the
matrix is freed before the final transfer FFT. The size calculation
checks arithmetic overflow before any allocation or transform.
There is no dense DFT matrix, distance/count matrix, or length-by-lag
trigonometric table. A reader callback can read strided or phased
input without another copy. This bound is not a GPU peak measurement.

The caller, not this numerical primitive, must choose the padded
length and whether the convolution pays. It should use the existing
zero-filled-convolution cost/length policies, including
`runtime/common/cost.h::zero_filled`, and the actual backend scratch
bound. A refusal keeps the original operator. Do not select a rewrite
merely because Toeplitz structure is present.

## Validation and integration

The standalone host test in `src/tests/readout_toeplitz.cpp` uses an
independent explicit centred DFT, random positive semidefinite
Toeplitz matrices, strided float32 inputs, odd/even sizes and varied
padding; it compares the full applied operator on random complex
images. It also checks non-Toeplitz/non-Hermitian rejection, workspace,
overflow, nonfinite inputs and failed transforms. The test FFT is a
small direct DFT, not the production backend. The pytest wrapper
compiles and exercises this native test.

Remaining work: represent the readout step in compiler IR, connect
the rule to the existing normal-rewrite/planning machinery, supply
the native FFT backend adapter and workspace bound, and replace the
Python numerical recognition path. Check real readout cases and
generated kernels on the host before sending the integrated encoding
to the A40. This component alone is not a GPU-validation candidate.
