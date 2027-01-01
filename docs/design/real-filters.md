# Filters of real images in k-space

A susceptibility map makes a field: `W @ F.H @ Diagonal(dipole) @ F @ mr.RealImage(None, shape)`,
with the magnitude or a mask as weights `W`. The map is real, the field is real, and so is every
image in between. The normal operator of such an encoding is a chain

    y = v_m  F^-1 h_m F  v_(m-1) ... F^-1 h_1 F  v_0 x

of filters and weights, and `cg` and `admm` run it on the real image alone
(`runtime/real_filter.h`, `src/mrlang/_real_filter.py`). Nothing is asked of the user: `_real.halved`,
which looks for an image known to be real, finds the chain among the factors. Laplacians and
convolutions with real kernels are the same thing.

## Half a spectrum in the image's own memory

A row of `n` real numbers is `n / 2` complex ones, `x[2j] + i x[2j+1]`. Their transform, put apart
(Numerical Recipes, section 12.3), gives the frequencies 1 to `n / 2 - 1`. Those at 0 and `n / 2`
are real numbers and share the first place as `c_0 + i c_(n/2)`, so that the spectrum takes exactly
the memory of the row. The usual layout, `n / 2 + 1` places, is an array of its own.

Transforms along the other axes are complex ones and take the first column as any other. Only the
function has to tell its two parts again: they are spectra of two real images, so the frequencies `k`
and `-k` of the other axes together give both (`first_column`).

The result's memory is the only array. It may be the image's own.

## Passes

| | one filter, three axes | each further filter |
| --- | --- | --- |
| processor | planes: rows, y. Columns along z: there, times the function, back. Planes: y, rows | 2 more |
| card | rows; y; z there and back; y back; rows back | 4 more |

The end of one filter, the weights and the start of the next are one pass. The processor does it
within a plane in a core's cache, the card within rows in a block's shared memory, by the transform
of the line kernels (`lines/transform.h`). That one leaves frequencies in an order of its own; the pass along z
asks `order` which they are. Rows are put in their natural order, where `k` and `n / 2 - k` are found
together.

## What is taken

- Transforms over the last one, two or three axes, the last one of an even length; on a card of lengths that
  its lines take: even along the other axes and a multiple of four along the last, no prime factor over 31.
- Real weights and functions in float32, complex functions in complex64; broadcast as `Diagonal` does.
  The same array twice, as `D.H @ D` has it, is squared as it is read and stays one array.
- `h(-k) = conj h(k)`, checked once to rounding. A filter alone may have any function: between two real
  images only `(h(k) + conj h(-k)) / 2` is left of it. In a chain of several, an image that is no longer
  real would go on into the next filter, so there the complex kernels stay.

A dipole for a main field that is not along an axis of the image, sampled on an even grid, is not
symmetric at the highest frequencies, whose negatives are not on the grid. Its weighted normal operator
goes on complex images, until the function is made symmetric there.

Weights that require a gradient, functions in half precision, and a known phase about the image take
the complex kernels too. FISTA keeps complex images.

## Times

Processor, Xeon 2.1 GHz, 4 threads, AVX-512, oneMKL; ms / MiB beyond image, function and weights, the
result included (`src/tests/bench_real_filter.py`). `complex`: mrlang's kernels for complex
images; `rfftn`: PyTorch.

| | pairs | complex | rfftn |
| --- | --- | --- | --- |
| 256 x 256 x 256, one filter | 48 / 64 | 74 / 129 | 96 / 193 |
| two filters and weights | 82 / 64 | 233 / 256 | 180 / 257 |
| 192 x 256 x 160, one filter | 17 / 30 | 30 / 60 | 31 / 91 |
| two filters and weights | 33 / 30 | 93 / 120 | 52 / 121 |
| 384 x 384 x 128, one filter | 62 / 72 | 85 / 144 | 117 / 218 |
| two filters and weights | 122 / 72 | 258 / 288 | 187 / 290 |
| 320 x 320 x 240, one filter | 62 / 94 | 129 / 188 | 130 / 283 |
| two filters and weights | 121 / 94 | 370 / 375 | 272 / 376 |

The results agree to 5e-7.

An A40 (b73309ed), ms / MiB; `pairs before`: the kernels for pairs that this one replaces.

| | pairs | pairs before | complex | rfftn |
| --- | --- | --- | --- | --- |
| 256 x 256 x 256, one filter | 1.71 / 64 | 2.81 / 256 | 2.12 / 128 | 3.89 / 193 |
| two filters and weights | 3.26 / 64 | 8.16 / 256 | 7.49 / 256 | 7.14 / 257 |
| 192 x 256 x 160, one filter | 1.08 / 30 | 1.38 / 120 | 1.07 / 60 | 1.50 / 91 |
| two filters and weights | 2.03 / 30 | 3.93 / 120 | 3.61 / 120 | 2.84 / 121 |
| 384 x 384 x 128, one filter | 2.53 / 72 | 4.30 / 288 | 3.61 / 144 | 5.04 / 220 |
| two filters and weights | 4.86 / 72 | 10.91 / 288 | 10.06 / 288 | 8.82 / 292 |
| 320 x 320 x 240, one filter | 2.85 / 94 | 5.19 / 376 | 4.17 / 188 | 6.39 / 283 |
| two filters and weights | 5.31 / 94 | 13.10 / 376 | 12.10 / 376 | 11.32 / 377 |

The results agree to 7e-7.

## Native lowering (#151)

The interface exports an ordered list of transform directions and real
or complex weights. The native binder assigns image and frequency slots
and cancels empty transform pairs. It declines unmatched transforms,
complex image weights and more than four active functions. Python binds
tensor views and checks Hermitian symmetry where two filters meet.

`runtime/common/real_filter.h` emits the sweeps for the local tile. A CPU
worker owns a plane, a GPU block owns rows. Adjacent inverse, weight and
forward operations stay local. The packed row and the paired DC/Nyquist
column still use the existing specialized implementations. This change
does not qualify those kernels for removal. Only trailing axes of equal
centering and an even innermost length are supported.

The launches of a card and their order are as before, and so is the
machine code of every kernel (sm_86, CUDA 12.6, all 21 compared, names
aside), so the table above still holds. After a change of a kernel run
`python src/tests/bench_real_filter.py cuda 128,128,128 192,192,192 256,256,256`
and compare time and peak memory at each size.

`src/tests/test_random_real_filters.py` draws chains of up to six filters with any weights
between them, on a processor and with the card's kernels on the host, and compares them
with transforms of complex images in double precision, whether they are taken or not.
`MRLANG_REAL_FILTERS=1000:3000` takes others than the fixed ones.

## Generated transform control (#151)

On an FFT in a product, the experimental unit attribute
`mri.packed_real` lets the lowering consume an unscaled `mri.pairs`
and a transform over the last axis together, or their real-linear
adjoint. The even and odd samples share a complex transform of half
the row length. Reflected bins recover the full complex spectrum.
The reverse sums both halves even for non-Hermitian cotangents.
Scaling and transforms that omit the last axis keep the ordinary path.

For a diagonal between the same transform and its dual, the compiler
keeps both FFTs at the packed shape. It projects the diagonal onto
Hermitian symmetry because the final projection discards the imaginary
part. This is valid for non-Hermitian weights too. With U the packed
transform and V its conjugate at the reflected frequency, the even
and odd components are (U + V)/2 and (U − V)/(2i). The two diagonal
values a half-row apart therefore act in one pointwise pass reading
U and V. This still needs a distinct packed destination for the reflected
reads. The diagonal can store the real and imaginary parts as BF16
pairs. For groups of weights shared by neighbouring bins (`each`), the
index is reflected and shifted before identifying the group. The static
verifier requires the second logical weight axis to divide the aligned
extent. For dynamic shapes the producer must ensure nonempty groups
and exact division. Scaled input pairs and unrelated intervening
operators do not take this compact rule. The individual
transforms may still expose full spectra. No production form requests it.
Run with LLVM 18, the current optimizer and ptxas in PATH.

```bash
PYTHONPATH=$PWD:$PWD/src python -m pytest -qs compiler/test/test_packed_transform.py
```

The host controls include a complex diagonal between a transform and
its dual. The CUDA image check assembles both precisions offline.
On a CUDA host with the matching runtime it also compares full and
packed 17 × 127 × 190 transforms and 7 × 126 × 190 grouped
diagonals to NumPy (relative error below 2e-5
or 1e-11 for double), checks input preservation and reports synchronized
first and warm times.

The same command with `-k chain` exercises a complete weighted normal
operator with four Hermitian frequency diagonals and five spatial weights.
CPU and host-emulated CUDA runs use asymmetric 2D and 3D images, both
centerings and both precisions under AddressSanitizer. On a card the
128³ comparison runs the full and compact versions, plus the production
real filter for single precision. All use the same inputs and a full
complex NumPy reference. The warm peak beyond inputs includes the
output, PyTorch peak allocation increment (including turn tables),
native scratch and shared cuFFT workspace. Each route starts with these
native caches empty. After one warmup, new native allocations or changes
to workspace size invalidate the measurement. This excludes module and
plan creation and transient cold-start memory. The #151 retirement gate
still requires physical measurements.
