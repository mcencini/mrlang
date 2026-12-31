# Exact storage by default

Automatic lossy storage now needs an explicit choice. This changes memory
and sometimes speed for existing callers. The contract starts at the
operator's declared dtype (normally FP32 components). It does not extend
the native ABI to double precision, remove ordinary floating point
roundoff, or claim that a numerical inverse or NUFFT is exact.

| Site | Default | How to request less storage |
|---|---|---|
| Complex maps, including Cartesian slice solves | Read as supplied | Pass BF16 storage or allow the legacy per-slice rounding policy. Explicit complex64 pins still win. |
| Real Jacobian in Joint | Use the complex64 ABI with zero imaginary part | Supply BF16 data or enable the legacy policy. |
| Convolution with a Toeplitz function | Keep FP32 even above the size threshold | Explicit BF16 storage, low-memory mode, or the legacy policy for eligible large functions. An explicit FP32 pin wins over every automatic choice. |
| Gauss–Newton derivatives, framed coil and sequence solves | Use the model's ordinary linearization | Enable the legacy policy for models with a compact approximation. |
| Solver duals, tapes and optimizer state | Full storage | Enable the legacy policy where the existing size, iteration and derivative guards allow it. |
| Denoiser convolutions | Keep network dtype | Pass an explicit dtype or request `dtype="auto"` to select by matrix capabilities. |
| Folding a sum of BF16 weights | Keep the computed sum wide | The legacy policy permits another rounding when every factor is narrow. |

Set `MRLANG_HALVES=1` before constructing models or running solvers to
enable the empirical legacy policy. A missing value, zero or any other
string leaves it off. This switch gives no numerical error bound. Do
not change environment variables mid-solve. Use an explicit bounded
[operator plan](operator-precision.md) when a coefficient budget matters.
No policy here changes the rank, solver tolerance, NUFFT tolerance or
regularization. Explicit low-memory mode also controls compression of
the Toeplitz support, a separate approximation.

The NUFFT records the resolved full-storage pin at construction. Its
cache key includes the pin and storage. A grouped normal declines mixed
policies instead of letting the first term decide. The Cartesian
shortcut checks permission before looking up the rounded normal.
The native and Python nonlinear paths share the same linearization
choice. Run `src/tests/test_precision_defaults.py` and the rounded-map
test in `src/tests/test_columns_on_host.py` for policy and cache checks.
The [codec audit](solver-half-storage-numerics.md) describes the
opt-in arithmetic. A CPU check of a device decision does not measure
the device kernel.

An explicit complex64 coil storage request survives both coefficient
expansion and sharing across terms. Reshaping BF16 pairs preserves
their existing values. A wrapped GRAPPA kernel combined with coil maps
creates new values, so the folded product stays in complex64 even when
the input maps were BF16. This can increase retained storage. The
storage test compares against the wide combination of the same original
map values, including the original rounding of BF16 inputs.
