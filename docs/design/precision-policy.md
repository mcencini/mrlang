# Storage in half precision, and how to have none

Large real functions and coefficients are kept in bfloat16 unless told
otherwise, as decided on 26 December 2026. Sums and transforms stay in FP32.
`MRLANG_HALVES=0`, set before models are made or solvers
run, keeps everything in full; an explicit dtype always wins.

| Site | With `MRLANG_HALVES=0` | What the default or an explicit choice may do |
|---|---|---|
| Complex maps, including Cartesian slice solves | Read as supplied | Pass BF16 storage or the default per-slice rounding policy. Explicit complex64 pins still win. |
| Real Jacobian in Joint | Use the complex64 ABI with zero imaginary part | Supply BF16 data or the default policy. |
| Convolution with a Toeplitz function | Keep FP32 even above the size threshold | Explicit BF16 storage, low-memory mode, or the default policy for eligible large functions. An explicit FP32 pin wins over every automatic choice. |
| Gauss–Newton derivatives, framed coil and sequence solves | Use the model's ordinary linearization | The default policy, for models with a compact approximation. |
| Solver duals, tapes and optimizer state | Full storage | The default policy, where the existing size, iteration and derivative guards allow it. |
| Denoiser convolutions | Not touched by the switch: `dtype="auto"`, the default, selects by matrix capabilities | `dtype=None` keeps the network's, an explicit dtype wins. |
| Folding a sum of BF16 weights | Keep the computed sum wide | The default policy permits another rounding when every factor is narrow. |

Only the value `0` turns it off. The default gives no numerical error bound. Do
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
arithmetic. A CPU check of a device decision does not measure
the device kernel.

An explicit complex64 coil storage request survives both coefficient
expansion and sharing across terms. Reshaping BF16 pairs preserves
their existing values. A wrapped GRAPPA kernel combined with coil maps
creates new values, so the folded product stays in complex64 even when
the input maps were BF16. This can increase retained storage. The
storage test compares against the wide combination of the same original
map values, including the original rounding of BF16 inputs.
