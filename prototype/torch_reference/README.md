# PyTorch reference prototype

A pure-PyTorch sketch of mrlang, written before the decision to build the
core in C++ with MLIR. It is **not** the package and is not installed. It is
kept as a numerical reference for tests of the native kernels and as a
readable statement of the operator conventions.

Contents (`src/mrlang`):

- `linop`: operator algebra (`@`, `+`, `*`, `.H`, `.N`), `FFT`, `NUFFT`
  (exponential-of-semicircle gridding, checked against a direct sum to 1e-5),
  `Wavelet` (haar, db2, db4), `FiniteDifference`, Cartesian and non-Cartesian
  SENSE, time-segmented model.
- `compiler`: graph passes (canonicalise, fuse diagonals, cancel unitary
  pairs, match `A.H @ A`), plan report and IR listing.
- `priors`, `optim`: L1, L2, wavelet, TV, plug-in denoiser; CG, FISTA, ADMM,
  PnP-ADMM, IRGNM.
- `nlop`: nonlinear operators with automatic Jacobians.
- `runtime`: device capability probing and a kernel registry.

Checked by hand on CPU only (adjoint tests, NUFFT accuracy, small
reconstructions). There is no test suite here and the signal models were not
written. Run with `PYTHONPATH=prototype/torch_reference/src`.
