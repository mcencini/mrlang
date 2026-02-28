# MRLang Agent Configuration

## Project Overview

MRLang is a Domain Specific Language (DSL) for MRI reconstruction, embedded in Python
and MATLAB. It provides a unified API for linear operators, proximal operators, iterative
solvers, and MRI-specific applications, built on top of the PyTorch C++ frontend and BART.

## Architecture

```
┌─────────────────────────────────────────────────┐
│  Python / MATLAB embedding layer                │
│  (decorators, operator algebra, high-level API) │
├─────────────────────────────────────────────────┤
│  Core modules                                   │
│  linop │ prox │ iter │ apps                     │
├─────────────────────────────────────────────────┤
│  Backends: numpy │ torch │ cupy                 │
├─────────────────────────────────────────────────┤
│  C++ core (csrc/) ─ pybind11 bindings           │
│  BART integration │ ISMRMRD I/O                 │
└─────────────────────────────────────────────────┘
```

### Module Layout

- `python/mrlang/core.py` — Base classes (`LinOp`, `Prox`, `Solver`), decorator system
- `python/mrlang/linop.py` — Linear operators (FFT, NUFFT, Sense, Wavelet, …)
- `python/mrlang/prox.py` — Proximal operators (L1Wavelet, TV, LLR, NuclearNorm, …)
- `python/mrlang/iter.py` — Iterative solvers (CG, ADMM, FISTA, PGD, IRGNM, …)
- `python/mrlang/apps/` — MRI applications (gcc, nlinv, rovir, whitening, …)
- `python/mrlang/backends/` — Backend dispatching (numpy, torch, cupy)
- `csrc/` — C++ core with BART integration and pybind11 bindings

### Decorator System

Extended forward models (off-resonance, sensitivity maps, motion) are built using
a composable decorator pattern inspired by mri-nufft:

```python
import mrlang

# Base encoding operator
E = mrlang.linop.NUFFT(trajectory, shape)

# Decorate with sensitivity maps and off-resonance correction
E = mrlang.with_sens(E, sens_maps)
E = mrlang.with_offres(E, B0map, dt)

# Use in reconstruction
recon = mrlang.iter.FISTA(E, mrlang.prox.L1Wavelet(lamda=0.01))
x = recon.run(kspace)
```

## Development Guidelines

### Code Style
- Python: ruff + black formatting, single quotes, 120 char line length
- C++: C++17, follow existing naming conventions in csrc/
- Tests: pytest, one test file per module in `tests/python/`

### Testing
- All public API classes and functions must have unit tests
- Tests should be runnable with numpy backend (no C++ build required)
- Use `pytest` from the repository root: `python -m pytest tests/`
- Linear operators must verify adjoint consistency: `<Ax, y> == <x, A^H y>`
- Proximal operators must verify fixed-point property
- Solvers must verify convergence on simple test problems

### Adding New Operators

1. Define the Python API class inheriting from `LinOp`, `Prox`, or `Solver`
2. Add unit tests in `tests/python/`
3. If C++ implementation exists, add bindings in `csrc/python/bindings.cpp`
4. Update `__init__.py` exports

### Dependencies
- Core: `numpy` (required)
- Optional: `torch`, `cupy` (for GPU backends)
- Build: `pybind11`, `cmake`, `scikit-build-core`
- Dev: `pytest`, `ruff`, `black`

## Reference Projects

The API design draws from:
- **pylops/pyproximal/pyxu** — Linear and proximal operator algebra
- **regpy** — Nonlinear inversion (IRGNM)
- **deepinverse** — Deep learning reconstruction models
- **bart** — MRI-specific operators and calibration
- **mri-nufft** — Decorator system for extended forward models
- **gadgetron/ISMRMRD** — Inline reconstruction and data format
- **sigpy** — MRI reconstruction in Python
