# AGENT.md — MRLang Design Document

> **Purpose**: This document is a starting point for collaborative design discussion.
> Nothing here is final — every section has open questions to resolve together.

---

## 1. Vision

MRLang is a **domain-specific language for MRI reconstruction**, embedded in both
**Python** and **MATLAB**. The core is built on the **PyTorch C++ frontend (libtorch)**,
with Python and MATLAB bindings for interoperability.

The goal is **not** to rewrite the world — it is to provide a single, composable
language that unifies the best ideas from existing frameworks, so users stop
duplicating effort across fragmented ecosystems.

---

## 2. Landscape Analysis

### 2.1 General Inversion Frameworks

| Project | Strengths | Gaps / Pain Points |
|---------|-----------|-------------------|
| **pylops + pyproximal** | Mature linear operator algebra, good proximal set | Missing some operators/solvers; no GPU-native path |
| **pyxu** | Clean API, composable, supports GPU | Smaller community; still missing operators vs pylops |
| **scico** | JAX-based, good optimization primitives | JAX ecosystem lock-in; fewer MRI-specific tools |

**Key takeaway**: No single framework has the _full_ set of operators + solvers.
Syntax and concepts are nearly identical across all three — the differences are
annoying gaps in coverage. MRLang should provide the **union** of their operator
and solver catalogs under a single API.

### 2.2 Nonlinear Inversion

| Project | Strengths | Gaps |
|---------|-----------|------|
| **regpy** | Linearized nonlinear operators; IRGNM wrapping standard proximal/sparse solvers | Missing some regularizers; less maintained |

**Key takeaway**: The IRGNM pattern (iteratively linearize → solve regularized
subproblem with any inner solver) is the right abstraction. MRLang should
support `NonLinOp` with a `.jacobian(x)` method, and IRGNM as a meta-solver
that delegates inner steps to any `Solver`.

### 2.3 Deep Learning Reconstruction

| Project | Strengths | Gaps |
|---------|-----------|------|
| **deepinverse** | PnP, unfolding, generative/adversarial, diffusion, deep equilibrium | Duplicates training schedulers (vs Lightning/Ignite) and dataset loaders (vs MONAI/TorchIO) |

**Key takeaway**: MRLang should adopt deepinverse's **model/architecture
catalog** (PnP, unrolled, score-based, etc.) but should **not** re-implement
training boilerplate. Instead:
- Python: integrate with **PyTorch Lightning** for training, **TorchIO/MONAI**
  for data augmentation and loading
- MATLAB: integrate with MATLAB's Deep Learning Toolbox equivalents

### 2.4 MRI-Specific Tools

| Project | Strengths | Gaps |
|---------|-----------|------|
| **BART** | Most historically complete; great test coverage; nonlinear inversion; partial GPU | Poor developer docs; CLI-centric; reimplements tensors/autodiff; C with few deps |
| **riesling** | Modern C++; some unique features | No GPU; CLI-centric; far fewer features than BART |
| **SigPy** | Pure numpy/cupy; clean Python API | Fewer features than BART; poorly maintained |
| **MIRT** | Good MATLAB featureset | Poor testing and docs; no GPU |
| **MIRTorch** | PyTorch port; dictionary learning | Less mature |
| **mri-nufft** | Great NUFFT + forward model; excellent **decorator system** for off-resonance etc.; great docs/tests; calibration | Lacks regularization (relies on deepinv) |
| **Gadgetron / ISMRMRD** | Best inline recon deployment; de facto standard file format + type system; nice calibration/motion/parallel imaging toolboxes | Reimplements solvers, linops, regularizers (less complete than BART) |
| **MRPro** | Great ISMRMRD integration; amazing type system + syntax | Overlaps with general optimization and mri-nufft |
| **merlinth / deepinpy** | MRI-specific deep learning | Not very mature |
| **SetsompopLab MRF recon** | ROVir, LLR, nice calibration (based on SigPy) | Very poor docs and testing |

### 2.5 Synthesis: What MRLang Must Do

1. **Full operator/solver coverage** — union of pylops/pyproximal/pyxu operator
   catalogs and solver sets, in a single consistent API
2. **Nonlinear** — `NonLinOp` + IRGNM (from regpy), so any inner solver works
3. **Deep learning models** — PnP, unrolling, score-based, DEQ architectures
   (from deepinverse), but delegate training to Lightning and data to TorchIO/MONAI
4. **MRI encoding** — NUFFT, Sense, Wavelet, plus **decorator system** for
   extended models (from mri-nufft: off-resonance, motion, etc.) — **also in MATLAB**
5. **Calibration & preprocessing** — GCC, ESPIRiT, ROVir, whitening, NLINV
   (from BART/gadgetron/setsompoplab)
6. **ISMRMRD native** — full integration with ISMRMRD file format and type system
7. **Inline reconstruction** — gadgetron-compatible deployment path
8. **Dual embedding** — Python _and_ MATLAB, interoperable with native functions,
   with optimized C++ path when only using mrlang primitives

---

## 3. Architecture: Torch C++ Frontend as Foundation

### 3.1 Why libtorch

The previous repo prototype used BART's C API for tensors and linear operators.
The design direction is to move to **libtorch** (PyTorch C++ frontend) as the
foundation because:

- **`torch::Tensor`** provides n-dimensional arrays with automatic CPU/GPU
  dispatch, complex dtype support, and memory management — no need to reimplement
- **`torch::autograd`** gives us automatic differentiation for free, enabling
  learnable operators and deep learning architectures natively
- **CUDA support** is built-in (vs. BART's partial GPU, riesling's none)
- **Python interop** is zero-copy via `torch::from_blob` and pybind11/`torch.utils.cpp_extension`
- **MATLAB interop** is achievable via MEX + libtorch C++ (similar to the
  [indigo](https://mbdriscoll.github.io/indigo/) approach), enabling the same
  compiled operators to be used from both languages
- **Ecosystem**: direct compatibility with PyTorch Lightning, TorchIO, MONAI,
  deepinverse models

### 3.2 Proposed Layer Architecture

```
┌─────────────────────────────────────────────────────────────┐
│  Python embedding          │  MATLAB embedding              │
│  (import mrlang)           │  (mrlang.FFT(...))             │
│  Lightning/TorchIO/MONAI   │  DL Toolbox / mapVBVD          │
├────────────────────────────┴────────────────────────────────┤
│  MRLang DSL layer                                           │
│  Operator algebra: compose(*), add(+), scale, adjoint       │
│  Decorator system: @with_sens, @with_offres, @with_motion   │
│  Solver dispatch: CG, FISTA, ADMM, PGD, IRGNM              │
│  Model catalog: PnP, Unrolled, ScoreBased, DEQ              │
├─────────────────────────────────────────────────────────────┤
│  C++ core (csrc/) built on libtorch                         │
│  LinOp<Tensor>  ProxOp<Tensor>  Solver  NonLinOp            │
│  FFT  NUFFT  Sense  Wavelet  TV  LLR  NuclearNorm  ...     │
│  ISMRMRD I/O    Calibration (ESPIRiT, GCC, ROVir)           │
├─────────────────────────────────────────────────────────────┤
│  libtorch (torch::Tensor, autograd, CUDA, cuFFT, cuBLAS)   │
│  Optional: BART (for reference algorithms / comparison)      │
│  Optional: FINUFFT/cuFINUFFT (for NUFFT backend)            │
└─────────────────────────────────────────────────────────────┘
```

### 3.3 Tensor Foundation

Replace the current `TensorView` + BART `md_alloc` with `torch::Tensor`:

```cpp
// All operators work on torch::Tensor directly
class LinOp {
public:
    virtual ~LinOp() = default;
    virtual torch::Tensor forward(const torch::Tensor& x) = 0;
    virtual torch::Tensor adjoint(const torch::Tensor& x) = 0;
    virtual torch::Tensor normal(const torch::Tensor& x) {
        return adjoint(forward(x));
    }
};
```

This gives us:
- Complex float/double support (`torch::kComplexFloat`, `torch::kComplexDouble`)
- Automatic CPU ↔ GPU dispatch (`.to(device)`)
- Batched operations (leading batch dimensions)
- Autograd integration (register custom autograd functions for each operator)

### 3.4 High-Performance Execution Model

MRLang is **not** a simple collection of tools with Python and MATLAB wrappers.
Like the [indigo](https://mbdriscoll.github.io/indigo/) language, Python and
MATLAB are **embeddings** — the scripting layer assembles a computation graph
of mrlang operators, and execution stays entirely in C++ with no per-operation
roundtrips through the scripting language.

**Key principle**: When a user composes mrlang operators and runs a solver, the
entire pipeline (operator application, solver iterations, proximal steps) must
execute in C++ on C++ tensors, as if it were a pure C++ application call. There
should be **no multiple C++/Python (or C++/MATLAB) barriers** inside the hot
loop. The Python/MATLAB layer is only responsible for:

1. Constructing the operator graph (creating `LinOp`, `ProxOp`, `Solver` objects)
2. Launching the computation (calling `.run()`)
3. Receiving the result

```
Python / MATLAB               C++ core
─────────────────              ──────────────────────────────
E = NUFFT(...)            →    create C++ NufftOp
reg = L1Wavelet(...)      →    create C++ L1WaveletProx
sol = FISTA(E, reg, 100)  →    create C++ FistaSolver
x = sol.run(kspace)       →    ENTIRE solver loop runs in C++
                               (all 100 iterations, all operator
                                calls, all prox steps — no return
                                to Python/MATLAB until done)
return x to Python/MATLAB ←   result tensor
```

**Graceful degradation**: If the user inserts a Python or MATLAB function
in the middle of a pipeline (e.g., a custom denoiser written in pure MATLAB
inside an mrlang solver loop), then mrlang falls back to acting as a binding —
each iteration crosses the C++/scripting boundary. This is unavoidable but
should be transparent to the user.

**Implementation notes**:
- In Python this is natural via pybind11: Python holds `shared_ptr<Solver>` and
  calls `.run()` which executes entirely in C++, releasing the GIL
- In MATLAB this is achievable via MEX: the MEX function receives handles to
  C++ objects and calls the same C++ solver loop. This follows the indigo
  pattern where MATLAB acts as an embedding, not just a binding
- Global program optimization (e.g., fusing operators, reordering computations)
  is possible when the entire graph consists of mrlang primitives

---

## 4. Proposed API Design

### 4.1 Core Abstractions

```cpp
// csrc/include/mrlang/core.h
namespace mrlang {

class LinOp {
public:
    virtual torch::Tensor forward(const torch::Tensor& x) = 0;
    virtual torch::Tensor adjoint(const torch::Tensor& x) = 0;
    virtual torch::Tensor normal(const torch::Tensor& x);

    // Operator algebra (returns new composed operators)
    std::shared_ptr<LinOp> operator*(std::shared_ptr<LinOp> other);  // compose
    std::shared_ptr<LinOp> operator+(std::shared_ptr<LinOp> other);  // add
};

class ProxOp {
public:
    // prox_{alpha*g}(x) = argmin_z { (1/2)||z - x||^2 + alpha * g(z) }
    virtual torch::Tensor operator()(float alpha, const torch::Tensor& x) = 0;
};

class NonLinOp {
public:
    virtual torch::Tensor forward(const torch::Tensor& x) = 0;
    virtual std::shared_ptr<LinOp> jacobian(const torch::Tensor& x) = 0;
};

class Solver {
public:
    virtual torch::Tensor run(const torch::Tensor& y,
                              const torch::Tensor& x0 = {}) = 0;
};

}
```

### 4.2 Python Embedding

```python
import mrlang

# Linear operators
E = mrlang.linop.NUFFT(trajectory, shape)
S = mrlang.linop.Sense(sens_maps)
F = mrlang.linop.FFT(shape, axes=(-2, -1))

# Decorator system (mri-nufft inspired) — composable
E = mrlang.with_sens(E, sens_maps)
E = mrlang.with_offres(E, B0map, dt=4e-6)
E = mrlang.with_motion(E, motion_params)

# Proximal operators
reg = mrlang.prox.L1Wavelet(lamda=0.01) + 0.1 * mrlang.prox.TV()

# Solvers
x = mrlang.iter.FISTA(E, reg, niter=100).run(kspace)
x = mrlang.iter.ADMM(E, reg, rho=1.0).run(kspace)
x = mrlang.iter.CG(E, niter=50).run(kspace)

# Nonlinear
x, c = mrlang.iter.IRGNM(F_nonlin, inner=mrlang.iter.CG, niter=10).run(kspace)

# Deep learning models (use Lightning for training)
model = mrlang.models.UnrolledPGD(E, reg, n_layers=10)
model = mrlang.models.PnP(E, denoiser=mrlang.models.DnCNN())
# trainer = pl.Trainer(...) — MRLang does NOT reimplement this

# MRI apps / calibration
sens = mrlang.apps.espirit(calib_data)
kspace_cc = mrlang.apps.gcc(kspace, ncomp=8)
weights = mrlang.apps.rovir(calib, signal_mask, noise_mask)
kspace_w = mrlang.apps.whitening(kspace, noise_samples)

# ISMRMRD integration
dataset = mrlang.io.read_ismrmrd('scan.h5')
```

### 4.3 MATLAB Embedding

The same C++ operators are exposed via MEX bindings, with a decorator system
that mirrors the Python API:

```matlab
% Linear operators
E = mrlang.linop.NUFFT(trajectory, shape);
E = mrlang.with_sens(E, sens_maps);
E = mrlang.with_offres(E, B0map, dt);

% Solve
reg = mrlang.prox.L1Wavelet('lambda', 0.01);
x = mrlang.iter.FISTA(E, reg, 'niter', 100).run(kspace);

% Can mix with native MATLAB functions
x_denoised = my_custom_denoiser(x);  % pure MATLAB
x_final = mrlang.iter.CG(E, 'niter', 10).run(kspace, 'x0', x_denoised);

% ISMRMRD
data = mrlang.io.read_ismrmrd('scan.h5');
```

### 4.4 Decorator System Design (mri-nufft inspired)

Decorators wrap a base encoding operator to add physics effects.
They must be composable and work in both Python and MATLAB:

```cpp
// C++ core — decorators are LinOps that wrap other LinOps
class SensitivityDecorator : public LinOp {
    std::shared_ptr<LinOp> inner_;
    torch::Tensor sens_maps_;  // (ncoils, *spatial)
public:
    SensitivityDecorator(std::shared_ptr<LinOp> inner, torch::Tensor sens);
    torch::Tensor forward(const torch::Tensor& x) override;
    torch::Tensor adjoint(const torch::Tensor& y) override;
};

class OffResonanceDecorator : public LinOp {
    std::shared_ptr<LinOp> inner_;
    torch::Tensor B0map_;
    float dt_;
    int L_;  // MFI segments
public:
    OffResonanceDecorator(std::shared_ptr<LinOp> inner,
                          torch::Tensor B0map, float dt, int L=6);
    torch::Tensor forward(const torch::Tensor& x) override;
    torch::Tensor adjoint(const torch::Tensor& y) override;
};
```

---

## 5. Operator & Solver Catalog (Target Coverage)

### 5.1 Linear Operators (union of pylops/pyxu/BART/sigpy/mri-nufft)

| Operator | Source Inspiration | Priority |
|----------|--------------------|----------|
| FFT / iFFT | BART, all | P0 |
| NUFFT (type 1, 2, 3) | mri-nufft / FINUFFT | P0 |
| Sense (multi-coil) | BART, sigpy, mri-nufft | P0 |
| Wavelet | BART, pylops | P0 |
| Diagonal / Scaling | pylops | P0 |
| Finite Differences | pylops, pyxu | P1 |
| Identity, Zero | pylops | P0 |
| VStack, HStack, Block | pylops | P1 |
| Subsampling / Masking | pylops, sigpy | P0 |
| Reshape / Transpose | pylops | P1 |

### 5.2 Proximal Operators (union of pyproximal/pyxu/BART)

| Operator | Source | Priority |
|----------|--------|----------|
| L1 (soft threshold) | all | P0 |
| L2 (Tikhonov) | all | P0 |
| L1 Wavelet | BART | P0 |
| Total Variation | BART, pyxu | P0 |
| Locally Low Rank (LLR) | BART, setsompop | P1 |
| Nuclear Norm (SVT) | pyproximal | P1 |
| Dictionary Learning | mirtorch | P2 |
| Indicator (projection onto convex sets) | pyxu | P1 |

### 5.3 Solvers (union of pylops/pyxu/regpy)

| Solver | Source | Priority |
|--------|--------|----------|
| CG | all | P0 |
| FISTA | all | P0 |
| PGD / ISTA | all | P0 |
| ADMM | pylops, BART | P0 |
| Primal-Dual (Chambolle-Pock) | pyxu | P1 |
| IRGNM (nonlinear) | regpy | P0 |
| Power Iteration (for Lipschitz) | internal | P0 |

### 5.4 Deep Learning Models (from deepinverse patterns)

| Model | Source | Priority |
|-------|--------|----------|
| Plug-and-Play (PnP) | deepinverse | P1 |
| Unrolled PGD / ADMM / HQS | deepinverse | P1 |
| Score-based / Diffusion | deepinverse | P2 |
| Deep Equilibrium (DEQ) | deepinverse | P2 |
| Learned denoiser (DnCNN, UNet) | deepinverse | P1 |

### 5.5 MRI Applications (from BART/gadgetron/sigpy)

| App | Source | Priority |
|-----|--------|----------|
| ESPIRiT (coil sensitivity estimation) | BART | P0 |
| GCC (geometric coil compression) | BART | P0 |
| ROVir (virtual coils) | setsompop | P1 |
| NLINV (joint image + coil) | BART | P1 |
| Whitening (noise decorrelation) | gadgetron | P0 |
| GRAPPA / SPIRiT | BART, gadgetron | P1 |

---

## 6. Build System & Dependencies

### 6.1 Core Dependencies

| Dependency | Purpose |
|------------|---------|
| **libtorch** (C++17) | Tensor operations, autograd, CUDA, cuFFT |
| **pybind11** | Python bindings |
| **MATLAB MEX API** | MATLAB bindings |
| **ISMRMRD** | MRI data I/O |
| FINUFFT / cuFINUFFT | NUFFT backend (optional, can also use torch FFT + gridding) |
| BART | Optional, for reference/comparison algorithms |

### 6.2 Python Optional Dependencies

| Package | Purpose |
|---------|---------|
| pytorch-lightning | Training loop (MRLang does NOT reimplement) |
| torchio / monai | Data augmentation, dataset loading |
| deepinverse | Reference model architectures (optional interop) |

### 6.3 MATLAB Optional Dependencies

| MATLAB Toolbox / Package | Purpose | Python Equivalent |
|--------------------------|---------|-------------------|
| Deep Learning Toolbox (`trainnet`, `trainingOptions`, Experiment Manager) | Training loop, LR scheduling, validation | pytorch-lightning |
| Medical Imaging Toolbox + Image Processing Toolbox | Medical image transforms, preprocessing | monai (transforms, metrics) |
| `imageDatastore` / `augmentedImageDatastore` / custom `TransformDatastore` | Data loading, on-the-fly augmentation, patch sampling | torchio (subject-based 3D augmentation, patch sampling) |
| Deep Learning Toolbox (built-in networks: `unetLayers`, `dlnetwork`) | Pre-built network architectures (UNet, etc.) | monai (networks) / deepinverse |

> **Note on MONAI vs. TorchIO**: Both are supported as optional Python
> dependencies because they serve complementary roles. **TorchIO** specializes
> in MRI-specific augmentation (motion artifacts, bias field, ghosting, spike
> noise) and 3D patch-based sampling — critical for training on volumetric MRI
> data. **MONAI** provides broader medical imaging infrastructure (transforms,
> losses, metrics, pre-built networks). MRLang integrates with both: TorchIO
> for MRI-specific data pipelines, MONAI for general medical imaging utilities.
> On the MATLAB side, the Deep Learning Toolbox + Medical Imaging Toolbox
> together cover most of the functionality of both libraries.

### 6.4 Build Approach

```
CMakeLists.txt
├── find_package(Torch REQUIRED)
├── find_package(pybind11 REQUIRED)
├── csrc/ → builds libmrlang_core.a (libtorch-based)
├── csrc/python/ → pybind11 module _mrlang
└── csrc/matlab/ → MEX bindings (future)
```

---

## 7. Open Design Questions

These are questions to resolve together before writing code:

### Architecture
- [ ] **BART interop**: Keep BART as a submodule for its algorithms (ESPIRiT, NLINV)?
  Or reimplement everything in libtorch and drop the BART dependency entirely?
- [ ] **NUFFT backend**: Use FINUFFT/cuFINUFFT as external dependency, or
  implement gridding-based NUFFT on top of torch FFT?
- [ ] **Autograd everywhere?**: Should all LinOps register as `torch::autograd::Function`
  so they're differentiable by default? (Needed for unrolled networks)

### API
- [ ] **Operator algebra syntax**: Python supports `A * B` and `A + B` naturally.
  MATLAB does too (`A * B`). Should the C++ core use `operator*` or explicit
  `compose(A, B)` functions?
- [ ] **Batching convention**: Should operators automatically handle leading batch
  dimensions (like MRPro), or require explicit `vmap`-style calls?
- [ ] **Device policy**: Operators follow the tensor's device automatically
  (torch-native), or explicit `.to(device)` on the operator?

### Embedding
- [ ] **MATLAB decorator system**: How exactly to expose `with_sens(E, maps)` in
  MATLAB? Function call syntax? Object method chaining? Struct-based composition?
- [ ] **MATLAB MEX vs. Engine**: Pure MEX for performance, or also support
  MATLAB Engine API for rapid prototyping from C++?
- [ ] **Interop with native functions**: When a user mixes mrlang operators with
  pure Python/MATLAB functions, how do we handle the boundary? (e.g., a MATLAB
  denoiser inside an mrlang solver loop)

### Scope & Priorities
- [x] **What to implement first?** Resolved — see **Section 10: Development
  Roadmap**. The order is: (1) basic linear operators & solvers (non-MR
  related, no FFT/NUFFT), (2) nonlinear operators & solvers (non-MR related),
  (3) MRI-specific operators & applications, (4) deep learning models.
  Within each phase, follow the workflow in Section 11.
- [ ] **Testing strategy**: Unit tests per operator (adjoint consistency,
  convergence tests for solvers) — same pattern as BART's test suite?
- [ ] **ISMRMRD**: At what layer? C++ I/O that produces `torch::Tensor`, or
  Python-level using existing ismrmrd-python?
- [ ] **Inline recon**: Gadgetron compatibility as a deployment target —
  mrlang operators running inside gadgetron pipeline nodes?

---

## 8. Repository Layout

The repo is organized as follows — all directories below are placeholders
waiting to be populated once the design questions in Section 7 are resolved.

```
mrlang/
├── AGENT.md                    ← This design document
├── README.md
├── CMakeLists.txt              ← Top-level CMake (finds libtorch, pybind11)
├── .gitignore
│
├── csrc/                       ← C++ core (libtorch-based)
│   ├── CMakeLists.txt
│   ├── include/mrlang/         ← Public headers (LinOp, ProxOp, Solver, …)
│   ├── core/                   ← Implementations (linop.cpp, prox.cpp, …)
│   ├── python/                 ← pybind11 bindings
│   └── matlab/                 ← MEX bindings (future)
│
├── python/mrlang/              ← Python package
│   ├── linop/                  ← Linear operators (FFT, NUFFT, Sense, …)
│   ├── prox/                   ← Proximal operators (L1, TV, LLR, …)
│   ├── iter/                   ← Solvers (CG, FISTA, ADMM, IRGNM, …)
│   ├── models/                 ← DL architectures (PnP, Unrolled, …)
│   ├── apps/                   ← MRI applications (ESPIRiT, GCC, ROVir, …)
│   └── io/                     ← I/O (ISMRMRD, …)
│
├── matlab/+mrlang/             ← MATLAB package (mirrors Python)
│   ├── +linop/
│   ├── +prox/
│   ├── +iter/
│   ├── +models/
│   ├── +apps/
│   └── +io/
│
└── tests/
    ├── cpp/                    ← C++ unit tests (GoogleTest or Catch2)
    ├── python/                 ← Python tests (pytest)
    └── matlab/                 ← MATLAB tests
```

---

## 8a. How to Use This Document

### Answering the open design questions

The checkboxes in **Section 7** are the decisions that need to be made before
writing code. There are two ways to record your answers:

**Option A — Edit this file directly** *(recommended for persistent decisions)*

For each question, replace the `[ ]` with `[x]` and add your answer inline.
For example:

```markdown
- [x] **BART interop**: Drop BART entirely. Reimplement ESPIRiT/NLINV in
  libtorch. BART can remain as an optional comparison tool but not a build dep.
```

This way, decisions live alongside the design and any future agent session
can read AGENT.md to know the current state of all resolved questions.

**Option B — Answer in the agent session prompt**

When starting a new Copilot agent session, you can paste your answers into the
prompt directly. For example:

> "Implement the LinOp base class and FFT operator. Design decisions:
> BART interop = drop; NUFFT = FINUFFT; autograd = yes for all LinOps;
> batching = automatic leading dims; device = follow tensor."

The agent will use these answers when writing code for that session.

**Recommendation**: Use **Option A** for strategic decisions that affect the
whole project (architecture, dependencies, scope). Use **Option B** for
tactical decisions in individual implementation sessions (e.g., "implement
FFT first, skip MATLAB for now").

### Starting new implementation sessions

Once the design questions are resolved, give the agent a scoped task like:

> "Implement `csrc/include/mrlang/linop.h` and `csrc/core/linop.cpp` with
> the `LinOp` base class and `FFTLinOp` using `torch::fft::fftn`. Add a
> basic adjoint consistency test in `tests/cpp/`. Refer to AGENT.md for
> the API design."

The agent will read AGENT.md, find the resolved design decisions, and
implement accordingly.

---

## 9. References

- [PyTorch C++ Frontend](https://pytorch.org/cppdocs/)
- [indigo](https://mbdriscoll.github.io/indigo/) — Python/MATLAB embedded DSL
  for linear operators (inspiration for dual embedding approach)
- [pylops](https://pylops.readthedocs.io/) / [pyproximal](https://pyproximal.readthedocs.io/)
- [pyxu](https://pyxu-org.github.io/)
- [scico](https://scico.readthedocs.io/)
- [regpy](https://github.com/regpy/regpy)
- [deepinverse](https://deepinv.github.io/)
- [BART](https://mrirecon.github.io/bart/)
- [riesling](https://github.com/spinicist/riesling)
- [SigPy](https://sigpy.readthedocs.io/)
- [MIRT](https://github.com/JeffFessler/mirt) / [MIRTorch](https://github.com/guanhuaw/MIRTorch)
- [mri-nufft](https://mind-inria.github.io/mri-nufft/)
- [Gadgetron](https://github.com/gadgetron/gadgetron) / [ISMRMRD](https://ismrmrd.github.io/)
- [MRPro](https://github.com/PTB-MR/mrpro)
- [merlinth](https://github.com/midas-tum/merlin) / [deepinpy](https://github.com/utcsilab/deepinpy)

---

## 10. Development Roadmap

Implementation proceeds in four phases, ordered so that each phase builds on
the previous one. Non-MR-related foundations come first so the core operator
algebra and solver infrastructure can be validated independently of
domain-specific encodings.

### Phase 1 — Basic Linear Operators & Solvers (non-MR)

Build the core `LinOp`, `ProxOp`, and `Solver` abstractions and the simplest
operators/solvers that do not require MRI-specific transforms (no FFT, NUFFT,
Sense, Wavelet at this stage).

| Component | Type | Priority |
|-----------|------|----------|
| `LinOp` base class | C++ core | P0 |
| `Identity` | LinOp | P0 |
| `Zero` | LinOp | P0 |
| `Diagonal` / `Scaling` | LinOp | P0 |
| `Finite Differences` | LinOp | P1 |
| `VStack`, `HStack`, `Block` | LinOp | P1 |
| `Subsampling` / `Masking` | LinOp | P0 |
| `Reshape` / `Transpose` | LinOp | P1 |
| Operator algebra (`compose`, `add`, `scale`, `adjoint`) | LinOp infrastructure | P0 |
| `ProxOp` base class | C++ core | P0 |
| `L1` (soft threshold) | ProxOp | P0 |
| `L2` (Tikhonov) | ProxOp | P0 |
| `Indicator` (projection onto convex sets) | ProxOp | P1 |
| `Solver` base class | C++ core | P0 |
| `CG` (Conjugate Gradient) | Solver | P0 |
| `FISTA` | Solver | P0 |
| `PGD` / `ISTA` | Solver | P0 |
| `ADMM` | Solver | P0 |
| `Primal-Dual` (Chambolle–Pock) | Solver | P1 |
| `Power Iteration` (Lipschitz estimation) | Solver utility | P0 |
| Python bindings for all above | pybind11 | P0 |
| MATLAB bindings for all above | MEX | P0 |
| Adjoint consistency tests for every LinOp | Tests | P0 |
| Convergence tests for every Solver | Tests | P0 |

> **Goal**: After Phase 1, users can solve generic linear inverse problems
> (e.g., deblurring, inpainting with simple masks) from both Python and MATLAB,
> with the entire solver loop executing in C++ (see Section 3.4).

### Phase 2 — Nonlinear Operators & Solvers (non-MR)

Extend the framework with nonlinear operator support and the IRGNM meta-solver,
still without MRI-specific encodings.

| Component | Type | Priority |
|-----------|------|----------|
| `NonLinOp` base class (with `.jacobian(x)`) | C++ core | P0 |
| `IRGNM` (iteratively regularized Gauss–Newton method) | Meta-solver | P0 |
| Python bindings | pybind11 | P0 |
| MATLAB bindings | MEX | P0 |
| Convergence tests (synthetic nonlinear problems) | Tests | P0 |

> **Goal**: After Phase 2, users can solve nonlinear inverse problems where the
> forward model is nonlinear, using IRGNM with any Phase 1 inner solver.

### Phase 3 — MRI-Specific Operators & Applications

Add MRI-domain operators, proximal operators, calibration tools, the decorator
system, and ISMRMRD I/O.

| Component | Type | Priority |
|-----------|------|----------|
| `FFT` / `iFFT` | LinOp | P0 |
| `NUFFT` (type 1, 2, 3) | LinOp | P0 |
| `Sense` (multi-coil) | LinOp | P0 |
| `Wavelet` | LinOp | P0 |
| `L1 Wavelet` | ProxOp | P0 |
| `Total Variation` (TV) | ProxOp | P0 |
| `Locally Low Rank` (LLR) | ProxOp | P1 |
| `Nuclear Norm` (SVT) | ProxOp | P1 |
| `Dictionary Learning` | ProxOp | P2 |
| Decorator system: `with_sens`, `with_offres`, `with_motion` | LinOp decorators | P0 |
| `ESPIRiT` (coil sensitivity estimation) | App | P0 |
| `GCC` (geometric coil compression) | App | P0 |
| `Whitening` (noise decorrelation) | App | P0 |
| `ROVir` (virtual coils) | App | P1 |
| `NLINV` (joint image + coil estimation) | App | P1 |
| `GRAPPA` / `SPIRiT` | App | P1 |
| ISMRMRD I/O | I/O | P0 |
| Python bindings for all above | pybind11 | P0 |
| MATLAB bindings for all above | MEX | P0 |
| Per-operator adjoint consistency tests | Tests | P0 |
| End-to-end reconstruction tests (Cartesian + non-Cartesian) | Tests | P0 |

> **Goal**: After Phase 3, users can perform complete MRI reconstructions
> (parallel imaging, compressed sensing, non-Cartesian) from both Python and
> MATLAB.

### Phase 4 — Deep Learning Models & Integration

Add deep learning reconstruction architectures and integrate with training
and data loading ecosystems (Lightning / DL Toolbox, TorchIO / MONAI).

| Component | Type | Priority |
|-----------|------|----------|
| `PnP` (Plug-and-Play) | Model | P1 |
| `Unrolled PGD` / `ADMM` / `HQS` | Model | P1 |
| `DnCNN` / `UNet` (learned denoisers) | Model component | P1 |
| `Score-based` / `Diffusion` | Model | P2 |
| `Deep Equilibrium` (DEQ) | Model | P2 |
| PyTorch Lightning integration (Python) | Training integration | P1 |
| Deep Learning Toolbox integration (MATLAB) | Training integration | P1 |
| TorchIO integration (Python) | Data pipeline | P1 |
| MONAI integration (Python) | Data pipeline / utilities | P1 |
| MATLAB data pipeline (`imageDatastore` + Medical Imaging Toolbox) | Data pipeline | P1 |
| Autograd registration for all LinOps (`torch::autograd::Function`) | Infrastructure | P1 |
| Training + inference tests | Tests | P1 |

> **Goal**: After Phase 4, users can train and deploy learned MRI
> reconstruction models, using Lightning/TorchIO/MONAI in Python and the
> Deep Learning Toolbox in MATLAB.

---

## 11. Development Workflow

Every item in the roadmap follows the same five-step cycle, regardless of
phase. This ensures that the API is designed before code is written, and that
tests exist before the implementation they validate.

```
┌─────────────┐     ┌──────────────┐     ┌─────────────┐
│ 1. API       │ ──▶ │ 2. Docs       │ ──▶ │ 3. Tests     │
│    Design    │     │    Update     │     │    (failing) │
└─────────────┘     └──────────────┘     └──────┬──────┘
                                                 │
                    ┌──────────────┐     ┌───────▼──────┐
                    │ 5. Example   │ ◀── │ 4. Implement │
                    │    (runnable)│     │    (tests    │
                    └──────────────┘     │     pass)    │
                                         └──────────────┘
```

1. **API Design** — Define the public C++ interface and Python/MATLAB
   signatures. Record decisions in AGENT.md (Section 4 / Section 7).
2. **Update Docs** — Update AGENT.md and any user-facing documentation to
   describe the new component before it exists.
3. **Write Tests** — Write failing tests that specify the expected behavior
   (adjoint consistency for LinOps, convergence for solvers, correctness for
   apps). Tests go in `tests/cpp/`, `tests/python/`, `tests/matlab/`.
4. **Implement** — Write the C++ core, then Python bindings, then MATLAB
   bindings. Run tests until they pass.
5. **Write Example** — Add a minimal runnable example demonstrating the new
   component (e.g., a Jupyter notebook or MATLAB live script).
