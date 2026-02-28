# MRLang

A domain-specific language for MRI reconstruction, embedded in Python and MATLAB.

Built on the **PyTorch C++ frontend (libtorch)**.

> **Status**: Early design phase — see [AGENT.md](AGENT.md) for the full design
> document, development roadmap (Section 10), and open questions (Section 7).

## Installation

**Prerequisites:** Install [PyTorch](https://pytorch.org/get-started/locally/) first, choosing the variant appropriate for your system (CPU-only, CUDA, ROCm, etc.):

```bash
# Example: CPU-only
pip install torch --index-url https://download.pytorch.org/whl/cpu

# Example: CUDA 12.1
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

Then install mrlang (build isolation must be disabled so CMake can find the
pre-installed libtorch):

```bash
pip install "scikit-build-core>=0.10" "pybind11>=2.12"
pip install --no-build-isolation mrlang
```

For development:

```bash
pip install "scikit-build-core>=0.10" "pybind11>=2.12"
pip install --no-build-isolation -e ".[dev]"
```
