# MRLang

A domain-specific language for MRI reconstruction, embedded in Python.

Research use only. MRLang is not a medical device.

Kernels are compiled ahead of time with MLIR; see [src/README.md](src/README.md).

The first design document, with the goals of the language, is [AGENT.md](AGENT.md).

## Installation

There is no release yet. The `wheels` workflow builds a wheel per platform
(Linux x86-64 and ARM64, macOS on Apple silicon, Windows x86-64); download the
one for your machine and `pip install` it. PyTorch is the only dependency and
no compiler is needed. NVIDIA cards are supported on Linux x86-64 so far.
See [docs/design/packaging.md](docs/design/packaging.md).
