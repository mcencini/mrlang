# Calls from Python into C++

`src/mrlang/_call.py` is the one place where Python calls a planned operator's kernels,
and `runtime/python/call.cpp` the extension under it. New modules use these instead of
passing arrays through `ctypes` one number at a time.

A kernel takes a memref per array: two pointers, an offset, the sizes and the strides,
thirty numbers for `A.N`. Only the addresses of the input and the output change between
calls. So `launch(...)` packs the arguments once per plan, and the object it returns
takes tensors through `METH_FASTCALL`, as pypulseqpp's calls per block do
(`src/cpp/bindings/module.cpp`):

- `run(x, out)` runs the kernels. The caller has made `x` contiguous.
- `attempt(x)` first checks that `x` can be read as it is and that no derivative is
  asked for. It answers `None` otherwise, and `_apply.apply` goes the long way.

What stays as it was: kernels are loaded when first needed, for the processor's
instruction level; the interpreter lock is released while a kernel runs; the memory
planner is asked in every application whether an operator still runs whole. The generated
line kernels on a card, which may hand over to the plain kernel, and native operators
such as the NUFFT keep the path through Python. Solvers, which make one call per solve,
still use `ctypes`.

The extension uses the stable ABI of CPython 3.10, where `METH_FASTCALL` joined it. One
build per platform serves every later version. It is not linked to PyTorch, whose
tensors it asks by method name. Free-threaded Python has no stable ABI: there, and where
the module is not built, `_call.Launch` does the same through `ctypes`. The tests hold
the two against each other.

## Cost

`src/tests/bench_calls.py`: 8 x 8 images, one CPU thread, so that next to nothing is
arithmetic. Best of three runs of each version, in turn, in microseconds.

| | before | now |
| --- | --- | --- |
| `x * x` in PyTorch | 0.7 | 1.2 |
| `Diagonal(x)` | 16.4 | 4.2 |
| `Sense.N(x)` | 28.2 | 7.4 |
| `Sense.N(x)`, recorded for a gradient | 25.0 | 12.2 |
| `cg`, 1 iteration | 124.7 | 66.7 |
| `fista` with an L1 norm, 1 iteration | 164.4 | 111.5 |
| `admm` with total variation, 1 iteration | 446.3 | 195.2 |

The solvers gained from planning less: the packed arguments, what the memory planner
asks about an operator, and the transform of a prior are kept between solves.
