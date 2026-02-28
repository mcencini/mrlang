# MATLAB Bindings — MEX Wrappers (Planned)

The MATLAB interface will be thin MEX wrappers around the same C++ core
(`csrc/`) used by the Python bindings.  Each MATLAB class will hold a handle
to a C++ `shared_ptr` and delegate all computation to C++.

**Architecture** (from AGENT.md § 3.4):

```
MATLAB                        C++ core
─────────────                  ──────────────────────
E = mrlang.NUFFT(...)     →   create C++ NufftOp
sol = mrlang.CG(E, ...)  →   create C++ CG solver
x = sol.run(kspace)       →   ENTIRE solver loop in C++
                               (no return to MATLAB until done)
return x to MATLAB        ←   result tensor
```

The MEX binding layer (`csrc/matlab/`) will use libtorch + MEX API to
convert MATLAB arrays ↔ `torch::Tensor` (similar to the
[indigo](https://mbdriscoll.github.io/indigo/) approach).

**Status**: Not yet implemented.  The C++ core is ready; MEX wrappers are
the next step for MATLAB support.
