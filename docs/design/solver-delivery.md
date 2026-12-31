# CPU solver delivery review

The CPU review for #290 covers the [admitted equations](solver-decisions.md),
[finite and converged derivatives](solver-execution.md), the installed
solver checks below and [26 process measurements](solver-peaks.md).
It does not certify a release wheel on another host. The parent still
requests device measurements, including peak memory and communication.

## Installed execution

The [wheel check](../../tools/check_solver_wheel.py) starts in Python
isolated mode. It imports the installed distribution, checks its package
path and native call and solver libraries against wheel metadata, and
requires the compiled least-squares, CG and GMRES symbols. It clears the
MRLang overrides, supplies an empty directory as PATH and cache, points
the compiler to a nonexistent file and turns off JIT. Test sources come
from the matching checkout. Package code and libraries must come from the
installation. A skipped solver check or a JIT compilation fails the run.

Use a separate environment with CPU PyTorch, pytest and SciPy installed.
Build the host libraries as described in [packaging](packaging.md). Use
a fresh output directory and pass directories containing CPU libraries
only. From the repository root in Bash run

```bash
python -m pip install build wheel
out=$(mktemp -d)
python tools/build_wheel.py --target linux-x86_64 --out "$out" "$CPU_LIBRARIES"
python -m pip install --no-deps --force-reinstall "$out"/mrlang-*.whl
python -I tools/check_solver_wheel.py
MRLANG_JIT=0 python -I -c "import runpy; runpy.run_path('tools/check_wheel.py')['check']()"
```

Local evidence uses revision 7037c9fd on a Xeon Platinum 8573C with Python
3.12.14 and PyTorch 2.16.0+cpu. The 262 solver checks passed with zero JIT compilations.
The Linux x86-64-v4 development wheel
bundled CPU modules, the rewriter, line and NUFFT libraries, signal models
and a targeted operator catalog for the solver checks. The first
solver-only build lacked the 3D coil path used by the separate
[CPU wheel smoke check](../../tools/check_wheel.py). Adding the
3D coil and zero-filled convolution forms to the local build exercised
the generated line kernel as well. This single-level
build uses unoptimized solver wrappers. No wheel was published.
The compiler was present on the build machine and unavailable through
the test environment. Portability to other instruction levels and
machines requires their own checks.

## Admission and recovery

The [independent admission test](../../src/tests/test_solver_delivery.py)
generates five complex systems, including one-column, tall, square and
wide blocks with strided data. It varies permission to use a damped normal,
implicit differentiation and eight caps, including exact and one-byte-short
limits. The 160 comparisons use the following independent checks.

1. Derive the vector footprints in both directions. Require the larger
   direction for automatic implicit selection. Exclude direct factors
   under a vector-only cap and exclude normal methods without permission.
2. Compare the entire feasible set with the actual [C++ choice](../../runtime/common/choice.h)
   through its [Python binding](../../runtime/python/choice.h). Check both
   rejection and agreement between the selected method and the public solve.
3. For each admitted solve, compare with the complex128 map
   T = (AᴴA + I)⁻¹Aᴴ. Compare reverse sensitivities with Tᴴ applied to
   the same cotangent. Absolute tolerance is 2e-5 and relative tolerance
   is 3e-5. This checks the selected equations independently of the
   solver's own stopping test.

[Packed solver tests](../../src/tests/test_problem_packed.py) additionally
check original Fourier coordinates, pins, reuse, a single global block
and changes to broadcast weights. Source edits can renew the operator.
An edit that leaves the expanded matrix inconsistent with its compact
source now fails before either can supply a different equation to a
batched solver. This check reads an existing full copy without creating one.

The native solver programs handle the large recurrences. The Python
interface still orchestrates policy and projection for some paths, including
the small GMRES projected solve and the explicit recycled start. The
[solver proofs](verification-acceptance.md) and numerical references cover
different claims. The tests give no universal floating-point convergence
guarantee, and the measurements show several cases where the smallest
planned workspace did not produce the lowest process peak.
