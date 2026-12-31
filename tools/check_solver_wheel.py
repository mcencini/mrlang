"""Check installed CPU solvers, precision or access guards without a compiler.

Run with python -I tools/check_solver_wheel.py from a matching source tree.
The test files come from that tree. Only wheel code and its own native
libraries may provide mrlang. Requires pytest, PyTorch and SciPy.
"""

import os
import sys
import tempfile
from importlib.metadata import distribution
from pathlib import Path

SUITES = (
    "solver_delivery",
    "solver_execution",
    "least_squares",
    "least_squares_choice",
    "least_squares_grad",
    "gmres",
    "gmres_grad",
    "gmres_parameters",
    "periodic_poisson",
    "screened_poisson",
    "field_split",
    "recycled_cg",
    "many_solve",
    "problem_packed",
    "rectangular_mri",
    "square_mri",
    "solve_policy",
    "solve_plan",
    "solve_cost",
    "root_response",
)


PRECISION = (
    "subspace_precision",
    "precision_policy",
    "compiled_compact",
    "precision_program",
    "precision_defaults",
    "tiled_mix",
    "operator_precision",
    "jacobian_precision",
    "precision_solve",
    "precision_cancellation",
    "solve_accuracy",
    "tune_dictionary",
    "dictionary_storage",
    "compact_dictionary",
    "refined_dictionary",
    "dictionary_calibration",
)


def check():
    if sys.argv[1:] not in ([], ["--precision"], ["--access"]):
        sys.exit("Use --precision, --access or no flag for solvers")
    precision = "--precision" in sys.argv
    access = "--access" in sys.argv
    suites = ("epg_profile",) if access else PRECISION if precision else SUITES
    if not sys.flags.isolated or not __debug__:
        sys.exit("Run python -I without -O")
    for key in list(os.environ):
        if key.startswith("MRLANG_"):
            del os.environ[key]
    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        MRLANG_JIT="0",
        MRLANG_WISDOM="0",
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        PYTEST_ADDOPTS="",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    tests = Path(__file__).resolve().parents[1] / "src/tests"
    dist = distribution("mrlang")
    package = Path(dist.locate_file("mrlang")).resolve()
    files = {str(f) for f in dist.files or ()}
    if "mrlang/__init__.py" not in files:
        sys.exit("Install a wheel instead of an editable tree")
    with tempfile.TemporaryDirectory() as work:
        os.environ.update(
            PATH=work, MRLANG_CACHE=work, MRLANG_OPT=str(Path(work) / "missing")
        )
        import mrlang as mr
        import pytest
        from mrlang import _call, _runtime

        if (
            Path(mr.__file__).resolve().parent != package
            or package == tests.parent / "mrlang"
        ):
            sys.exit("mrlang was not imported from the installed wheel")
        if _runtime.jit_enabled() or _runtime._KERNEL_DIR != package / "_kernels":
            sys.exit("Expected the wheel's own AOT configuration")
        native = _call.extension()
        if native is None:
            sys.exit("Native call extension missing")
        lib = _runtime.solver_library("cpu")
        if lib is None:
            sys.exit("Native CPU solver library missing")
        for path in (native.__file__, lib._name):
            relative = Path(path).resolve().relative_to(package.parent)
            if not {relative.as_posix(), relative.as_posix() + ".xz"} & files:
                sys.exit(f"Unpackaged solver library {path}")
        for fn in ("gmres", "least_squares", "least_squares_cg"):
            getattr(lib, "mrlang_cpu_" + fn)
        print(f"mrlang {dist.version} from {package}, {mr.cpu_level()}")
        args = [
            "-q",
            "--tb=short",
            "-p",
            "no:cacheprovider",
            "--confcutdir",
            str(tests),
        ]

        if access:
            # Exercise the installed native packer, alias checks and CPU
            # profile guards without requiring every simulation variant.
            args.extend(
                [
                    "-k",
                    "checked_tensors_reach_generated_entry or "
                    "profile_derivative_rejects or profile_averaging_rejects or "
                    "repeat_buffers_refused or reverse_profile or "
                    "concurrent_profile_calls",
                ]
            )
        if precision:
            # Developer-only compiler lowering tests run outside the wheel.
            args.extend(
                [
                    "-k",
                    "not test_selected_form_lowers_with_original_arithmetic "
                    "and not test_block_mlir",
                ]
            )

        class Coverage:
            def __init__(self):
                self.skipped = []

            def pytest_runtest_logreport(self, report):
                if report.skipped:
                    self.skipped.append(report.nodeid)

        coverage = Coverage()
        code = pytest.main(
            args + [str(tests / f"test_{s}.py") for s in suites], plugins=[coverage]
        )
        if code:
            sys.exit(code)
        if coverage.skipped:
            sys.exit(f"CPU checks skipped {coverage.skipped}")
        if _runtime.jit_compile_count() or _runtime.jit_enabled():
            sys.exit("Unexpected dynamic compilation")
        print(
            "Installed CPU",
            "access" if access else "precision" if precision else "solvers",
            "passed with zero JIT compilations",
        )


if __name__ == "__main__":
    check()
