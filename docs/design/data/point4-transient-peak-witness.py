"""CPU-only observation model for #412, not an actual CUDA measurement.

Run from a repository checkout. Extract the actual _peak function without
importing the native benchmark or invoking CUDA. Simulate an external
allocation which is freed before the ending driver-memory snapshot.
"""

import ast
import gc
from pathlib import Path
from types import SimpleNamespace

MIB = 1024**2


class Counters:
    def __init__(self):
        self.out = self.native = self.torch_peak = self.actual_peak = 0

    def synchronize(self):
        pass

    def memory_reserved(self):
        return self.out

    def mem_get_info(self):
        return 64 * MIB - self.out - self.native, 64 * MIB

    def memory_allocated(self):
        return self.out

    def reset_peak_memory_stats(self):
        self.torch_peak = self.out
        self.actual_peak = self.out + self.native

    def max_memory_allocated(self):
        return self.torch_peak

    def allocate(self, out, native):
        self.out, self.native = out, native
        self.torch_peak = max(self.torch_peak, self.out)
        self.actual_peak = max(self.actual_peak, self.out + self.native)

    def release_native(self):
        self.native = 0


def simulate(code, native):
    counters = Counters()
    namespace = {
        "gc": gc,
        "torch": SimpleNamespace(cuda=counters),
        "_runtime": SimpleNamespace(_give_back=lambda: counters.allocate(0, 0)),
    }
    exec(code, namespace)

    def run(_):
        counters.allocate(MIB // 2, native)
        counters.release_native()
        return None

    _, measured = namespace["_peak"](run, None, True)
    return measured, counters.actual_peak


def main():
    source = Path(__file__).resolve().parents[3] / "bench/schedule_times.py"
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    function = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_peak"
    )
    code = compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec")
    for scratch in (0, MIB, 8 * MIB):
        observed, actual = simulate(code, scratch)
        print(f"scratch={scratch} reported={observed} simulated_peak={actual}")
        # These assertions characterize the current observation model, not
        # desired behavior or evidence of any real allocation on a GPU.
        assert observed == MIB // 2
        assert actual == MIB // 2 + scratch


if __name__ == "__main__":
    main()
