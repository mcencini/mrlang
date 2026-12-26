"""A trial: bench/plane_in_cache/generated.py with the rule for flat images alike along
the readout, whose compiler part (rewrite_cpu) is not built for this machine yet."""
import runpy, sys
from mrlang._rewrite import _plain
import mrlang._layout as L
from mrlang._linop import FFT, Coils
planes = L.planes
def with_series(factors, alike):
    found = planes(factors, alike)
    F = factors[-2]
    if found is None and type(F) is FFT and F.axes == (2, 3) and type(factors[-1]) is Coils:
        between = factors[2:-2]
        if all(alike(_plain(f)[0]) for f in between):
            return 2, factors[-1], F, None, between
    return found
L.planes = with_series
sys.argv = ["bench/plane_in_cache/generated.py", *sys.argv[1:]]
runpy.run_path(sys.argv[0], run_name="__main__")
