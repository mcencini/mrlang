# MINPACK

<https://netlib.org/minpack/>, by B. S. Garbow, K. E. Hillstrom and J. J. More,
Argonne National Laboratory, 1980; the terms are in `LICENSE`.  This product
includes software developed by the University of Chicago, as Operator of
Argonne National Laboratory.

`src/mrlang/_hybrid.py` is `hybrj` (Powell's hybrid method for a system of
equations whose derivatives are given) with its `dogleg`, `qrfac` and `enorm`,
written out in Python from the FORTRAN that SciPy 1.11.4 ships in
`scipy/optimize/minpack/`, with the settings of
`scipy.optimize.root(method="hybr", jac=True)`.

| Here | In MINPACK |
| --- | --- |
| `hybrid_root` | `hybrj.f`: the trust region, its growth and shrinking, the five ways the search ends |
| `_dogleg` | `dogleg.f` |
| `_factor` | `qrfac.f` without pivoting, and the product of Q transposed with the values that `hybrj` forms after it |

Changed: `hybrj` updates the factors Q and R after each step (`r1updt.f`,
`r1mpyq.f`); here the matrix is given the same rank-one update and factored
again.  On Rosenbrock's, Powell's badly scaled and a three-equation problem it
evaluates the function at the same points as SciPy does, to nine digits
(`src/tests/test_trains.py`).

It is what the Busse trains of `mrlang.trains` fall back on when damped Newton
steps stall, as BlochSim's fall back on SciPy's.
