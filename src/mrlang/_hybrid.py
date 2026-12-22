"""Roots of a few equations in as many unknowns, by Powell's hybrid method.

MINPACK's ``hybrj`` (Garbow, Hillstrom, More; Argonne National Laboratory,
1980) with its ``dogleg``, ``qrfac`` and ``enorm``, written out from the
FORTRAN that SciPy ships (scipy/optimize/minpack/hybrj.f, dogleg.f, qrfac.f of
SciPy 1.11.4), with the settings of ``scipy.optimize.root(method="hybr",
jac=True)``.  It is what BlochSim's Busse trains fall back on, and mrlang does
not depend on SciPy.

One thing is done another way.  ``hybrj`` keeps the factors Q and R of its
matrix and updates them after every step (``r1updt``, ``r1mpyq``); here the
matrix itself is kept, given the same rank-one update, and factored again.
It is the same matrix, so the steps are the same up to rounding, and for the
two or three unknowns this is meant for the factoring costs nothing.

Plain Python on lists: the function is called a few tens of times and each
call is a simulation, so there is nothing here to make faster.
"""

from __future__ import annotations

__all__ = ["hybrid_root"]

import math
import sys

EPS = sys.float_info.epsilon


def _norm(values) -> float:
    return math.hypot(*values)


def _factor(matrix, vector):
    """R of ``matrix = Q R`` by Householder reflections, and ``Q^T vector``."""
    n = len(vector)
    a = [row[:] for row in matrix]
    qtf = list(vector)
    diagonal = [0.0] * n
    for j in range(n):
        ajnorm = _norm([a[i][j] for i in range(j, n)])
        if ajnorm != 0.0:
            if a[j][j] < 0.0:
                ajnorm = -ajnorm
            for i in range(j, n):
                a[i][j] /= ajnorm
            a[j][j] += 1.0
            for k in range(j + 1, n):
                temp = sum(a[i][j] * a[i][k] for i in range(j, n)) / a[j][j]
                for i in range(j, n):
                    a[i][k] -= temp * a[i][j]
            temp = -sum(a[i][j] * qtf[i] for i in range(j, n)) / a[j][j]
            for i in range(j, n):
                qtf[i] += a[i][j] * temp
        diagonal[j] = -ajnorm
    r = [[0.0] * n for _ in range(n)]
    for j in range(n):
        r[j][j] = diagonal[j]
        for i in range(j):
            r[i][j] = a[i][j]
    return r, qtf


def _dogleg(r, diag, qtb, delta):
    """The step within ``delta`` between the Gauss-Newton and the gradient one."""
    n = len(qtb)
    x = [0.0] * n
    for j in reversed(range(n)):
        total = sum(r[j][i] * x[i] for i in range(j + 1, n))
        temp = r[j][j]
        if temp == 0.0:
            temp = EPS * max(abs(r[i][j]) for i in range(j + 1))
            if temp == 0.0:
                temp = EPS
        x[j] = (qtb[j] - total) / temp
    qnorm = _norm([d * v for d, v in zip(diag, x, strict=False)])
    if qnorm <= delta:
        return x
    wa1 = [sum(r[j][i] * qtb[j] for j in range(i + 1)) / diag[i] for i in range(n)]
    gnorm = _norm(wa1)
    sgnorm = 0.0
    alpha = delta / qnorm
    if gnorm != 0.0:
        wa1 = [(w / gnorm) / d for w, d in zip(wa1, diag, strict=False)]
        wa2 = [sum(r[j][i] * wa1[i] for i in range(j, n)) for j in range(n)]
        temp = _norm(wa2)
        sgnorm = (gnorm / temp) / temp
        alpha = 0.0
        if sgnorm < delta:
            bnorm = _norm(qtb)
            temp = (bnorm / gnorm) * (bnorm / qnorm) * (sgnorm / delta)
            temp = (
                temp
                - (delta / qnorm) * (sgnorm / delta) ** 2
                + math.sqrt(
                    (temp - (delta / qnorm)) ** 2
                    + (1.0 - (delta / qnorm) ** 2) * (1.0 - (sgnorm / delta) ** 2)
                )
            )
            alpha = ((delta / qnorm) * (1.0 - (sgnorm / delta) ** 2)) / temp
    temp = (1.0 - alpha) * min(sgnorm, delta)
    return [temp * w + alpha * v for w, v in zip(wa1, x, strict=False)]


def hybrid_root(fun, x0, *, tol: float = 1.49012e-8, evaluations=None, factor=100.0):
    """Where ``fun`` vanishes, starting from ``x0``.

    ``fun(x)`` takes a list of n numbers and returns the n values and the n by
    n matrix of their derivatives, ``jacobian[i][j]`` that of value i by
    unknown j.  ``tol`` is the relative size of the trust region the search
    stops at, ``evaluations`` the most calls (100 (n + 1) by default) and
    ``factor`` the first trust region in units of the scaled start.

    Returns the last point as a list, whether or not the search ended at a
    root: like ``scipy.optimize.root(...).x``, it is for the caller to check.
    """
    x = [float(v) for v in x0]
    n = len(x)
    most = 100 * (n + 1) if evaluations is None else int(evaluations)
    fvec, jac = fun(x)
    fvec, jac = list(fvec), [list(row) for row in jac]
    calls = 1
    fnorm = _norm(fvec)
    step = 1
    ncsuc = ncfail = nslow1 = nslow2 = 0
    diag = [1.0] * n
    xnorm = delta = 0.0
    while True:
        # The matrix of derivatives where the search stands.
        jeval = True
        matrix = [row[:] for row in jac]
        acnorm = [_norm([matrix[i][j] for i in range(n)]) for j in range(n)]
        if step == 1:
            diag = [a if a != 0.0 else 1.0 for a in acnorm]
            xnorm = _norm([d * v for d, v in zip(diag, x, strict=False)])
            delta = factor * xnorm
            if delta == 0.0:
                delta = factor
        diag = [max(d, a) for d, a in zip(diag, acnorm, strict=False)]
        while True:
            r, qtf = _factor(matrix, fvec)
            p = [-v for v in _dogleg(r, diag, qtf, delta)]
            trial = [a + b for a, b in zip(x, p, strict=False)]
            pnorm = _norm([d * v for d, v in zip(diag, p, strict=False)])
            if step == 1:
                delta = min(delta, pnorm)
            f1, j1 = fun(trial)
            f1 = list(f1)
            calls += 1
            fnorm1 = _norm(f1)
            actred = 1.0 - (fnorm1 / fnorm) ** 2 if fnorm1 < fnorm else -1.0
            # What the matrix says the values would be after the step.
            told = [qtf[i] + sum(r[i][j] * p[j] for j in range(i, n)) for i in range(n)]
            temp = _norm(told)
            prered = 1.0 - (temp / fnorm) ** 2 if temp < fnorm else 0.0
            ratio = actred / prered if prered > 0.0 else 0.0
            if ratio < 0.1:
                ncsuc = 0
                ncfail += 1
                delta *= 0.5
            else:
                ncfail = 0
                ncsuc += 1
                if ratio >= 0.5 or ncsuc > 1:
                    delta = max(delta, pnorm / 0.5)
                if abs(ratio - 1.0) <= 0.1:
                    delta = pnorm / 0.5
            before = fvec
            if ratio >= 1e-4:
                x, fvec, jac = trial, f1, [list(row) for row in j1]
                xnorm = _norm([d * v for d, v in zip(diag, x, strict=False)])
                fnorm = fnorm1
                step += 1
            nslow1 = 0 if actred >= 1e-3 else nslow1 + 1
            if jeval:
                nslow2 += 1
            if actred >= 0.1:
                nslow2 = 0
            if delta <= tol * xnorm or fnorm == 0.0:
                return x
            if (
                calls >= most
                or 0.1 * max(0.1 * delta, pnorm) <= EPS * xnorm
                or nslow2 == 5
                or nslow1 == 10
            ):
                return x
            if ncfail == 2:
                break
            # Broyden's update, which hybrj makes on the factors: the matrix
            # is changed by the least that makes it right about this step.
            for i in range(n):
                miss = f1[i] - before[i] - sum(matrix[i][j] * p[j] for j in range(n))
                for j in range(n):
                    matrix[i][j] += (miss / pnorm) * (
                        diag[j] * (diag[j] * p[j] / pnorm)
                    )
            jeval = False
