"""Voxelwise signal models written elsewhere, and fitting.

``SignalModel`` takes a model from BlochSim or written in PyTorch and makes it
a ``NonlinearOperator`` like the compiled ones (``mr.FSE``, ``mr.MRF``).  What
mrlang relies on is that a model is voxel-diagonal: its derivative is one
small matrix per voxel.  Those matrices are computed once per linearization
and applied by a compiled kernel, so that iterations on the linearized problem
do not run the model again and the whole Gauss-Newton operator, encoding
included, fuses.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable

import torch

from . import _native, _stream
from ._algebra import Identity
from ._autograd import Once, tracked
from ._joint import FrameByFrame
from ._linop import Diagonal, LinearOperator, Mix, RealPart
from ._nlop import NonlinearOperator, _Chain, _Linear, as_nonlinear, derivative
from ._precond import Voxelwise, around
from ._sequences import SequenceModel, jacobian_room
from ._solvers import _dot, _fista_solution, _reaches, _run_fista, admm, cg, max_eig
from ._torchop import TorchOp


class SignalModel(NonlinearOperator):
    """A voxelwise signal model: ``x (*spatial, channels) -> (contrasts, *spatial)``.

    ``model`` is a BlochSim ``ModelOperator``, or any callable with the same
    layout (real parameters last on the way in, contrasts last on the way
    out) in which each voxel's output depends on that voxel's parameters only.
    The operator takes any ``spatial`` shape.

    Derivatives use the model's ``jacobian(x)`` or ``A_jvp(x, d)`` and
    ``A_vjp(x, v)`` when it has them, and PyTorch's automatic differentiation
    otherwise.
    """

    ishape = oshape = None  # any spatial shape

    def __init__(self, model: Callable[[torch.Tensor], torch.Tensor]) -> None:
        self.model = model
        self._contrasts: int | None = None

    def _check(self, x: torch.Tensor) -> None:
        pass

    def _frames_first(self, y: torch.Tensor) -> torch.Tensor:
        return torch.movedim(y, -1, 0).to(torch.complex64).contiguous()

    def _evaluate(self, x: torch.Tensor) -> torch.Tensor:
        return self._frames_first(self.model(x))

    def _dense(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The images, and the matrices ``(contrasts, channels, *spatial)``."""
        y = self._evaluate(x)
        if hasattr(self.model, "jacobian"):
            J = self.model.jacobian(x)  # (*spatial, channels, contrasts)
            return y, torch.movedim(J, (-1, -2), (0, 1)).to(torch.complex64)
        columns = []
        for k in range(x.shape[-1]):
            # Every voxel at once along one parameter: voxels do not mix.
            d = torch.zeros_like(x)
            d[..., k] = 1.0
            if hasattr(self.model, "A_jvp"):
                columns.append(self._frames_first(self.model.A_jvp(x, d)))
            else:
                columns.append(
                    self._frames_first(torch.func.jvp(self.model, (x,), (d,))[1])
                )
        return y, torch.stack(columns, 1)

    def _evaluate_and_linearize(self, x: torch.Tensor):
        x = x.detach()
        with torch.no_grad():
            spatial, channels = tuple(x.shape[:-1]), x.shape[-1]
            if self._contrasts is None:
                self._contrasts = self._evaluate(x).shape[0]
            if 8 * self._contrasts * x.numel() > jacobian_room(x.device):
                y = self._evaluate(x)
                return y, self._per_application(x, tuple(y.shape))
            y, J = self._dense(x)
        first = (channels, *spatial)
        # The compiled kernels want the channels first.
        turn = TorchOp(
            lambda d: torch.movedim(d, -1, 0).to(torch.complex64).contiguous(),
            tuple(x.shape),
            first,
            adjoint=lambda v: torch.movedim(v, 0, -1).real.contiguous(),
            name="Channels first",
        )
        return y, Mix(J.contiguous(), first, axis=0) @ RealPart(first, channels) @ turn

    def linearize(self, x: torch.Tensor) -> LinearOperator:
        """The derivative at ``x``, from real parameter updates ``(*spatial,
        channels)`` to ``(contrasts, *spatial)``; its adjoint is ``Re(J^H v)``."""
        return self._evaluate_and_linearize(x)[1]

    def _per_application(self, x: torch.Tensor, oshape: tuple) -> LinearOperator:
        model, jvp, vjp = self.model, None, None
        if hasattr(model, "A_jvp") and hasattr(model, "A_vjp"):

            def jvp(x, d):
                return self._frames_first(model.A_jvp(x, d))

            def vjp(x, v):
                return model.A_vjp(x, torch.movedim(v, 0, -1)).real.to(x.dtype)

        return derivative(
            self._evaluate, x, tuple(x.shape), oshape, jvp, vjp, repr(self)
        )

    def _describe(self, device: str) -> list[str]:
        return [f"{self!r}  [the model's own code, not compiled by mrlang]"]

    def __repr__(self) -> str:
        name = getattr(self.model, "__name__", type(self.model).__name__)
        return f"SignalModel({name})"


def _series(F: NonlinearOperator, y: torch.Tensor, x0: torch.Tensor):
    """The axes that ``y`` and ``x0`` have in front of what ``F`` takes and gives
    (slices, repetitions), or None for a fit of its own.  Data and unknowns that
    do not belong together are refused: what runs inside reads arrays by their
    size, and would fit the wrong voxels."""
    given, wanted = (tuple(y.shape), tuple(x0.shape)), (F.oshape, F.ishape)
    leads = []
    for shape, own in zip(given, wanted, strict=True):
        if own is None:  # a model that takes voxels of any shape
            leads.append(())
            continue
        extra = len(shape) - len(own)
        if extra < 0 or shape[extra:] != tuple(own):
            leads.append(None)
        else:
            leads.append(shape[:extra])
    free = isinstance(F, SignalModel) and given[0][1:] != given[1][:-1]
    if None in leads or leads[0] != leads[1] or free:
        raise ValueError(
            f"{F!r}: data of {given[0]} and unknowns of {given[1]} do not belong "
            "together; a series of fits has the same axes in front of both"
        )
    return leads[0] or None


def _each_fit(solve: Callable, lead, y, *starts) -> torch.Tensor:
    """``solve(y, *starts)`` of every fit of a series, one after another."""
    n = len(lead)
    flat = [None if v is None else v.flatten(0, n - 1) for v in (y, *starts)]
    items = range(flat[0].shape[0])
    out = [solve(*(None if v is None else v[i] for v in flat)) for i in items]
    return torch.stack(out).unflatten(0, lead)


def gauss_newton(
    F: NonlinearOperator,
    *data: torch.Tensor,
    iters: int = 10,
    cg_iters: int = 10,
    lam: float | torch.Tensor = 0.0,
    damping: float = 1e-2,
    callback: Callable | None = None,
    precond=None,
) -> torch.Tensor:
    """``gauss_newton(F, y, x0)``: solve ``min_x ||F(x) - y||^2 + lam ||x - x0||^2``
    by regularised Gauss-Newton.

    ``F`` is any nonlinear operator, typically ``E @ M`` with an encoding
    ``E`` and a signal model ``M``.  Then each step solves ``(J^H E^H E J +
    lam) d = J^H E^H (y - E M(x)) - lam (x - x0)`` by conjugate gradients, in
    the image domain: ``E^H y`` is computed once and ``E.N`` (for a NUFFT, the
    gridding-free kernel) is reused by every step.  With a compiled model the
    operator on the left is one fused kernel.

    Steps are damped (Levenberg-Marquardt): a step that would raise the misfit
    is not taken, and the next one is shorter.  ``damping`` is the first
    damping relative to the size of the operator; 0 takes every step in full.

    ``precond=mr.Circulant(E)`` preconditions these solves.  It is joined
    anew to every ``J``, a small matrix per voxel, and saves most where it
    matters most, near the solution with little damping: three to four times
    fewer steps for the same accuracy on radial fingerprinting data.  A model
    that gives products but no matrices is solved without it.

    ``y`` and ``x0`` may both have the same axes in front of what ``F`` gives and
    takes (slices, repetitions): every one is a fit of its own.

    ``gauss_newton(M, E, y, x0)`` is the same as ``gauss_newton(E @ M, y, x0)``.

    The solution is differentiable by ``y``, ``x0``, a tensor ``lam`` and what
    ``F`` is made of (known maps, a basis, sampling weights), in both of
    PyTorch's modes, without recording the iterations: the solution's own
    equation is differentiated, which takes one more linear solve on the same
    operator (``cg_iters`` steps of it, at least 30).  This assumes a converged
    solution, and leaves out the curvature of ``F``, which weighs in with the
    misfit that remains.
    """
    if len(data) == 3:
        E, y, x0 = data
        F = E @ F
    else:
        y, x0 = data
    settings = (iters, cg_iters, damping, callback, precond)
    lead = _series(F, y, x0)
    if lead is not None:
        if callback is not None:
            raise ValueError("callback follows one fit: call it for each of the series")

        def solve(y, x0):
            return _fitted(y, x0, torch.as_tensor(lam), F, settings)

        return _each_fit(solve, lead, y, x0)
    return _fitted(y, x0, torch.as_tensor(lam), F, settings)


def _fitted(y, x0, lam, F, settings) -> torch.Tensor:
    if not _asks(F):
        return _GaussNewton.apply(y, x0, lam, F, settings, None)
    with torch.no_grad():
        x = _GaussNewton.apply(y, x0, lam, F, settings, None)
    return _GaussNewton.apply(_data_for(F, y, x), x0, lam, F, settings, x)


def _data_for(F: NonlinearOperator, y: torch.Tensor, x: torch.Tensor):
    """``y``, with the gradients of what ``F`` is made of: a change of the signal
    ``F(x)`` is one of the data the other way.  ``x`` is the solution, or the
    point a last step starts from."""
    s = F(x.detach())
    return y + (s.detach() - s)


def _data_around(F: NonlinearOperator, y: torch.Tensor, x: torch.Tensor):
    """``_data_for`` a step that records its products with a linear operator that is
    last in ``F``: that one is given zeros here, whose image no change of the
    operator moves, and only the model before it is left."""
    if not (isinstance(F, _Chain) and isinstance(F.stages[-1], _Linear)):
        return _data_for(F, y, x)
    s = x.detach()
    for stage in F.stages[:-1]:
        s = stage(s)
    return y - F.stages[-1].op(s - s.detach())


def _asks(F: NonlinearOperator) -> bool:
    return torch.is_grad_enabled() and F._learned()


class _GaussNewton(Once):
    """``0 = J^H (F(x) - y) + lam (x - x0)`` at the solution, so ``(J^H J +
    lam) dx = J^H dy + lam dx0 - dlam (x - x0)``."""

    @staticmethod
    def forward(ctx, y, x0, lam, F, settings, found):
        if found is None:
            x = _gauss_newton(F, y.detach(), x0.detach(), float(lam), *settings)
        else:
            x = found.clone()
        ctx.F, ctx.lam, ctx.J = F, float(lam), None
        ctx.iters, ctx.precond = max(30, settings[1]), settings[4]
        ctx.real = not y.is_complex(), not x0.is_complex()
        ctx.save_for_backward(x, x0)
        ctx.save_for_forward(x, x0)
        return x

    @staticmethod
    def _solve(ctx, rhs):
        x = ctx.saved_tensors[0].detach()
        _GaussNewton._linearize(ctx, x)
        system = {"lam": ctx.lam, "iters": ctx.iters}
        if ctx.precond is not None:
            system["precond"] = around(ctx.precond, ctx.held, ctx.lam)
        return cg(ctx.held.N, rhs, **system).to(x.dtype)

    @staticmethod
    def _linearize(ctx, x):
        """``ctx.J``, which is applied once, and ``ctx.held``, of which a solve
        applies the normal operator."""
        if ctx.J is not None:
            return
        F = ctx.F
        nothing = torch.zeros((), dtype=torch.complex64, device=x.device)
        if _Reduced.serves(F, nothing):
            zero = nothing.expand(F.rows, math.prod(F.shape))
            ctx.held = _Reduced(F, zero).linearize(x)
            ctx.J = F._per_application(x.to(torch.complex64))
        else:
            ctx.J = ctx.held = F.linearize(x)

    @staticmethod
    def jvp(ctx, dy, dx0, dlam, *_):
        x, x0 = (t.detach() for t in ctx.saved_tensors)
        rhs = torch.zeros_like(x)
        if dy is not None:
            _GaussNewton._linearize(ctx, x)
            rhs = rhs + ctx.J.H(dy).to(x.dtype)
        if dx0 is not None:
            rhs = rhs + ctx.lam * dx0
        if dlam is not None:
            rhs = rhs - dlam.to(x.device) * (x - x0)
        return _GaussNewton._solve(ctx, rhs)

    @staticmethod
    def backward(ctx, grad):
        x, x0 = ctx.saved_tensors
        w = _GaussNewton._solve(ctx, grad)
        gy = gx = gl = None
        if ctx.needs_input_grad[0]:
            gy = ctx.J(w)
            gy = gy.real if ctx.real[0] and gy.is_complex() else gy
        if ctx.needs_input_grad[1]:
            gx = ctx.lam * w
            gx = gx.real if ctx.real[1] and gx.is_complex() else gx
        if ctx.needs_input_grad[2]:
            gl = -_dot(w, x - x0).to("cpu")
        return gy, gx, gl, None, None, None


class _Reduced(NonlinearOperator):
    """``M(x) - y`` in a few numbers per voxel, for fits without an encoding.

    Of each voxel's products ``[J, M(x) - y]^H [J, M(x) - y]``, which the kernel
    adds up while it simulates, only the triangular factor is kept: one row more
    than the parameters, and every product a fit is made of, ``J^H J``, ``J^H r``
    and ``|r|``.  Models without such a kernel get it by a QR factorization of
    ``[J, M(x) - y]``, a slab of voxels at a time.  Kept whole, a Jacobian would
    take most of a fit's memory: 750 MiB for 500 samples of 256 x 256 voxels.
    (BlochSim cuts voxels into chunks the same way, ``_execution.py``.)"""

    def __init__(self, model: SequenceModel, y: torch.Tensor) -> None:
        self.model, self.y = model, y.reshape(model.rows, -1)
        self.ishape, self.sums = model.ishape, model._sums()
        self.oshape = (self.ishape[0] + 1, *self.ishape[1:])

    @staticmethod
    def serves(F: NonlinearOperator, y: torch.Tensor) -> bool:
        return (
            isinstance(F, SequenceModel)
            and F.rows > F.ishape[0] + 1
            and y.dtype.to_complex() == torch.complex64
            and not tracked(y)
        )

    def _evaluate(self, x: torch.Tensor) -> torch.Tensor:
        x, out = x.to(torch.complex64), self._zeros(x, 1)[:, 0]
        if self.sums:
            G = self.model._products(x.flatten(1), self.y, False)
            out[-1] = G[-1, -1].real.sqrt()
            return out.reshape(self.oshape)
        for c in self.model._slabs(x.device):
            r = self.model._simulate(x, False, c)[:, 0]
            r.mul_(x[-1].reshape(-1)[c]).sub_(self.y[:, c])
            out[-1, c] = torch.linalg.vector_norm(r, dim=0).to(out.dtype)
        return out.reshape(self.oshape)

    def _evaluate_and_linearize(self, x: torch.Tensor):
        return self._relinearize(x, None)

    def linearize(self, x: torch.Tensor) -> LinearOperator:
        return self._relinearize(x, None)[1]

    def _relinearize(self, x: torch.Tensor, J: LinearOperator | None):
        x, k = x.detach().to(torch.complex64), self.ishape[0]
        R, amplitude = self._zeros(x, k + 1), x[-1].reshape(-1)
        if self.sums:
            _factor(self.model._products(x.flatten(1), self.y), R)
        for c in () if self.sums else self.model._slabs(x.device):
            A = self.model._simulate(x, True, c)
            r = (A[:, -1] * amplitude[c]).sub_(self.y[:, c])
            _triangle(A, r, R[..., c])
        s, R = R[:, k].reshape(self.oshape), R[:, :k].reshape(k + 1, *self.ishape)
        if J is not None:
            J._factors()[0].weights.copy_(R)
            return s, J
        J = Mix(R.contiguous(), self.ishape, axis=0)
        return s, J @ RealPart(self.ishape, k - 1)

    def _zeros(self, x: torch.Tensor, columns: int) -> torch.Tensor:
        shape = (self.oshape[0], columns, self.y.shape[1])
        return torch.zeros(shape, dtype=torch.complex64, device=x.device)

    def __repr__(self) -> str:
        return f"{self.model!r}, a small matrix per voxel"


def _factor(G: torch.Tensor, R: torch.Tensor) -> None:
    """The same as ``_triangle`` out of the products ``G``, ``(n, n, V)`` with
    ``a <= b`` filled, which it writes over: Cholesky's factorization."""
    count = G.shape[0]
    whole = torch.diagonal(G).real.clone()  # (V, n)
    for i in range(count):
        left = G[i, i].real
        # A column that is nothing but round-off of the others stays zero.  The
        # last one, the misfit, is only measured.
        floor = 1e-6 * whole[:, i] if i < count - 1 else 0.0
        size = torch.where(left > floor, left, 0.0).sqrt()
        R[i, i] = size.to(R.dtype)
        inverse = torch.where(size > 0, size, math.inf).reciprocal()
        for j in range(i + 1, count):
            R[i, j] = G[i, j] * inverse
        for a in range(i + 1, count):
            for b in range(a, count):
                G[a, b] -= R[i, a].conj() * R[i, b]


def _triangle(A: torch.Tensor, r: torch.Tensor, R: torch.Tensor) -> None:
    """The factor of ``[A, r]``, ``(rows, columns, V)`` and ``(rows, V)``, for
    every voxel, by modified Gram-Schmidt; writes over both."""
    count = A.shape[1]
    tiny = torch.finfo(torch.float32).tiny
    for i in range(count):
        size = torch.linalg.vector_norm(A[:, i], dim=0)
        R[i, i] = size.to(R.dtype)
        # A column that is nothing but round-off of the others stays zero.
        q = A[:, i].mul_(torch.where(size > tiny, size, math.inf).reciprocal())
        for j in range(i + 1, count + 1):
            v = A[:, j] if j < count else r
            c = torch.linalg.vecdot(q, v, dim=0)
            R[i, j] = c
            v.sub_(q * c)
    R[count, count] = torch.linalg.vector_norm(r, dim=0).to(R.dtype)


class _Problem:
    """``||F(x) - y||^2`` around any ``x``.  With an encoding last in ``F``
    everything stays in the image domain: ``E^H y`` is computed once and
    ``E.N`` serves every step.  Without one the voxels are apart, and stay
    small matrices (``_Reduced``)."""

    def __init__(self, F: NonlinearOperator, y: torch.Tensor) -> None:
        self.F, self.given = F, y
        if hasattr(F, "_within"):  # the data as the operator's own, if smaller
            F, y = F._within(y)
        self.E, self.inner, self.y, self._b = None, F, y, None
        self.framed = None
        if _Reduced.serves(F, y):
            self.inner = _Reduced(F, y)
            self._b = torch.zeros(
                self.inner.oshape, dtype=torch.complex64, device=y.device
            )
            return
        if isinstance(F, _Chain) and isinstance(F.stages[-1], _Linear):
            self.E = F.stages[-1].op
            rest = F.stages[:-1]
            self.inner = rest[0] if len(rest) == 1 else _Chain(rest)
            if FrameByFrame.serves(self.inner, self.E, y) and not tracked(y):
                self.framed = FrameByFrame(self.inner, self.E, y)
        if self.framed is None:
            _ = self.b  # now, where a derivative by the data is recorded

    @property
    def b(self) -> torch.Tensor:
        """The data, or the images ``E^H y`` of them."""
        if self._b is None:
            self._b = self.y if self.E is None else self.E.H(self.y)
        return self._b

    def step(self, x: torch.Tensor, whole: bool = False):
        """``J^H (y - F(x))``, ``J^H J`` and ``J``.  A series with an encoding
        per image is taken an image at a time, and ``J`` is then None, unless
        the ``whole`` of it is asked for."""
        done = None if whole or self.framed is None else self.framed.step(x)
        if done is not None:
            return *done, None
        _, Ns, J = self.at(x)
        return J.H(self.b - Ns), self.normal(J), J

    def at(self, x: torch.Tensor):
        """The signal (or its images), what the encoding's normal operator
        makes of it, and the derivative."""
        s, J = self.inner._approximate(x, None)
        return s, self.E.N(s) if self.E is not None else s, J

    def normal(self, J: LinearOperator) -> LinearOperator:
        return J.N if self.E is None else J.H @ self.E.N @ J


def _native_solver(problem: _Problem, y: torch.Tensor, x0: torch.Tensor) -> bool:
    """Whether the loop runs in C++ (``runtime/solvers.h``): for complex data
    in one precision.  The loops here are for the rest, and to test it."""
    # Images of all coils that nobody asked for are not made for this.
    b = y if problem.framed is not None else problem.b
    same = {v.dtype.to_complex() for v in (y, x0, b)} == {b.dtype}
    return same and _native.library(b) is not None


def _gauss_newton(F, y, x0, lam, iters, cg_iters, damping, callback, precond):
    problem = _Problem(F, y)
    b, energy = problem.b, float(_dot(y.detach(), y.detach()))
    if _native_solver(problem, y, x0):
        inner = {"iters": cg_iters, "tol": 0.0}
        with _room(b, x0, 8 + (precond is not None)):
            return _native.gauss_newton(
                *(problem, x0, x0 if lam else None, energy, [lam] * iters),
                *(damping, inner, precond, callback),
            )

    def at(x):
        """Cost, right-hand side and derivative.  The misfit needs no other
        application: ||E s - y||^2 = <s, E^H E s - 2 E^H y> + ||y||^2."""
        s, Ns, J = problem.at(x)
        cost = float(_dot(s, Ns) - 2 * _dot(s, b)) + energy
        rhs = J.H(b - Ns)
        if lam:
            away = x - x0
            rhs.sub_(away, alpha=lam)
            cost += lam * float(_dot(away, away))
        return cost, rhs, J

    x = x0.clone()
    cost, rhs, J = at(x)
    mu = None
    for i in range(iters):
        normal = problem.normal(J)
        if mu is None:  # relative to the size of the operator
            size = float(_dot(rhs, normal(rhs)) / _dot(rhs, rhs).clamp_(min=1e-38))
            mu = damping * size
        M = around(precond, J, lam + mu)
        d = cg(normal, rhs, lam=lam + mu, iters=cg_iters, precond=M)
        new = x + d.to(x.dtype)
        tried = at(new)
        # The misfit is a difference of large numbers: allow for rounding.
        if damping == 0 or tried[0] <= cost + 1e-6 * energy:
            x, (cost, rhs, J) = new, tried
            mu *= 0.2
        else:
            mu *= 10.0
        if callback is not None:
            callback(i, x)
    return x


def _room(b: torch.Tensor, x0: torch.Tensor, vectors: int):
    """The solver's share of the memory: vectors of unknowns, three of images."""
    return _stream.reserve(b, 3 + vectors * x0.numel() / max(1, b.numel()))


PRODUCTS = 10  # with J^H J, for its largest eigenvalue


class IRGNMBlock(torch.nn.Module):
    """One iteratively regularized Gauss-Newton step, a module to loop over or
    to unroll.  (bartorch ``nlop/_irgnm.py``, after BART ``src/iter/italgos.c``.)

    Without ``inner``, BART's ``irgnm``:
    ``x + (J^H J + alpha)^-1 [J^H (y - F(x)) - alpha (x - xref)]``, by
    conjugate gradients.  With ``inner``, its ``irgnm2``: ``xref + u``, where
    ``u = inner(N, b)`` minimizes ``||J u - r||^2 + alpha ||u||^2 + R(u)`` for
    ``r = y - F(x) + J (x - xref)``.  ``inner`` is given ``N = J^H J + alpha``
    and ``b = J^H r``, as mrlang's solvers take them::

        mr.IRGNMBlock(inner=lambda N, b: mr.fista(N, b, prior))

    ``state = block.start(F, y, x0)``, then ``state = block(state)`` as often
    as wanted; ``state.x`` is the iterate.  Step ``k`` uses ``alpha`` decayed
    ``k`` times by ``alpha <- (alpha - alpha_min) / redu + alpha_min``.

    With ``prior`` instead, BART's ``moba``: the weight of the prior falls
    with ``alpha``, and ``u`` minimizes ``1/2 ||J u - r||^2 + alpha (g(xref + u)
    + 1/2 <u, ridge u>)`` by at most ``cg_iters`` steps of ``fista`` from where
    the last step ended, 10 in the first step, 20 in the second, and so on.
    ``ridge`` weights ``alpha`` per unknown (one everywhere by default, 0 where
    the prior alone acts) and broadcasts over them; ``cg_tol`` is relative to
    ``alpha``; ``step`` is that of ``fista`` relative to the longest safe one;
    ``xref`` is zero.  (BART ``src/moba/iter_l1.c``.)

    ``relax=(steps, ratio)`` goes only ``ratio`` of the way in the first
    ``steps`` steps, for a model far from linear at the start.  (BART's
    ``--pusteps`` and ``--ratio``.)

    ``precond``: as for ``gauss_newton``, without ``inner`` or ``prior``.  With
    a ``prior``, ``mr.Voxelwise()``: the steps are then solved by ``admm``, 5
    iterations of 3 products each, in the place of ``fista``, and ``cg_iters``,
    ``cg_tol`` and ``step`` have no part in them.

    ``alpha`` and ``redu`` are parameters, frozen until ``requires_grad_()``.
    A step is differentiable by the data, ``xref`` and the parameters, forward
    and backward, by one more solve; with ``prior`` by the data and the prior's
    own parameters.  The curvature of ``F`` is left out, and
    without it a Gauss-Newton step does not depend on where it starts: no
    gradient reaches ``state.x``, and a learned prior belongs in ``xref``.
    """

    @dataclasses.dataclass(frozen=True)
    class State:
        x: torch.Tensor
        xref: torch.Tensor
        problem: _Problem
        k: int = 0

    def __init__(
        self,
        *,
        alpha: float = 1.0,
        alpha_min: float = 0.0,
        redu: float = 2.0,
        cg_iters: int = 30,
        cg_tol: float = 0.0,
        inner: Callable | None = None,
        prior=None,
        ridge: torch.Tensor | None = None,
        step: float = 0.9,
        relax: tuple[int, float] = (0, 1.0),
        precond=None,
    ) -> None:
        super().__init__()
        self.alpha = torch.nn.Parameter(torch.tensor(float(alpha)), False)
        self.redu = torch.nn.Parameter(torch.tensor(float(redu)), False)
        self.alpha_min = float(alpha_min)
        self.cg_iters, self.cg_tol = int(cg_iters), float(cg_tol)
        if inner is not None and precond is not None:
            raise ValueError("a preconditioner goes to the solver in inner")
        voxelwise = isinstance(precond, Voxelwise)
        if voxelwise and prior is None:
            raise ValueError("mr.Voxelwise goes with a prior")
        if prior is not None and (inner is not None or precond and not voxelwise):
            raise ValueError("with a prior: no inner, and mr.Voxelwise as precond")
        if ridge is not None and prior is None:
            raise ValueError("ridge goes with a prior")
        self.inner, self.precond = inner, precond
        self.prior, self.ridge, self.step = prior, ridge, float(step)
        self.relax = relax

    def start(
        self,
        F: NonlinearOperator,
        y: torch.Tensor,
        x0: torch.Tensor,
        xref: torch.Tensor | None = None,
    ) -> IRGNMBlock.State:
        """``xref``, the centre of the regularization, is zero by default."""
        if xref is not None and self.prior is not None:
            raise ValueError("with a prior the regularization is centred on zero")
        if _series(as_nonlinear(F), y, x0) is not None:
            raise ValueError("a step is of one fit: start each of the series")
        if xref is None:  # one zero for all
            xref = x0.new_zeros(()).expand(x0.shape)
        return self.State(x0, xref, _Problem(as_nonlinear(F), y))

    def weight(self, k: int) -> torch.Tensor:
        alpha = self.alpha
        for _ in range(k):
            alpha = (alpha - self.alpha_min) / self.redu + self.alpha_min
        return alpha

    def forward(self, state: IRGNMBlock.State) -> IRGNMBlock.State:
        x, xref, problem = state.x.detach(), state.xref, state.problem
        if _asks(problem.F):
            problem = _Problem(problem.F, _data_around(problem.F, problem.given, x))
        recorded = self._recorded(problem.y)
        if self.prior is not None and not recorded and self._in_one(state):
            return self._run(state, 1)
        alpha = self.weight(state.k)
        voxelwise = isinstance(self.precond, Voxelwise)
        whole = self.precond is not None and not voxelwise
        if voxelwise and problem.framed is not None:
            problem.framed.voxelwise = True
        gradient, normal, J = problem.step(x, whole)
        # On the device only for a derivative: a number costs no transfer.
        scale = alpha.to(x.device) if alpha.requires_grad else float(alpha)
        if self.prior is not None:
            b = gradient.add_(normal(x))
            if voxelwise:
                new = self._split(b, normal, x, state.k, recorded)
            else:
                new = self._with_prior(b, normal, x, state.k, recorded)
        elif self.inner is None:
            rhs = gradient - scale * (x - xref)
            M = around(self.precond, J, float(alpha.detach()))
            settings = {"iters": self.cg_iters, "tol": self.cg_tol, "precond": M}
            settings["check"] = 1  # as BART: where it stops is part of the answer
            d = cg(normal, rhs, lam=scale, **settings)
            new = x + d.to(x.dtype)
        else:
            damped = normal + float(alpha) * Identity(normal.ishape)
            u = self.inner(damped, gradient + normal(x - xref))
            new = xref + u.to(x.dtype)
        steps, ratio = self.relax
        if state.k < steps:
            new = x + ratio * (new - x)
        return dataclasses.replace(state, x=new, k=state.k + 1)

    def _recorded(self, y: torch.Tensor) -> bool:
        """Whether a step with a prior is differentiated: by the data, with what
        the model is made of in them, or by what the prior is made of."""
        if self.prior is None or not torch.is_grad_enabled():
            return False
        if self.alpha.requires_grad or self.redu.requires_grad:
            raise NotImplementedError(
                "with a prior no gradient reaches alpha and redu: learn the weight "
                "of the prior"
            )
        fixed = Identity((1,))
        return _reaches(fixed, y, [self.prior])

    def _in_one(self, state: IRGNMBlock.State) -> bool:
        """Whether C++ runs the steps.  Those with a solver of one's own are made
        here."""
        problem = state.problem
        if self.inner is not None or isinstance(self.precond, Voxelwise):
            return False
        return _native_solver(problem, problem.y, state.x)

    def _run(self, state: IRGNMBlock.State, steps: int) -> IRGNMBlock.State:
        """The next ``steps`` in C++, without a derivative."""
        x, xref, problem, k = state.x.detach(), state.xref, state.problem, state.k
        settings = {"iters": self.cg_iters, "tol": self.cg_tol}
        settings["check"] = 1  # as BART: where it stops is part of the answer
        shrinks, vectors = None, 7 + (self.precond is not None)
        if self.prior is not None:
            turns = [self._turns(i) for i in range(k, k + steps)]
            ridge = self._ridge(x)
            shrinks = _native.Shrinks(self.prior, turns, ridge, self.step, PRODUCTS)
        images = x if problem.framed is not None else problem.b
        with torch.no_grad(), _room(images, x, vectors):
            x = _native.gauss_newton(
                *(problem, x, None if shrinks else xref, 0.0),
                [float(self.weight(i)) for i in range(k, k + steps)],
                *(0.0, settings, self.precond, None),
                *((max(self.relax[0] - k, 0), self.relax[1]), shrinks),
            )
        return dataclasses.replace(state, x=x, k=k + steps)

    def _turns(self, k: int) -> int:
        """Iterations of fista in step ``k``, as in BART."""
        return min(self.cg_iters, 10 * 2**k)

    def _ridge(self, x: torch.Tensor) -> LinearOperator:
        if self.ridge is None:
            return Identity(x.shape)
        weights = self.ridge.to(x.device, torch.float32).expand(x.shape)
        return Diagonal(weights.contiguous())

    def _split(self, b, normal, x, k: int, recorded: bool) -> torch.Tensor:
        """The step with a prior by ``admm``, each of whose linear solves is
        preconditioned within the voxels.  The system over ``alpha``, as
        solvers take the prior with a weight of one."""
        if not hasattr(normal, "within"):
            raise NotImplementedError(
                "mr.Voxelwise is for volumes with unknown coils and an encoding "
                "per image"
            )
        alpha = float(self.weight(k))
        with torch.set_grad_enabled(recorded):
            M, rho = normal.within(self.precond.rho, alpha)
            how = dict(rho=rho / alpha, precond=M, x0=x, alpha=1.0)
            how |= dict(iters=self.ADMM[0], cg_iters=self.ADMM[1], cg_tol=1e-7)
            system = (1 / alpha) * normal + self._ridge(x)
            return admm(system, b.div_(alpha), self.prior, **how)

    #: Iterations of ``admm`` in a step, and of ``cg`` in each.
    ADMM = 5, 3

    def _with_prior(self, b, normal, x, k: int, recorded: bool) -> torch.Tensor:
        alpha, momentum = float(self.weight(k)), (1.0, 1.0, 4.0)
        with torch.no_grad():
            step = self.step / (alpha + max_eig(normal, b, iters=PRODUCTS))
            steps = [(step, step * alpha)] * self._turns(k)
            damped = normal + alpha * self._ridge(x)
            x0 = x.to(b.dtype)
            new = _run_fista(
                damped,
                b,
                self.prior,
                x0,
                steps,
                self.cg_tol * alpha,
                1,
                momentum,
            )
        if recorded:  # the gradient of what the step minimizes, solved to its end
            turns = max(self._turns(k), self.cg_iters)
            how = self.prior, step, step * alpha, turns, momentum
            new = _fista_solution(new, damped, b, *how)
        return new if x.is_complex() else new.real.contiguous()


def irgnm(
    F: NonlinearOperator,
    y: torch.Tensor,
    x0: torch.Tensor,
    xref: torch.Tensor | None = None,
    *,
    iters: int = 8,
    alpha: float = 1.0,
    alpha_min: float = 0.0,
    redu: float = 2.0,
    cg_iters: int = 30,
    cg_tol: float = 0.0,
    inner: Callable | None = None,
    prior=None,
    ridge: torch.Tensor | None = None,
    step: float = 0.9,
    relax: tuple[int, float] = (0, 1.0),
    precond=None,
) -> torch.Tensor:
    """Solve ``F(x) = y`` by iteratively regularized Gauss-Newton: full steps
    under a Tikhonov weight that starts at ``alpha`` and falls by ``redu`` per
    step towards ``alpha_min``, pulling towards ``xref`` (zero by default).
    The settings are BART's and bartorch's; ``IRGNMBlock`` explains them,
    ``prior``, ``ridge`` and ``step`` (sparse maps, as BART's ``moba``),
    ``relax``, and ``inner``, a solver of one's own.
    ``precond=mr.Circulant(E)`` preconditions the linear solves, as for
    ``gauss_newton``; ``mr.Voxelwise()`` those with a ``prior``.

    A series, the same axes in front of ``y`` and ``x0``, is one fit after another.

    ``gauss_newton`` instead has a fixed weight and refuses steps that make
    the misfit larger, and suits models that start far from the solution.

    Differentiable by ``y``, ``xref`` and what ``F`` is made of through the last
    step alone, on which the solution depends once the steps have converged.  With
    a ``prior`` also by what that is made of, its weight or a network; the gradient
    is one more run of ``cg_iters`` steps of ``fista``, and that of the minimum
    these steps go to.
    """
    block = IRGNMBlock(
        alpha=alpha,
        alpha_min=alpha_min,
        redu=redu,
        cg_iters=cg_iters,
        cg_tol=cg_tol,
        inner=inner,
        prior=prior,
        ridge=ridge,
        step=step,
        relax=relax,
        precond=precond,
    )
    F = as_nonlinear(F)
    lead = _series(F, y, x0)
    if lead is not None:
        settings = dict(iters=iters, alpha=alpha, alpha_min=alpha_min, redu=redu)
        settings |= dict(cg_iters=cg_iters, cg_tol=cg_tol, inner=inner, prior=prior)
        settings |= dict(ridge=ridge, step=step, relax=relax, precond=precond)

        def solve(y, x0, xref):
            return irgnm(F, y, x0, xref, **settings)

        xref = None if xref is None else xref.expand(x0.shape)
        return _each_fit(solve, lead, y, x0, xref)
    state = block.start(F, y, x0, xref)
    learned = _asks(F) and iters > 0
    recorded = torch.is_grad_enabled() and (tracked(y) or tracked(xref)) or learned
    recorded = recorded or block._recorded(y)

    if iters > 0 and block._in_one(state):
        # A derivative is that of the last step, which then runs apart.
        state = block._run(state, iters - recorded)
        return block(state).x if recorded else state.x
    with torch.no_grad():
        for _ in range(iters - 1):
            state = block(state)
    return block(state).x if iters > 0 else x0.clone()


def varpro(
    model: NonlinearOperator,
    images: torch.Tensor,
    x0: torch.Tensor,
    *,
    iters: int = 10,
    lam: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit a signal model to an image series, voxel by voxel, with the complex
    amplitude solved in closed form (variable projection).

    ``images`` is ``(contrasts, *spatial)``.  ``model`` is a compiled sequence
    model, whose amplitude entry in ``x0`` is ignored, or a ``SignalModel``
    predicting the series for unit amplitude (for BlochSim, a
    ``ModelOperator`` with ``amplitude=False``).  A signal is linear in its
    amplitude, so for any parameters the best one per voxel is ``a = <s, y> /
    <s, s>``; only the other parameters are iterated on.

    Each voxel's step is a small system solved directly, with a damping of
    its own that grows when a step does not reduce the misfit (Levenberg and
    Marquardt), so a voxel with a poor start does not disturb the others.
    ``lam`` adds ``lam ||x - x0||^2``, relative to a signal of unit norm.
    Returns the parameters and the amplitude map, differentiable by the
    images and ``x0`` in both of PyTorch's modes as ``gauss_newton`` is, with
    one small solve per voxel.
    """
    compiled = isinstance(model, SequenceModel)
    spatial = images.shape[1:]
    if (x0.shape[1:] if compiled else x0.shape[:-1]) != spatial:
        raise ValueError(
            f"images of {tuple(images.shape)}, contrasts first, and unknowns of "
            f"{tuple(x0.shape)} do not have the same voxels"
        )
    if compiled:
        p0 = x0[:-1].real.reshape(x0.shape[0] - 1, -1)
    else:
        p0 = torch.movedim(x0, -1, 0).reshape(x0.shape[-1], -1)
    y = images.reshape(images.shape[0], -1)
    dense, found = _PerVoxel(model, spatial), None
    if _asks(model):
        with torch.no_grad():
            x, a = found = _Varpro.apply(y, p0, dense, iters, lam, None)
        if compiled:
            at, a = torch.cat([x.to(a.dtype), torch.ones_like(a)[None]]), a[None]
            at = at.reshape(x0.shape)
        else:
            at = torch.movedim(x.reshape(-1, *spatial), 0, -1)
        s = a.reshape(-1) * model(at).reshape(len(y), -1)
        y = y + (s.detach() - s)
    x, a = _Varpro.apply(y, p0, dense, iters, lam, found)
    if compiled:
        out = torch.cat([x.to(torch.complex64), a[None]])
        return out.reshape(x0.shape), a.reshape(spatial)
    return torch.movedim(x.reshape(-1, *spatial), 0, -1), a.reshape(spatial)


class _PerVoxel:
    """A model's signal ``(contrasts, V)`` at unit amplitude and derivatives
    ``(contrasts, parameters, V)``, a chunk of voxels at a time."""

    def __init__(self, model: NonlinearOperator, spatial: tuple[int, ...]) -> None:
        self.model, self.spatial = model, spatial
        self.sums = isinstance(model, SequenceModel) and model._sums()

    def measure(self, y: torch.Tensor, c: slice):
        """A function of ``p`` and the last amplitude, with the best amplitude
        for ``p``, the misfit, and gradient and Gauss-Newton matrix with that
        amplitude eliminated (Kaufman's approximation of the derivative).
        Relative to the size of ``y``, so that misfits compare between voxels;
        ``measure.size`` is that."""
        tiny = torch.finfo(torch.float32).tiny
        size = torch.linalg.vector_norm(y, dim=0).clamp_(min=tiny)

        def direct(p, _):
            s, J = self(p, c)
            n2 = s.abs().square().sum(0).clamp_(min=tiny)
            a = (s.conj() * y).sum(0) / size / n2
            r = y / size - a * s
            G = a * (J - s[:, None] * ((s.conj()[:, None] * J).sum(0) / n2))
            g = torch.einsum("rkv,rv->kv", G.conj(), r).real
            H = torch.einsum("rkv,rjv->vkj", G.conj(), G).real
            return a, r.abs().square().sum(0), g, H

        def summed(p, last):
            # Out of the products with r = last s - y, small near the solution,
            # and not with y, whose difference from a s would be round-off.
            k = p.shape[0]
            unit = torch.ones_like(size)
            x = torch.cat([p.to(y.dtype), (last * size)[None]])
            G = self.model._products(x, y, amplitudes=unit)
            n2 = G[k, k].real.clamp(min=tiny)
            step = -G[k, k + 1] / size / n2
            a = last + step
            cost = G[k + 1, k + 1].real / size**2 - step.abs().square() * n2
            g = -a.conj() * (G[:k, k + 1] / size + step * G[:k, k])
            H = torch.empty((p.shape[1], k, k), dtype=p.dtype, device=p.device)
            for i in range(k):
                for j in range(i, k):
                    across = G[i, k] * G[j, k].conj() / n2
                    H[:, i, j] = (a.abs().square() * (G[i, j] - across)).real
                    H[:, j, i] = H[:, i, j]
            return a, cost.clamp(min=0.0), g.real, H

        def start(p):
            # Measured against y itself a small misfit is all round-off: the
            # first amplitude has to be known before it can be.
            none = torch.zeros_like(size, dtype=torch.complex64)
            return summed(p, none)[0] if self.sums else none

        measure = summed if self.sums else direct
        measure.size, measure.start = size, start
        return measure

    def chunks(self, p: torch.Tensor) -> list[slice]:
        if isinstance(self.model, SequenceModel):
            return self.model._slabs(p.device)
        return [slice(0, p.shape[1])]

    def __call__(self, p: torch.Tensor, c: slice):
        if isinstance(self.model, SequenceModel):
            q = torch.cat([p, torch.ones_like(p[:1])]).to(torch.complex64)
            J = self.model._simulate(q, True, c, True)
            return J[:, -1], J[:, :-1]
        s, J = self.model._dense(torch.movedim(p.reshape(-1, *self.spatial), 0, -1))
        return s.flatten(1), J.flatten(2)


class _Varpro(Once):
    """Per voxel, ``min |a s(p) - y|^2 + lam |y|^2 |p - p0|^2``: its normal
    equations at the solution give the derivatives, one small solve each."""

    @staticmethod
    def forward(ctx, y, p0, dense, iters, lam, found):
        ctx.real = not y.is_complex()
        y, p0 = y.detach().to(torch.complex64), p0.detach()
        x = p0.clone()
        a = torch.empty(y.shape[1], dtype=torch.complex64, device=y.device)
        chunks = [slice(None)] if dense.sums else dense.chunks(x)
        if found is not None:
            (x, a), chunks = (v.clone() for v in found), []
        for c in chunks:
            x[:, c], a[c] = _fit(dense.measure(y[:, c], c), x[:, c], iters, lam)
        ctx.dense, ctx.lam = dense, lam
        ctx.save_for_backward(y, p0, x, a)
        ctx.save_for_forward(y, p0, x, a)
        return x, a

    @staticmethod
    def _system(ctx, c):
        """The derivative of ``a s(p)`` by p, Re a and Im a in a chunk, and a
        solver with its normal matrix."""
        y, p0, x, a = (t.detach()[..., c] for t in ctx.saved_tensors)
        s, J = ctx.dense(x, c)
        G = torch.cat([a * J, s[:, None], 1j * s[:, None]], 1)
        H = torch.einsum("rkv,rjv->vkj", G.conj(), G).real
        weight = ctx.lam * y.abs().square().sum(0)
        k = x.shape[0]
        torch.diagonal(H, dim1=1, dim2=2)[:, :k] += weight[:, None]
        size = torch.diagonal(H, dim1=1, dim2=2).sqrt()
        size = torch.where(size > 0, size, 1.0)  # a voxel without signal
        H = H / size[:, None] / size[..., None]
        torch.diagonal(H, dim1=1, dim2=2).add_(1e-7)

        def solve(rhs):
            w, info = torch.linalg.solve_ex(H, (rhs.T / size)[..., None])
            return torch.where(info[:, None] == 0, w[..., 0] / size, 0.0).T

        return y, x - p0, G, weight, solve

    @staticmethod
    def jvp(ctx, dy, dp0, *_):
        y, _, x, a = (t.detach() for t in ctx.saved_tensors)
        dx, da, k = torch.zeros_like(x), torch.zeros_like(a), x.shape[0]
        for c in ctx.dense.chunks(x):
            y, away, G, weight, solve = _Varpro._system(ctx, c)
            rhs = torch.zeros_like(G[0].real)
            if dy is not None:
                rhs += torch.einsum("rkv,rv->kv", G.conj(), dy[:, c].to(y.dtype)).real
                grown = (y.conj() * dy[:, c]).real.sum(0)
                rhs[:k] -= 2 * ctx.lam * grown * away
            if dp0 is not None:
                rhs[:k] += weight * dp0[:, c]
            w = solve(rhs)
            dx[:, c], da[c] = w[:k], torch.complex(w[k], w[k + 1])
        return dx, da

    @staticmethod
    def backward(ctx, gx, ga):
        k = gx.shape[0]
        gy, gp = torch.empty_like(ctx.saved_tensors[0]), torch.empty_like(gx)
        for c in ctx.dense.chunks(gx):
            y, away, G, weight, solve = _Varpro._system(ctx, c)
            w = solve(torch.cat([gx[:, c], ga[None, c].real, ga[None, c].imag]))
            gy[:, c] = torch.einsum("rkv,kv->rv", G, w.to(G.dtype))
            gy[:, c] -= 2 * ctx.lam * (w[:k] * away).sum(0) * y
            gp[:, c] = weight * w[:k]
        return gy.real if ctx.real else gy, gp, None, None, None, None


def _fit(measure, x0, iters: int, lam: float):
    """Levenberg-Marquardt over ``(parameters, voxels)``, all voxels at once."""
    x = x0.clone()
    a = measure.start(x)
    a, cost, g, H = measure(x, a)
    mu = torch.full_like(cost, 1e-3)
    for _ in range(iters):
        diagonal = torch.diagonal(H, dim1=1, dim2=2)
        damped = H + torch.diag_embed(diagonal * mu[:, None] + lam + 1e-12)
        rhs = g - lam * (x - x0)
        d, info = torch.linalg.solve_ex(damped, rhs.T[..., None])
        d = torch.where(info[:, None] == 0, d[..., 0], 0.0).T
        new = x + d
        a1, cost1, g1, H1 = measure(new, a)
        total = cost1 + lam * (new - x0).square().sum(0)
        better = total <= cost + lam * (x - x0).square().sum(0)
        x = torch.where(better, new, x)
        a, cost = torch.where(better, a1, a), torch.where(better, cost1, cost)
        g = torch.where(better, g1, g)
        H = torch.where(better[:, None, None], H1, H)
        mu = torch.where(better, mu * 0.2, mu * 5.0).clamp_(1e-7, 1e4)
    return x, a * measure.size
