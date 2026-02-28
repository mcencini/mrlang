"""Core base classes and decorator system for mrlang."""

import numpy as np


class LinOp:
    """
    Abstract base class for linear operators.

    Subclasses must implement ``_forward`` and ``_adjoint``.

    Parameters
    ----------
    ishape : tuple[int, ...]
        Shape of the input (domain).
    oshape : tuple[int, ...]
        Shape of the output (codomain).
    """

    def __init__(self, ishape, oshape):
        self.ishape = tuple(ishape)
        self.oshape = tuple(oshape)

    def _forward(self, x):
        raise NotImplementedError

    def _adjoint(self, x):
        raise NotImplementedError

    def forward(self, x):
        """Apply the forward operator: y = A x."""
        return self._forward(x)

    def adjoint(self, x):
        """Apply the adjoint operator: y = A^H x."""
        return self._adjoint(x)

    def normal(self, x):
        """Apply the normal operator: y = A^H A x."""
        return self.adjoint(self.forward(x))

    def __mul__(self, other):
        """Compose two linear operators: (A * B) x = A(B(x))."""
        if isinstance(other, LinOp):
            return Compose(self, other)
        return NotImplemented

    def __add__(self, other):
        """Sum two linear operators: (A + B) x = A(x) + B(x)."""
        if isinstance(other, LinOp):
            return Add(self, other)
        return NotImplemented

    def __rmul__(self, scalar):
        """Scale operator: (s * A) x = s * A(x)."""
        if np.isscalar(scalar):
            return Scale(scalar, self)
        return NotImplemented


class Compose(LinOp):
    """
    Composition of two linear operators: C = A * B.

    Parameters
    ----------
    A : LinOp
        Outer operator.
    B : LinOp
        Inner operator.
    """

    def __init__(self, A, B):
        super().__init__(B.ishape, A.oshape)
        self._A = A
        self._B = B

    def _forward(self, x):
        return self._A.forward(self._B.forward(x))

    def _adjoint(self, x):
        return self._B.adjoint(self._A.adjoint(x))


class Add(LinOp):
    """
    Sum of two linear operators: S = A + B.

    Parameters
    ----------
    A : LinOp
        First operator.
    B : LinOp
        Second operator.
    """

    def __init__(self, A, B):
        super().__init__(A.ishape, A.oshape)
        self._A = A
        self._B = B

    def _forward(self, x):
        return self._A.forward(x) + self._B.forward(x)

    def _adjoint(self, x):
        return self._A.adjoint(x) + self._B.adjoint(x)


class Scale(LinOp):
    """
    Scaled linear operator: S = scalar * A.

    Parameters
    ----------
    scalar : float or complex
        Scaling factor.
    A : LinOp
        Operator to scale.
    """

    def __init__(self, scalar, A):
        super().__init__(A.ishape, A.oshape)
        self._scalar = scalar
        self._A = A

    def _forward(self, x):
        return self._scalar * self._A.forward(x)

    def _adjoint(self, x):
        return np.conj(self._scalar) * self._A.adjoint(x)


class Diag(LinOp):
    """
    Diagonal linear operator: D x = diag(d) * x.

    Parameters
    ----------
    diag : np.ndarray
        Diagonal elements.
    """

    def __init__(self, diag):
        shape = diag.shape
        super().__init__(shape, shape)
        self._diag = diag

    def _forward(self, x):
        return self._diag * x

    def _adjoint(self, x):
        return np.conj(self._diag) * x


class Prox:
    """
    Abstract base class for proximal operators.

    The proximal operator of a function g is defined as:
        prox_{alpha*g}(x) = argmin_z { (1/2)||z - x||^2 + alpha * g(z) }

    Subclasses must implement ``_call``.
    """

    def _call(self, alpha, x):
        raise NotImplementedError

    def __call__(self, alpha, x):
        """
        Evaluate the proximal operator.

        Parameters
        ----------
        alpha : float
            Step size / regularization parameter.
        x : np.ndarray
            Input array.

        Returns
        -------
        np.ndarray
            Result of prox_{alpha*g}(x).
        """
        return self._call(alpha, x)


class Solver:
    """
    Abstract base class for iterative solvers.

    Subclasses must implement ``_run``.
    """

    def _run(self, y, x0=None):
        raise NotImplementedError

    def run(self, y, x0=None):
        """
        Run the solver.

        Parameters
        ----------
        y : np.ndarray
            Observation / right-hand side.
        x0 : np.ndarray or None
            Initial guess. If None, initialized to zeros.

        Returns
        -------
        np.ndarray
            Reconstructed solution.
        """
        return self._run(y, x0=x0)


# ---------------------------------------------------------------------------
# Decorator system for extended forward models (mri-nufft inspired)
# ---------------------------------------------------------------------------

class SensitivityOp(LinOp):
    """
    Wrap an encoding operator with coil sensitivity maps.

    Forward:  y_c = E(S_c * x)  for each coil c
    Adjoint:  x = sum_c S_c^H * E^H(y_c)

    Parameters
    ----------
    encoding_op : LinOp
        Base encoding operator (applied per coil).
    sens_maps : np.ndarray
        Sensitivity maps with shape ``(ncoils, *spatial_shape)``.
    """

    def __init__(self, encoding_op, sens_maps):
        self._op = encoding_op
        self._sens = sens_maps
        ncoils = sens_maps.shape[0]
        spatial = encoding_op.ishape
        super().__init__(spatial, (ncoils, *encoding_op.oshape))

    def _forward(self, x):
        ncoils = self._sens.shape[0]
        out = np.stack([self._op.forward(self._sens[c] * x) for c in range(ncoils)])
        return out

    def _adjoint(self, y):
        ncoils = self._sens.shape[0]
        out = np.zeros(self.ishape, dtype=y.dtype)
        for c in range(ncoils):
            out += np.conj(self._sens[c]) * self._op.adjoint(y[c])
        return out


class OffResonanceOp(LinOp):
    """
    Wrap an encoding operator with off-resonance correction.

    Uses multi-frequency interpolation (MFI) approximation.

    Parameters
    ----------
    encoding_op : LinOp
        Base encoding operator.
    B0map : np.ndarray
        Field map in Hz with shape matching the operator's input spatial shape.
    dt : float
        Dwell time in seconds.
    L : int
        Number of MFI segments.
    """

    def __init__(self, encoding_op, B0map, dt, L=6):
        super().__init__(encoding_op.ishape, encoding_op.oshape)
        self._op = encoding_op
        self._B0map = B0map
        self._dt = dt
        self._L = L

    def _forward(self, x):
        # Simplified single-segment model: E * exp(-j*2*pi*B0*dt) * x
        phase = np.exp(-1j * 2 * np.pi * self._B0map * self._dt)
        return self._op.forward(phase * x)

    def _adjoint(self, y):
        phase = np.exp(1j * 2 * np.pi * self._B0map * self._dt)
        return phase * self._op.adjoint(y)


def with_sens(op, sens_maps):
    """
    Decorate a linear operator with coil sensitivity maps.

    Parameters
    ----------
    op : LinOp
        Base encoding operator.
    sens_maps : np.ndarray
        Sensitivity maps ``(ncoils, *spatial_shape)``.

    Returns
    -------
    SensitivityOp
    """
    return SensitivityOp(op, sens_maps)


def with_offres(op, B0map, dt, L=6):
    """
    Decorate a linear operator with off-resonance correction.

    Parameters
    ----------
    op : LinOp
        Base encoding operator.
    B0map : np.ndarray
        Field map in Hz.
    dt : float
        Dwell time in seconds.
    L : int
        Number of MFI segments.

    Returns
    -------
    OffResonanceOp
    """
    return OffResonanceOp(op, B0map, dt, L=L)
