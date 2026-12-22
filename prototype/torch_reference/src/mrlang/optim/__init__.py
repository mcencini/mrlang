"""Solvers.

Solvers are configured first and called on the data and the model
afterwards, the bartorch convention::

    x = optim.FISTA(priors.Wavelet((-1, -2), 0.005), maxiter=100)(y, A)

The model is compiled once (see :mod:`mrlang.compiler`) before iterating,
so normal-operator shortcuts apply inside the loop.  All iterations are
ordinary differentiable PyTorch operations: wrap a call in
``torch.no_grad()`` for plain reconstruction, or leave gradients on to
train through a fixed number of iterations (unrolling).
"""

from ._linear import ADMM, CG, FISTA, PnPADMM, max_eig
from ._nonlinear import IRGNM

__all__ = ["CG", "FISTA", "ADMM", "PnPADMM", "IRGNM", "max_eig"]
