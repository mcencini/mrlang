"""Backend dispatching for mrlang."""

_BACKEND = 'numpy'


def get_backend():
    """Return the name of the current active backend."""
    return _BACKEND


def set_backend(name):
    """
    Set the active backend.

    Parameters
    ----------
    name : str
        Backend name: ``'numpy'``, ``'torch'``, or ``'cupy'``.
    """
    global _BACKEND  # noqa: PLW0603
    if name not in ('numpy', 'torch', 'cupy'):
        raise ValueError(f'Unknown backend: {name!r}. Choose from numpy, torch, cupy.')
    _BACKEND = name
