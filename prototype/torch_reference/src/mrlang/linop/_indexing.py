"""Gather and scatter-add helpers that only rely on real-valued index kernels.

Complex ``index_add`` and advanced indexing are not implemented on every
PyTorch device, so complex tensors go through ``view_as_real``.
"""

from __future__ import annotations

import torch


def gather_last(x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """``x[..., index]`` for a 1D ``index``."""
    if x.is_complex():
        out = torch.view_as_real(x).index_select(-2, index)
        return torch.view_as_complex(out.contiguous())
    return x.index_select(-1, index)


def scatter_add_last(
    out: torch.Tensor, index: torch.Tensor, values: torch.Tensor
) -> torch.Tensor:
    """Return ``out`` with ``values`` added at ``[..., index]`` (duplicates add)."""
    if out.is_complex():
        res = torch.view_as_real(out).index_add(-2, index, torch.view_as_real(values))
        return torch.view_as_complex(res)
    return out.index_add(-1, index, values)
