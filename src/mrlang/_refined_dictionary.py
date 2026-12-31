"""CPU dictionary matching with a compact screen and borrowed original rows."""

import math

import torch

from ._autograd import tracked
from ._compact_dictionary import CompactDictionary


class RefinedDictionary(CompactDictionary):
    """Match and project using FP16 screening and original-row refinement.

    Supply fixed, versioned CPU float32 or complex64 atoms shaped (rows, K).
    The table borrows their storage. Keep it unchanged through every use,
    including derivatives. Rebuild after writing. Writes through NumPy,
    external aliases or .data can bypass PyTorch's version check.

    The approximate screen keeps every candidate within a measured direction
    error plus numerical slack. A near tie can still differ from Dictionary.
    Survivors are scored in double precision, with the first original row
    winning equal scores. Projection and scale use the original directions.
    Use priors.InDictionary for image derivatives at fixed labels.
    """

    @torch.no_grad()
    def __init__(self, atoms: torch.Tensor, values: torch.Tensor | None = None):
        if (
            not isinstance(atoms, torch.Tensor)
            or atoms.layout != torch.strided
            or atoms.is_inference()
            or tracked(atoms)
        ):
            raise ValueError("need fixed, versioned strided CPU atoms")
        self._atoms = atoms.detach()
        self._version = self._atoms._version
        super().__init__(self._atoms, values)
        # Compare actual FP32 decoded rows to original unit directions.
        # Keep a scalar maximum, no full-precision direction table.
        chord = deviation = 0.0
        for start in range(0, len(self), self._rows):
            part = slice(start, start + self._rows)
            decoded = self._decode(part).to(
                torch.complex128 if self._complex else torch.float64
            )
            norm = decoded.norm(dim=1, keepdim=True)
            deviation = max(deviation, float((norm - 1).abs().amax()))
            error = self._original(part).sub_(decoded.div_(norm))
            chord = max(chord, float(error.norm(dim=1).amax()))
        # Empirical allowance for casting unit signals and evaluating the
        # FP32 dot product and magnitude. This is not a BLAS error certificate.
        self._margin = deviation + 4 * (self._k + 1) * torch.finfo(torch.float32).eps
        self._cos = 1 - chord**2 / 2
        self._sin = chord * math.sqrt(1 - chord**2 / 4)
        self._check_source()

    def _check_source(self):
        if self._atoms._version != self._version:
            raise RuntimeError("borrowed atoms were modified, rebuild the dictionary")

    def _taken(self, x, axis):
        self._check_source()
        if x.layout != torch.strided:
            raise TypeError("expected strided CPU signals")
        x, axis = super()._taken(x, axis)
        # Check before changing any voxel in an in-place projection.
        flat = x.view(-1)
        for start in range(0, len(flat), self._scores):
            if not torch.isfinite(flat[start : start + self._scores]).all():
                raise ValueError("need finite signals")
        return x, axis

    def _original(self, where):
        rows = self._atoms[where].to(
            torch.complex128 if self._complex else torch.float64
        )
        return rows.div_(rows.norm(dim=1, keepdim=True))

    def _batch(self):
        return min(self._voxels, self._scores // self._tile())

    def _lower(self, c):
        # If either unit direction has correlation >= c, the other has
        # correlation >= cos(acos(c) + angle), up to rounding. Both the
        # incumbent and the tile's best decoded score can exclude rows.
        c = c.clamp(0, 1)
        return c * self._cos - (1 - c.square()).sqrt() * self._sin

    def _best(self, s):
        # Normalize in wide arithmetic even for subnormal and huge inputs.
        unit = s.to(torch.complex128 if s.is_complex() else torch.float64)
        size = unit.norm(dim=1, keepdim=True)
        unit.div_(size.masked_fill_(size == 0, 1))
        best = size.new_zeros(len(s))
        index = best.new_zeros(len(s), dtype=torch.long)
        tile = self._tile()
        with torch.autocast("cpu", enabled=False):
            query = unit.to(s.dtype)
            for start in range(0, len(self), tile):
                rows = self._decode(slice(start, start + tile)).to(s.dtype)
                # If reduced precision is requested globally, avoid assuming
                # FP32 arithmetic and refine the entire tile.
                if torch.get_float32_matmul_precision() == "highest":
                    score = (query @ rows.mH).abs()
                    lower = self._lower(score.amax(1).double() - self._margin)
                    threshold = self._lower(torch.maximum(best, lower)) - self._margin
                    keep = score >= threshold[:, None]
                else:
                    keep = best.new_ones((len(s), len(rows)), dtype=torch.bool)
                voxels, offsets = keep.nonzero(as_tuple=True)
                # There is no top-k truncation. Even every atom surviving
                # consumes only a score tile and one block of original pairs.
                for i in range(0, len(voxels), self._rows):
                    part = slice(i, i + self._rows)
                    q = voxels[part]
                    ids = offsets[part] + start
                    ref = self._original(ids)
                    value = (ref.conj() * unit.index_select(0, q)).sum(1).abs()
                    updated = best.scatter_reduce(0, q, value, "amax")
                    index.masked_fill_(updated > best, len(self))
                    ids.masked_fill_(value != updated.index_select(0, q), len(self))
                    index.scatter_reduce_(0, q, ids, "amin")
                    best = updated
        return index

    def _finish(self, s, at, rows, project):
        # Also used with saved labels in JVP and backward. Keep the inner
        # product wide until a possibly large amplitude cancels out.
        unit = self._original(at)
        by = (unit.conj() * s).sum(1)
        result = by[:, None] * unit if project else by * self._over[at]
        result = result.to(s.dtype)
        if not torch.isfinite(result).all():
            raise ArithmeticError("unrepresentable scale or projection")
        return result

    @torch.no_grad()
    def match(self, x, axis=0):
        """Return refined original indices, scales and optional parameter maps."""
        return super().match(x, axis)

    @torch.no_grad()
    def project(self, v, axis=0):
        """Overwrite v with the refined projection. Use InDictionary for AD."""
        a, b = self._atoms.untyped_storage(), v.untyped_storage()
        if (
            a.data_ptr() < b.data_ptr() + b.nbytes()
            and b.data_ptr() < a.data_ptr() + a.nbytes()
        ):
            raise ValueError("projection cannot overwrite borrowed atoms")
        return super().project(v, axis)
