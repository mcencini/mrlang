"""Opt-in approximate CPU dictionary, with FP16 storage and FP32 evaluation."""

import ctypes
import math

import torch

from ._dictionary import Match, _PreparedDictionary
from ._equation import ROWS
from ._runtime import formula_library


class CompactDictionary:
    """Experimental CPU implementation of match, project and InDictionary.

    Round normalized rows to FP16, normalize again on decoding, and retain
    the original reciprocal norms in FP32 for scale. Near ties can switch
    labels. No original atoms are retained for refinement. All inputs are
    CPU tensors. Atoms and images must be float32 or complex64.

    Set native=True to require the CPU formula module's NEAREST scorer.
    Its FP32 reduction order and squared scores can change near-tie labels.
    Short signals (up to eight coefficients) can use parallel voxel lanes.
    For up to 512 atoms, reuse the decoded directions and retain one extra
    float32 length per complex atom. Larger tables combine scores across
    consecutive tiles without retaining additional lengths.
    Additionally set ordered=True for larger short-signal dictionaries
    with similar consecutive rows. Where supported, prune groups with
    cone bounds on decoded directions. This adds one float32 length per
    row and two float32 bounds per group of 64. For shuffled inputs,
    regroup=True instead builds a permutation of similar rows, adding
    one int32 per row and one extra float32 per group. Original indices
    resolve ties and select scales and values in either mode.
    Older modules, unsupported shapes and failed decoder checks use
    the previous native path.
    The default uses the original PyTorch scorer even on updated libraries.
    """

    _short = 8
    _rows = 512
    _voxels = 256
    _scores = 32768

    @torch.no_grad()
    def __init__(
        self,
        atoms: torch.Tensor,
        values: torch.Tensor | None = None,
        *,
        native=False,
        ordered=False,
        regroup=False,
    ):
        if not isinstance(native, bool):
            raise TypeError("native must be a bool")
        if not isinstance(ordered, bool):
            raise TypeError("ordered must be a bool")
        if not isinstance(regroup, bool):
            raise TypeError("regroup must be a bool")
        if ordered and regroup:
            raise ValueError("choose only one of ordered and regroup")
        if (ordered or regroup) and not native:
            raise ValueError("ordered or regrouped search requires native=True")
        self._native = native
        self._check(atoms)
        # The CPU scorer indexes grouped columns with an int.
        group = _library().mrlang_cpu_formula_group() if native else 1
        if (
            atoms.ndim != 2
            or 0 in atoms.shape
            or len(atoms) > torch.iinfo(torch.int32).max
            or (native and atoms.shape[1] > torch.iinfo(torch.int32).max // (2 * group))
        ):
            raise ValueError("expected nonempty (n_atoms, K) with int32 indices")
        n, self._k = atoms.shape
        self._complex = atoms.is_complex()
        self.values = None
        if values is not None:
            if values.device.type != "cpu" or values.ndim != 2 or len(values) != n:
                raise ValueError("expected a CPU values row per atom")
            self.values = values.detach().clone(memory_format=torch.contiguous_format)
        shape = (n, self._k, 2) if self._complex else (n, self._k)
        self._codes = atoms.new_empty(shape, dtype=torch.float16)
        self._over = atoms.new_empty(n, dtype=torch.float32)
        for start in range(0, n, self._rows):
            part = slice(start, start + self._rows)
            a = atoms[part].to(torch.complex128 if self._complex else torch.float64)
            size = a.norm(dim=1)
            over = size.reciprocal().float()
            if not ((over > 0) & torch.isfinite(over)).all():
                raise ValueError(
                    "need finite atoms with representable positive reciprocal norms"
                )
            self._over[part] = over
            a.div_(size[:, None])
            self._codes[part] = torch.view_as_real(a) if self._complex else a
        # A single tile fits in the existing decode budget. Reuse its
        # complex row lengths across calls (at most 2 KiB).
        self._dense = (
            native
            and n <= self._rows
            and self._k <= self._short
            and hasattr(_library(), "mrlang_cpu_formula_nearest_dense")
        )
        self._stream = (
            native
            and n > self._rows
            and self._k <= self._short
            and hasattr(_library(), "mrlang_cpu_formula_nearest_dense_scores")
        )
        self._length = None
        if self._dense and self._complex:
            self._length = torch.view_as_complex(self._codes.float()).norm(
                dim=1, keepdim=True
            )

        self._reach = self._order = None
        if (
            (ordered or regroup)
            and self._stream
            and self._rows % group == 0
            and hasattr(_library(), "mrlang_cpu_formula_compact")
            and hasattr(_library(), "mrlang_cpu_formula_compact_prepare")
        ):
            self._prepare(group, regroup)

    def compile(self):
        """Deploy the rounded table as one CPU formula per match or projection.

        Decode to FP32 once. The result supports match, project and
        priors.InDictionary using the same compiler as Dictionary, with
        extra FP32 search and gather layouts prepared on first use. Drop
        this compact source when no longer needed. Use the original for
        low-memory streaming. Near-tie labels can change with score order.
        """
        if type(self) is not CompactDictionary:
            raise NotImplementedError("only unrefined compact rows can be compiled")
        return _CompiledDictionary(self)

    def _prepare(self, group, regroup):
        lib = _library()
        p, i = ctypes.c_void_p, ctypes.c_int32
        n = len(self)
        order = None
        if regroup:
            if not (
                hasattr(lib, "mrlang_cpu_formula_compact_groups")
                and hasattr(lib, "mrlang_cpu_formula_compact_prepare_indexed")
                and hasattr(lib, "mrlang_cpu_formula_compact_indexed")
            ):
                return
            split = lib.mrlang_cpu_formula_compact_groups
            split.argtypes, split.restype = [p, i, i, i, p], i
            order = self._over.new_empty(n, dtype=torch.int32)
            if not split(
                self._codes.data_ptr(),
                self._k,
                1 + int(self._complex),
                n,
                order.data_ptr(),
            ):
                return
            prepare = lib.mrlang_cpu_formula_compact_prepare_indexed
        else:
            prepare = lib.mrlang_cpu_formula_compact_prepare
        prepare.argtypes, prepare.restype = [p, p, i, i, p, i, p], i
        length = self._over.new_empty(n, 1)
        reach = self._over.new_empty((n + group - 1) // group, 3 if regroup else 2)
        for start in range(0, n, self._rows):
            part = slice(start, start + self._rows)
            ids = part if order is None else order[part].long()
            codes = self._codes[ids]
            unit = codes.float()
            if self._complex:
                unit = torch.view_as_complex(unit)
            size = unit.norm(dim=1, keepdim=True)
            length[ids] = size
            unit.div_(size)
            # Fall back to exhaustive scoring if any decoded tile differs.
            if not prepare(
                codes.data_ptr(),
                size.data_ptr(),
                self._k,
                1 + int(self._complex),
                unit.data_ptr(),
                len(unit),
                reach[start // group].data_ptr(),
            ):
                return
            del unit
        self._length, self._reach, self._order = length, reach, order

    def _ordered_indices(self, signals):
        lib = _library()
        p, i = ctypes.c_void_p, ctypes.c_int32
        args = [p, p, i, i, p, i, p, i, i, p, p]
        extra = ()
        if self._order is None:
            search = lib.mrlang_cpu_formula_compact
        else:
            search = lib.mrlang_cpu_formula_compact_indexed
            args.append(p)
            extra = (self._order.data_ptr(),)
        search.argtypes = args
        search.restype = i
        signals = signals.resolve_neg().contiguous()
        at = signals.new_empty(len(signals), dtype=torch.long)
        scratch = self._over.new_empty(len(signals), 2 * self._k)
        if not search(
            self._codes.data_ptr(),
            self._length.data_ptr(),
            self._k,
            1 + int(self._complex),
            self._reach.data_ptr(),
            len(self),
            signals.data_ptr(),
            len(signals),
            int(signals.is_complex()),
            at.data_ptr(),
            scratch.data_ptr(),
            *extra,
        ):
            raise ValueError("need finite signals")
        return at

    @staticmethod
    def _check(t):
        if t.device.type != "cpu" or t.dtype not in (torch.float32, torch.complex64):
            raise TypeError("expected CPU float32 or complex64")

    def __len__(self):
        return len(self._codes)

    def _taken(self, x, axis):
        self._check(x)
        if not x.ndim or x.shape[axis] != self._k:
            raise ValueError(f"expected {self._k} signal coefficients")
        if self._complex and not x.is_complex():
            raise ValueError("complex atoms need complex images")
        return x.resolve_conj().contiguous(), axis % x.ndim

    def _decode(self, where):
        if self._reach is not None and isinstance(where, torch.Tensor):
            parts = self._codes.index_select(0, where).float()
            rows = torch.view_as_complex(parts) if self._complex else parts
            return rows.div_(self._length.index_select(0, where))
        parts = self._codes[where].float()
        rows = torch.view_as_complex(parts) if self._complex else parts
        return rows.div_(rows.norm(dim=1, keepdim=True))

    def _tile(self):
        return min(self._rows, max(1, (len(self) + 1) // 2))

    def _best(self, s):
        # Use the same reduction order on short final tiles and full ones.
        # Scaling the signal preserves the order while bounding the dot products.
        parts = torch.view_as_real(s).flatten(1) if s.is_complex() else s
        peak = parts.abs().amax(1, keepdim=True)
        if not torch.isfinite(peak).all():
            raise ValueError("need finite signals")
        parts = parts / peak.masked_fill(peak == 0, 1)
        s = (
            torch.view_as_complex(parts.view(len(s), self._k, 2))
            if s.is_complex()
            else parts
        )
        tile = self._tile()
        step = min(self._voxels, self._scores // tile)
        # Reuse a decoded tile across several score blocks. Keep their shapes
        # and per-coefficient addcmul order independent of the outer batch.
        queries = [q.unsqueeze(-1).unbind(1) for q in s.split(step)]
        for start in range(0, len(self), tile):
            score, at = self._score_tile(queries, start, tile)
            if start == 0:
                best, index = score, at
            else:
                index = torch.where(score > best, at + start, index)
                best = torch.maximum(score, best)
        return index

    def _score_tile(self, queries, start, tile):
        rows = self._decode(slice(start, start + tile))
        columns = rows.mH
        if len(queries) > 1:
            columns = columns.contiguous()
        parts = columns.unbind(0)

        def score(query):
            dot = query[0].new_zeros((len(query[0]), len(rows)))
            for a, b in zip(query, parts, strict=True):
                dot.addcmul_(a, b)
            return dot.abs().max(1)

        if len(queries) == 1:
            return score(queries[0])
        maxima, indices = zip(*(score(q) for q in queries), strict=True)
        return torch.cat(maxima), torch.cat(indices)

    def _batch(self):
        step = min(self._voxels, self._scores // self._tile())
        # Keep whole score blocks together. When grouping blocks, bound
        # each signal array by the number of entries in one score tile.
        count = min(1024, self._scores // self._k)
        return step * max(1, count // step)

    def _nearest(self, s):
        """Exhaustive grouped search on bounded tiles using the CPU formula module."""
        if not torch.isfinite(s).all():
            raise ValueError("need finite signals")
        lib = _library()
        group = lib.mrlang_cpu_formula_group()
        parts = 1 + int(self._complex)
        width = self._k * parts
        n = len(s)
        x = _components(s).mT.contiguous()
        best = s.real.new_full((n,), -1)
        index = torch.zeros(n, dtype=torch.long, device=s.device)
        at = torch.empty_like(best)
        score = torch.empty_like(best)
        count = min(len(self), self._rows)
        groups = (count + group - 1) // group
        packed = best.new_empty((groups, width, group))
        order = torch.arange(groups * group, dtype=torch.int32, device=s.device)
        room = best.new_empty(2 * self._k)
        for start in range(0, len(self), count):
            tile = self._decode(slice(start, start + count))
            total = len(tile)
            # Pad with zeros. An equal score always keeps the earlier row.
            rows = packed.transpose(1, 2)
            dense = _components(tile)
            full, tail = divmod(total, group)
            rows[:full].copy_(dense[: full * group].reshape(full, group, width))
            if tail:
                rows[full, :tail].copy_(dense[-tail:])
                rows[full, tail:].zero_()
            lib.mrlang_cpu_formula_nearest(
                packed.data_ptr(),
                order.data_ptr(),
                total,
                self._k,
                parts,
                int(s.is_complex()),
                x.data_ptr(),
                n,
                at.data_ptr(),
                score.data_ptr(),
                room.data_ptr(),
            )
            index = torch.where(score > best, at.long() + start, index)
            best = torch.maximum(score, best)
        return index

    def _directions(self):
        if self._length is not None:
            return torch.view_as_complex(self._codes.float()).div_(self._length)
        return self._decode(slice(None))

    def _dense_indices(self, rows, signals):
        signals = signals.resolve_neg().contiguous()
        lib = _library()
        at = signals.new_empty(len(signals), dtype=torch.long)
        tail = (
            self._k,
            1 + int(self._complex),
            int(signals.is_complex()),
            signals.data_ptr(),
            len(signals),
            at.data_ptr(),
        )
        p, i = ctypes.c_void_p, ctypes.c_int32
        args = [p, i, i, i, i, p, i, p]
        if rows is not None:
            search = lib.mrlang_cpu_formula_nearest_dense
            search.argtypes, search.restype = args, i
            if not search(rows.data_ptr(), len(rows), *tail):
                raise ValueError("need finite signals")
            return at

        # The scorer uses the same power-of-two signal scaling for every
        # tile. Keep earlier indices on equal scores, including all zeros.
        search = lib.mrlang_cpu_formula_nearest_dense_scores
        search.argtypes, search.restype = [*args, p], i
        scores = signals.real.new_empty(len(signals))
        for start in range(0, len(self), self._rows):
            tile = self._decode(slice(start, start + self._rows))
            if not search(tile.data_ptr(), len(tile), *tail, scores.data_ptr()):
                raise ValueError("need finite signals")
            del tile
            if start == 0:
                index, best = at.clone(), scores.clone()
            else:
                torch.where(scores > best, at.add_(start), index, out=index)
                torch.maximum(scores, best, out=best)
        return index

    def _apply(self, x, axis, out=None, place=None, scale=None):
        outer = math.prod(x.shape[:axis])
        inner = math.prod(x.shape[axis + 1 :])
        shape = (outer, self._k, inner)
        signals = x.view(shape)
        search = place is None
        # Check identity before view() creates a different Tensor object.
        # Only match and the differentiable projector keep a label map.
        if search and out is not x:
            place = x.new_empty(x.shape[:axis] + x.shape[axis + 1 :], dtype=torch.int32)
        if out is not None:
            out = out.view(shape)
        rows = self._directions() if search and self._dense else None
        direct = search and (self._dense or self._stream) and outer == 1
        step = 1024 if self._native else self._batch()
        for start in range(0, outer * inner, step):
            stop = min(start + step, outer * inner)
            if direct:
                j = slice(start, stop)
                s = signals[0, :, j].mT.contiguous()
            else:
                ids = torch.arange(start, stop, device=x.device)
                i, j = ids // inner, ids % inner
                s = signals[i, :, j]
            if search:
                if self._reach is not None:
                    at = self._ordered_indices(s)
                elif rows is not None or self._stream:
                    at = self._dense_indices(rows, s)
                else:
                    at = self._nearest(s) if self._native else self._best(s)
                if place is not None:
                    place.view(-1)[start:stop].copy_(at)
            else:
                at = place.view(-1)[start:stop].long()
            result = self._finish(s, at, rows, out is not None)
            if scale is not None:
                scale.view(-1)[start:stop] = result
            if out is not None:
                projected = result
                if direct:
                    out[0, :, j].copy_(projected.mT)
                else:
                    out[i, :, j] = projected
        return place

    def _finish(self, s, at, rows, project):
        unit = self._decode(at) if rows is None else rows.index_select(0, at)
        by = (unit.conj() * s).sum(1)
        return by[:, None] * unit if project else by * self._over[at]

    @torch.no_grad()
    def match(self, x, axis=0):
        """Return the first highest scoring rounded atom and its scale."""
        x, axis = self._taken(x, axis)
        scale = x.new_empty(x.shape[:axis] + x.shape[axis + 1 :])
        index = self._apply(x, axis, scale=scale)
        values = self.values
        if values is not None:
            values = values.mT.index_select(1, index.view(-1)).view(
                len(values.mT), *index.shape
            )
        return Match(index, scale, values)

    def _onto(self, x, axis, out, place=None):
        # Projected saves only the indices for the derivative at fixed labels.
        return self._apply(x, axis, out=out, place=place)

    @torch.no_grad()
    def project(self, v, axis=0):
        """Overwrite v with the projection. Use InDictionary for autograd."""
        x, axis = self._taken(v, axis)
        self._onto(x, axis, x)
        return v if x is v else v.copy_(x)


class _CompiledDictionary(_PreparedDictionary):
    """CPU deployment of a compact dictionary with its original row order."""

    def __init__(self, source):
        if len(source) > ROWS:
            raise ValueError("too many rows for compiled dictionary indices")
        unit = source._over.new_empty(
            len(source),
            source._k,
            dtype=torch.complex64 if source._complex else torch.float32,
        )
        for first in range(0, len(source), source._rows):
            part = slice(first, first + source._rows)
            unit[part] = source._decode(part)
        self.values = source.values
        self._bind(unit, source._over[:, None])

    def __len__(self):
        return len(self._unit)

    def _taken(self, x, axis):
        CompactDictionary._check(x)
        if not x.ndim:
            raise ValueError("expected signal coefficients")
        x, axis = super()._taken(x.resolve_neg(), axis)
        # Keep checks bounded, including for an in-place projection.
        for tile in x.view(-1).split(65536):
            if not torch.isfinite(tile).all():
                raise ValueError("need finite signals")
        return x, axis


def _components(x):
    return torch.cat((x.real, x.imag), 1) if x.is_complex() else x


def _library():
    lib = formula_library("cpu")
    if not hasattr(lib, "mrlang_cpu_formula_nearest") or not hasattr(
        lib, "mrlang_cpu_formula_group"
    ):
        raise NotImplementedError(
            "native compact matching needs a newer CPU formula module"
        )
    f = lib.mrlang_cpu_formula_nearest
    p = ctypes.c_void_p
    i = ctypes.c_int32
    f.argtypes = [p, p, i, i, i, i, p, i, p, p, p]
    f.restype = None
    return lib
