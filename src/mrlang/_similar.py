"""Low rank among similar patches of an image (runtime/similar.h)."""

from __future__ import annotations

import ctypes
import itertools
import math
from collections.abc import Sequence

import torch

from ._autograd import Once
from ._runtime import card_hint, similar_library


class _Problem(ctypes.Structure):
    """Mirrors ``Similar`` in runtime/similar.h."""

    _fields_ = [
        *((n, ctypes.c_void_p) for n in "data along like places counts".split()),
        *((n, ctypes.c_void_p) for n in ("joints", "order")),
        *((n, ctypes.c_int64 * 3) for n in ("n", "stride")),
        *((n, ctypes.c_float) for n in ("t_similar", "t_joint")),
        *((n, ctypes.c_int32) for n in ("joint", "channels", "K", "step")),
        *((n, ctypes.c_int32 * 3) for n in ("side", "reach")),
        *((n, ctypes.c_int32) for n in ("known", "back")),
    ]


def _library(kind: str) -> ctypes.CDLL:
    lib = similar_library(kind)
    if lib is None:
        hint = card_hint(kind)
        raise NotImplementedError(f"similar patches have no module for {kind}{hint}")
    return lib


class Search:
    """How the patches of an image are looked for: what an image of ``shape`` with
    ``axes`` in space and ``joint_axes`` is, for the compiled step.  ``side`` and
    ``reach`` for every one of ``axes``."""

    def __init__(self, shape, axes, joint_axes, side, reach, step: int, similar: int):
        rank = len(shape)
        if not 1 <= len(axes) <= 3:
            raise ValueError(f"patches have one to three axes, not {axes}")
        axes, joint = [a % rank for a in axes], [a % rank for a in joint_axes]
        if set(axes) & set(joint):
            raise ValueError("an axis of the patches cannot be a joint one too")
        self.shape, self.axes, self.joint = tuple(shape), axes, joint
        self.rest = [a for a in range(rank) if a not in axes and a not in joint]
        more = 3 - len(axes)
        self.n = [1] * more + [shape[a] for a in axes]
        self.side = [1] * more + [
            min(s, shape[a]) for s, a in zip(side, axes, strict=False)
        ]
        self.reach = [0] * more + [
            min(int(r), shape[a] - 1) for r, a in zip(reach, axes, strict=True)
        ]
        self.step, self.similar = int(step), int(similar)
        self.entries = math.prod(shape[a] for a in joint)
        wide = [range(-r, r + 1) for r in self.reach]
        apart = [sum(d * d for d in by) for by in itertools.product(*wide)]
        order = sorted(range(len(apart)), key=apart.__getitem__)  # stable
        self.order = torch.tensor(order, dtype=torch.int32)
        self._orders = {self.order.device: self.order}

    def places(self, device) -> torch.Tensor:
        """Room for the places of every reference's patches in one image."""
        ends = zip(self.n, self.side, strict=True)
        grid = [-(-(n - s) // self.step) + 1 for n, s in ends]
        return torch.empty((*grid, self.similar), dtype=torch.int16, device=device)

    def voxels(self, places: torch.Tensor, at_once: int = 256):
        """The places in the flat image of the voxels of every reference's patches,
        ``(references, similar, voxels)``, some references at a time."""
        device = places.device
        wide = torch.tensor([2 * r + 1 for r in self.reach], device=device)
        reach = torch.tensor(self.reach, device=device)
        step = torch.tensor([self.n[1] * self.n[2], self.n[2], 1], device=device)
        inside = torch.cartesian_prod(
            *(torch.arange(s, device=device) for s in self.side)
        )
        inside = (inside * step).sum(-1)
        grid = [
            (torch.arange(m, device=device) * self.step).clamp(max=n - s)
            for m, n, s in zip(places.shape, self.n, self.side, strict=False)
        ]
        corners = torch.cartesian_prod(*grid)
        for corner, found in zip(
            corners.split(at_once),
            places.view(-1, self.similar).split(at_once),
            strict=False,
        ):
            number = found.long() & 0xFFFF
            by = torch.stack(
                [
                    number // (wide[1] * wide[2]),
                    number // wide[2] % wide[1],
                    number % wide[2],
                ],
                -1,
            )
            first = ((corner[:, None] + by - reach) * step).sum(-1)
            yield first[..., None] + inside

    def images(self) -> int:
        """Images along the axes that are neither the patches' nor joint."""
        return math.prod(self.shape[a] for a in self.rest)

    def run(
        self,
        x: torch.Tensor,
        thresholds: Sequence[float],
        *,
        along: torch.Tensor | None = None,
        like: torch.Tensor | None = None,
        places: Sequence[torch.Tensor] | None = None,
        counts: Sequence[torch.Tensor] | None = None,
        known: bool = False,
        back: bool = False,
    ) -> tuple[float, float]:
        """The step on ``x`` in place, or the derivative there along ``along``, in
        place of that: its slopes for the two thresholds.  ``places``, ``counts``: one
        for each of ``images()``."""
        lib = _library(x.device.type)
        if x.device not in self._orders:
            self._orders[x.device] = self.order.to(x.device)
        strides = [x.stride(a) for a in self.joint]
        sizes = [range(self.shape[a]) for a in self.joint]
        joints = torch.tensor(
            [
                sum(i * s for i, s in zip(at, strides, strict=True))
                for at in itertools.product(*sizes)
            ],
            dtype=torch.int64,
            device=x.device,
        )
        more = 3 - len(self.axes)
        p = _Problem(
            joints=joints.data_ptr(),
            order=self._orders[x.device].data_ptr(),
            n=(ctypes.c_int64 * 3)(*self.n),
            stride=(ctypes.c_int64 * 3)(*[0] * more, *(x.stride(a) for a in self.axes)),
            t_similar=thresholds[0],
            t_joint=thresholds[1],
            joint=self.entries,
            K=self.similar,
            step=self.step,
            side=(ctypes.c_int32 * 3)(*self.side),
            reach=(ctypes.c_int32 * 3)(*self.reach),
            known=known,
            back=back,
        )
        if like is not None:
            p.like, p.channels = like.data_ptr(), len(like)
        why = _library("cpu").mrlang_cpu_similar_refused(ctypes.byref(p))
        if why:
            raise ValueError(f"similar patches: {why.decode()}")
        total = [0.0, 0.0]
        for i, at in enumerate(
            itertools.product(*(range(self.shape[a]) for a in self.rest))
        ):
            begins = 8 * sum(
                j * x.stride(a) for j, a in zip(at, self.rest, strict=True)
            )
            p.data = x.data_ptr() + begins
            if along is not None:
                p.along = along.data_ptr() + begins
            for name, given in (("places", places), ("counts", counts)):
                if given is not None:
                    setattr(p, name, given[i].data_ptr())
            slopes = self._launch(lib, x.device, p)
            total = [a + b for a, b in zip(total, slopes, strict=True)]
        return tuple(total)

    @staticmethod
    def _launch(lib, device, p) -> tuple[float, float]:
        at = ctypes.byref(p)
        if device.type == "cpu":
            slopes = (ctypes.c_double * 2)()
            if lib.mrlang_cpu_similar(at, slopes, torch.get_num_threads()):
                raise RuntimeError("the step on similar patches failed")
            return tuple(slopes)
        with torch.cuda.device(device):
            queue = torch.cuda.current_stream().cuda_stream
            return Search._on_card(lib, device, p, queue)

    @staticmethod
    def _on_card(lib, device, p, queue) -> tuple[float, float]:
        at = ctypes.byref(p)
        if (size := lib.mrlang_cuda_similar_room(at)) < 0:
            raise ValueError(
                f"{p.K} similar patches with {p.joint} joint entries do not fit "
                "into the memory that threads share on a card"
            )
        room = torch.empty(size, dtype=torch.uint8, device=device)
        slopes = torch.zeros(2, dtype=torch.float64, device=device)
        if lib.mrlang_cuda_similar(at, slopes.data_ptr(), room.data_ptr(), queue):
            raise RuntimeError("the step on similar patches failed")
        return tuple(slopes.tolist()) if p.back else (0.0, 0.0)


class Shrunk(Once):
    """The step in new memory, with its derivative where every patch keeps its place.
    ``x``, the places, and in how many patches a voxel is, are kept."""

    absent = True

    @staticmethod
    def forward(ctx, x, t, search, widths, like, places):
        """``widths``: the two thresholds for ``t = 1``; ``places``: known ones."""
        x = x.detach().resolve_conj().contiguous()
        known, many = places is not None, search.images()
        if not known:
            places = [search.places(x.device) for _ in range(many)]
        counts = [torch.empty(search.n, device=x.device) for _ in range(many)]
        out, at = x.clone(), [float(t) * w for w in widths]
        search.run(out, at, like=like, places=places, counts=counts, known=known)
        ctx.how = search, widths, float(t)
        ctx.like = (t.device, t.dtype) if isinstance(t, torch.Tensor) else ("cpu",)
        ctx.save_for_backward(x, *places, *counts)
        ctx.save_for_forward(x, *places, *counts)
        ctx.set_materialize_grads(False)
        return out

    @staticmethod
    def _along(ctx, g, back):
        x, *kept = ctx.saved_tensors
        search, widths, t = ctx.how
        at = [t * w for w in widths]
        # With no active shrinkage the image step is the identity. The search
        # alone leaves no patch counts for the native derivative to divide by.
        sizes = search.similar, search.entries
        if not any(
            n > 1 and ctypes.c_float(a).value > 0
            for n, a in zip(sizes, at, strict=True)
        ):
            if back and ctx.needs_input_grad[1] and t == 0 and max(sizes) > 1:
                raise NotImplementedError(
                    "similar patches: no weight derivative at zero"
                )
            return g, 0.0
        g = g.resolve_conj().to(torch.complex64, copy=True).contiguous()
        places, counts = kept[: len(kept) // 2], kept[len(kept) // 2 :]
        more = {"places": places, "known": True, "back": back}
        slopes = search.run(x, at, along=g, counts=counts if back else None, **more)
        return g, sum(s * w for s, w in zip(slopes, widths, strict=True))

    @staticmethod
    def backward(ctx, g):
        if g is None:
            return (None,) * 6
        g, slope = Shrunk._along(ctx, g, True)
        device, *dtype = ctx.like
        if ctx.needs_input_grad[1]:
            slope = torch.tensor(slope, device=device, dtype=dtype[0])
        else:
            slope = None
        return g, slope, None, None, None, None

    @staticmethod
    def jvp(ctx, d, dt, *_):
        if dt is not None:
            raise NotImplementedError("similar patches: no tangent of the weight")
        return None if d is None else Shrunk._along(ctx, d, False)[0]
