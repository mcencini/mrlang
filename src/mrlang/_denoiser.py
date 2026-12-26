"""Any PyTorch network as a denoiser of complex MR images, a patch at a time.

The image stays where it is, in host memory for a volume that does not fit the
card.  Patches of it go to the card, through the network in half precision, and
back, with the copies of one pass overlapping the arithmetic of another.  From
what mri2qmap-bartorch's denoiser measured (``src/mri2qmap/denoiser.py``) and
bartorch's ``Patchwise`` and ``ComplexNet`` (``src/bartorch/learning/_patches.py``,
``_channels.py``), whose arithmetic this is.  Different here:

- a patch over the edge of the grid is read around the edge: the volume is never
  rolled, padded or copied, and patches go through page-locked buffers that are
  reused;
- complex numbers become channels, and are scaled, on the card;
- the gradient runs patch by patch too, so that training a network on a volume
  takes the memory of one pass;
- group norms are fused in any network (``_networks.fused``).
"""

from __future__ import annotations

import contextlib
import copy
import itertools
import math
import time
import weakref
from collections.abc import Sequence
from typing import NamedTuple

import torch
import torch.autograd.forward_ad as fwAD
from torch import nn

from . import _autograd, _keeping, _networks, _reading, _runtime, _stream
from ._autograd import Once, apart
from ._call import extension

__all__ = ["Denoiser"]

_TINY = 1e-12  # so that an image of zeros is not divided by zero
_SCALES = ("peak", "whiten", None)
#: Patches a pass before one did not fit.
_UNLIMITED = 1 << 30
#: The most that was allocated on a card before a pass's own peak was read.
_HIGHEST: dict = {}


def _matrix_units() -> bool:
    """Whether this processor multiplies matrices in bfloat16 (Intel's AMX).  Then
    convolutions are several times as fast in it, with the channels last; without,
    they may be far slower than in float32."""
    known = getattr(torch.cpu, "get_capabilities", dict)()
    return bool(known.get("amx_bf16"))


def _precision(dtype, device: torch.device) -> torch.dtype | None:
    if dtype != "auto":
        return dtype
    if device.type != "cuda":
        return torch.bfloat16 if _matrix_units() else None
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def _count_afresh(device: torch.device) -> None:
    """Resets PyTorch's count of the peak, and remembers what it was."""
    highest = torch.cuda.max_memory_allocated(device)
    _HIGHEST[device] = max(_HIGHEST.get(device, 0), highest)
    torch.cuda.reset_peak_memory_stats(device)


#: Of what the program holds, what patches together in a gradient may take beside it
#: where they are known to be faster.
_TIMED = 0.2

#: ``MOST`` in patches.h.
_MOST = 16

#: What patches and their gradient take of a card, by the arrays that are read from the
#: network: PyTorch's blocks and cuDNN's work space come on top (A40, 16 patches of 32^3
#: through a DRUNet: 1.8 GB of arrays, 2.4 of the card).
_TAKEN = 4 / 3


def _room(device: torch.device) -> int:
    """Bytes that a pass may take for speed alone (``room`` in patches.h)."""
    if device.type != "cuda":
        return extension().room(*_stream.resident())
    highest = max(_HIGHEST.get(device, 0), torch.cuda.max_memory_allocated(device))
    room = extension().room(torch.cuda.memory_allocated(device), highest)
    return min(room, _stream.spare(device))


class _Grid:
    """Where the patches of an image are: they tile it from a shifted corner, and
    continue at the opposite edge."""

    def __init__(self, extent: Sequence[int], patch: Sequence[int], offset) -> None:
        self.extent, self.patch = tuple(extent), tuple(patch)
        axes = []
        for n, p, o in zip(extent, patch, offset, strict=True):
            axis = []
            for start in range(0, n, p):
                fresh = min(p, n - start)  # the rest was in the first patch already
                axis.append((self._pieces(n, min(p, n), start - o), fresh))
            axes.append(axis)
        self.axes = axes
        self.places = list(itertools.product(*axes))

    @staticmethod
    def _pieces(n: int, count: int, start: int) -> list[tuple[slice, slice]]:
        """``count`` entries from ``start`` on, around the edge: slices of the
        image and of the patch."""
        start %= n
        first = min(count, n - start)
        out = [(slice(start, start + first), slice(0, first))]
        if first < count:
            out.append((slice(0, count - first), slice(first, count)))
        return out

    @staticmethod
    def pieces(place):
        """Pairs of what to index the image and the patch with."""
        for parts in itertools.product(*(pieces for pieces, _ in place)):
            image, patch = zip(*parts, strict=True)
            yield (..., *image), (..., *patch)

    def full(self, images: torch.Tensor) -> list[bool]:
        """Whether a patch has anything in an image, for every place and image.  An axis
        at a time, so a few passes for all patches and not one for each."""
        lead = images.dim() - len(self.axes)
        some = images.flatten(1, lead - 1).any(1) if lead > 1 else images != 0
        for k, axis in enumerate(self.axes, 1):
            some = torch.stack(
                [torch.cat([some.narrow(k, i.start, i.stop - i.start) for i, _ in pieces], k).any(k) for pieces, _ in axis],  # fmt: skip # noqa: E501
                k,
            )
        return some.movedim(0, -1).flatten().tolist()

    @staticmethod
    def fresh(place):
        """The same, only for entries that no earlier patch has made."""
        kept = []
        for pieces, fresh in place:
            axis = []
            for i, p in pieces:
                size = min(p.stop, fresh) - p.start
                if size > 0:
                    axis.append((slice(i.start, i.start + size), slice(p.start, p.start + size)))  # fmt: skip # noqa: E501
            kept.append((axis, fresh))
        return _Grid.pieces(kept)


class Denoiser(nn.Module):
    """``net`` applied to complex images, patch by patch, wherever they are.

    ``D(x)`` or ``D(x, sigma)``, on an image or a stack of them, ``(..., *channel
    axes, [frames,] *spatial)``.  As a prior: ``mr.priors.ImplicitPrior(D, sigma)``.
    ``print(D.plan(x))`` says what will run.

    Parameters
    ----------
    net
        Any PyTorch module on real ``(n, channels, [frames,] *patch)``, called as
        ``net(x)`` or ``net(x, sigma)``, and returning the shape it was given.
        The channels are the real parts of all channel axes, then the imaginary
        ones; only the values, if the image is real.  Its weights are used as they
        are and stay its own: on a card, a network that is in host memory is used
        through a half-precision copy, brought up to date when the weights change.
    patch : int or sequence of int, optional
        Extent of the patches along the spatial axes, 64 by default: what the
        network was trained on.  None: the whole image at once.
    spatial : 2 or 3
        How many trailing axes the network works over.
    channels : int
        How many axes in front of those are channels: 1 for a stack of subspace
        coefficients that are denoised together, 0 to denoise each on its own.
    frames : bool
        Whether there is a frame axis between channels and space, which the
        network takes as its own.  It is not cut.
    scale : "peak", "whiten", None, or a number
        What every image is divided by before, and multiplied by after: its
        largest magnitude, so that ``sigma`` is relative to that, or a number.
        ``"whiten"`` makes the channels uncorrelated with unit variance instead,
        for coefficient maps of very different size.
    device : optional
        Where the network runs; a card if there is one.
    dtype : torch.dtype, "auto" or None
        Of the convolutions.  ``"auto"``: bfloat16 on a card that has it, float16
        on one that does not; on the CPU bfloat16 where it has matrix units for it
        (Intel's AMX), else float32.  Norms are always in float32.
    batch : int or "auto"
        Patches in one pass.  ``"auto"`` begins with one and takes more where that is
        a tenth faster and the free memory, less the headroom of ``mr.memory``,
        allows it, on a card and on a processor.  For a gradient, what fits 256 MiB, or
        memory that the encoding has used already.
    randshift : bool
        Move the grid of patches by a random offset at every call, so that seams
        do not stay in one place over the iterations of a solver.
    seed : int
        Of those offsets.
    skip_zero : bool
        Patches of zeros (outside a mask) do not go through the network and stay
        zero.
    fuse : bool
        Run group and instance norms, and the scale, shift and SiLU that follow
        them, as one step.
    recompute : bool, optional
        Keep only the image for the gradient, and run each patch again for it.  By
        default where there is more than one pass.  False records everything, which
        a second derivative or forward mode needs (with ``fuse=False``).
    graphs : "auto" or bool
        On a card, record the kernels of a pass once and launch them together after
        that (a CUDA graph), instead of one by one from Python.  A network that cannot
        be recorded runs as usual.
    channels_last : "auto" or bool
        Store the features of a voxel next to each other.  By itself on a card where
        that is faster, and on the CPU with bfloat16.
        With gradients a card does so in half precision.

    What is ``"auto"`` is timed on the first passes over patches of a shape, and the
    fastest is kept: a card that waits for Python, with small patches or 2-D images,
    gains much from graphs and more patches, a busy one nothing.
    """

    def __init__(
        self,
        net: nn.Module,
        patch: int | Sequence[int] | None = 64,
        *,
        spatial: int = 3,
        channels: int = 0,
        frames: bool = False,
        scale: str | float | None = "peak",
        device: str | torch.device | None = None,
        dtype: torch.dtype | str | None = "auto",
        batch: int | str = "auto",
        randshift: bool = True,
        seed: int = 0,
        skip_zero: bool = True,
        fuse: bool = True,
        recompute: bool | None = None,
        graphs: bool | str = "auto",
        channels_last: bool | str = "auto",
    ) -> None:
        super().__init__()
        if spatial not in (1, 2, 3):
            raise ValueError(f"spatial is 1, 2 or 3, not {spatial}")
        if isinstance(patch, int):
            patch = (patch,) * spatial
        if patch is not None:
            patch = tuple(int(p) for p in patch)
            if len(patch) != spatial or min(patch) < 1:
                raise ValueError(f"patch is {spatial} positive extents, not {patch}")
        if isinstance(scale, str) and scale not in _SCALES:
            raise ValueError(f"scale is one of {_SCALES} or a number, not {scale!r}")
        if batch != "auto" and int(batch) < 1:
            raise ValueError(f"batch is at least 1, not {batch}")
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.net = net
        self.patch, self.spatial = patch, int(spatial)
        self.channels, self.frames = int(channels), bool(frames)
        self.scale = scale
        self.device = _stream._device(torch.device(device))
        self.dtype = _precision(dtype, self.device)
        self.batch = batch if batch == "auto" else int(batch)
        self.randshift, self.skip_zero = bool(randshift), bool(skip_zero)
        self.fuse, self.recompute = bool(fuse), recompute
        for name, v in (("graphs", graphs), ("channels_last", channels_last)):
            if v not in ("auto", True, False):
                raise ValueError(f'{name} is "auto", True or False, not {v!r}')
        self.graphs, self.channels_last = graphs, channels_last
        self._generator = torch.Generator().manual_seed(seed)
        self._order: tuple[int, ...] | None = None  # of the image's axes: see moved
        # The network on the card, of what, and whether its channels are last.
        self._copy: list | None = None
        self._cost: dict[tuple, int] = {}  # bytes a patch of a shape takes in a pass
        self._keeps: dict[tuple, tuple[int, int, int]] = {}  # what its gradient takes
        self._limit: dict[tuple, int] = {}  # patches at once that did fit
        self._pace: dict[tuple, _Pace] = {}  # how passes of a shape are run
        self._recorded: tuple | None = None  # CUDA graphs kept between calls

    # --- the network ---------------------------------------------------------------

    def _apply(self, fn, recurse=True):  # .to(), .cuda(), .half(): not of the copy
        self._copy = self._recorded = None
        return super()._apply(fn, recurse)

    def __getstate__(self):  # copied or saved without the network on the card
        state = self.__dict__.copy()
        state.update(
            _copy=None, _recorded=None, _pace={}, _generator=self._generator.get_state()
        )
        return state

    def __setstate__(self, state):
        super().__setstate__(state)
        generator = torch.Generator()
        generator.set_state(state["_generator"])
        self._generator = generator

    def release(self) -> None:
        """Give back what is kept on the card between calls: the network's copy, and
        CUDA graphs."""
        self._copy = self._recorded = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _on_device(self, training: bool) -> nn.Module:
        """The network on ``device``: itself where it is there or is trained, or a
        copy with its convolutions in half precision."""
        held = [*self.net.parameters(), *self.net.buffers()]
        away = any(t.device != self.device for t in held)
        if not away or training:
            self._copy = None
            return self.net.to(self.device) if away else self.net
        now = [(id(t), t._version, t.data_ptr()) for t in held]
        if self._copy is None or self._copy[1] != (now, self.net.training):
            self._copy = None  # before there are two
            try:
                net = copy.deepcopy(self.net)
            except RuntimeError:  # tensors PyTorch does not copy: hooks, say
                return self.net.to(self.device)
            for m in net.modules():
                if self.dtype and isinstance(m, nn.modules.conv._ConvNd):
                    for p in m.parameters(recurse=False):
                        p.data = p.data.to(self.dtype)
            net = net.to(self.device).requires_grad_(False)
            self._copy = [net, (now, self.net.training), False, None]
        elif self._copy[3] is not None and self._copy[3][0]:  # parked
            for t, host in zip(self._parts(), self._copy[3][2], strict=True):
                t.data = host.to(self.device, non_blocking=True)
            self._copy[3][0] = False
        return self._copy[0]

    def _cast_once(self) -> nn.Module | _Cast:
        """On the CPU, for a call of several passes: the network with the weights of
        its convolutions in half precision already, instead of cast in every pass,
        if that takes little memory."""
        half = self.dtype not in (None, torch.float32)
        if not half or isinstance(self.net, torch.jit.ScriptModule):
            return self.net
        convolutions = [m for m in self.net.modules() if isinstance(m, nn.modules.conv._ConvNd)]  # fmt: skip # noqa: E501
        if 2 * sum(m.weight.numel() for m in convolutions) > _room(self.device):
            return self.net
        last, weights = self._lays_last(self.net), {}
        for name, m in self.net.named_modules():
            if isinstance(m, nn.modules.conv._ConvNd):
                for own, p in m.named_parameters(recurse=False):
                    p = p.detach().to(self.dtype)
                    if last and p.dim() in (4, 5):
                        layout = {4: torch.channels_last, 5: torch.channels_last_3d}
                        p = p.contiguous(memory_format=layout[p.dim()])
                    p = nn.Parameter(p, requires_grad=False)
                    weights[f"{name}.{own}" if name else own] = p
        return _Cast(self.net, weights)

    def _parts(self) -> list:
        """The tensors of the copy."""
        return [*self._copy[0].parameters(), *self._copy[0].buffers()]

    @staticmethod
    def _leaves(size: int, took: float) -> bool:
        return extension().parked(size, took)

    def _park(self, took: float) -> bool:
        """After a call of ``took`` seconds: the network's copy moves to page-locked
        memory, where the encoding that runs next has the card to itself, if it is
        large and its way back is short beside the call."""
        if self._copy is None or self._recorded is not None:
            return False
        size = sum(t.numel() * t.element_size() for t in self._parts())
        if not self._leaves(size, took):
            return False
        last = self._copy[2]
        kept = self._copy[3]
        if kept is None or kept[1] != last:
            try:
                hosts = [torch.empty_like(t, device="cpu", pin_memory=True) for t in self._parts()]  # fmt: skip # noqa: E501
            except RuntimeError:  # no more memory may be page-locked
                return False
            for t, host in zip(self._parts(), hosts, strict=True):
                host.copy_(t.data)
            kept = self._copy[3] = [True, last, hosts]
        count = len(list(self._copy[0].parameters()))
        for i, (t, host) in enumerate(zip(self._parts(), kept[2], strict=True)):
            if i >= count:  # a buffer, which the network may have written
                host.copy_(t.data)
            t.data = host
        kept[0] = True
        return True

    def _layout(self):
        flat = self.spatial + int(self.frames) == 2
        return torch.channels_last if flat else torch.channels_last_3d

    @contextlib.contextmanager
    def _as_run(self):
        """Half precision and fused steps.  Weights are cast where they are used,
        not kept a second time."""
        half = self.dtype not in (None, torch.float32)
        with contextlib.ExitStack() as inside:
            kind = self.device.type
            if half:
                inside.enter_context(torch.autocast(kind, self.dtype, cache_enabled=False))  # fmt: skip # noqa: E501
            script = isinstance(self.net, torch.jit.ScriptModule)
            if self.fuse and not script and not hasattr(self.net, "_orig_mod"):
                inside.enter_context(_networks.fused())
            yield

    @staticmethod
    def _cast_whole(net) -> torch.dtype | None:
        """The type of a network that was cast as a whole (``.half()``), which takes
        nothing else; the copy on a card has norms in float32."""
        held = {p.dtype for p in net.parameters() if p.is_floating_point()}
        whole = held.pop() if len(held) == 1 else torch.float32
        return None if whole == torch.float32 else whole

    def _pass(self, net, x, scaling, sigma, keywords) -> torch.Tensor:
        """Patches ``(n, *channel axes, [frames,] *patch)`` through the network."""
        n, inner = x.shape[0], x.shape[1 + self.channels :]
        if x.is_complex():
            planes = torch.stack([x.real, x.imag], 1).reshape(n, -1, *inner)
        else:
            planes = x.reshape(n, -1, *inner)
        planes = scaling.enter(planes)
        run = net.net if isinstance(net, _Graphed | _Cast) else net
        last = self._lays_last(run) and planes.dim() in (4, 5)
        if last:
            planes = planes.contiguous(memory_format=self._layout())
        given = (planes,) if sigma is None else (planes, sigma)
        cast = self._cast_whole(run)
        if cast is not None:
            given = tuple(v.to(cast) for v in given)
        try:
            with self._as_run():
                made = _networks.computed(net(*given, **keywords))
        except RuntimeError as error:
            if not last or self.channels_last is True or "view size" not in str(error):
                raise
            self._never_last(net)
            return self._pass(net, x, scaling, sigma, keywords)
        if made.shape != planes.shape:
            raise ValueError(
                f"the network returned {tuple(made.shape)} for {tuple(planes.shape)}"
            )
        made = scaling.leave(made.float())
        if x.is_complex():
            made = made.reshape(n, 2, *x.shape[1:])
            return torch.complex(made[:, 0], made[:, 1])
        return made.reshape(x.shape)

    def _lays_last(self, net) -> bool:
        """Whether the network is given the channels of a voxel next to each other."""
        if self._copy is not None and net is self._copy[0]:
            return self._copy[2]
        if self.channels_last != "auto" or self.dtype in (None, torch.float32):
            return self.channels_last is True
        if self.device.type == "cuda":  # convolutions take a fifth less time so
            return True
        return self.dtype == torch.bfloat16 and _matrix_units()

    def _never_last(self, net) -> None:
        """For a network that calls ``view`` on features, which needs them stored
        channel by channel."""
        self.channels_last = False
        if isinstance(net, _Cast):
            net.weights = {k: w.contiguous() for k, w in net.weights.items()}
        self._arranged(net.net if isinstance(net, _Graphed) else net, False)
        for pace in self._pace.values():
            pace.kinds = [kind for kind in pace.kinds if kind != "last"]
            pace.now = pace.now._replace(last=False)
            pace.best = pace.best._replace(last=False)

    # --- one call --------------------------------------------------------------------

    @apart
    def forward(self, x: torch.Tensor, sigma=None, **keywords) -> torch.Tensor:
        """Denoise ``x``: the result has its shape and type and is where it is.

        ``sigma``, the noise level, and other arguments of the network: one for
        all, or tensors with one entry per image of the stack along their first
        axis."""
        return self._call(x, sigma, keywords, None)

    def reach(self, shape: Sequence[int], scaled: bool = False) -> tuple:
        """How far a voxel of the result looks along every axis of an image of
        ``shape``: 0 for not at all, a number of neighbours either way, or None for
        the whole axis.

        Images of a stack are apart, channels and frames are not.  In space it is
        the patch less one voxel, but the whole axis where patches continue at the
        opposite edge (``randshift``, or an extent the patch does not divide), and
        everywhere if the image is divided by its peak or whitened.  ``scaled``:
        once those numbers are known."""
        order = self._order or range(len(shape))
        inner = [shape[order.index(a)] for a in range(len(shape))]
        lead = len(shape) - self.spatial - int(self.frames) - self.channels
        whole = isinstance(self.scale, str) and not scaled
        extent, space = inner[-self.spatial :], []
        for n, p in zip(extent, self.patch or extent, strict=True):
            apart = not whole and p < n and n % p == 0 and not self.randshift
            space.append(p - 1 if apart else None)
        found = [0] * lead + [None] * (len(shape) - lead - self.spatial) + space
        return tuple(found[a] for a in order)

    def moved(self, order: Sequence[int]) -> Denoiser:
        """This denoiser for images whose axes are in another order: ``D.moved(order)
        (x.permute(order))`` is ``D(x).permute(order)``.

        The network sees its patches as before, so any order will do; only the copies
        to and from the image differ.  Weights and what has been measured are shared.
        Noise levels are still one per image of the stack."""
        order = tuple(int(a) for a in order)
        if sorted(order) != list(range(len(order))):
            raise ValueError(f"{order} is no order of {len(order)} axes")
        if self._order is not None:
            if len(order) != len(self._order):
                raise ValueError(f"{len(order)} axes, but {len(self._order)} before")
            order = tuple(self._order[a] for a in order)
        other = copy.copy(self)
        other._order = None if order == tuple(range(len(order))) else order
        return other

    def _stacks(self, rank: int) -> bool:
        """Whether the first axis of images of ``rank`` axes is one of a stack, whose
        images it takes one by one."""
        inside = self.spatial + int(self.frames) + self.channels
        first = 0 if self._order is None else self._order[0]
        return first < rank - inside and self._images_apart()

    def _images_apart(self) -> bool:
        """Whether what one image of a stack becomes does not depend on others."""
        norms = nn.modules.batchnorm._BatchNorm
        return not any(isinstance(m, norms) and m.training for m in self.net.modules())

    def _back(self, x: torch.Tensor) -> torch.Tensor:
        """An image in the order of ``moved`` seen in the network's own."""
        if x.dim() != len(self._order):
            raise ValueError(f"{x.dim()} axes, but an order of {len(self._order)}")
        return x.permute([self._order.index(a) for a in range(x.dim())])

    def _call(self, x, sigma, keywords, out) -> torch.Tensor:
        if self._order is None:
            return self._run(x, sigma, keywords, out)
        if out is None and not torch.is_grad_enabled():
            out = torch.empty_like(x, memory_format=torch.contiguous_format)
        view = None if out is None else self._back(out)
        fresh = out is not x
        made = self._run(self._back(x), sigma, keywords, view, fresh)
        return out if made is view else made.permute(self._order).contiguous()

    def _run(self, x, sigma, keywords, out, fresh: bool = False) -> torch.Tensor:
        """``out``, if given, is where the result may go; ``fresh``: not the image."""
        lead = x.dim() - self.spatial - int(self.frames) - self.channels
        if lead < 0:
            raise ValueError(
                f"the image has {x.dim()} axes, fewer than this denoiser's "
                f"{self.channels} of channels, {int(self.frames)} of frames and "
                f"{self.spatial} of space"
            )
        if not x.numel():
            return x.clone()
        stack = x.shape[:lead]
        flat = x.reshape(-1, *x.shape[lead:])
        n = flat.shape[0]
        if sigma is not None:
            sigma = torch.as_tensor(sigma, dtype=torch.float32).reshape(-1)
            if sigma.numel() not in (1, n):
                raise ValueError(f"{sigma.numel()} noise levels for {n} images")
            sigma = sigma.expand(n)
        else:
            sigma = torch.empty(0)
        grid = self._grid(flat)
        job = _Job(self, flat, grid, sigma, keywords)

        weights = [p for p in self.net.parameters() if p.requires_grad]
        learned = [t for t in keywords.values() if isinstance(t, torch.Tensor) and t.requires_grad]  # fmt: skip # noqa: E501
        graph = torch.is_grad_enabled() and (
            x.requires_grad or sigma.requires_grad or bool(weights or learned)
        )
        ahead = fwAD._current_level >= 0 and fwAD.unpack_dual(x).tangent is not None
        again = self.recompute
        if again is None:
            again = len(grid.places) * n > 1 or _keeping.current() is not None
        if not graph and not ahead:
            into = None
            if out is not None and (fresh or job.may_overwrite()):
                into = out[None] if not lead else out
                with contextlib.suppress(RuntimeError):  # a view, or none
                    into = into.view(flat.shape)
            if into is None or into.shape != flat.shape:
                into, out = torch.empty_like(flat, memory_format=torch.contiguous_format), None  # fmt: skip # noqa: E501
            with torch.no_grad():
                job.run(into)
            if out is not None:
                return out
            made = into
        elif again and not ahead and not learned:
            # Moved before they are recorded, so that the gradients fit them.
            self._on_device(training=True)
            made = _Patched.apply(job, flat, sigma, *weights)
        else:
            made = job.recorded()
        return made.reshape(*stack, *x.shape[lead:])

    def _grid(self, flat: torch.Tensor) -> _Grid:
        extent = flat.shape[-self.spatial :]
        patch = self.patch or extent
        offset = [0] * self.spatial
        if self.randshift:
            offset = [
                int(torch.randint(p, (), generator=self._generator)) if p < n else 0
                for p, n in zip(patch, extent, strict=True)
            ]
        return _Grid(extent, patch, offset)

    def _steady(self) -> Denoiser:
        """This denoiser without random shifts."""
        if not self.randshift:
            return self
        other = copy.copy(self)
        other._copy, other.randshift = self._copy, False
        return other

    def __copy__(self):
        other = type(self).__new__(type(self))
        other.__dict__.update(self.__dict__)
        return other

    # --- how many patches at once ----------------------------------------------------

    def _at_once(self, shape: tuple) -> int:
        """Patches of ``shape`` in one pass: 1 until the first has been measured."""
        limit = self._limit.get(shape, _UNLIMITED)
        if self.batch != "auto":
            return extension().together(self.batch, 1, limit, 0, 0)
        pace, each = self._pace.get(shape), self._each(shape)
        if pace is None or not each:
            return 1
        budget = _stream.budget(self.device)
        return extension().together(0, pace.now.batch, limit, each, budget)

    def _each(self, shape: tuple, last: bool | None = None) -> int:
        """Bytes a patch takes in a pass, 0 before one was measured."""
        if last is None:
            pace = self._pace.get(shape)
            last = pace.now.last if pace else self.channels_last is True
        return self._cost.get((shape, last), 0)

    def _arranged(self, net, last: bool) -> None:
        """The channels of the copy on the card last, or first."""
        if self._copy is None or net is not self._copy[0] or self._copy[2] == last:
            return
        flat = torch.contiguous_format
        for t in [*net.parameters(), *net.buffers()]:
            if t.dim() in (4, 5):
                t.data = t.data.contiguous(memory_format=self._layout() if last else flat)  # fmt: skip # noqa: E501
        self._copy[2] = last

    def _launcher(self, net, shape: tuple, patches: int):
        """``net``, or what launches it from CUDA graphs, for one call."""
        if self.graphs is True:
            return _Graphed(net)
        way = self._pace[shape].now if shape in self._pace else _Way()
        if not way.graph or not self._worth_recording(shape, way.batch, patches):
            return net
        if not self._small(shape, way.batch):
            return _Graphed(net, way.batch)
        state = [t.data_ptr() for t in (*net.parameters(), *net.buffers())]
        now = (id(net), net.training, way, state)
        if self._recorded is None or self._recorded[0] != now:
            self._recorded = None  # before there are two
            self._recorded = now, _Graphed(net, way.batch)
        return self._recorded[1]

    def _small(self, shape: tuple, batch: int) -> bool:
        """Whether a graph may stay on the card between calls."""
        return extension().small(self._each(shape), batch)

    def _worth_recording(self, shape: tuple, batch: int, patches: int) -> bool:
        return extension().recording(self._each(shape), batch, patches)

    def _open(self, shape: tuple, patches: int) -> _Pace:
        """The pace of passes of ``shape``, in a call with this many patches."""
        pace = self._pace.get(shape)
        if pace is None:
            kinds = []
            if self.channels_last == "auto" and self._copy is not None:
                kinds.append("last")
            graphs = self.graphs == "auto" and self.device.type == "cuda"
            if graphs:
                kinds.append("graph")
            if self.batch == "auto":
                kinds.append("batch")
            if graphs:  # which more patches may have made pointless
                kinds.append("plain")
            batch = 1 if self.batch == "auto" else self.batch
            pace = _Pace(kinds, self.channels_last is True, batch)
            self._pace[shape] = pace

        def load() -> _Load:
            limit = self._limit.get(shape, _UNLIMITED)
            budget, room = _stream.budget(self.device), _room(self.device)
            each = self._each(shape, False), self._each(shape, True)
            return _Load(*each, patches, pace.long, limit, budget, room, pace.recording)

        # What a pass takes now is there already, in this count.
        pace.load = load
        long = patches >= _Pace.LONG
        if long or long != pace.long:  # short calls are counted, and timed, together
            pace.passes, pace._times = 0, []
        pace.long = long
        if self.batch == "auto" and not pace.kinds:
            pace.resume()
        return pace

    @contextlib.contextmanager
    def _measured(self, shape: tuple, count: int):
        """Learn what a patch takes in a pass, once per shape and layout."""
        pace = self._pace.get(shape)
        last = pace.now.last if pace else self.channels_last is True
        if self.device.type != "cuda" or (shape, last) in self._cost:
            yield
            return
        before = torch.cuda.memory_allocated(self.device)
        # The peak is counted from here: there is no other way to read one pass's.
        _count_afresh(self.device)
        yield
        peak = torch.cuda.max_memory_allocated(self.device) - before
        self._cost[shape, last] = max(peak // count, 1)

    def plan(self, x: torch.Tensor) -> str:
        """What applying this to ``x`` runs, and where."""
        if self._order is not None:
            x = self._back(x)
        lead = x.dim() - self.spatial - int(self.frames) - self.channels
        extent = x.shape[-self.spatial :]
        patch = self.patch or extent
        count = math.prod(-(-n // p) for n, p in zip(extent, patch, strict=True))
        stack = math.prod(x.shape[:lead])
        shape = (*x.shape[lead : -self.spatial], *patch)
        half = str(self.dtype or torch.float32).removeprefix("torch.")
        apart = x.device.type == "cpu" and self.device.type == "cuda"
        lines = [
            f"denoiser: {type(self.net).__name__} on {self.device}, convolutions in {half}",  # noqa: E501
            f"  {stack} image(s) of {'x'.join(map(str, x.shape[lead:]))} on {x.device}: "  # fmt: skip  # noqa: E501
            f"{stack * count} patches of {'x'.join(map(str, patch))}"
            + (", grid shifted at random" if self.randshift and count > 1 else ""),
        ]
        cost = self._each(shape)
        at_once = self._at_once(shape)
        text = f"  {at_once} patch(es) per pass"
        pace = self._pace.get(shape)
        if self.graphs is True or (pace and pace.now.graph):
            text += ", launched from a CUDA graph"
        cuda = self.device.type == "cuda"
        if pace.now.last if pace and cuda else self._lays_last(self.net):
            text += ", channels last"
        if self.batch == "auto":
            text += (
                " until the first passes are measured"
                if not cost
                else f": {_stream._mib(cost)} each, {_stream._mib(_stream.budget(self.device))} to use"  # noqa: E501
            )
        lines.append(text)
        if apart:
            lines.append("  copies to and from the card overlap the passes")
        if self.fuse:
            lines.append("  norms run fused with the scale, shift and SiLU after them")
        return "\n".join(lines)

    def extra_repr(self) -> str:
        return (
            f"patch={self.patch}, spatial={self.spatial}, channels={self.channels}, "
            f"frames={self.frames}, scale={self.scale!r}, device={self.device}, "
            f"dtype={self.dtype}, batch={self.batch}, randshift={self.randshift}"
        )


# --- bringing images to order one --------------------------------------------------


class _Scaling:
    """What the channels of every image are divided by, one number or a matrix."""

    def __init__(self, how, flat: torch.Tensor, channels: int) -> None:
        self.matrix = None
        flat = flat.detach()
        n = flat.shape[0]
        if how == "whiten":
            self._whiten(flat, channels)
        elif how == "peak":
            peak = torch.stack([torch.linalg.vector_norm(v, math.inf) for v in flat])
            self.scale = peak.float().clamp_min(_TINY)
        else:
            value = 1.0 if how is None else how
            self.scale = torch.as_tensor(value, dtype=torch.float32).expand(n)

    def _whiten(self, flat, channels: int) -> None:
        """bartorch's ``ComplexNet(normalize="whiten")``, a slab at a time."""
        n, count = flat.shape[0], 0
        axes = 1 + channels
        c = math.prod(flat.shape[1:axes]) * (2 if flat.is_complex() else 1)
        total = torch.zeros(n, c, dtype=torch.float64)
        square = torch.zeros(n, c, c, dtype=torch.float64)
        for part in flat.split(max(1, (1 << 20) * flat.shape[axes] // max(flat[0].numel(), 1)), axes):  # fmt: skip # noqa: E501
            planes = part.reshape(n, -1, math.prod(part.shape[axes:]))
            if part.is_complex():
                planes = torch.cat([planes.real, planes.imag], 1)
            total += planes.double().sum(-1).cpu()
            square += (planes.double() @ planes.double().mT).cpu()
            count += planes.shape[-1]
        self.mean = (total / count).float()
        spread = square / count - (total[..., None] / count) * (total[:, None] / count)
        values, V = torch.linalg.eigh(spread)
        least = _TINY * values.amax(-1, keepdim=True).clamp_min(_TINY)
        values = values.clamp_min(least)
        self.matrix = (V * values.rsqrt()[:, None] @ V.mT).float()
        self.inverse = (V * values.sqrt()[:, None] @ V.mT).float()

    def of(self, which: Sequence[int], device) -> _Scaling:
        """For the patches of the images ``which``, on ``device``."""
        other = object.__new__(_Scaling)
        at = torch.as_tensor(which)
        for name, value in vars(self).items():
            if value is not None:
                value = value[at.to(value.device)].to(device)
            setattr(other, name, value)
        return other

    @staticmethod
    def _mix(matrix, planes):
        n, c = planes.shape[:2]
        return (matrix @ planes.reshape(n, c, -1)).reshape(planes.shape)

    def _wide(self, v, planes):
        return v.reshape(*v.shape, *(1,) * (planes.dim() - v.dim()))

    def enter(self, planes):
        if self.matrix is None:
            return planes / self._wide(self.scale, planes)
        return self._mix(self.matrix, planes - self._wide(self.mean, planes))

    def leave(self, planes):
        if self.matrix is None:
            return planes * self._wide(self.scale, planes)
        return self._mix(self.inverse, planes) + self._wide(self.mean, planes)


# --- the passes ---------------------------------------------------------------------


class _Job:
    """One call: images ``(n, ...)`` and the patches to take from them."""

    def __init__(self, owner: Denoiser, flat, grid: _Grid, sigma, keywords) -> None:
        self.owner, self.grid, self.keywords = owner, grid, keywords
        self.n = flat.shape[0]
        self.scaling = _Scaling(owner.scale, flat, owner.channels)
        self.flat, self.sigma = flat, sigma
        patch = grid.patch
        self.shape = (*flat.shape[1 : -len(patch)], *patch)
        self.type = torch.complex64 if flat.is_complex() else torch.float32
        self.units = [(i, place) for place in grid.places for i in range(self.n)]
        self.wanted: list = []  # patches that stay recorded, and what that is
        self.graphs: list = []  # with the patches of each
        self.together = 1  # patches in one recorded pass
        self.chosen = False  # by what there was room for

    def may_overwrite(self) -> bool:
        """Whether no patch reads what another has written."""
        return all(n % p == 0 for n, p in zip(self.grid.extent, self.grid.patch, strict=True))  # fmt: skip # noqa: E501

    def random(self) -> bool:
        """Whether the network draws random numbers."""
        kinds = nn.modules.dropout._DropoutNd
        return any(isinstance(m, kinds) and m.training for m in self.owner.net.modules())  # fmt: skip # noqa: E501

    # What one pass is given besides the patches.
    def _arguments(self, which: Sequence[int], sigma):
        device = self.owner.device
        at = torch.as_tensor(which)

        def pick(v):
            if not isinstance(v, torch.Tensor):
                return v
            if v.dim() and v.shape[0] == self.n:
                v = v[at.to(v.device)]
            return v.to(device)

        level = None if not sigma.numel() else pick(sigma)
        return level, {k: pick(v) for k, v in self.keywords.items()}

    def _through(self, net, patches, which, sigma):
        level, keywords = self._arguments(which, sigma)
        scaling = self.scaling.of(which, self.owner.device)
        return self.owner._pass(net, patches, scaling, level, keywords)

    def _take(self, flat, unit, into) -> None:
        i, place = unit
        if any(p > n for n, p in zip(self.grid.extent, self.grid.patch, strict=True)):
            into.zero_()
        for image, patch in self.grid.pieces(place):
            if flat.dim() > into.dim() + 1:  # as ``_rough`` leaves it
                torch.view_as_real(into[patch]).copy_(flat[i][(*image, slice(None))])
            else:
                into[patch] = flat[i][image]

    def _put(self, unit, made, out) -> None:
        i, place = unit
        for image, patch in self.grid.fresh(place):
            out[i][image] = made[patch]

    def _clear(self, unit, out) -> None:
        for image, _ in self.grid.fresh(unit[1]):
            out[unit[0]][image] = 0

    def _net(self, left: int):
        """The network for passes without derivatives, with ``left`` patches to go."""
        owner = self.owner
        net = owner._on_device(training=False)
        if owner.device.type != "cuda":
            return owner._cast_once() if left > 1 else net
        if self.pace is None:
            owner._arranged(net, owner.channels_last is True)
        else:
            owner._arranged(net, self.pace.now.last)
        if self.random():  # numbers from a recorded generator are its own
            return net
        return owner._launcher(net, self.shape, left)

    def run(self, out: torch.Tensor) -> None:
        """All patches, without recording anything.  ``out`` may be the images."""
        owner = self.owner
        self.pace = None
        cuda = owner.device.type == "cuda"
        start = time.perf_counter()
        if not self.random():
            owner._on_device(training=False)
            self.pace = owner._open(self.shape, len(self.units))
        net = self._net(len(self.units))
        with _networks.ready(learned=False):
            if self.flat.device.type == "cpu" and cuda:
                self._streamed(net, out)
            else:
                self._in_place(net, out)
        for units in _groups(self.wanted, self.together):
            net = owner._on_device(training=True)
            made = self._record(net, units, self.sigma, self.needs)
            self.graphs.append((units, made))
            for unit, part in zip(units, made[2].detach(), strict=True):
                self._put(unit, part.to(out.device), out)
        # The network's activations stay with PyTorch otherwise, while the encoding
        # that runs next needs the card (mri2qmap denoiser.py).  Little is not worth
        # the wait.
        if cuda and not owner._small(self.shape, owner._at_once(self.shape)):
            net = None  # a graph gives its memory back only once it is dropped
            if len(self.units) >= _Pace.LONG:
                torch.cuda.current_stream(owner.device).synchronize()
                owner._park(time.perf_counter() - start)
            torch.cuda.empty_cache()

    def _read_cost(self) -> None:
        """What a patch takes in a pass on a processor, which has no count of its
        peak: read from the network, once per shape."""
        owner = self.owner
        if owner.device.type == "cuda" or (self.shape, False) in owner._cost:
            return
        found = _reading.read(
            lambda x, level: self._through(owner.net, x, [self.units[0][0]], level),
            self._inputs(self.units[:1], self.sigma, (False, False)),
            [*owner.net.parameters(), *owner.net.buffers()],
            gradient=False,
        )
        owner._cost[self.shape, False] = 0 if found is None else max(found.peak, 1)

    def _in_place(self, net, out: torch.Tensor) -> None:
        """Images where the network is."""
        owner = self.owner
        todo = [unit for unit in self._full(out) if unit not in self.wanted]
        at = 0
        while at < len(todo):
            units = todo[at : at + owner._at_once(self.shape)]
            if self.pace:
                self.pace.start(owner.device)
            for unit, part in self._attempt(net, units):
                self._put(unit, part, out)
            at += len(units)
            if self.pace and self.pace.kinds and self.pace.passes >= _Pace.SETTLE:
                self._read_cost()  # before anything is decided by it
            changed = self.pace and self.pace.stop(owner.device, len(units), net)
            if changed and owner.device.type == "cuda":
                net = self._net(len(todo) - at)

    def _full(self, out=None) -> list:
        """The units whose patches are not all zero; ``out`` is cleared at the rest."""
        if not self.owner.skip_zero:
            return self.units
        kept, flat = [], self.flat
        if flat.dim() > 1 + len(self.shape):  # as ``_rough`` leaves it
            flat = flat.any(-1)
        for unit, full in zip(self.units, self.grid.full(flat), strict=True):
            if full:
                kept.append(unit)
            elif out is not None:
                self._clear(unit, out)
        return kept

    def _rough(self, flat: torch.Tensor) -> torch.Tensor | None:
        """The images as the network takes them, real and imaginary parts in bfloat16,
        or None where it is given more than that.  Its gradient is then taken at the
        same numbers, and half as much waits for it and crosses."""
        from . import _native  # which calls denoisers

        whole = self.owner._cast_whole(self.owner._on_device(training=True))
        half = torch.bfloat16 in (self.owner.dtype, whole)
        plain = self.type == flat.dtype == torch.complex64
        plain = plain and _native.halves()
        if (
            not half
            or not plain
            or not _leaves(flat)
            or self.scaling.matrix is not None
        ):
            return None
        return torch.view_as_real(flat.resolve_conj()).to(torch.bfloat16)

    def _gather(self, units, device) -> torch.Tensor:
        x = torch.empty(len(units), *self.shape, dtype=self.type, device=self.flat.device)  # fmt: skip # noqa: E501
        for unit, into in zip(units, x, strict=True):
            self._take(self.flat, unit, into)
        return x.to(device)

    def _attempt(self, net, units):
        """One pass, or two halves of it where the card is too full."""
        which = [i for i, _ in units]
        try:
            with self.owner._measured(self.shape, len(units)):
                x = self._gather(units, self.owner.device)
                return list(zip(units, self._through(net, x, which, self.sigma), strict=True))  # fmt: skip # noqa: E501
        except torch.OutOfMemoryError as error:
            if len(units) == 1:
                raise torch.OutOfMemoryError(self._advice()) from error
        torch.cuda.empty_cache()
        half = len(units) // 2
        self.owner._limit[self.shape] = half
        return self._attempt(net, units[:half]) + self._attempt(net, units[half:])

    def _advice(self) -> str:
        patch = "x".join(map(str, self.grid.patch))
        return (
            f"one patch of {patch} does not fit through the network on "
            f"{self.owner.device}; a smaller patch would"
        )

    def _streamed(self, net, out: torch.Tensor) -> None:
        """Images in host memory, the network on a card, two passes in flight.

        While one runs, the next is gathered into page-locked memory and copied up
        on a stream of its own, and the one before is put in its place.  Everything
        goes through two buffers each way.  (bartorch ``Patchwise._overlapped``.)
        """
        owner, device = self.owner, self.owner.device
        units = iter([unit for unit in self.units if unit not in self.wanted])
        compute = torch.cuda.current_stream(device)
        copies = torch.cuda.Stream(device)
        slots: list[dict] = [{}, {}]
        turn, size = 0, 0

        def settle(slot) -> None:
            """Wait for the pass of a slot, and put its patches in their places."""
            if slot.get("units"):
                slot["done"].synchronize()
                for unit, made in zip(slot["units"], slot["down"], strict=False):
                    self._put(unit, made, out)
                slot["units"] = []

        def fill(up) -> list:
            taken: list = []
            for unit in units:
                into = up[len(taken)]
                self._take(self.flat, unit, into)
                if owner.skip_zero and not bool(into.any()):  # fmt: skip # noqa: E501
                    self._clear(unit, out)
                    continue
                taken.append(unit)
                if len(taken) == len(up):
                    break
            return taken

        while True:
            slot = slots[turn % 2]
            settle(slot)
            wanted = owner._at_once(self.shape)
            if wanted != size:  # after the first pass, usually
                for s in slots:
                    settle(s)
                compute.synchronize()
                size = wanted
                for s in slots:
                    s.clear()
                    for name in ("up", "down"):
                        s[name] = torch.empty(size, *self.shape, dtype=self.type, pin_memory=True)  # fmt: skip # noqa: E501
                    s["card"] = torch.empty(size, *self.shape, dtype=self.type, device=device)  # fmt: skip # noqa: E501
                # Memory PyTorch hands out may still be in use by work queued before.
                copies.wait_stream(compute)
                slot = slots[turn % 2]
            taken = fill(slot["up"])
            if not taken:
                break
            count = len(taken)
            with torch.cuda.stream(copies):
                if "done" in slot:
                    copies.wait_event(slot["done"])
                slot["card"][:count].copy_(slot["up"][:count], non_blocking=True)
            compute.wait_stream(copies)
            made = None
            if self.pace:
                self.pace.start(device)
            try:
                with owner._measured(self.shape, count):
                    made = self._through(net, slot["card"][:count], [i for i, _ in taken], self.sigma)  # fmt: skip # noqa: E501
            except torch.OutOfMemoryError as error:
                if count == 1:
                    raise torch.OutOfMemoryError(self._advice()) from error
            if made is None:  # in parts, and smaller passes from here on
                compute.synchronize()
                for unit, part in self._attempt(net, taken):
                    self._put(unit, part, out)
            else:
                slot["down"][:count].copy_(made, non_blocking=True)
                slot["done"] = compute.record_event()
                slot["units"] = taken
            del made
            turn += 1
            if self.pace and self.pace.stop(device, count, net):
                compute.synchronize()  # nothing in flight uses what is dropped
                net = self._net(len(self.units))
        for slot in slots:
            settle(slot)

    # --- with derivatives -------------------------------------------------------------

    def keep(self, plan, needs, weights) -> None:
        """Decides which patches stay recorded until the gradient: ``plan`` is that
        of all iterations of an unrolled network, None outside of one."""
        self.wanted, self.graphs, self.together, self.chosen = [], [], 1, False
        if self.random():  # the patches meet the same numbers one by one
            return
        if plan is not None:
            plan.done += 1
        elif self.owner.batch == 1:
            return
        self.needs, units = needs, self._full()
        if not units:
            return
        kept, inside, more = self._kept(units[0])
        size = sum(w.numel() * w.element_size() for w in weights)
        self.together = self._recorded_at_once(inside + kept + size, more)
        self.chosen = True
        if plan is not None:
            image = self.flat.numel() * self.flat.element_size()
            inside += (self.together - 1) * max(more - kept, 0)
            most = plan.grant(len(units), kept, inside, image, size)
            self.wanted = units[len(units) - most :]

    def _recorded_at_once(self, first: int, more: int) -> int:
        """Patches in one pass and its gradient on a card, which small ones do not
        fill: one takes ``first`` bytes, and each of the others ``more``."""
        owner = self.owner
        limit = owner._limit.get(("recorded", self.shape), _UNLIMITED)
        pace = owner._pace.get(self.shape)
        if owner.device.type != "cuda" and owner.batch == "auto":
            # Of a processor's caches and threads the passes without a gradient know.
            limit = min(limit, pace.best.batch if pace else 1)
        asked = 0 if owner.batch == "auto" else owner.batch
        if asked:
            return extension().recorded(asked, limit, first, more, 0, 0)

        spare = None
        if owner.device.type == "cuda":
            spare = int(_stream.spare(owner.device) / _TAKEN)
            # Before fewer go together than ever do, what solves keep goes.
            if spare < first + (min(limit, _MOST) - 1) * more:
                if _runtime.release_scratch(owner.device):
                    spare = int(_stream.spare(owner.device) / _TAKEN)

        def fit(limit: int, room: int) -> int:  # the first has to run anyway
            budget = _stream.budget(owner.device)
            if spare is not None:  # and takes of what there is to spare
                room = max(min(room, spare - first), 0)
            return extension().recorded(0, limit, first, more, first + room, budget)

        found = fit(limit, _room(owner.device))
        if owner.device.type == "cuda" and pace:
            # As many as a pass without a gradient was timed to be faster with may take
            # more: the gradient, of a network that runs twice, has most of the time
            # (A40, DRUNet, 256^3 on 8 GB: a step takes 153 s with 2, 102 with 8).
            held = torch.cuda.memory_allocated(owner.device)
            found = max(found, fit(min(limit, pace.best.batch), int(_TIMED * held)))
        return found

    def _kept(self, unit) -> tuple[int, int, int]:
        """The bytes a recorded patch keeps, those its gradient takes besides, and
        what one more patch in the same pass adds to both."""
        owner, key = self.owner, (self.shape, self.type, *self.needs)
        if key not in owner._keeps:
            net = owner._on_device(training=True)
            own = [*net.parameters(), *net.buffers()]

            def read(count: int):
                return _reading.read(
                    lambda x, level: self._through(net, x, [unit[0]] * count, level),
                    self._inputs([unit] * count, self.sigma, self.needs),
                    own,
                )

            one = read(1)
            if one is None:  # its operations cannot be followed without values
                self._record(net, [unit], self.sigma, self.needs)
                owner._keeps[key] = self.cost, self.cost // 2, 2 * self.cost
            else:
                two = read(2) if owner.batch == "auto" or owner.batch > 1 else None
                more = 2 * one.kept if two is None else two.peak - one.peak
                ends = 2 * _bytes_of(self.shape, self.type)
                inside = max(one.peak - one.kept, 0)
                owner._keeps[key] = one.kept + ends, inside, max(more, 0) + ends
        return owner._keeps[key]

    def _inputs(self, units, sigma, needs):
        x = self._gather(units, self.owner.device).requires_grad_(needs[0])
        return x, sigma.detach().requires_grad_(needs[1])

    def _record(self, net, units, sigma, needs):
        """Patches through the network, recorded: what goes in, and what comes out."""
        x, level = self._inputs(units, sigma, needs)
        with torch.enable_grad(), _networks.lean() as kept:
            made = self._through(net, x, [i for i, _ in units], level)
        size = kept.kept([*net.parameters(), *net.buffers()])
        size += sum(t.numel() * t.element_size() for t in (x, made))
        self.cost = size // len(units)
        return x, level, made

    def recorded(self) -> torch.Tensor:
        """All patches, with everything recorded for the derivatives."""
        net = self.owner._on_device(training=True)
        home, whole = self.flat.device, self.flat.shape
        places, parts = [], []
        for i, place in self._full():
            pieces = list(self.grid.pieces(place))
            x = _Assembled.apply(
                (1, *self.shape),
                [(0, *patch) for _, patch in pieces],
                self.type,
                home,
                *(self.flat[(i, *image)] for image, _ in pieces),
            )
            made = self._through(net, x.to(self.owner.device), [i], self.sigma)[0]
            for image, patch in self.grid.fresh(place):
                places.append((i, *image))
                parts.append(made[patch].to(home, self.type))
        return _Assembled.apply(whole, places, self.type, home, *parts).to(self.flat.dtype)  # fmt: skip # noqa: E501

    def pull(self, g: torch.Tensor, flat, sigma, weights, needs, totals=None, spent=False):  # fmt: skip # noqa: E501
        """The gradients for ``g``: every patch runs again, and back.  Those of the
        weights are added to ``totals``, of the calls behind this one.  If nobody
        needs ``g`` any more (``spent``) and no patches overlap, those of the images
        are written into it, a pass at a time."""
        owner = self.owner
        self.flat = flat
        net = owner._on_device(training=True)
        over = spent and needs[0] and self.may_overwrite()
        dx = (g if over else torch.zeros_like(g)) if needs[0] else None
        dsigma = torch.zeros_like(sigma) if needs[1] else None
        totals = totals or [None] * len(weights)
        own = self.weights[
            : len(weights)
        ]  # not as unpacked, which may be other objects
        if owner.device.type == "cuda":
            # Side by side, before any activation.  Where the first pass made them
            # they could each hold on to a large block of PyTorch's, long after the
            # rest of it is free.
            homes = [torch.empty_like(w) if t is None else None for w, t in zip(own, totals, strict=True)]  # fmt: skip # noqa: E501
        else:
            homes = [None] * len(own)
        # What is kept goes first, and its memory with it.
        there = {id(unit) for units, _ in self.graphs for unit in units}
        todo = [unit for unit in self._full(g if over else None) if id(unit) not in there]  # fmt: skip # noqa: E501
        passes = [(units, made, set()) for units, made in self.graphs]
        self.graphs = []
        if self.chosen and todo:  # what there is now, not when the image was made
            kept, inside, more = self._kept(todo[0])
            self.together = self._recorded_at_once(inside + kept, more)
        groups = _groups(todo, self.together)
        passes += [(units, None, set()) for units in groups]
        with _networks.ready(learned=True, use=len(groups) > 1) as ready:
            self._passes_back(passes, net, g, sigma, weights, needs, own, totals, homes, dx, dsigma)  # fmt: skip # noqa: E501
            numbers = {id(w): i for i, w in enumerate(own)}
            for weight, more in ready.finish() if ready else ():
                i = numbers[id(weight)]
                totals[i] = more if totals[i] is None else totals[i].add_(more)
        return dx, dsigma, totals

    def _passes_back(self, passes, net, g, sigma, weights, needs, own, totals, homes, dx, dsigma) -> None:  # fmt: skip # noqa: E501
        """The passes of ``pull``, each forward and back, or in parts where the card is
        too full."""
        owner = self.owner
        while passes:
            units, kept, summed = passes.pop(0)
            try:
                with _networks.adding(own, totals, summed, homes):
                    parts = self._back(net, units, kept, g, sigma, weights, needs)
            except torch.OutOfMemoryError as error:
                if len(units) == 1:
                    raise torch.OutOfMemoryError(self._advice()) from error
                parts = None
            kept = None
            if parts is None:  # one at a time from here on
                torch.cuda.empty_cache()
                owner._limit["recorded", self.shape] = 1
                # What these patches gave some weights is in the sum: not again.
                left = [([unit], None, set(summed)) for unit in units]
                for more, k, at in passes:
                    if k is None:
                        left += [([unit], None, set(at)) for unit in more]
                passes = [p for p in passes if p[1] is not None] + left
                continue
            if needs[0]:
                part = parts.pop(0)
                if part is not None:
                    for (i, place), one in zip(units, part.to(dx.device), strict=True):
                        for image, patch in self.grid.pieces(place):
                            if dx is g:
                                dx[i][image] = one[patch]
                            else:
                                dx[i][image] += one[patch]
                elif dx is g:
                    for unit in units:
                        self._clear(unit, dx)
            if needs[1]:
                part = parts.pop(0)
                if part is not None:
                    dsigma += part.to(dsigma.device)

    def _back(self, net, units, kept, g, sigma, weights, needs) -> list:
        """The gradients of one pass, None where there is none."""
        x, level, made = kept or self._record(net, units, sigma, needs)
        wrt = [x] * needs[0] + [level] * needs[1] + list(weights)
        if _networks._Ready.now is not None:
            wrt += _networks._Ready.now.leaves()
        if not made.requires_grad:
            return [None] * len(wrt)
        back = torch.zeros(len(units), *self.shape, dtype=self.type, device=g.device)
        for (i, place), into in zip(units, back, strict=True):
            for image, patch in self.grid.fresh(place):
                into[patch] = g[i][image].to(self.type)
        # As it ran: a network may run parts of itself again (checkpoints).
        with self.owner._as_run():
            back = back.to(self.owner.device)
            return list(torch.autograd.grad(made, wrt, back, allow_unused=True))


def _groups(units: list, size: int) -> list[list]:
    return [units[at : at + size] for at in range(0, len(units), size)]


def _bytes_of(shape: Sequence[int], dtype: torch.dtype) -> int:
    return math.prod(shape) * dtype.itemsize


class _Cast:
    """A network run with other weights in the place of some of its own."""

    def __init__(self, net: nn.Module, weights: dict[str, torch.Tensor]) -> None:
        self.net, self.weights = net, weights

    def __call__(self, *inputs, **keywords):
        return torch.func.functional_call(self.net, self.weights, inputs, keywords)


class _Way(NamedTuple):
    """How passes are run: patches in one, from a CUDA graph, channels last."""

    batch: int = 1
    graph: bool = False
    last: bool = False


class _Load(NamedTuple):
    """What a patch takes in a pass and what there is (``Load`` in patches.h)."""

    flat: int = 0  # bytes of a patch, 0 before one was measured
    last: int = 0  # with the channels last
    patches: int = 1  # of this call
    long: bool = False  # whether passes are timed together
    limit: int = _UNLIMITED  # patches a pass, after one that did not fit
    budget: int = 1 << 62  # bytes that may be planned with
    room: int = 256 << 20  # bytes that need no asking
    recording: float = 0.0  # seconds that the graph just timed took to record


#: Changes of a way by their numbers in patches.h (``Change``).
_CHANGES = "last", "graph", "batch", "plain"


class _Pace:
    """Finds how to run passes over patches of one shape, by timing the passes that
    are needed anyway: one change at a time, kept if it was worth its memory.  Here
    is the clock; what is worth it and what comes next: runtime/common/patches.h."""

    LONG = 6  # passes in a call from which they are timed together, as they overlap
    SETTLE = 2  # passes before a clock starts: kernels load, libraries set up

    def __init__(self, kinds: Sequence[str], last=False, batch: int = 1) -> None:
        self.kinds = list(kinds)
        self.now = self.best = _Way(batch, last=last)
        self.rate = None  # patches per second, the best way
        self.tried = batch  # the most patches in a pass that was timed
        self.long, self.load, self.recording = False, _Load, 0.0
        self.passes, self._times, self._since, self._made = 0, [], 0.0, 0

    # Only the clock touches the card, and only until the best way is known.
    @staticmethod
    def _clock(device) -> float:
        if device.type == "cuda":
            torch.cuda.current_stream(device).synchronize()
        return time.perf_counter()

    def start(self, device) -> None:
        if self.kinds and not self.long and self.passes >= self.SETTLE:
            self._since = self._clock(device)

    def stop(self, device, patches: int, net=None) -> bool:
        """After a pass: true if the next is to be run in another way."""
        if not self.kinds:
            return False
        if isinstance(net, _Graphed):
            self.recording = net.took
            if net.failed:
                return self._judge(0.0)
        if patches != self.now.batch:
            # The last ones of a call, or too little memory.
            self.passes = 0 if self.long else self.passes
            return False
        self.passes += 1
        if self.long:
            if self.passes == self.SETTLE:
                self._since = self._clock(device)
            if self.passes < self.LONG:
                return False
            took = self._clock(device) - self._since
            return self._judge((self.LONG - self.SETTLE) * patches / took)
        if self.passes > self.SETTLE:
            self._times.append(self._clock(device) - self._since)
        if len(self._times) < 3:
            return False
        return self._judge(patches / min(self._times))

    def _judge(self, rate: float) -> bool:
        """What was tried ran at ``rate``: keep it or not, and try the next."""
        was = self.now
        self.tried = max(self.tried, was.batch)
        left = tuple(map(_CHANGES.index, self.kinds))
        known = -1.0 if self.rate is None else self.rate
        return self._follow(
            extension().judged(left, was, self.best, known, rate, self.load())
        )

    def resume(self) -> bool:
        """Whether there is room by now for more patches than were tried."""
        if self.rate is None:
            return False
        return self._follow(
            extension().resumed(self.best, self.rate, self.tried, self.load())
        )

    def _follow(self, found) -> bool:
        was = self.now
        left, now, best, self.rate = found
        self.kinds = [_CHANGES[i] for i in left]
        self.now, self.best = _Way(*now), _Way(*best)
        self.passes, self._times = 0, []
        return self.now != was


class _Graphed:
    """The network launched from a CUDA graph for every shape of input.  One holds
    the activations of a pass.  (mri2qmap ``denoiser.py``, ``_Graphed``.)"""

    def __init__(self, net, size: int | None = None) -> None:
        """``size``: patches in a pass that is recorded, the first time it is seen.
        None: any, the second time."""
        self.net, self.seen = net, {}
        self.size, self.failed = size, False
        self.took = 0.0  # seconds to record one, in which the card waits

    def __call__(self, *inputs, **keywords):
        given = [*inputs, *keywords.values()]
        if self.failed or not all(isinstance(t, torch.Tensor) for t in given):
            return self.net(*inputs, **keywords)
        if self.size not in (None, inputs[0].shape[0]):
            return self.net(*inputs, **keywords)
        key = tuple((t.shape, t.stride(), t.dtype) for t in given)
        key = (*key, *keywords)
        if key not in self.seen:  # libraries set themselves up in the first pass
            self.seen[key] = None
            if self.size is None:
                return self.net(*inputs, **keywords)
        if self.seen[key] is None:
            self.seen[key] = self._record(given, len(inputs), keywords)
            if self.failed:
                return self.net(*inputs, **keywords)
        graph, held, out = self.seen[key]
        for into, t in zip(held, given, strict=True):
            into.copy_(t)
        graph.replay()
        return out  # overwritten by the next pass, after it was copied

    def _record(self, given, count: int, keywords):
        """Some networks cannot be: those that copy from the host, or whose next step
        depends on a value."""
        start = time.perf_counter()
        held = [t.clone() for t in given]
        stream = torch.cuda.current_stream(held[0].device)
        try:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, capture_error_mode="thread_local"):
                names = dict(zip(keywords, held[count:], strict=True))
                out = _networks.computed(self.net(*held[:count], **names))
        except RuntimeError as error:
            torch.cuda.set_stream(stream)
            if isinstance(error, torch.OutOfMemoryError) and self.size is None:
                raise
            self.failed = True
            return None
        self.took = time.perf_counter() - start
        return graph, held, out


class _Assembled(torch.autograd.Function):
    """Zeros of ``shape`` with the parts written at their places, which do not overlap.

    Writing them into slices one by one would record a step for each, whose
    gradient copies the whole array.  Those steps also add to a table of PyTorch's
    engine that its thread for another device may be reading: now and then
    ``RuntimeError: unordered_map::at`` (PyTorch 2.14.1, functions/tensor.cpp,
    ``CopySlices::update_exec_info``; bench/autograd_map_at.py)."""

    @staticmethod
    def forward(shape, places, dtype, device, *parts):
        out = torch.zeros(shape, dtype=dtype, device=device)
        for place, part in zip(places, parts, strict=True):
            out[place] = part
        return out

    @staticmethod
    def setup_context(ctx, given, _out):  # apart, as torch.func asks
        ctx.made = given[:4]

    @staticmethod
    def backward(ctx, g):
        needs = ctx.needs_input_grad[4:]
        places = ctx.made[1]
        parts = (g[p] if n else None for p, n in zip(places, needs, strict=True))
        return None, None, None, None, *parts

    @staticmethod
    def jvp(ctx, _shape, _places, _dtype, _device, *tangents):
        shape, places, dtype, device = ctx.made
        some = [(p, t) for p, t in zip(places, tangents, strict=True) if t is not None]
        return _Assembled.apply(shape, [p for p, _ in some], dtype, device, *(t for _, t in some))  # fmt: skip # noqa: E501


#: By network: its last call that has a gradient to give.
_LAST: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _leaves(t: torch.Tensor) -> bool:
    """Whether images wait in host memory for their gradient (``_stream.aside``)."""
    return t.is_cuda and _stream.large(t)


class _Patched(Once):
    """All patches of a call.  Only the images are kept for the gradient, which
    runs the network again on one patch after another (checkpointing), or on a few
    at a time where a card has room for them."""

    @staticmethod
    def forward(ctx, job: _Job, flat, sigma, *weights):
        ctx.cpu = torch.get_rng_state()  # dropout is the same the second time
        cuda = job.owner.device.type == "cuda"
        ctx.cuda = torch.cuda.get_rng_state(job.owner.device) if cuda else None
        ctx.job = job
        job.flat, job.sigma, job.weights = flat, sigma, weights
        batch = job.owner.batch
        if job.random():  # then the patches must meet the same numbers again
            job.owner.batch = 1
        try:
            out = torch.empty_like(flat, memory_format=torch.contiguous_format)
            needs = [bool(v) for v in ctx.needs_input_grad[1:3]]
            job.keep(_keeping.current(), needs, weights)
            with contextlib.nullcontext() if cuda else _runtime.heap_returned():
                job.run(out)
        finally:
            job.owner.batch = batch
        job.flat = job.sigma = None
        ctx.weights, ctx.done = [id(w) for w in weights], False
        # Weak, or a training step would hold the images of all before it.
        net, ctx.behind = job.owner.net, None
        ctx.before, _LAST[net] = _LAST.get(net), weakref.ref(ctx)
        ctx.place = flat.device  # another's gradients run in another thread
        ctx.unseen = _autograd.is_unseen()
        size = flat.numel() * flat.element_size()
        rough = job._rough(flat)
        ctx.aside = _stream.aside(flat if rough is None else rough, size)
        ctx.save_for_backward(None if ctx.aside is not None else flat, sigma, *weights)
        return out

    @staticmethod
    def backward(ctx, g):
        from . import _tape  # which describes solvers that call denoisers

        flat, sigma, *weights = ctx.saved_tensors
        if flat is None:
            flat = _stream.fetched(ctx.aside, g.device)
        device = ctx.job.owner.device
        cuda = [device] if ctx.cuda is not None else []
        with torch.random.fork_rng(devices=cuda):
            torch.set_rng_state(ctx.cpu)
            if cuda:
                torch.cuda.set_rng_state(ctx.cuda, device)
            needs = [bool(v) for v in ctx.needs_input_grad[1:3]]
            learns = _autograd.learning()
            wanted = weights if learns else []
            needs[1] &= learns
            behind, ctx.behind, ctx.done = ctx.behind, None, True
            with contextlib.nullcontext() if cuda else _runtime.heap_returned():
                if cuda:  # what a solve left has other sizes than activations
                    _stream.tidy(device)
                spent = ctx.unseen and _tape.alone(g)
                made = ctx.job.pull(g, flat, sigma, wanted, needs, behind, spent)
                if cuda:
                    _stream.tidy(device)
        ctx.job.flat = None
        dx, dsigma, totals = made
        # The iterations of a network share its weights: one sum for all of them goes
        # from call to call, where PyTorch would hold a sum and a term.
        before = None if ctx.before is None else ctx.before()
        same = before is not None and before.weights == ctx.weights
        same = same and before.place == ctx.place
        if learns and same and not before.done:
            if torch._C._will_engine_execute_node(before):
                before.behind, totals = totals, [None] * len(weights)
        return None, dx, dsigma, *(totals if learns else [None] * len(weights))
