"""The Toeplitz normal through bartorch's pair kernels, on an NVIDIA card.

``paired_cuda.so`` is bartorch's ``src/csrc/ops/paired.cu`` and
``paired_rank.cu`` (copies in runtime/cuda/paired/ops): cuFFTDx kernels in
which the two frequency sets that differ only along x share their transforms
along z and y, so eight sets cost 20 passes over a volume instead of 48.
They exist for the cubic grids and numbers of coefficients the library was
built for, against a real function; ``takes`` says whether a case is one.

Measured on an RTX 4060 (4 coils, 192^3): 72 ms against 247 ms for the
generated set kernels, the same result to 5e-7.  The octet kernels
(``Octet``, one coefficient, axes that need not be equal) measured 65.7 ms
there, 40.5 against 107 ms at 128x160x192 and 1.2 against 3.4 ms at 64^3,
so they come first where there is no basis.  So they are the default
where they exist and their eight sets fit half of the memory budget;
``toeplitz="pairs"`` or ``"sets"`` decides by hand.
"""

from __future__ import annotations

import ctypes
import functools
import math

import torch

from ._linop import LinearOperator
from ._runtime import compiled_for, kernel_path, runs_on_card


def library():
    """bartorch's kernels, or None where there are none for the current card:
    it is served by the generated ones then."""
    lib = _library()
    if lib is None or not torch.cuda.is_available():
        return lib
    return lib if runs_on_card(compiled_for(lib, "mrlang_cuda_paired_archs")) else None


@functools.cache
def _library():
    path = kernel_path("paired_cuda.so")
    if not path.exists():
        return None
    lib = ctypes.CDLL(str(path))
    p, i, q = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
    lib.bartorch_paired_takes.argtypes, lib.bartorch_paired_takes.restype = [p, i], i
    lib.bartorch_paired_create.argtypes = [p, i, i, p]
    lib.bartorch_paired_create.restype = p
    lib.bartorch_paired_free.argtypes = [p]
    lib.bartorch_paired_in.argtypes = [p, i, p, q, p, p]
    lib.bartorch_paired_fused.argtypes = [p, i, p, p, p, i, p, p, q]
    lib.bartorch_paired_back.argtypes = [p, i, p, q, p, p]
    lib.mrlang_cuda_paired_stream.argtypes = [p]
    lib.mrlang_cuda_paired_last_error.restype = i
    for name in ("in", "fused", "back", "free"):
        getattr(lib, f"bartorch_paired_{name}").restype = None
    lib.mrlang_cuda_paired_stream.restype = None
    if hasattr(lib, "bartorch_octet_create"):
        lib.bartorch_octet_create.argtypes = [p, p, p]
        lib.bartorch_octet_create.restype = p
        lib.bartorch_octet_free.argtypes = [p]
        lib.bartorch_octet_free.restype = None
        lib.bartorch_octet_scratch.argtypes = [p]
        lib.bartorch_octet_scratch.restype = q
        lib.bartorch_octet_normal.argtypes = [p, p, p, p, p]
        lib.bartorch_octet_normal.restype = None
        lib.mrlang_cuda_octet_length.argtypes = [q]
        lib.mrlang_cuda_octet_length.restype = q
    if hasattr(lib, "mrlang_cuda_paired_set_spread"):
        d = ctypes.c_double
        lib.bartorch_octet_create_exact.argtypes = [p, q, p, p, d, d]
        lib.bartorch_octet_create_exact.restype = p
        lib.mrlang_cuda_paired_set_spread.argtypes = [p]
        lib.mrlang_cuda_paired_set_spread.restype = None
        # cuFINUFFT in double precision lives in the NUFFT module.
        from ._runtime import nufft_library

        entry = getattr(nufft_library("cuda"), "mrlang_cuda_nufft_spread_double", None)
        if entry is not None:
            lib.mrlang_cuda_paired_set_spread(ctypes.cast(entry, p))
            lib._exact = True
    return lib


#: Make the octet's function from the samples themselves, in double
#: precision (bartorch_octet_create_exact), instead of from the eight sets.
#: bartorch does where the operator has its samples: made in single precision
#: the function comes no closer than 1e-4 to the exact one at a few hundred
#: points an axis.  Off until it has run on a card.
EXACT = False


def takes(spatial: tuple[int, ...], coefficients: int) -> bool:
    lib = library()
    if lib is None or len(spatial) != 3:
        return False
    dims = (ctypes.c_int64 * 3)(*reversed(spatial))
    return bool(lib.bartorch_paired_takes(dims, coefficients))


def octet_grid(spatial: tuple[int, ...]) -> tuple[int, ...] | None:
    """The lengths the octet kernels would zero-fill an image of ``spatial``
    to, or None where they have none long enough."""
    lib = library()
    if lib is None or len(spatial) != 3:
        return None
    if not hasattr(lib, "mrlang_cuda_octet_length"):
        return None
    grid = tuple(lib.mrlang_cuda_octet_length(2 * n - 1) for n in spatial)
    return grid if all(grid) else None


def _maps_at(maps):
    """What gives a coil's map: a part of the bank, or made on the spot."""
    return maps.opened() if hasattr(maps, "opened") else maps.__getitem__


class Pairs(LinearOperator):
    """``sum over coils of conj(map) T (map x)`` with ``T`` the Toeplitz
    normal, a pair of sets at a time.

    ``sets`` holds the eight sets' functions, ``(8, entries, n, n, n)`` real
    (float32 or bfloat16), in the order of ``NUFFT._toeplitz`` (the last bit
    is x), which is bartorch's: sets ``2k`` and ``2k + 1`` differ along x.

    Given in host memory (page-locked) they stay there, and a pair at a
    time crosses into one of two slots on the card while the pair before
    it is convolved: bartorch's ``psf_host`` with ``unit`` 2
    (src/csrc/substitute/nufft_finufft.c).  The card then holds half of
    the function at most, a quarter with one stream.  Given on the card
    they are all resident, which is for a function of a few MiB.
    """

    _native = True
    _into = True  # writes where it is told to
    _sets = True
    _stays = True  # the kernels' own state lives on the card
    adjoint = False

    def __init__(
        self, ishape, sets: torch.Tensor, maps=None, state=None, device=None
    ) -> None:
        self.ishape = self.oshape = tuple(ishape)
        self.sets, self.maps = sets, maps
        self.device = device if device is not None else sets.device
        n = self.ishape[-1]
        entries = sets.shape[1]
        self.count = (math.isqrt(8 * entries + 1) - 1) // 2
        lead = self.ishape[:-3]
        # (coils, [coefficients,] n, n, n) without maps; with them the coils
        # are summed here and the image is ([coefficients,] n, n, n).
        self.state = state if state is not None else {}
        if "handle" not in self.state:
            lib = library()
            dims = (ctypes.c_int64 * 3)(n, n, n)
            shifts = (ctypes.c_float * 24)()
            for i in range(8):  # bartorch_psf_shift: -(bit / 2), x first
                for axis in range(3):
                    shifts[3 * i + axis] = -0.5 * ((i >> axis) & 1)
            with torch.cuda.device(self.device):
                handle = lib.bartorch_paired_create(dims, self.count, 8, shifts)
            if not handle:
                raise RuntimeError("the pair kernels could not be made on this card")
            self.state["handle"] = handle
            self.state["free"] = _Free(lib, handle)
        self._lead = lead

    @property
    def H(self) -> LinearOperator:
        return self  # a real symmetric function: self-adjoint

    def _around(self, left, right) -> LinearOperator:
        from ._coils import CoilKernels, OneByOne
        from ._linop import Coils

        if isinstance(right, CoilKernels):
            if right.oshape[1:] != self.ishape[1:]:
                return None
            made = OneByOne(right, self.device)
            return Pairs(right.ishape, self.sets, made, self.state, self.device)
        maps = getattr(right, "weights", None)
        if isinstance(right, Coils) and maps is not None and maps.dim() == 5:
            # With a basis the maps are (coils, 1, z, y, x): the same map
            # for every coefficient, which is what the kernels apply
            # (bartorch paired_rank.cu, ``coil_in``).  Refusing them left
            # every coil's image on the card at once, before and after.
            maps = maps[:, 0] if maps.shape[1] == 1 else None
        ok = (
            isinstance(right, Coils)
            and maps is not None
            and maps.dtype == torch.complex64
            and maps.dim() == 4
            and maps.device == self.device
        )
        if not ok:
            return None
        return Pairs(right.ishape, self.sets, maps, self.state, self.device)

    def _to_come(self, alone: bool) -> int:
        from ._nufft import _to_come

        if self.sets.device.type != "cpu":
            return 0
        units = self.sets.view(4, 2, *self.sets.shape[1:])
        return _to_come(units, self.device, self.state.get("slots_", {}), alone)

    def _name(self) -> str:
        return "Coils.H @ Pairs @ Coils" if self.maps is not None else "Pairs"

    @property
    def _label(self) -> str:
        held = self.sets.numel() * self.sets.element_size() / 2**20
        kind = str(self.sets.dtype)[6:]
        if self.sets.device.type == "cpu":
            where = (
                f"function of {held:.0f} MiB as {kind} in host memory, a pair "
                f"of sets ({held / 4:.0f} MiB) at a time on the card"
            )
        else:
            where = f"function of {held:.0f} MiB as {kind} on the card"
        return (
            "bartorch's pair kernels (cuFFTDx): two sets share their transforms "
            "along z and y, 20 passes over a volume for the eight sets; "
            f"{where}, a coil at a time"
        )

    def _apply_native(self, x: torch.Tensor, out=None) -> torch.Tensor:
        lib, handle = library(), self.state["handle"]
        n, r = self.ishape[-1], self.count
        volume = n**3
        x = x.resolve_conj().contiguous()
        out = torch.zeros_like(x) if out is None else out.zero_()
        scratch = torch.empty((r, n, n, n), dtype=torch.complex64, device=x.device)
        bf16 = int(self.sets.dtype == torch.bfloat16)
        sets = self.sets
        if sets.device.type == "cpu":
            # A pair at a time through the slots; the coils inside, so a
            # pair crosses once an application.
            from ._nufft import _Crossing

            units = sets.view(4, 2, *sets.shape[1:])
            turns = _Crossing(units, x.device, self.state.setdefault("slots_", {}))
            turns = ((k, u[0], u[1], wait, done) for k, u, wait, done in turns.turns())
        else:
            idle = lambda: None  # noqa: E731
            turns = ((k, sets[2 * k], sets[2 * k + 1], idle, idle) for k in range(4))
        with torch.cuda.device(x.device):
            lib.mrlang_cuda_paired_stream(torch.cuda.current_stream().cuda_stream)
            if self.maps is not None:
                take = _maps_at(self.maps)
                each = [(x, out, c) for c in range(self.maps.shape[0])]
            else:
                flat_in = x.reshape(-1, r, n, n, n)
                flat_out = out.reshape(-1, r, n, n, n)
                each = [(flat_in[c], flat_out[c], None) for c in range(len(flat_in))]
            for k, first, second, wait, done in turns:
                if self.maps is not None and k % 2:
                    each.reverse()  # the coil whose map is there goes first
                for c, (src, dst, coil) in enumerate(each):
                    mp = None if coil is None else take(coil).data_ptr()
                    lib.bartorch_paired_in(
                        handle, k, src.data_ptr(), volume, mp, scratch.data_ptr()
                    )
                    if c == 0:
                        # The first coil's passes along z and y have run
                        # while the pair crossed (bartorch slot_ready).
                        wait()
                    lib.bartorch_paired_fused(
                        handle,
                        k,
                        scratch.data_ptr(),
                        first.data_ptr(),
                        second.data_ptr(),
                        bf16,
                        None,
                        None,
                        volume,
                    )
                    if c == len(each) - 1:
                        # The pair's last reader is queued: the next pair
                        # crosses behind it (bartorch slot_read).
                        done()
                    lib.bartorch_paired_back(
                        handle, k, dst.data_ptr(), volume, mp, scratch.data_ptr()
                    )
            code = lib.mrlang_cuda_paired_last_error()
        if code:
            raise RuntimeError(f"the pair kernels failed with CUDA error {code}")
        return out


class Octet(LinearOperator):
    """The same normal through bartorch's octet kernels
    (``src/csrc/ops/octet.cu``, copied to runtime/cuda/paired/ops): the image
    is zero-filled along each axis to a compiled length of at least twice its
    own less one, so the passes along z and y are taken once for all eight
    sets.  One coefficient, a real function, axes that need not be equal.

    ``sets`` are the eight sets on the host, ``(8, nz, ny, nx)`` float32, in
    the order of ``NUFFT._toeplitz``, given as a function that makes them;
    the kernels make their own function on the card from them, once, or with
    ``exact`` from the samples themselves in double precision.
    """

    _native = True
    _into = True  # writes where it is told to
    _sets = True
    _stays = True  # the kernels' own state lives on the card
    adjoint = False

    def __init__(
        self, ishape, sets=None, device=None, maps=None, state=None, exact=None
    ) -> None:
        self.ishape = self.oshape = tuple(ishape)
        self.maps = maps
        self.state = state if state is not None else {}
        if "handle" not in self.state:
            lib = library()
            if lib is None or not hasattr(lib, "bartorch_octet_create"):
                raise RuntimeError("paired_cuda.so has no octet kernels")
            nz, ny, nx = self.ishape[-3:]
            dims = (ctypes.c_int64 * 3)(nx, ny, nz)
            shifts = (ctypes.c_float * 24)()
            for i in range(8):  # bartorch_psf_shift: -(bit / 2), x first
                for axis in range(3):
                    shifts[3 * i + axis] = -0.5 * ((i >> axis) & 1)
            handle = None
            with torch.cuda.device(device):
                lib.mrlang_cuda_paired_stream(torch.cuda.current_stream().cuda_stream)
                if exact is not None and getattr(lib, "_exact", False):
                    # (radians (3, M) with x first, |weights|^2 or None,
                    # tolerance, upsampling), on the host in double precision.
                    radians, energy, eps, upsampling = exact
                    radians = radians.to("cpu", torch.float64).contiguous()
                    if energy is not None:
                        energy = energy.to("cpu", torch.float64).contiguous()
                    handle = lib.bartorch_octet_create_exact(
                        dims,
                        radians.shape[1],
                        radians.data_ptr(),
                        None if energy is None else energy.data_ptr(),
                        eps,
                        upsampling,
                    )
                if not handle:
                    sets = sets().to(torch.float32).contiguous()
                    handle = lib.bartorch_octet_create(dims, sets.data_ptr(), shifts)
            if not handle:
                raise RuntimeError(
                    "the octet kernels have no compiled length of at least "
                    f"twice {(nz, ny, nx)} less one, or the card cannot hold "
                    "their function"
                )
            self.state["handle"] = handle
            self.state["free"] = _Free(lib, handle, "octet")
            self.state["device"] = torch.device(device)
            self.state["scratch"] = lib.bartorch_octet_scratch(handle)

    @property
    def H(self) -> LinearOperator:
        return self

    def _around(self, left, right) -> LinearOperator:
        from ._coils import CoilKernels, OneByOne
        from ._linop import Coils

        if isinstance(right, CoilKernels):
            made = OneByOne(right, self.state["device"])
            return Octet(right.ishape, maps=made, state=self.state)
        maps = getattr(right, "weights", None)
        ok = (
            isinstance(right, Coils)
            and maps is not None
            and maps.dtype == torch.complex64
            and maps.dim() == 4
            and maps.device == self.state["device"]
        )
        if not ok:
            return None
        return Octet(right.ishape, maps=maps, state=self.state)

    def _name(self) -> str:
        return "Coils.H @ Octet @ Coils" if self.maps is not None else "Octet"

    @property
    def _label(self) -> str:
        grid = octet_grid(self.ishape[-3:])
        held = 4 * math.prod(grid) / 2**20
        return (
            "bartorch's octet kernels (cuFFTDx): the image zero-filled to "
            f"{grid}, the passes along z and y taken once for all eight "
            f"sets; function of {held:.0f} MiB as float32 on the card, a coil "
            "at a time"
        )

    def _apply_native(self, x: torch.Tensor, out=None) -> torch.Tensor:
        lib, handle = library(), self.state["handle"]
        x = x.resolve_conj().contiguous()
        out = torch.zeros_like(x) if out is None else out.zero_()
        scratch = torch.empty(
            self.state["scratch"], dtype=torch.complex64, device=x.device
        )
        with torch.cuda.device(x.device):
            lib.mrlang_cuda_paired_stream(torch.cuda.current_stream().cuda_stream)
            if self.maps is not None:
                take = _maps_at(self.maps)
                each = [(x, out, c) for c in range(self.maps.shape[0])]
            else:
                spatial = self.ishape[-3:]
                flat_in, flat_out = x.reshape(-1, *spatial), out.reshape(-1, *spatial)
                each = [(flat_in[c], flat_out[c], None) for c in range(len(flat_in))]
            for src, dst, coil in each:
                lib.bartorch_octet_normal(
                    handle,
                    dst.data_ptr(),
                    src.data_ptr(),
                    None if coil is None else take(coil).data_ptr(),
                    scratch.data_ptr(),
                )
            code = lib.mrlang_cuda_paired_last_error()
        if code:
            raise RuntimeError(f"the octet kernels failed with CUDA error {code}")
        return out


class _Free:
    def __init__(self, lib, handle, kind: str = "paired") -> None:
        self.free = getattr(lib, f"bartorch_{kind}_free")
        self.handle = handle

    def __del__(self) -> None:
        try:
            self.free(self.handle)
        except Exception:
            pass
