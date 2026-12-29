"""Build the kernel and runtime libraries the mrlang package ships.

    python tools/build_kernels.py            # into src/mrlang/_kernels
    python tools/build_kernels.py --models   # only the signal models' libraries
    python tools/build_kernels.py --kernels  # all but those
    python tools/build_kernels.py --target windows-x86_64 [output directory]

``--target`` builds the CPU libraries of another platform (linux-aarch64,
macos-arm64, windows-x86_64) from x86-64 Linux.

Runs at wheel-build time.  Needs build/compiler/mrlang-opt and LLVM 18; no
GPU and no CUDA toolkit, also for the CUDA libraries.

The catalog lists operator *forms*.  Sizes are not part of a form, so the
tensors below only fix ranks and which weight dimensions broadcast.
"""

from __future__ import annotations

import argparse
import functools
import itertools
import operator
import pathlib
import sys
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import mrlang as mr  # noqa: E402
from every_weight import completed  # noqa: E402
from mrlang import (  # noqa: E402
    _apply,
    _coils,
    _encodings,
    _gridded,
    _lattice,
    _layout,
    _real,
    _runtime,
    _wave,
)
from mrlang._adjoint import catalog as back_catalog  # noqa: E402
from mrlang._between import catalog as between_catalog  # noqa: E402
from mrlang._compile import (  # noqa: E402
    TARGETS,
    WAVELET_LINES,
    build_library,
    build_runtime,
    host_target,
)
from mrlang._epg import (
    DERIVATIVES,
    FITTED,
    PERIODIC,
    POOL_KERNELS,
    epg_form,
    layouts,
)

# noqa: E402
from mrlang._line_times import HALF, by_tables, echoes_normal  # noqa: E402
from mrlang._linop import RealPairs, form  # noqa: E402


def c(*shape):
    return torch.zeros(shape, dtype=torch.complex64)


def r(*shape):
    return torch.zeros(shape, dtype=torch.float32)


def symmetric_ramps() -> list[mr.LinearOperator]:
    """Ramp resampling between symmetric readouts (``_ramp.mirrored``): onto an even
    grid, off it, and its normal operator, with and without the phases of an even
    support."""
    ops = []
    for how in (1, 3, 5, 7):
        W, x, y = torch.ones(3, 2), torch.ones(2) + 0j, torch.ones(3) + 0j
        M = mr.Mix(W, (2, 2), axis=1, mirrored=how)
        ops += [M, mr.Diagonal(y, (2, 3)) @ M @ mr.Diagonal(x, (2, 2))]
    return ops


def echoes(half: int = HALF) -> list[mr.LinearOperator]:
    """``A^H A``, ``A`` and ``A^H`` of an echo train with a field map (``_Train``),
    one launch each: for a card."""
    given = r(2, 2, 2), r(2, 3), r(2, 2 * half), r(3)
    N = echoes_normal(c(2, 2, 2, 2), *given, 2)
    back, turned, E, C = N._factors()
    # And on an image that is real, or but for a phase, in half the memory.
    real = [RealPairs((2, 2, 2), phase) for phase in (None, c(2, 2, 2))]
    return [N, E @ C, back @ turned, *(R.H @ N @ R for R in real)]


def echo_trains() -> list[mr.LinearOperator]:
    """The same for a processor, where a run is a whole shot."""
    given = r(2, 2, 2), r(2, 3), r(2, 2), r(3)
    N = echoes_normal(c(2, 2, 2, 2), *given, 2, whole=True)
    back, turned, E, C = N._factors()
    return [N, E @ C, back @ turned]


def phased(middle, shape, ndim):
    """A frequency set of the Toeplitz form: ``F.H @ middle @ F`` between the
    ramps of the set's linear phase, as ``NUFFT._toeplitz`` builds it."""
    from mrlang._nufft import _Ramp

    lead = len(shape) - ndim
    F = mr.FFT(shape, axes=tuple(range(lead, len(shape))), centred=True)
    op = F.H @ middle @ F
    for axis in range(ndim):
        ramp = torch.ones(2, *(1,) * (ndim - 1 - axis), dtype=torch.complex64)
        P = _Ramp(ramp, shape)
        op = P.H @ op @ P
    return op


def catalog() -> list[mr.LinearOperator]:
    ops: list[mr.LinearOperator] = []

    def add(op):
        ops.extend([op, op.H])

    # Elementary operators, so that any composition can at least run unfused.
    for rank in range(1, 6):
        shape = (2,) * rank
        for lead in (0, 1):  # 1: the output gains a leading dimension (coil maps)
            if rank - lead < 1:
                continue
            for wrank in range(1, rank + 1):
                for make in (c, r):
                    add(mr.Multiply(make(*shape[:wrank]), ishape=shape[lead:]))
                    # The same weights stored as bfloat16 (complex: as pairs).
                    add(
                        mr.Multiply(
                            make(*shape[:wrank]),
                            ishape=shape[lead:],
                            storage=torch.bfloat16,
                        )
                    )
        # Pointwise weights that keep their broadcast axes: the kernel reads
        # the small array, not a copy expanded over the image. Every singleton
        # layout for these ranks has the same multiply lowering.
        for wrank in range(1, rank + 1):
            for weights in itertools.product((1, 2), repeat=wrank):
                if 1 in weights:
                    for make in (c, r):
                        add(_wave._along(mr.Diagonal, make(*weights), shape))
        for naxes in range(1, min(rank, 3) + 1):
            for centered in (False, True):
                add(
                    mr.FFT(
                        shape, axes=tuple(range(rank - naxes, rank)), centred=centered
                    )
                )
        # Neighbouring axes that are not the last: kz of a stack's samples,
        # the axes a Cartesian pattern varies along.
        for start in range(rank - 1):
            for naxes in range(1, min(3, rank - 1 - start) + 1):
                for centered in (False, True):
                    add(
                        mr.FFT(
                            shape,
                            axes=tuple(range(start, start + naxes)),
                            centred=centered,
                        )
                    )
        add(mr.Resize(tuple(2 * n for n in shape), shape))
        # A matrix along an axis: a basis (one matrix), or one per sample.
        if rank >= 2:
            for axis in range(min(2, rank - 1) + 1 if rank > 2 else 1):
                if axis > rank - 1:
                    continue
                for make in (c, r):
                    add(mr.Mix(make(3, 2), shape, axis=axis))
                if axis < rank - 1:
                    for make in (c, r):
                        add(mr.Mix(make(2, 2, *shape[axis + 1 :]), shape, axis=axis))
                        # A matrix along the last axis alone, a basis and segments
                        # along the readout: ``_apply._flat`` brings all to this.
                        if rank == 4 and axis == 1:
                            add(mr.Mix(make(2, 2, shape[-1]), shape, axis=axis))
                        # Hermitian, by its upper triangle.
                        n = shape[axis]
                        add(
                            mr.Mix(
                                make(n * (n + 1) // 2, *shape[axis + 1 :]),
                                shape,
                                axis=axis,
                                packed=True,
                            )
                        )
                        # Kept only at some places, through a table of them.
                        add(
                            mr.Mix(
                                make(n * (n + 1) // 2, 1),
                                shape,
                                axis=axis,
                                packed=True,
                                places=torch.zeros(
                                    shape[axis + 1 :], dtype=torch.int32
                                ),
                            )
                        )
        # The matrix of a plane or a volume, whole or kept as a run of every line of it.
        for axis in range(max(0, rank - 4), min(1, rank - 3) + 1):
            n, grid = shape[axis], shape[axis + 1 :]
            some = {"runs": True}
            some["places"] = torch.zeros(*grid[:-1], 2, dtype=torch.int32)
            for make, storage in ((r, None), (r, torch.bfloat16), (c, None)):
                how = {"axis": axis, "storage": storage, "packed": True}
                entries = n * (n + 1) // 2
                add(mr.Mix(make(entries, *grid), shape, **how))
                add(mr.Mix(make(entries, 1), shape, **how, **some))
        # Wavelet steps (so any transform at least runs step by step), and
        # whole transforms over the trailing 1 to 3 axes, 1 to 6 levels (BART's
        # default is 5 at 256 and 6 at 512).  The filters are data: every
        # wavelet shares these kernels.
        big = (64,) * rank
        bank = torch.zeros(2, 2)
        for axis in range(rank):
            add(mr.Dwt(big, axis, big, bank))
        for naxes in range(1, min(rank, 3) + 1):
            for levels in range(1, 7):
                add(
                    mr.Wavelet(
                        big,
                        axes=tuple(range(rank - naxes, rank)),
                        levels=levels,
                        wavelet="haar",
                    )
                )
        # Differences along the trailing 1 to 3 axes (total variation), and
        # their normal operator (a periodic Laplacian) as one kernel.
        # A solve may have a volume's axes in another order (mrlang._layout).
        sets = [tuple(range(rank - n, rank)) for n in range(1, min(rank, 3) + 1)]
        if rank in (3, 4):
            sets = [
                s for n in (1, 2, 3) for s in itertools.combinations(range(rank), n)
            ]
        for axes in sets:
            G = mr.Gradient(shape, axes=axes)
            add(G)
            ops.append(G.N)

    # Fused models, each with coil maps stored as complex64 and as bfloat16
    # pairs.  Cartesian SENSE, 2-D and 3-D: mask, FFT, coil maps.
    for ndim in (2, 3):
        for storage in (None, torch.bfloat16):
            maps, mask = c(2, *(2,) * ndim), r(*(2,) * ndim)
            C = mr.Coils(maps, maps.shape[1:], storage=storage)
            F = mr.FFT(maps.shape, axes=tuple(range(1, ndim + 1)), centred=True)
            M = mr.Sampling(mask, maps.shape)
            A = M @ F @ C
            ops.extend([A, A.H, A.N])
            # The same without a mask (fully sampled).
            B = F @ C
            ops.extend([B, B.H, B.N])
            # The normal of samples given as positions on the grid
            # (mr.Sampled): their count at each place, between the transforms.
            D = mr.Diagonal(r(*(2,) * ndim), maps.shape)
            ops.append(C.H @ F.H @ D @ F @ C)
            # Both normals where the pattern does not vary along some axes
            # (the readout): the transforms along those cancel and are left
            # out (AlikeAlongAxes in NormalRules.cpp).
            ops.extend([C.H @ M.H @ M @ C, C.H @ D @ C])
            for start in range(1, ndim + 1):
                for stop in range(start + 1, ndim + 2):
                    if stop - start == ndim:
                        continue
                    G = mr.FFT(maps.shape, axes=tuple(range(start, stop)), centred=True)
                    ops.append(C.H @ G.H @ M.H @ M @ G @ C)
                    ops.append(C.H @ G.H @ D @ G @ C)
        # A series of images (echoes, frames) through shared coil maps, with
        # a mask per image: what a signal model's output is encoded by.
        # The maps are stored once and broadcast over the images.
        maps, mask = c(2, *(2,) * ndim), r(2, *(2,) * ndim)
        for storage in (None, torch.bfloat16):
            add(mr.Coils(maps, (2, *(2,) * ndim), storage=storage))
        C = mr.Coils(maps, (2, *(2,) * ndim))
        F = mr.FFT(C.oshape, axes=tuple(range(2, ndim + 2)), centred=True)
        for storage in (None, torch.bfloat16):
            Cs = mr.Coils(maps, (2, *(2,) * ndim), storage=storage)
            for A in (mr.Sampling(mask, C.oshape) @ F @ Cs, F @ Cs):
                ops.extend([A, A.H, A.N])
        Ms = mr.Sampling(mask, C.oshape)
        ops.append(C.H @ Ms.H @ Ms @ C)
        for start in range(2, ndim + 2):
            for stop in range(start + 1, ndim + 3):
                if stop - start == ndim:
                    continue
                G = mr.FFT(C.oshape, axes=tuple(range(start, stop)), centred=True)
                ops.append(C.H @ G.H @ Ms.H @ Ms @ G @ C)
        # One mask, or one count of samples, for all images of the series
        # (echoes of one readout): kept once.  Normal operator on 2 cores, in
        # pieces and as one kernel: 12 coils, 20 x 192^2 57 and 35 ms, 17 and
        # 5 MiB; 8 coils, 12 x 320^2 85 and 45 ms, 28 and 9 MiB.
        one = r(*(2,) * ndim)
        M, D = mr.Sampling(one, C.oshape), mr.Diagonal(one, C.oshape)
        for storage in (None, torch.bfloat16):
            Cs = mr.Coils(maps, (2, *(2,) * ndim), storage=storage)
            A = M @ F @ Cs
            ops.extend([A, A.H, A.N, Cs.H @ F.H @ D @ F @ Cs])
        ops.append(C.H @ M.H @ M @ C)
        for start in range(2, ndim + 2):
            for stop in range(start + 1, ndim + 3):
                if stop - start == ndim:
                    continue
                G = mr.FFT(C.oshape, axes=tuple(range(start, stop)), centred=True)
                ops.append(C.H @ G.H @ M.H @ M @ G @ C)
                ops.append(C.H @ G.H @ D @ G @ C)
        # The same series written on a temporal basis (coefficients in,
        # frames sampled): forward, adjoint, and the normal operator, where
        # mask and basis collapse into a matrix per sample.
        for basis in (c(2, 2), r(2, 2)):
            B = mr.Mix(basis, C.oshape, axis=1)
            for storage in (None, torch.bfloat16):
                Cs = mr.Coils(maps, (2, *(2,) * ndim), storage=storage)
                A = mr.Sampling(mask, C.oshape) @ B @ F @ Cs
                ops.extend([A, A.H, A.N])
        mask = r(*(2,) * ndim)
        # Single-coil.
        F1 = mr.FFT(mask.shape, axes=tuple(range(ndim)), centred=True)
        S = mr.Sampling(mask) @ F1
        ops.extend([S, S.H, S.N])
        ops.append(F1.H @ mr.Diagonal(mask) @ F1)
        M1 = mr.Sampling(mask)
        for start in range(ndim):
            for stop in range(start + 1, ndim + 1):
                if stop - start == ndim:
                    continue
                G = mr.FFT(mask.shape, axes=tuple(range(start, stop)), centred=True)
                ops.append(G.H @ M1.H @ M1 @ G)
                ops.append(G.H @ mr.Diagonal(mask) @ G)
        # Non-Cartesian with a temporal basis: a frequency set of the
        # Toeplitz form (see below) with a matrix over the coefficients per
        # point of the set.
        small = (2,) * ndim
        for make in (c, r):
            for lead, maps in (((2,), None), ((2, 2), c(2, *small))):
                shape = (*lead, *small)
                # The function in bfloat16, where it is real.
                for storage in (None, torch.bfloat16) if make is r else (None,):
                    # Hermitian, so kept as its upper triangle (3 of 4).
                    W = mr.Mix(
                        make(3, *small),
                        shape,
                        axis=len(lead) - 1,
                        storage=storage,
                        packed=True,
                    )
                    N = phased(W, shape, ndim)
                    ops.append(N)
                    if maps is not None:
                        C = mr.Coils(maps, (2, *small))
                        ops.append(C.H @ N @ C)
                        # Simultaneous slices of a non-Cartesian scan
                        # (mr.Sense(maps, traj=, slice_phase=)): maps per
                        # slice, a function per pair of slices.
                        Cs = mr.Coils(c(2, 2, *small), (2, *small))
                        ops.append(Cs.H @ N @ Cs)
                        # With a temporal basis beside the slices.
                        Ce = _coils.Served(c(2, 1, *small), 2)
                        ops.append(Ce.H @ N @ Ce)
                        # Segments along the readout (mr.Segmented): the
                        # image times each segment's weights goes in, and
                        # their conjugate sum comes out, in the same kernel.
                        X = mr.Multiply(c(2, *small), small)
                        ops.append(X.H @ C.H @ N @ C @ X)
                    # The same on the doubled grid.
                    big = (4,) * ndim
                    full = (*lead, *big)
                    P = mr.Resize(full, shape)
                    F = mr.FFT(
                        full, axes=tuple(range(len(lead), len(full))), centred=True
                    )
                    W = mr.Mix(
                        make(3, *big),
                        full,
                        axis=len(lead) - 1,
                        storage=storage,
                        packed=True,
                    )
                    N = P.H @ F.H @ W @ F @ P
                    ops.append(N)
                    if maps is not None:
                        C = mr.Coils(maps, (2, *small))
                        ops.append(C.H @ N @ C)
                    # And on the image's own grid, for samples that lie on
                    # it (mr.Sampled: a table of phase encodes, or gridded
                    # non-Cartesian samples): one set, no ramps.
                    F = mr.FFT(
                        shape, axes=tuple(range(len(lead), len(shape))), centred=True
                    )
                    W = mr.Mix(
                        make(3, *small),
                        shape,
                        axis=len(lead) - 1,
                        storage=storage,
                        packed=True,
                    )
                    N = F.H @ W @ F
                    ops.append(N)
                    if maps is not None:
                        ops.append(C.H @ N @ C)
                        Cb = mr.Coils(maps, (2, *small), storage=torch.bfloat16)
                        ops.append(Cb.H @ N @ Cb)
                        Ce = _coils.Served(c(2, 1, *small), 2)
                        ops.append(Ce.H @ N @ Ce)
                    # Both with the function kept only where the samples
                    # reach, read through a table of places (bartorch's
                    # compress_psf): a set, and the image's own grid.
                    W = mr.Mix(
                        make(3, 1),
                        shape,
                        axis=len(lead) - 1,
                        storage=storage,
                        packed=True,
                        places=torch.zeros(small, dtype=torch.int32),
                    )
                    for N in (phased(W, shape, ndim), F.H @ W @ F):
                        ops.append(N)
                        if maps is not None:
                            ops.append(C.H @ N @ C)
                    if maps is not None:
                        ops.append(Cb.H @ N @ Cb)
    # Readouts sampled on the gradient's ramps (RampResampling): a real matrix
    # along them, between the phases of an even support.
    M = mr.Mix(r(3, 2), (2, 2), axis=1)
    add(M)
    add(mr.Diagonal(c(3), (2, 3)) @ M @ mr.Diagonal(c(2), (2, 2)))
    ops.extend(symmetric_ramps())

    # The lines of an echo train at one place along the readout, off-resonance and all:
    # a matrix that changes with the partition, times two tables (_line_times.py).
    add(by_tables(c(2, 3, 2, 2), c(2, 1, 2, 2, 2), c(2, 2, 2, 2)))

    # A set's ramps alone, so that a product the catalog does not hold whole
    # (two Toeplitz operators in a row) still runs, factor by factor.
    from mrlang._nufft import _Ramp

    for ndim in (1, 2, 3):
        for lead in ((), (2,), (2, 2)):
            for axis in range(ndim):
                ramp = torch.ones(2, *(1,) * (ndim - 1 - axis), dtype=torch.complex64)
                add(_Ramp(ramp, (*lead, *(2,) * ndim)))
    # Toeplitz normal operators (non-Cartesian A^H A without gridding), a
    # frequency set at a time: a linear phase, FFT at the image's size, the
    # set's part of the transfer function, inverse FFT, the phase taken off;
    # alone and between coil maps.  The transfer function is real (what
    # mr.NUFFT produces) or complex.
    for ndim in (1, 2, 3):
        small = (2,) * ndim
        for transfer in (c(*small), r(*small)):
            storages = (None,) if transfer.is_complex() else (None, torch.bfloat16)
            for storage in storages:  # of the function
                ops.append(phased(mr.Diagonal(transfer, storage=storage), small, ndim))
                # A batch (coils, frames) through the same transfer function.
                Kb = mr.Diagonal(transfer, (2, *small), storage=storage)
                Nb = phased(Kb, (2, *small), ndim)
                ops.append(Nb)
                C = mr.Coils(c(2, *small), small)
                ops.append(C.H @ Nb @ C)
                # Items with a function each, side by side under one coil
                # loop (mrlang._encodings.items_normal).
                if not transfer.is_complex() and ndim > 1:
                    Ki = mr.Diagonal(r(2, *small), (2, 2, *small), storage=storage)
                    Ni = phased(Ki, (2, 2, *small), ndim)
                    Ci = mr.Coils(c(2, *small), (2, *small))
                    ops.append(Ci.H @ Ni @ Ci)
                # A stack of stars or spirals decoupled along z: every
                # slice through the same 2-D function (mr.Sense finds it).
                if ndim == 2:
                    stack = (2, 2, *small)
                    Ns = phased(mr.Diagonal(transfer, stack, storage=storage), stack, 2)
                    ops.append(Ns)
                    C = mr.Coils(c(*stack), stack[1:])
                    ops.append(C.H @ Ns @ C)
    # A volume whose pattern does not vary along the readout, with that axis
    # in front (mrlang._layout): flat images that share a pattern, or a matrix
    # across their coefficients, each place with maps of its own.
    small = (2, 2)
    for maps in (None, torch.bfloat16):
        for count in ((), (2,)):
            place, full = (2, *count, *small), (2, 2, *count, *small)
            m = c(2, 2, *(1 for _ in count), *small)
            m = m if maps is None else torch.view_as_real(m).to(maps)
            C = _layout._Placed(m, place, maps is not None)
            F = mr.FFT(full, axes=(-2, -1))
            if not count:
                ops.append(C.H @ F.H @ mr.Diagonal(r(*small), full) @ F @ C)
                continue
            for T, kept in ((r, None), (r, torch.bfloat16), (c, None)):
                K = mr.Mix(T(3, *small), full, axis=2, packed=True, storage=kept)
                ops.append(C.H @ F.H @ K @ F @ C)
    # Several sets of maps (mr.Sense(..., sets=True)): a matrix per voxel
    # from the sets to the coils before the transform; with a phase per set
    # (simultaneous multislice) the sets are added after it.
    for ndim in (2, 3):
        small = (2,) * ndim
        image = (2, *small)
        row = _encodings._row(c(2, *small), image)
        for mask in (None, r(*small)):
            A = mr.Sense(c(2, 2, *small), mask=mask, sets=True)
            ops.extend([A, A.H, A.N])
            for storage in (None, torch.bfloat16):
                # The mask apart: a user's goes into the phases unless its
                # gradient is asked for, or segments keep their own row.
                A = _encodings._slices(c(2, 2, *small), image, mask, None, storage, row)
                ops.extend([A, A.H, A.N])
            # The sets with a basis: image (sets, coefficients, *spatial).
            for basis in (r(2, 2), c(2, 2)):
                A = mr.Sense(
                    c(2, 2, *small),
                    mask=mask if mask is None else r(2, *small),
                    sets=True,
                    basis=basis,
                )
                ops.extend([A, A.H, A.N])
        # Their matrix alone, in front of a NUFFT with a basis.
        M = mr.Mix(c(2, 2, *small), (2, 2, *small), axis=0)
        ops.extend([M, M.H])
        # Segments along the readout of a Cartesian scan (mr.Segmented):
        # the image times each segment's weights in front of the same.
        X = mr.Multiply(c(2, *small), small)
        for mask, storage in itertools.product(
            (None, r(*small)), (None, torch.bfloat16)
        ):
            image, row = (2, *small), c(1, 2, *small)
            A = _encodings._slices(c(2, 1, *small), image, mask, None, storage, row)
            ops.extend([A @ X, X.H @ A.H, X.H @ A.N @ X])
            # The same with weights along the readout alone, also for one coil.
            line = c(2, *(1,) * (ndim - 1), 2)
            for count in (2, 1) if storage is None else (2,):
                row = _encodings._row(line, image)
                A = _encodings._slices(
                    c(count, 1, *small), image, mask, None, storage, row
                )
                ops.extend([A, A.H, A.N, A @ X, X.H @ A.H, X.H @ A.N @ X])
        M = mr.Mix(c(2, 2, *small), (2, *small), axis=0)
        for storage in (None, torch.bfloat16):
            K = mr.Diagonal(r(*small), (2, *small), storage=storage)
            ops.append(M.H @ phased(K, (2, *small), ndim) @ M)
    # Items and a subspace under one mask (mr.Sense(maps, mask=...,
    # basis=(B, None))): the image as (coefficients, items, *spatial), one
    # coil loop, and in the normal a matrix per item and per sample.
    for ndim in (2, 3):
        small = (2,) * ndim
        for make, storage in itertools.product((r, c), (None, torch.bfloat16)):
            A = mr.Sense(
                c(2, *small),
                (2, 2, *small),
                mask=r(2, 2, *small),
                basis=make(2, 2),
                storage=storage,
            )
            ops.extend([A, A.H, A.N])
    # Wave encoding (mr.Wave): readout zero-filled and transformed, the
    # point-spread function, the phase encodes transformed, the pattern;
    # with a temporal basis (wave shuffling).  Forward, adjoint and normal.
    for ndim, storage in itertools.product((2, 3), (None, torch.bfloat16)):
        encodes = (2,) * (ndim - 1)
        for centred in (True, False):
            for mask in (None, r(*encodes, 4)):
                for basis in (None, r(2, 2), c(2, 2)):
                    if basis is not None and (mask is None or not centred):
                        continue
                    W = mr.Wave(
                        c(2, *encodes, 2),
                        4,
                        c(*encodes, 4),
                        mask=mask if basis is None else r(2, *encodes, 4),
                        basis=basis,
                        centred=centred,
                        storage=storage,
                    )
                    ops.extend([W, W.H, W.N])
                    if basis is None:
                        # Segments along the readout in the same coil loop
                        # (mr.Segmented over mr.Wave).
                        S = mr.Segmented(W, c(2, 4), c(2, *encodes, 2), form="basis")
                        # Without the reshape that drops the unit axis.
                        S = functools.reduce(operator.matmul, S._factors()[1:])
                        ops.extend([S, S.H, S.N])
    # A volume's phase as a factor for z and one for y, and a mask with one value a
    # readout (mr.Wave finds both); and the two factors alone, for a product
    # around the encoding that is not in here.
    encodes, full = (2, 2), (2, 2, 2, 4)
    phase = mr.wave_psf(4, encodes, 1.0, 1e4, 1, 1.0, 1.0)
    for storage, mask in itertools.product((None, torch.bfloat16), (None, r(2, 2, 1))):
        W = mr.Wave(c(2, 2, 2, 2), 4, phase, mask=mask, storage=storage)
        ops.extend([W, W.H, W.N])
    for f in mr.Wave(c(2, 2, 2, 2), 4, phase, mask=r(2, 2, 1))._factors():
        if type(f) in (mr.Diagonal, mr.Sampling):
            ops.extend([f, f.H])
    # The normal where the pattern has one value a readout, with a matrix there: a
    # basis, slices excited together (each with a phase of its own along the wave, or
    # not), and both, when the coefficients of a slice share its map.
    for ndim, storage in itertools.product((2, 3), (None, torch.bfloat16)):
        small, over = (2,) * ndim, (*(2,) * (ndim - 1), 4)
        lines = (3, *over[:-1], 1)
        phases = torch.ones(over), torch.ones(2, *over)
        phases = [p.to(torch.complex64) for p in phases]
        shared = mr.Coils(c(2, 1, *small), (2, *small), storage=storage)
        own = mr.Coils(c(2, 2, *small), (2, *small), storage=storage)
        served = _coils.Served(c(2, 1, *small), 2, storage)
        ops.append(_wave._line_normal(shared, r(*lines), phases[0], True))
        for C, some in ((shared, phases[:1]), (own, phases), (served, phases)):
            for phase in some:
                ops.append(_wave._line_normal(C, c(*lines), phase, True))
    # Wave with the acquired phase encodes given as positions: the chain in
    # front of the gather, and the normal with one function on the grid.
    for ndim, storage in itertools.product((2, 3), (None, torch.bfloat16)):
        encodes = (2,) * (ndim - 1)
        for centred in (True, False):
            # A basis whose function on the grid is not real.
            turned = torch.tensor([[1, 1j], [1, 1]], dtype=torch.complex64)
            for basis in (None, r(2, 2), turned):
                if basis is not None and not centred:
                    continue
                lead = () if basis is None else (2,)
                W = mr.Wave(
                    c(2, *encodes, 2),
                    4,
                    c(*encodes, 4),
                    positions=torch.zeros(*lead, 2, ndim - 1, dtype=torch.long),
                    basis=basis,
                    centred=centred,
                    storage=storage,
                )
                chain = functools.reduce(operator.matmul, W._factors()[1:])
                ops.extend([chain, chain.H, W.N])
    # The same on the doubled grid, as someone would write it by hand: pad,
    # FFT, transfer function, inverse FFT, crop.
    for ndim in (2, 3):
        small, big = (2,) * ndim, (4,) * ndim
        for transfer in (c(*big), r(*big)):
            P = mr.Resize(big, small)
            F = mr.FFT(big, axes=tuple(range(ndim)), centred=True)
            ops.append(P.H @ F.H @ mr.Diagonal(transfer) @ F @ P)
            Pb = mr.Resize((2, *big), (2, *small))
            Fb = mr.FFT((2, *big), axes=tuple(range(1, ndim + 1)), centred=True)
            ops.append(Pb.H @ Fb.H @ mr.Diagonal(transfer, (2, *big)) @ Fb @ Pb)
            for storage in (None, torch.bfloat16):
                C = mr.Coils(c(2, *small), small, storage=storage)
                ops.append(
                    C.H @ Pb.H @ Fb.H @ mr.Diagonal(transfer, (2, *big)) @ Fb @ Pb @ C
                )
            if ndim == 2:  # every slice of a stack through one 2-D function
                Ps = mr.Resize((2, 2, *big), (2, 2, *small))
                Fs = mr.FFT((2, 2, *big), axes=(2, 3), centred=True)
                Ks = mr.Diagonal(transfer, (2, 2, *big))
                ops.append(Ps.H @ Fs.H @ Ks @ Fs @ Ps)
                for storage in (None, torch.bfloat16):
                    C = mr.Coils(c(2, 2, *small), (2, *small), storage=storage)
                    ops.append(C.H @ Ps.H @ Fs.H @ Ks @ Fs @ Ps @ C)
    # The Toeplitz normal as one zero-filled convolution (NUFFT._zero_filled,
    # toeplitz="lines"): zeros after the image, a transform that is not
    # centred, the real function, back, crop.  The form the line-transform
    # kernels are generated from; this is its plain lowering.
    from mrlang._linop import Pad

    def cut(small, big, around):
        """With a basis, the function kept as a run of every line (compress=True)."""
        found = []
        for lead in ((), (2,)):
            full, d = (*lead, 2, *big), len(lead)
            Z = Pad((*lead, 2, *small), full, corner=True)
            F = mr.FFT(full, axes=tuple(range(d + 1, d + 4)), centred=False)
            K = mr.Mix(
                r(3, 1),
                full,
                axis=d,
                storage=torch.bfloat16,
                packed=True,
                places=torch.zeros(*big[:2], 2, dtype=torch.int32),
                runs=True,
            )
            core = around(Z.H @ F.H @ K @ F @ Z, (*lead, 2, *small))
            if not lead:
                found.append(core)
                continue
            for C in (
                mr.Coils(c(2, 1, *small), (2, *small)),
                mr.Coils(c(2, 1, *small), (2, *small), storage=torch.bfloat16),
                mr.Coils(c(2, 2, *small), (2, *small)),
            ):
                found.append(C.H @ core @ C)
        return found

    for ndim in (2, 3):
        small, big = (2,) * ndim, (4,) * ndim
        for lead in ((), (2,)):
            Z = Pad((*lead, *small), (*lead, *big), corner=True)
            F = mr.FFT(
                (*lead, *big),
                axes=tuple(range(len(lead), len(lead) + ndim)),
                centred=False,
            )
            for kept in (None, torch.bfloat16):
                K = mr.Diagonal(r(*big), (*lead, *big), storage=kept)
                N = Z.H @ F.H @ K @ F @ Z
                ops.append(N)
                if lead:
                    C = mr.Coils(c(2, *small), small)
                    ops.append(C.H @ N @ C)
                    # Sets of maps, whose images each coil sees added up.
                    M = mr.Mix(c(2, 2, *small), (2, *small), axis=0)
                    ops.append(M.H @ N @ M)
        # Items with a function each, side by side (_encodings._side_by_side).
        full = (2, 2, *big)
        Z = Pad((2, 2, *small), full, corner=True)
        F = mr.FFT(full, axes=tuple(range(2, 2 + ndim)), centred=False)
        for kept in (None, torch.bfloat16):
            N = Z.H @ F.H @ mr.Diagonal(r(2, *big), full, storage=kept) @ F @ Z
            ops.append(N)
            C = mr.Coils(c(2, *small), (2, *small))
            ops.append(C.H @ N @ C)
            # Every slice of a stack through one 2-D function, or several
            # images or volumes along one trajectory.
            N = Z.H @ F.H @ mr.Diagonal(r(*big), full, storage=kept) @ F @ Z
            ops.append(N)
            C = mr.Coils(c(2, 2, *small), (2, *small))
            ops.append(C.H @ N @ C)
        # With a subspace basis: the packed matrix across coefficients.
        for kept, weights in ((None, r), (torch.bfloat16, r), (None, c)):
            T = weights(3, *big)
            full = (2, *big)
            Zr = Pad((2, *small), full, corner=True)
            Fr = mr.FFT(full, axes=tuple(range(1, ndim + 1)), centred=False)
            ops.append(
                Zr.H
                @ Fr.H
                @ mr.Mix(T, full, axis=0, storage=kept, packed=True)
                @ Fr
                @ Zr
            )
            full = (2, 2, *big)
            Zc = Pad((2, 2, *small), full, corner=True)
            Fc = mr.FFT(full, axes=tuple(range(2, ndim + 2)), centred=False)
            Kc = mr.Mix(T, full, axis=1, storage=kept, packed=True)
            # Several images without maps, as a preconditioner asks for.
            ops.append(Zc.H @ Fc.H @ Kc @ Fc @ Zc)
            if ndim == 3 and kept:
                ops += cut(small, big, lambda core, _: core)
            for storage in (None, torch.bfloat16):
                C = mr.Coils(c(2, 1, *small), (2, *small), storage=storage)
                ops.append(C.H @ Zc.H @ Fc.H @ Kc @ Fc @ Zc @ C)
                if ndim == 2:
                    # Every slice of a stack: the slices in front, each with maps
                    # of its own (mrlang._layout).
                    m = c(2, 2, 1, *small)
                    m = m if storage is None else torch.view_as_real(m).to(storage)
                    C = _layout._Placed(m, (2, 2, *small), storage is not None)
                    full = (2, 2, 2, *big)
                    Zs = Pad((2, 2, 2, *small), full, corner=True)
                    Fs = mr.FFT(full, axes=(3, 4), centred=False)
                    Ks = mr.Mix(T, full, axis=2, storage=kept, packed=True)
                    ops.append(C.H @ Zs.H @ Fs.H @ Ks @ Fs @ Zs @ C)
                    full = (2, 2, *big)
            # Maps with a value for every coefficient, which is also what a
            # slab of one coil is (Coils shares its maps only when no other
            # size is one).
            for C in (
                mr.Coils(c(2, 2, *small), (2, *small)),
                _coils.Served(c(2, 1, *small), 2),
                _several_sets(small),
            ):
                ops.append(C.H @ Zc.H @ Fc.H @ Kc @ Fc @ Zc @ C)
    # The same convolution a unit at a time (NUFFT._units): the first
    # `splits` axes by parity, under a ramp each and at the image's own
    # length, the others zero-filled.  Two splits are bartorch's pair of
    # sets (src/csrc/ops/paired.cu) as a product the compiler sees whole.
    from mrlang._nufft import _Ramp

    for splits in (1, 2, 3):
        small = (2, 2, 2)
        big = tuple(2 if a < splits else 4 for a in range(3))

        def ramped(core, ishape, splits=splits):
            R = None
            for axis in range(splits):
                one = _Ramp(c(2, *(1,) * (2 - axis)), ishape)
                R = one if R is None else R @ one
            return R.H @ core @ R

        for kept in (None, torch.bfloat16):
            Z = Pad(small, big, corner=True)
            F = mr.FFT(big, axes=(0, 1, 2), centred=False)
            K = mr.Diagonal(r(*big), big, storage=kept)
            N = ramped(Z.H @ F.H @ K @ F @ Z, small)
            ops.append(N)
            for storage in (None, torch.bfloat16):
                C = mr.Coils(c(2, *small), small, storage=storage)
                Zl = Pad((2, *small), (2, *big), corner=True)
                Fl = mr.FFT((2, *big), axes=(1, 2, 3), centred=False)
                Kl = mr.Diagonal(r(*big), (2, *big), storage=kept)
                ops.append(C.H @ ramped(Zl.H @ Fl.H @ Kl @ Fl @ Zl, (2, *small)) @ C)
            M = mr.Mix(c(2, 2, *small), (2, *small), axis=0)
            ops.append(M.H @ ramped(Zl.H @ Fl.H @ Kl @ Fl @ Zl, (2, *small)) @ M)
        for kept, weights in ((None, r), (torch.bfloat16, r), (None, c)):
            T = weights(3, *big)
            full = (2, *big)
            Zr = Pad((2, *small), full, corner=True)
            Fr = mr.FFT(full, axes=(1, 2, 3), centred=False)
            Kr = mr.Mix(T, full, axis=0, storage=kept, packed=True)
            ops.append(ramped(Zr.H @ Fr.H @ Kr @ Fr @ Zr, (2, *small)))
            full = (2, 2, *big)
            Zc = Pad((2, 2, *small), full, corner=True)
            Fc = mr.FFT(full, axes=(2, 3, 4), centred=False)
            Kc = mr.Mix(T, full, axis=1, storage=kept, packed=True)
            core = ramped(Zc.H @ Fc.H @ Kc @ Fc @ Zc, (2, 2, *small))
            if kept and splits < 3:
                ops += cut(small, big, ramped)
            for C in (
                mr.Coils(c(2, 1, *small), (2, *small)),
                mr.Coils(c(2, 1, *small), (2, *small), storage=torch.bfloat16),
                mr.Coils(c(2, 2, *small), (2, *small)),
                _several_sets(small),
            ):
                ops.append(C.H @ core @ C)
    # Circular convolutions (mr.Convolve): an FFT that is not centred, the
    # kernel's transform, the inverse FFT; and the normal operator.
    for ndim in (1, 2, 3):
        for lead in ((), (2,)):
            shape = (*lead, *(4,) * ndim)
            axes = tuple(range(len(lead), len(shape)))
            F = mr.FFT(shape, axes, centred=False)
            K = mr.Diagonal(c(*(4,) * ndim), shape)
            ops += [F.H @ K @ F, F.H @ K.H @ F, F.H @ K.H @ K @ F]
    # Regular undersampling by short transforms (mrlang._lattice): lengths of
    # 8 for lines shifted by whole places, 6 for parts of one.
    for ndim in (2, 3):
        for lead, storage in (((), None), ((), torch.bfloat16), ((2,), None)):
            for n in (8, 6):
                image = (n,) * ndim
                C = mr.Coils(c(2, *image), (*lead, *image), storage=storage)
                ops += _lattice.forms(C, ndim)
    ops.append(_turned((2, 2, 2)))
    for storage in (None, torch.bfloat16):
        ops += [_series(storage, own, m) for own in (False, True) for m in (None, r, c)]
        ops += [_series(storage, True, m, True) for m in (r, c)]
        ops.append(_series(storage, matrix=c, each=True))
    for matrix in (None, r, c):
        for storage in (None, torch.bfloat16):
            ops.append(_columned((2, 2, 2), storage, matrix))
        if matrix is None:
            ops.append(_columned((2, 2, 2), rounded=True))
        for s in (False, True):
            ops.append(_columned((2, 2, 2), matrix=matrix, kernels=True, scaled=s))
    ops += _folded_kernels()
    ops += boundary_catalog(ops)  # plain kernels also cover declined line schedules
    return completed(ops)


def _several_sets(small) -> mr.Mix:
    """What the coils see of several sets of maps, for the coefficients of a basis."""
    return mr.Mix(c(2, 2, *small), (2, 2, *small), axis=0)


def _folded_kernels() -> list[mr.LinearOperator]:
    """Short transforms along the two outer axes of a volume between maps that the
    kernel makes of k-space kernels (runtime/cuda/lines/made.cuh)."""
    from mrlang._coils import CoilKernels, Made
    from mrlang._linop import _product

    ops: list[mr.LinearOperator] = []
    for n in (8, 6):
        C = mr.Coils(c(2, n, n, n), (n, n, n))
        M = Made(CoilKernels(c(2, 2, 2, 2), (n, n, n)))
        S = mr.Diagonal(r(n, n, n))
        for op in _lattice.forms(C, 3):
            inner = op._factors()[1:-1]
            if len(op.ishape) != 3 or len(op.oshape) != 3:
                continue
            ffts = [f.axes for f in inner if type(f) is mr.FFT]
            folds = [f for f in inner if type(f) is _lattice.Fold]
            # One pass over the image, and nothing along the readout.
            if any(f.axis + f.phases.dim() > 3 for f in folds):
                continue
            if ffts not in ([], [(1,)], [(2,)]):
                continue
            N = _product([M.H, *inner, M])
            ops += [N, S @ N @ S]
    return ops


def ramp_catalog() -> list[mr.LinearOperator]:
    """What is asked for only where its line kernel is: regular patterns with a
    convolution along the readout, for samples on the ramps of its gradient."""
    from mrlang._coils import CoilKernels, Made
    from mrlang._linop import _product

    ops: list[mr.LinearOperator] = []
    for ndim in (2, 3):
        for storage in (None, torch.bfloat16):
            for n in (8, 6):
                C = mr.Coils(c(2, *(n,) * ndim), (n,) * ndim, storage=storage)
                ops += _lattice.convolved_forms(C, ndim)
    for n in (8, 6):
        C = mr.Coils(c(2, n, n, n), (n, n, n))
        M = Made(CoilKernels(c(2, 2, 2, 2), (n, n, n)))
        S = mr.Diagonal(r(n, n, n))
        for op in _lattice.convolved_forms(C, 3):
            N = _product([M.H, *op._factors()[1:-1], M])
            ops += [N, S @ N @ S]
    return ops


def _columned(
    shape, storage=None, matrix=None, kernels=False, scaled=False, rounded=False
) -> mr.LinearOperator:
    """A normal operator whose pattern is alike along the readout, without its
    transform there (runtime/cuda/lines/columns.cuh).  ``matrix``, what makes it:
    with a temporal basis, the coefficients in front."""
    from mrlang._coils import CoilKernels, Made
    from mrlang._layout import _LineMix, _Lines

    lead = () if matrix is None else (2,)
    ones = () if matrix is None else (1,)
    if kernels:
        C = Made(CoilKernels(c(2, *shape), (*lead, *shape)))
    else:
        C = mr.Coils(c(2, *ones, *shape), (*lead, *shape), storage=storage)
        C = C.rounded() if rounded else C
    F = mr.FFT(C.oshape, axes=(len(lead) + 1, len(lead) + 2), centred=False)
    if matrix is None:
        K = _Lines(r(*shape[:2], 1), C.oshape)
    else:
        K = _LineMix(matrix(3, *shape[:2], 1), C.oshape)
    N = C.H @ F.H @ K @ F @ C
    S = mr.Diagonal(r(*shape), C.ishape)
    return S @ N @ S if scaled else N


def _series(
    storage=None, own=False, matrix=None, behind=False, each=False
) -> mr.LinearOperator:
    """Flat images whose patterns are alike along the readout, without the transform
    there (runtime/cuda/lines/series.cuh).  ``own``: each with maps of its own.
    ``matrix``: with coefficients in front and a packed matrix across them, or
    ``behind`` the images; ``each``: with a map for so many of them each."""
    from mrlang._layout import _LineMix, _Lines, _Placed

    if matrix is not None:
        if behind or each:
            maps = c(2, 2, 1, 2, 2)
        else:
            maps = c(2, 1, 2 if own else 1, 2, 2)
        if storage is not None:
            maps = torch.view_as_real(maps).to(storage)
        ones = (2,) if behind or each else (1,) if own else (1, 2)
        C = _Placed(maps, (2, 2, 2, 2), storage is not None, ones)
        C._each = each
        F = mr.FFT(C.oshape, axes=(3,), centred=False)
        w = matrix(3, 2, 1) if behind else matrix(3, 2, 2, 1)
        return C.H @ F.H @ _LineMix(w, C.oshape, behind) @ F @ C

    shape = (2, 2, 2)
    C = mr.Coils(c(2, 2 if own else 1, 2, 2), shape, storage=storage)
    F = mr.FFT(C.oshape, axes=(2,), centred=False)
    return C.H @ F.H @ _Lines(r(2, 2, 1), C.oshape) @ F @ C


def _lined(storage=None, kernels=False, scaled=False, across=False) -> list:
    """The acquired lines of a volume's k-space, back, and both
    (runtime/cuda/lines/lined.cuh).
    ``across``: a matrix over the partitions in place of the transform there."""
    from mrlang._coils import CoilKernels, Made
    from mrlang._sampled import Lines

    shape = (2, 2, 2)
    if kernels:
        C = Made(CoilKernels(c(2, *shape), shape))
    else:
        C = mr.Coils(c(2, *shape), shape, storage=storage)
    F = mr.FFT(C.oshape, axes=(2,) if across else (1, 2), centred=False)
    A = Lines(torch.zeros(3, dtype=torch.int32), c(3), C.oshape)
    A = A @ mr.Mix(c(2, 2), C.oshape, axis=1) @ F if across else A @ F
    A = A @ C @ mr.Diagonal(r(*shape), shape) if scaled else A @ C
    return [A, A.H, A.H @ A]


def _turned(shape) -> mr.LinearOperator:
    """A volume moved and turned (runtime/cuda/lines/turns.cuh): one form for every
    pose, and for the way back, which is a ramp too."""
    from mrlang._linop import Ramp
    from mrlang._rigid import SHEAR_AXES

    moves, T = torch.zeros(5, 3, dtype=torch.float64), None
    for numbers, axis in zip(moves, SHEAR_AXES, strict=True):
        F = mr.FFT(shape, axes=(2 - axis,), centred=False)
        leg = F.H @ Ramp(shape, numbers, 2 - axis) @ F
        T = leg if T is None else leg @ T
    return T


def grid_catalog() -> list[mr.LinearOperator]:
    """Volumes with samples off the grid (``_gridded``): forward, adjoint and normal, of
    maps, given in full or as k-space kernels, of images of their own, with a temporal
    basis, and with the time segments of a field map, one image times a phase each.
    Kernels of a card's lines library only."""
    small, fine, count, rank = (4, 4, 4), (6, 6, 6), 8, 3
    lines = [r(4)] * 3
    ops = []

    def add(first, rows=None):
        lead = (2,) if rows is None else (2, rank)
        core = _gridded.transform(lead, small, fine, lines, count, c(count), rows)
        there = [*core, *(first._factors() if first is not None else ())]
        back = [f.H for f in reversed(there)]
        ops.extend(map(_gridded.product, (there, back, back + there)))

    for storage in (None, torch.bfloat16):
        add(mr.Coils(c(2, *small), small, storage))
        C = mr.Coils(c(2, 1, *small), (rank, *small), storage)
        add(C, c(rank, 4))
        add(C @ mr.Multiply(c(rank, *small), small), c(rank, 4))
    add(None)
    add(None, c(rank, 4))
    phases = mr.Multiply(c(rank, *small), small)
    for scale in (None, r(*small)):  # one over the root sum of squares (nlinv)
        for image in (small, (rank, *small)):
            C = _coils.Made(mr.CoilKernels(c(2, 3, 3, 3), image))
            if scale is not None:
                C = C @ mr.Diagonal(scale, image)
            rows = None if image == small else c(rank, 4)
            add(C, rows)
            if rows is not None:
                add(C @ phases, rows)
    return ops


def made_catalog() -> list[mr.LinearOperator]:
    """Normal products of a volume on the grid, alone and with a temporal basis, between
    maps that a card's kernel makes where it reads and writes the image
    (runtime/cuda/lines/half_made.cuh).  Kernels of a card's lines library only."""
    small, ops = (2, 2, 2), []
    for lead, weights in (((), r), ((2,), r), ((2,), c)):
        image = (*lead, *small)
        C = _coils.Made(mr.CoilKernels(c(2, 3, 3, 3), image))
        first = len(C.oshape) - 3
        F = mr.FFT(C.oshape, axes=(first, first + 1, first + 2))
        if lead:
            K = mr.Mix(weights(3, *small), C.oshape, axis=1, packed=True)
        else:
            K = mr.Diagonal(weights(*small), C.oshape)
        N = C.H @ F.H @ K @ F @ C
        S = mr.Diagonal(r(*small), image)  # one over the root sum of squares (nlinv)
        ops += [N, S @ N @ S]
    return ops


def boundary_catalog(ops) -> list[mr.LinearOperator]:
    """Dense leading-axis contractions at either end of spatial line chains.

    Derive the ABI from existing chains, without adding acquisition-specific
    forms. The compiler decides which shapes its boundary lowering accepts.
    """
    from mrlang._linop import _Adjoint, _Compose, same

    result = []
    for op in ops:
        factors = list(op._factors())
        if len(factors) < 3:
            continue
        last, first = factors[0], factors[-1]
        load = first if type(first) is mr.Coils else None
        store = last.op if isinstance(last, _Adjoint) else None
        if type(store) is not mr.Coils:
            store = None
        if load is None and store is None:
            continue
        C = load if load is not None else store
        d = len(C.ishape)
        if d not in (2, 3) or tuple(C.oshape[1:]) != C.ishape:
            continue
        if load is not None and store is not None and not same(load, store):
            continue
        transforms = [f.op if isinstance(f, _Adjoint) else f for f in factors]
        axes = {tuple(f.axes) for f in transforms if type(f) is mr.FFT}
        if len(axes) < 2 or any(0 in a for a in axes):
            continue
        if any(isinstance(f, mr.Mix) for f in transforms):
            continue  # independent coefficients and middle matrices come later
        M = mr.Mix(c(C.oshape[0], 2, *C.ishape), (2, *C.ishape), axis=0)
        if load is not None:
            factors[-1] = M
        if store is not None:
            factors[0] = M.H
        result.append(_Compose(factors, simple=True))
    return result


def line_catalog() -> list[mr.LinearOperator]:
    """Products that are line kernels alone: nothing else stands in for them."""
    from mrlang import _rigid

    # A volume in its pose from images with a phase and a basis, and back onto them;
    # and what both change by, or give against a second one, by the pose.
    pairs = (_rigid.TANGENT, _rigid.GRADIENT)
    ops = [_rigid.turning(way, True) for way in (_rigid.FORWARD, _rigid.ADJOINT)]
    ops += [_rigid.turning(way, on) for way in pairs for on in (False, True)]
    # The lines a scan acquired, of maps and transforms taken along the others alone.
    for across in (False, True):
        for storage in (None, torch.bfloat16):
            ops += _lined(storage, across=across)
        for s in (False, True):
            ops += _lined(kernels=True, scaled=s, across=across)
    return ops


def model_catalog() -> list[mr.LinearOperator]:
    """The linearized signal models: one small matrix per voxel, alone and
    behind the encodings of an image series.  ``J^H E^H E J`` is what a
    Gauss-Newton iteration applies."""
    ops: list[mr.LinearOperator] = []
    for rank in range(2, 6):
        ops.append(mr.RealPart((2,) * rank, 1))
        if rank < 5:
            real = mr.RealPart((2,) * rank, 1, c(*(2,) * (rank - 1)))
            # The last: the projection onto images of one phase (mr.pocs).
            ops += [real, real.H, real @ real.H]
        # The same images in half the memory (_real.halved).
        for phase in (None, c(*(2,) * rank)):
            R = RealPairs((2,) * rank, phase)
            ops += [R, R.H]
    for ndim in (2, 3):
        space = (2,) * ndim
        J = mr.Mix(c(2, 3, *space), (3, *space), axis=0) @ mr.RealPart((3, *space), 2)
        ops += _around_a_model(J, ndim)
        # Real but for the amplitude, in half precision: what solvers keep.
        scaled = mr.RealPart((3, *space), 2, c(*space))
        w = r(2, 3, *space).to(torch.bfloat16)
        ops += _around_a_model(mr.Mix(w, (3, *space), axis=0) @ scaled, ndim)
        # The coil maps unknown too (BART's moba): the derivative by both.
        for w in (r(2, 3, *space).to(torch.bfloat16), c(2, 3, *space)):
            J = mr.Joint(w, c(2, *space), c(2, *space))
            ops += [J, J.H, *_an_encoding_each(J, ndim)]
        # Images with an encoding each, every coil's apart as their maps are
        # unknowns too (mrlang._joint.FrameByFrame): some at a time on a card.
        for storage in (None, torch.bfloat16):
            K = mr.Diagonal(r(2, *space), (2, 2, *space), storage=storage)
            ops.append(phased(K, (2, 2, *space), ndim))
    # The same for a list of voxels.
    J = mr.Mix(r(2, 3, 2).to(torch.bfloat16), (3, 2), axis=0)
    J = J @ mr.RealPart((3, 2), 2, c(2))
    return completed([*ops, J, J.H, J.N])


def _around_a_model(J: mr.LinearOperator, ndim: int) -> list[mr.LinearOperator]:
    from mrlang._linop import Pad
    from mrlang._nufft import _Ramp

    ops: list[mr.LinearOperator] = []
    space = (2,) * ndim
    ops.extend([J, J.H, J.N])
    images = (2, *space)
    C = mr.Coils(c(2, 1, *space), images)
    F = mr.FFT(C.oshape, axes=tuple(range(2, ndim + 2)), centred=True)
    P = mr.Sampling(r(2, *space), C.oshape)
    F1 = mr.FFT(images, axes=tuple(range(1, ndim + 1)), centred=True)
    encodings = [F @ C, P @ F @ C, mr.Sampling(r(*images)) @ F1]
    for basis in (c(2, 2), r(2, 2)):
        encodings.append(P @ mr.Mix(basis, C.oshape, axis=1) @ F @ C)
    for E in encodings:
        ops.extend([E @ J, J.H @ E.H, J.H @ E.N @ J])
    # A non-Cartesian series on one trajectory, without gridding.
    big = (4,) * ndim
    Z = mr.Resize((2, 2, *big), (2, 2, *space))
    Fz = mr.FFT(Z.oshape, axes=tuple(range(2, ndim + 2)), centred=True)
    T = mr.Diagonal(r(*big), Z.oshape)
    ops.append(J.H @ C.H @ Z.H @ Fz.H @ T @ Fz @ Z @ C @ J)
    # On a temporal basis, as NUFFT._zero_filled writes it: the zeros
    # after the image and the packed matrix across coefficients.  The
    # line kernels load through J and store through its adjoint.
    full = (2, 2, *big)
    Zc = Pad((2, 2, *space), full, corner=True)
    Fc = mr.FFT(full, axes=tuple(range(2, ndim + 2)), centred=False)
    for kept, weights in ((None, r), (torch.bfloat16, r), (None, c)):
        K = mr.Mix(weights(3, *big), full, axis=1, storage=kept, packed=True)
        for maps in (c(2, 1, *space), c(2, 2, *space)):
            C = mr.Coils(maps, images)
            ops.append(J.H @ C.H @ Zc.H @ Fc.H @ K @ Fc @ Zc @ C @ J)
    # An encoding of its own for every image, the coil maps known.
    C = mr.Coils(c(2, 1, *space), images)
    ops += _an_encoding_each(C @ J, ndim)
    # And a unit at a time (NUFFT._units), the first axes by parity.
    for splits in (1, 2, 3) if ndim == 3 else ():
        half = tuple(2 if a < splits else 4 for a in range(3))
        full = (2, 2, *half)
        Zc = Pad((2, 2, *space), full, corner=True)
        Fc = mr.FFT(full, axes=(2, 3, 4), centred=False)
        R = None
        for axis in range(splits):
            one = _Ramp(c(2, *(1,) * (2 - axis)), (2, 2, *space))
            R = one if R is None else R @ one
        for kept, weights in ((None, r), (torch.bfloat16, r), (None, c)):
            T = weights(3, *half)
            K = mr.Mix(T, full, axis=1, storage=kept, packed=True)
            core = R.H @ Zc.H @ Fc.H @ K @ Fc @ Zc @ R
            for maps in (c(2, 1, *space), c(2, 2, *space)):
                C = mr.Coils(maps, images)
                ops.append(J.H @ C.H @ core @ C @ J)
    return ops


def _an_encoding_each(J: mr.LinearOperator, ndim: int) -> list[mr.LinearOperator]:
    """``J^H N J`` for coil images (2, 2, *space) with an encoding of its own
    for every image: Cartesian patterns, and Toeplitz functions whole and a
    unit at a time (NUFFT._zero_filled, NUFFT._units)."""
    from mrlang._linop import Pad
    from mrlang._nufft import _Ramp

    small = (2, 2, *(2,) * ndim)
    axes = tuple(range(2, ndim + 2))
    F = mr.FFT(small, axes=axes, centred=True)
    ops = [J.H @ F.H @ mr.Diagonal(r(*small[1:]), small) @ F @ J]
    for splits in range(4 if ndim == 3 else 1):
        half = tuple(2 if a < splits else 4 for a in range(ndim))
        full = (2, 2, *half)
        Z = Pad(small, full, corner=True)
        F = mr.FFT(full, axes=axes, centred=False)
        R = mr.Identity(small)
        for axis in range(splits):
            R = R @ _Ramp(c(2, *(1,) * (ndim - 1 - axis)), small)
        for kept in (None, torch.bfloat16):
            K = mr.Diagonal(r(2, *half), full, storage=kept)
            ops.append(J.H @ R.H @ Z.H @ F.H @ K @ F @ Z @ R @ J)
    return ops


def epg_forms(kind: str) -> list[tuple[str, bool]]:
    """The simulation kernels: which derivatives, whether B1 varies, real or
    complex states, samples or basis coefficients; on a card also how many
    orders are kept in registers."""
    out = []
    classes = [
        (group, sets) for group, sets in DERIVATIVES.items() if "pools" not in group
    ]
    for effects, held in POOL_KERNELS.items():
        for pools in held:
            forms = (
                (effects, "+formed") if pools < "pools3" and not effects else (effects,)
            )
            for more in forms:
                classes.append((pools + more, DERIVATIVES["pools" + effects]))
    for group, sets in classes:
        for wrt in sets:
            for b1 in (True,) if group or 2 in wrt else (False, True):
                for phased in (
                    (True,) if group.startswith(("p", "flow")) else (False, True)
                ):
                    sizes = layouts(wrt, phased, group)
                    for projected in (False, True):
                        if group in PERIODIC:  # a balanced train that repeats
                            how = (wrt, b1, phased, projected, int(kind != "cpu"))
                            out.append((epg_form(*how, group, repeated=True), False))
                        for capacity, spread in [(0, 0)] if kind == "cpu" else sizes:
                            form_ = epg_form(
                                *(wrt, b1, phased, projected, capacity, group),
                                spread=spread,
                            )
                            out.append((form_, False))
                            # Sums for a fit: of the samples themselves.
                            if projected or group not in FITTED or wrt[:1] > (1,):
                                continue
                            form_ = epg_form(
                                *(wrt, b1, phased, False, capacity, group),
                                fit=True,
                                spread=spread,
                            )
                            out.append((form_, False))
    return out


def both_parities(ops, dtype=torch.complex64) -> list[tuple[str, bool]]:
    """Each form in two variants: centered FFT sizes promised even (centering
    is a sign pattern folded into the passes), and any sizes (centering by
    phase weights, fused the same way)."""
    return [
        (form(op, even=even, dtype=dtype)[0], even)
        for op in ops
        for even in (True, False)
    ]


def build(stem: str, kind: str, forms, out: pathlib.Path, target) -> None:
    t = time.perf_counter()
    path = out / f"{stem}_{kind}{target.suffix}"
    symbols = build_library(forms, kind, path, target=target)
    built = sorted(out.glob(f"{stem}_{kind}*{target.suffix}"))
    sizes = ", ".join(f"{p.name} {p.stat().st_size / 2**20:.1f} MiB" for p in built)
    print(f"{kind}: {len(symbols)} kernels, {sizes}, {time.perf_counter() - t:.0f} s")


def every_form_is_there() -> None:
    """What is built must not follow from the libraries that lie in the package."""
    _apply.kernels = lambda op, device: 1
    _runtime.has_kernel = _real.has_kernel = lambda op, device: (True, False)


def main() -> None:
    """``--models`` builds only the signal models' libraries (``models_*``).

    ``--double`` builds the same catalog computing in double precision,
    as ``kernels64_*`` (an opt-in: mrlang ships and defaults to single)."""
    parser = argparse.ArgumentParser(description="Build mrlang's libraries.")
    parser.add_argument("out", nargs="?", type=pathlib.Path)
    parser.add_argument("--double", action="store_true")
    parser.add_argument("--models", action="store_true")
    parser.add_argument("--kernels", action="store_true", help="all but the models")
    parser.add_argument("--host", action="store_true", help="nothing for a card")
    parser.add_argument("--target", choices=sorted(TARGETS), default=host_target().name)
    args = parser.parse_args()
    target = TARGETS[args.target]
    out = args.out or pathlib.Path(mr.__file__).parent / "_kernels"
    out.mkdir(parents=True, exist_ok=True)
    # CUDA is built for x86-64 Linux only so far.
    card = target.name == "linux-x86_64" and not args.host
    kinds = ("cpu", "cuda") if card else ("cpu",)
    if args.double:
        forms = both_parities(catalog(), torch.complex128)
        for kind in kinds:
            build("kernels64", kind, forms, out, target)
        return
    # Some operators are put together by the kernels there are.  Those installed may be
    # none, or of an earlier version: here every form is one kernel and there.
    every_form_is_there()
    # The runtime first: on Windows the kernels link against its import library.
    for kind in kinds:
        build_runtime(kind, out / f"runtime_{kind}{target.suffix}", target)
    if not args.kernels:
        linear = both_parities(model_catalog())
        for kind in kinds:
            forms = linear + between_catalog(kind)
            forms += epg_forms(kind) + back_catalog(kind)
            build("models", kind, forms, out, target)
    if args.models:
        return
    forms = both_parities(catalog())
    for kind in kinds:
        # The processor's library also has the lines of runtime/cpu/wavelet.cpp.
        more = both_parities(echo_trains() if kind == "cpu" else echoes())
        if kind == "cpu":
            more.append((WAVELET_LINES, False))
        build("kernels", kind, forms + more, out, target)


if __name__ == "__main__":
    main()
